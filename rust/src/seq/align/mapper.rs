//! Fused pre-indexed read mapping (`bl_map_reads`), paired-end concordance/rescue, and structural analysis.

pub mod pairs;
pub mod structural;

pub use structural::*;

use crate::seq::align::chain_align::{ChainAlnRec, extend_chain_anchors};
use crate::seq::align::chaining::{
    AnchorRow, ChainDpScratch, RawChain, chain_anchor_slice, classify_ordered_chains, log2_lut,
};
use crate::seq::align::pairwise::{AlignScratch, build_aa_matrix, make_gaps};
use crate::seq::reads::READ_MATE_MASK;
use crate::soa::buf::{
    BlBuf, BlCigarsResult, BlIntervalsResult, BlRaggedView, BlSeqsView, slice_or_empty,
};
use crate::soa::pool::{num_threads, parallel_map_init};
use crate::soa::simd::ExactMatchLut;

use self::pairs::{
    TemplateUnit, build_template_units, calibrate_insert_size, map_paired_template,
    pack_mappings_out,
};

pub const MAP_FLAG_PRIMARY: u16 = 1 << 0;
pub const MAP_FLAG_SUPPLEMENTARY: u16 = 1 << 1;
pub const MAP_FLAG_PROPER_PAIR: u16 = 1 << 2;
pub const MAP_FLAG_MATE_RESCUED: u16 = 1 << 3;
pub const MAP_FLAG_MATE_MAPPED: u16 = 1 << 4;
pub const MAP_MATE_SHIFT: u16 = 5;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlReadMapCfg {
    pub k: i32,
    pub max_occ: usize,
    pub is_canonical: u8,
    pub both_strands: u8,
    pub run_align: u8,
    pub emit_cigar: u8,
    pub mate_rescue: u8,
    pub split_reads: u8,
    pub rescue_min_mapq: u8,
    pub gap_open: i32,
    pub gap_extend: i32,
    pub block_size: i32,
    pub z_drop: i32,
    pub max_dist_x: i32,
    pub max_dist_y: i32,
    pub max_band: i32,
    pub min_cnt: usize,
    pub min_chain_score: i32,
    pub min_aln_score: i32,
    pub max_skip: usize,
    pub max_secondary: usize,
    pub min_insert: i32,
    pub max_insert: i32,
    pub gap_scale: f64,
    pub mask_level: f64,
    pub secondary_ratio: f64,
    pub softmax_temp: f64,
}

#[repr(C)]
pub struct BlReadMappingsResult {
    pub n_mappings: usize,
    pub query_indices: BlBuf,
    pub target_indices: BlBuf,
    pub scores: BlBuf,
    pub matches: BlBuf,
    pub mismatches: BlBuf,
    pub gaps: BlBuf,
    pub mapq: BlBuf,
    pub infos: BlBuf,
    pub pair_ids: BlBuf,
    pub template_lengths: BlBuf,
    pub clip_lefts: BlBuf,
    pub clip_rights: BlBuf,
    pub weights: BlBuf,
    pub query_intervals: BlIntervalsResult,
    pub target_intervals: BlIntervalsResult,
    pub cigars: BlCigarsResult,
}

impl BlReadMappingsResult {
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            n_mappings: 0,
            query_indices: BlBuf::empty::<u32>(),
            target_indices: BlBuf::empty::<u32>(),
            scores: BlBuf::empty::<i32>(),
            matches: BlBuf::empty::<i32>(),
            mismatches: BlBuf::empty::<i32>(),
            gaps: BlBuf::empty::<i32>(),
            mapq: BlBuf::empty::<u8>(),
            infos: BlBuf::empty::<u16>(),
            pair_ids: BlBuf::empty::<i32>(),
            template_lengths: BlBuf::empty::<i32>(),
            clip_lefts: BlBuf::empty::<u16>(),
            clip_rights: BlBuf::empty::<u16>(),
            weights: BlBuf::empty::<f32>(),
            query_intervals: BlIntervalsResult::empty(),
            target_intervals: BlIntervalsResult::empty(),
            cigars: BlCigarsResult::empty(),
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct ClassifiedChain {
    pub(crate) raw: RawChain,
    pub(crate) mapq: u8,
    pub(crate) role: u8, // 0 = primary, 1 = secondary, 2 = supplementary
}

#[derive(Default)]
pub(crate) struct ReadChains {
    pub(crate) chains: Vec<ClassifiedChain>,
    pub(crate) aq: Vec<i32>,
    pub(crate) at: Vec<i32>,
    pub(crate) asp: Vec<u16>,
}

#[derive(Copy, Clone)]
pub(crate) struct EmittedMapping {
    pub(crate) q_idx: u32,
    pub(crate) t_idx: u32,
    pub(crate) score: i32,
    pub(crate) matches: i32,
    pub(crate) mismatches: i32,
    pub(crate) gaps: i32,
    pub(crate) mapq: u8,
    pub(crate) info: u16,
    pub(crate) pair_id: i32,
    pub(crate) tlen: i32,
    pub(crate) clip_left: u16,
    pub(crate) clip_right: u16,
    pub(crate) weight: f32,
    pub(crate) qs: i32,
    pub(crate) qe: i32,
    pub(crate) qst: i8,
    pub(crate) ts: i32,
    pub(crate) te: i32,
    pub(crate) tst: i8,
    pub(crate) cig_off: usize,
    pub(crate) cig_len: usize,
}

pub(crate) struct MapWorkerScratch {
    pub(crate) aln: AlignScratch,
    pub(crate) chain_cig: Vec<u32>,
    pub(crate) piece_cig: Vec<u32>,
    pub(crate) chain_segs: Vec<ChainAlnRec>,
    pub(crate) chain_cig_pool: Vec<u32>,
}

impl MapWorkerScratch {
    pub(crate) fn new() -> Self {
        Self {
            aln: AlignScratch::new(),
            chain_cig: Vec::new(),
            piece_cig: Vec::new(),
            chain_segs: Vec::new(),
            chain_cig_pool: Vec::new(),
        }
    }
}

pub(crate) struct AlignCtx<'a> {
    pub(crate) aa_mat: &'a block_aligner::scores::AAMatrix,
    pub(crate) lut: &'a [i8; 65536],
    pub(crate) comp_lut: &'a [u8; 256],
    pub(crate) em: &'a ExactMatchLut,
    pub(crate) gaps: block_aligner::scores::Gaps,
    pub(crate) q_pen: i32,
    pub(crate) e_pen: i32,
    pub(crate) eff_block: i32,
}

#[inline]
pub(crate) fn compute_clips(q_len: usize, qs: i32, qe: i32, strand: i8) -> (u16, u16) {
    let ql = q_len as i32;
    let c5 = qs.clamp(0, ql);
    let c3 = (ql - qe).clamp(0, ql);
    if strand < 0 {
        (
            c3.min(i32::from(u16::MAX)) as u16,
            c5.min(i32::from(u16::MAX)) as u16,
        )
    } else {
        (
            c5.min(i32::from(u16::MAX)) as u16,
            c3.min(i32::from(u16::MAX)) as u16,
        )
    }
}

#[inline]
pub(crate) fn mate_bits(mate: u32) -> u16 {
    ((mate & READ_MATE_MASK) as u16) << MAP_MATE_SHIFT
}

#[allow(clippy::too_many_arguments)]
fn collect_read_seed_hits(
    q_id: u32,
    q_len_i32: i32,
    k_u16: u16,
    k_i32: i32,
    max_occ: usize,
    hashes: &[u64],
    positions: &[u32],
    strands: Option<&[i8]>,
    emit_rc_canonical: bool,
    fixed_strand: i8,
    t_hashes: &[u64],
    t_seq_indices: &[u32],
    t_positions: &[u32],
    t_strands: &[i8],
    hits: &mut Vec<AnchorRow>,
) {
    let n_t = t_hashes.len();
    for i in 0..hashes.len() {
        let h = hashes[i];
        let ms = t_hashes.partition_point(|&x| x < h);
        if ms >= n_t || t_hashes[ms] != h {
            continue;
        }
        if max_occ > 0 && ms + max_occ < n_t && t_hashes[ms + max_occ] == h {
            continue;
        }
        let mut me = ms + 1;
        while me < n_t && t_hashes[me] == h {
            me += 1;
        }
        let raw_qp = positions[i] as i32;
        if let Some(q_st_sl) = strands {
            let q_st = q_st_sl.get(i).copied().unwrap_or(1);
            for curr in ms..me {
                let t_id = t_seq_indices[curr];
                let t_p = t_positions[curr] as i32;
                let t_st = t_strands.get(curr).copied().unwrap_or(1);
                if q_st == 0 || t_st == 0 || q_st == t_st {
                    hits.push(AnchorRow {
                        q_idx: q_id,
                        t_idx: t_id,
                        q_pos: raw_qp,
                        t_pos: t_p,
                        span: k_u16,
                        strand: 1,
                    });
                }
                if emit_rc_canonical && (q_st == 0 || t_st == 0 || q_st != t_st) {
                    let rc_qp = (q_len_i32 - k_i32 - raw_qp).max(0);
                    hits.push(AnchorRow {
                        q_idx: q_id,
                        t_idx: t_id,
                        q_pos: rc_qp,
                        t_pos: t_p,
                        span: k_u16,
                        strand: -1,
                    });
                }
            }
        } else {
            for curr in ms..me {
                hits.push(AnchorRow {
                    q_idx: q_id,
                    t_idx: t_seq_indices[curr],
                    q_pos: raw_qp,
                    t_pos: t_positions[curr] as i32,
                    span: k_u16,
                    strand: fixed_strand,
                });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn chain_one_read(
    q_idx: usize,
    q_len: usize,
    q_hashes: &[u64],
    q_positions: &[u32],
    q_strands: &[i8],
    rc_hashes: &[u64],
    rc_positions: &[u32],
    t_hashes: &[u64],
    t_seq_indices: &[u32],
    t_positions: &[u32],
    t_strands: &[i8],
    cfg: &BlReadMapCfg,
    lut: &[f64; 8192],
    hits: &mut Vec<AnchorRow>,
    dp_sc: &mut ChainDpScratch,
    raw_chains: &mut Vec<RawChain>,
) -> ReadChains {
    hits.clear();
    let k_u16 = cfg.k.clamp(1, i32::from(u16::MAX)) as u16;
    let k_i32 = cfg.k.max(1);
    let q_len_i32 = q_len as i32;
    let is_canon = cfg.is_canonical != 0;
    let both = cfg.both_strands != 0;
    let q_id = q_idx as u32;

    collect_read_seed_hits(
        q_id,
        q_len_i32,
        k_u16,
        k_i32,
        cfg.max_occ,
        q_hashes,
        q_positions,
        is_canon.then_some(q_strands),
        both,
        1,
        t_hashes,
        t_seq_indices,
        t_positions,
        t_strands,
        hits,
    );
    if !is_canon && both && !rc_hashes.is_empty() {
        collect_read_seed_hits(
            q_id,
            q_len_i32,
            k_u16,
            k_i32,
            cfg.max_occ,
            rc_hashes,
            rc_positions,
            None,
            false,
            -1,
            t_hashes,
            t_seq_indices,
            t_positions,
            t_strands,
            hits,
        );
    }

    if hits.len() < cfg.min_cnt {
        return ReadChains::default();
    }

    hits.sort_unstable_by(|a, b| {
        (a.t_idx, -a.strand, a.t_pos, a.q_pos).cmp(&(b.t_idx, -b.strand, b.t_pos, b.q_pos))
    });

    raw_chains.clear();
    let mut out = ReadChains::default();
    let mut rs = 0usize;
    while rs < hits.len() {
        let t0 = hits[rs].t_idx;
        let s0 = hits[rs].strand;
        let mut re = rs + 1;
        while re < hits.len() && hits[re].t_idx == t0 && hits[re].strand == s0 {
            re += 1;
        }
        if re - rs >= cfg.min_cnt {
            chain_anchor_slice(
                &hits[rs..re],
                q_len_i32,
                true,
                cfg.max_dist_x,
                cfg.max_dist_y,
                cfg.max_band,
                cfg.min_cnt,
                cfg.min_chain_score,
                cfg.gap_scale,
                cfg.max_skip,
                lut,
                dp_sc,
                raw_chains,
                &mut out.aq,
                &mut out.at,
                &mut out.asp,
            );
        }
        rs = re;
    }

    if raw_chains.is_empty() {
        return ReadChains::default();
    }

    raw_chains.sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.t_id.cmp(&b.t_id))
            .then_with(|| a.ts.cmp(&b.ts))
    });

    let n_c = raw_chains.len();
    let mut roles = Vec::with_capacity(n_c);
    let mut sub_scores = Vec::with_capacity(n_c);
    let mut mapqs = Vec::with_capacity(n_c);
    classify_ordered_chains(
        n_c,
        cfg.mask_level,
        |i| {
            let rc = raw_chains[i];
            (rc.score, rc.qs, rc.qe, rc.anchor_len as i32)
        },
        &mut roles,
        &mut sub_scores,
        &mut mapqs,
    );

    out.chains.reserve(n_c);
    for i in 0..n_c {
        out.chains.push(ClassifiedChain {
            raw: raw_chains[i],
            mapq: mapqs[i],
            role: roles[i],
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extend_or_project_chain(
    q_idx: u32,
    raw_q: &[u8],
    rc: &ReadChains,
    ch: &ClassifiedChain,
    targets: &BlSeqsView,
    cfg: &BlReadMapCfg,
    ctx: &AlignCtx<'_>,
    ws: &mut MapWorkerScratch,
    base_info: u16,
    pair_id: i32,
    tlen: i32,
    override_mapq: Option<u8>,
    allow_zdrop_split: bool,
    out_recs: &mut Vec<EmittedMapping>,
    out_cigar: &mut Vec<u32>,
) -> usize {
    let t_id = ch.raw.t_id;
    let Some(t_seq) = (unsafe { targets.seq_slice_checked(t_id as usize) }) else {
        return 0;
    };
    let mq = override_mapq.unwrap_or(ch.mapq);
    let q_len = raw_q.len();
    let run_align = cfg.run_align != 0;
    let emit_cig = run_align && cfg.emit_cigar != 0;

    if !run_align {
        let (cl, cr) = compute_clips(q_len, ch.raw.qs, ch.raw.qe, ch.raw.strand);
        out_recs.push(EmittedMapping {
            q_idx,
            t_idx: t_id,
            score: ch.raw.score,
            matches: ch.raw.score.max(0),
            mismatches: 0,
            gaps: 0,
            mapq: mq,
            info: base_info,
            pair_id,
            tlen,
            clip_left: cl,
            clip_right: cr,
            weight: 1.0,
            qs: ch.raw.qs,
            qe: ch.raw.qe,
            qst: ch.raw.strand,
            ts: ch.raw.ts,
            te: ch.raw.te,
            tst: 1,
            cig_off: 0,
            cig_len: 0,
        });
        return 1;
    }

    let a_off = ch.raw.anchor_off;
    let a_end = a_off + ch.raw.anchor_len;
    extend_chain_anchors(
        q_idx,
        t_id,
        raw_q,
        t_seq,
        ch.raw.strand,
        ch.raw.strand,
        1,
        mq,
        &rc.aq[a_off..a_end],
        &rc.at[a_off..a_end],
        &rc.asp[a_off..a_end],
        ctx.aa_mat,
        ctx.lut,
        ctx.comp_lut,
        ctx.em,
        ctx.gaps,
        ctx.q_pen,
        ctx.e_pen,
        ctx.eff_block,
        cfg.z_drop,
        emit_cig,
        &mut ws.aln,
        &mut ws.chain_cig,
        &mut ws.piece_cig,
        &mut ws.chain_segs,
        &mut ws.chain_cig_pool,
    );

    if ws.chain_segs.is_empty() {
        return 0;
    }

    let mut best_k = 0usize;
    for k in 1..ws.chain_segs.len() {
        if ws.chain_segs[k].score > ws.chain_segs[best_k].score {
            best_k = k;
        }
    }
    if ws.chain_segs[best_k].score < cfg.min_aln_score {
        return 0;
    }

    let mut emitted = 0usize;
    let push_seg = |seg: ChainAlnRec,
                    info_val: u16,
                    pool: &[u32],
                    recs: &mut Vec<EmittedMapping>,
                    cig: &mut Vec<u32>| {
        let c_off = cig.len();
        if emit_cig && seg.cig_len > 0 {
            cig.extend_from_slice(&pool[seg.cig_off..seg.cig_off + seg.cig_len]);
        }
        let (cl, cr) = compute_clips(q_len, seg.qs, seg.qe, seg.qst);
        recs.push(EmittedMapping {
            q_idx,
            t_idx: t_id,
            score: seg.score,
            matches: seg.matches,
            mismatches: seg.mismatches,
            gaps: seg.gaps,
            mapq: mq,
            info: info_val,
            pair_id,
            tlen,
            clip_left: cl,
            clip_right: cr,
            weight: 1.0,
            qs: seg.qs,
            qe: seg.qe,
            qst: seg.qst,
            ts: seg.ts,
            te: seg.te,
            tst: 1,
            cig_off: c_off,
            cig_len: seg.cig_len,
        });
    };

    push_seg(
        ws.chain_segs[best_k],
        base_info,
        &ws.chain_cig_pool,
        out_recs,
        out_cigar,
    );
    emitted += 1;

    if allow_zdrop_split && ws.chain_segs.len() > 1 {
        let supp_info = (base_info & !MAP_FLAG_PRIMARY) | MAP_FLAG_SUPPLEMENTARY;
        for (k, &seg) in ws.chain_segs.iter().enumerate() {
            if k == best_k || seg.score < cfg.min_aln_score {
                continue;
            }
            push_seg(seg, supp_info, &ws.chain_cig_pool, out_recs, out_cigar);
            emitted += 1;
        }
    }
    emitted
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn map_single_read(
    q_idx: usize,
    raw_q: &[u8],
    rc: &ReadChains,
    targets: &BlSeqsView,
    cfg: &BlReadMapCfg,
    ctx: &AlignCtx<'_>,
    ws: &mut MapWorkerScratch,
    pair_id: i32,
    mate_flag: u16,
    out_recs: &mut Vec<EmittedMapping>,
    out_cigar: &mut Vec<u32>,
) -> usize {
    if rc.chains.is_empty() {
        return 0;
    }
    let start_len = out_recs.len();
    let best_sc = rc.chains[0].raw.score;
    let sec_floor = (f64::from(best_sc) * cfg.secondary_ratio).floor() as i32;
    let mut n_sec = 0usize;

    for ch in &rc.chains {
        let (flags, allow_split) = match ch.role {
            0 => (MAP_FLAG_PRIMARY | mate_flag, cfg.split_reads != 0),
            1 => {
                if n_sec >= cfg.max_secondary || ch.raw.score < sec_floor {
                    continue;
                }
                n_sec += 1;
                (mate_flag, false)
            }
            _ => {
                if cfg.split_reads == 0 {
                    continue;
                }
                (MAP_FLAG_SUPPLEMENTARY | mate_flag, false)
            }
        };
        extend_or_project_chain(
            q_idx as u32,
            raw_q,
            rc,
            ch,
            targets,
            cfg,
            ctx,
            ws,
            flags,
            pair_id,
            0,
            None,
            allow_split,
            out_recs,
            out_cigar,
        );
    }

    let emitted = out_recs.len() - start_len;
    if emitted > 0 {
        let slice = &mut out_recs[start_len..];
        let has_prim = slice.iter().any(|r| (r.info & MAP_FLAG_PRIMARY) != 0);
        if !has_prim {
            let mut best_i = 0usize;
            for i in 1..slice.len() {
                if slice[i].score > slice[best_i].score {
                    best_i = i;
                }
            }
            slice[best_i].info = (slice[best_i].info & !MAP_FLAG_SUPPLEMENTARY) | MAP_FLAG_PRIMARY;
        }
        pairs::apply_softmax_weights(slice, cfg.softmax_temp);
    }
    emitted
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_map_reads(
    queries: BlSeqsView,
    read_infos_ptr: *const u32,
    q_seeds: BlRaggedView,
    q_positions_ptr: *const u32,
    q_strands_ptr: *const i8,
    rc_seeds: BlRaggedView,
    rc_positions_ptr: *const u32,
    targets: BlSeqsView,
    t_hashes_ptr: *const u64,
    t_seq_indices_ptr: *const u32,
    t_positions_ptr: *const u32,
    t_strands_ptr: *const i8,
    n_target_seeds: usize,
    cfg_ptr: *const BlReadMapCfg,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    out: *mut BlReadMappingsResult,
) {
    if out.is_null() {
        return;
    }
    if queries.n_seqs == 0
        || targets.n_seqs == 0
        || n_target_seeds == 0
        || cfg_ptr.is_null()
        || lut_ptr.is_null()
        || comp_lut_ptr.is_null()
    {
        unsafe { *out = BlReadMappingsResult::empty() };
        return;
    }

    let cfg = unsafe { *cfg_ptr };
    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let n_q = queries.n_seqs;
    let read_infos = if read_infos_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(read_infos_ptr, n_q) }
    };
    let q_hashes_all = unsafe { slice_or_empty(q_seeds.data as *const u64, q_seeds.data_len) };
    let q_pos_all = unsafe { slice_or_empty(q_positions_ptr, q_seeds.data_len) };
    let q_str_all = if q_strands_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(q_strands_ptr, q_seeds.data_len) }
    };
    let q_offs = unsafe { slice_or_empty(q_seeds.offsets, n_q) };
    let q_lens = unsafe { slice_or_empty(q_seeds.lengths, n_q) };

    let has_rc = !rc_seeds.data.is_null() && rc_seeds.data_len > 0 && rc_seeds.n_records == n_q;
    let rc_hashes_all = if has_rc {
        unsafe { slice_or_empty(rc_seeds.data as *const u64, rc_seeds.data_len) }
    } else {
        &[][..]
    };
    let rc_pos_all = if has_rc {
        unsafe { slice_or_empty(rc_positions_ptr, rc_seeds.data_len) }
    } else {
        &[][..]
    };
    let rc_offs = if has_rc {
        unsafe { slice_or_empty(rc_seeds.offsets, n_q) }
    } else {
        &[][..]
    };
    let rc_lens = if has_rc {
        unsafe { slice_or_empty(rc_seeds.lengths, n_q) }
    } else {
        &[][..]
    };

    let t_hashes = unsafe { slice_or_empty(t_hashes_ptr, n_target_seeds) };
    let t_seq_idx = unsafe { slice_or_empty(t_seq_indices_ptr, n_target_seeds) };
    let t_pos = unsafe { slice_or_empty(t_positions_ptr, n_target_seeds) };
    let t_str = if t_strands_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(t_strands_ptr, n_target_seeds) }
    };

    let log_lut = log2_lut();
    let per_read_chains: Vec<ReadChains> = parallel_map_init(
        n_q,
        || {
            (
                Vec::<AnchorRow>::with_capacity(256),
                ChainDpScratch::default(),
                Vec::<RawChain>::with_capacity(16),
            )
        },
        |(hits, dp_sc, raw_c), qi| {
            let q_seq = unsafe { queries.seq_slice(qi) };
            let qs_o =
                (q_offs.get(qi).copied().unwrap_or(0).max(0) as usize).min(q_hashes_all.len());
            let qs_l = (q_lens.get(qi).copied().unwrap_or(0).max(0) as usize)
                .min(q_hashes_all.len() - qs_o);
            let qh = &q_hashes_all[qs_o..qs_o + qs_l];
            let qp = &q_pos_all[qs_o..qs_o + qs_l];
            let qst = if q_str_all.len() >= qs_o + qs_l {
                &q_str_all[qs_o..qs_o + qs_l]
            } else {
                &[][..]
            };
            let (rch, rcp) = if has_rc {
                let ro = (rc_offs[qi].max(0) as usize).min(rc_hashes_all.len());
                let rl = (rc_lens[qi].max(0) as usize).min(rc_hashes_all.len() - ro);
                (&rc_hashes_all[ro..ro + rl], &rc_pos_all[ro..ro + rl])
            } else {
                (&[][..], &[][..])
            };
            chain_one_read(
                qi,
                q_seq.len(),
                qh,
                qp,
                qst,
                rch,
                rcp,
                t_hashes,
                t_seq_idx,
                t_pos,
                t_str,
                &cfg,
                log_lut,
                hits,
                dp_sc,
                raw_c,
            )
        },
    );

    let units = build_template_units(n_q, read_infos);
    let (ins_mu, ins_sigma) = calibrate_insert_size(&units, &per_read_chains, &cfg);

    let em = ExactMatchLut::from_lut(lut);
    let aa_mat = build_aa_matrix(lut);
    let gaps = make_gaps(cfg.gap_open, cfg.gap_extend);
    let ctx = AlignCtx {
        aa_mat: &aa_mat,
        lut,
        comp_lut,
        em: &em,
        gaps,
        q_pen: cfg.gap_open.max(0),
        e_pen: cfg.gap_extend.max(1),
        eff_block: cfg.k.max(cfg.block_size).max(32),
    };

    let n_units = units.len();
    let nt = num_threads();
    let n_tiles = (nt * 4).min(n_units).max(1);
    let tile_sz = n_units.div_ceil(n_tiles);

    let tile_outs: Vec<(Vec<EmittedMapping>, Vec<u32>)> =
        parallel_map_init(n_tiles, MapWorkerScratch::new, |ws, tile_id| {
            let lo = tile_id * tile_sz;
            let hi = (lo + tile_sz).min(n_units);
            if lo >= hi {
                return (Vec::new(), Vec::new());
            }
            let mut local_recs = Vec::with_capacity((hi - lo) * 2);
            let mut local_cigar = Vec::new();

            for &u in &units[lo..hi] {
                match u {
                    TemplateUnit::Single(qi, mate_u32) => {
                        let raw_q = unsafe { queries.seq_slice(qi) };
                        map_single_read(
                            qi,
                            raw_q,
                            &per_read_chains[qi],
                            &targets,
                            &cfg,
                            &ctx,
                            ws,
                            -1,
                            mate_bits(mate_u32),
                            &mut local_recs,
                            &mut local_cigar,
                        );
                    }
                    TemplateUnit::Paired(r1, r2, orient) => {
                        map_paired_template(
                            r1,
                            r2,
                            orient,
                            &queries,
                            &per_read_chains[r1],
                            &per_read_chains[r2],
                            &targets,
                            &cfg,
                            &ctx,
                            ins_mu,
                            ins_sigma,
                            ws,
                            &mut local_recs,
                            &mut local_cigar,
                        );
                    }
                }
            }
            (local_recs, local_cigar)
        });

    pack_mappings_out(tile_outs, cfg.run_align != 0 && cfg.emit_cigar != 0, out);
}
