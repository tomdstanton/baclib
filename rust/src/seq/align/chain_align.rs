//! Parallel anchor-chain base-level alignment (`bl_align_chains`) via `WFA2` gap bridge and `block-aligner` extensions.

use crate::seq::align::cigar::{
    OP_D, OP_EQ, OP_I, left_normalize_cigar_into, push_cigar_usize, step_len_usize, step_op,
};
use crate::seq::align::pairwise::{
    AlignScratch, BlAlignmentsResult, PairOutcome, block_ext_pair, block_global_pair,
    build_aa_matrix, make_gaps,
};
use crate::seq::align::score::{split_match_run_eqx, sum_pair_scores};
use crate::seq::align::wfa::wfa_align_with_em;
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::{num_threads, parallel_map_init};
use crate::soa::simd::{ExactMatchLut, reverse_complement_into};

#[derive(Copy, Clone)]
pub(crate) struct ChainAlnRec {
    pub q_idx: u32,
    pub t_idx: u32,
    pub score: i32,
    pub matches: i32,
    pub mismatches: i32,
    pub gaps: i32,
    pub mapq: u8,
    pub qs: i32,
    pub qe: i32,
    pub qst: i8,
    pub ts: i32,
    pub te: i32,
    pub tst: i8,
    pub cig_off: usize,
    pub cig_len: usize,
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_align_chains(
    queries: BlSeqsView,
    targets: BlSeqsView,
    n_chains: usize,
    chain_q_ptr: *const u32,
    chain_t_ptr: *const u32,
    chain_q_strands_ptr: *const i8,
    chain_t_strands_ptr: *const i8,
    chain_mapq_ptr: *const u8,
    chain_offs_ptr: *const i32,
    chain_lens_ptr: *const i32,
    anchor_q_pos_ptr: *const i32,
    anchor_t_pos_ptr: *const i32,
    anchor_spans_ptr: *const u16,
    n_total_anchors: usize,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    gap_open: i32,
    gap_extend: i32,
    k: i32,
    block_size: i32,
    z_drop: i32,
    emit_cigar_flag: u8,
    is_stranded_flag: u8,
    split_on_zdrop_flag: u8,
    out: *mut BlAlignmentsResult,
) {
    if out.is_null() {
        return;
    }
    if n_chains == 0 || lut_ptr.is_null() || comp_lut_ptr.is_null() {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    }

    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let em = ExactMatchLut::from_lut(lut);
    let aa_mat = build_aa_matrix(lut);
    let gaps = make_gaps(gap_open, gap_extend);
    let emit_cigar = emit_cigar_flag != 0;
    let is_stranded = is_stranded_flag != 0;
    let split_on_zdrop = split_on_zdrop_flag != 0;
    let eff_block = k.max(block_size).max(32);
    let q_pen = gap_open.max(0);
    let e_pen = gap_extend.max(1);

    let chain_q = unsafe { slice_or_empty(chain_q_ptr, n_chains) };
    let chain_t = unsafe { slice_or_empty(chain_t_ptr, n_chains) };
    let chain_qst = unsafe { slice_or_empty(chain_q_strands_ptr, n_chains) };
    let chain_tst = unsafe { slice_or_empty(chain_t_strands_ptr, n_chains) };
    let chain_mq = if !chain_mapq_ptr.is_null() {
        Some(unsafe { slice_or_empty(chain_mapq_ptr, n_chains) })
    } else {
        None
    };
    let chain_offs = unsafe { slice_or_empty(chain_offs_ptr, n_chains) };
    let chain_lens = unsafe { slice_or_empty(chain_lens_ptr, n_chains) };
    let anchor_qp = unsafe { slice_or_empty(anchor_q_pos_ptr, n_total_anchors) };
    let anchor_tp = unsafe { slice_or_empty(anchor_t_pos_ptr, n_total_anchors) };
    let anchor_sp = unsafe { slice_or_empty(anchor_spans_ptr, n_total_anchors) };

    let nt = num_threads();
    let n_tiles = (nt * 4).min(n_chains).max(1);
    let tile_size = n_chains.div_ceil(n_tiles);

    let tile_outs: Vec<(Vec<ChainAlnRec>, Vec<u32>)> = parallel_map_init(
        n_tiles,
        || {
            (
                AlignScratch::new(),
                Vec::<u32>::new(),
                Vec::<u32>::new(),
                Vec::<ChainAlnRec>::new(),
                Vec::<u32>::new(),
            )
        },
        |(sc, chain_cig, piece_cig, chain_segs, chain_cig_pool), tile_id| {
            let lo = tile_id * tile_size;
            let hi = (lo + tile_size).min(n_chains);
            if lo >= hi {
                return (Vec::new(), Vec::new());
            }
            let mut local_recs: Vec<ChainAlnRec> = Vec::with_capacity(hi - lo);
            let mut local_cigar: Vec<u32> = Vec::new();

            for c_idx in lo..hi {
                let q_id_u32 = chain_q.get(c_idx).copied().unwrap_or(u32::MAX);
                let t_id_u32 = chain_t.get(c_idx).copied().unwrap_or(u32::MAX);
                let q_id = q_id_u32 as usize;
                let t_id = t_id_u32 as usize;
                let q_st_raw = chain_qst.get(c_idx).copied().unwrap_or(0);
                let q_st_out = if is_stranded { q_st_raw } else { 0 };
                let t_st_out = if is_stranded {
                    chain_tst.get(c_idx).copied().unwrap_or(0)
                } else {
                    0
                };
                let base_mq = chain_mq.and_then(|m| m.get(c_idx).copied()).unwrap_or(60);
                let c_start_i = chain_offs.get(c_idx).copied().unwrap_or(-1);
                let c_len_i = chain_lens.get(c_idx).copied().unwrap_or(0);
                let anchor_cap = n_total_anchors
                    .min(anchor_qp.len())
                    .min(anchor_tp.len())
                    .min(anchor_sp.len());
                let valid_span = if c_start_i >= 0 && c_len_i > 0 {
                    let cs = c_start_i as usize;
                    let cl = c_len_i as usize;
                    cs.checked_add(cl)
                        .filter(|&ce| ce <= anchor_cap)
                        .map(|_| (cs, cl))
                } else {
                    None
                };
                let (Some((c_start, c_len)), Some(raw_seq1), Some(seq2)) = (
                    valid_span,
                    unsafe { queries.seq_slice_checked(q_id) },
                    unsafe { targets.seq_slice_checked(t_id) },
                ) else {
                    local_recs.push(ChainAlnRec {
                        q_idx: q_id_u32,
                        t_idx: t_id_u32,
                        score: 0,
                        matches: 0,
                        mismatches: 0,
                        gaps: 0,
                        mapq: 0,
                        qs: 0,
                        qe: 0,
                        qst: q_st_out,
                        ts: 0,
                        te: 0,
                        tst: t_st_out,
                        cig_off: 0,
                        cig_len: 0,
                    });
                    continue;
                };
                let len1 = raw_seq1.len();
                let len2 = seq2.len();

                if len1 == 0 || len2 == 0 {
                    local_recs.push(ChainAlnRec {
                        q_idx: q_id_u32,
                        t_idx: t_id_u32,
                        score: 0,
                        matches: 0,
                        mismatches: 0,
                        gaps: 0,
                        mapq: 0,
                        qs: 0,
                        qe: 0,
                        qst: q_st_out,
                        ts: 0,
                        te: 0,
                        tst: t_st_out,
                        cig_off: 0,
                        cig_len: 0,
                    });
                    continue;
                }

                let mut rc_tmp = core::mem::take(&mut sc.rc_seq);
                let seq1: &[u8] = if q_st_raw < 0 {
                    reverse_complement_into(raw_seq1, comp_lut, &mut rc_tmp);
                    &rc_tmp
                } else {
                    raw_seq1
                };

                chain_segs.clear();
                chain_cig_pool.clear();

                let q0 = (anchor_qp[c_start].max(0) as usize).min(len1);
                let t0 = (anchor_tp[c_start].max(0) as usize).min(len2);
                chain_cig.clear();
                let (
                    mut total_score,
                    mut total_matches,
                    mut total_mismatches,
                    mut total_gaps,
                    mut q_start,
                    mut t_start,
                ) = if q0 > 0 && t0 > 0 {
                    let lres = block_ext_pair(
                        &seq1[..q0],
                        &seq2[..t0],
                        true,
                        q0,
                        t0,
                        &aa_mat,
                        lut,
                        &em,
                        gaps,
                        eff_block,
                        z_drop,
                        emit_cigar,
                        chain_cig,
                        sc,
                    );
                    (
                        lres.score,
                        lres.matches,
                        lres.mismatches,
                        lres.gaps,
                        q0 as i32 - lres.qe,
                        t0 as i32 - lres.te,
                    )
                } else {
                    (0, 0, 0, 0, q0 as i32, t0 as i32)
                };

                let mut cur_q = q0;
                let mut cur_t = t0;

                for a_idx in c_start..c_start + c_len {
                    let a_q = (anchor_qp[a_idx].max(0) as usize).min(len1);
                    let a_t = (anchor_tp[a_idx].max(0) as usize).min(len2);
                    let a_span = (anchor_sp[a_idx] as usize).min(len1 - a_q).min(len2 - a_t);

                    if a_q > cur_q || a_t > cur_t {
                        let mut broke_mid_chain = false;
                        if a_q > cur_q && a_t > cur_t {
                            piece_cig.clear();
                            let dq = a_q - cur_q;
                            let dt = a_t - cur_t;
                            let sres = if dq.max(dt) > 256 && dq.abs_diff(dt) <= 32 {
                                let wres = wfa_align_with_em(
                                    &seq1[cur_q..a_q],
                                    &seq2[cur_t..a_t],
                                    lut,
                                    &em,
                                    q_pen,
                                    e_pen,
                                    eff_block,
                                    true,
                                    emit_cigar,
                                    piece_cig,
                                    &mut sc.wfa,
                                );
                                if wres.ok && (z_drop <= 0 || wres.mismatches * 5 <= z_drop) {
                                    PairOutcome {
                                        score: wres.score,
                                        matches: wres.matches,
                                        mismatches: wres.mismatches,
                                        gaps: wres.gaps,
                                        qs: 0,
                                        qe: dq as i32,
                                        ts: 0,
                                        te: dt as i32,
                                    }
                                } else {
                                    piece_cig.clear();
                                    block_global_pair(
                                        &seq1[cur_q..a_q],
                                        &seq2[cur_t..a_t],
                                        &aa_mat,
                                        lut,
                                        &em,
                                        gaps,
                                        eff_block,
                                        emit_cigar,
                                        piece_cig,
                                        sc,
                                    )
                                }
                            } else {
                                block_global_pair(
                                    &seq1[cur_q..a_q],
                                    &seq2[cur_t..a_t],
                                    &aa_mat,
                                    lut,
                                    &em,
                                    gaps,
                                    eff_block,
                                    emit_cigar,
                                    piece_cig,
                                    sc,
                                )
                            };

                            if z_drop > 0
                                && ((sres.score < -z_drop)
                                    || (total_score > z_drop && total_score + sres.score <= 0))
                            {
                                broke_mid_chain = true;
                            } else {
                                total_score += sres.score;
                                total_matches += sres.matches;
                                total_mismatches += sres.mismatches;
                                total_gaps += sres.gaps;
                                if emit_cigar {
                                    for &w in piece_cig.iter() {
                                        push_cigar_usize(chain_cig, step_len_usize(w), step_op(w));
                                    }
                                }
                                cur_q = a_q;
                                cur_t = a_t;
                            }
                        } else {
                            let is_ins = a_q > cur_q;
                            let gap_len = if is_ins { a_q - cur_q } else { a_t - cur_t };
                            let pen = q_pen + (gap_len as i32) * e_pen;
                            if z_drop > 0
                                && a_q >= cur_q
                                && a_t >= cur_t
                                && total_score > z_drop
                                && total_score - pen <= 0
                            {
                                broke_mid_chain = true;
                            } else {
                                total_gaps += gap_len as i32;
                                total_score -= pen;
                                if emit_cigar {
                                    push_cigar_usize(
                                        chain_cig,
                                        gap_len,
                                        if is_ins { OP_I } else { OP_D },
                                    );
                                }
                                cur_q = cur_q.max(a_q);
                                cur_t = cur_t.max(a_t);
                            }
                        }

                        if broke_mid_chain {
                            let (mut seg_qe, seg_te) = if cur_q < len1 && cur_t < len2 {
                                piece_cig.clear();
                                let rres = block_ext_pair(
                                    &seq1[cur_q..],
                                    &seq2[cur_t..],
                                    false,
                                    0,
                                    0,
                                    &aa_mat,
                                    lut,
                                    &em,
                                    gaps,
                                    eff_block,
                                    z_drop,
                                    emit_cigar,
                                    piece_cig,
                                    sc,
                                );
                                total_score += rres.score;
                                total_matches += rres.matches;
                                total_mismatches += rres.mismatches;
                                total_gaps += rres.gaps;
                                if emit_cigar {
                                    for &w in piece_cig.iter() {
                                        push_cigar_usize(chain_cig, step_len_usize(w), step_op(w));
                                    }
                                }
                                (cur_q as i32 + rres.qe, cur_t as i32 + rres.te)
                            } else {
                                (cur_q as i32, cur_t as i32)
                            };
                            if total_score > 0 && seg_qe > q_start && seg_te > t_start {
                                let mut f_qs = q_start;
                                if q_st_raw < 0 {
                                    f_qs = len1 as i32 - seg_qe;
                                    seg_qe = len1 as i32 - q_start;
                                }
                                let c_off = chain_cig_pool.len();
                                if emit_cigar {
                                    left_normalize_cigar_into(
                                        raw_seq1,
                                        f_qs as usize,
                                        seg_qe as usize,
                                        q_st_raw,
                                        seq2,
                                        t_start as usize,
                                        seg_te as usize,
                                        comp_lut,
                                        chain_cig,
                                        &mut sc.norm_stack,
                                        &mut sc.norm_cigar,
                                    );
                                    chain_cig_pool.extend_from_slice(&sc.norm_cigar);
                                }
                                chain_segs.push(ChainAlnRec {
                                    q_idx: q_id_u32,
                                    t_idx: t_id_u32,
                                    score: total_score,
                                    matches: total_matches,
                                    mismatches: total_mismatches,
                                    gaps: total_gaps,
                                    mapq: base_mq,
                                    qs: f_qs,
                                    qe: seg_qe,
                                    qst: q_st_out,
                                    ts: t_start,
                                    te: seg_te,
                                    tst: t_st_out,
                                    cig_off: c_off,
                                    cig_len: chain_cig_pool.len() - c_off,
                                });
                            }

                            chain_cig.clear();
                            if a_q > 0 && a_t > 0 {
                                let lres = block_ext_pair(
                                    &seq1[..a_q],
                                    &seq2[..a_t],
                                    true,
                                    a_q,
                                    a_t,
                                    &aa_mat,
                                    lut,
                                    &em,
                                    gaps,
                                    eff_block,
                                    z_drop,
                                    emit_cigar,
                                    chain_cig,
                                    sc,
                                );
                                total_score = lres.score;
                                total_matches = lres.matches;
                                total_mismatches = lres.mismatches;
                                total_gaps = lres.gaps;
                                q_start = a_q as i32 - lres.qe;
                                t_start = a_t as i32 - lres.te;
                            } else {
                                total_score = 0;
                                total_matches = 0;
                                total_mismatches = 0;
                                total_gaps = 0;
                                q_start = a_q as i32;
                                t_start = a_t as i32;
                            }
                            cur_q = a_q;
                            cur_t = a_t;
                        }
                    }

                    let end_q = a_q + a_span;
                    let end_t = a_t + a_span;
                    if end_q > cur_q && end_t > cur_t {
                        if (end_q - cur_q) == (end_t - cur_t) {
                            let qs_box = &seq1[cur_q..end_q];
                            let ts_box = &seq2[cur_t..end_t];
                            total_score += sum_pair_scores(qs_box, ts_box, lut);
                            split_match_run_eqx(qs_box, ts_box, &em, lut, |rlen, op| {
                                if op == OP_EQ {
                                    total_matches += rlen as i32;
                                } else {
                                    total_mismatches += rlen as i32;
                                }
                                if emit_cigar {
                                    push_cigar_usize(chain_cig, rlen, op);
                                }
                            });
                        } else {
                            piece_cig.clear();
                            let sres = block_global_pair(
                                &seq1[cur_q..end_q],
                                &seq2[cur_t..end_t],
                                &aa_mat,
                                lut,
                                &em,
                                gaps,
                                eff_block,
                                emit_cigar,
                                piece_cig,
                                sc,
                            );
                            total_score += sres.score;
                            total_matches += sres.matches;
                            total_mismatches += sres.mismatches;
                            total_gaps += sres.gaps;
                            if emit_cigar {
                                for &w in piece_cig.iter() {
                                    push_cigar_usize(chain_cig, step_len_usize(w), step_op(w));
                                }
                            }
                        }
                        cur_q = end_q;
                        cur_t = end_t;
                    }
                }

                let (mut q_end, t_end) = if cur_q < len1 && cur_t < len2 {
                    piece_cig.clear();
                    let rres = block_ext_pair(
                        &seq1[cur_q..],
                        &seq2[cur_t..],
                        false,
                        0,
                        0,
                        &aa_mat,
                        lut,
                        &em,
                        gaps,
                        eff_block,
                        z_drop,
                        emit_cigar,
                        piece_cig,
                        sc,
                    );
                    total_score += rres.score;
                    total_matches += rres.matches;
                    total_mismatches += rres.mismatches;
                    total_gaps += rres.gaps;
                    if emit_cigar {
                        for &w in piece_cig.iter() {
                            push_cigar_usize(chain_cig, step_len_usize(w), step_op(w));
                        }
                    }
                    (cur_q as i32 + rres.qe, cur_t as i32 + rres.te)
                } else {
                    (cur_q as i32, cur_t as i32)
                };

                if total_score > 0 && q_end > q_start && t_end > t_start {
                    if q_st_raw < 0 {
                        let old_qs = q_start;
                        q_start = len1 as i32 - q_end;
                        q_end = len1 as i32 - old_qs;
                    }
                    let c_off = chain_cig_pool.len();
                    if emit_cigar {
                        left_normalize_cigar_into(
                            raw_seq1,
                            q_start as usize,
                            q_end as usize,
                            q_st_raw,
                            seq2,
                            t_start as usize,
                            t_end as usize,
                            comp_lut,
                            chain_cig,
                            &mut sc.norm_stack,
                            &mut sc.norm_cigar,
                        );
                        chain_cig_pool.extend_from_slice(&sc.norm_cigar);
                    }
                    chain_segs.push(ChainAlnRec {
                        q_idx: q_id_u32,
                        t_idx: t_id_u32,
                        score: total_score,
                        matches: total_matches,
                        mismatches: total_mismatches,
                        gaps: total_gaps,
                        mapq: base_mq,
                        qs: q_start,
                        qe: q_end,
                        qst: q_st_out,
                        ts: t_start,
                        te: t_end,
                        tst: t_st_out,
                        cig_off: c_off,
                        cig_len: chain_cig_pool.len() - c_off,
                    });
                }

                sc.rc_seq = rc_tmp;

                if chain_segs.is_empty() {
                    local_recs.push(ChainAlnRec {
                        q_idx: q_id_u32,
                        t_idx: t_id_u32,
                        score: 0,
                        matches: 0,
                        mismatches: 0,
                        gaps: 0,
                        mapq: 0,
                        qs: 0,
                        qe: 0,
                        qst: q_st_out,
                        ts: 0,
                        te: 0,
                        tst: t_st_out,
                        cig_off: 0,
                        cig_len: 0,
                    });
                } else if !split_on_zdrop && chain_segs.len() > 1 {
                    let mut best_k = 0usize;
                    for k_i in 1..chain_segs.len() {
                        if chain_segs[k_i].score > chain_segs[best_k].score {
                            best_k = k_i;
                        }
                    }
                    let mut r = chain_segs[best_k];
                    if emit_cigar && r.cig_len > 0 {
                        let dst_off = local_cigar.len();
                        local_cigar
                            .extend_from_slice(&chain_cig_pool[r.cig_off..r.cig_off + r.cig_len]);
                        r.cig_off = dst_off;
                    }
                    local_recs.push(r);
                } else {
                    for &seg in chain_segs.iter() {
                        let mut r = seg;
                        if emit_cigar && r.cig_len > 0 {
                            let dst_off = local_cigar.len();
                            local_cigar.extend_from_slice(
                                &chain_cig_pool[r.cig_off..r.cig_off + r.cig_len],
                            );
                            r.cig_off = dst_off;
                        }
                        local_recs.push(r);
                    }
                }
            }

            (local_recs, local_cigar)
        },
    );

    pack_chain_records_out(tile_outs, emit_cigar, out);
}

pub(crate) fn pack_chain_records_out(
    tile_outs: Vec<(Vec<ChainAlnRec>, Vec<u32>)>,
    emit_cigar: bool,
    out: *mut BlAlignmentsResult,
) {
    let mut total_recs = 0usize;
    let mut total_ops = 0usize;
    for (recs, ops) in &tile_outs {
        total_recs += recs.len();
        total_ops += ops.len();
    }

    let mut out_q_idx = Vec::with_capacity(total_recs);
    let mut out_t_idx = Vec::with_capacity(total_recs);
    let mut out_scores = Vec::with_capacity(total_recs);
    let mut out_matches = Vec::with_capacity(total_recs);
    let mut out_mismatches = Vec::with_capacity(total_recs);
    let mut out_gaps = Vec::with_capacity(total_recs);
    let mut out_mapq = Vec::with_capacity(total_recs);
    let mut out_qs = Vec::with_capacity(total_recs);
    let mut out_qe = Vec::with_capacity(total_recs);
    let mut out_qst = Vec::with_capacity(total_recs);
    let mut out_ts = Vec::with_capacity(total_recs);
    let mut out_te = Vec::with_capacity(total_recs);
    let mut out_tst = Vec::with_capacity(total_recs);
    let mut cig_offs = Vec::with_capacity(total_recs);
    let mut cig_lens = Vec::with_capacity(total_recs);
    let mut all_ops = if emit_cigar {
        Vec::with_capacity(total_ops)
    } else {
        Vec::new()
    };

    for (recs, ops) in tile_outs {
        let base_op = all_ops.len();
        if emit_cigar && !ops.is_empty() {
            all_ops.extend_from_slice(&ops);
        }
        for r in recs {
            out_q_idx.push(r.q_idx);
            out_t_idx.push(r.t_idx);
            out_scores.push(r.score);
            out_matches.push(r.matches);
            out_mismatches.push(r.mismatches);
            out_gaps.push(r.gaps);
            out_mapq.push(r.mapq);
            out_qs.push(r.qs);
            out_qe.push(r.qe);
            out_qst.push(r.qst);
            out_ts.push(r.ts);
            out_te.push(r.te);
            out_tst.push(r.tst);
            if emit_cigar {
                cig_offs.push((base_op + r.cig_off) as i32);
                cig_lens.push(r.cig_len as i32);
            } else {
                cig_offs.push(0);
                cig_lens.push(0);
            }
        }
    }

    unsafe {
        *out = BlAlignmentsResult {
            n_pairs: total_recs,
            query_indices: BlBuf::from_vec(out_q_idx),
            target_indices: BlBuf::from_vec(out_t_idx),
            scores: BlBuf::from_vec(out_scores),
            matches: BlBuf::from_vec(out_matches),
            mismatches: BlBuf::from_vec(out_mismatches),
            gaps: BlBuf::from_vec(out_gaps),
            mapq: BlBuf::from_vec(out_mapq),
            query_intervals: crate::soa::buf::BlIntervalsResult::from_vecs(out_qs, out_qe, out_qst),
            target_intervals: crate::soa::buf::BlIntervalsResult::from_vecs(
                out_ts, out_te, out_tst,
            ),
            cigars: crate::soa::buf::BlCigarsResult {
                ops: if emit_cigar {
                    BlBuf::from_vec(all_ops)
                } else {
                    BlBuf::empty::<u32>()
                },
                offsets: BlBuf::from_vec(cig_offs),
                lengths: BlBuf::from_vec(cig_lens),
            },
        };
    }
}
