//! Prokaryotic weighted, overlap-deduplicated variant caller (`bl_variants_from_alignments`)
//! with `breseq` / Li (2011) Phred error-likelihood scoring and read-backed micro-haplotype phasing.

use crate::seq::align::pileup::coverage::add_pair_diff_spans;
use crate::seq::align::pileup::extract::{
    AlnExtractCfg, AlnTargetBuckets, BaseObs, IndelObs, TemplateExtractScratch,
};
use crate::seq::align::pileup::reconcile_pair_bases;
use crate::soa::buf::{BlAllelesResult, BlBuf, BlIntervalsView, BlRaggedView, BlSeqsView};
use crate::soa::pool::parallel_map_init;

mod phasing;

pub use crate::seq::csq::*;

use phasing::{
    CandAllele, TemplateSpan, TplVarObs, emit_phased_target_variants, score_prokaryotic_qual,
};

pub const VAR_MODE_HAPLOID: u8 = 0;
pub const VAR_MODE_CONTINUOUS: u8 = 1;

pub const VAR_PHASE_NONE: u8 = 0;
pub const VAR_PHASE_MICRO: u8 = 1;
pub const VAR_PHASE_ALIGNMENT: u8 = 2;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlVariantCallCfg {
    pub prior: f64,
    pub min_pident: f64,
    pub min_qual: f64,
    pub min_alt_count: f64,
    pub min_af: f64,
    pub edge_trim: usize,
    pub phase_window: i32,
    pub min_mapq: u8,
    pub min_baseq: u8,
    pub default_qual: u8,
    pub mode: u8,
    pub phasing: u8,
}

#[repr(C)]
pub struct BlVariantsResult {
    pub n_variants: usize,
    pub seq_indices: BlBuf,
    pub positions: BlBuf,
    pub refs: BlAllelesResult,
    pub alts: BlAllelesResult,
    pub qualities: BlBuf,
    pub frequencies: BlBuf,
    pub depths: BlBuf,
    pub alt_depths: BlBuf,
    pub haplotype_ids: BlBuf,
}

impl BlVariantsResult {
    const fn empty() -> Self {
        Self {
            n_variants: 0,
            seq_indices: BlBuf::empty::<u32>(),
            positions: BlBuf::empty::<i32>(),
            refs: BlAllelesResult::empty(),
            alts: BlAllelesResult::empty(),
            qualities: BlBuf::empty::<f32>(),
            frequencies: BlBuf::empty::<f32>(),
            depths: BlBuf::empty::<u32>(),
            alt_depths: BlBuf::empty::<u32>(),
            haplotype_ids: BlBuf::empty::<i32>(),
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct TargetVarMeta {
    pub pos: i32,
    pub ref_off: u32,
    pub ref_len: u32,
    pub alt_off: u32,
    pub alt_len: u32,
    pub qual: f32,
    pub freq: f32,
    pub depth: u32,
    pub alt_depth: u32,
    pub hap_id: i32,
}

#[derive(Default)]
pub(crate) struct TargetVarsBatch {
    pub vars: Vec<TargetVarMeta>,
    pub ref_tape: Vec<u8>,
    pub alt_tape: Vec<u8>,
    pub n_haps: i32,
}

#[derive(Default)]
struct VarWorkerScratch {
    extract: TemplateExtractScratch,
    diff_w: Vec<f64>,
    diff_wq: Vec<f64>,
    cov_w: Vec<f64>,
    cov_wq: Vec<f64>,
    templates: Vec<TemplateSpan>,
    raw: Vec<TplVarObs>,
    allele_tape: Vec<u8>,
}

#[inline]
fn add_cov_interval(diff_w: &mut [f64], diff_wq: &mut [f64], s: usize, e: usize, w: f64, q: f64) {
    if e > s && w > 0.0 {
        diff_w[s] += w;
        diff_w[e] -= w;
        let wq = w * q;
        diff_wq[s] += wq;
        diff_wq[e] -= wq;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_snp_if_mismatch(
    obs: BaseObs,
    w: f64,
    tpl_id: u32,
    t_seq: &[u8],
    kmer_lut: &[u8; 256],
    n_syms: usize,
    raw: &mut Vec<TplVarObs>,
    allele_tape: &mut Vec<u8>,
) {
    if obs.sym == 255 || (obs.sym as usize) >= n_syms {
        return;
    }
    let tp = obs.t_pos as usize;
    if tp >= t_seq.len() {
        return;
    }
    let ts_s = kmer_lut[t_seq[tp] as usize];
    if (ts_s as usize) < n_syms && obs.sym != ts_s {
        let alt_off = allele_tape.len() as u32;
        allele_tape.push(obs.raw_base);
        raw.push(TplVarObs {
            pos: tp as i32,
            ref_len: 1,
            alt_off,
            alt_len: 1,
            qual: obs.qual,
            weight: w as f32,
            tpl_id,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn reconcile_pair_indels(
    indels1: &[IndelObs],
    w1: f32,
    indels2: &[IndelObs],
    w2: f32,
    indel_tape: &[u8],
    tpl_id: u32,
    raw: &mut Vec<TplVarObs>,
    allele_tape: &mut Vec<u8>,
) {
    let mut used2 = vec![false; indels2.len()];
    for o1 in indels1 {
        let a1 = o1.alt_slice(indel_tape);
        let mut merged_q = o1.qual;
        let mut merged_w = w1;
        for (j, o2) in indels2.iter().enumerate() {
            if !used2[j]
                && o2.pos == o1.pos
                && o2.ref_len == o1.ref_len
                && o2.alt_slice(indel_tape) == a1
            {
                used2[j] = true;
                merged_q = merged_q.saturating_add(o2.qual).min(60);
                merged_w = merged_w.max(w2);
                break;
            }
        }
        let alt_off = allele_tape.len() as u32;
        allele_tape.extend_from_slice(a1);
        raw.push(TplVarObs {
            pos: o1.pos as i32,
            ref_len: o1.ref_len as i32,
            alt_off,
            alt_len: a1.len() as u32,
            qual: merged_q,
            weight: merged_w,
            tpl_id,
        });
    }
    for (j, o2) in indels2.iter().enumerate() {
        if used2[j] {
            continue;
        }
        let a2 = o2.alt_slice(indel_tape);
        let alt_off = allele_tape.len() as u32;
        allele_tape.extend_from_slice(a2);
        raw.push(TplVarObs {
            pos: o2.pos as i32,
            ref_len: o2.ref_len as i32,
            alt_off,
            alt_len: a2.len() as u32,
            qual: o2.qual,
            weight: w2,
            tpl_id,
        });
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_variants_from_alignments(
    queries: BlSeqsView,
    quals_ptr: *const u8,
    quals_len: usize,
    targets: BlSeqsView,
    cigars: BlRaggedView,
    q_idx_ptr: *const u32,
    t_idx_ptr: *const u32,
    q_intervals: BlIntervalsView,
    t_intervals: BlIntervalsView,
    pair_ids_ptr: *const i32,
    mapq_ptr: *const u8,
    weights_ptr: *const f32,
    kmer_lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    n_syms: usize,
    cfg_ptr: *const BlVariantCallCfg,
    out: *mut BlVariantsResult,
) {
    if out.is_null() {
        return;
    }
    let n_targets = targets.n_seqs;
    let n_aln = cigars.n_records;
    if n_targets == 0
        || n_aln == 0
        || n_syms == 0
        || kmer_lut_ptr.is_null()
        || comp_lut_ptr.is_null()
        || cfg_ptr.is_null()
    {
        unsafe { *out = BlVariantsResult::empty() };
        return;
    }

    let cfg = unsafe { *cfg_ptr };
    let buckets = unsafe {
        AlnTargetBuckets::prepare(
            queries,
            quals_ptr,
            quals_len,
            n_targets,
            cigars,
            q_idx_ptr,
            t_idx_ptr,
            q_intervals,
            t_intervals,
            pair_ids_ptr,
            mapq_ptr,
            weights_ptr,
            kmer_lut_ptr,
            comp_lut_ptr,
            n_syms,
            AlnExtractCfg {
                min_mapq: cfg.min_mapq,
                min_baseq: cfg.min_baseq,
                min_pident: cfg.min_pident,
                edge_trim: cfg.edge_trim,
                default_qual: cfg.default_qual,
            },
        )
    };
    let kmer_lut = buckets.kmer_lut;

    let all_vars = parallel_map_init(n_targets, VarWorkerScratch::default, |sc, ti| {
        let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
        let t_len = t_seq.len();
        if t_len == 0 || !buckets.target_has_alns(ti) {
            return TargetVarsBatch::default();
        }

        sc.diff_w.clear();
        sc.diff_w.resize(t_len + 1, 0.0);
        sc.diff_wq.clear();
        sc.diff_wq.resize(t_len + 1, 0.0);
        sc.templates.clear();
        sc.raw.clear();
        sc.allele_tape.clear();

        let diff_w = &mut sc.diff_w;
        let diff_wq = &mut sc.diff_wq;
        let templates = &mut sc.templates;
        let raw = &mut sc.raw;
        let allele_tape = &mut sc.allele_tape;

        buckets.for_each_template(ti, t_seq, &mut sc.extract, |tpl| {
            if let Some((a2, w2, meta2, bases2, indels2)) = tpl.mate {
                if tpl.meta1.is_none() && meta2.is_none() {
                    return;
                }
                let tpl_id = templates.len() as u32;
                let (s1, e1, q1) = tpl.meta1.map_or((0, 0, 0.0), |m| {
                    (m.cov_ts, m.cov_te, f64::from(m.mean_qual))
                });
                let (s2, e2, q2) = meta2.map_or((0, 0, 0.0), |m| {
                    (m.cov_ts, m.cov_te, f64::from(m.mean_qual))
                });
                templates.push(TemplateSpan {
                    primary_aln_id: tpl.a1.min(a2) as i32,
                    s1: s1 as i32,
                    e1: e1 as i32,
                    s2: s2 as i32,
                    e2: e2 as i32,
                });
                add_pair_diff_spans(
                    (e1 > s1).then_some((s1, e1)),
                    tpl.w1,
                    q1,
                    (e2 > s2).then_some((s2, e2)),
                    w2,
                    q2,
                    |s, e, w, q| add_cov_interval(diff_w, diff_wq, s, e, w, q),
                );
                reconcile_pair_bases(tpl.bases1, tpl.w1, bases2, w2, cfg.min_baseq, |obs, w| {
                    emit_snp_if_mismatch(obs, w, tpl_id, t_seq, kmer_lut, n_syms, raw, allele_tape);
                });
                reconcile_pair_indels(
                    tpl.indels1,
                    tpl.w1 as f32,
                    indels2,
                    w2 as f32,
                    tpl.indel_tape,
                    tpl_id,
                    raw,
                    allele_tape,
                );
            } else {
                let Some(m1) = tpl.meta1 else {
                    return;
                };
                let tpl_id = templates.len() as u32;
                templates.push(TemplateSpan {
                    primary_aln_id: tpl.a1 as i32,
                    s1: m1.cov_ts as i32,
                    e1: m1.cov_te as i32,
                    s2: 0,
                    e2: 0,
                });
                add_cov_interval(
                    diff_w,
                    diff_wq,
                    m1.cov_ts,
                    m1.cov_te,
                    tpl.w1,
                    f64::from(m1.mean_qual),
                );
                for &obs in tpl.bases1 {
                    emit_snp_if_mismatch(
                        obs,
                        tpl.w1,
                        tpl_id,
                        t_seq,
                        kmer_lut,
                        n_syms,
                        raw,
                        allele_tape,
                    );
                }
                for o1 in tpl.indels1 {
                    let a1_s = o1.alt_slice(tpl.indel_tape);
                    let alt_off = allele_tape.len() as u32;
                    allele_tape.extend_from_slice(a1_s);
                    raw.push(TplVarObs {
                        pos: o1.pos as i32,
                        ref_len: o1.ref_len as i32,
                        alt_off,
                        alt_len: a1_s.len() as u32,
                        qual: o1.qual,
                        weight: tpl.w1 as f32,
                        tpl_id,
                    });
                }
            }
        });

        if sc.raw.is_empty() {
            return TargetVarsBatch::default();
        }
        sc.cov_w.clear();
        sc.cov_w.resize(t_len, 0.0);
        sc.cov_wq.clear();
        sc.cov_wq.resize(t_len, 0.0);
        let mut run_w = 0.0f64;
        let mut run_wq = 0.0f64;
        for p in 0..t_len {
            run_w += sc.diff_w[p];
            run_wq += sc.diff_wq[p];
            sc.cov_w[p] = run_w.max(0.0);
            sc.cov_wq[p] = run_wq.max(0.0);
        }

        let tape = &sc.allele_tape[..];
        sc.raw.sort_unstable_by(|a, b| {
            a.pos
                .cmp(&b.pos)
                .then_with(|| a.ref_len.cmp(&b.ref_len))
                .then_with(|| a.alt_slice(tape).cmp(b.alt_slice(tape)))
                .then_with(|| a.tpl_id.cmp(&b.tpl_id))
        });

        let mut cands: Vec<CandAllele> = Vec::new();
        let mut i = 0usize;
        while i < sc.raw.len() {
            let first = sc.raw[i];
            let first_alt = first.alt_slice(tape);
            let mut j = i + 1;
            let mut w_by_q = [0.0f64; 61];
            let mut w_alt = f64::from(first.weight);
            w_by_q[usize::from(first.qual.min(60))] += f64::from(first.weight);
            while j < sc.raw.len()
                && sc.raw[j].pos == first.pos
                && sc.raw[j].ref_len == first.ref_len
                && sc.raw[j].alt_slice(tape) == first_alt
            {
                let w = f64::from(sc.raw[j].weight);
                w_alt += w;
                w_by_q[usize::from(sc.raw[j].qual.min(60))] += w;
                j += 1;
            }
            let pos_u = (first.pos.max(0) as usize).min(t_len.saturating_sub(1));
            let w_tot = sc.cov_w[pos_u].max(w_alt).max(1e-12);
            let wq_tot = sc.cov_wq[pos_u];
            let af = (w_alt / w_tot).clamp(0.0, 1.0);
            let is_sub = first.ref_len == 1 && first.alt_len == 1;
            let qual = score_prokaryotic_qual(
                &w_by_q,
                w_tot,
                wq_tot,
                is_sub,
                cfg.mode,
                cfg.prior,
                cfg.default_qual,
            );
            if w_alt + 1e-9 >= cfg.min_alt_count
                && af + 1e-12 >= cfg.min_af
                && f64::from(qual) + 1e-9 >= cfg.min_qual
            {
                cands.push(CandAllele {
                    pos: first.pos,
                    ref_len: first.ref_len,
                    alt_off: first.alt_off,
                    alt_len: first.alt_len,
                    w_alt,
                    w_tot,
                    wq_tot,
                    qual,
                    af: af as f32,
                    obs_start: i,
                    obs_end: j,
                });
            }
            i = j;
        }

        emit_phased_target_variants(&cands, &sc.raw, &sc.templates, t_seq, tape, &cfg)
    });

    let mut n_variants = 0usize;
    let mut tot_ref = 0usize;
    let mut tot_alt = 0usize;
    for b in &all_vars {
        n_variants += b.vars.len();
        tot_ref += b.ref_tape.len();
        tot_alt += b.alt_tape.len();
    }
    if n_variants == 0 {
        unsafe { *out = BlVariantsResult::empty() };
        return;
    }

    let mut seq_indices = Vec::with_capacity(n_variants);
    let mut positions = Vec::with_capacity(n_variants);
    let mut ref_bytes = Vec::with_capacity(tot_ref);
    let mut ref_offsets = Vec::with_capacity(n_variants);
    let mut ref_lengths = Vec::with_capacity(n_variants);
    let mut alt_bytes = Vec::with_capacity(tot_alt);
    let mut alt_offsets = Vec::with_capacity(n_variants);
    let mut alt_lengths = Vec::with_capacity(n_variants);
    let mut qualities = Vec::with_capacity(n_variants);
    let mut frequencies = Vec::with_capacity(n_variants);
    let mut depths = Vec::with_capacity(n_variants);
    let mut alt_depths = Vec::with_capacity(n_variants);
    let mut haplotype_ids = Vec::with_capacity(n_variants);

    let shift_haps = cfg.phasing == VAR_PHASE_MICRO;
    let mut global_hap_off = 0i32;
    for (ti, b) in all_vars.into_iter().enumerate() {
        let r_base = ref_bytes.len() as i32;
        ref_bytes.extend_from_slice(&b.ref_tape);
        let a_base = alt_bytes.len() as i32;
        alt_bytes.extend_from_slice(&b.alt_tape);
        for it in b.vars {
            seq_indices.push(ti as u32);
            positions.push(it.pos);
            ref_offsets.push(r_base + (it.ref_off as i32));
            ref_lengths.push(it.ref_len as i32);
            alt_offsets.push(a_base + (it.alt_off as i32));
            alt_lengths.push(it.alt_len as i32);
            qualities.push(it.qual);
            frequencies.push(it.freq);
            depths.push(it.depth);
            alt_depths.push(it.alt_depth);
            let hid = if shift_haps && it.hap_id >= 0 {
                it.hap_id + global_hap_off
            } else {
                it.hap_id
            };
            haplotype_ids.push(hid);
        }
        if shift_haps {
            global_hap_off += b.n_haps;
        }
    }

    unsafe {
        *out = BlVariantsResult {
            n_variants,
            seq_indices: BlBuf::from_vec(seq_indices),
            positions: BlBuf::from_vec(positions),
            refs: BlAllelesResult::from_vecs(ref_bytes, ref_offsets, ref_lengths),
            alts: BlAllelesResult::from_vecs(alt_bytes, alt_offsets, alt_lengths),
            qualities: BlBuf::from_vec(qualities),
            frequencies: BlBuf::from_vec(frequencies),
            depths: BlBuf::from_vec(depths),
            alt_depths: BlBuf::from_vec(alt_depths),
            haplotype_ids: BlBuf::from_vec(haplotype_ids),
        };
    }
}
