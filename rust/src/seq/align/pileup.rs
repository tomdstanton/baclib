//! Exact alignment pileup builder (`bl_pileup_build`) with paired-end overlap reconciliation,
//! posterior alignment weighting, and indel left-normalization.

use crate::soa::buf::{BlBuf, BlIntervalsView, BlRaggedView, BlSeqsView};
use crate::soa::pool::{SendMutPtr, parallel_map_init};

pub mod coverage;
pub(crate) mod extract;

pub use coverage::*;
pub use extract::{left_align_deletion, left_align_insertion};

use coverage::add_pair_diff_spans;
use extract::{AlnExtractCfg, AlnTargetBuckets, BaseObs, IndelObs, TemplateExtractScratch};

#[repr(C)]
pub struct BlPileupsResult {
    pub n_targets: usize,
    pub total_pos: usize,
    pub n_syms: usize,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
    pub counts_fwd: BlBuf,
    pub counts_rev: BlBuf,
    pub qual_sums: BlBuf,
    pub del_fwd: BlBuf,
    pub del_rev: BlBuf,
    pub span_depths: BlBuf,
    pub n_indels: usize,
    pub indel_target_indices: BlBuf,
    pub indel_positions: BlBuf,
    pub indel_ref_lengths: BlBuf,
    pub indel_alt_bytes: BlBuf,
    pub indel_offsets: BlBuf,
    pub indel_lengths: BlBuf,
    pub indel_counts_fwd: BlBuf,
    pub indel_counts_rev: BlBuf,
    pub indel_qual_sums: BlBuf,
}

impl BlPileupsResult {
    fn empty(n_targets: usize, n_syms: usize) -> Self {
        Self {
            n_targets,
            total_pos: 0,
            n_syms,
            offsets: BlBuf::from_vec(vec![0i32; n_targets]),
            lengths: BlBuf::from_vec(vec![0i32; n_targets]),
            counts_fwd: BlBuf::empty::<u32>(),
            counts_rev: BlBuf::empty::<u32>(),
            qual_sums: BlBuf::empty::<u32>(),
            del_fwd: BlBuf::empty::<u32>(),
            del_rev: BlBuf::empty::<u32>(),
            span_depths: BlBuf::empty::<u32>(),
            n_indels: 0,
            indel_target_indices: BlBuf::empty::<u32>(),
            indel_positions: BlBuf::empty::<i32>(),
            indel_ref_lengths: BlBuf::empty::<i32>(),
            indel_alt_bytes: BlBuf::empty::<u8>(),
            indel_offsets: BlBuf::empty::<i32>(),
            indel_lengths: BlBuf::empty::<i32>(),
            indel_counts_fwd: BlBuf::empty::<u32>(),
            indel_counts_rev: BlBuf::empty::<u32>(),
            indel_qual_sums: BlBuf::empty::<u32>(),
        }
    }
}

#[derive(Copy, Clone, Default)]
struct TargetIndelMeta {
    pos: i32,
    ref_len: i32,
    alt_off: u32,
    alt_len: u32,
    cnt_fwd: u32,
    cnt_rev: u32,
    qual_sum: u32,
}

#[derive(Default)]
struct TargetIndelsBatch {
    items: Vec<TargetIndelMeta>,
    alt_tape: Vec<u8>,
}

#[derive(Default)]
struct PileupWorkerScratch {
    extract: TemplateExtractScratch,
    raw_indels: Vec<IndelObs>,
    allele_tape: Vec<u8>,
    w_cf: Vec<f64>,
    w_cr: Vec<f64>,
    w_qs: Vec<f64>,
    w_df: Vec<f64>,
    w_dr: Vec<f64>,
    w_span_diff: Vec<f64>,
}

#[inline]
fn add_weighted_span_diff(diff: &mut [f64], s: usize, e: usize, w: f64) {
    if e > s && w > 0.0 {
        diff[s] += w;
        diff[e] -= w;
    }
}

#[inline]
fn push_indels_from(
    src: &[IndelObs],
    src_tape: &[u8],
    dst: &mut Vec<IndelObs>,
    dst_tape: &mut Vec<u8>,
) {
    for &ind in src {
        let mut copy = ind;
        if ind.alt_len > 0 {
            copy.alt_off = dst_tape.len() as u32;
            dst_tape.extend_from_slice(ind.alt_slice(src_tape));
        }
        dst.push(copy);
    }
}

#[inline]
fn accumulate_base_f64(
    obs: BaseObs,
    w: f64,
    n_syms: usize,
    cf: &mut [f64],
    cr: &mut [f64],
    qs: &mut [f64],
    df: &mut [f64],
    dr: &mut [f64],
) {
    let tp = obs.t_pos as usize;
    if obs.sym == 255 {
        if obs.is_rev {
            dr[tp] += w;
        } else {
            df[tp] += w;
        }
    } else {
        let cell = tp * n_syms + (obs.sym as usize);
        if obs.is_rev {
            cr[cell] += w;
        } else {
            cf[cell] += w;
        }
        qs[cell] += w * f64::from(obs.qual);
    }
}

#[inline]
pub(crate) fn reconcile_pair_bases<F>(
    bases1: &[BaseObs],
    w1: f64,
    bases2: &[BaseObs],
    w2: f64,
    min_baseq: u8,
    mut emit: F,
) where
    F: FnMut(BaseObs, f64),
{
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    let w_ov = w1.max(w2);
    while i1 < bases1.len() && i2 < bases2.len() {
        let o1 = bases1[i1];
        let o2 = bases2[i2];
        if o1.t_pos < o2.t_pos {
            emit(o1, w1);
            i1 += 1;
        } else if o2.t_pos < o1.t_pos {
            emit(o2, w2);
            i2 += 1;
        } else {
            i1 += 1;
            i2 += 1;
            if o1.sym == o2.sym {
                let merged = BaseObs {
                    t_pos: o1.t_pos,
                    sym: o1.sym,
                    qual: o1.qual.saturating_add(o2.qual).min(60),
                    raw_base: if o1.qual >= o2.qual {
                        o1.raw_base
                    } else {
                        o2.raw_base
                    },
                    is_rev: if o1.qual >= o2.qual {
                        o1.is_rev
                    } else {
                        o2.is_rev
                    },
                };
                emit(merged, w_ov);
            } else {
                let q_diff = o1.qual.abs_diff(o2.qual);
                let mut win = if o1.qual >= o2.qual { o1 } else { o2 };
                if win.sym == 255 || q_diff >= min_baseq {
                    win.qual = q_diff;
                    emit(win, w_ov);
                }
            }
        }
    }
    while i1 < bases1.len() {
        emit(bases1[i1], w1);
        i1 += 1;
    }
    while i2 < bases2.len() {
        emit(bases2[i2], w2);
        i2 += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pileup_build(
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
    min_mapq: u8,
    min_baseq: u8,
    min_pident: f64,
    edge_trim: usize,
    default_qual: u8,
    out: *mut BlPileupsResult,
) {
    if out.is_null() {
        return;
    }
    let n_targets = targets.n_seqs;
    if n_targets == 0 || n_syms == 0 || kmer_lut_ptr.is_null() || comp_lut_ptr.is_null() {
        unsafe {
            *out = BlPileupsResult::empty(n_targets, n_syms);
        }
        return;
    }

    let mut tgt_offsets = vec![0i32; n_targets];
    let mut tgt_lengths = vec![0i32; n_targets];
    let mut total_pos = 0usize;
    for t in 0..n_targets {
        let ln = unsafe { targets.seq_slice_checked(t) }.map_or(0, <[u8]>::len);
        tgt_offsets[t] = total_pos as i32;
        tgt_lengths[t] = ln as i32;
        total_pos += ln;
    }
    if total_pos == 0 {
        unsafe {
            *out = BlPileupsResult::empty(n_targets, n_syms);
        }
        return;
    }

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
                min_mapq,
                min_baseq,
                min_pident,
                edge_trim,
                default_qual,
            },
        )
    };

    let cell_len = total_pos * n_syms;
    let mut counts_fwd = vec![0u32; cell_len];
    let mut counts_rev = vec![0u32; cell_len];
    let mut qual_sums = vec![0u32; cell_len];
    let mut del_fwd = vec![0u32; total_pos];
    let mut del_rev = vec![0u32; total_pos];
    let mut span_depths = vec![0u32; total_pos];

    let p_cf = SendMutPtr(counts_fwd.as_mut_ptr());
    let p_cr = SendMutPtr(counts_rev.as_mut_ptr());
    let p_qs = SendMutPtr(qual_sums.as_mut_ptr());
    let p_df = SendMutPtr(del_fwd.as_mut_ptr());
    let p_dr = SendMutPtr(del_rev.as_mut_ptr());
    let p_sd = SendMutPtr(span_depths.as_mut_ptr());

    let all_indels = parallel_map_init(n_targets, PileupWorkerScratch::default, |sc, ti| {
        let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
        let t_len = t_seq.len();
        if t_len == 0 || !buckets.target_has_alns(ti) {
            return TargetIndelsBatch::default();
        }
        let base_pos = tgt_offsets[ti] as usize;
        let cf_t = unsafe {
            core::slice::from_raw_parts_mut(p_cf.ptr().add(base_pos * n_syms), t_len * n_syms)
        };
        let cr_t = unsafe {
            core::slice::from_raw_parts_mut(p_cr.ptr().add(base_pos * n_syms), t_len * n_syms)
        };
        let qs_t = unsafe {
            core::slice::from_raw_parts_mut(p_qs.ptr().add(base_pos * n_syms), t_len * n_syms)
        };
        let df_t = unsafe { core::slice::from_raw_parts_mut(p_df.ptr().add(base_pos), t_len) };
        let dr_t = unsafe { core::slice::from_raw_parts_mut(p_dr.ptr().add(base_pos), t_len) };
        let sd_t = unsafe { core::slice::from_raw_parts_mut(p_sd.ptr().add(base_pos), t_len) };

        sc.raw_indels.clear();
        sc.allele_tape.clear();
        let t_cells = t_len * n_syms;
        sc.w_cf.clear();
        sc.w_cf.resize(t_cells, 0.0);
        sc.w_cr.clear();
        sc.w_cr.resize(t_cells, 0.0);
        sc.w_qs.clear();
        sc.w_qs.resize(t_cells, 0.0);
        sc.w_df.clear();
        sc.w_df.resize(t_len, 0.0);
        sc.w_dr.clear();
        sc.w_dr.resize(t_len, 0.0);
        sc.w_span_diff.clear();
        sc.w_span_diff.resize(t_len + 1, 0.0);

        let w_cf = &mut sc.w_cf;
        let w_cr = &mut sc.w_cr;
        let w_qs = &mut sc.w_qs;
        let w_df = &mut sc.w_df;
        let w_dr = &mut sc.w_dr;
        let w_span_diff = &mut sc.w_span_diff;
        let raw_indels = &mut sc.raw_indels;
        let allele_tape = &mut sc.allele_tape;

        buckets.for_each_template(ti, t_seq, &mut sc.extract, |tpl| {
            push_indels_from(tpl.indels1, tpl.indel_tape, raw_indels, allele_tape);
            let i1 = tpl
                .meta1
                .and_then(|m| (m.te > m.ts + 1).then_some((m.ts + 1, m.te)));
            if let Some((_, w2, meta2, bases2, indels2)) = tpl.mate {
                push_indels_from(indels2, tpl.indel_tape, raw_indels, allele_tape);
                let i2 = meta2.and_then(|m| (m.te > m.ts + 1).then_some((m.ts + 1, m.te)));
                add_pair_diff_spans(i1, tpl.w1, 0.0, i2, w2, 0.0, |s, e, w, _| {
                    add_weighted_span_diff(w_span_diff, s, e, w);
                });
                reconcile_pair_bases(tpl.bases1, tpl.w1, bases2, w2, min_baseq, |obs, w| {
                    accumulate_base_f64(obs, w, n_syms, w_cf, w_cr, w_qs, w_df, w_dr);
                });
            } else {
                if let Some((s, e)) = i1 {
                    add_weighted_span_diff(w_span_diff, s, e, tpl.w1);
                }
                for &obs in tpl.bases1 {
                    accumulate_base_f64(obs, tpl.w1, n_syms, w_cf, w_cr, w_qs, w_df, w_dr);
                }
            }
        });

        for k in 0..t_cells {
            cf_t[k] = sc.w_cf[k].max(0.0).round() as u32;
            cr_t[k] = sc.w_cr[k].max(0.0).round() as u32;
            qs_t[k] = sc.w_qs[k].max(0.0).round() as u32;
        }
        let mut cov = 0.0f64;
        for p in 0..t_len {
            df_t[p] = sc.w_df[p].max(0.0).round() as u32;
            dr_t[p] = sc.w_dr[p].max(0.0).round() as u32;
            cov += sc.w_span_diff[p];
            sd_t[p] = cov.max(0.0).round() as u32;
        }

        if sc.raw_indels.is_empty() {
            return TargetIndelsBatch::default();
        }
        let tape = &sc.allele_tape[..];
        sc.raw_indels.sort_unstable_by(|a, b| {
            let pa = if a.pair_id >= 0 {
                (0u8, a.pair_id)
            } else {
                (1u8, a.aln_id as i32)
            };
            let pb = if b.pair_id >= 0 {
                (0u8, b.pair_id)
            } else {
                (1u8, b.aln_id as i32)
            };
            a.pos
                .cmp(&b.pos)
                .then_with(|| a.ref_len.cmp(&b.ref_len))
                .then_with(|| a.alt_slice(tape).cmp(b.alt_slice(tape)))
                .then_with(|| pa.cmp(&pb))
                .then_with(|| a.q_idx.cmp(&b.q_idx))
        });

        let mut batch = TargetIndelsBatch::default();
        let mut r_i = 0usize;
        while r_i < sc.raw_indels.len() {
            let first = sc.raw_indels[r_i];
            let first_alt = first.alt_slice(tape);
            let mut r_e = r_i + 1;
            while r_e < sc.raw_indels.len()
                && sc.raw_indels[r_e].pos == first.pos
                && sc.raw_indels[r_e].ref_len == first.ref_len
                && sc.raw_indels[r_e].alt_slice(tape) == first_alt
            {
                r_e += 1;
            }

            let mut w_fwd = 0.0f64;
            let mut w_rev = 0.0f64;
            let mut w_qs = 0.0f64;
            let mut m_i = r_i;
            while m_i < r_e {
                let cur = sc.raw_indels[m_i];
                if cur.pair_id >= 0
                    && m_i + 1 < r_e
                    && sc.raw_indels[m_i + 1].pair_id == cur.pair_id
                    && sc.raw_indels[m_i + 1].q_idx != cur.q_idx
                {
                    let mate = sc.raw_indels[m_i + 1];
                    let w_m = f64::from(cur.weight.max(mate.weight));
                    let q_m = cur.qual.saturating_add(mate.qual).min(60);
                    let rev_m = if cur.qual >= mate.qual {
                        cur.is_rev
                    } else {
                        mate.is_rev
                    };
                    if rev_m {
                        w_rev += w_m;
                    } else {
                        w_fwd += w_m;
                    }
                    w_qs += w_m * f64::from(q_m);
                    m_i += 2;
                } else {
                    let w_m = f64::from(cur.weight);
                    if cur.is_rev {
                        w_rev += w_m;
                    } else {
                        w_fwd += w_m;
                    }
                    w_qs += w_m * f64::from(cur.qual);
                    m_i += 1;
                }
            }
            let cnt_fwd = w_fwd.max(0.0).round() as u32;
            let cnt_rev = w_rev.max(0.0).round() as u32;
            if cnt_fwd + cnt_rev > 0 {
                let alt_off = batch.alt_tape.len() as u32;
                batch.alt_tape.extend_from_slice(first_alt);
                batch.items.push(TargetIndelMeta {
                    pos: first.pos as i32,
                    ref_len: first.ref_len as i32,
                    alt_off,
                    alt_len: first_alt.len() as u32,
                    cnt_fwd,
                    cnt_rev,
                    qual_sum: w_qs.max(0.0).round() as u32,
                });
            }
            r_i = r_e;
        }
        batch
    });

    let mut n_indels = 0usize;
    let mut tot_alt_bytes = 0usize;
    for b in &all_indels {
        n_indels += b.items.len();
        tot_alt_bytes += b.alt_tape.len();
    }

    let mut indel_t_idx = Vec::with_capacity(n_indels);
    let mut indel_pos = Vec::with_capacity(n_indels);
    let mut indel_rlen = Vec::with_capacity(n_indels);
    let mut indel_alt = Vec::with_capacity(tot_alt_bytes);
    let mut indel_offs = Vec::with_capacity(n_indels);
    let mut indel_lens = Vec::with_capacity(n_indels);
    let mut indel_cf = Vec::with_capacity(n_indels);
    let mut indel_cr = Vec::with_capacity(n_indels);
    let mut indel_qs = Vec::with_capacity(n_indels);

    for (ti, b) in all_indels.into_iter().enumerate() {
        let a_base = indel_alt.len() as i32;
        indel_alt.extend_from_slice(&b.alt_tape);
        for it in b.items {
            indel_t_idx.push(ti as u32);
            indel_pos.push(it.pos);
            indel_rlen.push(it.ref_len);
            indel_offs.push(a_base + (it.alt_off as i32));
            indel_lens.push(it.alt_len as i32);
            indel_cf.push(it.cnt_fwd);
            indel_cr.push(it.cnt_rev);
            indel_qs.push(it.qual_sum);
        }
    }

    unsafe {
        *out = BlPileupsResult {
            n_targets,
            total_pos,
            n_syms,
            offsets: BlBuf::from_vec(tgt_offsets),
            lengths: BlBuf::from_vec(tgt_lengths),
            counts_fwd: BlBuf::from_vec(counts_fwd),
            counts_rev: BlBuf::from_vec(counts_rev),
            qual_sums: BlBuf::from_vec(qual_sums),
            del_fwd: BlBuf::from_vec(del_fwd),
            del_rev: BlBuf::from_vec(del_rev),
            span_depths: BlBuf::from_vec(span_depths),
            n_indels,
            indel_target_indices: BlBuf::from_vec(indel_t_idx),
            indel_positions: BlBuf::from_vec(indel_pos),
            indel_ref_lengths: BlBuf::from_vec(indel_rlen),
            indel_alt_bytes: BlBuf::from_vec(indel_alt),
            indel_offsets: BlBuf::from_vec(indel_offs),
            indel_lengths: BlBuf::from_vec(indel_lens),
            indel_counts_fwd: BlBuf::from_vec(indel_cf),
            indel_counts_rev: BlBuf::from_vec(indel_cr),
            indel_qual_sums: BlBuf::from_vec(indel_qs),
        };
    }
}
