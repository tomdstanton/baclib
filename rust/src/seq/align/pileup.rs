//! Exact alignment pileup builder (`bl_pileup_build`) with paired-end overlap reconciliation and indel left-normalization.

use crate::seq::align::cigar::{
    OP_D, OP_EQ, OP_I, OP_M, OP_N, OP_S, OP_X, cigar_span, step_len_usize, step_op,
};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_map_init};
use crate::soa::simd::{reverse_bytes_simd, reverse_complement_slice};

pub mod consensus;

pub use consensus::*;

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

/// Canonical left-alignment (`vt normalize` / Tan et al., 2015) for a 0-based deletion.
#[inline]
pub fn left_align_deletion(t_seq: &[u8], mut pos: usize, del_len: usize) -> usize {
    if del_len == 0 || pos + del_len > t_seq.len() {
        return pos;
    }
    while pos > 0 && t_seq[pos - 1].eq_ignore_ascii_case(&t_seq[pos + del_len - 1]) {
        pos -= 1;
    }
    pos
}

/// Canonical left-alignment for a 0-based insertion `""` -> `alt` before `t_seq[pos]`.
#[inline]
pub fn left_align_insertion(t_seq: &[u8], mut pos: usize, alt: &mut [u8]) -> usize {
    let m = alt.len();
    if m == 0 || pos > t_seq.len() {
        return pos;
    }
    while pos > 0 && t_seq[pos - 1].eq_ignore_ascii_case(&alt[m - 1]) {
        let up = t_seq[pos - 1].to_ascii_uppercase();
        alt.copy_within(0..m - 1, 1);
        alt[0] = up;
        pos -= 1;
    }
    pos
}

#[derive(Copy, Clone)]
struct BaseObs {
    t_pos: u32,
    sym: u8,
    qual: u8,
    is_rev: bool,
}

#[derive(Copy, Clone)]
struct IndelObs {
    pos: u32,
    ref_len: u32,
    alt_off: u32,
    alt_len: u32,
    qual: u8,
    is_rev: bool,
    pair_id: i32,
}

impl IndelObs {
    #[inline(always)]
    fn alt_slice<'a>(&self, tape: &'a [u8]) -> &'a [u8] {
        let s = self.alt_off as usize;
        let e = s + (self.alt_len as usize);
        &tape[s..e]
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_alignment_obs(
    q_seq: &[u8],
    q_quals: Option<&[u8]>,
    t_seq: &[u8],
    ops: &[u32],
    qs: usize,
    qe: usize,
    qst: i8,
    ts: usize,
    te: usize,
    pair_id: i32,
    aln_mapq: u8,
    kmer_lut: &[u8; 256],
    comp_lut: &[u8; 256],
    n_syms: usize,
    min_baseq: u8,
    min_pident: f64,
    edge_trim: usize,
    default_qual: u8,
    q_ori_buf: &mut Vec<u8>,
    q_qual_buf: &mut Vec<u8>,
    out_bases: &mut Vec<BaseObs>,
    out_indels: &mut Vec<IndelObs>,
    allele_tape: &mut Vec<u8>,
) -> Option<(usize, usize)> {
    let t_len = t_seq.len();
    if qe <= qs || te <= ts || qe > q_seq.len() || te > t_len {
        return None;
    }
    let q_span = qe - qs;
    let is_rev = qst < 0;

    q_ori_buf.resize(q_span, 0);
    if is_rev {
        reverse_complement_slice(&q_seq[qs..qe], &mut q_ori_buf[..q_span], comp_lut);
    } else {
        q_ori_buf[..q_span].copy_from_slice(&q_seq[qs..qe]);
    }

    let def_q = default_qual.min(60);
    if let Some(qq) = q_quals
        && qe <= qq.len()
    {
        q_qual_buf.resize(q_span, 0);
        if is_rev {
            reverse_bytes_simd(&qq[qs..qe], &mut q_qual_buf[..q_span]);
        } else {
            q_qual_buf[..q_span].copy_from_slice(&qq[qs..qe]);
        }
        for q in &mut q_qual_buf[..q_span] {
            *q = (*q).min(60);
        }
    } else {
        q_qual_buf.clear();
        q_qual_buf.resize(q_span, def_q);
    }

    let mut q_cur = 0usize;
    let mut t_cur = ts;
    let mut matches = 0usize;
    let mut mismatches = 0usize;
    let mut indel_bases = 0usize;

    for &w in ops {
        let ln = step_len_usize(w);
        let op_c = step_op(w);
        if ln == 0 {
            continue;
        }
        match op_c {
            OP_M | OP_EQ | OP_X => {
                let steps = ln
                    .min(q_span.saturating_sub(q_cur))
                    .min(te.saturating_sub(t_cur));
                for r in 0..steps {
                    let qs_s = kmer_lut[q_ori_buf[q_cur + r] as usize];
                    let ts_s = kmer_lut[t_seq[t_cur + r] as usize];
                    if (qs_s as usize) < n_syms && qs_s == ts_s {
                        matches += 1;
                    } else {
                        mismatches += 1;
                    }
                }
                q_cur += ln;
                t_cur += ln;
            }
            OP_D => {
                indel_bases += ln.min(te.saturating_sub(t_cur));
                t_cur += ln;
            }
            OP_I => {
                indel_bases += ln.min(q_span.saturating_sub(q_cur));
                q_cur += ln;
            }
            OP_S => q_cur += ln,
            OP_N => t_cur += ln,
            _ => {}
        }
    }

    let total_cols = matches + mismatches + indel_bases;
    if total_cols == 0 {
        return None;
    }
    let pident_pct = (matches as f64) * 100.0 / (total_cols as f64);
    if pident_pct < min_pident {
        return None;
    }

    let mq_cap = if aln_mapq < 255 { aln_mapq } else { 60 };
    q_cur = 0;
    t_cur = ts;
    for &w in ops {
        let ln = step_len_usize(w);
        let op_c = step_op(w);
        if ln == 0 {
            continue;
        }
        match op_c {
            OP_M | OP_EQ | OP_X => {
                let steps = ln
                    .min(q_span.saturating_sub(q_cur))
                    .min(te.saturating_sub(t_cur));
                for r in 0..steps {
                    let qp = q_cur + r;
                    let tp = t_cur + r;
                    let ed = qp.min(q_span - 1 - qp);
                    if ed < edge_trim {
                        continue;
                    }
                    let q_eff = q_qual_buf[qp];
                    if q_eff < min_baseq {
                        continue;
                    }
                    let sym = kmer_lut[q_ori_buf[qp] as usize];
                    if (sym as usize) >= n_syms {
                        continue;
                    }
                    out_bases.push(BaseObs {
                        t_pos: tp as u32,
                        sym,
                        qual: q_eff.min(mq_cap),
                        is_rev,
                    });
                }
                q_cur += ln;
                t_cur += ln;
            }
            OP_D => {
                let steps = ln.min(te.saturating_sub(t_cur));
                let ed = q_cur.min(q_span.saturating_sub(q_cur));
                for r in 0..steps {
                    out_bases.push(BaseObs {
                        t_pos: (t_cur + r) as u32,
                        sym: 255,
                        qual: default_qual.min(mq_cap),
                        is_rev,
                    });
                }
                if steps > 0 && t_cur > ts && (t_cur + steps) < te && ed >= edge_trim {
                    let q_flank = if q_cur > 0 && q_cur < q_span {
                        q_qual_buf[q_cur - 1].min(q_qual_buf[q_cur])
                    } else {
                        default_qual
                    };
                    if q_flank >= min_baseq {
                        let norm_pos = left_align_deletion(t_seq, t_cur, steps);
                        out_indels.push(IndelObs {
                            pos: norm_pos as u32,
                            ref_len: steps as u32,
                            alt_off: 0,
                            alt_len: 0,
                            qual: q_flank.min(mq_cap),
                            is_rev,
                            pair_id,
                        });
                    }
                }
                t_cur += ln;
            }
            OP_I => {
                let steps = ln.min(q_span.saturating_sub(q_cur));
                let ed = q_cur.min(q_span.saturating_sub(q_cur + steps));
                if steps > 0 && t_cur > ts && t_cur < te && ed >= edge_trim {
                    let mut q_sum = 0u32;
                    for r in 0..steps {
                        q_sum += u32::from(q_qual_buf[q_cur + r]);
                    }
                    let q_mean = (q_sum / (steps as u32)) as u8;
                    if q_mean >= min_baseq {
                        let alt_off = allele_tape.len();
                        allele_tape.reserve(steps);
                        for r in 0..steps {
                            allele_tape.push(q_ori_buf[q_cur + r].to_ascii_uppercase());
                        }
                        let norm_pos = left_align_insertion(
                            t_seq,
                            t_cur,
                            &mut allele_tape[alt_off..alt_off + steps],
                        );
                        out_indels.push(IndelObs {
                            pos: norm_pos as u32,
                            ref_len: 0,
                            alt_off: alt_off as u32,
                            alt_len: steps as u32,
                            qual: q_mean.min(mq_cap),
                            is_rev,
                            pair_id,
                        });
                    }
                }
                q_cur += ln;
            }
            OP_S => q_cur += ln,
            OP_N => t_cur += ln,
            _ => {}
        }
    }

    Some((ts, te))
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
    q_ori_buf: Vec<u8>,
    q_qual_buf: Vec<u8>,
    bases1: Vec<BaseObs>,
    bases2: Vec<BaseObs>,
    raw_indels: Vec<IndelObs>,
    allele_tape: Vec<u8>,
    span_diff: Vec<i32>,
    aln_order: Vec<u32>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pileup_build(
    queries: BlSeqsView,
    quals_ptr: *const u8,
    quals_len: usize,
    targets: BlSeqsView,
    cigar_ops_ptr: *const u32,
    cigar_ops_len: usize,
    cigar_offs_ptr: *const i32,
    cigar_lens_ptr: *const i32,
    n_aln: usize,
    q_idx_ptr: *const u32,
    t_idx_ptr: *const u32,
    q_starts_ptr: *const i32,
    q_ends_ptr: *const i32,
    q_strands_ptr: *const i8,
    t_starts_ptr: *const i32,
    t_ends_ptr: *const i32,
    pair_ids_ptr: *const i32,
    has_pair_ids: u8,
    mapq_ptr: *const u8,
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

    let kmer_lut: &[u8; 256] = unsafe { &*(kmer_lut_ptr as *const [u8; 256]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let quals_all = if !quals_ptr.is_null() && quals_len == queries.seqs_len && quals_len > 0 {
        Some(unsafe { slice_or_empty(quals_ptr, quals_len) })
    } else {
        None
    };

    let ops = unsafe { slice_or_empty(cigar_ops_ptr, cigar_ops_len) };
    let c_offs = unsafe { slice_or_empty(cigar_offs_ptr, n_aln) };
    let c_lens = unsafe { slice_or_empty(cigar_lens_ptr, n_aln) };
    let q_idx = unsafe { slice_or_empty(q_idx_ptr, n_aln) };
    let t_idx = unsafe { slice_or_empty(t_idx_ptr, n_aln) };
    let q_starts = unsafe { slice_or_empty(q_starts_ptr, n_aln) };
    let q_ends = unsafe { slice_or_empty(q_ends_ptr, n_aln) };
    let q_strands = unsafe { slice_or_empty(q_strands_ptr, n_aln) };
    let t_starts = unsafe { slice_or_empty(t_starts_ptr, n_aln) };
    let t_ends = unsafe { slice_or_empty(t_ends_ptr, n_aln) };
    let pair_ids = if has_pair_ids != 0 && !pair_ids_ptr.is_null() {
        Some(unsafe { slice_or_empty(pair_ids_ptr, n_aln) })
    } else {
        None
    };
    let mapqs = if !mapq_ptr.is_null() {
        Some(unsafe { slice_or_empty(mapq_ptr, n_aln) })
    } else {
        None
    };

    let mut tgt_deg = vec![0usize; n_targets];
    for a in 0..n_aln {
        let mq = mapqs.map_or(255, |m| m[a]);
        if mq != 255 && mq < min_mapq {
            continue;
        }
        let ti = t_idx[a] as usize;
        if ti < n_targets && c_lens[a] > 0 {
            tgt_deg[ti] += 1;
        }
    }
    let mut tgt_ptr = vec![0usize; n_targets + 1];
    for t in 0..n_targets {
        tgt_ptr[t + 1] = tgt_ptr[t] + tgt_deg[t];
    }
    let mut tgt_alns = vec![0u32; tgt_ptr[n_targets]];
    let mut heads = tgt_ptr[..n_targets].to_vec();
    for a in 0..n_aln {
        let mq = mapqs.map_or(255, |m| m[a]);
        if mq != 255 && mq < min_mapq {
            continue;
        }
        let ti = t_idx[a] as usize;
        if ti < n_targets && c_lens[a] > 0 {
            let p = heads[ti];
            tgt_alns[p] = a as u32;
            heads[ti] = p + 1;
        }
    }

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
        let aln_slice = &tgt_alns[tgt_ptr[ti]..tgt_ptr[ti + 1]];
        if t_len == 0 || aln_slice.is_empty() {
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
        sc.span_diff.clear();
        sc.span_diff.resize(t_len + 1, 0i32);

        sc.aln_order.clear();
        sc.aln_order.extend_from_slice(aln_slice);
        if let Some(pids) = pair_ids {
            sc.aln_order.sort_unstable_by_key(|&au| {
                let pid = pids[au as usize];
                if pid >= 0 {
                    (0u8, pid)
                } else {
                    (1u8, au as i32)
                }
            });
        }

        let accumulate_base = |obs: BaseObs,
                               cf: &mut [u32],
                               cr: &mut [u32],
                               qs: &mut [u32],
                               df: &mut [u32],
                               dr: &mut [u32]| {
            let tp = obs.t_pos as usize;
            if obs.sym == 255 {
                if obs.is_rev {
                    dr[tp] += 1;
                } else {
                    df[tp] += 1;
                }
            } else {
                let cell = tp * n_syms + (obs.sym as usize);
                if obs.is_rev {
                    cr[cell] += 1;
                } else {
                    cf[cell] += 1;
                }
                qs[cell] += u32::from(obs.qual);
            }
        };

        let get_q_slice = |qi: usize| -> (&[u8], Option<&[u8]>) {
            let Some(s) = (unsafe { queries.seq_slice_checked(qi) }) else {
                return (&[], None);
            };
            let q = quals_all.map(|qa| {
                let off = unsafe { *queries.offsets.add(qi) }.max(0) as usize;
                let ln = unsafe { *queries.lengths.add(qi) }.max(0) as usize;
                let end = off.saturating_add(ln).min(qa.len());
                if off < end { &qa[off..end] } else { &[][..] }
            });
            (s, q)
        };

        let mut idx_k = 0usize;
        while idx_k < sc.aln_order.len() {
            let a1 = sc.aln_order[idx_k] as usize;
            let pid1 = pair_ids.map_or(-1, |p| p[a1]);
            let paired_mate = if pid1 >= 0 && idx_k + 1 < sc.aln_order.len() {
                let a2 = sc.aln_order[idx_k + 1] as usize;
                if pair_ids.map_or(-1, |p| p[a2]) == pid1 {
                    Some(a2)
                } else {
                    None
                }
            } else {
                None
            };

            sc.bases1.clear();
            let (qs1, qq1) = get_q_slice(q_idx[a1] as usize);
            let span1 = cigar_span(ops, c_offs, c_lens, a1).and_then(|c_ops1| {
                extract_alignment_obs(
                    qs1,
                    qq1,
                    t_seq,
                    c_ops1,
                    q_starts[a1].max(0) as usize,
                    q_ends[a1].max(0) as usize,
                    q_strands[a1],
                    t_starts[a1].max(0) as usize,
                    t_ends[a1].max(0) as usize,
                    pid1,
                    mapqs.map_or(255, |m| m[a1]),
                    kmer_lut,
                    comp_lut,
                    n_syms,
                    min_baseq,
                    min_pident,
                    edge_trim,
                    default_qual,
                    &mut sc.q_ori_buf,
                    &mut sc.q_qual_buf,
                    &mut sc.bases1,
                    &mut sc.raw_indels,
                    &mut sc.allele_tape,
                )
            });

            if let Some(a2) = paired_mate {
                idx_k += 2;
                sc.bases2.clear();
                let (qs2, qq2) = get_q_slice(q_idx[a2] as usize);
                let span2 = cigar_span(ops, c_offs, c_lens, a2).and_then(|c_ops2| {
                    extract_alignment_obs(
                        qs2,
                        qq2,
                        t_seq,
                        c_ops2,
                        q_starts[a2].max(0) as usize,
                        q_ends[a2].max(0) as usize,
                        q_strands[a2],
                        t_starts[a2].max(0) as usize,
                        t_ends[a2].max(0) as usize,
                        pid1,
                        mapqs.map_or(255, |m| m[a2]),
                        kmer_lut,
                        comp_lut,
                        n_syms,
                        min_baseq,
                        min_pident,
                        edge_trim,
                        default_qual,
                        &mut sc.q_ori_buf,
                        &mut sc.q_qual_buf,
                        &mut sc.bases2,
                        &mut sc.raw_indels,
                        &mut sc.allele_tape,
                    )
                });

                match (span1, span2) {
                    (Some((s1, e1)), Some((s2, e2))) => {
                        if e1 <= s2 || e2 <= s1 {
                            if e1 > s1 + 1 {
                                sc.span_diff[s1 + 1] += 1;
                                sc.span_diff[e1] -= 1;
                            }
                            if e2 > s2 + 1 {
                                sc.span_diff[s2 + 1] += 1;
                                sc.span_diff[e2] -= 1;
                            }
                        } else {
                            let u_s = s1.min(s2);
                            let u_e = e1.max(e2);
                            if u_e > u_s + 1 {
                                sc.span_diff[u_s + 1] += 1;
                                sc.span_diff[u_e] -= 1;
                            }
                        }
                    }
                    (Some((s1, e1)), None) => {
                        if e1 > s1 + 1 {
                            sc.span_diff[s1 + 1] += 1;
                            sc.span_diff[e1] -= 1;
                        }
                    }
                    (None, Some((s2, e2))) => {
                        if e2 > s2 + 1 {
                            sc.span_diff[s2 + 1] += 1;
                            sc.span_diff[e2] -= 1;
                        }
                    }
                    (None, None) => {}
                }

                let mut i1 = 0usize;
                let mut i2 = 0usize;
                while i1 < sc.bases1.len() && i2 < sc.bases2.len() {
                    let o1 = sc.bases1[i1];
                    let o2 = sc.bases2[i2];
                    if o1.t_pos < o2.t_pos {
                        accumulate_base(o1, cf_t, cr_t, qs_t, df_t, dr_t);
                        i1 += 1;
                    } else if o2.t_pos < o1.t_pos {
                        accumulate_base(o2, cf_t, cr_t, qs_t, df_t, dr_t);
                        i2 += 1;
                    } else {
                        i1 += 1;
                        i2 += 1;
                        if o1.sym == o2.sym {
                            let merged = BaseObs {
                                t_pos: o1.t_pos,
                                sym: o1.sym,
                                qual: o1.qual.saturating_add(o2.qual).min(60),
                                is_rev: if o1.qual >= o2.qual {
                                    o1.is_rev
                                } else {
                                    o2.is_rev
                                },
                            };
                            accumulate_base(merged, cf_t, cr_t, qs_t, df_t, dr_t);
                        } else {
                            let q_diff = o1.qual.abs_diff(o2.qual);
                            if q_diff >= min_baseq {
                                let mut win = if o1.qual >= o2.qual { o1 } else { o2 };
                                win.qual = q_diff;
                                accumulate_base(win, cf_t, cr_t, qs_t, df_t, dr_t);
                            }
                        }
                    }
                }
                while i1 < sc.bases1.len() {
                    accumulate_base(sc.bases1[i1], cf_t, cr_t, qs_t, df_t, dr_t);
                    i1 += 1;
                }
                while i2 < sc.bases2.len() {
                    accumulate_base(sc.bases2[i2], cf_t, cr_t, qs_t, df_t, dr_t);
                    i2 += 1;
                }
            } else {
                idx_k += 1;
                if let Some((s1, e1)) = span1
                    && e1 > s1 + 1
                {
                    sc.span_diff[s1 + 1] += 1;
                    sc.span_diff[e1] -= 1;
                }
                for &obs in &sc.bases1 {
                    accumulate_base(obs, cf_t, cr_t, qs_t, df_t, dr_t);
                }
            }
        }

        let mut cov = 0i32;
        for p in 0..t_len {
            cov += sc.span_diff[p];
            sd_t[p] = cov.max(0) as u32;
        }

        if sc.raw_indels.is_empty() {
            return TargetIndelsBatch::default();
        }
        let tape = &sc.allele_tape[..];
        sc.raw_indels.sort_unstable_by(|a, b| {
            a.pos
                .cmp(&b.pos)
                .then_with(|| a.ref_len.cmp(&b.ref_len))
                .then_with(|| a.alt_slice(tape).cmp(b.alt_slice(tape)))
                .then_with(|| a.pair_id.cmp(&b.pair_id))
        });

        let mut batch = TargetIndelsBatch::default();
        let mut r_i = 0usize;
        while r_i < sc.raw_indels.len() {
            let first = sc.raw_indels[r_i];
            let first_alt = first.alt_slice(tape);
            let alt_off = batch.alt_tape.len() as u32;
            batch.alt_tape.extend_from_slice(first_alt);
            let mut agg = TargetIndelMeta {
                pos: first.pos as i32,
                ref_len: first.ref_len as i32,
                alt_off,
                alt_len: first_alt.len() as u32,
                ..TargetIndelMeta::default()
            };
            let mut r_e = r_i + 1;
            while r_e < sc.raw_indels.len()
                && sc.raw_indels[r_e].pos == first.pos
                && sc.raw_indels[r_e].ref_len == first.ref_len
                && sc.raw_indels[r_e].alt_slice(tape) == first_alt
            {
                r_e += 1;
            }

            let mut m_i = r_i;
            while m_i < r_e {
                let cur = sc.raw_indels[m_i];
                if cur.pair_id >= 0
                    && m_i + 1 < r_e
                    && sc.raw_indels[m_i + 1].pair_id == cur.pair_id
                {
                    let mate = sc.raw_indels[m_i + 1];
                    let q_m = cur.qual.saturating_add(mate.qual).min(60);
                    let rev_m = if cur.qual >= mate.qual {
                        cur.is_rev
                    } else {
                        mate.is_rev
                    };
                    if rev_m {
                        agg.cnt_rev += 1;
                    } else {
                        agg.cnt_fwd += 1;
                    }
                    agg.qual_sum += u32::from(q_m);
                    m_i += 2;
                } else {
                    if cur.is_rev {
                        agg.cnt_rev += 1;
                    } else {
                        agg.cnt_fwd += 1;
                    }
                    agg.qual_sum += u32::from(cur.qual);
                    m_i += 1;
                }
            }
            batch.items.push(agg);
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
