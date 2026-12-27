//! Shared CIGAR alignment observation extraction, target-bucketed template iteration, and canonical `vt normalize` indel left-alignment.

use crate::seq::align::cigar::{
    OP_D, OP_EQ, OP_I, OP_M, OP_N, OP_S, OP_X, cigar_span, step_len_usize, step_op,
};
use crate::soa::buf::{BlIntervalsView, BlRaggedView, BlSeqsView, slice_or_empty};
use crate::soa::simd::{reverse_bytes_simd, reverse_complement_slice};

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

/// Borrowed C-ABI alignment, sequence, quality, alphabet, and filter input block shared by
/// `bl_pileup_build` and `bl_variants_from_alignments`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlAlnInputView {
    pub queries: BlSeqsView,
    pub quals_ptr: *const u8,
    pub quals_len: usize,
    pub q_infos_ptr: *const u32,
    pub q_infos_len: usize,
    pub targets: BlSeqsView,
    pub cigars: BlRaggedView,
    pub q_idx_ptr: *const u32,
    pub t_idx_ptr: *const u32,
    pub q_intervals: BlIntervalsView,
    pub t_intervals: BlIntervalsView,
    pub pair_ids_ptr: *const i32,
    pub mapq_ptr: *const u8,
    pub weights_ptr: *const f32,
    pub kmer_lut_ptr: *const u8,
    pub comp_lut_ptr: *const u8,
    pub n_syms: usize,
    pub min_fident: f64,
    pub edge_trim: usize,
    pub min_mapq: u8,
    pub min_baseq: u8,
    pub default_qual: u8,
}

#[derive(Copy, Clone)]
pub(crate) struct BaseObs {
    pub t_pos: u32,
    pub sym: u8,
    pub qual: u8,
    pub raw_base: u8,
    pub is_rev: bool,
}

#[derive(Copy, Clone)]
pub(crate) struct IndelObs {
    pub pos: u32,
    pub ref_len: u32,
    pub alt_off: u32,
    pub alt_len: u32,
    pub qual: u8,
    pub is_rev: bool,
}

#[derive(Copy, Clone)]
pub(crate) struct ReconciledIndel<'a> {
    pub pos: u32,
    pub ref_len: u32,
    pub alt: &'a [u8],
    pub qual: u8,
    pub weight: f32,
    pub is_rev: bool,
}

impl IndelObs {
    #[inline(always)]
    pub(crate) fn alt_slice<'a>(&self, tape: &'a [u8]) -> &'a [u8] {
        let s = self.alt_off as usize;
        let e = s + (self.alt_len as usize);
        &tape[s..e]
    }
}

#[derive(Copy, Clone)]
pub(crate) struct ExtractedAlnMeta {
    pub ts: usize,
    pub te: usize,
    pub cov_ts: usize,
    pub cov_te: usize,
    pub mean_qual: f32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_alignment_obs(
    q_seq: &[u8],
    q_quals: Option<&[u8]>,
    t_seq: &[u8],
    ops: &[u32],
    qs: usize,
    qe: usize,
    qst: i8,
    ts: usize,
    te: usize,
    aln_mapq: u8,
    has_weights: bool,
    kmer_lut: &[u8; 256],
    comp_lut: &[u8; 256],
    n_syms: usize,
    min_baseq: u8,
    min_fident: f64,
    edge_trim: usize,
    default_qual: u8,
    q_ori_buf: &mut Vec<u8>,
    q_qual_buf: &mut Vec<u8>,
    out_bases: &mut Vec<BaseObs>,
    out_indels: &mut Vec<IndelObs>,
    allele_tape: &mut Vec<u8>,
) -> Option<ExtractedAlnMeta> {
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

    let def_q = default_qual.clamp(1, 93);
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
    let fident = (matches as f64) / (total_cols as f64);
    if fident < min_fident {
        return None;
    }

    // When posterior alignment weights are supplied, placement uncertainty is already
    // represented by `weight`, so avoid double-penalizing baseq with mapq == 0.
    let mq_cap = if has_weights || aln_mapq == 255 {
        60
    } else {
        aln_mapq
    };
    let mut q_ret_sum = 0u64;
    let mut q_ret_cnt = 0u64;
    let mut cov_ts = usize::MAX;
    let mut cov_te = 0usize;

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
                    let raw_b = q_ori_buf[qp];
                    let sym = kmer_lut[raw_b as usize];
                    if (sym as usize) >= n_syms {
                        continue;
                    }
                    let q_cap = q_eff.min(mq_cap);
                    q_ret_sum += u64::from(q_cap);
                    q_ret_cnt += 1;
                    cov_ts = cov_ts.min(tp);
                    cov_te = cov_te.max(tp + 1);
                    out_bases.push(BaseObs {
                        t_pos: tp as u32,
                        sym,
                        qual: q_cap,
                        raw_base: raw_b.to_ascii_uppercase(),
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
                        qual: def_q.min(mq_cap),
                        raw_base: 0,
                        is_rev,
                    });
                }
                if steps > 0 && t_cur > ts && (t_cur + steps) < te && ed >= edge_trim {
                    let q_flank = if q_cur > 0 && q_cur < q_span {
                        q_qual_buf[q_cur - 1].min(q_qual_buf[q_cur])
                    } else {
                        def_q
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

    let (eff_cov_ts, eff_cov_te) = if edge_trim == 0 {
        (ts, te)
    } else if cov_ts < cov_te {
        (cov_ts, cov_te)
    } else {
        (ts, ts)
    };
    let mean_qual = if q_ret_cnt > 0 {
        ((q_ret_sum as f32) / (q_ret_cnt as f32)).clamp(1.0, 60.0)
    } else {
        f32::from(def_q.min(mq_cap).max(1))
    };

    Some(ExtractedAlnMeta {
        ts,
        te,
        cov_ts: eff_cov_ts,
        cov_te: eff_cov_te,
        mean_qual,
    })
}

#[derive(Copy, Clone)]
pub(crate) struct AlnExtractCfg {
    pub min_mapq: u8,
    pub min_baseq: u8,
    pub min_fident: f64,
    pub edge_trim: usize,
    pub default_qual: u8,
}

#[derive(Default)]
pub(crate) struct TemplateExtractScratch {
    q_ori: Vec<u8>,
    q_qual: Vec<u8>,
    bases1: Vec<BaseObs>,
    bases2: Vec<BaseObs>,
    indels1: Vec<IndelObs>,
    indels2: Vec<IndelObs>,
    indel_tape: Vec<u8>,
    aln_order: Vec<u32>,
}

pub(crate) struct ExtractedTemplate<'a> {
    pub a1: usize,
    pub w1: f64,
    pub meta1: Option<ExtractedAlnMeta>,
    pub bases1: &'a [BaseObs],
    pub indels1: &'a [IndelObs],
    pub mate: Option<(
        usize,
        f64,
        Option<ExtractedAlnMeta>,
        &'a [BaseObs],
        &'a [IndelObs],
    )>,
    pub indel_tape: &'a [u8],
}

impl<'a> ExtractedTemplate<'a> {
    pub(crate) fn for_each_indel<F>(&self, mut emit: F)
    where
        F: FnMut(ReconciledIndel<'a>),
    {
        let w1 = self.w1 as f32;
        let Some((_, w2_f64, _, _, indels2)) = self.mate else {
            for o1 in self.indels1 {
                emit(ReconciledIndel {
                    pos: o1.pos,
                    ref_len: o1.ref_len,
                    alt: o1.alt_slice(self.indel_tape),
                    qual: o1.qual,
                    weight: w1,
                    is_rev: o1.is_rev,
                });
            }
            return;
        };
        let w2 = w2_f64 as f32;
        let n2 = indels2.len();
        let mut used_bits = 0u64;
        let mut used_vec: Vec<bool> = if n2 > 64 { vec![false; n2] } else { Vec::new() };
        for o1 in self.indels1 {
            let a1 = o1.alt_slice(self.indel_tape);
            let mut qual = o1.qual;
            let mut weight = w1;
            let mut is_rev = o1.is_rev;
            for (j, o2) in indels2.iter().enumerate() {
                let already = if n2 <= 64 {
                    (used_bits & (1u64 << j)) != 0
                } else {
                    used_vec[j]
                };
                if !already
                    && o2.pos == o1.pos
                    && o2.ref_len == o1.ref_len
                    && o2.alt_slice(self.indel_tape) == a1
                {
                    if n2 <= 64 {
                        used_bits |= 1u64 << j;
                    } else {
                        used_vec[j] = true;
                    }
                    qual = o1.qual.saturating_add(o2.qual).min(93);
                    weight = w1.max(w2);
                    is_rev = if o1.qual >= o2.qual {
                        o1.is_rev
                    } else {
                        o2.is_rev
                    };
                    break;
                }
            }
            emit(ReconciledIndel {
                pos: o1.pos,
                ref_len: o1.ref_len,
                alt: a1,
                qual,
                weight,
                is_rev,
            });
        }
        for (j, o2) in indels2.iter().enumerate() {
            let already = if n2 <= 64 {
                (used_bits & (1u64 << j)) != 0
            } else {
                used_vec[j]
            };
            if !already {
                emit(ReconciledIndel {
                    pos: o2.pos,
                    ref_len: o2.ref_len,
                    alt: o2.alt_slice(self.indel_tape),
                    qual: o2.qual,
                    weight: w2,
                    is_rev: o2.is_rev,
                });
            }
        }
    }
}

pub(crate) struct AlnTargetBuckets<'a> {
    pub(crate) queries: BlSeqsView,
    pub(crate) quals_all: Option<&'a [u8]>,
    q_infos: Option<&'a [u32]>,
    ops: &'a [u32],
    c_offs: &'a [i32],
    c_lens: &'a [i32],
    pub(crate) q_idx: &'a [u32],
    q_starts: &'a [i32],
    q_ends: &'a [i32],
    q_strands: &'a [i8],
    t_starts: &'a [i32],
    t_ends: &'a [i32],
    pair_ids: Option<&'a [i32]>,
    mapqs: Option<&'a [u8]>,
    weights: Option<&'a [f32]>,
    has_weights: bool,
    pub kmer_lut: &'a [u8; 256],
    pub(crate) comp_lut: &'a [u8; 256],
    n_syms: usize,
    cfg: AlnExtractCfg,
    tgt_ptr: Vec<usize>,
    tgt_alns: Vec<u32>,
}

impl<'a> AlnTargetBuckets<'a> {
    pub(crate) unsafe fn prepare(aln: &BlAlnInputView) -> Self {
        let queries = aln.queries;
        let n_targets = aln.targets.n_seqs;
        let cigars = aln.cigars;
        let n_aln = cigars.n_records;
        let cfg = AlnExtractCfg {
            min_mapq: aln.min_mapq,
            min_baseq: aln.min_baseq,
            min_fident: aln.min_fident,
            edge_trim: aln.edge_trim,
            default_qual: aln.default_qual,
        };
        let kmer_lut: &'a [u8; 256] = unsafe { &*(aln.kmer_lut_ptr as *const [u8; 256]) };
        let comp_lut: &'a [u8; 256] = unsafe { &*(aln.comp_lut_ptr as *const [u8; 256]) };
        let quals_all =
            (!aln.quals_ptr.is_null() && aln.quals_len == queries.seqs_len && aln.quals_len > 0)
                .then(|| unsafe { slice_or_empty(aln.quals_ptr, aln.quals_len) });
        let q_infos = (!aln.q_infos_ptr.is_null()
            && aln.q_infos_len == queries.n_seqs
            && aln.q_infos_len > 0)
            .then(|| unsafe { slice_or_empty(aln.q_infos_ptr, aln.q_infos_len) });
        let ops = unsafe { cigars.data_slice::<u32>() };
        let c_offs = unsafe { cigars.offsets_slice() };
        let c_lens = unsafe { cigars.lengths_slice() };
        let q_idx = unsafe { slice_or_empty(aln.q_idx_ptr, n_aln) };
        let t_idx = unsafe { slice_or_empty(aln.t_idx_ptr, n_aln) };
        let q_starts = unsafe { aln.q_intervals.starts_slice() };
        let q_ends = unsafe { aln.q_intervals.ends_slice() };
        let q_strands = unsafe { aln.q_intervals.strands_slice() };
        let t_starts = unsafe { aln.t_intervals.starts_slice() };
        let t_ends = unsafe { aln.t_intervals.ends_slice() };
        let pair_ids = (!aln.pair_ids_ptr.is_null())
            .then(|| unsafe { slice_or_empty(aln.pair_ids_ptr, n_aln) });
        let mapqs =
            (!aln.mapq_ptr.is_null()).then(|| unsafe { slice_or_empty(aln.mapq_ptr, n_aln) });
        let weights =
            (!aln.weights_ptr.is_null()).then(|| unsafe { slice_or_empty(aln.weights_ptr, n_aln) });
        let has_weights = weights.is_some();

        let passes = |a: usize| -> Option<usize> {
            let mq = mapqs.map_or(255, |m| m[a]);
            if mq != 255 && mq < cfg.min_mapq {
                return None;
            }
            if weights.is_some_and(|w| !w[a].is_finite() || w[a] <= 0.0) {
                return None;
            }
            let ti = t_idx[a] as usize;
            (ti < n_targets && c_lens[a] > 0).then_some(ti)
        };

        let mut tgt_deg = vec![0usize; n_targets];
        for a in 0..n_aln {
            if let Some(ti) = passes(a) {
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
            if let Some(ti) = passes(a) {
                let p = heads[ti];
                tgt_alns[p] = a as u32;
                heads[ti] = p + 1;
            }
        }

        Self {
            queries,
            quals_all,
            q_infos,
            ops,
            c_offs,
            c_lens,
            q_idx,
            q_starts,
            q_ends,
            q_strands,
            t_starts,
            t_ends,
            pair_ids,
            mapqs,
            weights,
            has_weights,
            kmer_lut,
            comp_lut,
            n_syms: aln.n_syms,
            cfg,
            tgt_ptr,
            tgt_alns,
        }
    }

    #[inline]
    pub(crate) fn target_has_alns(&self, ti: usize) -> bool {
        self.tgt_ptr[ti] < self.tgt_ptr[ti + 1]
    }

    #[inline]
    pub(crate) fn query_chemistry(&self, aln_id: usize) -> usize {
        let Some(infos) = self.q_infos else {
            return 0;
        };
        let qi = self.q_idx[aln_id] as usize;
        if qi < infos.len() {
            ((infos[qi] >> 4) & 0xF) as usize
        } else {
            0
        }
    }

    #[inline]
    fn query_slice(&self, qi: usize) -> (&[u8], Option<&[u8]>) {
        let Some(s) = (unsafe { self.queries.seq_slice_checked(qi) }) else {
            return (&[], None);
        };
        let q = self.quals_all.map(|qa| {
            let off = unsafe { *self.queries.offsets.add(qi) }.max(0) as usize;
            let ln = unsafe { *self.queries.lengths.add(qi) }.max(0) as usize;
            let end = off.saturating_add(ln).min(qa.len());
            if off < end { &qa[off..end] } else { &[][..] }
        });
        (s, q)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_one(
        &self,
        a: usize,
        t_seq: &[u8],
        q_ori: &mut Vec<u8>,
        q_qual: &mut Vec<u8>,
        out_bases: &mut Vec<BaseObs>,
        out_indels: &mut Vec<IndelObs>,
        allele_tape: &mut Vec<u8>,
    ) -> Option<ExtractedAlnMeta> {
        let (qs, qq) = self.query_slice(self.q_idx[a] as usize);
        cigar_span(self.ops, self.c_offs, self.c_lens, a).and_then(|c_ops| {
            extract_alignment_obs(
                qs,
                qq,
                t_seq,
                c_ops,
                self.q_starts[a].max(0) as usize,
                self.q_ends[a].max(0) as usize,
                self.q_strands[a],
                self.t_starts[a].max(0) as usize,
                self.t_ends[a].max(0) as usize,
                self.mapqs.map_or(255, |m| m[a]),
                self.has_weights,
                self.kmer_lut,
                self.comp_lut,
                self.n_syms,
                self.cfg.min_baseq,
                self.cfg.min_fident,
                self.cfg.edge_trim,
                self.cfg.default_qual,
                q_ori,
                q_qual,
                out_bases,
                out_indels,
                allele_tape,
            )
        })
    }

    pub(crate) fn for_each_template<F>(
        &self,
        ti: usize,
        t_seq: &[u8],
        sc: &mut TemplateExtractScratch,
        mut visit: F,
    ) where
        F: FnMut(ExtractedTemplate<'_>),
    {
        let aln_slice = &self.tgt_alns[self.tgt_ptr[ti]..self.tgt_ptr[ti + 1]];
        sc.aln_order.clear();
        sc.aln_order.extend_from_slice(aln_slice);
        if let Some(pids) = self.pair_ids {
            sc.aln_order.sort_unstable_by_key(|&au| {
                let a = au as usize;
                let pid = pids[a];
                if pid >= 0 {
                    (0u8, pid, self.t_starts[a], self.q_idx[a])
                } else {
                    (1u8, a as i32, self.t_starts[a], self.q_idx[a])
                }
            });
        }

        let mut idx_k = 0usize;
        while idx_k < sc.aln_order.len() {
            let a1 = sc.aln_order[idx_k] as usize;
            let pid1 = self.pair_ids.map_or(-1, |p| p[a1]);
            let w1_f32 = self.weights.map_or(1.0f32, |w| w[a1]);
            let w1 = f64::from(w1_f32);
            let paired_mate = if pid1 >= 0 && idx_k + 1 < sc.aln_order.len() {
                let a2 = sc.aln_order[idx_k + 1] as usize;
                (self.pair_ids.map_or(-1, |p| p[a2]) == pid1 && self.q_idx[a1] != self.q_idx[a2])
                    .then_some(a2)
            } else {
                None
            };

            sc.bases1.clear();
            sc.indels1.clear();
            sc.indel_tape.clear();
            let meta1 = self.extract_one(
                a1,
                t_seq,
                &mut sc.q_ori,
                &mut sc.q_qual,
                &mut sc.bases1,
                &mut sc.indels1,
                &mut sc.indel_tape,
            );

            if let Some(a2) = paired_mate {
                idx_k += 2;
                let w2_f32 = self.weights.map_or(1.0f32, |w| w[a2]);
                let w2 = f64::from(w2_f32);
                sc.bases2.clear();
                sc.indels2.clear();
                let meta2 = self.extract_one(
                    a2,
                    t_seq,
                    &mut sc.q_ori,
                    &mut sc.q_qual,
                    &mut sc.bases2,
                    &mut sc.indels2,
                    &mut sc.indel_tape,
                );
                visit(ExtractedTemplate {
                    a1,
                    w1,
                    meta1,
                    bases1: &sc.bases1,
                    indels1: &sc.indels1,
                    mate: Some((a2, w2, meta2, &sc.bases2, &sc.indels2)),
                    indel_tape: &sc.indel_tape,
                });
            } else {
                idx_k += 1;
                visit(ExtractedTemplate {
                    a1,
                    w1,
                    meta1,
                    bases1: &sc.bases1,
                    indels1: &sc.indels1,
                    mate: None,
                    indel_tape: &sc.indel_tape,
                });
            }
        }
    }
}
