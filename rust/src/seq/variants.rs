//! Deterministic CIGAR variant extraction (`bl_variants_from_alignments`).

use crate::seq::align::cigar::{
    OP_D, OP_EQ, OP_I, OP_M, OP_N, OP_S, OP_X, cigar_span, step_len_usize, step_op,
};
use crate::seq::align::pileup::{left_align_deletion, left_align_insertion};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map_init;
use crate::soa::simd::{reverse_bytes_simd, reverse_complement_slice};

pub use crate::seq::csq::*;

// Deterministic CIGAR Variant Extraction (`Variants.from_alignments`) ------------------------------------------------

#[repr(C)]
pub struct BlVariantsResult {
    pub n_variants: usize,
    pub seq_indices: BlBuf,
    pub positions: BlBuf,
    pub ref_bytes: BlBuf,
    pub ref_offsets: BlBuf,
    pub ref_lengths: BlBuf,
    pub alt_bytes: BlBuf,
    pub alt_offsets: BlBuf,
    pub alt_lengths: BlBuf,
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
            ref_bytes: BlBuf::empty::<u8>(),
            ref_offsets: BlBuf::empty::<i32>(),
            ref_lengths: BlBuf::empty::<i32>(),
            alt_bytes: BlBuf::empty::<u8>(),
            alt_offsets: BlBuf::empty::<i32>(),
            alt_lengths: BlBuf::empty::<i32>(),
            qualities: BlBuf::empty::<f32>(),
            frequencies: BlBuf::empty::<f32>(),
            depths: BlBuf::empty::<u32>(),
            alt_depths: BlBuf::empty::<u32>(),
            haplotype_ids: BlBuf::empty::<i32>(),
        }
    }
}

#[derive(Copy, Clone)]
struct RawVarObs {
    pos: i32,
    ref_len: i32,
    alt_off: u32,
    alt_len: u32,
    qual: u8,
    aln_id: i32,
}

impl RawVarObs {
    #[inline(always)]
    fn alt_slice<'a>(&self, tape: &'a [u8]) -> &'a [u8] {
        let s = self.alt_off as usize;
        let e = s + (self.alt_len as usize);
        &tape[s..e]
    }
}

#[derive(Copy, Clone)]
struct TargetVarMeta {
    pos: i32,
    ref_off: u32,
    ref_len: u32,
    alt_off: u32,
    alt_len: u32,
    qual: f32,
    freq: f32,
    depth: u32,
    alt_depth: u32,
    hap_id: i32,
}

#[derive(Default)]
struct TargetVarsBatch {
    vars: Vec<TargetVarMeta>,
    ref_tape: Vec<u8>,
    alt_tape: Vec<u8>,
}

#[derive(Default)]
struct VarWorkerScratch {
    q_ori: Vec<u8>,
    q_qual: Vec<u8>,
    span_diff: Vec<i32>,
    cov_arr: Vec<u32>,
    raw: Vec<RawVarObs>,
    allele_tape: Vec<u8>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_variants_from_alignments(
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
    kmer_lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    n_syms: usize,
    min_baseq: u8,
    default_qual: u8,
    min_alt_count: u32,
    min_af: f64,
    assign_haplotypes: u8,
    out: *mut BlVariantsResult,
) {
    if out.is_null() {
        return;
    }
    let n_targets = targets.n_seqs;
    if n_targets == 0
        || n_aln == 0
        || n_syms == 0
        || kmer_lut_ptr.is_null()
        || comp_lut_ptr.is_null()
    {
        unsafe { *out = BlVariantsResult::empty() };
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

    let mut tgt_deg = vec![0usize; n_targets];
    for a in 0..n_aln {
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
        let ti = t_idx[a] as usize;
        if ti < n_targets && c_lens[a] > 0 {
            let p = heads[ti];
            tgt_alns[p] = a as u32;
            heads[ti] = p + 1;
        }
    }

    let def_q = default_qual.clamp(1, 60);
    let min_ac = min_alt_count.max(1);
    let assign_haps = assign_haplotypes != 0;

    let all_vars = parallel_map_init(n_targets, VarWorkerScratch::default, |sc, ti| {
        let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
        let t_len = t_seq.len();
        let aln_slice = &tgt_alns[tgt_ptr[ti]..tgt_ptr[ti + 1]];
        if t_len == 0 || aln_slice.is_empty() {
            return TargetVarsBatch::default();
        }
        sc.span_diff.clear();
        sc.span_diff.resize(t_len + 1, 0i32);
        sc.raw.clear();
        sc.allele_tape.clear();

        for &a_u32 in aln_slice {
            let a = a_u32 as usize;
            let Some(aln_ops) = cigar_span(ops, c_offs, c_lens, a) else {
                continue;
            };
            if aln_ops.is_empty() {
                continue;
            }
            let qi = q_idx[a] as usize;
            let Some(q_seq) = (unsafe { queries.seq_slice_checked(qi) }) else {
                continue;
            };
            let qs = q_starts[a].max(0) as usize;
            let qe = (q_ends[a].max(0) as usize).min(q_seq.len());
            let qst = q_strands[a];
            let ts = t_starts[a].max(0) as usize;
            let te = (t_ends[a].max(0) as usize).min(t_len);
            if qe <= qs || te <= ts {
                continue;
            }
            let q_span = qe - qs;
            let is_rev = qst < 0;

            sc.q_ori.resize(q_span, 0);
            if is_rev {
                reverse_complement_slice(&q_seq[qs..qe], &mut sc.q_ori[..q_span], comp_lut);
            } else {
                sc.q_ori[..q_span].copy_from_slice(&q_seq[qs..qe]);
            }

            if let Some(qa) = quals_all {
                let off = unsafe { *queries.offsets.add(qi) }.max(0) as usize;
                let ln = unsafe { *queries.lengths.add(qi) }.max(0) as usize;
                if off.saturating_add(qe) <= qa.len() && qe <= ln {
                    sc.q_qual.resize(q_span, 0);
                    if is_rev {
                        reverse_bytes_simd(&qa[off + qs..off + qe], &mut sc.q_qual[..q_span]);
                    } else {
                        sc.q_qual[..q_span].copy_from_slice(&qa[off + qs..off + qe]);
                    }
                    for q in &mut sc.q_qual[..q_span] {
                        *q = (*q).min(60);
                    }
                } else {
                    sc.q_qual.clear();
                    sc.q_qual.resize(q_span, def_q);
                }
            } else {
                sc.q_qual.clear();
                sc.q_qual.resize(q_span, def_q);
            }

            sc.span_diff[ts] += 1;
            sc.span_diff[te] -= 1;

            let mut q_cur = 0usize;
            let mut t_cur = ts;

            for &w in aln_ops {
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
                        if op_c != OP_EQ {
                            for r in 0..steps {
                                let qp = q_cur + r;
                                let tp = t_cur + r;
                                let q_b = sc.q_ori[qp];
                                let t_b = t_seq[tp];
                                let qs_s = kmer_lut[q_b as usize];
                                let ts_s = kmer_lut[t_b as usize];
                                if (qs_s as usize) < n_syms
                                    && (ts_s as usize) < n_syms
                                    && qs_s != ts_s
                                    && sc.q_qual[qp] >= min_baseq
                                {
                                    let alt_off = sc.allele_tape.len() as u32;
                                    sc.allele_tape.push(q_b.to_ascii_uppercase());
                                    sc.raw.push(RawVarObs {
                                        pos: tp as i32,
                                        ref_len: 1,
                                        alt_off,
                                        alt_len: 1,
                                        qual: sc.q_qual[qp],
                                        aln_id: a as i32,
                                    });
                                }
                            }
                        }
                        q_cur += ln;
                        t_cur += ln;
                    }
                    OP_D => {
                        let steps = ln.min(te.saturating_sub(t_cur));
                        if steps > 0 && t_cur > ts && (t_cur + steps) < te {
                            let q_flank = if q_cur > 0 && q_cur < q_span {
                                sc.q_qual[q_cur - 1].min(sc.q_qual[q_cur])
                            } else {
                                def_q
                            };
                            if q_flank >= min_baseq {
                                let norm_pos = left_align_deletion(t_seq, t_cur, steps);
                                sc.raw.push(RawVarObs {
                                    pos: norm_pos as i32,
                                    ref_len: steps as i32,
                                    alt_off: 0,
                                    alt_len: 0,
                                    qual: q_flank,
                                    aln_id: a as i32,
                                });
                            }
                        }
                        t_cur += ln;
                    }
                    OP_I => {
                        let steps = ln.min(q_span.saturating_sub(q_cur));
                        if steps > 0 && t_cur > ts && t_cur < te {
                            let mut q_sum = 0u32;
                            for r in 0..steps {
                                q_sum += u32::from(sc.q_qual[q_cur + r]);
                            }
                            let q_mean = (q_sum / (steps as u32)) as u8;
                            if q_mean >= min_baseq {
                                let alt_off = sc.allele_tape.len();
                                sc.allele_tape.reserve(steps);
                                for r in 0..steps {
                                    sc.allele_tape
                                        .push(sc.q_ori[q_cur + r].to_ascii_uppercase());
                                }
                                let norm_pos = left_align_insertion(
                                    t_seq,
                                    t_cur,
                                    &mut sc.allele_tape[alt_off..alt_off + steps],
                                );
                                sc.raw.push(RawVarObs {
                                    pos: norm_pos as i32,
                                    ref_len: 0,
                                    alt_off: alt_off as u32,
                                    alt_len: steps as u32,
                                    qual: q_mean,
                                    aln_id: a as i32,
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
        }

        if sc.raw.is_empty() {
            return TargetVarsBatch::default();
        }
        sc.cov_arr.clear();
        sc.cov_arr.resize(t_len, 0u32);
        let mut running = 0i32;
        for p in 0..t_len {
            running += sc.span_diff[p];
            sc.cov_arr[p] = running.max(0) as u32;
        }

        let tape = &sc.allele_tape[..];
        sc.raw.sort_unstable_by(|a, b| {
            a.pos
                .cmp(&b.pos)
                .then_with(|| a.ref_len.cmp(&b.ref_len))
                .then_with(|| a.alt_slice(tape).cmp(b.alt_slice(tape)))
                .then_with(|| a.aln_id.cmp(&b.aln_id))
        });

        let mut batch = TargetVarsBatch::default();
        let mut i = 0usize;
        while i < sc.raw.len() {
            let first = sc.raw[i];
            let first_alt = first.alt_slice(tape);
            let mut j = i + 1;
            let mut q_sum = u32::from(first.qual);
            let mut same_aln = true;
            let mut distinct_alns = 1u32;
            let mut prev_aln = first.aln_id;
            while j < sc.raw.len()
                && sc.raw[j].pos == first.pos
                && sc.raw[j].ref_len == first.ref_len
                && sc.raw[j].alt_slice(tape) == first_alt
            {
                if sc.raw[j].aln_id != prev_aln {
                    distinct_alns += 1;
                    prev_aln = sc.raw[j].aln_id;
                    same_aln = false;
                }
                q_sum += u32::from(sc.raw[j].qual);
                j += 1;
            }

            let alt_d = distinct_alns;
            let pos_u = (first.pos.max(0) as usize).min(t_len.saturating_sub(1));
            let dp = sc.cov_arr[pos_u].max(alt_d).max(1);
            let af = (alt_d as f64) / (dp as f64);
            if alt_d >= min_ac && af >= min_af {
                let rl = first.ref_len.max(0) as usize;
                let ref_off = batch.ref_tape.len() as u32;
                let ref_len = if rl > 0 && pos_u + rl <= t_len {
                    batch
                        .ref_tape
                        .extend(t_seq[pos_u..pos_u + rl].iter().map(u8::to_ascii_uppercase));
                    rl as u32
                } else {
                    0
                };
                let alt_off = batch.alt_tape.len() as u32;
                batch.alt_tape.extend_from_slice(first_alt);
                let hap_id = if assign_haps && same_aln {
                    first.aln_id
                } else {
                    -1
                };
                batch.vars.push(TargetVarMeta {
                    pos: first.pos,
                    ref_off,
                    ref_len,
                    alt_off,
                    alt_len: first_alt.len() as u32,
                    qual: (q_sum.min(999) as f32),
                    freq: af as f32,
                    depth: dp,
                    alt_depth: alt_d,
                    hap_id,
                });
            }
            i = j;
        }
        batch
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
            haplotype_ids.push(it.hap_id);
        }
    }

    unsafe {
        *out = BlVariantsResult {
            n_variants,
            seq_indices: BlBuf::from_vec(seq_indices),
            positions: BlBuf::from_vec(positions),
            ref_bytes: BlBuf::from_vec(ref_bytes),
            ref_offsets: BlBuf::from_vec(ref_offsets),
            ref_lengths: BlBuf::from_vec(ref_lengths),
            alt_bytes: BlBuf::from_vec(alt_bytes),
            alt_offsets: BlBuf::from_vec(alt_offsets),
            alt_lengths: BlBuf::from_vec(alt_lengths),
            qualities: BlBuf::from_vec(qualities),
            frequencies: BlBuf::from_vec(frequencies),
            depths: BlBuf::from_vec(depths),
            alt_depths: BlBuf::from_vec(alt_depths),
            haplotype_ids: BlBuf::from_vec(haplotype_ids),
        };
    }
}
