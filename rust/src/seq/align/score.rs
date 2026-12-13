//! Ungapped diagonal scoring and CIGAR scoring/refinement.

use crate::seq::align::cigar::{
    BlCigarsResult, OP_D, OP_EQ, OP_I, OP_M, OP_N, OP_S, OP_X, cigar_span, push_cigar_slice,
    step_len_usize, step_op,
};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::{
    ExactMatchLut, is_exact_match, lcp_exact_match_fast, reverse_complement_into,
    score_ungapped_diagonal,
};

#[inline(always)]
pub(super) fn sum_pair_scores(qs: &[u8], ts: &[u8], lut: &[i8; 65536]) -> i32 {
    let n = qs.len().min(ts.len());
    let qp = qs.as_ptr();
    let tp = ts.as_ptr();
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut k = 0usize;
    while k + 4 <= n {
        unsafe {
            s0 +=
                i32::from(*lut.get_unchecked(((*qp.add(k) as usize) << 8) | (*tp.add(k) as usize)));
            s1 += i32::from(
                *lut.get_unchecked(((*qp.add(k + 1) as usize) << 8) | (*tp.add(k + 1) as usize)),
            );
            s2 += i32::from(
                *lut.get_unchecked(((*qp.add(k + 2) as usize) << 8) | (*tp.add(k + 2) as usize)),
            );
            s3 += i32::from(
                *lut.get_unchecked(((*qp.add(k + 3) as usize) << 8) | (*tp.add(k + 3) as usize)),
            );
        }
        k += 4;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    while k < n {
        unsafe {
            acc +=
                i32::from(*lut.get_unchecked(((*qp.add(k) as usize) << 8) | (*tp.add(k) as usize)));
        }
        k += 1;
    }
    acc
}

#[inline]
pub(super) fn split_match_run_eqx(
    qs_run: &[u8],
    ts_run: &[u8],
    em: &ExactMatchLut,
    lut: &[i8; 65536],
    mut on_run: impl FnMut(usize, u32),
) {
    let steps = qs_run.len().min(ts_run.len());
    let mut r = 0usize;
    while r < steps {
        let eq_len = lcp_exact_match_fast(&qs_run[r..steps], &ts_run[r..steps], em, lut);
        if eq_len > 0 {
            on_run(eq_len, OP_EQ);
            r += eq_len;
            if r >= steps {
                break;
            }
        }
        let mm_start = r;
        r += 1;
        while r < steps && !is_exact_match(qs_run[r], ts_run[r], lut) {
            r += 1;
        }
        on_run(r - mm_start, OP_X);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_score_diagonals(
    queries: BlSeqsView,
    targets: BlSeqsView,
    q_indices_ptr: *const u32,
    t_indices_ptr: *const u32,
    seed_offsets_ptr: *const i32,
    n_pairs: usize,
    window: i32,
    min_span: usize,
    lut_ptr: *const i8,
    out_scores_ptr: *mut i32,
    out_offsets_ptr: *mut i32,
) {
    if n_pairs == 0 || lut_ptr.is_null() || (out_scores_ptr.is_null() && out_offsets_ptr.is_null())
    {
        return;
    }
    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let q_indices = unsafe { slice_or_empty(q_indices_ptr, n_pairs) };
    let t_indices = unsafe { slice_or_empty(t_indices_ptr, n_pairs) };
    let seed_offsets = unsafe { slice_or_empty(seed_offsets_ptr, n_pairs) };
    let out_sc = SendMutPtr(out_scores_ptr);
    let out_off = SendMutPtr(out_offsets_ptr);
    let win = window.max(0);

    parallel_for(n_pairs, 256, |ps, pe| {
        for idx in ps..pe {
            let qi = q_indices[idx] as usize;
            let ti = t_indices[idx] as usize;
            let base_diag = seed_offsets[idx];
            let q_seq = unsafe { queries.seq_slice_checked(qi) }.unwrap_or(&[]);
            let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
            let ql = q_seq.len();
            let tl = t_seq.len();
            let eff_span = min_span.min(ql).min(tl);

            let mut best_diag = base_diag;
            let mut best_score = score_ungapped_diagonal(q_seq, t_seq, base_diag, eff_span, lut);

            if win > 0 && ql > 0 && tl > 0 {
                let min_d = (-(tl as i32) + 1).max(base_diag.saturating_sub(win));
                let max_d = ((ql as i32) - 1).min(base_diag.saturating_add(win));
                for d in min_d..=max_d {
                    if d == base_diag {
                        continue;
                    }
                    let sc = score_ungapped_diagonal(q_seq, t_seq, d, eff_span, lut);
                    if sc > best_score {
                        best_score = sc;
                        best_diag = d;
                    }
                }
            }

            unsafe {
                if !out_sc.ptr().is_null() {
                    *out_sc.ptr().add(idx) = best_score;
                }
                if !out_off.ptr().is_null() {
                    *out_off.ptr().add(idx) = best_diag;
                }
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_score_cigars(
    queries: BlSeqsView,
    targets: BlSeqsView,
    cigar_ops_ptr: *const u32,
    cigar_ops_len: usize,
    cigar_offs_ptr: *const i32,
    cigar_lens_ptr: *const i32,
    n_cigars: usize,
    q_idx_ptr: *const u32,
    t_idx_ptr: *const u32,
    q_starts_ptr: *const i32,
    q_ends_ptr: *const i32,
    q_strands_ptr: *const i8,
    t_starts_ptr: *const i32,
    t_ends_ptr: *const i32,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    gap_open: i32,
    gap_extend: i32,
    gap_open2: i32,
    gap_extend2: i32,
    out_scores_ptr: *mut i32,
    out_m_ptr: *mut i32,
    out_mm_ptr: *mut i32,
    out_g_ptr: *mut i32,
) {
    if n_cigars == 0
        || lut_ptr.is_null()
        || comp_lut_ptr.is_null()
        || (out_scores_ptr.is_null()
            && out_m_ptr.is_null()
            && out_mm_ptr.is_null()
            && out_g_ptr.is_null())
    {
        return;
    }
    let use_dual = gap_open2 > 0 && gap_extend2 > 0;
    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let em = ExactMatchLut::from_lut(lut);
    let ops = unsafe { slice_or_empty(cigar_ops_ptr, cigar_ops_len) };
    let c_offs = unsafe { slice_or_empty(cigar_offs_ptr, n_cigars) };
    let c_lens = unsafe { slice_or_empty(cigar_lens_ptr, n_cigars) };
    let q_idx = unsafe { slice_or_empty(q_idx_ptr, n_cigars) };
    let t_idx = unsafe { slice_or_empty(t_idx_ptr, n_cigars) };
    let q_starts = unsafe { slice_or_empty(q_starts_ptr, n_cigars) };
    let q_ends = unsafe { slice_or_empty(q_ends_ptr, n_cigars) };
    let q_strands = unsafe { slice_or_empty(q_strands_ptr, n_cigars) };
    let t_starts = unsafe { slice_or_empty(t_starts_ptr, n_cigars) };
    let t_ends = unsafe { slice_or_empty(t_ends_ptr, n_cigars) };

    let p_sc = SendMutPtr(out_scores_ptr);
    let p_m = SendMutPtr(out_m_ptr);
    let p_mm = SendMutPtr(out_mm_ptr);
    let p_g = SendMutPtr(out_g_ptr);

    parallel_for(n_cigars, 256, |is, ie| {
        let mut rc_buf: Vec<u8> = Vec::new();
        for i in is..ie {
            let span = cigar_span(ops, c_offs, c_lens, i).unwrap_or(&[]);
            if span.is_empty() {
                unsafe {
                    if !p_sc.ptr().is_null() {
                        *p_sc.ptr().add(i) = 0;
                    }
                    if !p_m.ptr().is_null() {
                        *p_m.ptr().add(i) = 0;
                    }
                    if !p_mm.ptr().is_null() {
                        *p_mm.ptr().add(i) = 0;
                    }
                    if !p_g.ptr().is_null() {
                        *p_g.ptr().add(i) = 0;
                    }
                }
                continue;
            }
            let q_seq = unsafe { queries.seq_slice_checked(q_idx[i] as usize) }.unwrap_or(&[]);
            let t_seq = unsafe { targets.seq_slice_checked(t_idx[i] as usize) }.unwrap_or(&[]);
            let qs = (q_starts[i].max(0) as usize).min(q_seq.len());
            let qe = (q_ends[i].max(0) as usize).min(q_seq.len());
            let qst = q_strands[i];
            let ts = (t_starts[i].max(0) as usize).min(t_seq.len());
            let te = (t_ends[i].max(0) as usize).min(t_seq.len());
            let q_span = qe.saturating_sub(qs);
            let t_span = te.saturating_sub(ts);

            let q_sub: &[u8] = if q_span == 0 {
                &[]
            } else if qst < 0 {
                reverse_complement_into(&q_seq[qs..qe], comp_lut, &mut rc_buf);
                &rc_buf
            } else {
                &q_seq[qs..qe]
            };
            let t_sub: &[u8] = if t_span == 0 { &[] } else { &t_seq[ts..te] };

            let mut sc = 0i32;
            let mut m = 0i32;
            let mut mm = 0i32;
            let mut g = 0i32;
            let mut q_cur = 0usize;
            let mut t_cur = 0usize;

            for &w in span {
                let ln = step_len_usize(w);
                let op_c = step_op(w);
                if ln == 0 {
                    continue;
                }
                match op_c {
                    OP_M | OP_EQ | OP_X => {
                        let steps = ln
                            .min(q_span.saturating_sub(q_cur))
                            .min(t_span.saturating_sub(t_cur));
                        if steps > 0 {
                            let qs_run = &q_sub[q_cur..q_cur + steps];
                            let ts_run = &t_sub[t_cur..t_cur + steps];
                            sc += sum_pair_scores(qs_run, ts_run, lut);
                            split_match_run_eqx(qs_run, ts_run, &em, lut, |run_len, run_op| {
                                if run_op == OP_EQ {
                                    m += run_len as i32;
                                } else {
                                    mm += run_len as i32;
                                }
                            });
                        }
                        q_cur += ln;
                        t_cur += ln;
                    }
                    OP_I => {
                        let p1 = gap_open + (ln as i32) * gap_extend;
                        sc -= if use_dual {
                            p1.min(gap_open2 + (ln as i32) * gap_extend2)
                        } else {
                            p1
                        };
                        g += ln as i32;
                        q_cur += ln;
                    }
                    OP_D => {
                        let p1 = gap_open + (ln as i32) * gap_extend;
                        sc -= if use_dual {
                            p1.min(gap_open2 + (ln as i32) * gap_extend2)
                        } else {
                            p1
                        };
                        g += ln as i32;
                        t_cur += ln;
                    }
                    OP_N => {
                        t_cur += ln;
                    }
                    OP_S => {
                        q_cur += ln;
                    }
                    _ => {}
                }
            }
            unsafe {
                if !p_sc.ptr().is_null() {
                    *p_sc.ptr().add(i) = sc;
                }
                if !p_m.ptr().is_null() {
                    *p_m.ptr().add(i) = m;
                }
                if !p_mm.ptr().is_null() {
                    *p_mm.ptr().add(i) = mm;
                }
                if !p_g.ptr().is_null() {
                    *p_g.ptr().add(i) = g;
                }
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_refine_cigars(
    queries: BlSeqsView,
    targets: BlSeqsView,
    cigar_ops_ptr: *const u32,
    cigar_ops_len: usize,
    cigar_offs_ptr: *const i32,
    cigar_lens_ptr: *const i32,
    n_cigars: usize,
    q_idx_ptr: *const u32,
    t_idx_ptr: *const u32,
    q_starts_ptr: *const i32,
    q_ends_ptr: *const i32,
    q_strands_ptr: *const i8,
    t_starts_ptr: *const i32,
    t_ends_ptr: *const i32,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    out: *mut BlCigarsResult,
) {
    if out.is_null() {
        return;
    }
    if n_cigars == 0 || lut_ptr.is_null() || comp_lut_ptr.is_null() {
        unsafe {
            *out = BlCigarsResult::empty();
        }
        return;
    }
    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let em = ExactMatchLut::from_lut(lut);
    let ops = unsafe { slice_or_empty(cigar_ops_ptr, cigar_ops_len) };
    let c_offs = unsafe { slice_or_empty(cigar_offs_ptr, n_cigars) };
    let c_lens = unsafe { slice_or_empty(cigar_lens_ptr, n_cigars) };
    let q_idx = unsafe { slice_or_empty(q_idx_ptr, n_cigars) };
    let t_idx = unsafe { slice_or_empty(t_idx_ptr, n_cigars) };
    let q_starts = unsafe { slice_or_empty(q_starts_ptr, n_cigars) };
    let q_ends = unsafe { slice_or_empty(q_ends_ptr, n_cigars) };
    let q_strands = unsafe { slice_or_empty(q_strands_ptr, n_cigars) };
    let t_starts = unsafe { slice_or_empty(t_starts_ptr, n_cigars) };
    let t_ends = unsafe { slice_or_empty(t_ends_ptr, n_cigars) };

    let mut out_lens = vec![0i32; n_cigars];
    let p_lens = SendMutPtr(out_lens.as_mut_ptr());

    parallel_for(n_cigars, 256, |is, ie| {
        let mut rc_buf: Vec<u8> = Vec::new();
        for i in is..ie {
            let Some(span) = cigar_span(ops, c_offs, c_lens, i) else {
                continue;
            };
            if span.is_empty() {
                continue;
            }
            if span.len() == 1 && step_len_usize(span[0]) == 0 {
                unsafe {
                    *p_lens.ptr().add(i) = 1;
                }
                continue;
            }
            let q_seq = unsafe { queries.seq_slice_checked(q_idx[i] as usize) }.unwrap_or(&[]);
            let t_seq = unsafe { targets.seq_slice_checked(t_idx[i] as usize) }.unwrap_or(&[]);
            let qs = (q_starts[i].max(0) as usize).min(q_seq.len());
            let qe = (q_ends[i].max(0) as usize).min(q_seq.len());
            let qst = q_strands[i];
            let ts = (t_starts[i].max(0) as usize).min(t_seq.len());
            let te = (t_ends[i].max(0) as usize).min(t_seq.len());
            let q_span = qe.saturating_sub(qs);
            let t_span = te.saturating_sub(ts);

            let q_sub: &[u8] = if q_span == 0 {
                &[]
            } else if qst < 0 {
                reverse_complement_into(&q_seq[qs..qe], comp_lut, &mut rc_buf);
                &rc_buf
            } else {
                &q_seq[qs..qe]
            };
            let t_sub: &[u8] = if t_span == 0 { &[] } else { &t_seq[ts..te] };

            let mut prev_op = u32::MAX;
            let mut n_runs = 0i32;
            let mut q_cur = 0usize;
            let mut t_cur = 0usize;

            for &w in span {
                let ln = step_len_usize(w);
                let op_c = step_op(w);
                if ln == 0 {
                    continue;
                }
                if op_c == OP_M || op_c == OP_EQ || op_c == OP_X {
                    let steps = ln
                        .min(q_span.saturating_sub(q_cur))
                        .min(t_span.saturating_sub(t_cur));
                    if steps > 0 {
                        let qs_run = &q_sub[q_cur..q_cur + steps];
                        let ts_run = &t_sub[t_cur..t_cur + steps];
                        split_match_run_eqx(qs_run, ts_run, &em, lut, |_run_len, run_op| {
                            if prev_op != run_op {
                                n_runs += 1;
                                prev_op = run_op;
                            }
                        });
                    }
                    q_cur += ln;
                    t_cur += ln;
                } else {
                    if op_c != prev_op {
                        n_runs += 1;
                        prev_op = op_c;
                    }
                    if op_c == OP_I || op_c == OP_S {
                        q_cur += ln;
                    } else if op_c == OP_D || op_c == OP_N {
                        t_cur += ln;
                    }
                }
            }
            unsafe {
                *p_lens.ptr().add(i) = n_runs;
            }
        }
    });

    let mut out_offs = vec![0i32; n_cigars];
    let mut tot = 0usize;
    for i in 0..n_cigars {
        out_offs[i] = tot as i32;
        tot += out_lens[i] as usize;
    }
    let mut out_ops = vec![0u32; tot];
    let p_ops = SendMutPtr(out_ops.as_mut_ptr());
    let offs_ref = &out_offs;
    let lens_ref = &out_lens;

    parallel_for(n_cigars, 256, |is, ie| {
        let mut rc_buf: Vec<u8> = Vec::new();
        for i in is..ie {
            let expected = lens_ref[i] as usize;
            let Some(span) = cigar_span(ops, c_offs, c_lens, i) else {
                continue;
            };
            if span.is_empty() || expected == 0 {
                continue;
            }
            let base_o = offs_ref[i] as usize;
            if span.len() == 1 && step_len_usize(span[0]) == 0 {
                unsafe {
                    *p_ops.ptr().add(base_o) = span[0];
                }
                continue;
            }
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(p_ops.ptr(), tot) };
            let q_seq = unsafe { queries.seq_slice_checked(q_idx[i] as usize) }.unwrap_or(&[]);
            let t_seq = unsafe { targets.seq_slice_checked(t_idx[i] as usize) }.unwrap_or(&[]);
            let qs = (q_starts[i].max(0) as usize).min(q_seq.len());
            let qe = (q_ends[i].max(0) as usize).min(q_seq.len());
            let qst = q_strands[i];
            let ts = (t_starts[i].max(0) as usize).min(t_seq.len());
            let te = (t_ends[i].max(0) as usize).min(t_seq.len());
            let q_span = qe.saturating_sub(qs);
            let t_span = te.saturating_sub(ts);

            let q_sub: &[u8] = if q_span == 0 {
                &[]
            } else if qst < 0 {
                reverse_complement_into(&q_seq[qs..qe], comp_lut, &mut rc_buf);
                &rc_buf
            } else {
                &q_seq[qs..qe]
            };
            let t_sub: &[u8] = if t_span == 0 { &[] } else { &t_seq[ts..te] };

            let mut ns = 0usize;
            let mut q_cur = 0usize;
            let mut t_cur = 0usize;
            for &w in span {
                let ln = step_len_usize(w);
                let op_c = step_op(w);
                if ln == 0 {
                    continue;
                }
                if op_c == OP_M || op_c == OP_EQ || op_c == OP_X {
                    let steps = ln
                        .min(q_span.saturating_sub(q_cur))
                        .min(t_span.saturating_sub(t_cur));
                    if steps > 0 {
                        let qs_run = &q_sub[q_cur..q_cur + steps];
                        let ts_run = &t_sub[t_cur..t_cur + steps];
                        split_match_run_eqx(qs_run, ts_run, &em, lut, |run_len, run_op| {
                            ns = push_cigar_slice(dst_slice, base_o, ns, run_len, run_op);
                        });
                    }
                    q_cur += ln;
                    t_cur += ln;
                } else {
                    ns = push_cigar_slice(dst_slice, base_o, ns, ln, op_c);
                    if op_c == OP_I || op_c == OP_S {
                        q_cur += ln;
                    } else if op_c == OP_D || op_c == OP_N {
                        t_cur += ln;
                    }
                }
            }
        }
    });

    unsafe {
        *out = BlCigarsResult {
            ops: BlBuf::from_vec(out_ops),
            offsets: BlBuf::from_vec(out_offs),
            lengths: BlBuf::from_vec(out_lens),
        };
    }
}
