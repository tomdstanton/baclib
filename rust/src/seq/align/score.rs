//! Ungapped diagonal scoring and pairwise match-run helpers.

use crate::seq::align::cigar::{OP_EQ, OP_X};
use crate::soa::buf::{BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::{
    ExactMatchLut, is_exact_match, lcp_exact_match_fast, score_ungapped_diagonal,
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
