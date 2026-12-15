//! `x86_64` AVX2 (`32 x u8` & `16 x i16`) Farrar striped Smith-Waterman-Gotoh inner loops.

use std::arch::x86_64::*;

use super::{
    I16_LANES, N_ALPHA, SYM_LUT, StripedQueryProfile, SwScratch, find_qe_in_striped_i16,
    score_scalar_i32,
};

#[inline]
pub(super) fn score_u8_pair_dispatch(
    prof: &StripedQueryProfile,
    t0: &[u8],
    t1: &[u8],
    gap_oe: u8,
    gap_ext: u8,
    scratch: &mut SwScratch,
) -> (Option<i32>, Option<i32>) {
    (
        score_u8_dispatch(prof, t0, gap_oe, gap_ext, scratch),
        score_u8_dispatch(prof, t1, gap_oe, gap_ext, scratch),
    )
}

#[inline]
pub(super) fn score_u8_dispatch(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: u8,
    gap_ext: u8,
    scratch: &mut SwScratch,
) -> Option<i32> {
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { score_u8_avx2(prof, target, gap_oe, gap_ext, scratch) }
    } else {
        Some(
            score_scalar_i32(
                prof,
                target,
                i32::from(gap_oe),
                i32::from(gap_ext),
                scratch,
                None,
            )
            .0,
        )
    }
}

#[inline]
pub(super) fn score_i16_dispatch(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: i16,
    gap_ext: i16,
    scratch: &mut SwScratch,
    track_goal: Option<i32>,
) -> (i32, usize, usize) {
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { score_i16_avx2(prof, target, gap_oe, gap_ext, scratch, track_goal) }
    } else {
        score_scalar_i32(
            prof,
            target,
            i32::from(gap_oe),
            i32::from(gap_ext),
            scratch,
            track_goal,
        )
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn shift_left_1_u8_avx2(v: __m256i) -> __m256i {
    let lo_to_hi = _mm256_permute2x128_si256(v, v, 0x08);
    _mm256_alignr_epi8(v, lo_to_hi, 15)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn shift_left_1_i16_avx2(v: __m256i) -> __m256i {
    let lo_to_hi = _mm256_permute2x128_si256(v, v, 0x08);
    _mm256_alignr_epi8(v, lo_to_hi, 14)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_u8_avx2(v: __m256i) -> u8 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let mut m = _mm_max_epu8(lo, hi);
    m = _mm_max_epu8(m, _mm_srli_si128(m, 8));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 4));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 2));
    m = _mm_max_epu8(m, _mm_srli_si128(m, 1));
    (_mm_cvtsi128_si32(m) & 0xFF) as u8
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hmax_i16_avx2(v: __m256i) -> i16 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let mut m = _mm_max_epi16(lo, hi);
    m = _mm_max_epi16(m, _mm_srli_si128(m, 8));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 4));
    m = _mm_max_epi16(m, _mm_srli_si128(m, 2));
    _mm_extract_epi16(m, 0) as i16
}

#[target_feature(enable = "avx2")]
unsafe fn score_u8_avx2(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: u8,
    gap_ext: u8,
    scratch: &mut SwScratch,
) -> Option<i32> {
    let segs = prof.segs_u8;
    scratch.prep_u8(segs);

    let h_vecs =
        unsafe { core::slice::from_raw_parts_mut(scratch.h_u8.as_mut_ptr() as *mut __m256i, segs) };
    let e_vecs =
        unsafe { core::slice::from_raw_parts_mut(scratch.e_u8.as_mut_ptr() as *mut __m256i, segs) };
    let prof_vecs = unsafe {
        core::slice::from_raw_parts(prof.prof_u8.as_ptr() as *const __m256i, N_ALPHA * segs)
    };

    let v_zero = _mm256_setzero_si256();
    let v_bias = _mm256_set1_epi8(prof.bias as i8);
    let v_oe = _mm256_set1_epi8(gap_oe as i8);
    let v_ext = _mm256_set1_epi8(gap_ext as i8);
    let mut v_max = v_zero;

    for &tb in target {
        let tc = SYM_LUT[tb as usize] as usize;
        let p_row = unsafe { prof_vecs.get_unchecked(tc * segs..(tc + 1) * segs) };

        let last_h = unsafe { *h_vecs.get_unchecked(segs - 1) };
        let mut v_h = unsafe { shift_left_1_u8_avx2(last_h) };
        let mut v_f = v_zero;

        for seg in 0..segs {
            let v_p = unsafe { *p_row.get_unchecked(seg) };
            let m = _mm256_subs_epu8(_mm256_adds_epu8(v_h, v_p), v_bias);
            let v_e = unsafe { *e_vecs.get_unchecked(seg) };

            let a = _mm256_max_epu8(m, v_e);
            let a_open = _mm256_subs_epu8(a, v_oe);
            let h = _mm256_max_epu8(a, v_f);
            v_max = _mm256_max_epu8(v_max, h);

            v_h = unsafe { *h_vecs.get_unchecked(seg) };
            unsafe { *h_vecs.get_unchecked_mut(seg) = h };

            let h_open = _mm256_subs_epu8(h, v_oe);
            unsafe {
                *e_vecs.get_unchecked_mut(seg) =
                    _mm256_max_epu8(h_open, _mm256_subs_epu8(v_e, v_ext));
            }
            v_f = _mm256_max_epu8(a_open, _mm256_subs_epu8(v_f, v_ext));
        }

        v_f = unsafe { shift_left_1_u8_avx2(v_f) };
        if _mm256_testz_si256(v_f, v_f) == 0 {
            let mut k = 0usize;
            loop {
                let h_old = unsafe { *h_vecs.get_unchecked(k) };
                let thresh = _mm256_subs_epu8(h_old, v_oe);
                let diff = _mm256_subs_epu8(v_f, thresh);
                if _mm256_testz_si256(diff, diff) == 1 {
                    break;
                }
                let h_new = _mm256_max_epu8(h_old, v_f);
                unsafe { *h_vecs.get_unchecked_mut(k) = h_new };
                let e_old = unsafe { *e_vecs.get_unchecked(k) };
                unsafe {
                    *e_vecs.get_unchecked_mut(k) =
                        _mm256_max_epu8(e_old, _mm256_subs_epu8(h_new, v_oe));
                }
                v_max = _mm256_max_epu8(v_max, h_new);

                v_f = _mm256_subs_epu8(v_f, v_ext);
                k += 1;
                if k == segs {
                    k = 0;
                    v_f = unsafe { shift_left_1_u8_avx2(v_f) };
                    if _mm256_testz_si256(v_f, v_f) == 1 {
                        break;
                    }
                }
            }
        }
    }

    let max_u8 = unsafe { hmax_u8_avx2(v_max) };
    if u16::from(max_u8) + u16::from(prof.bias) >= 255 {
        None
    } else {
        Some(i32::from(max_u8))
    }
}

#[target_feature(enable = "avx2")]
unsafe fn score_i16_avx2(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: i16,
    gap_ext: i16,
    scratch: &mut SwScratch,
    track_goal: Option<i32>,
) -> (i32, usize, usize) {
    let segs = prof.segs_i16;
    let stride = segs * I16_LANES;
    scratch.prep_i16(stride);

    let h_ptr = scratch.h_i16.as_mut_ptr();
    let e_ptr = scratch.e_i16.as_mut_ptr();
    let prof_ptr = prof.prof_i16.as_ptr();

    let v_zero = _mm256_setzero_si256();
    let v_oe = _mm256_set1_epi16(gap_oe);
    let v_ext = _mm256_set1_epi16(gap_ext);

    let want_end = track_goal.is_some();
    let stop_at = track_goal.unwrap_or(0);
    let mut best_sc = 0i16;
    let mut best_qe = 0usize;
    let mut best_te = 0usize;
    let mut v_all_max = v_zero;

    for (j, &tb) in target.iter().enumerate() {
        let tc = SYM_LUT[tb as usize] as usize;
        let p_row = unsafe { prof_ptr.add(tc * stride) };

        let last_h =
            unsafe { _mm256_loadu_si256(h_ptr.add((segs - 1) * I16_LANES) as *const __m256i) };
        let mut v_h = unsafe { shift_left_1_i16_avx2(last_h) };
        let mut v_f = v_zero;
        let mut v_col_max = v_zero;

        for seg in 0..segs {
            let off = seg * I16_LANES;
            let v_p = unsafe { _mm256_loadu_si256(p_row.add(off) as *const __m256i) };
            let m = _mm256_max_epi16(_mm256_adds_epi16(v_h, v_p), v_zero);
            let v_e = unsafe { _mm256_loadu_si256(e_ptr.add(off) as *const __m256i) };

            let mut h = _mm256_max_epi16(m, v_e);
            h = _mm256_max_epi16(h, v_f);
            v_col_max = _mm256_max_epi16(v_col_max, h);

            v_h = unsafe { _mm256_loadu_si256(h_ptr.add(off) as *const __m256i) };
            unsafe { _mm256_storeu_si256(h_ptr.add(off) as *mut __m256i, h) };

            let h_open = _mm256_max_epi16(_mm256_subs_epi16(h, v_oe), v_zero);
            let e_next = _mm256_max_epi16(
                h_open,
                _mm256_max_epi16(_mm256_subs_epi16(v_e, v_ext), v_zero),
            );
            unsafe { _mm256_storeu_si256(e_ptr.add(off) as *mut __m256i, e_next) };
            v_f = _mm256_max_epi16(
                h_open,
                _mm256_max_epi16(_mm256_subs_epi16(v_f, v_ext), v_zero),
            );
        }

        v_f = unsafe { shift_left_1_i16_avx2(v_f) };
        let mut k = 0usize;
        loop {
            let off = k * I16_LANES;
            let h_old = unsafe { _mm256_loadu_si256(h_ptr.add(off) as *const __m256i) };
            let thresh = _mm256_max_epi16(_mm256_subs_epi16(h_old, v_oe), v_zero);
            let gt = _mm256_cmpgt_epi16(v_f, thresh);
            if _mm256_testz_si256(gt, gt) == 1 {
                break;
            }
            let h_new = _mm256_max_epi16(h_old, v_f);
            unsafe { _mm256_storeu_si256(h_ptr.add(off) as *mut __m256i, h_new) };
            let e_old = unsafe { _mm256_loadu_si256(e_ptr.add(off) as *const __m256i) };
            let h_open = _mm256_max_epi16(_mm256_subs_epi16(h_new, v_oe), v_zero);
            unsafe {
                _mm256_storeu_si256(
                    e_ptr.add(off) as *mut __m256i,
                    _mm256_max_epi16(e_old, h_open),
                );
            }
            v_col_max = _mm256_max_epi16(v_col_max, h_new);

            v_f = _mm256_max_epi16(_mm256_subs_epi16(v_f, v_ext), v_zero);
            k += 1;
            if k == segs {
                k = 0;
                v_f = unsafe { shift_left_1_i16_avx2(v_f) };
            }
        }

        if want_end {
            let col_max = unsafe { hmax_i16_avx2(v_col_max) };
            if col_max > best_sc {
                best_sc = col_max;
                best_te = j + 1;
                best_qe = find_qe_in_striped_i16(&scratch.h_i16, segs, prof.q_len, col_max);
                if stop_at > 0 && i32::from(best_sc) >= stop_at {
                    return (i32::from(best_sc), best_qe, best_te);
                }
            }
        } else {
            v_all_max = _mm256_max_epi16(v_all_max, v_col_max);
        }
    }

    if !want_end {
        best_sc = unsafe { hmax_i16_avx2(v_all_max) };
    }
    (i32::from(best_sc), best_qe, best_te)
}
