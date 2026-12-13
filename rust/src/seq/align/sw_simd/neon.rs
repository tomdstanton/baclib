//! `aarch64` NEON (`16 x u8`, dual-target `2 x 16 x u8`, & `8 x i16`) Farrar striped Smith-Waterman-Gotoh inner loops.

use std::arch::aarch64::*;

use super::{I16_LANES, N_ALPHA, SYM_LUT, StripedQueryProfile, SwScratch, find_qe_in_striped_i16};

#[inline]
pub(super) fn score_u8_dispatch(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: u8,
    gap_ext: u8,
    scratch: &mut SwScratch,
) -> Option<i32> {
    unsafe { score_u8_neon(prof, target, gap_oe, gap_ext, scratch) }
}

#[inline]
pub(super) fn score_u8_pair_dispatch(
    prof: &StripedQueryProfile,
    t0: &[u8],
    t1: &[u8],
    gap_oe: u8,
    gap_ext: u8,
    scratch: &mut SwScratch,
) -> (Option<i32>, Option<i32>) {
    unsafe { score_u8_pair_neon(prof, t0, t1, gap_oe, gap_ext, scratch) }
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
    unsafe { score_i16_neon(prof, target, gap_oe, gap_ext, scratch, track_goal) }
}

#[inline(always)]
unsafe fn is_zero_u8_neon(v: uint8x16_t) -> bool {
    let w = unsafe { vreinterpretq_u64_u8(v) };
    (unsafe { vgetq_lane_u64(w, 0) } | unsafe { vgetq_lane_u64(w, 1) }) == 0
}

#[inline(always)]
unsafe fn step_col_u8_neon(
    tc: usize,
    segs: usize,
    prof_vecs: &[uint8x16_t],
    h_vecs: &mut [uint8x16_t],
    e_vecs: &mut [uint8x16_t],
    v_bias: uint8x16_t,
    v_oe: uint8x16_t,
    v_ext: uint8x16_t,
    v_max: &mut uint8x16_t,
) {
    let v_zero = unsafe { vdupq_n_u8(0) };
    let p_row = unsafe { prof_vecs.get_unchecked(tc * segs..(tc + 1) * segs) };
    let last_h = unsafe { *h_vecs.get_unchecked(segs - 1) };
    let mut v_h = unsafe { vextq_u8(v_zero, last_h, 15) };
    let mut v_f = v_zero;

    for seg in 0..segs {
        let v_p = unsafe { *p_row.get_unchecked(seg) };
        let m = unsafe { vqsubq_u8(vqaddq_u8(v_h, v_p), v_bias) };
        let v_e = unsafe { *e_vecs.get_unchecked(seg) };

        let a = unsafe { vmaxq_u8(m, v_e) };
        let a_open = unsafe { vqsubq_u8(a, v_oe) };
        let h = unsafe { vmaxq_u8(a, v_f) };
        *v_max = unsafe { vmaxq_u8(*v_max, h) };

        v_h = unsafe { *h_vecs.get_unchecked(seg) };
        unsafe { *h_vecs.get_unchecked_mut(seg) = h };

        let h_open = unsafe { vqsubq_u8(h, v_oe) };
        unsafe { *e_vecs.get_unchecked_mut(seg) = vmaxq_u8(h_open, vqsubq_u8(v_e, v_ext)) };
        v_f = unsafe { vmaxq_u8(a_open, vqsubq_u8(v_f, v_ext)) };
    }

    v_f = unsafe { vextq_u8(v_zero, v_f, 15) };
    if !unsafe { is_zero_u8_neon(v_f) } {
        let mut k = 0usize;
        loop {
            let h_old = unsafe { *h_vecs.get_unchecked(k) };
            let thresh = unsafe { vqsubq_u8(h_old, v_oe) };
            if unsafe { is_zero_u8_neon(vqsubq_u8(v_f, thresh)) } {
                break;
            }
            let h_new = unsafe { vmaxq_u8(h_old, v_f) };
            unsafe { *h_vecs.get_unchecked_mut(k) = h_new };
            let e_old = unsafe { *e_vecs.get_unchecked(k) };
            unsafe { *e_vecs.get_unchecked_mut(k) = vmaxq_u8(e_old, vqsubq_u8(h_new, v_oe)) };
            *v_max = unsafe { vmaxq_u8(*v_max, h_new) };

            v_f = unsafe { vqsubq_u8(v_f, v_ext) };
            k += 1;
            if k == segs {
                k = 0;
                v_f = unsafe { vextq_u8(v_zero, v_f, 15) };
                if unsafe { is_zero_u8_neon(v_f) } {
                    break;
                }
            }
        }
    }
}

unsafe fn score_u8_neon(
    prof: &StripedQueryProfile,
    target: &[u8],
    gap_oe: u8,
    gap_ext: u8,
    scratch: &mut SwScratch,
) -> Option<i32> {
    let segs = prof.segs_u8;
    scratch.prep_u8(segs);

    let h_vecs = unsafe {
        core::slice::from_raw_parts_mut(scratch.h_u8.as_mut_ptr() as *mut uint8x16_t, segs)
    };
    let e_vecs = unsafe {
        core::slice::from_raw_parts_mut(scratch.e_u8.as_mut_ptr() as *mut uint8x16_t, segs)
    };
    let prof_vecs = unsafe {
        core::slice::from_raw_parts(prof.prof_u8.as_ptr() as *const uint8x16_t, N_ALPHA * segs)
    };

    let v_bias = unsafe { vdupq_n_u8(prof.bias) };
    let v_oe = unsafe { vdupq_n_u8(gap_oe) };
    let v_ext = unsafe { vdupq_n_u8(gap_ext) };
    let mut v_max = unsafe { vdupq_n_u8(0) };

    for &tb in target {
        let tc = SYM_LUT[tb as usize] as usize;
        unsafe {
            step_col_u8_neon(
                tc, segs, prof_vecs, h_vecs, e_vecs, v_bias, v_oe, v_ext, &mut v_max,
            );
        }
    }

    let max_u8 = unsafe { vmaxvq_u8(v_max) };
    if u16::from(max_u8) + u16::from(prof.bias) >= 255 {
        None
    } else {
        Some(i32::from(max_u8))
    }
}

unsafe fn score_u8_pair_neon(
    prof: &StripedQueryProfile,
    t0: &[u8],
    t1: &[u8],
    gap_oe: u8,
    gap_ext: u8,
    scratch: &mut SwScratch,
) -> (Option<i32>, Option<i32>) {
    let segs = prof.segs_u8;
    scratch.prep_u8_dual(segs);

    let h0 = unsafe {
        core::slice::from_raw_parts_mut(scratch.h_u8.as_mut_ptr() as *mut uint8x16_t, segs)
    };
    let e0 = unsafe {
        core::slice::from_raw_parts_mut(scratch.e_u8.as_mut_ptr() as *mut uint8x16_t, segs)
    };
    let h1 = unsafe {
        core::slice::from_raw_parts_mut(scratch.h2_u8.as_mut_ptr() as *mut uint8x16_t, segs)
    };
    let e1 = unsafe {
        core::slice::from_raw_parts_mut(scratch.e2_u8.as_mut_ptr() as *mut uint8x16_t, segs)
    };
    let prof_vecs = unsafe {
        core::slice::from_raw_parts(prof.prof_u8.as_ptr() as *const uint8x16_t, N_ALPHA * segs)
    };

    let v_zero = unsafe { vdupq_n_u8(0) };
    let v_bias = unsafe { vdupq_n_u8(prof.bias) };
    let v_oe = unsafe { vdupq_n_u8(gap_oe) };
    let v_ext = unsafe { vdupq_n_u8(gap_ext) };
    let mut v_max0 = v_zero;
    let mut v_max1 = v_zero;

    let common = t0.len().min(t1.len());
    for j in 0..common {
        let tc0 = SYM_LUT[t0[j] as usize] as usize;
        let tc1 = SYM_LUT[t1[j] as usize] as usize;
        let p_row0 = unsafe { prof_vecs.get_unchecked(tc0 * segs..(tc0 + 1) * segs) };
        let p_row1 = unsafe { prof_vecs.get_unchecked(tc1 * segs..(tc1 + 1) * segs) };

        let mut vh0 = unsafe { vextq_u8(v_zero, *h0.get_unchecked(segs - 1), 15) };
        let mut vh1 = unsafe { vextq_u8(v_zero, *h1.get_unchecked(segs - 1), 15) };
        let mut vf0 = v_zero;
        let mut vf1 = v_zero;

        for seg in 0..segs {
            let vp0 = unsafe { *p_row0.get_unchecked(seg) };
            let vp1 = unsafe { *p_row1.get_unchecked(seg) };
            let m0 = unsafe { vqsubq_u8(vqaddq_u8(vh0, vp0), v_bias) };
            let m1 = unsafe { vqsubq_u8(vqaddq_u8(vh1, vp1), v_bias) };
            let ve0 = unsafe { *e0.get_unchecked(seg) };
            let ve1 = unsafe { *e1.get_unchecked(seg) };

            let a0 = unsafe { vmaxq_u8(m0, ve0) };
            let a1 = unsafe { vmaxq_u8(m1, ve1) };
            let ao0 = unsafe { vqsubq_u8(a0, v_oe) };
            let ao1 = unsafe { vqsubq_u8(a1, v_oe) };

            let hn0 = unsafe { vmaxq_u8(a0, vf0) };
            let hn1 = unsafe { vmaxq_u8(a1, vf1) };
            v_max0 = unsafe { vmaxq_u8(v_max0, hn0) };
            v_max1 = unsafe { vmaxq_u8(v_max1, hn1) };

            vh0 = unsafe { *h0.get_unchecked(seg) };
            vh1 = unsafe { *h1.get_unchecked(seg) };
            unsafe {
                *h0.get_unchecked_mut(seg) = hn0;
                *h1.get_unchecked_mut(seg) = hn1;
            }

            let ho0 = unsafe { vqsubq_u8(hn0, v_oe) };
            let ho1 = unsafe { vqsubq_u8(hn1, v_oe) };
            unsafe {
                *e0.get_unchecked_mut(seg) = vmaxq_u8(ho0, vqsubq_u8(ve0, v_ext));
                *e1.get_unchecked_mut(seg) = vmaxq_u8(ho1, vqsubq_u8(ve1, v_ext));
            }
            vf0 = unsafe { vmaxq_u8(ao0, vqsubq_u8(vf0, v_ext)) };
            vf1 = unsafe { vmaxq_u8(ao1, vqsubq_u8(vf1, v_ext)) };
        }

        vf0 = unsafe { vextq_u8(v_zero, vf0, 15) };
        if !unsafe { is_zero_u8_neon(vf0) } {
            let mut k = 0usize;
            loop {
                let h_old = unsafe { *h0.get_unchecked(k) };
                if unsafe { is_zero_u8_neon(vqsubq_u8(vf0, vqsubq_u8(h_old, v_oe))) } {
                    break;
                }
                let hn = unsafe { vmaxq_u8(h_old, vf0) };
                unsafe { *h0.get_unchecked_mut(k) = hn };
                let eo = unsafe { *e0.get_unchecked(k) };
                unsafe { *e0.get_unchecked_mut(k) = vmaxq_u8(eo, vqsubq_u8(hn, v_oe)) };
                v_max0 = unsafe { vmaxq_u8(v_max0, hn) };
                vf0 = unsafe { vqsubq_u8(vf0, v_ext) };
                k += 1;
                if k == segs {
                    k = 0;
                    vf0 = unsafe { vextq_u8(v_zero, vf0, 15) };
                    if unsafe { is_zero_u8_neon(vf0) } {
                        break;
                    }
                }
            }
        }

        vf1 = unsafe { vextq_u8(v_zero, vf1, 15) };
        if !unsafe { is_zero_u8_neon(vf1) } {
            let mut k = 0usize;
            loop {
                let h_old = unsafe { *h1.get_unchecked(k) };
                if unsafe { is_zero_u8_neon(vqsubq_u8(vf1, vqsubq_u8(h_old, v_oe))) } {
                    break;
                }
                let hn = unsafe { vmaxq_u8(h_old, vf1) };
                unsafe { *h1.get_unchecked_mut(k) = hn };
                let eo = unsafe { *e1.get_unchecked(k) };
                unsafe { *e1.get_unchecked_mut(k) = vmaxq_u8(eo, vqsubq_u8(hn, v_oe)) };
                v_max1 = unsafe { vmaxq_u8(v_max1, hn) };
                vf1 = unsafe { vqsubq_u8(vf1, v_ext) };
                k += 1;
                if k == segs {
                    k = 0;
                    vf1 = unsafe { vextq_u8(v_zero, vf1, 15) };
                    if unsafe { is_zero_u8_neon(vf1) } {
                        break;
                    }
                }
            }
        }
    }

    for &tb in &t0[common..] {
        let tc = SYM_LUT[tb as usize] as usize;
        unsafe {
            step_col_u8_neon(
                tc,
                segs,
                prof_vecs,
                h0,
                e0,
                v_bias,
                v_oe,
                v_ext,
                &mut v_max0,
            );
        }
    }
    for &tb in &t1[common..] {
        let tc = SYM_LUT[tb as usize] as usize;
        unsafe {
            step_col_u8_neon(
                tc,
                segs,
                prof_vecs,
                h1,
                e1,
                v_bias,
                v_oe,
                v_ext,
                &mut v_max1,
            );
        }
    }

    let m0 = unsafe { vmaxvq_u8(v_max0) };
    let m1 = unsafe { vmaxvq_u8(v_max1) };
    let r0 = if u16::from(m0) + u16::from(prof.bias) >= 255 {
        None
    } else {
        Some(i32::from(m0))
    };
    let r1 = if u16::from(m1) + u16::from(prof.bias) >= 255 {
        None
    } else {
        Some(i32::from(m1))
    };
    (r0, r1)
}

unsafe fn score_i16_neon(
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

    let v_zero = unsafe { vdupq_n_s16(0) };
    let v_oe = unsafe { vdupq_n_s16(gap_oe) };
    let v_ext = unsafe { vdupq_n_s16(gap_ext) };

    let want_end = track_goal.is_some();
    let stop_at = track_goal.unwrap_or(0);
    let mut best_sc = 0i16;
    let mut best_qe = 0usize;
    let mut best_te = 0usize;
    let mut v_all_max = v_zero;

    for (j, &tb) in target.iter().enumerate() {
        let tc = SYM_LUT[tb as usize] as usize;
        let p_row = unsafe { prof_ptr.add(tc * stride) };

        let last_h = unsafe { vld1q_s16(h_ptr.add((segs - 1) * I16_LANES)) };
        let mut v_h = unsafe { vextq_s16(v_zero, last_h, 7) };
        let mut v_f = v_zero;
        let mut v_col_max = v_zero;

        for seg in 0..segs {
            let off = seg * I16_LANES;
            let v_p = unsafe { vld1q_s16(p_row.add(off)) };
            let m = unsafe { vmaxq_s16(vqaddq_s16(v_h, v_p), v_zero) };
            let v_e = unsafe { vld1q_s16(e_ptr.add(off)) };

            let mut h = unsafe { vmaxq_s16(m, v_e) };
            h = unsafe { vmaxq_s16(h, v_f) };
            v_col_max = unsafe { vmaxq_s16(v_col_max, h) };

            v_h = unsafe { vld1q_s16(h_ptr.add(off)) };
            unsafe { vst1q_s16(h_ptr.add(off), h) };

            let h_open = unsafe { vmaxq_s16(vqsubq_s16(h, v_oe), v_zero) };
            let e_next = unsafe { vmaxq_s16(h_open, vmaxq_s16(vqsubq_s16(v_e, v_ext), v_zero)) };
            unsafe { vst1q_s16(e_ptr.add(off), e_next) };
            v_f = unsafe { vmaxq_s16(h_open, vmaxq_s16(vqsubq_s16(v_f, v_ext), v_zero)) };
        }

        v_f = unsafe { vextq_s16(v_zero, v_f, 7) };
        let mut k = 0usize;
        loop {
            let off = k * I16_LANES;
            let h_old = unsafe { vld1q_s16(h_ptr.add(off)) };
            let thresh = unsafe { vmaxq_s16(vqsubq_s16(h_old, v_oe), v_zero) };
            if unsafe { vmaxvq_u16(vcgtq_s16(v_f, thresh)) } == 0 {
                break;
            }
            let h_new = unsafe { vmaxq_s16(h_old, v_f) };
            unsafe { vst1q_s16(h_ptr.add(off), h_new) };
            let e_old = unsafe { vld1q_s16(e_ptr.add(off)) };
            let h_open = unsafe { vmaxq_s16(vqsubq_s16(h_new, v_oe), v_zero) };
            unsafe { vst1q_s16(e_ptr.add(off), vmaxq_s16(e_old, h_open)) };
            v_col_max = unsafe { vmaxq_s16(v_col_max, h_new) };

            v_f = unsafe { vmaxq_s16(vqsubq_s16(v_f, v_ext), v_zero) };
            k += 1;
            if k == segs {
                k = 0;
                v_f = unsafe { vextq_s16(v_zero, v_f, 7) };
            }
        }

        if want_end {
            let col_max = unsafe { vmaxvq_s16(v_col_max) };
            if col_max > best_sc {
                best_sc = col_max;
                best_te = j + 1;
                best_qe = find_qe_in_striped_i16(&scratch.h_i16, segs, prof.q_len, col_max);
                if stop_at > 0 && i32::from(best_sc) >= stop_at {
                    return (i32::from(best_sc), best_qe, best_te);
                }
            }
        } else {
            v_all_max = unsafe { vmaxq_s16(v_all_max, v_col_max) };
        }
    }

    if !want_end {
        best_sc = unsafe { vmaxvq_s16(v_all_max) };
    }
    (i32::from(best_sc), best_qe, best_te)
}
