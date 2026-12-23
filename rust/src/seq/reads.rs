//! Parallel `Reads` quality extraction, SIMD Phred QC statistics, and window/tail quality trimming.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::ptr;

use crate::soa::buf::{BlBuf, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::reverse_bytes_simd;

pub(crate) const READ_MATE_MASK: u32 = 0x3;
pub(crate) const READ_MATE_R1: u32 = 1;
pub(crate) const READ_MATE_R2: u32 = 2;
pub(crate) const READ_ORIENT_SHIFT: u32 = 2;
pub(crate) const READ_ORIENT_MASK: u32 = 0x3;
pub(crate) const READ_ORIENT_FR: u32 = 1;
pub(crate) const READ_ORIENT_RF: u32 = 2;
pub(crate) const READ_ORIENT_FF: u32 = 3;
pub(crate) const READ_PAIR_TAG_SHIFT: u32 = 16;

/// If `(infos[idx], infos[idx + 1])` is an intact `(R1, R2)` mate pair sharing a non-zero
/// `pair_tag`, return its orientation code (defaulting `0` to `READ_ORIENT_FR`).
#[inline]
pub(crate) fn intact_pair_orient(infos: &[u32], idx: usize) -> Option<u32> {
    if idx + 1 >= infos.len() {
        return None;
    }
    let a = unsafe { *infos.get_unchecked(idx) };
    let b = unsafe { *infos.get_unchecked(idx + 1) };
    let tag_a = a >> READ_PAIR_TAG_SHIFT;
    if tag_a != 0
        && (a & READ_MATE_MASK) == READ_MATE_R1
        && (b & READ_MATE_MASK) == READ_MATE_R2
        && tag_a == (b >> READ_PAIR_TAG_SHIFT)
    {
        let orient = (a >> READ_ORIENT_SHIFT) & READ_ORIENT_MASK;
        Some(if orient == 0 { READ_ORIENT_FR } else { orient })
    } else {
        None
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_reads_extract_quals(
    quals_ptr: *const u8,
    quals_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_seqs: usize,
    indices_ptr: *const i32,
    starts_ptr: *const i32,
    ends_ptr: *const i32,
    strands_ptr: *const i8,
    n_out: usize,
    out_offs_ptr: *const i32,
    out_lens_ptr: *const i32,
) -> BlBuf {
    if n_out == 0
        || indices_ptr.is_null()
        || starts_ptr.is_null()
        || ends_ptr.is_null()
        || strands_ptr.is_null()
        || out_offs_ptr.is_null()
        || out_lens_ptr.is_null()
    {
        return BlBuf::empty::<u8>();
    }
    let quals = unsafe { slice_or_empty(quals_ptr, quals_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_seqs) };
    let parent_lens = unsafe { slice_or_empty(lengths_ptr, n_seqs) };
    let indices = unsafe { slice_or_empty(indices_ptr, n_out) };
    let starts = unsafe { slice_or_empty(starts_ptr, n_out) };
    let ends = unsafe { slice_or_empty(ends_ptr, n_out) };
    let strands = unsafe { slice_or_empty(strands_ptr, n_out) };
    let out_offs = unsafe { slice_or_empty(out_offs_ptr, n_out) };
    let out_lens = unsafe { slice_or_empty(out_lens_ptr, n_out) };

    let mut total_len = 0usize;
    for i in 0..n_out {
        let ln = out_lens[i].max(0) as usize;
        if ln > 0 && out_offs[i] >= 0 {
            total_len = total_len.max((out_offs[i] as usize).saturating_add(ln));
        }
    }
    let out_q = unsafe {
        alloc_vec_with::<u8>(total_len, |raw_q_p| {
            let dq = SendMutPtr(raw_q_p);
            parallel_for(n_out, 256, |is, ie| {
                for i in is..ie {
                    let ln_i = *out_lens.get_unchecked(i);
                    let off_i = *out_offs.get_unchecked(i);
                    if ln_i <= 0 || off_i < 0 {
                        continue;
                    }
                    let ln = ln_i as usize;
                    let dst_off = off_i as usize;
                    if dst_off.saturating_add(ln) > total_len {
                        continue;
                    }
                    let tid_i = *indices.get_unchecked(i);
                    if tid_i < 0 || (tid_i as usize) >= n_seqs {
                        ptr::write_bytes(dq.ptr().add(dst_off), 0, ln);
                        continue;
                    }
                    let t_idx = tid_i as usize;
                    let base_off = (*offsets.get_unchecked(t_idx)).max(0) as usize;
                    let p_len = (*parent_lens.get_unchecked(t_idx)).max(0) as usize;
                    let p_end = base_off.saturating_add(p_len).min(quals.len());
                    if base_off >= p_end {
                        ptr::write_bytes(dq.ptr().add(dst_off), 0, ln);
                        continue;
                    }
                    let parent = &quals[base_off..p_end];
                    let eff_plen = parent.len();
                    let st = (*starts.get_unchecked(i)).max(0) as usize;
                    let req_end = (*ends.get_unchecked(i)).max(0) as usize;
                    if req_end <= st || st >= eff_plen {
                        ptr::write_bytes(dq.ptr().add(dst_off), 0, ln);
                        continue;
                    }
                    let dst = std::slice::from_raw_parts_mut(dq.ptr().add(dst_off), ln);
                    if st + ln <= eff_plen {
                        let src = &parent[st..st + ln];
                        if *strands.get_unchecked(i) >= 0 {
                            dst.copy_from_slice(src);
                        } else {
                            reverse_bytes_simd(src, dst);
                        }
                    } else {
                        let mut written = 0usize;
                        let mut cur = st;
                        while written < ln {
                            let chunk = (eff_plen - cur).min(ln - written);
                            dst[written..written + chunk]
                                .copy_from_slice(&parent[cur..cur + chunk]);
                            written += chunk;
                            cur = 0;
                        }
                        if *strands.get_unchecked(i) < 0 {
                            dst.reverse();
                        }
                    }
                }
            });
        })
    };

    BlBuf::from_vec(out_q)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reads_qc_avx2_prefix(qs: &[u8], err_f32: &[f32; 256]) -> (usize, f64, usize) {
    let n = qs.len();
    let qp = qs.as_ptr();
    let ep = err_f32.as_ptr();
    let vz = _mm256_setzero_si256();
    let mut q_sum = 0usize;
    let mut ee_acc = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(qp.add(j) as *const __m256i) };
        let sad = _mm256_sad_epu8(v, vz);
        q_sum += (_mm256_extract_epi64(sad, 0)
            + _mm256_extract_epi64(sad, 1)
            + _mm256_extract_epi64(sad, 2)
            + _mm256_extract_epi64(sad, 3)) as usize;
        for blk in 0..4 {
            let sub8 = unsafe { _mm_loadl_epi64(qp.add(j + blk * 8) as *const __m128i) };
            let idx8 = _mm256_cvtepu8_epi32(sub8);
            let ef = unsafe { _mm256_i32gather_ps::<4>(ep, idx8) };
            ee_acc = _mm256_add_pd(ee_acc, _mm256_cvtps_pd(_mm256_castps256_ps128(ef)));
            ee_acc = _mm256_add_pd(ee_acc, _mm256_cvtps_pd(_mm256_extractf128_ps(ef, 1)));
        }
        j += 32;
    }
    let mut arr = [0.0f64; 4];
    unsafe { _mm256_storeu_pd(arr.as_mut_ptr(), ee_acc) };
    (q_sum, (arr[0] + arr[1]) + (arr[2] + arr[3]), j)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_reads_qc_stats(
    quals_ptr: *const u8,
    quals_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_seqs: usize,
    err_lut_ptr: *const f64,
    out_means_ptr: *mut f32,
    out_ees_ptr: *mut f32,
) {
    if n_seqs == 0 || err_lut_ptr.is_null() {
        return;
    }
    let quals = unsafe { slice_or_empty(quals_ptr, quals_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_seqs) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_seqs) };
    let err_lut: &[f64; 256] = unsafe { &*(err_lut_ptr as *const [f64; 256]) };
    let mut err_f32 = [0.0f32; 256];
    for q in 0..256 {
        err_f32[q] = err_lut[q] as f32;
    }
    // Pre-split byte planes for Phred 0..63 16-lane NEON `vqtbl4q_u8` f32 lookup
    #[cfg(target_arch = "aarch64")]
    let mut planes = [[0u8; 64]; 4];
    #[cfg(target_arch = "aarch64")]
    for q in 0..64 {
        let b = err_f32[q].to_ne_bytes();
        planes[0][q] = b[0];
        planes[1][q] = b[1];
        planes[2][q] = b[2];
        planes[3][q] = b[3];
    }

    let p_m = SendMutPtr(out_means_ptr);
    let p_e = SendMutPtr(out_ees_ptr);

    parallel_for(n_seqs, 256, |is, ie| {
        #[cfg(target_arch = "aarch64")]
        let (t_b0, t_b1, t_b2, t_b3) = unsafe {
            let load64 = |p: *const u8| {
                uint8x16x4_t(
                    vld1q_u8(p),
                    vld1q_u8(p.add(16)),
                    vld1q_u8(p.add(32)),
                    vld1q_u8(p.add(48)),
                )
            };
            (
                load64(planes[0].as_ptr()),
                load64(planes[1].as_ptr()),
                load64(planes[2].as_ptr()),
                load64(planes[3].as_ptr()),
            )
        };

        for i in is..ie {
            let ln = unsafe { *lengths.get_unchecked(i) }.max(0) as usize;
            if ln == 0 {
                if !p_m.ptr().is_null() {
                    unsafe { *p_m.ptr().add(i) = 0.0 };
                }
                if !p_e.ptr().is_null() {
                    unsafe { *p_e.ptr().add(i) = 0.0 };
                }
                continue;
            }
            let off = unsafe { *offsets.get_unchecked(i) }.max(0) as usize;
            let end = (off + ln).min(quals.len());
            let qs = &quals[off..end];
            let mut q_sum = 0usize;
            let mut ee_sum = 0.0f64;
            let mut j = 0usize;

            #[cfg(target_arch = "aarch64")]
            unsafe {
                let qp = qs.as_ptr();
                let mut v_ee = vdupq_n_f32(0.0);
                while j + 16 <= qs.len() {
                    let v = vld1q_u8(qp.add(j));
                    q_sum += vaddlvq_u8(v) as usize;
                    if vmaxvq_u8(v) < 64 {
                        let p0 = vqtbl4q_u8(t_b0, v);
                        let p1 = vqtbl4q_u8(t_b1, v);
                        let p2 = vqtbl4q_u8(t_b2, v);
                        let p3 = vqtbl4q_u8(t_b3, v);
                        let w01_lo = vzip1q_u8(p0, p1);
                        let w01_hi = vzip2q_u8(p0, p1);
                        let w23_lo = vzip1q_u8(p2, p3);
                        let w23_hi = vzip2q_u8(p2, p3);
                        let f0 = vreinterpretq_f32_u16(vzip1q_u16(
                            vreinterpretq_u16_u8(w01_lo),
                            vreinterpretq_u16_u8(w23_lo),
                        ));
                        let f1 = vreinterpretq_f32_u16(vzip2q_u16(
                            vreinterpretq_u16_u8(w01_lo),
                            vreinterpretq_u16_u8(w23_lo),
                        ));
                        let f2 = vreinterpretq_f32_u16(vzip1q_u16(
                            vreinterpretq_u16_u8(w01_hi),
                            vreinterpretq_u16_u8(w23_hi),
                        ));
                        let f3 = vreinterpretq_f32_u16(vzip2q_u16(
                            vreinterpretq_u16_u8(w01_hi),
                            vreinterpretq_u16_u8(w23_hi),
                        ));
                        v_ee = vaddq_f32(v_ee, vaddq_f32(vaddq_f32(f0, f1), vaddq_f32(f2, f3)));
                    } else {
                        for k in 0..16 {
                            ee_sum += *err_lut.get_unchecked(*qp.add(j + k) as usize);
                        }
                    }
                    j += 16;
                }
                ee_sum += f64::from(vaddvq_f32(v_ee));
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    let (qs_a, ee_a, next_j) = unsafe { reads_qc_avx2_prefix(qs, &err_f32) };
                    q_sum += qs_a;
                    ee_sum += ee_a;
                    j = next_j;
                }
            }

            while j < qs.len() {
                let qv = unsafe { *qs.get_unchecked(j) } as usize;
                q_sum += qv;
                ee_sum += unsafe { *err_lut.get_unchecked(qv) };
                j += 1;
            }

            if !p_m.ptr().is_null() {
                unsafe { *p_m.ptr().add(i) = ((q_sum as f64) / (ln as f64)) as f32 };
            }
            if !p_e.ptr().is_null() {
                unsafe { *p_e.ptr().add(i) = ee_sum as f32 };
            }
        }
    });
}
