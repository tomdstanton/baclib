//! Hardware-accelerated sequence reverse-complement, FASTQ packing/formatting, LCP, and diagonal scoring.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Hardware-accelerated reverse-complement (`dst[i] = comp_lut[src[n - 1 - i]]`) at 16–32 B/iter.
#[inline]
pub fn reverse_complement_slice(src: &[u8], dst: &mut [u8], comp_lut: &[u8; 256]) {
    let n = src.len();
    debug_assert_eq!(dst.len(), n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let lp = comp_lut.as_ptr();
        let lo_tbl = uint8x16x4_t(
            vld1q_u8(lp),
            vld1q_u8(lp.add(16)),
            vld1q_u8(lp.add(32)),
            vld1q_u8(lp.add(48)),
        );
        let hi_tbl = uint8x16x4_t(
            vld1q_u8(lp.add(64)),
            vld1q_u8(lp.add(80)),
            vld1q_u8(lp.add(96)),
            vld1q_u8(lp.add(112)),
        );
        let v_64 = vdupq_n_u8(64);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let v = vld1q_u8(sp.add(n - 16 - i));
            let r64 = vrev64q_u8(v);
            let rev = vextq_u8(r64, r64, 8);
            if vmaxvq_u8(rev) < 128 {
                let m = vorrq_u8(
                    vqtbl4q_u8(lo_tbl, rev),
                    vqtbl4q_u8(hi_tbl, vsubq_u8(rev, v_64)),
                );
                vst1q_u8(dp.add(i), m);
            } else {
                for k in 0..16 {
                    let b = *sp.add(n - 1 - (i + k));
                    *dp.add(i + k) = *comp_lut.get_unchecked(b as usize);
                }
            }
            i += 16;
        }
        while i < n {
            let b = *sp.add(n - 1 - i);
            *dp.add(i) = *comp_lut.get_unchecked(b as usize);
            i += 1;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                reverse_complement_avx2(src, dst, comp_lut);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        unsafe {
            let b = *src.get_unchecked(n - 1 - i);
            *dst.get_unchecked_mut(i) = *comp_lut.get_unchecked(b as usize);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reverse_complement_avx2(src: &[u8], dst: &mut [u8], comp_lut: &[u8; 256]) {
    let n = src.len();
    let lp = comp_lut.as_ptr();
    let q0 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp as *const __m128i) });
    let q1 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(16) as *const __m128i) });
    let q2 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(32) as *const __m128i) });
    let q3 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(48) as *const __m128i) });
    let q4 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(64) as *const __m128i) });
    let q5 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(80) as *const __m128i) });
    let q6 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(96) as *const __m128i) });
    let q7 = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lp.add(112) as *const __m128i) });
    let v_0f = _mm256_set1_epi8(0x0F);
    let rev16 = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6,
        5, 4, 3, 2, 1, 0,
    );
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        let raw = unsafe { _mm256_loadu_si256(sp.add(n - 32 - i) as *const __m256i) };
        let r = _mm256_shuffle_epi8(raw, rev16);
        let v = _mm256_permute2x128_si256(r, r, 0x01);
        if _mm256_movemask_epi8(v) == 0 {
            let nib = _mm256_and_si256(v, v_0f);
            let m4 = _mm256_slli_epi16(v, 3);
            let m5 = _mm256_slli_epi16(v, 2);
            let m6 = _mm256_slli_epi16(v, 1);
            let p01 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(q0, nib),
                _mm256_shuffle_epi8(q1, nib),
                m4,
            );
            let p23 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(q2, nib),
                _mm256_shuffle_epi8(q3, nib),
                m4,
            );
            let p45 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(q4, nib),
                _mm256_shuffle_epi8(q5, nib),
                m4,
            );
            let p67 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(q6, nib),
                _mm256_shuffle_epi8(q7, nib),
                m4,
            );
            let lo = _mm256_blendv_epi8(p01, p23, m5);
            let hi = _mm256_blendv_epi8(p45, p67, m5);
            let res = _mm256_blendv_epi8(lo, hi, m6);
            unsafe {
                _mm256_storeu_si256(dp.add(i) as *mut __m256i, res);
            }
        } else {
            for k in 0..32 {
                unsafe {
                    let b = *sp.add(n - 1 - (i + k));
                    *dp.add(i + k) = *comp_lut.get_unchecked(b as usize);
                }
            }
        }
        i += 32;
    }
    while i < n {
        unsafe {
            let b = *sp.add(n - 1 - i);
            *dp.add(i) = *comp_lut.get_unchecked(b as usize);
        }
        i += 1;
    }
}

#[inline]
pub fn reverse_complement_into(src: &[u8], comp_lut: &[u8; 256], dst: &mut Vec<u8>) {
    let n = src.len();
    dst.clear();
    dst.reserve(n);
    let out_slice = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr(), n) };
    reverse_complement_slice(src, out_slice, comp_lut);
    unsafe { dst.set_len(n) };
}

#[inline]
pub fn pack_seq_qual_simd(
    seq_in: &[u8],
    qual_in: &[u8],
    seq_out: &mut [u8],
    qual_out: &mut [u8],
    uppercase: bool,
    phred_offset: i32,
) {
    let n = seq_in.len();
    debug_assert_eq!(qual_in.len(), n);
    debug_assert_eq!(seq_out.len(), n);
    debug_assert_eq!(qual_out.len(), n);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        pack_seq_qual_neon(seq_in, qual_in, seq_out, qual_out, uppercase, phred_offset);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                pack_seq_qual_avx2(seq_in, qual_in, seq_out, qual_out, uppercase, phred_offset);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    pack_seq_qual_scalar(seq_in, qual_in, seq_out, qual_out, uppercase, phred_offset);
}

#[inline]
fn pack_seq_qual_scalar(
    seq_in: &[u8],
    qual_in: &[u8],
    seq_out: &mut [u8],
    qual_out: &mut [u8],
    uppercase: bool,
    phred_offset: i32,
) {
    let n = seq_in.len();
    if uppercase {
        for j in 0..n {
            let b = unsafe { *seq_in.get_unchecked(j) };
            let up = if b.wrapping_sub(b'a') < 26 {
                b & !0x20
            } else {
                b
            };
            unsafe { *seq_out.get_unchecked_mut(j) = up };
            let qv = (unsafe { *qual_in.get_unchecked(j) } as i32) - phred_offset;
            unsafe { *qual_out.get_unchecked_mut(j) = qv.clamp(0, 93) as u8 };
        }
    } else {
        seq_out.copy_from_slice(seq_in);
        for j in 0..n {
            let qv = (unsafe { *qual_in.get_unchecked(j) } as i32) - phred_offset;
            unsafe { *qual_out.get_unchecked_mut(j) = qv.clamp(0, 93) as u8 };
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn pack_seq_qual_neon(
    seq_in: &[u8],
    qual_in: &[u8],
    seq_out: &mut [u8],
    qual_out: &mut [u8],
    uppercase: bool,
    phred_offset: i32,
) {
    let n = seq_in.len();
    let sp = seq_in.as_ptr();
    let qp = qual_in.as_ptr();
    let dp = seq_out.as_mut_ptr();
    let dq = qual_out.as_mut_ptr();

    let v_a = unsafe { vdupq_n_u8(b'a') };
    let v_26 = unsafe { vdupq_n_u8(26) };
    let v_32 = unsafe { vdupq_n_u8(0x20) };
    let v_po = unsafe { vdupq_n_u8(phred_offset as u8) };
    let v_93 = unsafe { vdupq_n_u8(93) };

    let mut i = 0usize;
    if uppercase {
        while i + 16 <= n {
            let vs = unsafe { vld1q_u8(sp.add(i)) };
            let is_low = unsafe { vcltq_u8(vsubq_u8(vs, v_a), v_26) };
            let v_up = unsafe { vbicq_u8(vs, vandq_u8(is_low, v_32)) };
            unsafe { vst1q_u8(dp.add(i), v_up) };

            let vq = unsafe { vld1q_u8(qp.add(i)) };
            let q_clamped = unsafe { vminq_u8(vqsubq_u8(vq, v_po), v_93) };
            unsafe { vst1q_u8(dq.add(i), q_clamped) };
            i += 16;
        }
    } else {
        unsafe { std::ptr::copy_nonoverlapping(sp, dp, n) };
        while i + 16 <= n {
            let vq = unsafe { vld1q_u8(qp.add(i)) };
            let q_clamped = unsafe { vminq_u8(vqsubq_u8(vq, v_po), v_93) };
            unsafe { vst1q_u8(dq.add(i), q_clamped) };
            i += 16;
        }
    }
    if i < n {
        pack_seq_qual_scalar(
            &seq_in[i..],
            &qual_in[i..],
            &mut seq_out[i..],
            &mut qual_out[i..],
            uppercase,
            phred_offset,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_seq_qual_avx2(
    seq_in: &[u8],
    qual_in: &[u8],
    seq_out: &mut [u8],
    qual_out: &mut [u8],
    uppercase: bool,
    phred_offset: i32,
) {
    let n = seq_in.len();
    let sp = seq_in.as_ptr();
    let qp = qual_in.as_ptr();
    let dp = seq_out.as_mut_ptr();
    let dq = qual_out.as_mut_ptr();

    let v_a_bias = _mm256_set1_epi8((b'a'.wrapping_sub(128)) as i8);
    let v_26_bias = _mm256_set1_epi8((26u8.wrapping_sub(128)) as i8);
    let v_32 = _mm256_set1_epi8(0x20);
    let v_po = _mm256_set1_epi8(phred_offset as i8);
    let v_93 = _mm256_set1_epi8(93);

    let mut i = 0usize;
    if uppercase {
        while i + 32 <= n {
            let vs = unsafe { _mm256_loadu_si256(sp.add(i) as *const __m256i) };
            let shifted = _mm256_sub_epi8(vs, v_a_bias);
            let is_low = _mm256_cmpgt_epi8(v_26_bias, shifted);
            let v_up = _mm256_andnot_si256(_mm256_and_si256(is_low, v_32), vs);
            unsafe { _mm256_storeu_si256(dp.add(i) as *mut __m256i, v_up) };

            let vq = unsafe { _mm256_loadu_si256(qp.add(i) as *const __m256i) };
            let q_clamped = _mm256_min_epu8(_mm256_subs_epu8(vq, v_po), v_93);
            unsafe { _mm256_storeu_si256(dq.add(i) as *mut __m256i, q_clamped) };
            i += 32;
        }
    } else {
        unsafe { std::ptr::copy_nonoverlapping(sp, dp, n) };
        while i + 32 <= n {
            let vq = unsafe { _mm256_loadu_si256(qp.add(i) as *const __m256i) };
            let q_clamped = _mm256_min_epu8(_mm256_subs_epu8(vq, v_po), v_93);
            unsafe { _mm256_storeu_si256(dq.add(i) as *mut __m256i, q_clamped) };
            i += 32;
        }
    }
    if i < n {
        pack_seq_qual_scalar(
            &seq_in[i..],
            &qual_in[i..],
            &mut seq_out[i..],
            &mut qual_out[i..],
            uppercase,
            phred_offset,
        );
    }
}

#[inline]
pub fn format_qual_simd(qual_in: &[u8], out: &mut [u8], phred_offset: u8) {
    let n = qual_in.len();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let v_po = vdupq_n_u8(phred_offset);
        let v_max = vdupq_n_u8(126);
        let qp = qual_in.as_ptr();
        let dp = out.as_mut_ptr();
        while i + 16 <= n {
            let v = vld1q_u8(qp.add(i));
            let res = vminq_u8(vqaddq_u8(v, v_po), v_max);
            vst1q_u8(dp.add(i), res);
            i += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                i = format_qual_avx2_prefix(qual_in, out, phred_offset);
            }
        }
    }
    while i < n {
        let qa = (unsafe { *qual_in.get_unchecked(i) } as u16) + (phred_offset as u16);
        unsafe { *out.get_unchecked_mut(i) = qa.min(126) as u8 };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn format_qual_avx2_prefix(qual_in: &[u8], out: &mut [u8], phred_offset: u8) -> usize {
    let n = qual_in.len();
    let v_po = _mm256_set1_epi8(phred_offset as i8);
    let v_max = _mm256_set1_epi8(126);
    let qp = qual_in.as_ptr();
    let dp = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(qp.add(i) as *const __m256i) };
        let res = _mm256_min_epu8(_mm256_adds_epu8(v, v_po), v_max);
        unsafe { _mm256_storeu_si256(dp.add(i) as *mut __m256i, res) };
        i += 32;
    }
    i
}

// 4. Zero-Scalar LCP Slide & Ungapped Diagonal Scoring ----------------------------------------------------------------

#[inline(always)]
pub fn is_exact_match(c1: u8, c2: u8, lut: &[i8; 65536]) -> bool {
    ((c1 | 0x20) == (c2 | 0x20))
        && (unsafe { *lut.get_unchecked(((c1 as usize) << 8) | (c2 as usize)) } > 0)
}

/// Precompiled 16-byte positive-self-score bitset (`0..127`) eliminating scalar inner `lut` loops in `lcp_exact_match`.
#[derive(Copy, Clone)]
pub struct ExactMatchLut {
    pub pos_bits: [u8; 16],
}

impl ExactMatchLut {
    #[inline]
    pub fn from_lut(lut: &[i8; 65536]) -> Self {
        let mut pos_bits = [0u8; 16];
        for c in 0u8..128u8 {
            let u0 = (c & !0x20) as usize;
            let u1 = (c | 0x20) as usize;
            // Conservative: bit is 1 iff all 4 case-folded pairs score strictly > 0
            if lut[(u0 << 8) | u0] > 0
                && lut[(u0 << 8) | u1] > 0
                && lut[(u1 << 8) | u0] > 0
                && lut[(u1 << 8) | u1] > 0
            {
                pos_bits[(c >> 3) as usize] |= 1u8 << (c & 7);
            }
        }
        Self { pos_bits }
    }
}

#[inline]
pub fn lcp_exact_match_fast(s1: &[u8], s2: &[u8], em: &ExactMatchLut, lut: &[i8; 65536]) -> usize {
    let n = s1.len().min(s2.len());
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    unsafe {
        let p1 = s1.as_ptr();
        let p2 = s2.as_ptr();
        let v_20 = vdupq_n_u8(0x20);
        let v_07 = vdupq_n_u8(0x07);
        let bit_tbl = vld1q_u8(em.pos_bits.as_ptr());
        let shift_arr: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let shift_tbl = vld1q_u8(shift_arr.as_ptr());
        while i + 16 <= n {
            let a = vld1q_u8(p1.add(i));
            let b = vld1q_u8(p2.add(i));
            let u1 = vorrq_u8(a, v_20);
            let eq = vceqq_u8(u1, vorrq_u8(b, v_20));
            // vqtbl1q_u8 automatically returns 0 for indices >= 16 (i.e. bytes >= 128)!
            let byte_m = vqtbl1q_u8(bit_tbl, vshrq_n_u8(u1, 3));
            let bit_m = vqtbl1q_u8(shift_tbl, vandq_u8(u1, v_07));
            let ok = vandq_u8(eq, vtstq_u8(byte_m, bit_m));
            if vminvq_u8(ok) != 0xFF {
                break;
            }
            i += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            i = unsafe { lcp_exact_match_avx2_prefix(s1, s2, em) };
        }
    }

    while i < n
        && is_exact_match(
            unsafe { *s1.get_unchecked(i) },
            unsafe { *s2.get_unchecked(i) },
            lut,
        )
    {
        i += 1;
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lcp_exact_match_avx2_prefix(s1: &[u8], s2: &[u8], em: &ExactMatchLut) -> usize {
    let n = s1.len().min(s2.len());
    let p1 = s1.as_ptr();
    let p2 = s2.as_ptr();
    let v_20 = _mm256_set1_epi8(0x20);
    let v_07 = _mm256_set1_epi8(0x07);
    let v_0f = _mm256_set1_epi8(0x0F);
    let bit_tbl = _mm256_broadcastsi128_si256(unsafe {
        _mm_loadu_si128(em.pos_bits.as_ptr() as *const __m128i)
    });
    let shift_tbl = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128,
    );
    let vz = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= n {
        let a = unsafe { _mm256_loadu_si256(p1.add(i) as *const __m256i) };
        let b = unsafe { _mm256_loadu_si256(p2.add(i) as *const __m256i) };
        if (_mm256_movemask_epi8(a) | _mm256_movemask_epi8(b)) != 0 {
            break;
        }
        let u1 = _mm256_or_si256(a, v_20);
        let eq = _mm256_cmpeq_epi8(u1, _mm256_or_si256(b, v_20));
        let idx = _mm256_and_si256(_mm256_srli_epi16(u1, 3), v_0f);
        let byte_m = _mm256_shuffle_epi8(bit_tbl, idx);
        let bit_m = _mm256_shuffle_epi8(shift_tbl, _mm256_and_si256(u1, v_07));
        let pos_ok = _mm256_cmpeq_epi8(_mm256_and_si256(byte_m, bit_m), bit_m);
        let ok = _mm256_and_si256(
            eq,
            _mm256_andnot_si256(_mm256_cmpeq_epi8(bit_m, vz), pos_ok),
        );
        if _mm256_movemask_epi8(ok) != -1i32 {
            break;
        }
        i += 32;
    }
    i
}

#[inline]
pub fn lcp_exact_match(s1: &[u8], s2: &[u8], lut: &[i8; 65536]) -> usize {
    let n = s1.len().min(s2.len());
    if n < 16 {
        let mut i = 0usize;
        while i < n
            && is_exact_match(
                unsafe { *s1.get_unchecked(i) },
                unsafe { *s2.get_unchecked(i) },
                lut,
            )
        {
            i += 1;
        }
        return i;
    }
    let em = ExactMatchLut::from_lut(lut);
    lcp_exact_match_fast(s1, s2, &em, lut)
}

#[inline]
pub fn score_ungapped_diagonal(
    q: &[u8],
    t: &[u8],
    d: i32,
    min_span: usize,
    lut: &[i8; 65536],
) -> i32 {
    let i_start = d.max(0) as usize;
    let j_start = (i_start as i64 - d as i64) as usize;
    if i_start >= q.len() || j_start >= t.len() {
        return 0;
    }
    let span = (q.len() - i_start).min(t.len() - j_start);
    if span < min_span {
        return 0;
    }
    let qp = unsafe { q.as_ptr().add(i_start) };
    let tp = unsafe { t.as_ptr().add(j_start) };

    let mut cur = 0i32;
    let mut max_sc = 0i32;
    let mut k = 0usize;

    while k + 4 <= span {
        let s0 = unsafe { *lut.get_unchecked(((*qp.add(k) as usize) << 8) | (*tp.add(k) as usize)) }
            as i32;
        let s1 = unsafe {
            *lut.get_unchecked(((*qp.add(k + 1) as usize) << 8) | (*tp.add(k + 1) as usize))
        } as i32;
        let s2 = unsafe {
            *lut.get_unchecked(((*qp.add(k + 2) as usize) << 8) | (*tp.add(k + 2) as usize))
        } as i32;
        let s3 = unsafe {
            *lut.get_unchecked(((*qp.add(k + 3) as usize) << 8) | (*tp.add(k + 3) as usize))
        } as i32;

        cur = (cur + s0).max(0);
        max_sc = max_sc.max(cur);
        cur = (cur + s1).max(0);
        max_sc = max_sc.max(cur);
        cur = (cur + s2).max(0);
        max_sc = max_sc.max(cur);
        cur = (cur + s3).max(0);
        max_sc = max_sc.max(cur);
        k += 4;
    }
    while k < span {
        let s = unsafe { *lut.get_unchecked(((*qp.add(k) as usize) << 8) | (*tp.add(k) as usize)) }
            as i32;
        cur = (cur + s).max(0);
        if cur > max_sc {
            max_sc = cur;
        }
        k += 1;
    }
    max_sc
}
