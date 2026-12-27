//! Hardware `SIMD` byte primitives (`aarch64` NEON + `x86_64` AVX2 + portable fallback)
//! for sequence I/O, ASCII/symbol table shuffles, reverse-complement, LCP, and alignment scoring.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub mod lut;
pub mod seq;

pub use {lut::*, seq::*};
// 1. Bitmask & Delimiter Scanners -------------------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn neon_movemask_nibble(cmp: uint8x16_t) -> u64 {
    let narrowed = unsafe { vshrn_n_u16(vreinterpretq_u16_u8(cmp), 4) };
    unsafe { vget_lane_u64(vreinterpret_u64_u8(narrowed), 0) }
}

/// Find first occurrence of `needle` in `buf` at 32 B/iter (NEON / AVX2).
#[inline]
pub fn find_byte(buf: &[u8], needle: u8) -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { find_byte_neon(buf, needle) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { find_byte_avx2(buf, needle) };
        }
    }
    #[allow(unreachable_code)]
    buf.iter().position(|&b| b == needle)
}

#[inline]
pub fn find_newline(buf: &[u8]) -> Option<usize> {
    find_byte(buf, b'\n')
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn find_byte_neon(buf: &[u8], needle: u8) -> Option<usize> {
    let n = buf.len();
    let ptr = buf.as_ptr();
    let vn = unsafe { vdupq_n_u8(needle) };
    let mut i = 0usize;
    while i + 32 <= n {
        let c0 = unsafe { vceqq_u8(vld1q_u8(ptr.add(i)), vn) };
        let c1 = unsafe { vceqq_u8(vld1q_u8(ptr.add(i + 16)), vn) };
        if unsafe { vmaxvq_u8(vorrq_u8(c0, c1)) } != 0 {
            let m0 = unsafe { neon_movemask_nibble(c0) };
            if m0 != 0 {
                return Some(i + (m0.trailing_zeros() as usize >> 2));
            }
            let m1 = unsafe { neon_movemask_nibble(c1) };
            return Some(i + 16 + (m1.trailing_zeros() as usize >> 2));
        }
        i += 32;
    }
    while i + 16 <= n {
        let m0 = unsafe { neon_movemask_nibble(vceqq_u8(vld1q_u8(ptr.add(i)), vn)) };
        if m0 != 0 {
            return Some(i + (m0.trailing_zeros() as usize >> 2));
        }
        i += 16;
    }
    while i < n {
        if unsafe { *ptr.add(i) } == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_byte_avx2(buf: &[u8], needle: u8) -> Option<usize> {
    let n = buf.len();
    let ptr = buf.as_ptr();
    let vn = _mm256_set1_epi8(needle as i8);
    let mut i = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vn)) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    while i < n {
        if unsafe { *ptr.add(i) } == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// SIMD 2-byte `memmem` scan (`haystack[i..].starts_with(needle)`).
#[inline]
pub fn find_subslice_simd(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let nl = needle.len();
    if nl == 0 {
        return Some(0);
    }
    if haystack.len() < nl {
        return None;
    }
    if nl == 1 {
        return find_byte(haystack, needle[0]);
    }
    let b0 = needle[0];
    let b1 = needle[1];
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { find_subslice_neon(haystack, needle, b0, b1) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { find_subslice_avx2(haystack, needle, b0, b1) };
        }
    }
    #[allow(unreachable_code)]
    haystack.windows(nl).position(|w| w == needle)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn find_subslice_neon(haystack: &[u8], needle: &[u8], b0: u8, b1: u8) -> Option<usize> {
    let nl = needle.len();
    let limit = haystack.len() - nl + 1;
    let ptr = haystack.as_ptr();
    let v0 = unsafe { vdupq_n_u8(b0) };
    let v1 = unsafe { vdupq_n_u8(b1) };
    let mut i = 0usize;
    while i + 16 <= limit {
        let c0 = unsafe { vceqq_u8(vld1q_u8(ptr.add(i)), v0) };
        let c1 = unsafe { vceqq_u8(vld1q_u8(ptr.add(i + 1)), v1) };
        let hit = unsafe { vandq_u8(c0, c1) };
        if unsafe { vmaxvq_u8(hit) } != 0 {
            let mut m = unsafe { neon_movemask_nibble(hit) };
            while m != 0 {
                let off = i + (m.trailing_zeros() as usize >> 2);
                if nl == 2 || haystack[off + 2..off + nl] == needle[2..] {
                    return Some(off);
                }
                m &= !(0xFu64 << (m.trailing_zeros() & !3));
            }
        }
        i += 16;
    }
    haystack[i..]
        .windows(nl)
        .position(|w| w == needle)
        .map(|p| i + p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_subslice_avx2(haystack: &[u8], needle: &[u8], b0: u8, b1: u8) -> Option<usize> {
    let nl = needle.len();
    let limit = haystack.len() - nl + 1;
    let ptr = haystack.as_ptr();
    let v0 = _mm256_set1_epi8(b0 as i8);
    let v1 = _mm256_set1_epi8(b1 as i8);
    let mut i = 0usize;
    while i + 32 <= limit {
        let a = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let b = unsafe { _mm256_loadu_si256(ptr.add(i + 1) as *const __m256i) };
        let hit = _mm256_and_si256(_mm256_cmpeq_epi8(a, v0), _mm256_cmpeq_epi8(b, v1));
        let mut m = _mm256_movemask_epi8(hit) as u32;
        while m != 0 {
            let off = i + m.trailing_zeros() as usize;
            if nl == 2 || haystack[off + 2..off + nl] == needle[2..] {
                return Some(off);
            }
            m &= m - 1;
        }
        i += 32;
    }
    haystack[i..]
        .windows(nl)
        .position(|w| w == needle)
        .map(|p| i + p)
}

/// Find first `' '` or `'\t'` in `buf`.
#[inline]
pub fn find_space_or_tab(buf: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let n = buf.len();
        let ptr = buf.as_ptr();
        let v_sp = vdupq_n_u8(b' ');
        let v_tb = vdupq_n_u8(b'\t');
        let mut i = 0usize;
        while i + 16 <= n {
            let v = vld1q_u8(ptr.add(i));
            let hit = vorrq_u8(vceqq_u8(v, v_sp), vceqq_u8(v, v_tb));
            if vmaxvq_u8(hit) != 0 {
                let m = neon_movemask_nibble(hit);
                return Some(i + (m.trailing_zeros() as usize >> 2));
            }
            i += 16;
        }
        return buf[i..]
            .iter()
            .position(|&b| b == b' ' || b == b'\t')
            .map(|p| i + p);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { find_space_or_tab_avx2(buf) };
        }
    }
    #[allow(unreachable_code)]
    buf.iter().position(|&b| b == b' ' || b == b'\t')
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_space_or_tab_avx2(buf: &[u8]) -> Option<usize> {
    let n = buf.len();
    let ptr = buf.as_ptr();
    let v_sp = _mm256_set1_epi8(b' ' as i8);
    let v_tb = _mm256_set1_epi8(b'\t' as i8);
    let mut i = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let hit = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tb));
        let m = _mm256_movemask_epi8(hit) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    buf[i..]
        .iter()
        .position(|&b| b == b' ' || b == b'\t')
        .map(|p| i + p)
}

/// Return `(start, end)` after trimming trailing NUL bytes (`0`) and optionally leading/trailing ASCII whitespace.
#[inline]
pub fn trimmed_nul_span(buf: &[u8], strip_ws: bool) -> (usize, usize) {
    let n = buf.len();
    if n == 0 {
        return (0, 0);
    }
    let mut end = n;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let vz = vdupq_n_u8(0);
        while end >= 16 {
            let v = vld1q_u8(buf.as_ptr().add(end - 16));
            let nz = vmvnq_u8(vceqq_u8(v, vz));
            let m = neon_movemask_nibble(nz);
            if m == 0 {
                end -= 16;
            } else {
                end -= m.leading_zeros() as usize >> 2;
                break;
            }
        }
        while end > 0 && *buf.get_unchecked(end - 1) == 0 {
            end -= 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            end = unsafe { trim_nul_end_avx2(buf) };
        } else {
            while end > 0 && buf[end - 1] == 0 {
                end -= 1;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        while end > 0 && buf[end - 1] == 0 {
            end -= 1;
        }
    }

    if !strip_ws {
        return (0, end);
    }
    while end > 0 && buf[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let mut start = 0usize;
    while start < end && buf[start].is_ascii_whitespace() {
        start += 1;
    }
    (start, end)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn trim_nul_end_avx2(buf: &[u8]) -> usize {
    let mut end = buf.len();
    let vz = _mm256_setzero_si256();
    while end >= 32 {
        let v = unsafe { _mm256_loadu_si256(buf.as_ptr().add(end - 32) as *const __m256i) };
        let nz_mask = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vz)) as u32);
        if nz_mask == 0 {
            end -= 32;
        } else {
            return end - (nz_mask.leading_zeros() as usize);
        }
    }
    while end > 0 && buf[end - 1] == 0 {
        end -= 1;
    }
    end
}

#[inline]
#[allow(clippy::result_unit_err)]
pub fn find_newline_no_ws(buf: &[u8]) -> Result<usize, ()> {
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { find_newline_no_ws_neon(buf) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { find_newline_no_ws_avx2(buf) };
        }
    }
    #[allow(unreachable_code)]
    find_newline_no_ws_scalar(buf)
}

#[inline]
fn find_newline_no_ws_scalar(buf: &[u8]) -> Result<usize, ()> {
    for (i, &b) in buf.iter().enumerate() {
        if b == b'\n' {
            return Ok(i);
        }
        if b == b' ' || b == b'\t' {
            return Err(());
        }
    }
    Err(())
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn find_newline_no_ws_neon(buf: &[u8]) -> Result<usize, ()> {
    let n = buf.len();
    let ptr = buf.as_ptr();
    let v_nl = unsafe { vdupq_n_u8(b'\n') };
    let v_sp = unsafe { vdupq_n_u8(b' ') };
    let v_tb = unsafe { vdupq_n_u8(b'\t') };
    let mut i = 0usize;
    while i + 16 <= n {
        let v = unsafe { vld1q_u8(ptr.add(i)) };
        let c_nl = unsafe { vceqq_u8(v, v_nl) };
        let c_ws = unsafe { vorrq_u8(vceqq_u8(v, v_sp), vceqq_u8(v, v_tb)) };
        let any = unsafe { vorrq_u8(c_nl, c_ws) };
        if unsafe { vmaxvq_u8(any) } != 0 {
            let m_nl = unsafe { neon_movemask_nibble(c_nl) };
            let m_ws = unsafe { neon_movemask_nibble(c_ws) };
            let p_nl = if m_nl != 0 {
                m_nl.trailing_zeros() as usize >> 2
            } else {
                16
            };
            let p_ws = if m_ws != 0 {
                m_ws.trailing_zeros() as usize >> 2
            } else {
                16
            };
            if p_ws < p_nl {
                return Err(());
            }
            if p_nl < 16 {
                return Ok(i + p_nl);
            }
        }
        i += 16;
    }
    find_newline_no_ws_scalar(&buf[i..]).map(|p| i + p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_newline_no_ws_avx2(buf: &[u8]) -> Result<usize, ()> {
    let n = buf.len();
    let ptr = buf.as_ptr();
    let v_nl = _mm256_set1_epi8(b'\n' as i8);
    let v_sp = _mm256_set1_epi8(b' ' as i8);
    let v_tb = _mm256_set1_epi8(b'\t' as i8);
    let mut i = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let m_nl = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_nl)) as u32;
        let c_ws = _mm256_or_si256(_mm256_cmpeq_epi8(v, v_sp), _mm256_cmpeq_epi8(v, v_tb));
        let m_ws = _mm256_movemask_epi8(c_ws) as u32;
        if (m_nl | m_ws) != 0 {
            let p_nl = if m_nl != 0 {
                m_nl.trailing_zeros() as usize
            } else {
                32
            };
            let p_ws = if m_ws != 0 {
                m_ws.trailing_zeros() as usize
            } else {
                32
            };
            if p_ws < p_nl {
                return Err(());
            }
            if p_nl < 32 {
                return Ok(i + p_nl);
            }
        }
        i += 32;
    }
    find_newline_no_ws_scalar(&buf[i..]).map(|p| i + p)
}

// 2. SIMD Uppercase, Byte-Reverse, Reverse-Complement, & Phred Clamping ----------------------------------------------

#[inline]
pub unsafe fn copy_uppercase_simd_ptr(src: &[u8], dst: *mut u8) {
    let n = src.len();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let v_a = vdupq_n_u8(b'a');
        let v_26 = vdupq_n_u8(26);
        let v_32 = vdupq_n_u8(0x20);
        let sp = src.as_ptr();
        while i + 32 <= n {
            let s0 = vld1q_u8(sp.add(i));
            let s1 = vld1q_u8(sp.add(i + 16));
            let u0 = vbicq_u8(s0, vandq_u8(vcltq_u8(vsubq_u8(s0, v_a), v_26), v_32));
            let u1 = vbicq_u8(s1, vandq_u8(vcltq_u8(vsubq_u8(s1, v_a), v_26), v_32));
            vst1q_u8(dst.add(i), u0);
            vst1q_u8(dst.add(i + 16), u1);
            i += 32;
        }
        while i + 16 <= n {
            let s0 = vld1q_u8(sp.add(i));
            let u0 = vbicq_u8(s0, vandq_u8(vcltq_u8(vsubq_u8(s0, v_a), v_26), v_32));
            vst1q_u8(dst.add(i), u0);
            i += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            i = unsafe { copy_uppercase_avx2_prefix(src, dst) };
        }
    }
    while i < n {
        let b = unsafe { *src.get_unchecked(i) };
        let up = if b.wrapping_sub(b'a') < 26 {
            b & !0x20
        } else {
            b
        };
        unsafe { dst.add(i).write(up) };
        i += 1;
    }
}

#[inline]
pub fn copy_uppercase_simd(src: &[u8], dst: &mut [u8]) {
    assert!(dst.len() >= src.len());
    unsafe { copy_uppercase_simd_ptr(src, dst.as_mut_ptr()) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_uppercase_avx2_prefix(src: &[u8], dp: *mut u8) -> usize {
    let n = src.len();
    let sp = src.as_ptr();
    let v_a_bias = _mm256_set1_epi8((b'a'.wrapping_sub(128)) as i8);
    let v_26_bias = _mm256_set1_epi8((26u8.wrapping_sub(128)) as i8);
    let v_32 = _mm256_set1_epi8(0x20);
    let mut i = 0usize;
    while i + 32 <= n {
        let vs = unsafe { _mm256_loadu_si256(sp.add(i) as *const __m256i) };
        let is_low = _mm256_cmpgt_epi8(v_26_bias, _mm256_sub_epi8(vs, v_a_bias));
        let v_up = _mm256_andnot_si256(_mm256_and_si256(is_low, v_32), vs);
        unsafe { _mm256_storeu_si256(dp.add(i) as *mut __m256i, v_up) };
        i += 32;
    }
    i
}

#[inline]
pub fn reverse_bytes_simd(src: &[u8], dst: &mut [u8]) {
    let len = src.len();
    debug_assert_eq!(dst.len(), len);
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 16 <= len {
            let v = vld1q_u8(sp.add(len - 16 - i));
            let r64 = vrev64q_u8(v);
            let rev = vextq_u8(r64, r64, 8);
            vst1q_u8(dp.add(i), rev);
            i += 16;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            i = unsafe { reverse_bytes_avx2_prefix(src, dst) };
        }
    }
    while i < len {
        unsafe { *dst.get_unchecked_mut(i) = *src.get_unchecked(len - 1 - i) };
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reverse_bytes_avx2_prefix(src: &[u8], dst: &mut [u8]) -> usize {
    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let rev16 = _mm256_setr_epi8(
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6,
        5, 4, 3, 2, 1, 0,
    );
    let mut i = 0usize;
    while i + 32 <= len {
        let v = unsafe { _mm256_loadu_si256(sp.add(len - 32 - i) as *const __m256i) };
        let r = _mm256_shuffle_epi8(v, rev16);
        let rev = _mm256_permute2x128_si256(r, r, 0x01);
        unsafe { _mm256_storeu_si256(dp.add(i) as *mut __m256i, rev) };
        i += 32;
    }
    i
}
