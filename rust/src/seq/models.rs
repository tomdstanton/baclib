//! Parallel `Seqs`, `Reads`, and `GeneticCode` SIMD kernels (`extract`, `gc_contents`,
//! `internal_stops`, 16-codon SIMD `translate`, `reads_qc_stats`, `reads_trim_bounds`,
//! and circular canonicalization).

pub mod dedup;
pub use dedup::*;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::math::prng::splitmix64;
use crate::soa::buf::{BlBuf, BlSeqsView, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::{reverse_complement_into, reverse_complement_slice};
use std::ptr;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_seqs_extract(
    seqs: BlSeqsView,
    indices_ptr: *const i32,
    starts_ptr: *const i32,
    ends_ptr: *const i32,
    strands_ptr: *const i8,
    n_out: usize,
    comp_lut_ptr: *const u8,
    out_seqs: *mut BlBuf,
    out_offs: *mut BlBuf,
    out_lens: *mut BlBuf,
) {
    if out_seqs.is_null() || out_offs.is_null() || out_lens.is_null() {
        return;
    }
    if n_out == 0 || comp_lut_ptr.is_null() {
        unsafe {
            *out_seqs = BlBuf::empty::<u8>();
            *out_offs = BlBuf::empty::<i32>();
            *out_lens = BlBuf::empty::<i32>();
        }
        return;
    }
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let indices = unsafe { slice_or_empty(indices_ptr, n_out) };
    let starts = unsafe { slice_or_empty(starts_ptr, n_out) };
    let ends = unsafe { slice_or_empty(ends_ptr, n_out) };
    let strands = unsafe { slice_or_empty(strands_ptr, n_out) };

    let mut lengths = vec![0i32; n_out];
    let mut offsets = vec![0i32; n_out];
    let mut tot = 0usize;
    for i in 0..n_out {
        let ln = (ends[i] - starts[i]).max(0);
        lengths[i] = ln;
        offsets[i] = tot as i32;
        tot += ln as usize;
    }

    let offs_ref = &offsets;
    let lens_ref = &lengths;
    let seq_buf = unsafe {
        alloc_vec_with::<u8>(tot, |raw_seq_p| {
            let dst_ptr = SendMutPtr(raw_seq_p);
            parallel_for(n_out, 256, |is, ie| {
                let mut wrap_tmp: Vec<u8> = Vec::new();
                for i in is..ie {
                    let ln = *lens_ref.get_unchecked(i) as usize;
                    if ln == 0 {
                        continue;
                    }
                    let dst_off = *offs_ref.get_unchecked(i) as usize;
                    let t_idx = (*indices.get_unchecked(i)).max(0) as usize;
                    let parent = seqs.seq_slice(t_idx);
                    let p_len = parent.len();
                    let st = (*starts.get_unchecked(i)).max(0) as usize;
                    if p_len == 0 || st >= p_len {
                        ptr::write_bytes(dst_ptr.ptr().add(dst_off), 0, ln);
                        continue;
                    }
                    let dst = std::slice::from_raw_parts_mut(dst_ptr.ptr().add(dst_off), ln);
                    if st + ln <= p_len {
                        let src = &parent[st..st + ln];
                        if *strands.get_unchecked(i) >= 0 {
                            dst.copy_from_slice(src);
                        } else {
                            reverse_complement_slice(src, dst, comp_lut);
                        }
                    } else if *strands.get_unchecked(i) >= 0 {
                        let mut written = 0usize;
                        let mut cur = st;
                        while written < ln {
                            let chunk = (p_len - cur).min(ln - written);
                            dst[written..written + chunk]
                                .copy_from_slice(&parent[cur..cur + chunk]);
                            written += chunk;
                            cur = 0;
                        }
                    } else {
                        wrap_tmp.clear();
                        wrap_tmp.reserve(ln);
                        let mut written = 0usize;
                        let mut cur = st;
                        while written < ln {
                            let chunk = (p_len - cur).min(ln - written);
                            wrap_tmp.extend_from_slice(&parent[cur..cur + chunk]);
                            written += chunk;
                            cur = 0;
                        }
                        reverse_complement_slice(&wrap_tmp, dst, comp_lut);
                    }
                }
            });
        })
    };

    unsafe {
        *out_seqs = BlBuf::from_vec(seq_buf);
        *out_offs = BlBuf::from_vec(offsets);
        *out_lens = BlBuf::from_vec(lengths);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gc_counts_avx2_prefix(s: &[u8]) -> (usize, usize, usize) {
    let ln = s.len();
    let sp = s.as_ptr();
    let v_20 = _mm256_set1_epi8(0x20);
    let v_g = _mm256_set1_epi8(b'g' as i8);
    let v_c = _mm256_set1_epi8(b'c' as i8);
    let v_a = _mm256_set1_epi8(b'a' as i8);
    let v_t = _mm256_set1_epi8(b't' as i8);
    let v_u = _mm256_set1_epi8(b'u' as i8);
    let vz = _mm256_setzero_si256();
    let mut gc_cnt = 0usize;
    let mut atgc_cnt = 0usize;
    let mut j = 0usize;
    while j + 32 <= ln {
        let mut acc_gc = vz;
        let mut acc_atgc = vz;
        let blk_end = (j + 255 * 32).min(ln & !31);
        while j < blk_end {
            let low = _mm256_or_si256(
                unsafe { _mm256_loadu_si256(sp.add(j) as *const __m256i) },
                v_20,
            );
            let is_gc = _mm256_or_si256(_mm256_cmpeq_epi8(low, v_g), _mm256_cmpeq_epi8(low, v_c));
            let is_atu = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(low, v_a), _mm256_cmpeq_epi8(low, v_t)),
                _mm256_cmpeq_epi8(low, v_u),
            );
            acc_gc = _mm256_sub_epi8(acc_gc, is_gc);
            acc_atgc = _mm256_sub_epi8(acc_atgc, _mm256_or_si256(is_gc, is_atu));
            j += 32;
        }
        let s_gc = _mm256_sad_epu8(acc_gc, vz);
        let s_atgc = _mm256_sad_epu8(acc_atgc, vz);
        gc_cnt += (_mm256_extract_epi64(s_gc, 0)
            + _mm256_extract_epi64(s_gc, 1)
            + _mm256_extract_epi64(s_gc, 2)
            + _mm256_extract_epi64(s_gc, 3)) as usize;
        atgc_cnt += (_mm256_extract_epi64(s_atgc, 0)
            + _mm256_extract_epi64(s_atgc, 1)
            + _mm256_extract_epi64(s_atgc, 2)
            + _mm256_extract_epi64(s_atgc, 3)) as usize;
    }
    (gc_cnt, atgc_cnt, j)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_seqs_gc_contents(seqs: BlSeqsView, out_gc_ptr: *mut f32) {
    let n = seqs.n_seqs;
    if n == 0 || out_gc_ptr.is_null() {
        return;
    }
    let out_p = SendMutPtr(out_gc_ptr);

    parallel_for(n, 128, |is, ie| {
        for idx in is..ie {
            let s = unsafe { seqs.seq_slice(idx) };
            let ln = s.len();
            if ln == 0 {
                unsafe { *out_p.ptr().add(idx) = 0.5 };
                continue;
            }
            let mut gc_cnt = 0usize;
            let mut atgc_cnt = 0usize;
            let mut j = 0usize;

            #[cfg(target_arch = "aarch64")]
            unsafe {
                let sp = s.as_ptr();
                let v_20 = vdupq_n_u8(0x20);
                let v_g = vdupq_n_u8(b'g');
                let v_c = vdupq_n_u8(b'c');
                let v_a = vdupq_n_u8(b'a');
                let v_t = vdupq_n_u8(b't');
                let v_u = vdupq_n_u8(b'u');
                let vz = vdupq_n_u8(0);
                while j + 16 <= ln {
                    let mut acc_gc = vz;
                    let mut acc_atgc = vz;
                    let blk_end = (j + 255 * 16).min(ln & !15);
                    while j < blk_end {
                        let low = vorrq_u8(vld1q_u8(sp.add(j)), v_20);
                        let is_gc = vorrq_u8(vceqq_u8(low, v_g), vceqq_u8(low, v_c));
                        let is_atu = vorrq_u8(
                            vorrq_u8(vceqq_u8(low, v_a), vceqq_u8(low, v_t)),
                            vceqq_u8(low, v_u),
                        );
                        acc_gc = vsubq_u8(acc_gc, is_gc);
                        acc_atgc = vsubq_u8(acc_atgc, vorrq_u8(is_gc, is_atu));
                        j += 16;
                    }
                    gc_cnt += vaddlvq_u8(acc_gc) as usize;
                    atgc_cnt += vaddlvq_u8(acc_atgc) as usize;
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    let (g, a, next_j) = unsafe { gc_counts_avx2_prefix(s) };
                    gc_cnt += g;
                    atgc_cnt += a;
                    j = next_j;
                }
            }

            while j < ln {
                let b = unsafe { *s.get_unchecked(j) } | 0x20;
                if b == b'g' || b == b'c' {
                    gc_cnt += 1;
                    atgc_cnt += 1;
                } else if b == b'a' || b == b't' || b == b'u' {
                    atgc_cnt += 1;
                }
                j += 1;
            }
            let val = if atgc_cnt > 0 {
                (gc_cnt as f64 / atgc_cnt as f64) as f32
            } else {
                0.5f32
            };
            unsafe { *out_p.ptr().add(idx) = val };
        }
    });
}

/// Sentinel for invalid or ambiguous 6-bit codons (`>= 64`).
pub(crate) const CODON_INVALID: u8 = 255;

/// Canonical 5-state DNA/RNA byte lookup table (`A/a->0, C/c->1, G/g->2, T/t/U/u->3, else->4`).
pub(crate) const DNA_CHAR_MAP5: [u8; 256] = {
    let mut lut = [4u8; 256];
    lut[b'A' as usize] = 0;
    lut[b'a' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'c' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'g' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut[b't' as usize] = 3;
    lut[b'U' as usize] = 3;
    lut[b'u' as usize] = 3;
    lut
};

/// Clamp any alphabet `kmer_lut` into a 5-state (`0..=4`) translation/codon lookup table.
#[inline]
pub(crate) fn build_char_map5(kmer_lut: &[u8; 256]) -> [u8; 256] {
    let mut out = [4u8; 256];
    for i in 0..256 {
        out[i] = kmer_lut[i].min(4);
    }
    out
}

/// Pack a 3-byte nucleotide slice into a 6-bit codon index `(b0 << 4) | (b1 << 2) | b2` via `char_map5`.
#[inline(always)]
pub(crate) fn pack_codon6(trip: &[u8], char_map5: &[u8; 256]) -> Option<u8> {
    if trip.len() < 3 {
        return None;
    }
    let b0 = char_map5[trip[0] as usize];
    let b1 = char_map5[trip[1] as usize];
    let b2 = char_map5[trip[2] as usize];
    ((b0 | b1 | b2) < 4).then_some((b0 << 4) | (b1 << 2) | b2)
}

/// Decode a 6-bit codon index `(b0 << 4) | (b1 << 2) | b2` into uppercase ASCII DNA bytes.
#[inline(always)]
pub(crate) fn unpack_dna_codon6(code: u8) -> [u8; 3] {
    const BASES: [u8; 4] = *b"ACGT";
    [
        BASES[((code >> 4) & 3) as usize],
        BASES[((code >> 2) & 3) as usize],
        BASES[(code & 3) as usize],
    ]
}

/// Translate `nt` into `out` (resizing to `nt.len() / 3`) via SIMD without stopping at `*`.
#[inline]
pub(crate) fn translate_codons_into(
    nt: &[u8],
    char_map: &[u8; 256],
    codon_map: &[u8],
    codon64: &[u8; 64],
    out: &mut Vec<u8>,
) {
    let n_cod = nt.len() / 3;
    out.resize(n_cod, 0);
    if n_cod > 0 {
        unsafe {
            translate_codons_simd(
                nt,
                n_cod,
                char_map,
                codon_map,
                codon64,
                b'*',
                false,
                out.as_mut_ptr(),
            );
        }
    }
}

/// Build an uppercase 256-entry complement LUT from `comp_lut`.
#[inline]
pub(crate) fn build_comp_upper(comp_lut: &[u8; 256]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for i in 0..256 {
        out[i] = comp_lut[i].to_ascii_uppercase();
    }
    out
}

/// Extract a 0-based half-open `[start, end)` span (wrapping modulo `contig.len()` when
/// `is_circular`) oriented by `strand` into `dst` (whose length must equal `(end - start) as usize`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn extract_circular_span_simd(
    contig: &[u8],
    is_circular: bool,
    start: isize,
    end: isize,
    strand: i8,
    comp_upper: &[u8; 256],
    wrap_tmp: &mut Vec<u8>,
    dst: &mut [u8],
) {
    let p_len = contig.len();
    let ln = dst.len();
    if p_len == 0 || ln == 0 {
        return;
    }
    if start >= 0 && (end as usize) <= p_len {
        let s = start as usize;
        let e = end as usize;
        if strand >= 0 {
            crate::soa::simd::copy_uppercase_simd(&contig[s..e], dst);
        } else {
            reverse_complement_slice(&contig[s..e], dst, comp_upper);
        }
        return;
    }
    if !is_circular {
        return;
    }
    let mut cur = start.rem_euclid(p_len as isize) as usize;
    if strand >= 0 {
        let mut written = 0usize;
        while written < ln {
            let chunk = (p_len - cur).min(ln - written);
            crate::soa::simd::copy_uppercase_simd(
                &contig[cur..cur + chunk],
                &mut dst[written..written + chunk],
            );
            written += chunk;
            cur = 0;
        }
    } else {
        wrap_tmp.clear();
        wrap_tmp.reserve(ln);
        let mut written = 0usize;
        while written < ln {
            let chunk = (p_len - cur).min(ln - written);
            wrap_tmp.extend_from_slice(&contig[cur..cur + chunk]);
            written += chunk;
            cur = 0;
        }
        reverse_complement_slice(wrap_tmp, dst, comp_upper);
    }
}

/// Slice/reverse-complement `n` `(contig_idx, start, end, strand)` CDS intervals directly into a flat uppercase `Vec<u8>`.
///
/// # Safety
/// `seqs` must be a valid `BlSeqsView`, and every `cds_offsets[i] + (ends[i] - starts[i]) <= total_nt`.
pub(crate) unsafe fn pack_cds_intervals(
    seqs: BlSeqsView,
    contig_indices: &[u32],
    starts: &[i32],
    ends: &[i32],
    strands: &[i8],
    cds_offsets: &[i32],
    total_nt: usize,
    comp_upper: &[u8; 256],
) -> Vec<u8> {
    let n = contig_indices.len();
    if n == 0 || total_nt == 0 {
        return Vec::new();
    }
    unsafe {
        alloc_vec_with::<u8>(total_nt, |raw_p| {
            let dst_p = SendMutPtr(raw_p);
            parallel_for(n, 128, |is, ie| {
                let mut wrap_tmp: Vec<u8> = Vec::new();
                for i in is..ie {
                    let ci = contig_indices[i] as usize;
                    let s_raw = seqs.seq_slice(ci);
                    let p_len = s_raw.len();
                    let st = starts[i].max(0) as usize;
                    let raw_en = ends[i].max(0) as usize;
                    if p_len == 0 || st >= p_len || raw_en <= st {
                        continue;
                    }
                    let ln = raw_en - st;
                    let off = cds_offsets[i].max(0) as usize;
                    if off.saturating_add(ln) > total_nt {
                        continue;
                    }
                    let dst = std::slice::from_raw_parts_mut(dst_p.ptr().add(off), ln);
                    extract_circular_span_simd(
                        s_raw,
                        true,
                        st as isize,
                        raw_en as isize,
                        strands[i],
                        comp_upper,
                        &mut wrap_tmp,
                        dst,
                    );
                }
            });
        })
    }
}

/// Build a 64-entry `(c1 << 4) | (c2 << 2) | c3` unambiguous codon table from `codon_map[125]`.
#[inline]
pub(crate) fn build_codon64(codon_map: &[u8]) -> [u8; 64] {
    let mut tbl = [b'X'; 64];
    for c1 in 0..4usize {
        for c2 in 0..4usize {
            for c3 in 0..4usize {
                tbl[(c1 << 4) | (c2 << 2) | c3] = codon_map[c1 * 25 + c2 * 5 + c3];
            }
        }
    }
    tbl
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn translate_codons_avx2(
    nt_slice: &[u8],
    n_cod: usize,
    char_map: &[u8; 256],
    codon_map: &[u8],
    codon64: &[u8; 64],
    stop_byte: u8,
    to_stop: bool,
    dst: *mut u8,
) -> (usize, bool) {
    #[inline(always)]
    unsafe fn lut64_128(
        t0: __m128i,
        t1: __m128i,
        t2: __m128i,
        t3: __m128i,
        idx: __m128i,
    ) -> __m128i {
        unsafe {
            let b4 = _mm_slli_epi16(idx, 3);
            let b5 = _mm_slli_epi16(idx, 2);
            let v01 = _mm_blendv_epi8(_mm_shuffle_epi8(t0, idx), _mm_shuffle_epi8(t1, idx), b4);
            let v23 = _mm_blendv_epi8(_mm_shuffle_epi8(t2, idx), _mm_shuffle_epi8(t3, idx), b4);
            _mm_blendv_epi8(v01, v23, b5)
        }
    }

    #[inline(always)]
    unsafe fn lut128_256(cm: &[__m256i; 8], x: __m256i) -> __m256i {
        unsafe {
            let b4 = _mm256_slli_epi16(x, 3);
            let b5 = _mm256_slli_epi16(x, 2);
            let b6 = _mm256_slli_epi16(x, 1);
            let l01 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(cm[0], x),
                _mm256_shuffle_epi8(cm[1], x),
                b4,
            );
            let l23 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(cm[2], x),
                _mm256_shuffle_epi8(cm[3], x),
                b4,
            );
            let h01 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(cm[4], x),
                _mm256_shuffle_epi8(cm[5], x),
                b4,
            );
            let h23 = _mm256_blendv_epi8(
                _mm256_shuffle_epi8(cm[6], x),
                _mm256_shuffle_epi8(cm[7], x),
                b4,
            );
            let lo = _mm256_blendv_epi8(l01, l23, b5);
            let hi = _mm256_blendv_epi8(h01, h23, b5);
            _mm256_blendv_epi8(lo, hi, b6)
        }
    }

    let mut c = 0usize;
    unsafe {
        let cm_p = char_map.as_ptr();
        let cm128 = [
            _mm_loadu_si128(cm_p as *const __m128i),
            _mm_loadu_si128(cm_p.add(16) as *const __m128i),
            _mm_loadu_si128(cm_p.add(32) as *const __m128i),
            _mm_loadu_si128(cm_p.add(48) as *const __m128i),
            _mm_loadu_si128(cm_p.add(64) as *const __m128i),
            _mm_loadu_si128(cm_p.add(80) as *const __m128i),
            _mm_loadu_si128(cm_p.add(96) as *const __m128i),
            _mm_loadu_si128(cm_p.add(112) as *const __m128i),
        ];
        let cm256 = [
            _mm256_broadcastsi128_si256(cm128[0]),
            _mm256_broadcastsi128_si256(cm128[1]),
            _mm256_broadcastsi128_si256(cm128[2]),
            _mm256_broadcastsi128_si256(cm128[3]),
            _mm256_broadcastsi128_si256(cm128[4]),
            _mm256_broadcastsi128_si256(cm128[5]),
            _mm256_broadcastsi128_si256(cm128[6]),
            _mm256_broadcastsi128_si256(cm128[7]),
        ];
        let cod_p = codon64.as_ptr();
        let cod0 = _mm_loadu_si128(cod_p as *const __m128i);
        let cod1 = _mm_loadu_si128(cod_p.add(16) as *const __m128i);
        let cod2 = _mm_loadu_si128(cod_p.add(32) as *const __m128i);
        let cod3 = _mm_loadu_si128(cod_p.add(48) as *const __m128i);

        let m0_0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let m0_1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
        let m0_2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

        let m1_0 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let m1_1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
        let m1_2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

        let m2_0 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let m2_1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
        let m2_2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

        let v_hi_mask = _mm_set1_epi8(!3i8);
        let v_stop = _mm_set1_epi8(stop_byte as i8);
        let sp = nt_slice.as_ptr();

        while c + 16 <= n_cod {
            let p = c * 3;
            let w0 = _mm_loadu_si128(sp.add(p) as *const __m128i);
            let w1 = _mm_loadu_si128(sp.add(p + 16) as *const __m128i);
            let w2 = _mm_loadu_si128(sp.add(p + 32) as *const __m128i);
            if _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(w0, w1), w2)) == 0 {
                let r0 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(w0, m0_0), _mm_shuffle_epi8(w1, m0_1)),
                    _mm_shuffle_epi8(w2, m0_2),
                );
                let r1 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(w0, m1_0), _mm_shuffle_epi8(w1, m1_1)),
                    _mm_shuffle_epi8(w2, m1_2),
                );
                let r2 = _mm_or_si128(
                    _mm_or_si128(_mm_shuffle_epi8(w0, m2_0), _mm_shuffle_epi8(w1, m2_1)),
                    _mm_shuffle_epi8(w2, m2_2),
                );

                let c01 = lut128_256(&cm256, _mm256_set_m128i(r1, r0));
                let c0 = _mm256_castsi256_si128(c01);
                let c1 = _mm256_extracti128_si256(c01, 1);
                let c2_lo = lut64_128(cm128[0], cm128[1], cm128[2], cm128[3], r2);
                let c2_hi = lut64_128(cm128[4], cm128[5], cm128[6], cm128[7], r2);
                let c2 = _mm_blendv_epi8(c2_lo, c2_hi, _mm_slli_epi16(r2, 1));

                if _mm_testz_si128(_mm_or_si128(_mm_or_si128(c0, c1), c2), v_hi_mask) != 0 {
                    let idx = _mm_or_si128(
                        _mm_or_si128(_mm_slli_epi16(c0, 4), _mm_slli_epi16(c1, 2)),
                        c2,
                    );
                    let aa = lut64_128(cod0, cod1, cod2, cod3, idx);
                    if to_stop && _mm_movemask_epi8(_mm_cmpeq_epi8(aa, v_stop)) != 0 {
                        break;
                    }
                    _mm_storeu_si128(dst.add(c) as *mut __m128i, aa);
                    c += 16;
                    continue;
                }
            }
            let blk_end = c + 16;
            while c < blk_end {
                let bp = c * 3;
                let a0 = *char_map.get_unchecked(*nt_slice.get_unchecked(bp) as usize) as usize;
                let a1 = *char_map.get_unchecked(*nt_slice.get_unchecked(bp + 1) as usize) as usize;
                let a2 = *char_map.get_unchecked(*nt_slice.get_unchecked(bp + 2) as usize) as usize;
                let aa = *codon_map.get_unchecked(a0 * 25 + a1 * 5 + a2);
                if to_stop && aa == stop_byte {
                    return (c, true);
                }
                *dst.add(c) = aa;
                c += 1;
            }
        }
    }
    (c, false)
}

/// Translate `nt_slice` into `dst` (either full length or stopping before `stop_byte`), returning AA count written.
///
/// # Safety
/// `dst` must be valid for writes of `n_cod` bytes, and `codon_map` must have length `>= 125`.
#[inline]
pub unsafe fn translate_codons_simd(
    nt_slice: &[u8],
    n_cod: usize,
    char_map: &[u8; 256],
    codon_map: &[u8],
    codon64: &[u8; 64],
    stop_byte: u8,
    to_stop: bool,
    dst: *mut u8,
) -> usize {
    let mut c = 0usize;

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let (nc, stopped) = unsafe {
            translate_codons_avx2(
                nt_slice, n_cod, char_map, codon_map, codon64, stop_byte, to_stop, dst,
            )
        };
        if stopped {
            return nc;
        }
        c = nc;
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        let cm_p = char_map.as_ptr();
        let lo_cm = uint8x16x4_t(
            vld1q_u8(cm_p),
            vld1q_u8(cm_p.add(16)),
            vld1q_u8(cm_p.add(32)),
            vld1q_u8(cm_p.add(48)),
        );
        let hi_cm = uint8x16x4_t(
            vld1q_u8(cm_p.add(64)),
            vld1q_u8(cm_p.add(80)),
            vld1q_u8(cm_p.add(96)),
            vld1q_u8(cm_p.add(112)),
        );
        let cod_p = codon64.as_ptr();
        let cod_tbl = uint8x16x4_t(
            vld1q_u8(cod_p),
            vld1q_u8(cod_p.add(16)),
            vld1q_u8(cod_p.add(32)),
            vld1q_u8(cod_p.add(48)),
        );
        let v_64 = vdupq_n_u8(64);
        let v_stop = vdupq_n_u8(stop_byte);
        let sp = nt_slice.as_ptr();

        while c + 16 <= n_cod {
            let p = c * 3;
            let rgb = vld3q_u8(sp.add(p));
            if vmaxvq_u8(vorrq_u8(vorrq_u8(rgb.0, rgb.1), rgb.2)) < 128 {
                let c0 = vorrq_u8(
                    vqtbl4q_u8(lo_cm, rgb.0),
                    vqtbl4q_u8(hi_cm, vsubq_u8(rgb.0, v_64)),
                );
                let c1 = vorrq_u8(
                    vqtbl4q_u8(lo_cm, rgb.1),
                    vqtbl4q_u8(hi_cm, vsubq_u8(rgb.1, v_64)),
                );
                let c2 = vorrq_u8(
                    vqtbl4q_u8(lo_cm, rgb.2),
                    vqtbl4q_u8(hi_cm, vsubq_u8(rgb.2, v_64)),
                );
                if vmaxvq_u8(vorrq_u8(vorrq_u8(c0, c1), c2)) < 4 {
                    let idx = vorrq_u8(vorrq_u8(vshlq_n_u8(c0, 4), vshlq_n_u8(c1, 2)), c2);
                    let aa = vqtbl4q_u8(cod_tbl, idx);
                    if to_stop && vmaxvq_u8(vceqq_u8(aa, v_stop)) != 0 {
                        break;
                    }
                    vst1q_u8(dst.add(c), aa);
                    c += 16;
                    continue;
                }
            }
            // Rare block with IUPAC/non-ASCII base: step 16 codons scalarly then resume SIMD
            let blk_end = c + 16;
            while c < blk_end {
                let bp = c * 3;
                let a0 =
                    (*char_map.get_unchecked(*nt_slice.get_unchecked(bp) as usize) as usize).min(4);
                let a1 = (*char_map.get_unchecked(*nt_slice.get_unchecked(bp + 1) as usize)
                    as usize)
                    .min(4);
                let a2 = (*char_map.get_unchecked(*nt_slice.get_unchecked(bp + 2) as usize)
                    as usize)
                    .min(4);
                let aa = *codon_map.get_unchecked(a0 * 25 + a1 * 5 + a2);
                if to_stop && aa == stop_byte {
                    return c;
                }
                *dst.add(c) = aa;
                c += 1;
            }
        }
    }

    while c < n_cod {
        let p = c * 3;
        unsafe {
            let c1 = (*char_map.get_unchecked(*nt_slice.get_unchecked(p) as usize) as usize).min(4);
            let c2 =
                (*char_map.get_unchecked(*nt_slice.get_unchecked(p + 1) as usize) as usize).min(4);
            let c3 =
                (*char_map.get_unchecked(*nt_slice.get_unchecked(p + 2) as usize) as usize).min(4);
            let aa = *codon_map.get_unchecked(c1 * 25 + c2 * 5 + c3);
            if to_stop && aa == stop_byte {
                return c;
            }
            *dst.add(c) = aa;
        }
        c += 1;
    }
    c
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_seqs_translate(
    seqs: BlSeqsView,
    frames_ptr: *const i8,
    has_frames: u8,
    char_map_ptr: *const u8,
    codon_map_ptr: *const u8,
    stop_byte: u8,
    to_stop: u8,
    out_seqs: *mut BlBuf,
    out_offs: *mut BlBuf,
    out_lens: *mut BlBuf,
) {
    if out_seqs.is_null() || out_offs.is_null() || out_lens.is_null() {
        return;
    }
    let n_seqs = seqs.n_seqs;
    if n_seqs == 0 || char_map_ptr.is_null() || codon_map_ptr.is_null() {
        unsafe {
            *out_seqs = BlBuf::empty::<u8>();
            *out_offs = BlBuf::empty::<i32>();
            *out_lens = BlBuf::empty::<i32>();
        }
        return;
    }
    let char_map: &[u8; 256] = unsafe { &*(char_map_ptr as *const [u8; 256]) };
    let codon_map = unsafe { slice_or_empty(codon_map_ptr, 125) };
    let codon64 = build_codon64(codon_map);
    let frames = unsafe { slice_or_empty(frames_ptr, if has_frames != 0 { n_seqs } else { 0 }) };
    let use_frames = has_frames != 0;

    let mut max_lengths = vec![0i32; n_seqs];
    let mut max_offsets = vec![0i32; n_seqs];
    let mut max_total = 0usize;
    for i in 0..n_seqs {
        let sl = unsafe { seqs.seq_len(i) } as isize;
        let fr = if use_frames { frames[i] as isize } else { 0 };
        let n_cod = if sl > fr && fr >= 0 { (sl - fr) / 3 } else { 0 };
        max_lengths[i] = n_cod as i32;
        max_offsets[i] = max_total as i32;
        max_total += n_cod as usize;
    }

    if to_stop == 0 {
        let offs_ref = &max_offsets;
        let lens_ref = &max_lengths;
        let aa_buf = unsafe {
            alloc_vec_with::<u8>(max_total, |raw_aa_p| {
                let dst_p = SendMutPtr(raw_aa_p);
                parallel_for(n_seqs, 256, |is, ie| {
                    for i in is..ie {
                        let n_cod = *lens_ref.get_unchecked(i) as usize;
                        if n_cod == 0 {
                            continue;
                        }
                        let fr = if use_frames {
                            frames[i].max(0) as usize
                        } else {
                            0
                        };
                        let s = seqs.seq_slice(i);
                        let out_s = *offs_ref.get_unchecked(i) as usize;
                        translate_codons_simd(
                            &s[fr..],
                            n_cod,
                            char_map,
                            codon_map,
                            &codon64,
                            stop_byte,
                            false,
                            dst_p.ptr().add(out_s),
                        );
                    }
                });
            })
        };

        unsafe {
            *out_seqs = BlBuf::from_vec(aa_buf);
            *out_offs = BlBuf::from_vec(max_offsets);
            *out_lens = BlBuf::from_vec(max_lengths);
        }
        return;
    }

    let mut tmp_buf: Vec<u8> = Vec::with_capacity(max_total);
    let mut out_lengths = vec![0i32; n_seqs];
    let tmp_p = SendMutPtr(tmp_buf.spare_capacity_mut().as_mut_ptr() as *mut u8);
    let len_p = SendMutPtr(out_lengths.as_mut_ptr());
    let offs_ref = &max_offsets;
    let max_l_ref = &max_lengths;

    parallel_for(n_seqs, 256, |is, ie| {
        for i in is..ie {
            let n_cod = unsafe { *max_l_ref.get_unchecked(i) } as usize;
            if n_cod == 0 {
                unsafe { *len_p.ptr().add(i) = 0 };
                continue;
            }
            let fr = if use_frames {
                frames[i].max(0) as usize
            } else {
                0
            };
            let s = unsafe { seqs.seq_slice(i) };
            let tmp_s = unsafe { *offs_ref.get_unchecked(i) } as usize;
            let cnt = unsafe {
                translate_codons_simd(
                    &s[fr..],
                    n_cod,
                    char_map,
                    codon_map,
                    &codon64,
                    stop_byte,
                    true,
                    tmp_p.ptr().add(tmp_s),
                )
            };
            unsafe { *len_p.ptr().add(i) = cnt as i32 };
        }
    });

    let mut out_offsets = vec![0i32; n_seqs];
    let mut tot = 0usize;
    for i in 0..n_seqs {
        out_offsets[i] = tot as i32;
        tot += out_lengths[i] as usize;
    }

    let out_offs_ref = &out_offsets;
    let out_lens_ref = &out_lengths;
    let tmp_const_p = tmp_buf.spare_capacity_mut().as_ptr() as *const u8;
    let aa_buf = unsafe {
        alloc_vec_with::<u8>(tot, |raw_aa_p| {
            let dst_p = SendMutPtr(raw_aa_p);
            let src_base = tmp_const_p as usize;
            parallel_for(n_seqs, 256, |is, ie| {
                for i in is..ie {
                    let cnt = *out_lens_ref.get_unchecked(i) as usize;
                    if cnt > 0 {
                        let src_s = *offs_ref.get_unchecked(i) as usize;
                        let dst_s = *out_offs_ref.get_unchecked(i) as usize;
                        ptr::copy_nonoverlapping(
                            (src_base as *const u8).add(src_s),
                            dst_p.ptr().add(dst_s),
                            cnt,
                        );
                    }
                }
            });
        })
    };

    unsafe {
        *out_seqs = BlBuf::from_vec(aa_buf);
        *out_offs = BlBuf::from_vec(out_offsets);
        *out_lens = BlBuf::from_vec(out_lengths);
    }
}

#[inline]
pub(crate) fn canonical_circle_rotation(
    fwd: &[u8],
    rc: &[u8],
    kmer_lut: &[u8; 256],
    k: usize,
) -> (usize, bool) {
    let n = fwd.len();
    if n == 0 {
        return (0, false);
    }
    let eff_k = k.max(1).min(n);
    let mask = if eff_k < 32 {
        (1u64 << (2 * eff_k)) - 1
    } else {
        u64::MAX
    };
    let mut best_h = u64::MAX;
    let mut best_pos = 0usize;
    let mut best_rev = false;

    for (is_rc, arr) in [(false, fwd), (true, rc)] {
        let mut word = 0u64;
        for &b in &arr[..eff_k - 1] {
            let c = (unsafe { *kmer_lut.get_unchecked(b as usize) } & 3) as u64;
            word = ((word << 2) | c) & mask;
        }
        let split = n + 1 - eff_k;
        for pos in 0..split {
            let b = unsafe { *arr.get_unchecked(pos + eff_k - 1) };
            let c = (unsafe { *kmer_lut.get_unchecked(b as usize) } & 3) as u64;
            word = ((word << 2) | c) & mask;
            let h = splitmix64(word);
            if h < best_h {
                best_h = h;
                best_pos = pos;
                best_rev = is_rc;
            }
        }
        for pos in split..n {
            let b = unsafe { *arr.get_unchecked(pos + eff_k - 1 - n) };
            let c = (unsafe { *kmer_lut.get_unchecked(b as usize) } & 3) as u64;
            word = ((word << 2) | c) & mask;
            let h = splitmix64(word);
            if h < best_h {
                best_h = h;
                best_pos = pos;
                best_rev = is_rc;
            }
        }
    }
    (best_pos, best_rev)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_seqs_canonicalize_circular(
    view: BlSeqsView,
    comp_lut_ptr: *const u8,
    kmer_lut_ptr: *const u8,
    k: usize,
    out_offsets_ptr: *const i32,
    out_seqs_ptr: *mut u8,
    out_rot_ptr: *mut i32,
    out_rev_ptr: *mut u8,
) {
    if view.n_seqs == 0 || comp_lut_ptr.is_null() || kmer_lut_ptr.is_null() {
        return;
    }
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let kmer_lut: &[u8; 256] = unsafe { &*(kmer_lut_ptr as *const [u8; 256]) };
    let out_offsets = unsafe { slice_or_empty(out_offsets_ptr, view.n_seqs) };
    let p_seqs = SendMutPtr(out_seqs_ptr);
    let p_rot = SendMutPtr(out_rot_ptr);
    let p_rev = SendMutPtr(out_rev_ptr);

    parallel_for(view.n_seqs, 16, |is, ie| {
        let mut rc_buf: Vec<u8> = Vec::new();
        for i in is..ie {
            let fwd = unsafe { view.seq_slice(i) };
            let n = fwd.len();
            let (best_pos, use_rev) = if n == 0 {
                (0usize, false)
            } else {
                reverse_complement_into(fwd, comp_lut, &mut rc_buf);
                canonical_circle_rotation(fwd, &rc_buf, kmer_lut, k)
            };

            if !p_rot.ptr().is_null() {
                unsafe { *p_rot.ptr().add(i) = best_pos as i32 };
            }
            if !p_rev.ptr().is_null() {
                unsafe { *p_rev.ptr().add(i) = u8::from(use_rev) };
            }
            if !p_seqs.ptr().is_null() && !out_offsets.is_empty() && n > 0 {
                let dst_off = unsafe { *out_offsets.get_unchecked(i) }.max(0) as usize;
                let src = if use_rev { &rc_buf[..n] } else { fwd };
                let tail_len = n - best_pos;
                unsafe {
                    let dst = p_seqs.ptr().add(dst_off);
                    ptr::copy_nonoverlapping(src.as_ptr().add(best_pos), dst, tail_len);
                    if best_pos > 0 {
                        ptr::copy_nonoverlapping(src.as_ptr(), dst.add(tail_len), best_pos);
                    }
                }
            }
        }
    });
}
