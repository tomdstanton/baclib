//! Rolling `NtHash2` `BloomFilter` single-end & paired-end FASTQ read sieve (`bl_fastq_sieve_*`).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr;
use std::fs::File;
use std::io::Read;

use crate::hash::seq_has_min_bloom_hits;
use crate::io::fastq::BlFastqParseResult;
use crate::io::gzip::decompress_gzip_bytes_all;
use crate::soa::buf::{BlBuf, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
#[cfg(target_arch = "aarch64")]
use crate::soa::simd::neon_movemask_nibble;
use crate::soa::simd::{find_newline, find_newline_no_ws, find_space_or_tab, pack_seq_qual_simd};

#[derive(Copy, Clone)]
struct RawRecSpan {
    hdr_s: usize,
    hdr_e: usize,
    seq_s: usize,
    seq_l: usize,
    qual_s: usize,
}

/// Scan complete 4-line FASTQ records from `buf` without scanning header ID bytes
/// (header truncation is deferred to `pack_kept_records` so dropped reads never touch headers).
fn scan_4line_spans(buf: &[u8], eof: bool, max_records: usize) -> (Vec<RawRecSpan>, usize, bool) {
    let n = buf.len();
    let mut pos = 0usize;
    let mut recs = Vec::with_capacity((n / 160).clamp(16, 1 << 20));

    while pos < n {
        if max_records > 0 && recs.len() >= max_records {
            break;
        }
        let rec_start = pos;
        while pos < n && matches!(buf[pos], b'\n' | b'\r' | b' ' | b'\t') {
            pos += 1;
        }
        if pos >= n {
            return (recs, n, true);
        }
        if buf[pos] != b'@' {
            return (Vec::new(), 0, false);
        }
        let Some(rel_nl0) = find_newline(&buf[pos + 1..]) else {
            return if eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        };
        let nl0 = pos + 1 + rel_nl0;
        let h_end = if nl0 > pos + 1 && buf[nl0 - 1] == b'\r' {
            nl0 - 1
        } else {
            nl0
        };

        let l1_s = nl0 + 1;
        if l1_s >= n {
            return if eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        }
        let Ok(rel_nl1) = find_newline_no_ws(&buf[l1_s..]) else {
            if !eof
                && find_newline(&buf[l1_s..]).is_none()
                && find_space_or_tab(&buf[l1_s..]).is_none()
            {
                return (recs, rec_start, true);
            }
            return (Vec::new(), 0, false);
        };
        let nl1 = l1_s + rel_nl1;
        let s_end = if nl1 > l1_s && buf[nl1 - 1] == b'\r' {
            nl1 - 1
        } else {
            nl1
        };
        let s_len = s_end - l1_s;

        let l2_s = nl1 + 1;
        if l2_s >= n {
            return if eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        }
        if buf[l2_s] != b'+' {
            return (Vec::new(), 0, false);
        }
        let Some(rel_nl2) = find_newline(&buf[l2_s + 1..]) else {
            return if eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        };
        let nl2 = l2_s + 1 + rel_nl2;

        let l3_s = nl2 + 1;
        if l3_s > n {
            return if eof {
                (Vec::new(), 0, false)
            } else {
                (recs, rec_start, true)
            };
        }
        let nl3 = match find_newline_no_ws(&buf[l3_s..]) {
            Ok(rel_nl3) => l3_s + rel_nl3,
            Err(()) => {
                if !eof {
                    if find_space_or_tab(&buf[l3_s..]).is_some() {
                        return (Vec::new(), 0, false);
                    }
                    return (recs, rec_start, true);
                }
                if find_newline(&buf[l3_s..]).is_some() || find_space_or_tab(&buf[l3_s..]).is_some()
                {
                    return (Vec::new(), 0, false);
                }
                n
            }
        };
        let q_end = if nl3 > l3_s && buf[nl3 - 1] == b'\r' {
            nl3 - 1
        } else {
            nl3
        };
        if (q_end - l3_s) != s_len {
            return (Vec::new(), 0, false);
        }

        recs.push(RawRecSpan {
            hdr_s: pos + 1,
            hdr_e: h_end,
            seq_s: l1_s,
            seq_l: s_len,
            qual_s: l3_s,
        });
        pos = (nl3 + 1).min(n);
    }
    (recs, pos, true)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compact_nonzero_avx2_prefix(flags: &[u8], out: &mut Vec<usize>) -> usize {
    let n = flags.len();
    let ptr = flags.as_ptr();
    let vz = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let mut m = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vz)) as u32);
        while m != 0 {
            out.push(i + m.trailing_zeros() as usize);
            m &= m - 1;
        }
        i += 32;
    }
    i
}

/// Compact non-zero byte flags (`0`/`1`) into sorted kept indices via NEON/AVX2/SWAR fast zero-skipping.
fn compact_nonzero_flags(flags: &[u8]) -> Vec<usize> {
    let n = flags.len();
    let mut out = Vec::new();
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    unsafe {
        let ptr = flags.as_ptr();
        let vz = vdupq_n_u8(0);
        while i + 32 <= n {
            let v0 = vld1q_u8(ptr.add(i));
            let v1 = vld1q_u8(ptr.add(i + 16));
            if vmaxvq_u8(vorrq_u8(v0, v1)) != 0 {
                let mut m0 = neon_movemask_nibble(vcgtq_u8(v0, vz));
                while m0 != 0 {
                    let lane = (m0.trailing_zeros() as usize) >> 2;
                    out.push(i + lane);
                    m0 &= !(0xFu64 << (lane << 2));
                }
                let mut m1 = neon_movemask_nibble(vcgtq_u8(v1, vz));
                while m1 != 0 {
                    let lane = (m1.trailing_zeros() as usize) >> 2;
                    out.push(i + 16 + lane);
                    m1 &= !(0xFu64 << (lane << 2));
                }
            }
            i += 32;
        }
        while i + 16 <= n {
            let v0 = vld1q_u8(ptr.add(i));
            if vmaxvq_u8(v0) != 0 {
                let mut m0 = neon_movemask_nibble(vcgtq_u8(v0, vz));
                while m0 != 0 {
                    let lane = (m0.trailing_zeros() as usize) >> 2;
                    out.push(i + lane);
                    m0 &= !(0xFu64 << (lane << 2));
                }
            }
            i += 16;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            i = unsafe { compact_nonzero_avx2_prefix(flags, &mut out) };
        }
    }

    while i + 8 <= n {
        let mut chunk = [0u8; 8];
        chunk.copy_from_slice(&flags[i..i + 8]);
        if u64::from_ne_bytes(chunk) != 0 {
            for (k, &b) in chunk.iter().enumerate() {
                if b != 0 {
                    out.push(i + k);
                }
            }
        }
        i += 8;
    }
    while i < n {
        if flags[i] != 0 {
            out.push(i);
        }
        i += 1;
    }
    out
}

#[inline]
fn extract_header_span(
    buf: &[u8],
    hdr_s: usize,
    hdr_e: usize,
    truncate_id: bool,
) -> (usize, usize) {
    let mut hs = hdr_s;
    while hs < hdr_e && matches!(buf[hs], b' ' | b'\t') {
        hs += 1;
    }
    let he = if truncate_id {
        match find_space_or_tab(&buf[hs..hdr_e]) {
            Some(rel) => hs + rel,
            None => hdr_e,
        }
    } else {
        let mut e = hdr_e;
        while e > hs && matches!(buf[e - 1], b' ' | b'\t') {
            e -= 1;
        }
        e
    };
    (hs, he - hs)
}

fn pack_kept_records(
    buf: &[u8],
    spans: &[RawRecSpan],
    kept_indices: &[usize],
    truncate_id: bool,
    uppercase: bool,
    phred_offset: i32,
) -> BlFastqParseResult {
    let n_kept = kept_indices.len();
    if n_kept == 0 {
        return BlFastqParseResult::empty_ok();
    }

    let mut max_id = 1usize;
    let mut id_spans: Vec<(usize, usize)> = Vec::with_capacity(n_kept);
    let mut offsets = Vec::with_capacity(n_kept);
    let mut lengths = Vec::with_capacity(n_kept);
    let mut tot_bases = 0usize;

    for &idx in kept_indices {
        let sp = spans[idx];
        let (id_s, id_l) = extract_header_span(buf, sp.hdr_s, sp.hdr_e, truncate_id);
        if id_l > max_id {
            max_id = id_l;
        }
        id_spans.push((id_s, id_l));
        offsets.push(tot_bases as i32);
        lengths.push(sp.seq_l as i32);
        tot_bases += sp.seq_l;
    }

    let mut ids_u8 = vec![0u8; n_kept * max_id];
    let mut quals_u8: Vec<u8> = Vec::with_capacity(tot_bases);
    let ids_ptr = SendMutPtr(ids_u8.as_mut_ptr());
    let quals_ptr = SendMutPtr(quals_u8.spare_capacity_mut().as_mut_ptr() as *mut u8);
    let id_spans_ref = &id_spans;
    let offs_ref = &offsets;

    let seqs_u8 = unsafe {
        let s_vec = alloc_vec_with::<u8>(tot_bases, |raw_seqs_p| {
            let seqs_ptr = SendMutPtr(raw_seqs_p);
            parallel_for(n_kept, 256, |ks, ke| {
                for out_i in ks..ke {
                    let sp = spans[kept_indices[out_i]];
                    let (id_s, id_l) = id_spans_ref[out_i];
                    if id_l > 0 {
                        ptr::copy_nonoverlapping(
                            buf.as_ptr().add(id_s),
                            ids_ptr.ptr().add(out_i * max_id),
                            id_l,
                        );
                    }
                    if sp.seq_l > 0 {
                        let dst = offs_ref[out_i] as usize;
                        let s_out =
                            core::slice::from_raw_parts_mut(seqs_ptr.ptr().add(dst), sp.seq_l);
                        let q_out =
                            core::slice::from_raw_parts_mut(quals_ptr.ptr().add(dst), sp.seq_l);
                        pack_seq_qual_simd(
                            &buf[sp.seq_s..sp.seq_s + sp.seq_l],
                            &buf[sp.qual_s..sp.qual_s + sp.seq_l],
                            s_out,
                            q_out,
                            uppercase,
                            phred_offset,
                        );
                    }
                }
            });
        });
        quals_u8.set_len(tot_bases);
        s_vec
    };

    BlFastqParseResult {
        ok: 1,
        n_records: n_kept,
        max_id,
        ids: BlBuf::from_vec(ids_u8),
        seqs: BlBuf::from_vec(seqs_u8),
        quals: BlBuf::from_vec(quals_u8),
        offsets: BlBuf::from_vec(offsets),
        lengths: BlBuf::from_vec(lengths),
    }
}

fn sieve_single_buffer(
    buf: &[u8],
    eof: bool,
    truncate_id: bool,
    uppercase: bool,
    phred_offset: i32,
    max_records: usize,
    seed_lut: &[u64; 256],
    comp_lut: Option<&[u64; 256]>,
    k: usize,
    canonical: bool,
    bloom_row: &[u64],
    n_blocks: usize,
    num_hashes: usize,
    min_hits: usize,
) -> (BlFastqParseResult, usize) {
    let (spans, consumed, ok) = scan_4line_spans(buf, eof, max_records);
    if !ok {
        return (BlFastqParseResult::fail(), 0);
    }
    let n_recs = spans.len();
    if n_recs == 0 {
        return (BlFastqParseResult::empty_ok(), consumed);
    }

    let mut pass_flags = vec![0u8; n_recs];
    let pf_ptr = SendMutPtr(pass_flags.as_mut_ptr());
    parallel_for(n_recs, 256, |rs, re| {
        for r in rs..re {
            let sp = spans[r];
            let seq = &buf[sp.seq_s..sp.seq_s + sp.seq_l];
            let hit = seq_has_min_bloom_hits(
                seq, k, canonical, seed_lut, comp_lut, bloom_row, n_blocks, num_hashes, min_hits,
            );
            unsafe { *pf_ptr.ptr().add(r) = u8::from(hit) };
        }
    });

    let kept = compact_nonzero_flags(&pass_flags);
    (
        pack_kept_records(buf, &spans, &kept, truncate_id, uppercase, phred_offset),
        consumed,
    )
}

fn sieve_paired_buffers(
    buf1: &[u8],
    buf2: &[u8],
    eof: bool,
    truncate_id: bool,
    uppercase: bool,
    phred_offset: i32,
    max_pairs: usize,
    seed_lut: &[u64; 256],
    comp_lut: Option<&[u64; 256]>,
    k: usize,
    canonical: bool,
    bloom_row: &[u64],
    n_blocks: usize,
    num_hashes: usize,
    min_hits: usize,
) -> (BlFastqParseResult, BlFastqParseResult, usize, usize) {
    let (spans1, _, ok1) = scan_4line_spans(buf1, eof, max_pairs);
    let (spans2, _, ok2) = scan_4line_spans(buf2, eof, max_pairs);
    if !ok1 || !ok2 || (eof && spans1.len() != spans2.len()) {
        return (BlFastqParseResult::fail(), BlFastqParseResult::fail(), 0, 0);
    }
    let n_pairs = spans1.len().min(spans2.len());
    if n_pairs == 0 {
        return (
            BlFastqParseResult::empty_ok(),
            BlFastqParseResult::empty_ok(),
            0,
            0,
        );
    }

    let end_byte = |b: &[u8], sp: RawRecSpan| -> usize {
        let mut p = sp.qual_s + sp.seq_l;
        if p < b.len() && b[p] == b'\r' {
            p += 1;
        }
        if p < b.len() && b[p] == b'\n' {
            p += 1;
        }
        p
    };
    let c1 = end_byte(buf1, spans1[n_pairs - 1]);
    let c2 = end_byte(buf2, spans2[n_pairs - 1]);

    let mut pass_flags = vec![0u8; n_pairs];
    let pf_ptr = SendMutPtr(pass_flags.as_mut_ptr());
    parallel_for(n_pairs, 256, |ps, pe| {
        for p in ps..pe {
            let sp1 = spans1[p];
            let s1 = &buf1[sp1.seq_s..sp1.seq_s + sp1.seq_l];
            let hit = if seq_has_min_bloom_hits(
                s1, k, canonical, seed_lut, comp_lut, bloom_row, n_blocks, num_hashes, min_hits,
            ) {
                true
            } else {
                let sp2 = spans2[p];
                let s2 = &buf2[sp2.seq_s..sp2.seq_s + sp2.seq_l];
                seq_has_min_bloom_hits(
                    s2, k, canonical, seed_lut, comp_lut, bloom_row, n_blocks, num_hashes, min_hits,
                )
            };
            unsafe { *pf_ptr.ptr().add(p) = u8::from(hit) };
        }
    });

    let kept = compact_nonzero_flags(&pass_flags);
    let r1 = pack_kept_records(
        buf1,
        &spans1[..n_pairs],
        &kept,
        truncate_id,
        uppercase,
        phred_offset,
    );
    let r2 = pack_kept_records(
        buf2,
        &spans2[..n_pairs],
        &kept,
        truncate_id,
        uppercase,
        phred_offset,
    );
    (r1, r2, c1, c2)
}

fn read_file_raw_or_gzip(path_bytes: &[u8]) -> Option<Vec<u8>> {
    let path_str = core::str::from_utf8(path_bytes).ok()?;
    let mut file = File::open(path_str).ok()?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw).ok()?;
    decompress_gzip_bytes_all(&raw)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_sieve_chunk(
    buf_ptr: *const u8,
    buf_len: usize,
    eof: u8,
    truncate_id: u8,
    uppercase: u8,
    phred_offset: i32,
    max_records: usize,
    seed_lut_ptr: *const u64,
    comp_seed_lut_ptr: *const u64,
    k: usize,
    canonical: u8,
    bloom_words_ptr: *const u64,
    n_blocks: usize,
    num_hashes: usize,
    min_hits: usize,
    out_consumed: *mut usize,
    out_res: *mut BlFastqParseResult,
) {
    if out_res.is_null() {
        return;
    }
    if seed_lut_ptr.is_null() {
        if !out_consumed.is_null() {
            unsafe { *out_consumed = 0 };
        }
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    }
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    let seed_lut: &[u64; 256] = unsafe { &*(seed_lut_ptr as *const [u64; 256]) };
    let canon = canonical != 0 && !comp_seed_lut_ptr.is_null();
    let comp_lut = if canon {
        Some(unsafe { &*(comp_seed_lut_ptr as *const [u64; 256]) })
    } else {
        None
    };
    let bloom_row = unsafe { slice_or_empty(bloom_words_ptr, n_blocks * 8) };
    let (res, consumed) = sieve_single_buffer(
        buf,
        eof != 0,
        truncate_id != 0,
        uppercase != 0,
        phred_offset,
        max_records,
        seed_lut,
        comp_lut,
        k,
        canon,
        bloom_row,
        n_blocks,
        num_hashes,
        min_hits,
    );
    if !out_consumed.is_null() {
        unsafe { *out_consumed = consumed };
    }
    unsafe { *out_res = res };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_sieve_paired_chunk(
    buf1_ptr: *const u8,
    buf1_len: usize,
    buf2_ptr: *const u8,
    buf2_len: usize,
    eof: u8,
    truncate_id: u8,
    uppercase: u8,
    phred_offset: i32,
    max_pairs: usize,
    seed_lut_ptr: *const u64,
    comp_seed_lut_ptr: *const u64,
    k: usize,
    canonical: u8,
    bloom_words_ptr: *const u64,
    n_blocks: usize,
    num_hashes: usize,
    min_hits: usize,
    out_consumed1: *mut usize,
    out_consumed2: *mut usize,
    out_res1: *mut BlFastqParseResult,
    out_res2: *mut BlFastqParseResult,
) {
    if out_res1.is_null() || out_res2.is_null() {
        return;
    }
    if seed_lut_ptr.is_null() {
        if !out_consumed1.is_null() {
            unsafe { *out_consumed1 = 0 };
        }
        if !out_consumed2.is_null() {
            unsafe { *out_consumed2 = 0 };
        }
        unsafe {
            *out_res1 = BlFastqParseResult::fail();
            *out_res2 = BlFastqParseResult::fail();
        }
        return;
    }
    let buf1 = unsafe { slice_or_empty(buf1_ptr, buf1_len) };
    let buf2 = unsafe { slice_or_empty(buf2_ptr, buf2_len) };
    let seed_lut: &[u64; 256] = unsafe { &*(seed_lut_ptr as *const [u64; 256]) };
    let canon = canonical != 0 && !comp_seed_lut_ptr.is_null();
    let comp_lut = if canon {
        Some(unsafe { &*(comp_seed_lut_ptr as *const [u64; 256]) })
    } else {
        None
    };
    let bloom_row = unsafe { slice_or_empty(bloom_words_ptr, n_blocks * 8) };
    let (r1, r2, c1, c2) = sieve_paired_buffers(
        buf1,
        buf2,
        eof != 0,
        truncate_id != 0,
        uppercase != 0,
        phred_offset,
        max_pairs,
        seed_lut,
        comp_lut,
        k,
        canon,
        bloom_row,
        n_blocks,
        num_hashes,
        min_hits,
    );
    if !out_consumed1.is_null() {
        unsafe { *out_consumed1 = c1 };
    }
    if !out_consumed2.is_null() {
        unsafe { *out_consumed2 = c2 };
    }
    unsafe {
        *out_res1 = r1;
        *out_res2 = r2;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_sieve_file(
    path_ptr: *const u8,
    path_len: usize,
    truncate_id: u8,
    uppercase: u8,
    phred_offset: i32,
    max_records: usize,
    seed_lut_ptr: *const u64,
    comp_seed_lut_ptr: *const u64,
    k: usize,
    canonical: u8,
    bloom_words_ptr: *const u64,
    n_blocks: usize,
    num_hashes: usize,
    min_hits: usize,
    out_res: *mut BlFastqParseResult,
) {
    if out_res.is_null() {
        return;
    }
    if seed_lut_ptr.is_null() {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    }
    let path_b = unsafe { slice_or_empty(path_ptr, path_len) };
    let Some(uncomp) = read_file_raw_or_gzip(path_b) else {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let seed_lut: &[u64; 256] = unsafe { &*(seed_lut_ptr as *const [u64; 256]) };
    let canon = canonical != 0 && !comp_seed_lut_ptr.is_null();
    let comp_lut = if canon {
        Some(unsafe { &*(comp_seed_lut_ptr as *const [u64; 256]) })
    } else {
        None
    };
    let bloom_row = unsafe { slice_or_empty(bloom_words_ptr, n_blocks * 8) };
    let (res, _) = sieve_single_buffer(
        &uncomp,
        true,
        truncate_id != 0,
        uppercase != 0,
        phred_offset,
        max_records,
        seed_lut,
        comp_lut,
        k,
        canon,
        bloom_row,
        n_blocks,
        num_hashes,
        min_hits,
    );
    unsafe { *out_res = res };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_sieve_paired_files(
    path1_ptr: *const u8,
    path1_len: usize,
    path2_ptr: *const u8,
    path2_len: usize,
    truncate_id: u8,
    uppercase: u8,
    phred_offset: i32,
    max_pairs: usize,
    seed_lut_ptr: *const u64,
    comp_seed_lut_ptr: *const u64,
    k: usize,
    canonical: u8,
    bloom_words_ptr: *const u64,
    n_blocks: usize,
    num_hashes: usize,
    min_hits: usize,
    out_res1: *mut BlFastqParseResult,
    out_res2: *mut BlFastqParseResult,
) {
    if out_res1.is_null() || out_res2.is_null() {
        return;
    }
    if seed_lut_ptr.is_null() {
        unsafe {
            *out_res1 = BlFastqParseResult::fail();
            *out_res2 = BlFastqParseResult::fail();
        }
        return;
    }
    let p1 = unsafe { slice_or_empty(path1_ptr, path1_len) };
    let p2 = unsafe { slice_or_empty(path2_ptr, path2_len) };
    let (Some(u1), Some(u2)) = (read_file_raw_or_gzip(p1), read_file_raw_or_gzip(p2)) else {
        unsafe {
            *out_res1 = BlFastqParseResult::fail();
            *out_res2 = BlFastqParseResult::fail();
        }
        return;
    };
    let seed_lut: &[u64; 256] = unsafe { &*(seed_lut_ptr as *const [u64; 256]) };
    let canon = canonical != 0 && !comp_seed_lut_ptr.is_null();
    let comp_lut = if canon {
        Some(unsafe { &*(comp_seed_lut_ptr as *const [u64; 256]) })
    } else {
        None
    };
    let bloom_row = unsafe { slice_or_empty(bloom_words_ptr, n_blocks * 8) };
    let (r1, r2, _, _) = sieve_paired_buffers(
        &u1,
        &u2,
        true,
        truncate_id != 0,
        uppercase != 0,
        phred_offset,
        max_pairs,
        seed_lut,
        comp_lut,
        k,
        canon,
        bloom_row,
        n_blocks,
        num_hashes,
        min_hits,
    );
    unsafe {
        *out_res1 = r1;
        *out_res2 = r2;
    }
}
