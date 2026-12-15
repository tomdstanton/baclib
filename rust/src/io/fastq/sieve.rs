//! Rolling `NtHash2` `BloomFilter` single-end & paired-end FASTQ read sieve (`bl_fastq_sieve_*`)
//! with built-in raw, `libz`/BGZF `.gz`, and parallel Seekable Zstandard `.zst` file loading.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr;
use std::fs::File;
use std::io::Read;

use crate::hash::seq_has_min_bloom_hits;
use crate::io::fastq::BlFastqParseResult;
use crate::io::zstd::{ZSTD_MAGIC, decompress_bytes_all};
use crate::soa::buf::{BlBuf, alloc_vec_with, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
#[cfg(target_arch = "aarch64")]
use crate::soa::simd::neon_movemask_nibble;
use crate::soa::simd::{find_newline, find_newline_no_ws, find_space_or_tab, pack_seq_qual_simd};

#[cfg(unix)]
mod libz {
    use core::ffi::{c_char, c_int, c_uint, c_ulong, c_void};
    use core::mem::{size_of, zeroed};
    use core::sync::atomic::{AtomicBool, Ordering};

    use crate::soa::pool::{SendMutPtr, parallel_for};

    const Z_OK: c_int = 0;
    const Z_STREAM_END: c_int = 1;
    const Z_NO_FLUSH: c_int = 0;
    const GZIP_WINDOW_BITS: c_int = 16 + 15;

    #[repr(C)]
    struct ZStream {
        next_in: *const u8,
        avail_in: c_uint,
        total_in: c_ulong,
        next_out: *mut u8,
        avail_out: c_uint,
        total_out: c_ulong,
        msg: *const c_char,
        state: *mut c_void,
        zalloc: Option<unsafe extern "C" fn(*mut c_void, c_uint, c_uint) -> *mut c_void>,
        zfree: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
        opaque: *mut c_void,
        data_type: c_int,
        adler: c_ulong,
        reserved: c_ulong,
    }

    #[link(name = "z")]
    unsafe extern "C" {
        fn inflateInit2_(
            strm: *mut ZStream,
            window_bits: c_int,
            version: *const c_char,
            stream_size: c_int,
        ) -> c_int;
        fn inflate(strm: *mut ZStream, flush: c_int) -> c_int;
        fn inflateReset(strm: *mut ZStream) -> c_int;
        fn inflateEnd(strm: *mut ZStream) -> c_int;
        fn zlibVersion() -> *const c_char;
    }

    struct GzipInflater {
        strm: ZStream,
        initialized: bool,
    }

    impl GzipInflater {
        fn new() -> Option<Self> {
            let mut strm: ZStream = unsafe { zeroed() };
            let rc = unsafe {
                inflateInit2_(
                    &mut strm,
                    GZIP_WINDOW_BITS,
                    zlibVersion(),
                    size_of::<ZStream>() as c_int,
                )
            };
            (rc == Z_OK).then_some(Self {
                strm,
                initialized: true,
            })
        }

        fn reset(&mut self) -> bool {
            unsafe { inflateReset(&mut self.strm) == Z_OK }
        }

        fn decompress_member(&mut self, src: &[u8], dst: &mut [u8]) -> Option<usize> {
            if !self.reset() {
                return None;
            }
            self.strm.next_in = src.as_ptr();
            self.strm.avail_in = src.len() as c_uint;
            self.strm.next_out = dst.as_mut_ptr();
            self.strm.avail_out = dst.len() as c_uint;
            let rc = unsafe { inflate(&mut self.strm, Z_NO_FLUSH) };
            (rc == Z_STREAM_END || rc == Z_OK).then_some(dst.len() - (self.strm.avail_out as usize))
        }
    }

    impl Drop for GzipInflater {
        fn drop(&mut self) {
            if self.initialized {
                unsafe {
                    let _ = inflateEnd(&mut self.strm);
                }
                self.initialized = false;
            }
        }
    }

    #[derive(Copy, Clone)]
    struct BgzfBlock {
        comp_off: usize,
        comp_len: usize,
        uncomp_off: usize,
        uncomp_len: usize,
    }

    fn scan_bgzf_blocks(data: &[u8]) -> Option<(Vec<BgzfBlock>, usize)> {
        if data.len() < 28 || data[0] != 0x1f || data[1] != 0x8b || data[2] != 0x08 {
            return None;
        }
        let mut blocks = Vec::with_capacity(data.len() / 16384 + 4);
        let mut pos = 0usize;
        let mut uncomp_tot = 0usize;

        while pos < data.len() {
            if pos + 18 > data.len() {
                return None;
            }
            let hdr = &data[pos..];
            if hdr[0] != 0x1f || hdr[1] != 0x8b || hdr[2] != 0x08 || (hdr[3] & 0x04) == 0 {
                return None;
            }
            let xlen = u16::from_le_bytes([hdr[10], hdr[11]]) as usize;
            if pos + 12 + xlen + 8 > data.len() {
                return None;
            }
            let extra = &hdr[12..12 + xlen];
            let mut sub_pos = 0usize;
            let mut bsize_opt: Option<usize> = None;
            while sub_pos + 4 <= extra.len() {
                let slen = u16::from_le_bytes([extra[sub_pos + 2], extra[sub_pos + 3]]) as usize;
                if extra[sub_pos] == b'B'
                    && extra[sub_pos + 1] == b'C'
                    && slen == 2
                    && sub_pos + 6 <= extra.len()
                {
                    let bsize =
                        u16::from_le_bytes([extra[sub_pos + 4], extra[sub_pos + 5]]) as usize;
                    bsize_opt = Some(bsize + 1);
                    break;
                }
                sub_pos += 4 + slen;
            }
            let block_len = bsize_opt?;
            if block_len < 20 || pos + block_len > data.len() {
                return None;
            }
            let ip = pos + block_len - 4;
            let u_len =
                u32::from_le_bytes([data[ip], data[ip + 1], data[ip + 2], data[ip + 3]]) as usize;
            if u_len > 65536 {
                return None;
            }
            if u_len > 0 {
                blocks.push(BgzfBlock {
                    comp_off: pos,
                    comp_len: block_len,
                    uncomp_off: uncomp_tot,
                    uncomp_len: u_len,
                });
                uncomp_tot += u_len;
            }
            pos += block_len;
        }
        Some((blocks, uncomp_tot))
    }

    pub(super) fn decompress_gzip_bytes_all(comp: &[u8]) -> Option<Vec<u8>> {
        if comp.is_empty() {
            return Some(Vec::new());
        }
        if comp.len() < 10 || comp[0] != 0x1f || comp[1] != 0x8b {
            return Some(comp.to_vec());
        }
        if let Some((blocks, total_uncomp)) = scan_bgzf_blocks(comp) {
            if total_uncomp == 0 {
                return Some(Vec::new());
            }
            let mut out = vec![0u8; total_uncomp];
            let out_ptr = SendMutPtr(out.as_mut_ptr());
            let ok_flag = AtomicBool::new(true);
            parallel_for(blocks.len(), 8, |bs, be| {
                let Some(mut inf) = GzipInflater::new() else {
                    ok_flag.store(false, Ordering::Relaxed);
                    return;
                };
                for &blk in &blocks[bs..be] {
                    let src = &comp[blk.comp_off..blk.comp_off + blk.comp_len];
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(
                            out_ptr.ptr().add(blk.uncomp_off),
                            blk.uncomp_len,
                        )
                    };
                    if inf.decompress_member(src, dst) != Some(blk.uncomp_len) {
                        ok_flag.store(false, Ordering::Relaxed);
                        return;
                    }
                }
            });
            if ok_flag.load(Ordering::Relaxed) {
                return Some(out);
            }
        }

        let mut inf = GzipInflater::new()?;
        let mut out = Vec::with_capacity(comp.len().saturating_mul(3).max(65536));
        let mut scratch = vec![0u8; 256 * 1024];
        let mut in_pos = 0usize;

        while in_pos < comp.len() {
            while in_pos < comp.len() && matches!(comp[in_pos], 0 | b'\n' | b'\r' | b' ' | b'\t') {
                in_pos += 1;
            }
            if in_pos >= comp.len() {
                break;
            }
            if !inf.reset() {
                return None;
            }
            loop {
                let chunk_in = (comp.len() - in_pos).min(u32::MAX as usize);
                inf.strm.next_in = unsafe { comp.as_ptr().add(in_pos) };
                inf.strm.avail_in = chunk_in as c_uint;
                inf.strm.next_out = scratch.as_mut_ptr();
                inf.strm.avail_out = scratch.len() as c_uint;

                let rc = unsafe { inflate(&mut inf.strm, Z_NO_FLUSH) };
                let consumed = chunk_in - (inf.strm.avail_in as usize);
                let produced = scratch.len() - (inf.strm.avail_out as usize);
                in_pos += consumed;
                if produced > 0 {
                    out.extend_from_slice(&scratch[..produced]);
                }
                if rc == Z_STREAM_END {
                    break;
                }
                if rc != Z_OK || (consumed == 0 && produced == 0) {
                    return None;
                }
            }
        }
        Some(out)
    }
}

#[cfg(not(unix))]
mod libz {
    pub(super) fn decompress_gzip_bytes_all(comp: &[u8]) -> Option<Vec<u8>> {
        if comp.len() >= 2 && comp[0] == 0x1f && comp[1] == 0x8b {
            None
        } else {
            Some(comp.to_vec())
        }
    }
}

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
    let trim_cr = |s: usize, nl: usize| {
        if nl > s && buf[nl - 1] == b'\r' {
            nl - 1
        } else {
            nl
        }
    };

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
        let h_end = trim_cr(pos + 1, nl0);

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
        let s_len = trim_cr(l1_s, nl1) - l1_s;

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
        if (trim_cr(l3_s, nl3) - l3_s) != s_len {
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
        let push_lanes = |mut m: u64, base: usize, dst: &mut Vec<usize>| {
            while m != 0 {
                let lane = (m.trailing_zeros() as usize) >> 2;
                dst.push(base + lane);
                m &= !(0xFu64 << (lane << 2));
            }
        };
        let ptr = flags.as_ptr();
        let vz = vdupq_n_u8(0);
        while i + 32 <= n {
            let v0 = vld1q_u8(ptr.add(i));
            let v1 = vld1q_u8(ptr.add(i + 16));
            if vmaxvq_u8(vorrq_u8(v0, v1)) != 0 {
                push_lanes(neon_movemask_nibble(vcgtq_u8(v0, vz)), i, &mut out);
                push_lanes(neon_movemask_nibble(vcgtq_u8(v1, vz)), i + 16, &mut out);
            }
            i += 32;
        }
        while i + 16 <= n {
            let v0 = vld1q_u8(ptr.add(i));
            if vmaxvq_u8(v0) != 0 {
                push_lanes(neon_movemask_nibble(vcgtq_u8(v0, vz)), i, &mut out);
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
        find_space_or_tab(&buf[hs..hdr_e]).map_or(hdr_e, |rel| hs + rel)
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

struct BloomSpec<'a> {
    seed_lut: &'a [u64; 256],
    comp_lut: Option<&'a [u64; 256]>,
    canon: bool,
    bloom_row: &'a [u64],
    k: usize,
    n_blocks: usize,
    num_hashes: usize,
    min_hits: usize,
}

impl<'a> BloomSpec<'a> {
    #[inline]
    unsafe fn unpack(
        seed_lut_ptr: *const u64,
        comp_seed_lut_ptr: *const u64,
        k: usize,
        canonical: u8,
        bloom_words_ptr: *const u64,
        n_blocks: usize,
        num_hashes: usize,
        min_hits: usize,
    ) -> Option<Self> {
        if seed_lut_ptr.is_null() {
            return None;
        }
        let canon = canonical != 0 && !comp_seed_lut_ptr.is_null();
        Some(Self {
            seed_lut: unsafe { &*(seed_lut_ptr as *const [u64; 256]) },
            comp_lut: canon.then(|| unsafe { &*(comp_seed_lut_ptr as *const [u64; 256]) }),
            canon,
            bloom_row: unsafe { slice_or_empty(bloom_words_ptr, n_blocks * 8) },
            k,
            n_blocks,
            num_hashes,
            min_hits,
        })
    }

    #[inline]
    fn matches(&self, seq: &[u8]) -> bool {
        seq_has_min_bloom_hits(
            seq,
            self.k,
            self.canon,
            self.seed_lut,
            self.comp_lut,
            self.bloom_row,
            self.n_blocks,
            self.num_hashes,
            self.min_hits,
        )
    }
}

fn sieve_single_buffer(
    buf: &[u8],
    eof: bool,
    truncate_id: bool,
    uppercase: bool,
    phred_offset: i32,
    max_records: usize,
    bs: &BloomSpec<'_>,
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
            let hit = bs.matches(&buf[sp.seq_s..sp.seq_s + sp.seq_l]);
            unsafe { *pf_ptr.ptr().add(r) = u8::from(hit) };
        }
    });

    let kept = compact_nonzero_flags(&pass_flags);
    (
        pack_kept_records(buf, &spans, &kept, truncate_id, uppercase, phred_offset),
        consumed,
    )
}

fn read_file_raw_or_compressed(path_bytes: &[u8]) -> Option<Vec<u8>> {
    let path_str = core::str::from_utf8(path_bytes).ok()?;
    let mut file = File::open(path_str).ok()?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw).ok()?;
    if raw.starts_with(&ZSTD_MAGIC) {
        decompress_bytes_all(&raw)
    } else {
        libz::decompress_gzip_bytes_all(&raw)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_sieve_chunk(
    buf_ptr: *const u8,
    buf_len: usize,
    eof: u8,
    trunc_id: u8,
    upper: u8,
    phred_off: i32,
    max_recs: usize,
    s_ptr: *const u64,
    cs_ptr: *const u64,
    k: usize,
    canon: u8,
    bw_ptr: *const u64,
    nb: usize,
    nh: usize,
    mh: usize,
    out_consumed: *mut usize,
    out_res: *mut BlFastqParseResult,
) {
    if out_res.is_null() {
        return;
    }
    let Some(bs) = (unsafe { BloomSpec::unpack(s_ptr, cs_ptr, k, canon, bw_ptr, nb, nh, mh) })
    else {
        if !out_consumed.is_null() {
            unsafe { *out_consumed = 0 };
        }
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    let (res, consumed) = sieve_single_buffer(
        buf,
        eof != 0,
        trunc_id != 0,
        upper != 0,
        phred_off,
        max_recs,
        &bs,
    );
    if !out_consumed.is_null() {
        unsafe { *out_consumed = consumed };
    }
    unsafe { *out_res = res };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_sieve_file(
    path_ptr: *const u8,
    path_len: usize,
    trunc_id: u8,
    upper: u8,
    phred_off: i32,
    max_recs: usize,
    s_ptr: *const u64,
    cs_ptr: *const u64,
    k: usize,
    canon: u8,
    bw_ptr: *const u64,
    nb: usize,
    nh: usize,
    mh: usize,
    out_res: *mut BlFastqParseResult,
) {
    if out_res.is_null() {
        return;
    }
    let path_b = unsafe { slice_or_empty(path_ptr, path_len) };
    let (Some(bs), Some(uncomp)) = (
        unsafe { BloomSpec::unpack(s_ptr, cs_ptr, k, canon, bw_ptr, nb, nh, mh) },
        read_file_raw_or_compressed(path_b),
    ) else {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let (res, _) = sieve_single_buffer(
        &uncomp,
        true,
        trunc_id != 0,
        upper != 0,
        phred_off,
        max_recs,
        &bs,
    );
    unsafe { *out_res = res };
}
