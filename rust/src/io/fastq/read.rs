//! Unified single-end, interleaved, & dual-stream paired-end FASTQ reader (`bl_fastq_read_*`)
//! with optional rolling `NtHash2` `BloomFilter` sieving and native raw/BGZF/`.gz`/`.zst` file I/O.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::hash::seq_has_min_bloom_hits;
use crate::io::fastq::gz::read_file_raw_or_compressed;
use crate::io::fastq::{
    BlFastqParseResult, FQ_CANONICAL, FQ_INTERLEAVED, FQ_REQUIRE_BOTH, FQ_TRUNC_ID, FQ_UPPER,
    FQ_VALIDATE_MATES, RawRecSpan, mates_match, pack_spans_with, scan_4line_spans,
};
use crate::soa::buf::slice_or_empty;
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_join};
#[cfg(target_arch = "aarch64")]
use crate::soa::simd::neon_movemask_nibble;

#[repr(C)]
pub struct BlFastqReadCfg {
    pub flags: u8,
    pub phred_offset: i32,
    pub max_records: usize,
    pub max_bases: usize,
    pub k: usize,
    pub n_blocks: usize,
    pub num_hashes: usize,
    pub min_hits: usize,
    pub seed_lut_ptr: *const u64,
    pub comp_seed_lut_ptr: *const u64,
    pub bloom_words_ptr: *const u64,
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
    unsafe fn from_cfg(cfg: &BlFastqReadCfg) -> Result<Option<Self>, ()> {
        if cfg.seed_lut_ptr.is_null() || cfg.min_hits == 0 {
            return Ok(None);
        }
        if cfg.bloom_words_ptr.is_null() || cfg.n_blocks == 0 || cfg.k == 0 {
            return Err(());
        }
        let canon = (cfg.flags & FQ_CANONICAL) != 0 && !cfg.comp_seed_lut_ptr.is_null();
        Ok(Some(Self {
            seed_lut: unsafe { &*(cfg.seed_lut_ptr as *const [u64; 256]) },
            comp_lut: canon.then(|| unsafe { &*(cfg.comp_seed_lut_ptr as *const [u64; 256]) }),
            canon,
            bloom_row: unsafe { slice_or_empty(cfg.bloom_words_ptr, cfg.n_blocks * 8) },
            k: cfg.k,
            n_blocks: cfg.n_blocks,
            num_hashes: cfg.num_hashes,
            min_hits: cfg.min_hits,
        }))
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

/// Validate paired mate headers and optionally evaluate Bloom filter gating in one parallel pass.
fn filter_and_validate_pairs<'a, F>(
    n_pairs: usize,
    validate_mates: bool,
    bloom: Option<&BloomSpec<'_>>,
    require_both: bool,
    get_pair: F,
) -> Result<Option<Vec<usize>>, ()>
where
    F: Fn(usize) -> (&'a [u8], RawRecSpan, &'a [u8], RawRecSpan) + Sync,
{
    if !validate_mates && bloom.is_none() {
        return Ok(None);
    }
    let mate_err = AtomicBool::new(false);
    let mut pass_flags = if bloom.is_some() {
        vec![0u8; n_pairs]
    } else {
        Vec::new()
    };
    let pf_ptr = SendMutPtr(pass_flags.as_mut_ptr());
    let chunk = if bloom.is_some() { 256 } else { 512 };

    parallel_for(n_pairs, chunk, |ps, pe| {
        for p in ps..pe {
            if validate_mates && mate_err.load(Ordering::Relaxed) {
                return;
            }
            let (b1, sp1, b2, sp2) = get_pair(p);
            if validate_mates
                && !mates_match(b1, (sp1.hdr_s, sp1.hdr_e), b2, (sp2.hdr_s, sp2.hdr_e))
            {
                mate_err.store(true, Ordering::Relaxed);
                return;
            }
            if let Some(bs) = bloom {
                let s1 = &b1[sp1.seq_s..sp1.seq_s + sp1.seq_l];
                let s2 = &b2[sp2.seq_s..sp2.seq_s + sp2.seq_l];
                let hit = if require_both {
                    bs.matches(s1) && bs.matches(s2)
                } else {
                    bs.matches(s1) || bs.matches(s2)
                };
                unsafe { *pf_ptr.ptr().add(p) = u8::from(hit) };
            }
        }
    });

    if mate_err.load(Ordering::Relaxed) {
        return Err(());
    }
    Ok(bloom.map(|_| compact_nonzero_flags(&pass_flags)))
}

fn read_single_buffer(
    buf: &[u8],
    eof: bool,
    cfg: &BlFastqReadCfg,
    bloom: Option<&BloomSpec<'_>>,
) -> (BlFastqParseResult, usize) {
    let truncate_id = (cfg.flags & FQ_TRUNC_ID) != 0;
    let uppercase = (cfg.flags & FQ_UPPER) != 0;
    let interleaved = (cfg.flags & FQ_INTERLEAVED) != 0;
    let validate_mates = (cfg.flags & FQ_VALIDATE_MATES) != 0;
    let require_both = (cfg.flags & FQ_REQUIRE_BOTH) != 0;
    let eff_max_bases = if bloom.is_some() { 0 } else { cfg.max_bases };

    let (spans, mut consumed, ok) = scan_4line_spans(buf, eof, cfg.max_records, eff_max_bases);
    if !ok {
        return (BlFastqParseResult::fail(), 0);
    }
    let n_recs = spans.len();
    if n_recs == 0 {
        return (BlFastqParseResult::empty_ok(), consumed);
    }

    if !interleaved {
        let res = if let Some(bs) = bloom {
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
            pack_spans_with(
                kept.len(),
                truncate_id,
                false,
                uppercase,
                cfg.phred_offset,
                |i| (buf, spans[kept[i]]),
            )
        } else {
            pack_spans_with(
                n_recs,
                truncate_id,
                false,
                uppercase,
                cfg.phred_offset,
                |i| (buf, spans[i]),
            )
        };
        return (res, consumed);
    }

    let n_pairs = n_recs / 2;
    let hit_limit = cfg.max_records > 0 && n_recs >= cfg.max_records;
    let hit_bases =
        eff_max_bases > 0 && spans.iter().map(|s| s.seq_l).sum::<usize>() >= eff_max_bases;
    if eof && (n_recs & 1) != 0 && !hit_limit && !hit_bases {
        return (BlFastqParseResult::mate_err(), 0);
    }
    if n_pairs == 0 {
        return (BlFastqParseResult::empty_ok(), 0);
    }
    let use_recs = n_pairs * 2;
    if use_recs < n_recs {
        consumed = spans[use_recs - 1].rec_end;
    }

    let Ok(kept_opt) =
        filter_and_validate_pairs(n_pairs, validate_mates, bloom, require_both, |p| {
            (buf, spans[p * 2], buf, spans[p * 2 + 1])
        })
    else {
        return (BlFastqParseResult::mate_err(), 0);
    };
    let n_out = kept_opt.as_ref().map_or(use_recs, |kp| kp.len() * 2);
    let res =
        pack_spans_with(
            n_out,
            truncate_id,
            true,
            uppercase,
            cfg.phred_offset,
            |i| match &kept_opt {
                Some(kp) => (buf, spans[kp[i >> 1] * 2 + (i & 1)]),
                None => (buf, spans[i]),
            },
        );
    (res, consumed)
}

fn read_paired_buffers(
    buf1: &[u8],
    eof1: bool,
    buf2: &[u8],
    eof2: bool,
    cfg: &BlFastqReadCfg,
    bloom: Option<&BloomSpec<'_>>,
) -> (BlFastqParseResult, usize, usize) {
    let truncate_id = (cfg.flags & FQ_TRUNC_ID) != 0;
    let uppercase = (cfg.flags & FQ_UPPER) != 0;
    let validate_mates = (cfg.flags & FQ_VALIDATE_MATES) != 0;
    let require_both = (cfg.flags & FQ_REQUIRE_BOTH) != 0;
    let eff_max_bases = if bloom.is_some() { 0 } else { cfg.max_bases };

    let (spans1, c1_full, ok1) = scan_4line_spans(buf1, eof1, cfg.max_records, 0);
    let (spans2, c2_full, ok2) = scan_4line_spans(buf2, eof2, cfg.max_records, 0);
    if !ok1 || !ok2 {
        return (BlFastqParseResult::fail(), 0, 0);
    }

    let mut n_pairs = spans1.len().min(spans2.len());
    if cfg.max_records > 0 {
        n_pairs = n_pairs.min(cfg.max_records);
    }
    if eff_max_bases > 0 && n_pairs > 0 {
        let mut acc_bp = 0usize;
        let mut cut = 0usize;
        for p in 0..n_pairs {
            let pair_bp = spans1[p].seq_l + spans2[p].seq_l;
            if cut > 0 && acc_bp + pair_bp > eff_max_bases {
                break;
            }
            acc_bp += pair_bp;
            cut += 1;
            if acc_bp >= eff_max_bases {
                break;
            }
        }
        n_pairs = cut;
    }

    if n_pairs == 0 {
        if (eof1 && !spans2.is_empty()) || (eof2 && !spans1.is_empty()) {
            return (BlFastqParseResult::mate_err(), 0, 0);
        }
        let (c1, c2) = if eof1 && eof2 && spans1.is_empty() && spans2.is_empty() {
            (c1_full, c2_full)
        } else {
            (0, 0)
        };
        return (BlFastqParseResult::empty_ok(), c1, c2);
    }
    if eof1 && eof2 && cfg.max_records == 0 && eff_max_bases == 0 && spans1.len() != spans2.len() {
        return (BlFastqParseResult::mate_err(), 0, 0);
    }

    let Ok(kept_opt) =
        filter_and_validate_pairs(n_pairs, validate_mates, bloom, require_both, |p| {
            (buf1, spans1[p], buf2, spans2[p])
        })
    else {
        return (BlFastqParseResult::mate_err(), 0, 0);
    };

    let c1 = if n_pairs == spans1.len() {
        c1_full
    } else {
        spans1[n_pairs - 1].rec_end
    };
    let c2 = if n_pairs == spans2.len() {
        c2_full
    } else {
        spans2[n_pairs - 1].rec_end
    };
    let n_kept_pairs = kept_opt.as_ref().map_or(n_pairs, Vec::len);
    let res = pack_spans_with(
        n_kept_pairs * 2,
        truncate_id,
        true,
        uppercase,
        cfg.phred_offset,
        |i| {
            let p = match &kept_opt {
                Some(kp) => kp[i >> 1],
                None => i >> 1,
            };
            if (i & 1) == 0 {
                (buf1, spans1[p])
            } else {
                (buf2, spans2[p])
            }
        },
    );
    (res, c1, c2)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_read_chunk(
    buf_ptr: *const u8,
    buf_len: usize,
    eof: u8,
    cfg_ptr: *const BlFastqReadCfg,
    out_consumed: *mut usize,
    out_res: *mut BlFastqParseResult,
) {
    if !out_consumed.is_null() {
        unsafe { *out_consumed = 0 };
    }
    if out_res.is_null() {
        return;
    }
    if cfg_ptr.is_null() {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    }
    let cfg = unsafe { &*cfg_ptr };
    let Ok(bloom) = (unsafe { BloomSpec::from_cfg(cfg) }) else {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let buf = unsafe { slice_or_empty(buf_ptr, buf_len) };
    let (res, consumed) = read_single_buffer(buf, eof != 0, cfg, bloom.as_ref());
    if !out_consumed.is_null() {
        unsafe { *out_consumed = consumed };
    }
    unsafe { *out_res = res };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_read_file(
    path_ptr: *const u8,
    path_len: usize,
    cfg_ptr: *const BlFastqReadCfg,
    out_res: *mut BlFastqParseResult,
) {
    if out_res.is_null() {
        return;
    }
    if cfg_ptr.is_null() {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    }
    let cfg = unsafe { &*cfg_ptr };
    let path_b = unsafe { slice_or_empty(path_ptr, path_len) };
    let (Ok(bloom), Some(uncomp)) = (
        unsafe { BloomSpec::from_cfg(cfg) },
        read_file_raw_or_compressed(path_b),
    ) else {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let (res, _) = read_single_buffer(&uncomp, true, cfg, bloom.as_ref());
    unsafe { *out_res = res };
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_read_paired_chunk(
    buf1_ptr: *const u8,
    buf1_len: usize,
    eof1: u8,
    buf2_ptr: *const u8,
    buf2_len: usize,
    eof2: u8,
    cfg_ptr: *const BlFastqReadCfg,
    out_consumed1: *mut usize,
    out_consumed2: *mut usize,
    out_res: *mut BlFastqParseResult,
) {
    if !out_consumed1.is_null() {
        unsafe { *out_consumed1 = 0 };
    }
    if !out_consumed2.is_null() {
        unsafe { *out_consumed2 = 0 };
    }
    if out_res.is_null() {
        return;
    }
    if cfg_ptr.is_null() {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    }
    let cfg = unsafe { &*cfg_ptr };
    let Ok(bloom) = (unsafe { BloomSpec::from_cfg(cfg) }) else {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let buf1 = unsafe { slice_or_empty(buf1_ptr, buf1_len) };
    let buf2 = unsafe { slice_or_empty(buf2_ptr, buf2_len) };
    let (res, c1, c2) = read_paired_buffers(buf1, eof1 != 0, buf2, eof2 != 0, cfg, bloom.as_ref());
    if !out_consumed1.is_null() {
        unsafe { *out_consumed1 = c1 };
    }
    if !out_consumed2.is_null() {
        unsafe { *out_consumed2 = c2 };
    }
    unsafe { *out_res = res };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fastq_read_paired_files(
    path1_ptr: *const u8,
    path1_len: usize,
    path2_ptr: *const u8,
    path2_len: usize,
    cfg_ptr: *const BlFastqReadCfg,
    out_res: *mut BlFastqParseResult,
) {
    if out_res.is_null() {
        return;
    }
    if cfg_ptr.is_null() {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    }
    let cfg = unsafe { &*cfg_ptr };
    let p1 = unsafe { slice_or_empty(path1_ptr, path1_len) };
    let p2 = unsafe { slice_or_empty(path2_ptr, path2_len) };
    let Ok(bloom) = (unsafe { BloomSpec::from_cfg(cfg) }) else {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let (u1, u2) = parallel_join(
        || read_file_raw_or_compressed(p1),
        || read_file_raw_or_compressed(p2),
    );
    let (Some(b1), Some(b2)) = (u1, u2) else {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let (res, _, _) = read_paired_buffers(&b1, true, &b2, true, cfg, bloom.as_ref());
    unsafe { *out_res = res };
}
