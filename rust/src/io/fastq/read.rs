//! Unified single-end, interleaved, & dual-stream paired-end FASTQ reader (`bl_fastq_read_*`)
//! routing chunk and streaming file execution through one window processor and one `FastqAccumulator`.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::io::fastq::gz::{FastqByteStream, WINDOW_TARGET};
use crate::io::fastq::{
    BlFastqParseResult, FASTQ_ERR_MATE, FASTQ_ERR_OVERFLOW, FASTQ_FALLBACK, FASTQ_OK, FQ_CANONICAL,
    FQ_INTERLEAVED, FQ_REQUIRE_BOTH, FQ_TRUNC_ID, FQ_UPPER, FQ_VALIDATE_MATES, RawRecSpan,
    extract_display_id, mates_match, scan_4line_spans,
};
use crate::seq::kmers::sieve::{
    SIEVE_DENSE, SIEVE_MINIMIZER, SIEVE_RANDSTROBE, SIEVE_SYNCMER, SieveScratch, SieveSeeder,
};
use crate::seq::kmers::tables::KmerTables;
use crate::soa::buf::{BlBuf, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_for_init, parallel_join};
#[cfg(target_arch = "aarch64")]
use crate::soa::simd::neon_movemask_nibble;
use crate::soa::simd::pack_seq_qual_simd;

#[repr(C)]
pub struct BlFastqReadCfg {
    pub flags: u8,
    pub seeder_kind: u8,
    pub hasher_kind: u8,
    pub n_syms: u8,
    pub bits_per_char: u8,
    pub phred_offset: i32,
    pub max_records: usize,
    pub max_bases: usize,
    pub k: usize,
    pub w_or_s: usize,
    pub w_min: usize,
    pub w_max: usize,
    pub n_blocks: usize,
    pub num_hashes: usize,
    pub min_hits: usize,
    pub lut_ptr: *const u8,
    pub comp_lut_ptr: *const u8,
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
    if std::is_x86_feature_detected!("avx2") {
        i = unsafe { compact_nonzero_avx2_prefix(flags, &mut out) };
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
fn base_weighted_grain(
    n_items: usize,
    tot_bases: usize,
    target_bp: usize,
    max_grain: usize,
) -> usize {
    (target_bp / (tot_bases / n_items.max(1)).max(1)).clamp(1, max_grain)
}

struct BloomSpec<'a> {
    seeder: SieveSeeder,
    bloom_row: &'a [u64],
    n_blocks: usize,
    num_hashes: usize,
    min_hits: usize,
}

impl<'a> BloomSpec<'a> {
    #[inline]
    unsafe fn from_cfg(cfg: &BlFastqReadCfg) -> Result<Option<Self>, ()> {
        if cfg.min_hits == 0 {
            return Ok(None);
        }
        if cfg.num_hashes == 0 || cfg.k == 0 || (cfg.n_blocks > 0 && cfg.bloom_words_ptr.is_null())
        {
            return Err(());
        }
        let canon = (cfg.flags & FQ_CANONICAL) != 0;
        let make_tab = |k_len: usize, is_canon: bool| unsafe {
            let (clut, cseed) = if is_canon {
                (cfg.comp_lut_ptr, cfg.comp_seed_lut_ptr)
            } else {
                (ptr::null(), ptr::null())
            };
            KmerTables::from_ptrs(
                cfg.hasher_kind,
                is_canon,
                k_len,
                cfg.n_syms,
                cfg.bits_per_char,
                cfg.lut_ptr,
                clut,
                cfg.seed_lut_ptr,
                cseed,
            )
        };
        let seeder = match cfg.seeder_kind {
            SIEVE_DENSE => {
                if cfg.seed_lut_ptr.is_null() {
                    return Err(());
                }
                SieveSeeder::DenseSeq {
                    k: cfg.k,
                    seed_lut: unsafe { *(cfg.seed_lut_ptr as *const [u64; 256]) },
                    comp_lut: (canon && !cfg.comp_seed_lut_ptr.is_null())
                        .then(|| unsafe { *(cfg.comp_seed_lut_ptr as *const [u64; 256]) }),
                }
            }
            SIEVE_MINIMIZER if cfg.w_or_s > 0 => SieveSeeder::Minimizer {
                tables: make_tab(cfg.k, canon),
                w: cfg.w_or_s,
            },
            SIEVE_SYNCMER if cfg.w_or_s > 0 && cfg.w_or_s < cfg.k => SieveSeeder::Syncmer {
                s_tab: make_tab(cfg.w_or_s, canon),
                k_tab: make_tab(cfg.k, canon),
            },
            SIEVE_RANDSTROBE
                if cfg.w_or_s > 0
                    && cfg.w_or_s < cfg.k
                    && cfg.w_min > 0
                    && cfg.w_max >= cfg.w_min =>
            {
                SieveSeeder::Randstrobe {
                    s_tab: make_tab(cfg.w_or_s, false),
                    k_tab: make_tab(cfg.k, false),
                    w_min: cfg.w_min,
                    w_max: cfg.w_max,
                }
            }
            _ => return Err(()),
        };
        let bloom_row = if cfg.n_blocks == 0 {
            &[]
        } else {
            unsafe { slice_or_empty(cfg.bloom_words_ptr, cfg.n_blocks * 8) }
        };
        Ok(Some(Self {
            seeder,
            bloom_row,
            n_blocks: cfg.n_blocks,
            num_hashes: cfg.num_hashes,
            min_hits: cfg.min_hits,
        }))
    }

    #[inline]
    fn matches(&self, seq: &[u8], scratch: &mut SieveScratch) -> bool {
        self.seeder.matches(
            seq,
            self.bloom_row,
            self.n_blocks,
            self.num_hashes,
            self.min_hits,
            scratch,
        )
    }
}

/// Unified single- and multi-window SIMD FASTQ record packer (`ids`, `seqs`, `quals`, `offsets`, `lengths`).
#[derive(Default)]
struct FastqAccumulator {
    id_tape: Vec<u8>,
    id_offs: Vec<usize>,
    id_lens: Vec<u32>,
    max_id: usize,
    seqs: Vec<u8>,
    quals: Vec<u8>,
    offsets: Vec<i32>,
    lengths: Vec<i32>,
}

impl FastqAccumulator {
    fn new() -> Self {
        Self {
            max_id: 1,
            ..Self::default()
        }
    }

    fn append_spans<'a, F>(
        &mut self,
        n_out: usize,
        cfg: &BlFastqReadCfg,
        strip_slash_mate: bool,
        get_rec: F,
    ) -> u8
    where
        F: Fn(usize) -> (&'a [u8], RawRecSpan) + Sync,
    {
        if n_out == 0 {
            return FASTQ_OK;
        }
        let (truncate_id, uppercase) =
            ((cfg.flags & FQ_TRUNC_ID) != 0, (cfg.flags & FQ_UPPER) != 0);
        let base_rec = self.offsets.len();
        let base_bp = self.seqs.len();
        let mut add_bp = 0usize;
        self.offsets.reserve(n_out);
        self.lengths.reserve(n_out);
        self.id_offs.reserve(n_out);
        self.id_lens.reserve(n_out);

        for i in 0..n_out {
            let (buf, sp) = get_rec(i);
            if base_bp.saturating_add(add_bp).saturating_add(sp.seq_l) > (i32::MAX as usize) {
                return FASTQ_ERR_OVERFLOW;
            }
            let (id_s, id_l) =
                extract_display_id(buf, sp.hdr_s, sp.hdr_e, truncate_id, strip_slash_mate);
            self.max_id = self.max_id.max(id_l);
            self.id_offs.push(self.id_tape.len());
            self.id_lens.push(id_l as u32);
            if id_l > 0 {
                self.id_tape.extend_from_slice(&buf[id_s..id_s + id_l]);
            }
            self.offsets.push((base_bp + add_bp) as i32);
            self.lengths.push(sp.seq_l as i32);
            add_bp += sp.seq_l;
        }

        if add_bp > 0 {
            self.seqs.reserve(add_bp);
            self.quals.reserve(add_bp);
            let seqs_ptr = SendMutPtr(unsafe { self.seqs.as_mut_ptr().add(base_bp) });
            let quals_ptr = SendMutPtr(unsafe { self.quals.as_mut_ptr().add(base_bp) });
            let offs_slice = &self.offsets[base_rec..base_rec + n_out];
            let pack_grain = base_weighted_grain(n_out, add_bp, 65_536, 256);
            let phred_offset = cfg.phred_offset;
            parallel_for(n_out, pack_grain, |ks, ke| {
                for i in ks..ke {
                    let (buf, sp) = get_rec(i);
                    if sp.seq_l > 0 {
                        let rel_dst = (offs_slice[i] as usize) - base_bp;
                        unsafe {
                            pack_seq_qual_simd(
                                &buf[sp.seq_s..sp.seq_s + sp.seq_l],
                                &buf[sp.qual_s..sp.qual_s + sp.seq_l],
                                seqs_ptr.ptr().add(rel_dst),
                                quals_ptr.ptr().add(rel_dst),
                                uppercase,
                                phred_offset,
                            );
                        }
                    }
                }
            });
            unsafe {
                self.seqs.set_len(base_bp + add_bp);
                self.quals.set_len(base_bp + add_bp);
            }
        }
        FASTQ_OK
    }

    fn finish(self) -> BlFastqParseResult {
        let n_out = self.offsets.len();
        if n_out == 0 {
            return BlFastqParseResult::empty_ok();
        }
        let max_id = self.max_id;
        let mut ids_u8 = vec![0u8; n_out * max_id];
        let ids_ptr = SendMutPtr(ids_u8.as_mut_ptr());
        let (tape, offs, lens) = (&self.id_tape, &self.id_offs, &self.id_lens);
        parallel_for(n_out, 512, |ks, ke| {
            for i in ks..ke {
                let id_l = lens[i] as usize;
                if id_l > 0 {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            tape.as_ptr().add(offs[i]),
                            ids_ptr.ptr().add(i * max_id),
                            id_l,
                        );
                    }
                }
            }
        });
        BlFastqParseResult {
            ok: FASTQ_OK,
            n_records: n_out,
            max_id,
            ids: BlBuf::from_vec(ids_u8),
            seqs: BlBuf::from_vec(self.seqs),
            quals: BlBuf::from_vec(self.quals),
            offsets: BlBuf::from_vec(self.offsets),
            lengths: BlBuf::from_vec(self.lengths),
        }
    }
}

fn filter_and_validate_pairs<'a, F>(
    n_pairs: usize,
    tot_pair_bases: usize,
    cfg: &BlFastqReadCfg,
    bloom: Option<&BloomSpec<'_>>,
    get_pair: F,
) -> Result<Option<Vec<usize>>, ()>
where
    F: Fn(usize) -> (&'a [u8], RawRecSpan, &'a [u8], RawRecSpan) + Sync,
{
    let validate_mates = (cfg.flags & FQ_VALIDATE_MATES) != 0;
    let require_both = (cfg.flags & FQ_REQUIRE_BOTH) != 0;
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

    if let Some(bs) = bloom {
        let grain = base_weighted_grain(n_pairs, tot_pair_bases, 32_768, 256);
        parallel_for_init(
            n_pairs,
            grain,
            || bs.seeder.new_scratch(),
            |scratch, ps, pe| {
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
                    let s1 = &b1[sp1.seq_s..sp1.seq_s + sp1.seq_l];
                    let s2 = &b2[sp2.seq_s..sp2.seq_s + sp2.seq_l];
                    let hit = if require_both {
                        bs.matches(s1, scratch) && bs.matches(s2, scratch)
                    } else {
                        bs.matches(s1, scratch) || bs.matches(s2, scratch)
                    };
                    unsafe { *pf_ptr.ptr().add(p) = u8::from(hit) };
                }
            },
        );
    } else {
        parallel_for(n_pairs, 512, |ps, pe| {
            for p in ps..pe {
                if mate_err.load(Ordering::Relaxed) {
                    return;
                }
                let (b1, sp1, b2, sp2) = get_pair(p);
                if !mates_match(b1, (sp1.hdr_s, sp1.hdr_e), b2, (sp2.hdr_s, sp2.hdr_e)) {
                    mate_err.store(true, Ordering::Relaxed);
                    return;
                }
            }
        });
    }
    if mate_err.load(Ordering::Relaxed) {
        return Err(());
    }
    Ok(bloom.map(|_| compact_nonzero_flags(&pass_flags)))
}

/// Process one single-end or interleaved FASTQ buffer window into `acc`.
fn process_single_window(
    acc: &mut FastqAccumulator,
    (buf, eof): (&[u8], bool),
    cfg: &BlFastqReadCfg,
    bloom: Option<&BloomSpec<'_>>,
    (max_records, max_bases): (usize, usize),
) -> (u8, usize) {
    let interleaved = (cfg.flags & FQ_INTERLEAVED) != 0;
    let eff_max_bases = if bloom.is_some() { 0 } else { max_bases };

    let (spans, mut consumed, tot_bases, ok) =
        scan_4line_spans(buf, eof, max_records, eff_max_bases);
    if !ok {
        return (FASTQ_FALLBACK, 0);
    }
    let n_recs = spans.len();
    if n_recs == 0 {
        return (FASTQ_OK, consumed);
    }

    if !interleaved {
        let kept_opt = bloom.map(|bs| {
            let mut pass_flags = vec![0u8; n_recs];
            let pf_ptr = SendMutPtr(pass_flags.as_mut_ptr());
            let grain = base_weighted_grain(n_recs, tot_bases, 32_768, 256);
            parallel_for_init(
                n_recs,
                grain,
                || bs.seeder.new_scratch(),
                |scratch, rs, re| {
                    for r in rs..re {
                        let sp = spans[r];
                        let hit = bs.matches(&buf[sp.seq_s..sp.seq_s + sp.seq_l], scratch);
                        unsafe { *pf_ptr.ptr().add(r) = u8::from(hit) };
                    }
                },
            );
            compact_nonzero_flags(&pass_flags)
        });
        let n_out = kept_opt.as_ref().map_or(n_recs, Vec::len);
        let st = acc.append_spans(n_out, cfg, false, |i| {
            (buf, spans[kept_opt.as_ref().map_or(i, |kp| kp[i])])
        });
        return (st, consumed);
    }

    let n_pairs = n_recs / 2;
    let hit_limit = max_records > 0 && n_recs >= max_records;
    let hit_bases = eff_max_bases > 0 && tot_bases >= eff_max_bases;
    if eof && (n_recs & 1) != 0 && !hit_limit && !hit_bases {
        return (FASTQ_ERR_MATE, 0);
    }
    if n_pairs == 0 {
        return (FASTQ_OK, 0);
    }
    let use_recs = n_pairs * 2;
    let pair_bp = if use_recs < n_recs {
        consumed = spans[use_recs - 1].rec_end;
        tot_bases.saturating_sub(spans[use_recs].seq_l)
    } else {
        tot_bases
    };
    let Ok(kept_opt) = filter_and_validate_pairs(n_pairs, pair_bp, cfg, bloom, |p| {
        (buf, spans[p * 2], buf, spans[p * 2 + 1])
    }) else {
        return (FASTQ_ERR_MATE, 0);
    };
    let n_out = kept_opt.as_ref().map_or(use_recs, |kp| kp.len() * 2);
    let st = acc.append_spans(n_out, cfg, true, |i| match &kept_opt {
        Some(kp) => (buf, spans[kp[i >> 1] * 2 + (i & 1)]),
        None => (buf, spans[i]),
    });
    (st, consumed)
}

/// Process one dual-stream R1/R2 FASTQ window into `acc`; returns `(status, c1, c2, empty1, empty2)`.
fn process_paired_window(
    acc: &mut FastqAccumulator,
    (buf1, eof1): (&[u8], bool),
    (buf2, eof2): (&[u8], bool),
    cfg: &BlFastqReadCfg,
    bloom: Option<&BloomSpec<'_>>,
    (max_records, max_bases): (usize, usize),
) -> (u8, usize, usize, bool, bool) {
    let eff_max_bases = if bloom.is_some() { 0 } else { max_bases };

    let ((spans1, c1_full, tb1, ok1), (spans2, c2_full, tb2, ok2)) = parallel_join(
        || scan_4line_spans(buf1, eof1, max_records, 0),
        || scan_4line_spans(buf2, eof2, max_records, 0),
    );
    if !ok1 || !ok2 {
        return (FASTQ_FALLBACK, 0, 0, false, false);
    }

    let mut n_pairs = spans1.len().min(spans2.len());
    if max_records > 0 {
        n_pairs = n_pairs.min(max_records);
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
            return (FASTQ_ERR_MATE, 0, 0, spans1.is_empty(), spans2.is_empty());
        }
        let c1 = if spans1.is_empty() { c1_full } else { 0 };
        let c2 = if spans2.is_empty() { c2_full } else { 0 };
        return (FASTQ_OK, c1, c2, spans1.is_empty(), spans2.is_empty());
    }
    if eof1 && eof2 && max_records == 0 && eff_max_bases == 0 && spans1.len() != spans2.len() {
        return (FASTQ_ERR_MATE, 0, 0, false, false);
    }

    let tot_pair_bp = if n_pairs == spans1.len() && n_pairs == spans2.len() {
        tb1.saturating_add(tb2)
    } else {
        (0..n_pairs)
            .map(|p| spans1[p].seq_l + spans2[p].seq_l)
            .sum()
    };
    let Ok(kept_opt) = filter_and_validate_pairs(n_pairs, tot_pair_bp, cfg, bloom, |p| {
        (buf1, spans1[p], buf2, spans2[p])
    }) else {
        return (FASTQ_ERR_MATE, 0, 0, false, false);
    };

    let n_kept_pairs = kept_opt.as_ref().map_or(n_pairs, Vec::len);
    let st = acc.append_spans(n_kept_pairs * 2, cfg, true, |i| {
        let p = kept_opt.as_ref().map_or(i >> 1, |kp| kp[i >> 1]);
        if (i & 1) == 0 {
            (buf1, spans1[p])
        } else {
            (buf2, spans2[p])
        }
    });
    let c_end = |sp: &[RawRecSpan], full: usize| {
        if n_pairs == sp.len() {
            full
        } else {
            sp[n_pairs - 1].rec_end
        }
    };
    (
        st,
        c_end(&spans1, c1_full),
        c_end(&spans2, c2_full),
        false,
        false,
    )
}

#[inline]
fn open_stream(path: &[u8], window_target: usize) -> Option<FastqByteStream> {
    if window_target == WINDOW_TARGET {
        FastqByteStream::open(path)
    } else {
        FastqByteStream::open_with_window(path, window_target)
    }
}

#[inline]
unsafe fn cfg_and_bloom<'a>(
    cfg_ptr: *const BlFastqReadCfg,
) -> Option<(&'a BlFastqReadCfg, Option<BloomSpec<'a>>)> {
    let cfg = unsafe { cfg_ptr.as_ref() }?;
    let bloom = unsafe { BloomSpec::from_cfg(cfg) }.ok()?;
    Some((cfg, bloom))
}

#[inline]
fn finish_status(st: u8, acc: FastqAccumulator) -> BlFastqParseResult {
    if st == FASTQ_OK {
        acc.finish()
    } else {
        BlFastqParseResult::with_status(st)
    }
}

fn read_file_with_window(
    path: &[u8],
    cfg: &BlFastqReadCfg,
    window_target: usize,
) -> BlFastqParseResult {
    let (Ok(bloom), Some(mut stream)) = (
        unsafe { BloomSpec::from_cfg(cfg) },
        open_stream(path, window_target),
    ) else {
        return BlFastqParseResult::fail();
    };
    let mut acc = FastqAccumulator::new();
    let mut force_grow = false;
    loop {
        if stream.needs_refill(force_grow) {
            if !stream.refill(force_grow) {
                return BlFastqParseResult::fail();
            }
            force_grow = false;
        }
        let eof = stream.is_eof();
        if stream.buf().is_empty() && eof {
            break;
        }
        let (st, consumed) =
            process_single_window(&mut acc, (stream.buf(), eof), cfg, bloom.as_ref(), (0, 0));
        if st != FASTQ_OK {
            return BlFastqParseResult::with_status(st);
        }
        if consumed > 0 {
            stream.consume(consumed);
        } else if eof {
            break;
        } else {
            force_grow = true;
        }
    }
    acc.finish()
}

fn read_paired_files_with_window(
    p1: &[u8],
    p2: &[u8],
    cfg: &BlFastqReadCfg,
    window_target: usize,
) -> BlFastqParseResult {
    let Ok(bloom) = (unsafe { BloomSpec::from_cfg(cfg) }) else {
        return BlFastqParseResult::fail();
    };
    let (s1_o, s2_o) = parallel_join(
        || open_stream(p1, window_target),
        || open_stream(p2, window_target),
    );
    let (Some(mut s1), Some(mut s2)) = (s1_o, s2_o) else {
        return BlFastqParseResult::fail();
    };
    let mut acc = FastqAccumulator::new();
    let (mut grow1, mut grow2) = (false, false);
    loop {
        let (need1, need2) = (s1.needs_refill(grow1), s2.needs_refill(grow2));
        let (ok1, ok2) =
            parallel_join(|| !need1 || s1.refill(grow1), || !need2 || s2.refill(grow2));
        if !ok1 || !ok2 {
            return BlFastqParseResult::fail();
        }
        (grow1, grow2) = (false, false);
        let (eof1, eof2) = (s1.is_eof(), s2.is_eof());
        if s1.buf().is_empty() && s2.buf().is_empty() && eof1 && eof2 {
            break;
        }
        let (st, c1, c2, empty1, empty2) = process_paired_window(
            &mut acc,
            (s1.buf(), eof1),
            (s2.buf(), eof2),
            cfg,
            bloom.as_ref(),
            (0, 0),
        );
        if st != FASTQ_OK {
            return BlFastqParseResult::with_status(st);
        }
        if c1 > 0 || c2 > 0 {
            s1.consume(c1);
            s2.consume(c2);
            continue;
        }
        if eof1 && eof2 {
            break;
        }
        grow1 = empty1 && !eof1;
        grow2 = empty2 && !eof2;
        if !grow1 && !grow2 {
            return BlFastqParseResult::mate_err();
        }
    }
    acc.finish()
}

#[inline]
unsafe fn set_opt(p: *mut usize, v: usize) {
    if !p.is_null() {
        unsafe { *p = v };
    }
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
    unsafe { set_opt(out_consumed, 0) };
    if out_res.is_null() {
        return;
    }
    let Some((cfg, bloom)) = (unsafe { cfg_and_bloom(cfg_ptr) }) else {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let mut acc = FastqAccumulator::new();
    let (st, consumed) = process_single_window(
        &mut acc,
        (unsafe { slice_or_empty(buf_ptr, buf_len) }, eof != 0),
        cfg,
        bloom.as_ref(),
        (cfg.max_records, cfg.max_bases),
    );
    unsafe {
        set_opt(out_consumed, consumed);
        *out_res = finish_status(st, acc);
    }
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
    let res = match unsafe { cfg_ptr.as_ref() } {
        Some(cfg) => read_file_with_window(
            unsafe { slice_or_empty(path_ptr, path_len) },
            cfg,
            WINDOW_TARGET,
        ),
        None => BlFastqParseResult::fail(),
    };
    unsafe { *out_res = res };
}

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
    unsafe {
        set_opt(out_consumed1, 0);
        set_opt(out_consumed2, 0);
    }
    if out_res.is_null() {
        return;
    }
    let Some((cfg, bloom)) = (unsafe { cfg_and_bloom(cfg_ptr) }) else {
        unsafe { *out_res = BlFastqParseResult::fail() };
        return;
    };
    let mut acc = FastqAccumulator::new();
    let (st, c1, c2, _, _) = process_paired_window(
        &mut acc,
        (unsafe { slice_or_empty(buf1_ptr, buf1_len) }, eof1 != 0),
        (unsafe { slice_or_empty(buf2_ptr, buf2_len) }, eof2 != 0),
        cfg,
        bloom.as_ref(),
        (cfg.max_records, cfg.max_bases),
    );
    unsafe {
        set_opt(out_consumed1, c1);
        set_opt(out_consumed2, c2);
        *out_res = finish_status(st, acc);
    }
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
    let res = match unsafe { cfg_ptr.as_ref() } {
        Some(cfg) => read_paired_files_with_window(
            unsafe { slice_or_empty(path1_ptr, path1_len) },
            unsafe { slice_or_empty(path2_ptr, path2_len) },
            cfg,
            WINDOW_TARGET,
        ),
        None => BlFastqParseResult::fail(),
    };
    unsafe { *out_res = res };
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::io::fastq::gz::test_gz_member;
    use crate::io::fastq::gz::test_zstd_frames;
    use crate::soa::buf::bl_free_buf;

    fn test_cfg(flags: u8) -> BlFastqReadCfg {
        let mut c: BlFastqReadCfg = unsafe { core::mem::zeroed() };
        c.flags = flags;
        c.phred_offset = 33;
        c
    }

    fn take_and_free(mut r: BlFastqParseResult) -> (u8, usize, usize) {
        let out = (r.ok, r.n_records, r.seqs.len);
        unsafe {
            bl_free_buf(&mut r.ids);
            bl_free_buf(&mut r.seqs);
            bl_free_buf(&mut r.quals);
            bl_free_buf(&mut r.offsets);
            bl_free_buf(&mut r.lengths);
        }
        out
    }

    fn make_fq(n: usize, len: usize, suf: &str) -> Vec<u8> {
        let (seq, qual) = ("ACGT".repeat(len / 4 + 1), "I".repeat(len));
        let mut out = Vec::with_capacity(n * (len * 2 + 16));
        for i in 0..n {
            out.extend_from_slice(format!("@r{i}{suf}\n{}\n+\n{qual}\n", &seq[..len]).as_bytes());
        }
        out
    }

    fn write_tmp(tag: &str, data: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("baclib_fq_{}_{tag}", std::process::id()));
        std::fs::write(&p, data).unwrap();
        p
    }

    fn run_single(tag: &str, data: &[u8]) -> (u8, usize, usize) {
        let p = write_tmp(tag, data);
        let out = take_and_free(read_file_with_window(
            p.to_str().unwrap().as_bytes(),
            &test_cfg(FQ_TRUNC_ID),
            4096,
        ));
        let _ = std::fs::remove_file(&p);
        out
    }

    #[test]
    fn base_weighted_grain_scales_with_read_length() {
        assert_eq!(base_weighted_grain(10_000, 1_500_000, 32_768, 256), 218);
        assert_eq!(base_weighted_grain(170, 2_040_000, 32_768, 256), 2);
        assert_eq!(base_weighted_grain(40, 2_400_000, 32_768, 256), 1);
        assert_eq!(base_weighted_grain(50_000, 1_000_000, 32_768, 256), 256);
    }

    #[test]
    fn overflow_status_reported_when_kept_bases_exceed_i32_max() {
        let giant = RawRecSpan {
            hdr_s: 0,
            hdr_e: 2,
            seq_s: 0,
            seq_l: 1_500_000_000,
            qual_s: 0,
            rec_end: 2,
        };
        let mut acc = FastqAccumulator::new();
        assert_eq!(
            acc.append_spans(2, &test_cfg(FQ_TRUNC_ID | FQ_UPPER), false, |_| (
                b"r0".as_slice(),
                giant
            )),
            FASTQ_ERR_OVERFLOW
        );
    }

    #[test]
    fn streaming_single_formats_and_force_grow() {
        let raw = make_fq(120, 80, "");
        assert_eq!(run_single("raw.fq", &raw), (FASTQ_OK, 120, 9600));
        #[cfg(unix)]
        {
            let gz: Vec<u8> = raw
                .chunks(raw.len() / 3 + 1)
                .flat_map(|c| test_gz_member(c, false))
                .collect();
            assert_eq!(run_single("multi.fq.gz", &gz), (FASTQ_OK, 120, 9600));
            let mut bgzf: Vec<u8> = raw
                .chunks(600)
                .flat_map(|c| test_gz_member(c, true))
                .collect();
            bgzf.extend_from_slice(&test_gz_member(b"", true));
            assert_eq!(run_single("rayon.bgzf.gz", &bgzf), (FASTQ_OK, 120, 9600));
        }
        let seek = crate::io::zstd::compress_seekable_bytes(&raw, 1, 1024).unwrap();
        assert_eq!(run_single("seek.fq.zst", &seek), (FASTQ_OK, 120, 9600));
        let zstream = test_zstd_frames(&raw, raw.len() / 3 + 1);
        assert_eq!(run_single("stream.fq.zst", &zstream), (FASTQ_OK, 120, 9600));
        assert_eq!(
            run_single("grow.fq", &make_fq(3, 5000, "")),
            (FASTQ_OK, 3, 15_000)
        );
    }

    #[test]
    fn streaming_paired_asymmetric_and_unequal() {
        let run_pair = |tag: &str, b1: &[u8], b2: &[u8]| {
            let (p1, p2) = (
                write_tmp(&format!("{tag}_1.fq"), b1),
                write_tmp(&format!("{tag}_2.fq"), b2),
            );
            let cfg = test_cfg(FQ_TRUNC_ID | FQ_VALIDATE_MATES);
            let out = take_and_free(read_paired_files_with_window(
                p1.to_str().unwrap().as_bytes(),
                p2.to_str().unwrap().as_bytes(),
                &cfg,
                4096,
            ));
            let _ = (std::fs::remove_file(&p1), std::fs::remove_file(&p2));
            out
        };
        assert_eq!(
            run_pair("grow1", &make_fq(4, 5000, "/1"), &make_fq(4, 50, "/2")),
            (FASTQ_OK, 8, 20_200)
        );
        assert_eq!(
            run_pair("grow2", &make_fq(4, 50, "/1"), &make_fq(4, 5000, "/2")),
            (FASTQ_OK, 8, 20_200)
        );
        assert_eq!(
            run_pair("uneq", &make_fq(60, 80, "/1"), &make_fq(58, 80, "/2")).0,
            FASTQ_ERR_MATE
        );
    }
}
