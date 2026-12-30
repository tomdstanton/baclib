//! Parallel 256-way hash-sharded solid k-mer counting with an optional lock-free
//! single-word 2-bit atomic Bloom pre-filter (`seen1`/`seen2`) for `min_count >= 2`.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::hash::colors::ColorSetInterner;
use crate::seq::assembly::BlAssembleCfg;
use crate::seq::assembly::kmer::{DNA_2BIT, KmerWord};
use crate::soa::buf::BlSeqsView;
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map};
use crate::soa::sort::radix_sort_u64_keys;

const N_SHARDS: usize = 256;
const SHARD_MASK: usize = N_SHARDS - 1;
const SHARD_THRESHOLD_BP: usize = 65_536;
const BLOOM_THRESHOLD_BP: usize = 1_048_576;

pub(super) struct SolidKmers<K: KmerWord> {
    pub(super) kmers: Vec<K>,
    pub(super) counts: Vec<u32>,
    pub(super) color_ids: Vec<u32>,
    pub(super) cs_colors: Vec<i32>,
    pub(super) cs_offsets: Vec<i32>,
    pub(super) cs_lengths: Vec<i32>,
}

impl<K: KmerWord> SolidKmers<K> {
    pub(super) fn empty() -> Self {
        Self {
            kmers: Vec::new(),
            counts: Vec::new(),
            color_ids: Vec::new(),
            cs_colors: Vec::new(),
            cs_offsets: Vec::new(),
            cs_lengths: Vec::new(),
        }
    }
}

struct ShardCounter<K: KmerWord> {
    keys: Vec<K>,
    counts: Vec<u32>,
    slots: Vec<u32>,
    mask: usize,
}

impl<K: KmerWord> ShardCounter<K> {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            counts: Vec::new(),
            slots: Vec::new(),
            mask: 0,
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(256);
        let new_mask = new_cap - 1;
        let mut new_slots = vec![u32::MAX; new_cap];
        for (i, &k) in self.keys.iter().enumerate() {
            let mut s = ((k.hash64() >> 8) as usize) & new_mask;
            while new_slots[s] != u32::MAX {
                s = (s + 1) & new_mask;
            }
            new_slots[s] = i as u32;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn increment(&mut self, key: K) {
        if self.keys.len() * 2 >= self.slots.len() {
            self.grow();
        }
        let mut s = ((key.hash64() >> 8) as usize) & self.mask;
        loop {
            let v = self.slots[s];
            if v == u32::MAX {
                let idx = self.keys.len() as u32;
                self.slots[s] = idx;
                self.keys.push(key);
                self.counts.push(1);
                return;
            }
            let vi = v as usize;
            if self.keys[vi] == key {
                self.counts[vi] = self.counts[vi].saturating_add(1);
                return;
            }
            s = (s + 1) & self.mask;
        }
    }
}

#[inline(always)]
fn bloom_word_and_mask(h: u64, word_mask: usize) -> (usize, u64) {
    let w = ((h >> 8) as usize) & word_mask;
    let b1 = (h >> 52) & 63;
    let b2 = (h >> 58) & 63;
    (w, (1u64 << b1) | (1u64 << b2))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn extract_tile_kmers<K: KmerWord, const COLORED: bool>(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    start: usize,
    end: usize,
    k: usize,
    min_qual: u8,
    canonical: bool,
    mut emit: impl FnMut(K, i32),
) {
    let check_q = min_qual > 0 && !quals.is_empty();
    for si in start..end {
        let sl = unsafe { seqs.seq_slice(si) };
        if sl.len() < k {
            continue;
        }
        let seq_off = unsafe { *seqs.offsets.add(si) }.max(0) as usize;
        let col = if COLORED && si < seq_colors.len() {
            seq_colors[si]
        } else {
            0
        };
        let mut fwd = K::ZERO;
        let mut rev = K::ZERO;
        let mut valid = 0usize;
        for (j, &ch) in sl.iter().enumerate() {
            let b = DNA_2BIT[ch as usize];
            let q_ok = !check_q || quals[seq_off + j] >= min_qual;
            if b > 3 || !q_ok {
                fwd = K::ZERO;
                rev = K::ZERO;
                valid = 0;
                continue;
            }
            fwd = fwd.push_right(b, k);
            if canonical {
                let cb = b ^ 3;
                if valid < k {
                    rev = rev.push_rev_init(cb, valid);
                } else {
                    rev = rev.shift_rev(cb, k);
                }
            }
            if valid < k {
                valid += 1;
            }
            if valid == k {
                let key = if canonical { fwd.min(rev) } else { fwd };
                emit(key, col);
            }
        }
    }
}

fn build_bloom_sieve<K: KmerWord>(
    seqs: BlSeqsView,
    quals: &[u8],
    tiles: &[(usize, usize)],
    k: usize,
    min_qual: u8,
    canonical: bool,
) -> (Vec<AtomicU64>, usize) {
    let target_bits = seqs.seqs_len.saturating_mul(2).clamp(1 << 22, 1 << 30);
    let n_words = (target_bits / 64).next_power_of_two();
    let word_mask = n_words - 1;
    let seen1: Vec<AtomicU64> = (0..n_words).map(|_| AtomicU64::new(0)).collect();
    let seen2: Vec<AtomicU64> = (0..n_words).map(|_| AtomicU64::new(0)).collect();
    parallel_for(tiles.len(), 1, |ts, te| {
        for &(s0, s1) in &tiles[ts..te] {
            extract_tile_kmers::<K, false>(
                seqs,
                quals,
                &[],
                s0,
                s1,
                k,
                min_qual,
                canonical,
                |key, _| {
                    let (w, mask) = bloom_word_and_mask(key.hash64(), word_mask);
                    if (seen2[w].load(Ordering::Relaxed) & mask) != mask {
                        let prev1 = seen1[w].fetch_or(mask, Ordering::Relaxed);
                        if (prev1 & mask) == mask {
                            seen2[w].fetch_or(mask, Ordering::Relaxed);
                        }
                    }
                },
            );
        }
    });
    drop(seen1);
    (seen2, word_mask)
}

fn compact_color_shard<K: KmerWord>(shard: &mut Vec<(K, i32, u32)>) {
    if shard.len() <= 1 {
        return;
    }
    shard.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut write = 0usize;
    for read in 1..shard.len() {
        if shard[read].0 == shard[write].0 && shard[read].1 == shard[write].1 {
            shard[write].2 = shard[write].2.saturating_add(shard[read].2);
        } else {
            write += 1;
            shard[write] = shard[read];
        }
    }
    shard.truncate(write + 1);
}

fn collect_small_solid_kmers<K: KmerWord>(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    cfg: &BlAssembleCfg,
    use_u64_radix: bool,
) -> SolidKmers<K> {
    let k = cfg.k;
    let min_count = cfg.min_count.max(1);
    let min_qual = cfg.min_base_qual;
    let canonical = cfg.canonical != 0;

    if cfg.has_colors == 0 {
        let mut all_kmers = Vec::with_capacity(seqs.seqs_len.saturating_sub(k));
        extract_tile_kmers::<K, false>(
            seqs,
            quals,
            seq_colors,
            0,
            seqs.n_seqs,
            k,
            min_qual,
            canonical,
            |key, _| all_kmers.push(key),
        );
        if all_kmers.is_empty() {
            return SolidKmers::empty();
        }
        if use_u64_radix && std::mem::size_of::<K>() == std::mem::size_of::<u64>() {
            let n = all_kmers.len();
            let slice_u64 =
                unsafe { std::slice::from_raw_parts_mut(all_kmers.as_mut_ptr() as *mut u64, n) };
            radix_sort_u64_keys(slice_u64);
        } else {
            all_kmers.sort_unstable();
        }
        let mut kmers = Vec::new();
        let mut counts = Vec::new();
        let mut i = 0usize;
        while i < all_kmers.len() {
            let cur = all_kmers[i];
            let mut j = i + 1;
            while j < all_kmers.len() && all_kmers[j] == cur {
                j += 1;
            }
            let cnt = (j - i).min(u32::MAX as usize) as u32;
            if cnt >= min_count {
                kmers.push(cur);
                counts.push(cnt);
            }
            i = j;
        }
        let color_ids = vec![0u32; kmers.len()];
        return SolidKmers {
            kmers,
            counts,
            color_ids,
            cs_colors: Vec::new(),
            cs_offsets: Vec::new(),
            cs_lengths: Vec::new(),
        };
    }

    let mut all_pairs = Vec::with_capacity(seqs.seqs_len.saturating_sub(k));
    extract_tile_kmers::<K, true>(
        seqs,
        quals,
        seq_colors,
        0,
        seqs.n_seqs,
        k,
        min_qual,
        canonical,
        |key, col| all_pairs.push((key, col)),
    );
    if all_pairs.is_empty() {
        return SolidKmers::empty();
    }
    all_pairs.sort_unstable();
    let mut interner = ColorSetInterner::with_capacity(64);
    let mut kmers = Vec::new();
    let mut counts = Vec::new();
    let mut color_ids = Vec::new();
    let mut row_cols = Vec::<i32>::new();
    let mut i = 0usize;
    while i < all_pairs.len() {
        let cur = all_pairs[i].0;
        let mut j = i + 1;
        while j < all_pairs.len() && all_pairs[j].0 == cur {
            j += 1;
        }
        let cnt = (j - i).min(u32::MAX as usize) as u32;
        if cnt >= min_count {
            row_cols.clear();
            let mut prev = -1i32;
            for &(_, c) in &all_pairs[i..j] {
                if c >= 0 && c != prev {
                    row_cols.push(c);
                    prev = c;
                }
            }
            let cid = interner.intern_sorted(&row_cols);
            kmers.push(cur);
            counts.push(cnt);
            color_ids.push(cid);
        }
        i = j;
    }
    let (cs_colors, cs_offsets, cs_lengths) = interner.into_parts();
    SolidKmers {
        kmers,
        counts,
        color_ids,
        cs_colors,
        cs_offsets,
        cs_lengths,
    }
}

fn collect_sharded_uncolored<K: KmerWord>(
    seqs: BlSeqsView,
    quals: &[u8],
    tiles: &[(usize, usize)],
    bloom: Option<&(Vec<AtomicU64>, usize)>,
    cfg: &BlAssembleCfg,
) -> SolidKmers<K> {
    let k = cfg.k;
    let min_count = cfg.min_count.max(1);
    let min_qual = cfg.min_base_qual;
    let canonical = cfg.canonical != 0;
    let wave_tiles =
        (128 * 1024 * 1024 / (32_768 * std::mem::size_of::<K>().max(8))).clamp(16, 256);

    let mut shards: Vec<ShardCounter<K>> = (0..N_SHARDS).map(|_| ShardCounter::new()).collect();
    let shards_ptr = SendMutPtr(shards.as_mut_ptr());

    let mut w0 = 0usize;
    while w0 < tiles.len() {
        let w1 = (w0 + wave_tiles).min(tiles.len());
        let wave_slice = &tiles[w0..w1];
        let wave_buckets: Vec<Vec<Vec<K>>> = parallel_map(wave_slice.len(), |ti| {
            let (s0, s1) = wave_slice[ti];
            let mut local: Vec<Vec<K>> = (0..N_SHARDS).map(|_| Vec::new()).collect();
            extract_tile_kmers::<K, false>(
                seqs,
                quals,
                &[],
                s0,
                s1,
                k,
                min_qual,
                canonical,
                |key, _| {
                    let h = key.hash64();
                    if let Some((seen2, wmask)) = bloom {
                        let (w, mask) = bloom_word_and_mask(h, *wmask);
                        if (seen2[w].load(Ordering::Relaxed) & mask) != mask {
                            return;
                        }
                    }
                    local[(h as usize) & SHARD_MASK].push(key);
                },
            );
            local
        });
        let wb_ref = &wave_buckets;
        parallel_for(N_SHARDS, 1, |ss, se| {
            for s in ss..se {
                let sh = unsafe { &mut *shards_ptr.ptr().add(s) };
                for tb in wb_ref {
                    for &key in &tb[s] {
                        sh.increment(key);
                    }
                }
            }
        });
        w0 = w1;
    }

    let shard_results: Vec<Vec<(K, u32)>> = parallel_map(N_SHARDS, |s| {
        let sh = &shards[s];
        let mut kept = Vec::<(K, u32)>::new();
        for (i, &cnt) in sh.counts.iter().enumerate() {
            if cnt >= min_count {
                kept.push((sh.keys[i], cnt));
            }
        }
        kept.sort_unstable_by_key(|x| x.0);
        kept
    });

    let total: usize = shard_results.iter().map(Vec::len).sum();
    if total == 0 {
        return SolidKmers::empty();
    }
    let mut kmers = Vec::with_capacity(total);
    let mut counts = Vec::with_capacity(total);
    for sr in shard_results {
        for (km, cnt) in sr {
            kmers.push(km);
            counts.push(cnt);
        }
    }
    let color_ids = vec![0u32; total];
    SolidKmers {
        kmers,
        counts,
        color_ids,
        cs_colors: Vec::new(),
        cs_offsets: Vec::new(),
        cs_lengths: Vec::new(),
    }
}

struct ColoredShardOut<K: KmerWord> {
    kmers: Vec<K>,
    counts: Vec<u32>,
    cols_flat: Vec<i32>,
    col_lens: Vec<u32>,
}

fn collect_sharded_colored<K: KmerWord>(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    tiles: &[(usize, usize)],
    bloom: Option<&(Vec<AtomicU64>, usize)>,
    cfg: &BlAssembleCfg,
) -> SolidKmers<K> {
    let k = cfg.k;
    let min_count = cfg.min_count.max(1);
    let min_qual = cfg.min_base_qual;
    let canonical = cfg.canonical != 0;
    let wave_tiles = (128 * 1024 * 1024 / (32_768 * (std::mem::size_of::<K>() + 8))).clamp(16, 256);

    let mut shards: Vec<Vec<(K, i32, u32)>> = (0..N_SHARDS).map(|_| Vec::new()).collect();
    let shards_ptr = SendMutPtr(shards.as_mut_ptr());

    let mut w0 = 0usize;
    while w0 < tiles.len() {
        let w1 = (w0 + wave_tiles).min(tiles.len());
        let wave_slice = &tiles[w0..w1];
        let wave_buckets: Vec<Vec<Vec<(K, i32)>>> = parallel_map(wave_slice.len(), |ti| {
            let (s0, s1) = wave_slice[ti];
            let mut local: Vec<Vec<(K, i32)>> = (0..N_SHARDS).map(|_| Vec::new()).collect();
            extract_tile_kmers::<K, true>(
                seqs,
                quals,
                seq_colors,
                s0,
                s1,
                k,
                min_qual,
                canonical,
                |key, col| {
                    let h = key.hash64();
                    if let Some((seen2, wmask)) = bloom {
                        let (w, mask) = bloom_word_and_mask(h, *wmask);
                        if (seen2[w].load(Ordering::Relaxed) & mask) != mask {
                            return;
                        }
                    }
                    local[(h as usize) & SHARD_MASK].push((key, col));
                },
            );
            local
        });
        let wb_ref = &wave_buckets;
        parallel_for(N_SHARDS, 1, |ss, se| {
            for s in ss..se {
                let sh = unsafe { &mut *shards_ptr.ptr().add(s) };
                for tb in wb_ref {
                    for &(key, col) in &tb[s] {
                        sh.push((key, col, 1));
                    }
                }
                if sh.len() >= 16_384 {
                    compact_color_shard(sh);
                }
            }
        });
        w0 = w1;
    }

    let shard_outs: Vec<ColoredShardOut<K>> = parallel_map(N_SHARDS, |s| {
        let sh = unsafe { &mut *shards_ptr.ptr().add(s) };
        compact_color_shard(sh);
        let mut out = ColoredShardOut {
            kmers: Vec::new(),
            counts: Vec::new(),
            cols_flat: Vec::new(),
            col_lens: Vec::new(),
        };
        let mut i = 0usize;
        while i < sh.len() {
            let cur = sh[i].0;
            let mut j = i;
            let mut total_cnt = 0u32;
            while j < sh.len() && sh[j].0 == cur {
                total_cnt = total_cnt.saturating_add(sh[j].2);
                j += 1;
            }
            if total_cnt >= min_count {
                let c_start = out.cols_flat.len();
                for &(_, c, _) in &sh[i..j] {
                    if c >= 0 {
                        out.cols_flat.push(c);
                    }
                }
                out.kmers.push(cur);
                out.counts.push(total_cnt);
                out.col_lens.push((out.cols_flat.len() - c_start) as u32);
            }
            i = j;
        }
        out
    });

    let total: usize = shard_outs.iter().map(|o| o.kmers.len()).sum();
    if total == 0 {
        return SolidKmers::empty();
    }
    let mut interner = ColorSetInterner::with_capacity(64);
    let mut kmers = Vec::with_capacity(total);
    let mut counts = Vec::with_capacity(total);
    let mut color_ids = Vec::with_capacity(total);
    for out in shard_outs {
        let mut c_off = 0usize;
        for idx in 0..out.kmers.len() {
            let clen = out.col_lens[idx] as usize;
            let cid = interner.intern_sorted(&out.cols_flat[c_off..c_off + clen]);
            c_off += clen;
            kmers.push(out.kmers[idx]);
            counts.push(out.counts[idx]);
            color_ids.push(cid);
        }
    }
    let (cs_colors, cs_offsets, cs_lengths) = interner.into_parts();
    SolidKmers {
        kmers,
        counts,
        color_ids,
        cs_colors,
        cs_offsets,
        cs_lengths,
    }
}

pub(super) fn collect_solid_kmers_with_thresholds<K: KmerWord>(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    cfg: &BlAssembleCfg,
    use_u64_radix: bool,
    shard_min_bp: usize,
    bloom_min_bp: usize,
) -> SolidKmers<K> {
    if seqs.seqs_len < shard_min_bp || seqs.n_seqs == 0 {
        return collect_small_solid_kmers::<K>(seqs, quals, seq_colors, cfg, use_u64_radix);
    }
    let tiles = if seqs.n_seqs > 1 {
        unsafe { seqs.base_tiles(32_768) }
    } else {
        vec![(0, seqs.n_seqs)]
    };
    let min_count = cfg.min_count.max(1);
    let bloom = if min_count >= 2 && seqs.seqs_len >= bloom_min_bp {
        Some(build_bloom_sieve::<K>(
            seqs,
            quals,
            &tiles,
            cfg.k,
            cfg.min_base_qual,
            cfg.canonical != 0,
        ))
    } else {
        None
    };
    if cfg.has_colors == 0 {
        collect_sharded_uncolored::<K>(seqs, quals, &tiles, bloom.as_ref(), cfg)
    } else {
        collect_sharded_colored::<K>(seqs, quals, seq_colors, &tiles, bloom.as_ref(), cfg)
    }
}

pub(super) fn collect_solid_kmers<K: KmerWord>(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    cfg: &BlAssembleCfg,
    use_u64_radix: bool,
) -> SolidKmers<K> {
    collect_solid_kmers_with_thresholds::<K>(
        seqs,
        quals,
        seq_colors,
        cfg,
        use_u64_radix,
        SHARD_THRESHOLD_BP,
        BLOOM_THRESHOLD_BP,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::prng::splitmix64;
    use crate::seq::assembly::kmer::{BASE_ASCII, U256};

    fn make_synthetic_reads() -> (Vec<u8>, Vec<i32>, Vec<i32>, Vec<i32>) {
        let mut genome = Vec::with_capacity(6000);
        for i in 0..6000u64 {
            genome.push(BASE_ASCII[(splitmix64(i.wrapping_add(17)) & 3) as usize]);
        }
        let mut seqs = Vec::new();
        let mut offs = Vec::new();
        let mut lens = Vec::new();
        let mut cols = Vec::new();
        // ~120 kbp of 200-bp reads (~20x coverage) plus singleton mutated reads
        for r in 0..600usize {
            let pos = (r * 9) % (genome.len() - 200);
            let mut frag = genome[pos..pos + 200].to_vec();
            if r % 5 == 0 {
                let mpos = (r * 37) % 180 + 10;
                frag[mpos] = BASE_ASCII[((DNA_2BIT[frag[mpos] as usize] + 1) & 3) as usize];
            }
            offs.push(seqs.len() as i32);
            lens.push(frag.len() as i32);
            seqs.extend_from_slice(&frag);
            cols.push((r % 3) as i32);
        }
        (seqs, offs, lens, cols)
    }

    fn canonicalize<K: KmerWord>(sk: SolidKmers<K>, colored: bool) -> Vec<(K, u32, Vec<i32>)> {
        let mut out = Vec::with_capacity(sk.kmers.len());
        for i in 0..sk.kmers.len() {
            let cs = if colored {
                let cid = sk.color_ids[i] as usize;
                let off = sk.cs_offsets[cid] as usize;
                let len = sk.cs_lengths[cid] as usize;
                sk.cs_colors[off..off + len].to_vec()
            } else {
                Vec::new()
            };
            out.push((sk.kmers[i], sk.counts[i], cs));
        }
        out.sort_unstable_by_key(|x| x.0);
        out
    }

    fn check_exact_parity<K: KmerWord>(k: usize, has_colors: bool) {
        let (seqs, offs, lens, cols) = make_synthetic_reads();
        let view = BlSeqsView {
            seqs: seqs.as_ptr(),
            seqs_len: seqs.len(),
            offsets: offs.as_ptr(),
            lengths: lens.as_ptr(),
            n_seqs: lens.len(),
        };
        let cfg = BlAssembleCfg {
            k,
            min_count: 2,
            min_base_qual: 0,
            canonical: 1,
            has_colors: u8::from(has_colors),
            num_colors: if has_colors { 3 } else { 0 },
            max_tip_len: 0,
            max_bubble_len: 0,
            max_bubble_depth_ratio: 0.5,
            min_depth: 0.0,
        };
        let ref_res = canonicalize(
            collect_solid_kmers_with_thresholds::<K>(
                view,
                &[],
                &cols,
                &cfg,
                k <= 32,
                usize::MAX,
                usize::MAX,
            ),
            has_colors,
        );
        let sharded = canonicalize(
            collect_solid_kmers_with_thresholds::<K>(
                view,
                &[],
                &cols,
                &cfg,
                k <= 32,
                0,
                usize::MAX,
            ),
            has_colors,
        );
        let bloom_sharded = canonicalize(
            collect_solid_kmers_with_thresholds::<K>(view, &[], &cols, &cfg, k <= 32, 0, 0),
            has_colors,
        );
        assert!(!ref_res.is_empty());
        assert_eq!(sharded, ref_res);
        assert_eq!(bloom_sharded, ref_res);
    }

    #[test]
    fn sharded_and_atomic_bloom_exact_parity_all_widths() {
        for has_colors in [false, true] {
            check_exact_parity::<u64>(21, has_colors);
            check_exact_parity::<u128>(55, has_colors);
            check_exact_parity::<U256>(75, has_colors);
        }
    }
}
