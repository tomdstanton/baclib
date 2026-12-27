//! Parallel coordinate-free k-mer sketchers (`FracMinHashSketcher`, `MinHashSketcher`) with quality, abundance, and grouping support.

use crate::seq::kmers::seeds::{KmerTables, kmer_base_tiles, stitch_slices_parallel};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map;
use crate::soa::sort::radix_sort_u64_keys;

#[repr(C)]
pub struct BlSketchesResult {
    pub n_sketches: usize,
    pub total_hashes: usize,
    pub hashes: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlSketchesResult {
    #[inline]
    pub fn empty(n_sketches: usize) -> Self {
        Self {
            n_sketches,
            total_hashes: 0,
            hashes: BlBuf::empty::<u64>(),
            offsets: BlBuf::from_vec(vec![0i32; n_sketches]),
            lengths: BlBuf::from_vec(vec![0i32; n_sketches]),
        }
    }

    #[inline]
    fn from_single(hashes: Vec<u64>) -> Self {
        let tot = hashes.len();
        Self {
            n_sketches: 1,
            total_hashes: tot,
            hashes: BlBuf::from_vec(hashes),
            offsets: BlBuf::from_vec(vec![0i32]),
            lengths: BlBuf::from_vec(vec![tot as i32]),
        }
    }

    fn from_group_vecs(groups: Vec<Vec<u64>>) -> Self {
        let n_sk = groups.len();
        if n_sk == 0 {
            return Self::empty(0);
        }
        let mut offsets = Vec::with_capacity(n_sk);
        let mut lengths = Vec::with_capacity(n_sk);
        let mut acc = 0usize;
        for g in &groups {
            offsets.push(acc as i32);
            lengths.push(g.len() as i32);
            acc += g.len();
        }
        if acc == 0 {
            return Self {
                n_sketches: n_sk,
                total_hashes: 0,
                hashes: BlBuf::empty::<u64>(),
                offsets: BlBuf::from_vec(offsets),
                lengths: BlBuf::from_vec(lengths),
            };
        }
        if n_sk == 1 {
            return Self::from_single(groups.into_iter().next().unwrap());
        }
        let mut all_h = Vec::with_capacity(acc);
        for g in groups {
            all_h.extend_from_slice(&g);
        }
        Self {
            n_sketches: n_sk,
            total_hashes: acc,
            hashes: BlBuf::from_vec(all_h),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        }
    }
}

fn assemble_sketches_tiles(tiles: Vec<(Vec<u64>, Vec<i32>)>, n_sk: usize) -> BlSketchesResult {
    if n_sk == 0 {
        return BlSketchesResult::empty(0);
    }
    let mut blocks = Vec::with_capacity(tiles.len());
    let mut lengths = Vec::with_capacity(n_sk);
    let mut offsets = Vec::with_capacity(n_sk);
    let mut block_offs = Vec::with_capacity(tiles.len());
    let mut acc = 0usize;

    for (blk, tile_lens) in tiles {
        block_offs.push(acc);
        for ln in tile_lens {
            offsets.push(acc as i32);
            acc += ln.max(0) as usize;
            lengths.push(ln);
        }
        blocks.push(blk);
    }

    if acc == 0 {
        return BlSketchesResult {
            n_sketches: n_sk,
            total_hashes: 0,
            hashes: BlBuf::empty::<u64>(),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }
    if blocks.len() == 1 {
        let b0 = blocks.into_iter().next().unwrap();
        return BlSketchesResult {
            n_sketches: n_sk,
            total_hashes: acc,
            hashes: BlBuf::from_vec(b0),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }

    let all_h = stitch_slices_parallel(&blocks, &block_offs, acc, |b| b.as_slice());
    BlSketchesResult {
        n_sketches: n_sk,
        total_hashes: acc,
        hashes: BlBuf::from_vec(all_h),
        offsets: BlBuf::from_vec(offsets),
        lengths: BlBuf::from_vec(lengths),
    }
}

#[inline(always)]
unsafe fn qual_slice_for<'a>(seqs: &BlSeqsView, quals: &'a [u8], i: usize) -> Option<&'a [u8]> {
    if quals.is_empty() {
        return None;
    }
    let off = unsafe { *seqs.offsets.add(i) }.max(0) as usize;
    let len = unsafe { *seqs.lengths.add(i) }.max(0) as usize;
    if off + len <= quals.len() {
        Some(&quals[off..off + len])
    } else {
        None
    }
}

/// Detect the first abundance valley separating singleton sequencing errors from the genomic coverage mode,
/// returning `(effective_min_count, solid_distinct)`.
///
/// Falls back to `effective_min_count = 1` when fewer than 32 distinct hashes exist, when no singleton error
/// spike is present, or when no secondary mode carries at least 25% of weighted k-mer occurrences (protecting
/// 1x assemblies).
fn detect_abundance_valley(counts: &[u32]) -> (u32, usize) {
    const MAX_C: usize = 256;
    let m = counts.len();
    if m < 32 {
        return (1, 0);
    }
    let mut hist = [0usize; MAX_C + 1];
    let mut total_occ = 0u64;
    for &c in counts {
        hist[(c as usize).min(MAX_C)] += 1;
        total_occ += u64::from(c);
    }
    if hist[1] <= hist[2] || total_occ == 0 {
        return (1, m);
    }
    let mut smooth = [0usize; MAX_C];
    smooth[1] = hist[1].saturating_mul(2).saturating_add(hist[2]);
    for c in 2..(MAX_C - 1) {
        smooth[c] = hist[c - 1] + hist[c] + hist[c + 1];
    }
    let mut v0 = 2usize;
    while v0 < 128 && smooth[v0 + 1] <= smooth[v0] {
        v0 += 1;
    }
    let mut peak_c = 0usize;
    let mut peak_sm = 0usize;
    for (c, &sm) in smooth.iter().enumerate().take(MAX_C - 1).skip(v0 + 1) {
        if sm > peak_sm {
            peak_sm = sm;
            peak_c = c;
        }
    }
    if peak_c <= 2 || peak_sm == 0 {
        return (1, hist[2..].iter().sum());
    }
    let mut valley_c = 2usize;
    let mut valley_sm = smooth[2];
    for (c, &sm) in smooth.iter().enumerate().take(peak_c).skip(2) {
        if sm < valley_sm {
            valley_sm = sm;
            valley_c = c;
        }
    }
    let solid_distinct: usize = hist[valley_c..].iter().sum();
    let solid_occ: u64 = counts
        .iter()
        .filter(|&&c| c >= valley_c as u32)
        .map(|&c| u64::from(c))
        .sum();
    if peak_c > valley_c
        && peak_sm >= valley_sm.saturating_mul(2).max(6)
        && solid_distinct >= 16
        && solid_occ.saturating_mul(4) >= total_occ
    {
        (valley_c as u32, solid_distinct)
    } else {
        (1, solid_distinct)
    }
}

fn rle_hashes(hashes: &mut [u64]) -> Vec<(u64, u32)> {
    if hashes.is_empty() {
        return Vec::new();
    }
    radix_sort_u64_keys(hashes);
    let mut out: Vec<(u64, u32)> = Vec::new();
    let mut cur = hashes[0];
    let mut cnt = 1u32;
    for &h in &hashes[1..] {
        if h == cur {
            cnt = cnt.saturating_add(1);
        } else {
            out.push((cur, cnt));
            cur = h;
            cnt = 1;
        }
    }
    out.push((cur, cnt));
    out
}

fn merge_rle_parts(parts: Vec<Vec<(u64, u32)>>) -> (Vec<u64>, Vec<u32>) {
    let total: usize = parts.iter().map(Vec::len).sum();
    if total == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut flat = Vec::with_capacity(total);
    for p in parts {
        flat.extend_from_slice(&p);
    }
    flat.sort_unstable_by_key(|&(h, _)| h);
    let mut out_h = Vec::with_capacity(flat.len());
    let mut out_c = Vec::with_capacity(flat.len());
    let mut cur_h = flat[0].0;
    let mut cur_c = flat[0].1;
    for &(h, c) in &flat[1..] {
        if h == cur_h {
            cur_c = cur_c.saturating_add(c);
        } else {
            out_h.push(cur_h);
            out_c.push(cur_c);
            cur_h = h;
            cur_c = c;
        }
    }
    out_h.push(cur_h);
    out_c.push(cur_c);
    (out_h, out_c)
}

fn filter_counted(hashes: Vec<u64>, counts: Vec<u32>, min_count: u32) -> (Vec<u64>, usize) {
    if hashes.is_empty() {
        return (hashes, 0);
    }
    let (eff_min, solid_distinct) = if min_count == 0 {
        detect_abundance_valley(&counts)
    } else {
        (min_count, usize::MAX)
    };
    if eff_min <= 1 {
        let sd = if min_count == 0 {
            solid_distinct
        } else {
            hashes.len()
        };
        return (hashes, sd);
    }
    let kept: Vec<u64> = hashes
        .into_iter()
        .zip(counts)
        .filter_map(|(h, c)| (c >= eff_min).then_some(h))
        .collect();
    let sd = if min_count == 0 {
        solid_distinct
    } else {
        kept.len()
    };
    (kept, sd)
}

fn filter_rle_single(rle: Vec<(u64, u32)>, min_count: u32) -> (Vec<u64>, usize) {
    if rle.is_empty() {
        return (Vec::new(), 0);
    }
    let (eff_min, solid_distinct) = if min_count == 0 {
        let counts: Vec<u32> = rle.iter().map(|&(_, c)| c).collect();
        detect_abundance_valley(&counts)
    } else {
        (min_count, usize::MAX)
    };
    if eff_min <= 1 {
        let kept: Vec<u64> = rle.into_iter().map(|(h, _)| h).collect();
        let sd = if min_count == 0 {
            solid_distinct
        } else {
            kept.len()
        };
        return (kept, sd);
    }
    let kept: Vec<u64> = rle
        .into_iter()
        .filter_map(|(h, c)| (c >= eff_min).then_some(h))
        .collect();
    let sd = if min_count == 0 {
        solid_distinct
    } else {
        kept.len()
    };
    (kept, sd)
}

#[inline]
fn initial_minhash_bound(total_kmers: usize, s_max: usize) -> u64 {
    let target = s_max.saturating_mul(4).max(2048);
    let cap = target.saturating_mul(256);
    if total_kmers <= cap {
        u64::MAX
    } else {
        (((u64::MAX as u128) * (cap as u128)) / (total_kmers as u128)) as u64
    }
}

#[inline]
fn widen_bound(bound: u64) -> u64 {
    if bound >= u64::MAX / 16 {
        u64::MAX
    } else {
        bound.saturating_mul(16).max(u64::MAX / 16)
    }
}

#[inline]
fn push_bottom_s(
    scratch: &mut Vec<u64>,
    h: u64,
    cap: usize,
    num_hashes: usize,
    threshold_max: &mut u64,
) {
    if h >= *threshold_max {
        return;
    }
    scratch.push(h);
    if scratch.len() == cap {
        scratch.sort_unstable();
        scratch.dedup();
        if scratch.len() >= num_hashes {
            scratch.truncate(num_hashes);
            *threshold_max = scratch[num_hashes - 1];
        }
    }
}

#[inline]
fn finalize_bottom_s(scratch: &mut Vec<u64>, num_hashes: usize) {
    if scratch.len() > 1 {
        scratch.sort_unstable();
        scratch.dedup();
    }
    if scratch.len() > num_hashes {
        scratch.truncate(num_hashes);
    }
}

fn bucket_records_by_group(group_ids: &[i32], n_groups: usize) -> Vec<Vec<usize>> {
    let mut groups = vec![Vec::new(); n_groups];
    for (i, &gid) in group_ids.iter().enumerate() {
        if gid >= 0 && (gid as usize) < n_groups {
            groups[gid as usize].push(i);
        }
    }
    groups
}

fn sketch_records_frac_counted(
    seqs: &BlSeqsView,
    quals: &[u8],
    recs: &[usize],
    tables: &KmerTables,
    threshold: u64,
    min_count: u32,
    min_qual: u8,
) -> Vec<u64> {
    let mut local = Vec::new();
    for &i in recs {
        let seq = unsafe { seqs.seq_slice(i) };
        let q = unsafe { qual_slice_for(seqs, quals, i) };
        tables.for_each_kmer_qual(seq, q, min_qual, |_pos, h, _st, is_reset| {
            if !is_reset && h <= threshold {
                local.push(h);
            }
        });
    }
    let rle = rle_hashes(&mut local);
    filter_rle_single(rle, min_count).0
}

fn sketch_records_minhash_counted(
    seqs: &BlSeqsView,
    quals: &[u8],
    recs: &[usize],
    tables: &KmerTables,
    k: usize,
    s_max: usize,
    min_count: u32,
    min_qual: u8,
) -> Vec<u64> {
    let tot_kmers: usize = recs
        .iter()
        .map(|&i| {
            let ln = unsafe { *seqs.lengths.add(i) }.max(0) as usize;
            ln.saturating_sub(k.saturating_sub(1))
        })
        .sum();
    let mut bound = initial_minhash_bound(tot_kmers, s_max);
    let mut local = Vec::new();
    loop {
        local.clear();
        for &i in recs {
            let seq = unsafe { seqs.seq_slice(i) };
            let q = unsafe { qual_slice_for(seqs, quals, i) };
            tables.for_each_kmer_qual(seq, q, min_qual, |_pos, h, _st, is_reset| {
                if !is_reset && h <= bound {
                    local.push(h);
                }
            });
        }
        let rle = rle_hashes(&mut local);
        let (mut solid, solid_distinct) = filter_rle_single(rle, min_count);
        let need_auto_widen = min_count == 0 && solid_distinct < 16;
        if bound == u64::MAX || (!need_auto_widen && solid.len() >= s_max) {
            solid.truncate(s_max);
            return solid;
        }
        bound = widen_bound(bound);
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_sketch_fracminhash(
    seqs: BlSeqsView,
    quals_ptr: *const u8,
    quals_len: usize,
    group_ids_ptr: *const i32,
    n_groups: usize,
    k: usize,
    scaled: u64,
    min_count: u32,
    min_base_qual: u8,
    hash_seed: u64,
    canonical_flag: u8,
    hasher_kind: u8,
    n_syms: u8,
    bits_per_char: u8,
    lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    seed_lut_ptr: *const u64,
    comp_seed_lut_ptr: *const u64,
    out: *mut BlSketchesResult,
) {
    if out.is_null() {
        return;
    }
    let n_seqs = seqs.n_seqs;
    if n_seqs == 0 || k == 0 {
        let n_out = if n_groups >= 1 { n_groups } else { n_seqs };
        unsafe { *out = BlSketchesResult::empty(n_out) };
        return;
    }

    let quals = if min_base_qual > 0 && !quals_ptr.is_null() && quals_len > 0 {
        unsafe { slice_or_empty(quals_ptr, quals_len) }
    } else {
        &[]
    };
    let threshold = u64::MAX / scaled.max(1);
    let tables = unsafe {
        KmerTables::from_ptrs(
            hasher_kind,
            canonical_flag != 0,
            k,
            n_syms,
            bits_per_char,
            lut_ptr,
            comp_lut_ptr,
            seed_lut_ptr,
            comp_seed_lut_ptr,
        )
    }
    .with_seed(hash_seed);

    if n_groups >= 1 && !group_ids_ptr.is_null() {
        let gids = unsafe { slice_or_empty(group_ids_ptr, n_seqs) };
        let groups = bucket_records_by_group(gids, n_groups);
        let res_vecs = parallel_map(n_groups, |g| {
            let recs = &groups[g];
            if recs.is_empty() {
                return Vec::new();
            }
            if min_count == 1 {
                let mut local = Vec::new();
                for &i in recs {
                    let seq = unsafe { seqs.seq_slice(i) };
                    let q = unsafe { qual_slice_for(&seqs, quals, i) };
                    tables.for_each_kmer_qual(seq, q, min_base_qual, |_pos, h, _st, is_reset| {
                        if !is_reset && h <= threshold {
                            local.push(h);
                        }
                    });
                }
                if local.len() > 1 {
                    radix_sort_u64_keys(&mut local);
                    local.dedup();
                }
                local
            } else {
                sketch_records_frac_counted(
                    &seqs,
                    quals,
                    recs,
                    &tables,
                    threshold,
                    min_count,
                    min_base_qual,
                )
            }
        });
        unsafe { *out = BlSketchesResult::from_group_vecs(res_vecs) };
        return;
    }

    let tiles = kmer_base_tiles(&seqs);
    if n_groups == 1 {
        if min_count == 1 {
            let parts = parallel_map(tiles.len(), |ti| {
                let (s_idx, e_idx) = tiles[ti];
                let mut local: Vec<u64> = Vec::new();
                for i in s_idx..e_idx {
                    let seq = unsafe { seqs.seq_slice(i) };
                    let q = unsafe { qual_slice_for(&seqs, quals, i) };
                    tables.for_each_kmer_qual(seq, q, min_base_qual, |_pos, h, _st, is_reset| {
                        if !is_reset && h <= threshold {
                            local.push(h);
                        }
                    });
                }
                if local.len() > 1 {
                    local.sort_unstable();
                    local.dedup();
                }
                local
            });
            let total_part: usize = parts.iter().map(Vec::len).sum();
            let mut merged = Vec::with_capacity(total_part);
            for part in parts {
                merged.extend_from_slice(&part);
            }
            if merged.len() > 1 {
                merged.sort_unstable();
                merged.dedup();
            }
            unsafe { *out = BlSketchesResult::from_single(merged) };
        } else {
            let parts = parallel_map(tiles.len(), |ti| {
                let (s_idx, e_idx) = tiles[ti];
                let mut local: Vec<u64> = Vec::new();
                for i in s_idx..e_idx {
                    let seq = unsafe { seqs.seq_slice(i) };
                    let q = unsafe { qual_slice_for(&seqs, quals, i) };
                    tables.for_each_kmer_qual(seq, q, min_base_qual, |_pos, h, _st, is_reset| {
                        if !is_reset && h <= threshold {
                            local.push(h);
                        }
                    });
                }
                rle_hashes(&mut local)
            });
            let (h_all, c_all) = merge_rle_parts(parts);
            let (solid, _) = filter_counted(h_all, c_all, min_count);
            unsafe { *out = BlSketchesResult::from_single(solid) };
        }
        return;
    }

    let tile_results = parallel_map(tiles.len(), |ti| {
        let (s_idx, e_idx) = tiles[ti];
        let mut blk: Vec<u64> = Vec::new();
        let mut tile_lens = Vec::with_capacity(e_idx - s_idx);
        let mut scratch: Vec<u64> = Vec::new();

        for i in s_idx..e_idx {
            let seq = unsafe { seqs.seq_slice(i) };
            let q = unsafe { qual_slice_for(&seqs, quals, i) };
            scratch.clear();
            tables.for_each_kmer_qual(seq, q, min_base_qual, |_pos, h, _st, is_reset| {
                if !is_reset && h <= threshold {
                    scratch.push(h);
                }
            });
            if min_count == 1 {
                if scratch.len() > 1 {
                    scratch.sort_unstable();
                    scratch.dedup();
                }
                tile_lens.push(scratch.len() as i32);
                blk.extend_from_slice(&scratch);
            } else {
                let rle = rle_hashes(&mut scratch);
                let (solid, _) = filter_rle_single(rle, min_count);
                tile_lens.push(solid.len() as i32);
                blk.extend_from_slice(&solid);
            }
        }
        (blk, tile_lens)
    });

    unsafe { *out = assemble_sketches_tiles(tile_results, n_seqs) };
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_sketch_minhash(
    seqs: BlSeqsView,
    quals_ptr: *const u8,
    quals_len: usize,
    group_ids_ptr: *const i32,
    n_groups: usize,
    k: usize,
    num_hashes: usize,
    min_count: u32,
    min_base_qual: u8,
    hash_seed: u64,
    canonical_flag: u8,
    hasher_kind: u8,
    n_syms: u8,
    bits_per_char: u8,
    lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    seed_lut_ptr: *const u64,
    comp_seed_lut_ptr: *const u64,
    out: *mut BlSketchesResult,
) {
    if out.is_null() {
        return;
    }
    let n_seqs = seqs.n_seqs;
    let s_max = num_hashes.max(1);
    if n_seqs == 0 || k == 0 {
        let n_out = if n_groups >= 1 { n_groups } else { n_seqs };
        unsafe { *out = BlSketchesResult::empty(n_out) };
        return;
    }

    let quals = if min_base_qual > 0 && !quals_ptr.is_null() && quals_len > 0 {
        unsafe { slice_or_empty(quals_ptr, quals_len) }
    } else {
        &[]
    };
    let tables = unsafe {
        KmerTables::from_ptrs(
            hasher_kind,
            canonical_flag != 0,
            k,
            n_syms,
            bits_per_char,
            lut_ptr,
            comp_lut_ptr,
            seed_lut_ptr,
            comp_seed_lut_ptr,
        )
    }
    .with_seed(hash_seed);
    let cap = (s_max.saturating_mul(2)).max(16);

    if n_groups >= 1 && !group_ids_ptr.is_null() {
        let gids = unsafe { slice_or_empty(group_ids_ptr, n_seqs) };
        let groups = bucket_records_by_group(gids, n_groups);
        let res_vecs = parallel_map(n_groups, |g| {
            let recs = &groups[g];
            if recs.is_empty() {
                return Vec::new();
            }
            if min_count == 1 {
                let mut scratch = Vec::with_capacity(cap);
                let mut thresh = u64::MAX;
                for &i in recs {
                    let seq = unsafe { seqs.seq_slice(i) };
                    let q = unsafe { qual_slice_for(&seqs, quals, i) };
                    tables.for_each_kmer_qual(seq, q, min_base_qual, |_pos, h, _st, is_reset| {
                        if !is_reset {
                            push_bottom_s(&mut scratch, h, cap, s_max, &mut thresh);
                        }
                    });
                }
                finalize_bottom_s(&mut scratch, s_max);
                scratch
            } else {
                sketch_records_minhash_counted(
                    &seqs,
                    quals,
                    recs,
                    &tables,
                    k,
                    s_max,
                    min_count,
                    min_base_qual,
                )
            }
        });
        unsafe { *out = BlSketchesResult::from_group_vecs(res_vecs) };
        return;
    }

    let tiles = kmer_base_tiles(&seqs);
    if n_groups == 1 {
        if min_count == 1 {
            let parts = parallel_map(tiles.len(), |ti| {
                let (s_idx, e_idx) = tiles[ti];
                let mut scratch = Vec::with_capacity(cap);
                let mut thresh = u64::MAX;
                for i in s_idx..e_idx {
                    let seq = unsafe { seqs.seq_slice(i) };
                    let q = unsafe { qual_slice_for(&seqs, quals, i) };
                    tables.for_each_kmer_qual(seq, q, min_base_qual, |_pos, h, _st, is_reset| {
                        if !is_reset {
                            push_bottom_s(&mut scratch, h, cap, s_max, &mut thresh);
                        }
                    });
                }
                finalize_bottom_s(&mut scratch, s_max);
                scratch
            });
            let mut merged = Vec::with_capacity(parts.len() * s_max);
            for part in parts {
                merged.extend_from_slice(&part);
            }
            finalize_bottom_s(&mut merged, s_max);
            unsafe { *out = BlSketchesResult::from_single(merged) };
        } else {
            let tot_kmers: usize = (0..n_seqs)
                .map(|i| {
                    let ln = unsafe { *seqs.lengths.add(i) }.max(0) as usize;
                    ln.saturating_sub(k.saturating_sub(1))
                })
                .sum();
            let mut bound = initial_minhash_bound(tot_kmers, s_max);
            loop {
                let parts = parallel_map(tiles.len(), |ti| {
                    let (s_idx, e_idx) = tiles[ti];
                    let mut local: Vec<u64> = Vec::new();
                    for i in s_idx..e_idx {
                        let seq = unsafe { seqs.seq_slice(i) };
                        let q = unsafe { qual_slice_for(&seqs, quals, i) };
                        tables.for_each_kmer_qual(
                            seq,
                            q,
                            min_base_qual,
                            |_pos, h, _st, is_reset| {
                                if !is_reset && h <= bound {
                                    local.push(h);
                                }
                            },
                        );
                    }
                    rle_hashes(&mut local)
                });
                let (h_all, c_all) = merge_rle_parts(parts);
                let (mut solid, solid_distinct) = filter_counted(h_all, c_all, min_count);
                let need_auto_widen = min_count == 0 && solid_distinct < 16;
                if bound == u64::MAX || (!need_auto_widen && solid.len() >= s_max) {
                    solid.truncate(s_max);
                    unsafe { *out = BlSketchesResult::from_single(solid) };
                    break;
                }
                bound = widen_bound(bound);
            }
        }
        return;
    }

    let tile_results = parallel_map(tiles.len(), |ti| {
        let (s_idx, e_idx) = tiles[ti];
        let mut blk = Vec::with_capacity((e_idx - s_idx) * s_max.min(64));
        let mut tile_lens = Vec::with_capacity(e_idx - s_idx);
        let mut scratch = Vec::with_capacity(cap);

        for i in s_idx..e_idx {
            let seq = unsafe { seqs.seq_slice(i) };
            let q = unsafe { qual_slice_for(&seqs, quals, i) };
            if min_count == 1 {
                scratch.clear();
                let mut thresh = u64::MAX;
                tables.for_each_kmer_qual(seq, q, min_base_qual, |_pos, h, _st, is_reset| {
                    if !is_reset {
                        push_bottom_s(&mut scratch, h, cap, s_max, &mut thresh);
                    }
                });
                finalize_bottom_s(&mut scratch, s_max);
                tile_lens.push(scratch.len() as i32);
                blk.extend_from_slice(&scratch);
            } else {
                let mut bound = initial_minhash_bound(seq.len().saturating_sub(k - 1), s_max);
                let solid = loop {
                    scratch.clear();
                    tables.for_each_kmer_qual(seq, q, min_base_qual, |_pos, h, _st, is_reset| {
                        if !is_reset && h <= bound {
                            scratch.push(h);
                        }
                    });
                    let rle = rle_hashes(&mut scratch);
                    let (mut cand, solid_distinct) = filter_rle_single(rle, min_count);
                    let need_auto_widen = min_count == 0 && solid_distinct < 16;
                    if bound == u64::MAX || (!need_auto_widen && cand.len() >= s_max) {
                        cand.truncate(s_max);
                        break cand;
                    }
                    bound = widen_bound(bound);
                };
                tile_lens.push(solid.len() as i32);
                blk.extend_from_slice(&solid);
            }
        }
        (blk, tile_lens)
    });

    unsafe { *out = assemble_sketches_tiles(tile_results, n_seqs) };
}
