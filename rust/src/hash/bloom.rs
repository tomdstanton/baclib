//! 512-bit cache-line blocked `BloomFilter` kernels.

use crate::math::prng::splitmix64;
use crate::soa::buf::{slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, num_threads, parallel_for, parallel_map_chunks};

pub(super) const BLOOM_STEP_SALT: u64 = 0xD6E8_FEB8_6659_FD93;

#[derive(Copy, Clone)]
pub(super) struct ShardedProbe {
    pub(super) rel_block: u32,
    pub(super) base_bit: u32,
    pub(super) step: u64,
}

#[inline(always)]
pub(super) fn bloom_block_index_and_probe(key: u64, n_blocks: usize) -> (usize, u64, u64) {
    let h1 = splitmix64(key);
    let h2 = splitmix64(key ^ BLOOM_STEP_SALT);
    let b = (((h1 >> 32).wrapping_mul(n_blocks as u64)) >> 32) as usize;
    (b, h1 & 0xFFFF_FFFF, h2 | 1)
}

#[inline(always)]
pub(super) fn bloom_block_and_probe(key: u64, n_blocks: usize) -> (usize, u64, u64) {
    let (b, base_bit, step) = bloom_block_index_and_probe(key, n_blocks);
    (b << 3, base_bit, step)
}

pub(super) fn partition_bloom_probes(
    hashes: &[u64],
    n_blocks: usize,
    max_shards: usize,
) -> (usize, usize, Vec<Vec<Vec<ShardedProbe>>>) {
    let target_shards = max_shards.clamp(1, n_blocks.max(1));
    let blocks_per_shard = n_blocks.div_ceil(target_shards).max(1);
    let actual_shards = n_blocks.div_ceil(blocks_per_shard);
    let chunks = parallel_map_chunks(hashes.len(), 4096, |s, e| {
        let est = (e - s) / actual_shards + 8;
        let mut buckets: Vec<Vec<ShardedProbe>> = (0..actual_shards)
            .map(|_| Vec::with_capacity(est))
            .collect();
        for &key in &hashes[s..e] {
            let (b, base_bit, step) = bloom_block_index_and_probe(key, n_blocks);
            let t = b / blocks_per_shard;
            let rel_block = (b - t * blocks_per_shard) as u32;
            buckets[t].push(ShardedProbe {
                rel_block,
                base_bit: base_bit as u32,
                step,
            });
        }
        buckets
    });
    (blocks_per_shard, actual_shards, chunks)
}

#[inline(always)]
fn bloom_insert_prehashed(row: &mut [u64], w_base: usize, base_bit: u64, step: u64, k: usize) {
    for i in 0..k {
        let bit = (base_bit.wrapping_add((i as u64).wrapping_mul(step)) & 511) as usize;
        unsafe {
            *row.get_unchecked_mut(w_base + (bit >> 6)) |= 1u64 << (bit & 63);
        }
    }
}

#[inline(always)]
fn bloom_contains_prehashed(
    row: &[u64],
    w_base: usize,
    base_bit: u64,
    step: u64,
    k: usize,
) -> bool {
    for i in 0..k {
        let bit = (base_bit.wrapping_add((i as u64).wrapping_mul(step)) & 511) as usize;
        let w = unsafe { *row.get_unchecked(w_base + (bit >> 6)) };
        if (w & (1u64 << (bit & 63))) == 0 {
            return false;
        }
    }
    true
}

#[inline(always)]
fn bloom_insert_one(row: &mut [u64], key: u64, n_blocks: usize, k: usize) {
    let (w_base, base_bit, step) = bloom_block_and_probe(key, n_blocks);
    bloom_insert_prehashed(row, w_base, base_bit, step, k);
}

#[inline(always)]
pub fn bloom_contains_one(row: &[u64], key: u64, n_blocks: usize, k: usize) -> bool {
    if k == 0 {
        return false;
    }
    let (w_base, base_bit, step) = bloom_block_and_probe(key, n_blocks);
    bloom_contains_prehashed(row, w_base, base_bit, step, k)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_bloom_insert_row(
    row_ptr: *mut u64,
    n_blocks: usize,
    k: usize,
    hashes_ptr: *const u64,
    n_hashes: usize,
) {
    if n_blocks == 0 || k == 0 || n_hashes == 0 || row_ptr.is_null() || hashes_ptr.is_null() {
        return;
    }
    let hashes = unsafe { slice_or_empty(hashes_ptr, n_hashes) };
    let nt = num_threads();
    if n_hashes >= 8192 && nt > 1 && n_blocks >= nt {
        let (blocks_per_shard, actual_shards, chunks) =
            partition_bloom_probes(hashes, n_blocks, (nt * 2).min(64));
        let row_p = SendMutPtr(row_ptr);
        parallel_for(actual_shards, 1, |ts, te| {
            for t in ts..te {
                let b_start = t * blocks_per_shard;
                let b_end = (b_start + blocks_per_shard).min(n_blocks);
                let shard = unsafe {
                    core::slice::from_raw_parts_mut(
                        row_p.ptr().add(b_start * 8),
                        (b_end - b_start) * 8,
                    )
                };
                for cb in &chunks {
                    for p in &cb[t] {
                        bloom_insert_prehashed(
                            shard,
                            (p.rel_block as usize) << 3,
                            u64::from(p.base_bit),
                            p.step,
                            k,
                        );
                    }
                }
            }
        });
    } else {
        let row = unsafe { slice_mut_or_empty(row_ptr, n_blocks * 8) };
        for &key in hashes {
            bloom_insert_one(row, key, n_blocks, k);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_bloom_contains_one(
    row_ptr: *const u64,
    n_blocks: usize,
    k: usize,
    key: u64,
) -> u8 {
    if n_blocks == 0 || k == 0 || row_ptr.is_null() {
        return 0;
    }
    let row = unsafe { slice_or_empty(row_ptr, n_blocks * 8) };
    u8::from(bloom_contains_one(row, key, n_blocks, k))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_bloom_contains_batch(
    row_ptr: *const u64,
    n_blocks: usize,
    k: usize,
    queries_ptr: *const u64,
    m: usize,
    out_ptr: *mut u8,
) {
    if m == 0 || out_ptr.is_null() {
        return;
    }
    if n_blocks == 0 || k == 0 || row_ptr.is_null() || queries_ptr.is_null() {
        unsafe { slice_mut_or_empty(out_ptr, m) }.fill(0);
        return;
    }
    let row = unsafe { slice_or_empty(row_ptr, n_blocks * 8) };
    let queries = unsafe { slice_or_empty(queries_ptr, m) };
    let dst = SendMutPtr(out_ptr);
    parallel_for(m, 1024, |s, e| {
        for i in s..e {
            let hit = bloom_contains_one(row, unsafe { *queries.get_unchecked(i) }, n_blocks, k);
            unsafe {
                *dst.ptr().add(i) = u8::from(hit);
            }
        }
    });
}
