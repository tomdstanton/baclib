//! 512-bit cache-line blocked 4-bit `CountingBloomFilter` kernels (`bl_cbf_insert_row`, `bl_cbf_counts_batch`).

use crate::hash::bloom::{bloom_block_and_probe, partition_bloom_probes};
use crate::soa::buf::{slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, num_threads, parallel_for};

#[inline(always)]
fn cbf_insert_prehashed(
    row: &mut [u64],
    w_base: usize,
    base_slot: u64,
    step: u64,
    k: usize,
    conservative: bool,
) {
    if conservative {
        let mut min_c = 15u64;
        for i in 0..k {
            let slot = (base_slot.wrapping_add((i as u64).wrapping_mul(step)) & 127) as usize;
            let w_idx = w_base + (slot >> 4);
            let sh = (slot & 15) << 2;
            let c = (unsafe { *row.get_unchecked(w_idx) } >> sh) & 0xF;
            if c < min_c {
                min_c = c;
            }
        }
        if min_c < 15 {
            let nxt = min_c + 1;
            for i in 0..k {
                let slot = (base_slot.wrapping_add((i as u64).wrapping_mul(step)) & 127) as usize;
                let w_idx = w_base + (slot >> 4);
                let sh = (slot & 15) << 2;
                let w = unsafe { *row.get_unchecked(w_idx) };
                if ((w >> sh) & 0xF) == min_c {
                    unsafe {
                        *row.get_unchecked_mut(w_idx) = (w & !(0xFu64 << sh)) | (nxt << sh);
                    }
                }
            }
        }
    } else {
        for i in 0..k {
            let slot = (base_slot.wrapping_add((i as u64).wrapping_mul(step)) & 127) as usize;
            let w_idx = w_base + (slot >> 4);
            let sh = (slot & 15) << 2;
            let w = unsafe { *row.get_unchecked(w_idx) };
            let c = (w >> sh) & 0xF;
            if c < 15 {
                unsafe {
                    *row.get_unchecked_mut(w_idx) = (w & !(0xFu64 << sh)) | ((c + 1) << sh);
                }
            }
        }
    }
}

#[inline(always)]
fn cbf_insert_one(row: &mut [u64], key: u64, n_blocks: usize, k: usize, conservative: bool) {
    let (w_base, base_slot, step) = bloom_block_and_probe(key, n_blocks);
    cbf_insert_prehashed(row, w_base, base_slot, step, k, conservative);
}

#[inline(always)]
fn cbf_count_one(row: &[u64], key: u64, n_blocks: usize, k: usize) -> u8 {
    if k == 0 {
        return 0;
    }
    let (w_base, base_slot, step) = bloom_block_and_probe(key, n_blocks);
    let mut min_c = 15u64;
    for i in 0..k {
        let slot = (base_slot.wrapping_add((i as u64).wrapping_mul(step)) & 127) as usize;
        let w_idx = w_base + (slot >> 4);
        let sh = (slot & 15) << 2;
        let c = (unsafe { *row.get_unchecked(w_idx) } >> sh) & 0xF;
        if c < min_c {
            min_c = c;
            if min_c == 0 {
                return 0;
            }
        }
    }
    min_c as u8
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cbf_insert_row(
    row_ptr: *mut u64,
    n_blocks: usize,
    k: usize,
    conservative: u8,
    hashes_ptr: *const u64,
    n_hashes: usize,
) {
    if n_blocks == 0 || k == 0 || n_hashes == 0 || row_ptr.is_null() || hashes_ptr.is_null() {
        return;
    }
    let hashes = unsafe { slice_or_empty(hashes_ptr, n_hashes) };
    let cons = conservative != 0;
    let nt = num_threads();
    if n_hashes >= 4096 && nt > 1 && n_blocks >= nt {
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
                        cbf_insert_prehashed(
                            shard,
                            (p.rel_block as usize) << 3,
                            u64::from(p.base_bit),
                            p.step,
                            k,
                            cons,
                        );
                    }
                }
            }
        });
    } else {
        let row = unsafe { slice_mut_or_empty(row_ptr, n_blocks * 8) };
        for &key in hashes {
            cbf_insert_one(row, key, n_blocks, k, cons);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cbf_counts_batch(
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
            let c = cbf_count_one(row, unsafe { *queries.get_unchecked(i) }, n_blocks, k);
            unsafe {
                *dst.ptr().add(i) = c;
            }
        }
    });
}
