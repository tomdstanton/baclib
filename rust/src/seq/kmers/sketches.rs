//! Parallel 1-pass coordinate-free k-mer sketchers (`FracMinHashSketcher`, `MinHashSketcher`).

use crate::seq::kmers::seeds::{KmerTables, kmer_base_tiles, stitch_slices_parallel};
use crate::soa::buf::{BlBuf, BlSeqsView};
use crate::soa::pool::parallel_map;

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

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_sketch_fracminhash(
    seqs: BlSeqsView,
    k: usize,
    scaled: u64,
    canonical_flag: u8,
    as_sample_flag: u8,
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
    let as_sample = as_sample_flag != 0;
    if n_seqs == 0 || k == 0 {
        unsafe { *out = BlSketchesResult::empty(if as_sample { 1 } else { 0 }) };
        return;
    }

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
    };
    let tiles = kmer_base_tiles(&seqs);

    if as_sample {
        let parts = parallel_map(tiles.len(), |ti| {
            let (s_idx, e_idx) = tiles[ti];
            let mut local: Vec<u64> = Vec::new();
            for i in s_idx..e_idx {
                let seq = unsafe { seqs.seq_slice(i) };
                tables.for_each_kmer(seq, |_pos, h, _st, is_reset| {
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
        let tot = merged.len();
        unsafe {
            *out = BlSketchesResult {
                n_sketches: 1,
                total_hashes: tot,
                hashes: BlBuf::from_vec(merged),
                offsets: BlBuf::from_vec(vec![0i32]),
                lengths: BlBuf::from_vec(vec![tot as i32]),
            };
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
            scratch.clear();
            tables.for_each_kmer(seq, |_pos, h, _st, is_reset| {
                if !is_reset && h <= threshold {
                    scratch.push(h);
                }
            });
            if scratch.len() > 1 {
                scratch.sort_unstable();
                scratch.dedup();
            }
            tile_lens.push(scratch.len() as i32);
            blk.extend_from_slice(&scratch);
        }
        (blk, tile_lens)
    });

    unsafe { *out = assemble_sketches_tiles(tile_results, n_seqs) };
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

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_sketch_minhash(
    seqs: BlSeqsView,
    k: usize,
    num_hashes: usize,
    canonical_flag: u8,
    as_sample_flag: u8,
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
    let as_sample = as_sample_flag != 0;
    let s_max = num_hashes.max(1);
    if n_seqs == 0 || k == 0 {
        unsafe { *out = BlSketchesResult::empty(if as_sample { 1 } else { 0 }) };
        return;
    }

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
    };
    let cap = (s_max.saturating_mul(2)).max(16);
    let tiles = kmer_base_tiles(&seqs);

    if as_sample {
        let parts = parallel_map(tiles.len(), |ti| {
            let (s_idx, e_idx) = tiles[ti];
            let mut scratch = Vec::with_capacity(cap);
            let mut thresh = u64::MAX;
            for i in s_idx..e_idx {
                let seq = unsafe { seqs.seq_slice(i) };
                tables.for_each_kmer(seq, |_pos, h, _st, is_reset| {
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
        let tot = merged.len();
        unsafe {
            *out = BlSketchesResult {
                n_sketches: 1,
                total_hashes: tot,
                hashes: BlBuf::from_vec(merged),
                offsets: BlBuf::from_vec(vec![0i32]),
                lengths: BlBuf::from_vec(vec![tot as i32]),
            };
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
            scratch.clear();
            let mut thresh = u64::MAX;
            tables.for_each_kmer(seq, |_pos, h, _st, is_reset| {
                if !is_reset {
                    push_bottom_s(&mut scratch, h, cap, s_max, &mut thresh);
                }
            });
            finalize_bottom_s(&mut scratch, s_max);
            tile_lens.push(scratch.len() as i32);
            blk.extend_from_slice(&scratch);
        }
        (blk, tile_lens)
    });

    unsafe { *out = assemble_sketches_tiles(tile_results, n_seqs) };
}
