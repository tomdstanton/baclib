//! Deterministic Rayon-parallel bootstrap and order-preserving jackknife resampling kernels.

use crate::math::prng::{Prng, prng_next_u64};
use crate::soa::buf::{BlBuf, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map};

const MODE_WITH_REPLACEMENT: u8 = 1;
const MODE_DEDUP_SORTED: u8 = 2;
const MODE_SYNC_COLUMNS: u8 = 4;

#[inline(always)]
fn lemire_range(state: &mut u64, bound: usize) -> usize {
    if bound <= 1 {
        let _ = prng_next_u64(state);
        return 0;
    }
    ((u128::from(prng_next_u64(state)) * (bound as u128)) >> 64) as usize
}

/// Knuth Section 3.4.2 Algorithm S: sample `k` indices from `0..n` without replacement in strictly ascending order.
#[inline]
fn sample_without_replacement(n: usize, k: usize, state: &mut u64, mut emit: impl FnMut(usize)) {
    let mut rem_n = n;
    let mut rem_k = k.min(n);
    if rem_k == 0 {
        return;
    }
    if rem_k == rem_n {
        for j in 0..n {
            emit(j);
        }
        return;
    }
    for j in 0..n {
        let u = u128::from(prng_next_u64(state));
        if u * (rem_n as u128) < ((rem_k as u128) << 64) {
            emit(j);
            rem_k -= 1;
            if rem_k == 0 {
                break;
            }
        }
        rem_n -= 1;
    }
}

#[inline]
fn target_len(m: usize, fraction: f64, drop_count: i32, with_replacement: bool) -> usize {
    if m == 0 {
        return 0;
    }
    if !with_replacement && drop_count > 0 {
        return m.saturating_sub(drop_count as usize);
    }
    let raw = ((m as f64) * fraction).round() as usize;
    let k1 = raw.max(1);
    if with_replacement { k1 } else { k1.min(m) }
}

/// Draw `sample_len` deterministic indices from `0..n_items` with or without replacement.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_resample_indices(
    n_items: usize,
    sample_len: usize,
    with_replacement: u8,
    seed: u64,
    out_indices_ptr: *mut i64,
) {
    if n_items == 0 || sample_len == 0 || out_indices_ptr.is_null() {
        return;
    }
    let out = unsafe { slice_mut_or_empty(out_indices_ptr, sample_len) };
    let mut state = Prng::new(seed).state();
    if with_replacement != 0 {
        for dst in out.iter_mut() {
            *dst = lemire_range(&mut state, n_items) as i64;
        }
    } else {
        let mut pos = 0usize;
        sample_without_replacement(n_items, sample_len, &mut state, |j| {
            out[pos] = j as i64;
            pos += 1;
        });
    }
}

/// Resample ragged records independently across elements or synchronously across equal-length columns.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_resample_ragged(
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_records: usize,
    fraction: f64,
    drop_count: i32,
    mode: u8,
    seed: u64,
    out_gather: *mut BlBuf,
    out_lengths: *mut BlBuf,
) {
    if out_gather.is_null() || out_lengths.is_null() {
        return;
    }
    if n_records == 0 || offsets_ptr.is_null() || lengths_ptr.is_null() {
        unsafe {
            *out_gather = BlBuf::empty::<i64>();
            *out_lengths = BlBuf::empty::<i32>();
        }
        return;
    }

    let offsets = unsafe { slice_or_empty(offsets_ptr, n_records) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_records) };
    let with_rep = (mode & MODE_WITH_REPLACEMENT) != 0;
    let dedup_sorted = (mode & MODE_DEDUP_SORTED) != 0;
    let sync_cols = (mode & MODE_SYNC_COLUMNS) != 0;

    if sync_cols {
        let m = lengths[0].max(0) as usize;
        let k = target_len(m, fraction, drop_count, with_rep);
        if k == 0 {
            unsafe {
                *out_gather = BlBuf::empty::<i64>();
                *out_lengths = BlBuf::from_vec(vec![0i32; n_records]);
            }
            return;
        }
        let mut state = Prng::new(seed).state();
        let mut cols = Vec::with_capacity(k);
        if with_rep {
            for _ in 0..k {
                cols.push(lemire_range(&mut state, m) as i64);
            }
            if dedup_sorted && cols.len() > 1 {
                cols.sort_unstable();
                cols.dedup();
            }
        } else {
            sample_without_replacement(m, k, &mut state, |j| cols.push(j as i64));
        }
        let out_k = cols.len();
        let total = n_records * out_k;
        let mut gather = vec![0i64; total];
        let p_out = SendMutPtr(gather.as_mut_ptr());
        let cols_ref = cols.as_slice();
        parallel_for(n_records, 64, |rs, re| {
            for r in rs..re {
                let off = i64::from(offsets[r].max(0));
                let row =
                    unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(r * out_k), out_k) };
                for (c, &col_idx) in cols_ref.iter().enumerate() {
                    row[c] = off + col_idx;
                }
            }
        });
        unsafe {
            *out_gather = BlBuf::from_vec(gather);
            *out_lengths = BlBuf::from_vec(vec![out_k as i32; n_records]);
        }
        return;
    }

    const TILE: usize = 256;
    let n_tiles = n_records.div_ceil(TILE);
    let tiles = parallel_map(n_tiles, |ti| {
        let rs = ti * TILE;
        let re = (rs + TILE).min(n_records);
        let mut tile_gather: Vec<i64> = Vec::new();
        let mut tile_lens: Vec<i32> = Vec::with_capacity(re - rs);
        let mut local: Vec<i64> = Vec::new();

        for r in rs..re {
            let off = i64::from(offsets[r].max(0));
            let m = lengths[r].max(0) as usize;
            let k = target_len(m, fraction, drop_count, with_rep);
            if k == 0 {
                tile_lens.push(0);
                continue;
            }
            let mut state = Prng::split(seed, r).state();
            if !with_rep {
                sample_without_replacement(m, k, &mut state, |j| tile_gather.push(off + j as i64));
                tile_lens.push(k as i32);
            } else if dedup_sorted {
                local.clear();
                local.reserve(k);
                for _ in 0..k {
                    local.push(lemire_range(&mut state, m) as i64);
                }
                if local.len() > 1 {
                    local.sort_unstable();
                    local.dedup();
                }
                for &loc in &local {
                    tile_gather.push(off + loc);
                }
                tile_lens.push(local.len() as i32);
            } else {
                for _ in 0..k {
                    tile_gather.push(off + lemire_range(&mut state, m) as i64);
                }
                tile_lens.push(k as i32);
            }
        }
        (tile_gather, tile_lens)
    });

    if tiles.len() == 1 {
        let (g0, l0) = tiles.into_iter().next().unwrap();
        unsafe {
            *out_gather = BlBuf::from_vec(g0);
            *out_lengths = BlBuf::from_vec(l0);
        }
        return;
    }

    let total_g: usize = tiles.iter().map(|(g, _)| g.len()).sum();
    let mut all_g = Vec::with_capacity(total_g);
    let mut all_l = Vec::with_capacity(n_records);
    for (g, l) in tiles {
        all_g.extend_from_slice(&g);
        all_l.extend_from_slice(&l);
    }
    unsafe {
        *out_gather = BlBuf::from_vec(all_g);
        *out_lengths = BlBuf::from_vec(all_l);
    }
}
