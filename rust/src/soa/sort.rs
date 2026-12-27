//! Parallel 8-pass LSD radix sort and parallel sorted-`u64` range search.

use crate::soa::buf::{slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, num_threads, parallel_for};
use std::ptr;

pub unsafe fn radix_sort_u64_soa_in_place(
    out_k: &mut [u64],
    out_1: &mut [u32],
    out_2: &mut [u32],
    out_3: &mut [i8],
) {
    let n = out_k.len();
    if n <= 1 {
        return;
    }
    let has_v1 = out_1.len() == n;
    let has_v2 = out_2.len() == n;
    let has_v3 = out_3.len() == n;

    let mut tmp_k = vec![0u64; n];
    let mut tmp_1 = if has_v1 { vec![0u32; n] } else { Vec::new() };
    let mut tmp_2 = if has_v2 { vec![0u32; n] } else { Vec::new() };
    let mut tmp_3 = if has_v3 { vec![0i8; n] } else { Vec::new() };

    let nt = num_threads();
    let use_par = n >= 32_768 && nt > 1;
    let n_tiles = if use_par {
        (nt * 2).min(n.div_ceil(8192)).max(2)
    } else {
        1
    };
    let tile_size = n.div_ceil(n_tiles);
    let mut tile_hists = vec![0u32; n_tiles * 256];
    let mut tile_offs = vec![0u32; n_tiles * 256];

    let mut in_out = true;

    for pass in 0..8usize {
        let shift = (pass * 8) as u32;
        let (src_k, src_1, src_2, src_3, dst_k, dst_1, dst_2, dst_3): (
            &[u64],
            &[u32],
            &[u32],
            &[i8],
            &mut [u64],
            &mut [u32],
            &mut [u32],
            &mut [i8],
        ) = if in_out {
            (
                out_k, out_1, out_2, out_3, &mut tmp_k, &mut tmp_1, &mut tmp_2, &mut tmp_3,
            )
        } else {
            (&tmp_k, &tmp_1, &tmp_2, &tmp_3, out_k, out_1, out_2, out_3)
        };

        if n_tiles == 1 {
            let mut hist = [0u32; 256];
            for &k in src_k {
                hist[((k >> shift) & 0xFF) as usize] += 1;
            }
            let first_b = ((src_k[0] >> shift) & 0xFF) as usize;
            if hist[first_b] as usize == n {
                continue;
            }
            let mut pos = [0u32; 256];
            let mut acc = 0u32;
            for b in 0..256 {
                pos[b] = acc;
                acc += hist[b];
            }
            for i in 0..n {
                let b = ((src_k[i] >> shift) & 0xFF) as usize;
                let w = pos[b] as usize;
                pos[b] += 1;
                unsafe {
                    *dst_k.get_unchecked_mut(w) = *src_k.get_unchecked(i);
                    if has_v1 {
                        *dst_1.get_unchecked_mut(w) = *src_1.get_unchecked(i);
                    }
                    if has_v2 {
                        *dst_2.get_unchecked_mut(w) = *src_2.get_unchecked(i);
                    }
                    if has_v3 {
                        *dst_3.get_unchecked_mut(w) = *src_3.get_unchecked(i);
                    }
                }
            }
        } else {
            tile_hists.fill(0);
            let hist_ptr = SendMutPtr(tile_hists.as_mut_ptr());
            parallel_for(n_tiles, 1, |ts, te| {
                for t in ts..te {
                    let s = t * tile_size;
                    let e = (s + tile_size).min(n);
                    if s >= e {
                        continue;
                    }
                    let h =
                        unsafe { std::slice::from_raw_parts_mut(hist_ptr.ptr().add(t * 256), 256) };
                    for &k in &src_k[s..e] {
                        h[((k >> shift) & 0xFF) as usize] += 1;
                    }
                }
            });

            let first_b = ((src_k[0] >> shift) & 0xFF) as usize;
            let mut same_count = 0usize;
            for t in 0..n_tiles {
                same_count += tile_hists[t * 256 + first_b] as usize;
            }
            if same_count == n {
                continue;
            }

            let mut acc = 0u32;
            for b in 0..256 {
                for t in 0..n_tiles {
                    tile_offs[t * 256 + b] = acc;
                    acc += tile_hists[t * 256 + b];
                }
            }

            let dk_ptr = SendMutPtr(dst_k.as_mut_ptr());
            let d1_ptr = SendMutPtr(if has_v1 {
                dst_1.as_mut_ptr()
            } else {
                ptr::null_mut()
            });
            let d2_ptr = SendMutPtr(if has_v2 {
                dst_2.as_mut_ptr()
            } else {
                ptr::null_mut()
            });
            let d3_ptr = SendMutPtr(if has_v3 {
                dst_3.as_mut_ptr()
            } else {
                ptr::null_mut()
            });
            let offs_ref = &tile_offs;

            parallel_for(n_tiles, 1, |ts, te| {
                for t in ts..te {
                    let s = t * tile_size;
                    let e = (s + tile_size).min(n);
                    if s >= e {
                        continue;
                    }
                    let mut local_pos = [0u32; 256];
                    local_pos.copy_from_slice(&offs_ref[t * 256..(t + 1) * 256]);
                    for i in s..e {
                        let b = ((src_k[i] >> shift) & 0xFF) as usize;
                        let w = local_pos[b] as usize;
                        local_pos[b] += 1;
                        unsafe {
                            *dk_ptr.ptr().add(w) = *src_k.get_unchecked(i);
                            if has_v1 {
                                *d1_ptr.ptr().add(w) = *src_1.get_unchecked(i);
                            }
                            if has_v2 {
                                *d2_ptr.ptr().add(w) = *src_2.get_unchecked(i);
                            }
                            if has_v3 {
                                *d3_ptr.ptr().add(w) = *src_3.get_unchecked(i);
                            }
                        }
                    }
                }
            });
        }
        in_out = !in_out;
    }

    if !in_out {
        out_k.copy_from_slice(&tmp_k);
        if has_v1 {
            out_1.copy_from_slice(&tmp_1);
        }
        if has_v2 {
            out_2.copy_from_slice(&tmp_2);
        }
        if has_v3 {
            out_3.copy_from_slice(&tmp_3);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn radix_sort_u64_soa_into(
    keys_in: &[u64],
    vals1_in: &[u32],
    vals2_in: &[u32],
    vals3_in: &[i8],
    out_k: &mut [u64],
    out_1: &mut [u32],
    out_2: &mut [u32],
    out_3: &mut [i8],
) {
    let n = keys_in.len();
    if n == 0 {
        return;
    }
    out_k.copy_from_slice(keys_in);
    if vals1_in.len() == n && out_1.len() == n {
        out_1.copy_from_slice(vals1_in);
    }
    if vals2_in.len() == n && out_2.len() == n {
        out_2.copy_from_slice(vals2_in);
    }
    if vals3_in.len() == n && out_3.len() == n {
        out_3.copy_from_slice(vals3_in);
    }
    unsafe {
        radix_sort_u64_soa_in_place(out_k, out_1, out_2, out_3);
    }
}

#[inline]
pub fn radix_sort_u64_keys(keys: &mut [u64]) {
    if keys.len() < 4096 {
        keys.sort_unstable();
    } else {
        unsafe {
            radix_sort_u64_soa_in_place(keys, &mut [], &mut [], &mut []);
        }
    }
}

pub unsafe fn radix_sort_u64_into(
    keys_in: &[u64],
    vals1_in: &[u32],
    vals2_in: &[u32],
    out_k: &mut [u64],
    out_1: &mut [u32],
    out_2: &mut [u32],
) {
    unsafe {
        radix_sort_u64_soa_into(
            keys_in,
            vals1_in,
            vals2_in,
            &[],
            out_k,
            out_1,
            out_2,
            &mut [],
        );
    }
}

pub fn find_sorted_ranges_u64_into(
    queries: &[u64],
    sorted_targets: &[u64],
    out_starts: &mut [u32],
    out_ends: &mut [u32],
) {
    let n_q = queries.len();
    let t_len = sorted_targets.len();
    if n_q == 0 {
        return;
    }
    if t_len == 0 {
        out_starts.fill(0);
        out_ends.fill(0);
        return;
    }
    let s_ptr = SendMutPtr(out_starts.as_mut_ptr());
    let e_ptr = SendMutPtr(out_ends.as_mut_ptr());

    parallel_for(n_q, 4096, |qs, qe| {
        for i in qs..qe {
            let h = unsafe { *queries.get_unchecked(i) };
            let mut lo = 0usize;
            let mut hi = t_len;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if unsafe { *sorted_targets.get_unchecked(mid) } < h {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo < t_len && unsafe { *sorted_targets.get_unchecked(lo) } == h {
                let mut u_lo = lo + 1;
                let mut u_hi = t_len;
                if u_lo >= t_len || unsafe { *sorted_targets.get_unchecked(u_lo) } > h {
                    unsafe {
                        *s_ptr.ptr().add(i) = lo as u32;
                        *e_ptr.ptr().add(i) = u_lo as u32;
                    }
                    continue;
                }
                while u_lo < u_hi {
                    let mid = (u_lo + u_hi) >> 1;
                    if unsafe { *sorted_targets.get_unchecked(mid) } <= h {
                        u_lo = mid + 1;
                    } else {
                        u_hi = mid;
                    }
                }
                unsafe {
                    *s_ptr.ptr().add(i) = lo as u32;
                    *e_ptr.ptr().add(i) = u_lo as u32;
                }
            } else {
                unsafe {
                    *s_ptr.ptr().add(i) = lo as u32;
                    *e_ptr.ptr().add(i) = lo as u32;
                }
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_radix_sort_u64_i8(
    keys_ptr: *const u64,
    vals1_ptr: *const u32,
    vals2_ptr: *const u32,
    vals3_ptr: *const i8,
    n: usize,
    has_v2: u8,
    has_v3: u8,
    out_k_ptr: *mut u64,
    out_1_ptr: *mut u32,
    out_2_ptr: *mut u32,
    out_3_ptr: *mut i8,
) {
    if n == 0
        || keys_ptr.is_null()
        || vals1_ptr.is_null()
        || out_k_ptr.is_null()
        || out_1_ptr.is_null()
        || (has_v2 != 0 && (vals2_ptr.is_null() || out_2_ptr.is_null()))
        || (has_v3 != 0 && (vals3_ptr.is_null() || out_3_ptr.is_null()))
    {
        return;
    }
    let keys = unsafe { slice_or_empty(keys_ptr, n) };
    let vals1 = unsafe { slice_or_empty(vals1_ptr, n) };
    let v2_len = if has_v2 != 0 { n } else { 0 };
    let v3_len = if has_v3 != 0 { n } else { 0 };
    let vals2 = unsafe { slice_or_empty(vals2_ptr, v2_len) };
    let vals3 = unsafe { slice_or_empty(vals3_ptr, v3_len) };
    let out_k = unsafe { slice_mut_or_empty(out_k_ptr, n) };
    let out_1 = unsafe { slice_mut_or_empty(out_1_ptr, n) };
    let out_2 = unsafe { slice_mut_or_empty(out_2_ptr, v2_len) };
    let out_3 = unsafe { slice_mut_or_empty(out_3_ptr, v3_len) };
    unsafe {
        radix_sort_u64_soa_into(keys, vals1, vals2, vals3, out_k, out_1, out_2, out_3);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_find_sorted_ranges_u64(
    queries_ptr: *const u64,
    n_q: usize,
    sorted_targets_ptr: *const u64,
    n_t: usize,
    out_starts_ptr: *mut u32,
    out_ends_ptr: *mut u32,
) {
    if n_q == 0 || queries_ptr.is_null() || out_starts_ptr.is_null() || out_ends_ptr.is_null() {
        return;
    }
    let queries = unsafe { slice_or_empty(queries_ptr, n_q) };
    let targets = unsafe { slice_or_empty(sorted_targets_ptr, n_t) };
    let out_s = unsafe { slice_mut_or_empty(out_starts_ptr, n_q) };
    let out_e = unsafe { slice_mut_or_empty(out_ends_ptr, n_q) };
    find_sorted_ranges_u64_into(queries, targets, out_s, out_e);
}
