//! Sorted `u64` multiset inner product and Weisfeiler-Leman / multiset Gram matrix kernels.

use crate::soa::buf::{slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

// 1. Sorted `u64` Multiset Inner Product & Symmetric / Cross Gram Matrices -------------------------------------------

#[inline]
pub fn sorted_u64_multiset_dot(a: &[u64], b: &[u64]) -> f64 {
    let na = a.len();
    let nb = b.len();
    let mut i = 0usize;
    let mut j = 0usize;
    let mut dot = 0.0f64;
    while i < na && j < nb {
        let va = unsafe { *a.get_unchecked(i) };
        let vb = unsafe { *b.get_unchecked(j) };
        if va < vb {
            i += 1;
        } else if va > vb {
            j += 1;
        } else {
            let mut ca = 1usize;
            i += 1;
            while i < na && unsafe { *a.get_unchecked(i) } == va {
                ca += 1;
                i += 1;
            }
            let mut cb = 1usize;
            j += 1;
            while j < nb && unsafe { *b.get_unchecked(j) } == vb {
                cb += 1;
                j += 1;
            }
            dot += (ca * cb) as f64;
        }
    }
    dot
}

#[inline]
pub fn sorted_u64_multiset_self_dot(a: &[u64]) -> f64 {
    let n = a.len();
    let mut i = 0usize;
    let mut dot = 0.0f64;
    while i < n {
        let v = unsafe { *a.get_unchecked(i) };
        let mut c = 1usize;
        i += 1;
        while i < n && unsafe { *a.get_unchecked(i) } == v {
            c += 1;
            i += 1;
        }
        dot += (c * c) as f64;
    }
    dot
}

#[inline(always)]
pub(super) fn ragged_u64_span<'a>(
    hashes: &'a [u64],
    offsets: &[i32],
    lengths: &[i32],
    idx: usize,
) -> &'a [u64] {
    let s = offsets[idx].max(0) as usize;
    let ln = lengths[idx].max(0) as usize;
    let e = s.saturating_add(ln).min(hashes.len());
    if s < e { &hashes[s..e] } else { &[] }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_u64_multiset_gram_sym(
    hashes_ptr: *const u64,
    total_h: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_items: usize,
    normalize: u8,
    out_ptr: *mut f64,
) {
    if n_items == 0 || out_ptr.is_null() {
        return;
    }
    let hashes = unsafe { slice_or_empty(hashes_ptr, total_h) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_items) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_items) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n_items * n_items) };
    out.fill(0.0);

    let mut self_dots = vec![0.0f64; n_items];
    let p_sd = SendMutPtr(self_dots.as_mut_ptr());
    parallel_for(n_items, 16, |is, ie| {
        for i in is..ie {
            let hi = ragged_u64_span(hashes, offsets, lengths, i);
            unsafe {
                *p_sd.ptr().add(i) = sorted_u64_multiset_self_dot(hi);
            }
        }
    });

    let p_out = SendMutPtr(out.as_mut_ptr());
    if normalize != 0 {
        let mut inv_sqrt = vec![0.0f64; n_items];
        for i in 0..n_items {
            if self_dots[i] > 0.0 {
                inv_sqrt[i] = 1.0 / self_dots[i].sqrt();
            }
        }
        parallel_for(n_items, 4, |is, ie| {
            for i in is..ie {
                let ii = inv_sqrt[i];
                if ii == 0.0 {
                    continue;
                }
                unsafe {
                    *p_out.ptr().add(i * n_items + i) = 1.0;
                }
                let hi = ragged_u64_span(hashes, offsets, lengths, i);
                for j in (i + 1)..n_items {
                    let jj = inv_sqrt[j];
                    if jj == 0.0 {
                        continue;
                    }
                    let hj = ragged_u64_span(hashes, offsets, lengths, j);
                    let val = (sorted_u64_multiset_dot(hi, hj) * ii * jj).min(1.0);
                    unsafe {
                        *p_out.ptr().add(i * n_items + j) = val;
                        *p_out.ptr().add(j * n_items + i) = val;
                    }
                }
            }
        });
    } else {
        parallel_for(n_items, 4, |is, ie| {
            for i in is..ie {
                unsafe {
                    *p_out.ptr().add(i * n_items + i) = self_dots[i];
                }
                let hi = ragged_u64_span(hashes, offsets, lengths, i);
                if hi.is_empty() {
                    continue;
                }
                for j in (i + 1)..n_items {
                    let hj = ragged_u64_span(hashes, offsets, lengths, j);
                    if hj.is_empty() {
                        continue;
                    }
                    let val = sorted_u64_multiset_dot(hi, hj);
                    unsafe {
                        *p_out.ptr().add(i * n_items + j) = val;
                        *p_out.ptr().add(j * n_items + i) = val;
                    }
                }
            }
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_u64_multiset_gram_cross(
    hx_ptr: *const u64,
    hx_len: usize,
    ox_ptr: *const i32,
    lx_ptr: *const i32,
    nx: usize,
    hy_ptr: *const u64,
    hy_len: usize,
    oy_ptr: *const i32,
    ly_ptr: *const i32,
    ny: usize,
    normalize: u8,
    out_ptr: *mut f64,
) {
    if nx == 0 || ny == 0 || out_ptr.is_null() {
        return;
    }
    let hx = unsafe { slice_or_empty(hx_ptr, hx_len) };
    let ox = unsafe { slice_or_empty(ox_ptr, nx) };
    let lx = unsafe { slice_or_empty(lx_ptr, nx) };
    let hy = unsafe { slice_or_empty(hy_ptr, hy_len) };
    let oy = unsafe { slice_or_empty(oy_ptr, ny) };
    let ly = unsafe { slice_or_empty(ly_ptr, ny) };
    let out = unsafe { slice_mut_or_empty(out_ptr, nx * ny) };
    out.fill(0.0);
    let p_out = SendMutPtr(out.as_mut_ptr());

    if normalize != 0 {
        let mut inv_x = vec![0.0f64; nx];
        let mut inv_y = vec![0.0f64; ny];
        for i in 0..nx {
            let d = sorted_u64_multiset_self_dot(ragged_u64_span(hx, ox, lx, i));
            if d > 0.0 {
                inv_x[i] = 1.0 / d.sqrt();
            }
        }
        for j in 0..ny {
            let d = sorted_u64_multiset_self_dot(ragged_u64_span(hy, oy, ly, j));
            if d > 0.0 {
                inv_y[j] = 1.0 / d.sqrt();
            }
        }
        parallel_for(nx, 4, |is, ie| {
            for i in is..ie {
                let ix = inv_x[i];
                if ix == 0.0 {
                    continue;
                }
                let hi = ragged_u64_span(hx, ox, lx, i);
                let row_out =
                    unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(i * ny), ny) };
                for j in 0..ny {
                    let iy = inv_y[j];
                    if iy == 0.0 {
                        continue;
                    }
                    let hj = ragged_u64_span(hy, oy, ly, j);
                    row_out[j] = (sorted_u64_multiset_dot(hi, hj) * ix * iy).min(1.0);
                }
            }
        });
    } else {
        parallel_for(nx, 4, |is, ie| {
            for i in is..ie {
                let hi = ragged_u64_span(hx, ox, lx, i);
                if hi.is_empty() {
                    continue;
                }
                let row_out =
                    unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(i * ny), ny) };
                for j in 0..ny {
                    let hj = ragged_u64_span(hy, oy, ly, j);
                    if !hj.is_empty() {
                        row_out[j] = sorted_u64_multiset_dot(hi, hj);
                    }
                }
            }
        });
    }
}
