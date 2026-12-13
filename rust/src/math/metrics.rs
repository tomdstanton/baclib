//! Label compaction, dense Gram/Hilbert/L1 distance kernels, and exact 1D midrank assignment.

use crate::math::stats::fdr_adjust_row_with_scale;
use crate::soa::buf::{slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_for_init};

// Scalar & Dense Row Normalizations -----------------------------------------------------------------------------------

#[inline(always)]
pub fn logaddexp_f64(a: f64, b: f64) -> f64 {
    if a == b && a <= -1e290 {
        return -1e300;
    }
    if a > b {
        let diff = b - a;
        if diff > -700.0 {
            a + diff.exp().ln_1p()
        } else {
            a
        }
    } else {
        let diff = a - b;
        if diff > -700.0 {
            b + diff.exp().ln_1p()
        } else {
            b
        }
    }
}

/// Remap arbitrary signed integer labels to contiguous `0..k` IDs in first-appearance order.
pub fn compact_labels_core(labels: &[i32]) -> (Vec<i32>, usize) {
    let n = labels.len();
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut min_l = labels[0];
    let mut max_l = labels[0];
    for &v in &labels[1..] {
        if v < min_l {
            min_l = v;
        }
        if v > max_l {
            max_l = v;
        }
    }
    let span = (i64::from(max_l) - i64::from(min_l) + 1) as usize;
    let mut out = vec![0i32; n];
    if span <= 4 * n + 256 {
        let mut remap = vec![-1i32; span];
        let mut next_id = 0i32;
        for (i, &old_v) in labels.iter().enumerate() {
            let idx = (i64::from(old_v) - i64::from(min_l)) as usize;
            let mut cid = remap[idx];
            if cid < 0 {
                cid = next_id;
                remap[idx] = cid;
                next_id += 1;
            }
            out[i] = cid;
        }
        (out, next_id as usize)
    } else {
        let mut remap = std::collections::HashMap::with_capacity(n);
        let mut next_id = 0i32;
        for (i, &old_v) in labels.iter().enumerate() {
            let cid = *remap.entry(old_v).or_insert_with(|| {
                let c = next_id;
                next_id += 1;
                c
            });
            out[i] = cid;
        }
        (out, next_id as usize)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_compact_labels(
    labels_ptr: *const i32,
    n: usize,
    out_ptr: *mut i32,
) -> usize {
    if n == 0 || labels_ptr.is_null() || out_ptr.is_null() {
        return 0;
    }
    let labels = unsafe { slice_or_empty(labels_ptr, n) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n) };
    let (compacted, k) = compact_labels_core(labels);
    out.copy_from_slice(&compacted);
    k
}

// Gram Normalizations, RKHS Metrics, L1 Distances, Multiset Dot & Exact Ranking ---------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_normalize_symmetric_gram(
    k_ptr: *const f64,
    n: usize,
    out_ptr: *mut f64,
) {
    let out = unsafe { slice_mut_or_empty(out_ptr, n * n) };
    out.fill(0.0);
    if n == 0 {
        return;
    }
    let k_mat = unsafe { slice_or_empty(k_ptr, n * n) };
    let mut inv_sqrt = vec![0.0f64; n];
    for i in 0..n {
        let d_ii = k_mat[i * n + i];
        if d_ii > 0.0 {
            inv_sqrt[i] = 1.0 / d_ii.sqrt();
        }
    }
    let p_out = SendMutPtr(out.as_mut_ptr());
    parallel_for(n, 16, |s, e| {
        for i in s..e {
            let ii = inv_sqrt[i];
            if ii == 0.0 {
                continue;
            }
            unsafe {
                *p_out.ptr().add(i * n + i) = 1.0;
            }
            for j in (i + 1)..n {
                let mut val = k_mat[i * n + j] * ii * inv_sqrt[j];
                if val > 1.0 {
                    val = 1.0;
                }
                unsafe {
                    *p_out.ptr().add(i * n + j) = val;
                    *p_out.ptr().add(j * n + i) = val;
                }
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_normalize_cross_gram(
    k_ptr: *const f64,
    nx: usize,
    ny: usize,
    dx_ptr: *const f64,
    dy_ptr: *const f64,
    out_ptr: *mut f64,
) {
    let out = unsafe { slice_mut_or_empty(out_ptr, nx * ny) };
    out.fill(0.0);
    if nx == 0 || ny == 0 {
        return;
    }
    let k_xy = unsafe { slice_or_empty(k_ptr, nx * ny) };
    let dx = unsafe { slice_or_empty(dx_ptr, nx) };
    let dy = unsafe { slice_or_empty(dy_ptr, ny) };
    let inv_x: Vec<f64> = dx
        .iter()
        .map(|&v| if v > 0.0 { 1.0 / v.sqrt() } else { 0.0 })
        .collect();
    let inv_y: Vec<f64> = dy
        .iter()
        .map(|&v| if v > 0.0 { 1.0 / v.sqrt() } else { 0.0 })
        .collect();
    let p_out = SendMutPtr(out.as_mut_ptr());
    parallel_for(nx, 16, |s, e| {
        for i in s..e {
            let ix = inv_x[i];
            if ix == 0.0 {
                continue;
            }
            let src = &k_xy[i * ny..(i + 1) * ny];
            let dst = unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(i * ny), ny) };
            for j in 0..ny {
                let mut val = src[j] * ix * inv_y[j];
                if val > 1.0 {
                    val = 1.0;
                }
                dst[j] = val;
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gram_to_hilbert_distance(
    k_ptr: *const f64,
    nx: usize,
    ny: usize,
    dx_ptr: *const f64,
    dy_ptr: *const f64,
    out_ptr: *mut f64,
) {
    if nx == 0 || ny == 0 || out_ptr.is_null() {
        return;
    }
    let out = unsafe { slice_mut_or_empty(out_ptr, nx * ny) };
    let k_xy = unsafe { slice_or_empty(k_ptr, nx * ny) };
    let dx = unsafe { slice_or_empty(dx_ptr, nx) };
    let dy = unsafe { slice_or_empty(dy_ptr, ny) };
    let p_out = SendMutPtr(out.as_mut_ptr());
    parallel_for(nx, 16, |s, e| {
        for i in s..e {
            let d_x = dx[i];
            let src = &k_xy[i * ny..(i + 1) * ny];
            let dst = unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(i * ny), ny) };
            for j in 0..ny {
                let sq = d_x + dy[j] - 2.0 * src[j];
                dst[j] = if sq > 0.0 { sq.sqrt() } else { 0.0 };
            }
        }
    });
}

#[inline(always)]
fn l1_row_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let d = a.len();
    let mut k = 0usize;
    while k + 4 <= d {
        s0 += (a[k] - b[k]).abs();
        s1 += (a[k + 1] - b[k + 1]).abs();
        s2 += (a[k + 2] - b[k + 2]).abs();
        s3 += (a[k + 3] - b[k + 3]).abs();
        k += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while k < d {
        s += (a[k] - b[k]).abs();
        k += 1;
    }
    s
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_l1_distance_symmetric(
    x_ptr: *const f64,
    n: usize,
    d: usize,
    out_ptr: *mut f64,
) {
    let out = unsafe { slice_mut_or_empty(out_ptr, n * n) };
    out.fill(0.0);
    if n <= 1 || d == 0 {
        return;
    }
    let x = unsafe { slice_or_empty(x_ptr, n * d) };
    let p_out = SendMutPtr(out.as_mut_ptr());
    parallel_for(n, 8, |s, e| {
        for i in s..e {
            let xi = &x[i * d..(i + 1) * d];
            for j in (i + 1)..n {
                let dist = l1_row_dist(xi, &x[j * d..(j + 1) * d]);
                unsafe {
                    *p_out.ptr().add(i * n + j) = dist;
                    *p_out.ptr().add(j * n + i) = dist;
                }
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_l1_distance_cross(
    x_ptr: *const f64,
    nx: usize,
    y_ptr: *const f64,
    ny: usize,
    d: usize,
    out_ptr: *mut f64,
) {
    let out = unsafe { slice_mut_or_empty(out_ptr, nx * ny) };
    if nx == 0 || ny == 0 {
        return;
    }
    if d == 0 {
        out.fill(0.0);
        return;
    }
    let x = unsafe { slice_or_empty(x_ptr, nx * d) };
    let y = unsafe { slice_or_empty(y_ptr, ny * d) };
    let p_out = SendMutPtr(out.as_mut_ptr());
    parallel_for(nx, 8, |s, e| {
        for i in s..e {
            let xi = &x[i * d..(i + 1) * d];
            let dst = unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(i * ny), ny) };
            for j in 0..ny {
                dst[j] = l1_row_dist(xi, &y[j * d..(j + 1) * d]);
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_sorted_multiset_dot(
    a_ptr: *const u64,
    na: usize,
    b_ptr: *const u64,
    nb: usize,
) -> f64 {
    let a = unsafe { slice_or_empty(a_ptr, na) };
    let b = unsafe { slice_or_empty(b_ptr, nb) };
    crate::hash::sorted_u64_multiset_dot(a, b)
}

pub fn exact_rank_1d_core(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut ranks = vec![0.0f64; n];
    if n == 0 {
        return ranks;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        let val = x[order[i]];
        while j < n && (x[order[j]] - val).abs() <= 1e-15 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_exact_rank_1d(x_ptr: *const f64, n: usize, out_ptr: *mut f64) {
    if n == 0 || x_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let x = unsafe { slice_or_empty(x_ptr, n) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n) };
    let ranks = exact_rank_1d_core(x);
    out.copy_from_slice(&ranks);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fdr_adjust_batch(
    ps_ptr: *const f64,
    n_rows: usize,
    m: usize,
    method: u8,
    out_ptr: *mut f64,
) {
    if n_rows == 0 || m == 0 || ps_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let Some(total) = n_rows.checked_mul(m) else {
        return;
    };
    let ps_all = unsafe { slice_or_empty(ps_ptr, total) };
    let out_all = unsafe { slice_mut_or_empty(out_ptr, total) };
    let c_m = if method != 0 {
        let mut h = 0.0f64;
        for k in 1..=m {
            h += 1.0 / (k as f64);
        }
        h
    } else {
        1.0
    };
    let scale = (m as f64) * c_m;
    let p_out = SendMutPtr(out_all.as_mut_ptr());

    parallel_for_init(
        n_rows,
        8,
        || Vec::with_capacity(m),
        |order, rs, re| {
            for r in rs..re {
                let row_in = &ps_all[r * m..(r + 1) * m];
                let row_out = unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(r * m), m) };
                fdr_adjust_row_with_scale(row_in, scale, order, row_out);
            }
        },
    );
}
