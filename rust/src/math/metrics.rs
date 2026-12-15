//! Label compaction, exact 1D midrank assignment, and batched BH/BY false discovery control.

use crate::math::stats::fdr_adjust_row_with_scale;
use crate::soa::buf::{slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for_init};

/// Remap arbitrary signed integer labels to contiguous `0..k` IDs in first-appearance order.
pub(crate) fn compact_labels_core(labels: &[i32]) -> (Vec<i32>, usize) {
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

pub(crate) fn exact_rank_1d_core(x: &[f64]) -> Vec<f64> {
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
