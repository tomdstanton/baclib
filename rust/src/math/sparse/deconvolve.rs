//! SQUAREM-accelerated sparse mixture EM deconvolution (`CSRMatrix.em_deconvolve`).

use crate::soa::buf::{slice_mut_or_empty, slice_or_empty};

#[inline]
fn em_step_and_ll(
    active_rows: &[usize],
    active_y: &[f64],
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    col_weights: Option<&[f64]>,
    prior_minus_1: f64,
    pi: &[f64],
    pi_next: &mut [f64],
    assigned_out: &mut [f64],
) -> f64 {
    assigned_out.fill(0.0);
    let mut ll = 0.0f64;
    for (r_pos, &row) in active_rows.iter().enumerate() {
        let y = unsafe { *active_y.get_unchecked(r_pos) };
        let s = unsafe { *ip.get_unchecked(row) } as usize;
        let e = unsafe { *ip.get_unchecked(row + 1) } as usize;
        let mut denom = 0.0f64;
        for idx in s..e {
            let c = unsafe { *ix.get_unchecked(idx) } as usize;
            let a = unsafe { *vl.get_unchecked(idx) };
            let cw = if let Some(w) = col_weights { w[c] } else { 1.0 };
            denom += a * cw * unsafe { *pi.get_unchecked(c) };
        }
        if denom > 1e-300 {
            ll += y * denom.ln();
            let scale = y / denom;
            for idx in s..e {
                let c = unsafe { *ix.get_unchecked(idx) } as usize;
                let a = unsafe { *vl.get_unchecked(idx) };
                let cw = if let Some(w) = col_weights { w[c] } else { 1.0 };
                unsafe {
                    *assigned_out.get_unchecked_mut(c) += scale * a * cw * *pi.get_unchecked(c);
                }
            }
        }
    }

    let mut sum_post = 0.0f64;
    for c in 0..pi.len() {
        let v = (assigned_out[c] + prior_minus_1).max(0.0);
        pi_next[c] = v;
        sum_post += v;
    }
    if sum_post > 0.0 {
        let inv = 1.0 / sum_post;
        for v in pi_next.iter_mut() {
            *v *= inv;
        }
    } else if !pi_next.is_empty() {
        let u = 1.0 / (pi_next.len() as f64);
        pi_next.fill(u);
    }
    if prior_minus_1 != 0.0 {
        for &p in pi {
            if p > 1e-300 {
                ll += prior_minus_1 * p.ln();
            }
        }
    }
    ll
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_em_deconvolve(
    n_rows: usize,
    n_cols: usize,
    ip_ptr: *const i32,
    ix_ptr: *const i32,
    vl_ptr: *const f64,
    counts_ptr: *const f64,
    col_weights_ptr: *const f64,
    has_col_weights: u8,
    prior: f64,
    max_iter: usize,
    tol: f64,
    min_weight: f64,
    out_pi_ptr: *mut f64,
    out_counts_ptr: *mut f64,
) -> usize {
    if n_cols == 0 || out_pi_ptr.is_null() || out_counts_ptr.is_null() {
        return 0;
    }
    let out_pi = unsafe { slice_mut_or_empty(out_pi_ptr, n_cols) };
    let out_cnt = unsafe { slice_mut_or_empty(out_counts_ptr, n_cols) };
    out_pi.fill(0.0);
    out_cnt.fill(0.0);
    if n_rows == 0 {
        return 0;
    }

    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = ip[n_rows].max(0) as usize;
    let ix = unsafe { slice_or_empty(ix_ptr, nnz) };
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };
    let counts = unsafe { slice_or_empty(counts_ptr, n_rows) };
    let col_w = if has_col_weights != 0 && !col_weights_ptr.is_null() {
        Some(unsafe { slice_or_empty(col_weights_ptr, n_cols) })
    } else {
        None
    };

    // Compact to rows with strictly positive observed count and at least one positive matrix entry
    let mut active_rows = Vec::new();
    let mut active_y = Vec::new();
    let mut active_col_mask = vec![false; n_cols];
    for r in 0..n_rows {
        let y = counts[r];
        if y <= 0.0 {
            continue;
        }
        let s = ip[r].max(0) as usize;
        let e = ip[r + 1].max(0) as usize;
        let mut any_pos = false;
        for idx in s..e {
            let c = ix[idx] as usize;
            let cw = if let Some(w) = col_w { w[c] } else { 1.0 };
            if c < n_cols && vl[idx] * cw > 0.0 {
                any_pos = true;
                active_col_mask[c] = true;
            }
        }
        if any_pos {
            active_rows.push(r);
            active_y.push(y);
        }
    }
    if active_rows.is_empty() {
        return 0;
    }

    let n_active_cols = active_col_mask.iter().filter(|&&b| b).count();
    if n_active_cols == 0 {
        return 0;
    }
    let init_val = 1.0 / (n_active_cols as f64);
    let mut pi0 = vec![0.0f64; n_cols];
    for c in 0..n_cols {
        if active_col_mask[c] {
            pi0[c] = init_val;
        }
    }

    let prior_m1 = (prior.max(0.0)) - 1.0;
    let mut pi1 = vec![0.0f64; n_cols];
    let mut pi2 = vec![0.0f64; n_cols];
    let mut pi_prop = vec![0.0f64; n_cols];
    let mut pi_stab = vec![0.0f64; n_cols];
    let mut assigned = vec![0.0f64; n_cols];

    let max_it = max_iter.max(1);
    let mut iters_used = 0usize;

    while iters_used < max_it {
        let _ll0 = em_step_and_ll(
            &active_rows,
            &active_y,
            ip,
            ix,
            vl,
            col_w,
            prior_m1,
            &pi0,
            &mut pi1,
            &mut assigned,
        );
        iters_used += 1;

        let mut max_diff = 0.0f64;
        for c in 0..n_cols {
            let d = (pi1[c] - pi0[c]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        if max_diff <= tol || iters_used >= max_it {
            pi0.copy_from_slice(&pi1);
            break;
        }

        let ll1 = em_step_and_ll(
            &active_rows,
            &active_y,
            ip,
            ix,
            vl,
            col_w,
            prior_m1,
            &pi1,
            &mut pi2,
            &mut assigned,
        );
        iters_used += 1;

        // SQUAREM step length alpha = -||r||_2 / ||v||_2
        let mut r_norm_sq = 0.0f64;
        let mut v_norm_sq = 0.0f64;
        for c in 0..n_cols {
            let r_c = pi1[c] - pi0[c];
            let v_c = (pi2[c] - pi1[c]) - r_c;
            r_norm_sq += r_c * r_c;
            v_norm_sq += v_c * v_c;
        }
        if r_norm_sq.sqrt() <= tol {
            pi0.copy_from_slice(&pi2);
            break;
        }

        if v_norm_sq > 1e-30 && iters_used < max_it {
            let step = -(r_norm_sq / v_norm_sq).sqrt().max(1.0);
            let mut prop_sum = 0.0f64;
            for c in 0..n_cols {
                if !active_col_mask[c] {
                    pi_prop[c] = 0.0;
                    continue;
                }
                let r_c = pi1[c] - pi0[c];
                let v_c = (pi2[c] - pi1[c]) - r_c;
                let cand = (pi0[c] - 2.0 * step * r_c + step * step * v_c).max(0.0);
                pi_prop[c] = cand;
                prop_sum += cand;
            }
            if prop_sum > 0.0 {
                let inv = 1.0 / prop_sum;
                for v in pi_prop.iter_mut() {
                    *v *= inv;
                }
                let ll_prop = em_step_and_ll(
                    &active_rows,
                    &active_y,
                    ip,
                    ix,
                    vl,
                    col_w,
                    prior_m1,
                    &pi_prop,
                    &mut pi_stab,
                    &mut assigned,
                );
                iters_used += 1;
                if ll_prop >= ll1 - 1e-9 {
                    let mut diff2 = 0.0f64;
                    for c in 0..n_cols {
                        diff2 = diff2.max((pi_stab[c] - pi_prop[c]).abs());
                    }
                    pi0.copy_from_slice(&pi_stab);
                    if diff2 <= tol {
                        break;
                    }
                    continue;
                }
            }
        }
        pi0.copy_from_slice(&pi2);
    }

    // Optional sparsity threshold pruning + 1 final polishing E-step for exact assigned counts
    if min_weight > 0.0 {
        let mut pruned_any = false;
        let mut kept_sum = 0.0f64;
        for p in pi0.iter_mut() {
            if *p > 0.0 && *p < min_weight {
                *p = 0.0;
                pruned_any = true;
            } else {
                kept_sum += *p;
            }
        }
        if pruned_any && kept_sum > 0.0 {
            let inv = 1.0 / kept_sum;
            for p in pi0.iter_mut() {
                *p *= inv;
            }
            let _ = em_step_and_ll(
                &active_rows,
                &active_y,
                ip,
                ix,
                vl,
                col_w,
                0.0,
                &pi0,
                &mut pi1,
                &mut assigned,
            );
            pi0.copy_from_slice(&pi1);
        }
    }

    let _ = em_step_and_ll(
        &active_rows,
        &active_y,
        ip,
        ix,
        vl,
        col_w,
        0.0,
        &pi0,
        &mut pi1,
        &mut assigned,
    );
    out_pi.copy_from_slice(&pi0);
    out_cnt.copy_from_slice(&assigned);
    iters_used
}
