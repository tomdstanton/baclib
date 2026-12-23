//! SQUAREM-accelerated sparse mixture EM deconvolution (`CSRMatrix.em_deconvolve`)
//! with unique/exclusive support counts and backward LLR / BIC component pruning.

use crate::soa::buf::{BlCsrView, slice_mut_or_empty, slice_or_empty};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlDeconvolveStats {
    pub iters: usize,
    pub n_active: usize,
    pub log_likelihood: f64,
}

impl BlDeconvolveStats {
    const fn empty() -> Self {
        Self {
            iters: 0,
            n_active: 0,
            log_likelihood: 0.0,
        }
    }
}

struct SquaremScratch {
    pi1: Vec<f64>,
    pi2: Vec<f64>,
    pi_prop: Vec<f64>,
    pi_stab: Vec<f64>,
    assigned: Vec<f64>,
}

impl SquaremScratch {
    fn new(n_cols: usize) -> Self {
        Self {
            pi1: vec![0.0; n_cols],
            pi2: vec![0.0; n_cols],
            pi_prop: vec![0.0; n_cols],
            pi_stab: vec![0.0; n_cols],
            assigned: vec![0.0; n_cols],
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn em_step_and_ll(
    active_rows: &[usize],
    active_y: &[f64],
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    col_weights: Option<&[f64]>,
    active_col_mask: &[bool],
    prior_minus_1: f64,
    pi: &[f64],
    pi_next: &mut [f64],
    assigned_out: &mut [f64],
) -> f64 {
    assigned_out.fill(0.0);
    let mut ll = 0.0f64;
    let mut total_denom = 0.0f64;
    let mut total_y = 0.0f64;
    let mut unexplained = false;
    for (r_pos, &row) in active_rows.iter().enumerate() {
        let y = unsafe { *active_y.get_unchecked(r_pos) };
        let s = unsafe { *ip.get_unchecked(row) } as usize;
        let e = unsafe { *ip.get_unchecked(row + 1) } as usize;
        let mut denom = 0.0f64;
        for idx in s..e {
            let c = unsafe { *ix.get_unchecked(idx) } as usize;
            if c >= active_col_mask.len() || !unsafe { *active_col_mask.get_unchecked(c) } {
                continue;
            }
            let a = unsafe { *vl.get_unchecked(idx) };
            let cw = if let Some(w) = col_weights { w[c] } else { 1.0 };
            denom += a * cw * unsafe { *pi.get_unchecked(c) };
        }
        if denom > 1e-300 {
            ll += y * denom.ln();
            total_denom += denom;
            total_y += y;
            let scale = y / denom;
            for idx in s..e {
                let c = unsafe { *ix.get_unchecked(idx) } as usize;
                if c >= active_col_mask.len() || !unsafe { *active_col_mask.get_unchecked(c) } {
                    continue;
                }
                let a = unsafe { *vl.get_unchecked(idx) };
                let cw = if let Some(w) = col_weights { w[c] } else { 1.0 };
                unsafe {
                    *assigned_out.get_unchecked_mut(c) += scale * a * cw * *pi.get_unchecked(c);
                }
            }
        } else {
            unexplained = true;
        }
    }

    let mut sum_post = 0.0f64;
    let mut n_act = 0usize;
    for c in 0..pi.len() {
        if !active_col_mask[c] {
            pi_next[c] = 0.0;
            continue;
        }
        n_act += 1;
        let v = (assigned_out[c] + prior_minus_1).max(0.0);
        pi_next[c] = v;
        sum_post += v;
    }
    if sum_post > 0.0 {
        let inv = 1.0 / sum_post;
        for c in 0..pi.len() {
            if active_col_mask[c] {
                pi_next[c] *= inv;
            }
        }
    } else if n_act > 0 {
        let u = 1.0 / (n_act as f64);
        for c in 0..pi.len() {
            if active_col_mask[c] {
                pi_next[c] = u;
            }
        }
    }
    if unexplained {
        return f64::NEG_INFINITY;
    }
    if total_denom > 1e-300 && total_y > 0.0 {
        ll -= total_y * total_denom.ln();
    }
    if prior_minus_1 != 0.0 {
        for c in 0..pi.len() {
            if active_col_mask[c] && pi[c] > 1e-300 {
                ll += prior_minus_1 * pi[c].ln();
            }
        }
    }
    ll
}

#[allow(clippy::too_many_arguments)]
fn solve_squarem(
    active_rows: &[usize],
    active_y: &[f64],
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    col_w: Option<&[f64]>,
    active_col_mask: &[bool],
    prior_m1: f64,
    max_it: usize,
    tol: f64,
    pi0: &mut [f64],
    sc: &mut SquaremScratch,
) -> usize {
    let n_cols = pi0.len();
    let mut iters_used = 0usize;

    while iters_used < max_it {
        let _ll0 = em_step_and_ll(
            active_rows,
            active_y,
            ip,
            ix,
            vl,
            col_w,
            active_col_mask,
            prior_m1,
            pi0,
            &mut sc.pi1,
            &mut sc.assigned,
        );
        iters_used += 1;

        let mut max_diff = 0.0f64;
        for c in 0..n_cols {
            let d = (sc.pi1[c] - pi0[c]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        if max_diff <= tol || iters_used >= max_it {
            pi0.copy_from_slice(&sc.pi1);
            break;
        }

        let ll1 = em_step_and_ll(
            active_rows,
            active_y,
            ip,
            ix,
            vl,
            col_w,
            active_col_mask,
            prior_m1,
            &sc.pi1,
            &mut sc.pi2,
            &mut sc.assigned,
        );
        iters_used += 1;

        let mut r_norm_sq = 0.0f64;
        let mut v_norm_sq = 0.0f64;
        for c in 0..n_cols {
            let r_c = sc.pi1[c] - pi0[c];
            let v_c = (sc.pi2[c] - sc.pi1[c]) - r_c;
            r_norm_sq += r_c * r_c;
            v_norm_sq += v_c * v_c;
        }
        if r_norm_sq.sqrt() <= tol {
            pi0.copy_from_slice(&sc.pi2);
            break;
        }

        if v_norm_sq > 1e-30 && iters_used < max_it {
            let step = -(r_norm_sq / v_norm_sq).sqrt().max(1.0);
            let mut prop_sum = 0.0f64;
            for c in 0..n_cols {
                if !active_col_mask[c] {
                    sc.pi_prop[c] = 0.0;
                    continue;
                }
                let r_c = sc.pi1[c] - pi0[c];
                let v_c = (sc.pi2[c] - sc.pi1[c]) - r_c;
                let cand = (pi0[c] - 2.0 * step * r_c + step * step * v_c).max(0.0);
                sc.pi_prop[c] = cand;
                prop_sum += cand;
            }
            if prop_sum > 0.0 {
                let inv = 1.0 / prop_sum;
                for v in sc.pi_prop.iter_mut() {
                    *v *= inv;
                }
                let ll_prop = em_step_and_ll(
                    active_rows,
                    active_y,
                    ip,
                    ix,
                    vl,
                    col_w,
                    active_col_mask,
                    prior_m1,
                    &sc.pi_prop,
                    &mut sc.pi_stab,
                    &mut sc.assigned,
                );
                iters_used += 1;
                if ll_prop.is_finite() && ll_prop >= ll1 - 1e-9 {
                    let mut diff2 = 0.0f64;
                    for c in 0..n_cols {
                        diff2 = diff2.max((sc.pi_stab[c] - sc.pi_prop[c]).abs());
                    }
                    pi0.copy_from_slice(&sc.pi_stab);
                    if diff2 <= tol {
                        break;
                    }
                    continue;
                }
            }
        }
        pi0.copy_from_slice(&sc.pi2);
    }

    iters_used
}

#[allow(clippy::too_many_arguments)]
fn compute_exclusive_counts(
    active_rows: &[usize],
    active_y: &[f64],
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    col_w: Option<&[f64]>,
    mask: &[bool],
    out_excl: &mut [f64],
) {
    out_excl.fill(0.0);
    let n_cols = mask.len();
    for (r_pos, &row) in active_rows.iter().enumerate() {
        let s = ip[row].max(0) as usize;
        let e = ip[row + 1].max(0) as usize;
        let mut sole_col: Option<usize> = None;
        let mut count_hit = 0usize;
        for idx in s..e {
            let c = ix[idx] as usize;
            if c >= n_cols || !mask[c] {
                continue;
            }
            let cw = if let Some(w) = col_w { w[c] } else { 1.0 };
            if vl[idx] * cw > 0.0 {
                count_hit += 1;
                if count_hit == 1 {
                    sole_col = Some(c);
                } else {
                    break;
                }
            }
        }
        if count_hit == 1
            && let Some(c) = sole_col
        {
            out_excl[c] += active_y[r_pos];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_em_deconvolve(
    a: BlCsrView,
    counts_ptr: *const f64,
    col_weights_ptr: *const f64,
    prior: f64,
    max_iter: usize,
    tol: f64,
    min_weight: f64,
    min_llr: f64,
    bic_prune: u8,
    out_pi_ptr: *mut f64,
    out_assigned_ptr: *mut f64,
    out_unique_ptr: *mut f64,
    out_exclusive_ptr: *mut f64,
) -> BlDeconvolveStats {
    let (n_rows, n_cols) = (a.n_rows, a.n_cols);
    if n_cols == 0
        || out_pi_ptr.is_null()
        || out_assigned_ptr.is_null()
        || out_unique_ptr.is_null()
        || out_exclusive_ptr.is_null()
    {
        return BlDeconvolveStats::empty();
    }
    let out_pi = unsafe { slice_mut_or_empty(out_pi_ptr, n_cols) };
    let out_cnt = unsafe { slice_mut_or_empty(out_assigned_ptr, n_cols) };
    let out_uniq = unsafe { slice_mut_or_empty(out_unique_ptr, n_cols) };
    let out_excl = unsafe { slice_mut_or_empty(out_exclusive_ptr, n_cols) };
    out_pi.fill(0.0);
    out_cnt.fill(0.0);
    out_uniq.fill(0.0);
    out_excl.fill(0.0);
    if n_rows == 0 {
        return BlDeconvolveStats::empty();
    }

    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let counts = unsafe { slice_or_empty(counts_ptr, n_rows) };
    let col_w = if !col_weights_ptr.is_null() {
        Some(unsafe { slice_or_empty(col_weights_ptr, n_cols) })
    } else {
        None
    };

    let mut active_rows = Vec::new();
    let mut active_y = Vec::new();
    let mut active_col_mask = vec![false; n_cols];
    let mut total_y = 0.0f64;
    for r in 0..n_rows {
        let y = counts[r];
        if y <= 0.0 || !y.is_finite() {
            continue;
        }
        let s = ip[r].max(0) as usize;
        let e = ip[r + 1].max(0) as usize;
        let mut hit_count = 0usize;
        let mut sole_col = 0usize;
        for idx in s..e {
            let c = ix[idx] as usize;
            if c < n_cols {
                let cw = if let Some(w) = col_w { w[c] } else { 1.0 };
                if vl[idx] * cw > 0.0 {
                    hit_count += 1;
                    sole_col = c;
                    active_col_mask[c] = true;
                }
            }
        }
        if hit_count > 0 {
            if hit_count == 1 {
                out_uniq[sole_col] += y;
            }
            active_rows.push(r);
            active_y.push(y);
            total_y += y;
        }
    }
    if active_rows.is_empty() {
        return BlDeconvolveStats::empty();
    }

    let n_active_cols = active_col_mask.iter().filter(|&&b| b).count();
    if n_active_cols == 0 {
        return BlDeconvolveStats::empty();
    }
    let init_val = 1.0 / (n_active_cols as f64);
    let mut pi0 = vec![0.0f64; n_cols];
    for c in 0..n_cols {
        if active_col_mask[c] {
            pi0[c] = init_val;
        }
    }

    let prior_m1 = (prior.max(0.0)) - 1.0;
    let max_it = max_iter.max(1);
    let mut sc = SquaremScratch::new(n_cols);
    let mut total_iters = solve_squarem(
        &active_rows,
        &active_y,
        ip,
        ix,
        vl,
        col_w,
        &active_col_mask,
        prior_m1,
        max_it,
        tol,
        &mut pi0,
        &mut sc,
    );

    // Optional sparsity floor pruning (respecting structurally essential columns)
    if min_weight > 0.0 {
        let mut excl_tmp = vec![0.0f64; n_cols];
        compute_exclusive_counts(
            &active_rows,
            &active_y,
            ip,
            ix,
            vl,
            col_w,
            &active_col_mask,
            &mut excl_tmp,
        );
        let mut pruned_any = false;
        let mut kept_sum = 0.0f64;
        for c in 0..n_cols {
            if active_col_mask[c] && pi0[c] < min_weight && excl_tmp[c] <= 0.0 {
                pi0[c] = 0.0;
                active_col_mask[c] = false;
                pruned_any = true;
            } else if active_col_mask[c] {
                kept_sum += pi0[c];
            }
        }
        if pruned_any && kept_sum > 0.0 {
            let inv = 1.0 / kept_sum;
            for c in 0..n_cols {
                if active_col_mask[c] {
                    pi0[c] *= inv;
                }
            }
            total_iters += solve_squarem(
                &active_rows,
                &active_y,
                ip,
                ix,
                vl,
                col_w,
                &active_col_mask,
                0.0,
                max_it,
                tol,
                &mut pi0,
                &mut sc,
            );
        }
    }

    // Drop numerically exact-zero inactive columns before LLR / BIC backward pruning
    for c in 0..n_cols {
        if active_col_mask[c] && pi0[c] <= 1e-15 {
            active_col_mask[c] = false;
            pi0[c] = 0.0;
        }
    }
    let mut cur_ll = em_step_and_ll(
        &active_rows,
        &active_y,
        ip,
        ix,
        vl,
        col_w,
        &active_col_mask,
        0.0,
        &pi0,
        &mut sc.pi1,
        &mut sc.assigned,
    );

    let eff_min_llr = if bic_prune != 0 && total_y > 1.0 {
        min_llr.max(0.5 * total_y.ln())
    } else {
        min_llr
    };

    if eff_min_llr > 0.0 && cur_ll.is_finite() {
        let mut excl_buf = vec![0.0f64; n_cols];
        let mut cand_mask = vec![false; n_cols];
        let mut cand_pi = vec![0.0f64; n_cols];
        let mut best_pi = vec![0.0f64; n_cols];
        let mut cands: Vec<usize> = Vec::with_capacity(n_cols);

        loop {
            let k_act = active_col_mask.iter().filter(|&&b| b).count();
            if k_act <= 1 {
                break;
            }
            compute_exclusive_counts(
                &active_rows,
                &active_y,
                ip,
                ix,
                vl,
                col_w,
                &active_col_mask,
                &mut excl_buf,
            );
            cands.clear();
            for c in 0..n_cols {
                if active_col_mask[c] && excl_buf[c] <= 0.0 {
                    cands.push(c);
                }
            }
            if cands.is_empty() {
                break;
            }
            cands.sort_unstable_by(|&a, &b| pi0[a].total_cmp(&pi0[b]));

            let mut best_c: Option<usize> = None;
            let mut best_delta = f64::INFINITY;
            let mut best_ll = f64::NEG_INFINITY;

            for &c in &cands {
                cand_mask.copy_from_slice(&active_col_mask);
                cand_mask[c] = false;
                let rem_sum: f64 = (0..n_cols).filter(|&j| cand_mask[j]).map(|j| pi0[j]).sum();
                if rem_sum <= 0.0 {
                    continue;
                }
                let inv = 1.0 / rem_sum;
                for j in 0..n_cols {
                    cand_pi[j] = if cand_mask[j] { pi0[j] * inv } else { 0.0 };
                }
                total_iters += solve_squarem(
                    &active_rows,
                    &active_y,
                    ip,
                    ix,
                    vl,
                    col_w,
                    &cand_mask,
                    0.0,
                    max_it,
                    tol,
                    &mut cand_pi,
                    &mut sc,
                );
                let cand_ll = em_step_and_ll(
                    &active_rows,
                    &active_y,
                    ip,
                    ix,
                    vl,
                    col_w,
                    &cand_mask,
                    0.0,
                    &cand_pi,
                    &mut sc.pi1,
                    &mut sc.assigned,
                );
                if cand_ll.is_finite() {
                    let delta = (cur_ll - cand_ll).max(0.0);
                    if delta < best_delta {
                        best_delta = delta;
                        best_c = Some(c);
                        best_ll = cand_ll;
                        best_pi.copy_from_slice(&cand_pi);
                        if delta <= 1e-9 {
                            break;
                        }
                    }
                }
            }

            if let Some(drop_c) = best_c
                && best_delta <= eff_min_llr
            {
                active_col_mask[drop_c] = false;
                pi0.copy_from_slice(&best_pi);
                for c in 0..n_cols {
                    if active_col_mask[c] && pi0[c] <= 1e-15 {
                        active_col_mask[c] = false;
                        pi0[c] = 0.0;
                    }
                }
                cur_ll = best_ll;
            } else {
                break;
            }
        }
    }

    // Final polishing unpenalized E-step for exact assigned counts, exclusive counts, and log-likelihood
    let final_ll = em_step_and_ll(
        &active_rows,
        &active_y,
        ip,
        ix,
        vl,
        col_w,
        &active_col_mask,
        0.0,
        &pi0,
        &mut sc.pi1,
        &mut sc.assigned,
    );
    let mut final_mask = vec![false; n_cols];
    let mut n_active = 0usize;
    for c in 0..n_cols {
        if active_col_mask[c] && pi0[c] > 0.0 {
            final_mask[c] = true;
            n_active += 1;
        } else {
            pi0[c] = 0.0;
        }
    }
    compute_exclusive_counts(
        &active_rows,
        &active_y,
        ip,
        ix,
        vl,
        col_w,
        &final_mask,
        out_excl,
    );
    out_pi.copy_from_slice(&pi0);
    out_cnt.copy_from_slice(&sc.assigned);
    BlDeconvolveStats {
        iters: total_iters,
        n_active,
        log_likelihood: if final_ll.is_finite() { final_ll } else { 0.0 },
    }
}
