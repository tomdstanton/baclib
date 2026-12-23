//! Exposure-normalized fixed-reference sparse mixture deconvolution (`bl_sparse_deconvolve_1d` and
//! `bl_sparse_deconvolve_batch`) with bipartite connected-component decomposition, SQUAREM-accelerated
//! Poisson/Multinomial EM + backward LLR/BIC pruning, and sparse Dirichlet Variational Bayes (`digamma`).

use crate::math::decomposition::{digamma_f64, lgamma_f64};
use crate::soa::buf::{BlCsrView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

/// C-ABI scalar summary returned by `bl_sparse_deconvolve_1d`.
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

#[derive(Copy, Clone)]
struct DeconvOpts {
    prior: f64,
    solver: u8,
    max_it: usize,
    tol: f64,
    min_weight: f64,
    min_llr: f64,
    bic_prune: u8,
}

struct DeconvOut<'a> {
    pi: &'a mut [f64],
    rates: &'a mut [f64],
    conc: &'a mut [f64],
    assigned: &'a mut [f64],
    uniq: &'a mut [f64],
    excl: &'a mut [f64],
}

struct SquaremScratch {
    p1: Vec<f64>,
    p2: Vec<f64>,
    p_prop: Vec<f64>,
    p_stab: Vec<f64>,
    work: Vec<f64>,
    assigned: Vec<f64>,
}

impl SquaremScratch {
    fn new(n: usize) -> Self {
        Self {
            p1: vec![0.0; n],
            p2: vec![0.0; n],
            p_prop: vec![0.0; n],
            p_stab: vec![0.0; n],
            work: vec![0.0; n],
            assigned: vec![0.0; n],
        }
    }
}

/// Compact local CSR block for one bipartite connected component `(R_b, C_b)`.
struct LocalBlock {
    cols: Vec<usize>,
    y: Vec<f64>,
    indptr: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
    w: Vec<f64>,
    inv_w: Vec<f64>,
    total_y: f64,
}

impl LocalBlock {
    #[inline]
    fn n_cols(&self) -> usize {
        self.cols.len()
    }

    #[inline]
    fn n_rows(&self) -> usize {
        self.y.len()
    }
}

/// Unified EM (`solver == 0`, `param = prior - 1`, `state = theta`) and VB (`solver == 1`, `param = alpha`, `state = gamma`) step.
fn step_block(
    blk: &LocalBlock,
    mask: &[bool],
    solver: u8,
    param: f64,
    state: &[f64],
    state_next: &mut [f64],
    work: &mut [f64],
    assigned: &mut [f64],
) -> f64 {
    let k = blk.n_cols();
    assigned.fill(0.0);
    let (mut n_act, mut extra_obj, mut log_shift) = (0usize, 0.0, 0.0);

    if solver == 0 {
        for j in 0..k {
            if mask[j] {
                n_act += 1;
                work[j] = state[j] * blk.inv_w[j];
                if param != 0.0 && state[j] > 1e-300 {
                    extra_obj += param * state[j].ln();
                }
            } else {
                work[j] = 0.0;
            }
        }
    } else {
        let alpha = param;
        let (mut max_psi, mut gamma_sum) = (f64::NEG_INFINITY, 0.0);
        for j in 0..k {
            if mask[j] {
                let g = state[j].max(alpha.max(1e-300));
                gamma_sum += g;
                n_act += 1;
                let p = digamma_f64(g);
                work[j] = p;
                max_psi = max_psi.max(p);
            } else {
                work[j] = 0.0;
            }
        }
        if n_act == 0 {
            state_next.fill(alpha);
            return f64::NEG_INFINITY;
        }
        let psi_sum = digamma_f64(gamma_sum.max(1e-300));
        extra_obj = lgamma_f64((n_act as f64) * alpha)
            - (n_act as f64) * lgamma_f64(alpha)
            - lgamma_f64(gamma_sum.max(1e-300));
        for j in 0..k {
            if mask[j] {
                let g = state[j].max(alpha.max(1e-300));
                let psi_j = work[j];
                extra_obj += (alpha - g) * (psi_j - psi_sum) + lgamma_f64(g);
                work[j] = (psi_j - max_psi).exp() * blk.inv_w[j];
            }
        }
        log_shift = max_psi - psi_sum;
    }

    let (mut ll, mut unexplained) = (0.0, false);
    for r in 0..blk.n_rows() {
        let (y, s, e) = (blk.y[r], blk.indptr[r], blk.indptr[r + 1]);
        let mut denom = 0.0;
        for idx in s..e {
            denom += blk.values[idx] * work[blk.indices[idx]];
        }
        if denom > 1e-300 {
            ll += y * (denom.ln() + log_shift);
            let scale = y / denom;
            for idx in s..e {
                let j = blk.indices[idx];
                assigned[j] += scale * blk.values[idx] * work[j];
            }
        } else {
            unexplained = true;
        }
    }

    if solver == 0 {
        let mut sum_post = 0.0;
        for j in 0..k {
            state_next[j] = if mask[j] {
                (assigned[j] + param).max(0.0)
            } else {
                0.0
            };
            sum_post += state_next[j];
        }
        if sum_post > 0.0 {
            let inv = 1.0 / sum_post;
            for j in 0..k {
                if mask[j] {
                    state_next[j] *= inv;
                }
            }
        } else if n_act > 0 {
            let u = 1.0 / (n_act as f64);
            for j in 0..k {
                if mask[j] {
                    state_next[j] = u;
                }
            }
        }
    } else {
        for j in 0..k {
            state_next[j] = if mask[j] { param + assigned[j] } else { param };
        }
    }
    if unexplained {
        f64::NEG_INFINITY
    } else {
        ll + extra_obj
    }
}

#[inline]
fn state_diff(solver: u8, norm_scale: f64, a: &[f64], b: &[f64]) -> f64 {
    if solver == 0 {
        a.iter()
            .zip(b.iter())
            .fold(0.0f64, |acc, (&x, &y)| acc.max((x - y).abs()))
    } else {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .sum::<f64>()
            * norm_scale
    }
}

/// Unified SQUAREM fixed-point accelerator for both EM (`solver == 0`) and VB (`solver == 1`).
fn solve_squarem(
    blk: &LocalBlock,
    mask: &[bool],
    opts: DeconvOpts,
    param: f64,
    state: &mut [f64],
    sc: &mut SquaremScratch,
) -> usize {
    let k = blk.n_cols();
    let solver = opts.solver;
    let norm_scale = if solver == 0 {
        1.0
    } else {
        1.0 / blk.total_y.max(1.0)
    };
    let floor = if solver == 0 { 0.0 } else { param };
    let mut iters = 0usize;

    while iters < opts.max_it {
        let _ = step_block(
            blk,
            mask,
            solver,
            param,
            state,
            &mut sc.p1,
            &mut sc.work,
            &mut sc.assigned,
        );
        iters += 1;
        if state_diff(solver, norm_scale, &sc.p1, state) <= opts.tol || iters >= opts.max_it {
            state.copy_from_slice(&sc.p1);
            break;
        }

        let o1 = step_block(
            blk,
            mask,
            solver,
            param,
            &sc.p1,
            &mut sc.p2,
            &mut sc.work,
            &mut sc.assigned,
        );
        iters += 1;
        let (mut r_sq, mut v_sq) = (0.0, 0.0);
        for j in 0..k {
            let r_j = sc.p1[j] - state[j];
            let v_j = (sc.p2[j] - sc.p1[j]) - r_j;
            r_sq += r_j * r_j;
            v_sq += v_j * v_j;
        }
        if r_sq.sqrt() * norm_scale <= opts.tol {
            state.copy_from_slice(&sc.p2);
            break;
        }

        if v_sq > 1e-30 && iters < opts.max_it {
            let raw_step = (r_sq / v_sq).sqrt();
            let step = if solver == 0 {
                -raw_step.max(1.0)
            } else {
                -raw_step.clamp(1.0, 16.0)
            };
            let mut prop_sum = 0.0;
            for j in 0..k {
                if !mask[j] {
                    sc.p_prop[j] = floor;
                    continue;
                }
                let r_j = sc.p1[j] - state[j];
                let v_j = (sc.p2[j] - sc.p1[j]) - r_j;
                let cand = (state[j] - 2.0 * step * r_j + step * step * v_j).max(floor);
                sc.p_prop[j] = cand;
                prop_sum += cand;
            }
            if solver != 0 || prop_sum > 0.0 {
                if solver == 0 {
                    let inv = 1.0 / prop_sum;
                    for v in &mut sc.p_prop {
                        *v *= inv;
                    }
                }
                let o_prop = step_block(
                    blk,
                    mask,
                    solver,
                    param,
                    &sc.p_prop,
                    &mut sc.p_stab,
                    &mut sc.work,
                    &mut sc.assigned,
                );
                iters += 1;
                if o_prop.is_finite() && o_prop >= o1 - 1e-9 {
                    let converged =
                        state_diff(solver, norm_scale, &sc.p_stab, &sc.p_prop) <= opts.tol;
                    state.copy_from_slice(&sc.p_stab);
                    if converged {
                        break;
                    }
                    continue;
                }
            }
        }
        state.copy_from_slice(&sc.p2);
    }
    iters
}

fn compute_exclusive_block(blk: &LocalBlock, mask: &[bool], out_excl: &mut [f64]) {
    out_excl.fill(0.0);
    for r in 0..blk.n_rows() {
        let (mut sole, mut hits) = (None, 0usize);
        for idx in blk.indptr[r]..blk.indptr[r + 1] {
            let j = blk.indices[idx];
            if mask[j] && blk.values[idx] > 0.0 {
                hits += 1;
                if hits == 1 {
                    sole = Some(j);
                } else {
                    break;
                }
            }
        }
        if hits == 1
            && let Some(j) = sole
        {
            out_excl[j] += blk.y[r];
        }
    }
}

/// Solve one connected component `blk` into `out`, returning `(iters, obj_contrib)`.
fn solve_block(
    blk: &LocalBlock,
    total_y: f64,
    opts: DeconvOpts,
    out: &mut DeconvOut<'_>,
) -> (usize, f64) {
    let k = blk.n_cols();
    if k == 0 || blk.n_rows() == 0 {
        return (0, 0.0);
    }
    if k == 1 {
        let (c0, inv_w0) = (blk.cols[0], blk.inv_w[0]);
        out.assigned[c0] = blk.total_y;
        out.excl[c0] = blk.total_y;
        out.rates[c0] = if opts.solver == 0 {
            (blk.total_y + (opts.prior - 1.0)).max(0.0) * inv_w0
        } else {
            blk.total_y * inv_w0
        };
        let mut ll_b = 0.0;
        for r in 0..blk.n_rows() {
            ll_b += blk.y[r] * (blk.values[blk.indptr[r]] * inv_w0).max(1e-300).ln();
        }
        let ll_global = if opts.solver == 0 && total_y > 0.0 {
            ll_b + blk.total_y * (blk.total_y / total_y).ln()
        } else {
            ll_b
        };
        return (0, ll_global);
    }

    let solver = opts.solver;
    let alpha = opts.prior.max(1e-12);
    let prior_m1 = opts.prior.max(0.0) - 1.0;
    let init_param = if solver == 0 { prior_m1 } else { alpha };
    let refit_param = if solver == 0 { 0.0 } else { alpha };
    let inactive_val = if solver == 0 { 0.0 } else { alpha };
    let eps_cnt = 1e-12 * blk.total_y.max(1.0);

    let mut mask = vec![true; k];
    let mut sc = SquaremScratch::new(k);
    let w_sum: f64 = blk.w.iter().copied().sum();
    let mut state: Vec<f64> = (0..k)
        .map(|j| {
            let frac = blk.w[j] / w_sum.max(1e-300);
            if solver == 0 {
                frac
            } else {
                alpha + blk.total_y * frac
            }
        })
        .collect();
    let mut total_iters = solve_squarem(blk, &mask, opts, init_param, &mut state, &mut sc);
    let _ = step_block(
        blk,
        &mask,
        solver,
        refit_param,
        &state,
        &mut sc.p1,
        &mut sc.work,
        &mut sc.assigned,
    );

    if opts.min_weight > 0.0 {
        let mut excl_tmp = vec![0.0; k];
        compute_exclusive_block(blk, &mask, &mut excl_tmp);
        let rate_sum: f64 = (0..k)
            .filter(|&j| mask[j])
            .map(|j| {
                (if solver == 0 {
                    state[j]
                } else {
                    sc.assigned[j]
                }) * blk.inv_w[j]
            })
            .sum();
        let (mut pruned, mut kept_sum) = (false, 0.0);
        for j in 0..k {
            let num = (if solver == 0 {
                state[j]
            } else {
                sc.assigned[j]
            }) * blk.inv_w[j];
            let prop_j = if rate_sum > 0.0 { num / rate_sum } else { 0.0 };
            if mask[j] && prop_j < opts.min_weight && excl_tmp[j] <= 0.0 {
                mask[j] = false;
                state[j] = inactive_val;
                pruned = true;
            } else if mask[j] {
                kept_sum += state[j];
            }
        }
        if pruned {
            if solver == 0 && kept_sum > 0.0 {
                let inv = 1.0 / kept_sum;
                for j in 0..k {
                    if mask[j] {
                        state[j] *= inv;
                    }
                }
            }
            total_iters += solve_squarem(blk, &mask, opts, refit_param, &mut state, &mut sc);
        }
    }

    let _ = step_block(
        blk,
        &mask,
        solver,
        refit_param,
        &state,
        &mut sc.p1,
        &mut sc.work,
        &mut sc.assigned,
    );
    for j in 0..k {
        let vanished = if solver == 0 {
            state[j] <= 1e-15
        } else {
            sc.assigned[j] <= eps_cnt
        };
        if mask[j] && vanished {
            mask[j] = false;
            state[j] = inactive_val;
        }
    }
    let mut cur_obj = step_block(
        blk,
        &mask,
        solver,
        refit_param,
        &state,
        &mut sc.p1,
        &mut sc.work,
        &mut sc.assigned,
    );
    let eff_min_llr = if opts.bic_prune != 0 && blk.total_y > 1.0 {
        opts.min_llr.max(0.5 * blk.total_y.ln())
    } else {
        opts.min_llr
    };

    if eff_min_llr > 0.0 && cur_obj.is_finite() {
        let mut excl_buf = vec![0.0; k];
        let mut cand_mask = vec![false; k];
        let mut cand_state = vec![inactive_val; k];
        let mut best_state = vec![inactive_val; k];
        let mut cands = Vec::with_capacity(k);
        loop {
            if mask.iter().filter(|&&b| b).count() <= 1 {
                break;
            }
            compute_exclusive_block(blk, &mask, &mut excl_buf);
            cands.clear();
            cands.extend((0..k).filter(|&j| mask[j] && excl_buf[j] <= 0.0));
            if cands.is_empty() {
                break;
            }
            cands.sort_unstable_by(|&a, &b| {
                (sc.assigned[a] * blk.inv_w[a]).total_cmp(&(sc.assigned[b] * blk.inv_w[b]))
            });

            let (mut best_j, mut best_delta, mut best_obj) =
                (None, f64::INFINITY, f64::NEG_INFINITY);
            for &j in &cands {
                cand_mask.copy_from_slice(&mask);
                cand_mask[j] = false;
                if solver == 0 {
                    let rem_sum: f64 = (0..k).filter(|&i| cand_mask[i]).map(|i| state[i]).sum();
                    if rem_sum <= 0.0 {
                        continue;
                    }
                    let inv = 1.0 / rem_sum;
                    for i in 0..k {
                        cand_state[i] = if cand_mask[i] { state[i] * inv } else { 0.0 };
                    }
                } else {
                    cand_state.copy_from_slice(&state);
                    cand_state[j] = alpha;
                }
                total_iters +=
                    solve_squarem(blk, &cand_mask, opts, refit_param, &mut cand_state, &mut sc);
                let cand_obj = step_block(
                    blk,
                    &cand_mask,
                    solver,
                    refit_param,
                    &cand_state,
                    &mut sc.p1,
                    &mut sc.work,
                    &mut sc.assigned,
                );
                if cand_obj.is_finite() {
                    let delta = (cur_obj - cand_obj).max(0.0);
                    if delta < best_delta {
                        (best_delta, best_j, best_obj) = (delta, Some(j), cand_obj);
                        best_state.copy_from_slice(&cand_state);
                        if delta <= 1e-9 {
                            break;
                        }
                    }
                }
            }
            if let Some(drop_j) = best_j
                && best_delta <= eff_min_llr
            {
                mask[drop_j] = false;
                state.copy_from_slice(&best_state);
                if solver == 0 {
                    for j in 0..k {
                        if mask[j] && state[j] <= 1e-15 {
                            mask[j] = false;
                            state[j] = 0.0;
                        }
                    }
                }
                cur_obj = best_obj;
            } else {
                break;
            }
        }
    }

    let final_obj = step_block(
        blk,
        &mask,
        solver,
        refit_param,
        &state,
        &mut sc.p1,
        &mut sc.work,
        &mut sc.assigned,
    );
    let mut final_mask = vec![false; k];
    let mut excl_local = vec![0.0; k];
    let scale_mass = if solver == 0 {
        let mle_mode = prior_m1.abs() <= 1e-12 || opts.min_weight > 0.0 || eff_min_llr > 0.0;
        if mle_mode {
            state.copy_from_slice(&sc.p1);
        }
        for j in 0..k {
            final_mask[j] = mask[j] && state[j] > 0.0;
            if !final_mask[j] {
                state[j] = 0.0;
            }
        }
        if mle_mode {
            blk.total_y
        } else {
            (0..k)
                .filter(|&j| mask[j])
                .map(|j| (sc.assigned[j] + prior_m1).max(0.0))
                .sum()
        }
    } else {
        for j in 0..k {
            final_mask[j] = mask[j] && sc.assigned[j] > eps_cnt;
            if !final_mask[j] {
                sc.assigned[j] = 0.0;
            }
        }
        0.0
    };
    compute_exclusive_block(blk, &final_mask, &mut excl_local);
    for j in 0..k {
        let c = blk.cols[j];
        out.assigned[c] = sc.assigned[j];
        out.rates[c] = (if solver == 0 {
            state[j] * scale_mass
        } else {
            sc.assigned[j]
        }) * blk.inv_w[j];
        out.excl[c] = excl_local[j];
    }
    let obj_out = if !final_obj.is_finite() {
        0.0
    } else if solver == 0 && total_y > 0.0 {
        final_obj + blk.total_y * (blk.total_y / total_y).ln()
    } else {
        final_obj
    };
    (total_iters, obj_out)
}

/// Core 1D sparse deconvolution over `(F, K)` design matrix and active rows `(active_rows, active_y)`.
fn deconvolve_active_rows(
    n_cols: usize,
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    active_rows: &[usize],
    active_y: &[f64],
    exposures: Option<&[f64]>,
    opts: DeconvOpts,
    out: &mut DeconvOut<'_>,
) -> BlDeconvolveStats {
    let alpha = opts.prior.max(0.0);
    out.pi.fill(0.0);
    out.rates.fill(0.0);
    out.conc.fill(alpha);
    out.assigned.fill(0.0);
    out.uniq.fill(0.0);
    out.excl.fill(0.0);
    if n_cols == 0 || active_rows.is_empty() {
        return BlDeconvolveStats::empty();
    }

    let valid_edge = |c: usize, v: f64| -> bool {
        c < n_cols && v > 0.0 && v.is_finite() && exposures.map_or(1.0, |ew| ew[c]) > 0.0
    };
    let (mut kept_rows, mut kept_y) = (
        Vec::with_capacity(active_rows.len()),
        Vec::with_capacity(active_rows.len()),
    );
    let mut col_deg = vec![0usize; n_cols];
    let mut total_y = 0.0;
    for (pos, &r) in active_rows.iter().enumerate() {
        let y = active_y[pos];
        if y <= 0.0 || !y.is_finite() {
            continue;
        }
        let (s, e) = (ip[r].max(0) as usize, ip[r + 1].max(0) as usize);
        let (mut hits, mut sole) = (0usize, 0usize);
        for idx in s..e {
            let c = ix[idx] as usize;
            if valid_edge(c, vl[idx]) {
                hits += 1;
                sole = c;
                col_deg[c] += 1;
            }
        }
        if hits > 0 {
            if hits == 1 {
                out.uniq[sole] += y;
            }
            kept_rows.push(r);
            kept_y.push(y);
            total_y += y;
        }
    }
    let m_act = kept_rows.len();
    if m_act == 0 {
        return BlDeconvolveStats::empty();
    }

    let mut col_ptr = vec![0usize; n_cols + 1];
    for c in 0..n_cols {
        col_ptr[c + 1] = col_ptr[c] + col_deg[c];
    }
    let mut col_rows = vec![0usize; col_ptr[n_cols]];
    let mut col_cur = col_ptr[..n_cols].to_vec();
    for (kr, &r) in kept_rows.iter().enumerate() {
        for idx in (ip[r].max(0) as usize)..(ip[r + 1].max(0) as usize) {
            let c = ix[idx] as usize;
            if valid_edge(c, vl[idx]) {
                col_rows[col_cur[c]] = kr;
                col_cur[c] += 1;
            }
        }
    }

    let mut row_seen = vec![false; m_act];
    let mut col_local = vec![usize::MAX; n_cols];
    let (mut q_rows, mut q_cols, mut blk_rows, mut blk_cols) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut total_iters, mut total_ll) = (0usize, 0.0);

    for seed_r in 0..m_act {
        if row_seen[seed_r] {
            continue;
        }
        row_seen[seed_r] = true;
        q_rows.clear();
        q_cols.clear();
        blk_rows.clear();
        blk_cols.clear();
        q_rows.push(seed_r);
        let (mut qr_head, mut qc_head) = (0usize, 0usize);

        while qr_head < q_rows.len() || qc_head < q_cols.len() {
            while qr_head < q_rows.len() {
                let kr = q_rows[qr_head];
                qr_head += 1;
                blk_rows.push(kr);
                let r = kept_rows[kr];
                for idx in (ip[r].max(0) as usize)..(ip[r + 1].max(0) as usize) {
                    let c = ix[idx] as usize;
                    if valid_edge(c, vl[idx]) && col_local[c] == usize::MAX {
                        col_local[c] = blk_cols.len();
                        blk_cols.push(c);
                        q_cols.push(c);
                    }
                }
            }
            while qc_head < q_cols.len() {
                let c = q_cols[qc_head];
                qc_head += 1;
                for &kr in &col_rows[col_ptr[c]..col_ptr[c + 1]] {
                    if !row_seen[kr] {
                        row_seen[kr] = true;
                        q_rows.push(kr);
                    }
                }
            }
        }

        let (mut loc_y, mut loc_ip) = (
            Vec::with_capacity(blk_rows.len()),
            Vec::with_capacity(blk_rows.len() + 1),
        );
        let (mut loc_ix, mut loc_vl, mut blk_total_y) = (Vec::new(), Vec::new(), 0.0);
        loc_ip.push(0);
        for &kr in &blk_rows {
            let y = kept_y[kr];
            loc_y.push(y);
            blk_total_y += y;
            let r = kept_rows[kr];
            for idx in (ip[r].max(0) as usize)..(ip[r + 1].max(0) as usize) {
                let c = ix[idx] as usize;
                if c < n_cols && vl[idx] > 0.0 && vl[idx].is_finite() && col_local[c] != usize::MAX
                {
                    loc_ix.push(col_local[c]);
                    loc_vl.push(vl[idx]);
                }
            }
            loc_ip.push(loc_ix.len());
        }
        let loc_w: Vec<f64> = blk_cols
            .iter()
            .map(|&c| exposures.map_or(1.0, |ew| ew[c]))
            .collect();
        let loc_inv_w: Vec<f64> = loc_w.iter().map(|&w| 1.0 / w).collect();
        let blk = LocalBlock {
            cols: blk_cols.clone(),
            y: loc_y,
            indptr: loc_ip,
            indices: loc_ix,
            values: loc_vl,
            w: loc_w,
            inv_w: loc_inv_w,
            total_y: blk_total_y,
        };
        let (it_b, ll_b) = solve_block(&blk, total_y, opts, out);
        total_iters += it_b;
        total_ll += ll_b;
        for &c in &blk_cols {
            col_local[c] = usize::MAX;
        }
    }

    let rate_sum: f64 = out.rates.iter().copied().sum();
    let mut n_active = 0usize;
    for c in 0..n_cols {
        out.conc[c] = alpha + out.assigned[c];
        if out.rates[c] > 0.0 {
            n_active += 1;
            if rate_sum > 0.0 {
                out.pi[c] = out.rates[c] / rate_sum;
            }
        }
    }
    BlDeconvolveStats {
        iters: total_iters,
        n_active,
        log_likelihood: if total_ll.is_finite() { total_ll } else { 0.0 },
    }
}

/// Single-sample exposure-normalized sparse deconvolution (`solver = 0` EM, `solver = 1` VB).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_sparse_deconvolve_1d(
    design: BlCsrView,
    counts_ptr: *const f64,
    exposures_ptr: *const f64,
    prior: f64,
    solver: u8,
    max_iter: usize,
    tol: f64,
    min_weight: f64,
    min_llr: f64,
    bic_prune: u8,
    out_pi_ptr: *mut f64,
    out_rates_ptr: *mut f64,
    out_conc_ptr: *mut f64,
    out_assigned_ptr: *mut f64,
    out_unique_ptr: *mut f64,
    out_exclusive_ptr: *mut f64,
) -> BlDeconvolveStats {
    let (n_rows, n_cols) = (design.n_rows, design.n_cols);
    if n_cols == 0
        || out_pi_ptr.is_null()
        || out_rates_ptr.is_null()
        || out_conc_ptr.is_null()
        || out_assigned_ptr.is_null()
        || out_unique_ptr.is_null()
        || out_exclusive_ptr.is_null()
    {
        return BlDeconvolveStats::empty();
    }
    let mut out = DeconvOut {
        pi: unsafe { slice_mut_or_empty(out_pi_ptr, n_cols) },
        rates: unsafe { slice_mut_or_empty(out_rates_ptr, n_cols) },
        conc: unsafe { slice_mut_or_empty(out_conc_ptr, n_cols) },
        assigned: unsafe { slice_mut_or_empty(out_assigned_ptr, n_cols) },
        uniq: unsafe { slice_mut_or_empty(out_unique_ptr, n_cols) },
        excl: unsafe { slice_mut_or_empty(out_exclusive_ptr, n_cols) },
    };
    let (ip, ix, vl) = unsafe {
        (
            design.indptr_slice(),
            design.indices_slice(),
            design.values_slice(),
        )
    };
    let exposures =
        (!exposures_ptr.is_null()).then(|| unsafe { slice_or_empty(exposures_ptr, n_cols) });
    let (mut active_rows, mut active_y) = (Vec::new(), Vec::new());
    if n_rows > 0 && !counts_ptr.is_null() {
        for (r, &y) in unsafe { slice_or_empty(counts_ptr, n_rows) }
            .iter()
            .enumerate()
        {
            if y > 0.0 && y.is_finite() {
                active_rows.push(r);
                active_y.push(y);
            }
        }
    }
    let opts = DeconvOpts {
        prior,
        solver,
        max_it: max_iter.max(1),
        tol,
        min_weight,
        min_llr,
        bic_prune,
    };
    deconvolve_active_rows(
        n_cols,
        ip,
        ix,
        vl,
        &active_rows,
        &active_y,
        exposures,
        opts,
        &mut out,
    )
}

/// Parallel Rayon multi-sample fixed-reference deconvolution mapping `(S, F)` samples to `(S, K)` proportions or rates.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_sparse_deconvolve_batch(
    samples: BlCsrView,
    design: BlCsrView,
    exposures_ptr: *const f64,
    prior: f64,
    solver: u8,
    max_iter: usize,
    tol: f64,
    normalize: u8,
    out_ptr: *mut f64,
) {
    let (n_samples, n_features, n_cols) = (samples.n_rows, samples.n_cols, design.n_cols);
    if n_samples == 0 || n_features == 0 || n_cols == 0 || out_ptr.is_null() {
        return;
    }
    let (s_ip, s_ix, s_vl) = unsafe {
        (
            samples.indptr_slice(),
            samples.indices_slice(),
            samples.values_slice(),
        )
    };
    let (d_ip, d_ix, d_vl) = unsafe {
        (
            design.indptr_slice(),
            design.indices_slice(),
            design.values_slice(),
        )
    };
    let exposures =
        (!exposures_ptr.is_null()).then(|| unsafe { slice_or_empty(exposures_ptr, n_cols) });
    let (d_rows, out_send) = (design.n_rows, SendMutPtr(out_ptr));
    let opts = DeconvOpts {
        prior,
        solver,
        max_it: max_iter.max(1),
        tol,
        min_weight: 0.0,
        min_llr: 0.0,
        bic_prune: 0,
    };

    parallel_for(n_samples, 4, |start, end| {
        let (mut active_rows, mut active_y) = (Vec::new(), Vec::new());
        let (mut pi, mut rates, mut conc) =
            (vec![0.0; n_cols], vec![0.0; n_cols], vec![0.0; n_cols]);
        let (mut assigned, mut uniq, mut excl) =
            (vec![0.0; n_cols], vec![0.0; n_cols], vec![0.0; n_cols]);
        let mut out = DeconvOut {
            pi: &mut pi,
            rates: &mut rates,
            conc: &mut conc,
            assigned: &mut assigned,
            uniq: &mut uniq,
            excl: &mut excl,
        };
        for s_idx in start..end {
            active_rows.clear();
            active_y.clear();
            for idx in (s_ip[s_idx].max(0) as usize)..(s_ip[s_idx + 1].max(0) as usize) {
                let (f, y) = (s_ix[idx] as usize, s_vl[idx]);
                if f < d_rows && y > 0.0 && y.is_finite() {
                    active_rows.push(f);
                    active_y.push(y);
                }
            }
            let _ = deconvolve_active_rows(
                n_cols,
                d_ip,
                d_ix,
                d_vl,
                &active_rows,
                &active_y,
                exposures,
                opts,
                &mut out,
            );
            let dst = unsafe {
                core::slice::from_raw_parts_mut(out_send.ptr().add(s_idx * n_cols), n_cols)
            };
            dst.copy_from_slice(if normalize != 0 { out.pi } else { out.rates });
        }
    });
}
