//! Variational Bayes Latent Dirichlet Allocation (`bl_lda_fit`, `bl_lda_partial_fit`, `bl_lda_transform`),
//! zero-dependency special functions (`lgamma_f64`, `digamma_f64`), `wide::f64x4` SIMD kernels, and
//! exposure-normalized sparse reference deconvolution (`deconvolve`).

use core::f64::consts::TAU;
use wide::f64x4;

use crate::math::prng::Prng;
use crate::soa::buf::{BlCsrView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_fold_reduce};

pub mod deconvolve;
pub use deconvolve::*;

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
const LANCZOS_G7: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// C-ABI fit summary returned by `bl_lda_fit` and `bl_lda_partial_fit`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlLdaFitStats {
    pub n_iter: usize,
    pub n_batch_iter: usize,
    pub bound: f64,
}

impl BlLdaFitStats {
    const fn empty() -> Self {
        Self {
            n_iter: 0,
            n_batch_iter: 0,
            bound: 0.0,
        }
    }
}

/// Natural logarithm of the Gamma function (`ln Gamma(x)`) for `x > 0` via Lanczos (`g = 7`, `n = 9`).
#[inline]
pub(crate) fn lgamma_f64(mut x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut shift = 0.0;
    while x < 0.5 {
        shift -= x.ln();
        x += 1.0;
    }
    let z = x - 1.0;
    let mut acc = LANCZOS_G7[0];
    for i in 1..9 {
        acc += LANCZOS_G7[i] / (z + i as f64);
    }
    let t = z + 7.5;
    shift + HALF_LN_2PI + (z + 0.5) * t.ln() - t + acc.ln()
}

/// Digamma function (`Psi(x) = d/dx ln Gamma(x)`) for `x > 0` via recurrence and Bernoulli asymptotics.
#[inline]
pub(crate) fn digamma_f64(mut x: f64) -> f64 {
    if x <= 0.0 {
        return -1e30;
    }
    if !x.is_finite() {
        return 0.0;
    }
    let mut acc = 0.0;
    while x < 6.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    acc + x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2
                    * (1.0 / 120.0
                        - inv2
                            * (1.0 / 252.0
                                - inv2
                                    * (1.0 / 240.0
                                        - inv2
                                            * (1.0 / 132.0
                                                - inv2 * (691.0 / 32760.0 - inv2 / 12.0))))))
}

/// Deterministic `Gamma(100.0, 0.01)` initializer (Marsaglia & Tsang, 2000) matching `sklearn` LDA.
#[inline]
fn sample_gamma_100(prng: &mut Prng) -> f64 {
    const D: f64 = 100.0 - 1.0 / 3.0;
    const C: f64 = 1.0 / 29.949_958_263_743_874; // 1.0 / (9.0 * D).sqrt()
    loop {
        let u1 = prng.next_f64().max(1e-300);
        let u2 = prng.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
        let v = 1.0 + C * z;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u = prng.next_f64().max(1e-300);
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 || u.ln() < 0.5 * z2 + D * (1.0 - v3 + v3.ln()) {
            return 0.01 * D * v3;
        }
    }
}

/// Portable 4-lane `wide::f64x4` dot product with scalar remainder.
#[inline]
pub(crate) fn simd_dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut acc = f64x4::ZERO;
    while i + 4 <= n {
        let va = f64x4::new([a[i], a[i + 1], a[i + 2], a[i + 3]]);
        let vb = f64x4::new([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        acc += va * vb;
        i += 4;
    }
    let mut sum = acc.reduce_add();
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Portable 4-lane `wide::f64x4` AXPY: `y[k] += alpha * x[k]`.
#[inline]
pub(crate) fn simd_axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let va = f64x4::splat(alpha);
    let mut i = 0usize;
    while i + 4 <= n {
        let vx = f64x4::new([x[i], x[i + 1], x[i + 2], x[i + 3]]);
        let vy = f64x4::new([y[i], y[i + 1], y[i + 2], y[i + 3]]);
        let res = (vy + va * vx).to_array();
        y[i..i + 4].copy_from_slice(&res);
        i += 4;
    }
    while i < n {
        y[i] += alpha * x[i];
        i += 1;
    }
}

/// Portable 4-lane `wide::f64x4` fused Hadamard AXPY: `out[k] += alpha * a[k] * b[k]`.
#[inline]
pub(crate) fn simd_hadamard_axpy_f64(alpha: f64, a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    let va = f64x4::splat(alpha);
    let mut i = 0usize;
    while i + 4 <= n {
        let v1 = f64x4::new([a[i], a[i + 1], a[i + 2], a[i + 3]]);
        let v2 = f64x4::new([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let vo = f64x4::new([out[i], out[i + 1], out[i + 2], out[i + 3]]);
        let res = (vo + va * v1 * v2).to_array();
        out[i..i + 4].copy_from_slice(&res);
        i += 4;
    }
    while i < n {
        out[i] += alpha * a[i] * b[i];
        i += 1;
    }
}

/// Compute `E_q[ln beta_{tf}]` and `exp(E_q[ln beta_{tf}])` transposed into `(F, K)` row-major layout.
fn compute_topic_expectations(
    lambda: &[f64],
    k: usize,
    f: usize,
    exp_beta_t: &mut [f64],
    e_log_beta_t: &mut [f64],
) {
    for t in 0..k {
        let row = &lambda[t * f..(t + 1) * f];
        let row_sum: f64 = row.iter().copied().sum();
        let psi_sum = digamma_f64(row_sum.max(1e-300));
        for w in 0..f {
            let elb = digamma_f64(row[w].max(1e-300)) - psi_sum;
            let idx = w * k + t;
            e_log_beta_t[idx] = elb;
            exp_beta_t[idx] = elb.exp();
        }
    }
}

struct DocScratch {
    gamma: Vec<f64>,
    exp_theta: Vec<f64>,
    psi_buf: Vec<f64>,
    doc_sstats: Vec<f64>,
}

impl DocScratch {
    fn new(k: usize) -> Self {
        Self {
            gamma: vec![1.0; k],
            exp_theta: vec![0.0; k],
            psi_buf: vec![0.0; k],
            doc_sstats: vec![0.0; k],
        }
    }
}

#[inline]
fn update_exp_theta_stable(gamma: &[f64], psi_buf: &mut [f64], exp_theta: &mut [f64]) {
    let mut max_psi = f64::NEG_INFINITY;
    for t in 0..gamma.len() {
        let p = digamma_f64(gamma[t].max(1e-300));
        psi_buf[t] = p;
        if p > max_psi {
            max_psi = p;
        }
    }
    let shift = if !(-600.0..=600.0).contains(&max_psi) {
        max_psi
    } else {
        0.0
    };
    for t in 0..gamma.len() {
        exp_theta[t] = (psi_buf[t] - shift).exp();
    }
}

/// Variational Bayes inference for one sparse document row `row_id`.
#[allow(clippy::too_many_arguments)]
fn infer_doc_vb(
    row_id: usize,
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    k: usize,
    f: usize,
    alpha: f64,
    exp_beta_t: &[f64],
    max_doc_iter: usize,
    mean_change_tol: f64,
    sc: &mut DocScratch,
    sstats_t_out: Option<&mut [f64]>,
    compute_doc_elbo: bool,
) -> f64 {
    let s = ip[row_id].max(0) as usize;
    let e = ip[row_id + 1].max(0) as usize;
    let mut has_pos = false;
    for idx in s..e {
        let w = ix[idx] as usize;
        if w < f && vl[idx] > 0.0 && vl[idx].is_finite() {
            has_pos = true;
            break;
        }
    }
    if !has_pos {
        sc.gamma.fill(alpha);
        return 0.0;
    }

    sc.gamma.fill(1.0);
    update_exp_theta_stable(&sc.gamma, &mut sc.psi_buf, &mut sc.exp_theta);
    let inv_k = 1.0 / (k as f64);

    for _ in 0..max_doc_iter {
        sc.doc_sstats.fill(0.0);
        for idx in s..e {
            let w = ix[idx] as usize;
            let cnt = vl[idx];
            if w >= f || cnt <= 0.0 || !cnt.is_finite() {
                continue;
            }
            let row_f = &exp_beta_t[w * k..(w + 1) * k];
            let norm = simd_dot_f64(&sc.exp_theta, row_f) + 1e-300;
            simd_axpy_f64(cnt / norm, row_f, &mut sc.doc_sstats);
        }
        let mut diff_sum = 0.0;
        for t in 0..k {
            let g_new = alpha + sc.exp_theta[t] * sc.doc_sstats[t];
            diff_sum += (g_new - sc.gamma[t]).abs();
            sc.gamma[t] = g_new;
        }
        update_exp_theta_stable(&sc.gamma, &mut sc.psi_buf, &mut sc.exp_theta);
        if diff_sum * inv_k < mean_change_tol {
            break;
        }
    }

    if let Some(sstats_t) = sstats_t_out {
        for idx in s..e {
            let w = ix[idx] as usize;
            let cnt = vl[idx];
            if w >= f || cnt <= 0.0 || !cnt.is_finite() {
                continue;
            }
            let row_f = &exp_beta_t[w * k..(w + 1) * k];
            let norm = simd_dot_f64(&sc.exp_theta, row_f) + 1e-300;
            simd_hadamard_axpy_f64(
                cnt / norm,
                &sc.exp_theta,
                row_f,
                &mut sstats_t[w * k..(w + 1) * k],
            );
        }
    }

    if !compute_doc_elbo {
        return 0.0;
    }

    let gamma_sum: f64 = sc.gamma.iter().copied().sum();
    let psi_sum = digamma_f64(gamma_sum.max(1e-300));
    let mut kl_part = lgamma_f64((k as f64) * alpha)
        - (k as f64) * lgamma_f64(alpha)
        - lgamma_f64(gamma_sum.max(1e-300));
    for t in 0..k {
        let g = sc.gamma[t].max(1e-300);
        let e_log_t = digamma_f64(g) - psi_sum;
        sc.psi_buf[t] = e_log_t;
        sc.exp_theta[t] = e_log_t.exp();
        kl_part += (alpha - g) * e_log_t + lgamma_f64(g);
    }

    let mut ll_part = 0.0;
    for idx in s..e {
        let w = ix[idx] as usize;
        let cnt = vl[idx];
        if w >= f || cnt <= 0.0 || !cnt.is_finite() {
            continue;
        }
        let row_f = &exp_beta_t[w * k..(w + 1) * k];
        let z = simd_dot_f64(&sc.exp_theta, row_f).max(1e-300);
        ll_part += cnt * z.ln();
    }
    ll_part + kl_part
}

/// Parallel Rayon corpus E-step over `doc_ids`, optionally accumulating `(F, K)` sufficient statistics.
#[allow(clippy::too_many_arguments)]
fn run_e_step_subset(
    doc_ids: &[usize],
    ip: &[i32],
    ix: &[i32],
    vl: &[f64],
    k: usize,
    f: usize,
    alpha: f64,
    exp_beta_t: &[f64],
    max_doc_iter: usize,
    mean_change_tol: f64,
    accumulate_sstats: bool,
    compute_doc_elbo: bool,
    out_gamma_ptr: Option<(SendMutPtr<f64>, bool)>,
) -> (Vec<f64>, f64) {
    let sstats_len = if accumulate_sstats { f * k } else { 0 };
    let (sstats_t, doc_elbo, _sc) = parallel_fold_reduce(
        doc_ids.len(),
        8,
        || (vec![0.0f64; sstats_len], 0.0f64, DocScratch::new(k)),
        |(acc_sstats, acc_elbo, sc), start, end| {
            for pos in start..end {
                let row_id = doc_ids[pos];
                let ss_opt = if accumulate_sstats {
                    Some(acc_sstats.as_mut_slice())
                } else {
                    None
                };
                *acc_elbo += infer_doc_vb(
                    row_id,
                    ip,
                    ix,
                    vl,
                    k,
                    f,
                    alpha,
                    exp_beta_t,
                    max_doc_iter,
                    mean_change_tol,
                    sc,
                    ss_opt,
                    compute_doc_elbo,
                );
                if let Some((out_ptr, normalize)) = out_gamma_ptr {
                    let dst =
                        unsafe { core::slice::from_raw_parts_mut(out_ptr.ptr().add(pos * k), k) };
                    if normalize {
                        let sum: f64 = sc.gamma.iter().copied().sum();
                        if sum > 0.0 {
                            let inv = 1.0 / sum;
                            for t in 0..k {
                                dst[t] = sc.gamma[t] * inv;
                            }
                        } else {
                            dst.fill(1.0 / (k as f64));
                        }
                    } else {
                        dst.copy_from_slice(&sc.gamma);
                    }
                }
            }
        },
        |(mut a_ss, a_elbo, sc), (b_ss, b_elbo, _)| {
            if accumulate_sstats {
                simd_axpy_f64(1.0, &b_ss, &mut a_ss);
            }
            (a_ss, a_elbo + b_elbo, sc)
        },
    );
    (sstats_t, doc_elbo)
}

/// Topic-feature Dirichlet KL contribution `E_q[ln p(beta | eta) - ln q(beta | lambda)]`.
fn topic_kl_bound(lambda: &[f64], k: usize, f: usize, eta: f64, e_log_beta_t: &[f64]) -> f64 {
    let prior_norm = lgamma_f64((f as f64) * eta) - (f as f64) * lgamma_f64(eta);
    let mut score = 0.0;
    for t in 0..k {
        let row = &lambda[t * f..(t + 1) * f];
        let mut row_sum = 0.0;
        let mut acc = prior_norm;
        for w in 0..f {
            let l = row[w].max(1e-300);
            row_sum += l;
            acc += (eta - l) * e_log_beta_t[w * k + t] + lgamma_f64(l);
        }
        acc -= lgamma_f64(row_sum.max(1e-300));
        score += acc;
    }
    score
}

#[inline]
fn total_csr_weight(ip: &[i32], ix: &[i32], vl: &[f64], n_rows: usize, n_cols: usize) -> f64 {
    let mut sum = 0.0;
    for r in 0..n_rows {
        let s = ip[r].max(0) as usize;
        let e = ip[r + 1].max(0) as usize;
        for idx in s..e {
            let c = ix[idx] as usize;
            let v = vl[idx];
            if c < n_cols && v > 0.0 && v.is_finite() {
                sum += v;
            }
        }
    }
    sum
}

/// Fit Latent Dirichlet Allocation via Batch (`learning_method = 0`) or Online (`learning_method = 1`) Variational Bayes.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_lda_fit(
    x: BlCsrView,
    n_components: usize,
    doc_topic_prior: f64,
    topic_word_prior: f64,
    learning_method: u8,
    learning_decay: f64,
    learning_offset: f64,
    max_iter: usize,
    max_doc_iter: usize,
    batch_size: usize,
    mean_change_tol: f64,
    perp_tol: f64,
    evaluate_every: usize,
    seed: u64,
    out_components_ptr: *mut f64,
) -> BlLdaFitStats {
    let (n_samples, n_features, k) = (x.n_rows, x.n_cols, n_components);
    if n_samples == 0 || n_features == 0 || k == 0 || out_components_ptr.is_null() {
        return BlLdaFitStats::empty();
    }
    let ip = unsafe { x.indptr_slice() };
    let ix = unsafe { x.indices_slice() };
    let vl = unsafe { x.values_slice() };
    let alpha = doc_topic_prior.max(1e-12);
    let eta = topic_word_prior.max(1e-12);
    let max_ep = max_iter.max(1);
    let doc_it = max_doc_iter.max(1);
    let mb_size = batch_size.max(1);

    let out_lambda = unsafe { slice_mut_or_empty(out_components_ptr, k * n_features) };
    let mut init_rng = Prng::new(seed);
    for v in out_lambda.iter_mut() {
        *v = sample_gamma_100(&mut init_rng);
    }

    let mut exp_beta_t = vec![0.0f64; n_features * k];
    let mut e_log_beta_t = vec![0.0f64; n_features * k];
    let all_docs: Vec<usize> = (0..n_samples).collect();
    let mut perm_i32: Vec<i32> = (0..n_samples as i32).collect();
    let mut batch_docs: Vec<usize> = Vec::with_capacity(mb_size.min(n_samples));

    let total_w = total_csr_weight(ip, ix, vl, n_samples, n_features);
    let mut prev_perp = f64::INFINITY;
    let mut last_bound = 0.0;
    let mut n_batch_iter = 0usize;
    let mut n_iter_done = 0usize;

    for ep in 0..max_ep {
        if learning_method == 0 {
            compute_topic_expectations(
                out_lambda,
                k,
                n_features,
                &mut exp_beta_t,
                &mut e_log_beta_t,
            );
            let (sstats_t, _doc_elbo) = run_e_step_subset(
                &all_docs,
                ip,
                ix,
                vl,
                k,
                n_features,
                alpha,
                &exp_beta_t,
                doc_it,
                mean_change_tol,
                true,
                false,
                None,
            );
            for t in 0..k {
                let row = &mut out_lambda[t * n_features..(t + 1) * n_features];
                for w in 0..n_features {
                    row[w] = eta + sstats_t[w * k + t];
                }
            }
            n_batch_iter += 1;
        } else {
            let mut ep_rng = Prng::split(seed, ep);
            ep_rng.shuffle_slice(&mut perm_i32);
            let mut start = 0usize;
            while start < n_samples {
                let end = (start + mb_size).min(n_samples);
                batch_docs.clear();
                for &id in &perm_i32[start..end] {
                    batch_docs.push(id as usize);
                }
                compute_topic_expectations(
                    out_lambda,
                    k,
                    n_features,
                    &mut exp_beta_t,
                    &mut e_log_beta_t,
                );
                let (sstats_t, _) = run_e_step_subset(
                    &batch_docs,
                    ip,
                    ix,
                    vl,
                    k,
                    n_features,
                    alpha,
                    &exp_beta_t,
                    doc_it,
                    mean_change_tol,
                    true,
                    false,
                    None,
                );
                let rhot = (learning_offset + n_batch_iter as f64).powf(-learning_decay);
                let scale = (n_samples as f64) / (batch_docs.len() as f64);
                let keep = 1.0 - rhot;
                for t in 0..k {
                    let row = &mut out_lambda[t * n_features..(t + 1) * n_features];
                    for w in 0..n_features {
                        row[w] = keep * row[w] + rhot * (eta + scale * sstats_t[w * k + t]);
                    }
                }
                n_batch_iter += 1;
                start = end;
            }
        }
        n_iter_done = ep + 1;

        if evaluate_every > 0
            && (n_iter_done.is_multiple_of(evaluate_every) || n_iter_done == max_ep)
        {
            compute_topic_expectations(
                out_lambda,
                k,
                n_features,
                &mut exp_beta_t,
                &mut e_log_beta_t,
            );
            let (_, doc_elbo) = run_e_step_subset(
                &all_docs,
                ip,
                ix,
                vl,
                k,
                n_features,
                alpha,
                &exp_beta_t,
                doc_it,
                mean_change_tol,
                false,
                true,
                None,
            );
            last_bound = doc_elbo + topic_kl_bound(out_lambda, k, n_features, eta, &e_log_beta_t);
            if total_w > 0.0 {
                let perp = (-last_bound / total_w).exp();
                if (prev_perp - perp).abs() <= perp_tol {
                    break;
                }
                prev_perp = perp;
            }
        }
    }

    if evaluate_every == 0 {
        compute_topic_expectations(
            out_lambda,
            k,
            n_features,
            &mut exp_beta_t,
            &mut e_log_beta_t,
        );
        let (_, doc_elbo) = run_e_step_subset(
            &all_docs,
            ip,
            ix,
            vl,
            k,
            n_features,
            alpha,
            &exp_beta_t,
            doc_it,
            mean_change_tol,
            false,
            true,
            None,
        );
        last_bound = doc_elbo + topic_kl_bound(out_lambda, k, n_features, eta, &e_log_beta_t);
    }

    BlLdaFitStats {
        n_iter: n_iter_done,
        n_batch_iter,
        bound: if last_bound.is_finite() {
            last_bound
        } else {
            0.0
        },
    }
}

/// Execute one online Variational Bayes mini-batch update on `inout_components_ptr` (`K * F`).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_lda_partial_fit(
    x: BlCsrView,
    n_components: usize,
    doc_topic_prior: f64,
    topic_word_prior: f64,
    learning_decay: f64,
    learning_offset: f64,
    max_doc_iter: usize,
    mean_change_tol: f64,
    total_samples: usize,
    n_batch_iter: usize,
    init_from_seed: u8,
    seed: u64,
    inout_components_ptr: *mut f64,
) -> BlLdaFitStats {
    let (n_samples, n_features, k) = (x.n_rows, x.n_cols, n_components);
    if n_features == 0 || k == 0 || inout_components_ptr.is_null() {
        return BlLdaFitStats::empty();
    }
    let lambda = unsafe { slice_mut_or_empty(inout_components_ptr, k * n_features) };
    if init_from_seed != 0 {
        let mut init_rng = Prng::new(seed);
        for v in lambda.iter_mut() {
            *v = sample_gamma_100(&mut init_rng);
        }
    }
    if n_samples == 0 {
        return BlLdaFitStats {
            n_iter: 0,
            n_batch_iter,
            bound: 0.0,
        };
    }

    let ip = unsafe { x.indptr_slice() };
    let ix = unsafe { x.indices_slice() };
    let vl = unsafe { x.values_slice() };
    let alpha = doc_topic_prior.max(1e-12);
    let eta = topic_word_prior.max(1e-12);
    let doc_it = max_doc_iter.max(1);
    let eff_total = total_samples.max(n_samples).max(1);

    let mut exp_beta_t = vec![0.0f64; n_features * k];
    let mut e_log_beta_t = vec![0.0f64; n_features * k];
    compute_topic_expectations(lambda, k, n_features, &mut exp_beta_t, &mut e_log_beta_t);

    let all_docs: Vec<usize> = (0..n_samples).collect();
    let (sstats_t, doc_elbo) = run_e_step_subset(
        &all_docs,
        ip,
        ix,
        vl,
        k,
        n_features,
        alpha,
        &exp_beta_t,
        doc_it,
        mean_change_tol,
        true,
        true,
        None,
    );

    let kl = topic_kl_bound(lambda, k, n_features, eta, &e_log_beta_t);
    let rhot = (learning_offset + n_batch_iter as f64).powf(-learning_decay);
    let scale = (eff_total as f64) / (n_samples as f64);
    let keep = 1.0 - rhot;
    for t in 0..k {
        let row = &mut lambda[t * n_features..(t + 1) * n_features];
        for w in 0..n_features {
            row[w] = keep * row[w] + rhot * (eta + scale * sstats_t[w * k + t]);
        }
    }
    let sub_sample = (n_samples as f64) / (eff_total as f64);
    let bound = doc_elbo + sub_sample * kl;
    BlLdaFitStats {
        n_iter: 1,
        n_batch_iter: n_batch_iter + 1,
        bound: if bound.is_finite() { bound } else { 0.0 },
    }
}

/// Parallel Rayon Variational Bayes document inference `(S, F) -> (S, K)` and optional ELBO evaluation.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_lda_transform(
    x: BlCsrView,
    components_ptr: *const f64,
    n_components: usize,
    doc_topic_prior: f64,
    topic_word_prior: f64,
    max_doc_iter: usize,
    mean_change_tol: f64,
    normalize: u8,
    compute_bound: u8,
    total_samples: usize,
    out_gamma_ptr: *mut f64,
) -> f64 {
    let (n_samples, n_features, k) = (x.n_rows, x.n_cols, n_components);
    if n_samples == 0 || n_features == 0 || k == 0 || components_ptr.is_null() {
        return 0.0;
    }
    let ip = unsafe { x.indptr_slice() };
    let ix = unsafe { x.indices_slice() };
    let vl = unsafe { x.values_slice() };
    let lambda = unsafe { slice_or_empty(components_ptr, k * n_features) };
    let alpha = doc_topic_prior.max(1e-12);
    let eta = topic_word_prior.max(1e-12);

    let mut exp_beta_t = vec![0.0f64; n_features * k];
    let mut e_log_beta_t = vec![0.0f64; n_features * k];
    compute_topic_expectations(lambda, k, n_features, &mut exp_beta_t, &mut e_log_beta_t);

    let all_docs: Vec<usize> = (0..n_samples).collect();
    let out_opt = if out_gamma_ptr.is_null() {
        None
    } else {
        Some((SendMutPtr(out_gamma_ptr), normalize != 0))
    };
    let (_, doc_elbo) = run_e_step_subset(
        &all_docs,
        ip,
        ix,
        vl,
        k,
        n_features,
        alpha,
        &exp_beta_t,
        max_doc_iter.max(1),
        mean_change_tol,
        false,
        compute_bound != 0,
        out_opt,
    );
    if compute_bound == 0 {
        return 0.0;
    }
    let eff_total = total_samples.max(n_samples).max(1);
    let sub_sample = (n_samples as f64) / (eff_total as f64);
    let bound = doc_elbo + sub_sample * topic_kl_bound(lambda, k, n_features, eta, &e_log_beta_t);
    if bound.is_finite() { bound } else { 0.0 }
}
