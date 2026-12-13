//! Exact/asymptotic hypothesis testing (`binomial_llr`, Fisher 2x2, Welch), BH/BY FDR, and rank concordance.

use crate::math::metrics::exact_rank_1d_core;
use crate::soa::buf::{slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

// Hypothesis Testing & Error-Model Likelihood Primitives --------------------------------------------------------------

const PHRED_SCALE_NAT: f64 = 10.0 / core::f64::consts::LN_10;
const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

#[inline]
pub fn ln_factorial_u32(n: u32) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    if n <= 64 {
        let mut acc = 0.0f64;
        let mut k = 2u32;
        while k <= n {
            acc += f64::from(k).ln();
            k += 1;
        }
        return acc;
    }
    let x = f64::from(n) + 1.0;
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    (x - 0.5) * x.ln() - x
        + HALF_LN_2PI
        + inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 / 1680.0)))
}

#[inline]
fn ln_choose_u32(n: u32, k: u32) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    if k == 0 || k == n {
        return 0.0;
    }
    ln_factorial_u32(n) - ln_factorial_u32(k) - ln_factorial_u32(n - k)
}

#[inline]
pub fn binomial_llr_f64(k: f64, n: f64, eps: f64) -> (f64, f64) {
    if n <= 0.0 || k <= 0.0 {
        return (0.0, 0.0);
    }
    let e = eps.clamp(1e-15, 1.0 - 1e-15);
    let k_clamped = k.min(n);
    let p_hat = k_clamped / n;
    if p_hat <= e {
        return (0.0, 0.0);
    }
    let term1 = k_clamped * (p_hat / e).ln();
    let term2 = if k_clamped < n {
        (n - k_clamped) * ((1.0 - p_hat) / (1.0 - e)).ln()
    } else {
        0.0
    };
    let llr = (term1 + term2).max(0.0);
    (llr, llr * PHRED_SCALE_NAT)
}

#[inline]
pub fn fisher_exact_2x2_core(a: u32, b: u32, c: u32, d: u32) -> (f64, f64) {
    let r1 = a.saturating_add(b);
    let r2 = c.saturating_add(d);
    let c1 = a.saturating_add(c);
    let n = r1.saturating_add(r2);
    if n == 0 || r1 == 0 || r2 == 0 || c1 == 0 || c1 == n {
        return (1.0, 0.0);
    }
    let x_min = c1.saturating_sub(r2);
    let x_max = r1.min(c1);
    if x_min >= x_max {
        return (1.0, 0.0);
    }
    let denom = ln_choose_u32(n, c1);
    let lp_obs = ln_choose_u32(r1, a) + ln_choose_u32(r2, c1 - a) - denom;
    let thresh = lp_obs + 1e-12;

    // Mode of hypergeometric distribution: floor((r1 + 1)(c1 + 1) / (n + 2))
    let mode_num = u64::from(r1 + 1) * u64::from(c1 + 1);
    let mode = ((mode_num / u64::from(n + 2)) as u32).clamp(x_min, x_max);
    let lp_mode = ln_choose_u32(r1, mode) + ln_choose_u32(r2, c1 - mode) - denom;

    let mut p_sum = 0.0f64;
    if lp_mode <= thresh {
        return (1.0, 0.0);
    }

    // Step downward from `mode - 1` down to `x_min` using exact log recurrence
    let mut lp = lp_mode;
    let mut x = mode;
    while x > x_min {
        let num = f64::from(x) * f64::from(r2 + x - c1);
        let den = f64::from(r1 - x + 1) * f64::from(c1 - x + 1);
        lp += (num / den).ln();
        x -= 1;
        if lp <= thresh {
            let term = lp.exp();
            p_sum += term;
            if lp < lp_obs - 45.0 && term == 0.0 {
                break;
            }
        }
    }

    // Step upward from `mode + 1` up to `x_max`
    lp = lp_mode;
    x = mode;
    while x < x_max {
        let num = f64::from(r1 - x) * f64::from(c1 - x);
        let den = f64::from(x + 1) * f64::from(r2 + x + 1 - c1);
        lp += (num / den).ln();
        x += 1;
        if lp <= thresh {
            let term = lp.exp();
            p_sum += term;
            if lp < lp_obs - 45.0 && term == 0.0 {
                break;
            }
        }
    }

    let pval = p_sum.clamp(1e-300, 1.0);
    let phred = (-10.0 * pval.log10()).max(0.0);
    (pval, phred)
}

#[inline]
pub fn welch_zscore_core(sum_a: f64, sq_a: f64, n_a: f64, sum_b: f64, sq_b: f64, n_b: f64) -> f64 {
    if n_a < 1.0 || n_b < 1.0 || (n_a + n_b) < 3.0 {
        return 0.0;
    }
    let mu_a = sum_a / n_a;
    let mu_b = sum_b / n_b;
    let ss_a = (sq_a - n_a * mu_a * mu_a).max(0.0);
    let ss_b = (sq_b - n_b * mu_b * mu_b).max(0.0);
    let var_a = if n_a > 1.0 {
        ss_a / (n_a - 1.0)
    } else {
        ss_b / (n_b - 1.0).max(1.0)
    };
    let var_b = if n_b > 1.0 { ss_b / (n_b - 1.0) } else { var_a };
    let se_sq = (var_a / n_a) + (var_b / n_b) + 1e-4;
    (mu_a - mu_b) / se_sq.sqrt()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_binomial_llr_batch(
    k_ptr: *const f64,
    n_ptr: *const f64,
    eps_ptr: *const f64,
    len: usize,
    out_llr_ptr: *mut f64,
    out_qual_ptr: *mut f64,
) {
    if len == 0 || out_llr_ptr.is_null() || out_qual_ptr.is_null() {
        return;
    }
    let k_s = unsafe { slice_or_empty(k_ptr, len) };
    let n_s = unsafe { slice_or_empty(n_ptr, len) };
    let e_s = unsafe { slice_or_empty(eps_ptr, len) };
    let p_llr = SendMutPtr(out_llr_ptr);
    let p_qual = SendMutPtr(out_qual_ptr);
    parallel_for(len, 1024, |s, e| {
        for i in s..e {
            let (llr, qual) = binomial_llr_f64(k_s[i], n_s[i], e_s[i]);
            unsafe {
                *p_llr.ptr().add(i) = llr;
                *p_qual.ptr().add(i) = qual;
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fisher_exact_2x2_batch(
    a_ptr: *const u32,
    b_ptr: *const u32,
    c_ptr: *const u32,
    d_ptr: *const u32,
    len: usize,
    out_pval_ptr: *mut f64,
    out_phred_ptr: *mut f64,
) {
    if len == 0 || out_pval_ptr.is_null() || out_phred_ptr.is_null() {
        return;
    }
    let a_s = unsafe { slice_or_empty(a_ptr, len) };
    let b_s = unsafe { slice_or_empty(b_ptr, len) };
    let c_s = unsafe { slice_or_empty(c_ptr, len) };
    let d_s = unsafe { slice_or_empty(d_ptr, len) };
    let p_pv = SendMutPtr(out_pval_ptr);
    let p_ph = SendMutPtr(out_phred_ptr);
    parallel_for(len, 512, |s, e| {
        for i in s..e {
            let (pv, ph) = fisher_exact_2x2_core(a_s[i], b_s[i], c_s[i], d_s[i]);
            unsafe {
                *p_pv.ptr().add(i) = pv;
                *p_ph.ptr().add(i) = ph;
            }
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_welch_zscore_batch(
    sum_a_ptr: *const f64,
    sq_a_ptr: *const f64,
    n_a_ptr: *const f64,
    sum_b_ptr: *const f64,
    sq_b_ptr: *const f64,
    n_b_ptr: *const f64,
    len: usize,
    out_z_ptr: *mut f64,
) {
    if len == 0 || out_z_ptr.is_null() {
        return;
    }
    let sa = unsafe { slice_or_empty(sum_a_ptr, len) };
    let qa = unsafe { slice_or_empty(sq_a_ptr, len) };
    let na = unsafe { slice_or_empty(n_a_ptr, len) };
    let sb = unsafe { slice_or_empty(sum_b_ptr, len) };
    let qb = unsafe { slice_or_empty(sq_b_ptr, len) };
    let nb = unsafe { slice_or_empty(n_b_ptr, len) };
    let pz = SendMutPtr(out_z_ptr);
    parallel_for(len, 1024, |s, e| {
        for i in s..e {
            unsafe {
                *pz.ptr().add(i) = welch_zscore_core(sa[i], qa[i], na[i], sb[i], qb[i], nb[i]);
            }
        }
    });
}

// Multiple-Testing Correction (`BH` / `BY` FDR) & Rank Concordance (`Spearman`, `Kendall`) ----------------------------

pub(crate) fn fdr_adjust_row_with_scale(
    ps: &[f64],
    scale: f64,
    order: &mut Vec<usize>,
    out: &mut [f64],
) {
    let n = ps.len();
    if n == 0 {
        return;
    }
    order.clear();
    order.extend(0..n);
    order.sort_by(|&i, &j| ps[i].total_cmp(&ps[j]));
    let mut running_min = 1.0f64;
    for (r_rev, &idx) in order.iter().enumerate().rev() {
        let p = ps[idx];
        if p.is_nan() {
            out.fill(f64::NAN);
            return;
        }
        let raw = (p * scale / ((r_rev + 1) as f64)).clamp(0.0, 1.0);
        if raw < running_min {
            running_min = raw;
        }
        out[idx] = running_min;
    }
}

pub fn fdr_adjust_1d_core(ps: &[f64], by_correction: bool, out: &mut [f64]) {
    let n = ps.len();
    if n == 0 {
        return;
    }
    let c_m = if by_correction {
        let mut h = 0.0f64;
        for k in 1..=n {
            h += 1.0 / (k as f64);
        }
        h
    } else {
        1.0
    };
    let mut order = Vec::with_capacity(n);
    fdr_adjust_row_with_scale(ps, (n as f64) * c_m, &mut order, out);
}

pub fn spearman_rho_1d_core(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 || a[..n].iter().any(|v| v.is_nan()) || b[..n].iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let ra = exact_rank_1d_core(&a[..n]);
    let rb = exact_rank_1d_core(&b[..n]);
    let mean = 0.5 * ((n + 1) as f64);
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for i in 0..n {
        let da = ra[i] - mean;
        let db = rb[i] - mean;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    let denom = (va * vb).sqrt();
    if denom <= 0.0 {
        f64::NAN
    } else {
        (cov / denom).clamp(-1.0, 1.0)
    }
}

fn merge_count_inversions(src: &[f64], dst: &mut [f64]) -> u64 {
    let n = src.len();
    if n <= 1 {
        dst.copy_from_slice(src);
        return 0;
    }
    dst.copy_from_slice(src);
    let mut work = src.to_vec();
    let mut swaps = 0u64;
    let mut width = 1usize;
    let mut in_dst = true;
    while width < n {
        let (inp, out): (&[f64], &mut [f64]) = if in_dst {
            (dst, &mut work)
        } else {
            (&work, dst)
        };
        let mut base = 0usize;
        while base < n {
            let mid = (base + width).min(n);
            let end = (base + 2 * width).min(n);
            let mut i = base;
            let mut j = mid;
            let mut w = base;
            while i < mid && j < end {
                if inp[i] <= inp[j] {
                    out[w] = inp[i];
                    i += 1;
                } else {
                    out[w] = inp[j];
                    swaps += (mid - i) as u64;
                    j += 1;
                }
                w += 1;
            }
            if i < mid {
                out[w..w + (mid - i)].copy_from_slice(&inp[i..mid]);
            } else if j < end {
                out[w..w + (end - j)].copy_from_slice(&inp[j..end]);
            }
            base = end;
        }
        in_dst = !in_dst;
        width *= 2;
    }
    if !in_dst {
        dst.copy_from_slice(&work);
    }
    swaps
}

pub fn kendall_tau_b_1d_core(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 || a[..n].iter().any(|v| v.is_nan()) || b[..n].iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut pairs: Vec<(f64, f64)> = (0..n).map(|i| (a[i], b[i])).collect();
    pairs.sort_by(|u, v| u.0.total_cmp(&v.0).then_with(|| u.1.total_cmp(&v.1)));

    let n0 = (n as u64) * ((n - 1) as u64) / 2;
    let mut n1 = 0u64;
    let mut n3 = 0u64;
    let mut i = 0usize;
    while i < n {
        let x_val = pairs[i].0;
        let mut j = i + 1;
        while j < n && pairs[j].0 == x_val {
            j += 1;
        }
        let tx = (j - i) as u64;
        if tx > 1 {
            n1 += tx * (tx - 1) / 2;
            let mut p = i;
            while p < j {
                let y_val = pairs[p].1;
                let mut q = p + 1;
                while q < j && pairs[q].1 == y_val {
                    q += 1;
                }
                let txy = (q - p) as u64;
                if txy > 1 {
                    n3 += txy * (txy - 1) / 2;
                }
                p = q;
            }
        }
        i = j;
    }

    if n1 == n0 {
        return f64::NAN;
    }

    let y_in: Vec<f64> = pairs.iter().map(|uv| uv.1).collect();
    let mut y_sorted = vec![0.0f64; n];
    let swaps = merge_count_inversions(&y_in, &mut y_sorted);

    let mut n2 = 0u64;
    let mut k = 0usize;
    while k < n {
        let y_val = y_sorted[k];
        let mut m = k + 1;
        while m < n && y_sorted[m] == y_val {
            m += 1;
        }
        let ty = (m - k) as u64;
        if ty > 1 {
            n2 += ty * (ty - 1) / 2;
        }
        k = m;
    }

    if n2 == n0 {
        return f64::NAN;
    }

    let num = ((n0 + n3) as f64) - ((n1 + n2 + 2 * swaps) as f64);
    let den = (((n0 - n1) as f64) * ((n0 - n2) as f64)).sqrt();
    if den <= 0.0 {
        f64::NAN
    } else {
        (num / den).clamp(-1.0, 1.0)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_fdr_adjust_1d(
    p_ptr: *const f64,
    n: usize,
    method: u8,
    out_ptr: *mut f64,
) {
    if n == 0 || out_ptr.is_null() {
        return;
    }
    let ps = unsafe { slice_or_empty(p_ptr, n) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n) };
    fdr_adjust_1d_core(ps, method != 0, out);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_spearman_rho_1d(a_ptr: *const f64, b_ptr: *const f64, n: usize) -> f64 {
    if n < 2 || a_ptr.is_null() || b_ptr.is_null() {
        return f64::NAN;
    }
    let a = unsafe { slice_or_empty(a_ptr, n) };
    let b = unsafe { slice_or_empty(b_ptr, n) };
    spearman_rho_1d_core(a, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_kendall_tau_b_1d(
    a_ptr: *const f64,
    b_ptr: *const f64,
    n: usize,
) -> f64 {
    if n < 2 || a_ptr.is_null() || b_ptr.is_null() {
        return f64::NAN;
    }
    let a = unsafe { slice_or_empty(a_ptr, n) };
    let b = unsafe { slice_or_empty(b_ptr, n) };
    kendall_tau_b_1d_core(a, b)
}
