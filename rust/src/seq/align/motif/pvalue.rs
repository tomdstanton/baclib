//! Parallel `TFM-PVALUE` (Touzet & Varré 2007) exact motif score threshold & P-value solver.

use crate::soa::buf::{BlRaggedView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

// 1. TFM-PVALUE Exact Score Distribution & Threshold Engine (Touzet & Varré 2007) -------------------------------------

pub(super) struct PreparedPssm {
    len: usize,
    k: usize,
    /// Permuted columns in decreasing `(max - min)` range: `cols[i * k + a]`
    cols: Vec<f64>,
    pub(super) bg: Vec<f64>,
    min_score: f64,
    pub(super) max_score: f64,
}

impl PreparedPssm {
    pub(super) fn new(log_odds: &[f32], len: usize, k: usize, raw_bg: &[f32]) -> Self {
        let mut bg = vec![0.0f64; k];
        let mut bg_sum = 0.0f64;
        for a in 0..k {
            let v = f64::from(raw_bg[a]).max(0.0);
            bg[a] = v;
            bg_sum += v;
        }
        if bg_sum > 0.0 {
            for v in &mut bg {
                *v /= bg_sum;
            }
        } else if k > 0 {
            bg.fill(1.0 / (k as f64));
        }

        let mut order: Vec<(f64, usize)> = (0..len)
            .map(|i| {
                let row = &log_odds[i * k..(i + 1) * k];
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for a in 0..k {
                    if bg[a] > 0.0 {
                        let v = f64::from(row[a]);
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                if !lo.is_finite() {
                    (0.0, i)
                } else {
                    (hi - lo, i)
                }
            })
            .collect();
        order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        let mut cols = vec![0.0f64; len * k];
        let mut min_score = 0.0f64;
        let mut max_score = 0.0f64;
        for (dst_i, &(_, src_i)) in order.iter().enumerate() {
            let mut c_min = f64::INFINITY;
            let mut c_max = f64::NEG_INFINITY;
            for a in 0..k {
                let v = f64::from(log_odds[src_i * k + a]);
                cols[dst_i * k + a] = v;
                if bg[a] > 0.0 {
                    c_min = c_min.min(v);
                    c_max = c_max.max(v);
                }
            }
            if c_min.is_finite() {
                min_score += c_min;
                max_score += c_max;
            }
        }

        Self {
            len,
            k,
            cols,
            bg,
            min_score,
            max_score,
        }
    }

    /// Run floor-discretized DP at granularity `g` on `[alpha_q, beta_q]`, returning
    /// `(delta, alpha_q, dist_slice, p_above_beta, peak_states)` where
    /// `dist_slice[q - alpha_q] = P(S_g == q * g)`.
    fn dp_band(&self, g: f64, alpha: f64, beta: f64) -> (f64, i64, Vec<f64>, f64, usize) {
        let l = self.len;
        let k = self.k;
        if l == 0 || k == 0 {
            return (0.0, 0, vec![1.0], 0.0, 1);
        }
        let inv_g = 1.0 / g;
        let mut q_mat = vec![0i64; l * k];
        let mut col_min = vec![0i64; l];
        let mut col_max = vec![0i64; l];
        let mut delta = 0.0f64;

        for i in 0..l {
            let mut c_lo = i64::MAX;
            let mut c_hi = i64::MIN;
            let mut max_err = 0.0f64;
            for a in 0..k {
                let sc = self.cols[i * k + a];
                let qi = (sc * inv_g + 1e-12).floor() as i64;
                q_mat[i * k + a] = qi;
                if self.bg[a] > 0.0 {
                    c_lo = c_lo.min(qi);
                    c_hi = c_hi.max(qi);
                    let err = (sc - (qi as f64) * g).max(0.0);
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
            col_min[i] = if c_lo == i64::MAX { 0 } else { c_lo };
            col_max[i] = if c_hi == i64::MIN { 0 } else { c_hi };
            delta += max_err;
        }

        let mut suf_min = vec![0i64; l + 1];
        let mut suf_max = vec![0i64; l + 1];
        for i in (0..l).rev() {
            suf_min[i] = suf_min[i + 1] + col_min[i];
            suf_max[i] = suf_max[i + 1] + col_max[i];
        }

        let alpha_q = ((alpha - delta) * inv_g - 1e-9).floor() as i64;
        let beta_q = (beta * inv_g + 1e-9).ceil() as i64;

        let mut cur_lo = 0i64;
        let mut cur_dp = vec![1.0f64];
        let mut next_dp: Vec<f64> = Vec::new();
        let mut p_above_beta = 0.0f64;
        let mut peak_states = 1usize;

        for i in 0..l {
            let req_min = alpha_q - suf_max[i + 1];
            let req_max = beta_q - suf_min[i + 1];
            let next_lo = (cur_lo + col_min[i]).max(req_min);
            let next_hi = (cur_lo + (cur_dp.len() as i64 - 1) + col_max[i]).min(req_max);

            if next_hi < next_lo {
                // Still must accumulate transitions jumping straight above `beta_q`!
                for (off, &p) in cur_dp.iter().enumerate() {
                    if p == 0.0 {
                        continue;
                    }
                    let q_prev = cur_lo + (off as i64);
                    for a in 0..k {
                        let ba = self.bg[a];
                        if ba == 0.0 {
                            continue;
                        }
                        let q_new = q_prev + q_mat[i * k + a];
                        if q_new + suf_min[i + 1] > beta_q {
                            p_above_beta += p * ba;
                        }
                    }
                }
                cur_dp.clear();
                cur_lo = next_lo;
                break;
            }

            let next_len = (next_hi - next_lo + 1) as usize;
            peak_states = peak_states.max(next_len);
            next_dp.clear();
            next_dp.resize(next_len, 0.0);
            for (off, &p) in cur_dp.iter().enumerate() {
                if p == 0.0 {
                    continue;
                }
                let q_prev = cur_lo + (off as i64);
                for a in 0..k {
                    let ba = self.bg[a];
                    if ba == 0.0 {
                        continue;
                    }
                    let q_new = q_prev + q_mat[i * k + a];
                    if q_new + suf_max[i + 1] < alpha_q {
                        continue;
                    }
                    if q_new + suf_min[i + 1] > beta_q {
                        p_above_beta += p * ba;
                    } else {
                        next_dp[(q_new - next_lo) as usize] += p * ba;
                    }
                }
            }
            cur_lo = next_lo;
            std::mem::swap(&mut cur_dp, &mut next_dp);
        }

        let out_len = (beta_q - alpha_q + 1).max(0) as usize;
        let mut band = vec![0.0f64; out_len];
        for (off, &p) in cur_dp.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            let q = cur_lo + (off as i64);
            if q > beta_q {
                p_above_beta += p;
            } else if q >= alpha_q {
                band[(q - alpha_q) as usize] += p;
            }
        }
        (delta, alpha_q, band, p_above_beta, peak_states)
    }

    /// Exact `TFM-PVALUE` survival probability `P(S >= target_score)`.
    pub(super) fn score_to_pvalue(&self, target_score: f64) -> f64 {
        if self.len == 0 {
            return if target_score <= 0.0 { 1.0 } else { 0.0 };
        }
        if target_score <= self.min_score + 1e-12 {
            return 1.0;
        }
        if target_score > self.max_score + 1e-4 {
            return 0.0;
        }
        let target_score = target_score.min(self.max_score);

        let mut g = ((self.max_score - self.min_score) / 256.0).clamp(1e-5, 0.1);
        let mut best_p = 0.0f64;
        for _step in 0..6 {
            let (delta, alpha_q, band, p_above, peak_states) =
                self.dp_band(g, target_score, target_score + g);
            // Guaranteed hits: S_g(w) >= target_score <=> q * g >= target_score - 1e-12
            let mut p_sure = p_above;
            let mut p_poss = p_above;
            for (idx, &pr) in band.iter().enumerate() {
                if pr == 0.0 {
                    continue;
                }
                let s_g = ((alpha_q + idx as i64) as f64) * g;
                if s_g + 1e-12 >= target_score {
                    p_sure += pr;
                    p_poss += pr;
                } else if s_g + delta + 1e-12 >= target_score {
                    p_poss += pr;
                }
            }
            best_p = 0.5 * (p_sure + p_poss);
            if (p_poss - p_sure) <= 1e-6 * p_poss.max(1e-15) || g <= 1e-6 {
                best_p = p_poss.clamp(0.0, 1.0);
                break;
            }
            // Bound active DP array growth at next 10x granularity refinement
            if peak_states.saturating_mul(10) > 131_072 {
                break;
            }
            g *= 0.1;
        }
        best_p.clamp(0.0, 1.0)
    }

    /// Exact `TFM-PVALUE` threshold `s` such that `P(S >= s) <= target_pvalue` (largest P-value `<= target_pvalue`).
    fn pvalue_to_score(&self, target_pvalue: f64) -> f64 {
        if self.len == 0 {
            return 0.0;
        }
        if target_pvalue >= 1.0 {
            return self.min_score;
        }
        if target_pvalue <= 0.0 {
            return self.max_score + 1.0;
        }

        let mut alpha = self.min_score;
        let mut beta = self.max_score;
        let mut g = ((self.max_score - self.min_score) / 256.0).clamp(1e-5, 0.1);
        let mut chosen = self.max_score;

        for _step in 0..6 {
            let (delta, alpha_q, band, p_above, peak_states) = self.dp_band(g, alpha, beta);
            if band.is_empty() {
                break;
            }
            // Suffix survival probabilities from top of band downward
            let mut cum = p_above;
            let mut q_hi = alpha_q + (band.len() as i64);
            let mut q_lo = alpha_q;
            let mut found_hi = false;
            for idx in (0..band.len()).rev() {
                cum += band[idx];
                let q = alpha_q + (idx as i64);
                if cum <= target_pvalue + 1e-15 {
                    q_hi = q;
                    found_hi = true;
                } else {
                    q_lo = q;
                    break;
                }
            }
            if !found_hi {
                // Even `beta` had P > target_pvalue; threshold is near beta + delta
                chosen = (beta + delta).min(self.max_score + 1e-6);
                alpha = beta - g;
                beta = chosen;
            } else {
                // Exact threshold lies in `[q_lo * g, q_hi * g + delta]`
                chosen = ((q_hi as f64) * g + delta).min(self.max_score);
                let new_alpha = ((q_lo as f64) * g).max(self.min_score);
                let new_beta = ((q_hi as f64) * g + delta).min(self.max_score);
                if (new_beta - new_alpha) <= 1e-6 || g <= 1e-6 {
                    // Verify chosen: pick q_hi * g if its exact pvalue <= target_pvalue
                    let cand_lo = (q_hi as f64) * g;
                    if self.score_to_pvalue(cand_lo) <= target_pvalue + 1e-12 {
                        chosen = cand_lo;
                    }
                    break;
                }
                alpha = new_alpha;
                beta = new_beta;
            }
            if peak_states.saturating_mul(10) > 131_072 {
                if found_hi {
                    let cand_lo = (q_hi as f64) * g;
                    if self.score_to_pvalue(cand_lo) <= target_pvalue + 1e-12 {
                        chosen = cand_lo;
                    }
                }
                break;
            }
            g *= 0.1;
        }
        chosen
    }

    /// Precompute a fast $O(1)$ survival-CDF table over `[thresh, max_score]` for Stage-2 hit P-values.
    pub(super) fn build_tail_cdf_table(&self, thresh: f64) -> TailCdfTable {
        if self.len == 0 || thresh > self.max_score + 1e-6 {
            return TailCdfTable {
                base_q: 0,
                delta: 0.0,
                inv_g: 1e4,
                cdf: vec![0.0],
            };
        }
        let span = (self.max_score - thresh).max(1e-4);
        let full_span = (self.max_score - self.min_score).max(span);
        let g = (full_span / 32_768.0).max(span / 8_192.0).clamp(1e-4, 2e-3);
        let (delta, alpha_q, mut band, p_above, _) =
            self.dp_band(g, thresh - 16.0 * g, self.max_score + g);
        let mut acc = p_above;
        for idx in (0..band.len()).rev() {
            acc += band[idx];
            band[idx] = acc.clamp(0.0, 1.0);
        }
        while band.len() > 1 && band.last().copied().unwrap_or(0.0) == 0.0 {
            band.pop();
        }
        TailCdfTable {
            base_q: alpha_q,
            delta,
            inv_g: 1.0 / g,
            cdf: band,
        }
    }
}

pub(super) struct TailCdfTable {
    pub(super) base_q: i64,
    pub(super) delta: f64,
    pub(super) inv_g: f64,
    pub(super) cdf: Vec<f64>,
}

impl TailCdfTable {
    #[inline(always)]
    pub(super) fn lookup_pvalue(&self, score: f64) -> f32 {
        if self.cdf.is_empty() {
            return 0.0;
        }
        let q = ((score - self.delta) * self.inv_g + 1e-9).floor() as i64;
        if q <= self.base_q {
            return self.cdf[0] as f32;
        }
        let idx = (q - self.base_q) as usize;
        if idx >= self.cdf.len() {
            *self.cdf.last().unwrap() as f32
        } else {
            self.cdf[idx] as f32
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_motifs_score_thresholds(
    log_odds: BlRaggedView,
    k_alpha: usize,
    bg_ptr: *const f32,
    pvalues_ptr: *const f32,
    out_thresholds_ptr: *mut f32,
) {
    let n_motifs = log_odds.n_records;
    let total_len = log_odds.data_len;
    if n_motifs == 0
        || k_alpha == 0
        || log_odds.data.is_null()
        || log_odds.offsets.is_null()
        || log_odds.lengths.is_null()
        || bg_ptr.is_null()
        || pvalues_ptr.is_null()
        || out_thresholds_ptr.is_null()
    {
        return;
    }
    let Some(total_elems) = total_len.checked_mul(k_alpha) else {
        return;
    };
    let offsets = unsafe { log_odds.offsets_slice() };
    let lengths = unsafe { log_odds.lengths_slice() };
    let log_odds = unsafe { slice_or_empty(log_odds.data as *const f32, total_elems) };
    let bg = unsafe { slice_or_empty(bg_ptr, k_alpha) };
    let pvals = unsafe { slice_or_empty(pvalues_ptr, n_motifs) };
    let out_p = SendMutPtr(out_thresholds_ptr);

    parallel_for(n_motifs, 1, |ms, me| {
        for m in ms..me {
            let off = offsets[m].max(0) as usize;
            let ln = lengths[m].max(0) as usize;
            if ln == 0 || off + ln > total_len {
                unsafe { *out_p.ptr().add(m) = 0.0 };
                continue;
            }
            let prep = PreparedPssm::new(
                &log_odds[off * k_alpha..(off + ln) * k_alpha],
                ln,
                k_alpha,
                bg,
            );
            let th = prep.pvalue_to_score(f64::from(pvals[m]));
            unsafe { *out_p.ptr().add(m) = th as f32 };
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_motifs_pvalues(
    log_odds: BlRaggedView,
    k_alpha: usize,
    bg_ptr: *const f32,
    scores_ptr: *const f32,
    motif_indices_ptr: *const u32,
    n_queries: usize,
    out_pvalues_ptr: *mut f32,
) {
    let n_motifs = log_odds.n_records;
    let total_len = log_odds.data_len;
    if n_queries == 0
        || n_motifs == 0
        || k_alpha == 0
        || log_odds.data.is_null()
        || log_odds.offsets.is_null()
        || log_odds.lengths.is_null()
        || bg_ptr.is_null()
        || scores_ptr.is_null()
        || motif_indices_ptr.is_null()
        || out_pvalues_ptr.is_null()
    {
        return;
    }
    let Some(total_elems) = total_len.checked_mul(k_alpha) else {
        return;
    };
    let offsets = unsafe { log_odds.offsets_slice() };
    let lengths = unsafe { log_odds.lengths_slice() };
    let log_odds = unsafe { slice_or_empty(log_odds.data as *const f32, total_elems) };
    let bg = unsafe { slice_or_empty(bg_ptr, k_alpha) };
    let scores = unsafe { slice_or_empty(scores_ptr, n_queries) };
    let m_idx = unsafe { slice_or_empty(motif_indices_ptr, n_queries) };
    let out_pv = unsafe { slice_mut_or_empty(out_pvalues_ptr, n_queries) };

    let preps: Vec<Option<PreparedPssm>> = (0..n_motifs)
        .map(|m| {
            let off = offsets[m].max(0) as usize;
            let ln = lengths[m].max(0) as usize;
            if ln == 0 || off + ln > total_len {
                None
            } else {
                Some(PreparedPssm::new(
                    &log_odds[off * k_alpha..(off + ln) * k_alpha],
                    ln,
                    k_alpha,
                    bg,
                ))
            }
        })
        .collect();

    let p_out = SendMutPtr(out_pv.as_mut_ptr());
    parallel_for(n_queries, 32, |qs, qe| {
        for q in qs..qe {
            let mi = m_idx[q] as usize;
            let pv = if mi < preps.len()
                && let Some(ref prep) = preps[mi]
            {
                prep.score_to_pvalue(f64::from(scores[q])) as f32
            } else {
                1.0f32
            };
            unsafe { *p_out.ptr().add(q) = pv };
        }
    });
}
