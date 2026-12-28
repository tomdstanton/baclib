//! Shared C-ABI `ErrorModel` view (`BlErrorModelView`), homopolymer run-length helpers,
//! and single-pass parallel empirical error-model fitting (`bl_error_model_fit`).

use crate::seq::align::pileup::extract::{
    AlnTargetBuckets, BaseObs, BlAlnInputView, TemplateExtractScratch,
};
use crate::soa::buf::slice_or_empty;
use crate::soa::pool::parallel_map_init;
use wide::f64x4;

pub(crate) const HP_LUT_LEN: usize = 32;
pub(crate) const POS_BINS: usize = 32;
pub(crate) const PHRED_FIT_BINS: usize = 94;
pub(crate) const MAX_REGIMES: usize = 4;

/// Borrowed C-ABI view of an `ErrorModel` passed into simulation and variant-calling kernels.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlErrorModelView {
    pub sub_rate: f64,
    pub ins_rate: f64,
    pub del_rate: f64,
    pub indel_extend: f64,
    pub sub_spectrum_ptr: *const f32,
    pub homopolymer_scale_ptr: *const f32,
    pub pos_qual_mean_ptr: *const f32,
    pub pos_qual_std_ptr: *const f32,
    pub phred_err_lut_ptr: *const f64,
    pub n_syms: usize,
    pub is_neutral: u8,
    pub regime_trans_ptr: *const f32,
    pub regime_params_ptr: *const f32,
    pub n_regimes: usize,
}

/// Safe Rust borrowed slice representation of [`BlErrorModelView`] (Sync across Rayon workers).
#[derive(Copy, Clone)]
pub(crate) struct ErrorModelRef<'a> {
    pub sub_rate: f64,
    pub ins_rate: f64,
    pub del_rate: f64,
    pub indel_extend: f64,
    pub sub_spectrum: &'a [f32],
    pub homopolymer_scale: &'a [f32],
    pub pos_qual_mean: &'a [f32],
    pub pos_qual_std: &'a [f32],
    pub phred_err_lut: &'a [f64],
    pub n_syms: usize,
    pub is_neutral: bool,
    pub regime_trans: &'a [f32],
    pub regime_params: &'a [f32],
    pub n_regimes: usize,
}

impl<'a> ErrorModelRef<'a> {
    /// Convert a raw [`BlErrorModelView`] into a borrowed slice-backed view.
    ///
    /// # Safety
    /// Non-null pointers inside `v` must stay valid for `'a` with lengths `n_syms^2`, 32, 32, 32, 256, `S^2`, `4S`.
    pub(crate) unsafe fn from_raw(v: &BlErrorModelView) -> Self {
        let sub_len = v.n_syms.saturating_mul(v.n_syms);
        let s_raw = v.n_regimes.clamp(1, MAX_REGIMES);
        let has_reg =
            !v.regime_trans_ptr.is_null() && !v.regime_params_ptr.is_null() && v.n_regimes >= 1;
        let n_regimes = if has_reg { s_raw } else { 1 };
        Self {
            sub_rate: v.sub_rate.max(0.0),
            ins_rate: v.ins_rate.max(0.0),
            del_rate: v.del_rate.max(0.0),
            indel_extend: v.indel_extend.clamp(0.0, 0.999),
            sub_spectrum: if !v.sub_spectrum_ptr.is_null() && sub_len > 0 {
                unsafe { slice_or_empty(v.sub_spectrum_ptr, sub_len) }
            } else {
                &[]
            },
            homopolymer_scale: unsafe { slice_or_empty(v.homopolymer_scale_ptr, HP_LUT_LEN) },
            pos_qual_mean: unsafe { slice_or_empty(v.pos_qual_mean_ptr, POS_BINS) },
            pos_qual_std: unsafe { slice_or_empty(v.pos_qual_std_ptr, POS_BINS) },
            phred_err_lut: unsafe { slice_or_empty(v.phred_err_lut_ptr, 256) },
            n_syms: v.n_syms,
            is_neutral: v.is_neutral != 0,
            regime_trans: if has_reg {
                unsafe { slice_or_empty(v.regime_trans_ptr, n_regimes * n_regimes) }
            } else {
                &[]
            },
            regime_params: if has_reg {
                unsafe { slice_or_empty(v.regime_params_ptr, n_regimes * 4) }
            } else {
                &[]
            },
            n_regimes,
        }
    }

    /// Stationary regime occupancy probabilities via power iteration (`[1, 0, 0, 0]` when `S == 1`).
    pub(crate) fn stationary_regimes(&self) -> [f64; MAX_REGIMES] {
        let mut pi = [0.0f64; MAX_REGIMES];
        let s = self.n_regimes.clamp(1, MAX_REGIMES);
        if s <= 1 || self.regime_trans.len() < s * s {
            pi[0] = 1.0;
            return pi;
        }
        for p in pi.iter_mut().take(s) {
            *p = 1.0 / (s as f64);
        }
        for _ in 0..32 {
            let mut next = [0.0f64; MAX_REGIMES];
            for a in 0..s {
                let row = &self.regime_trans[a * s..(a + 1) * s];
                for b in 0..s {
                    next[b] += pi[a] * f64::from(row[b]).max(0.0);
                }
            }
            let sum: f64 = next[..s].iter().sum();
            if sum > 0.0 {
                for b in 0..s {
                    pi[b] = next[b] / sum;
                }
            }
        }
        pi
    }

    #[inline(always)]
    pub(crate) fn regime_param(&self, s: usize) -> (f64, f64, f64, f64) {
        let base = s.saturating_mul(4);
        if base + 3 < self.regime_params.len() {
            let qs = f64::from(self.regime_params[base]);
            let ss = f64::from(self.regime_params[base + 1]).max(1e-6);
            let is = f64::from(self.regime_params[base + 2]).max(1e-6);
            let ds = f64::from(self.regime_params[base + 3]).max(1e-6);
            (if qs.is_finite() { qs } else { 0.0 }, ss, is, ds)
        } else {
            (0.0, 1.0, 1.0, 1.0)
        }
    }

    #[inline(always)]
    pub(crate) fn phred_err(&self, q: u8) -> f64 {
        if let Some(&e) = self.phred_err_lut.get(usize::from(q))
            && e.is_finite()
            && e > 0.0
        {
            return e.clamp(1e-12, 1.0);
        }
        10.0_f64.powf(-f64::from(q.clamp(1, 93)) / 10.0)
    }

    #[inline(always)]
    pub(crate) fn hp_scale(&self, h: usize) -> f64 {
        let Some(&last_ok) = self
            .homopolymer_scale
            .get(h.min(self.homopolymer_scale.len().saturating_sub(1)))
        else {
            return 1.0;
        };
        let s = f64::from(last_ok);
        if s.is_finite() && s > 0.0 { s } else { 1.0 }
    }

    #[inline(always)]
    pub(crate) fn sub_prob(&self, ref_sym: usize, alt_sym: usize) -> f64 {
        let k = self.n_syms;
        if k > 1
            && ref_sym < k
            && alt_sym < k
            && ref_sym != alt_sym
            && let Some(&p) = self.sub_spectrum.get(ref_sym * k + alt_sym)
            && p.is_finite()
            && p > 0.0
        {
            return f64::from(p).clamp(1e-9, 1.0);
        }
        1.0 / (k.saturating_sub(1).max(1) as f64)
    }

    #[inline]
    pub(crate) fn calibrate_mean_qual(&self, mean_q: f64) -> f64 {
        if self.is_neutral {
            return mean_q;
        }
        let q_i = (mean_q.round() as i32).clamp(1, 93) as u8;
        (-10.0 * self.phred_err(q_i).log10()).clamp(1.0, 93.0)
    }

    #[inline]
    pub(crate) fn calibrate_snp_qual(
        &self,
        raw_q: u8,
        seq_ref: usize,
        seq_alt: usize,
        n_syms: usize,
    ) -> u8 {
        let q_clamped = raw_q.clamp(1, 93);
        if self.is_neutral {
            return q_clamped;
        }
        let eps = self.phred_err(q_clamped);
        let tot = (self.sub_rate + self.ins_rate + self.del_rate).max(1e-12);
        let alt_scale = n_syms.saturating_sub(1).max(1) as f64;
        let eps_alt =
            (eps * (self.sub_rate / tot).clamp(1e-6, 1.0) * self.sub_prob(seq_ref, seq_alt))
                .clamp(1e-12, 0.33);
        ((-10.0 * (alt_scale * eps_alt).clamp(1e-12, 0.99).log10()).round() as i32).clamp(1, 93)
            as u8
    }

    #[inline]
    pub(crate) fn calibrate_indel_qual(
        &self,
        raw_q: u8,
        is_del: bool,
        indel_len: usize,
        hp_len: usize,
    ) -> u8 {
        let q_clamped = raw_q.clamp(1, 93);
        if self.is_neutral {
            return q_clamped;
        }
        let eps = self.phred_err(q_clamped);
        let tot = (self.sub_rate + self.ins_rate + self.del_rate).max(1e-12);
        let base_rate = if is_del { self.del_rate } else { self.ins_rate };
        let ext = self.indel_extend.clamp(1e-6, 0.99);
        let len_prob =
            ((1.0 - ext) * ext.powi((indel_len.saturating_sub(1)).min(64) as i32)).max(1e-9);
        let eps_alt = (eps * (base_rate / tot).clamp(1e-6, 1.0) * self.hp_scale(hp_len) * len_prob)
            .clamp(1e-12, 0.49);
        ((-10.0 * eps_alt.log10()).round() as i32).clamp(1, 93) as u8
    }
}

/// Compute maximal contiguous homopolymer run length (clamped to 31) covering each base in `seq`.
pub(crate) fn compute_homopolymer_lengths(
    seq: &[u8],
    kmer_lut: &[u8; 256],
    n_syms: usize,
    out: &mut Vec<u8>,
) {
    let n = seq.len();
    out.clear();
    out.resize(n, 1);
    let mut i = 0usize;
    while i < n {
        let s = kmer_lut[seq[i] as usize];
        if (s as usize) >= n_syms {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n && kmer_lut[seq[j] as usize] == s {
            j += 1;
        }
        out[i..j].fill((j - i).min(HP_LUT_LEN - 1) as u8);
        i = j;
    }
}

/// Determine reference homopolymer run length associated with a left-aligned indel.
#[inline]
pub(crate) fn indel_homopolymer_len(
    t_seq: &[u8],
    hp_lens: &[u8],
    kmer_lut: &[u8; 256],
    n_syms: usize,
    pos: usize,
    ref_len: usize,
    alt: &[u8],
) -> usize {
    let t_len = t_seq.len();
    if t_len == 0 || hp_lens.len() < t_len {
        return 1;
    }
    if ref_len > 0 {
        if pos >= t_len {
            return 1;
        }
        let s0 = kmer_lut[t_seq[pos] as usize];
        let end = pos.saturating_add(ref_len).min(t_len);
        if (s0 as usize) < n_syms && t_seq[pos..end].iter().all(|&b| kmer_lut[b as usize] == s0) {
            return usize::from(hp_lens[pos]);
        }
        return 1;
    }
    if alt.is_empty() {
        return 1;
    }
    let s0 = kmer_lut[alt[0] as usize];
    if (s0 as usize) >= n_syms || !alt.iter().all(|&b| kmer_lut[b as usize] == s0) {
        return 1;
    }
    let left = if pos > 0 && pos - 1 < t_len && kmer_lut[t_seq[pos - 1] as usize] == s0 {
        usize::from(hp_lens[pos - 1])
    } else {
        1
    };
    let right = if pos < t_len && kmer_lut[t_seq[pos] as usize] == s0 {
        usize::from(hp_lens[pos])
    } else {
        1
    };
    left.max(right)
}

#[derive(Default)]
struct FitWorkerScratch {
    extract: TemplateExtractScratch,
    hp_lens: Vec<u8>,
    site_depth: Vec<f64>,
    site_alt: Vec<f64>,
    masked: Vec<u8>,
    bases: Vec<(u32, u8, u8, u8, f32)>,
    indels: Vec<(u32, u32, u32, u8, u8, f32)>,
}

struct TargetFitAccum {
    scalars: [f64; 5],
    sub_counts: Vec<f64>,
    hp_exposure: [f64; HP_LUT_LEN],
    hp_indel_events: [f64; HP_LUT_LEN],
    phred_obs: [f64; PHRED_FIT_BINS],
    phred_err: [f64; PHRED_FIT_BINS],
    phred_indel: [f64; PHRED_FIT_BINS],
    used_queries: Vec<u32>,
}

#[allow(clippy::too_many_arguments)]
fn fit_markov_regimes(
    quals_all: &[u8],
    q_offs: &[i32],
    q_lens: &[i32],
    seen_q: &[bool],
    bin_mean: &[f64; POS_BINS],
    global_mean_q: f64,
    phred_err: &[f64; PHRED_FIT_BINS],
    phred_indel: &[f64; PHRED_FIT_BINS],
    base_ind_frac: f64,
    s_req: usize,
    out_tr: &mut [f64],
    out_pa: &mut [f64],
) -> bool {
    let s = s_req.clamp(2, MAX_REGIMES);
    let mut slices: Vec<(usize, usize)> = Vec::new();
    let mut total_bp = 0usize;
    for (qi, &used) in seen_q.iter().enumerate() {
        if !used {
            continue;
        }
        let off = q_offs[qi].max(0) as usize;
        let end = off
            .saturating_add(q_lens[qi].max(0) as usize)
            .min(quals_all.len());
        if end >= off + 4 {
            slices.push((off, end - off));
            total_bp += end - off;
        }
    }
    if slices.is_empty() || total_bp < 32 {
        return false;
    }
    let stride = (total_bp / 250_000).max(1);
    let mut dq_sq = 0.0f64;
    let mut dq_cnt = 0.0f64;
    for &(off, ln) in slices.iter().step_by(stride) {
        for (j, &qb) in quals_all[off..off + ln].iter().enumerate() {
            let b = ((j * POS_BINS) / ln).min(POS_BINS - 1);
            let dq = f64::from(qb.min(93)) - bin_mean[b];
            dq_sq += dq * dq;
            dq_cnt += 1.0;
        }
    }
    let sd = (dq_sq / dq_cnt.max(1.0)).sqrt().max(1.5);
    let seed_mult = [0.5, -1.6, -3.2, -4.6];
    let mut mu = [0.0f64; MAX_REGIMES];
    let mut var = [1.0f64; MAX_REGIMES];
    let mut pi = [0.0f64; MAX_REGIMES];
    let mut trans = [[0.0f64; MAX_REGIMES]; MAX_REGIMES];
    for a in 0..s {
        mu[a] = seed_mult[a] * sd;
        var[a] = (sd * 0.6).max(1.5).powi(2);
        pi[a] = 1.0 / (s as f64);
        for b in 0..s {
            trans[a][b] = if a == b {
                0.96
            } else {
                0.04 / ((s - 1) as f64)
            };
        }
    }

    let mut active = [0.0f64; MAX_REGIMES];
    for slot in active.iter_mut().take(s) {
        *slot = 1.0;
    }
    let active_v = f64x4::from(active);
    let mut emit_buf: Vec<f64x4> = Vec::new();
    let mut alpha_buf: Vec<f64x4> = Vec::new();
    let mut scale_buf: Vec<f64> = Vec::new();

    for _ in 0..6 {
        let mut g_sum = [0.0f64; MAX_REGIMES];
        let mut g_dq = [0.0f64; MAX_REGIMES];
        let mut g_dq2 = [0.0f64; MAX_REGIMES];
        let mut pi_sum = [0.0f64; MAX_REGIMES];
        let mut xi_sum = [[0.0f64; MAX_REGIMES]; MAX_REGIMES];
        let mut t_cols = [f64x4::ZERO; MAX_REGIMES];
        let mut t_rows = [f64x4::ZERO; MAX_REGIMES];
        for a in 0..s {
            t_rows[a] = f64x4::from(trans[a]);
            t_cols[a] = f64x4::from([trans[0][a], trans[1][a], trans[2][a], trans[3][a]]);
        }
        let pi_v = f64x4::from(pi);

        for &(off, ln) in slices.iter().step_by(stride) {
            let qs = &quals_all[off..off + ln];
            emit_buf.resize(ln, f64x4::ZERO);
            alpha_buf.resize(ln, f64x4::ZERO);
            scale_buf.resize(ln, 1.0);
            for (j, &qb) in qs.iter().enumerate() {
                let b = ((j * POS_BINS) / ln).min(POS_BINS - 1);
                let dq = f64::from(qb.min(93)) - bin_mean[b];
                let mut lp = [f64::NEG_INFINITY; MAX_REGIMES];
                let mut mx = f64::NEG_INFINITY;
                for k in 0..s {
                    let d = dq - mu[k];
                    lp[k] = -0.5 * (var[k].ln() + (d * d) / var[k]);
                    mx = mx.max(lp[k]);
                }
                let mut em = [0.0f64; MAX_REGIMES];
                for k in 0..s {
                    em[k] = (lp[k] - mx).exp().max(1e-12);
                }
                emit_buf[j] = f64x4::from(em);
            }

            let a0 = pi_v * emit_buf[0];
            let c0 = 1.0 / a0.reduce_add().max(1e-300);
            alpha_buf[0] = a0 * f64x4::splat(c0);
            scale_buf[0] = c0;
            for t in 1..ln {
                let prev = alpha_buf[t - 1];
                let pred = f64x4::from([
                    (prev * t_cols[0]).reduce_add(),
                    (prev * t_cols[1]).reduce_add(),
                    (prev * t_cols[2]).reduce_add(),
                    (prev * t_cols[3]).reduce_add(),
                ]);
                let at = pred * emit_buf[t];
                let ct = 1.0 / at.reduce_add().max(1e-300);
                alpha_buf[t] = at * f64x4::splat(ct);
                scale_buf[t] = ct;
            }

            let mut beta = active_v;
            let last_b = ((ln - 1) * POS_BINS / ln).min(POS_BINS - 1);
            let last_dq = f64::from(qs[ln - 1].min(93)) - bin_mean[last_b];
            let g_last = alpha_buf[ln - 1].to_array();
            for k in 0..s {
                g_sum[k] += g_last[k];
                g_dq[k] += g_last[k] * last_dq;
                g_dq2[k] += g_last[k] * last_dq * last_dq;
            }
            for t in (0..ln - 1).rev() {
                let eb = emit_buf[t + 1] * beta;
                let eb_a = eb.to_array();
                let at_a = alpha_buf[t].to_array();
                let ct1 = scale_buf[t + 1];
                for a in 0..s {
                    let wa = at_a[a] * ct1;
                    for b in 0..s {
                        xi_sum[a][b] += wa * trans[a][b] * eb_a[b];
                    }
                }
                beta = f64x4::from([
                    (t_rows[0] * eb).reduce_add(),
                    (t_rows[1] * eb).reduce_add(),
                    (t_rows[2] * eb).reduce_add(),
                    (t_rows[3] * eb).reduce_add(),
                ]) * f64x4::splat(ct1);
                let g_raw = alpha_buf[t] * beta;
                let g_norm = g_raw.reduce_add().max(1e-300);
                let ga = (g_raw * f64x4::splat(1.0 / g_norm)).to_array();
                let b_idx = ((t * POS_BINS) / ln).min(POS_BINS - 1);
                let dq = f64::from(qs[t].min(93)) - bin_mean[b_idx];
                for k in 0..s {
                    g_sum[k] += ga[k];
                    g_dq[k] += ga[k] * dq;
                    g_dq2[k] += ga[k] * dq * dq;
                    if t == 0 {
                        pi_sum[k] += ga[k];
                    }
                }
            }
        }

        let pi_tot: f64 = pi_sum[..s].iter().sum::<f64>() + 1e-3 * (s as f64);
        for a in 0..s {
            pi[a] = (pi_sum[a] + 1e-3) / pi_tot;
            let row_tot: f64 = xi_sum[a][..s].iter().sum::<f64>() + 1e-3 * (s as f64);
            for b in 0..s {
                trans[a][b] = (xi_sum[a][b] + 1e-3) / row_tot;
            }
            if g_sum[a] > 1e-3 {
                let m = g_dq[a] / g_sum[a];
                mu[a] = m;
                var[a] = (g_dq2[a] / g_sum[a] - m * m).max(1.0);
            }
        }
    }

    let mut order: [usize; MAX_REGIMES] = [0, 1, 2, 3];
    order[..s].sort_by(|&a, &b| mu[b].total_cmp(&mu[a]));
    let mut s_tr = [[0.0f64; MAX_REGIMES]; MAX_REGIMES];
    let mut s_mu = [0.0f64; MAX_REGIMES];
    for a in 0..s {
        s_mu[a] = mu[order[a]];
        for b in 0..s {
            s_tr[a][b] = trans[order[a]][order[b]];
        }
    }
    let mut stat = [0.0f64; MAX_REGIMES];
    for st in stat.iter_mut().take(s) {
        *st = 1.0 / (s as f64);
    }
    for _ in 0..32 {
        let mut next = [0.0f64; MAX_REGIMES];
        for a in 0..s {
            for b in 0..s {
                next[b] += stat[a] * s_tr[a][b];
            }
        }
        let sm: f64 = next[..s].iter().sum();
        if sm > 0.0 {
            for b in 0..s {
                stat[b] = next[b] / sm;
            }
        }
    }
    let mean_shift: f64 = (0..s).map(|k| stat[k] * s_mu[k]).sum();
    for k in 0..s {
        s_mu[k] -= mean_shift;
    }

    for a in 0..s {
        for b in 0..s {
            out_tr[a * MAX_REGIMES + b] = s_tr[a][b];
        }
        let q_eff = (global_mean_q + s_mu[a]).round().clamp(2.0, 93.0) as usize;
        let lo = q_eff.saturating_sub(2);
        let hi = (q_eff + 2).min(PHRED_FIT_BINS - 1);
        let win_err: f64 = phred_err[lo..=hi].iter().sum();
        let win_ind: f64 = phred_indel[lo..=hi].iter().sum();
        let (sub_sc, ind_sc) = if win_err >= 5.0 && base_ind_frac > 1e-4 && base_ind_frac < 0.9999 {
            let f_ind = (win_ind / win_err).clamp(0.01, 0.99);
            (
                ((1.0 - f_ind) / (1.0 - base_ind_frac)).clamp(0.25, 12.0),
                (f_ind / base_ind_frac).clamp(0.25, 12.0),
            )
        } else {
            (1.0, 1.0)
        };
        out_pa[a * 4] = s_mu[a];
        out_pa[a * 4 + 1] = sub_sc;
        out_pa[a * 4 + 2] = ind_sc;
        out_pa[a * 4 + 3] = ind_sc;
    }
    true
}

/// Fit empirical substitution, indel, homopolymer, positional quality, Phred-calibration, and
/// Markov regime tallies into one caller-allocated `f64` summary buffer (`5 + K^2 + 381` elements).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_error_model_fit(
    aln_ptr: *const BlAlnInputView,
    max_site_af: f64,
    min_site_depth: u32,
    mask_variants: u8,
    n_regimes: usize,
    out_ptr: *mut f64,
    out_len: usize,
) {
    if aln_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let aln = unsafe { &*aln_ptr };
    let k = aln.n_syms;
    let k2 = k.saturating_mul(k);
    let need = 5
        + k2
        + HP_LUT_LEN * 2
        + POS_BINS * 3
        + PHRED_FIT_BINS * 2
        + 1
        + MAX_REGIMES * (MAX_REGIMES + 4);
    if out_len < need {
        return;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, need) };
    out.fill(0.0);

    let n_targets = aln.targets.n_seqs;
    if n_targets == 0
        || aln.cigars.n_records == 0
        || k < 2
        || aln.kmer_lut_ptr.is_null()
        || aln.comp_lut_ptr.is_null()
    {
        return;
    }

    let buckets = unsafe { AlnTargetBuckets::prepare(aln) };
    let kmer_lut = buckets.kmer_lut;
    let comp_lut = buckets.comp_lut;
    let mut comp_kmer = [k as u8; 256];
    for b in 0..256usize {
        comp_kmer[b] = kmer_lut[comp_lut[b] as usize];
    }
    let targets = aln.targets;
    let mask_vars = mask_variants != 0;
    let min_dp = f64::from(min_site_depth.max(1));
    let max_af = max_site_af.clamp(0.0, 1.0);

    let per_target = parallel_map_init(n_targets, FitWorkerScratch::default, |sc, ti| {
        let mut acc = TargetFitAccum {
            scalars: [0.0; 5],
            sub_counts: vec![0.0; k2],
            hp_exposure: [0.0; HP_LUT_LEN],
            hp_indel_events: [0.0; HP_LUT_LEN],
            phred_obs: [0.0; PHRED_FIT_BINS],
            phred_err: [0.0; PHRED_FIT_BINS],
            phred_indel: [0.0; PHRED_FIT_BINS],
            used_queries: Vec::new(),
        };
        let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
        let t_len = t_seq.len();
        if t_len == 0 || !buckets.target_has_alns(ti) {
            return acc;
        }

        compute_homopolymer_lengths(t_seq, kmer_lut, k, &mut sc.hp_lens);
        sc.bases.clear();
        sc.indels.clear();
        sc.masked.clear();
        sc.masked.resize(t_len, 0);
        if mask_vars {
            sc.site_depth.clear();
            sc.site_depth.resize(t_len, 0.0);
            sc.site_alt.clear();
            sc.site_alt.resize(t_len, 0.0);
        }

        let hp_lens = &sc.hp_lens;
        let sd = &mut sc.site_depth;
        let sa = &mut sc.site_alt;
        let bases_buf = &mut sc.bases;
        let indels_buf = &mut sc.indels;
        buckets.for_each_template(ti, t_seq, &mut sc.extract, |tpl| {
            let mut push_bases = |obs_slice: &[BaseObs], w: f64| {
                for &obs in obs_slice {
                    let p = obs.t_pos as usize;
                    if p >= t_len || (obs.sym as usize) >= k {
                        continue;
                    }
                    let rs = kmer_lut[t_seq[p] as usize];
                    if (rs as usize) >= k {
                        continue;
                    }
                    if mask_vars {
                        sd[p] += w;
                        if obs.sym != rs {
                            sa[p] += w;
                        }
                    }
                    let (sr, sq) = if obs.is_rev {
                        let cr = comp_kmer[t_seq[p] as usize];
                        let cq = comp_kmer[obs.raw_base as usize];
                        if (cr as usize) < k && (cq as usize) < k {
                            (cr, cq)
                        } else {
                            (rs, obs.sym)
                        }
                    } else {
                        (rs, obs.sym)
                    };
                    bases_buf.push((
                        obs.t_pos,
                        sr,
                        sq,
                        obs.qual.min((PHRED_FIT_BINS - 1) as u8),
                        w as f32,
                    ));
                }
            };
            if tpl.meta1.is_some() {
                acc.used_queries.push(buckets.q_idx[tpl.a1]);
                push_bases(tpl.bases1, tpl.w1);
            }
            if let Some((a2, w2, meta2, bases2, _)) = tpl.mate
                && meta2.is_some()
            {
                acc.used_queries.push(buckets.q_idx[a2]);
                push_bases(bases2, w2);
            }
            tpl.for_each_indel(|ind| {
                let p = ind.pos as usize;
                let rl = ind.ref_len as usize;
                let al = ind.alt.len();
                if mask_vars {
                    let pc = p.min(t_len - 1);
                    let w = f64::from(ind.weight);
                    if rl > 0 {
                        for idx in pc..pc.saturating_add(rl).min(t_len) {
                            sd[idx] += w;
                            sa[idx] += w;
                        }
                    } else {
                        sa[pc] += w;
                    }
                }
                if (rl == 0) != (al == 0) {
                    let h = indel_homopolymer_len(t_seq, hp_lens, kmer_lut, k, p, rl, ind.alt)
                        .min(HP_LUT_LEN - 1) as u8;
                    indels_buf.push((
                        ind.pos,
                        ind.ref_len,
                        al as u32,
                        h,
                        ind.qual.min((PHRED_FIT_BINS - 1) as u8),
                        ind.weight,
                    ));
                }
            });
        });

        if mask_vars {
            for p in 0..t_len {
                if sc.site_depth[p] >= min_dp && (sc.site_alt[p] / sc.site_depth[p]) >= max_af {
                    sc.masked[p] = 1;
                }
            }
        }

        for &(tp, sr, sq, q, wf) in &sc.bases {
            let p = tp as usize;
            if sc.masked[p] != 0 {
                continue;
            }
            let w = f64::from(wf);
            acc.scalars[0] += 1.0;
            acc.sub_counts[(sr as usize) * k + (sq as usize)] += w;
            acc.hp_exposure[usize::from(sc.hp_lens[p]).min(HP_LUT_LEN - 1)] += w;
            acc.phred_obs[usize::from(q)] += w;
            if sr != sq {
                acc.phred_err[usize::from(q)] += w;
            }
        }
        for &(pos, rl, al, h, q, wf) in &sc.indels {
            let p = pos as usize;
            let is_masked = if rl > 0 {
                p < t_len
                    && sc.masked[p..p.saturating_add(rl as usize).min(t_len)]
                        .iter()
                        .any(|&m| m != 0)
            } else {
                p < t_len && sc.masked[p] != 0
            };
            if is_masked {
                continue;
            }
            let w = f64::from(wf);
            if rl == 0 {
                acc.scalars[1] += 1.0;
                acc.scalars[2] += f64::from(al);
            } else {
                acc.scalars[3] += 1.0;
                acc.scalars[4] += f64::from(rl);
            }
            acc.hp_indel_events[usize::from(h)] += w;
            acc.phred_obs[usize::from(q)] += w;
            acc.phred_err[usize::from(q)] += w;
            acc.phred_indel[usize::from(q)] += w;
        }
        acc
    });

    let o_sub = 5;
    let o_hpe = o_sub + k2;
    let o_hpi = o_hpe + HP_LUT_LEN;
    let o_pc = o_hpi + HP_LUT_LEN;
    let o_ps = o_pc + POS_BINS;
    let o_ps2 = o_ps + POS_BINS;
    let o_po = o_ps2 + POS_BINS;
    let o_pe = o_po + PHRED_FIT_BINS;
    let o_rok = o_pe + PHRED_FIT_BINS;
    let o_rtr = o_rok + 1;
    let o_rpa = o_rtr + MAX_REGIMES * MAX_REGIMES;
    let mut seen_q = vec![false; aln.queries.n_seqs];
    let mut phred_err_tot = [0.0f64; PHRED_FIT_BINS];
    let mut phred_ind_tot = [0.0f64; PHRED_FIT_BINS];

    for acc in per_target {
        for i in 0..5 {
            out[i] += acc.scalars[i];
        }
        for i in 0..k2 {
            out[o_sub + i] += acc.sub_counts[i];
        }
        for b in 0..HP_LUT_LEN {
            out[o_hpe + b] += acc.hp_exposure[b];
            out[o_hpi + b] += acc.hp_indel_events[b];
        }
        for q in 0..PHRED_FIT_BINS {
            out[o_po + q] += acc.phred_obs[q];
            out[o_pe + q] += acc.phred_err[q];
            phred_err_tot[q] += acc.phred_err[q];
            phred_ind_tot[q] += acc.phred_indel[q];
        }
        for qi in acc.used_queries {
            if let Some(slot) = seen_q.get_mut(qi as usize) {
                *slot = true;
            }
        }
    }

    if let Some(quals_all) = buckets.quals_all {
        let q_offs = unsafe { slice_or_empty(aln.queries.offsets, aln.queries.n_seqs) };
        let q_lens = unsafe { slice_or_empty(aln.queries.lengths, aln.queries.n_seqs) };
        for (qi, &used) in seen_q.iter().enumerate() {
            if !used {
                continue;
            }
            let off = q_offs[qi].max(0) as usize;
            let end = off
                .saturating_add(q_lens[qi].max(0) as usize)
                .min(quals_all.len());
            if off >= end {
                continue;
            }
            let qslice = &quals_all[off..end];
            let l_eff = qslice.len();
            for (j, &qb) in qslice.iter().enumerate() {
                let bin = ((j * POS_BINS) / l_eff).min(POS_BINS - 1);
                let qf = f64::from(qb.min(93));
                out[o_pc + bin] += 1.0;
                out[o_ps + bin] += qf;
                out[o_ps2 + bin] += qf * qf;
            }
        }
        if n_regimes.clamp(1, MAX_REGIMES) > 1 {
            let tot_q_cnt: f64 = out[o_pc..o_ps].iter().sum();
            let tot_q_sum: f64 = out[o_ps..o_ps2].iter().sum();
            let g_mean_q = if tot_q_cnt > 0.0 {
                tot_q_sum / tot_q_cnt
            } else {
                20.0
            };
            let mut bin_mean = [g_mean_q; POS_BINS];
            for b in 0..POS_BINS {
                if out[o_pc + b] > 0.0 {
                    bin_mean[b] = out[o_ps + b] / out[o_pc + b];
                }
            }
            let err_sum: f64 = phred_err_tot.iter().sum();
            let ind_sum: f64 = phred_ind_tot.iter().sum();
            let base_ind_frac = if err_sum > 0.0 {
                ind_sum / err_sum
            } else {
                0.5
            };
            let mut rtr = [0.0f64; MAX_REGIMES * MAX_REGIMES];
            let mut rpa = [0.0f64; MAX_REGIMES * 4];
            if fit_markov_regimes(
                quals_all,
                q_offs,
                q_lens,
                &seen_q,
                &bin_mean,
                g_mean_q,
                &phred_err_tot,
                &phred_ind_tot,
                base_ind_frac,
                n_regimes,
                &mut rtr,
                &mut rpa,
            ) {
                out[o_rok] = 1.0;
                out[o_rtr..o_rpa].copy_from_slice(&rtr);
                out[o_rpa..o_rpa + MAX_REGIMES * 4].copy_from_slice(&rpa);
            }
        }
    }
}
