//! Prokaryotic Phred error-likelihood scoring (`breseq` / Li 2011) and read-backed micro-haplotype phasing.

use crate::seq::variants::{
    TargetVarMeta, TargetVarsBatch, VAR_MODE_CONTINUOUS, VAR_PHASE_ALIGNMENT, VAR_PHASE_NONE,
};

#[derive(Copy, Clone)]
pub(crate) struct VariantCallParams {
    pub prior: f64,
    pub min_qual: f64,
    pub min_alt_count: f64,
    pub min_af: f64,
    pub phase_window: i32,
    pub mode: u8,
    pub phasing: u8,
}

pub(crate) const PHRED_BINS: usize = 94;

#[derive(Copy, Clone)]
pub(crate) struct TplVarObs {
    pub pos: i32,
    pub ref_len: i32,
    pub alt_off: u32,
    pub alt_len: u32,
    pub qual: u8,
    pub weight: f32,
    pub tpl_id: u32,
}

impl TplVarObs {
    #[inline(always)]
    pub(crate) fn alt_slice<'a>(&self, tape: &'a [u8]) -> &'a [u8] {
        let s = self.alt_off as usize;
        let e = s + (self.alt_len as usize);
        &tape[s..e]
    }
}

#[derive(Copy, Clone)]
pub(crate) struct TemplateSpan {
    pub primary_aln_id: i32,
    pub s1: i32,
    pub e1: i32,
    pub s2: i32,
    pub e2: i32,
}

impl TemplateSpan {
    #[inline(always)]
    pub(crate) fn covers_allele(&self, pos: i32, ref_len: i32) -> bool {
        let covers_seg = |s: i32, e: i32| -> bool {
            if e <= s {
                return false;
            }
            if ref_len == 0 {
                pos > s && pos < e
            } else {
                pos >= s && pos + ref_len <= e
            }
        };
        covers_seg(self.s1, self.e1) || covers_seg(self.s2, self.e2)
    }
}

pub(crate) struct CandAllele {
    pub pos: i32,
    pub ref_len: i32,
    pub alt_off: u32,
    pub alt_len: u32,
    pub w_alt: f64,
    pub w_tot: f64,
    pub wq_tot: f64,
    pub qual: f32,
    pub af: f32,
    pub obs_start: usize,
    pub obs_end: usize,
}

#[inline]
fn phred_eps(q: usize) -> f64 {
    let q_eff = q.clamp(1, PHRED_BINS - 1) as f64;
    10.0_f64.powf(-q_eff / 10.0)
}

/// Score Phred-scaled posterior variant quality under the prokaryotic per-base Phred error model
/// (`mode == 0`: clonal haploid `f in {0, 1}`; `mode == 1`: continuous polymorphism `f in [0, 1]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_prokaryotic_qual(
    w_by_q: &[f64; PHRED_BINS],
    w_tot: f64,
    wq_tot: f64,
    is_sub: bool,
    mode: u8,
    prior: f64,
    default_qual: u8,
) -> f32 {
    let max_q = (PHRED_BINS - 1) as f64;
    let mut w_alt = 0.0f64;
    let mut wq_alt = 0.0f64;
    let mut active_bins: [(f64, f64, f64); PHRED_BINS] = [(0.0, 0.0, 0.0); PHRED_BINS];
    let mut n_bins = 0usize;
    for (q, &w) in w_by_q.iter().enumerate() {
        if w > 0.0 {
            w_alt += w;
            wq_alt += w * (q.clamp(1, PHRED_BINS - 1) as f64);
            let eps = phred_eps(q);
            let eps_alt = if is_sub { eps / 3.0 } else { eps };
            let a_q = (1.0 - eps - eps_alt).max(1e-15);
            active_bins[n_bins] = (w, a_q, eps_alt);
            n_bins += 1;
        }
    }
    if n_bins == 0 || w_alt <= 0.0 {
        return 0.0;
    }

    let w_tot_eff = w_tot.max(w_alt).max(1e-12);
    let w_ref = (w_tot_eff - w_alt).max(0.0);
    let q_ref = if w_ref > 1e-9 {
        ((wq_tot - wq_alt) / w_ref).clamp(1.0, max_q)
    } else {
        f64::from(default_qual.clamp(1, (PHRED_BINS - 1) as u8))
    };
    let eps_ref = 10.0_f64.powf(-q_ref / 10.0);
    let eps_back = if is_sub { eps_ref / 3.0 } else { eps_ref };
    let d_r = (1.0 - eps_ref).max(1e-15);
    let c_r = -(1.0 - eps_ref - eps_back).max(1e-15);
    let bins = &active_bins[..n_bins];

    let eval_ll_d1_d2 = |f: f64| -> (f64, f64, f64) {
        let mut ll = 0.0f64;
        let mut d1 = 0.0f64;
        let mut d2 = 0.0f64;
        for &(w, a_q, b_q) in bins {
            let p = (f * a_q + b_q).max(1e-300);
            let r = a_q / p;
            ll += w * (p / b_q).ln();
            d1 += w * r;
            d2 -= w * r * r;
        }
        if w_ref > 0.0 {
            let p_r = (f * c_r + d_r).max(1e-300);
            let r_r = c_r / p_r;
            ll += w_ref * (p_r / d_r).ln();
            d1 += w_ref * r_r;
            d2 -= w_ref * r_r * r_r;
        }
        (ll, d1, d2)
    };

    let dll = if mode == VAR_MODE_CONTINUOUS {
        let (_, d1_0, _) = eval_ll_d1_d2(0.0);
        if d1_0 <= 0.0 {
            0.0
        } else {
            let (ll1, d1_1, _) = eval_ll_d1_d2(1.0);
            if w_ref <= 1e-12 || d1_1 >= 0.0 {
                ll1.max(0.0)
            } else {
                let mut lo = 0.0f64;
                let mut hi = 1.0f64;
                let mut f = (w_alt / w_tot_eff).clamp(1e-6, 1.0 - 1e-6);
                for _ in 0..12 {
                    let (_, d1, d2) = eval_ll_d1_d2(f);
                    if d1 > 0.0 {
                        lo = f;
                    } else {
                        hi = f;
                    }
                    if d1.abs() < 1e-11 || (hi - lo) < 1e-11 {
                        break;
                    }
                    let cand = if d2 < -1e-18 {
                        f - d1 / d2
                    } else {
                        0.5 * (lo + hi)
                    };
                    f = if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    };
                }
                eval_ll_d1_d2(f).0.max(0.0)
            }
        }
    } else {
        eval_ll_d1_d2(1.0).0
    };

    if dll <= 0.0 {
        return 0.0;
    }
    let theta = prior.clamp(1e-12, 1.0 - 1e-12);
    let x = dll + (theta / (1.0 - theta)).ln();
    let softplus = if x > 35.0 {
        x
    } else if x < -35.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    };
    ((10.0 / core::f64::consts::LN_10) * softplus).clamp(0.0, 999.0) as f32
}

#[inline]
fn finalize_depth_pair(w_tot: f64, w_alt: f64, min_alt_count: f64) -> (u32, u32) {
    let dp = w_tot.round().max(1.0) as u32;
    let mut ad = w_alt.round().min(f64::from(dp)) as u32;
    if min_alt_count > 0.0 && w_alt + 1e-9 >= min_alt_count {
        ad = ad.max(1).min(dp);
    }
    (dp, ad)
}

#[inline]
fn push_emitted_allele(
    cand: &CandAllele,
    t_seq: &[u8],
    allele_tape: &[u8],
    qual: f32,
    af: f32,
    depth: u32,
    alt_depth: u32,
    hap_id: i32,
    batch: &mut TargetVarsBatch,
) {
    let t_len = t_seq.len();
    let pos_u = (cand.pos.max(0) as usize).min(t_len.saturating_sub(1));
    let rl = cand.ref_len.max(0) as usize;
    let ref_off = batch.ref_tape.len() as u32;
    let ref_len = if rl > 0 && pos_u + rl <= t_len {
        batch
            .ref_tape
            .extend(t_seq[pos_u..pos_u + rl].iter().map(u8::to_ascii_uppercase));
        rl as u32
    } else {
        0
    };
    let alt_off = batch.alt_tape.len() as u32;
    let s = cand.alt_off as usize;
    let e = s + (cand.alt_len as usize);
    batch.alt_tape.extend_from_slice(&allele_tape[s..e]);
    batch.vars.push(TargetVarMeta {
        pos: cand.pos,
        ref_off,
        ref_len,
        alt_off,
        alt_len: cand.alt_len,
        qual,
        freq: af,
        depth,
        alt_depth,
        hap_id,
    });
}

struct HapProfile {
    obs: u64,
    cov: u64,
    weight: f64,
    w_by_q: Vec<[f64; PHRED_BINS]>,
}

struct PatAgg {
    obs: u64,
    cov: u64,
    weight: f64,
    w_by_q: Vec<[f64; PHRED_BINS]>,
}

#[allow(clippy::too_many_arguments)]
fn resolve_micro_window(
    cands: &[CandAllele],
    raw: &[TplVarObs],
    templates: &[TemplateSpan],
    t_seq: &[u8],
    allele_tape: &[u8],
    cfg: &VariantCallParams,
    default_qual: u8,
    next_hap_id: &mut i32,
    batch: &mut TargetVarsBatch,
) {
    let k = cands.len();
    if k == 0 {
        return;
    }
    if k == 1 {
        let c = &cands[0];
        let (dp, ad) = finalize_depth_pair(c.w_tot, c.w_alt, cfg.min_alt_count);
        push_emitted_allele(c, t_seq, allele_tape, c.qual, c.af, dp, ad, -1, batch);
        return;
    }

    // Collect (tpl_id, bit_m, qual, weight) across all surviving alleles in this window.
    let mut events: Vec<(u32, u8, u8, f32)> = Vec::new();
    for (m, c) in cands.iter().enumerate() {
        for obs in &raw[c.obs_start..c.obs_end] {
            events.push((obs.tpl_id, m as u8, obs.qual, obs.weight));
        }
    }
    events.sort_unstable_by_key(|&(tid, m, _, _)| (tid, m));

    let mut patterns: Vec<PatAgg> = Vec::new();
    let mut ei = 0usize;
    while ei < events.len() {
        let tid = events[ei].0;
        let mut ej = ei + 1;
        while ej < events.len() && events[ej].0 == tid {
            ej += 1;
        }
        let mut obs_mask = 0u64;
        let mut tpl_w = 0.0f64;
        for &(_, m, _, w) in &events[ei..ej] {
            obs_mask |= 1u64 << m;
            tpl_w = tpl_w.max(f64::from(w));
        }
        let tpl = &templates[tid as usize];
        let mut cov_mask = obs_mask;
        for (m, c) in cands.iter().enumerate() {
            if tpl.covers_allele(c.pos, c.ref_len) {
                cov_mask |= 1u64 << m;
            }
        }
        let pat = if let Some(existing) = patterns
            .iter_mut()
            .find(|p| p.obs == obs_mask && p.cov == cov_mask)
        {
            existing.weight += tpl_w;
            existing
        } else {
            patterns.push(PatAgg {
                obs: obs_mask,
                cov: cov_mask,
                weight: tpl_w,
                w_by_q: vec![[0.0; PHRED_BINS]; k],
            });
            patterns.last_mut().unwrap()
        };
        for &(_, m, q, w) in &events[ei..ej] {
            pat.w_by_q[m as usize][usize::from(q.min((PHRED_BINS - 1) as u8))] += f64::from(w);
        }
        ei = ej;
    }

    // Order patterns by decreasing covered-site count, then decreasing weight.
    patterns.sort_unstable_by(|a, b| {
        b.cov
            .count_ones()
            .cmp(&a.cov.count_ones())
            .then_with(|| b.weight.total_cmp(&a.weight))
            .then_with(|| a.obs.cmp(&b.obs))
    });

    let mut profiles: Vec<HapProfile> = Vec::new();
    for pat in patterns {
        let mut dom_indices: Vec<usize> = Vec::new();
        let mut dom_w_sum = 0.0f64;
        for (pi, prof) in profiles.iter().enumerate() {
            if (prof.obs & pat.cov) == (pat.obs & prof.cov) && (pat.cov & !prof.cov) == 0 {
                dom_indices.push(pi);
                dom_w_sum += prof.weight;
            }
        }
        if !dom_indices.is_empty() && dom_w_sum > 0.0 {
            for &pi in &dom_indices {
                let frac = profiles[pi].weight / dom_w_sum;
                profiles[pi].weight += pat.weight * frac;
                for m in 0..k {
                    if (pat.obs & (1u64 << m)) != 0 {
                        for q in 0..PHRED_BINS {
                            profiles[pi].w_by_q[m][q] += pat.w_by_q[m][q] * frac;
                        }
                    }
                }
            }
            continue;
        }

        let mut compat_single: Option<usize> = None;
        let mut compat_cnt = 0usize;
        for (pi, prof) in profiles.iter().enumerate() {
            if (prof.obs & pat.cov) == (pat.obs & prof.cov) && (prof.obs & pat.obs) != 0 {
                compat_single = Some(pi);
                compat_cnt += 1;
            }
        }
        if compat_cnt == 1
            && let Some(pi) = compat_single
        {
            profiles[pi].obs |= pat.obs;
            profiles[pi].cov |= pat.cov;
            profiles[pi].weight += pat.weight;
            for m in 0..k {
                if (pat.obs & (1u64 << m)) != 0 {
                    for q in 0..PHRED_BINS {
                        profiles[pi].w_by_q[m][q] += pat.w_by_q[m][q];
                    }
                }
            }
        } else {
            profiles.push(HapProfile {
                obs: pat.obs,
                cov: pat.cov,
                weight: pat.weight,
                w_by_q: pat.w_by_q,
            });
        }
    }

    let mut survivors: Vec<usize> = Vec::new();
    let mut allele_hit_cnt = vec![0u32; k];
    for (pi, prof) in profiles.iter().enumerate() {
        let n_bits = prof.obs.count_ones();
        if n_bits == 0 {
            continue;
        }
        let mut w_tot_sum = 0.0f64;
        for (m, c) in cands.iter().enumerate() {
            if (prof.obs & (1u64 << m)) != 0 {
                w_tot_sum += c.w_tot;
            }
        }
        let w_cluster = (w_tot_sum / f64::from(n_bits)).max(1e-12);
        let hap_af = prof.weight / w_cluster;
        if prof.weight + 1e-9 >= cfg.min_alt_count && hap_af + 1e-12 >= cfg.min_af {
            survivors.push(pi);
            for (m, cnt) in allele_hit_cnt.iter_mut().enumerate() {
                if (prof.obs & (1u64 << m)) != 0 {
                    *cnt += 1;
                }
            }
        }
    }

    let mut shared_mask = 0u64;
    for (m, &cnt) in allele_hit_cnt.iter().enumerate() {
        if cnt >= 2 {
            shared_mask |= 1u64 << m;
        }
    }

    let mut emitted_mask = 0u64;
    for &pi in &survivors {
        let prof = &profiles[pi];
        let needs_hap = prof.obs.count_ones() >= 2 || (prof.obs & shared_mask) != 0;
        let hap_id = if needs_hap {
            let id = *next_hap_id;
            *next_hap_id += 1;
            id
        } else {
            -1
        };

        for (m, c) in cands.iter().enumerate() {
            if (prof.obs & (1u64 << m)) == 0 {
                continue;
            }
            let alt_w: f64 = prof.w_by_q[m].iter().sum();
            let is_sub = c.ref_len == 1 && c.alt_len == 1;
            let q_val = score_prokaryotic_qual(
                &prof.w_by_q[m],
                c.w_tot,
                c.wq_tot,
                is_sub,
                cfg.mode,
                cfg.prior,
                default_qual,
            );
            let af = (alt_w / c.w_tot.max(alt_w).max(1e-12)).clamp(0.0, 1.0) as f32;
            if f64::from(q_val) + 1e-9 >= cfg.min_qual {
                let (dp, ad) = finalize_depth_pair(c.w_tot, alt_w, cfg.min_alt_count);
                push_emitted_allele(c, t_seq, allele_tape, q_val, af, dp, ad, hap_id, batch);
                emitted_mask |= 1u64 << m;
            }
        }
    }

    // Safety fallback: never drop a site-passing allele if fragmented templates failed profile filter.
    for (m, c) in cands.iter().enumerate() {
        if (emitted_mask & (1u64 << m)) == 0 {
            let (dp, ad) = finalize_depth_pair(c.w_tot, c.w_alt, cfg.min_alt_count);
            push_emitted_allele(c, t_seq, allele_tape, c.qual, c.af, dp, ad, -1, batch);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_phased_target_variants(
    cands: &[CandAllele],
    raw: &[TplVarObs],
    templates: &[TemplateSpan],
    t_seq: &[u8],
    allele_tape: &[u8],
    cfg: &VariantCallParams,
    default_qual: u8,
) -> TargetVarsBatch {
    let mut batch = TargetVarsBatch::default();
    if cands.is_empty() {
        return batch;
    }

    match cfg.phasing {
        VAR_PHASE_NONE => {
            for c in cands {
                let (dp, ad) = finalize_depth_pair(c.w_tot, c.w_alt, cfg.min_alt_count);
                push_emitted_allele(c, t_seq, allele_tape, c.qual, c.af, dp, ad, -1, &mut batch);
            }
        }
        VAR_PHASE_ALIGNMENT => {
            let mut per_tpl: Vec<(u32, usize)> = Vec::new();
            for (ci, c) in cands.iter().enumerate() {
                for obs in &raw[c.obs_start..c.obs_end] {
                    per_tpl.push((obs.tpl_id, ci));
                }
            }
            per_tpl.sort_unstable();
            per_tpl.dedup();
            for (tid, ci) in per_tpl {
                let c = &cands[ci];
                let (dp, ad) = finalize_depth_pair(c.w_tot, c.w_alt, cfg.min_alt_count);
                let hap_id = templates[tid as usize].primary_aln_id;
                push_emitted_allele(
                    c,
                    t_seq,
                    allele_tape,
                    c.qual,
                    c.af,
                    dp,
                    ad,
                    hap_id,
                    &mut batch,
                );
            }
        }
        _ => {
            let win = cfg.phase_window.max(1);
            let mut next_hap = 0i32;
            let mut ws = 0usize;
            while ws < cands.len() {
                let mut we = ws + 1;
                let mut prev_end = cands[ws].pos + cands[ws].ref_len.max(1);
                while we < cands.len() && (we - ws) < 64 {
                    if cands[we].pos - prev_end <= win {
                        prev_end = prev_end.max(cands[we].pos + cands[we].ref_len.max(1));
                        we += 1;
                    } else {
                        break;
                    }
                }
                resolve_micro_window(
                    &cands[ws..we],
                    raw,
                    templates,
                    t_seq,
                    allele_tape,
                    cfg,
                    default_qual,
                    &mut next_hap,
                    &mut batch,
                );
                ws = we;
            }
            batch.n_haps = next_hap;
        }
    }

    let a_tape = &batch.alt_tape;
    batch.vars.sort_unstable_by(|a, b| {
        let sa = &a_tape[a.alt_off as usize..(a.alt_off + a.alt_len) as usize];
        let sb = &a_tape[b.alt_off as usize..(b.alt_off + b.alt_len) as usize];
        a.pos
            .cmp(&b.pos)
            .then_with(|| a.ref_len.cmp(&b.ref_len))
            .then_with(|| sa.cmp(sb))
            .then_with(|| a.hap_id.cmp(&b.hap_id))
    });
    batch
}
