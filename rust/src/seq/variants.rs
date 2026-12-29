//! Prokaryotic weighted, overlap-deduplicated variant caller (`bl_variants_from_alignments`)
//! with `breseq` / Li (2011) Phred error-likelihood scoring and read-backed micro-haplotype phasing.

use crate::seq::align::pileup::coverage::add_pair_diff_spans;
use crate::seq::align::pileup::extract::{
    AlnTargetBuckets, BaseObs, BlAlnInputView, TemplateExtractScratch,
};
use crate::seq::align::pileup::reconcile_pair_bases;
use crate::seq::reads::error::{
    BlErrorModelView, ErrorModelRef, compute_homopolymer_lengths, indel_homopolymer_len,
};
use crate::soa::buf::{
    BlAllelesResult, BlBuf, BlRaggedView, BlSeqsView, alloc_vec_with, csr_bucket_order,
    slice_or_empty,
};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map_init};
use std::collections::{BTreeMap, BTreeSet};

mod phasing;

use phasing::{
    CandAllele, PHRED_BINS, TemplateSpan, TplVarObs, VariantCallParams,
    emit_phased_target_variants, score_prokaryotic_qual,
};

pub const VAR_MODE_CONTINUOUS: u8 = 1;

pub const VAR_PHASE_NONE: u8 = 0;
pub const VAR_PHASE_MICRO: u8 = 1;
pub const VAR_PHASE_ALIGNMENT: u8 = 2;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlVariantCallCfg {
    pub prior: f64,
    pub min_qual: f64,
    pub min_alt_count: f64,
    pub min_af: f64,
    pub models_ptr: *const BlErrorModelView,
    pub n_models: usize,
    pub phase_window: i32,
    pub mode: u8,
    pub phasing: u8,
}

#[repr(C)]
pub struct BlVariantsResult {
    pub n_variants: usize,
    pub seq_indices: BlBuf,
    pub positions: BlBuf,
    pub refs: BlAllelesResult,
    pub alts: BlAllelesResult,
    pub qualities: BlBuf,
    pub frequencies: BlBuf,
    pub depths: BlBuf,
    pub alt_depths: BlBuf,
    pub haplotype_ids: BlBuf,
}

impl BlVariantsResult {
    const fn empty() -> Self {
        Self {
            n_variants: 0,
            seq_indices: BlBuf::empty::<u32>(),
            positions: BlBuf::empty::<i32>(),
            refs: BlAllelesResult::empty(),
            alts: BlAllelesResult::empty(),
            qualities: BlBuf::empty::<f32>(),
            frequencies: BlBuf::empty::<f32>(),
            depths: BlBuf::empty::<u32>(),
            alt_depths: BlBuf::empty::<u32>(),
            haplotype_ids: BlBuf::empty::<i32>(),
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct TargetVarMeta {
    pub pos: i32,
    pub ref_off: u32,
    pub ref_len: u32,
    pub alt_off: u32,
    pub alt_len: u32,
    pub qual: f32,
    pub freq: f32,
    pub depth: u32,
    pub alt_depth: u32,
    pub hap_id: i32,
}

#[derive(Default)]
pub(crate) struct TargetVarsBatch {
    pub vars: Vec<TargetVarMeta>,
    pub ref_tape: Vec<u8>,
    pub alt_tape: Vec<u8>,
    pub n_haps: i32,
}

#[derive(Default)]
struct VarWorkerScratch {
    extract: TemplateExtractScratch,
    hp_lens: Vec<u8>,
    diff_w: Vec<f64>,
    diff_wq: Vec<f64>,
    cov_w: Vec<f64>,
    cov_wq: Vec<f64>,
    templates: Vec<TemplateSpan>,
    raw: Vec<TplVarObs>,
    allele_tape: Vec<u8>,
}

#[inline]
fn add_cov_interval(diff_w: &mut [f64], diff_wq: &mut [f64], s: usize, e: usize, w: f64, q: f64) {
    if e > s && w > 0.0 {
        diff_w[s] += w;
        diff_w[e] -= w;
        let wq = w * q;
        diff_wq[s] += wq;
        diff_wq[e] -= wq;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_snp_if_mismatch(
    obs: BaseObs,
    w: f64,
    tpl_id: u32,
    t_seq: &[u8],
    kmer_lut: &[u8; 256],
    comp_kmer: &[u8; 256],
    n_syms: usize,
    model: Option<&ErrorModelRef<'_>>,
    raw: &mut Vec<TplVarObs>,
    allele_tape: &mut Vec<u8>,
) {
    if obs.sym == 255 || (obs.sym as usize) >= n_syms {
        return;
    }
    let tp = obs.t_pos as usize;
    if tp >= t_seq.len() {
        return;
    }
    let ts_s = kmer_lut[t_seq[tp] as usize];
    if (ts_s as usize) < n_syms && obs.sym != ts_s {
        let qual = if let Some(em) = model
            && !em.is_neutral
        {
            let (seq_ref, seq_alt) = if obs.is_rev {
                let cr = comp_kmer[t_seq[tp] as usize];
                let ca = comp_kmer[obs.raw_base as usize];
                if (cr as usize) < n_syms && (ca as usize) < n_syms {
                    (cr as usize, ca as usize)
                } else {
                    (ts_s as usize, obs.sym as usize)
                }
            } else {
                (ts_s as usize, obs.sym as usize)
            };
            em.calibrate_snp_qual(obs.qual, seq_ref, seq_alt, n_syms)
        } else {
            obs.qual
        };
        let alt_off = allele_tape.len() as u32;
        allele_tape.push(obs.raw_base);
        raw.push(TplVarObs {
            pos: tp as i32,
            ref_len: 1,
            alt_off,
            alt_len: 1,
            qual,
            weight: w as f32,
            tpl_id,
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_variants_from_alignments(
    aln_ptr: *const BlAlnInputView,
    cfg_ptr: *const BlVariantCallCfg,
    out: *mut BlVariantsResult,
) {
    if out.is_null() {
        return;
    }
    if aln_ptr.is_null() || cfg_ptr.is_null() {
        unsafe { *out = BlVariantsResult::empty() };
        return;
    }
    let aln = unsafe { &*aln_ptr };
    let targets = aln.targets;
    let n_targets = targets.n_seqs;
    let n_aln = aln.cigars.n_records;
    let n_syms = aln.n_syms;
    if n_targets == 0
        || n_aln == 0
        || n_syms == 0
        || aln.kmer_lut_ptr.is_null()
        || aln.comp_lut_ptr.is_null()
    {
        unsafe { *out = BlVariantsResult::empty() };
        return;
    }

    let cfg = unsafe { *cfg_ptr };
    let params = VariantCallParams {
        prior: cfg.prior,
        min_qual: cfg.min_qual,
        min_alt_count: cfg.min_alt_count,
        min_af: cfg.min_af,
        phase_window: cfg.phase_window,
        mode: cfg.mode,
        phasing: cfg.phasing,
    };
    let min_baseq = aln.min_baseq;
    let default_qual = aln.default_qual;
    let buckets = unsafe { AlnTargetBuckets::prepare(aln) };
    let kmer_lut = buckets.kmer_lut;
    let comp_lut = buckets.comp_lut;
    let mut comp_kmer = [n_syms as u8; 256];
    for b in 0..256usize {
        comp_kmer[b] = kmer_lut[comp_lut[b] as usize];
    }
    let raw_models = if !cfg.models_ptr.is_null() && cfg.n_models > 0 {
        unsafe { slice_or_empty(cfg.models_ptr, cfg.n_models) }
    } else {
        &[]
    };
    let models: Vec<ErrorModelRef<'_>> = raw_models
        .iter()
        .map(|m| unsafe { ErrorModelRef::from_raw(m) })
        .collect();
    let any_active_model = models.iter().any(|m| !m.is_neutral);
    let resolve_model = |aln_id: usize| -> Option<&ErrorModelRef<'_>> {
        if models.is_empty() {
            None
        } else if models.len() == 1 {
            Some(&models[0])
        } else {
            let chem = buckets.query_chemistry(aln_id);
            Some(&models[chem.min(models.len() - 1)])
        }
    };

    let all_vars = parallel_map_init(n_targets, VarWorkerScratch::default, |sc, ti| {
        let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
        let t_len = t_seq.len();
        if t_len == 0 || !buckets.target_has_alns(ti) {
            return TargetVarsBatch::default();
        }

        if any_active_model {
            compute_homopolymer_lengths(t_seq, kmer_lut, n_syms, &mut sc.hp_lens);
        } else {
            sc.hp_lens.clear();
        }
        sc.diff_w.clear();
        sc.diff_w.resize(t_len + 1, 0.0);
        sc.diff_wq.clear();
        sc.diff_wq.resize(t_len + 1, 0.0);
        sc.templates.clear();
        sc.raw.clear();
        sc.allele_tape.clear();

        let hp_lens = &sc.hp_lens;
        let diff_w = &mut sc.diff_w;
        let diff_wq = &mut sc.diff_wq;
        let templates = &mut sc.templates;
        let raw = &mut sc.raw;
        let allele_tape = &mut sc.allele_tape;

        buckets.for_each_template(ti, t_seq, &mut sc.extract, |tpl| {
            let em = resolve_model(tpl.a1);
            let tpl_id = if let Some((a2, w2, meta2, bases2, _)) = tpl.mate {
                if tpl.meta1.is_none() && meta2.is_none() {
                    return;
                }
                let em2 = resolve_model(a2);
                let id = templates.len() as u32;
                let (s1, e1, q1) = tpl.meta1.map_or((0, 0, 0.0), |m| {
                    let qm = f64::from(m.mean_qual);
                    (
                        m.cov_ts,
                        m.cov_te,
                        em.map_or(qm, |e| e.calibrate_mean_qual(qm)),
                    )
                });
                let (s2, e2, q2) = meta2.map_or((0, 0, 0.0), |m| {
                    let qm = f64::from(m.mean_qual);
                    (
                        m.cov_ts,
                        m.cov_te,
                        em2.map_or(qm, |e| e.calibrate_mean_qual(qm)),
                    )
                });
                templates.push(TemplateSpan {
                    primary_aln_id: tpl.a1.min(a2) as i32,
                    s1: s1 as i32,
                    e1: e1 as i32,
                    s2: s2 as i32,
                    e2: e2 as i32,
                });
                add_pair_diff_spans(
                    (e1 > s1).then_some((s1, e1)),
                    tpl.w1,
                    q1,
                    (e2 > s2).then_some((s2, e2)),
                    w2,
                    q2,
                    |s, e, w, q| add_cov_interval(diff_w, diff_wq, s, e, w, q),
                );
                reconcile_pair_bases(tpl.bases1, tpl.w1, bases2, w2, min_baseq, |obs, w| {
                    emit_snp_if_mismatch(
                        obs,
                        w,
                        id,
                        t_seq,
                        kmer_lut,
                        &comp_kmer,
                        n_syms,
                        em,
                        raw,
                        allele_tape,
                    );
                });
                id
            } else {
                let Some(m1) = tpl.meta1 else {
                    return;
                };
                let id = templates.len() as u32;
                templates.push(TemplateSpan {
                    primary_aln_id: tpl.a1 as i32,
                    s1: m1.cov_ts as i32,
                    e1: m1.cov_te as i32,
                    s2: 0,
                    e2: 0,
                });
                let q1 = f64::from(m1.mean_qual);
                add_cov_interval(
                    diff_w,
                    diff_wq,
                    m1.cov_ts,
                    m1.cov_te,
                    tpl.w1,
                    em.map_or(q1, |e| e.calibrate_mean_qual(q1)),
                );
                for &obs in tpl.bases1 {
                    emit_snp_if_mismatch(
                        obs,
                        tpl.w1,
                        id,
                        t_seq,
                        kmer_lut,
                        &comp_kmer,
                        n_syms,
                        em,
                        raw,
                        allele_tape,
                    );
                }
                id
            };
            tpl.for_each_indel(|ind| {
                let qual = if let Some(m) = em
                    && !m.is_neutral
                {
                    let is_del = ind.ref_len > 0;
                    let ind_len = if is_del {
                        ind.ref_len as usize
                    } else {
                        ind.alt.len()
                    };
                    let h = indel_homopolymer_len(
                        t_seq,
                        hp_lens,
                        kmer_lut,
                        n_syms,
                        ind.pos as usize,
                        ind.ref_len as usize,
                        ind.alt,
                    );
                    m.calibrate_indel_qual(ind.qual, is_del, ind_len, h)
                } else {
                    ind.qual
                };
                let alt_off = allele_tape.len() as u32;
                allele_tape.extend_from_slice(ind.alt);
                raw.push(TplVarObs {
                    pos: ind.pos as i32,
                    ref_len: ind.ref_len as i32,
                    alt_off,
                    alt_len: ind.alt.len() as u32,
                    qual,
                    weight: ind.weight,
                    tpl_id,
                });
            });
        });

        if sc.raw.is_empty() {
            return TargetVarsBatch::default();
        }
        sc.cov_w.clear();
        sc.cov_w.resize(t_len, 0.0);
        sc.cov_wq.clear();
        sc.cov_wq.resize(t_len, 0.0);
        let mut run_w = 0.0f64;
        let mut run_wq = 0.0f64;
        for p in 0..t_len {
            run_w += sc.diff_w[p];
            run_wq += sc.diff_wq[p];
            sc.cov_w[p] = run_w.max(0.0);
            sc.cov_wq[p] = run_wq.max(0.0);
        }

        let tape = &sc.allele_tape[..];
        sc.raw.sort_unstable_by(|a, b| {
            a.pos
                .cmp(&b.pos)
                .then_with(|| a.ref_len.cmp(&b.ref_len))
                .then_with(|| a.alt_slice(tape).cmp(b.alt_slice(tape)))
                .then_with(|| a.tpl_id.cmp(&b.tpl_id))
        });

        let mut cands: Vec<CandAllele> = Vec::new();
        let mut i = 0usize;
        while i < sc.raw.len() {
            let first = sc.raw[i];
            let first_alt = first.alt_slice(tape);
            let mut j = i + 1;
            let mut w_by_q = [0.0f64; PHRED_BINS];
            let mut w_alt = f64::from(first.weight);
            w_by_q[usize::from(first.qual.min((PHRED_BINS - 1) as u8))] += f64::from(first.weight);
            while j < sc.raw.len()
                && sc.raw[j].pos == first.pos
                && sc.raw[j].ref_len == first.ref_len
                && sc.raw[j].alt_slice(tape) == first_alt
            {
                let w = f64::from(sc.raw[j].weight);
                w_alt += w;
                w_by_q[usize::from(sc.raw[j].qual.min((PHRED_BINS - 1) as u8))] += w;
                j += 1;
            }
            let pos_u = (first.pos.max(0) as usize).min(t_len.saturating_sub(1));
            let w_tot = sc.cov_w[pos_u].max(w_alt).max(1e-12);
            let wq_tot = sc.cov_wq[pos_u];
            let af = (w_alt / w_tot).clamp(0.0, 1.0);
            let is_sub = first.ref_len == 1 && first.alt_len == 1;
            let qual = score_prokaryotic_qual(
                &w_by_q,
                w_tot,
                wq_tot,
                is_sub,
                params.mode,
                params.prior,
                default_qual,
            );
            if w_alt + 1e-9 >= params.min_alt_count
                && af + 1e-12 >= params.min_af
                && f64::from(qual) + 1e-9 >= params.min_qual
            {
                cands.push(CandAllele {
                    pos: first.pos,
                    ref_len: first.ref_len,
                    alt_off: first.alt_off,
                    alt_len: first.alt_len,
                    w_alt,
                    w_tot,
                    wq_tot,
                    qual,
                    af: af as f32,
                    obs_start: i,
                    obs_end: j,
                });
            }
            i = j;
        }

        emit_phased_target_variants(
            &cands,
            &sc.raw,
            &sc.templates,
            t_seq,
            tape,
            &params,
            default_qual,
        )
    });

    let mut n_variants = 0usize;
    let mut tot_ref = 0usize;
    let mut tot_alt = 0usize;
    for b in &all_vars {
        n_variants += b.vars.len();
        tot_ref += b.ref_tape.len();
        tot_alt += b.alt_tape.len();
    }
    if n_variants == 0 {
        unsafe { *out = BlVariantsResult::empty() };
        return;
    }

    let mut seq_indices = Vec::with_capacity(n_variants);
    let mut positions = Vec::with_capacity(n_variants);
    let mut ref_bytes = Vec::with_capacity(tot_ref);
    let mut ref_offsets = Vec::with_capacity(n_variants);
    let mut ref_lengths = Vec::with_capacity(n_variants);
    let mut alt_bytes = Vec::with_capacity(tot_alt);
    let mut alt_offsets = Vec::with_capacity(n_variants);
    let mut alt_lengths = Vec::with_capacity(n_variants);
    let mut qualities = Vec::with_capacity(n_variants);
    let mut frequencies = Vec::with_capacity(n_variants);
    let mut depths = Vec::with_capacity(n_variants);
    let mut alt_depths = Vec::with_capacity(n_variants);
    let mut haplotype_ids = Vec::with_capacity(n_variants);

    let shift_haps = cfg.phasing == VAR_PHASE_MICRO;
    let mut global_hap_off = 0i32;
    for (ti, b) in all_vars.into_iter().enumerate() {
        let r_base = ref_bytes.len() as i32;
        ref_bytes.extend_from_slice(&b.ref_tape);
        let a_base = alt_bytes.len() as i32;
        alt_bytes.extend_from_slice(&b.alt_tape);
        for it in b.vars {
            seq_indices.push(ti as u32);
            positions.push(it.pos);
            ref_offsets.push(r_base + (it.ref_off as i32));
            ref_lengths.push(it.ref_len as i32);
            alt_offsets.push(a_base + (it.alt_off as i32));
            alt_lengths.push(it.alt_len as i32);
            qualities.push(it.qual);
            frequencies.push(it.freq);
            depths.push(it.depth);
            alt_depths.push(it.alt_depth);
            let hid = if shift_haps && it.hap_id >= 0 {
                it.hap_id + global_hap_off
            } else {
                it.hap_id
            };
            haplotype_ids.push(hid);
        }
        if shift_haps {
            global_hap_off += b.n_haps;
        }
    }

    unsafe {
        *out = BlVariantsResult {
            n_variants,
            seq_indices: BlBuf::from_vec(seq_indices),
            positions: BlBuf::from_vec(positions),
            refs: BlAllelesResult::from_vecs(ref_bytes, ref_offsets, ref_lengths),
            alts: BlAllelesResult::from_vecs(alt_bytes, alt_offsets, alt_lengths),
            qualities: BlBuf::from_vec(qualities),
            frequencies: BlBuf::from_vec(frequencies),
            depths: BlBuf::from_vec(depths),
            alt_depths: BlBuf::from_vec(alt_depths),
            haplotype_ids: BlBuf::from_vec(haplotype_ids),
        };
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlVariantsApplyResult {
    pub status: u8,
    pub err_var_idx: usize,
    pub seqs: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlVariantsApplyResult {
    const fn empty(status: u8, err_var_idx: usize) -> Self {
        Self {
            status,
            err_var_idx,
            seqs: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }
}

pub(crate) struct TargetEditPlan {
    pub edits: Vec<(usize, usize, usize)>,
    pub out_len: usize,
}

/// Greedily accept non-overlapping `(pos, ref_len, idx)` edits in priority order, sorted ascending.
pub(crate) fn resolve_non_overlapping_edits(
    t_len: usize,
    ranked_cands: impl IntoIterator<Item = (usize, usize, usize)>,
    alt_len_of: impl Fn(usize) -> usize,
) -> TargetEditPlan {
    let mut ins_pts = BTreeSet::<usize>::new();
    let mut spans = BTreeMap::<usize, usize>::new();
    let mut edits = Vec::<(usize, usize, usize)>::new();
    let mut delta = 0isize;

    for (p, rl, idx) in ranked_cands {
        let conflict = if rl == 0 {
            ins_pts.contains(&p) || spans.range(..p).next_back().is_some_and(|(_, &e)| p < e)
        } else {
            let e = p + rl;
            spans.range(..=p).next_back().is_some_and(|(_, &pe)| p < pe)
                || spans.range(p..).next().is_some_and(|(&ns, _)| ns < e)
                || (e > p + 1 && ins_pts.range((p + 1)..e).next().is_some())
        };
        if conflict {
            continue;
        }
        if rl == 0 {
            ins_pts.insert(p);
        } else {
            spans.insert(p, p + rl);
        }
        delta += (alt_len_of(idx) as isize) - (rl as isize);
        edits.push((p, rl, idx));
    }

    edits.sort_unstable_by_key(|&(p, rl, _)| (p, rl));
    TargetEditPlan {
        edits,
        out_len: (t_len as isize + delta).max(0) as usize,
    }
}

/// Splice non-overlapping per-target edits into one contiguous `Seqs` buffer in parallel.
pub(crate) fn splice_target_edits<F>(
    targets: BlSeqsView,
    plans: &[TargetEditPlan],
    alts: BlRaggedView,
    spell_gap: F,
) -> (Vec<u8>, Vec<i32>, Vec<i32>)
where
    F: Fn(usize, &[u8], usize, usize, &mut [u8]) + Sync,
{
    let n_targets = plans.len();
    let mut out_offsets = Vec::<i32>::with_capacity(n_targets);
    let mut out_lengths = Vec::<i32>::with_capacity(n_targets);
    let mut total_bytes = 0usize;
    for plan in plans {
        out_offsets.push(total_bytes as i32);
        out_lengths.push(plan.out_len as i32);
        total_bytes += plan.out_len;
    }

    let oo_ref = &out_offsets;
    let ol_ref = &out_lengths;
    let out_seqs = unsafe {
        alloc_vec_with::<u8>(total_bytes, |raw_p| {
            let dst_all = SendMutPtr(raw_p);
            parallel_for(n_targets, 16, |ts, te| {
                for ti in ts..te {
                    let ln = ol_ref[ti] as usize;
                    if ln == 0 {
                        continue;
                    }
                    let t_seq = targets.seq_slice_checked(ti).unwrap_or(&[]);
                    let dst =
                        core::slice::from_raw_parts_mut(dst_all.ptr().add(oo_ref[ti] as usize), ln);
                    let mut cur = 0usize;
                    let mut wp = 0usize;
                    for &(pos, rl, vi) in &plans[ti].edits {
                        let chunk = pos.saturating_sub(cur).min(ln.saturating_sub(wp));
                        if chunk > 0 {
                            spell_gap(ti, t_seq, cur, cur + chunk, &mut dst[wp..wp + chunk]);
                            wp += chunk;
                        }
                        let alt = alts.record_slice::<u8>(vi);
                        let al = alt.len().min(ln.saturating_sub(wp));
                        if al > 0 {
                            dst[wp..wp + al].copy_from_slice(&alt[..al]);
                            wp += al;
                        }
                        cur = pos + rl;
                    }
                    let tail = t_seq.len().saturating_sub(cur).min(ln.saturating_sub(wp));
                    if tail > 0 {
                        spell_gap(ti, t_seq, cur, cur + tail, &mut dst[wp..wp + tail]);
                        wp += tail;
                    }
                    if wp < ln {
                        dst[wp..ln].fill(0);
                    }
                }
            });
        })
    };
    (out_seqs, out_offsets, out_lengths)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_variants_apply(
    targets: BlSeqsView,
    seq_indices_ptr: *const u32,
    positions_ptr: *const i32,
    refs: BlRaggedView,
    alts: BlRaggedView,
    qualities_ptr: *const f32,
    frequencies_ptr: *const f32,
    alt_depths_ptr: *const u32,
    haplotype_ids_ptr: *const i32,
    min_qual: f32,
    min_af: f32,
    use_haplotype: u8,
    req_haplotype_id: i32,
    verify_ref: u8,
    out: *mut BlVariantsApplyResult,
) {
    if out.is_null() {
        return;
    }
    let n_targets = targets.n_seqs;
    let n_vars = refs.n_records;
    if n_targets == 0 || n_vars == 0 {
        unsafe { *out = BlVariantsApplyResult::empty(3, 0) };
        return;
    }

    let v_seq = unsafe { slice_or_empty(seq_indices_ptr, n_vars) };
    let v_pos = unsafe { slice_or_empty(positions_ptr, n_vars) };
    let r_bytes = unsafe { refs.data_slice::<u8>() };
    let r_offs = unsafe { refs.offsets_slice() };
    let r_lens = unsafe { refs.lengths_slice() };
    let a_lens = unsafe { alts.lengths_slice() };
    let v_qual = unsafe { slice_or_empty(qualities_ptr, n_vars) };
    let v_freq = unsafe { slice_or_empty(frequencies_ptr, n_vars) };
    let v_adep = unsafe { slice_or_empty(alt_depths_ptr, n_vars) };
    let v_hap = unsafe { slice_or_empty(haplotype_ids_ptr, n_vars) };

    let mut keep = vec![false; n_vars];
    let mut total_cand = 0usize;
    for v in 0..n_vars {
        if v_qual[v] < min_qual || v_freq[v] < min_af {
            continue;
        }
        if use_haplotype != 0 && v_hap[v] != req_haplotype_id {
            continue;
        }
        let ti = v_seq[v] as usize;
        if ti >= n_targets {
            unsafe { *out = BlVariantsApplyResult::empty(1, v) };
            return;
        }
        let t_seq = unsafe { targets.seq_slice(ti) };
        let pos = v_pos[v];
        let rl = r_lens[v];
        if pos < 0 || rl < 0 {
            unsafe { *out = BlVariantsApplyResult::empty(1, v) };
            return;
        }
        let pos_u = pos as usize;
        let rl_u = rl as usize;
        if pos_u.saturating_add(rl_u) > t_seq.len() {
            unsafe { *out = BlVariantsApplyResult::empty(1, v) };
            return;
        }
        if verify_ref != 0 && rl_u > 0 {
            let ro = r_offs[v].max(0) as usize;
            if ro.saturating_add(rl_u) > r_bytes.len()
                || !r_bytes[ro..ro + rl_u].eq_ignore_ascii_case(&t_seq[pos_u..pos_u + rl_u])
            {
                unsafe { *out = BlVariantsApplyResult::empty(2, v) };
                return;
            }
        }
        keep[v] = true;
        total_cand += 1;
    }

    if total_cand == 0 {
        unsafe { *out = BlVariantsApplyResult::empty(3, 0) };
        return;
    }

    // Greedy consensus selection per target in O(k log k) ranked by (AF, qual, alt_depth)
    let (indptr, mut order) =
        csr_bucket_order(n_vars, n_targets, |v| keep[v].then_some(v_seq[v] as usize));
    let mut plans = Vec::with_capacity(n_targets);
    for ti in 0..n_targets {
        let t_len = unsafe { targets.seq_slice(ti) }.len();
        let cands = &mut order[indptr[ti]..indptr[ti + 1]];
        if cands.is_empty() {
            plans.push(TargetEditPlan {
                edits: Vec::new(),
                out_len: t_len,
            });
            continue;
        }
        cands.sort_unstable_by(|&a, &b| {
            v_freq[b]
                .total_cmp(&v_freq[a])
                .then_with(|| v_qual[b].total_cmp(&v_qual[a]))
                .then_with(|| v_adep[b].cmp(&v_adep[a]))
                .then_with(|| a.cmp(&b))
        });
        plans.push(resolve_non_overlapping_edits(
            t_len,
            cands
                .iter()
                .map(|&v| (v_pos[v] as usize, r_lens[v] as usize, v)),
            |v| a_lens[v].max(0) as usize,
        ));
    }

    let (out_seqs, out_offsets, out_lengths) =
        splice_target_edits(targets, &plans, alts, |_, t_seq, s, e, dst| {
            dst.copy_from_slice(&t_seq[s..e]);
        });

    unsafe {
        *out = BlVariantsApplyResult {
            status: 0,
            err_var_idx: 0,
            seqs: BlBuf::from_vec(out_seqs),
            offsets: BlBuf::from_vec(out_offsets),
            lengths: BlBuf::from_vec(out_lengths),
        };
    }
}
