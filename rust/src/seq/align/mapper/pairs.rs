//! Paired-end insert-size calibration, concordant joint pair scoring, and SIMD SW mate rescue.

use crate::seq::align::chaining::compute_chain_mapq;
use crate::seq::align::cigar::left_normalize_cigar_into;
use crate::seq::align::mapper::{
    AlignCtx, BlReadMapCfg, BlReadMappingsResult, ClassifiedChain, EmittedMapping,
    MAP_FLAG_MATE_MAPPED, MAP_FLAG_MATE_RESCUED, MAP_FLAG_PRIMARY, MAP_FLAG_PROPER_PAIR,
    MAP_FLAG_SUPPLEMENTARY, MapWorkerScratch, ReadChains, compute_clips, extend_or_project_chain,
    map_single_read, mate_bits,
};
use crate::seq::align::pairwise::block_local_pair;
use crate::seq::reads::{
    READ_MATE_MASK, READ_MATE_R1, READ_MATE_R2, READ_ORIENT_FF, READ_ORIENT_RF, intact_pair_orient,
};
use crate::soa::buf::{BlBuf, BlCigarsResult, BlIntervalsResult, BlSeqsView};
use crate::soa::simd::reverse_complement_into;

#[derive(Copy, Clone)]
pub(crate) enum TemplateUnit {
    Single(usize, u32),
    Paired(usize, usize, u32),
}

pub(crate) fn build_template_units(n_q: usize, read_infos: &[u32]) -> Vec<TemplateUnit> {
    let mut units = Vec::with_capacity(n_q);
    if read_infos.len() < n_q {
        for i in 0..n_q {
            units.push(TemplateUnit::Single(i, 0));
        }
        return units;
    }
    let mut i = 0usize;
    while i < n_q {
        if let Some(orient) = intact_pair_orient(&read_infos[..n_q], i) {
            units.push(TemplateUnit::Paired(i, i + 1, orient));
            i += 2;
        } else {
            units.push(TemplateUnit::Single(i, read_infos[i] & READ_MATE_MASK));
            i += 1;
        }
    }
    units
}

#[inline]
fn pair_concordance(
    s1: i8,
    ts1: i32,
    te1: i32,
    s2: i8,
    ts2: i32,
    te2: i32,
    orient: u32,
    min_ins: i32,
    max_ins: i32,
) -> Option<(i32, i32, i32)> {
    let span = te1.max(te2) - ts1.min(ts2);
    if span < min_ins || span > max_ins {
        return None;
    }
    let ok = match orient {
        READ_ORIENT_RF => {
            (s1 < 0 && s2 > 0 && ts1 <= ts2 && te1 <= te2)
                || (s2 < 0 && s1 > 0 && ts2 <= ts1 && te2 <= te1)
        }
        READ_ORIENT_FF => s1 == s2 && s1 != 0,
        _ => {
            (s1 > 0 && s2 < 0 && ts1 <= ts2 && te1 <= te2)
                || (s2 > 0 && s1 < 0 && ts2 <= ts1 && te2 <= te1)
        }
    };
    if !ok {
        return None;
    }
    let (tlen1, tlen2) = if ts1 < ts2 || (ts1 == ts2 && te1 <= te2) {
        (span, -span)
    } else {
        (-span, span)
    };
    Some((span, tlen1, tlen2))
}

pub(crate) fn calibrate_insert_size(
    units: &[TemplateUnit],
    per_read: &[ReadChains],
    cfg: &BlReadMapCfg,
) -> (f64, f64) {
    let mut spans = Vec::new();
    for &u in units {
        let TemplateUnit::Paired(r1, r2, orient) = u else {
            continue;
        };
        let c1s = &per_read[r1].chains;
        let c2s = &per_read[r2].chains;
        if c1s.is_empty() || c2s.is_empty() {
            continue;
        }
        let c1 = &c1s[0];
        let c2 = &c2s[0];
        if c1.raw.t_id != c2.raw.t_id || c1.mapq < 10 || c2.mapq < 10 {
            continue;
        }
        if let Some((span, _, _)) = pair_concordance(
            c1.raw.strand,
            c1.raw.ts,
            c1.raw.te,
            c2.raw.strand,
            c2.raw.ts,
            c2.raw.te,
            orient,
            cfg.min_insert,
            cfg.max_insert,
        ) {
            spans.push(span);
        }
    }
    if spans.len() < 16 {
        let mu = 0.5 * f64::from(cfg.min_insert + cfg.max_insert);
        let sigma = (f64::from(cfg.max_insert - cfg.min_insert) / 6.0).max(25.0);
        return (mu, sigma);
    }
    spans.sort_unstable();
    let mid = spans.len() / 2;
    let med = f64::from(spans[mid]);
    let mut devs: Vec<f64> = spans.iter().map(|&s| (f64::from(s) - med).abs()).collect();
    devs.sort_unstable_by(f64::total_cmp);
    let mad = devs[devs.len() / 2];
    let sigma = (1.4826 * mad).max(15.0);
    (med, sigma)
}

#[derive(Copy, Clone)]
struct PairCandidate {
    i1: usize,
    i2: usize,
    joint_score: i32,
    tlen1: i32,
    tlen2: i32,
}

#[inline]
fn insert_penalty(span: i32, mu: f64, sigma: f64, temp: f64) -> i32 {
    let z = (f64::from(span) - mu) / sigma.max(15.0);
    (0.5 * z * z * temp.clamp(1.0, 10.0)).min(30.0).floor() as i32
}

#[allow(clippy::too_many_arguments)]
fn try_rescue_mate(
    anchor_ch: &ClassifiedChain,
    partner_idx: usize,
    partner_seq: &[u8],
    partner_mate_bits: u16,
    orient: u32,
    targets: &BlSeqsView,
    cfg: &BlReadMapCfg,
    ctx: &AlignCtx<'_>,
    ws: &mut MapWorkerScratch,
    pair_id: i32,
) -> Option<(EmittedMapping, Vec<u32>)> {
    let t_id = anchor_ch.raw.t_id;
    let t_seq = unsafe { targets.seq_slice_checked(t_id as usize) }?;
    let t_len = t_seq.len() as i32;
    let p_len = partner_seq.len() as i32;
    if p_len == 0 || t_len == 0 {
        return None;
    }

    let (exp_strand, win_s_raw, win_e_raw) = match orient {
        READ_ORIENT_RF => {
            if anchor_ch.raw.strand < 0 {
                (
                    1i8,
                    anchor_ch.raw.ts + cfg.min_insert - p_len,
                    anchor_ch.raw.ts + cfg.max_insert + 16,
                )
            } else {
                (
                    -1i8,
                    anchor_ch.raw.te - cfg.max_insert - 16,
                    anchor_ch.raw.te - cfg.min_insert + p_len,
                )
            }
        }
        READ_ORIENT_FF => (
            anchor_ch.raw.strand,
            anchor_ch.raw.ts - cfg.max_insert,
            anchor_ch.raw.te + cfg.max_insert,
        ),
        _ => {
            if anchor_ch.raw.strand > 0 {
                (
                    -1i8,
                    anchor_ch.raw.ts + cfg.min_insert - p_len,
                    anchor_ch.raw.ts + cfg.max_insert + 16,
                )
            } else {
                (
                    1i8,
                    anchor_ch.raw.te - cfg.max_insert - 16,
                    anchor_ch.raw.te - cfg.min_insert + p_len,
                )
            }
        }
    };

    let win_s = win_s_raw.clamp(0, t_len) as usize;
    let win_e = win_e_raw.clamp(0, t_len) as usize;
    if win_e <= win_s {
        return None;
    }

    let mut rc_tmp = core::mem::take(&mut ws.aln.rc_seq);
    let q_ori: &[u8] = if exp_strand < 0 {
        reverse_complement_into(partner_seq, ctx.comp_lut, &mut rc_tmp);
        &rc_tmp
    } else {
        partner_seq
    };

    ws.piece_cig.clear();
    let emit_cig = cfg.emit_cigar != 0;
    let outcome = block_local_pair(
        q_ori,
        &t_seq[win_s..win_e],
        ctx.aa_mat,
        ctx.lut,
        ctx.em,
        ctx.gaps,
        cfg.k,
        ctx.eff_block,
        cfg.z_drop,
        false,
        0,
        false,
        emit_cig,
        &mut ws.piece_cig,
        &mut ws.aln,
    );
    ws.aln.rc_seq = rc_tmp;

    if outcome.score < cfg.min_aln_score || outcome.qe <= outcome.qs || outcome.te <= outcome.ts {
        return None;
    }

    let ts = win_s as i32 + outcome.ts;
    let te = win_s as i32 + outcome.te;
    let (qs, qe) = if exp_strand < 0 {
        (p_len - outcome.qe, p_len - outcome.qs)
    } else {
        (outcome.qs, outcome.qe)
    };

    let mut norm_cig = Vec::new();
    if emit_cig {
        left_normalize_cigar_into(
            partner_seq,
            qs as usize,
            qe as usize,
            exp_strand,
            t_seq,
            ts as usize,
            te as usize,
            ctx.comp_lut,
            &ws.piece_cig,
            &mut ws.aln.norm_stack,
            &mut ws.aln.norm_cigar,
        );
        norm_cig.extend_from_slice(&ws.aln.norm_cigar);
    }

    let (cl, cr) = compute_clips(partner_seq.len(), qs, qe, exp_strand);
    let rec = EmittedMapping {
        q_idx: partner_idx as u32,
        t_idx: t_id,
        score: outcome.score,
        matches: outcome.matches,
        mismatches: outcome.mismatches,
        gaps: outcome.gaps,
        mapq: anchor_ch.mapq,
        info: MAP_FLAG_PRIMARY
            | MAP_FLAG_PROPER_PAIR
            | MAP_FLAG_MATE_RESCUED
            | MAP_FLAG_MATE_MAPPED
            | partner_mate_bits,
        pair_id,
        tlen: 0,
        clip_left: cl,
        clip_right: cr,
        weight: 1.0,
        qs,
        qe,
        qst: exp_strand,
        ts,
        te,
        tst: 1,
        cig_off: 0,
        cig_len: norm_cig.len(),
    };
    Some((rec, norm_cig))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn map_paired_template(
    r1: usize,
    r2: usize,
    orient: u32,
    queries: &BlSeqsView,
    rc1: &ReadChains,
    rc2: &ReadChains,
    targets: &BlSeqsView,
    cfg: &BlReadMapCfg,
    ctx: &AlignCtx<'_>,
    ins_mu: f64,
    ins_sigma: f64,
    ws: &mut MapWorkerScratch,
    out_recs: &mut Vec<EmittedMapping>,
    out_cigar: &mut Vec<u32>,
) {
    let raw_q1 = unsafe { queries.seq_slice(r1) };
    let raw_q2 = unsafe { queries.seq_slice(r2) };
    let pair_id = r1 as i32;
    let m1_bits = mate_bits(READ_MATE_R1);
    let m2_bits = mate_bits(READ_MATE_R2);

    let mut cands: Vec<PairCandidate> = Vec::new();
    for (i1, c1) in rc1.chains.iter().enumerate() {
        for (i2, c2) in rc2.chains.iter().enumerate() {
            if c1.raw.t_id != c2.raw.t_id {
                continue;
            }
            if let Some((span, tlen1, tlen2)) = pair_concordance(
                c1.raw.strand,
                c1.raw.ts,
                c1.raw.te,
                c2.raw.strand,
                c2.raw.ts,
                c2.raw.te,
                orient,
                cfg.min_insert,
                cfg.max_insert,
            ) {
                let pen = insert_penalty(span, ins_mu, ins_sigma, cfg.softmax_temp);
                cands.push(PairCandidate {
                    i1,
                    i2,
                    joint_score: c1.raw.score + c2.raw.score - pen,
                    tlen1,
                    tlen2,
                });
            }
        }
    }

    if !cands.is_empty() {
        cands.sort_unstable_by(|a, b| {
            b.joint_score
                .cmp(&a.joint_score)
                .then_with(|| rc1.chains[a.i1].raw.t_id.cmp(&rc1.chains[b.i1].raw.t_id))
        });

        // Deduplicate candidates sharing identical target placement intervals.
        let mut kept: Vec<PairCandidate> = Vec::with_capacity(cfg.max_secondary + 1);
        let best_js = cands[0].joint_score;
        let sec_floor = (f64::from(best_js) * cfg.secondary_ratio).floor() as i32;
        let max_keep = cfg.max_secondary + 1;
        for cand in cands {
            if kept.len() >= max_keep {
                break;
            }
            if !kept.is_empty() && cand.joint_score < sec_floor {
                break;
            }
            let c1 = &rc1.chains[cand.i1].raw;
            let c2 = &rc2.chains[cand.i2].raw;
            let dup = kept.iter().any(|k| {
                let kc1 = &rc1.chains[k.i1].raw;
                let kc2 = &rc2.chains[k.i2].raw;
                kc1.t_id == c1.t_id && (kc1.ts - c1.ts).abs() <= 20 && (kc2.ts - c2.ts).abs() <= 20
            });
            if !dup {
                kept.push(cand);
            }
        }

        let sub_js = if kept.len() > 1 {
            kept[1].joint_score
        } else {
            0
        };
        let sub_cnt = kept.len().saturating_sub(1) as u32;
        let prim_cnt =
            (rc1.chains[kept[0].i1].raw.anchor_len + rc2.chains[kept[0].i2].raw.anchor_len) as i32;
        let pair_mq = compute_chain_mapq(best_js, sub_js, prim_cnt, sub_cnt);

        let mut pair_emitted: Vec<(usize, usize, i32)> = Vec::with_capacity(kept.len());
        let start_recs = out_recs.len();

        for (pi, cand) in kept.iter().enumerate() {
            let is_prim = pi == 0;
            let common = MAP_FLAG_PROPER_PAIR
                | MAP_FLAG_MATE_MAPPED
                | if is_prim { MAP_FLAG_PRIMARY } else { 0 };
            let mq_opt = Some(if is_prim { pair_mq } else { 0 });

            let before1 = out_recs.len();
            let cig_before1 = out_cigar.len();
            let n1 = extend_or_project_chain(
                r1 as u32,
                raw_q1,
                rc1,
                &rc1.chains[cand.i1],
                targets,
                cfg,
                ctx,
                ws,
                common | m1_bits,
                pair_id,
                cand.tlen1,
                mq_opt,
                false,
                out_recs,
                out_cigar,
            );
            if n1 == 0 {
                continue;
            }
            let before2 = out_recs.len();
            let n2 = extend_or_project_chain(
                r2 as u32,
                raw_q2,
                rc2,
                &rc2.chains[cand.i2],
                targets,
                cfg,
                ctx,
                ws,
                common | m2_bits,
                pair_id,
                cand.tlen2,
                mq_opt,
                false,
                out_recs,
                out_cigar,
            );
            if n2 == 0 {
                out_recs.truncate(before1);
                out_cigar.truncate(cig_before1);
                continue;
            }
            let r1_rec = out_recs[before1];
            let r2_rec = out_recs[before2];
            let actual_span = r1_rec.te.max(r2_rec.te) - r1_rec.ts.min(r2_rec.ts);
            let (tl1, tl2) = if r1_rec.ts <= r2_rec.ts {
                (actual_span, -actual_span)
            } else {
                (-actual_span, actual_span)
            };
            out_recs[before1].tlen = tl1;
            out_recs[before2].tlen = tl2;
            let aln_pair_score = r1_rec.score + r2_rec.score
                - insert_penalty(actual_span, ins_mu, ins_sigma, cfg.softmax_temp);
            pair_emitted.push((before1, before2, aln_pair_score));
        }

        if !pair_emitted.is_empty() {
            // Ensure highest-scoring pair carries primary flags and template-level softmax weights.
            let scores: Vec<i32> = pair_emitted.iter().map(|&(_, _, ps)| ps).collect();
            let (best_p, weights) = softmax_scores(&scores, cfg.softmax_temp);
            for (idx, &(idx1, idx2, _)) in pair_emitted.iter().enumerate() {
                let w = weights[idx];
                out_recs[idx1].weight = w;
                out_recs[idx2].weight = w;
                if idx == best_p {
                    out_recs[idx1].info |= MAP_FLAG_PRIMARY;
                    out_recs[idx2].info |= MAP_FLAG_PRIMARY;
                } else {
                    out_recs[idx1].info &= !MAP_FLAG_PRIMARY;
                    out_recs[idx2].info &= !MAP_FLAG_PRIMARY;
                    out_recs[idx1].mapq = 0;
                    out_recs[idx2].mapq = 0;
                }
            }
            let _ = start_recs;
            return;
        }
    }

    // Mate rescue when one mate anchors confidently and its partner has no concordant chain.
    if cfg.mate_rescue != 0 && cfg.run_align != 0 {
        let try_pair_rescue = |anchor_idx: usize,
                               anchor_seq: &[u8],
                               anchor_rc: &ReadChains,
                               anchor_mate: u16,
                               partner_idx: usize,
                               partner_seq: &[u8],
                               partner_mate: u16,
                               ws: &mut MapWorkerScratch,
                               out_recs: &mut Vec<EmittedMapping>,
                               out_cigar: &mut Vec<u32>|
         -> bool {
            if anchor_rc.chains.is_empty() {
                return false;
            }
            let ach = &anchor_rc.chains[0];
            if ach.mapq < cfg.rescue_min_mapq {
                return false;
            }
            let Some((mut rescued, r_cig)) = try_rescue_mate(
                ach,
                partner_idx,
                partner_seq,
                partner_mate,
                orient,
                targets,
                cfg,
                ctx,
                ws,
                pair_id,
            ) else {
                return false;
            };
            let before = out_recs.len();
            let cig_before = out_cigar.len();
            let n_a = extend_or_project_chain(
                anchor_idx as u32,
                anchor_seq,
                anchor_rc,
                ach,
                targets,
                cfg,
                ctx,
                ws,
                MAP_FLAG_PRIMARY | MAP_FLAG_PROPER_PAIR | MAP_FLAG_MATE_MAPPED | anchor_mate,
                pair_id,
                0,
                Some(ach.mapq),
                false,
                out_recs,
                out_cigar,
            );
            if n_a == 0 {
                return false;
            }
            let a_rec = out_recs[before];
            let Some((span, tl_a, tl_p)) = pair_concordance(
                a_rec.qst,
                a_rec.ts,
                a_rec.te,
                rescued.qst,
                rescued.ts,
                rescued.te,
                orient,
                cfg.min_insert,
                cfg.max_insert,
            ) else {
                out_recs.truncate(before);
                out_cigar.truncate(cig_before);
                return false;
            };
            let _ = span;
            out_recs[before].tlen = tl_a;
            rescued.tlen = tl_p;
            rescued.cig_off = out_cigar.len();
            if cfg.emit_cigar != 0 && !r_cig.is_empty() {
                out_cigar.extend_from_slice(&r_cig);
            }
            out_recs.push(rescued);
            true
        };

        if !rc1.chains.is_empty()
            && rc2.chains.is_empty()
            && try_pair_rescue(
                r1, raw_q1, rc1, m1_bits, r2, raw_q2, m2_bits, ws, out_recs, out_cigar,
            )
        {
            return;
        }
        if !rc2.chains.is_empty()
            && rc1.chains.is_empty()
            && try_pair_rescue(
                r2, raw_q2, rc2, m2_bits, r1, raw_q1, m1_bits, ws, out_recs, out_cigar,
            )
        {
            return;
        }
    }

    // Discordant or singleton fallback: map each mate independently while retaining pair_id.
    let s1 = out_recs.len();
    let n1 = map_single_read(
        r1, raw_q1, rc1, targets, cfg, ctx, ws, pair_id, m1_bits, out_recs, out_cigar,
    );
    let s2 = out_recs.len();
    let n2 = map_single_read(
        r2, raw_q2, rc2, targets, cfg, ctx, ws, pair_id, m2_bits, out_recs, out_cigar,
    );
    if n1 > 0 && n2 > 0 {
        for r in &mut out_recs[s1..s2 + n2] {
            r.info |= MAP_FLAG_MATE_MAPPED;
        }
    }
}

fn softmax_scores(scores: &[i32], temp: f64) -> (usize, Vec<f32>) {
    if scores.is_empty() {
        return (0, Vec::new());
    }
    let eff_t = temp.max(1e-3);
    let mut max_s = i32::MIN;
    let mut best_idx = 0usize;
    for (idx, &s) in scores.iter().enumerate() {
        if s > max_s {
            max_s = s;
            best_idx = idx;
        }
    }
    let mut exps = Vec::with_capacity(scores.len());
    let mut sum = 0.0f64;
    for &s in scores {
        let e = (f64::from(s - max_s) / eff_t).clamp(-50.0, 0.0).exp();
        exps.push(e);
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    let weights = exps.into_iter().map(|e| (e * inv) as f32).collect();
    (best_idx, weights)
}

pub(crate) fn apply_softmax_weights(recs: &mut [EmittedMapping], temp: f64) {
    let scores: Vec<i32> = recs
        .iter()
        .filter(|r| (r.info & MAP_FLAG_SUPPLEMENTARY) == 0)
        .map(|r| r.score)
        .collect();
    if scores.is_empty() {
        return;
    }
    let (_, weights) = softmax_scores(&scores, temp);
    let mut wi = 0usize;
    let mut primary_w = 1.0f32;
    for r in recs.iter_mut() {
        if (r.info & MAP_FLAG_SUPPLEMENTARY) == 0 {
            let w = weights[wi];
            wi += 1;
            r.weight = w;
            if (r.info & MAP_FLAG_PRIMARY) != 0 {
                primary_w = w;
            }
        }
    }
    for r in recs.iter_mut() {
        if (r.info & MAP_FLAG_SUPPLEMENTARY) != 0 {
            r.weight = primary_w;
        }
    }
}

pub(crate) fn pack_mappings_out(
    tile_outs: Vec<(Vec<EmittedMapping>, Vec<u32>)>,
    emit_cigar: bool,
    out: *mut BlReadMappingsResult,
) {
    let mut total_recs = 0usize;
    let mut total_ops = 0usize;
    for (recs, ops) in &tile_outs {
        total_recs += recs.len();
        total_ops += ops.len();
    }
    if total_recs == 0 {
        unsafe { *out = BlReadMappingsResult::empty() };
        return;
    }

    let mut q_idx = Vec::with_capacity(total_recs);
    let mut t_idx = Vec::with_capacity(total_recs);
    let mut scores = Vec::with_capacity(total_recs);
    let mut matches = Vec::with_capacity(total_recs);
    let mut mismatches = Vec::with_capacity(total_recs);
    let mut gaps = Vec::with_capacity(total_recs);
    let mut mapq = Vec::with_capacity(total_recs);
    let mut infos = Vec::with_capacity(total_recs);
    let mut pair_ids = Vec::with_capacity(total_recs);
    let mut tlens = Vec::with_capacity(total_recs);
    let mut clip_l = Vec::with_capacity(total_recs);
    let mut clip_r = Vec::with_capacity(total_recs);
    let mut weights = Vec::with_capacity(total_recs);
    let mut qs = Vec::with_capacity(total_recs);
    let mut qe = Vec::with_capacity(total_recs);
    let mut qst = Vec::with_capacity(total_recs);
    let mut ts = Vec::with_capacity(total_recs);
    let mut te = Vec::with_capacity(total_recs);
    let mut tst = Vec::with_capacity(total_recs);
    let mut cig_offs = Vec::with_capacity(total_recs);
    let mut cig_lens = Vec::with_capacity(total_recs);
    let mut all_ops = if emit_cigar {
        Vec::with_capacity(total_ops)
    } else {
        Vec::new()
    };

    for (recs, ops) in tile_outs {
        let base_op = all_ops.len();
        if emit_cigar && !ops.is_empty() {
            all_ops.extend_from_slice(&ops);
        }
        for r in recs {
            q_idx.push(r.q_idx);
            t_idx.push(r.t_idx);
            scores.push(r.score);
            matches.push(r.matches);
            mismatches.push(r.mismatches);
            gaps.push(r.gaps);
            mapq.push(r.mapq);
            infos.push(r.info);
            pair_ids.push(r.pair_id);
            tlens.push(r.tlen);
            clip_l.push(r.clip_left);
            clip_r.push(r.clip_right);
            weights.push(r.weight);
            qs.push(r.qs);
            qe.push(r.qe);
            qst.push(r.qst);
            ts.push(r.ts);
            te.push(r.te);
            tst.push(r.tst);
            if emit_cigar {
                cig_offs.push((base_op + r.cig_off) as i32);
                cig_lens.push(r.cig_len as i32);
            } else {
                cig_offs.push(0);
                cig_lens.push(0);
            }
        }
    }

    unsafe {
        *out = BlReadMappingsResult {
            n_mappings: total_recs,
            query_indices: BlBuf::from_vec(q_idx),
            target_indices: BlBuf::from_vec(t_idx),
            scores: BlBuf::from_vec(scores),
            matches: BlBuf::from_vec(matches),
            mismatches: BlBuf::from_vec(mismatches),
            gaps: BlBuf::from_vec(gaps),
            mapq: BlBuf::from_vec(mapq),
            infos: BlBuf::from_vec(infos),
            pair_ids: BlBuf::from_vec(pair_ids),
            template_lengths: BlBuf::from_vec(tlens),
            clip_lefts: BlBuf::from_vec(clip_l),
            clip_rights: BlBuf::from_vec(clip_r),
            weights: BlBuf::from_vec(weights),
            query_intervals: BlIntervalsResult::from_vecs(qs, qe, qst),
            target_intervals: BlIntervalsResult::from_vecs(ts, te, tst),
            cigars: BlCigarsResult {
                ops: if emit_cigar {
                    BlBuf::from_vec(all_ops)
                } else {
                    BlBuf::empty::<u32>()
                },
                offsets: BlBuf::from_vec(cig_offs),
                lengths: BlBuf::from_vec(cig_lens),
            },
        };
    }
}
