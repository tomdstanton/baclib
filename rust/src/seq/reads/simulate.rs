//! Deterministic Rayon-parallel short-read, paired-end, and long-read simulator (`bl_reads_simulate`).

use crate::math::prng::{GOLDEN_GAMMA, Prng, prng_next_int, splitmix64};
use crate::seq::align::cigar::{OP_D, OP_EQ, OP_I, OP_X, push_coalesced, step_len_usize, step_op};
use crate::seq::reads::error::{
    BlErrorModelView, ErrorModelRef, HP_LUT_LEN, MAX_REGIMES, POS_BINS, compute_homopolymer_lengths,
};
use crate::seq::reads::{
    READ_CHEM_MASK, READ_CHEM_SHIFT, READ_IS_LONG_SHIFT, READ_MATE_R1, READ_MATE_R2,
    READ_ORIENT_FF, READ_ORIENT_MASK, READ_ORIENT_RF, READ_ORIENT_SHIFT, READ_PAIR_TAG_SHIFT,
    READ_RUN_ID_MASK, READ_RUN_ID_SHIFT,
};
use crate::soa::ascii::write_u64_decimal;
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;
use crate::soa::simd::reverse_complement_slice;

/// C-ABI configuration for `bl_reads_simulate`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlReadSimCfg {
    pub seed: u64,
    pub length_mean: f64,
    pub length_std: f64,
    pub insert_mean: f64,
    pub insert_std: f64,
    pub min_length: usize,
    pub max_length: usize,
    pub chemistry: u8,
    pub orientation: u8,
    pub is_long: u8,
    pub run_id: u8,
    pub chimera_rate: f64,
    pub junk_rate: f64,
    pub adapter_5p_ptr: *const u8,
    pub adapter_5p_len: usize,
    pub adapter_3p_ptr: *const u8,
    pub adapter_3p_len: usize,
    pub tpl_cdf_ptr: *const f64,
    pub length_dist: u8,
    pub want_truth: u8,
}

/// C-ABI output batch returned by `bl_reads_simulate`.
#[repr(C)]
pub struct BlReadSimResult {
    pub n_reads: usize,
    pub id_stride: usize,
    pub ids: BlBuf,
    pub seqs: BlBuf,
    pub quals: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
    pub infos: BlBuf,
    pub n_alns: usize,
    pub truth_rows: BlBuf,
    pub cigar_ops: BlBuf,
    pub cigar_lengths: BlBuf,
}

impl BlReadSimResult {
    const fn empty() -> Self {
        Self {
            n_reads: 0,
            id_stride: 0,
            ids: BlBuf::empty::<u8>(),
            seqs: BlBuf::empty::<u8>(),
            quals: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            infos: BlBuf::empty::<u32>(),
            n_alns: 0,
            truth_rows: BlBuf::empty::<i32>(),
            cigar_ops: BlBuf::empty::<u32>(),
            cigar_lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[derive(Copy, Clone)]
struct MolSeg {
    ti: u32,
    ts: usize,
    te: usize,
    is_rev: bool,
}

struct ChannelCtx<'a> {
    templates: BlSeqsView,
    circular: &'a [u8],
    tpl_cdf: &'a [f64],
    symbols: &'a [u8],
    kmer_lut: &'a [u8; 256],
    comp_lut: Option<&'a [u8; 256]>,
    sub_cdf: &'a [f32],
    model: &'a ErrorModelRef<'a>,
    stat_cdf: [f64; MAX_REGIMES],
    trans_cdf: [[f64; MAX_REGIMES]; MAX_REGIMES],
    s_cnt: usize,
    mean_q_err: f64,
    inv_sub: f64,
    inv_ins: f64,
    inv_del: f64,
    min_len: usize,
    chim_rate: f64,
    want_truth: bool,
    out_id_stride: usize,
}

#[derive(Default)]
struct SimChunkOut {
    ids: Vec<u8>,
    seqs: Vec<u8>,
    quals: Vec<u8>,
    lengths: Vec<i32>,
    infos: Vec<u32>,
    truth_rows: Vec<i32>,
    cigar_ops: Vec<u32>,
    cigar_lengths: Vec<i32>,
}

#[derive(Default)]
struct SimScratch {
    rc_buf: Vec<u8>,
    hp_buf: Vec<u8>,
    raw_ops: Vec<u32>,
    frag_segs: Vec<MolSeg>,
    mate_segs: Vec<MolSeg>,
    mol_pos: usize,
    mol_total: usize,
    regime: usize,
    delta_read: f64,
}

#[inline]
fn next_normal(rng: &mut Prng) -> f64 {
    let u1 = rng.next_f64().clamp(1e-15, 1.0 - 1e-15);
    (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * rng.next_f64()).cos()
}

#[inline]
fn sample_gamma(rng: &mut Prng, shape: f64, scale: f64) -> f64 {
    let (k, boost) = if shape < 1.0 {
        (
            shape + 1.0,
            rng.next_f64().clamp(1e-15, 1.0).powf(1.0 / shape.max(1e-6)),
        )
    } else {
        (shape, 1.0)
    };
    let d = k - (1.0 / 3.0);
    let c = (9.0 * d).sqrt().recip();
    for _ in 0..128 {
        let x = next_normal(rng);
        let v0 = 1.0 + c * x;
        if v0 <= 0.0 {
            continue;
        }
        let v = v0 * v0 * v0;
        let u = rng.next_f64().clamp(1e-15, 1.0);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 || u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v * boost * scale;
        }
    }
    shape * scale
}

#[inline]
fn sample_geom_len(rng: &mut Prng, ext: f64) -> usize {
    let mut len = 1usize;
    while ext > 0.0 && len < 32 && rng.next_f64() < ext {
        len += 1;
    }
    len
}

#[inline]
fn sample_discrete(cdf: &[f64], rng: &mut Prng) -> usize {
    let u = rng.next_f64();
    cdf.iter()
        .position(|&c| u <= c)
        .unwrap_or_else(|| cdf.len().saturating_sub(1))
}

#[inline]
fn trim_nul(mut s: &[u8]) -> &[u8] {
    while let Some(&0) = s.last() {
        s = &s[..s.len() - 1];
    }
    s
}

#[inline]
fn push_read_meta(
    tpl_id: &[u8],
    frag_idx: u64,
    stride: usize,
    len: usize,
    info: u32,
    ch: &mut SimChunkOut,
) {
    let base = ch.ids.len();
    ch.ids.resize(base + stride, 0);
    let mut tmp = Vec::with_capacity(stride);
    tmp.extend_from_slice(tpl_id);
    tmp.extend_from_slice(b":f");
    write_u64_decimal(frag_idx, &mut tmp);
    let n = tmp.len().min(stride);
    ch.ids[base..base + n].copy_from_slice(&tmp[..n]);
    ch.lengths.push(len as i32);
    ch.infos.push(info);
}

#[inline]
fn push_span_segs(
    ti: u32,
    t_len: usize,
    start: usize,
    len: usize,
    is_circ: bool,
    is_rev: bool,
    out: &mut Vec<MolSeg>,
) {
    if t_len == 0 || len == 0 {
        return;
    }
    let base = out.len();
    if !is_circ {
        let s = start.min(t_len);
        let e = s.saturating_add(len).min(t_len);
        if e > s {
            out.push(MolSeg {
                ti,
                ts: s,
                te: e,
                is_rev,
            });
        }
        return;
    }
    let (mut pos, mut rem) = (start % t_len, len);
    while rem > 0 {
        let take = rem.min(t_len - pos);
        out.push(MolSeg {
            ti,
            ts: pos,
            te: pos + take,
            is_rev,
        });
        rem -= take;
        pos = 0;
    }
    if is_rev {
        out[base..].reverse();
    }
}

fn build_frag_segs(
    ctx: &ChannelCtx<'_>,
    ti: usize,
    t_len: usize,
    is_circ: bool,
    frag_len: usize,
    rand_single: bool,
    rng: &mut Prng,
    out: &mut Vec<MolSeg>,
) {
    out.clear();
    let has_comp = ctx.comp_lut.is_some();
    let min_seg = ctx.min_len.min(frag_len / 2);
    if ctx.chim_rate > 0.0
        && frag_len >= 2 * min_seg
        && min_seg > 0
        && rng.next_f64() < ctx.chim_rate
    {
        let split = min_seg + prng_next_int(&mut rng.0, frag_len - 2 * min_seg + 1);
        let s1 = prng_next_int(&mut rng.0, if is_circ { t_len } else { t_len - split + 1 });
        push_span_segs(
            ti as u32,
            t_len,
            s1,
            split,
            is_circ,
            has_comp && rng.next_f64() < 0.5,
            out,
        );

        let len2 = frag_len - split;
        let ti2 = if !ctx.tpl_cdf.is_empty() {
            sample_discrete(ctx.tpl_cdf, rng)
        } else {
            ti
        };
        let t2_len = unsafe { ctx.templates.seq_slice_checked(ti2) }.map_or(0, <[u8]>::len);
        let circ2 = ctx.circular.get(ti2).copied().unwrap_or(0) != 0;
        let (u_ti, u_len, u_circ) = if t2_len > 0 && (circ2 || t2_len >= len2) {
            (ti2, t2_len, circ2)
        } else {
            (ti, t_len, is_circ)
        };
        let take2 = if u_circ { len2 } else { len2.min(u_len) };
        let s2 = prng_next_int(&mut rng.0, if u_circ { u_len } else { u_len - take2 + 1 });
        push_span_segs(
            u_ti as u32,
            u_len,
            s2,
            take2,
            u_circ,
            has_comp && rng.next_f64() < 0.5,
            out,
        );
    } else {
        let start = prng_next_int(
            &mut rng.0,
            if is_circ { t_len } else { t_len - frag_len + 1 },
        );
        let rev = rand_single && has_comp && rng.next_f64() < 0.5;
        push_span_segs(ti as u32, t_len, start, frag_len, is_circ, rev, out);
    }
}

fn slice_mol_segs(
    segs: &[MolSeg],
    offset: usize,
    len: usize,
    rev_slice: bool,
    out: &mut Vec<MolSeg>,
) {
    out.clear();
    let end = offset.saturating_add(len);
    let mut cur = 0usize;
    for &seg in segs {
        let slen = seg.te - seg.ts;
        let (ov_s, ov_e) = (offset.max(cur), end.min(cur + slen));
        if ov_e > ov_s {
            let (a, b) = (ov_s - cur, ov_e - cur);
            let (ts, te) = if !seg.is_rev {
                (seg.ts + a, seg.ts + b)
            } else {
                (seg.te - b, seg.te - a)
            };
            out.push(MolSeg {
                ti: seg.ti,
                ts,
                te,
                is_rev: seg.is_rev,
            });
        }
        cur += slen;
        if cur >= end {
            break;
        }
    }
    if rev_slice {
        out.reverse();
        for seg in out.iter_mut() {
            seg.is_rev = !seg.is_rev;
        }
    }
}

fn emit_junk(
    rlen: usize,
    tpl_id: &[u8],
    f: u64,
    info: u32,
    ctx: &ChannelCtx<'_>,
    rng: &mut Prng,
    ch: &mut SimChunkOut,
) {
    for _ in 0..rlen {
        ch.seqs
            .push(ctx.symbols[prng_next_int(&mut rng.0, ctx.symbols.len())]);
        ch.quals.push(3 + prng_next_int(&mut rng.0, 7) as u8);
    }
    push_read_meta(tpl_id, f, ctx.out_id_stride, rlen, info, ch);
}

fn mutate_span(
    raw_slice: &[u8],
    ctx: &ChannelCtx<'_>,
    sc: &mut SimScratch,
    rng: &mut Prng,
    ch: &mut SimChunkOut,
    record_ops: bool,
) {
    let (n_syms, l) = (ctx.symbols.len(), raw_slice.len());
    if l == 0 {
        return;
    }
    compute_homopolymer_lengths(raw_slice, ctx.kmer_lut, n_syms, &mut sc.hp_buf);
    let base_err = ctx.model.sub_rate + ctx.model.ins_rate + ctx.model.del_rate;
    let total_den = sc.mol_total.max(1);
    let mut j = 0usize;

    while j < l {
        if ctx.s_cnt > 1 {
            sc.regime = sample_discrete(&ctx.trans_cdf[sc.regime][..ctx.s_cnt], rng);
        }
        let (q_shift, s_sc, i_sc, d_sc) = ctx.model.regime_param(sc.regime);
        let bin = (((sc.mol_pos + j) * POS_BINS) / total_den).min(POS_BINS - 1);
        let q_mean = ctx
            .model
            .pos_qual_mean
            .get(bin)
            .copied()
            .map_or(30.0, f64::from)
            + q_shift;
        let q_std = ctx
            .model
            .pos_qual_std
            .get(bin)
            .copied()
            .map_or(0.0, f64::from)
            .max(0.0);
        let q_sample = if q_std > 0.0 {
            q_mean + (0.5 * sc.delta_read + 0.866_025_403_784_438_6 * next_normal(rng)) * q_std
        } else {
            q_mean
        };
        let q_byte = (q_sample.round() as i32).clamp(2, 93) as u8;
        let orig = raw_slice[j].to_ascii_uppercase();
        if base_err <= 0.0 {
            ch.seqs.push(orig);
            ch.quals.push(q_byte);
            if record_ops {
                push_coalesced(&mut sc.raw_ops, 1, OP_EQ);
            }
            j += 1;
            continue;
        }

        let lam = (ctx.model.phred_err(q_byte) / ctx.mean_q_err).clamp(0.1, 20.0);
        let h = usize::from(sc.hp_buf[j]).min(HP_LUT_LEN - 1);
        let hp_mult = ctx.model.hp_scale(h);
        let p_del = (lam * ctx.model.del_rate * hp_mult * d_sc * ctx.inv_del).clamp(0.0, 0.45);
        let p_ins = (lam * ctx.model.ins_rate * hp_mult * i_sc * ctx.inv_ins).clamp(0.0, 0.45);
        let p_sub = (lam * ctx.model.sub_rate * s_sc * ctx.inv_sub).clamp(0.0, 0.90);

        let u = rng.next_f64();
        if u < p_del {
            let del_len = sample_geom_len(rng, ctx.model.indel_extend).min(l - j);
            if record_ops {
                push_coalesced(&mut sc.raw_ops, del_len as u32, OP_D);
            }
            j += del_len;
            continue;
        }
        if u < p_del + p_ins {
            let ins_len = sample_geom_len(rng, ctx.model.indel_extend);
            let stutter_p = if h >= 2 && hp_mult > 1.0 {
                ((hp_mult - 1.0) / hp_mult) / i_sc.max(1.0)
            } else {
                0.0
            };
            let orig_sym = ctx.kmer_lut[orig as usize] as usize;
            for _ in 0..ins_len {
                let b = if orig_sym < n_syms && rng.next_f64() < stutter_p {
                    ctx.symbols[orig_sym]
                } else {
                    ctx.symbols[prng_next_int(&mut rng.0, n_syms)]
                };
                ch.seqs.push(b);
                ch.quals.push(q_byte);
            }
            if record_ops {
                push_coalesced(&mut sc.raw_ops, ins_len as u32, OP_I);
            }
        }

        let sym = ctx.kmer_lut[orig as usize] as usize;
        if rng.next_f64() < p_sub && sym < n_syms && n_syms > 1 {
            let v = rng.next_f64() as f32;
            let row = &ctx.sub_cdf[sym * n_syms..(sym + 1) * n_syms];
            let alt = row
                .iter()
                .enumerate()
                .find(|&(idx, &cdf_val)| idx != sym && v <= cdf_val)
                .map_or((sym + 1) % n_syms, |(idx, _)| idx);
            ch.seqs.push(ctx.symbols[alt]);
            if record_ops {
                push_coalesced(&mut sc.raw_ops, 1, OP_X);
            }
        } else {
            ch.seqs.push(orig);
            if record_ops {
                push_coalesced(&mut sc.raw_ops, 1, OP_EQ);
            }
        }
        ch.quals.push(q_byte);
        j += 1;
    }
    sc.mol_pos += l;
}

fn emit_molecule(
    lead_ad: &[u8],
    segs: &[MolSeg],
    trail_ad: &[u8],
    ctx: &ChannelCtx<'_>,
    local_q: u32,
    sc: &mut SimScratch,
    rng: &mut Prng,
    ch: &mut SimChunkOut,
) -> usize {
    sc.mol_total = lead_ad.len() + segs.iter().map(|s| s.te - s.ts).sum::<usize>() + trail_ad.len();
    sc.mol_pos = 0;
    sc.regime = if ctx.s_cnt > 1 {
        sample_discrete(&ctx.stat_cdf[..ctx.s_cnt], rng)
    } else {
        0
    };
    sc.delta_read = next_normal(rng);

    let seq_start = ch.seqs.len();
    let (row_mark, clen_mark, ops_mark) = (
        ch.truth_rows.len(),
        ch.cigar_lengths.len(),
        ch.cigar_ops.len(),
    );
    if !lead_ad.is_empty() {
        mutate_span(lead_ad, ctx, sc, rng, ch, false);
    }

    for &seg in segs {
        let t_slice = unsafe { ctx.templates.seq_slice_checked(seg.ti as usize) }.unwrap_or(&[]);
        if seg.te > t_slice.len() || seg.ts >= seg.te {
            continue;
        }
        let q_seg_start = ch.seqs.len() - seq_start;
        if ctx.want_truth {
            sc.raw_ops.clear();
        }
        if seg.is_rev
            && let Some(clut) = ctx.comp_lut
        {
            sc.rc_buf.resize(seg.te - seg.ts, 0);
            reverse_complement_slice(&t_slice[seg.ts..seg.te], &mut sc.rc_buf, clut);
            let tmp = std::mem::take(&mut sc.rc_buf);
            mutate_span(&tmp, ctx, sc, rng, ch, ctx.want_truth);
            sc.rc_buf = tmp;
        } else {
            mutate_span(&t_slice[seg.ts..seg.te], ctx, sc, rng, ch, ctx.want_truth);
        }
        if ctx.want_truth && !sc.raw_ops.is_empty() {
            let (mut qs, mut qe, mut ts, mut te) =
                (q_seg_start, ch.seqs.len() - seq_start, seg.ts, seg.te);
            let (mut lo, mut hi) = (0usize, sc.raw_ops.len());
            while lo < hi && matches!(step_op(sc.raw_ops[lo]), OP_I | OP_D) {
                let d = step_len_usize(sc.raw_ops[lo]);
                if step_op(sc.raw_ops[lo]) == OP_I {
                    qs += d;
                } else if !seg.is_rev {
                    ts += d;
                } else {
                    te -= d;
                }
                lo += 1;
            }
            while hi > lo && matches!(step_op(sc.raw_ops[hi - 1]), OP_I | OP_D) {
                let d = step_len_usize(sc.raw_ops[hi - 1]);
                if step_op(sc.raw_ops[hi - 1]) == OP_I {
                    qe -= d;
                } else if !seg.is_rev {
                    te -= d;
                } else {
                    ts += d;
                }
                hi -= 1;
            }
            if lo < hi && qe > qs && te > ts {
                let (mut matches, mut mismatches, mut gaps) = (0i32, 0i32, 0i32);
                for &w in &sc.raw_ops[lo..hi] {
                    let ln = step_len_usize(w) as i32;
                    match step_op(w) {
                        OP_EQ => matches += ln,
                        OP_X => mismatches += ln,
                        OP_I | OP_D => gaps += ln,
                        _ => {}
                    }
                }
                if matches + mismatches > 0 {
                    if seg.is_rev {
                        ch.cigar_ops
                            .extend(sc.raw_ops[lo..hi].iter().rev().copied());
                    } else {
                        ch.cigar_ops.extend_from_slice(&sc.raw_ops[lo..hi]);
                    }
                    ch.cigar_lengths.push((hi - lo) as i32);
                    ch.truth_rows.extend_from_slice(&[
                        local_q as i32,
                        seg.ti as i32,
                        matches,
                        mismatches,
                        gaps,
                        qs as i32,
                        qe as i32,
                        if seg.is_rev { -1 } else { 1 },
                        ts as i32,
                        te as i32,
                    ]);
                }
            }
        }
    }

    if !trail_ad.is_empty() {
        mutate_span(trail_ad, ctx, sc, rng, ch, false);
    }
    if ch.seqs.len() == seq_start {
        ch.truth_rows.truncate(row_mark);
        ch.cigar_lengths.truncate(clen_mark);
        ch.cigar_ops.truncate(ops_mark);
        ch.seqs.push(ctx.symbols[0]);
        ch.quals.push(2);
    }
    ch.seqs.len() - seq_start
}

/// Simulate deterministic short, paired-end, or long reads across `templates` in parallel.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_reads_simulate(
    templates: BlSeqsView,
    tpl_ids_ptr: *const u8,
    tpl_id_stride: usize,
    circular_ptr: *const u8,
    frag_offsets_ptr: *const u64,
    symbols_ptr: *const u8,
    kmer_lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    comp_lut_len: usize,
    model_ptr: *const BlErrorModelView,
    cfg_ptr: *const BlReadSimCfg,
    out: *mut BlReadSimResult,
) {
    if out.is_null() {
        return;
    }
    if frag_offsets_ptr.is_null()
        || symbols_ptr.is_null()
        || kmer_lut_ptr.is_null()
        || model_ptr.is_null()
        || cfg_ptr.is_null()
        || templates.n_seqs == 0
    {
        unsafe { *out = BlReadSimResult::empty() };
        return;
    }

    let n_tpls = templates.n_seqs;
    let frag_offsets = unsafe { slice_or_empty(frag_offsets_ptr, n_tpls + 1) };
    let total_frags = frag_offsets[n_tpls] as usize;
    let cfg = unsafe { *cfg_ptr };
    let model = unsafe { ErrorModelRef::from_raw(&*model_ptr) };
    let n_syms = model.n_syms;
    if total_frags == 0 || n_syms == 0 {
        unsafe { *out = BlReadSimResult::empty() };
        return;
    }

    let symbols = unsafe { slice_or_empty(symbols_ptr, n_syms) };
    let kmer_lut: &[u8; 256] = unsafe { &*(kmer_lut_ptr as *const [u8; 256]) };
    let comp_lut = (!comp_lut_ptr.is_null() && comp_lut_len >= 256)
        .then(|| unsafe { &*(comp_lut_ptr as *const [u8; 256]) });
    let circular = unsafe { slice_or_empty(circular_ptr, n_tpls) };
    let tpl_ids = unsafe { slice_or_empty(tpl_ids_ptr, n_tpls.saturating_mul(tpl_id_stride)) };
    let tpl_cdf = unsafe { slice_or_empty(cfg.tpl_cdf_ptr, n_tpls) };
    let ad5 = unsafe { slice_or_empty(cfg.adapter_5p_ptr, cfg.adapter_5p_len) };
    let ad3 = unsafe { slice_or_empty(cfg.adapter_3p_ptr, cfg.adapter_3p_len) };
    let ad5_rc: Vec<u8> = if !ad5.is_empty()
        && let Some(clut) = comp_lut
    {
        let mut v = vec![0u8; ad5.len()];
        reverse_complement_slice(ad5, &mut v, clut);
        v
    } else {
        ad5.to_vec()
    };

    let mut sub_cdf = vec![0.0f32; n_syms * n_syms];
    for r in 0..n_syms {
        let mut acc = 0.0f64;
        for c in 0..n_syms {
            if c != r {
                acc += model.sub_prob(r, c);
            }
            sub_cdf[r * n_syms + c] = acc as f32;
        }
        if acc > 0.0 {
            for c in 0..n_syms {
                sub_cdf[r * n_syms + c] = (f64::from(sub_cdf[r * n_syms + c]) / acc) as f32;
            }
        }
    }

    let s_cnt = model.n_regimes.clamp(1, MAX_REGIMES);
    let stat_pi = model.stationary_regimes();
    let (mut stat_cdf, mut trans_cdf) =
        ([1.0f64; MAX_REGIMES], [[1.0f64; MAX_REGIMES]; MAX_REGIMES]);
    let mut acc_pi = 0.0f64;
    for a in 0..s_cnt {
        acc_pi += stat_pi[a];
        stat_cdf[a] = if a + 1 == s_cnt { 1.0 } else { acc_pi };
        if s_cnt > 1 && model.regime_trans.len() >= s_cnt * s_cnt {
            let mut acc_r = 0.0f64;
            for b in 0..s_cnt {
                acc_r += f64::from(model.regime_trans[a * s_cnt + b]).max(0.0);
                trans_cdf[a][b] = if b + 1 == s_cnt { 1.0 } else { acc_r };
            }
        }
    }

    let n_qbins = model.pos_qual_mean.len().max(1);
    let (mut mean_q_err, mut norm_sub, mut norm_ins, mut norm_del) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for s in 0..s_cnt {
        let ps = stat_pi[s];
        let (qs, ss, is, ds) = model.regime_param(s);
        norm_sub += ps * ss;
        norm_ins += ps * is;
        norm_del += ps * ds;
        for b in 0..n_qbins {
            let qm = model.pos_qual_mean.get(b).copied().map_or(30.0, f64::from);
            let qi = ((qm + qs).round() as i32).clamp(2, 93) as u8;
            mean_q_err += ps * model.phred_err(qi) / (n_qbins as f64);
        }
    }

    let max_tpl_id_len = (0..n_tpls)
        .filter(|_| !tpl_ids.is_empty())
        .map(|ti| trim_nul(&tpl_ids[ti * tpl_id_stride..(ti + 1) * tpl_id_stride]).len())
        .max()
        .unwrap_or(3);
    let out_id_stride = max_tpl_id_len + 2 + (total_frags.max(1).ilog10() as usize + 1);
    let (min_len, max_len) = (
        cfg.min_length.max(1),
        cfg.max_length.max(cfg.min_length.max(1)),
    );
    let (paired, want_truth) = (cfg.orientation != 0, cfg.want_truth != 0);
    let ctx = ChannelCtx {
        templates,
        circular,
        tpl_cdf,
        symbols,
        kmer_lut,
        comp_lut,
        sub_cdf: &sub_cdf,
        model: &model,
        stat_cdf,
        trans_cdf,
        s_cnt,
        mean_q_err: mean_q_err.max(1e-9),
        inv_sub: 1.0 / norm_sub.max(1e-9),
        inv_ins: 1.0 / norm_ins.max(1e-9),
        inv_del: 1.0 / norm_del.max(1e-9),
        min_len,
        chim_rate: cfg.chimera_rate.clamp(0.0, 0.9999),
        want_truth,
        out_id_stride,
    };

    let base_info = ((u32::from(cfg.orientation) & READ_ORIENT_MASK) << READ_ORIENT_SHIFT)
        | ((u32::from(cfg.chemistry) & READ_CHEM_MASK) << READ_CHEM_SHIFT)
        | ((u32::from(cfg.is_long != 0)) << READ_IS_LONG_SHIFT)
        | ((u32::from(cfg.run_id) & READ_RUN_ID_MASK) << READ_RUN_ID_SHIFT);
    let (len_mean, len_std) = (cfg.length_mean.max(1.0), cfg.length_std.max(0.0));
    let ln_sigma = if cfg.is_long != 0 && len_std > 0.0 && cfg.length_dist != 0 {
        (1.0 + (len_std / len_mean).powi(2)).ln().sqrt()
    } else {
        0.0
    };
    let ln_mu = if ln_sigma > 0.0 {
        len_mean.ln() - 0.5 * ln_sigma * ln_sigma
    } else {
        0.0
    };
    let (gamma_k, gamma_th) = if cfg.is_long != 0 && len_std > 0.0 && cfg.length_dist == 0 {
        ((len_mean / len_std).powi(2), (len_std * len_std) / len_mean)
    } else {
        (0.0, 0.0)
    };
    let junk_rate = cfg.junk_rate.clamp(0.0, 0.9999);

    let chunks = parallel_map_chunks(total_frags, 1024, |fs, fe| {
        let reads_est = (fe - fs) * if paired { 2 } else { 1 };
        let bp_est = reads_est.saturating_mul((len_mean as usize).clamp(32, 4096));
        let mut ch = SimChunkOut {
            ids: Vec::with_capacity(reads_est.saturating_mul(out_id_stride)),
            seqs: Vec::with_capacity(bp_est),
            quals: Vec::with_capacity(bp_est),
            lengths: Vec::with_capacity(reads_est),
            infos: Vec::with_capacity(reads_est),
            ..Default::default()
        };
        let mut sc = SimScratch::default();
        let mut ti = frag_offsets
            .partition_point(|&off| (off as usize) <= fs)
            .saturating_sub(1);

        for f in fs..fe {
            while ti + 1 < n_tpls && (frag_offsets[ti + 1] as usize) <= f {
                ti += 1;
            }
            let t_len = unsafe { templates.seq_slice_checked(ti) }.map_or(0, <[u8]>::len);
            let is_circ = circular.get(ti).copied().unwrap_or(0) != 0;
            if t_len == 0 || (!is_circ && t_len < min_len) {
                continue;
            }
            let tpl_id = if !tpl_ids.is_empty() {
                trim_nul(&tpl_ids[ti * tpl_id_stride..(ti + 1) * tpl_id_stride])
            } else {
                b"seq"
            };
            let mut rng = Prng::new(splitmix64(cfg.seed ^ (f as u64).wrapping_mul(GOLDEN_GAMMA)));

            if !paired {
                let sampled = if len_std <= 0.0 {
                    len_mean.round() as usize
                } else if cfg.is_long != 0 && cfg.length_dist == 0 {
                    sample_gamma(&mut rng, gamma_k, gamma_th).round().max(1.0) as usize
                } else if cfg.is_long != 0 {
                    (ln_mu + ln_sigma * next_normal(&mut rng)).exp().round() as usize
                } else {
                    (len_mean + len_std * next_normal(&mut rng))
                        .round()
                        .max(1.0) as usize
                };
                let mut rlen = sampled.clamp(min_len, max_len);
                if !is_circ {
                    rlen = rlen.min(t_len);
                }
                if junk_rate > 0.0 && rng.next_f64() < junk_rate {
                    emit_junk(rlen, tpl_id, f as u64, base_info, &ctx, &mut rng, &mut ch);
                    continue;
                }
                let mut segs = std::mem::take(&mut sc.frag_segs);
                build_frag_segs(&ctx, ti, t_len, is_circ, rlen, true, &mut rng, &mut segs);
                let local_q = ch.lengths.len() as u32;
                let ln = emit_molecule(ad5, &segs, ad3, &ctx, local_q, &mut sc, &mut rng, &mut ch);
                sc.frag_segs = segs;
                push_read_meta(tpl_id, f as u64, out_id_stride, ln, base_info, &mut ch);
            } else {
                let max_ins = if is_circ { max_len } else { t_len.min(max_len) };
                let ins_draw = cfg.insert_mean
                    + if cfg.insert_std > 0.0 {
                        cfg.insert_std * next_normal(&mut rng)
                    } else {
                        0.0
                    };
                let ins_len =
                    (ins_draw.round() as isize).clamp(min_len as isize, max_ins as isize) as usize;
                let r_draw = len_mean
                    + if len_std > 0.0 {
                        len_std * next_normal(&mut rng)
                    } else {
                        0.0
                    };
                let raw_rlen = r_draw.round().max(1.0) as usize;
                let (mate_len, overhang) = (
                    raw_rlen.clamp(min_len.min(ins_len), ins_len),
                    raw_rlen.saturating_sub(ins_len),
                );
                let tag_bits = (1u32 + ((f as u64) % 65_535) as u32) << READ_PAIR_TAG_SHIFT;

                if junk_rate > 0.0 && rng.next_f64() < junk_rate {
                    for mf in [READ_MATE_R1, READ_MATE_R2] {
                        emit_junk(
                            mate_len,
                            tpl_id,
                            f as u64,
                            base_info | mf | tag_bits,
                            &ctx,
                            &mut rng,
                            &mut ch,
                        );
                    }
                    continue;
                }
                let mut fsegs = std::mem::take(&mut sc.frag_segs);
                let mut msegs = std::mem::take(&mut sc.mate_segs);
                build_frag_segs(
                    &ctx, ti, t_len, is_circ, ins_len, false, &mut rng, &mut fsegs,
                );
                let frag_len: usize = fsegs.iter().map(|s| s.te - s.ts).sum();
                let eff_m = mate_len.min(frag_len);
                let rev_frag = comp_lut.is_some() && rng.next_f64() < 0.5;
                let (r_off, (rc_l, rc_r)) = (
                    frag_len - eff_m,
                    match cfg.orientation as u32 {
                        READ_ORIENT_RF => (true, false),
                        READ_ORIENT_FF => (rev_frag, rev_frag),
                        _ => (false, true),
                    },
                );
                let mates = if !rev_frag {
                    [(0, rc_l, READ_MATE_R1), (r_off, rc_r, READ_MATE_R2)]
                } else {
                    [(r_off, rc_r, READ_MATE_R1), (0, rc_l, READ_MATE_R2)]
                };
                for (off, rc, mf) in mates {
                    slice_mol_segs(&fsegs, off, eff_m, rc, &mut msegs);
                    let rt_ad: &[u8] = if overhang > 0 {
                        if rc {
                            &ad5_rc[..overhang.min(ad5_rc.len())]
                        } else {
                            &ad3[..overhang.min(ad3.len())]
                        }
                    } else {
                        &[]
                    };
                    let local_q = ch.lengths.len() as u32;
                    let ln = emit_molecule(
                        &[],
                        &msegs,
                        rt_ad,
                        &ctx,
                        local_q,
                        &mut sc,
                        &mut rng,
                        &mut ch,
                    );
                    push_read_meta(
                        tpl_id,
                        f as u64,
                        out_id_stride,
                        ln,
                        base_info | mf | tag_bits,
                        &mut ch,
                    );
                }
                sc.frag_segs = fsegs;
                sc.mate_segs = msegs;
            }
        }
        ch
    });

    let n_reads: usize = chunks.iter().map(|c| c.lengths.len()).sum();
    if n_reads == 0 {
        unsafe { *out = BlReadSimResult::empty() };
        return;
    }
    let total_bp: usize = chunks.iter().map(|c| c.seqs.len()).sum();
    let n_alns: usize = chunks.iter().map(|c| c.cigar_lengths.len()).sum();
    let total_ops: usize = chunks.iter().map(|c| c.cigar_ops.len()).sum();

    let mut all_ids = Vec::with_capacity(n_reads.saturating_mul(out_id_stride));
    let mut all_seqs = Vec::with_capacity(total_bp);
    let mut all_quals = Vec::with_capacity(total_bp);
    let mut all_offs = Vec::with_capacity(n_reads);
    let mut all_lens = Vec::with_capacity(n_reads);
    let mut all_infos = Vec::with_capacity(n_reads);
    let mut all_truth = Vec::with_capacity(n_alns.saturating_mul(10));
    let mut all_ops = Vec::with_capacity(total_ops);
    let mut all_c_lens = Vec::with_capacity(n_alns);
    let (mut cur_off, mut cur_q_base) = (0i32, 0i32);

    for ch in chunks {
        all_ids.extend_from_slice(&ch.ids);
        all_seqs.extend_from_slice(&ch.seqs);
        all_quals.extend_from_slice(&ch.quals);
        all_infos.extend_from_slice(&ch.infos);
        let ch_reads = ch.lengths.len() as i32;
        for ln in ch.lengths {
            all_offs.push(cur_off);
            all_lens.push(ln);
            cur_off = cur_off.saturating_add(ln);
        }
        if want_truth {
            for row in ch.truth_rows.chunks_exact(10) {
                all_truth.push(cur_q_base + row[0]);
                all_truth.extend_from_slice(&row[1..]);
            }
            all_ops.extend_from_slice(&ch.cigar_ops);
            all_c_lens.extend_from_slice(&ch.cigar_lengths);
        }
        cur_q_base += ch_reads;
    }

    unsafe {
        *out = BlReadSimResult {
            n_reads,
            id_stride: out_id_stride,
            ids: BlBuf::from_vec(all_ids),
            seqs: BlBuf::from_vec(all_seqs),
            quals: BlBuf::from_vec(all_quals),
            offsets: BlBuf::from_vec(all_offs),
            lengths: BlBuf::from_vec(all_lens),
            infos: BlBuf::from_vec(all_infos),
            n_alns,
            truth_rows: BlBuf::from_vec(all_truth),
            cigar_ops: BlBuf::from_vec(all_ops),
            cigar_lengths: BlBuf::from_vec(all_c_lens),
        };
    }
}
