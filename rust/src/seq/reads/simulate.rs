//! Deterministic Rayon-parallel short-read, paired-end, and long-read simulator (`bl_reads_simulate`).

use crate::math::prng::{GOLDEN_GAMMA, Prng, prng_next_int, splitmix64};
use crate::seq::reads::error::{
    BlErrorModelView, ErrorModelRef, HP_LUT_LEN, POS_BINS, compute_homopolymer_lengths,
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
        }
    }
}

#[inline]
fn next_normal(rng: &mut Prng) -> f64 {
    let u1 = rng.next_f64().clamp(1e-15, 1.0 - 1e-15);
    (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * rng.next_f64()).cos()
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
fn extract_slice(tpl: &[u8], start: usize, len: usize, is_circ: bool, out: &mut Vec<u8>) {
    let t_len = tpl.len();
    out.clear();
    out.reserve(len);
    if t_len == 0 || len == 0 {
        return;
    }
    if !is_circ {
        let s = start.min(t_len);
        out.extend_from_slice(&tpl[s..s.saturating_add(len).min(t_len)]);
        return;
    }
    let (mut pos, mut rem) = (start % t_len, len);
    while rem > 0 {
        let take = rem.min(t_len - pos);
        out.extend_from_slice(&tpl[pos..pos + take]);
        rem -= take;
        pos = 0;
    }
}

#[inline]
fn orient_slice<'a>(
    src: &'a [u8],
    rc: bool,
    comp_lut: Option<&[u8; 256]>,
    scratch: &'a mut Vec<u8>,
) -> &'a [u8] {
    if rc && let Some(clut) = comp_lut {
        scratch.resize(src.len(), 0);
        reverse_complement_slice(src, scratch, clut);
        scratch
    } else {
        src
    }
}

#[inline]
fn trim_nul(mut s: &[u8]) -> &[u8] {
    while let Some(&0) = s.last() {
        s = &s[..s.len() - 1];
    }
    s
}

#[inline]
fn format_read_id(tpl_id: &[u8], frag_idx: u64, out_stride: usize, dst: &mut Vec<u8>) {
    let base = dst.len();
    dst.resize(base + out_stride, 0);
    let mut tmp = Vec::with_capacity(out_stride);
    tmp.extend_from_slice(tpl_id);
    tmp.extend_from_slice(b":f");
    write_u64_decimal(frag_idx, &mut tmp);
    let n = tmp.len().min(out_stride);
    dst[base..base + n].copy_from_slice(&tmp[..n]);
}

#[allow(clippy::too_many_arguments)]
fn mutate_read(
    raw_slice: &[u8],
    symbols: &[u8],
    kmer_lut: &[u8; 256],
    sub_cdf: &[f32],
    model: &ErrorModelRef<'_>,
    mean_q_err: f64,
    rng: &mut Prng,
    hp_buf: &mut Vec<u8>,
    out_seq: &mut Vec<u8>,
    out_qual: &mut Vec<u8>,
) -> usize {
    let n_syms = symbols.len();
    let l = raw_slice.len();
    if l == 0 {
        return 0;
    }
    compute_homopolymer_lengths(raw_slice, kmer_lut, n_syms, hp_buf);
    let base_err = model.sub_rate + model.ins_rate + model.del_rate;
    let delta_read = next_normal(rng);
    let seq_start = out_seq.len();

    let mut j = 0usize;
    while j < l {
        let bin = ((j * POS_BINS) / l).min(POS_BINS - 1);
        let q_mean = model
            .pos_qual_mean
            .get(bin)
            .copied()
            .map_or(30.0, f64::from);
        let q_std = model
            .pos_qual_std
            .get(bin)
            .copied()
            .map_or(0.0, f64::from)
            .max(0.0);
        let q_sample = if q_std > 0.0 {
            q_mean + (0.5 * delta_read + 0.866_025_403_784_438_6 * next_normal(rng)) * q_std
        } else {
            q_mean
        };
        let q_byte = (q_sample.round() as i32).clamp(2, 93) as u8;
        let orig = raw_slice[j].to_ascii_uppercase();
        if base_err <= 0.0 {
            out_seq.push(orig);
            out_qual.push(q_byte);
            j += 1;
            continue;
        }

        let lam = (model.phred_err(q_byte) / mean_q_err).clamp(0.1, 20.0);
        let h = usize::from(hp_buf[j]).min(HP_LUT_LEN - 1);
        let hp_mult = model.hp_scale(h);
        let p_del = (lam * model.del_rate * hp_mult).clamp(0.0, 0.45);
        let p_ins = (lam * model.ins_rate * hp_mult).clamp(0.0, 0.45);
        let p_sub = (lam * model.sub_rate).clamp(0.0, 0.90);

        let u = rng.next_f64();
        if u < p_del {
            j += sample_geom_len(rng, model.indel_extend).min(l - j);
            continue;
        }
        if u < p_del + p_ins {
            let ins_len = sample_geom_len(rng, model.indel_extend);
            let stutter_p = if h >= 2 && hp_mult > 1.0 {
                (hp_mult - 1.0) / hp_mult
            } else {
                0.0
            };
            let orig_sym = kmer_lut[orig as usize] as usize;
            for _ in 0..ins_len {
                let b = if orig_sym < n_syms && rng.next_f64() < stutter_p {
                    symbols[orig_sym]
                } else {
                    symbols[prng_next_int(&mut rng.0, n_syms)]
                };
                out_seq.push(b);
                out_qual.push(q_byte);
            }
        }

        let sym = kmer_lut[orig as usize] as usize;
        if rng.next_f64() < p_sub && sym < n_syms && n_syms > 1 {
            let v = rng.next_f64() as f32;
            let row = &sub_cdf[sym * n_syms..(sym + 1) * n_syms];
            let alt = row
                .iter()
                .enumerate()
                .find(|&(idx, &cdf_val)| idx != sym && v <= cdf_val)
                .map_or((sym + 1) % n_syms, |(idx, _)| idx);
            out_seq.push(symbols[alt]);
        } else {
            out_seq.push(orig);
        }
        out_qual.push(q_byte);
        j += 1;
    }

    if out_seq.len() == seq_start {
        out_seq.push(raw_slice[0].to_ascii_uppercase());
        out_qual.push(2);
    }
    out_seq.len() - seq_start
}

struct SimChunkOut {
    ids: Vec<u8>,
    seqs: Vec<u8>,
    quals: Vec<u8>,
    lengths: Vec<i32>,
    infos: Vec<u32>,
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
    let tpl_ids = if !tpl_ids_ptr.is_null() && tpl_id_stride > 0 {
        unsafe { slice_or_empty(tpl_ids_ptr, n_tpls.saturating_mul(tpl_id_stride)) }
    } else {
        &[]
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

    let n_qbins = model.pos_qual_mean.len().max(1);
    let mean_q_err = ((0..n_qbins)
        .map(|b| {
            let qm = model
                .pos_qual_mean
                .get(b)
                .map_or(30, |&v| (v.round() as i32).clamp(2, 93) as u8);
            model.phred_err(qm)
        })
        .sum::<f64>()
        / (n_qbins as f64))
        .max(1e-9);

    let paired = cfg.orientation != 0;
    let max_tpl_id_len = (0..n_tpls)
        .filter(|_| !tpl_ids.is_empty())
        .map(|ti| trim_nul(&tpl_ids[ti * tpl_id_stride..(ti + 1) * tpl_id_stride]).len())
        .max()
        .unwrap_or(3);
    let out_id_stride = max_tpl_id_len + 2 + (total_frags.max(1).ilog10() as usize + 1);

    let base_info = ((u32::from(cfg.orientation) & READ_ORIENT_MASK) << READ_ORIENT_SHIFT)
        | ((u32::from(cfg.chemistry) & READ_CHEM_MASK) << READ_CHEM_SHIFT)
        | ((u32::from(cfg.is_long != 0)) << READ_IS_LONG_SHIFT)
        | ((u32::from(cfg.run_id) & READ_RUN_ID_MASK) << READ_RUN_ID_SHIFT);

    let len_mean = cfg.length_mean.max(1.0);
    let len_std = cfg.length_std.max(0.0);
    let ln_sigma = if cfg.is_long != 0 && len_std > 0.0 {
        (1.0 + (len_std / len_mean).powi(2)).ln().sqrt()
    } else {
        0.0
    };
    let ln_mu = if ln_sigma > 0.0 {
        len_mean.ln() - 0.5 * ln_sigma * ln_sigma
    } else {
        0.0
    };
    let min_len = cfg.min_length.max(1);
    let max_len = cfg.max_length.max(min_len);

    let chunks = parallel_map_chunks(total_frags, 1024, |fs, fe| {
        let reads_est = (fe - fs) * if paired { 2 } else { 1 };
        let bp_est = reads_est.saturating_mul((len_mean as usize).clamp(32, 4096));
        let mut ch = SimChunkOut {
            ids: Vec::with_capacity(reads_est.saturating_mul(out_id_stride)),
            seqs: Vec::with_capacity(bp_est),
            quals: Vec::with_capacity(bp_est),
            lengths: Vec::with_capacity(reads_est),
            infos: Vec::with_capacity(reads_est),
        };
        let (mut frag_buf, mut rc_buf, mut hp_buf) = (Vec::new(), Vec::new(), Vec::new());
        let mut ti = frag_offsets
            .partition_point(|&off| (off as usize) <= fs)
            .saturating_sub(1);

        for f in fs..fe {
            while ti + 1 < n_tpls && (frag_offsets[ti + 1] as usize) <= f {
                ti += 1;
            }
            let tpl_seq = unsafe { templates.seq_slice_checked(ti) }.unwrap_or(&[]);
            let t_len = tpl_seq.len();
            let is_circ = circular.get(ti).copied().unwrap_or(0) != 0;
            if t_len == 0 || (!is_circ && t_len < min_len) {
                continue;
            }
            let tpl_id: &[u8] = if !tpl_ids.is_empty() {
                trim_nul(&tpl_ids[ti * tpl_id_stride..(ti + 1) * tpl_id_stride])
            } else {
                b"seq"
            };
            let mut rng = Prng::new(splitmix64(cfg.seed ^ (f as u64).wrapping_mul(GOLDEN_GAMMA)));
            let mut emit = |raw: &[u8], info_word: u32, rng: &mut Prng| {
                let ln = mutate_read(
                    raw,
                    symbols,
                    kmer_lut,
                    &sub_cdf,
                    &model,
                    mean_q_err,
                    rng,
                    &mut hp_buf,
                    &mut ch.seqs,
                    &mut ch.quals,
                );
                format_read_id(tpl_id, f as u64, out_id_stride, &mut ch.ids);
                ch.lengths.push(ln as i32);
                ch.infos.push(info_word);
            };

            if !paired {
                let sampled = if len_std <= 0.0 {
                    len_mean.round() as usize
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
                let start =
                    prng_next_int(&mut rng.0, if is_circ { t_len } else { t_len - rlen + 1 });
                extract_slice(tpl_seq, start, rlen, is_circ, &mut frag_buf);
                let rev = comp_lut.is_some() && rng.next_f64() < 0.5;
                let raw = orient_slice(&frag_buf, rev, comp_lut, &mut rc_buf);
                emit(raw, base_info, &mut rng);
            } else {
                let max_ins = if is_circ { max_len } else { t_len.min(max_len) };
                let raw_ins = (cfg.insert_mean
                    + cfg.insert_std
                        * if cfg.insert_std > 0.0 {
                            next_normal(&mut rng)
                        } else {
                            0.0
                        })
                .round() as isize;
                let ins_len = (raw_ins.max(min_len as isize) as usize).clamp(min_len, max_ins);
                let raw_rlen = (len_mean
                    + len_std
                        * if len_std > 0.0 {
                            next_normal(&mut rng)
                        } else {
                            0.0
                        })
                .round()
                .max(1.0) as usize;
                let rlen = raw_rlen.clamp(min_len.min(ins_len), ins_len);
                let start = prng_next_int(
                    &mut rng.0,
                    if is_circ { t_len } else { t_len - ins_len + 1 },
                );
                extract_slice(tpl_seq, start, ins_len, is_circ, &mut frag_buf);
                let rev_frag = comp_lut.is_some() && rng.next_f64() < 0.5;
                let (left, right) = (&frag_buf[..rlen], &frag_buf[ins_len - rlen..]);
                let ((s1, rc1), (s2, rc2)) = match cfg.orientation as u32 {
                    READ_ORIENT_RF => {
                        if !rev_frag {
                            ((left, true), (right, false))
                        } else {
                            ((right, false), (left, true))
                        }
                    }
                    READ_ORIENT_FF => {
                        if !rev_frag {
                            ((left, false), (right, false))
                        } else {
                            ((right, true), (left, true))
                        }
                    }
                    _ => {
                        if !rev_frag {
                            ((left, false), (right, true))
                        } else {
                            ((right, true), (left, false))
                        }
                    }
                };
                let tag_bits = (1u32 + ((f as u64) % 65_535) as u32) << READ_PAIR_TAG_SHIFT;
                emit(
                    orient_slice(s1, rc1, comp_lut, &mut rc_buf),
                    base_info | READ_MATE_R1 | tag_bits,
                    &mut rng,
                );
                emit(
                    orient_slice(s2, rc2, comp_lut, &mut rc_buf),
                    base_info | READ_MATE_R2 | tag_bits,
                    &mut rng,
                );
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
    let mut all_ids = Vec::with_capacity(n_reads.saturating_mul(out_id_stride));
    let mut all_seqs = Vec::with_capacity(total_bp);
    let mut all_quals = Vec::with_capacity(total_bp);
    let mut all_offs = Vec::with_capacity(n_reads);
    let mut all_lens = Vec::with_capacity(n_reads);
    let mut all_infos = Vec::with_capacity(n_reads);
    let mut cur_off = 0i32;

    for ch in chunks {
        all_ids.extend_from_slice(&ch.ids);
        all_seqs.extend_from_slice(&ch.seqs);
        all_quals.extend_from_slice(&ch.quals);
        all_infos.extend_from_slice(&ch.infos);
        for ln in ch.lengths {
            all_offs.push(cur_off);
            all_lens.push(ln);
            cur_off = cur_off.saturating_add(ln);
        }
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
        };
    }
}
