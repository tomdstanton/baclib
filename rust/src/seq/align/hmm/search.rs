//! Cached `HmmerBank` lifecycle and parallel SIMD Plan7 multi-domain alignment (`bl_hmm_align`).

use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendConstPtr, num_threads, parallel_map_init};
use crate::soa::simd::SimdAsciiLut;

use super::*;

static AMINO_DIGITAL_MAPPER: SimdAsciiLut = SimdAsciiLut::new(&AMINO_DIGITAL_LUT);

struct OwnedHmmerWs(*mut HmmerWs);
unsafe impl Send for OwnedHmmerWs {}

impl Drop for OwnedHmmerWs {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { hmmer_ws_destroy(self.0) };
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_hmm_bank_build(
    n_models: usize,
    total_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    match_em_ptr: *const f32,
    ins_em_ptr: *const f32,
    trans_ptr: *const f32,
    entry_ins_ptr: *const f32,
    entry_trans_ptr: *const f32,
    compo_ptr: *const f32,
    stats12_ptr: *const f32,
    seed: u32,
) -> *mut HmmerBank {
    ensure_hmmer_init();
    if n_models == 0 {
        return unsafe {
            hmmer_bank_create(
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            )
        };
    }
    if offsets_ptr.is_null()
        || lengths_ptr.is_null()
        || entry_ins_ptr.is_null()
        || entry_trans_ptr.is_null()
        || compo_ptr.is_null()
        || stats12_ptr.is_null()
        || (total_len > 0
            && (match_em_ptr.is_null() || ins_em_ptr.is_null() || trans_ptr.is_null()))
    {
        return std::ptr::null_mut();
    }

    let offsets = unsafe { slice_or_empty(offsets_ptr, n_models) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_models) };
    let match_em = unsafe { slice_or_empty(match_em_ptr, total_len.saturating_mul(20)) };
    let ins_em = unsafe { slice_or_empty(ins_em_ptr, total_len.saturating_mul(20)) };
    let trans = unsafe { slice_or_empty(trans_ptr, total_len.saturating_mul(7)) };
    let entry_ins = unsafe { slice_or_empty(entry_ins_ptr, n_models.saturating_mul(20)) };
    let entry_trans = unsafe { slice_or_empty(entry_trans_ptr, n_models.saturating_mul(7)) };
    let compo_in = unsafe { slice_or_empty(compo_ptr, n_models.saturating_mul(20)) };
    let stats_in = unsafe { slice_or_empty(stats12_ptr, n_models.saturating_mul(12)) };

    for i in 0..n_models {
        if lengths[i] < 0 || offsets[i] < 0 {
            return std::ptr::null_mut();
        }
        let end = (offsets[i] as usize).saturating_add(lengths[i] as usize);
        if end > total_len {
            return std::ptr::null_mut();
        }
    }

    let any_uncal = (0..n_models).any(|i| {
        lengths[i] > 0
            && model_needs_calibration(
                &compo_in[i * 20..(i + 1) * 20],
                &stats_in[i * 12..(i + 1) * 12],
            )
    });

    if any_uncal {
        let mut local_compo = compo_in.to_vec();
        let mut local_stats = stats_in.to_vec();
        if !calibrate_missing_models(
            offsets,
            lengths,
            match_em,
            ins_em,
            trans,
            entry_ins,
            entry_trans,
            seed,
            &mut local_compo,
            &mut local_stats,
        ) {
            return std::ptr::null_mut();
        }
        unsafe {
            hmmer_bank_create(
                n_models,
                offsets_ptr,
                lengths_ptr,
                match_em_ptr,
                ins_em_ptr,
                trans_ptr,
                entry_ins_ptr,
                entry_trans_ptr,
                local_compo.as_ptr(),
                local_stats.as_ptr(),
            )
        }
    } else {
        unsafe {
            hmmer_bank_create(
                n_models,
                offsets_ptr,
                lengths_ptr,
                match_em_ptr,
                ins_em_ptr,
                trans_ptr,
                entry_ins_ptr,
                entry_trans_ptr,
                compo_ptr,
                stats12_ptr,
            )
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_hmm_bank_free(bank: *mut HmmerBank) {
    if !bank.is_null() {
        unsafe { hmmer_bank_destroy(bank) };
    }
}

#[inline]
fn evalue_to_max_lnp(max_evalue: f64, eff_z: f64) -> f64 {
    if !max_evalue.is_finite() || max_evalue >= eff_z {
        1.0
    } else if max_evalue <= 0.0 {
        f64::NEG_INFINITY
    } else {
        (max_evalue / eff_z).ln()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_hmm_align(
    bank_ptr: *const HmmerBank,
    n_models: usize,
    total_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    match_em_ptr: *const f32,
    ins_em_ptr: *const f32,
    trans_ptr: *const f32,
    entry_ins_ptr: *const f32,
    entry_trans_ptr: *const f32,
    compo_ptr: *const f32,
    stats12_ptr: *const f32,
    targets: BlSeqsView,
    mode: u8,
    n_pairs: usize,
    pair_q_ptr: *const u32,
    pair_t_ptr: *const u32,
    model_min_seq_bits_ptr: *const f32,
    model_min_dom_bits_ptr: *const f32,
    db_num_targets: usize,
    max_seq_evalue: f64,
    max_dom_evalue: f64,
    min_seq_bit_score: f32,
    min_dom_bit_score: f32,
    f1: f64,
    f2: f64,
    f3: f64,
    use_bias_filter: u8,
    use_null2: u8,
    multi_domain: u8,
    emit_cigar: u8,
    seed: u32,
    out: *mut BlHmmHitsResult,
) {
    if out.is_null() {
        return;
    }
    let n_targets = targets.n_seqs;
    if n_models == 0 || n_targets == 0 {
        unsafe { *out = BlHmmHitsResult::empty() };
        return;
    }

    let explicit_pairs: Vec<(u32, u32)> = match mode {
        0 => Vec::new(),
        1 => {
            let np = n_pairs.min(n_models).min(n_targets);
            if np == 0 {
                unsafe { *out = BlHmmHitsResult::empty() };
                return;
            }
            (0..np).map(|k| (k as u32, k as u32)).collect()
        }
        _ => {
            if n_pairs == 0 || pair_q_ptr.is_null() || pair_t_ptr.is_null() {
                unsafe { *out = BlHmmHitsResult::empty() };
                return;
            }
            let qs = unsafe { slice_or_empty(pair_q_ptr, n_pairs) };
            let ts = unsafe { slice_or_empty(pair_t_ptr, n_pairs) };
            let mut packed = Vec::with_capacity(n_pairs);
            for k in 0..n_pairs {
                let qi = qs[k] as usize;
                let ti = ts[k] as usize;
                if qi < n_models && ti < n_targets {
                    packed.push(((qi as u64) << 32) | (ti as u64));
                }
            }
            if packed.is_empty() {
                unsafe { *out = BlHmmHitsResult::empty() };
                return;
            }
            packed.sort_unstable();
            packed.dedup();
            packed
                .into_iter()
                .map(|w| ((w >> 32) as u32, (w & 0xFFFF_FFFF) as u32))
                .collect()
        }
    };

    let total_work = if mode == 0 {
        n_models.saturating_mul(n_targets)
    } else {
        explicit_pairs.len()
    };
    if total_work == 0 {
        unsafe { *out = BlHmmHitsResult::empty() };
        return;
    }

    ensure_hmmer_init();
    let eff_seed = if seed == 0 { 42 } else { seed };

    let mut owned_bank: *mut HmmerBank = std::ptr::null_mut();
    let active_bank: *const HmmerBank = if !bank_ptr.is_null() {
        bank_ptr
    } else {
        owned_bank = unsafe {
            bl_hmm_bank_build(
                n_models,
                total_len,
                offsets_ptr,
                lengths_ptr,
                match_em_ptr,
                ins_em_ptr,
                trans_ptr,
                entry_ins_ptr,
                entry_trans_ptr,
                compo_ptr,
                stats12_ptr,
                eff_seed,
            )
        };
        if owned_bank.is_null() {
            unsafe { *out = BlHmmHitsResult::empty() };
            return;
        }
        owned_bank
    };

    // Pre-digitize referenced target sequences once into a single contiguous `[255, d_1..d_L, 255]` tape via SIMD LUT.
    let mut target_used = vec![mode == 0; n_targets];
    if mode != 0 {
        for &(_, ti) in &explicit_pairs {
            target_used[ti as usize] = true;
        }
    }
    let mut dsq_offs = vec![0usize; n_targets];
    let mut dsq_lens = vec![0i32; n_targets];
    let mut tape_bytes = 0usize;
    for (ti, &used) in target_used.iter().enumerate() {
        if used
            && let Some(raw) = unsafe { targets.seq_slice_checked(ti) }
            && !raw.is_empty()
            && raw.len() <= 100_000
        {
            tape_bytes += raw.len() + 2;
        }
    }
    if tape_bytes == 0 {
        if !owned_bank.is_null() {
            unsafe { hmmer_bank_destroy(owned_bank) };
        }
        unsafe { *out = BlHmmHitsResult::empty() };
        return;
    }
    let mut dsq_tape = vec![255u8; tape_bytes];
    let mut tape_cursor = 0usize;
    for (ti, &used) in target_used.iter().enumerate() {
        if used
            && let Some(raw) = unsafe { targets.seq_slice_checked(ti) }
            && !raw.is_empty()
            && raw.len() <= 100_000
        {
            let sl = raw.len();
            dsq_offs[ti] = tape_cursor;
            dsq_lens[ti] = sl as i32;
            AMINO_DIGITAL_MAPPER
                .map_slice(raw, &mut dsq_tape[tape_cursor + 1..tape_cursor + 1 + sl]);
            tape_cursor += sl + 2;
        }
    }

    let model_seq_floors = if model_min_seq_bits_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(model_min_seq_bits_ptr, n_models) }
    };
    let model_dom_floors = if model_min_dom_bits_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(model_min_dom_bits_ptr, n_models) }
    };

    let eff_z = (db_num_targets.max(1)) as f64;
    let max_seq_lnp = evalue_to_max_lnp(max_seq_evalue, eff_z);
    let max_dom_lnp = evalue_to_max_lnp(max_dom_evalue, eff_z);
    let do_bias = i32::from(use_bias_filter != 0);
    let do_n2 = i32::from(use_null2 != 0);
    let do_multi = i32::from(multi_domain != 0);
    let do_cigar = i32::from(emit_cigar != 0);

    let nt = num_threads().max(1);
    let target_grain = 2048usize;
    let n_tiles = total_work.div_ceil(target_grain).clamp(1, (nt * 64).max(1));
    let tile_size = total_work.div_ceil(n_tiles);

    let send_bank = SendConstPtr(active_bank);
    let send_tape = SendConstPtr(dsq_tape.as_ptr());

    let tile_outs: Vec<(Vec<HmmerHitRec>, Vec<u32>, Vec<u32>)> = parallel_map_init(
        n_tiles,
        || OwnedHmmerWs(unsafe { hmmer_ws_create(eff_seed) }),
        |ws_guard, tile_id| {
            let p_start = tile_id * tile_size;
            let p_end = (p_start + tile_size).min(total_work);
            let ws = ws_guard.0;
            if p_start >= p_end || ws.is_null() {
                return (Vec::new(), Vec::new(), Vec::new());
            }
            unsafe { hmmer_ws_reset_results(ws) };
            let tape_ptr = send_tape.ptr();
            let bank_p = send_bank.ptr();
            let mut local_dom_z = vec![0u32; n_models];

            for pair_idx in p_start..p_end {
                let (qi, ti) = if mode == 0 {
                    ((pair_idx / n_targets) as u32, (pair_idx % n_targets) as u32)
                } else {
                    explicit_pairs[pair_idx]
                };
                let seq_len = dsq_lens[ti as usize];
                if seq_len <= 0 {
                    continue;
                }
                let q_u = qi as usize;
                let mut req_seq_bits = min_seq_bit_score;
                if q_u < model_seq_floors.len() && model_seq_floors[q_u].is_finite() {
                    req_seq_bits = req_seq_bits.max(model_seq_floors[q_u]);
                }
                let mut req_dom_bits = min_dom_bit_score;
                if q_u < model_dom_floors.len() && model_dom_floors[q_u].is_finite() {
                    req_dom_bits = req_dom_bits.max(model_dom_floors[q_u]);
                }

                let rc = unsafe {
                    hmmer_ws_score_pair(
                        ws,
                        bank_p,
                        qi,
                        ti,
                        tape_ptr.add(dsq_offs[ti as usize]),
                        seq_len,
                        f1,
                        f2,
                        f3,
                        do_bias,
                        do_n2,
                        do_multi,
                        do_cigar,
                        max_seq_lnp,
                        req_seq_bits,
                        max_dom_lnp,
                        req_dom_bits,
                    )
                };
                if rc == 1 {
                    local_dom_z[q_u] += 1;
                }
            }

            let nh = unsafe { hmmer_ws_num_hits(ws) };
            let recs = if nh > 0 {
                unsafe { std::slice::from_raw_parts(hmmer_ws_hits_ptr(ws), nh) }.to_vec()
            } else {
                Vec::new()
            };
            let nc = if do_cigar != 0 && nh > 0 {
                unsafe { hmmer_ws_num_cigar_ops(ws) }
            } else {
                0
            };
            let cigs = if nc > 0 {
                unsafe { std::slice::from_raw_parts(hmmer_ws_cigar_ops_ptr(ws), nc) }.to_vec()
            } else {
                Vec::new()
            };
            (recs, cigs, local_dom_z)
        },
    );

    if !owned_bank.is_null() {
        unsafe { hmmer_bank_destroy(owned_bank) };
    }

    let mut total_hits = 0usize;
    let mut total_ops = 0usize;
    let mut global_dom_z = vec![0u32; n_models];
    let mut unwrapped = Vec::with_capacity(n_tiles);
    for (recs, ops, dz) in tile_outs {
        total_hits += recs.len();
        total_ops += ops.len();
        for (q, &c) in dz.iter().enumerate() {
            global_dom_z[q] += c;
        }
        unwrapped.push((recs, ops));
    }

    if total_hits == 0 {
        unsafe { *out = BlHmmHitsResult::empty() };
        return;
    }

    let mut q_idx = Vec::with_capacity(total_hits);
    let mut t_idx = Vec::with_capacity(total_hits);
    let mut bit_scores = Vec::with_capacity(total_hits);
    let mut null2_bits = Vec::with_capacity(total_hits);
    let mut seq_bit_scores = Vec::with_capacity(total_hits);
    let mut pvalues = Vec::with_capacity(total_hits);
    let mut evalues = Vec::with_capacity(total_hits);
    let mut seq_evalues = Vec::with_capacity(total_hits);
    let mut c_evalues = Vec::with_capacity(total_hits);
    let mut mean_post = Vec::with_capacity(total_hits);
    let mut scores = Vec::with_capacity(total_hits);
    let mut matches = Vec::with_capacity(total_hits);
    let mut mismatches = Vec::with_capacity(total_hits);
    let mut gaps = Vec::with_capacity(total_hits);
    let mut qs = Vec::with_capacity(total_hits);
    let mut qe = Vec::with_capacity(total_hits);
    let mut ts = Vec::with_capacity(total_hits);
    let mut te = Vec::with_capacity(total_hits);
    let mut es = Vec::with_capacity(total_hits);
    let mut ee = Vec::with_capacity(total_hits);
    let mut cig_offs = Vec::with_capacity(total_hits);
    let mut cig_lens = Vec::with_capacity(total_hits);
    let mut all_ops = if do_cigar != 0 {
        Vec::with_capacity(total_ops)
    } else {
        Vec::new()
    };

    for (recs, ops) in unwrapped {
        let base_op = all_ops.len();
        if do_cigar != 0 && !ops.is_empty() {
            all_ops.extend_from_slice(&ops);
        }
        for r in recs {
            let pval = r.dom_lnp.exp();
            let eval = pval * eff_z;
            let seq_eval = r.seq_lnp.exp() * eff_z;
            let dom_z = f64::from(global_dom_z[r.q_idx as usize].max(1));
            let c_eval = pval * dom_z;

            q_idx.push(r.q_idx);
            t_idx.push(r.t_idx);
            bit_scores.push(r.bit_score);
            null2_bits.push(r.null2_bits);
            seq_bit_scores.push(r.seq_bit_score);
            pvalues.push(pval);
            evalues.push(eval);
            seq_evalues.push(seq_eval);
            c_evalues.push(c_eval);
            mean_post.push(r.mean_post);
            scores.push((r.bit_score * 2.0).round() as i32);
            matches.push(r.matches);
            mismatches.push(r.mismatches);
            gaps.push(r.gaps);
            qs.push(r.q_start);
            qe.push(r.q_end);
            ts.push(r.t_start);
            te.push(r.t_end);
            es.push(r.env_start);
            ee.push(r.env_end);
            if do_cigar != 0 {
                cig_offs.push((base_op + r.cig_off as usize) as i32);
                cig_lens.push(r.cig_len as i32);
            } else {
                cig_offs.push(0);
                cig_lens.push(0);
            }
        }
    }

    unsafe {
        *out = BlHmmHitsResult {
            n_hits: total_hits,
            query_indices: BlBuf::from_vec(q_idx),
            target_indices: BlBuf::from_vec(t_idx),
            bit_scores: BlBuf::from_vec(bit_scores),
            null2_bits: BlBuf::from_vec(null2_bits),
            seq_bit_scores: BlBuf::from_vec(seq_bit_scores),
            pvalues: BlBuf::from_vec(pvalues),
            evalues: BlBuf::from_vec(evalues),
            seq_evalues: BlBuf::from_vec(seq_evalues),
            c_evalues: BlBuf::from_vec(c_evalues),
            mean_posteriors: BlBuf::from_vec(mean_post),
            scores: BlBuf::from_vec(scores),
            matches: BlBuf::from_vec(matches),
            mismatches: BlBuf::from_vec(mismatches),
            gaps: BlBuf::from_vec(gaps),
            query_intervals: crate::soa::buf::BlIntervalsResult::from_vecs(
                qs,
                qe,
                vec![0i8; total_hits],
            ),
            target_intervals: crate::soa::buf::BlIntervalsResult::from_vecs(
                ts,
                te,
                vec![0i8; total_hits],
            ),
            envelope_intervals: crate::soa::buf::BlIntervalsResult::from_vecs(
                es,
                ee,
                vec![0i8; total_hits],
            ),
            cigars: crate::soa::buf::BlCigarsResult {
                ops: if do_cigar != 0 {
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
