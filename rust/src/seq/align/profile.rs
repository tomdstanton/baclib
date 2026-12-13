//! SIMD position-specific profile alignment (`Profiles` / `Motifs` x `Seqs`) backed by `block-aligner` `AAProfile`.

use block_aligner::cigar::{Cigar as BaCigar, Operation as BaOp};
use block_aligner::scan_block::{Block, PaddedBytes};
use block_aligner::scores::{AAMatrix, AAProfile, Profile as BaProfile};

use crate::seq::align::cigar::{OP_D, OP_EQ, OP_I, OP_X, push_cigar_usize};
use crate::seq::align::pairwise::{
    BlAlignmentsResult, LOCAL_X_DROP, MAX_BLOCK_SIZE, MODE_BANDED, PairOutcome, clamp_pow2_block,
    pack_alignments_tiled, sanitize_ascii_into,
};
use crate::soa::buf::{BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map;
use crate::soa::simd::reverse_complement_into;

struct BuiltProfile {
    len: usize,
    max_block: usize,
    consensus: Vec<u8>,
    aa_prof: AAProfile,
}

#[allow(clippy::too_many_arguments)]
fn build_single_aa_profile(
    log_odds: &[f32],
    p_off: usize,
    p_len: usize,
    n_syms: usize,
    symbols: &[u8],
    gd_opt: Option<&[i8]>,
    gi_opt: Option<&[i8]>,
    score_scale: f64,
    unknown_score: i8,
    default_gap_open: i32,
    gap_extend: i32,
    max_block: usize,
) -> BuiltProfile {
    let ge = gap_extend.clamp(1, 62) as i8;
    let go_def = default_gap_open.clamp(1, 126) as i8;
    let unk = unknown_score.clamp(-127, 127);

    let mut prof = AAProfile::new(p_len, max_block, -ge);
    prof.set_all_gap_close_C(0);
    prof.set_gap_open_C(0, -go_def);
    prof.set_gap_open_R(0, -go_def);

    let mut consensus = vec![b'X'; p_len];
    for col in 0..p_len {
        for ch in b'A'..=b'Z' {
            prof.set(col + 1, ch, unk);
        }
        let row = &log_odds[(p_off + col) * n_syms..(p_off + col + 1) * n_syms];
        let mut best_sc = f32::NEG_INFINITY;
        let mut best_sym = b'X';
        for (s_i, &lo) in row.iter().enumerate() {
            let sym = symbols[s_i].to_ascii_uppercase();
            if lo > best_sc {
                best_sc = lo;
                best_sym = sym;
            }
            if sym.is_ascii_uppercase() {
                let q_sc = ((f64::from(lo) * score_scale).round() as i32).clamp(-127, 127) as i8;
                prof.set(col + 1, sym, q_sc);
            }
        }
        consensus[col] = best_sym;

        let gd = gd_opt
            .map_or(go_def, |arr| arr[p_off + col].max(1))
            .clamp(1, 126);
        let gi = gi_opt
            .map_or(go_def, |arr| arr[p_off + col].max(1))
            .clamp(1, 126);
        prof.set_gap_open_C(col + 1, -gd);
        prof.set_gap_open_R(col + 1, -gi);
    }

    BuiltProfile {
        len: p_len,
        max_block,
        consensus,
        aa_prof: prof,
    }
}

#[derive(Default)]
struct ProfileWorkerScratch {
    clean_buf: Vec<u8>,
    rc_t_buf: Vec<u8>,
    blk_opt: Option<Block<true, true, true, false, false>>,
    cap_t: usize,
    cap_p: usize,
    cap_b: usize,
    cig_opt: Option<BaCigar>,
    cap_cig: usize,
    pair_cigar: Vec<u32>,
    rc_cigar: Vec<u32>,
}

#[allow(clippy::too_many_arguments)]
fn align_seq_to_built_profile(
    prof: &BuiltProfile,
    target_seq: &[u8],
    k: i32,
    block_size: i32,
    z_drop: i32,
    is_seeded: bool,
    diag_off: i32,
    fixed_band: bool,
    emit_cigar: bool,
    ws: &mut ProfileWorkerScratch,
    use_rc_cigar: bool,
) -> PairOutcome {
    if prof.len == 0 || target_seq.is_empty() {
        return PairOutcome::default();
    }

    let base_blk = clamp_pow2_block(block_size.max(k).max(32) as usize).min(prof.max_block);
    // Note: in `Anchors`, `diag_off = q_pos - t_pos` where `q` is the profile and `t` is `target_seq`.
    let (t_shift, t_sub, min_sz, max_sz, eff_xd) = if is_seeded {
        let margin = base_blk;
        let ts0 = if diag_off < 0 {
            ((-diag_off) as usize)
                .saturating_sub(margin)
                .min(target_seq.len() - 1)
        } else {
            0usize
        };
        let span_cap = prof.len.saturating_mul(2).saturating_add(margin * 4);
        let t_lim = (ts0 + span_cap).min(target_seq.len());
        let max_b = if fixed_band {
            base_blk
        } else {
            clamp_pow2_block(base_blk * 8).min(prof.max_block)
        };
        let xd = if z_drop > 0 { z_drop * 4 } else { LOCAL_X_DROP };
        (ts0, &target_seq[ts0..t_lim], base_blk, max_b, xd)
    } else {
        let full_cov =
            clamp_pow2_block(prof.len.max(target_seq.len()).saturating_add(32)).min(prof.max_block);
        let min_b = if fixed_band {
            base_blk
        } else if prof.len.max(target_seq.len()) <= MAX_BLOCK_SIZE {
            full_cov
        } else {
            base_blk
        };
        let max_b = if fixed_band {
            min_b
        } else {
            full_cov.max(min_b)
        };
        (0usize, target_seq, min_b, max_b, LOCAL_X_DROP)
    };

    if t_sub.is_empty() {
        return PairOutcome::default();
    }

    if ws.blk_opt.is_none() || t_sub.len() > ws.cap_t || prof.len > ws.cap_p || max_sz > ws.cap_b {
        ws.cap_t = t_sub.len().max(ws.cap_t).next_power_of_two().max(128);
        ws.cap_p = prof.len.max(ws.cap_p).next_power_of_two().max(128);
        ws.cap_b = max_sz
            .max(ws.cap_b)
            .next_power_of_two()
            .clamp(block_aligner::L.max(32), MAX_BLOCK_SIZE);
        ws.blk_opt = Some(Block::new(ws.cap_t, ws.cap_p, ws.cap_b));
    }
    let need_cig = t_sub.len().saturating_add(prof.len).max(64);
    if ws.cig_opt.is_none() || need_cig > ws.cap_cig {
        let nc = need_cig.next_power_of_two().max(256);
        ws.cig_opt = Some(BaCigar::new(nc, nc));
        ws.cap_cig = nc;
    }

    sanitize_ascii_into(t_sub, &mut ws.clean_buf);
    let pad_t = PaddedBytes::from_bytes::<AAMatrix>(&ws.clean_buf, max_sz);
    let blk = ws.blk_opt.as_mut().unwrap();
    blk.align_profile(&pad_t, &prof.aa_prof, min_sz..=max_sz, eff_xd);
    let res = blk.res();
    if res.score <= 0 || res.query_idx == 0 || res.reference_idx == 0 {
        return PairOutcome::default();
    }

    let te_rel = res.query_idx.min(t_sub.len());
    let qe = res.reference_idx.min(prof.len);
    let ba_cig = ws.cig_opt.as_mut().unwrap();
    blk.trace().cigar(te_rel, qe, ba_cig);

    let n_ops = ba_cig.len();
    let mut t_span = 0usize;
    let mut q_span = 0usize;
    for idx in 0..n_ops {
        let op_len = ba_cig.get(idx);
        match op_len.op {
            BaOp::M | BaOp::Eq | BaOp::X => {
                t_span += op_len.len;
                q_span += op_len.len;
            }
            BaOp::I => t_span += op_len.len,
            BaOp::D => q_span += op_len.len,
            BaOp::Sentinel => {}
        }
    }
    let ts_rel = te_rel.saturating_sub(t_span);
    let qs = qe.saturating_sub(q_span);
    if qe <= qs || te_rel <= ts_rel {
        return PairOutcome::default();
    }

    let cigar_out = if use_rc_cigar {
        &mut ws.rc_cigar
    } else {
        &mut ws.pair_cigar
    };
    let mut q_cur = qs;
    let mut t_cur = ts_rel;
    let mut matches = 0i32;
    let mut mismatches = 0i32;
    let mut gaps = 0i32;

    for idx in 0..n_ops {
        let op_len = ba_cig.get(idx);
        let ln = op_len.len;
        if ln == 0 {
            continue;
        }
        match op_len.op {
            BaOp::M | BaOp::Eq | BaOp::X => {
                for r in 0..ln {
                    let tb = t_sub[t_cur + r].to_ascii_uppercase();
                    let pb = prof.consensus[q_cur + r];
                    if tb == pb {
                        matches += 1;
                        if emit_cigar {
                            push_cigar_usize(cigar_out, 1, OP_EQ);
                        }
                    } else {
                        mismatches += 1;
                        if emit_cigar {
                            push_cigar_usize(cigar_out, 1, OP_X);
                        }
                    }
                }
                q_cur += ln;
                t_cur += ln;
            }
            BaOp::I => {
                gaps += ln as i32;
                if emit_cigar {
                    push_cigar_usize(cigar_out, ln, OP_D);
                }
                t_cur += ln;
            }
            BaOp::D => {
                gaps += ln as i32;
                if emit_cigar {
                    push_cigar_usize(cigar_out, ln, OP_I);
                }
                q_cur += ln;
            }
            BaOp::Sentinel => {}
        }
    }

    PairOutcome {
        score: res.score,
        matches,
        mismatches,
        gaps,
        qs: qs as i32,
        qe: qe as i32,
        ts: (t_shift + ts_rel) as i32,
        te: (t_shift + te_rel) as i32,
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_profile_align_batched(
    n_queries: usize,
    q_log_odds_ptr: *const f32,
    q_gd_ptr: *const i8,
    q_gd_len: usize,
    q_gi_ptr: *const i8,
    q_gi_len: usize,
    q_total_len: usize,
    q_offsets_ptr: *const i32,
    q_lengths_ptr: *const i32,
    targets: BlSeqsView,
    n_syms: usize,
    symbols_ptr: *const u8,
    comp_lut_ptr: *const u8,
    score_scale: f64,
    unknown_score: i8,
    n_pairs: usize,
    has_indices_flag: u8,
    is_seeded_flag: u8,
    pair_q_ptr: *const u32,
    pair_t_ptr: *const u32,
    diag_offsets_ptr: *const i32,
    anchor_strands_ptr: *const i8,
    gap_open: i32,
    gap_extend: i32,
    k: i32,
    block_size: i32,
    mode_id: i32,
    z_drop: i32,
    emit_cigar_flag: u8,
    both_strands_flag: u8,
    default_strand: i8,
    out: *mut BlAlignmentsResult,
) {
    if out.is_null() {
        return;
    }
    if n_pairs == 0
        || n_queries == 0
        || targets.n_seqs == 0
        || n_syms == 0
        || q_log_odds_ptr.is_null()
        || q_offsets_ptr.is_null()
        || q_lengths_ptr.is_null()
        || symbols_ptr.is_null()
    {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    }

    let is_seeded = is_seeded_flag != 0;
    let has_indices = has_indices_flag != 0 || is_seeded;
    if has_indices && (pair_q_ptr.is_null() || pair_t_ptr.is_null()) {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    }
    if is_seeded && diag_offsets_ptr.is_null() {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    }

    let Some(total_lo_elems) = q_total_len.checked_mul(n_syms) else {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    };
    let q_lo = unsafe { slice_or_empty(q_log_odds_ptr, total_lo_elems) };
    let q_offs = unsafe { slice_or_empty(q_offsets_ptr, n_queries) };
    let q_lens = unsafe { slice_or_empty(q_lengths_ptr, n_queries) };
    let q_gd = if !q_gd_ptr.is_null() && q_gd_len >= q_total_len {
        Some(unsafe { slice_or_empty(q_gd_ptr, q_gd_len) })
    } else {
        None
    };
    let q_gi = if !q_gi_ptr.is_null() && q_gi_len >= q_total_len {
        Some(unsafe { slice_or_empty(q_gi_ptr, q_gi_len) })
    } else {
        None
    };
    let symbols = unsafe { slice_or_empty(symbols_ptr, n_syms) };
    let comp_lut = if !comp_lut_ptr.is_null() {
        Some(unsafe { &*(comp_lut_ptr as *const [u8; 256]) })
    } else {
        None
    };

    let emit_cigar = emit_cigar_flag != 0;
    let both_strands = both_strands_flag != 0 && comp_lut.is_some();
    let fixed_band = mode_id == MODE_BANDED;

    let pair_q = if has_indices {
        unsafe { slice_or_empty(pair_q_ptr, n_pairs) }
    } else {
        &[]
    };
    let pair_t = if has_indices {
        unsafe { slice_or_empty(pair_t_ptr, n_pairs) }
    } else {
        &[]
    };
    let diag_offs = if is_seeded {
        unsafe { slice_or_empty(diag_offsets_ptr, n_pairs) }
    } else {
        &[]
    };
    let a_strands = if is_seeded && !anchor_strands_ptr.is_null() {
        unsafe { slice_or_empty(anchor_strands_ptr, n_pairs) }
    } else {
        &[]
    };

    let mut max_t_len = 0usize;
    for ti in 0..targets.n_seqs {
        max_t_len = max_t_len.max(unsafe { targets.seq_len(ti) });
    }
    let base_blk = clamp_pow2_block(block_size.max(k).max(32) as usize);
    let prof_max_blk = if fixed_band {
        base_blk
    } else if is_seeded {
        clamp_pow2_block(base_blk * 8)
    } else {
        let max_q_len = q_lens.iter().map(|&l| l.max(0) as usize).max().unwrap_or(0);
        clamp_pow2_block(max_q_len.max(max_t_len).saturating_add(32))
    };

    let built_profiles: Vec<BuiltProfile> = parallel_map(n_queries, |qi| {
        let off = q_offs[qi].max(0) as usize;
        let raw_ln = q_lens[qi].max(0) as usize;
        let ln = if off.checked_add(raw_ln).is_some_and(|e| e <= q_total_len) {
            raw_ln
        } else {
            0
        };
        build_single_aa_profile(
            q_lo,
            off,
            ln,
            n_syms,
            symbols,
            q_gd,
            q_gi,
            score_scale,
            unknown_score,
            gap_open,
            gap_extend,
            prof_max_blk,
        )
    });

    let out_q_idx: Vec<u32> = if has_indices {
        pair_q.to_vec()
    } else {
        (0..n_pairs as u32).collect()
    };
    let out_t_idx: Vec<u32> = if has_indices {
        pair_t.to_vec()
    } else {
        (0..n_pairs as u32).collect()
    };

    let res_batch = pack_alignments_tiled(
        n_pairs,
        out_q_idx,
        out_t_idx,
        255,
        default_strand,
        emit_cigar,
        ProfileWorkerScratch::default,
        |ws, lo, hi, ptrs, local_cigar| {
            for idx in lo..hi {
                let qi = if has_indices {
                    pair_q[idx] as usize
                } else {
                    idx
                };
                let ti = if has_indices {
                    pair_t[idx] as usize
                } else {
                    idx
                };
                let mut st = if is_seeded && !a_strands.is_empty() {
                    if default_strand == 0 {
                        0i8
                    } else {
                        a_strands[idx]
                    }
                } else {
                    default_strand
                };
                if qi >= n_queries {
                    unsafe { *ptrs.qst.ptr().add(idx) = st };
                    continue;
                }
                let Some(seq_t) = (unsafe { targets.seq_slice_checked(ti) }) else {
                    unsafe { *ptrs.qst.ptr().add(idx) = st };
                    continue;
                };
                let prof = &built_profiles[qi];
                let diag_off = if is_seeded { diag_offs[idx] } else { 0 };

                ws.pair_cigar.clear();
                let mut res = if is_seeded
                    && st < 0
                    && let Some(cl) = comp_lut
                {
                    let mut rc_t = core::mem::take(&mut ws.rc_t_buf);
                    reverse_complement_into(seq_t, cl, &mut rc_t);
                    let mut r = align_seq_to_built_profile(
                        prof, &rc_t, k, block_size, z_drop, is_seeded, diag_off, fixed_band,
                        emit_cigar, ws, false,
                    );
                    ws.rc_t_buf = rc_t;
                    if r.te > r.ts {
                        let tlen = seq_t.len() as i32;
                        let new_ts = tlen - r.te;
                        let new_te = tlen - r.ts;
                        r.ts = new_ts;
                        r.te = new_te;
                        if emit_cigar {
                            ws.pair_cigar.reverse();
                        }
                    }
                    r
                } else {
                    align_seq_to_built_profile(
                        prof, seq_t, k, block_size, z_drop, is_seeded, diag_off, fixed_band,
                        emit_cigar, ws, false,
                    )
                };

                if !is_seeded
                    && both_strands
                    && let Some(cl) = comp_lut
                    && !seq_t.is_empty()
                {
                    let mut rc_t = core::mem::take(&mut ws.rc_t_buf);
                    reverse_complement_into(seq_t, cl, &mut rc_t);
                    ws.rc_cigar.clear();
                    let mut r_rc = align_seq_to_built_profile(
                        prof, &rc_t, k, block_size, z_drop, false, 0, fixed_band, emit_cigar, ws,
                        true,
                    );
                    ws.rc_t_buf = rc_t;
                    if r_rc.score > res.score {
                        if r_rc.te > r_rc.ts {
                            let tlen = seq_t.len() as i32;
                            let new_ts = tlen - r_rc.te;
                            let new_te = tlen - r_rc.ts;
                            r_rc.ts = new_ts;
                            r_rc.te = new_te;
                        }
                        res = r_rc;
                        st = -1;
                        if emit_cigar {
                            ws.rc_cigar.reverse();
                            ws.pair_cigar.clear();
                            ws.pair_cigar.extend_from_slice(&ws.rc_cigar);
                        }
                    }
                }

                unsafe {
                    ptrs.write_row(idx, res, st, &ws.pair_cigar, emit_cigar, local_cigar);
                }
            }
        },
    );

    unsafe {
        *out = res_batch;
    }
}
