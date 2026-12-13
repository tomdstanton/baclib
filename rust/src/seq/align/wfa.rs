//! Sparse-arena Affine Wavefront Alignment (WFA2) with `ExactMatchLut` SIMD greedy match slides and zero per-pair heap allocs.

use crate::seq::align::cigar::{
    OP_D, OP_EQ, OP_I, OP_X, push_cigar_usize, step_len_usize, step_op,
};
use crate::seq::align::score::sum_pair_scores;
use crate::soa::simd::{ExactMatchLut, is_exact_match, lcp_exact_match_fast};

const UNSET: i32 = -2;
const MISMATCH: usize = 2;
const GAP_OPEN: usize = 3;
const GAP_EXTEND: usize = 1;
const GAP_OE: usize = GAP_OPEN + GAP_EXTEND;
const TB_DIAG: u8 = 0;
const TB_DEL: u8 = 1;
const TB_INS: u8 = 2;

pub struct WfaScratch {
    m_arena: Vec<i32>,
    i_arena: Vec<i32>,
    d_arena: Vec<i32>,
    row_off: Vec<usize>,
    row_lo: Vec<i32>,
    row_hi: Vec<i32>,
    min_k_arr: Vec<i32>,
    max_k_arr: Vec<i32>,
    rev_cigar: Vec<u32>,
    op_type: Vec<u8>,
    op_score: Vec<i32>,
}

impl Default for WfaScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl WfaScratch {
    pub fn new() -> Self {
        Self {
            m_arena: Vec::with_capacity(4096),
            i_arena: Vec::with_capacity(4096),
            d_arena: Vec::with_capacity(4096),
            row_off: Vec::with_capacity(800),
            row_lo: Vec::with_capacity(800),
            row_hi: Vec::with_capacity(800),
            min_k_arr: Vec::with_capacity(800),
            max_k_arr: Vec::with_capacity(800),
            rev_cigar: Vec::with_capacity(256),
            op_type: Vec::with_capacity(1024),
            op_score: Vec::with_capacity(1024),
        }
    }

    #[inline(always)]
    fn get_wf(
        arena: &[i32],
        row_off: &[usize],
        row_lo: &[i32],
        row_hi: &[i32],
        s: usize,
        k: i32,
    ) -> i32 {
        let lo = unsafe { *row_lo.get_unchecked(s) };
        let hi = unsafe { *row_hi.get_unchecked(s) };
        if k < lo || k > hi {
            UNSET
        } else {
            let idx = unsafe { *row_off.get_unchecked(s) } + (k - lo) as usize;
            unsafe { *arena.get_unchecked(idx) }
        }
    }
}

#[derive(Copy, Clone, Default)]
pub struct WfaOutcome {
    pub ok: bool,
    pub score: i32,
    pub matches: i32,
    pub mismatches: i32,
    pub gaps: i32,
    pub qs: i32,
    pub qe: i32,
    pub ts: i32,
    pub te: i32,
}

#[inline]
pub fn wfa_align_into(
    seq1: &[u8],
    seq2: &[u8],
    lut: &[i8; 65536],
    gap_open: i32,
    gap_extend: i32,
    block_size: i32,
    pinned: bool,
    emit_cigar: bool,
    cigar_out: &mut Vec<u32>,
    sc: &mut WfaScratch,
) -> WfaOutcome {
    let em = ExactMatchLut::from_lut(lut);
    wfa_align_with_em(
        seq1, seq2, lut, &em, gap_open, gap_extend, block_size, pinned, emit_cigar, cigar_out, sc,
    )
}

pub fn wfa_align_with_em(
    seq1: &[u8],
    seq2: &[u8],
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    gap_open: i32,
    gap_extend: i32,
    block_size: i32,
    pinned: bool,
    emit_cigar: bool,
    cigar_out: &mut Vec<u32>,
    sc: &mut WfaScratch,
) -> WfaOutcome {
    let len1 = seq1.len();
    let len2 = seq2.len();
    let start_cig_len = cigar_out.len();

    if len1 == 0 && len2 == 0 {
        return WfaOutcome {
            ok: true,
            ..Default::default()
        };
    }
    if len1 == 0 {
        if pinned {
            if emit_cigar {
                push_cigar_usize(cigar_out, len2, OP_D);
            }
            return WfaOutcome {
                ok: true,
                score: -(gap_open + (len2 as i32) * gap_extend),
                gaps: len2 as i32,
                te: len2 as i32,
                ..Default::default()
            };
        }
        return WfaOutcome {
            ok: true,
            ..Default::default()
        };
    }
    if len2 == 0 {
        if pinned {
            if emit_cigar {
                push_cigar_usize(cigar_out, len1, OP_I);
            }
            return WfaOutcome {
                ok: true,
                score: -(gap_open + (len1 as i32) * gap_extend),
                gaps: len1 as i32,
                qe: len1 as i32,
                ..Default::default()
            };
        }
        return WfaOutcome {
            ok: true,
            ..Default::default()
        };
    }

    let i0_usize = lcp_exact_match_fast(seq1, seq2, em, lut);
    if len1 == len2 && i0_usize == len1 {
        let sc_eq = sum_pair_scores(seq1, seq2, lut);
        if emit_cigar {
            push_cigar_usize(cigar_out, len1, OP_EQ);
        }
        return WfaOutcome {
            ok: true,
            score: sc_eq,
            matches: len1 as i32,
            qe: len1 as i32,
            te: len2 as i32,
            ..Default::default()
        };
    }

    let max_s = (len1 + len2).clamp(192, 768);
    let len_diff = (len1 as i32 - len2 as i32).abs();
    if !pinned && (len_diff as usize) > max_s / 2 {
        return WfaOutcome {
            ok: false,
            ..Default::default()
        };
    }

    let k_end = len1 as i32 - len2 as i32;
    let prune_lag = (2 * block_size + len_diff).max(64);

    sc.m_arena.clear();
    sc.i_arena.clear();
    sc.d_arena.clear();
    sc.row_off.clear();
    sc.row_lo.clear();
    sc.row_hi.clear();
    sc.min_k_arr.clear();
    sc.max_k_arr.clear();
    sc.row_off.resize(max_s + 1, 0);
    sc.row_lo.resize(max_s + 1, 1);
    sc.row_hi.resize(max_s + 1, 0);
    sc.min_k_arr.resize(max_s + 1, 1);
    sc.max_k_arr.resize(max_s + 1, -1);

    let i0 = i0_usize as i32;
    sc.row_off[0] = 0;
    sc.row_lo[0] = 0;
    sc.row_hi[0] = 0;
    sc.m_arena.push(i0);
    sc.i_arena.push(UNSET);
    sc.d_arena.push(UNSET);
    sc.min_k_arr[0] = 0;
    sc.max_k_arr[0] = 0;

    let mut reached_s: isize = if k_end == 0 && i0_usize == len1 {
        0
    } else {
        -1
    };
    let mut s = 1usize;

    while reached_s < 0 && s <= max_s {
        let mut lo_k = len1 as i32 + 1;
        let mut hi_k = -(len2 as i32) - 1;

        for (step_pen, shift) in [(MISMATCH, 0i32), (GAP_OE, 1i32), (GAP_EXTEND, 1i32)] {
            if s >= step_pen && sc.min_k_arr[s - step_pen] <= sc.max_k_arr[s - step_pen] {
                let cand_lo = sc.min_k_arr[s - step_pen] - shift;
                let cand_hi = sc.max_k_arr[s - step_pen] + shift;
                if cand_lo < lo_k {
                    lo_k = cand_lo;
                }
                if cand_hi > hi_k {
                    hi_k = cand_hi;
                }
            }
        }

        lo_k = lo_k.max(-(len2 as i32));
        hi_k = hi_k.min(len1 as i32);
        if lo_k > hi_k {
            s += 1;
            continue;
        }

        let span = (hi_k - lo_k + 1) as usize;
        let base_off = sc.m_arena.len();
        sc.row_off[s] = base_off;
        sc.row_lo[s] = lo_k;
        sc.row_hi[s] = hi_k;
        sc.m_arena.resize(base_off + span, UNSET);
        sc.i_arena.resize(base_off + span, UNSET);
        sc.d_arena.resize(base_off + span, UNSET);

        let mut best_anti_diag = -1i32;
        let mut eff_lo_k = hi_k + 1;
        let mut eff_hi_k = lo_k - 1;

        for diag_k in lo_k..=hi_k {
            let slot = base_off + (diag_k - lo_k) as usize;

            let ins_open = if s >= GAP_OE {
                WfaScratch::get_wf(
                    &sc.m_arena,
                    &sc.row_off,
                    &sc.row_lo,
                    &sc.row_hi,
                    s - GAP_OE,
                    diag_k + 1,
                )
            } else {
                UNSET
            };
            let ins_ext = if s >= GAP_EXTEND {
                WfaScratch::get_wf(
                    &sc.i_arena,
                    &sc.row_off,
                    &sc.row_lo,
                    &sc.row_hi,
                    s - GAP_EXTEND,
                    diag_k + 1,
                )
            } else {
                UNSET
            };
            let mut ins_val = ins_open.max(ins_ext);
            if ins_val >= 0 && ins_val - diag_k <= len2 as i32 {
                unsafe {
                    *sc.i_arena.get_unchecked_mut(slot) = ins_val;
                }
            } else {
                ins_val = UNSET;
            }

            let del_open = if s >= GAP_OE {
                let v = WfaScratch::get_wf(
                    &sc.m_arena,
                    &sc.row_off,
                    &sc.row_lo,
                    &sc.row_hi,
                    s - GAP_OE,
                    diag_k - 1,
                );
                if v >= 0 { v + 1 } else { UNSET }
            } else {
                UNSET
            };
            let del_ext = if s >= GAP_EXTEND {
                let v = WfaScratch::get_wf(
                    &sc.d_arena,
                    &sc.row_off,
                    &sc.row_lo,
                    &sc.row_hi,
                    s - GAP_EXTEND,
                    diag_k - 1,
                );
                if v >= 0 { v + 1 } else { UNSET }
            } else {
                UNSET
            };
            let mut del_val = del_open.max(del_ext);
            if del_val >= 0 && del_val <= len1 as i32 {
                unsafe {
                    *sc.d_arena.get_unchecked_mut(slot) = del_val;
                }
            } else {
                del_val = UNSET;
            }

            let mut sub_val = if s >= MISMATCH {
                let v = WfaScratch::get_wf(
                    &sc.m_arena,
                    &sc.row_off,
                    &sc.row_lo,
                    &sc.row_hi,
                    s - MISMATCH,
                    diag_k,
                );
                if v >= 0 { v + 1 } else { UNSET }
            } else {
                UNSET
            };
            if sub_val > len1 as i32 || sub_val - diag_k > len2 as i32 {
                sub_val = UNSET;
            }

            let m_val = sub_val.max(ins_val).max(del_val);
            if m_val >= 0 {
                let cur_i = m_val;
                let cur_j = cur_i - diag_k;
                if cur_i <= len1 as i32 && cur_j >= 0 && cur_j <= len2 as i32 {
                    let ui = cur_i as usize;
                    let uj = cur_j as usize;
                    let slide = if ui < len1 && uj < len2 {
                        lcp_exact_match_fast(&seq1[ui..], &seq2[uj..], em, lut) as i32
                    } else {
                        0
                    };
                    let end_i = cur_i + slide;
                    let end_j = cur_j + slide;
                    unsafe {
                        *sc.m_arena.get_unchecked_mut(slot) = end_i;
                    }
                    let anti_d = end_i + end_j;
                    if anti_d > best_anti_diag {
                        best_anti_diag = anti_d;
                    }
                    if diag_k < eff_lo_k {
                        eff_lo_k = diag_k;
                    }
                    if diag_k > eff_hi_k {
                        eff_hi_k = diag_k;
                    }
                }
            }
        }

        if eff_lo_k <= eff_hi_k {
            while eff_lo_k < eff_hi_k {
                let i_lo = unsafe {
                    *sc.m_arena
                        .get_unchecked(base_off + (eff_lo_k - lo_k) as usize)
                };
                if i_lo >= 0 && (2 * i_lo - eff_lo_k) >= best_anti_diag - prune_lag {
                    break;
                }
                eff_lo_k += 1;
            }
            while eff_hi_k > eff_lo_k {
                let i_hi = unsafe {
                    *sc.m_arena
                        .get_unchecked(base_off + (eff_hi_k - lo_k) as usize)
                };
                if i_hi >= 0 && (2 * i_hi - eff_hi_k) >= best_anti_diag - prune_lag {
                    break;
                }
                eff_hi_k -= 1;
            }
            sc.min_k_arr[s] = eff_lo_k;
            sc.max_k_arr[s] = eff_hi_k;
        }

        if k_end >= lo_k
            && k_end <= hi_k
            && unsafe { *sc.m_arena.get_unchecked(base_off + (k_end - lo_k) as usize) }
                == len1 as i32
        {
            reached_s = s as isize;
            break;
        }
        s += 1;
    }

    if reached_s < 0 {
        return WfaOutcome {
            ok: false,
            ..Default::default()
        };
    }

    let mut cur_s = reached_s as usize;
    let mut cur_k = k_end;
    let mut state = TB_DIAG;

    if pinned {
        let mut tot_sc = 0i32;
        let mut matches = 0i32;
        let mut mismatches = 0i32;
        let mut gaps = 0i32;
        sc.rev_cigar.clear();

        loop {
            match step_wfa_traceback(
                sc, len1, len2, gap_open, gap_extend, &mut cur_s, &mut cur_k, &mut state,
            ) {
                WfaTbStep::Diag {
                    ui,
                    uj,
                    run,
                    sub,
                    done,
                } => {
                    if run > 0 {
                        tot_sc += sum_pair_scores(&seq1[ui..ui + run], &seq2[uj..uj + run], lut);
                        matches += run as i32;
                        if emit_cigar {
                            push_cigar_usize(&mut sc.rev_cigar, run, OP_EQ);
                        }
                    }
                    if done {
                        break;
                    }
                    if let Some((si, sj)) = sub {
                        let c1 = unsafe { *seq1.get_unchecked(si) };
                        let c2 = unsafe { *seq2.get_unchecked(sj) };
                        tot_sc += i32::from(unsafe {
                            *lut.get_unchecked(((c1 as usize) << 8) | (c2 as usize))
                        });
                        if is_exact_match(c1, c2, lut) {
                            matches += 1;
                            if emit_cigar {
                                push_cigar_usize(&mut sc.rev_cigar, 1, OP_EQ);
                            }
                        } else {
                            mismatches += 1;
                            if emit_cigar {
                                push_cigar_usize(&mut sc.rev_cigar, 1, OP_X);
                            }
                        }
                    }
                }
                WfaTbStep::Gap { op, penalty } => {
                    gaps += 1;
                    tot_sc -= penalty;
                    if emit_cigar {
                        push_cigar_usize(&mut sc.rev_cigar, 1, op);
                    }
                }
            }
        }

        if emit_cigar {
            cigar_out.truncate(start_cig_len);
            for &w in sc.rev_cigar.iter().rev() {
                push_cigar_usize(cigar_out, step_len_usize(w), step_op(w));
            }
        }
        return WfaOutcome {
            ok: true,
            score: tot_sc,
            matches,
            mismatches,
            gaps,
            qs: 0,
            qe: len1 as i32,
            ts: 0,
            te: len2 as i32,
        };
    }

    // Unpinned local mode: traceback + single-pass Kadane scan
    sc.op_type.clear();
    sc.op_score.clear();

    loop {
        match step_wfa_traceback(
            sc, len1, len2, gap_open, gap_extend, &mut cur_s, &mut cur_k, &mut state,
        ) {
            WfaTbStep::Diag {
                ui,
                uj,
                run,
                sub,
                done,
            } => {
                for r in (0..run).rev() {
                    let c1 = unsafe { *seq1.get_unchecked(ui + r) };
                    let c2 = unsafe { *seq2.get_unchecked(uj + r) };
                    sc.op_type.push(OP_EQ as u8);
                    sc.op_score.push(i32::from(unsafe {
                        *lut.get_unchecked(((c1 as usize) << 8) | (c2 as usize))
                    }));
                }
                if done {
                    break;
                }
                if let Some((si, sj)) = sub {
                    let c1 = unsafe { *seq1.get_unchecked(si) };
                    let c2 = unsafe { *seq2.get_unchecked(sj) };
                    let is_eq = is_exact_match(c1, c2, lut);
                    sc.op_type
                        .push(if is_eq { OP_EQ as u8 } else { OP_X as u8 });
                    sc.op_score.push(i32::from(unsafe {
                        *lut.get_unchecked(((c1 as usize) << 8) | (c2 as usize))
                    }));
                }
            }
            WfaTbStep::Gap { op, penalty } => {
                sc.op_type.push(op as u8);
                sc.op_score.push(-penalty);
            }
        }
    }

    let n_ops = sc.op_type.len();
    let mut best_sc = 0i32;
    let mut matches = 0i32;
    let mut mismatches = 0i32;
    let mut gaps = 0i32;
    let mut q_start = 0i32;
    let mut q_end = 0i32;
    let mut t_start = 0i32;
    let mut t_end = 0i32;

    let mut cur_sc = 0i32;
    let mut cur_m = 0i32;
    let mut cur_mm = 0i32;
    let mut cur_g = 0i32;
    let mut cur_qs = 0i32;
    let mut cur_ts = 0i32;
    let mut q_pos = 0i32;
    let mut t_pos = 0i32;
    let mut cur_rev_hi = n_ops as isize - 1;
    let mut best_rev_hi = -1isize;
    let mut best_rev_lo = 0isize;

    for rev_idx in (0..n_ops).rev() {
        let t_op = u32::from(sc.op_type[rev_idx]);
        let next_q = q_pos + if t_op == OP_D { 0 } else { 1 };
        let next_t = t_pos + if t_op == OP_I { 0 } else { 1 };
        let val = sc.op_score[rev_idx];
        if cur_sc + val <= 0 {
            cur_sc = 0;
            cur_m = 0;
            cur_mm = 0;
            cur_g = 0;
            cur_qs = next_q;
            cur_ts = next_t;
            cur_rev_hi = rev_idx as isize - 1;
        } else {
            cur_sc += val;
            if t_op == OP_EQ {
                cur_m += 1;
            } else if t_op == OP_X {
                cur_mm += 1;
            } else {
                cur_g += 1;
            }
            if cur_sc > best_sc {
                best_sc = cur_sc;
                matches = cur_m;
                mismatches = cur_mm;
                gaps = cur_g;
                q_start = cur_qs;
                q_end = next_q;
                t_start = cur_ts;
                t_end = next_t;
                best_rev_hi = cur_rev_hi;
                best_rev_lo = rev_idx as isize;
            }
        }
        q_pos = next_q;
        t_pos = next_t;
    }

    cigar_out.truncate(start_cig_len);
    if emit_cigar && best_sc > 0 && best_rev_hi >= best_rev_lo && best_rev_lo >= 0 {
        for r_i in (best_rev_lo as usize..=best_rev_hi as usize).rev() {
            push_cigar_usize(cigar_out, 1, u32::from(sc.op_type[r_i]));
        }
    }

    WfaOutcome {
        ok: true,
        score: best_sc,
        matches,
        mismatches,
        gaps,
        qs: q_start,
        qe: q_end,
        ts: t_start,
        te: t_end,
    }
}

enum WfaTbStep {
    Diag {
        ui: usize,
        uj: usize,
        run: usize,
        sub: Option<(usize, usize)>,
        done: bool,
    },
    Gap {
        op: u32,
        penalty: i32,
    },
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_wfa_traceback(
    sc: &WfaScratch,
    len1: usize,
    len2: usize,
    gap_open: i32,
    gap_extend: i32,
    cur_s: &mut usize,
    cur_k: &mut i32,
    state: &mut u8,
) -> WfaTbStep {
    let s = *cur_s;
    let k = *cur_k;
    if *state == TB_DIAG {
        let cur_i = WfaScratch::get_wf(&sc.m_arena, &sc.row_off, &sc.row_lo, &sc.row_hi, s, k);
        let ins_i = WfaScratch::get_wf(&sc.i_arena, &sc.row_off, &sc.row_lo, &sc.row_hi, s, k);
        let del_i = WfaScratch::get_wf(&sc.d_arena, &sc.row_off, &sc.row_lo, &sc.row_hi, s, k);
        let mut sub_i = if s >= MISMATCH {
            let v = WfaScratch::get_wf(
                &sc.m_arena,
                &sc.row_off,
                &sc.row_lo,
                &sc.row_hi,
                s - MISMATCH,
                k,
            );
            if v >= 0 { v + 1 } else { UNSET }
        } else {
            UNSET
        };
        if sub_i > len1 as i32 || sub_i - k > len2 as i32 {
            sub_i = UNSET;
        }

        let mut i_pre = if s == 0 && k == 0 { 0 } else { sub_i };
        let mut next_state = TB_DIAG;
        if ins_i > i_pre {
            i_pre = ins_i;
            next_state = TB_INS;
        }
        if del_i > i_pre {
            i_pre = del_i;
            next_state = TB_DEL;
        }

        let run = (cur_i - i_pre).max(0) as usize;
        let ui = i_pre as usize;
        let uj = (i_pre - k) as usize;
        if s == 0 && k == 0 {
            return WfaTbStep::Diag {
                ui,
                uj,
                run,
                sub: None,
                done: true,
            };
        }
        if next_state != TB_DIAG {
            *state = next_state;
            return WfaTbStep::Diag {
                ui,
                uj,
                run,
                sub: None,
                done: false,
            };
        }
        *cur_s = s - MISMATCH;
        WfaTbStep::Diag {
            ui,
            uj,
            run,
            sub: Some((ui - 1, uj - 1)),
            done: false,
        }
    } else if *state == TB_DEL {
        let del_cur = WfaScratch::get_wf(&sc.d_arena, &sc.row_off, &sc.row_lo, &sc.row_hi, s, k);
        let del_ext_i = if s >= GAP_EXTEND {
            let v = WfaScratch::get_wf(
                &sc.d_arena,
                &sc.row_off,
                &sc.row_lo,
                &sc.row_hi,
                s - GAP_EXTEND,
                k - 1,
            );
            if v >= 0 { v + 1 } else { UNSET }
        } else {
            UNSET
        };
        let penalty = if del_ext_i == del_cur {
            *cur_s = s - GAP_EXTEND;
            gap_extend
        } else {
            *cur_s = s - GAP_OE;
            *state = TB_DIAG;
            gap_open + gap_extend
        };
        *cur_k = k - 1;
        WfaTbStep::Gap { op: OP_I, penalty }
    } else {
        let ins_cur = WfaScratch::get_wf(&sc.i_arena, &sc.row_off, &sc.row_lo, &sc.row_hi, s, k);
        let ins_ext_i = if s >= GAP_EXTEND {
            WfaScratch::get_wf(
                &sc.i_arena,
                &sc.row_off,
                &sc.row_lo,
                &sc.row_hi,
                s - GAP_EXTEND,
                k + 1,
            )
        } else {
            UNSET
        };
        let penalty = if ins_ext_i == ins_cur {
            *cur_s = s - GAP_EXTEND;
            gap_extend
        } else {
            *cur_s = s - GAP_OE;
            *state = TB_DIAG;
            gap_open + gap_extend
        };
        *cur_k = k + 1;
        WfaTbStep::Gap { op: OP_D, penalty }
    }
}
