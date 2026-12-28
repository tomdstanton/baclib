//! Single-pair SIMD sequence alignment via `block-aligner` (`Block`, `PaddedBytes`, `AAMatrix`) and `WFA2`.

use block_aligner::cigar::{Cigar as BaCigar, Operation as BaOp};
use block_aligner::scan_block::{Block, PaddedBytes};
use block_aligner::scores::{AAMatrix, Gaps, Matrix};

use crate::seq::align::cigar::{OP_D, OP_EQ, OP_I, left_normalize_cigar_into, push_cigar_usize};
use crate::seq::align::score::split_match_run_eqx;
use crate::seq::align::wfa::{WfaScratch, wfa_align_with_em};
use crate::soa::simd::{ExactMatchLut, SimdAsciiLut};

pub mod batch;
pub mod screen;
pub mod zscores;

pub use batch::*;

pub(crate) const MODE_BANDED: i32 = 0;
const MODE_WFA: i32 = 2;
pub(crate) const MAX_BLOCK_SIZE: usize = 16_384;
pub(crate) const LOCAL_X_DROP: i32 = i32::MAX / 4;

static SANITIZE_ASCII_LUT: SimdAsciiLut = SimdAsciiLut::new(&{
    let mut t = [b'X'; 256];
    let mut c = b'A';
    while c <= b'Z' {
        t[c as usize] = c;
        t[(c | 0x20) as usize] = c;
        c += 1;
    }
    t
});

pub struct AlignScratch {
    pub rc_seq: Vec<u8>,
    pub rc_cigar: Vec<u32>,
    norm_stack: Vec<(u32, u32)>,
    pub(crate) norm_cigar: Vec<u32>,
    clean_q: Vec<u8>,
    clean_r: Vec<u8>,
    rev_q: Vec<u8>,
    rev_r: Vec<u8>,
    pub(crate) wfa: WfaScratch,
    cap_q: usize,
    cap_r: usize,
    cap_max_block: usize,
    block_local: Option<Block<true, true, true, false, false>>,
    block_xdrop: Option<Block<true, true, false, false, false>>,
    block_global: Option<Block<true, false, false, false, false>>,
    ba_cigar: Option<BaCigar>,
    cap_cigar: usize,
}

impl Default for AlignScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl AlignScratch {
    pub fn new() -> Self {
        Self {
            rc_seq: Vec::with_capacity(1024),
            rc_cigar: Vec::with_capacity(256),
            norm_stack: Vec::with_capacity(128),
            norm_cigar: Vec::with_capacity(256),
            clean_q: Vec::with_capacity(1024),
            clean_r: Vec::with_capacity(1024),
            rev_q: Vec::with_capacity(512),
            rev_r: Vec::with_capacity(512),
            wfa: WfaScratch::new(),
            cap_q: 0,
            cap_r: 0,
            cap_max_block: 0,
            block_local: None,
            block_xdrop: None,
            block_global: None,
            ba_cigar: None,
            cap_cigar: 0,
        }
    }

    #[inline]
    fn ensure_cigar(&mut self, q_len: usize, r_len: usize) {
        let need = q_len.saturating_add(r_len).max(64);
        if self.ba_cigar.is_none() || need > self.cap_cigar {
            let new_cap = need.next_power_of_two().max(256);
            self.ba_cigar = Some(BaCigar::new(new_cap, new_cap));
            self.cap_cigar = new_cap;
        }
    }

    #[inline]
    fn ensure_local(&mut self, q_len: usize, r_len: usize, max_size: usize) {
        if self.block_local.is_none()
            || q_len > self.cap_q
            || r_len > self.cap_r
            || max_size > self.cap_max_block
        {
            let cq = q_len.max(self.cap_q).next_power_of_two().max(128);
            let cr = r_len.max(self.cap_r).next_power_of_two().max(128);
            let cb = max_size
                .max(self.cap_max_block)
                .next_power_of_two()
                .clamp(block_aligner::L.max(32), MAX_BLOCK_SIZE);
            self.cap_q = cq;
            self.cap_r = cr;
            self.cap_max_block = cb;
            self.block_local = Some(Block::new(cq, cr, cb));
            self.block_xdrop = None;
            self.block_global = None;
        }
        self.ensure_cigar(q_len, r_len);
    }

    #[inline]
    fn ensure_xdrop(&mut self, q_len: usize, r_len: usize, max_size: usize) {
        self.ensure_local(q_len, r_len, max_size);
        if self.block_xdrop.is_none() {
            self.block_xdrop = Some(Block::new(self.cap_q, self.cap_r, self.cap_max_block));
        }
    }

    #[inline]
    fn ensure_global(&mut self, q_len: usize, r_len: usize, max_size: usize) {
        self.ensure_local(q_len, r_len, max_size);
        if self.block_global.is_none() {
            self.block_global = Some(Block::new(self.cap_q, self.cap_r, self.cap_max_block));
        }
    }

    /// Project `(qs, qe)` onto the forward query frame when `strand < 0` and left-normalize
    /// `raw_cigar` into `self.norm_cigar` when `emit_cigar` is enabled.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn finalize_pair_cigar(
        &mut self,
        q_seq: &[u8],
        t_seq: &[u8],
        qs: i32,
        qe: i32,
        ts: i32,
        te: i32,
        strand: i8,
        comp_lut: &[u8; 256],
        emit_cigar: bool,
        raw_cigar: &[u32],
    ) -> (i32, i32) {
        let len1 = q_seq.len() as i32;
        let (f_qs, f_qe) = if strand < 0 && qe > qs {
            (len1 - qe, len1 - qs)
        } else {
            (qs, qe)
        };
        self.norm_cigar.clear();
        if emit_cigar && !raw_cigar.is_empty() {
            if f_qe > f_qs && te > ts {
                left_normalize_cigar_into(
                    q_seq,
                    f_qs as usize,
                    f_qe as usize,
                    strand,
                    t_seq,
                    ts as usize,
                    te as usize,
                    comp_lut,
                    raw_cigar,
                    &mut self.norm_stack,
                    &mut self.norm_cigar,
                );
            } else {
                self.norm_cigar.extend_from_slice(raw_cigar);
            }
        }
        (f_qs, f_qe)
    }
}

#[derive(Copy, Clone, Default)]
pub struct PairOutcome {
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
pub(crate) fn build_aa_matrix(lut: &[i8; 65536]) -> AAMatrix {
    let mut mat = AAMatrix::new();
    for a in b'A'..=b'Z' {
        let base = (a as usize) << 8;
        for b in b'A'..=b'Z' {
            mat.set(a, b, lut[base | (b as usize)]);
        }
    }
    mat
}

#[inline(always)]
pub(crate) fn make_gaps(gap_open: i32, gap_extend: i32) -> Gaps {
    let ge = gap_extend.clamp(1, 62) as i8;
    let go = gap_open.clamp(1, 126 - i32::from(ge)) as i8;
    Gaps {
        open: -(go + ge),
        extend: -ge,
    }
}

#[inline(always)]
pub(crate) fn sanitize_ascii_into(raw: &[u8], out: &mut Vec<u8>) {
    out.resize(raw.len(), 0);
    SANITIZE_ASCII_LUT.map_slice(raw, out);
}

#[inline(always)]
pub(crate) fn clamp_pow2_block(sz: usize) -> usize {
    let lo = block_aligner::L.max(32);
    sz.max(lo).next_power_of_two().min(MAX_BLOCK_SIZE)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn decode_ba_cigar_forward(
    ba_cig: &BaCigar,
    q_slice: &[u8],
    t_slice: &[u8],
    qe_rel: usize,
    te_rel: usize,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    emit_cigar: bool,
    cigar_out: &mut Vec<u32>,
) -> (usize, usize, i32, i32, i32) {
    let n_ops = ba_cig.len();
    let mut q_span = 0usize;
    let mut t_span = 0usize;
    for idx in 0..n_ops {
        let op_len = ba_cig.get(idx);
        match op_len.op {
            BaOp::M | BaOp::Eq | BaOp::X => {
                q_span += op_len.len;
                t_span += op_len.len;
            }
            BaOp::I => q_span += op_len.len,
            BaOp::D => t_span += op_len.len,
            BaOp::Sentinel => {}
        }
    }
    let qs_rel = qe_rel.saturating_sub(q_span);
    let ts_rel = te_rel.saturating_sub(t_span);
    let mut q_cur = qs_rel;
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
                let run = ln
                    .min(q_slice.len().saturating_sub(q_cur))
                    .min(t_slice.len().saturating_sub(t_cur));
                split_match_run_eqx(
                    &q_slice[q_cur..q_cur + run],
                    &t_slice[t_cur..t_cur + run],
                    em,
                    lut,
                    |rlen, op| {
                        if op == OP_EQ {
                            matches += rlen as i32;
                        } else {
                            mismatches += rlen as i32;
                        }
                        if emit_cigar {
                            push_cigar_usize(cigar_out, rlen, op);
                        }
                    },
                );
                q_cur += ln;
                t_cur += ln;
            }
            BaOp::I => {
                gaps += ln as i32;
                if emit_cigar {
                    push_cigar_usize(cigar_out, ln, OP_I);
                }
                q_cur += ln;
            }
            BaOp::D => {
                gaps += ln as i32;
                if emit_cigar {
                    push_cigar_usize(cigar_out, ln, OP_D);
                }
                t_cur += ln;
            }
            BaOp::Sentinel => {}
        }
    }

    (qs_rel, ts_rel, matches, mismatches, gaps)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn decode_ba_cigar_reversed_ext(
    ba_cig: &BaCigar,
    fwd_q: &[u8],
    fwd_t: &[u8],
    q0: usize,
    t0: usize,
    qe_rev: usize,
    te_rev: usize,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    emit_cigar: bool,
    cigar_out: &mut Vec<u32>,
) -> (usize, usize, i32, i32, i32) {
    let qs = q0.saturating_sub(qe_rev);
    let ts = t0.saturating_sub(te_rev);
    let mut q_cur = qs;
    let mut t_cur = ts;
    let mut matches = 0i32;
    let mut mismatches = 0i32;
    let mut gaps = 0i32;

    for idx in (0..ba_cig.len()).rev() {
        let op_len = ba_cig.get(idx);
        let ln = op_len.len;
        if ln == 0 {
            continue;
        }
        match op_len.op {
            BaOp::M | BaOp::Eq | BaOp::X => {
                let run = ln
                    .min(fwd_q.len().saturating_sub(q_cur))
                    .min(fwd_t.len().saturating_sub(t_cur));
                split_match_run_eqx(
                    &fwd_q[q_cur..q_cur + run],
                    &fwd_t[t_cur..t_cur + run],
                    em,
                    lut,
                    |rlen, op| {
                        if op == OP_EQ {
                            matches += rlen as i32;
                        } else {
                            mismatches += rlen as i32;
                        }
                        if emit_cigar {
                            push_cigar_usize(cigar_out, rlen, op);
                        }
                    },
                );
                q_cur += ln;
                t_cur += ln;
            }
            BaOp::I => {
                gaps += ln as i32;
                if emit_cigar {
                    push_cigar_usize(cigar_out, ln, OP_I);
                }
                q_cur += ln;
            }
            BaOp::D => {
                gaps += ln as i32;
                if emit_cigar {
                    push_cigar_usize(cigar_out, ln, OP_D);
                }
                t_cur += ln;
            }
            BaOp::Sentinel => {}
        }
    }

    (qs, ts, matches, mismatches, gaps)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn block_local_pair(
    seq1: &[u8],
    seq2: &[u8],
    mat: &AAMatrix,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    gaps: Gaps,
    k: i32,
    block_size: i32,
    z_drop: i32,
    is_seeded: bool,
    diag_off: i32,
    fixed_band: bool,
    emit_cigar: bool,
    cigar_out: &mut Vec<u32>,
    sc: &mut AlignScratch,
) -> PairOutcome {
    if seq1.is_empty() || seq2.is_empty() {
        return PairOutcome::default();
    }

    let base_blk = clamp_pow2_block(block_size.max(k).max(32) as usize);
    let (q_shift, t_shift, q_sub, t_sub, min_sz, max_sz, eff_xdrop) = if is_seeded {
        let margin = base_blk;
        let (qs0, ts0) = if diag_off >= 0 {
            (
                (diag_off as usize)
                    .saturating_sub(margin)
                    .min(seq1.len() - 1),
                0usize,
            )
        } else {
            (
                0usize,
                ((-diag_off) as usize)
                    .saturating_sub(margin)
                    .min(seq2.len() - 1),
            )
        };
        let q_rem = seq1.len() - qs0;
        let t_rem = seq2.len() - ts0;
        let span_cap = q_rem
            .min(t_rem)
            .saturating_mul(2)
            .saturating_add(margin * 4);
        let q_lim = (qs0 + span_cap).min(seq1.len());
        let t_lim = (ts0 + span_cap).min(seq2.len());
        let max_b = if fixed_band {
            base_blk
        } else {
            clamp_pow2_block(base_blk * 8)
        };
        let xd = if z_drop > 0 { z_drop * 4 } else { LOCAL_X_DROP };
        (
            qs0,
            ts0,
            &seq1[qs0..q_lim],
            &seq2[ts0..t_lim],
            base_blk,
            max_b,
            xd,
        )
    } else {
        let full_cov = clamp_pow2_block(seq1.len().max(seq2.len()).saturating_add(32));
        let min_b = if fixed_band {
            clamp_pow2_block(base_blk.max(seq1.len().abs_diff(seq2.len()).saturating_add(32)))
        } else {
            base_blk
        };
        let max_b = if fixed_band {
            min_b
        } else {
            full_cov.max(min_b)
        };
        // Full local alignment needs `full_cov` initial block so off-diagonal islands starting anywhere in (0..|q|, 0..|r|) are reached.
        let eff_min = if !fixed_band && seq1.len().max(seq2.len()) <= MAX_BLOCK_SIZE {
            max_b
        } else {
            min_b
        };
        (0usize, 0usize, seq1, seq2, eff_min, max_b, LOCAL_X_DROP)
    };

    if q_sub.is_empty() || t_sub.is_empty() {
        return PairOutcome::default();
    }

    sc.ensure_local(q_sub.len(), t_sub.len(), max_sz);
    sanitize_ascii_into(q_sub, &mut sc.clean_q);
    sanitize_ascii_into(t_sub, &mut sc.clean_r);
    let pad_q = PaddedBytes::from_bytes::<AAMatrix>(&sc.clean_q, max_sz);
    let pad_r = PaddedBytes::from_bytes::<AAMatrix>(&sc.clean_r, max_sz);

    let blk = sc.block_local.as_mut().unwrap();
    blk.align(&pad_q, &pad_r, mat, gaps, min_sz..=max_sz, eff_xdrop);
    let res = blk.res();
    if res.score <= 0 || res.query_idx == 0 || res.reference_idx == 0 {
        return PairOutcome::default();
    }

    let qe_rel = res.query_idx.min(q_sub.len());
    let te_rel = res.reference_idx.min(t_sub.len());
    let ba_cig = sc.ba_cigar.as_mut().unwrap();
    blk.trace().cigar(qe_rel, te_rel, ba_cig);

    let (qs_rel, ts_rel, m, mm, g) = decode_ba_cigar_forward(
        ba_cig, q_sub, t_sub, qe_rel, te_rel, lut, em, emit_cigar, cigar_out,
    );
    if qe_rel <= qs_rel || te_rel <= ts_rel {
        cigar_out.clear();
        return PairOutcome::default();
    }

    PairOutcome {
        score: res.score,
        matches: m,
        mismatches: mm,
        gaps: g,
        qs: (q_shift + qs_rel) as i32,
        qe: (q_shift + qe_rel) as i32,
        ts: (t_shift + ts_rel) as i32,
        te: (t_shift + te_rel) as i32,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn block_global_pair(
    q_sub: &[u8],
    t_sub: &[u8],
    mat: &AAMatrix,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    gaps: Gaps,
    block_size: i32,
    emit_cigar: bool,
    cigar_out: &mut Vec<u32>,
    sc: &mut AlignScratch,
) -> PairOutcome {
    if q_sub.is_empty() || t_sub.is_empty() {
        return PairOutcome::default();
    }
    let min_sz = clamp_pow2_block(block_size.max(32) as usize);
    let max_sz =
        clamp_pow2_block(q_sub.len().abs_diff(t_sub.len()).saturating_add(min_sz * 2)).max(min_sz);

    sc.ensure_global(q_sub.len(), t_sub.len(), max_sz);
    sanitize_ascii_into(q_sub, &mut sc.clean_q);
    sanitize_ascii_into(t_sub, &mut sc.clean_r);
    let pad_q = PaddedBytes::from_bytes::<AAMatrix>(&sc.clean_q, max_sz);
    let pad_r = PaddedBytes::from_bytes::<AAMatrix>(&sc.clean_r, max_sz);

    let blk = sc.block_global.as_mut().unwrap();
    blk.align(&pad_q, &pad_r, mat, gaps, min_sz..=max_sz, 0);
    let res = blk.res();
    let qe_rel = q_sub.len();
    let te_rel = t_sub.len();
    let ba_cig = sc.ba_cigar.as_mut().unwrap();
    blk.trace().cigar(qe_rel, te_rel, ba_cig);

    let (_, _, m, mm, g) = decode_ba_cigar_forward(
        ba_cig, q_sub, t_sub, qe_rel, te_rel, lut, em, emit_cigar, cigar_out,
    );
    PairOutcome {
        score: res.score,
        matches: m,
        mismatches: mm,
        gaps: g,
        qs: 0,
        qe: qe_rel as i32,
        ts: 0,
        te: te_rel as i32,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn block_ext_pair(
    q_sub: &[u8],
    t_sub: &[u8],
    reverse_left: bool,
    q0_for_left: usize,
    t0_for_left: usize,
    mat: &AAMatrix,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    gaps: Gaps,
    block_size: i32,
    z_drop: i32,
    emit_cigar: bool,
    cigar_out: &mut Vec<u32>,
    sc: &mut AlignScratch,
) -> PairOutcome {
    if q_sub.is_empty() || t_sub.is_empty() {
        return PairOutcome::default();
    }
    let max_ext = if z_drop > 0 {
        (z_drop as usize).saturating_mul(4).max(512)
    } else {
        q_sub.len().max(t_sub.len())
    };
    let min_sz = clamp_pow2_block(block_size.max(32) as usize);
    let max_sz = clamp_pow2_block(min_sz * 4);
    let eff_xd = if z_drop > 0 { z_drop } else { LOCAL_X_DROP };

    if reverse_left {
        let ql = q_sub.len().min(max_ext);
        let tl = t_sub.len().min(max_ext);
        sc.rev_q.clear();
        sc.rev_q
            .extend(q_sub[q_sub.len() - ql..].iter().rev().copied());
        sc.rev_r.clear();
        sc.rev_r
            .extend(t_sub[t_sub.len() - tl..].iter().rev().copied());

        sc.ensure_xdrop(ql, tl, max_sz);
        sanitize_ascii_into(&sc.rev_q, &mut sc.clean_q);
        sanitize_ascii_into(&sc.rev_r, &mut sc.clean_r);
        let pad_q = PaddedBytes::from_bytes::<AAMatrix>(&sc.clean_q, max_sz);
        let pad_r = PaddedBytes::from_bytes::<AAMatrix>(&sc.clean_r, max_sz);

        let blk = sc.block_xdrop.as_mut().unwrap();
        blk.align(&pad_q, &pad_r, mat, gaps, min_sz..=max_sz, eff_xd);
        let res = blk.res();
        if res.score <= 0 || (res.query_idx == 0 && res.reference_idx == 0) {
            return PairOutcome::default();
        }
        let qe_rev = res.query_idx.min(ql);
        let te_rev = res.reference_idx.min(tl);
        let ba_cig = sc.ba_cigar.as_mut().unwrap();
        blk.trace().cigar(qe_rev, te_rev, ba_cig);
        let (qs, ts, m, mm, g) = decode_ba_cigar_reversed_ext(
            ba_cig,
            q_sub,
            t_sub,
            q0_for_left,
            t0_for_left,
            qe_rev,
            te_rev,
            lut,
            em,
            emit_cigar,
            cigar_out,
        );
        return PairOutcome {
            score: res.score,
            matches: m,
            mismatches: mm,
            gaps: g,
            qs: qs as i32,
            qe: qe_rev as i32,
            ts: ts as i32,
            te: te_rev as i32,
        };
    }

    let ql = q_sub.len().min(max_ext);
    let tl = t_sub.len().min(max_ext);
    let q_win = &q_sub[..ql];
    let t_win = &t_sub[..tl];

    sc.ensure_xdrop(ql, tl, max_sz);
    sanitize_ascii_into(q_win, &mut sc.clean_q);
    sanitize_ascii_into(t_win, &mut sc.clean_r);
    let pad_q = PaddedBytes::from_bytes::<AAMatrix>(&sc.clean_q, max_sz);
    let pad_r = PaddedBytes::from_bytes::<AAMatrix>(&sc.clean_r, max_sz);

    let blk = sc.block_xdrop.as_mut().unwrap();
    blk.align(&pad_q, &pad_r, mat, gaps, min_sz..=max_sz, eff_xd);
    let res = blk.res();
    if res.score <= 0 || (res.query_idx == 0 && res.reference_idx == 0) {
        return PairOutcome::default();
    }
    let qe_rel = res.query_idx.min(ql);
    let te_rel = res.reference_idx.min(tl);
    let ba_cig = sc.ba_cigar.as_mut().unwrap();
    blk.trace().cigar(qe_rel, te_rel, ba_cig);
    let (_, _, m, mm, g) = decode_ba_cigar_forward(
        ba_cig, q_win, t_win, qe_rel, te_rel, lut, em, emit_cigar, cigar_out,
    );
    PairOutcome {
        score: res.score,
        matches: m,
        mismatches: mm,
        gaps: g,
        qs: 0,
        qe: qe_rel as i32,
        ts: 0,
        te: te_rel as i32,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn align_one_pair_with_ctx(
    seq1: &[u8],
    seq2: &[u8],
    mat: &AAMatrix,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    gaps: Gaps,
    gap_open: i32,
    gap_extend: i32,
    k: i32,
    block_size: i32,
    z_drop: i32,
    is_seeded: bool,
    diag_off: i32,
    mode_id: i32,
    emit_cigar: bool,
    cigar_out: &mut Vec<u32>,
    sc: &mut AlignScratch,
) -> PairOutcome {
    if mode_id == MODE_WFA {
        let wres = wfa_align_with_em(
            seq1,
            seq2,
            lut,
            em,
            gap_open,
            gap_extend,
            block_size,
            false,
            emit_cigar,
            cigar_out,
            &mut sc.wfa,
        );
        if wres.ok {
            return PairOutcome {
                score: wres.score,
                matches: wres.matches,
                mismatches: wres.mismatches,
                gaps: wres.gaps,
                qs: wres.qs,
                qe: wres.qe,
                ts: wres.ts,
                te: wres.te,
            };
        }
        cigar_out.clear();
    }

    block_local_pair(
        seq1,
        seq2,
        mat,
        lut,
        em,
        gaps,
        k,
        block_size,
        z_drop,
        is_seeded,
        diag_off,
        mode_id == MODE_BANDED,
        emit_cigar,
        cigar_out,
        sc,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn align_one_pair(
    seq1: &[u8],
    seq2: &[u8],
    mat: &AAMatrix,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    gap_open: i32,
    gap_extend: i32,
    k: i32,
    block_size: i32,
    z_drop: i32,
    is_seeded: bool,
    diag_off: i32,
    mode_id: i32,
    emit_cigar: bool,
    cigar_out: &mut Vec<u32>,
    sc: &mut AlignScratch,
) -> PairOutcome {
    let gaps = make_gaps(gap_open, gap_extend);
    align_one_pair_with_ctx(
        seq1, seq2, mat, lut, em, gaps, gap_open, gap_extend, k, block_size, z_drop, is_seeded,
        diag_off, mode_id, emit_cigar, cigar_out, sc,
    )
}
