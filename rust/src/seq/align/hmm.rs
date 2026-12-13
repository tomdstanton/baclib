//! Plan7 Profile-HMM `.hmm` I/O, BLOSUM62 single-sequence builder, calibration, and SIMD
//! multi-domain search/alignment backed by vendored Easel-free HMMER 3.4 (`BSD-3-Clause`).

use std::sync::{Once, OnceLock};

use crate::soa::buf::BlBuf;

pub mod codec;
pub mod search;

pub use {codec::*, search::*};

pub enum HmmerBank {}
pub(super) enum HmmerWs {}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HmmerHitRec {
    pub(super) q_idx: u32,
    pub(super) t_idx: u32,
    pub(super) bit_score: f32,
    pub(super) null2_bits: f32,
    pub(super) seq_bit_score: f32,
    pub(super) dom_lnp: f64,
    pub(super) seq_lnp: f64,
    pub(super) mean_post: f32,
    pub(super) matches: i32,
    pub(super) mismatches: i32,
    pub(super) gaps: i32,
    pub(super) q_start: i32,
    pub(super) q_end: i32,
    pub(super) t_start: i32,
    pub(super) t_end: i32,
    pub(super) env_start: i32,
    pub(super) env_end: i32,
    pub(super) cig_off: u32,
    pub(super) cig_len: u32,
}

unsafe extern "C" {
    pub(super) fn hmmer_global_init();

    pub(super) fn hmmer_calibrate_model(
        m: i32,
        match_em: *const f32,
        ins_em: *const f32,
        trans_baclib: *const f32,
        entry_ins: *const f32,
        entry_trans_baclib: *const f32,
        seed: u32,
        inout_compo: *mut f32,
        inout_stats12: *mut f32,
    ) -> i32;

    pub(super) fn hmmer_bank_create(
        n_models: usize,
        offsets: *const i32,
        lengths: *const i32,
        match_em: *const f32,
        ins_em: *const f32,
        trans_baclib: *const f32,
        entry_ins: *const f32,
        entry_trans_baclib: *const f32,
        compo: *const f32,
        stats12: *const f32,
    ) -> *mut HmmerBank;

    pub(super) fn hmmer_bank_destroy(bank: *mut HmmerBank);

    pub(super) fn hmmer_ws_create(seed: u32) -> *mut HmmerWs;
    pub(super) fn hmmer_ws_destroy(ws: *mut HmmerWs);
    pub(super) fn hmmer_ws_reset_results(ws: *mut HmmerWs);

    pub(super) fn hmmer_ws_score_pair(
        ws: *mut HmmerWs,
        bank: *const HmmerBank,
        q_idx: u32,
        t_idx: u32,
        dsq: *const u8,
        len: i32,
        f1: f64,
        f2: f64,
        f3: f64,
        do_bias_filter: i32,
        do_null2: i32,
        multi_domain: i32,
        emit_cigar: i32,
        max_seq_lnp: f64,
        min_seq_bits: f32,
        max_dom_lnp: f64,
        min_dom_bits: f32,
    ) -> i32;

    pub(super) fn hmmer_ws_num_hits(ws: *const HmmerWs) -> usize;
    pub(super) fn hmmer_ws_hits_ptr(ws: *const HmmerWs) -> *const HmmerHitRec;
    pub(super) fn hmmer_ws_num_cigar_ops(ws: *const HmmerWs) -> usize;
    pub(super) fn hmmer_ws_cigar_ops_ptr(ws: *const HmmerWs) -> *const u32;
}

#[inline]
pub(super) fn ensure_hmmer_init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| unsafe {
        hmmer_global_init();
    });
}

pub(super) const AMINO_SYMBOLS: [u8; 20] = *b"ACDEFGHIKLMNPQRSTVWY";

pub(super) const AMINO_BG: [f32; 20] = [
    0.0787945, 0.0151600, 0.0535222, 0.0668298, 0.0397062, 0.0695071, 0.0229198, 0.0590092,
    0.0594422, 0.0963728, 0.0237718, 0.0414386, 0.0482904, 0.0395639, 0.0540978, 0.0683364,
    0.0540687, 0.0673417, 0.0114135, 0.0304133,
];

// `baclib` Plan7 transition order: `[0:MM, 1:IM, 2:MI, 3:DM, 4:II, 5:MD, 6:DD]`.
pub(super) const DEFAULT_ENTRY_TRANS: [f32; 7] = [0.96, 0.60, 0.02, 1.0, 0.40, 0.02, 0.0];
pub(super) const DEFAULT_COL_TRANS: [f32; 7] = [0.96, 0.60, 0.02, 0.60, 0.40, 0.02, 0.40];
pub(super) const DEFAULT_END_TRANS: [f32; 7] = [0.98, 0.60, 0.02, 1.0, 0.40, 0.0, 0.0];

// Standard BLOSUM62 integer matrix in `ACDEFGHIKLMNPQRSTVWY` (alphabetical 0..20) order.
const BLOSUM62_ALPHA: [[i8; 20]; 20] = [
    [
        4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2,
    ], // A
    [
        0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2,
    ], // C
    [
        -2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3,
    ], // D
    [
        -1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2,
    ], // E
    [
        -2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3,
    ], // F
    [
        0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3,
    ], // G
    [
        -2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2,
    ], // H
    [
        -1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1,
    ], // I
    [
        -1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2,
    ], // K
    [
        -1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1,
    ], // L
    [
        -1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1,
    ], // M
    [
        -2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2,
    ], // N
    [
        -1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3,
    ], // P
    [
        -1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1,
    ], // Q
    [
        -1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2,
    ], // R
    [
        1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2,
    ], // S
    [
        0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2,
    ], // T
    [
        0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1,
    ], // V
    [
        -3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2,
    ], // W
    [
        -2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7,
    ], // Y
];

// Easel `eslAMINO` (`K=20, Kp=29`) residue encoding: `"ACDEFGHIKLMNPQRSTVWY-BJZOUX*~"`.
pub(super) const AMINO_DIGITAL_LUT: [u8; 256] = {
    const SYM: &[u8; 28] = b"ACDEFGHIKLMNPQRSTVWY-BJZOUX*";
    let mut table = [26u8; 256]; // unknown / gap residues map to 'X' (26)
    let mut code = 0usize;
    while code < SYM.len() {
        let b = SYM[code];
        if b != b'-' {
            table[b as usize] = code as u8;
            table[b.to_ascii_lowercase() as usize] = code as u8;
        }
        code += 1;
    }
    table
};

pub(super) fn blosum62_conditional() -> &'static [[f32; 20]; 20] {
    static COND: OnceLock<[[f32; 20]; 20]> = OnceLock::new();
    COND.get_or_init(|| {
        // Solve sum_{a,b} f_a f_b exp(lambda * S_{a,b}) = 1 (`esl_scorematrix_ProbifyGivenBG`).
        let mut lo = 0.05f64;
        let mut hi = 1.0f64;
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            let mut sum = 0.0f64;
            for a in 0..20 {
                let fa = f64::from(AMINO_BG[a]);
                for b in 0..20 {
                    let fb = f64::from(AMINO_BG[b]);
                    sum += fa * fb * (mid * f64::from(BLOSUM62_ALPHA[a][b])).exp();
                }
            }
            if sum > 1.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let lambda = 0.5 * (lo + hi);
        let mut out = [[0.0f32; 20]; 20];
        for a in 0..20 {
            let mut row = [0.0f64; 20];
            let mut rsum = 0.0f64;
            for b in 0..20 {
                let p = f64::from(AMINO_BG[b]) * (lambda * f64::from(BLOSUM62_ALPHA[a][b])).exp();
                row[b] = p;
                rsum += p;
            }
            for b in 0..20 {
                out[a][b] = (row[b] / rsum) as f32;
            }
        }
        out
    })
}

#[repr(C)]
pub struct BlHmmProfilesResult {
    pub ok: u8,
    pub n_models: usize,
    pub total_len: usize,
    pub ids_buf: BlBuf,
    pub ids_offs: BlBuf,
    pub ids_lens: BlBuf,
    pub acc_buf: BlBuf,
    pub acc_offs: BlBuf,
    pub acc_lens: BlBuf,
    pub match_emissions: BlBuf,
    pub insert_emissions: BlBuf,
    pub transitions: BlBuf,
    pub entry_insert_emissions: BlBuf,
    pub entry_transitions: BlBuf,
    pub compo: BlBuf,
    pub stats: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlHmmProfilesResult {
    #[inline]
    pub const fn empty(ok: u8) -> Self {
        Self {
            ok,
            n_models: 0,
            total_len: 0,
            ids_buf: BlBuf::empty::<u8>(),
            ids_offs: BlBuf::empty::<i32>(),
            ids_lens: BlBuf::empty::<i32>(),
            acc_buf: BlBuf::empty::<u8>(),
            acc_offs: BlBuf::empty::<i32>(),
            acc_lens: BlBuf::empty::<i32>(),
            match_emissions: BlBuf::empty::<f32>(),
            insert_emissions: BlBuf::empty::<f32>(),
            transitions: BlBuf::empty::<f32>(),
            entry_insert_emissions: BlBuf::empty::<f32>(),
            entry_transitions: BlBuf::empty::<f32>(),
            compo: BlBuf::empty::<f32>(),
            stats: BlBuf::empty::<f32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[repr(C)]
pub struct BlHmmHitsResult {
    pub n_hits: usize,
    pub query_indices: BlBuf,
    pub target_indices: BlBuf,
    pub bit_scores: BlBuf,
    pub null2_bits: BlBuf,
    pub seq_bit_scores: BlBuf,
    pub pvalues: BlBuf,
    pub evalues: BlBuf,
    pub seq_evalues: BlBuf,
    pub c_evalues: BlBuf,
    pub mean_posteriors: BlBuf,
    pub scores: BlBuf,
    pub matches: BlBuf,
    pub mismatches: BlBuf,
    pub gaps: BlBuf,
    pub q_starts: BlBuf,
    pub q_ends: BlBuf,
    pub t_starts: BlBuf,
    pub t_ends: BlBuf,
    pub env_starts: BlBuf,
    pub env_ends: BlBuf,
    pub cigar_ops: BlBuf,
    pub cigar_offsets: BlBuf,
    pub cigar_lengths: BlBuf,
}

impl BlHmmHitsResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            n_hits: 0,
            query_indices: BlBuf::empty::<u32>(),
            target_indices: BlBuf::empty::<u32>(),
            bit_scores: BlBuf::empty::<f32>(),
            null2_bits: BlBuf::empty::<f32>(),
            seq_bit_scores: BlBuf::empty::<f32>(),
            pvalues: BlBuf::empty::<f64>(),
            evalues: BlBuf::empty::<f64>(),
            seq_evalues: BlBuf::empty::<f64>(),
            c_evalues: BlBuf::empty::<f64>(),
            mean_posteriors: BlBuf::empty::<f32>(),
            scores: BlBuf::empty::<i32>(),
            matches: BlBuf::empty::<i32>(),
            mismatches: BlBuf::empty::<i32>(),
            gaps: BlBuf::empty::<i32>(),
            q_starts: BlBuf::empty::<i32>(),
            q_ends: BlBuf::empty::<i32>(),
            t_starts: BlBuf::empty::<i32>(),
            t_ends: BlBuf::empty::<i32>(),
            env_starts: BlBuf::empty::<i32>(),
            env_ends: BlBuf::empty::<i32>(),
            cigar_ops: BlBuf::empty::<u32>(),
            cigar_offsets: BlBuf::empty::<i32>(),
            cigar_lengths: BlBuf::empty::<i32>(),
        }
    }
}
