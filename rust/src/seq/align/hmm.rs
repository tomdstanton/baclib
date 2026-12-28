//! Plan7 Profile-HMM `.hmm` I/O, BLOSUM62 single-sequence builder, calibration, and SIMD
//! multi-domain search/alignment backed by vendored Easel-free HMMER 3.4 (`BSD-3-Clause`).

use std::sync::Once;

use crate::soa::buf::{BlBuf, slice_or_empty};

pub mod codec;
pub mod search;

pub use codec::*;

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

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlHmmProfilesView {
    pub n_models: usize,
    pub total_len: usize,
    pub offsets: *const i32,
    pub lengths: *const i32,
    pub match_emissions: *const f32,
    pub insert_emissions: *const f32,
    pub transitions: *const f32,
    pub entry_insert_emissions: *const f32,
    pub entry_transitions: *const f32,
    pub compo: *const f32,
    pub stats: *const f32,
}

unsafe impl Sync for BlHmmProfilesView {}
unsafe impl Send for BlHmmProfilesView {}

pub(super) struct HmmCoreSlices<'a> {
    pub offsets: &'a [i32],
    pub lengths: &'a [i32],
    pub match_em: &'a [f32],
    pub ins_em: &'a [f32],
    pub trans: &'a [f32],
    pub entry_ins: &'a [f32],
    pub entry_trans: &'a [f32],
}

impl BlHmmProfilesView {
    pub(super) unsafe fn core_slices<'a>(&self) -> Option<HmmCoreSlices<'a>> {
        if self.offsets.is_null()
            || self.lengths.is_null()
            || self.entry_insert_emissions.is_null()
            || self.entry_transitions.is_null()
            || (self.total_len > 0
                && (self.match_emissions.is_null()
                    || self.insert_emissions.is_null()
                    || self.transitions.is_null()))
        {
            return None;
        }
        Some(HmmCoreSlices {
            offsets: unsafe { slice_or_empty(self.offsets, self.n_models) },
            lengths: unsafe { slice_or_empty(self.lengths, self.n_models) },
            match_em: unsafe {
                slice_or_empty(self.match_emissions, self.total_len.saturating_mul(20))
            },
            ins_em: unsafe {
                slice_or_empty(self.insert_emissions, self.total_len.saturating_mul(20))
            },
            trans: unsafe { slice_or_empty(self.transitions, self.total_len.saturating_mul(7)) },
            entry_ins: unsafe {
                slice_or_empty(
                    self.entry_insert_emissions,
                    self.n_models.saturating_mul(20),
                )
            },
            entry_trans: unsafe {
                slice_or_empty(self.entry_transitions, self.n_models.saturating_mul(7))
            },
        })
    }

    pub(super) unsafe fn validated_slices<'a>(
        &self,
    ) -> Option<(HmmCoreSlices<'a>, &'a [f32], &'a [f32])> {
        if self.compo.is_null() || self.stats.is_null() {
            return None;
        }
        let core = unsafe { self.core_slices() }?;
        for (&off, &len) in core.offsets.iter().zip(core.lengths.iter()) {
            if len < 0 || off < 0 {
                return None;
            }
            let end = (off as usize).saturating_add(len as usize);
            if end > self.total_len {
                return None;
            }
        }
        let compo = unsafe { slice_or_empty(self.compo, self.n_models.saturating_mul(20)) };
        let stats = unsafe { slice_or_empty(self.stats, self.n_models.saturating_mul(12)) };
        Some((core, compo, stats))
    }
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
    pub bitscores: BlBuf,
    pub null2_bits: BlBuf,
    pub seq_bitscores: BlBuf,
    pub pvalues: BlBuf,
    pub evalues: BlBuf,
    pub seq_evalues: BlBuf,
    pub c_evalues: BlBuf,
    pub mean_posteriors: BlBuf,
    pub matches: BlBuf,
    pub mismatches: BlBuf,
    pub gaps: BlBuf,
    pub query_intervals: crate::soa::buf::BlIntervalsResult,
    pub target_intervals: crate::soa::buf::BlIntervalsResult,
    pub envelope_intervals: crate::soa::buf::BlIntervalsResult,
    pub cigars: crate::soa::buf::BlCigarsResult,
}

impl BlHmmHitsResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            n_hits: 0,
            query_indices: BlBuf::empty::<u32>(),
            target_indices: BlBuf::empty::<u32>(),
            bitscores: BlBuf::empty::<f32>(),
            null2_bits: BlBuf::empty::<f32>(),
            seq_bitscores: BlBuf::empty::<f32>(),
            pvalues: BlBuf::empty::<f64>(),
            evalues: BlBuf::empty::<f64>(),
            seq_evalues: BlBuf::empty::<f64>(),
            c_evalues: BlBuf::empty::<f64>(),
            mean_posteriors: BlBuf::empty::<f32>(),
            matches: BlBuf::empty::<i32>(),
            mismatches: BlBuf::empty::<i32>(),
            gaps: BlBuf::empty::<i32>(),
            query_intervals: crate::soa::buf::BlIntervalsResult::empty(),
            target_intervals: crate::soa::buf::BlIntervalsResult::empty(),
            envelope_intervals: crate::soa::buf::BlIntervalsResult::empty(),
            cigars: crate::soa::buf::BlCigarsResult::empty(),
        }
    }
}
