//! Lossless immutable-keyframe 6-bit codon-delta codec (`encode`, `bl_codon_deltas_decode`)
//! and parallel Nei-Gojobori $d_N / d_S$ divergence (`divergence`).

pub mod divergence;
pub mod encode;
pub use divergence::*;
pub use encode::*;

use std::ptr;

use crate::seq::align::pairwise::{AlignScratch, PairOutcome, block_global_pair, make_gaps};
use crate::seq::models::{
    CODON_INVALID, DNA_CHAR_MAP5, build_codon64, pack_codon6, unpack_dna_codon6,
};
use crate::soa::buf::{BlAllelesResult, BlRaggedView, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_fold_reduce, parallel_for, parallel_map};
use crate::soa::simd::ExactMatchLut;

pub(super) const GAP_OPEN: i32 = 11;
pub(super) const GAP_EXTEND: i32 = 1;
pub(super) const BLOCK_SIZE: i32 = 32;

#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn align_aa_global(
    q: &[u8],
    t: &[u8],
    aa_mat: &block_aligner::scores::AAMatrix,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    emit_cigar: bool,
    cigar_buf: &mut Vec<u32>,
    sc: &mut AlignScratch,
) -> PairOutcome {
    let gaps = make_gaps(GAP_OPEN, GAP_EXTEND);
    block_global_pair(
        q, t, aa_mat, lut, em, gaps, BLOCK_SIZE, emit_cigar, cigar_buf, sc,
    )
}

pub(super) const FLAG_ALL_PRESENT: u8 = 1 << 0;
pub(super) const FLAG_LONG_COLS: u8 = 1 << 1;
pub(super) const FLAG_HAS_ESCAPES: u8 = 1 << 2;

pub(super) const ESC_INSERT_BEFORE: u8 = 0;
pub(super) const ESC_RAW_CODON: u8 = 1;

#[inline(always)]
pub(super) fn strict_base_bits(b: u8) -> u8 {
    match b {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => 4,
    }
}

#[inline(always)]
pub(super) fn encode_strict_codon(trip: &[u8]) -> Option<u8> {
    let b0 = strict_base_bits(trip[0]);
    let b1 = strict_base_bits(trip[1]);
    let b2 = strict_base_bits(trip[2]);
    if (b0 | b1 | b2) < 4 {
        Some((b0 << 4) | (b1 << 2) | b2)
    } else {
        None
    }
}

#[inline(always)]
pub(super) fn read_col_le(buf: &[u8], off: usize, long_cols: bool) -> usize {
    if long_cols {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as usize
    } else {
        u16::from_le_bytes([buf[off], buf[off + 1]]) as usize
    }
}

#[inline(always)]
pub(super) fn push_col_le(out: &mut Vec<u8>, col: usize, long_cols: bool) {
    if long_cols {
        out.extend_from_slice(&(col as u32).to_le_bytes());
    } else {
        out.extend_from_slice(&(col as u16).to_le_bytes());
    }
}

#[inline(always)]
pub(super) fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
pub(super) fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

pub(super) struct ParsedDelta<'a> {
    pub n_codons: usize,
    pub flags: u8,
    pub long_cols: bool,
    pub col_bytes: usize,
    pub mask_bytes: &'a [u8],
    pub n_subs: usize,
    pub sub_cols_bytes: &'a [u8],
    pub sub_codons: &'a [u8],
    pub esc_bytes: &'a [u8],
}

impl<'a> ParsedDelta<'a> {
    #[inline]
    pub fn parse(kf_len: usize, flags: u8, n_subs: usize, payload: &'a [u8]) -> Self {
        let n_codons = kf_len / 3;
        let long_cols = (flags & FLAG_LONG_COLS) != 0;
        let col_bytes = if long_cols { 4 } else { 2 };
        let mask_len = if (flags & FLAG_ALL_PRESENT) != 0 {
            0
        } else {
            n_codons.div_ceil(64) * 8
        };
        let mask_end = mask_len.min(payload.len());
        let mask_bytes = &payload[..mask_end];
        let sub_cols_len = n_subs.saturating_mul(col_bytes);
        let sub_cols_end = mask_end.saturating_add(sub_cols_len).min(payload.len());
        let sub_cols_bytes = &payload[mask_end..sub_cols_end];
        let sub_codons_end = sub_cols_end.saturating_add(n_subs).min(payload.len());
        let sub_codons = &payload[sub_cols_end..sub_codons_end];
        let esc_bytes = if (flags & FLAG_HAS_ESCAPES) != 0 && sub_codons_end < payload.len() {
            &payload[sub_codons_end..]
        } else {
            &[]
        };
        let eff_n_subs = n_subs
            .min(sub_cols_bytes.len() / col_bytes)
            .min(sub_codons.len());
        Self {
            n_codons,
            flags,
            long_cols,
            col_bytes,
            mask_bytes,
            n_subs: eff_n_subs,
            sub_cols_bytes,
            sub_codons,
            esc_bytes,
        }
    }

    #[inline(always)]
    pub fn mask_word(&self, word_idx: usize) -> u64 {
        let valid_bits = valid_word_mask(self.n_codons, word_idx);
        if (self.flags & FLAG_ALL_PRESENT) != 0 {
            valid_bits
        } else {
            let off = word_idx * 8;
            if off + 8 <= self.mask_bytes.len() {
                read_u64_le(self.mask_bytes, off) & valid_bits
            } else {
                0
            }
        }
    }

    #[inline(always)]
    pub fn is_present(&self, col: usize) -> bool {
        if col >= self.n_codons {
            return false;
        }
        if (self.flags & FLAG_ALL_PRESENT) != 0 {
            return true;
        }
        let w = col >> 6;
        let b = col & 63;
        ((self.mask_word(w) >> b) & 1) != 0
    }

    #[inline(always)]
    pub fn sub_col(&self, idx: usize) -> usize {
        read_col_le(self.sub_cols_bytes, idx * self.col_bytes, self.long_cols)
    }

    #[inline(always)]
    pub fn escapes(&self) -> DeltaEscCursor<'a> {
        DeltaEscCursor {
            esc: self.esc_bytes,
            off: 0,
            long_cols: self.long_cols,
            col_bytes: self.col_bytes,
        }
    }
}

#[derive(Copy, Clone)]
pub(super) enum DeltaEsc<'a> {
    InsertBefore { col: usize, bytes: &'a [u8] },
    RawCodon { col: usize, bytes: &'a [u8] },
}

impl<'a> DeltaEsc<'a> {
    #[inline(always)]
    pub fn col(self) -> usize {
        match self {
            Self::InsertBefore { col, .. } | Self::RawCodon { col, .. } => col,
        }
    }
}

pub(super) struct DeltaEscCursor<'a> {
    esc: &'a [u8],
    off: usize,
    long_cols: bool,
    col_bytes: usize,
}

impl<'a> DeltaEscCursor<'a> {
    #[inline(always)]
    pub fn peek(&self) -> Option<(DeltaEsc<'a>, usize)> {
        let hdr_end = self.off + 1 + self.col_bytes;
        if hdr_end > self.esc.len() {
            return None;
        }
        let kind = self.esc[self.off];
        let col = read_col_le(self.esc, self.off + 1, self.long_cols);
        match kind {
            ESC_INSERT_BEFORE if hdr_end + 4 <= self.esc.len() => {
                let blen = read_u32_le(self.esc, hdr_end) as usize;
                let ds = hdr_end + 4;
                let de = (ds + blen).min(self.esc.len());
                Some((
                    DeltaEsc::InsertBefore {
                        col,
                        bytes: &self.esc[ds..de],
                    },
                    de,
                ))
            }
            ESC_RAW_CODON => {
                let de = (hdr_end + 3).min(self.esc.len());
                Some((
                    DeltaEsc::RawCodon {
                        col,
                        bytes: &self.esc[hdr_end..de],
                    },
                    de,
                ))
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub fn advance(&mut self, next_off: usize) {
        self.off = next_off;
    }

    #[inline(always)]
    pub fn next_insert_at(&mut self, target_col: usize) -> Option<&'a [u8]> {
        if let Some((DeltaEsc::InsertBefore { col, bytes }, next)) = self.peek()
            && col == target_col
        {
            self.off = next;
            Some(bytes)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn next_raw_at(&mut self, target_col: usize) -> Option<&'a [u8]> {
        if let Some((DeltaEsc::RawCodon { col, bytes }, next)) = self.peek()
            && col == target_col
        {
            self.off = next;
            Some(bytes)
        } else {
            None
        }
    }
}

#[inline(always)]
pub(super) fn valid_word_mask(n_codons: usize, word_idx: usize) -> u64 {
    let start = word_idx * 64;
    if start >= n_codons {
        0
    } else {
        let rem = n_codons - start;
        if rem >= 64 { !0u64 } else { (1u64 << rem) - 1 }
    }
}

pub(super) fn decode_one_into(
    kf: &[u8],
    flags: u8,
    n_subs: usize,
    payload: &[u8],
    out: &mut Vec<u8>,
) {
    out.clear();
    let pd = ParsedDelta::parse(kf.len(), flags, n_subs, payload);
    let mut sub_i = 0usize;
    let mut next_sub = if pd.n_subs > 0 {
        pd.sub_col(0)
    } else {
        usize::MAX
    };
    let mut esc = pd.escapes();

    for col in 0..pd.n_codons {
        while let Some(ins_bytes) = esc.next_insert_at(col) {
            out.extend_from_slice(ins_bytes);
        }
        let raw = esc.next_raw_at(col);
        if pd.is_present(col) {
            if let Some(raw_bytes) = raw {
                out.extend_from_slice(raw_bytes);
            } else if next_sub == col {
                out.extend_from_slice(&unpack_dna_codon6(pd.sub_codons[sub_i]));
            } else {
                out.extend_from_slice(&kf[col * 3..col * 3 + 3]);
            }
        }
        if next_sub == col {
            sub_i += 1;
            next_sub = if sub_i < pd.n_subs {
                pd.sub_col(sub_i)
            } else {
                usize::MAX
            };
        }
    }

    while let Some(ins_bytes) = esc.next_insert_at(pd.n_codons) {
        out.extend_from_slice(ins_bytes);
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_codon_deltas_decode(
    keyframes: BlSeqsView,
    keyframe_ids_ptr: *const u32,
    seq_lengths_ptr: *const i32,
    n_subs_ptr: *const u32,
    flags_ptr: *const u8,
    payloads: BlRaggedView,
    has_indices: u8,
    indices_ptr: *const u32,
    n_out: usize,
    out: *mut BlAllelesResult,
) {
    if out.is_null() {
        return;
    }
    let n_rec = payloads.n_records;
    let m = if has_indices != 0 { n_out } else { n_rec };
    if m == 0
        || n_rec == 0
        || keyframe_ids_ptr.is_null()
        || seq_lengths_ptr.is_null()
        || n_subs_ptr.is_null()
        || flags_ptr.is_null()
    {
        unsafe { *out = BlAllelesResult::empty() };
        return;
    }

    let kf_ids = unsafe { slice_or_empty(keyframe_ids_ptr, n_rec) };
    let seq_lens = unsafe { slice_or_empty(seq_lengths_ptr, n_rec) };
    let n_subs_arr = unsafe { slice_or_empty(n_subs_ptr, n_rec) };
    let flags_arr = unsafe { slice_or_empty(flags_ptr, n_rec) };
    let req_idx = unsafe { slice_or_empty(indices_ptr, if has_indices != 0 { m } else { 0 }) };

    let mut out_offsets = vec![0i32; m];
    let mut out_lengths = vec![0i32; m];
    let mut total_bytes = 0usize;
    for j in 0..m {
        let a = if has_indices != 0 {
            req_idx[j] as usize
        } else {
            j
        };
        let ln = if a < n_rec {
            seq_lens[a].max(0) as usize
        } else {
            0
        };
        out_offsets[j] = total_bytes as i32;
        out_lengths[j] = ln as i32;
        total_bytes += ln;
    }

    let mut out_seqs = vec![0u8; total_bytes];
    if total_bytes > 0 {
        let dst_mp = SendMutPtr(out_seqs.as_mut_ptr());
        let offs_ref = &out_offsets;
        let use_idx = has_indices != 0;
        parallel_for(m, 128, |s, e| {
            let mut scratch: Vec<u8> = Vec::new();
            for j in s..e {
                let a = if use_idx { req_idx[j] as usize } else { j };
                if a >= n_rec {
                    continue;
                }
                let expected = seq_lens[a].max(0) as usize;
                if expected == 0 {
                    continue;
                }
                let kf = unsafe { keyframes.seq_slice(kf_ids[a] as usize) };
                let pl = unsafe { payloads.record_slice::<u8>(a) };
                decode_one_into(kf, flags_arr[a], n_subs_arr[a] as usize, pl, &mut scratch);
                let cp = scratch.len().min(expected);
                let dst_off = offs_ref[j] as usize;
                unsafe {
                    ptr::copy_nonoverlapping(scratch.as_ptr(), dst_mp.ptr().add(dst_off), cp);
                }
            }
        });
    }

    unsafe {
        *out = BlAllelesResult::from_vecs(out_seqs, out_offsets, out_lengths);
    }
}

#[derive(Copy, Clone, Default)]
pub(super) struct PairDiff {
    pub syn_diff: f32,
    pub nonsyn_diff: f32,
    pub nt_diff: u8,
}

pub(super) struct NeiGojoboriTable {
    pub is_sense: [bool; 64],
    pub syn_sites: [f32; 64],
    pub nonsyn_sites: [f32; 64],
    pair_lut: Vec<PairDiff>,
}

impl NeiGojoboriTable {
    #[inline(always)]
    pub fn pair(&self, c1: usize, c2: usize) -> PairDiff {
        self.pair_lut[(c1 << 6) | c2]
    }

    /// Build Modified Nei-Gojobori (Zhang, Rosenberg, & Nei, 1998) site & pathway tables.
    ///
    /// `kappa` is the Kimura transition/transversion rate ratio ($\kappa = 2R$); `kappa = 1.0`
    /// recovers Classic Nei-Gojobori (1986).
    #[inline(never)]
    pub fn from_codon64(codon64: &[u8; 64], kappa: f64) -> Self {
        let eff_kappa = kappa.max(1e-6);
        let mut is_sense = [false; 64];
        let mut syn_sites = [0.0f32; 64];
        let mut nonsyn_sites = [0.0f32; 64];
        for c in 0..64usize {
            let aa = codon64[c];
            if aa == b'*' || aa == b'X' {
                continue;
            }
            is_sense[c] = true;
            let mut s_tot = 0.0f64;
            for shift in [4usize, 2, 0] {
                let cur_b = (c >> shift) & 3;
                let mut w_valid = 0.0f64;
                let mut w_syn = 0.0f64;
                for alt_b in 0..4usize {
                    if alt_b == cur_b {
                        continue;
                    }
                    let nb = (c & !(3 << shift)) | (alt_b << shift);
                    let nb_aa = codon64[nb];
                    if nb_aa != b'*' && nb_aa != b'X' {
                        let w = if (cur_b ^ alt_b) == 2 { eff_kappa } else { 1.0 };
                        w_valid += w;
                        if nb_aa == aa {
                            w_syn += w;
                        }
                    }
                }
                if w_valid > 0.0 {
                    s_tot += w_syn / w_valid;
                }
            }
            syn_sites[c] = s_tot as f32;
            nonsyn_sites[c] = (3.0 - s_tot) as f32;
        }

        let mut pair_lut = vec![PairDiff::default(); 64 * 64];
        for c1 in 0..64usize {
            for c2 in 0..64usize {
                let idx = (c1 << 6) | c2;
                let b1 = [(c1 >> 4) & 3, (c1 >> 2) & 3, c1 & 3];
                let b2 = [(c2 >> 4) & 3, (c2 >> 2) & 3, c2 & 3];
                let mut diff_pos = [0usize; 3];
                let mut d = 0usize;
                for p in 0..3 {
                    if b1[p] != b2[p] {
                        diff_pos[d] = p;
                        d += 1;
                    }
                }
                let nt_diff = d as u8;
                if !is_sense[c1] || !is_sense[c2] || d == 0 {
                    pair_lut[idx] = PairDiff {
                        syn_diff: 0.0,
                        nonsyn_diff: 0.0,
                        nt_diff,
                    };
                    continue;
                }
                if d == 1 {
                    let is_syn = codon64[c1] == codon64[c2];
                    pair_lut[idx] = PairDiff {
                        syn_diff: if is_syn { 1.0 } else { 0.0 },
                        nonsyn_diff: if is_syn { 0.0 } else { 1.0 },
                        nt_diff: 1,
                    };
                    continue;
                }
                let perms: &[[usize; 3]] = if d == 2 {
                    &[[0, 1, 2], [1, 0, 2]]
                } else {
                    &[
                        [0, 1, 2],
                        [0, 2, 1],
                        [1, 0, 2],
                        [1, 2, 0],
                        [2, 0, 1],
                        [2, 1, 0],
                    ]
                };
                let mut valid_paths = 0u32;
                let mut sum_syn_valid = 0u32;
                let mut sum_non_valid = 0u32;
                let mut sum_syn_all = 0u32;
                let mut sum_non_all = 0u32;
                for perm in perms {
                    let mut cur = c1;
                    let mut syn_steps = 0u32;
                    let mut non_steps = 0u32;
                    let mut hit_stop = false;
                    for &k_step in &perm[..d] {
                        let pos = diff_pos[k_step];
                        let shift = (2 - pos) * 2;
                        let nxt = (cur & !(3 << shift)) | (b2[pos] << shift);
                        if codon64[cur] == codon64[nxt] {
                            syn_steps += 1;
                        } else {
                            non_steps += 1;
                        }
                        if nxt != c2 && !is_sense[nxt] {
                            hit_stop = true;
                        }
                        cur = nxt;
                    }
                    sum_syn_all += syn_steps;
                    sum_non_all += non_steps;
                    if !hit_stop {
                        valid_paths += 1;
                        sum_syn_valid += syn_steps;
                        sum_non_valid += non_steps;
                    }
                }
                let (sd, nd) = if valid_paths > 0 {
                    (
                        (sum_syn_valid as f32) / (valid_paths as f32),
                        (sum_non_valid as f32) / (valid_paths as f32),
                    )
                } else {
                    let denom = perms.len() as f32;
                    ((sum_syn_all as f32) / denom, (sum_non_all as f32) / denom)
                };
                pair_lut[idx] = PairDiff {
                    syn_diff: sd,
                    nonsyn_diff: nd,
                    nt_diff,
                };
            }
        }

        Self {
            is_sense,
            syn_sites,
            nonsyn_sites,
            pair_lut,
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_codon_deltas_estimate_kappa(
    keyframes: BlSeqsView,
    keyframe_ids_ptr: *const u32,
    n_subs_ptr: *const u32,
    flags_ptr: *const u8,
    payloads: BlRaggedView,
    codon_map_ptr: *const u8,
    default_kappa: f64,
) -> f64 {
    let n_rec = payloads.n_records;
    if n_rec == 0
        || keyframes.n_seqs == 0
        || keyframe_ids_ptr.is_null()
        || n_subs_ptr.is_null()
        || flags_ptr.is_null()
        || codon_map_ptr.is_null()
    {
        return default_kappa;
    }

    let kf_ids = unsafe { slice_or_empty(keyframe_ids_ptr, n_rec) };
    let n_subs_arr = unsafe { slice_or_empty(n_subs_ptr, n_rec) };
    let flags_arr = unsafe { slice_or_empty(flags_ptr, n_rec) };
    let codon_map = unsafe { slice_or_empty(codon_map_ptr, 125) };
    let codon64 = build_codon64(codon_map);

    let mut is_4d = [false; 16];
    for pref in 0..16usize {
        let base = pref << 2;
        let aa0 = codon64[base];
        is_4d[pref] = aa0 != b'*'
            && aa0 != b'X'
            && codon64[base + 1] == aa0
            && codon64[base + 2] == aa0
            && codon64[base + 3] == aa0;
    }

    let kf_codons: Vec<Vec<u8>> = parallel_map(keyframes.n_seqs, |k| {
        let raw = unsafe { keyframes.seq_slice(k) };
        let n_cod = raw.len() / 3;
        let mut v = Vec::with_capacity(n_cod);
        for c in 0..n_cod {
            v.push(pack_codon6(&raw[c * 3..c * 3 + 3], &DNA_CHAR_MAP5).unwrap_or(CODON_INVALID));
        }
        v
    });

    let [ti_4d, tv_4d, ti_all, tv_all] = parallel_fold_reduce(
        n_rec,
        256,
        || [0u64; 4],
        |acc, s, e| {
            for a in s..e {
                let ns = n_subs_arr[a] as usize;
                if ns == 0 {
                    continue;
                }
                let kid = kf_ids[a] as usize;
                if kid >= kf_codons.len() {
                    continue;
                }
                let kfc = &kf_codons[kid];
                let pl = unsafe { payloads.record_slice::<u8>(a) };
                let pd = ParsedDelta::parse(kfc.len() * 3, flags_arr[a], ns, pl);
                for j in 0..pd.n_subs {
                    let col = pd.sub_col(j);
                    if col >= kfc.len() || !pd.is_present(col) {
                        continue;
                    }
                    let kc = kfc[col] as usize;
                    let sc = pd.sub_codons[j] as usize;
                    if kc >= 64 || sc >= 64 || kc == sc {
                        continue;
                    }
                    let xor = kc ^ sc;
                    let d0 = (xor >> 4) & 3 != 0;
                    let d1 = (xor >> 2) & 3 != 0;
                    let d2 = (xor & 3) != 0;
                    if (d0 as u8) + (d1 as u8) + (d2 as u8) != 1 {
                        continue;
                    }
                    let bx = if d0 {
                        xor >> 4
                    } else if d1 {
                        (xor >> 2) & 3
                    } else {
                        xor & 3
                    };
                    let is_ti = bx == 2;
                    if is_ti {
                        acc[2] += 1;
                    } else {
                        acc[3] += 1;
                    }
                    if d2 && is_4d[kc >> 2] {
                        if is_ti {
                            acc[0] += 1;
                        } else {
                            acc[1] += 1;
                        }
                    }
                }
            }
        },
        |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
    );

    if ti_4d + tv_4d >= 10 && tv_4d > 0 {
        ((2.0 * (ti_4d as f64)) / (tv_4d as f64)).clamp(0.1, 50.0)
    } else if ti_all + tv_all >= 4 && tv_all > 0 {
        ((2.0 * (ti_all as f64)) / (tv_all as f64)).clamp(0.1, 50.0)
    } else {
        default_kappa
    }
}
