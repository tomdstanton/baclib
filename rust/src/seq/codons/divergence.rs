//! Fast $O(k_{\text{diff}})$ bitwise Nei-Gojobori $d_N / d_S$ pairwise divergence over
//! `CodonDeltas`, with automatic AA-guided SIMD codon-alignment fallback across keyframes.

use std::collections::HashMap;

use super::{
    CODON_INVALID, ESC_INSERT_BEFORE, ESC_RAW_CODON, NeiGojoboriTable, ParsedDelta,
    align_aa_global, decode_one_into, encode_folded_codon, folded_base_bits, read_col_le,
    read_u32_le, valid_word_mask,
};
use crate::seq::align::cigar::{OP_D, OP_EQ, OP_I, OP_M, OP_X};
use crate::seq::align::pairwise::{AlignScratch, build_aa_matrix};
use crate::seq::models::{build_codon64, translate_codons_simd};
use crate::soa::buf::{BlBuf, BlRaggedView, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for_init, parallel_map};
use crate::soa::simd::ExactMatchLut;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlCodonDivergenceResult {
    pub aligned_codons: BlBuf,
    pub nt_diffs: BlBuf,
    pub indel_bp: BlBuf,
    pub syn_diffs: BlBuf,
    pub nonsyn_diffs: BlBuf,
    pub syn_sites: BlBuf,
    pub nonsyn_sites: BlBuf,
    pub dn: BlBuf,
    pub ds: BlBuf,
}

impl BlCodonDivergenceResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            aligned_codons: BlBuf::empty::<u32>(),
            nt_diffs: BlBuf::empty::<u32>(),
            indel_bp: BlBuf::empty::<u32>(),
            syn_diffs: BlBuf::empty::<f32>(),
            nonsyn_diffs: BlBuf::empty::<f32>(),
            syn_sites: BlBuf::empty::<f32>(),
            nonsyn_sites: BlBuf::empty::<f32>(),
            dn: BlBuf::empty::<f32>(),
            ds: BlBuf::empty::<f32>(),
        }
    }
}

struct KeyframeCache {
    codons: Vec<u8>,
    total_sense: u32,
    total_syn: f64,
    total_nonsyn: f64,
}

impl KeyframeCache {
    fn build(kf_bytes: &[u8], ng: &NeiGojoboriTable) -> Self {
        let n_cod = kf_bytes.len() / 3;
        let mut codons = Vec::with_capacity(n_cod);
        let mut total_sense = 0u32;
        let mut total_syn = 0.0f64;
        let mut total_nonsyn = 0.0f64;
        for c in 0..n_cod {
            let code = encode_folded_codon(&kf_bytes[c * 3..c * 3 + 3]);
            codons.push(code);
            if code < 64 && ng.is_sense[code as usize] {
                total_sense += 1;
                total_syn += f64::from(ng.syn_sites[code as usize]);
                total_nonsyn += f64::from(ng.nonsyn_sites[code as usize]);
            }
        }
        Self {
            codons,
            total_sense,
            total_syn,
            total_nonsyn,
        }
    }
}

#[derive(Default)]
struct DivOut {
    aligned_codons: u32,
    nt_diffs: u32,
    indel_bp: u32,
    syn_diffs: f32,
    nonsyn_diffs: f32,
    syn_sites: f32,
    nonsyn_sites: f32,
    dn: f32,
    ds: f32,
}

#[inline(always)]
fn finalize_rate(diffs: f32, sites: f32, aligned_codons: u32, jukes_cantor: bool) -> f32 {
    if aligned_codons == 0 {
        return f32::NAN;
    }
    if diffs == 0.0 {
        return 0.0;
    }
    if sites <= 0.0 {
        return f32::NAN;
    }
    let p = f64::from(diffs) / f64::from(sites);
    if !jukes_cantor {
        return p as f32;
    }
    let arg = 1.0 - (4.0 / 3.0) * p;
    if arg <= 0.0 {
        return f32::NAN;
    }
    let d = -0.75 * arg.ln();
    if d <= 0.0 { 0.0 } else { d as f32 }
}

#[inline(always)]
fn count_unambig_nt_diffs(a: &[u8], b: &[u8]) -> u32 {
    let mut diffs = 0u32;
    for (&ba, &bb) in a.iter().zip(b.iter()) {
        let fa = folded_base_bits(ba);
        let fb = folded_base_bits(bb);
        if fa < 4 && fb < 4 && fa != fb {
            diffs += 1;
        }
    }
    diffs
}

/// Extract sorted `(col, folded_codon_u8, raw_bytes_opt)` overrides and `(col, byte_len)` insertions.
fn extract_overrides_and_ins<'a>(
    pd: &ParsedDelta<'a>,
    mods: &mut Vec<(usize, u8, Option<&'a [u8]>)>,
    ins: &mut Vec<(usize, u32)>,
) {
    mods.clear();
    ins.clear();
    let esc = pd.esc_bytes;
    let mut esc_off = 0usize;
    let mut sub_i = 0usize;

    let peek_esc = |off: usize| -> Option<(u8, usize)> {
        if off + 1 + pd.col_bytes <= esc.len() {
            Some((esc[off], read_col_le(esc, off + 1, pd.long_cols)))
        } else {
            None
        }
    };

    while sub_i < pd.n_subs || esc_off + 1 + pd.col_bytes <= esc.len() {
        let sub_c = if sub_i < pd.n_subs {
            pd.sub_col(sub_i)
        } else {
            usize::MAX
        };
        let esc_peek = peek_esc(esc_off);
        if let Some((kind, ecol)) = esc_peek
            && ecol <= sub_c
        {
            if kind == ESC_INSERT_BEFORE {
                let len_off = esc_off + 1 + pd.col_bytes;
                let blen = read_u32_le(esc, len_off);
                ins.push((ecol, blen));
                esc_off = (len_off + 4 + blen as usize).min(esc.len());
            } else if kind == ESC_RAW_CODON {
                let ds = esc_off + 1 + pd.col_bytes;
                let de = (ds + 3).min(esc.len());
                let raw = &esc[ds..de];
                let code = if raw.len() == 3 {
                    encode_folded_codon(raw)
                } else {
                    CODON_INVALID
                };
                mods.push((ecol, code, Some(raw)));
                esc_off = de;
                if ecol == sub_c {
                    sub_i += 1;
                }
            } else {
                break;
            }
        } else if sub_i < pd.n_subs {
            mods.push((sub_c, pd.sub_codons[sub_i], None));
            sub_i += 1;
        } else {
            break;
        }
    }
}

fn has_colliding_insertion(ins_a: &[(usize, u32)], ins_b: &[(usize, u32)]) -> bool {
    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < ins_a.len() && ib < ins_b.len() {
        let ca = ins_a[ia].0;
        let cb = ins_b[ib].0;
        if ca == cb {
            return true;
        }
        if ca < cb {
            ia += 1;
        } else {
            ib += 1;
        }
    }
    false
}

struct ThreadScratch<'a> {
    align: AlignScratch,
    cigar: Vec<u32>,
    seq_a: Vec<u8>,
    seq_b: Vec<u8>,
    aa_a: Vec<u8>,
    aa_b: Vec<u8>,
    mods_a: Vec<(usize, u8, Option<&'a [u8]>)>,
    mods_b: Vec<(usize, u8, Option<&'a [u8]>)>,
    ins_a: Vec<(usize, u32)>,
    ins_b: Vec<(usize, u32)>,
}

impl ThreadScratch<'_> {
    fn new() -> Self {
        Self {
            align: AlignScratch::new(),
            cigar: Vec::new(),
            seq_a: Vec::new(),
            seq_b: Vec::new(),
            aa_a: Vec::new(),
            aa_b: Vec::new(),
            mods_a: Vec::new(),
            mods_b: Vec::new(),
            ins_a: Vec::new(),
            ins_b: Vec::new(),
        }
    }
}

fn eval_self_pair<'a>(
    kf: &'a [u8],
    kfc: &KeyframeCache,
    flags: u8,
    n_subs: usize,
    payload: &'a [u8],
    ng: &NeiGojoboriTable,
    jc: bool,
    ts: &mut ThreadScratch<'a>,
) -> DivOut {
    let pd = ParsedDelta::parse(kf.len(), flags, n_subs, payload);
    extract_overrides_and_ins(&pd, &mut ts.mods_a, &mut ts.ins_a);
    let (aligned, syn_s, non_s) = if !ts.ins_a.is_empty() {
        decode_one_into(kf, flags, n_subs, payload, &mut ts.seq_a);
        let n_cod = ts.seq_a.len() / 3;
        let mut aln = 0u32;
        let mut ss = 0.0f64;
        let mut ns = 0.0f64;
        for c in 0..n_cod {
            let code = encode_folded_codon(&ts.seq_a[c * 3..c * 3 + 3]);
            if code < 64 && ng.is_sense[code as usize] {
                aln += 1;
                ss += f64::from(ng.syn_sites[code as usize]);
                ns += f64::from(ng.nonsyn_sites[code as usize]);
            }
        }
        (aln, ss as f32, ns as f32)
    } else {
        let mut aln = i64::from(kfc.total_sense);
        let mut ss = kfc.total_syn;
        let mut ns = kfc.total_nonsyn;
        let n_words = pd.n_codons.div_ceil(64);
        for w in 0..n_words {
            let mut del = (!pd.mask_word(w)) & valid_word_mask(pd.n_codons, w);
            while del != 0 {
                let tz = del.trailing_zeros() as usize;
                let col = w * 64 + tz;
                let kc = kfc.codons[col];
                if kc < 64 && ng.is_sense[kc as usize] {
                    aln -= 1;
                    ss -= f64::from(ng.syn_sites[kc as usize]);
                    ns -= f64::from(ng.nonsyn_sites[kc as usize]);
                }
                del &= del - 1;
            }
        }
        for &(col, ca, _) in &ts.mods_a {
            if !pd.is_present(col) {
                continue;
            }
            let kc = kfc.codons[col];
            if kc < 64 && ng.is_sense[kc as usize] {
                aln -= 1;
                ss -= f64::from(ng.syn_sites[kc as usize]);
                ns -= f64::from(ng.nonsyn_sites[kc as usize]);
            }
            if ca < 64 && ng.is_sense[ca as usize] {
                aln += 1;
                ss += f64::from(ng.syn_sites[ca as usize]);
                ns += f64::from(ng.nonsyn_sites[ca as usize]);
            }
        }
        (aln.max(0) as u32, ss.max(0.0) as f32, ns.max(0.0) as f32)
    };
    let dn = finalize_rate(0.0, non_s, aligned, jc);
    let ds = finalize_rate(0.0, syn_s, aligned, jc);
    DivOut {
        aligned_codons: aligned,
        nt_diffs: 0,
        indel_bp: 0,
        syn_diffs: 0.0,
        nonsyn_diffs: 0.0,
        syn_sites: syn_s,
        nonsyn_sites: non_s,
        dn,
        ds,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_same_keyframe_fast<'a>(
    kf: &'a [u8],
    kfc: &KeyframeCache,
    pd_a: &ParsedDelta<'a>,
    pd_b: &ParsedDelta<'a>,
    ng: &NeiGojoboriTable,
    jc: bool,
    ts: &ThreadScratch<'a>,
) -> DivOut {
    let mut indel_bp = 0u32;
    for &(_, blen) in &ts.ins_a {
        indel_bp = indel_bp.saturating_add(blen);
    }
    for &(_, blen) in &ts.ins_b {
        indel_bp = indel_bp.saturating_add(blen);
    }

    let mut aln = i64::from(kfc.total_sense);
    let mut ss = kfc.total_syn;
    let mut ns = kfc.total_nonsyn;
    let n_words = pd_a.n_codons.div_ceil(64);
    for w in 0..n_words {
        let ma = pd_a.mask_word(w);
        let mb = pd_b.mask_word(w);
        indel_bp = indel_bp.saturating_add(3 * (ma ^ mb).count_ones());
        let shared = ma & mb;
        let mut del_either = (!shared) & valid_word_mask(pd_a.n_codons, w);
        while del_either != 0 {
            let tz = del_either.trailing_zeros() as usize;
            let col = w * 64 + tz;
            let kc = kfc.codons[col];
            if kc < 64 && ng.is_sense[kc as usize] {
                aln -= 1;
                ss -= f64::from(ng.syn_sites[kc as usize]);
                ns -= f64::from(ng.nonsyn_sites[kc as usize]);
            }
            del_either &= del_either - 1;
        }
    }

    let mut nt_diffs = 0u32;
    let mut syn_diffs = 0.0f64;
    let mut nonsyn_diffs = 0.0f64;

    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < ts.mods_a.len() || ib < ts.mods_b.len() {
        let ca_col = if ia < ts.mods_a.len() {
            ts.mods_a[ia].0
        } else {
            usize::MAX
        };
        let cb_col = if ib < ts.mods_b.len() {
            ts.mods_b[ib].0
        } else {
            usize::MAX
        };
        let col = ca_col.min(cb_col);
        let has_a = ca_col == col;
        let has_b = cb_col == col;
        let (code_a, raw_a) = if has_a {
            let (_, c, r) = ts.mods_a[ia];
            ia += 1;
            (c, r)
        } else {
            (kfc.codons[col], None)
        };
        let (code_b, raw_b) = if has_b {
            let (_, c, r) = ts.mods_b[ib];
            ib += 1;
            (c, r)
        } else {
            (kfc.codons[col], None)
        };

        if !pd_a.is_present(col) || !pd_b.is_present(col) {
            continue;
        }
        let kc = kfc.codons[col];
        if kc < 64 && ng.is_sense[kc as usize] {
            aln -= 1;
            ss -= f64::from(ng.syn_sites[kc as usize]);
            ns -= f64::from(ng.nonsyn_sites[kc as usize]);
        }
        if code_a < 64
            && code_b < 64
            && ng.is_sense[code_a as usize]
            && ng.is_sense[code_b as usize]
        {
            aln += 1;
            ss += 0.5
                * (f64::from(ng.syn_sites[code_a as usize])
                    + f64::from(ng.syn_sites[code_b as usize]));
            ns += 0.5
                * (f64::from(ng.nonsyn_sites[code_a as usize])
                    + f64::from(ng.nonsyn_sites[code_b as usize]));
            let pdiff = ng.pair(code_a as usize, code_b as usize);
            syn_diffs += f64::from(pdiff.syn_diff);
            nonsyn_diffs += f64::from(pdiff.nonsyn_diff);
            nt_diffs += u32::from(pdiff.nt_diff);
        } else {
            let ba_buf;
            let ba_sl = if let Some(r) = raw_a {
                r
            } else if code_a < 64 {
                ba_buf = super::decode_strict_codon(code_a);
                &ba_buf[..]
            } else {
                &kf[col * 3..col * 3 + 3]
            };
            let bb_buf;
            let bb_sl = if let Some(r) = raw_b {
                r
            } else if code_b < 64 {
                bb_buf = super::decode_strict_codon(code_b);
                &bb_buf[..]
            } else {
                &kf[col * 3..col * 3 + 3]
            };
            nt_diffs += count_unambig_nt_diffs(ba_sl, bb_sl);
        }
    }

    let aligned = aln.max(0) as u32;
    let syn_s = ss.max(0.0) as f32;
    let non_s = ns.max(0.0) as f32;
    let sd = syn_diffs as f32;
    let nd = nonsyn_diffs as f32;
    DivOut {
        aligned_codons: aligned,
        nt_diffs,
        indel_bp,
        syn_diffs: sd,
        nonsyn_diffs: nd,
        syn_sites: syn_s,
        nonsyn_sites: non_s,
        dn: finalize_rate(nd, non_s, aligned, jc),
        ds: finalize_rate(sd, syn_s, aligned, jc),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_fallback_align(
    kf_a: &[u8],
    flags_a: u8,
    n_subs_a: usize,
    pl_a: &[u8],
    kf_b: &[u8],
    flags_b: u8,
    n_subs_b: usize,
    pl_b: &[u8],
    char_map: &[u8; 256],
    codon_map: &[u8],
    codon64: &[u8; 64],
    aa_mat: &block_aligner::scores::AAMatrix,
    blosum_lut: &[i8; 65536],
    em: &ExactMatchLut,
    ng: &NeiGojoboriTable,
    jc: bool,
    ts: &mut ThreadScratch<'_>,
) -> DivOut {
    decode_one_into(kf_a, flags_a, n_subs_a, pl_a, &mut ts.seq_a);
    decode_one_into(kf_b, flags_b, n_subs_b, pl_b, &mut ts.seq_b);
    let ca = ts.seq_a.len() / 3;
    let cb = ts.seq_b.len() / 3;
    let ra = ts.seq_a.len() % 3;
    let rb = ts.seq_b.len() % 3;

    let mut aln = 0u32;
    let mut nt_diffs = 0u32;
    let mut indel_bp = (ra.abs_diff(rb)) as u32;
    if ra > 0 && rb > 0 {
        let ov = ra.min(rb);
        nt_diffs += count_unambig_nt_diffs(
            &ts.seq_a[ca * 3..ca * 3 + ov],
            &ts.seq_b[cb * 3..cb * 3 + ov],
        );
    }

    if ca == 0 || cb == 0 {
        indel_bp = indel_bp.saturating_add(3 * (ca.max(cb) as u32));
        return DivOut {
            aligned_codons: 0,
            nt_diffs,
            indel_bp,
            syn_diffs: 0.0,
            nonsyn_diffs: 0.0,
            syn_sites: 0.0,
            nonsyn_sites: 0.0,
            dn: f32::NAN,
            ds: f32::NAN,
        };
    }

    ts.aa_a.resize(ca, 0);
    ts.aa_b.resize(cb, 0);
    unsafe {
        translate_codons_simd(
            &ts.seq_a,
            ca,
            char_map,
            codon_map,
            codon64,
            b'*',
            false,
            ts.aa_a.as_mut_ptr(),
        );
        translate_codons_simd(
            &ts.seq_b,
            cb,
            char_map,
            codon_map,
            codon64,
            b'*',
            false,
            ts.aa_b.as_mut_ptr(),
        );
    }

    ts.cigar.clear();
    align_aa_global(
        &ts.aa_a,
        &ts.aa_b,
        aa_mat,
        blosum_lut,
        em,
        true,
        &mut ts.cigar,
        &mut ts.align,
    );

    let mut ss = 0.0f64;
    let mut ns = 0.0f64;
    let mut sd = 0.0f64;
    let mut nd = 0.0f64;
    let mut qi = 0usize;
    let mut ti = 0usize;
    for &word in &ts.cigar {
        let op = word & 0xF;
        let run = (word >> 4) as usize;
        match op {
            OP_M | OP_EQ | OP_X => {
                for _ in 0..run {
                    let ta = &ts.seq_a[qi * 3..qi * 3 + 3];
                    let tb = &ts.seq_b[ti * 3..ti * 3 + 3];
                    let code_a = encode_folded_codon(ta);
                    let code_b = encode_folded_codon(tb);
                    if code_a < 64
                        && code_b < 64
                        && ng.is_sense[code_a as usize]
                        && ng.is_sense[code_b as usize]
                    {
                        aln += 1;
                        ss += 0.5
                            * (f64::from(ng.syn_sites[code_a as usize])
                                + f64::from(ng.syn_sites[code_b as usize]));
                        ns += 0.5
                            * (f64::from(ng.nonsyn_sites[code_a as usize])
                                + f64::from(ng.nonsyn_sites[code_b as usize]));
                        let pdiff = ng.pair(code_a as usize, code_b as usize);
                        sd += f64::from(pdiff.syn_diff);
                        nd += f64::from(pdiff.nonsyn_diff);
                        nt_diffs += u32::from(pdiff.nt_diff);
                    } else {
                        nt_diffs += count_unambig_nt_diffs(ta, tb);
                    }
                    qi += 1;
                    ti += 1;
                }
            }
            OP_I => {
                indel_bp = indel_bp.saturating_add(3 * run as u32);
                qi += run;
            }
            OP_D => {
                indel_bp = indel_bp.saturating_add(3 * run as u32);
                ti += run;
            }
            _ => {}
        }
    }

    let syn_s = ss as f32;
    let non_s = ns as f32;
    let syn_d = sd as f32;
    let non_d = nd as f32;
    DivOut {
        aligned_codons: aln,
        nt_diffs,
        indel_bp,
        syn_diffs: syn_d,
        nonsyn_diffs: non_d,
        syn_sites: syn_s,
        nonsyn_sites: non_s,
        dn: finalize_rate(non_d, non_s, aln, jc),
        ds: finalize_rate(syn_d, syn_s, aln, jc),
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_codon_deltas_divergence(
    keyframes: BlSeqsView,
    keyframe_ids_ptr: *const u32,
    n_subs_ptr: *const u32,
    flags_ptr: *const u8,
    payloads: BlRaggedView,
    n_pairs: usize,
    q_indices_ptr: *const u32,
    t_indices_ptr: *const u32,
    kmer_lut_ptr: *const u8,
    codon_map_ptr: *const u8,
    blosum_lut_ptr: *const i8,
    kappa: f64,
    jukes_cantor: u8,
    out: *mut BlCodonDivergenceResult,
) {
    if out.is_null() {
        return;
    }
    let n_rec = payloads.n_records;
    if n_pairs == 0
        || n_rec == 0
        || keyframe_ids_ptr.is_null()
        || n_subs_ptr.is_null()
        || flags_ptr.is_null()
        || q_indices_ptr.is_null()
        || t_indices_ptr.is_null()
        || kmer_lut_ptr.is_null()
        || codon_map_ptr.is_null()
        || blosum_lut_ptr.is_null()
    {
        unsafe { *out = BlCodonDivergenceResult::empty() };
        return;
    }

    let kf_ids = unsafe { slice_or_empty(keyframe_ids_ptr, n_rec) };
    let n_subs_arr = unsafe { slice_or_empty(n_subs_ptr, n_rec) };
    let flags_arr = unsafe { slice_or_empty(flags_ptr, n_rec) };
    let q_idx = unsafe { slice_or_empty(q_indices_ptr, n_pairs) };
    let t_idx = unsafe { slice_or_empty(t_indices_ptr, n_pairs) };
    let char_map: &[u8; 256] = unsafe { &*(kmer_lut_ptr as *const [u8; 256]) };
    let codon_map = unsafe { slice_or_empty(codon_map_ptr, 125) };
    let codon64 = build_codon64(codon_map);
    let blosum_lut: &[i8; 65536] = unsafe { &*(blosum_lut_ptr as *const [i8; 65536]) };
    let aa_mat = build_aa_matrix(blosum_lut);
    let em = ExactMatchLut::from_lut(blosum_lut);
    let ng = NeiGojoboriTable::from_codon64(&codon64, kappa);
    let jc = jukes_cantor != 0;

    // Prepack ONLY keyframes referenced by same-keyframe pairs in this query batch.
    let mut ref_kfs: Vec<u32> = Vec::new();
    let mut kf_slot_map: HashMap<u32, usize> = HashMap::new();
    for i in 0..n_pairs {
        let a = q_idx[i] as usize;
        let b = t_idx[i] as usize;
        if a < n_rec && b < n_rec && kf_ids[a] == kf_ids[b] {
            let kid = kf_ids[a];
            kf_slot_map.entry(kid).or_insert_with(|| {
                let slot = ref_kfs.len();
                ref_kfs.push(kid);
                slot
            });
        }
    }
    let kf_caches: Vec<KeyframeCache> = parallel_map(ref_kfs.len(), |slot| {
        let kid = ref_kfs[slot] as usize;
        KeyframeCache::build(unsafe { keyframes.seq_slice(kid) }, &ng)
    });

    let mut out_aligned = vec![0u32; n_pairs];
    let mut out_nt = vec![0u32; n_pairs];
    let mut out_indel = vec![0u32; n_pairs];
    let mut out_sd = vec![0.0f32; n_pairs];
    let mut out_nd = vec![0.0f32; n_pairs];
    let mut out_ss = vec![0.0f32; n_pairs];
    let mut out_ns = vec![0.0f32; n_pairs];
    let mut out_dn = vec![0.0f32; n_pairs];
    let mut out_ds = vec![0.0f32; n_pairs];

    let mp_aln = SendMutPtr(out_aligned.as_mut_ptr());
    let mp_nt = SendMutPtr(out_nt.as_mut_ptr());
    let mp_ind = SendMutPtr(out_indel.as_mut_ptr());
    let mp_sd = SendMutPtr(out_sd.as_mut_ptr());
    let mp_nd = SendMutPtr(out_nd.as_mut_ptr());
    let mp_ss = SendMutPtr(out_ss.as_mut_ptr());
    let mp_ns = SendMutPtr(out_ns.as_mut_ptr());
    let mp_dn = SendMutPtr(out_dn.as_mut_ptr());
    let mp_ds = SendMutPtr(out_ds.as_mut_ptr());

    parallel_for_init(n_pairs, 128, ThreadScratch::new, |ts, s, e| {
        for i in s..e {
            let a = q_idx[i] as usize;
            let b = t_idx[i] as usize;
            let res = if a >= n_rec || b >= n_rec {
                DivOut {
                    dn: f32::NAN,
                    ds: f32::NAN,
                    ..DivOut::default()
                }
            } else if a == b {
                let kid = kf_ids[a];
                let kf = unsafe { keyframes.seq_slice(kid as usize) };
                let kfc = &kf_caches[kf_slot_map[&kid]];
                let pl = unsafe { payloads.record_slice::<u8>(a) };
                eval_self_pair(
                    kf,
                    kfc,
                    flags_arr[a],
                    n_subs_arr[a] as usize,
                    pl,
                    &ng,
                    jc,
                    ts,
                )
            } else if kf_ids[a] == kf_ids[b] {
                let kid = kf_ids[a];
                let kf = unsafe { keyframes.seq_slice(kid as usize) };
                let kfc = &kf_caches[kf_slot_map[&kid]];
                let pl_a = unsafe { payloads.record_slice::<u8>(a) };
                let pl_b = unsafe { payloads.record_slice::<u8>(b) };
                let pd_a = ParsedDelta::parse(kf.len(), flags_arr[a], n_subs_arr[a] as usize, pl_a);
                let pd_b = ParsedDelta::parse(kf.len(), flags_arr[b], n_subs_arr[b] as usize, pl_b);
                extract_overrides_and_ins(&pd_a, &mut ts.mods_a, &mut ts.ins_a);
                extract_overrides_and_ins(&pd_b, &mut ts.mods_b, &mut ts.ins_b);
                if has_colliding_insertion(&ts.ins_a, &ts.ins_b) {
                    eval_fallback_align(
                        kf,
                        flags_arr[a],
                        n_subs_arr[a] as usize,
                        pl_a,
                        kf,
                        flags_arr[b],
                        n_subs_arr[b] as usize,
                        pl_b,
                        char_map,
                        codon_map,
                        &codon64,
                        &aa_mat,
                        blosum_lut,
                        &em,
                        &ng,
                        jc,
                        ts,
                    )
                } else {
                    eval_same_keyframe_fast(kf, kfc, &pd_a, &pd_b, &ng, jc, ts)
                }
            } else {
                let kf_a = unsafe { keyframes.seq_slice(kf_ids[a] as usize) };
                let kf_b = unsafe { keyframes.seq_slice(kf_ids[b] as usize) };
                let pl_a = unsafe { payloads.record_slice::<u8>(a) };
                let pl_b = unsafe { payloads.record_slice::<u8>(b) };
                eval_fallback_align(
                    kf_a,
                    flags_arr[a],
                    n_subs_arr[a] as usize,
                    pl_a,
                    kf_b,
                    flags_arr[b],
                    n_subs_arr[b] as usize,
                    pl_b,
                    char_map,
                    codon_map,
                    &codon64,
                    &aa_mat,
                    blosum_lut,
                    &em,
                    &ng,
                    jc,
                    ts,
                )
            };
            unsafe {
                *mp_aln.ptr().add(i) = res.aligned_codons;
                *mp_nt.ptr().add(i) = res.nt_diffs;
                *mp_ind.ptr().add(i) = res.indel_bp;
                *mp_sd.ptr().add(i) = res.syn_diffs;
                *mp_nd.ptr().add(i) = res.nonsyn_diffs;
                *mp_ss.ptr().add(i) = res.syn_sites;
                *mp_ns.ptr().add(i) = res.nonsyn_sites;
                *mp_dn.ptr().add(i) = res.dn;
                *mp_ds.ptr().add(i) = res.ds;
            }
        }
    });

    unsafe {
        *out = BlCodonDivergenceResult {
            aligned_codons: BlBuf::from_vec(out_aligned),
            nt_diffs: BlBuf::from_vec(out_nt),
            indel_bp: BlBuf::from_vec(out_indel),
            syn_diffs: BlBuf::from_vec(out_sd),
            nonsyn_diffs: BlBuf::from_vec(out_nd),
            syn_sites: BlBuf::from_vec(out_ss),
            nonsyn_sites: BlBuf::from_vec(out_ns),
            dn: BlBuf::from_vec(out_dn),
            ds: BlBuf::from_vec(out_ds),
        };
    }
}
