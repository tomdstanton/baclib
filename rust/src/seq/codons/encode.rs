//! Immutable-keyframe selection and parallel lossless 6-bit codon-delta encoder (`bl_codon_deltas_encode`).

use std::collections::HashMap;

use super::{
    ESC_INSERT_BEFORE, ESC_RAW_CODON, FLAG_ALL_PRESENT, FLAG_HAS_ESCAPES, FLAG_LONG_COLS,
    align_aa_global, encode_strict_codon, push_col_le,
};
use crate::math::prng::splitmix64;
use crate::seq::align::cigar::{OP_D, OP_EQ, OP_I, OP_M, OP_X};
use crate::seq::align::pairwise::{AlignScratch, build_aa_matrix};
use crate::seq::models::{build_codon64, translate_codons_simd};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map_init;
use crate::soa::simd::ExactMatchLut;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlCodonDeltasEncodeResult {
    pub appended_kf_indices: BlBuf,
    pub keyframe_ids: BlBuf,
    pub seq_lengths: BlBuf,
    pub n_subs: BlBuf,
    pub flags: BlBuf,
    pub payload: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlCodonDeltasEncodeResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            appended_kf_indices: BlBuf::empty::<u32>(),
            keyframe_ids: BlBuf::empty::<u32>(),
            seq_lengths: BlBuf::empty::<i32>(),
            n_subs: BlBuf::empty::<u32>(),
            flags: BlBuf::empty::<u8>(),
            payload: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }
}

fn hash_bytes_u64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    splitmix64(h ^ (bytes.len() as u64))
}

fn translate_one_into(
    nt: &[u8],
    char_map: &[u8; 256],
    codon_map: &[u8],
    codon64: &[u8; 64],
    out: &mut Vec<u8>,
) {
    let n_cod = nt.len() / 3;
    out.resize(n_cod, 0);
    if n_cod > 0 {
        unsafe {
            translate_codons_simd(
                nt,
                n_cod,
                char_map,
                codon_map,
                codon64,
                b'*',
                false,
                out.as_mut_ptr(),
            );
        }
    }
}

struct EncodedAllele {
    kf_id: u32,
    n_subs: u32,
    flags: u8,
    payload: Vec<u8>,
    needs_promotion: bool,
}

fn encode_self_allele(seq: &[u8], kf_id: u32) -> EncodedAllele {
    let n_cod = seq.len() / 3;
    let rem = seq.len() % 3;
    let long_cols = n_cod > 65535;
    let mut flags = FLAG_ALL_PRESENT;
    if long_cols {
        flags |= FLAG_LONG_COLS;
    }
    let mut payload = Vec::new();
    if rem > 0 {
        flags |= FLAG_HAS_ESCAPES;
        payload.push(ESC_INSERT_BEFORE);
        push_col_le(&mut payload, n_cod, long_cols);
        payload.extend_from_slice(&(rem as u32).to_le_bytes());
        payload.extend_from_slice(&seq[n_cod * 3..]);
    }
    EncodedAllele {
        kf_id,
        n_subs: 0,
        flags,
        payload,
        needs_promotion: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_against_keyframe(
    seq: &[u8],
    aa_seq: &[u8],
    kf: &[u8],
    aa_kf: &[u8],
    kf_id: u32,
    aa_mat: &block_aligner::scores::AAMatrix,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    min_aa_identity: f64,
    allow_promote: bool,
    cigar_buf: &mut Vec<u32>,
    sc: &mut AlignScratch,
) -> EncodedAllele {
    let c_seq = seq.len() / 3;
    let c_kf = kf.len() / 3;
    let rem_seq = seq.len() % 3;
    let long_cols = c_kf > 65535;

    if seq == kf {
        return encode_self_allele(seq, kf_id);
    }

    if c_seq == 0 && c_kf == 0 {
        let mut flags = FLAG_ALL_PRESENT;
        let mut payload = Vec::new();
        if rem_seq > 0 {
            flags |= FLAG_HAS_ESCAPES;
            payload.push(ESC_INSERT_BEFORE);
            push_col_le(&mut payload, 0, false);
            payload.extend_from_slice(&(rem_seq as u32).to_le_bytes());
            payload.extend_from_slice(seq);
        }
        return EncodedAllele {
            kf_id,
            n_subs: 0,
            flags,
            payload,
            needs_promotion: false,
        };
    }

    if c_seq == 0 || c_kf == 0 {
        if allow_promote && min_aa_identity > 0.0 {
            return EncodedAllele {
                kf_id,
                n_subs: 0,
                flags: 0,
                payload: Vec::new(),
                needs_promotion: true,
            };
        }
        let mut flags = if c_kf == 0 { FLAG_ALL_PRESENT } else { 0u8 };
        if long_cols {
            flags |= FLAG_LONG_COLS;
        }
        let mut payload = Vec::new();
        if c_kf > 0 {
            payload.resize(c_kf.div_ceil(64) * 8, 0u8);
        }
        if !seq.is_empty() {
            flags |= FLAG_HAS_ESCAPES;
            payload.push(ESC_INSERT_BEFORE);
            push_col_le(&mut payload, c_kf, long_cols);
            payload.extend_from_slice(&(seq.len() as u32).to_le_bytes());
            payload.extend_from_slice(seq);
        }
        return EncodedAllele {
            kf_id,
            n_subs: 0,
            flags,
            payload,
            needs_promotion: false,
        };
    }

    if c_seq == c_kf {
        let mut pos_matches = 0usize;
        for i in 0..c_kf {
            if aa_seq[i] == aa_kf[i] {
                pos_matches += 1;
            }
        }
        let pos_ident = (pos_matches as f64) / (c_kf as f64);
        if pos_ident >= min_aa_identity {
            let mut sub_cols: Vec<usize> = Vec::new();
            let mut sub_codons: Vec<u8> = Vec::new();
            let mut esc: Vec<u8> = Vec::new();
            for col in 0..c_kf {
                let st = &seq[col * 3..col * 3 + 3];
                let kt = &kf[col * 3..col * 3 + 3];
                if st == kt {
                    continue;
                }
                if let Some(c6) = encode_strict_codon(st) {
                    sub_cols.push(col);
                    sub_codons.push(c6);
                } else {
                    esc.push(ESC_RAW_CODON);
                    push_col_le(&mut esc, col, long_cols);
                    esc.extend_from_slice(st);
                }
            }
            if rem_seq > 0 {
                esc.push(ESC_INSERT_BEFORE);
                push_col_le(&mut esc, c_kf, long_cols);
                esc.extend_from_slice(&(rem_seq as u32).to_le_bytes());
                esc.extend_from_slice(&seq[c_seq * 3..]);
            }
            let mut flags = FLAG_ALL_PRESENT;
            if long_cols {
                flags |= FLAG_LONG_COLS;
            }
            if !esc.is_empty() {
                flags |= FLAG_HAS_ESCAPES;
            }
            let n_subs = sub_cols.len();
            let col_bytes = if long_cols { 4 } else { 2 };
            let mut payload = Vec::with_capacity(n_subs * (col_bytes + 1) + esc.len());
            for &c in &sub_cols {
                push_col_le(&mut payload, c, long_cols);
            }
            payload.extend_from_slice(&sub_codons);
            payload.extend_from_slice(&esc);
            return EncodedAllele {
                kf_id,
                n_subs: n_subs as u32,
                flags,
                payload,
                needs_promotion: false,
            };
        }
    }

    cigar_buf.clear();
    let outcome = align_aa_global(aa_seq, aa_kf, aa_mat, lut, em, true, cigar_buf, sc);
    let tot = (outcome.matches + outcome.mismatches + outcome.gaps).max(1);
    let ident = f64::from(outcome.matches) / f64::from(tot);
    if allow_promote && ident < min_aa_identity {
        return EncodedAllele {
            kf_id,
            n_subs: 0,
            flags: 0,
            payload: Vec::new(),
            needs_promotion: true,
        };
    }

    let n_words = c_kf.div_ceil(64);
    let mut mask_words = vec![0u64; n_words];
    let mut present_cnt = 0usize;
    let mut sub_cols: Vec<usize> = Vec::new();
    let mut sub_codons: Vec<u8> = Vec::new();
    let mut esc: Vec<u8> = Vec::new();

    let mut q_col = 0usize;
    let mut t_col = 0usize;
    for &word in cigar_buf.iter() {
        let op = word & 0xF;
        let run = (word >> 4) as usize;
        match op {
            OP_M | OP_EQ | OP_X => {
                for _ in 0..run {
                    mask_words[t_col >> 6] |= 1u64 << (t_col & 63);
                    present_cnt += 1;
                    let st = &seq[q_col * 3..q_col * 3 + 3];
                    let kt = &kf[t_col * 3..t_col * 3 + 3];
                    if st != kt {
                        if let Some(c6) = encode_strict_codon(st) {
                            sub_cols.push(t_col);
                            sub_codons.push(c6);
                        } else {
                            esc.push(ESC_RAW_CODON);
                            push_col_le(&mut esc, t_col, long_cols);
                            esc.extend_from_slice(st);
                        }
                    }
                    q_col += 1;
                    t_col += 1;
                }
            }
            OP_I => {
                let raw_s = q_col * 3;
                let raw_e = (q_col + run) * 3;
                esc.push(ESC_INSERT_BEFORE);
                push_col_le(&mut esc, t_col, long_cols);
                esc.extend_from_slice(&((raw_e - raw_s) as u32).to_le_bytes());
                esc.extend_from_slice(&seq[raw_s..raw_e]);
                q_col += run;
            }
            OP_D => {
                t_col += run;
            }
            _ => {}
        }
    }
    if q_col < c_seq || rem_seq > 0 {
        let raw_s = q_col * 3;
        let raw_e = seq.len();
        if raw_e > raw_s {
            esc.push(ESC_INSERT_BEFORE);
            push_col_le(&mut esc, c_kf, long_cols);
            esc.extend_from_slice(&((raw_e - raw_s) as u32).to_le_bytes());
            esc.extend_from_slice(&seq[raw_s..raw_e]);
        }
    }

    let all_present = present_cnt == c_kf;
    let mut flags = 0u8;
    if all_present {
        flags |= FLAG_ALL_PRESENT;
    }
    if long_cols {
        flags |= FLAG_LONG_COLS;
    }
    if !esc.is_empty() {
        flags |= FLAG_HAS_ESCAPES;
    }
    let col_bytes = if long_cols { 4 } else { 2 };
    let mask_byte_len = if all_present { 0 } else { n_words * 8 };
    let mut payload =
        Vec::with_capacity(mask_byte_len + sub_cols.len() * (col_bytes + 1) + esc.len());
    if !all_present {
        for &w in &mask_words {
            payload.extend_from_slice(&w.to_le_bytes());
        }
    }
    for &c in &sub_cols {
        push_col_le(&mut payload, c, long_cols);
    }
    payload.extend_from_slice(&sub_codons);
    payload.extend_from_slice(&esc);
    EncodedAllele {
        kf_id,
        n_subs: sub_cols.len() as u32,
        flags,
        payload,
        needs_promotion: false,
    }
}

fn index_aa_5mers(aa: &[u8], kf_id: u32, map: &mut HashMap<u64, Vec<u32>>) {
    if aa.len() < 5 {
        return;
    }
    for w in aa.windows(5) {
        let key = u64::from(w[0])
            | (u64::from(w[1]) << 8)
            | (u64::from(w[2]) << 16)
            | (u64::from(w[3]) << 24)
            | (u64::from(w[4]) << 32);
        let entry = map.entry(key).or_default();
        if entry.last().copied() != Some(kf_id) {
            entry.push(kf_id);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_codon_deltas_encode(
    old_keyframes: BlSeqsView,
    n_old_alleles: usize,
    old_keyframe_ids_ptr: *const u32,
    new_seqs: BlSeqsView,
    has_hints: u8,
    hints_ptr: *const i32,
    kmer_lut_ptr: *const u8,
    codon_map_ptr: *const u8,
    blosum_lut_ptr: *const i8,
    min_aa_identity: f64,
    out: *mut BlCodonDeltasEncodeResult,
) {
    if out.is_null() {
        return;
    }
    let n_new = new_seqs.n_seqs;
    if n_new == 0 || kmer_lut_ptr.is_null() || codon_map_ptr.is_null() || blosum_lut_ptr.is_null() {
        unsafe { *out = BlCodonDeltasEncodeResult::empty() };
        return;
    }

    let k_old = old_keyframes.n_seqs;
    let old_kf_ids = unsafe { slice_or_empty(old_keyframe_ids_ptr, n_old_alleles) };
    let char_map: &[u8; 256] = unsafe { &*(kmer_lut_ptr as *const [u8; 256]) };
    let codon_map = unsafe { slice_or_empty(codon_map_ptr, 125) };
    let codon64 = build_codon64(codon_map);
    let blosum_lut: &[i8; 65536] = unsafe { &*(blosum_lut_ptr as *const [i8; 65536]) };
    let aa_mat = build_aa_matrix(blosum_lut);
    let em = ExactMatchLut::from_lut(blosum_lut);

    let old_aa: Vec<Vec<u8>> = parallel_map_init(
        k_old,
        || (),
        |_, k| {
            let mut v = Vec::new();
            translate_one_into(
                unsafe { old_keyframes.seq_slice(k) },
                char_map,
                codon_map,
                &codon64,
                &mut v,
            );
            v
        },
    );
    let new_aa: Vec<Vec<u8>> = parallel_map_init(
        n_new,
        || (),
        |_, i| {
            let mut v = Vec::new();
            translate_one_into(
                unsafe { new_seqs.seq_slice(i) },
                char_map,
                codon_map,
                &codon64,
                &mut v,
            );
            v
        },
    );

    let mut assigned_kf = vec![u32::MAX; n_new];
    let mut is_self_kf = vec![false; n_new];
    let mut appended_kf_indices: Vec<u32> = Vec::new();

    if has_hints != 0 && !hints_ptr.is_null() {
        let hints = unsafe { slice_or_empty(hints_ptr, n_new) };
        let n_tot = n_old_alleles + n_new;
        let mut root_for_new = vec![-1i32; n_new];
        for i in 0..n_new {
            let mut cur = hints[i];
            let mut steps = 0usize;
            while cur >= (n_old_alleles as i32) && (cur as usize) < n_tot && steps <= n_new {
                let nxt_local = (cur as usize) - n_old_alleles;
                let nxt = hints[nxt_local];
                if nxt == cur || nxt < 0 || (nxt as usize) >= n_tot {
                    break;
                }
                cur = nxt;
                steps += 1;
            }
            if steps > n_new || cur < 0 || (cur as usize) >= n_tot {
                root_for_new[i] = (n_old_alleles + i) as i32;
            } else {
                root_for_new[i] = cur;
            }
        }

        let mut new_root_to_kf: HashMap<usize, u32> = HashMap::new();
        for &r in &root_for_new {
            let ru = r as usize;
            if ru >= n_old_alleles {
                let local = ru - n_old_alleles;
                new_root_to_kf.entry(local).or_insert(0);
            }
        }
        let mut sorted_roots: Vec<usize> = new_root_to_kf.keys().copied().collect();
        sorted_roots.sort_unstable();
        for local in sorted_roots {
            let kf_id = (k_old + appended_kf_indices.len()) as u32;
            appended_kf_indices.push(local as u32);
            new_root_to_kf.insert(local, kf_id);
        }
        for i in 0..n_new {
            let ru = root_for_new[i] as usize;
            if ru < n_old_alleles {
                assigned_kf[i] = old_kf_ids[ru];
            } else {
                let local = ru - n_old_alleles;
                assigned_kf[i] = new_root_to_kf[&local];
                is_self_kf[i] = local == i;
            }
        }
    } else {
        let mut exact_aa_map: HashMap<u64, Vec<u32>> = HashMap::with_capacity(k_old + n_new);
        let mut kmer5_map: HashMap<u64, Vec<u32>> = HashMap::new();
        let mut short_kfs: Vec<u32> = Vec::new();
        for (k, aa) in old_aa.iter().enumerate() {
            let kid = k as u32;
            exact_aa_map
                .entry(hash_bytes_u64(aa))
                .or_default()
                .push(kid);
            if aa.len() < 5 {
                short_kfs.push(kid);
            } else {
                index_aa_5mers(aa, kid, &mut kmer5_map);
            }
        }

        let mut order: Vec<usize> = (0..n_new).collect();
        order.sort_unstable_by(|&a, &b| {
            let la = unsafe { new_seqs.seq_len(a) };
            let lb = unsafe { new_seqs.seq_len(b) };
            lb.cmp(&la).then_with(|| a.cmp(&b))
        });

        let min_len_ratio = min_aa_identity.clamp(0.0, 0.80);
        let mut sc = AlignScratch::new();
        let mut dummy_cig: Vec<u32> = Vec::new();
        let mut cand_counts: HashMap<u32, u32> = HashMap::new();
        let mut cand_list: Vec<(u32, u32)> = Vec::new();

        let kf_aa_slice = |kid: u32, app: &[u32]| -> &[u8] {
            let ku = kid as usize;
            if ku < k_old {
                &old_aa[ku]
            } else {
                &new_aa[app[ku - k_old] as usize]
            }
        };

        for &i in &order {
            let aa_i = &new_aa[i];
            let h = hash_bytes_u64(aa_i);
            let mut matched: Option<u32> = None;
            if let Some(bucket) = exact_aa_map.get(&h) {
                for &kid in bucket {
                    if kf_aa_slice(kid, &appended_kf_indices) == aa_i.as_slice() {
                        matched = Some(kid);
                        break;
                    }
                }
            }
            if matched.is_none() && !aa_i.is_empty() {
                cand_counts.clear();
                cand_list.clear();
                if aa_i.len() < 5 {
                    for &kid in &short_kfs {
                        cand_list.push((1, kid));
                    }
                } else {
                    for w in aa_i.windows(5) {
                        let key = u64::from(w[0])
                            | (u64::from(w[1]) << 8)
                            | (u64::from(w[2]) << 16)
                            | (u64::from(w[3]) << 24)
                            | (u64::from(w[4]) << 32);
                        if let Some(list) = kmer5_map.get(&key) {
                            for &kid in list {
                                *cand_counts.entry(kid).or_insert(0) += 1;
                            }
                        }
                    }
                    for (&kid, &cnt) in &cand_counts {
                        let ka = kf_aa_slice(kid, &appended_kf_indices);
                        let (lo, hi) = if aa_i.len() < ka.len() {
                            (aa_i.len(), ka.len())
                        } else {
                            (ka.len(), aa_i.len())
                        };
                        if hi > 0 && (lo as f64) / (hi as f64) >= min_len_ratio {
                            cand_list.push((cnt, kid));
                        }
                    }
                    cand_list.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                }
                let mut best_id = 0.0f64;
                for &(_, kid) in cand_list.iter().take(16) {
                    let ka = kf_aa_slice(kid, &appended_kf_indices);
                    if ka.is_empty() {
                        continue;
                    }
                    dummy_cig.clear();
                    let out_p = align_aa_global(
                        aa_i,
                        ka,
                        &aa_mat,
                        blosum_lut,
                        &em,
                        false,
                        &mut dummy_cig,
                        &mut sc,
                    );
                    let tot = (out_p.matches + out_p.mismatches + out_p.gaps).max(1);
                    let ident = f64::from(out_p.matches) / f64::from(tot);
                    if ident >= min_aa_identity && ident > best_id {
                        best_id = ident;
                        matched = Some(kid);
                    }
                }
            }
            if let Some(kid) = matched {
                assigned_kf[i] = kid;
            } else {
                let kid = (k_old + appended_kf_indices.len()) as u32;
                appended_kf_indices.push(i as u32);
                assigned_kf[i] = kid;
                is_self_kf[i] = true;
                exact_aa_map.entry(h).or_default().push(kid);
                if aa_i.len() < 5 {
                    short_kfs.push(kid);
                } else {
                    index_aa_5mers(aa_i, kid, &mut kmer5_map);
                }
            }
        }
    }

    let allow_promote = has_hints != 0;
    let app_ref = appended_kf_indices.as_slice();
    let akf_ref = assigned_kf.as_slice();
    let self_ref = is_self_kf.as_slice();
    let mut encoded: Vec<EncodedAllele> = parallel_map_init(
        n_new,
        || (AlignScratch::new(), Vec::<u32>::new()),
        |(sc, cig), i| {
            let seq = unsafe { new_seqs.seq_slice(i) };
            let kid = akf_ref[i];
            if self_ref[i] {
                return encode_self_allele(seq, kid);
            }
            let ku = kid as usize;
            let (kf_bytes, aa_kf) = if ku < k_old {
                (
                    unsafe { old_keyframes.seq_slice(ku) },
                    old_aa[ku].as_slice(),
                )
            } else {
                let src_i = app_ref[ku - k_old] as usize;
                (
                    unsafe { new_seqs.seq_slice(src_i) },
                    new_aa[src_i].as_slice(),
                )
            };
            encode_against_keyframe(
                seq,
                &new_aa[i],
                kf_bytes,
                aa_kf,
                kid,
                &aa_mat,
                blosum_lut,
                &em,
                min_aa_identity,
                allow_promote,
                cig,
                sc,
            )
        },
    );

    for (i, enc) in encoded.iter_mut().enumerate() {
        if enc.needs_promotion {
            let new_kid = (k_old + appended_kf_indices.len()) as u32;
            appended_kf_indices.push(i as u32);
            *enc = encode_self_allele(unsafe { new_seqs.seq_slice(i) }, new_kid);
        }
    }

    let mut out_kf_ids = Vec::with_capacity(n_new);
    let mut out_seq_lens = Vec::with_capacity(n_new);
    let mut out_n_subs = Vec::with_capacity(n_new);
    let mut out_flags = Vec::with_capacity(n_new);
    let mut out_offsets = Vec::with_capacity(n_new);
    let mut out_lengths = Vec::with_capacity(n_new);
    let mut total_payload = 0usize;
    for (i, enc) in encoded.iter().enumerate() {
        out_kf_ids.push(enc.kf_id);
        out_seq_lens.push(unsafe { new_seqs.seq_len(i) } as i32);
        out_n_subs.push(enc.n_subs);
        out_flags.push(enc.flags);
        out_offsets.push(total_payload as i32);
        out_lengths.push(enc.payload.len() as i32);
        total_payload += enc.payload.len();
    }
    let mut out_payload = Vec::with_capacity(total_payload);
    for enc in &encoded {
        out_payload.extend_from_slice(&enc.payload);
    }

    unsafe {
        *out = BlCodonDeltasEncodeResult {
            appended_kf_indices: BlBuf::from_vec(appended_kf_indices),
            keyframe_ids: BlBuf::from_vec(out_kf_ids),
            seq_lengths: BlBuf::from_vec(out_seq_lens),
            n_subs: BlBuf::from_vec(out_n_subs),
            flags: BlBuf::from_vec(out_flags),
            payload: BlBuf::from_vec(out_payload),
            offsets: BlBuf::from_vec(out_offsets),
            lengths: BlBuf::from_vec(out_lengths),
        };
    }
}
