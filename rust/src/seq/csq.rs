//! `bcftools csq`-style compound haplotype CDS splicing & SIMD protein consequence engine (`bl_variants_csq`).

use crate::seq::models::{build_codon64, translate_codons_simd};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::interval::{BlIntervalPairsResult, bl_intervals_overlaps};
use crate::soa::simd::{copy_uppercase_simd, reverse_complement_slice};

// Compound Haplotype CDS Splicing & SIMD Protein Consequence Engine (`bl_variants_csq`) -------------------------------

pub const CSQ_SYNONYMOUS: u32 = 1 << 0;
pub const CSQ_MISSENSE: u32 = 1 << 1;
pub const CSQ_INFRAME_INS: u32 = 1 << 2;
pub const CSQ_INFRAME_DEL: u32 = 1 << 3;
pub const CSQ_FRAMESHIFT: u32 = 1 << 4;
pub const CSQ_STOP_GAINED: u32 = 1 << 5;
pub const CSQ_STOP_LOST: u32 = 1 << 6;
pub const CSQ_START_LOST: u32 = 1 << 7;
pub const CSQ_START_RETAINED: u32 = 1 << 8;
pub const CSQ_FEATURE_ABLATION: u32 = 1 << 9;
pub const CSQ_NON_CODING: u32 = 1 << 10;
pub const CSQ_INTERGENIC: u32 = 1 << 11;

#[repr(C)]
pub struct BlCsqResult {
    pub n_records: usize,
    pub feature_indices: BlBuf,
    pub haplotype_ids: BlBuf,
    pub kinds: BlBuf,
    pub aa_positions: BlBuf,
    pub wt_lengths_aa: BlBuf,
    pub mut_lengths_aa: BlBuf,
    pub retained_fractions: BlBuf,
    pub ref_aa_bytes: BlBuf,
    pub ref_aa_offsets: BlBuf,
    pub ref_aa_lengths: BlBuf,
    pub alt_aa_bytes: BlBuf,
    pub alt_aa_offsets: BlBuf,
    pub alt_aa_lengths: BlBuf,
    pub var_indices: BlBuf,
    pub var_offsets: BlBuf,
    pub var_lengths: BlBuf,
    pub mut_prot_seqs: BlBuf,
    pub mut_prot_offsets: BlBuf,
    pub mut_prot_lengths: BlBuf,
}

impl BlCsqResult {
    const fn empty() -> Self {
        Self {
            n_records: 0,
            feature_indices: BlBuf::empty::<i32>(),
            haplotype_ids: BlBuf::empty::<i32>(),
            kinds: BlBuf::empty::<u32>(),
            aa_positions: BlBuf::empty::<i32>(),
            wt_lengths_aa: BlBuf::empty::<i32>(),
            mut_lengths_aa: BlBuf::empty::<i32>(),
            retained_fractions: BlBuf::empty::<f32>(),
            ref_aa_bytes: BlBuf::empty::<u8>(),
            ref_aa_offsets: BlBuf::empty::<i32>(),
            ref_aa_lengths: BlBuf::empty::<i32>(),
            alt_aa_bytes: BlBuf::empty::<u8>(),
            alt_aa_offsets: BlBuf::empty::<i32>(),
            alt_aa_lengths: BlBuf::empty::<i32>(),
            var_indices: BlBuf::empty::<i32>(),
            var_offsets: BlBuf::empty::<i32>(),
            var_lengths: BlBuf::empty::<i32>(),
            mut_prot_seqs: BlBuf::empty::<u8>(),
            mut_prot_offsets: BlBuf::empty::<i32>(),
            mut_prot_lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 16 <= n {
        let va = u128::from_le_bytes(a[i..i + 16].try_into().unwrap());
        let vb = u128::from_le_bytes(b[i..i + 16].try_into().unwrap());
        if va != vb {
            return i + ((va ^ vb).trailing_zeros() as usize >> 3);
        }
        i += 16;
    }
    if i + 8 <= n {
        let va = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
        let vb = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if va != vb {
            return i + ((va ^ vb).trailing_zeros() as usize >> 3);
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

#[inline]
fn common_suffix_len(a: &[u8], b: &[u8]) -> usize {
    let la = a.len();
    let lb = b.len();
    let n = la.min(lb);
    let mut s = 0usize;
    while s + 16 <= n {
        let va = u128::from_be_bytes(a[la - s - 16..la - s].try_into().unwrap());
        let vb = u128::from_be_bytes(b[lb - s - 16..lb - s].try_into().unwrap());
        if va != vb {
            return s + ((va ^ vb).trailing_zeros() as usize >> 3);
        }
        s += 16;
    }
    if s + 8 <= n {
        let va = u64::from_be_bytes(a[la - s - 8..la - s].try_into().unwrap());
        let vb = u64::from_be_bytes(b[lb - s - 8..lb - s].try_into().unwrap());
        if va != vb {
            return s + ((va ^ vb).trailing_zeros() as usize >> 3);
        }
        s += 8;
    }
    while s < n && a[la - 1 - s] == b[lb - 1 - s] {
        s += 1;
    }
    s
}

fn extract_oriented_transcript_into(
    contig: &[u8],
    is_circular: bool,
    start: i32,
    end: i32,
    strand: i8,
    codon_start_shift: usize,
    readthrough_bp: usize,
    comp_upper_lut: &[u8; 256],
    out: &mut Vec<u8>,
) -> usize {
    out.clear();
    let clen = contig.len();
    if clen == 0 || end <= start {
        return 0;
    }
    let s = start.max(0) as usize;
    let e = end.max(0) as usize;
    let cds_raw_len = e.saturating_sub(s);
    if cds_raw_len <= codon_start_shift {
        return 0;
    }

    if strand >= 0 {
        let eff_s = s + codon_start_shift;
        if e <= clen && (!is_circular || e + readthrough_bp <= clen) {
            let rt_end = (e + readthrough_bp).min(clen);
            out.resize(rt_end - eff_s, 0);
            copy_uppercase_simd(&contig[eff_s..rt_end], out);
            return e - eff_s;
        }
    } else {
        let eff_e = e.saturating_sub(codon_start_shift);
        if eff_e <= clen && (!is_circular || s >= readthrough_bp) {
            let rt_lo = s.saturating_sub(readthrough_bp);
            out.resize(eff_e - rt_lo, 0);
            reverse_complement_slice(&contig[rt_lo..eff_e], out, comp_upper_lut);
            return eff_e - s;
        }
    }

    let get_circ = |idx: isize| -> Option<u8> {
        if idx >= 0 && (idx as usize) < clen {
            Some(contig[idx as usize])
        } else if is_circular {
            Some(contig[(idx.rem_euclid(clen as isize)) as usize])
        } else {
            None
        }
    };

    out.reserve(cds_raw_len + readthrough_bp);
    if strand >= 0 {
        let eff_s = s + codon_start_shift;
        for pos in eff_s..e {
            let Some(b) = get_circ(pos as isize) else {
                break;
            };
            out.push(b.to_ascii_uppercase());
        }
        let cds_nt_len = out.len();
        for r in 0..readthrough_bp {
            let Some(b) = get_circ((e + r) as isize) else {
                break;
            };
            out.push(b.to_ascii_uppercase());
        }
        cds_nt_len
    } else {
        let eff_e = e.saturating_sub(codon_start_shift);
        for pos in (s..eff_e).rev() {
            let Some(b) = get_circ(pos as isize) else {
                break;
            };
            out.push(comp_upper_lut[b as usize]);
        }
        let cds_nt_len = out.len();
        for r in 1..=readthrough_bp {
            let Some(b) = get_circ((s as isize) - (r as isize)) else {
                break;
            };
            out.push(comp_upper_lut[b as usize]);
        }
        cds_nt_len
    }
}

#[inline]
fn translate_nt_to_stop_into(
    nt: &[u8],
    char_map5: &[u8; 256],
    codon_map_125: &[u8],
    codon64: &[u8; 64],
    start_mask_64: &[u8],
    stop_byte: u8,
    use_bacterial_initiator: bool,
    aa_out: &mut Vec<u8>,
) -> bool {
    aa_out.clear();
    let n_codons = nt.len() / 3;
    if n_codons == 0 {
        return false;
    }
    aa_out.reserve(n_codons);
    let b0 = char_map5[nt[0] as usize] as usize;
    let b1 = char_map5[nt[1] as usize] as usize;
    let b2 = char_map5[nt[2] as usize] as usize;
    let mut aa0 = codon_map_125[b0 * 25 + b1 * 5 + b2];
    if use_bacterial_initiator
        && (b0 | b1 | b2) < 4
        && start_mask_64[(b0 << 4) | (b1 << 2) | b2] != 0
    {
        aa0 = b'M';
    }
    if aa0 == stop_byte {
        return true;
    }
    aa_out.push(aa0);
    if n_codons == 1 {
        return false;
    }
    let rem = n_codons - 1;
    let written = unsafe {
        translate_codons_simd(
            &nt[3..],
            rem,
            char_map5,
            codon_map_125,
            codon64,
            stop_byte,
            true,
            aa_out.as_mut_ptr().add(1),
        )
    };
    unsafe { aa_out.set_len(1 + written) };
    written < rem
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_variants_csq(
    contigs: BlSeqsView,
    circular_ptr: *const u8,
    feat_seq_idx_ptr: *const i32,
    feat_keys_ptr: *const u8,
    feat_starts_ptr: *const i32,
    feat_ends_ptr: *const i32,
    feat_strands_ptr: *const i8,
    feat_codon_shifts_ptr: *const u8,
    n_features: usize,
    cds_feature_key: u8,
    var_seq_idx_ptr: *const u32,
    var_pos_ptr: *const i32,
    var_ref_bytes_ptr: *const u8,
    var_ref_bytes_len: usize,
    var_ref_offs_ptr: *const i32,
    var_ref_lens_ptr: *const i32,
    var_alt_bytes_ptr: *const u8,
    var_alt_bytes_len: usize,
    var_alt_offs_ptr: *const i32,
    var_alt_lens_ptr: *const i32,
    var_hap_ids_ptr: *const i32,
    n_vars: usize,
    kmer_lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    codon_map_ptr: *const u8,
    start_mask_64_ptr: *const u8,
    stop_byte: u8,
    readthrough_bp: usize,
    emit_proteins: u8,
    out: *mut BlCsqResult,
) {
    if out.is_null() {
        return;
    }
    if n_vars == 0 || kmer_lut_ptr.is_null() || comp_lut_ptr.is_null() || codon_map_ptr.is_null() {
        unsafe { *out = BlCsqResult::empty() };
        return;
    }

    let kmer_lut: &[u8; 256] = unsafe { &*(kmer_lut_ptr as *const [u8; 256]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let codon_map = unsafe { slice_or_empty(codon_map_ptr, 125) };
    let start_mask = unsafe { slice_or_empty(start_mask_64_ptr, 64) };
    let circular = unsafe { slice_or_empty(circular_ptr, contigs.n_seqs) };

    let mut char_map5 = [4u8; 256];
    let mut comp_upper_lut = [0u8; 256];
    for i in 0..256 {
        char_map5[i] = kmer_lut[i].min(4);
        comp_upper_lut[i] = comp_lut[i].to_ascii_uppercase();
    }
    let codon64 = build_codon64(codon_map);

    let f_seq = unsafe { slice_or_empty(feat_seq_idx_ptr, n_features) };
    let f_key = unsafe { slice_or_empty(feat_keys_ptr, n_features) };
    let f_starts = unsafe { slice_or_empty(feat_starts_ptr, n_features) };
    let f_ends = unsafe { slice_or_empty(feat_ends_ptr, n_features) };
    let f_strands = unsafe { slice_or_empty(feat_strands_ptr, n_features) };
    let f_shifts = unsafe { slice_or_empty(feat_codon_shifts_ptr, n_features) };

    let v_seq = unsafe { slice_or_empty(var_seq_idx_ptr, n_vars) };
    let v_pos = unsafe { slice_or_empty(var_pos_ptr, n_vars) };
    let _v_rbytes = unsafe { slice_or_empty(var_ref_bytes_ptr, var_ref_bytes_len) };
    let _v_roffs = unsafe { slice_or_empty(var_ref_offs_ptr, n_vars) };
    let v_rlens = unsafe { slice_or_empty(var_ref_lens_ptr, n_vars) };
    let v_abytes = unsafe { slice_or_empty(var_alt_bytes_ptr, var_alt_bytes_len) };
    let v_aoffs = unsafe { slice_or_empty(var_alt_offs_ptr, n_vars) };
    let v_alens = unsafe { slice_or_empty(var_alt_lens_ptr, n_vars) };
    let v_haps = unsafe { slice_or_empty(var_hap_ids_ptr, n_vars) };

    let mut q_orig_vi: Vec<usize> = Vec::with_capacity(n_vars * 2);
    let mut q_eff_pos: Vec<i32> = Vec::with_capacity(n_vars * 2);
    let mut v_seq_i32 = Vec::with_capacity(n_vars * 2);
    let mut v_ivs_s = Vec::with_capacity(n_vars * 2);
    let mut v_ivs_e = Vec::with_capacity(n_vars * 2);
    for v in 0..n_vars {
        let si = v_seq[v] as usize;
        let p = v_pos[v];
        let rl = v_rlens[v].max(0);
        let ve = if rl == 0 { p + 1 } else { p + rl };
        q_orig_vi.push(v);
        q_eff_pos.push(p);
        v_seq_i32.push(v_seq[v] as i32);
        v_ivs_s.push(p);
        v_ivs_e.push(ve);

        if si < contigs.n_seqs && !circular.is_empty() && circular[si] != 0 {
            let c_len = unsafe { *contigs.lengths.add(si) };
            if c_len > 0 && p < c_len {
                q_orig_vi.push(v);
                q_eff_pos.push(p + c_len);
                v_seq_i32.push(v_seq[v] as i32);
                v_ivs_s.push(p + c_len);
                v_ivs_e.push(ve + c_len);
            }
        }
    }
    let n_q = v_ivs_s.len();
    let v_dummy_st = vec![0i8; n_q];

    let mut ov_res = BlIntervalPairsResult {
        n_pairs: 0,
        idx_a: BlBuf::empty::<i32>(),
        idx_b: BlBuf::empty::<i32>(),
    };
    if n_features > 0 && n_q > 0 {
        unsafe {
            bl_intervals_overlaps(
                v_ivs_s.as_ptr(),
                v_ivs_e.as_ptr(),
                v_dummy_st.as_ptr(),
                v_seq_i32.as_ptr(),
                1,
                n_q,
                f_starts.as_ptr(),
                f_ends.as_ptr(),
                f_strands.as_ptr(),
                f_seq.as_ptr(),
                1,
                n_features,
                0,
                &mut ov_res,
            );
        }
    }
    let ov_q = if ov_res.n_pairs > 0 {
        unsafe {
            Vec::from_raw_parts(
                ov_res.idx_a.ptr as *mut i32,
                ov_res.idx_a.len,
                ov_res.idx_a.cap,
            )
        }
    } else {
        Vec::new()
    };
    let ov_f = if ov_res.n_pairs > 0 {
        unsafe {
            Vec::from_raw_parts(
                ov_res.idx_b.ptr as *mut i32,
                ov_res.idx_b.len,
                ov_res.idx_b.cap,
            )
        }
    } else {
        Vec::new()
    };

    let mut var_has_feat = vec![false; n_vars];
    let mut feat_vars: Vec<Vec<(usize, i32)>> = vec![Vec::new(); n_features];
    for k in 0..ov_q.len() {
        let qi = ov_q[k] as usize;
        let vi = q_orig_vi[qi];
        let eff_p = q_eff_pos[qi];
        let fi = ov_f[k] as usize;
        if v_rlens[vi] == 0 && (eff_p <= f_starts[fi] || eff_p >= f_ends[fi]) {
            continue;
        }
        var_has_feat[vi] = true;
        if !feat_vars[fi]
            .iter()
            .any(|&(existing_vi, _)| existing_vi == vi)
        {
            feat_vars[fi].push((vi, eff_p));
        }
    }

    let mut out_f_idx: Vec<i32> = Vec::new();
    let mut out_hap: Vec<i32> = Vec::new();
    let mut out_kind: Vec<u32> = Vec::new();
    let mut out_aa_pos: Vec<i32> = Vec::new();
    let mut out_wt_len: Vec<i32> = Vec::new();
    let mut out_mut_len: Vec<i32> = Vec::new();
    let mut out_ret_frac: Vec<f32> = Vec::new();
    let mut out_ref_aa: Vec<u8> = Vec::new();
    let mut out_ref_aa_offs: Vec<i32> = Vec::new();
    let mut out_ref_aa_lens: Vec<i32> = Vec::new();
    let mut out_alt_aa: Vec<u8> = Vec::new();
    let mut out_alt_aa_offs: Vec<i32> = Vec::new();
    let mut out_alt_aa_lens: Vec<i32> = Vec::new();
    let mut out_v_idx: Vec<i32> = Vec::new();
    let mut out_v_offs: Vec<i32> = Vec::new();
    let mut out_v_lens: Vec<i32> = Vec::new();
    let mut out_prot_seqs: Vec<u8> = Vec::new();
    let mut out_prot_offs: Vec<i32> = Vec::new();
    let mut out_prot_lens: Vec<i32> = Vec::new();

    let want_prots = emit_proteins != 0;
    let mut wt_tx: Vec<u8> = Vec::new();
    let mut mut_tx: Vec<u8> = Vec::new();
    let mut wt_aa: Vec<u8> = Vec::new();
    let mut mut_aa: Vec<u8> = Vec::new();

    for fi in 0..n_features {
        if feat_vars[fi].is_empty() {
            continue;
        }
        let seq_i = f_seq[fi] as usize;
        if seq_i >= contigs.n_seqs {
            continue;
        }
        if f_key[fi] != cds_feature_key {
            for &(vi, _) in &feat_vars[fi] {
                out_f_idx.push(fi as i32);
                out_hap.push(v_haps[vi]);
                out_kind.push(CSQ_NON_CODING);
                out_aa_pos.push(-1);
                out_wt_len.push(0);
                out_mut_len.push(0);
                out_ret_frac.push(1.0);
                out_ref_aa_offs.push(out_ref_aa.len() as i32);
                out_ref_aa_lens.push(0);
                out_alt_aa_offs.push(out_alt_aa.len() as i32);
                out_alt_aa_lens.push(0);
                out_v_offs.push(out_v_idx.len() as i32);
                out_v_lens.push(1);
                out_v_idx.push(vi as i32);
                if want_prots {
                    out_prot_offs.push(out_prot_seqs.len() as i32);
                    out_prot_lens.push(0);
                }
            }
            continue;
        }

        let contig = unsafe { contigs.seq_slice(seq_i) };
        let is_circ = !circular.is_empty() && circular[seq_i] != 0;
        let fs = f_starts[fi];
        let fe = f_ends[fi];
        let fst = f_strands[fi];
        let c_shift = f_shifts[fi] as usize;

        let cds_nt_len = extract_oriented_transcript_into(
            contig,
            is_circ,
            fs,
            fe,
            fst,
            c_shift,
            readthrough_bp,
            &comp_upper_lut,
            &mut wt_tx,
        );
        if cds_nt_len < 3 {
            continue;
        }
        let _wt_stop = translate_nt_to_stop_into(
            &wt_tx[..cds_nt_len],
            &char_map5,
            codon_map,
            &codon64,
            start_mask,
            stop_byte,
            true,
            &mut wt_aa,
        );
        let wt_len_aa = wt_aa.len();

        let mut groups: Vec<(i32, Vec<(usize, i32)>)> = Vec::new();
        for &(vi, eff_p) in &feat_vars[fi] {
            let h = v_haps[vi];
            if h >= 0 {
                if let Some(g) = groups.iter_mut().find(|g| g.0 == h) {
                    g.1.push((vi, eff_p));
                } else {
                    groups.push((h, vec![(vi, eff_p)]));
                }
            } else {
                groups.push((-1, vec![(vi, eff_p)]));
            }
        }

        for (hap_id, v_group) in groups {
            let ablated = v_group.iter().any(|&(vi, eff_p)| {
                let rl = v_rlens[vi].max(0);
                rl > 0 && eff_p <= fs && (eff_p + rl) >= fe
            });
            if ablated {
                out_f_idx.push(fi as i32);
                out_hap.push(hap_id);
                out_kind.push(CSQ_FEATURE_ABLATION);
                out_aa_pos.push(0);
                out_wt_len.push(wt_len_aa as i32);
                out_mut_len.push(0);
                out_ret_frac.push(0.0);
                out_ref_aa_offs.push(out_ref_aa.len() as i32);
                out_ref_aa_lens.push(wt_len_aa as i32);
                out_ref_aa.extend_from_slice(&wt_aa);
                out_alt_aa_offs.push(out_alt_aa.len() as i32);
                out_alt_aa_lens.push(0);
                out_v_offs.push(out_v_idx.len() as i32);
                out_v_lens.push(v_group.len() as i32);
                for &(vi, _) in &v_group {
                    out_v_idx.push(vi as i32);
                }
                if want_prots {
                    out_prot_offs.push(out_prot_seqs.len() as i32);
                    out_prot_lens.push(0);
                }
                continue;
            }

            let eff_fs = if fst >= 0 { fs + (c_shift as i32) } else { fs };
            let eff_fe = if fst >= 0 { fe } else { fe - (c_shift as i32) };
            let mut edits: Vec<(usize, usize, Vec<u8>, usize)> = Vec::with_capacity(v_group.len());

            for &(vi, vp) in &v_group {
                let rl = v_rlens[vi].max(0);
                let ao = v_aoffs[vi].max(0) as usize;
                let al = v_alens[vi].max(0) as usize;
                let alt_raw = &v_abytes[ao..ao + al];

                if fst >= 0 {
                    let clip_s = vp.max(eff_fs);
                    let clip_e = (vp + rl).min(eff_fe);
                    if rl > 0 && clip_e <= clip_s {
                        continue;
                    }
                    let tx_s = (clip_s - eff_fs) as usize;
                    let tx_e = (clip_e - eff_fs) as usize;
                    let alt_ori = if vp >= eff_fs && (vp + rl) <= eff_fe && !alt_raw.is_empty() {
                        let mut v = vec![0u8; alt_raw.len()];
                        copy_uppercase_simd(alt_raw, &mut v);
                        v
                    } else {
                        Vec::new()
                    };
                    edits.push((tx_s, tx_e, alt_ori, vi));
                } else {
                    let clip_s = vp.max(eff_fs);
                    let clip_e = (vp + rl).min(eff_fe);
                    if rl > 0 && clip_e <= clip_s {
                        continue;
                    }
                    let tx_s = (eff_fe - clip_e) as usize;
                    let tx_e = (eff_fe - clip_s) as usize;
                    let alt_ori = if vp >= eff_fs && (vp + rl) <= eff_fe && !alt_raw.is_empty() {
                        let mut v = vec![0u8; alt_raw.len()];
                        reverse_complement_slice(alt_raw, &mut v, &comp_upper_lut);
                        v
                    } else {
                        Vec::new()
                    };
                    edits.push((tx_s, tx_e, alt_ori, vi));
                }
            }

            if edits.is_empty() {
                continue;
            }
            edits.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            mut_tx.clear();
            mut_tx.reserve(wt_tx.len() + 32);
            let mut applied_vars: Vec<i32> = Vec::with_capacity(edits.len());
            let mut first_applied_tx_s = 0usize;
            let mut cursor = 0usize;
            let mut mut_cds_end = cds_nt_len as isize;
            let mut any_frameshift_step = false;
            let mut net_nt_delta: isize = 0;
            let mut touched_start_codon = false;

            for (tx_s, tx_e, alt_ori, vi) in edits {
                if tx_s < cursor || tx_e > cds_nt_len {
                    continue;
                }
                if applied_vars.is_empty() {
                    first_applied_tx_s = tx_s;
                }
                if tx_s < 3 {
                    touched_start_codon = true;
                }
                mut_tx.extend_from_slice(&wt_tx[cursor..tx_s]);
                mut_tx.extend_from_slice(&alt_ori);
                let delta = (alt_ori.len() as isize) - ((tx_e - tx_s) as isize);
                if delta.rem_euclid(3) != 0 {
                    any_frameshift_step = true;
                }
                net_nt_delta += delta;
                mut_cds_end += delta;
                cursor = tx_e;
                applied_vars.push(vi as i32);
            }
            if applied_vars.is_empty() {
                continue;
            }
            mut_tx.extend_from_slice(&wt_tx[cursor..]);
            let mut_cds_nt = (mut_cds_end.max(0) as usize).min(mut_tx.len());

            let mut start_lost = false;
            let mut start_retained = false;
            if touched_start_codon {
                if mut_cds_nt < 3 {
                    start_lost = true;
                } else {
                    let b0 = char_map5[mut_tx[0] as usize] as usize;
                    let b1 = char_map5[mut_tx[1] as usize] as usize;
                    let b2 = char_map5[mut_tx[2] as usize] as usize;
                    if (b0 | b1 | b2) < 4 && start_mask[(b0 << 4) | (b1 << 2) | b2] != 0 {
                        if mut_tx[0..3] != wt_tx[0..3] {
                            start_retained = true;
                        }
                    } else {
                        start_lost = true;
                    }
                }
            }

            let hit_mut_stop = translate_nt_to_stop_into(
                &mut_tx,
                &char_map5,
                codon_map,
                &codon64,
                start_mask,
                stop_byte,
                !start_lost,
                &mut mut_aa,
            );
            let mut_len_aa = if start_lost { 0 } else { mut_aa.len() };
            let eff_mut_aa: &[u8] = if start_lost { &[] } else { &mut_aa };

            let pref = common_prefix_len(&wt_aa, eff_mut_aa);
            let suff = common_suffix_len(&wt_aa[pref..], &eff_mut_aa[pref..]);

            let ref_span = &wt_aa[pref..wt_len_aa - suff];
            let alt_span = &eff_mut_aa[pref..eff_mut_aa.len() - suff];
            let retained_frac = if wt_len_aa == 0 {
                1.0
            } else if start_lost {
                0.0
            } else {
                (((pref + suff).min(wt_len_aa)) as f32) / (wt_len_aa as f32)
            };

            let natural_aa_cap = mut_cds_nt / 3;
            let mut kind = 0u32;
            if start_lost {
                kind |= CSQ_START_LOST;
            }
            if start_retained {
                kind |= CSQ_START_RETAINED;
            }
            if any_frameshift_step {
                kind |= CSQ_FRAMESHIFT;
            }
            if !start_lost && hit_mut_stop && mut_len_aa < natural_aa_cap.saturating_sub(1) {
                kind |= CSQ_STOP_GAINED;
            }
            if !start_lost
                && (mut_len_aa > natural_aa_cap || (!hit_mut_stop && mut_cds_nt >= 3))
                && (mut_len_aa > wt_len_aa || (!hit_mut_stop && wt_tx.len() >= cds_nt_len))
            {
                kind |= CSQ_STOP_LOST;
            }

            if !any_frameshift_step && !start_lost {
                if ref_span.is_empty() && alt_span.is_empty() {
                    if (kind & (CSQ_STOP_LOST | CSQ_STOP_GAINED)) == 0 {
                        kind |= CSQ_SYNONYMOUS;
                    }
                } else if net_nt_delta == 0 {
                    if !alt_span.is_empty() {
                        kind |= CSQ_MISSENSE;
                    }
                } else if net_nt_delta > 0 {
                    kind |= CSQ_INFRAME_INS;
                    if !ref_span.is_empty() {
                        kind |= CSQ_MISSENSE;
                    }
                } else {
                    kind |= CSQ_INFRAME_DEL;
                    if !alt_span.is_empty() {
                        kind |= CSQ_MISSENSE;
                    }
                }
            }
            if kind == 0 {
                kind = CSQ_SYNONYMOUS;
            }

            let aa_pos_out = if ref_span.is_empty() && alt_span.is_empty() && !touched_start_codon {
                ((first_applied_tx_s / 3) as i32).min(wt_len_aa.saturating_sub(1) as i32)
            } else {
                pref as i32
            };

            out_f_idx.push(fi as i32);
            out_hap.push(hap_id);
            out_kind.push(kind);
            out_aa_pos.push(aa_pos_out);
            out_wt_len.push(wt_len_aa as i32);
            out_mut_len.push(mut_len_aa as i32);
            out_ret_frac.push(retained_frac);
            out_ref_aa_offs.push(out_ref_aa.len() as i32);
            out_ref_aa_lens.push(ref_span.len() as i32);
            out_ref_aa.extend_from_slice(ref_span);
            out_alt_aa_offs.push(out_alt_aa.len() as i32);
            out_alt_aa_lens.push(alt_span.len() as i32);
            out_alt_aa.extend_from_slice(alt_span);
            applied_vars.sort_unstable();
            out_v_offs.push(out_v_idx.len() as i32);
            out_v_lens.push(applied_vars.len() as i32);
            out_v_idx.extend_from_slice(&applied_vars);
            if want_prots {
                out_prot_offs.push(out_prot_seqs.len() as i32);
                out_prot_lens.push(eff_mut_aa.len() as i32);
                out_prot_seqs.extend_from_slice(eff_mut_aa);
            }
        }
    }

    for vi in 0..n_vars {
        if !var_has_feat[vi] {
            out_f_idx.push(-1);
            out_hap.push(v_haps[vi]);
            out_kind.push(CSQ_INTERGENIC);
            out_aa_pos.push(-1);
            out_wt_len.push(0);
            out_mut_len.push(0);
            out_ret_frac.push(1.0);
            out_ref_aa_offs.push(out_ref_aa.len() as i32);
            out_ref_aa_lens.push(0);
            out_alt_aa_offs.push(out_alt_aa.len() as i32);
            out_alt_aa_lens.push(0);
            out_v_offs.push(out_v_idx.len() as i32);
            out_v_lens.push(1);
            out_v_idx.push(vi as i32);
            if want_prots {
                out_prot_offs.push(out_prot_seqs.len() as i32);
                out_prot_lens.push(0);
            }
        }
    }

    let n_rec = out_f_idx.len();
    unsafe {
        *out = BlCsqResult {
            n_records: n_rec,
            feature_indices: BlBuf::from_vec(out_f_idx),
            haplotype_ids: BlBuf::from_vec(out_hap),
            kinds: BlBuf::from_vec(out_kind),
            aa_positions: BlBuf::from_vec(out_aa_pos),
            wt_lengths_aa: BlBuf::from_vec(out_wt_len),
            mut_lengths_aa: BlBuf::from_vec(out_mut_len),
            retained_fractions: BlBuf::from_vec(out_ret_frac),
            ref_aa_bytes: BlBuf::from_vec(out_ref_aa),
            ref_aa_offsets: BlBuf::from_vec(out_ref_aa_offs),
            ref_aa_lengths: BlBuf::from_vec(out_ref_aa_lens),
            alt_aa_bytes: BlBuf::from_vec(out_alt_aa),
            alt_aa_offsets: BlBuf::from_vec(out_alt_aa_offs),
            alt_aa_lengths: BlBuf::from_vec(out_alt_aa_lens),
            var_indices: BlBuf::from_vec(out_v_idx),
            var_offsets: BlBuf::from_vec(out_v_offs),
            var_lengths: BlBuf::from_vec(out_v_lens),
            mut_prot_seqs: BlBuf::from_vec(out_prot_seqs),
            mut_prot_offsets: BlBuf::from_vec(out_prot_offs),
            mut_prot_lengths: BlBuf::from_vec(out_prot_lens),
        };
    }
}
