//! Parallel sequence profile builders (`bl_profile_from_msas`, `bl_profile_from_alignments`)
//! with Henikoff MSA weights, conditional pseudocounts, and composition bias correction.

use crate::seq::align::cigar::{
    OP_D, OP_EQ, OP_I, OP_M, OP_N, OP_S, OP_X, cigar_span, step_len_usize, step_op,
};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map_init;
use crate::soa::simd::SimdAsciiLut;

const MSA_GAP_CODE: u8 = 254;

#[repr(C)]
pub struct BlProfilesBuildResult {
    pub n_profiles: usize,
    pub total_len: usize,
    pub n_syms: usize,
    pub probs: BlBuf,
    pub log_odds: BlBuf,
    pub gap_open_del: BlBuf,
    pub gap_open_ins: BlBuf,
    pub neff: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

pub type BlProfilesResult = BlProfilesBuildResult;

impl BlProfilesBuildResult {
    fn empty(n_profiles: usize, n_syms: usize) -> Self {
        Self {
            n_profiles,
            total_len: 0,
            n_syms,
            probs: BlBuf::empty::<f32>(),
            log_odds: BlBuf::empty::<f32>(),
            gap_open_del: BlBuf::empty::<i8>(),
            gap_open_ins: BlBuf::empty::<i8>(),
            neff: BlBuf::from_vec(vec![0.0f32; n_profiles]),
            offsets: BlBuf::from_vec(vec![0i32; n_profiles]),
            lengths: BlBuf::from_vec(vec![0i32; n_profiles]),
        }
    }
}

struct BuiltProfile {
    len: usize,
    neff: f32,
    probs: Vec<f32>,
    log_odds: Vec<f32>,
    gap_open_del: Vec<i8>,
    gap_open_ins: Vec<i8>,
}

fn regularize_profile_columns(
    l_prof: usize,
    k_syms: usize,
    col_counts: &[f64],
    col_del: &[f64],
    col_ins: &[f64],
    tot_weight: f64,
    bg: &[f32],
    cond: &[f32],
    lambda: f64,
    base_gap_open: i32,
    pseudocount_beta: f64,
    apply_comp_bias: bool,
) -> BuiltProfile {
    if l_prof == 0 || k_syms == 0 {
        return BuiltProfile {
            len: 0,
            neff: 0.0,
            probs: Vec::new(),
            log_odds: Vec::new(),
            gap_open_del: Vec::new(),
            gap_open_ins: Vec::new(),
        };
    }

    let mut emp = vec![0.0f64; l_prof * k_syms];
    let mut probs = vec![0.0f32; l_prof * k_syms];
    let mut log_odds = vec![0.0f32; l_prof * k_syms];
    let mut gap_open_del = vec![0i8; l_prof];
    let mut gap_open_ins = vec![0i8; l_prof];
    let mut neff_sum = 0.0f64;

    let g0 = f64::from(base_gap_open.clamp(1, 127));
    let g_min = f64::from((base_gap_open / 4).max(2).min(base_gap_open.max(1)));
    let denom_w = tot_weight.max(1.0);
    let beta = pseudocount_beta.max(0.0);

    for i in 0..l_prof {
        let row_c = &col_counts[i * k_syms..(i + 1) * k_syms];
        let s: f64 = row_c.iter().sum();
        let emp_row = &mut emp[i * k_syms..(i + 1) * k_syms];
        let neff_i = if s > 1e-12 {
            let inv_s = 1.0 / s;
            let mut ent = 0.0f64;
            for a in 0..k_syms {
                let p = row_c[a] * inv_s;
                emp_row[a] = p;
                if p > 1e-15 {
                    ent -= p * p.ln();
                }
            }
            ent.exp().max(1.0)
        } else {
            for a in 0..k_syms {
                emp_row[a] = f64::from(bg[a]);
            }
            1.0
        };
        neff_sum += if s > 1e-12 { neff_i } else { 0.0 };

        let tau = if beta <= 0.0 {
            0.0
        } else if s <= 1e-12 {
            1.0
        } else {
            beta / ((neff_i - 1.0).max(0.0) + beta)
        };

        let p_out = &mut probs[i * k_syms..(i + 1) * k_syms];
        let lo_out = &mut log_odds[i * k_syms..(i + 1) * k_syms];
        let mut p_sum = 0.0f64;
        let mut tmp_p = [0.0f64; 32];
        let use_stack = k_syms <= 32;
        let mut heap_p = if use_stack {
            Vec::new()
        } else {
            vec![0.0f64; k_syms]
        };
        let p_buf: &mut [f64] = if use_stack {
            &mut tmp_p[..k_syms]
        } else {
            &mut heap_p[..]
        };

        for a in 0..k_syms {
            let mut q_a = 0.0f64;
            for b in 0..k_syms {
                q_a += emp_row[b] * f64::from(cond[b * k_syms + a]);
            }
            let blended = ((1.0 - tau) * emp_row[a] + tau * q_a).max(1e-9);
            p_buf[a] = blended;
            p_sum += blended;
        }
        let inv_p = 1.0 / p_sum.max(1e-15);
        for a in 0..k_syms {
            let pa = p_buf[a] * inv_p;
            let bga = f64::from(bg[a]).max(1e-9);
            p_out[a] = pa as f32;
            lo_out[a] = (pa / bga).ln() as f32;
        }

        let r_del = (col_del[i] / denom_w).clamp(0.0, 1.0);
        let r_ins = (col_ins[i] / denom_w).clamp(0.0, 1.0);
        gap_open_del[i] = (g0 * (1.0 - 0.70 * r_del)).round().clamp(g_min, 127.0) as i8;
        gap_open_ins[i] = (g0 * (1.0 - 0.70 * r_ins)).round().clamp(g_min, 127.0) as i8;
    }

    if apply_comp_bias && l_prof >= 16 {
        let radius = 20usize;
        let max_shift = (1.5 * lambda.max(0.1)) as f32;
        let mut prefix = vec![0.0f64; (l_prof + 1) * k_syms];
        for i in 0..l_prof {
            let prev = i * k_syms;
            let next = (i + 1) * k_syms;
            for a in 0..k_syms {
                prefix[next + a] = prefix[prev + a] + emp[prev + a];
            }
        }
        for i in 0..l_prof {
            let w_lo = i.saturating_sub(radius);
            let w_hi = (i + radius + 1).min(l_prof);
            let inv_w = 1.0 / ((w_hi - w_lo) as f64);
            let lo_row = &mut log_odds[i * k_syms..(i + 1) * k_syms];
            for a in 0..k_syms {
                let win_c = (prefix[w_hi * k_syms + a] - prefix[w_lo * k_syms + a]) * inv_w;
                let bga = f64::from(bg[a]).max(1e-9);
                let ratio = (0.5 * bga + 0.5 * win_c) / bga;
                let shift = (ratio.ln() as f32).clamp(-max_shift, max_shift);
                lo_row[a] -= shift;
            }
        }
    }

    let mean_neff = (neff_sum / (l_prof as f64)).max(1.0) as f32;
    BuiltProfile {
        len: l_prof,
        neff: mean_neff,
        probs,
        log_odds,
        gap_open_del,
        gap_open_ins,
    }
}

fn pack_built_profiles(n_syms: usize, profiles: Vec<BuiltProfile>) -> BlProfilesBuildResult {
    let n_prof = profiles.len();
    if n_prof == 0 {
        return BlProfilesBuildResult::empty(0, n_syms);
    }
    let mut offsets = Vec::with_capacity(n_prof);
    let mut lengths = Vec::with_capacity(n_prof);
    let mut neff = Vec::with_capacity(n_prof);
    let mut cur = 0usize;
    for p in &profiles {
        offsets.push(cur as i32);
        lengths.push(p.len as i32);
        neff.push(p.neff);
        cur += p.len;
    }
    let mut probs = Vec::with_capacity(cur * n_syms);
    let mut log_odds = Vec::with_capacity(cur * n_syms);
    let mut gap_del = Vec::with_capacity(cur);
    let mut gap_ins = Vec::with_capacity(cur);
    for p in profiles {
        probs.extend_from_slice(&p.probs);
        log_odds.extend_from_slice(&p.log_odds);
        gap_del.extend_from_slice(&p.gap_open_del);
        gap_ins.extend_from_slice(&p.gap_open_ins);
    }
    BlProfilesBuildResult {
        n_profiles: n_prof,
        total_len: cur,
        n_syms,
        probs: BlBuf::from_vec(probs),
        log_odds: BlBuf::from_vec(log_odds),
        gap_open_del: BlBuf::from_vec(gap_del),
        gap_open_ins: BlBuf::from_vec(gap_ins),
        neff: BlBuf::from_vec(neff),
        offsets: BlBuf::from_vec(offsets),
        lengths: BlBuf::from_vec(lengths),
    }
}

// 1. MSA & Pairwise-Alignment Profile Builders ------------------------------------------------------------------------

fn build_single_msa_profile(
    seqs: &BlSeqsView,
    seq_start: usize,
    seq_end: usize,
    k_syms: usize,
    msa_mapper: &SimdAsciiLut,
    bg: &[f32],
    cond: &[f32],
    lambda: f64,
    base_gap_open: i32,
    pseudocount_beta: f64,
    min_col_occ: f64,
    use_henikoff: bool,
    apply_comp_bias: bool,
    enc_buf: &mut Vec<u8>,
) -> BuiltProfile {
    let n_seq = seq_end.saturating_sub(seq_start);
    if n_seq == 0 || k_syms == 0 {
        return regularize_profile_columns(
            0,
            k_syms,
            &[],
            &[],
            &[],
            0.0,
            bg,
            cond,
            lambda,
            base_gap_open,
            pseudocount_beta,
            false,
        );
    }
    let msa_cols = unsafe { seqs.seq_slice(seq_start) }.len();
    if msa_cols == 0 {
        return regularize_profile_columns(
            0,
            k_syms,
            &[],
            &[],
            &[],
            0.0,
            bg,
            cond,
            lambda,
            base_gap_open,
            pseudocount_beta,
            false,
        );
    }

    // Pre-encode all MSA rows once via `SimdAsciiLut` (16-32 B/iter)
    enc_buf.clear();
    enc_buf.resize(n_seq * msa_cols, MSA_GAP_CODE);
    for s_idx in 0..n_seq {
        let row = unsafe { seqs.seq_slice(seq_start + s_idx) };
        let take = row.len().min(msa_cols);
        let dst = &mut enc_buf[s_idx * msa_cols..s_idx * msa_cols + take];
        msa_mapper.map_slice(&row[..take], dst);
    }

    let mut seq_weights = vec![1.0f64; n_seq];
    if use_henikoff && n_seq > 1 {
        seq_weights.fill(0.0);
        let mut counts = vec![0u32; k_syms];
        let mut n_active_cols = 0usize;
        for col in 0..msa_cols {
            counts.fill(0);
            let mut r_types = 0usize;
            for s_idx in 0..n_seq {
                let code = enc_buf[s_idx * msa_cols + col] as usize;
                if code < k_syms {
                    if counts[code] == 0 {
                        r_types += 1;
                    }
                    counts[code] += 1;
                }
            }
            if r_types > 0 {
                n_active_cols += 1;
                let r_f = r_types as f64;
                for s_idx in 0..n_seq {
                    let code = enc_buf[s_idx * msa_cols + col] as usize;
                    if code < k_syms {
                        seq_weights[s_idx] += 1.0 / (r_f * f64::from(counts[code]));
                    }
                }
            }
        }
        if n_active_cols > 0 {
            let sum_w: f64 = seq_weights.iter().sum();
            if sum_w > 1e-12 {
                let scale = (n_seq as f64) / sum_w;
                for w in &mut seq_weights {
                    *w *= scale;
                }
            } else {
                seq_weights.fill(1.0);
            }
        } else {
            seq_weights.fill(1.0);
        }
    }

    let tot_w: f64 = seq_weights.iter().sum();
    let mut keep_cols = Vec::with_capacity(msa_cols);
    for col in 0..msa_cols {
        let mut occ_w = 0.0f64;
        for (s_idx, &w) in seq_weights.iter().enumerate() {
            if (enc_buf[s_idx * msa_cols + col] as usize) < k_syms {
                occ_w += w;
            }
        }
        if occ_w >= min_col_occ * tot_w && occ_w > 0.0 {
            keep_cols.push(col);
        }
    }

    let l_prof = keep_cols.len();
    let mut col_counts = vec![0.0f64; l_prof * k_syms];
    let mut col_del = vec![0.0f64; l_prof];
    let mut col_ins = vec![0.0f64; l_prof];

    for (s_idx, &w) in seq_weights.iter().enumerate() {
        let row_codes = &enc_buf[s_idx * msa_cols..(s_idx + 1) * msa_cols];
        let mut prev_match_col = 0usize;
        for (m_idx, &col) in keep_cols.iter().enumerate() {
            if m_idx > 0 {
                let mut had_ins = false;
                for &code in &row_codes[(prev_match_col + 1)..col] {
                    if (code as usize) < k_syms {
                        had_ins = true;
                        break;
                    }
                }
                if had_ins {
                    col_ins[m_idx - 1] += w;
                }
            }
            prev_match_col = col;

            let code = row_codes[col];
            if (code as usize) < k_syms {
                col_counts[m_idx * k_syms + (code as usize)] += w;
            } else if code == MSA_GAP_CODE {
                col_del[m_idx] += w;
            }
        }
    }

    regularize_profile_columns(
        l_prof,
        k_syms,
        &col_counts,
        &col_del,
        &col_ins,
        tot_w,
        bg,
        cond,
        lambda,
        base_gap_open,
        pseudocount_beta,
        apply_comp_bias,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_profile_from_msas(
    seqs: BlSeqsView,
    n_msas: usize,
    msa_indptr_ptr: *const i32,
    n_syms: usize,
    sym_lut_ptr: *const u8,
    bg_ptr: *const f32,
    cond_ptr: *const f32,
    lambda: f64,
    base_gap_open: i32,
    pseudocount_beta: f64,
    min_col_occupancy: f64,
    use_henikoff: u8,
    apply_comp_bias: u8,
    out: *mut BlProfilesBuildResult,
) {
    if out.is_null() {
        return;
    }
    if n_msas == 0 || n_syms == 0 || msa_indptr_ptr.is_null() || sym_lut_ptr.is_null() {
        unsafe {
            *out = BlProfilesBuildResult::empty(n_msas, n_syms);
        }
        return;
    }
    let indptr = unsafe { slice_or_empty(msa_indptr_ptr, n_msas + 1) };
    let sym_lut = unsafe { &*(sym_lut_ptr as *const [u8; 256]) };
    let bg = unsafe { slice_or_empty(bg_ptr, n_syms) };
    let cond = unsafe { slice_or_empty(cond_ptr, n_syms * n_syms) };

    let mut msa_lut = *sym_lut;
    if (msa_lut[b'-' as usize] as usize) >= n_syms {
        msa_lut[b'-' as usize] = MSA_GAP_CODE;
    }
    if (msa_lut[b'.' as usize] as usize) >= n_syms {
        msa_lut[b'.' as usize] = MSA_GAP_CODE;
    }
    let msa_mapper = SimdAsciiLut::new(&msa_lut);

    let built: Vec<BuiltProfile> = parallel_map_init(n_msas, Vec::<u8>::new, |enc_buf, m| {
        let s0 = (indptr[m].max(0) as usize).min(seqs.n_seqs);
        let s1 = (indptr[m + 1].max(0) as usize).min(seqs.n_seqs);
        build_single_msa_profile(
            &seqs,
            s0,
            s1,
            n_syms,
            &msa_mapper,
            bg,
            cond,
            lambda,
            base_gap_open,
            pseudocount_beta,
            min_col_occupancy,
            use_henikoff != 0,
            apply_comp_bias != 0,
            enc_buf,
        )
    });
    unsafe {
        *out = pack_built_profiles(n_syms, built);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_profile_from_alignments(
    queries: BlSeqsView,
    targets: BlSeqsView,
    n_aln: usize,
    q_idx_ptr: *const u32,
    t_idx_ptr: *const u32,
    q_starts_ptr: *const i32,
    q_ends_ptr: *const i32,
    q_strands_ptr: *const i8,
    t_starts_ptr: *const i32,
    t_ends_ptr: *const i32,
    cigar_ops_ptr: *const u32,
    cigar_ops_len: usize,
    cigar_offs_ptr: *const i32,
    cigar_lens_ptr: *const i32,
    n_syms: usize,
    sym_lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    bg_ptr: *const f32,
    cond_ptr: *const f32,
    lambda: f64,
    base_gap_open: i32,
    pseudocount_beta: f64,
    apply_comp_bias: u8,
    out: *mut BlProfilesBuildResult,
) {
    if out.is_null() {
        return;
    }
    let n_q = queries.n_seqs;
    if n_q == 0 || n_syms == 0 || sym_lut_ptr.is_null() {
        unsafe {
            *out = BlProfilesBuildResult::empty(n_q, n_syms);
        }
        return;
    }
    let sym_lut = unsafe { &*(sym_lut_ptr as *const [u8; 256]) };
    let has_comp = !comp_lut_ptr.is_null();
    let comp_lut: &[u8; 256] = if has_comp {
        unsafe { &*(comp_lut_ptr as *const [u8; 256]) }
    } else {
        sym_lut
    };
    let fwd_mapper = SimdAsciiLut::new(sym_lut);
    let mut comp_sym_raw = [255u8; 256];
    for b in 0..256 {
        comp_sym_raw[b] = sym_lut[comp_lut[b] as usize];
    }
    let comp_mapper = SimdAsciiLut::new(&comp_sym_raw);

    let bg = unsafe { slice_or_empty(bg_ptr, n_syms) };
    let cond = unsafe { slice_or_empty(cond_ptr, n_syms * n_syms) };

    let q_idx = unsafe { slice_or_empty(q_idx_ptr, n_aln) };
    let t_idx = unsafe { slice_or_empty(t_idx_ptr, n_aln) };
    let q_starts = unsafe { slice_or_empty(q_starts_ptr, n_aln) };
    let q_ends = unsafe { slice_or_empty(q_ends_ptr, n_aln) };
    let q_strands = unsafe { slice_or_empty(q_strands_ptr, n_aln) };
    let t_starts = unsafe { slice_or_empty(t_starts_ptr, n_aln) };
    let t_ends = unsafe { slice_or_empty(t_ends_ptr, n_aln) };
    let c_ops = unsafe { slice_or_empty(cigar_ops_ptr, cigar_ops_len) };
    let c_offs = unsafe { slice_or_empty(cigar_offs_ptr, n_aln) };
    let c_lens = unsafe { slice_or_empty(cigar_lens_ptr, n_aln) };

    let mut deg = vec![0usize; n_q];
    for &qi in q_idx {
        if (qi as usize) < n_q {
            deg[qi as usize] += 1;
        }
    }
    let mut indptr = vec![0usize; n_q + 1];
    for q in 0..n_q {
        indptr[q + 1] = indptr[q] + deg[q];
    }
    let mut aln_ids = vec![0usize; indptr[n_q]];
    let mut heads = indptr[..n_q].to_vec();
    for (a_i, &qi) in q_idx.iter().enumerate() {
        let qu = qi as usize;
        if qu < n_q {
            let pos = heads[qu];
            aln_ids[pos] = a_i;
            heads[qu] = pos + 1;
        }
    }

    let built: Vec<BuiltProfile> = parallel_map_init(
        n_q,
        || (Vec::<u8>::new(), Vec::<u8>::new()),
        |(q_codes, t_codes), q| {
            let q_seq = unsafe { queries.seq_slice_checked(q) }.unwrap_or(&[]);
            let l_q = q_seq.len();
            if l_q == 0 {
                return BuiltProfile {
                    len: 0,
                    neff: 0.0,
                    probs: Vec::new(),
                    log_odds: Vec::new(),
                    gap_open_del: Vec::new(),
                    gap_open_ins: Vec::new(),
                };
            }
            q_codes.resize(l_q, 255);
            fwd_mapper.map_slice(q_seq, &mut q_codes[..l_q]);

            let mut col_counts = vec![0.0f64; l_q * n_syms];
            let mut col_del = vec![0.0f64; l_q];
            let mut col_ins = vec![0.0f64; l_q];

            for (pos, &code) in q_codes[..l_q].iter().enumerate() {
                if (code as usize) < n_syms {
                    col_counts[pos * n_syms + (code as usize)] += 1.0;
                }
            }
            let mut tot_w = 1.0f64;

            for &a_i in &aln_ids[indptr[q]..indptr[q + 1]] {
                let tu = t_idx[a_i] as usize;
                let Some(raw_t) = (unsafe { targets.seq_slice_checked(tu) }) else {
                    continue;
                };
                let ts = t_starts[a_i].max(0) as usize;
                let te = (t_ends[a_i].max(0) as usize).min(raw_t.len());
                let qs = q_starts[a_i].max(0) as usize;
                let qe = (q_ends[a_i].max(0) as usize).min(l_q);
                if te <= ts || qe <= qs {
                    continue;
                }
                let t_slice = &raw_t[ts..te];
                let t_span = t_slice.len();
                let q_rev = q_strands[a_i] < 0 && has_comp;

                let Some(ops) = cigar_span(c_ops, c_offs, c_lens, a_i) else {
                    continue;
                };
                if ops.is_empty() {
                    continue;
                }

                t_codes.resize(t_span, 255);
                if q_rev {
                    comp_mapper.map_slice(t_slice, &mut t_codes[..t_span]);
                } else {
                    fwd_mapper.map_slice(t_slice, &mut t_codes[..t_span]);
                }

                let mut n_eq = 0usize;
                let mut n_al = 0usize;
                let mut q_cur = 0usize;
                let mut tp0 = 0usize;
                let q_span = qe - qs;
                for &word in ops {
                    let op = step_op(word);
                    let ln = step_len_usize(word);
                    match op {
                        OP_M | OP_EQ | OP_X => {
                            let steps = ln
                                .min(q_span.saturating_sub(q_cur))
                                .min(t_span.saturating_sub(tp0));
                            n_al += steps;
                            for k in 0..steps {
                                let q_pos = if q_rev {
                                    qe - 1 - (q_cur + k)
                                } else {
                                    qs + q_cur + k
                                };
                                if q_codes[q_pos] == t_codes[tp0 + k] {
                                    n_eq += 1;
                                }
                            }
                            q_cur += ln;
                            tp0 += ln;
                        }
                        OP_I | OP_S => q_cur += ln,
                        OP_D | OP_N => tp0 += ln,
                        _ => {}
                    }
                }
                if n_al == 0 {
                    continue;
                }
                let pident = (n_eq as f64) / (n_al as f64);
                if pident >= 0.999 && tu == q && queries.seqs == targets.seqs {
                    continue;
                }
                let w = 1.0 - 0.5 * pident.powi(4);
                tot_w += w;

                let mut qc = 0usize;
                let mut tp = 0usize;
                for &word in ops {
                    let op = step_op(word);
                    let ln = step_len_usize(word);
                    match op {
                        OP_M | OP_EQ | OP_X => {
                            let steps = ln
                                .min(q_span.saturating_sub(qc))
                                .min(t_span.saturating_sub(tp));
                            for k in 0..steps {
                                let q_pos = if q_rev {
                                    qe - 1 - (qc + k)
                                } else {
                                    qs + qc + k
                                };
                                let code = t_codes[tp + k] as usize;
                                if code < n_syms {
                                    col_counts[q_pos * n_syms + code] += w;
                                }
                            }
                            qc += ln;
                            tp += ln;
                        }
                        OP_I => {
                            let steps = ln.min(q_span.saturating_sub(qc));
                            for k in 0..steps {
                                let q_pos = if q_rev {
                                    qe - 1 - (qc + k)
                                } else {
                                    qs + qc + k
                                };
                                col_del[q_pos] += w;
                            }
                            qc += ln;
                        }
                        OP_D | OP_N => {
                            let anchor_q = if q_rev {
                                qe.saturating_sub(qc).min(l_q - 1)
                            } else {
                                (qs + qc).saturating_sub(1).min(l_q - 1)
                            };
                            col_ins[anchor_q] += w;
                            tp += ln;
                        }
                        OP_S => qc += ln,
                        _ => {}
                    }
                }
            }

            regularize_profile_columns(
                l_q,
                n_syms,
                &col_counts,
                &col_del,
                &col_ins,
                tot_w,
                bg,
                cond,
                lambda,
                base_gap_open,
                pseudocount_beta,
                apply_comp_bias != 0,
            )
        },
    );
    unsafe {
        *out = pack_built_profiles(n_syms, built);
    }
}
