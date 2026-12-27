//! Parallel 1-pass sequence clustering prefilters, candidate CSR assembly, and fused
//! CD-HIT / Linclust greedy alignment clustering (`bl_align_greedy_cluster`).

pub mod matrix;
pub use matrix::*;

use block_aligner::scores::AAMatrix;

use crate::graph::cluster::BlGreedyClustersResult;
use crate::seq::align::pairwise::{AlignScratch, align_one_pair, build_aa_matrix};
use crate::soa::buf::{BlBuf, BlPairsResult, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, num_threads, parallel_for, parallel_map_chunks};
use crate::soa::simd::{ExactMatchLut, reverse_complement_into};

pub(super) const COV_BIDIRECTIONAL: i32 = 0;
pub(super) const COV_SHORTER: i32 = 1;
pub(super) const COV_LONGER: i32 = 2;
pub(super) const COV_UNIDIRECTIONAL: i32 = 3;

pub(super) const SEED_CONTAINMENT: i32 = 1;
pub(super) const SEED_JACCARD: i32 = 2;
pub(super) const SEED_UNGAPPED_SCORE: i32 = 3;

pub(super) const ALN_IDENTITY: i32 = 0;
pub(super) const ALN_BITSCORE: i32 = 1;
pub(super) const ALN_NORMALIZED_SCORE: i32 = 3;

const EDGE_MAX_WEIGHT: i64 = (1i64 << 31) - 1;

#[inline(always)]
pub(super) fn length_coverage_passes(
    len_u: i32,
    len_v: i32,
    min_coverage: f64,
    cov_mode: i32,
) -> bool {
    if min_coverage <= 0.0 {
        return true;
    }
    if len_u <= 0 || len_v <= 0 {
        return false;
    }
    if cov_mode == COV_SHORTER || cov_mode == COV_UNIDIRECTIONAL {
        return true;
    }
    let (short_len, long_len) = if len_u < len_v {
        (len_u, len_v)
    } else {
        (len_v, len_u)
    };
    (f64::from(short_len) / f64::from(long_len)) >= min_coverage
}

#[inline(always)]
fn aligned_coverage_passes(
    q_span: i32,
    t_span: i32,
    len_q: i32,
    len_t: i32,
    min_coverage: f64,
    cov_mode: i32,
) -> bool {
    if min_coverage <= 0.0 {
        return true;
    }
    if len_q <= 0 || len_t <= 0 {
        return false;
    }
    let cov_q = f64::from(q_span) / f64::from(len_q);
    let cov_t = f64::from(t_span) / f64::from(len_t);
    let eff = match cov_mode {
        COV_BIDIRECTIONAL => cov_q.min(cov_t),
        COV_SHORTER => {
            if len_q <= len_t {
                cov_q
            } else {
                cov_t
            }
        }
        COV_LONGER => {
            if len_q >= len_t {
                cov_q
            } else {
                cov_t
            }
        }
        _ => cov_q.max(cov_t),
    };
    eff >= min_coverage
}

#[inline(always)]
fn pack_undirected_edge_type(weight: f64, weight_scale: f64) -> u32 {
    let scaled = ((weight * weight_scale + 0.5).floor() as i64).clamp(1, EDGE_MAX_WEIGHT);
    (scaled as u32) << 1
}

fn merge_coo_chunks(vecs: Vec<Vec<(u32, u32, u32)>>, out: *mut BlPairsResult) {
    let total: usize = vecs.iter().map(Vec::len).sum();
    if total == 0 {
        unsafe { *out = BlPairsResult::empty::<u32, u32>() };
        return;
    }
    let mut sources = Vec::with_capacity(total);
    let mut targets = Vec::with_capacity(total);
    let mut edge_types = Vec::with_capacity(total);
    for v in vecs {
        for (su, tv, et) in v {
            sources.push(su);
            targets.push(tv);
            edge_types.push(et);
        }
    }
    unsafe {
        *out = BlPairsResult {
            n_pairs: total,
            first: BlBuf::from_vec(sources),
            second: BlBuf::from_vec(targets),
            values: BlBuf::from_vec(edge_types),
        };
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_filter_sketch_edges(
    m: usize,
    u_ptr: *const u32,
    v_ptr: *const u32,
    sims_ptr: *const f64,
    n_seqs: usize,
    seq_lengths_ptr: *const i32,
    min_coverage: f64,
    cov_mode: i32,
    weight_scale: f64,
    pack_weights: u8,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    if m == 0 || n_seqs == 0 || u_ptr.is_null() || v_ptr.is_null() || seq_lengths_ptr.is_null() {
        unsafe { *out = BlPairsResult::empty::<u32, u32>() };
        return;
    }
    let u_idx = unsafe { slice_or_empty(u_ptr, m) };
    let v_idx = unsafe { slice_or_empty(v_ptr, m) };
    let sims = unsafe { slice_or_empty(sims_ptr, if pack_weights != 0 { m } else { 0 }) };
    let seq_lens = unsafe { slice_or_empty(seq_lengths_ptr, n_seqs) };
    let do_pack = pack_weights != 0;

    let chunks = parallel_map_chunks(m, 1024, |s, e| {
        let mut local: Vec<(u32, u32, u32)> = Vec::new();
        for i in s..e {
            let u = u_idx[i] as usize;
            let v = v_idx[i] as usize;
            if u == v || u >= n_seqs || v >= n_seqs {
                continue;
            }
            if do_pack && sims[i] <= 0.0 {
                continue;
            }
            if length_coverage_passes(seq_lens[u], seq_lens[v], min_coverage, cov_mode) {
                let et = if do_pack {
                    pack_undirected_edge_type(sims[i], weight_scale)
                } else {
                    1u32
                };
                local.push((u as u32, v as u32, et));
            }
        }
        local
    });

    merge_coo_chunks(chunks, out);
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_filter_seed_anchors(
    n_anchors: usize,
    q_ptr: *const u32,
    t_ptr: *const u32,
    scores_ptr: *const u32,
    n_seqs: usize,
    seed_counts_ptr: *const i32,
    seq_lengths_ptr: *const i32,
    metric_id: i32,
    min_shared_seeds: i32,
    min_similarity: f64,
    min_coverage: f64,
    cov_mode: i32,
    weight_scale: f64,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    if n_anchors == 0
        || n_seqs == 0
        || q_ptr.is_null()
        || t_ptr.is_null()
        || scores_ptr.is_null()
        || seed_counts_ptr.is_null()
        || seq_lengths_ptr.is_null()
    {
        unsafe { *out = BlPairsResult::empty::<u32, u32>() };
        return;
    }
    let q_idx = unsafe { slice_or_empty(q_ptr, n_anchors) };
    let t_idx = unsafe { slice_or_empty(t_ptr, n_anchors) };
    let scores = unsafe { slice_or_empty(scores_ptr, n_anchors) };
    let seed_counts = unsafe { slice_or_empty(seed_counts_ptr, n_seqs) };
    let seq_lens = unsafe { slice_or_empty(seq_lengths_ptr, n_seqs) };

    let chunks = parallel_map_chunks(n_anchors, 1024, |s, e| {
        let mut local: Vec<(u32, u32, u32)> = Vec::new();
        for i in s..e {
            let u = q_idx[i] as usize;
            let v = t_idx[i] as usize;
            if u == v || u >= n_seqs || v >= n_seqs {
                continue;
            }
            let sc = i64::from(scores[i]);
            if metric_id != SEED_UNGAPPED_SCORE && sc < i64::from(min_shared_seeds) {
                continue;
            }
            if !length_coverage_passes(seq_lens[u], seq_lens[v], min_coverage, cov_mode) {
                continue;
            }
            let su = i64::from(seed_counts[u]);
            let sv = i64::from(seed_counts[v]);
            let sim = if metric_id == SEED_CONTAINMENT {
                let min_s = su.min(sv);
                if min_s > 0 {
                    ((sc as f64) / (min_s as f64)).min(1.0)
                } else {
                    0.0
                }
            } else if metric_id == SEED_JACCARD {
                let denom = su + sv - sc;
                if denom > 0 {
                    ((sc as f64) / (denom as f64)).min(1.0)
                } else {
                    0.0
                }
            } else {
                sc as f64
            };
            if sim >= min_similarity && sim > 0.0 {
                local.push((
                    u as u32,
                    v as u32,
                    pack_undirected_edge_type(sim, weight_scale),
                ));
            }
        }
        local
    });

    merge_coo_chunks(chunks, out);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_upper_triangle_pairs(
    n_seqs: usize,
    seq_lengths_ptr: *const i32,
    min_coverage: f64,
    cov_mode: i32,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    if n_seqs <= 1 || seq_lengths_ptr.is_null() {
        unsafe { *out = BlPairsResult::empty::<u32, f64>() };
        return;
    }
    let seq_lens = unsafe { slice_or_empty(seq_lengths_ptr, n_seqs) };
    let vecs = parallel_map_chunks(n_seqs, 8, |us, ue| {
        let mut lu_vec: Vec<u32> = Vec::new();
        let mut lv_vec: Vec<u32> = Vec::new();
        for (u, &lu) in seq_lens.iter().enumerate().take(ue).skip(us) {
            for (v, &lv) in seq_lens.iter().enumerate().skip(u + 1) {
                if length_coverage_passes(lu, lv, min_coverage, cov_mode) {
                    lu_vec.push(u as u32);
                    lv_vec.push(v as u32);
                }
            }
        }
        (lu_vec, lv_vec)
    });
    let total: usize = vecs.iter().map(|(a, _)| a.len()).sum();
    let mut out_u = Vec::with_capacity(total);
    let mut out_v = Vec::with_capacity(total);
    for (a, b) in vecs {
        out_u.extend_from_slice(&a);
        out_v.extend_from_slice(&b);
    }
    unsafe {
        *out = BlPairsResult {
            n_pairs: total,
            first: BlBuf::from_vec(out_u),
            second: BlBuf::from_vec(out_v),
            values: BlBuf::empty::<f64>(),
        };
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn eval_alignment_edge(
    sc: i32,
    m: i32,
    mm: i32,
    g: i32,
    q_span: i32,
    t_span: i32,
    len_u: i32,
    len_v: i32,
    self_u: i32,
    self_v: i32,
    lambda_: f64,
    ln_k: f64,
    metric_id: i32,
    min_identity: f64,
    min_coverage: f64,
    cov_mode: i32,
    min_score: i32,
    min_bitscore: f64,
) -> Option<f64> {
    if sc < min_score {
        return None;
    }
    let need_bs = metric_id == ALN_BITSCORE || min_bitscore > 0.0;
    let bs = if need_bs {
        if sc > 0 {
            f64::from(
                (((lambda_ * f64::from(sc) - ln_k) / core::f64::consts::LN_2) as f32).max(0.0),
            )
        } else {
            0.0
        }
    } else {
        0.0
    };
    if bs < min_bitscore {
        return None;
    }
    let tot = m + mm + g;
    if tot <= 0 {
        return None;
    }
    let ident = f64::from(m) / f64::from(tot);
    if ident < min_identity {
        return None;
    }
    if !aligned_coverage_passes(q_span, t_span, len_u, len_v, min_coverage, cov_mode) {
        return None;
    }
    let w = if metric_id == ALN_IDENTITY {
        ident
    } else if metric_id == ALN_BITSCORE {
        bs
    } else if metric_id == ALN_NORMALIZED_SCORE {
        let denom = f64::from(self_u) + f64::from(self_v);
        if denom > 0.0 && sc > 0 {
            ((2.0 * f64::from(sc)) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        f64::from(sc)
    };
    if w > 0.0 { Some(w) } else { None }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_filter_alignments(
    n_pairs: usize,
    u_ptr: *const u32,
    v_ptr: *const u32,
    scores_ptr: *const i32,
    matches_ptr: *const i32,
    mismatches_ptr: *const i32,
    gaps_ptr: *const i32,
    q_starts_ptr: *const i32,
    q_ends_ptr: *const i32,
    t_starts_ptr: *const i32,
    t_ends_ptr: *const i32,
    n_seqs: usize,
    seq_lengths_ptr: *const i32,
    self_scores_ptr: *const i32,
    lambda_: f64,
    ln_k: f64,
    metric_id: i32,
    min_identity: f64,
    min_coverage: f64,
    cov_mode: i32,
    min_score: i32,
    min_bitscore: f64,
    weight_scale: f64,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    if n_pairs == 0
        || n_seqs == 0
        || u_ptr.is_null()
        || v_ptr.is_null()
        || scores_ptr.is_null()
        || matches_ptr.is_null()
        || mismatches_ptr.is_null()
        || gaps_ptr.is_null()
        || q_starts_ptr.is_null()
        || q_ends_ptr.is_null()
        || t_starts_ptr.is_null()
        || t_ends_ptr.is_null()
        || seq_lengths_ptr.is_null()
    {
        unsafe { *out = BlPairsResult::empty::<u32, u32>() };
        return;
    }
    let u_idx = unsafe { slice_or_empty(u_ptr, n_pairs) };
    let v_idx = unsafe { slice_or_empty(v_ptr, n_pairs) };
    let scores = unsafe { slice_or_empty(scores_ptr, n_pairs) };
    let matches = unsafe { slice_or_empty(matches_ptr, n_pairs) };
    let mismatches = unsafe { slice_or_empty(mismatches_ptr, n_pairs) };
    let gaps = unsafe { slice_or_empty(gaps_ptr, n_pairs) };
    let q_starts = unsafe { slice_or_empty(q_starts_ptr, n_pairs) };
    let q_ends = unsafe { slice_or_empty(q_ends_ptr, n_pairs) };
    let t_starts = unsafe { slice_or_empty(t_starts_ptr, n_pairs) };
    let t_ends = unsafe { slice_or_empty(t_ends_ptr, n_pairs) };
    let seq_lens = unsafe { slice_or_empty(seq_lengths_ptr, n_seqs) };
    let need_self = metric_id == ALN_NORMALIZED_SCORE;
    let self_scores =
        unsafe { slice_or_empty(self_scores_ptr, if need_self { n_seqs } else { 0 }) };

    let chunks = parallel_map_chunks(n_pairs, 1024, |s, e| {
        let mut local: Vec<(u32, u32, u32)> = Vec::new();
        for i in s..e {
            let u = u_idx[i] as usize;
            let v = v_idx[i] as usize;
            if u == v || u >= n_seqs || v >= n_seqs {
                continue;
            }
            let su = if need_self && u < self_scores.len() {
                self_scores[u]
            } else {
                0
            };
            let sv = if need_self && v < self_scores.len() {
                self_scores[v]
            } else {
                0
            };
            if let Some(w) = eval_alignment_edge(
                scores[i],
                matches[i],
                mismatches[i],
                gaps[i],
                q_ends[i] - q_starts[i],
                t_ends[i] - t_starts[i],
                seq_lens[u],
                seq_lens[v],
                su,
                sv,
                lambda_,
                ln_k,
                metric_id,
                min_identity,
                min_coverage,
                cov_mode,
                min_score,
                min_bitscore,
            ) {
                local.push((
                    u as u32,
                    v as u32,
                    pack_undirected_edge_type(w, weight_scale),
                ));
            }
        }
        local
    });

    merge_coo_chunks(chunks, out);
}

#[repr(C)]
pub struct BlCandCsrResult {
    pub n_nodes: usize,
    pub nnz: usize,
    pub indptr: BlBuf,
    pub targets: BlBuf,
    pub offsets: BlBuf,
    pub strands: BlBuf,
}

impl BlCandCsrResult {
    #[inline]
    fn empty(n_nodes: usize) -> Self {
        Self {
            n_nodes,
            nnz: 0,
            indptr: BlBuf::from_vec(vec![0u32; n_nodes + 1]),
            targets: BlBuf::empty::<u32>(),
            offsets: BlBuf::empty::<i32>(),
            strands: BlBuf::empty::<i8>(),
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_candidate_csr(
    n_nodes: usize,
    m: usize,
    u_ptr: *const u32,
    v_ptr: *const u32,
    diag_ptr: *const i32,
    strands_ptr: *const i8,
    seq_lens_ptr: *const i32,
    out: *mut BlCandCsrResult,
) {
    if out.is_null() {
        return;
    }
    if n_nodes == 0 || m == 0 || u_ptr.is_null() || v_ptr.is_null() || diag_ptr.is_null() {
        unsafe { *out = BlCandCsrResult::empty(n_nodes) };
        return;
    }
    let u_idx = unsafe { slice_or_empty(u_ptr, m) };
    let v_idx = unsafe { slice_or_empty(v_ptr, m) };
    let diags = unsafe { slice_or_empty(diag_ptr, m) };
    let in_strands = if strands_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(strands_ptr, m) }
    };
    let seq_lens = if seq_lens_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(seq_lens_ptr, n_nodes) }
    };

    let mut deg = vec![0u32; n_nodes];
    for i in 0..m {
        let u = u_idx[i] as usize;
        let v = v_idx[i] as usize;
        if u < n_nodes && v < n_nodes && u != v {
            deg[u] += 1;
            deg[v] += 1;
        }
    }
    let mut indptr = vec![0u32; n_nodes + 1];
    for u in 0..n_nodes {
        indptr[u + 1] = indptr[u] + deg[u];
    }
    let total = indptr[n_nodes] as usize;
    let mut targets = vec![0u32; total];
    let mut offsets = vec![0i32; total];
    let mut strands = vec![1i8; total];
    let mut heads = indptr[..n_nodes].to_vec();

    for i in 0..m {
        let u = u_idx[i] as usize;
        let v = v_idx[i] as usize;
        if u < n_nodes && v < n_nodes && u != v {
            let d_uv = diags[i];
            let st = if i < in_strands.len() && in_strands[i] < 0 {
                -1i8
            } else {
                1i8
            };
            let d_vu = if st < 0 {
                let l_u = seq_lens.get(u).copied().unwrap_or(0);
                let l_v = seq_lens.get(v).copied().unwrap_or(0);
                d_uv.wrapping_add(l_v).wrapping_sub(l_u)
            } else {
                d_uv.wrapping_neg()
            };
            let pu = heads[u] as usize;
            let pv = heads[v] as usize;
            targets[pu] = v as u32;
            offsets[pu] = d_uv;
            strands[pu] = st;
            heads[u] += 1;
            targets[pv] = u as u32;
            offsets[pv] = d_vu;
            strands[pv] = st;
            heads[v] += 1;
        }
    }

    unsafe {
        *out = BlCandCsrResult {
            n_nodes,
            nnz: total,
            indptr: BlBuf::from_vec(indptr),
            targets: BlBuf::from_vec(targets),
            offsets: BlBuf::from_vec(offsets),
            strands: BlBuf::from_vec(strands),
        };
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_greedy_candidate(
    seq_u: &[u8],
    rc_u: Option<&[u8]>,
    seq_v: &[u8],
    self_u: i32,
    self_v: i32,
    diag_off: i32,
    cand_strand: i8,
    is_seeded: bool,
    aa_mat: &AAMatrix,
    lut: &[i8; 65536],
    em: &ExactMatchLut,
    gap_open: i32,
    gap_extend: i32,
    k: i32,
    block_size: i32,
    z_drop: i32,
    mode_id: i32,
    lambda_: f64,
    ln_k: f64,
    metric_id: i32,
    min_identity: f64,
    min_coverage: f64,
    cov_mode: i32,
    min_score: i32,
    min_bitscore: f64,
    dummy_cigar: &mut Vec<u32>,
    sc: &mut AlignScratch,
) -> bool {
    let q_primary = if is_seeded && cand_strand < 0 {
        rc_u.unwrap_or(seq_u)
    } else {
        seq_u
    };
    let mut res = align_one_pair(
        q_primary,
        seq_v,
        aa_mat,
        lut,
        em,
        gap_open,
        gap_extend,
        k,
        block_size,
        z_drop,
        is_seeded,
        diag_off,
        mode_id,
        false,
        dummy_cigar,
        sc,
    );
    if !is_seeded
        && let Some(rc_bytes) = rc_u
        && !rc_bytes.is_empty()
        && !seq_v.is_empty()
    {
        let r_rc = align_one_pair(
            rc_bytes,
            seq_v,
            aa_mat,
            lut,
            em,
            gap_open,
            gap_extend,
            k,
            block_size,
            z_drop,
            false,
            0,
            mode_id,
            false,
            dummy_cigar,
            sc,
        );
        if r_rc.score > res.score {
            res = r_rc;
        }
    }

    eval_alignment_edge(
        res.score,
        res.matches,
        res.mismatches,
        res.gaps,
        res.qe - res.qs,
        res.te - res.ts,
        seq_u.len() as i32,
        seq_v.len() as i32,
        self_u,
        self_v,
        lambda_,
        ln_k,
        metric_id,
        min_identity,
        min_coverage,
        cov_mode,
        min_score,
        min_bitscore,
    )
    .is_some()
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_align_greedy_cluster(
    seqs: BlSeqsView,
    has_prefilter: u8,
    use_seeded_guide: u8,
    cand_indptr_ptr: *const u32,
    cand_nnz: usize,
    cand_targets_ptr: *const u32,
    cand_offsets_ptr: *const i32,
    cand_strands_ptr: *const i8,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    gap_open: i32,
    gap_extend: i32,
    k: i32,
    block_size: i32,
    z_drop: i32,
    mode_id: i32,
    both_strands: u8,
    lambda_: f64,
    ln_k: f64,
    metric_id: i32,
    min_identity: f64,
    min_coverage: f64,
    cov_mode: i32,
    min_score: i32,
    min_bitscore: f64,
    out: *mut BlGreedyClustersResult,
) {
    if out.is_null() {
        return;
    }
    let n = seqs.n_seqs;
    if n == 0 || lut_ptr.is_null() || comp_lut_ptr.is_null() {
        unsafe { *out = BlGreedyClustersResult::empty() };
        return;
    }
    let seq_lens = unsafe { slice_or_empty(seqs.lengths, n) };
    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let aa_mat = build_aa_matrix(lut);
    let em = ExactMatchLut::from_lut(lut);
    let self_scores: Vec<i32> = if metric_id == ALN_NORMALIZED_SCORE {
        let mut diag_lut = [0i32; 256];
        for b in 0..256 {
            diag_lut[b] = i32::from(lut[b * 256 + b]);
        }
        let mut ss = vec![0i32; n];
        for (i, slot) in ss.iter_mut().enumerate() {
            let sl = unsafe { seqs.seq_slice(i) };
            *slot = sl
                .iter()
                .fold(0i32, |acc, &b| acc.saturating_add(diag_lut[b as usize]));
        }
        ss
    } else {
        Vec::new()
    };
    let prefiltered = has_prefilter != 0;
    let is_seeded = prefiltered && use_seeded_guide != 0;
    let check_both = !is_seeded && both_strands != 0;

    let cand_indptr =
        unsafe { slice_or_empty(cand_indptr_ptr, if prefiltered { n + 1 } else { 0 }) };
    let cand_targets =
        unsafe { slice_or_empty(cand_targets_ptr, if prefiltered { cand_nnz } else { 0 }) };
    let cand_offsets =
        unsafe { slice_or_empty(cand_offsets_ptr, if prefiltered { cand_nnz } else { 0 }) };
    let cand_strands = if prefiltered && !cand_strands_ptr.is_null() {
        unsafe { slice_or_empty(cand_strands_ptr, cand_nnz) }
    } else {
        &[]
    };

    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        let la = seq_lens[a as usize].max(0);
        let lb = seq_lens[b as usize].max(0);
        lb.cmp(&la).then_with(|| a.cmp(&b))
    });

    let mut assigned = vec![0u8; n];
    let mut reps: Vec<i32> = Vec::with_capacity(n);
    let mut members: Vec<i32> = Vec::with_capacity(n);
    let mut offsets: Vec<i32> = Vec::with_capacity(n);
    let mut lengths: Vec<i32> = Vec::with_capacity(n);

    let mut cand_v: Vec<u32> = Vec::new();
    let mut cand_d: Vec<i32> = Vec::new();
    let mut cand_st: Vec<i8> = Vec::new();
    let mut rc_u_buf: Vec<u8> = Vec::new();
    let mut main_sc = AlignScratch::new();
    let mut main_cigar: Vec<u32> = Vec::new();

    for (idx, &u_u32) in order.iter().enumerate() {
        let u = u_u32 as usize;
        if assigned[u] != 0 {
            continue;
        }
        assigned[u] = 1;
        reps.push(u as i32);
        let c_start = members.len();
        offsets.push(c_start as i32);
        members.push(u as i32);

        cand_v.clear();
        cand_d.clear();
        cand_st.clear();
        let lu = seq_lens[u];

        if prefiltered {
            let s = cand_indptr[u] as usize;
            let e = (cand_indptr[u + 1] as usize).min(cand_targets.len());
            for p in s..e {
                let v = cand_targets[p] as usize;
                if v < n && v != u && assigned[v] == 0 {
                    cand_v.push(v as u32);
                    if is_seeded {
                        cand_d.push(cand_offsets[p]);
                        cand_st.push(cand_strands.get(p).copied().unwrap_or(1));
                    }
                }
            }
        } else {
            let min_len = if min_coverage > 0.0
                && (cov_mode == COV_BIDIRECTIONAL || cov_mode == COV_LONGER)
            {
                ((f64::from(lu) * min_coverage).ceil()) as i32
            } else {
                0
            };
            for &v_u32 in &order[(idx + 1)..] {
                let v = v_u32 as usize;
                if assigned[v] == 0 {
                    if seq_lens[v] < min_len {
                        // `order` is sorted descending by length, so all subsequent sequences are also < min_len!
                        break;
                    }
                    cand_v.push(v_u32);
                }
            }
        }

        if cand_v.is_empty() {
            lengths.push(1);
            continue;
        }

        let seq_u = unsafe { seqs.seq_slice(u) };
        let need_rc =
            !seq_u.is_empty() && (check_both || (is_seeded && cand_st.iter().any(|&s| s < 0)));
        if need_rc {
            reverse_complement_into(seq_u, comp_lut, &mut rc_u_buf);
        }
        let rc_opt: Option<&[u8]> = if need_rc {
            Some(rc_u_buf.as_slice())
        } else {
            None
        };

        let m_cand = cand_v.len();
        let ss_ref = self_scores.as_slice();
        let su_val = ss_ref.get(u).copied().unwrap_or(0);
        let eval_one = |v: usize, diag: i32, cst: i8, cig: &mut Vec<u32>, sc: &mut AlignScratch| {
            let seq_v = unsafe { seqs.seq_slice(v) };
            let sv_val = ss_ref.get(v).copied().unwrap_or(0);
            eval_greedy_candidate(
                seq_u,
                rc_opt,
                seq_v,
                su_val,
                sv_val,
                diag,
                cst,
                is_seeded,
                &aa_mat,
                lut,
                &em,
                gap_open,
                gap_extend,
                k,
                block_size,
                z_drop,
                mode_id,
                lambda_,
                ln_k,
                metric_id,
                min_identity,
                min_coverage,
                cov_mode,
                min_score,
                min_bitscore,
                cig,
                sc,
            )
        };
        if m_cand < 16 || num_threads() <= 1 {
            for j in 0..m_cand {
                let v = cand_v[j] as usize;
                let diag = if is_seeded { cand_d[j] } else { 0 };
                let cst = if is_seeded { cand_st[j] } else { 1 };
                if eval_one(v, diag, cst, &mut main_cigar, &mut main_sc) && assigned[v] == 0 {
                    assigned[v] = 1;
                    members.push(v as i32);
                }
            }
        } else {
            let mut hits = vec![0u8; m_cand];
            let hits_ptr = SendMutPtr(hits.as_mut_ptr());
            let cv_ref = cand_v.as_slice();
            let cd_ref = cand_d.as_slice();
            let cst_ref = cand_st.as_slice();

            parallel_for(m_cand, 8, |js, je| {
                let mut sc = AlignScratch::new();
                let mut dummy_cig: Vec<u32> = Vec::new();
                for j in js..je {
                    let v = cv_ref[j] as usize;
                    let diag = if is_seeded { cd_ref[j] } else { 0 };
                    let cst = if is_seeded { cst_ref[j] } else { 1 };
                    if eval_one(v, diag, cst, &mut dummy_cig, &mut sc) {
                        unsafe { *hits_ptr.ptr().add(j) = 1 };
                    }
                }
            });

            for (j, &hit) in hits.iter().enumerate() {
                if hit != 0 {
                    let v = cand_v[j] as usize;
                    if assigned[v] == 0 {
                        assigned[v] = 1;
                        members.push(v as i32);
                    }
                }
            }
        }

        let c_len = members.len() - c_start;
        if c_len > 1 {
            members[c_start..].sort_unstable();
        }
        lengths.push(c_len as i32);
    }

    let n_clusters = reps.len();
    let n_members = members.len();
    unsafe {
        *out = BlGreedyClustersResult {
            n_clusters,
            n_members,
            representatives: BlBuf::from_vec(reps),
            members: BlBuf::from_vec(members),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        };
    }
}
