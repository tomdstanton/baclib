//! Parallel `float64` COO pair builders for `SeqClusterer.build_matrix`
//! (symmetric self-search and rectangular `queries` x `targets` cross-search).

use super::{ALN_NORMALIZED_SCORE, eval_alignment_edge, eval_seed_edge, length_coverage_passes};
use crate::soa::buf::{BlBuf, BlPairsResult, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;

/// C-ABI alignment pair batch and filter thresholds shared by `bl_cluster_filter_alignments`
/// and `bl_cluster_alignment_matrix_pairs`.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlClusterAlnView {
    pub n_pairs: usize,
    pub u_ptr: *const u32,
    pub v_ptr: *const u32,
    pub scores_ptr: *const i32,
    pub matches_ptr: *const i32,
    pub mismatches_ptr: *const i32,
    pub gaps_ptr: *const i32,
    pub q_starts_ptr: *const i32,
    pub q_ends_ptr: *const i32,
    pub t_starts_ptr: *const i32,
    pub t_ends_ptr: *const i32,
    pub n_q: usize,
    pub q_lengths_ptr: *const i32,
    pub q_self_scores_ptr: *const i32,
    pub n_t: usize,
    pub t_lengths_ptr: *const i32,
    pub t_self_scores_ptr: *const i32,
    pub lambda_: f64,
    pub ln_k: f64,
    pub min_identity: f64,
    pub min_coverage: f64,
    pub min_bitscore: f64,
    pub metric_id: i32,
    pub cov_mode: i32,
    pub min_score: i32,
}

pub(super) struct ClusterAlnRef<'a> {
    pub n_pairs: usize,
    u_idx: &'a [u32],
    v_idx: &'a [u32],
    scores: &'a [i32],
    matches: &'a [i32],
    mismatches: &'a [i32],
    gaps: &'a [i32],
    q_starts: &'a [i32],
    q_ends: &'a [i32],
    t_starts: &'a [i32],
    t_ends: &'a [i32],
    q_lens: &'a [i32],
    q_self: &'a [i32],
    t_lens: &'a [i32],
    t_self: &'a [i32],
    lambda_: f64,
    ln_k: f64,
    min_identity: f64,
    min_coverage: f64,
    min_bitscore: f64,
    metric_id: i32,
    cov_mode: i32,
    min_score: i32,
}

impl<'a> ClusterAlnRef<'a> {
    pub(super) unsafe fn from_raw(v: &BlClusterAlnView) -> Option<Self> {
        if v.n_pairs == 0
            || v.n_q == 0
            || v.n_t == 0
            || v.u_ptr.is_null()
            || v.v_ptr.is_null()
            || v.scores_ptr.is_null()
            || v.matches_ptr.is_null()
            || v.mismatches_ptr.is_null()
            || v.gaps_ptr.is_null()
            || v.q_starts_ptr.is_null()
            || v.q_ends_ptr.is_null()
            || v.t_starts_ptr.is_null()
            || v.t_ends_ptr.is_null()
            || v.q_lengths_ptr.is_null()
            || v.t_lengths_ptr.is_null()
        {
            return None;
        }
        let need_self = v.metric_id == ALN_NORMALIZED_SCORE;
        Some(Self {
            n_pairs: v.n_pairs,
            u_idx: unsafe { slice_or_empty(v.u_ptr, v.n_pairs) },
            v_idx: unsafe { slice_or_empty(v.v_ptr, v.n_pairs) },
            scores: unsafe { slice_or_empty(v.scores_ptr, v.n_pairs) },
            matches: unsafe { slice_or_empty(v.matches_ptr, v.n_pairs) },
            mismatches: unsafe { slice_or_empty(v.mismatches_ptr, v.n_pairs) },
            gaps: unsafe { slice_or_empty(v.gaps_ptr, v.n_pairs) },
            q_starts: unsafe { slice_or_empty(v.q_starts_ptr, v.n_pairs) },
            q_ends: unsafe { slice_or_empty(v.q_ends_ptr, v.n_pairs) },
            t_starts: unsafe { slice_or_empty(v.t_starts_ptr, v.n_pairs) },
            t_ends: unsafe { slice_or_empty(v.t_ends_ptr, v.n_pairs) },
            q_lens: unsafe { slice_or_empty(v.q_lengths_ptr, v.n_q) },
            q_self: unsafe {
                slice_or_empty(v.q_self_scores_ptr, if need_self { v.n_q } else { 0 })
            },
            t_lens: unsafe { slice_or_empty(v.t_lengths_ptr, v.n_t) },
            t_self: unsafe {
                slice_or_empty(v.t_self_scores_ptr, if need_self { v.n_t } else { 0 })
            },
            lambda_: v.lambda_,
            ln_k: v.ln_k,
            min_identity: v.min_identity,
            min_coverage: v.min_coverage,
            min_bitscore: v.min_bitscore,
            metric_id: v.metric_id,
            cov_mode: v.cov_mode,
            min_score: v.min_score,
        })
    }

    #[inline(always)]
    pub(super) fn eval_pair(&self, i: usize, skip_diag: bool) -> Option<(usize, usize, f64)> {
        let u = self.u_idx[i] as usize;
        let v = self.v_idx[i] as usize;
        if u >= self.q_lens.len() || v >= self.t_lens.len() || (skip_diag && u == v) {
            return None;
        }
        let su = self.q_self.get(u).copied().unwrap_or(0);
        let sv = self.t_self.get(v).copied().unwrap_or(0);
        let w = eval_alignment_edge(
            self.scores[i],
            self.matches[i],
            self.mismatches[i],
            self.gaps[i],
            self.q_ends[i] - self.q_starts[i],
            self.t_ends[i] - self.t_starts[i],
            self.q_lens[u],
            self.t_lens[v],
            su,
            sv,
            self.lambda_,
            self.ln_k,
            self.metric_id,
            self.min_identity,
            self.min_coverage,
            self.cov_mode,
            self.min_score,
            self.min_bitscore,
        )?;
        Some((u, v, w))
    }
}

fn merge_u32_pairs(vecs: Vec<(Vec<u32>, Vec<u32>)>, out: *mut BlPairsResult) {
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

fn merge_f64_pairs(chunks: Vec<Vec<(i32, i32, f64)>>, out: *mut BlPairsResult) {
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut rows = Vec::with_capacity(total);
    let mut cols = Vec::with_capacity(total);
    let mut vals = Vec::with_capacity(total);
    for ch in chunks {
        for (r, c, w) in ch {
            rows.push(r);
            cols.push(c);
            vals.push(w);
        }
    }
    unsafe {
        *out = BlPairsResult {
            n_pairs: total,
            first: BlBuf::from_vec(rows),
            second: BlBuf::from_vec(cols),
            values: BlBuf::from_vec(vals),
        };
    }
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
    merge_u32_pairs(vecs, out);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_cross_pairs(
    n_q: usize,
    q_lengths_ptr: *const i32,
    n_t: usize,
    t_lengths_ptr: *const i32,
    min_coverage: f64,
    cov_mode: i32,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    if n_q == 0 || n_t == 0 || q_lengths_ptr.is_null() || t_lengths_ptr.is_null() {
        unsafe { *out = BlPairsResult::empty::<u32, f64>() };
        return;
    }
    let q_lens = unsafe { slice_or_empty(q_lengths_ptr, n_q) };
    let t_lens = unsafe { slice_or_empty(t_lengths_ptr, n_t) };
    let vecs = parallel_map_chunks(n_q, 8, |us, ue| {
        let mut lu_vec: Vec<u32> = Vec::new();
        let mut lv_vec: Vec<u32> = Vec::new();
        for (u, &lu) in q_lens.iter().enumerate().take(ue).skip(us) {
            for (v, &lv) in t_lens.iter().enumerate() {
                if length_coverage_passes(lu, lv, min_coverage, cov_mode) {
                    lu_vec.push(u as u32);
                    lv_vec.push(v as u32);
                }
            }
        }
        (lu_vec, lv_vec)
    });
    merge_u32_pairs(vecs, out);
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_sketch_matrix_pairs(
    m: usize,
    u_ptr: *const u32,
    v_ptr: *const u32,
    sims_ptr: *const f64,
    n_q: usize,
    q_lengths_ptr: *const i32,
    n_t: usize,
    t_lengths_ptr: *const i32,
    min_coverage: f64,
    cov_mode: i32,
    is_self: u8,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    if m == 0
        || n_q == 0
        || n_t == 0
        || u_ptr.is_null()
        || v_ptr.is_null()
        || sims_ptr.is_null()
        || q_lengths_ptr.is_null()
        || t_lengths_ptr.is_null()
    {
        unsafe { *out = BlPairsResult::empty::<i32, f64>() };
        return;
    }
    let u_idx = unsafe { slice_or_empty(u_ptr, m) };
    let v_idx = unsafe { slice_or_empty(v_ptr, m) };
    let sims = unsafe { slice_or_empty(sims_ptr, m) };
    let q_lens = unsafe { slice_or_empty(q_lengths_ptr, n_q) };
    let t_lens = unsafe { slice_or_empty(t_lengths_ptr, n_t) };
    let sym = is_self != 0;

    let chunks = parallel_map_chunks(m, 1024, |s, e| {
        let mut local: Vec<(i32, i32, f64)> = Vec::new();
        for i in s..e {
            let u = u_idx[i] as usize;
            let v = v_idx[i] as usize;
            if u >= n_q || v >= n_t || (sym && u == v) {
                continue;
            }
            let w = sims[i];
            if w <= 0.0 || !length_coverage_passes(q_lens[u], t_lens[v], min_coverage, cov_mode) {
                continue;
            }
            local.push((u as i32, v as i32, w));
            if sym {
                local.push((v as i32, u as i32, w));
            }
        }
        local
    });
    merge_f64_pairs(chunks, out);
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_seed_matrix_pairs(
    n_anchors: usize,
    q_ptr: *const u32,
    t_ptr: *const u32,
    scores_ptr: *const u32,
    n_q: usize,
    q_seed_counts_ptr: *const i32,
    q_lengths_ptr: *const i32,
    n_t: usize,
    t_seed_counts_ptr: *const i32,
    t_lengths_ptr: *const i32,
    metric_id: i32,
    min_shared_seeds: i32,
    min_similarity: f64,
    min_coverage: f64,
    cov_mode: i32,
    is_self: u8,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    if n_anchors == 0
        || n_q == 0
        || n_t == 0
        || q_ptr.is_null()
        || t_ptr.is_null()
        || scores_ptr.is_null()
        || q_seed_counts_ptr.is_null()
        || q_lengths_ptr.is_null()
        || t_seed_counts_ptr.is_null()
        || t_lengths_ptr.is_null()
    {
        unsafe { *out = BlPairsResult::empty::<i32, f64>() };
        return;
    }
    let q_idx = unsafe { slice_or_empty(q_ptr, n_anchors) };
    let t_idx = unsafe { slice_or_empty(t_ptr, n_anchors) };
    let scores = unsafe { slice_or_empty(scores_ptr, n_anchors) };
    let q_seeds = unsafe { slice_or_empty(q_seed_counts_ptr, n_q) };
    let q_lens = unsafe { slice_or_empty(q_lengths_ptr, n_q) };
    let t_seeds = unsafe { slice_or_empty(t_seed_counts_ptr, n_t) };
    let t_lens = unsafe { slice_or_empty(t_lengths_ptr, n_t) };
    let sym = is_self != 0;

    let chunks = parallel_map_chunks(n_anchors, 1024, |s, e| {
        let mut local: Vec<(i32, i32, f64)> = Vec::new();
        for i in s..e {
            let u = q_idx[i] as usize;
            let v = t_idx[i] as usize;
            if u >= n_q || v >= n_t || (sym && u == v) {
                continue;
            }
            if let Some(sim) = eval_seed_edge(
                scores[i],
                q_seeds[u],
                t_seeds[v],
                q_lens[u],
                t_lens[v],
                metric_id,
                min_shared_seeds,
                min_similarity,
                min_coverage,
                cov_mode,
            ) {
                local.push((u as i32, v as i32, sim));
                if sym {
                    local.push((v as i32, u as i32, sim));
                }
            }
        }
        local
    });
    merge_f64_pairs(chunks, out);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_alignment_matrix_pairs(
    view_ptr: *const BlClusterAlnView,
    is_self: u8,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    let aln = if view_ptr.is_null() {
        None
    } else {
        unsafe { ClusterAlnRef::from_raw(&*view_ptr) }
    };
    let Some(aln) = aln else {
        unsafe { *out = BlPairsResult::empty::<i32, f64>() };
        return;
    };
    let sym = is_self != 0;

    let chunks = parallel_map_chunks(aln.n_pairs, 1024, |s, e| {
        let mut local: Vec<(i32, i32, f64)> = Vec::new();
        for i in s..e {
            if let Some((u, v, w)) = aln.eval_pair(i, sym) {
                local.push((u as i32, v as i32, w));
                if sym {
                    local.push((v as i32, u as i32, w));
                }
            }
        }
        local
    });
    merge_f64_pairs(chunks, out);
}
