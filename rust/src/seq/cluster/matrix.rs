//! Parallel `float64` COO pair builders for `SeqClusterer.build_matrix`
//! (symmetric self-search and rectangular `queries` x `targets` cross-search).

use super::{
    ALN_NORMALIZED_SCORE, SEED_CONTAINMENT, SEED_JACCARD, SEED_UNGAPPED_SCORE, eval_alignment_edge,
    length_coverage_passes,
};
use crate::soa::buf::{BlBuf, BlPairsResult, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;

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
            let sc = i64::from(scores[i]);
            if metric_id != SEED_UNGAPPED_SCORE && sc < i64::from(min_shared_seeds) {
                continue;
            }
            if !length_coverage_passes(q_lens[u], t_lens[v], min_coverage, cov_mode) {
                continue;
            }
            let su = i64::from(q_seeds[u]);
            let sv = i64::from(t_seeds[v]);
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

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_cluster_alignment_matrix_pairs(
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
    n_q: usize,
    q_lengths_ptr: *const i32,
    q_self_scores_ptr: *const i32,
    n_t: usize,
    t_lengths_ptr: *const i32,
    t_self_scores_ptr: *const i32,
    lambda_: f64,
    ln_k: f64,
    metric_id: i32,
    min_identity: f64,
    min_coverage: f64,
    cov_mode: i32,
    min_score: i32,
    min_bitscore: f64,
    is_self: u8,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    if n_pairs == 0
        || n_q == 0
        || n_t == 0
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
        || q_lengths_ptr.is_null()
        || t_lengths_ptr.is_null()
    {
        unsafe { *out = BlPairsResult::empty::<i32, f64>() };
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
    let q_lens = unsafe { slice_or_empty(q_lengths_ptr, n_q) };
    let t_lens = unsafe { slice_or_empty(t_lengths_ptr, n_t) };
    let need_self = metric_id == ALN_NORMALIZED_SCORE;
    let q_self = unsafe { slice_or_empty(q_self_scores_ptr, if need_self { n_q } else { 0 }) };
    let t_self = unsafe { slice_or_empty(t_self_scores_ptr, if need_self { n_t } else { 0 }) };
    let sym = is_self != 0;

    let chunks = parallel_map_chunks(n_pairs, 1024, |s, e| {
        let mut local: Vec<(i32, i32, f64)> = Vec::new();
        for i in s..e {
            let u = u_idx[i] as usize;
            let v = v_idx[i] as usize;
            if u >= n_q || v >= n_t || (sym && u == v) {
                continue;
            }
            let su = if need_self && u < q_self.len() {
                q_self[u]
            } else {
                0
            };
            let sv = if need_self && v < t_self.len() {
                t_self[v]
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
                q_lens[u],
                t_lens[v],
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
