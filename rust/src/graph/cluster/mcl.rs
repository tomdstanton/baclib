//! Sparse column-pruned Markov Clustering (`MarkovClusterer` / `MCL`; van Dongen, 2000).

use crate::graph::ops::slice_weighted_csr;
use crate::math::compact_labels_core;

use super::*;

/// Sparse column-pruned Markov Clustering (`MCL`; van Dongen, 2000) with scale-invariant max-neighbor self-loops.
#[allow(clippy::too_many_arguments)]
fn mcl_single_graph(
    n_v: usize,
    n_s: usize,
    n_e: usize,
    ip: &[u32],
    tg: &[u32],
    et: &[u32],
    weight_shift: i32,
    weight_max: u32,
    inflation: f64,
    loop_weight: f64,
    max_neighbors: usize,
    prune_threshold: f64,
    max_iter: usize,
    tol: f64,
) -> (Vec<i32>, usize) {
    let (csr, self_loops) = slice_weighted_csr(
        n_s,
        n_e,
        ip,
        tg,
        et,
        true,
        false,
        true,
        weight_shift,
        weight_max,
    );
    if csr.indices.is_empty() {
        return ((0..n_v as i32).collect(), n_v);
    }

    let infl = if inflation.is_finite() && inflation > 1.0 {
        inflation
    } else {
        2.0
    };
    let loop_scale = if loop_weight.is_finite() && loop_weight >= 0.0 {
        loop_weight
    } else {
        1.0
    };
    let prune_eps = if prune_threshold.is_finite() && prune_threshold >= 0.0 {
        prune_threshold
    } else {
        1e-4
    };
    let conv_tol = if tol.is_finite() && tol > 0.0 {
        tol
    } else {
        1e-5
    };
    let n_iters = max_iter.max(1);

    // Build initial column-stochastic CSC transition matrix M (symmetric input => row j == col j)
    let mut col_ptr = Vec::with_capacity(n_v + 1);
    let mut row_idx = Vec::with_capacity(csr.indices.len() + n_v);
    let mut vals = Vec::with_capacity(csr.indices.len() + n_v);
    col_ptr.push(0usize);

    let mut init_entries: Vec<(u32, f64)> = Vec::with_capacity(64);
    for j in 0..n_v {
        init_entries.clear();
        let mut max_w = 0.0f64;
        for k in (csr.indptr[j] as usize)..(csr.indptr[j + 1] as usize) {
            let w = csr.values[k];
            if w > 0.0 && w.is_finite() {
                if w > max_w {
                    max_w = w;
                }
                init_entries.push((csr.indices[k] as u32, w));
            }
        }
        let diag_w = if max_w > 0.0 {
            self_loops[j].max(loop_scale * max_w)
        } else if self_loops[j] > 0.0 && self_loops[j].is_finite() {
            self_loops[j]
        } else {
            1.0
        };
        if diag_w > 0.0 {
            init_entries.push((j as u32, diag_w));
        }
        init_entries.sort_unstable_by_key(|e| e.0);
        let col_sum: f64 = init_entries.iter().map(|e| e.1).sum();
        if col_sum > 0.0 {
            let inv = 1.0 / col_sum;
            for &(r, w) in &init_entries {
                row_idx.push(r);
                vals.push(w * inv);
            }
        } else {
            row_idx.push(j as u32);
            vals.push(1.0);
        }
        col_ptr.push(row_idx.len());
    }

    let mut next_col_ptr = Vec::with_capacity(n_v + 1);
    let mut next_row_idx = Vec::with_capacity(row_idx.len());
    let mut next_vals = Vec::with_capacity(vals.len());
    let mut acc = vec![0.0f64; n_v];
    let mut touched: Vec<u32> = Vec::with_capacity(256);
    let mut col_buf: Vec<(u32, f64)> = Vec::with_capacity(256);

    for _iter in 0..n_iters {
        next_col_ptr.clear();
        next_row_idx.clear();
        next_vals.clear();
        next_col_ptr.push(0usize);
        let mut max_diff = 0.0f64;

        for j in 0..n_v {
            // 1. Expand: column j of M^2 = sum_{k in col(j)} M[:, k] * M[k, j]
            for p in col_ptr[j]..col_ptr[j + 1] {
                let k = row_idx[p] as usize;
                let w_kj = vals[p];
                for q in col_ptr[k]..col_ptr[k + 1] {
                    let i = row_idx[q] as usize;
                    if acc[i] == 0.0 {
                        touched.push(i as u32);
                    }
                    acc[i] += vals[q] * w_kj;
                }
            }

            // 2. Inflate (`x_i <- x_i^I`) while clearing dense workspace
            let mut sum_infl = 0.0f64;
            let mut best_r = j as u32;
            let mut best_v = -1.0f64;
            for &r_u32 in &touched {
                let r = r_u32 as usize;
                let raw = acc[r];
                let inf_v = if (infl - 2.0).abs() <= 1e-12 {
                    raw * raw
                } else {
                    raw.powf(infl)
                };
                acc[r] = inf_v;
                sum_infl += inf_v;
                if inf_v > best_v || (inf_v == best_v && r_u32 < best_r) {
                    best_v = inf_v;
                    best_r = r_u32;
                }
            }

            // 3. Relative threshold & top-`max_neighbors` pruning
            col_buf.clear();
            let cutoff = prune_eps * sum_infl;
            for &r_u32 in &touched {
                let r = r_u32 as usize;
                let v = acc[r];
                acc[r] = 0.0;
                if v >= cutoff && v > 0.0 {
                    col_buf.push((r_u32, v));
                }
            }
            touched.clear();

            if col_buf.is_empty() {
                col_buf.push((best_r, 1.0));
            } else if max_neighbors > 0 && col_buf.len() > max_neighbors {
                col_buf.select_nth_unstable_by(max_neighbors - 1, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                col_buf.truncate(max_neighbors);
            }

            col_buf.sort_unstable_by_key(|e| e.0);
            let kept_sum: f64 = col_buf.iter().map(|e| e.1).sum();
            let inv_kept = if kept_sum > 0.0 { 1.0 / kept_sum } else { 1.0 };
            for e in &mut col_buf {
                e.1 *= inv_kept;
            }

            // 4. Streaming L_inf column convergence check against previous sorted column j
            let old_s = col_ptr[j];
            let old_e = col_ptr[j + 1];
            let mut p_old = old_s;
            let mut p_new = 0usize;
            while p_old < old_e && p_new < col_buf.len() {
                let r_o = row_idx[p_old];
                let (r_n, v_n) = col_buf[p_new];
                if r_o == r_n {
                    let d = (v_n - vals[p_old]).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                    p_old += 1;
                    p_new += 1;
                } else if r_o < r_n {
                    let d = vals[p_old];
                    if d > max_diff {
                        max_diff = d;
                    }
                    p_old += 1;
                } else {
                    if v_n > max_diff {
                        max_diff = v_n;
                    }
                    p_new += 1;
                }
            }
            while p_old < old_e {
                if vals[p_old] > max_diff {
                    max_diff = vals[p_old];
                }
                p_old += 1;
            }
            while p_new < col_buf.len() {
                if col_buf[p_new].1 > max_diff {
                    max_diff = col_buf[p_new].1;
                }
                p_new += 1;
            }

            for &(r, v) in &col_buf {
                next_row_idx.push(r);
                next_vals.push(v);
            }
            next_col_ptr.push(next_row_idx.len());
        }

        core::mem::swap(&mut col_ptr, &mut next_col_ptr);
        core::mem::swap(&mut row_idx, &mut next_row_idx);
        core::mem::swap(&mut vals, &mut next_vals);

        if max_diff <= conv_tol {
            break;
        }
    }

    // Extract disjoint partition from converged attractor systems:
    // 1. Identify attractor vertices (`M[a, a] >= attr_eps`) and group co-attracting cliques via union-find.
    let attr_eps = 1e-3f64;
    let mut is_attractor = vec![false; n_v];
    for j in 0..n_v {
        for p in col_ptr[j]..col_ptr[j + 1] {
            if row_idx[p] as usize == j && vals[p] >= attr_eps {
                is_attractor[j] = true;
                break;
            }
        }
    }

    let mut parent: Vec<usize> = (0..n_v).collect();
    fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn uf_union(parent: &mut [usize], a: usize, b: usize) {
        let ra = uf_find(parent, a);
        let rb = uf_find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    }

    for j in 0..n_v {
        if !is_attractor[j] {
            continue;
        }
        for p in col_ptr[j]..col_ptr[j + 1] {
            let i = row_idx[p] as usize;
            if is_attractor[i] && vals[p] >= attr_eps {
                uf_union(&mut parent, i, j);
            }
        }
    }

    // 2. Assign each vertex j to the attractor group receiving highest probability mass in column j
    //    (handles symmetric multi-attractor bridge ties deterministically without merging separate cliques).
    let mut attr_root = vec![usize::MAX; n_v];
    for a in 0..n_v {
        if is_attractor[a] {
            attr_root[a] = uf_find(&mut parent, a);
        }
    }

    let mut labels = vec![0i32; n_v];
    let mut fallback: Vec<(usize, usize)> = Vec::new();
    for j in 0..n_v {
        if is_attractor[j] {
            labels[j] = attr_root[j] as i32;
            continue;
        }
        let mut best_group = usize::MAX;
        let mut best_mass = -1.0f64;
        for p in col_ptr[j]..col_ptr[j + 1] {
            let i = row_idx[p] as usize;
            let g_root = attr_root[i];
            if g_root != usize::MAX {
                if acc[g_root] == 0.0 {
                    touched.push(g_root as u32);
                }
                acc[g_root] += vals[p];
            }
        }
        for &g_u32 in &touched {
            let g_root = g_u32 as usize;
            let mass = acc[g_root];
            acc[g_root] = 0.0;
            if mass > best_mass || (mass == best_mass && g_root < best_group) {
                best_mass = mass;
                best_group = g_root;
            }
        }
        touched.clear();

        if best_group != usize::MAX {
            labels[j] = best_group as i32;
        } else {
            // Fallback for non-converged periodic column: link to argmax target (resolved after pass 1).
            let mut arg_i = j;
            let mut arg_v = -1.0f64;
            for p in col_ptr[j]..col_ptr[j + 1] {
                if vals[p] > arg_v {
                    arg_v = vals[p];
                    arg_i = row_idx[p] as usize;
                }
            }
            fallback.push((j, arg_i));
            labels[j] = -1;
        }
    }
    if !fallback.is_empty() {
        for &(j, arg_i) in &fallback {
            let target = if labels[arg_i] >= 0 {
                labels[arg_i] as usize
            } else {
                arg_i
            };
            uf_union(&mut parent, j, target);
        }
        let mut comp_group = vec![-1i32; n_v];
        for a in 0..n_v {
            if is_attractor[a] && attr_root[a] == a {
                comp_group[uf_find(&mut parent, a)] = a as i32;
            }
        }
        for &(j, _) in &fallback {
            let r = uf_find(&mut parent, j);
            labels[j] = if comp_group[r] >= 0 {
                comp_group[r]
            } else {
                r as i32
            };
        }
    }

    compact_labels_core(&labels)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_graphs_cluster_mcl(
    no_ptr: *const u32,
    n_graphs: usize,
    ip_ptr: *const u32,
    ip_len: usize,
    tg_ptr: *const u32,
    et_ptr: *const u32,
    edges_len: usize,
    weight_shift: i32,
    weight_max: u32,
    inflation: f64,
    loop_weight: f64,
    max_neighbors: usize,
    prune_threshold: f64,
    max_iter: usize,
    tol: f64,
    out: *mut BlGreedyClustersResult,
) {
    unsafe {
        run_batch_graph_clusterer(
            no_ptr,
            n_graphs,
            ip_ptr,
            ip_len,
            tg_ptr,
            et_ptr,
            edges_len,
            weight_shift,
            weight_max,
            out,
            |_g, n_v, n_s, n_e, ip, tg, et| {
                mcl_single_graph(
                    n_v,
                    n_s,
                    n_e,
                    ip,
                    tg,
                    et,
                    weight_shift,
                    weight_max,
                    inflation,
                    loop_weight,
                    max_neighbors,
                    prune_threshold,
                    max_iter,
                    tol,
                )
            },
        );
    }
}
