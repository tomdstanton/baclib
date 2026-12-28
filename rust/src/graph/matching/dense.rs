//! Unconstrained dense-iterate SpMM fallback for `SparseFAQ` (used when `similarity` / `node_mask` is absent).

use crate::math::prng::splitmix64;
use crate::math::sparse::matching::SparseHungarianWorkspace;

use super::{AttrAdj, FaqOutcome, FaqParams, GraphEdgeKernel};

fn dense_spmm_grad(
    adj1: &AttrAdj,
    adj2: &AttrAdj,
    kernel: GraphEdgeKernel,
    p: &[f64],
    n1: usize,
    n2: usize,
    grad: &mut [f64],
    tmp: &mut [f64],
) {
    grad.fill(0.0);
    if adj1.out_edges.is_empty() || adj2.out_edges.is_empty() {
        return;
    }

    // Collect distinct `(tag, undirected)` groups in adj1 and adj2.
    let mut keys1: Vec<(u32, bool)> = adj1
        .out_edges
        .iter()
        .map(|e| (e.tag, e.undirected))
        .collect();
    keys1.sort_unstable();
    keys1.dedup();
    let mut keys2: Vec<(u32, bool)> = adj2
        .out_edges
        .iter()
        .map(|e| (e.tag, e.undirected))
        .collect();
    keys2.sort_unstable();
    keys2.dedup();

    for &(t1, u1) in &keys1 {
        let mut any_match = false;
        for &(t2, u2) in &keys2 {
            if kernel.pair_scale(t1, u1, t2, u2) != 0.0 {
                any_match = true;
                break;
            }
        }
        if !any_match {
            continue;
        }

        // Outgoing contribution: tmp[u, v'] = sum_{(u->u') in g1} w1 * P[u', v']
        tmp.fill(0.0);
        for u in 0..n1 {
            let s1 = adj1.out_ip[u];
            let e1 = adj1.out_ip[u + 1];
            let dst = &mut tmp[u * n2..(u + 1) * n2];
            for k1 in s1..e1 {
                let edge1 = adj1.out_edges[k1];
                if edge1.tag != t1 || edge1.undirected != u1 {
                    continue;
                }
                let w1 = edge1.weight;
                let src = &p[edge1.nbr as usize * n2..(edge1.nbr as usize + 1) * n2];
                for vp in 0..n2 {
                    dst[vp] += w1 * src[vp];
                }
            }
        }
        for &(t2, u2) in &keys2 {
            let scale = kernel.pair_scale(t1, u1, t2, u2);
            if scale == 0.0 {
                continue;
            }
            for v in 0..n2 {
                let s2 = adj2.out_ip[v];
                let e2 = adj2.out_ip[v + 1];
                for k2 in s2..e2 {
                    let edge2 = adj2.out_edges[k2];
                    if edge2.tag != t2 || edge2.undirected != u2 {
                        continue;
                    }
                    let sw2 = scale * edge2.weight;
                    let vp = edge2.nbr as usize;
                    for u in 0..n1 {
                        grad[u * n2 + v] += sw2 * tmp[u * n2 + vp];
                    }
                }
            }
        }

        // Incoming contribution: tmp[u, v'] = sum_{(u'->u) in g1} w1 * P[u', v']
        tmp.fill(0.0);
        for u in 0..n1 {
            let s1 = adj1.in_ip[u];
            let e1 = adj1.in_ip[u + 1];
            let dst = &mut tmp[u * n2..(u + 1) * n2];
            for k1 in s1..e1 {
                let edge1 = adj1.in_edges[k1];
                if edge1.tag != t1 || edge1.undirected != u1 {
                    continue;
                }
                let w1 = edge1.weight;
                let src = &p[edge1.nbr as usize * n2..(edge1.nbr as usize + 1) * n2];
                for vp in 0..n2 {
                    dst[vp] += w1 * src[vp];
                }
            }
        }
        for &(t2, u2) in &keys2 {
            let scale = kernel.pair_scale(t1, u1, t2, u2);
            if scale == 0.0 {
                continue;
            }
            for v in 0..n2 {
                let s2 = adj2.in_ip[v];
                let e2 = adj2.in_ip[v + 1];
                for k2 in s2..e2 {
                    let edge2 = adj2.in_edges[k2];
                    if edge2.tag != t2 || edge2.undirected != u2 {
                        continue;
                    }
                    let sw2 = scale * edge2.weight;
                    let vp = edge2.nbr as usize;
                    for u in 0..n1 {
                        grad[u * n2 + v] += sw2 * tmp[u * n2 + vp];
                    }
                }
            }
        }
    }
}

fn dense_discrete_grad(
    adj1: &AttrAdj,
    adj2: &AttrAdj,
    kernel: GraphEdgeKernel,
    pairs: &[(i32, i32)],
    n2: usize,
    grad: &mut [f64],
) {
    grad.fill(0.0);
    for &(u_i32, v_i32) in pairs {
        let up = u_i32 as usize;
        let vp = v_i32 as usize;
        for &e1 in &adj1.in_edges[adj1.in_ip[up]..adj1.in_ip[up + 1]] {
            let u = e1.nbr as usize;
            let row_off = u * n2;
            for &e2 in &adj2.in_edges[adj2.in_ip[vp]..adj2.in_ip[vp + 1]] {
                let k = kernel.compat(e1, e2);
                if k != 0.0 {
                    grad[row_off + e2.nbr as usize] += k;
                }
            }
        }
        for &e1 in &adj1.out_edges[adj1.out_ip[up]..adj1.out_ip[up + 1]] {
            let u = e1.nbr as usize;
            let row_off = u * n2;
            for &e2 in &adj2.out_edges[adj2.out_ip[vp]..adj2.out_ip[vp + 1]] {
                let k = kernel.compat(e1, e2);
                if k != 0.0 {
                    grad[row_off + e2.nbr as usize] += k;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn faq_solve_dense(
    n1: usize,
    n2: usize,
    adj1: &AttrAdj,
    adj2: &AttrAdj,
    kernel: GraphEdgeKernel,
    seeds: &[(usize, usize)],
    params: FaqParams,
    hungarian: &mut SparseHungarianWorkspace,
    score_only: bool,
) -> FaqOutcome {
    if n1 == 0 || n2 == 0 {
        return FaqOutcome::empty();
    }
    let total = n1 * n2;
    let tau = if params.max_cardinality {
        0.0
    } else {
        params.min_gain.max(0.0)
    };

    let mut row_pinned = vec![false; n1];
    let mut col_pinned = vec![false; n2];
    let mut clean_seeds: Vec<(i32, i32)> = Vec::with_capacity(seeds.len());
    for &(su, sv) in seeds {
        if su < n1 && sv < n2 && !row_pinned[su] && !col_pinned[sv] {
            row_pinned[su] = true;
            col_pinned[sv] = true;
            clean_seeds.push((su as i32, sv as i32));
        }
    }
    let free_r = row_pinned.iter().filter(|&&b| !b).count();
    let free_c = col_pinned.iter().filter(|&&b| !b).count();

    // Build dense CSR descriptors once for `SparseHungarianWorkspace`.
    let mut dense_ip = Vec::with_capacity(n1 + 1);
    let mut dense_ix = Vec::with_capacity(total);
    dense_ip.push(0i32);
    for r in 0..n1 {
        for c in 0..n2 {
            dense_ix.push(c as i32);
        }
        dense_ip.push(((r + 1) * n2) as i32);
    }

    // Initialize P^(0): pinned at 1.0, free block at deterministic Sinkhorn-perturbed barycenter
    // (breaks regular-graph flat-gradient saddle points while remaining feasible in D_sub).
    let mut p = vec![0.0f64; total];
    for &(su, sv) in &clean_seeds {
        p[su as usize * n2 + sv as usize] = 1.0;
    }
    if free_r > 0 && free_c > 0 {
        let scale = 1.0 / (free_r.max(free_c) as f64);
        let mut r_sum = vec![0.0f64; n1];
        let mut c_sum = vec![0.0f64; n2];
        for r in 0..n1 {
            if row_pinned[r] {
                continue;
            }
            for c in 0..n2 {
                if col_pinned[c] {
                    continue;
                }
                let h = splitmix64(
                    ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (c as u64).wrapping_add(1),
                );
                let jitter = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                p[r * n2 + c] = scale * (0.95 + 0.10 * jitter);
            }
        }
        // Project onto sub-stochastic row/col <= 1 via 6 scaling sweeps.
        for _ in 0..6 {
            r_sum.fill(0.0);
            for r in 0..n1 {
                if row_pinned[r] {
                    continue;
                }
                let mut s = 0.0;
                for c in 0..n2 {
                    s += p[r * n2 + c];
                }
                if s > 1.0 {
                    let inv = 1.0 / s;
                    for c in 0..n2 {
                        p[r * n2 + c] *= inv;
                    }
                }
            }
            c_sum.fill(0.0);
            for r in 0..n1 {
                if row_pinned[r] {
                    continue;
                }
                for c in 0..n2 {
                    c_sum[c] += p[r * n2 + c];
                }
            }
            for c in 0..n2 {
                if !col_pinned[c] && c_sum[c] > 1.0 {
                    let inv = 1.0 / c_sum[c];
                    for r in 0..n1 {
                        if !row_pinned[r] {
                            p[r * n2 + c] *= inv;
                        }
                    }
                }
            }
        }
    }

    let mut g_p = vec![0.0f64; total];
    let mut g_q = vec![0.0f64; total];
    let mut tmp = vec![0.0f64; total];
    let mut lap_w = vec![0.0f64; total];
    let mut q_free: Vec<(i32, i32)> = Vec::new();
    let mut q_pairs: Vec<(i32, i32)> = Vec::new();
    let mut prev_q: Vec<(i32, i32)> = Vec::new();
    let mut best_pairs: Vec<(i32, i32)> = Vec::new();
    let mut best_f = f64::NEG_INFINITY;
    let mut iters_done = 0i32;

    for it in 0..params.max_iter {
        iters_done = (it + 1) as i32;
        dense_spmm_grad(adj1, adj2, kernel, &p, n1, n2, &mut g_p, &mut tmp);

        let mut q_p = 0.0;
        let mut p_sum = 0.0;
        for idx in 0..total {
            let pk = p[idx];
            q_p += g_p[idx] * pk;
            p_sum += pk;
            lap_w[idx] = g_p[idx] - tau;
        }
        q_p *= 0.5;
        let f_p = q_p - tau * p_sum;

        hungarian.solve_csr(
            n1,
            n2,
            &dense_ip,
            &dense_ix,
            &lap_w,
            params.max_cardinality,
            Some(&row_pinned),
            Some(&col_pinned),
            &mut q_free,
        );
        q_pairs.clear();
        q_pairs.extend_from_slice(&q_free);
        q_pairs.extend_from_slice(&clean_seeds);
        q_pairs.sort_unstable_by_key(|&(r, _)| r);

        dense_discrete_grad(adj1, adj2, kernel, &q_pairs, n2, &mut g_q);
        let mut q_q = 0.0;
        let mut gp_dot_q = 0.0;
        for &(r, c) in &q_pairs {
            let idx = r as usize * n2 + c as usize;
            q_q += g_q[idx];
            gp_dot_q += g_p[idx];
        }
        q_q *= 0.5;
        let f_q = q_q - tau * (q_pairs.len() as f64);
        if f_q > best_f || it == 0 {
            best_f = f_q;
            best_pairs.clone_from(&q_pairs);
        }

        let b = (gp_dot_q - tau * (q_pairs.len() as f64)) - (2.0 * q_p - tau * p_sum);
        let scale_tol = params.tol * f_p.abs().max(1.0);
        if b <= scale_tol {
            break;
        }

        let a = q_p + q_q - gp_dot_q;
        let alpha = if a >= 0.0 {
            1.0
        } else {
            (-b / (2.0 * a)).clamp(0.0, 1.0)
        };
        let one_m = 1.0 - alpha;
        for pk in &mut p {
            *pk *= one_m;
        }
        for &(r, c) in &q_pairs {
            p[r as usize * n2 + c as usize] += alpha;
        }
        if one_m <= 1e-12 && it > 0 && q_pairs == prev_q {
            break;
        }
        prev_q.clone_from(&q_pairs);
    }

    // Final discrete projection of converged P*
    for idx in 0..total {
        lap_w[idx] = p[idx]
            + if params.max_cardinality {
                1e-12 * g_p[idx]
            } else {
                0.0
            };
    }
    hungarian.solve_csr(
        n1,
        n2,
        &dense_ip,
        &dense_ix,
        &lap_w,
        params.max_cardinality,
        Some(&row_pinned),
        Some(&col_pinned),
        &mut q_free,
    );
    q_pairs.clear();
    q_pairs.extend_from_slice(&q_free);
    q_pairs.extend_from_slice(&clean_seeds);
    q_pairs.sort_unstable_by_key(|&(r, _)| r);

    dense_discrete_grad(adj1, adj2, kernel, &q_pairs, n2, &mut g_q);
    let mut proj_q = 0.0;
    for &(r, c) in &q_pairs {
        proj_q += g_q[r as usize * n2 + c as usize];
    }
    proj_q *= 0.5;
    let proj_f = proj_q - tau * (q_pairs.len() as f64);

    let mut final_pairs = if proj_f > best_f { q_pairs } else { best_pairs };

    // Drop isolated free pairs whose total marginal gain fails `min_gain` when partial matching.
    if !params.max_cardinality && tau > 0.0 && !final_pairs.is_empty() {
        dense_discrete_grad(adj1, adj2, kernel, &final_pairs, n2, &mut g_q);
        final_pairs
            .retain(|&(r, c)| row_pinned[r as usize] || g_q[r as usize * n2 + c as usize] > 0.0);
    }

    dense_discrete_grad(adj1, adj2, kernel, &final_pairs, n2, &mut g_q);
    let mut edge_score = 0.0;
    for &(r, c) in &final_pairs {
        edge_score += g_q[r as usize * n2 + c as usize];
    }
    edge_score *= 0.5;

    if score_only {
        FaqOutcome {
            score: edge_score,
            edge_score,
            node_score: 0.0,
            iterations: iters_done,
            query_nodes: Vec::new(),
            target_nodes: Vec::new(),
        }
    } else {
        let mut qn = Vec::with_capacity(final_pairs.len());
        let mut tn = Vec::with_capacity(final_pairs.len());
        for (r, c) in final_pairs {
            qn.push(r);
            tn.push(c);
        }
        FaqOutcome {
            score: edge_score,
            edge_score,
            node_score: 0.0,
            iterations: iters_done,
            query_nodes: qn,
            target_nodes: tn,
        }
    }
}
