//! Zero-dependency 3-phase `LeidenClusterer` (local move, constrained subcommunity refinement, graph aggregation).

use std::collections::VecDeque;

use crate::graph::ops::slice_weighted_csr;
use crate::math::{Prng, compact_labels_core};

use super::*;

/// Coarsenable symmetric off-diagonal CSR graph for multi-level 3-phase Leiden community detection.
struct LeidenLevelGraph {
    n: usize,
    indptr: Vec<i32>,
    indices: Vec<i32>,
    values: Vec<f64>,
    self_loops: Vec<f64>,
    node_weights: Vec<f64>,
}

impl LeidenLevelGraph {
    #[inline]
    fn hamiltonian(&self, comm: &[usize], n_comms: usize, gamma_tilde: f64) -> f64 {
        let mut e_in = vec![0.0f64; n_comms];
        let mut p_tot = vec![0.0f64; n_comms];
        for u in 0..self.n {
            let cu = comm[u];
            p_tot[cu] += self.node_weights[u];
            e_in[cu] += self.self_loops[u];
            for k in (self.indptr[u] as usize)..(self.indptr[u + 1] as usize) {
                let v = self.indices[k] as usize;
                if comm[v] == cu {
                    e_in[cu] += self.values[k];
                }
            }
        }
        let mut h = 0.0f64;
        for c in 0..n_comms {
            if p_tot[c] > 0.0 {
                h += 0.5 * e_in[c] - 0.5 * gamma_tilde * p_tot[c] * p_tot[c];
            }
        }
        h
    }
}

fn compact_usize_labels(comm: &mut [usize]) -> usize {
    let n = comm.len();
    let mut map = vec![usize::MAX; n];
    let mut next_id = 0usize;
    for c in comm.iter_mut() {
        let old = *c;
        if map[old] == usize::MAX {
            map[old] = next_id;
            next_id += 1;
        }
        *c = map[old];
    }
    next_id
}

/// Phase 1 of Traag, Waltman & van Eck (2019): fast queue-based local vertex moving (`MoveNodesFast`).
fn leiden_move_nodes_fast(
    g: &LeidenLevelGraph,
    comm: &mut [usize],
    gamma_tilde: f64,
    move_eps: f64,
    prng: &mut Prng,
) -> (usize, bool) {
    let n = g.n;
    let mut comm_p = vec![0.0f64; n];
    let mut comm_size = vec![0usize; n];
    for u in 0..n {
        let cu = comm[u];
        comm_p[cu] += g.node_weights[u];
        comm_size[cu] += 1;
    }
    let mut free_comms: Vec<usize> = (0..n).rev().filter(|&c| comm_size[c] == 0).collect();

    let mut order: Vec<i32> = (0..n as i32).collect();
    prng.shuffle_slice(&mut order);
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(n);
    let mut in_queue = vec![1u8; n];
    for &u_i32 in &order {
        queue.push_back(u_i32 as usize);
    }

    let mut neigh_w = vec![0.0f64; n];
    let mut touched: Vec<usize> = Vec::with_capacity(64);
    let mut any_moved = false;
    let max_moves = n.saturating_mul(32).max(64);
    let mut n_moves = 0usize;

    while let Some(u) = queue.pop_front() {
        in_queue[u] = 0;
        let c_old = comm[u];
        let pu = g.node_weights[u];

        for k in (g.indptr[u] as usize)..(g.indptr[u + 1] as usize) {
            let cv = comm[g.indices[k] as usize];
            if neigh_w[cv] == 0.0 {
                touched.push(cv);
            }
            neigh_w[cv] += g.values[k];
        }

        let w_old = neigh_w[c_old];
        let base_gain = w_old - gamma_tilde * pu * (comm_p[c_old] - pu);

        let mut best_c = c_old;
        let mut best_delta = 0.0f64;
        let mut use_empty = false;

        if comm_size[c_old] > 1 && -base_gain > best_delta + move_eps {
            best_delta = -base_gain;
            use_empty = true;
        }

        for &c_cand in &touched {
            if c_cand == c_old {
                continue;
            }
            let delta = (neigh_w[c_cand] - gamma_tilde * pu * comm_p[c_cand]) - base_gain;
            if delta > best_delta + move_eps
                || ((delta - best_delta).abs() <= move_eps
                    && best_delta > move_eps
                    && c_cand < best_c)
            {
                best_delta = delta;
                best_c = c_cand;
                use_empty = false;
            }
        }

        for &c in &touched {
            neigh_w[c] = 0.0;
        }
        touched.clear();

        if use_empty {
            if let Some(empty_c) = free_comms.pop() {
                best_c = empty_c;
            } else {
                best_delta = 0.0;
            }
        }

        if best_c != c_old && best_delta > move_eps {
            any_moved = true;
            n_moves += 1;
            comm[u] = best_c;
            comm_p[c_old] = (comm_p[c_old] - pu).max(0.0);
            comm_size[c_old] -= 1;
            if comm_size[c_old] == 0 {
                comm_p[c_old] = 0.0;
                free_comms.push(c_old);
            }
            comm_p[best_c] += pu;
            comm_size[best_c] += 1;

            if n_moves < max_moves {
                for k in (g.indptr[u] as usize)..(g.indptr[u + 1] as usize) {
                    let v = g.indices[k] as usize;
                    if comm[v] != best_c && in_queue[v] == 0 {
                        in_queue[v] = 1;
                        queue.push_back(v);
                    }
                }
            }
        }
    }

    let k_unrefined = compact_usize_labels(comm);
    (k_unrefined, any_moved)
}

/// Phase 2 of Traag, Waltman & van Eck (2019): $\gamma$-well-connected Boltzmann refinement (`RefinePartition`).
fn leiden_refine_partition(
    g: &LeidenLevelGraph,
    unrefined: &[usize],
    k_unrefined: usize,
    gamma_tilde: f64,
    theta_eff: f64,
    prng: &mut Prng,
) -> (Vec<usize>, usize) {
    let n = g.n;
    let mut ref_comm: Vec<usize> = (0..n).collect();
    let mut ref_size = vec![1usize; n];
    let mut ref_p: Vec<f64> = g.node_weights.clone();

    // Group vertices by unrefined cluster S in CSR form (`s_offsets`, `s_members`)
    let mut s_counts = vec![0usize; k_unrefined];
    let mut s_p_tot = vec![0.0f64; k_unrefined];
    for u in 0..n {
        let s = unrefined[u];
        s_counts[s] += 1;
        s_p_tot[s] += g.node_weights[u];
    }
    let mut s_offsets = vec![0usize; k_unrefined + 1];
    for s in 0..k_unrefined {
        s_offsets[s + 1] = s_offsets[s] + s_counts[s];
    }
    let mut s_cursor = s_offsets[..k_unrefined].to_vec();
    let mut s_members = vec![0i32; n];
    for u in 0..n {
        let s = unrefined[u];
        s_members[s_cursor[s]] = u as i32;
        s_cursor[s] += 1;
    }

    // Internal degree of each node u within its unrefined cluster S (`w(u, S \ {u})`),
    // which is also the initial cut weight `E({u}, S \ {u})` of singleton subcommunity `{u}`.
    let mut w_in_s = vec![0.0f64; n];
    for u in 0..n {
        let su = unrefined[u];
        let mut acc = 0.0f64;
        for k in (g.indptr[u] as usize)..(g.indptr[u + 1] as usize) {
            let v = g.indices[k] as usize;
            if unrefined[v] == su {
                acc += g.values[k];
            }
        }
        w_in_s[u] = acc;
    }
    let mut ref_cut_s = w_in_s.clone();

    let mut neigh_w = vec![0.0f64; n];
    let mut touched: Vec<usize> = Vec::with_capacity(64);
    let mut cands: Vec<(usize, f64)> = Vec::with_capacity(64);
    let mut probs: Vec<f64> = Vec::with_capacity(64);

    for s in 0..k_unrefined {
        let st = s_offsets[s];
        let en = s_offsets[s + 1];
        if en - st <= 1 {
            continue;
        }
        let ps = s_p_tot[s];
        let slice = &mut s_members[st..en];
        prng.shuffle_slice(slice);

        for &u_i32 in slice.iter() {
            let u = u_i32 as usize;
            let ru = ref_comm[u];
            if ref_size[ru] != 1 {
                continue;
            }
            let pu = g.node_weights[u];
            // Node u must be gamma-well-connected to `S \ {u}`
            if w_in_s[u] + 1e-12 < gamma_tilde * pu * (ps - pu) {
                continue;
            }

            for k in (g.indptr[u] as usize)..(g.indptr[u + 1] as usize) {
                let v = g.indices[k] as usize;
                if unrefined[v] == s {
                    let rv = ref_comm[v];
                    if rv != ru {
                        if neigh_w[rv] == 0.0 {
                            touched.push(rv);
                        }
                        neigh_w[rv] += g.values[k];
                    }
                }
            }

            cands.clear();
            let mut max_delta = f64::NEG_INFINITY;
            for &r in &touched {
                let pr = ref_p[r];
                // Candidate subcommunity R must be gamma-well-connected within S
                if ref_cut_s[r] + 1e-12 >= gamma_tilde * pr * (ps - pr) {
                    let delta = neigh_w[r] - gamma_tilde * pu * pr;
                    if delta >= -1e-12 {
                        let d_clamped = delta.max(0.0);
                        if d_clamped > max_delta {
                            max_delta = d_clamped;
                        }
                        cands.push((r, d_clamped));
                    }
                }
            }

            if !cands.is_empty() {
                let chosen_r = if cands.len() == 1 {
                    cands[0].0
                } else if theta_eff <= 1e-12 {
                    cands.sort_unstable_by_key(|a| a.0);
                    let mut best = cands[0].0;
                    for &(r, d) in &cands {
                        if (d - max_delta).abs() <= 1e-12 {
                            best = r;
                            break;
                        }
                    }
                    best
                } else {
                    cands.sort_unstable_by_key(|a| a.0);
                    probs.clear();
                    let mut sum_p = 0.0f64;
                    for &(_, d) in &cands {
                        let p = ((d - max_delta) / theta_eff).exp();
                        sum_p += p;
                        probs.push(sum_p);
                    }
                    let draw = prng.next_f64() * sum_p;
                    let mut pick = cands[cands.len() - 1].0;
                    for (idx, &cdf) in probs.iter().enumerate() {
                        if draw < cdf {
                            pick = cands[idx].0;
                            break;
                        }
                    }
                    pick
                };

                let w_u_r = neigh_w[chosen_r];
                ref_comm[u] = chosen_r;
                ref_size[ru] = 0;
                ref_p[ru] = 0.0;
                ref_cut_s[ru] = 0.0;

                ref_size[chosen_r] += 1;
                ref_p[chosen_r] += pu;
                ref_cut_s[chosen_r] = (ref_cut_s[chosen_r] + w_in_s[u] - 2.0 * w_u_r).max(0.0);
            }

            for &r in &touched {
                neigh_w[r] = 0.0;
            }
            touched.clear();
        }
    }

    let n_refined = compact_usize_labels(&mut ref_comm);
    (ref_comm, n_refined)
}

/// Phase 3 of Traag, Waltman & van Eck (2019): aggregate refined subcommunities into a coarsened CSR graph (`AggregateGraph`).
fn leiden_aggregate_graph(
    g: &LeidenLevelGraph,
    ref_comm: &[usize],
    n_refined: usize,
    unrefined: &[usize],
) -> (LeidenLevelGraph, Vec<usize>) {
    let mut init_comm = vec![0usize; n_refined];
    let mut next_loops = vec![0.0f64; n_refined];
    let mut next_weights = vec![0.0f64; n_refined];
    let mut counts = vec![0usize; n_refined];

    for u in 0..g.n {
        let ru = ref_comm[u];
        init_comm[ru] = unrefined[u];
        next_loops[ru] += g.self_loops[u];
        next_weights[ru] += g.node_weights[u];
        counts[ru] += 1;
    }

    let mut offsets = vec![0usize; n_refined + 1];
    for r in 0..n_refined {
        offsets[r + 1] = offsets[r] + counts[r];
    }
    let mut cursor = offsets[..n_refined].to_vec();
    let mut members = vec![0usize; g.n];
    for u in 0..g.n {
        let ru = ref_comm[u];
        members[cursor[ru]] = u;
        cursor[ru] += 1;
    }

    let mut indptr = Vec::with_capacity(n_refined + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0i32);

    let mut acc = vec![0.0f64; n_refined];
    let mut touched: Vec<usize> = Vec::with_capacity(64);

    for r in 0..n_refined {
        for &u in &members[offsets[r]..offsets[r + 1]] {
            for k in (g.indptr[u] as usize)..(g.indptr[u + 1] as usize) {
                let rv = ref_comm[g.indices[k] as usize];
                let w = g.values[k];
                if rv == r {
                    next_loops[r] += w;
                } else {
                    if acc[rv] == 0.0 {
                        touched.push(rv);
                    }
                    acc[rv] += w;
                }
            }
        }
        touched.sort_unstable();
        for &rv in &touched {
            let w = acc[rv];
            acc[rv] = 0.0;
            if w > 0.0 {
                indices.push(rv as i32);
                values.push(w);
            }
        }
        touched.clear();
        indptr.push(indices.len() as i32);
    }

    let coarse = LeidenLevelGraph {
        n: n_refined,
        indptr,
        indices,
        values,
        self_loops: next_loops,
        node_weights: next_weights,
    };
    (coarse, init_comm)
}

#[allow(clippy::too_many_arguments)]
fn leiden_single_graph(
    n_v: usize,
    n_s: usize,
    n_e: usize,
    ip: &[u32],
    tg: &[u32],
    et: &[u32],
    weight_shift: i32,
    weight_max: u32,
    resolution: f64,
    objective_id: i32,
    max_levels: usize,
    n_iterations: usize,
    theta: f64,
    tol: f64,
    seed: u64,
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

    let mut degrees = vec![0.0f64; n_v];
    csr_row_sums_into(n_v, &csr.indptr, &csr.values, &mut degrees);
    for u in 0..n_v {
        degrees[u] += self_loops[u];
    }
    let total_w: f64 = degrees.iter().sum();
    if total_w <= 0.0 || !total_w.is_finite() {
        return ((0..n_v as i32).collect(), n_v);
    }

    let gamma = if resolution.is_finite() && resolution >= 0.0 {
        resolution
    } else {
        1.0
    };
    let eps = if tol.is_finite() && tol > 0.0 {
        tol
    } else {
        1e-7
    };
    let theta_clean = if theta.is_finite() && theta >= 0.0 {
        theta
    } else {
        0.01
    };

    let mean_edge_w = if !csr.values.is_empty() {
        let sum_off: f64 = csr.values.iter().sum();
        (sum_off / (csr.values.len() as f64)).max(1e-12)
    } else {
        1.0
    };

    let (gamma_tilde, node_weights, theta_eff, h_tol) = if objective_id == OBJ_MODULARITY {
        (
            gamma / total_w,
            degrees,
            theta_clean * mean_edge_w,
            eps * 0.5 * total_w,
        )
    } else {
        (gamma, vec![1.0f64; n_v], theta_clean, eps)
    };
    let move_eps = (1e-12 * mean_edge_w).max(1e-15);

    let base_graph = LeidenLevelGraph {
        n: n_v,
        indptr: csr.indptr,
        indices: csr.indices,
        values: csr.values,
        self_loops,
        node_weights,
    };

    let mut prng = Prng::new(seed);
    let mut best_comm: Vec<usize> = (0..n_v).collect();
    let mut best_h = base_graph.hamiltonian(&best_comm, n_v, gamma_tilde);

    let n_outer = n_iterations.max(1);
    let n_lvls = max_levels.max(1);

    for _outer in 0..n_outer {
        let mut trial_comm = best_comm.clone();
        let (k_cur, moved_lvl0) = leiden_move_nodes_fast(
            &base_graph,
            &mut trial_comm,
            gamma_tilde,
            move_eps,
            &mut prng,
        );

        if k_cur < n_v {
            // Project base vertices through multi-level Refine -> Aggregate -> MoveNodesFast hierarchy
            let (mut ref_comm, mut n_ref) = leiden_refine_partition(
                &base_graph,
                &trial_comm,
                k_cur,
                gamma_tilde,
                theta_eff,
                &mut prng,
            );
            let mut base_to_cur = ref_comm.clone();
            let (mut cur_graph, mut cur_comm) =
                leiden_aggregate_graph(&base_graph, &ref_comm, n_ref, &trial_comm);

            for _lvl in 1..n_lvls {
                if cur_graph.n <= 1 {
                    break;
                }
                let prev_n = cur_graph.n;
                let (k_lvl, moved_lvl) = leiden_move_nodes_fast(
                    &cur_graph,
                    &mut cur_comm,
                    gamma_tilde,
                    move_eps,
                    &mut prng,
                );
                for b in 0..n_v {
                    trial_comm[b] = cur_comm[base_to_cur[b]];
                }
                if k_lvl == prev_n {
                    break;
                }
                (ref_comm, n_ref) = leiden_refine_partition(
                    &cur_graph,
                    &cur_comm,
                    k_lvl,
                    gamma_tilde,
                    theta_eff,
                    &mut prng,
                );
                if n_ref == prev_n && !moved_lvl {
                    break;
                }
                for b in 0..n_v {
                    base_to_cur[b] = ref_comm[base_to_cur[b]];
                }
                let (next_graph, next_comm) =
                    leiden_aggregate_graph(&cur_graph, &ref_comm, n_ref, &cur_comm);
                cur_graph = next_graph;
                cur_comm = next_comm;
            }
        } else if !moved_lvl0 {
            break;
        }

        let k_trial = compact_usize_labels(&mut trial_comm);
        let trial_h = base_graph.hamiltonian(&trial_comm, k_trial, gamma_tilde);
        if trial_h > best_h + h_tol {
            best_h = trial_h;
            best_comm = trial_comm;
        } else {
            if trial_h > best_h {
                best_comm = trial_comm;
            }
            break;
        }
    }

    let raw: Vec<i32> = best_comm.into_iter().map(|c| c as i32).collect();
    compact_labels_core(&raw)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_graphs_cluster_leiden(
    no_ptr: *const u32,
    n_graphs: usize,
    ip_ptr: *const u32,
    ip_len: usize,
    tg_ptr: *const u32,
    et_ptr: *const u32,
    edges_len: usize,
    weight_shift: i32,
    weight_max: u32,
    resolution: f64,
    objective_id: i32,
    max_levels: usize,
    n_iterations: usize,
    theta: f64,
    tol: f64,
    seed: u64,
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
            |g, n_v, n_s, n_e, ip, tg, et| {
                let g_seed = Prng::split(seed, g).state();
                leiden_single_graph(
                    n_v,
                    n_s,
                    n_e,
                    ip,
                    tg,
                    et,
                    weight_shift,
                    weight_max,
                    resolution,
                    objective_id,
                    max_levels,
                    n_iterations,
                    theta,
                    tol,
                    g_seed,
                )
            },
        );
    }
}
