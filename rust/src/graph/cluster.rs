//! Partition packers (`bl_clusters_from_*`), greedy CSR dominating-set cover (`GreedyCoverClusterer`),
//! Potts modularity evaluation, zero-dependency 3-phase `LeidenClusterer`, and sparse `MarkovClusterer` (`MCL`).

use crate::graph::ops::{extract_edge_weight, slice_weighted_csr};
use crate::math::metrics::compact_labels_core;
use crate::math::sparse::ops::csr_row_sums_into;
use crate::soa::buf::{BlBuf, BlGraphsView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

pub mod cover;
pub mod leiden;
pub mod mcl;

pub(super) const OBJ_MODULARITY: i32 = 0;

// 0. Partition Container Packers (`BlGreedyClustersResult`) -----------------------------------------------------------

#[repr(C)]
pub struct BlGreedyClustersResult {
    pub n_clusters: usize,
    pub n_members: usize,
    pub representatives: BlBuf,
    pub members: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlGreedyClustersResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            n_clusters: 0,
            n_members: 0,
            representatives: BlBuf::empty::<i32>(),
            members: BlBuf::empty::<i32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }

    #[inline]
    pub fn from_vecs(
        reps: Vec<i32>,
        members: Vec<i32>,
        offsets: Vec<i32>,
        lengths: Vec<i32>,
    ) -> Self {
        Self {
            n_clusters: reps.len(),
            n_members: members.len(),
            representatives: BlBuf::from_vec(reps),
            members: BlBuf::from_vec(members),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        }
    }
}

pub(crate) fn clusters_from_assignments_core(
    cluster_ids: &[i32],
    representatives: Vec<i32>,
    sizes: Vec<i32>,
) -> BlGreedyClustersResult {
    let k = representatives.len();
    if k == 0 {
        return BlGreedyClustersResult::empty();
    }
    let mut offsets = vec![0i32; k];
    let mut total = 0i32;
    for c in 0..k {
        offsets[c] = total;
        total += sizes[c].max(0);
    }
    let mut members = vec![0i32; total.max(0) as usize];
    let mut heads = offsets.clone();
    for (u, &cid) in cluster_ids.iter().enumerate() {
        if cid >= 0 && (cid as usize) < k {
            let cu = cid as usize;
            let pos = heads[cu] as usize;
            if pos < members.len() {
                members[pos] = u as i32;
                heads[cu] += 1;
            }
        }
    }
    BlGreedyClustersResult::from_vecs(representatives, members, offsets, sizes)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_clusters_from_labels(
    labels_ptr: *const i32,
    n_items: usize,
    out: *mut BlGreedyClustersResult,
) {
    if out.is_null() {
        return;
    }
    if n_items == 0 {
        unsafe { *out = BlGreedyClustersResult::empty() };
        return;
    }
    let labels = unsafe { slice_or_empty(labels_ptr, n_items) };
    let (compacted, k) = compact_labels_core(labels);
    if k == 0 {
        unsafe { *out = BlGreedyClustersResult::empty() };
        return;
    }
    let mut reps = vec![-1i32; k];
    let mut sizes = vec![0i32; k];
    for (u, &cu_i32) in compacted.iter().enumerate() {
        if cu_i32 >= 0 {
            let cu = cu_i32 as usize;
            if reps[cu] < 0 {
                reps[cu] = u as i32;
            }
            sizes[cu] += 1;
        }
    }
    unsafe {
        *out = clusters_from_assignments_core(&compacted, reps, sizes);
    }
}

// 2. Modularity Evaluation, Native 3-Phase `LeidenClusterer`, & Sparse `MarkovClusterer` (`MCL`) ---------------------

#[inline]
pub(super) fn partition_score(
    objective_id: i32,
    e_in: &[f64],
    k_tot: &[f64],
    s_tot: &[f64],
    total_w: f64,
    resolution: f64,
) -> f64 {
    if objective_id == OBJ_MODULARITY {
        if total_w <= 0.0 {
            return 0.0;
        }
        let mut q_acc = 0.0f64;
        for c in 0..s_tot.len() {
            if s_tot[c] > 0.0 {
                let kc = k_tot[c];
                q_acc += e_in[c] - resolution * (kc * kc) / total_w;
            }
        }
        q_acc / total_w
    } else {
        let mut h_acc = 0.0f64;
        for c in 0..s_tot.len() {
            let sc = s_tot[c];
            if sc > 0.0 {
                h_acc += 0.5 * e_in[c] - resolution * 0.5 * sc * (sc - 1.0);
            }
        }
        h_acc
    }
}

pub(super) fn finalize_batch_clusters(
    no: &[u32],
    ip: &[u32],
    tg: &[u32],
    et: &[u32],
    raw_labels: &[i32],
    n_clusters_per_graph: &[usize],
    weight_shift: i32,
    weight_max: u32,
) -> BlGreedyClustersResult {
    let n_graphs = n_clusters_per_graph.len();
    let base_node = no[0] as usize;
    let total_nodes = (no[n_graphs] as usize).saturating_sub(base_node);

    let mut graph_c_offsets = vec![0usize; n_graphs + 1];
    for g in 0..n_graphs {
        graph_c_offsets[g + 1] = graph_c_offsets[g] + n_clusters_per_graph[g];
    }
    let total_clusters = graph_c_offsets[n_graphs];
    if total_clusters == 0 || total_nodes == 0 {
        return BlGreedyClustersResult::empty();
    }

    let mut global_cids = vec![0i32; total_nodes];
    let mut reps = vec![-1i32; total_clusters];
    let mut sizes = vec![0i32; total_clusters];
    let mut best_in_deg = vec![-1.0f64; total_clusters];
    let mut best_tot_deg = vec![-1.0f64; total_clusters];

    for g in 0..n_graphs {
        let n_s = no[g] as usize;
        let n_e = no[g + 1] as usize;
        let n_v = n_e.saturating_sub(n_s);
        if n_v == 0 {
            continue;
        }
        let loc_s = n_s - base_node;
        let c_off = graph_c_offsets[g];
        for u in 0..n_v {
            let gu_batch = loc_s + u;
            let cu = c_off + (raw_labels[gu_batch] as usize);
            global_cids[gu_batch] = cu as i32;
            sizes[cu] += 1;
        }
        for u in 0..n_v {
            let gu_global = n_s + u;
            let gu_batch = loc_s + u;
            let cu = global_cids[gu_batch] as usize;
            let mut k_in = 0.0f64;
            let mut k_tot = 0.0f64;
            for k in (ip[gu_global] as usize)..(ip[gu_global + 1] as usize) {
                let gv = tg[k] as usize;
                if gv >= n_s && gv < n_e {
                    let v = gv - n_s;
                    let w = f64::from(extract_edge_weight(et[k], weight_shift, weight_max));
                    k_tot += w;
                    if (global_cids[loc_s + v] as usize) == cu {
                        k_in += w;
                    }
                }
            }
            if k_in > best_in_deg[cu]
                || (k_in == best_in_deg[cu] && k_tot > best_tot_deg[cu])
                || reps[cu] < 0
            {
                best_in_deg[cu] = k_in;
                best_tot_deg[cu] = k_tot;
                reps[cu] = gu_batch as i32;
            }
        }
    }

    clusters_from_assignments_core(&global_cids, reps, sizes)
}

pub(super) unsafe fn run_batch_graph_clusterer<F>(
    graphs: BlGraphsView,
    weight_shift: i32,
    weight_max: u32,
    out: *mut BlGreedyClustersResult,
    cluster_one: F,
) where
    F: Fn(usize, usize, usize, usize, &[u32], &[u32], &[u32]) -> (Vec<i32>, usize) + Sync,
{
    if out.is_null() {
        return;
    }
    let n_graphs = graphs.n_graphs;
    if n_graphs == 0 || graphs.node_offsets.is_null() {
        unsafe { *out = BlGreedyClustersResult::empty() };
        return;
    }
    let no = unsafe { graphs.node_offsets_slice() };
    let base_node = no[0] as usize;
    let end_node = no[n_graphs] as usize;
    let total_nodes = end_node.saturating_sub(base_node);
    let ip = unsafe { graphs.edge_indptr_slice() };
    if total_nodes == 0 || end_node >= ip.len() {
        unsafe { *out = BlGreedyClustersResult::empty() };
        return;
    }
    let tg = unsafe { graphs.edge_targets_slice() };
    let et = unsafe { graphs.edge_types_slice() };

    let mut raw_labels = vec![0i32; total_nodes];
    let mut n_clusters_per_graph = vec![0usize; n_graphs];
    let p_lbl = SendMutPtr(raw_labels.as_mut_ptr());
    let p_nc = SendMutPtr(n_clusters_per_graph.as_mut_ptr());

    parallel_for(n_graphs, 1, |gs, ge| {
        for g in gs..ge {
            let n_s = no[g] as usize;
            let n_e = no[g + 1] as usize;
            let n_v = n_e.saturating_sub(n_s);
            if n_v == 0 {
                continue;
            }
            let loc_s = n_s - base_node;
            let dst = unsafe { core::slice::from_raw_parts_mut(p_lbl.ptr().add(loc_s), n_v) };
            if n_v == 1 {
                dst[0] = 0;
                unsafe { *p_nc.ptr().add(g) = 1 };
                continue;
            }
            let (labels_g, n_c) = cluster_one(g, n_v, n_s, n_e, ip, tg, et);
            dst.copy_from_slice(&labels_g);
            unsafe { *p_nc.ptr().add(g) = n_c };
        }
    });

    unsafe {
        *out = finalize_batch_clusters(
            no,
            ip,
            tg,
            et,
            &raw_labels,
            &n_clusters_per_graph,
            weight_shift,
            weight_max,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_graphs_batch_modularity(
    graphs: BlGraphsView,
    cids_ptr: *const i32,
    cids_len: usize,
    resolution: f64,
    objective_id: i32,
    weight_shift: i32,
    weight_max: u32,
    out_scores_ptr: *mut f64,
) {
    let n_graphs = graphs.n_graphs;
    if n_graphs == 0 || out_scores_ptr.is_null() {
        return;
    }
    let scores = unsafe { slice_mut_or_empty(out_scores_ptr, n_graphs) };
    scores.fill(0.0);
    if graphs.node_offsets.is_null() || graphs.edge_indptr.is_null() {
        return;
    }
    let no = unsafe { graphs.node_offsets_slice() };
    let ip = unsafe { graphs.edge_indptr_slice() };
    let tg = unsafe { graphs.edge_targets_slice() };
    let et = unsafe { graphs.edge_types_slice() };
    let cids = unsafe { slice_or_empty(cids_ptr, cids_len) };
    let base_node = no[0] as usize;
    let p_out = SendMutPtr(scores.as_mut_ptr());

    parallel_for(n_graphs, 4, |gs, ge| {
        for g in gs..ge {
            let n_s = no[g] as usize;
            let n_e = no[g + 1] as usize;
            let n_v = n_e.saturating_sub(n_s);
            if n_v == 0 || n_e >= ip.len() {
                continue;
            }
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
            let mut degrees = vec![0.0f64; n_v];
            csr_row_sums_into(n_v, &csr.indptr, &csr.values, &mut degrees);
            for u in 0..n_v {
                degrees[u] += self_loops[u];
            }
            let total_w: f64 = degrees.iter().sum();
            let loc_s = n_s.saturating_sub(base_node);
            if loc_s.saturating_add(n_v) > cids.len() {
                continue;
            }
            let (compacted, n_comms) = compact_labels_core(&cids[loc_s..loc_s + n_v]);
            if n_comms == 0 {
                continue;
            }
            let mut e_in = vec![0.0f64; n_comms];
            let mut k_tot = vec![0.0f64; n_comms];
            let mut s_tot = vec![0.0f64; n_comms];
            for u in 0..n_v {
                let cu = compacted[u] as usize;
                k_tot[cu] += degrees[u];
                s_tot[cu] += 1.0;
                e_in[cu] += self_loops[u];
                for k in (csr.indptr[u] as usize)..(csr.indptr[u + 1] as usize) {
                    let cv = compacted[csr.indices[k] as usize] as usize;
                    if cv == cu {
                        e_in[cu] += csr.values[k];
                    }
                }
            }
            let sc = partition_score(objective_id, &e_in, &k_tot, &s_tot, total_w, resolution);
            unsafe {
                *p_out.ptr().add(g) = sc;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modularity_handles_uncompacted_arbitrary_i32_labels() {
        // Path graph 0-1-2-3 with two communities {0, 1} and {2, 3}.
        let no = [0u32, 4];
        let ip = [0u32, 1, 3, 5, 6];
        let tg = [1u32, 0, 2, 1, 3, 2];
        let et = [0u32; 6];

        let graphs = BlGraphsView {
            node_offsets: no.as_ptr(),
            n_graphs: 1,
            node_types: core::ptr::null(),
            total_nodes: 4,
            edge_indptr: ip.as_ptr(),
            edge_targets: tg.as_ptr(),
            edge_types: et.as_ptr(),
            total_edges: tg.len(),
        };

        let eval = |labels: &[i32]| -> f64 {
            let mut score = [0.0f64; 1];
            unsafe {
                bl_graphs_batch_modularity(
                    graphs,
                    labels.as_ptr(),
                    labels.len(),
                    1.0,
                    OBJ_MODULARITY,
                    -1,
                    0,
                    score.as_mut_ptr(),
                );
            }
            score[0]
        };

        let q_compact = eval(&[0, 0, 1, 1]);
        let q_uncompacted = eval(&[10, 10, -5, -5]);
        let q_extreme = eval(&[-1_000_000_000, -1_000_000_000, 2_000_000_000, 2_000_000_000]);

        assert!((q_compact - (1.0 / 6.0)).abs() < 1e-12);
        assert!((q_uncompacted - q_compact).abs() < 1e-12);
        assert!((q_extreme - q_compact).abs() < 1e-12);
    }
}
