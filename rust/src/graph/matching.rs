//! Sparse Attributed Graph Matching (`SparseFAQ`) via Frank-Wolfe optimization over sparse
//! candidate correspondences (`Rayon`-batched `Graphs` pairs).

use crate::graph::ops::extract_edge_weight;
use crate::soa::buf::{BlBuf, BlCsrView, BlGraphsView, slice_or_empty};
use crate::soa::pool::parallel_map_init;

pub mod dense;
pub mod sparse;

use dense::faq_solve_dense;
use sparse::{FaqThreadScratch, faq_solve_sparse};

// 1. C-ABI Output Structs & Core Parameters ---------------------------------------------------------------------------

#[repr(C)]
pub struct BlGraphMatchingsResult {
    pub scores: BlBuf,
    pub edge_scores: BlBuf,
    pub node_scores: BlBuf,
    pub iterations: BlBuf,
    pub query_nodes: BlBuf,
    pub target_nodes: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
}

impl BlGraphMatchingsResult {
    #[inline]
    fn empty() -> Self {
        Self {
            scores: BlBuf::empty::<f64>(),
            edge_scores: BlBuf::empty::<f64>(),
            node_scores: BlBuf::empty::<f64>(),
            iterations: BlBuf::empty::<i32>(),
            query_nodes: BlBuf::empty::<i32>(),
            target_nodes: BlBuf::empty::<i32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
        }
    }

    fn from_outcomes(outcomes: Vec<FaqOutcome>) -> Self {
        let n_pairs = outcomes.len();
        let total_matched: usize = outcomes.iter().map(|o| o.query_nodes.len()).sum();
        let mut scores = Vec::with_capacity(n_pairs);
        let mut edge_scores = Vec::with_capacity(n_pairs);
        let mut node_scores = Vec::with_capacity(n_pairs);
        let mut iterations = Vec::with_capacity(n_pairs);
        let mut offsets = Vec::with_capacity(n_pairs);
        let mut lengths = Vec::with_capacity(n_pairs);
        let mut query_nodes = Vec::with_capacity(total_matched);
        let mut target_nodes = Vec::with_capacity(total_matched);

        for o in outcomes {
            scores.push(o.score);
            edge_scores.push(o.edge_score);
            node_scores.push(o.node_score);
            iterations.push(o.iterations);
            offsets.push(query_nodes.len() as i32);
            lengths.push(o.query_nodes.len() as i32);
            query_nodes.extend_from_slice(&o.query_nodes);
            target_nodes.extend_from_slice(&o.target_nodes);
        }

        Self {
            scores: BlBuf::from_vec(scores),
            edge_scores: BlBuf::from_vec(edge_scores),
            node_scores: BlBuf::from_vec(node_scores),
            iterations: BlBuf::from_vec(iterations),
            query_nodes: BlBuf::from_vec(query_nodes),
            target_nodes: BlBuf::from_vec(target_nodes),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct FaqParams {
    pub(super) max_iter: usize,
    pub(super) tol: f64,
    pub(super) max_cardinality: bool,
    pub(super) min_gain: f64,
}

pub(super) struct FaqOutcome {
    pub(super) score: f64,
    pub(super) edge_score: f64,
    pub(super) node_score: f64,
    pub(super) iterations: i32,
    pub(super) query_nodes: Vec<i32>,
    pub(super) target_nodes: Vec<i32>,
}

impl FaqOutcome {
    #[inline]
    pub(super) fn empty() -> Self {
        Self {
            score: 0.0,
            edge_score: 0.0,
            node_score: 0.0,
            iterations: 0,
            query_nodes: Vec::new(),
            target_nodes: Vec::new(),
        }
    }
}

// 2. Attributed Outgoing + Incoming Local Graph Representation & Edge Kernels -----------------------------------------

#[derive(Clone, Copy)]
pub(super) struct AttrEdge {
    pub(super) nbr: u32,
    pub(super) tag: u32,
    pub(super) weight: f64,
    pub(super) undirected: bool,
}

pub(super) struct AttrAdj {
    pub(super) out_ip: Vec<usize>,
    pub(super) out_edges: Vec<AttrEdge>,
    pub(super) in_ip: Vec<usize>,
    pub(super) in_edges: Vec<AttrEdge>,
}

impl AttrAdj {
    pub(super) fn new() -> Self {
        Self {
            out_ip: Vec::new(),
            out_edges: Vec::new(),
            in_ip: Vec::new(),
            in_edges: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from_graph_span(
        &mut self,
        n_s: usize,
        n_e: usize,
        edge_indptr: &[u32],
        edge_targets: &[u32],
        edge_types: &[u32],
        edge_mask: u32,
        weight_shift: i32,
        weight_max: u32,
    ) {
        let n_v = n_e.saturating_sub(n_s);
        self.out_ip.clear();
        self.out_ip.resize(n_v + 1, 0);
        self.in_ip.clear();
        self.in_ip.resize(n_v + 1, 0);

        for u in 0..n_v {
            let s = edge_indptr[n_s + u] as usize;
            let e = edge_indptr[n_s + u + 1] as usize;
            for k in s..e {
                let gv = edge_targets[k] as usize;
                if gv >= n_s && gv < n_e {
                    let v = gv - n_s;
                    self.out_ip[u + 1] += 1;
                    self.in_ip[v + 1] += 1;
                }
            }
        }
        for u in 0..n_v {
            self.out_ip[u + 1] += self.out_ip[u];
            self.in_ip[u + 1] += self.in_ip[u];
        }
        let total = self.out_ip[n_v];
        let zero_e = AttrEdge {
            nbr: 0,
            tag: 0,
            weight: 0.0,
            undirected: false,
        };
        self.out_edges.clear();
        self.out_edges.resize(total, zero_e);
        self.in_edges.clear();
        self.in_edges.resize(total, zero_e);

        let mut out_cur = self.out_ip[..n_v].to_vec();
        let mut in_cur = self.in_ip[..n_v].to_vec();
        for u in 0..n_v {
            let s = edge_indptr[n_s + u] as usize;
            let e = edge_indptr[n_s + u + 1] as usize;
            for k in s..e {
                let gv = edge_targets[k] as usize;
                if gv >= n_s && gv < n_e {
                    let v = gv - n_s;
                    let et = edge_types[k];
                    let w = extract_edge_weight(et, weight_shift, weight_max) as f64;
                    let tag = et & edge_mask;
                    let undirected = (et & 1) == 0;
                    self.out_edges[out_cur[u]] = AttrEdge {
                        nbr: v as u32,
                        tag,
                        weight: w,
                        undirected,
                    };
                    out_cur[u] += 1;
                    self.in_edges[in_cur[v]] = AttrEdge {
                        nbr: u as u32,
                        tag,
                        weight: w,
                        undirected,
                    };
                    in_cur[v] += 1;
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct GraphEdgeKernel {
    edge_weight: f64,
}

impl GraphEdgeKernel {
    #[inline(always)]
    pub(super) fn compat(self, e1: AttrEdge, e2: AttrEdge) -> f64 {
        if e1.tag == e2.tag {
            let sym = if e1.undirected && e2.undirected {
                0.5
            } else {
                1.0
            };
            self.edge_weight * sym * e1.weight * e2.weight
        } else {
            0.0
        }
    }

    #[inline(always)]
    pub(super) fn pair_scale(self, t1: u32, u1: bool, t2: u32, u2: bool) -> f64 {
        if t1 == t2 {
            let sym = if u1 && u2 { 0.5 } else { 1.0 };
            self.edge_weight * sym
        } else {
            0.0
        }
    }
}

// 3. C-ABI FFI Entry Point --------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_graphs_faq_match_pairs(
    queries: BlGraphsView,
    q_labels_ptr: *const u32,
    q_labels_len: usize,
    targets: BlGraphsView,
    t_labels_ptr: *const u32,
    t_labels_len: usize,
    pair_q_ptr: *const u32,
    pair_t_ptr: *const u32,
    n_pairs: usize,
    has_sim: u8,
    sim: BlCsrView,
    has_label_sim: u8,
    label_sim: BlCsrView,
    has_seeds: u8,
    seeds_csr: BlCsrView,
    q_node_weights_ptr: *const f64,
    q_nw_len: usize,
    t_node_weights_ptr: *const f64,
    t_nw_len: usize,
    q_weight_shift: i32,
    q_weight_max: u32,
    t_weight_shift: i32,
    t_weight_max: u32,
    node_mask: u32,
    edge_mask: u32,
    ignore_zero_labels: u8,
    max_iter: usize,
    tol: f64,
    max_cardinality: u8,
    min_gain: f64,
    node_weight: f64,
    edge_weight: f64,
    score_only: u8,
    out: *mut BlGraphMatchingsResult,
) {
    if out.is_null() {
        return;
    }
    let n_q_graphs = queries.n_graphs;
    let n_t_graphs = targets.n_graphs;
    if n_pairs == 0
        || n_q_graphs == 0
        || n_t_graphs == 0
        || queries.node_offsets.is_null()
        || targets.node_offsets.is_null()
        || pair_q_ptr.is_null()
        || pair_t_ptr.is_null()
    {
        unsafe { *out = BlGraphMatchingsResult::empty() };
        return;
    }

    let q_no = unsafe { queries.node_offsets_slice() };
    let q_nt = unsafe { queries.node_types_slice() };
    let q_ip = unsafe { queries.edge_indptr_slice() };
    let q_tg = unsafe { queries.edge_targets_slice() };
    let q_et = unsafe { queries.edge_types_slice() };
    let q_lbl = if !q_labels_ptr.is_null() && q_labels_len > 0 {
        Some(unsafe { slice_or_empty(q_labels_ptr, q_labels_len) })
    } else {
        None
    };

    let t_no = unsafe { targets.node_offsets_slice() };
    let t_nt = unsafe { targets.node_types_slice() };
    let t_ip = unsafe { targets.edge_indptr_slice() };
    let t_tg = unsafe { targets.edge_targets_slice() };
    let t_et = unsafe { targets.edge_types_slice() };
    let t_lbl = if !t_labels_ptr.is_null() && t_labels_len > 0 {
        Some(unsafe { slice_or_empty(t_labels_ptr, t_labels_len) })
    } else {
        None
    };

    let q_nw = if !q_node_weights_ptr.is_null() && q_nw_len > 0 {
        Some(unsafe { slice_or_empty(q_node_weights_ptr, q_nw_len) })
    } else {
        None
    };
    let t_nw = if !t_node_weights_ptr.is_null() && t_nw_len > 0 {
        Some(unsafe { slice_or_empty(t_node_weights_ptr, t_nw_len) })
    } else {
        None
    };

    let pair_q = unsafe { slice_or_empty(pair_q_ptr, n_pairs) };
    let pair_t = unsafe { slice_or_empty(pair_t_ptr, n_pairs) };
    let q_base = q_no[0] as usize;
    let t_base = t_no[0] as usize;
    let params = FaqParams {
        max_iter: max_iter.max(1),
        tol: tol.max(0.0),
        max_cardinality: max_cardinality != 0,
        min_gain,
    };
    let kernel = GraphEdgeKernel { edge_weight };
    let use_sparse = q_lbl.is_some() || t_lbl.is_some() || node_mask != 0;
    let ign_zero = ignore_zero_labels != 0;
    let s_only = score_only != 0;

    let outcomes = parallel_map_init(
        n_pairs,
        || (FaqThreadScratch::new(), Vec::<(usize, usize)>::new()),
        |(sc, seeds_buf), p_idx| {
            let qi = pair_q[p_idx] as usize;
            let ti = pair_t[p_idx] as usize;
            if qi >= n_q_graphs || ti >= n_t_graphs {
                return FaqOutcome::empty();
            }
            let qs = q_no[qi] as usize;
            let qe = q_no[qi + 1] as usize;
            let ts = t_no[ti] as usize;
            let te = t_no[ti + 1] as usize;
            let n1 = qe.saturating_sub(qs);
            let n2 = te.saturating_sub(ts);
            if n1 == 0 || n2 == 0 || qe >= q_ip.len() || te >= t_ip.len() {
                return FaqOutcome::empty();
            }

            sc.adj1.build_from_graph_span(
                qs,
                qe,
                q_ip,
                q_tg,
                q_et,
                edge_mask,
                q_weight_shift,
                q_weight_max,
            );
            sc.adj2.build_from_graph_span(
                ts,
                te,
                t_ip,
                t_tg,
                t_et,
                edge_mask,
                t_weight_shift,
                t_weight_max,
            );

            let q_rel_s = qs - q_base;
            let t_rel_s = ts - t_base;
            let q_w_slice = q_nw.and_then(|w| w.get(q_rel_s..q_rel_s + n1));
            let t_w_slice = t_nw.and_then(|w| w.get(t_rel_s..t_rel_s + n2));

            seeds_buf.clear();
            if has_seeds != 0 && seeds_csr.nnz > 0 {
                let sd_ip = unsafe { seeds_csr.indptr_slice() };
                let sd_ix = unsafe { seeds_csr.indices_slice() };
                let t_lo = t_rel_s as i32;
                let t_hi = (t_rel_s + n2) as i32;
                for u in 0..n1 {
                    let gr = q_rel_s + u;
                    if gr < seeds_csr.n_rows {
                        let s = sd_ip[gr].max(0) as usize;
                        let e = sd_ip[gr + 1].max(0) as usize;
                        let p = s + sd_ix[s..e].partition_point(|&col| col < t_lo);
                        if p < e && sd_ix[p] < t_hi {
                            seeds_buf.push((u, (sd_ix[p] - t_lo) as usize));
                        }
                    }
                }
            }

            if has_sim != 0 {
                sc.omega.build_from_global_sim_and_seeds(
                    q_rel_s,
                    n1,
                    t_rel_s,
                    n2,
                    q_w_slice,
                    t_w_slice,
                    sim,
                    node_weight,
                    seeds_buf,
                );
                faq_solve_sparse(n1, n2, kernel, seeds_buf, params, sc, s_only)
            } else if has_label_sim != 0 || use_sparse {
                let q_slice: &[u32] = if let Some(ql) = q_lbl {
                    let Some(s) = ql.get(q_rel_s..q_rel_s + n1) else {
                        return FaqOutcome::empty();
                    };
                    s
                } else {
                    let Some(q_nt_s) = q_nt.get(qs..qe) else {
                        return FaqOutcome::empty();
                    };
                    sc.q_lbl_buf.clear();
                    sc.q_lbl_buf.extend(q_nt_s.iter().map(|&v| v & node_mask));
                    &sc.q_lbl_buf
                };
                let t_slice: &[u32] = if let Some(tl) = t_lbl {
                    let Some(s) = tl.get(t_rel_s..t_rel_s + n2) else {
                        return FaqOutcome::empty();
                    };
                    s
                } else {
                    let Some(t_nt_s) = t_nt.get(ts..te) else {
                        return FaqOutcome::empty();
                    };
                    sc.t_lbl_buf.clear();
                    sc.t_lbl_buf.extend(t_nt_s.iter().map(|&v| v & node_mask));
                    &sc.t_lbl_buf
                };
                if has_label_sim != 0 {
                    sc.omega.build_from_label_sim(
                        q_slice,
                        t_slice,
                        q_w_slice,
                        t_w_slice,
                        label_sim,
                        ign_zero,
                        node_weight,
                        seeds_buf,
                        &mut sc.t_sorted,
                        &mut sc.omega_row_buf,
                    );
                } else {
                    sc.omega.build_from_labels(
                        q_slice,
                        t_slice,
                        q_w_slice,
                        t_w_slice,
                        ign_zero,
                        node_weight,
                        seeds_buf,
                        &mut sc.t_sorted,
                    );
                }
                faq_solve_sparse(n1, n2, kernel, seeds_buf, params, sc, s_only)
            } else {
                faq_solve_dense(
                    n1,
                    n2,
                    &sc.adj1,
                    &sc.adj2,
                    kernel,
                    seeds_buf,
                    params,
                    &mut sc.hungarian,
                    s_only,
                )
            }
        },
    );

    unsafe {
        *out = BlGraphMatchingsResult::from_outcomes(outcomes);
    }
}
