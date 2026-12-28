//! Pure graph-theoretic walk-cover kernels (`NonBranchingWalker`, `SafeWalker`, `EulerianWalker`, `PostmanWalker`).
//!
//! Operates uniformly over directed `Graphs` (`V`-state graphs) and bidirected `Assemblies`/`Genomes`
//! (`2V`-pole skew-symmetric state graphs) with canonical reverse-complement twin deduplication.

mod postman;
mod safe;

use crate::graph::ops::extract_edge_weight;
use crate::soa::buf::{BlBuf, BlGraphsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use std::collections::HashSet;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlWalkCfg {
    pub algo: u8,
    pub bidir_mode: u8,
    pub cover_nodes: u8,
    pub close_tips: u8,
    pub deduplicate_twins: u8,
    pub use_weights: u8,
    pub has_node_weights: u8,
    pub weight_shift: i32,
    pub weight_max: u32,
    pub break_cost: i64,
    pub max_hops: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlWalksResult {
    pub nodes: BlBuf,
    pub strands: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
    pub graph_indices: BlBuf,
    pub is_circular: BlBuf,
}

impl BlWalksResult {
    pub const fn empty() -> Self {
        Self {
            nodes: BlBuf::empty::<i32>(),
            strands: BlBuf::empty::<i8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            graph_indices: BlBuf::empty::<u32>(),
            is_circular: BlBuf::empty::<u8>(),
        }
    }
}

pub(super) struct RawWalk {
    pub(super) states: Vec<u32>,
    pub(super) is_circular: bool,
}

pub(super) struct StateGraph {
    pub(super) n_nodes: usize,
    pub(super) n_states: usize,
    pub(super) bidir: bool,
    pub(super) out_ptr: Vec<usize>,
    pub(super) out_tgt: Vec<u32>,
    pub(super) out_wt: Vec<i64>,
    pub(super) out_twin: Vec<u32>,
    pub(super) in_deg_arr: Vec<usize>,
    pub(super) node_weights: Vec<i64>,
    pub(super) has_node_weights: bool,
}

impl StateGraph {
    #[inline]
    pub(super) fn out_deg(&self, x: usize) -> usize {
        self.out_ptr[x + 1] - self.out_ptr[x]
    }

    #[inline]
    pub(super) fn in_deg(&self, x: usize) -> usize {
        self.in_deg_arr[x]
    }

    #[inline]
    pub(super) fn state_node(&self, x: u32) -> usize {
        if self.bidir {
            (x >> 1) as usize
        } else {
            x as usize
        }
    }

    #[inline]
    pub(super) fn state_strand(&self, x: u32) -> i8 {
        if self.bidir && (x & 1) != 0 { -1 } else { 1 }
    }

    pub(super) fn emit_isolated_nodes(&self, out: &mut Vec<RawWalk>) {
        for v in 0..self.n_nodes {
            let isolated = if self.bidir {
                self.out_deg(2 * v) == 0
                    && self.in_deg(2 * v) == 0
                    && self.out_deg(2 * v + 1) == 0
                    && self.in_deg(2 * v + 1) == 0
            } else {
                self.out_deg(v) == 0 && self.in_deg(v) == 0
            };
            if isolated {
                let st = if self.bidir { (2 * v) as u32 } else { v as u32 };
                out.push(RawWalk {
                    states: vec![st],
                    is_circular: false,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        n_s: usize,
        n_e: usize,
        edge_indptr: &[u32],
        edge_targets: &[u32],
        edge_types: &[u32],
        graph_node_weights: &[i64],
        cfg: &BlWalkCfg,
    ) -> Self {
        let n_nodes = n_e.saturating_sub(n_s);
        let bidir = cfg.bidir_mode != 0;
        let n_states = if bidir { n_nodes * 2 } else { n_nodes };
        let use_w = cfg.use_weights != 0;
        let has_nw = cfg.has_node_weights != 0 && graph_node_weights.len() >= n_nodes;
        let node_weights = if has_nw {
            graph_node_weights[..n_nodes].to_vec()
        } else {
            vec![1i64; n_nodes]
        };

        let mut raw_edges = Vec::<(u32, u32, i64)>::new();
        for u in 0..n_nodes {
            let es = edge_indptr[n_s + u] as usize;
            let ee = edge_indptr[n_s + u + 1] as usize;
            for k in es..ee {
                let gv = edge_targets[k] as usize;
                if gv < n_s || gv >= n_e {
                    continue;
                }
                let v = gv - n_s;
                let et = edge_types[k];
                let w = if use_w {
                    extract_edge_weight(et, cfg.weight_shift, cfg.weight_max) as i64
                } else {
                    1
                };
                let (x, y) = match cfg.bidir_mode {
                    1 => {
                        let sr = (et >> 1) & 1;
                        let tr = (et >> 2) & 1;
                        ((2 * u as u32) + sr, (2 * v as u32) + tr)
                    }
                    2 => {
                        let s3 = (et >> 1) & 1;
                        let t3 = (et >> 2) & 1;
                        ((2 * u as u32) + (1 - s3), (2 * v as u32) + t3)
                    }
                    _ => (u as u32, v as u32),
                };
                raw_edges.push((x, y, w));
            }
        }

        if bidir && !raw_edges.is_empty() {
            raw_edges.sort_unstable_by_key(|&(x, y, _)| (x, y));
            let mut extra = Vec::<(u32, u32, i64)>::new();
            let mut i = 0usize;
            while i < raw_edges.len() {
                let (x, y, w) = raw_edges[i];
                let mut j = i + 1;
                while j < raw_edges.len() && raw_edges[j].0 == x && raw_edges[j].1 == y {
                    j += 1;
                }
                let tx = y ^ 1;
                let ty = x ^ 1;
                if (tx, ty) != (x, y) {
                    let count_fwd = j - i;
                    let lo = raw_edges.partition_point(|&(a, b, _)| (a, b) < (tx, ty));
                    let mut hi = lo;
                    while hi < raw_edges.len() && raw_edges[hi].0 == tx && raw_edges[hi].1 == ty {
                        hi += 1;
                    }
                    let count_rev = hi - lo;
                    for _ in count_rev..count_fwd {
                        extra.push((tx, ty, w));
                    }
                }
                i = j;
            }
            if !extra.is_empty() {
                raw_edges.extend(extra);
                raw_edges.sort_unstable_by_key(|&(x, y, _)| (x, y));
            }
        } else {
            raw_edges.sort_unstable_by_key(|&(x, y, _)| (x, y));
        }

        let n_arcs = raw_edges.len();
        let mut out_ptr = vec![0usize; n_states + 1];
        for &(x, _, _) in &raw_edges {
            out_ptr[x as usize + 1] += 1;
        }
        for s in 0..n_states {
            out_ptr[s + 1] += out_ptr[s];
        }
        let mut out_tgt = Vec::with_capacity(n_arcs);
        let mut out_wt = Vec::with_capacity(n_arcs);
        for &(_, y, w) in &raw_edges {
            out_tgt.push(y);
            out_wt.push(w);
        }

        let mut out_twin = vec![u32::MAX; n_arcs];
        if bidir && n_arcs > 0 {
            let mut cur_run_start = 0usize;
            while cur_run_start < n_arcs {
                let (x, y, _) = raw_edges[cur_run_start];
                let mut cur_run_end = cur_run_start + 1;
                while cur_run_end < n_arcs
                    && raw_edges[cur_run_end].0 == x
                    && raw_edges[cur_run_end].1 == y
                {
                    cur_run_end += 1;
                }
                let tx = y ^ 1;
                let ty = x ^ 1;
                if (tx, ty) == (x, y) {
                    for (idx, slot) in out_twin
                        .iter_mut()
                        .enumerate()
                        .take(cur_run_end)
                        .skip(cur_run_start)
                    {
                        *slot = idx as u32;
                    }
                } else {
                    let twin_base = raw_edges.partition_point(|&(a, b, _)| (a, b) < (tx, ty));
                    for k in 0..(cur_run_end - cur_run_start) {
                        out_twin[cur_run_start + k] = (twin_base + k) as u32;
                    }
                }
                cur_run_start = cur_run_end;
            }
        }

        let mut in_deg_arr = vec![0usize; n_states];
        for &y in &out_tgt {
            in_deg_arr[y as usize] += 1;
        }

        Self {
            n_nodes,
            n_states,
            bidir,
            out_ptr,
            out_tgt,
            out_wt,
            out_twin,
            in_deg_arr,
            node_weights,
            has_node_weights: has_nw,
        }
    }
}

pub(super) fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Group active nodes and arcs into weakly connected components via Union-Find.
pub(super) fn group_weak_components(
    n_u: usize,
    n_arcs: usize,
    arc_endpoints: impl Fn(usize) -> Option<(usize, usize)>,
) -> (Vec<usize>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut parent: Vec<usize> = (0..n_u).collect();
    let mut active = vec![false; n_u];
    for ai in 0..n_arcs {
        if let Some((u, v)) = arc_endpoints(ai) {
            active[u] = true;
            active[v] = true;
            let ru = uf_find(&mut parent, u);
            let rv = uf_find(&mut parent, v);
            if ru != rv {
                parent[rv] = ru;
            }
        }
    }
    let mut comp_of = vec![usize::MAX; n_u];
    let mut comp_nodes = Vec::<Vec<usize>>::new();
    for u in 0..n_u {
        if !active[u] {
            continue;
        }
        let r = uf_find(&mut parent, u);
        if comp_of[r] == usize::MAX {
            comp_of[r] = comp_nodes.len();
            comp_nodes.push(Vec::new());
        }
        let cid = comp_of[r];
        comp_of[u] = cid;
        comp_nodes[cid].push(u);
    }
    let mut comp_arcs = vec![Vec::<usize>::new(); comp_nodes.len()];
    for ai in 0..n_arcs {
        if let Some((u, _)) = arc_endpoints(ai) {
            comp_arcs[comp_of[u]].push(ai);
        }
    }
    (comp_of, comp_nodes, comp_arcs)
}

/// Convert an arc index sequence into a `RawWalk` for either node-cover or edge-cover mode.
pub(super) fn raw_walk_from_arcs(
    arc_ids: &[usize],
    cover_nodes: bool,
    is_circular: bool,
    endpoints_of: impl Fn(usize) -> (u32, u32),
    payload_of: impl Fn(usize) -> u32,
) -> Option<RawWalk> {
    if arc_ids.is_empty() {
        return None;
    }
    let states: Vec<u32> = if cover_nodes {
        arc_ids
            .iter()
            .filter_map(|&ai| {
                let p = payload_of(ai);
                (p != u32::MAX).then_some(p)
            })
            .collect()
    } else if is_circular {
        arc_ids.iter().map(|&ai| endpoints_of(ai).0).collect()
    } else {
        let mut s = Vec::with_capacity(arc_ids.len() + 1);
        s.push(endpoints_of(arc_ids[0]).0);
        for &ai in arc_ids {
            s.push(endpoints_of(ai).1);
        }
        s
    };
    (!states.is_empty()).then_some(RawWalk {
        states,
        is_circular,
    })
}

/// Booth's `O(m)` lexicographically minimal cyclic rotation of `seq`.
pub(super) fn canonical_rotation(seq: &[u32]) -> Vec<u32> {
    let n = seq.len();
    if n <= 1 {
        return seq.to_vec();
    }
    let mut f = vec![usize::MAX; 2 * n];
    let mut k = 0usize;
    for j in 1..(2 * n) {
        let sj = seq[j % n];
        let mut i = f[j - k - 1];
        while i != usize::MAX && sj != seq[(k + i + 1) % n] {
            if sj < seq[(k + i + 1) % n] {
                k = j - i - 1;
            }
            i = f[i];
        }
        if i == usize::MAX && sj != seq[(k + i.wrapping_add(1)) % n] {
            if sj < seq[(k + i.wrapping_add(1)) % n] {
                k = j;
            }
            f[j - k] = usize::MAX;
        } else {
            f[j - k] = i.wrapping_add(1);
        }
    }
    let rot = k % n;
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(&seq[rot..]);
    out.extend_from_slice(&seq[..rot]);
    out
}

pub(super) fn finalize_walks(
    walks: Vec<RawWalk>,
    bidir: bool,
    deduplicate_twins: bool,
) -> Vec<RawWalk> {
    let mut seen = HashSet::<(bool, Vec<u32>)>::with_capacity(walks.len());
    let mut out = Vec::with_capacity(walks.len());
    for w in walks {
        if w.states.is_empty() {
            continue;
        }
        let mut canon = if w.is_circular {
            canonical_rotation(&w.states)
        } else {
            w.states
        };
        if bidir && deduplicate_twins {
            let rev_raw: Vec<u32> = canon.iter().rev().map(|&s| s ^ 1).collect();
            let twin = if w.is_circular {
                canonical_rotation(&rev_raw)
            } else {
                rev_raw
            };
            if twin < canon {
                canon = twin;
            }
        }
        if seen.insert((w.is_circular, canon.clone())) {
            out.push(RawWalk {
                states: canon,
                is_circular: w.is_circular,
            });
        }
    }
    out
}

/// Maximal 1-to-1 non-branching walks (`out_deg(x) == 1 && in_deg(y) == 1`) and isolated pure cycles.
fn walk_non_branching(sg: &StateGraph) -> Vec<RawWalk> {
    let s = sg.n_states;
    if s == 0 {
        return Vec::new();
    }
    let mut next_c = vec![u32::MAX; s];
    let mut prev_c = vec![u32::MAX; s];
    for x in 0..s {
        if sg.out_deg(x) == 1 {
            let y = sg.out_tgt[sg.out_ptr[x]] as usize;
            if sg.in_deg(y) == 1 && (!sg.bidir || y != (x ^ 1)) {
                next_c[x] = y as u32;
                prev_c[y] = x as u32;
            }
        }
    }

    let mut visited = vec![false; s];
    let mut walks = Vec::<RawWalk>::new();

    // Linear maximal chains starting at non-contractible entries
    for x in 0..s {
        if prev_c[x] != u32::MAX {
            continue;
        }
        let mut states = Vec::new();
        let mut cur = x;
        while !visited[cur] {
            visited[cur] = true;
            states.push(cur as u32);
            let nxt = next_c[cur];
            if nxt == u32::MAX {
                break;
            }
            cur = nxt as usize;
        }
        walks.push(RawWalk {
            states,
            is_circular: false,
        });
    }

    // Pure isolated cycles where every state has in_deg == out_deg == 1
    for x in 0..s {
        if visited[x] {
            continue;
        }
        let mut states = Vec::new();
        let mut cur = x;
        while !visited[cur] {
            visited[cur] = true;
            states.push(cur as u32);
            let nxt = next_c[cur];
            if nxt == u32::MAX {
                break;
            }
            cur = nxt as usize;
        }
        walks.push(RawWalk {
            states,
            is_circular: true,
        });
    }

    walks
}

fn run_single_graph(
    n_s: usize,
    n_e: usize,
    edge_indptr: &[u32],
    edge_targets: &[u32],
    edge_types: &[u32],
    graph_node_weights: &[i64],
    cfg: &BlWalkCfg,
) -> Vec<(Vec<i32>, Vec<i8>, bool)> {
    if n_e <= n_s || n_e >= edge_indptr.len() {
        return Vec::new();
    }
    let sg = StateGraph::build(
        n_s,
        n_e,
        edge_indptr,
        edge_targets,
        edge_types,
        graph_node_weights,
        cfg,
    );
    if sg.n_nodes == 0 {
        return Vec::new();
    }
    let dedup = cfg.deduplicate_twins != 0;
    let raw = match cfg.algo {
        0 => walk_non_branching(&sg),
        1 => safe::walk_safe(&sg, cfg.cover_nodes != 0, cfg.close_tips != 0),
        2 => postman::walk_eulerian_or_postman(&sg, cfg.cover_nodes != 0, false, 0, 0, dedup),
        3 => postman::walk_eulerian_or_postman(
            &sg,
            cfg.cover_nodes != 0,
            true,
            cfg.break_cost.max(0),
            cfg.max_hops,
            dedup,
        ),
        _ => Vec::new(),
    };
    let final_walks = finalize_walks(raw, sg.bidir, dedup);
    final_walks
        .into_iter()
        .map(|w| {
            let nodes: Vec<i32> = w
                .states
                .iter()
                .map(|&st| sg.state_node(st) as i32)
                .collect();
            let strands: Vec<i8> = w.states.iter().map(|&st| sg.state_strand(st)).collect();
            (nodes, strands, w.is_circular)
        })
        .collect()
}

#[inline]
fn nw_slice_for(
    node_weights: &[i64],
    has_nw: bool,
    base_node: usize,
    end_node: usize,
    active_nodes: usize,
    n_s: usize,
    n_e: usize,
) -> &[i64] {
    if !has_nw || n_e <= n_s {
        &[]
    } else if node_weights.len() >= end_node {
        &node_weights[n_s..n_e]
    } else if node_weights.len() == active_nodes {
        &node_weights[n_s - base_node..n_e - base_node]
    } else {
        &[]
    }
}

// C-ABI Entry Point ---------------------------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_graphs_walk(
    graphs: BlGraphsView,
    node_weights_ptr: *const i64,
    nw_len: usize,
    cfg_ptr: *const BlWalkCfg,
    out: *mut BlWalksResult,
) {
    if out.is_null() {
        return;
    }
    let n_graphs = graphs.n_graphs;
    if n_graphs == 0 || graphs.node_offsets.is_null() || cfg_ptr.is_null() {
        unsafe {
            *out = BlWalksResult::empty();
        }
        return;
    }
    let cfg = unsafe { *cfg_ptr };
    let node_offsets = unsafe { graphs.node_offsets_slice() };
    let edge_indptr = unsafe { graphs.edge_indptr_slice() };
    let edge_targets = unsafe { graphs.edge_targets_slice() };
    let edge_types = unsafe { graphs.edge_types_slice() };
    let node_weights = unsafe { slice_or_empty(node_weights_ptr, nw_len) };
    let base_node = node_offsets[0] as usize;
    let end_node = node_offsets[n_graphs] as usize;
    let active_nodes = end_node.saturating_sub(base_node);
    let has_nw = cfg.has_node_weights != 0;

    let mut per_graph: Vec<Vec<(Vec<i32>, Vec<i8>, bool)>> = vec![Vec::new(); n_graphs];
    if n_graphs == 1 {
        let n_s = node_offsets[0] as usize;
        let n_e = node_offsets[1] as usize;
        let g_nw = nw_slice_for(
            node_weights,
            has_nw,
            base_node,
            end_node,
            active_nodes,
            n_s,
            n_e,
        );
        per_graph[0] =
            run_single_graph(n_s, n_e, edge_indptr, edge_targets, edge_types, g_nw, &cfg);
    } else {
        let pg_ptr = SendMutPtr(per_graph.as_mut_ptr());
        parallel_for(n_graphs, 1, |start, end| {
            for g in start..end {
                let n_s = node_offsets[g] as usize;
                let n_e = node_offsets[g + 1] as usize;
                let g_nw = nw_slice_for(
                    node_weights,
                    has_nw,
                    base_node,
                    end_node,
                    active_nodes,
                    n_s,
                    n_e,
                );
                let res =
                    run_single_graph(n_s, n_e, edge_indptr, edge_targets, edge_types, g_nw, &cfg);
                unsafe {
                    *pg_ptr.ptr().add(g) = res;
                }
            }
        });
    }

    let n_walks: usize = per_graph.iter().map(Vec::len).sum();
    if n_walks == 0 {
        unsafe {
            *out = BlWalksResult::empty();
        }
        return;
    }
    let total_steps: usize = per_graph
        .iter()
        .flat_map(|gw| gw.iter())
        .map(|(ns, _, _)| ns.len())
        .sum();

    let mut nodes = Vec::<i32>::with_capacity(total_steps);
    let mut strands = Vec::<i8>::with_capacity(total_steps);
    let mut offsets = Vec::<i32>::with_capacity(n_walks);
    let mut lengths = Vec::<i32>::with_capacity(n_walks);
    let mut graph_indices = Vec::<u32>::with_capacity(n_walks);
    let mut is_circular = Vec::<u8>::with_capacity(n_walks);

    for (g, gw) in per_graph.into_iter().enumerate() {
        for (wn, ws, circ) in gw {
            let off = nodes.len() as i32;
            let len = wn.len() as i32;
            nodes.extend_from_slice(&wn);
            strands.extend_from_slice(&ws);
            offsets.push(off);
            lengths.push(len);
            graph_indices.push(g as u32);
            is_circular.push(u8::from(circ));
        }
    }

    unsafe {
        *out = BlWalksResult {
            nodes: BlBuf::from_vec(nodes),
            strands: BlBuf::from_vec(strands),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
            graph_indices: BlBuf::from_vec(graph_indices),
            is_circular: BlBuf::from_vec(is_circular),
        };
    }
}
