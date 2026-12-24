//! Iterative Tarjan strongly connected components and bounded multi-source sparse Dijkstra / BFS.

use crate::soa::buf::{BlCsrView, slice_mut_or_empty, slice_or_empty};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Iterative Tarjan strongly connected components over an abstract indexed digraph.
///
/// Writes reverse-topological component IDs `0 .. n_scc` into `scc_out[0..n]` and returns `n_scc`.
pub(crate) fn tarjan_scc_raw(
    n: usize,
    row_range: impl Fn(usize) -> (usize, usize),
    edge_target: impl Fn(usize, usize) -> Option<usize>,
    scc_out: &mut [u32],
) -> usize {
    if n == 0 {
        return 0;
    }
    let mut disc = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![0u8; n];
    let mut tarjan_stack = Vec::<usize>::with_capacity(n.min(4096));
    let mut dfs_stack = Vec::<(usize, usize, usize)>::with_capacity(n.min(4096));
    let mut timer = 0u32;
    let mut n_scc = 0u32;

    for start in 0..n {
        if disc[start] != u32::MAX {
            continue;
        }
        disc[start] = timer;
        low[start] = timer;
        timer += 1;
        tarjan_stack.push(start);
        on_stack[start] = 1;
        let (s0, e0) = row_range(start);
        dfs_stack.push((start, s0, e0));

        while let Some((u, pos, end)) = dfs_stack.last_mut() {
            let u = *u;
            let end = *end;
            let mut advanced = false;
            while *pos < end {
                let p = *pos;
                *pos = p + 1;
                if let Some(v) = edge_target(u, p) {
                    if disc[v] == u32::MAX {
                        disc[v] = timer;
                        low[v] = timer;
                        timer += 1;
                        tarjan_stack.push(v);
                        on_stack[v] = 1;
                        let (sv, ev) = row_range(v);
                        dfs_stack.push((v, sv, ev));
                        advanced = true;
                        break;
                    } else if on_stack[v] != 0 {
                        low[u] = low[u].min(disc[v]);
                    }
                }
            }
            if !advanced {
                dfs_stack.pop();
                if let Some(&(parent, _, _)) = dfs_stack.last() {
                    low[parent] = low[parent].min(low[u]);
                }
                if low[u] == disc[u] {
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = 0;
                        scc_out[w] = n_scc;
                        if w == u {
                            break;
                        }
                    }
                    n_scc += 1;
                }
            }
        }
    }
    n_scc as usize
}

/// Iterative (non-recursive) Tarjan strongly connected components in `O(N + nnz)` time.
///
/// Assigns contiguous `0 .. n_scc - 1` component labels in forward topological order
/// (every active directed edge `u -> v` satisfies `labels_out[u] <= labels_out[v]`).
pub fn csr_strongly_connected_components_core(
    n: usize,
    indptr: &[i32],
    indices: &[i32],
    values: &[f64],
    min_weight: f64,
    labels_out: &mut [i32],
) -> usize {
    if n == 0 {
        return 0;
    }
    let mut raw = vec![0u32; n];
    let n_scc = tarjan_scc_raw(
        n,
        |u| (indptr[u].max(0) as usize, indptr[u + 1].max(0) as usize),
        |_u, p| {
            let v = indices[p];
            (v >= 0 && (v as usize) < n && values[p] > min_weight).then_some(v as usize)
        },
        &mut raw,
    );
    let max_id = (n_scc as i32) - 1;
    for i in 0..n {
        labels_out[i] = max_id - (raw[i] as i32);
    }
    n_scc
}

/// Bounded multi-source shortest paths via level-ordered BFS (`unweighted`) or binary-heap Dijkstra.
///
/// Returns `1` when `!unweighted` and any stored active edge carries a negative or `NaN` weight;
/// returns `0` on success.
#[allow(clippy::too_many_arguments)]
pub fn csr_shortest_paths_core(
    n: usize,
    indptr: &[i32],
    indices: &[i32],
    values: &[f64],
    sources: &[i32],
    max_cost: f64,
    has_max_hops: bool,
    max_hops: usize,
    unweighted: bool,
    dist_out: &mut [f64],
    pred_out: &mut [i32],
    root_out: &mut [i32],
) -> i32 {
    dist_out.fill(f64::INFINITY);
    pred_out.fill(-1);
    root_out.fill(-1);
    if n == 0 {
        return 0;
    }

    if !unweighted {
        for u in 0..n {
            let s = indptr[u].max(0) as usize;
            let e = indptr[u + 1].max(0) as usize;
            for p in s..e {
                let v = indices[p];
                if v >= 0 && (v as usize) < n {
                    let w = values[p];
                    if w.is_nan() || w < 0.0 {
                        return 1;
                    }
                }
            }
        }
    }

    if sources.is_empty() || max_cost.is_nan() || max_cost < 0.0 {
        return 0;
    }

    let mut clean_sources: Vec<usize> = sources
        .iter()
        .copied()
        .filter(|&s| s >= 0 && (s as usize) < n)
        .map(|s| s as usize)
        .collect();
    if clean_sources.is_empty() {
        return 0;
    }
    clean_sources.sort_unstable();
    clean_sources.dedup();

    if unweighted {
        let mut cur_level = Vec::<usize>::with_capacity(clean_sources.len());
        let mut next_level = Vec::<usize>::new();
        for s in clean_sources {
            dist_out[s] = 0.0;
            pred_out[s] = -1;
            root_out[s] = s as i32;
            cur_level.push(s);
        }
        let mut hops = 0usize;
        while !cur_level.is_empty() {
            if has_max_hops && hops >= max_hops {
                break;
            }
            let nh = hops + 1;
            let nd = nh as f64;
            if nd > max_cost {
                break;
            }
            next_level.clear();
            for &u in &cur_level {
                let ru = root_out[u];
                let s = indptr[u].max(0) as usize;
                let e = indptr[u + 1].max(0) as usize;
                for p in s..e {
                    let v_i32 = indices[p];
                    if v_i32 < 0 {
                        continue;
                    }
                    let v = v_i32 as usize;
                    if v >= n {
                        continue;
                    }
                    if dist_out[v].is_infinite() {
                        dist_out[v] = nd;
                        pred_out[v] = u as i32;
                        root_out[v] = ru;
                        next_level.push(v);
                    } else if dist_out[v] == nd
                        && (ru < root_out[v] || (ru == root_out[v] && (u as i32) < pred_out[v]))
                    {
                        pred_out[v] = u as i32;
                        root_out[v] = ru;
                    }
                }
            }
            std::mem::swap(&mut cur_level, &mut next_level);
            hops = nh;
        }
        return 0;
    }

    let mut best_hops = vec![usize::MAX; n];
    // Key: (dist_bits, hops_if_bounded, root, vertex)
    let mut heap = BinaryHeap::<Reverse<(u64, usize, i32, usize)>>::new();
    for s in clean_sources {
        dist_out[s] = 0.0;
        best_hops[s] = 0;
        pred_out[s] = -1;
        root_out[s] = s as i32;
        heap.push(Reverse((0.0f64.to_bits(), 0, s as i32, s)));
    }

    while let Some(Reverse((d_bits, kh, root, u))) = heap.pop() {
        let d = f64::from_bits(d_bits);
        if d > dist_out[u] {
            continue;
        }
        let bh = if has_max_hops { best_hops[u] } else { 0 };
        if d == dist_out[u] && (kh > bh || (kh == bh && root > root_out[u])) {
            continue;
        }
        if has_max_hops && kh >= max_hops {
            continue;
        }
        let nh = if has_max_hops { kh + 1 } else { 0 };
        let s = indptr[u].max(0) as usize;
        let e = indptr[u + 1].max(0) as usize;
        for p in s..e {
            let v_i32 = indices[p];
            if v_i32 < 0 {
                continue;
            }
            let v = v_i32 as usize;
            if v >= n {
                continue;
            }
            let raw_w = values[p];
            let w = if raw_w == 0.0 { 0.0 } else { raw_w };
            let raw_nd = d + w;
            let nd = if raw_nd == 0.0 { 0.0 } else { raw_nd };
            if nd > max_cost {
                continue;
            }
            let v_bh = if has_max_hops { best_hops[v] } else { 0 };
            let better = nd < dist_out[v]
                || (nd == dist_out[v]
                    && (nh < v_bh
                        || (nh == v_bh
                            && (root < root_out[v]
                                || (root == root_out[v] && (u as i32) < pred_out[v])))));
            if better {
                dist_out[v] = nd;
                best_hops[v] = nh;
                pred_out[v] = u as i32;
                root_out[v] = root;
                heap.push(Reverse((nd.to_bits(), nh, root, v)));
            }
        }
    }
    0
}

/// Generation-stamped reusable integer-cost bounded Dijkstra workspace for local neighborhood queries.
///
/// Touches only vertices visited within `(max_cost, max_hops)` per search, avoiding `O(N)` array
/// clears across thousands of surplus/deficit pole queries in `PostmanWalker`.
pub(crate) struct StampDijkstra {
    visit_gen: Vec<u32>,
    cur_gen: u32,
    pub(crate) dist: Vec<i64>,
    pub(crate) hops: Vec<u32>,
    pub(crate) pred_node: Vec<u32>,
    pub(crate) pred_arc: Vec<u32>,
    heap: BinaryHeap<Reverse<(i64, u32)>>,
}

impl StampDijkstra {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            visit_gen: vec![0u32; n],
            cur_gen: 0,
            dist: vec![0i64; n],
            hops: vec![0u32; n],
            pred_node: vec![u32::MAX; n],
            pred_arc: vec![u32::MAX; n],
            heap: BinaryHeap::new(),
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        if self.cur_gen == u32::MAX {
            self.visit_gen.fill(0);
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
        self.cur_gen
    }

    /// Run bounded integer-cost Dijkstra from `start`, invoking `on_settle(node, cost)` for each
    /// settled node strictly within `cost <= max_cost` and `hops <= max_hops`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_from<F>(
        &mut self,
        start: usize,
        max_cost: i64,
        max_hops: usize,
        indptr: &[usize],
        targets: &[u32],
        weights: &[i64],
        arc_ids: &[u32],
        mut on_settle: F,
    ) where
        F: FnMut(usize, i64, &Self),
    {
        if max_cost < 0 || start >= self.visit_gen.len() {
            return;
        }
        let stamp = self.next_stamp();
        self.heap.clear();
        self.visit_gen[start] = stamp;
        self.dist[start] = 0;
        self.hops[start] = 0;
        self.pred_node[start] = u32::MAX;
        self.pred_arc[start] = u32::MAX;
        self.heap.push(Reverse((0i64, start as u32)));

        while let Some(Reverse((d, u_u32))) = self.heap.pop() {
            let u = u_u32 as usize;
            if self.visit_gen[u] != stamp || d > self.dist[u] {
                continue;
            }
            if u != start {
                on_settle(u, d, self);
            }
            let h = self.hops[u] as usize;
            if h >= max_hops {
                continue;
            }
            let nh = (h + 1) as u32;
            for p in indptr[u]..indptr[u + 1] {
                let v = targets[p] as usize;
                let w = weights[p].max(0);
                let nd = d.saturating_add(w);
                if nd > max_cost {
                    continue;
                }
                let seen = self.visit_gen[v] == stamp;
                if !seen || nd < self.dist[v] || (nd == self.dist[v] && nh < self.hops[v]) {
                    self.visit_gen[v] = stamp;
                    self.dist[v] = nd;
                    self.hops[v] = nh;
                    self.pred_node[v] = u as u32;
                    self.pred_arc[v] = arc_ids[p];
                    self.heap.push(Reverse((nd, v as u32)));
                }
            }
        }
    }

    /// Reconstruct the arc-ID sequence from `start` to `target` in forward traversal order.
    pub(crate) fn trace_arcs(&self, start: usize, target: usize, out: &mut Vec<u32>) {
        out.clear();
        let mut cur = target;
        while cur != start && cur < self.pred_node.len() {
            let p = self.pred_node[cur];
            if p == u32::MAX {
                out.clear();
                return;
            }
            out.push(self.pred_arc[cur]);
            cur = p as usize;
        }
        out.reverse();
    }
}

// C-ABI Entry Points --------------------------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_strongly_connected_components(
    a: BlCsrView,
    min_weight: f64,
    labels_out_ptr: *mut i32,
) -> usize {
    if a.n_rows == 0 || labels_out_ptr.is_null() {
        return 0;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let labels = unsafe { slice_mut_or_empty(labels_out_ptr, a.n_rows) };
    csr_strongly_connected_components_core(a.n_rows, ip, ix, vl, min_weight, labels)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_shortest_paths(
    a: BlCsrView,
    sources_ptr: *const i32,
    n_sources: usize,
    max_cost: f64,
    has_max_hops: u8,
    max_hops: usize,
    unweighted: u8,
    dist_out_ptr: *mut f64,
    pred_out_ptr: *mut i32,
    root_out_ptr: *mut i32,
) -> i32 {
    if a.n_rows == 0 || dist_out_ptr.is_null() || pred_out_ptr.is_null() || root_out_ptr.is_null() {
        return 0;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let sources = unsafe { slice_or_empty(sources_ptr, n_sources) };
    let dist_out = unsafe { slice_mut_or_empty(dist_out_ptr, a.n_rows) };
    let pred_out = unsafe { slice_mut_or_empty(pred_out_ptr, a.n_rows) };
    let root_out = unsafe { slice_mut_or_empty(root_out_ptr, a.n_rows) };
    csr_shortest_paths_core(
        a.n_rows,
        ip,
        ix,
        vl,
        sources,
        max_cost,
        has_max_hops != 0,
        max_hops,
        unweighted != 0,
        dist_out,
        pred_out,
        root_out,
    )
}
