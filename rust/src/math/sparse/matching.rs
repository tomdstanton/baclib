//! Exact maximum-weight bipartite matching via Hungarian Dijkstra + Johnson potentials.

use crate::soa::buf::{BlBuf, BlCsrView};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

// 1. Lexicographic Reduced-Cost Ordering & Binary-Heap Item -----------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
struct LexCost(i32, f64);

impl LexCost {
    const ZERO: Self = Self(0, 0.0);
    const INF: Self = Self(i32::MAX / 4, f64::INFINITY);

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0, self.1 - rhs.1)
    }

    #[inline]
    fn clamp_nonneg(self) -> Self {
        if self.0 < 0 || (self.0 == 0 && self.1 < 0.0) {
            Self::ZERO
        } else {
            self
        }
    }
}

impl Eq for LexCost {}

impl PartialOrd for LexCost {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LexCost {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .cmp(&other.0)
            .then_with(|| self.1.total_cmp(&other.1))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MatchHeapItem(LexCost, u32);

impl PartialOrd for MatchHeapItem {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MatchHeapItem {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        other.0.cmp(&self.0).then_with(|| other.1.cmp(&self.1))
    }
}

// 2. Zero-Reallocation Reusable Sparse Hungarian Workspace ------------------------------------------------------------

pub(crate) struct SparseHungarianWorkspace {
    deg: Vec<usize>,
    head: Vec<usize>,
    cur: Vec<usize>,
    adj: Vec<(u32, f64)>,
    clean_head: Vec<usize>,
    adj_v: Vec<u32>,
    adj_w: Vec<f64>,
    pi_u: Vec<LexCost>,
    pi_v: Vec<LexCost>,
    match_u: Vec<u32>,
    match_w_u: Vec<f64>,
    match_v: Vec<u32>,
    dist_u: Vec<LexCost>,
    dist_v: Vec<LexCost>,
    seen_u: Vec<bool>,
    seen_v: Vec<bool>,
    parent_u_v: Vec<u32>,
    parent_v_u: Vec<u32>,
    parent_v_w: Vec<f64>,
    touched_u: Vec<u32>,
    touched_v: Vec<u32>,
    heap: BinaryHeap<MatchHeapItem>,
}

impl SparseHungarianWorkspace {
    pub(crate) fn new() -> Self {
        Self {
            deg: Vec::new(),
            head: Vec::new(),
            cur: Vec::new(),
            adj: Vec::new(),
            clean_head: Vec::new(),
            adj_v: Vec::new(),
            adj_w: Vec::new(),
            pi_u: Vec::new(),
            pi_v: Vec::new(),
            match_u: Vec::new(),
            match_w_u: Vec::new(),
            match_v: Vec::new(),
            dist_u: Vec::new(),
            dist_v: Vec::new(),
            seen_u: Vec::new(),
            seen_v: Vec::new(),
            parent_u_v: Vec::new(),
            parent_v_u: Vec::new(),
            parent_v_w: Vec::new(),
            touched_u: Vec::new(),
            touched_v: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_csr(
        &mut self,
        n_rows: usize,
        n_cols: usize,
        ip: &[i32],
        ix: &[i32],
        vl: &[f64],
        max_cardinality: bool,
        row_blocked: Option<&[bool]>,
        col_blocked: Option<&[bool]>,
        out_pairs: &mut Vec<(i32, i32)>,
    ) -> f64 {
        out_pairs.clear();
        if n_rows == 0 || n_cols == 0 || vl.is_empty() {
            return 0.0;
        }
        let transposed = n_rows > n_cols;
        let (nu, nv) = if transposed {
            (n_cols, n_rows)
        } else {
            (n_rows, n_cols)
        };

        self.deg.clear();
        self.deg.resize(nu, 0);
        let mut active_nnz = 0usize;
        for r in 0..n_rows {
            if let Some(rb) = row_blocked
                && rb[r]
            {
                continue;
            }
            let s = ip[r].max(0) as usize;
            let e = ip[r + 1].max(0) as usize;
            for p in s..e {
                let c_i32 = ix[p];
                let w = vl[p];
                if c_i32 >= 0
                    && (c_i32 as usize) < n_cols
                    && w.is_finite()
                    && (max_cardinality || w > 0.0)
                {
                    let c = c_i32 as usize;
                    if let Some(cb) = col_blocked
                        && cb[c]
                    {
                        continue;
                    }
                    let u = if transposed { c } else { r };
                    self.deg[u] += 1;
                    active_nnz += 1;
                }
            }
        }
        if active_nnz == 0 {
            return 0.0;
        }

        self.head.clear();
        self.head.resize(nu + 1, 0);
        for u in 0..nu {
            self.head[u + 1] = self.head[u] + self.deg[u];
        }
        self.adj.clear();
        self.adj.resize(active_nnz, (0u32, 0.0f64));
        self.cur.clear();
        self.cur.extend_from_slice(&self.head[..nu]);
        for r in 0..n_rows {
            if let Some(rb) = row_blocked
                && rb[r]
            {
                continue;
            }
            let s = ip[r].max(0) as usize;
            let e = ip[r + 1].max(0) as usize;
            for p in s..e {
                let c_i32 = ix[p];
                let w = vl[p];
                if c_i32 >= 0
                    && (c_i32 as usize) < n_cols
                    && w.is_finite()
                    && (max_cardinality || w > 0.0)
                {
                    let c = c_i32 as usize;
                    if let Some(cb) = col_blocked
                        && cb[c]
                    {
                        continue;
                    }
                    let (u, v) = if transposed {
                        (c, r as u32)
                    } else {
                        (r, c as u32)
                    };
                    self.adj[self.cur[u]] = (v, w);
                    self.cur[u] += 1;
                }
            }
        }

        self.clean_head.clear();
        self.clean_head.reserve(nu + 1);
        self.clean_head.push(0usize);
        self.adj_v.clear();
        self.adj_v.reserve(active_nnz);
        self.adj_w.clear();
        self.adj_w.reserve(active_nnz);
        self.pi_u.clear();
        self.pi_u.resize(nu, LexCost::ZERO);
        for u in 0..nu {
            let slice = &mut self.adj[self.head[u]..self.head[u + 1]];
            if !slice.is_empty() {
                slice.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
                let mut max_w = f64::NEG_INFINITY;
                let mut prev_v = u32::MAX;
                for &(v, w) in slice.iter() {
                    if v != prev_v {
                        prev_v = v;
                        self.adj_v.push(v);
                        self.adj_w.push(w);
                        if w > max_w {
                            max_w = w;
                        }
                    }
                }
                self.pi_u[u] = if max_cardinality {
                    LexCost(1, max_w)
                } else {
                    LexCost(0, max_w.max(0.0))
                };
            }
            self.clean_head.push(self.adj_v.len());
        }
        self.pi_v.clear();
        self.pi_v.resize(nv, LexCost::ZERO);

        self.match_u.clear();
        self.match_u.resize(nu, u32::MAX);
        self.match_w_u.clear();
        self.match_w_u.resize(nu, 0.0f64);
        self.match_v.clear();
        self.match_v.resize(nv, u32::MAX);

        self.dist_u.clear();
        self.dist_u.resize(nu, LexCost::INF);
        self.dist_v.clear();
        self.dist_v.resize(nv, LexCost::INF);
        self.seen_u.clear();
        self.seen_u.resize(nu, false);
        self.seen_v.clear();
        self.seen_v.resize(nv, false);
        self.parent_u_v.clear();
        self.parent_u_v.resize(nu, u32::MAX);
        self.parent_v_u.clear();
        self.parent_v_u.resize(nv, u32::MAX);
        self.parent_v_w.clear();
        self.parent_v_w.resize(nv, 0.0f64);
        self.touched_u.clear();
        self.touched_v.clear();
        self.heap.clear();
        let card_step = if max_cardinality { -1 } else { 0 };

        for u0 in 0..nu {
            if self.clean_head[u0] == self.clean_head[u0 + 1] {
                continue;
            }
            self.dist_u[u0] = LexCost::ZERO;
            self.seen_u[u0] = true;
            self.touched_u.push(u0 as u32);
            self.heap.push(MatchHeapItem(LexCost::ZERO, u0 as u32));

            let mut best_t = self.pi_u[u0].clamp_nonneg();
            let mut sink_via_v = u32::MAX;
            let mut sink_via_u = u0 as u32;

            while let Some(MatchHeapItem(du, u_u32)) = self.heap.pop() {
                if du >= best_t {
                    break;
                }
                let u = u_u32 as usize;
                if du > self.dist_u[u] {
                    continue;
                }
                let dt_slack = du.add(self.pi_u[u].clamp_nonneg());
                if dt_slack < best_t {
                    best_t = dt_slack;
                    sink_via_v = u32::MAX;
                    sink_via_u = u_u32;
                }
                for e in self.clean_head[u]..self.clean_head[u + 1] {
                    let v_u32 = self.adj_v[e];
                    if self.match_u[u] == v_u32 {
                        continue;
                    }
                    let v = v_u32 as usize;
                    let w = self.adj_w[e];
                    let rc = LexCost(card_step, -w)
                        .add(self.pi_u[u])
                        .sub(self.pi_v[v])
                        .clamp_nonneg();
                    let dv = du.add(rc);
                    if dv < best_t && dv < self.dist_v[v] {
                        if !self.seen_v[v] {
                            self.seen_v[v] = true;
                            self.touched_v.push(v_u32);
                        }
                        self.dist_v[v] = dv;
                        self.parent_v_u[v] = u_u32;
                        self.parent_v_w[v] = w;
                        let u_next = self.match_v[v];
                        if u_next == u32::MAX {
                            let dt = dv.add(self.pi_v[v].clamp_nonneg());
                            if dt < best_t {
                                best_t = dt;
                                sink_via_v = v_u32;
                                sink_via_u = u32::MAX;
                            }
                        } else {
                            let un = u_next as usize;
                            let rc_rev = LexCost(-card_step, self.match_w_u[un])
                                .add(self.pi_v[v])
                                .sub(self.pi_u[un])
                                .clamp_nonneg();
                            let du_next = dv.add(rc_rev);
                            if du_next < best_t && du_next < self.dist_u[un] {
                                if !self.seen_u[un] {
                                    self.seen_u[un] = true;
                                    self.touched_u.push(u_next);
                                }
                                self.dist_u[un] = du_next;
                                self.parent_u_v[un] = v_u32;
                                self.heap.push(MatchHeapItem(du_next, u_next));
                            }
                        }
                    }
                }
            }

            for &u_u32 in &self.touched_u {
                let u = u_u32 as usize;
                if self.dist_u[u] < best_t {
                    self.pi_u[u] = self.pi_u[u].add(self.dist_u[u]).sub(best_t);
                }
            }
            for &v_u32 in &self.touched_v {
                let v = v_u32 as usize;
                if self.dist_v[v] < best_t {
                    self.pi_v[v] = self.pi_v[v].add(self.dist_v[v]).sub(best_t);
                }
            }

            let mut cur_v = if sink_via_v != u32::MAX {
                sink_via_v
            } else if sink_via_u != u0 as u32 {
                let su = sink_via_u as usize;
                let pv = self.parent_u_v[su];
                self.match_u[su] = u32::MAX;
                self.match_w_u[su] = 0.0;
                pv
            } else {
                u32::MAX
            };

            while cur_v != u32::MAX {
                let cv = cur_v as usize;
                let u_u32 = self.parent_v_u[cv];
                let u = u_u32 as usize;
                let w = self.parent_v_w[cv];
                let prev_v = if u == u0 {
                    u32::MAX
                } else {
                    self.parent_u_v[u]
                };
                self.match_v[cv] = u_u32;
                self.match_u[u] = cur_v;
                self.match_w_u[u] = w;
                cur_v = prev_v;
            }

            for &u_u32 in &self.touched_u {
                let u = u_u32 as usize;
                self.dist_u[u] = LexCost::INF;
                self.seen_u[u] = false;
            }
            for &v_u32 in &self.touched_v {
                let v = v_u32 as usize;
                self.dist_v[v] = LexCost::INF;
                self.seen_v[v] = false;
            }
            self.touched_u.clear();
            self.touched_v.clear();
            self.heap.clear();
        }

        let mut total_weight = 0.0f64;
        for u in 0..nu {
            let v = self.match_u[u];
            if v != u32::MAX {
                let (r, c) = if transposed {
                    (v as i32, u as i32)
                } else {
                    (u as i32, v as i32)
                };
                out_pairs.push((r, c));
                total_weight += self.match_w_u[u];
            }
        }
        if transposed {
            out_pairs.sort_unstable_by_key(|&(r, _)| r);
        }
        total_weight
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_max_weight_matching(
    a: BlCsrView,
    max_cardinality: u8,
    out_rows: *mut BlBuf,
    out_cols: *mut BlBuf,
) -> f64 {
    if out_rows.is_null() || out_cols.is_null() {
        return 0.0;
    }
    if a.n_rows == 0 || a.n_cols == 0 || a.nnz == 0 {
        unsafe {
            *out_rows = BlBuf::empty::<i32>();
            *out_cols = BlBuf::empty::<i32>();
        }
        return 0.0;
    }
    let ip = unsafe { a.indptr_slice() };
    let ix = unsafe { a.indices_slice() };
    let vl = unsafe { a.values_slice() };
    let mut ws = SparseHungarianWorkspace::new();
    let mut pairs = Vec::new();
    let total_weight = ws.solve_csr(
        a.n_rows,
        a.n_cols,
        ip,
        ix,
        vl,
        max_cardinality != 0,
        None,
        None,
        &mut pairs,
    );
    let mut rows_vec = Vec::with_capacity(pairs.len());
    let mut cols_vec = Vec::with_capacity(pairs.len());
    for (r, c) in pairs {
        rows_vec.push(r);
        cols_vec.push(c);
    }
    unsafe {
        *out_rows = BlBuf::from_vec(rows_vec);
        *out_cols = BlBuf::from_vec(cols_vec);
    }
    total_weight
}
