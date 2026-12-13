//! Exact maximum-weight bipartite matching via Hungarian Dijkstra + Johnson potentials.

use crate::soa::buf::{BlBuf, slice_or_empty};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

// 4. Exact Maximum-Weight Bipartite Matching (Dijkstra + Johnson Potentials) ------------------------------------------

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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_csr_max_weight_matching(
    n_rows: usize,
    n_cols: usize,
    ip_ptr: *const i32,
    ix_ptr: *const i32,
    vl_ptr: *const f64,
    max_cardinality: u8,
    out_rows: *mut BlBuf,
    out_cols: *mut BlBuf,
) -> f64 {
    if out_rows.is_null() || out_cols.is_null() {
        return 0.0;
    }
    let max_card = max_cardinality != 0;
    if n_rows == 0 || n_cols == 0 {
        unsafe {
            *out_rows = BlBuf::empty::<i32>();
            *out_cols = BlBuf::empty::<i32>();
        }
        return 0.0;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, n_rows + 1) };
    let nnz = ip[n_rows].max(0) as usize;
    if nnz == 0 {
        unsafe {
            *out_rows = BlBuf::empty::<i32>();
            *out_cols = BlBuf::empty::<i32>();
        }
        return 0.0;
    }
    let ix = unsafe { slice_or_empty(ix_ptr, nnz) };
    let vl = unsafe { slice_or_empty(vl_ptr, nnz) };

    let transposed = n_rows > n_cols;
    let (nu, nv) = if transposed {
        (n_cols, n_rows)
    } else {
        (n_rows, n_cols)
    };

    let mut deg = vec![0usize; nu];
    let mut active_nnz = 0usize;
    for r in 0..n_rows {
        let s = ip[r].max(0) as usize;
        let e = ip[r + 1].max(0) as usize;
        for p in s..e {
            let c_i32 = ix[p];
            let w = vl[p];
            if c_i32 >= 0 && (c_i32 as usize) < n_cols && w.is_finite() && (max_card || w > 0.0) {
                let u = if transposed { c_i32 as usize } else { r };
                deg[u] += 1;
                active_nnz += 1;
            }
        }
    }
    if active_nnz == 0 {
        unsafe {
            *out_rows = BlBuf::empty::<i32>();
            *out_cols = BlBuf::empty::<i32>();
        }
        return 0.0;
    }

    let mut head = vec![0usize; nu + 1];
    for u in 0..nu {
        head[u + 1] = head[u] + deg[u];
    }
    let mut adj = vec![(0u32, 0.0f64); active_nnz];
    let mut cur = head[..nu].to_vec();
    for r in 0..n_rows {
        let s = ip[r].max(0) as usize;
        let e = ip[r + 1].max(0) as usize;
        for p in s..e {
            let c_i32 = ix[p];
            let w = vl[p];
            if c_i32 >= 0 && (c_i32 as usize) < n_cols && w.is_finite() && (max_card || w > 0.0) {
                let (u, v) = if transposed {
                    (c_i32 as usize, r as u32)
                } else {
                    (r, c_i32 as u32)
                };
                adj[cur[u]] = (v, w);
                cur[u] += 1;
            }
        }
    }

    // Deduplicate parallel edges per u (keeping max weight) and initialize valid Johnson potentials.
    let mut clean_head = Vec::with_capacity(nu + 1);
    clean_head.push(0usize);
    let mut adj_v = Vec::with_capacity(active_nnz);
    let mut adj_w = Vec::with_capacity(active_nnz);
    let mut pi_u = vec![LexCost::ZERO; nu];
    for u in 0..nu {
        let slice = &mut adj[head[u]..head[u + 1]];
        if !slice.is_empty() {
            slice.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
            let mut max_w = f64::NEG_INFINITY;
            let mut prev_v = u32::MAX;
            for &(v, w) in slice.iter() {
                if v != prev_v {
                    prev_v = v;
                    adj_v.push(v);
                    adj_w.push(w);
                    if w > max_w {
                        max_w = w;
                    }
                }
            }
            pi_u[u] = if max_card {
                LexCost(1, max_w)
            } else {
                LexCost(0, max_w.max(0.0))
            };
        }
        clean_head.push(adj_v.len());
    }
    let mut pi_v = vec![LexCost::ZERO; nv];

    let mut match_u = vec![u32::MAX; nu];
    let mut match_w_u = vec![0.0f64; nu];
    let mut match_v = vec![u32::MAX; nv];

    let mut dist_u = vec![LexCost::INF; nu];
    let mut dist_v = vec![LexCost::INF; nv];
    let mut seen_u = vec![false; nu];
    let mut seen_v = vec![false; nv];
    let mut parent_u_v = vec![u32::MAX; nu];
    let mut parent_v_u = vec![u32::MAX; nv];
    let mut parent_v_w = vec![0.0f64; nv];
    let mut touched_u = Vec::new();
    let mut touched_v = Vec::new();
    let mut heap = BinaryHeap::new();
    let card_step = if max_card { -1 } else { 0 };

    for u0 in 0..nu {
        if clean_head[u0] == clean_head[u0 + 1] {
            continue;
        }
        dist_u[u0] = LexCost::ZERO;
        seen_u[u0] = true;
        touched_u.push(u0 as u32);
        heap.push(MatchHeapItem(LexCost::ZERO, u0 as u32));

        let mut best_t = pi_u[u0].clamp_nonneg();
        let mut sink_via_v = u32::MAX;
        let mut sink_via_u = u0 as u32;

        while let Some(MatchHeapItem(du, u_u32)) = heap.pop() {
            if du >= best_t {
                break;
            }
            let u = u_u32 as usize;
            if du > dist_u[u] {
                continue;
            }
            let dt_slack = du.add(pi_u[u].clamp_nonneg());
            if dt_slack < best_t {
                best_t = dt_slack;
                sink_via_v = u32::MAX;
                sink_via_u = u_u32;
            }
            for e in clean_head[u]..clean_head[u + 1] {
                let v_u32 = adj_v[e];
                if match_u[u] == v_u32 {
                    continue;
                }
                let v = v_u32 as usize;
                let w = adj_w[e];
                let rc = LexCost(card_step, -w)
                    .add(pi_u[u])
                    .sub(pi_v[v])
                    .clamp_nonneg();
                let dv = du.add(rc);
                if dv < best_t && dv < dist_v[v] {
                    if !seen_v[v] {
                        seen_v[v] = true;
                        touched_v.push(v_u32);
                    }
                    dist_v[v] = dv;
                    parent_v_u[v] = u_u32;
                    parent_v_w[v] = w;
                    let u_next = match_v[v];
                    if u_next == u32::MAX {
                        let dt = dv.add(pi_v[v].clamp_nonneg());
                        if dt < best_t {
                            best_t = dt;
                            sink_via_v = v_u32;
                            sink_via_u = u32::MAX;
                        }
                    } else {
                        let un = u_next as usize;
                        let rc_rev = LexCost(-card_step, match_w_u[un])
                            .add(pi_v[v])
                            .sub(pi_u[un])
                            .clamp_nonneg();
                        let du_next = dv.add(rc_rev);
                        if du_next < best_t && du_next < dist_u[un] {
                            if !seen_u[un] {
                                seen_u[un] = true;
                                touched_u.push(u_next);
                            }
                            dist_u[un] = du_next;
                            parent_u_v[un] = v_u32;
                            heap.push(MatchHeapItem(du_next, u_next));
                        }
                    }
                }
            }
        }

        for &u_u32 in &touched_u {
            let u = u_u32 as usize;
            if dist_u[u] < best_t {
                pi_u[u] = pi_u[u].add(dist_u[u]).sub(best_t);
            }
        }
        for &v_u32 in &touched_v {
            let v = v_u32 as usize;
            if dist_v[v] < best_t {
                pi_v[v] = pi_v[v].add(dist_v[v]).sub(best_t);
            }
        }

        let mut cur_v = if sink_via_v != u32::MAX {
            sink_via_v
        } else if sink_via_u != u0 as u32 {
            let su = sink_via_u as usize;
            let pv = parent_u_v[su];
            match_u[su] = u32::MAX;
            match_w_u[su] = 0.0;
            pv
        } else {
            u32::MAX
        };

        while cur_v != u32::MAX {
            let cv = cur_v as usize;
            let u_u32 = parent_v_u[cv];
            let u = u_u32 as usize;
            let w = parent_v_w[cv];
            let prev_v = if u == u0 { u32::MAX } else { parent_u_v[u] };
            match_v[cv] = u_u32;
            match_u[u] = cur_v;
            match_w_u[u] = w;
            cur_v = prev_v;
        }

        for &u_u32 in &touched_u {
            let u = u_u32 as usize;
            dist_u[u] = LexCost::INF;
            seen_u[u] = false;
        }
        for &v_u32 in &touched_v {
            let v = v_u32 as usize;
            dist_v[v] = LexCost::INF;
            seen_v[v] = false;
        }
        touched_u.clear();
        touched_v.clear();
        heap.clear();
    }

    let mut pairs = Vec::new();
    let mut total_weight = 0.0f64;
    for u in 0..nu {
        let v = match_u[u];
        if v != u32::MAX {
            let (r, c) = if transposed {
                (v as i32, u as i32)
            } else {
                (u as i32, v as i32)
            };
            pairs.push((r, c));
            total_weight += match_w_u[u];
        }
    }
    if transposed {
        pairs.sort_unstable_by_key(|&(r, _)| r);
    }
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
