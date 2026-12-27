//! Sparse-support Frank-Wolfe solver (`OmegaCsr`, `FaqThreadScratch`, and `faq_solve_sparse`)
//! operating in `O(|Omega| d_1 d_2)` per iteration over candidate correspondences.

use super::{AttrAdj, EdgeKernel, FaqOutcome, FaqParams};
use crate::math::sparse::matching::SparseHungarianWorkspace;
use crate::soa::buf::BlCsrView;

// 1. Sparse Candidate Support (Omega) & Reusable Thread Scratch -------------------------------------------------------

pub(super) fn clean_seeds(
    seeds: &[(usize, usize)],
    n1: usize,
    n2: usize,
    row_pinned: &mut Vec<bool>,
    col_pinned: &mut Vec<bool>,
) -> Vec<(i32, i32)> {
    row_pinned.clear();
    row_pinned.resize(n1, false);
    col_pinned.clear();
    col_pinned.resize(n2, false);
    let mut out = Vec::with_capacity(seeds.len());
    for &(su, sv) in seeds {
        if su < n1 && sv < n2 && !row_pinned[su] && !col_pinned[sv] {
            row_pinned[su] = true;
            col_pinned[sv] = true;
            out.push((su as i32, sv as i32));
        }
    }
    out
}

pub(super) struct OmegaCsr {
    ip: Vec<i32>,
    ix: Vec<i32>,
    row_of: Vec<u32>,
    s_val: Vec<f64>,
}

impl OmegaCsr {
    pub(super) fn new() -> Self {
        Self {
            ip: Vec::new(),
            ix: Vec::new(),
            row_of: Vec::new(),
            s_val: Vec::new(),
        }
    }

    #[inline(always)]
    fn find(&self, row_u: usize, col_v: i32) -> Option<usize> {
        let s = self.ip[row_u] as usize;
        let e = self.ip[row_u + 1] as usize;
        let slice = &self.ix[s..e];
        if slice.len() <= 8 {
            for (rel, &c) in slice.iter().enumerate() {
                if c == col_v {
                    return Some(s + rel);
                }
                if c > col_v {
                    return None;
                }
            }
            None
        } else {
            slice.binary_search(&col_v).ok().map(|rel| s + rel)
        }
    }

    pub(super) fn build_from_sim_and_seeds(
        &mut self,
        n1: usize,
        n2: usize,
        sim: BlCsrView,
        node_weight: f64,
        seeds: &[(usize, usize)],
    ) {
        let mut row_pinned = Vec::new();
        let mut col_pinned = Vec::new();
        let valid_seeds = clean_seeds(seeds, n1, n2, &mut row_pinned, &mut col_pinned);
        let mut seed_for_row = vec![-1i32; n1];
        for (su, sv) in valid_seeds {
            seed_for_row[su as usize] = sv;
        }
        let has_sim = !(sim.nnz == 0 || sim.n_rows < n1 || sim.indptr.is_null());
        let s_ip = if has_sim {
            unsafe { sim.indptr_slice() }
        } else {
            &[]
        };
        let s_ix = if has_sim {
            unsafe { sim.indices_slice() }
        } else {
            &[]
        };
        let s_vl = if has_sim {
            unsafe { sim.values_slice() }
        } else {
            &[]
        };

        let reserve_nnz = (if has_sim { sim.nnz } else { 0 }) + seeds.len();
        self.ip.clear();
        self.ip.reserve(n1 + 1);
        self.ip.push(0);
        self.ix.clear();
        self.ix.reserve(reserve_nnz);
        self.row_of.clear();
        self.row_of.reserve(reserve_nnz);
        self.s_val.clear();
        self.s_val.reserve(reserve_nnz);

        for r in 0..n1 {
            let target_seed = seed_for_row[r];
            let mut seed_inserted = target_seed < 0;
            if has_sim {
                let s = s_ip[r].max(0) as usize;
                let e = (s_ip[r + 1].max(0) as usize)
                    .min(s_ix.len())
                    .min(s_vl.len());
                for p in s.min(e)..e {
                    let c = s_ix[p];
                    if c < 0 || (c as usize) >= n2 {
                        continue;
                    }
                    if !seed_inserted && c >= target_seed {
                        if c > target_seed {
                            self.ix.push(target_seed);
                            self.row_of.push(r as u32);
                            self.s_val.push(0.0);
                        }
                        seed_inserted = true;
                    }
                    self.ix.push(c);
                    self.row_of.push(r as u32);
                    self.s_val.push(node_weight * s_vl[p]);
                }
            }
            if !seed_inserted {
                self.ix.push(target_seed);
                self.row_of.push(r as u32);
                self.s_val.push(0.0);
            }
            self.ip.push(self.ix.len() as i32);
        }
    }

    #[inline(always)]
    fn next_seed(
        seeds: &[(usize, usize)],
        cursor: &mut usize,
        u: usize,
        n2: usize,
        col_used: &mut [bool],
    ) -> i32 {
        while *cursor < seeds.len() && seeds[*cursor].0 < u {
            *cursor += 1;
        }
        while *cursor < seeds.len() && seeds[*cursor].0 == u {
            let sv = seeds[*cursor].1;
            *cursor += 1;
            if sv < n2 && !col_used[sv] {
                col_used[sv] = true;
                return sv as i32;
            }
        }
        -1
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_from_global_sim_and_seeds(
        &mut self,
        q_rel_s: usize,
        n1: usize,
        t_rel_s: usize,
        n2: usize,
        q_weights: Option<&[f64]>,
        t_weights: Option<&[f64]>,
        sim: BlCsrView,
        node_weight: f64,
        seeds: &[(usize, usize)],
    ) {
        let s_ip = unsafe { sim.indptr_slice() };
        let s_ix = unsafe { sim.indices_slice() };
        let s_vl = unsafe { sim.values_slice() };

        self.ip.clear();
        self.ip.reserve(n1 + 1);
        self.ip.push(0);
        self.ix.clear();
        self.row_of.clear();
        self.s_val.clear();

        let t_lo = t_rel_s as i32;
        let t_hi = (t_rel_s + n2) as i32;
        let mut seed_cur = 0usize;
        let mut col_used = if seeds.is_empty() {
            Vec::new()
        } else {
            vec![false; n2]
        };

        for u in 0..n1 {
            let target_seed = Self::next_seed(seeds, &mut seed_cur, u, n2, &mut col_used);
            let mut seed_inserted = target_seed < 0;
            let wu = q_weights.map_or(1.0, |w| w[u]);
            let gr = q_rel_s + u;

            if wu > 0.0 && gr < sim.n_rows && sim.nnz > 0 {
                let s = s_ip[gr].max(0) as usize;
                let e = s_ip[gr + 1].max(0) as usize;
                let mut p = s + s_ix[s..e].partition_point(|&col| col < t_lo);
                while p < e && s_ix[p] < t_hi {
                    let c = s_ix[p] - t_lo;
                    let wv = t_weights.map_or(1.0, |w| w[c as usize]);
                    if wv > 0.0 {
                        if !seed_inserted && c >= target_seed {
                            if c > target_seed {
                                self.ix.push(target_seed);
                                self.row_of.push(u as u32);
                                self.s_val.push(0.0);
                            }
                            seed_inserted = true;
                        }
                        self.ix.push(c);
                        self.row_of.push(u as u32);
                        self.s_val.push(node_weight * wu * wv * s_vl[p]);
                    }
                    p += 1;
                }
            }
            if !seed_inserted {
                self.ix.push(target_seed);
                self.row_of.push(u as u32);
                self.s_val.push(0.0);
            }
            self.ip.push(self.ix.len() as i32);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_from_labels(
        &mut self,
        q_labels: &[u32],
        t_labels: &[u32],
        q_weights: Option<&[f64]>,
        t_weights: Option<&[f64]>,
        ignore_zero: bool,
        node_weight: f64,
        seeds: &[(usize, usize)],
        t_sorted: &mut Vec<(u32, i32)>,
    ) {
        let n1 = q_labels.len();
        let n2 = t_labels.len();
        t_sorted.clear();
        t_sorted.reserve(n2);
        for (v, &lbl) in t_labels.iter().enumerate() {
            if (!ignore_zero || lbl != 0) && t_weights.is_none_or(|w| w[v] > 0.0) {
                t_sorted.push((lbl, v as i32));
            }
        }
        t_sorted.sort_unstable();

        self.ip.clear();
        self.ip.reserve(n1 + 1);
        self.ip.push(0);
        self.ix.clear();
        self.row_of.clear();
        self.s_val.clear();

        let mut seed_cur = 0usize;
        let mut col_used = if seeds.is_empty() {
            Vec::new()
        } else {
            vec![false; n2]
        };
        for (u, &lbl) in q_labels.iter().enumerate() {
            let target_seed = Self::next_seed(seeds, &mut seed_cur, u, n2, &mut col_used);
            let mut seed_inserted = target_seed < 0;
            let wu = q_weights.map_or(1.0, |w| w[u]);

            if (!ignore_zero || lbl != 0) && wu > 0.0 && !t_sorted.is_empty() {
                let mut idx = t_sorted.partition_point(|&(tl, _)| tl < lbl);
                while idx < t_sorted.len() && t_sorted[idx].0 == lbl {
                    let c = t_sorted[idx].1;
                    let wv = t_weights.map_or(1.0, |w| w[c as usize]);
                    if !seed_inserted && c >= target_seed {
                        if c > target_seed {
                            self.ix.push(target_seed);
                            self.row_of.push(u as u32);
                            self.s_val.push(0.0);
                        }
                        seed_inserted = true;
                    }
                    self.ix.push(c);
                    self.row_of.push(u as u32);
                    self.s_val.push(node_weight * wu * wv);
                    idx += 1;
                }
            }
            if !seed_inserted {
                self.ix.push(target_seed);
                self.row_of.push(u as u32);
                self.s_val.push(0.0);
            }
            self.ip.push(self.ix.len() as i32);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_from_label_sim(
        &mut self,
        q_labels: &[u32],
        t_labels: &[u32],
        q_weights: Option<&[f64]>,
        t_weights: Option<&[f64]>,
        label_sim: BlCsrView,
        ignore_zero: bool,
        node_weight: f64,
        seeds: &[(usize, usize)],
        t_sorted: &mut Vec<(u32, i32)>,
        row_buf: &mut Vec<(i32, f64)>,
    ) {
        let n1 = q_labels.len();
        let n2 = t_labels.len();
        t_sorted.clear();
        t_sorted.reserve(n2);
        for (v, &lbl) in t_labels.iter().enumerate() {
            if (!ignore_zero || lbl != 0) && t_weights.is_none_or(|w| w[v] > 0.0) {
                t_sorted.push((lbl, v as i32));
            }
        }
        t_sorted.sort_unstable();

        self.ip.clear();
        self.ip.reserve(n1 + 1);
        self.ip.push(0);
        self.ix.clear();
        self.row_of.clear();
        self.s_val.clear();

        let h_ip = unsafe { label_sim.indptr_slice() };
        let h_ix = unsafe { label_sim.indices_slice() };
        let h_vl = unsafe { label_sim.values_slice() };
        let mut seed_cur = 0usize;
        let mut col_used = if seeds.is_empty() {
            Vec::new()
        } else {
            vec![false; n2]
        };

        for (u, &ql) in q_labels.iter().enumerate() {
            let target_seed = Self::next_seed(seeds, &mut seed_cur, u, n2, &mut col_used);
            let mut seed_inserted = target_seed < 0;
            let wu = q_weights.map_or(1.0, |w| w[u]);
            row_buf.clear();

            if (!ignore_zero || ql != 0)
                && (ql as usize) < label_sim.n_rows
                && label_sim.nnz > 0
                && wu > 0.0
                && !t_sorted.is_empty()
            {
                let hs = h_ip[ql as usize].max(0) as usize;
                let he = h_ip[ql as usize + 1].max(0) as usize;
                let mut hp = hs;
                let mut tp = 0usize;
                while hp < he && tp < t_sorted.len() {
                    let col_i32 = h_ix[hp];
                    if col_i32 < 0 {
                        hp += 1;
                        continue;
                    }
                    let col = col_i32 as u32;
                    let tl = t_sorted[tp].0;
                    if col < tl {
                        hp += 1;
                    } else if tl < col {
                        tp += 1;
                        while tp < t_sorted.len() && t_sorted[tp].0 < col {
                            tp += 1;
                        }
                    } else {
                        let mut tp_end = tp + 1;
                        while tp_end < t_sorted.len() && t_sorted[tp_end].0 == tl {
                            tp_end += 1;
                        }
                        let val = h_vl[hp];
                        if val > 0.0 {
                            for &(_, v) in &t_sorted[tp..tp_end] {
                                let wv = t_weights.map_or(1.0, |w| w[v as usize]);
                                if wv > 0.0 {
                                    row_buf.push((v, node_weight * wu * wv * val));
                                }
                            }
                        }
                        hp += 1;
                        if hp >= he || h_ix[hp] != col_i32 {
                            tp = tp_end;
                        }
                    }
                }
            }

            if !row_buf.is_empty() {
                row_buf.sort_unstable_by_key(|&(v, _)| v);
                let mut write = 0usize;
                for read in 1..row_buf.len() {
                    if row_buf[read].0 == row_buf[write].0 {
                        if row_buf[read].1 > row_buf[write].1 {
                            row_buf[write].1 = row_buf[read].1;
                        }
                    } else {
                        write += 1;
                        row_buf[write] = row_buf[read];
                    }
                }
                row_buf.truncate(write + 1);
            }

            for &(c, sc_val) in row_buf.iter() {
                if !seed_inserted && c >= target_seed {
                    if c > target_seed {
                        self.ix.push(target_seed);
                        self.row_of.push(u as u32);
                        self.s_val.push(0.0);
                    }
                    seed_inserted = true;
                }
                self.ix.push(c);
                self.row_of.push(u as u32);
                self.s_val.push(sc_val);
            }
            if !seed_inserted {
                self.ix.push(target_seed);
                self.row_of.push(u as u32);
                self.s_val.push(0.0);
            }
            self.ip.push(self.ix.len() as i32);
        }
    }
}

pub(super) struct FaqThreadScratch {
    pub(super) adj1: AttrAdj,
    pub(super) adj2: AttrAdj,
    pub(super) omega: OmegaCsr,
    pub(super) hungarian: SparseHungarianWorkspace,
    pub(super) q_lbl_buf: Vec<u32>,
    pub(super) t_lbl_buf: Vec<u32>,
    pub(super) t_sorted: Vec<(u32, i32)>,
    pub(super) omega_row_buf: Vec<(i32, f64)>,
    p: Vec<f64>,
    g_p: Vec<f64>,
    g_q: Vec<f64>,
    lap_w: Vec<f64>,
    deg_r: Vec<usize>,
    deg_c: Vec<usize>,
    row_pinned: Vec<bool>,
    col_pinned: Vec<bool>,
    q_free: Vec<(i32, i32)>,
    q_pairs: Vec<(i32, i32)>,
    q_indices: Vec<usize>,
    prev_q: Vec<(i32, i32)>,
    best_pairs: Vec<(i32, i32)>,
}

impl FaqThreadScratch {
    pub(super) fn new() -> Self {
        Self {
            adj1: AttrAdj::new(),
            adj2: AttrAdj::new(),
            omega: OmegaCsr::new(),
            hungarian: SparseHungarianWorkspace::new(),
            q_lbl_buf: Vec::new(),
            t_lbl_buf: Vec::new(),
            t_sorted: Vec::new(),
            omega_row_buf: Vec::new(),
            p: Vec::new(),
            g_p: Vec::new(),
            g_q: Vec::new(),
            lap_w: Vec::new(),
            deg_r: Vec::new(),
            deg_c: Vec::new(),
            row_pinned: Vec::new(),
            col_pinned: Vec::new(),
            q_free: Vec::new(),
            q_pairs: Vec::new(),
            q_indices: Vec::new(),
            prev_q: Vec::new(),
            best_pairs: Vec::new(),
        }
    }
}

// 2. Sparse-Support Frank-Wolfe Core (O(|Omega| d_1 d_2) per Iteration) -----------------------------------------------

fn sparse_grad_p<K: EdgeKernel>(
    adj1: &AttrAdj,
    adj2: &AttrAdj,
    omega: &OmegaCsr,
    kernel: K,
    p: &[f64],
    grad: &mut [f64],
) {
    grad.fill(0.0);
    if adj1.out_edges.is_empty() || adj2.out_edges.is_empty() {
        return;
    }
    for (k, &pk) in p.iter().enumerate() {
        if pk == 0.0 {
            continue;
        }
        let up = omega.row_of[k] as usize;
        let vp = omega.ix[k] as usize;
        for &e1 in &adj1.in_edges[adj1.in_ip[up]..adj1.in_ip[up + 1]] {
            let u = e1.nbr as usize;
            if omega.ip[u] == omega.ip[u + 1] {
                continue;
            }
            for &e2 in &adj2.in_edges[adj2.in_ip[vp]..adj2.in_ip[vp + 1]] {
                let kv = kernel.compat(e1, e2);
                if kv != 0.0
                    && let Some(idx) = omega.find(u, e2.nbr as i32)
                {
                    grad[idx] += kv * pk;
                }
            }
        }
        for &e1 in &adj1.out_edges[adj1.out_ip[up]..adj1.out_ip[up + 1]] {
            let u = e1.nbr as usize;
            if omega.ip[u] == omega.ip[u + 1] {
                continue;
            }
            for &e2 in &adj2.out_edges[adj2.out_ip[vp]..adj2.out_ip[vp + 1]] {
                let kv = kernel.compat(e1, e2);
                if kv != 0.0
                    && let Some(idx) = omega.find(u, e2.nbr as i32)
                {
                    grad[idx] += kv * pk;
                }
            }
        }
    }
}

fn sparse_grad_discrete<K: EdgeKernel>(
    adj1: &AttrAdj,
    adj2: &AttrAdj,
    omega: &OmegaCsr,
    kernel: K,
    pairs: &[(i32, i32)],
    grad: &mut [f64],
) {
    grad.fill(0.0);
    if adj1.out_edges.is_empty() || adj2.out_edges.is_empty() || pairs.is_empty() {
        return;
    }
    for &(u_i32, v_i32) in pairs {
        let up = u_i32 as usize;
        let vp = v_i32 as usize;
        for &e1 in &adj1.in_edges[adj1.in_ip[up]..adj1.in_ip[up + 1]] {
            let u = e1.nbr as usize;
            if omega.ip[u] == omega.ip[u + 1] {
                continue;
            }
            for &e2 in &adj2.in_edges[adj2.in_ip[vp]..adj2.in_ip[vp + 1]] {
                let kv = kernel.compat(e1, e2);
                if kv != 0.0
                    && let Some(idx) = omega.find(u, e2.nbr as i32)
                {
                    grad[idx] += kv;
                }
            }
        }
        for &e1 in &adj1.out_edges[adj1.out_ip[up]..adj1.out_ip[up + 1]] {
            let u = e1.nbr as usize;
            if omega.ip[u] == omega.ip[u + 1] {
                continue;
            }
            for &e2 in &adj2.out_edges[adj2.out_ip[vp]..adj2.out_ip[vp + 1]] {
                let kv = kernel.compat(e1, e2);
                if kv != 0.0
                    && let Some(idx) = omega.find(u, e2.nbr as i32)
                {
                    grad[idx] += kv;
                }
            }
        }
    }
}

pub(super) fn faq_solve_sparse<K: EdgeKernel>(
    n1: usize,
    n2: usize,
    kernel: K,
    seeds: &[(usize, usize)],
    params: FaqParams,
    sc: &mut FaqThreadScratch,
    score_only: bool,
) -> FaqOutcome {
    let nnz = sc.omega.ix.len();
    if n1 == 0 || n2 == 0 || nnz == 0 {
        return FaqOutcome::empty();
    }
    let tau = if params.max_cardinality {
        0.0
    } else {
        params.min_gain.max(0.0)
    };

    let clean_seeds = clean_seeds(seeds, n1, n2, &mut sc.row_pinned, &mut sc.col_pinned);

    // Degree-normalized warm start on free entries of Omega; pinned pairs start at 1.0.
    sc.deg_r.clear();
    sc.deg_r.resize(n1, 0);
    sc.deg_c.clear();
    sc.deg_c.resize(n2, 0);
    for k in 0..nnz {
        let u = sc.omega.row_of[k] as usize;
        let v = sc.omega.ix[k] as usize;
        if !sc.row_pinned[u] && !sc.col_pinned[v] {
            sc.deg_r[u] += 1;
            sc.deg_c[v] += 1;
        }
    }
    sc.p.clear();
    sc.p.resize(nnz, 0.0);
    for k in 0..nnz {
        let u = sc.omega.row_of[k] as usize;
        let v = sc.omega.ix[k] as usize;
        if !sc.row_pinned[u] && !sc.col_pinned[v] {
            sc.p[k] = 1.0 / (sc.deg_r[u].max(sc.deg_c[v]).max(1) as f64);
        }
    }
    for &(su, sv) in &clean_seeds {
        if let Some(k) = sc.omega.find(su as usize, sv) {
            sc.p[k] = 1.0;
        }
    }

    sc.g_p.clear();
    sc.g_p.resize(nnz, 0.0);
    sc.g_q.clear();
    sc.g_q.resize(nnz, 0.0);
    sc.lap_w.clear();
    sc.lap_w.resize(nnz, 0.0);
    sc.prev_q.clear();
    sc.best_pairs.clear();
    let mut best_f = f64::NEG_INFINITY;
    let mut iters_done = 0i32;

    for it in 0..params.max_iter {
        iters_done = (it + 1) as i32;
        sparse_grad_p(&sc.adj1, &sc.adj2, &sc.omega, kernel, &sc.p, &mut sc.g_p);

        let mut q_p = 0.0;
        let mut lin_p = 0.0;
        let mut grad_dot_p = 0.0;
        for k in 0..nnz {
            let pk = sc.p[k];
            let gp = sc.g_p[k];
            let s_adj = sc.omega.s_val[k] - tau;
            q_p += gp * pk;
            lin_p += s_adj * pk;
            let lw = gp + s_adj;
            sc.lap_w[k] = lw;
            grad_dot_p += lw * pk;
        }
        q_p *= 0.5;
        let f_p = q_p + lin_p;

        sc.hungarian.solve_csr(
            n1,
            n2,
            &sc.omega.ip,
            &sc.omega.ix,
            &sc.lap_w,
            params.max_cardinality,
            Some(&sc.row_pinned),
            Some(&sc.col_pinned),
            &mut sc.q_free,
        );
        sc.q_pairs.clear();
        sc.q_pairs.extend_from_slice(&sc.q_free);
        sc.q_pairs.extend_from_slice(&clean_seeds);
        sc.q_pairs.sort_unstable_by_key(|&(r, _)| r);

        sc.q_indices.clear();
        for &(r, c) in &sc.q_pairs {
            if let Some(idx) = sc.omega.find(r as usize, c) {
                sc.q_indices.push(idx);
            }
        }

        sparse_grad_discrete(
            &sc.adj1,
            &sc.adj2,
            &sc.omega,
            kernel,
            &sc.q_pairs,
            &mut sc.g_q,
        );
        let mut q_q = 0.0;
        let mut gp_dot_q = 0.0;
        let mut lin_q = 0.0;
        let mut grad_dot_q = 0.0;
        for &idx in &sc.q_indices {
            q_q += sc.g_q[idx];
            gp_dot_q += sc.g_p[idx];
            let s_adj = sc.omega.s_val[idx] - tau;
            lin_q += s_adj;
            grad_dot_q += sc.lap_w[idx];
        }
        q_q *= 0.5;
        let f_q = q_q + lin_q;
        if f_q > best_f || it == 0 {
            best_f = f_q;
            sc.best_pairs.clone_from(&sc.q_pairs);
        }

        let b = grad_dot_q - grad_dot_p;
        let scale_tol = params.tol * f_p.abs().max(1.0);
        if b <= scale_tol {
            // Avoid stalling at a symmetric fractional saddle on iteration 0 if Q^(0) is at least as good.
            if it == 0 && f_q >= f_p {
                let any_frac = sc.p.iter().any(|&v| v > 1e-9 && v < 1.0 - 1e-9);
                if any_frac {
                    sc.p.fill(0.0);
                    for &idx in &sc.q_indices {
                        sc.p[idx] = 1.0;
                    }
                    sc.prev_q.clone_from(&sc.q_pairs);
                    continue;
                }
            }
            break;
        }

        let a = q_p + q_q - gp_dot_q;
        let alpha = if a >= 0.0 {
            1.0
        } else {
            (-b / (2.0 * a)).clamp(0.0, 1.0)
        };
        let one_m = 1.0 - alpha;
        for pk in &mut sc.p {
            *pk *= one_m;
        }
        for &idx in &sc.q_indices {
            sc.p[idx] += alpha;
        }
        if one_m <= 1e-12 && it > 0 && sc.q_pairs == sc.prev_q {
            break;
        }
        sc.prev_q.clone_from(&sc.q_pairs);
    }

    // Final discrete projection of converged P* and comparison against best visited Q^(t).
    for k in 0..nnz {
        sc.lap_w[k] = sc.p[k]
            + if params.max_cardinality {
                1e-12 * (sc.g_p[k] + sc.omega.s_val[k])
            } else {
                0.0
            };
    }
    sc.hungarian.solve_csr(
        n1,
        n2,
        &sc.omega.ip,
        &sc.omega.ix,
        &sc.lap_w,
        params.max_cardinality,
        Some(&sc.row_pinned),
        Some(&sc.col_pinned),
        &mut sc.q_free,
    );
    sc.q_pairs.clear();
    sc.q_pairs.extend_from_slice(&sc.q_free);
    sc.q_pairs.extend_from_slice(&clean_seeds);
    sc.q_pairs.sort_unstable_by_key(|&(r, _)| r);

    sparse_grad_discrete(
        &sc.adj1,
        &sc.adj2,
        &sc.omega,
        kernel,
        &sc.q_pairs,
        &mut sc.g_q,
    );
    let mut proj_q = 0.0;
    let mut proj_lin = 0.0;
    for &(r, c) in &sc.q_pairs {
        if let Some(idx) = sc.omega.find(r as usize, c) {
            proj_q += sc.g_q[idx];
            proj_lin += sc.omega.s_val[idx] - tau;
        }
    }
    proj_q *= 0.5;
    let proj_f = proj_q + proj_lin;

    let mut final_pairs = if proj_f > best_f {
        sc.q_pairs.clone()
    } else {
        sc.best_pairs.clone()
    };

    // Drop isolated free pairs whose total marginal gain fails `min_gain` when partial matching.
    if !params.max_cardinality && tau > 0.0 && !final_pairs.is_empty() {
        sparse_grad_discrete(
            &sc.adj1,
            &sc.adj2,
            &sc.omega,
            kernel,
            &final_pairs,
            &mut sc.g_q,
        );
        final_pairs.retain(|&(r, c)| {
            if sc.row_pinned[r as usize] {
                return true;
            }
            if let Some(idx) = sc.omega.find(r as usize, c) {
                !(sc.g_q[idx] <= 0.0 && sc.omega.s_val[idx] <= tau)
            } else {
                false
            }
        });
    }

    sparse_grad_discrete(
        &sc.adj1,
        &sc.adj2,
        &sc.omega,
        kernel,
        &final_pairs,
        &mut sc.g_q,
    );
    let mut edge_score = 0.0;
    let mut node_score = 0.0;
    for &(r, c) in &final_pairs {
        if let Some(idx) = sc.omega.find(r as usize, c) {
            edge_score += sc.g_q[idx];
            node_score += sc.omega.s_val[idx];
        }
    }
    edge_score *= 0.5;
    let score = edge_score + node_score;

    if score_only {
        FaqOutcome {
            score,
            edge_score,
            node_score,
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
            score,
            edge_score,
            node_score,
            iterations: iters_done,
            query_nodes: qn,
            target_nodes: tn,
        }
    }
}
