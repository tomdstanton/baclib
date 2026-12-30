//! Phylogenetic tree CSR primitives, `O(1)` Euler-tour sparse-table RMQ LCA, and patristic distances.

use crate::graph::edge_is_directed;
use crate::soa::buf::{BlBuf, BlGraphsView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

pub(crate) const UNANNOTATED_SUPPORT: u8 = 127;
pub(crate) const TREE_EDGE_TYPE: u32 = 1u32 | (1u32 << 1);
const DIST_EDGE_TYPE: u32 = 1u32 << 1;

#[inline(always)]
pub(crate) fn encode_phylo_node(
    is_leaf: bool,
    is_root: bool,
    rank: u8,
    support: u8,
    taxon_id: u32,
) -> u32 {
    (u32::from(is_leaf))
        | (u32::from(is_root) << 1)
        | (u32::from(rank & 0x3F) << 2)
        | (u32::from(support & 0x7F) << 8)
        | ((taxon_id & 0x1_FFFF) << 15)
}

#[inline(always)]
pub(crate) fn unpack_phylo_node(w: u32) -> (u8, u8, u32) {
    let rank = ((w >> 2) & 0x3F) as u8;
    let support = ((w >> 8) & 0x7F) as u8;
    let taxon_id = (w >> 15) & 0x1_FFFF;
    (rank, support, taxon_id)
}

#[inline(always)]
pub(crate) fn with_phylo_support(w: u32, support: u8) -> u32 {
    (w & !(0x7Fu32 << 8)) | (u32::from(support & 0x7F) << 8)
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlPhyloTreesResult {
    pub node_offsets: BlBuf,
    pub node_types: BlBuf,
    pub edge_indptr: BlBuf,
    pub edge_targets: BlBuf,
    pub edge_types: BlBuf,
    pub branch_lengths: BlBuf,
}

impl BlPhyloTreesResult {
    #[inline]
    pub fn empty() -> Self {
        Self::from_vecs(
            vec![0u32],
            Vec::new(),
            vec![0u32],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    }

    #[inline]
    pub fn from_vecs(
        node_offsets: Vec<u32>,
        node_types: Vec<u32>,
        edge_indptr: Vec<u32>,
        edge_targets: Vec<u32>,
        edge_types: Vec<u32>,
        branch_lengths: Vec<f64>,
    ) -> Self {
        Self {
            node_offsets: BlBuf::from_vec(node_offsets),
            node_types: BlBuf::from_vec(node_types),
            edge_indptr: BlBuf::from_vec(edge_indptr),
            edge_targets: BlBuf::from_vec(edge_targets),
            edge_types: BlBuf::from_vec(edge_types),
            branch_lengths: BlBuf::from_vec(branch_lengths),
        }
    }
}

pub(crate) type TreeVecs = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<f64>);

#[inline]
pub(crate) fn empty_tree_vecs() -> TreeVecs {
    (Vec::new(), vec![0u32], Vec::new(), Vec::new(), Vec::new())
}

pub(crate) fn stitch_phylo_batch(trees: Vec<TreeVecs>) -> BlPhyloTreesResult {
    if trees.is_empty() {
        return BlPhyloTreesResult::empty();
    }
    let total_nodes: usize = trees.iter().map(|t| t.0.len()).sum();
    let total_edges: usize = trees.iter().map(|t| t.2.len()).sum();
    let mut out_no = Vec::with_capacity(trees.len() + 1);
    let mut out_nt = Vec::with_capacity(total_nodes);
    let mut out_ip = Vec::with_capacity(total_nodes + 1);
    let mut out_tg = Vec::with_capacity(total_edges);
    let mut out_et = Vec::with_capacity(total_edges);
    let mut out_bl = Vec::with_capacity(total_edges);
    out_no.push(0u32);
    out_ip.push(0u32);

    let mut node_off = 0u32;
    let mut edge_off = 0u32;
    for (nt, ip, tg, et, bl) in trees {
        let nv = nt.len() as u32;
        let ne = tg.len() as u32;
        out_nt.extend_from_slice(&nt);
        if ip.len() > 1 {
            for &p in &ip[1..] {
                out_ip.push(edge_off + p);
            }
        }
        for &v in &tg {
            out_tg.push(node_off + v);
        }
        out_et.extend_from_slice(&et);
        out_bl.extend_from_slice(&bl);
        node_off += nv;
        edge_off += ne;
        out_no.push(node_off);
    }

    BlPhyloTreesResult::from_vecs(out_no, out_nt, out_ip, out_tg, out_et, out_bl)
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlDistMatricesResult {
    pub node_offsets: BlBuf,
    pub node_types: BlBuf,
    pub edge_indptr: BlBuf,
    pub edge_targets: BlBuf,
    pub edge_types: BlBuf,
    pub distances: BlBuf,
    pub selected_nodes: BlBuf,
}

impl BlDistMatricesResult {
    #[inline]
    pub fn empty() -> Self {
        Self {
            node_offsets: BlBuf::from_vec(vec![0u32]),
            node_types: BlBuf::empty::<u32>(),
            edge_indptr: BlBuf::from_vec(vec![0u32]),
            edge_targets: BlBuf::empty::<u32>(),
            edge_types: BlBuf::empty::<u32>(),
            distances: BlBuf::empty::<f64>(),
            selected_nodes: BlBuf::empty::<u32>(),
        }
    }
}

pub(crate) fn build_csr_from_parents(
    parents: &[i32],
    taxon_ids: &[u32],
    ranks: &[u8],
    supports: &[u8],
    branch_lengths: &[f64],
) -> TreeVecs {
    let n = parents.len();
    if n == 0 {
        return empty_tree_vecs();
    }
    let mut out_deg = vec![0u32; n];
    for (u, &p) in parents.iter().enumerate() {
        if p >= 0 && (p as usize) < n && (p as usize) != u {
            out_deg[p as usize] += 1;
        }
    }

    let mut nt = Vec::with_capacity(n);
    let mut ip = vec![0u32; n + 1];
    let mut acc = 0u32;
    for u in 0..n {
        let d = out_deg[u];
        acc += d;
        ip[u + 1] = acc;
        let p = parents[u];
        let is_root = p < 0 || (p as usize) >= n || (p as usize) == u;
        nt.push(encode_phylo_node(
            d == 0,
            is_root,
            ranks[u],
            supports[u],
            taxon_ids[u],
        ));
    }

    let total_e = acc as usize;
    let mut tg = vec![0u32; total_e];
    let et = vec![TREE_EDGE_TYPE; total_e];
    let mut bl = vec![0.0f64; total_e];
    let mut write_pos = ip[..n].to_vec();
    for u in 0..n {
        let p = parents[u];
        if p >= 0 && (p as usize) < n && (p as usize) != u {
            let pu = p as usize;
            let pos = write_pos[pu] as usize;
            write_pos[pu] += 1;
            tg[pos] = u as u32;
            let d = branch_lengths[u];
            bl[pos] = if d.is_finite() && d > 0.0 { d } else { 0.0 };
        }
    }
    (nt, ip, tg, et, bl)
}

// Euler Tour + O(1) Sparse-Table RMQ LCA ------------------------------------------------------------------------------

pub struct EulerTourRmq {
    pub tin: Vec<i32>,
    pub tout: Vec<i32>,
    pub depths: Vec<u16>,
    pub parents: Vec<i32>,
    pub root_dists: Vec<f64>,
    pub comp_id: Vec<i32>,
    first_pos: Vec<usize>,
    rmq_depths: Vec<u32>,
    rmq_nodes: Vec<i32>,
    tour_len: usize,
}

impl EulerTourRmq {
    pub fn build(
        n_s: usize,
        n_e: usize,
        edge_indptr: &[u32],
        edge_targets: &[u32],
        edge_types: &[u32],
        branch_lengths: &[f64],
        with_rmq: bool,
    ) -> Self {
        let n = n_e.saturating_sub(n_s);
        let mut tin = vec![-1i32; n];
        let mut tout = vec![-1i32; n];
        let mut depths = vec![0u16; n];
        let mut parents = vec![-1i32; n];
        let mut root_dists = vec![0.0f64; n];
        let mut comp_id = vec![-1i32; n];

        if n == 0 {
            return Self {
                tin,
                tout,
                depths,
                parents,
                root_dists,
                comp_id,
                first_pos: Vec::new(),
                rmq_depths: Vec::new(),
                rmq_nodes: Vec::new(),
                tour_len: 0,
            };
        }

        let mut in_deg = vec![0i32; n];
        for u_loc in 0..n {
            let gu = n_s + u_loc;
            if gu + 1 >= edge_indptr.len() {
                break;
            }
            let ks = edge_indptr[gu] as usize;
            let ke = (edge_indptr[gu + 1] as usize)
                .min(edge_targets.len())
                .min(edge_types.len());
            for k in ks..ke {
                let gv = edge_targets[k] as usize;
                if gv >= n_s && gv < n_e && gv != gu && edge_is_directed(edge_types[k]) {
                    in_deg[gv - n_s] += 1;
                }
            }
        }

        let mut stack_u = vec![0usize; n];
        let mut stack_next = vec![0usize; n];
        let mut first_pos = vec![0usize; if with_rmq { n } else { 0 }];
        let mut tour_nodes = Vec::with_capacity(if with_rmq { 2 * n } else { 0 });
        let mut tour_depths = Vec::with_capacity(if with_rmq { 2 * n } else { 0 });

        let mut timer = 0i32;
        let mut cur_comp = 0i32;

        for pass_id in 0..2 {
            for start_u in 0..n {
                if tin[start_u] >= 0 || (pass_id == 0 && in_deg[start_u] != 0) {
                    continue;
                }
                if start_u + n_s + 1 >= edge_indptr.len() {
                    continue;
                }
                let cid = cur_comp;
                cur_comp += 1;

                let mut sp: isize = 0;
                stack_u[0] = start_u;
                stack_next[0] = edge_indptr[n_s + start_u] as usize;
                tin[start_u] = timer;
                timer += 1;
                comp_id[start_u] = cid;
                if with_rmq {
                    first_pos[start_u] = tour_nodes.len();
                    tour_nodes.push(start_u as i32);
                    tour_depths.push(0u32);
                }

                while sp >= 0 {
                    let top = sp as usize;
                    let u_loc = stack_u[top];
                    let gu = n_s + u_loc;
                    let mut k = stack_next[top];
                    let k_end = (edge_indptr[gu + 1] as usize)
                        .min(edge_targets.len())
                        .min(edge_types.len());
                    let mut advanced = false;

                    while k < k_end {
                        let edge_idx = k;
                        let gv = edge_targets[edge_idx] as usize;
                        k += 1;
                        if gv >= n_s && gv < n_e {
                            let v_loc = gv - n_s;
                            if v_loc != u_loc && (v_loc as i32) != parents[u_loc] && tin[v_loc] < 0
                            {
                                stack_next[top] = k;
                                parents[v_loc] = u_loc as i32;
                                let d_v = u32::from(depths[u_loc]) + 1;
                                depths[v_loc] = d_v.min(65535) as u16;
                                let d = branch_lengths.get(edge_idx).copied().unwrap_or(0.0);
                                root_dists[v_loc] = root_dists[u_loc]
                                    + if d.is_finite() && d > 0.0 { d } else { 0.0 };
                                comp_id[v_loc] = cid;

                                sp += 1;
                                stack_u[sp as usize] = v_loc;
                                stack_next[sp as usize] = edge_indptr[gv] as usize;
                                tin[v_loc] = timer;
                                timer += 1;
                                if with_rmq {
                                    first_pos[v_loc] = tour_nodes.len();
                                    tour_nodes.push(v_loc as i32);
                                    tour_depths.push(d_v);
                                }
                                advanced = true;
                                break;
                            }
                        }
                    }

                    if !advanced {
                        tout[u_loc] = timer - 1;
                        sp -= 1;
                        if with_rmq && sp >= 0 {
                            let p_loc = stack_u[sp as usize];
                            tour_nodes.push(p_loc as i32);
                            tour_depths.push(u32::from(depths[p_loc]));
                        }
                    }
                }
            }
        }

        let tour_len = tour_nodes.len();
        if !with_rmq || tour_len == 0 {
            return Self {
                tin,
                tout,
                depths,
                parents,
                root_dists,
                comp_id,
                first_pos,
                rmq_depths: Vec::new(),
                rmq_nodes: Vec::new(),
                tour_len: 0,
            };
        }

        let levels = (tour_len.ilog2() as usize) + 1;
        let mut rmq_depths = vec![0u32; levels * tour_len];
        let mut rmq_nodes = vec![0i32; levels * tour_len];
        rmq_depths[..tour_len].copy_from_slice(&tour_depths);
        rmq_nodes[..tour_len].copy_from_slice(&tour_nodes);

        for k in 1..levels {
            let half = 1usize << (k - 1);
            let span = 1usize << k;
            let prev_off = (k - 1) * tour_len;
            let curr_off = k * tour_len;
            for i in 0..=tour_len.saturating_sub(span) {
                let dl = rmq_depths[prev_off + i];
                let dr = rmq_depths[prev_off + i + half];
                if dl <= dr {
                    rmq_depths[curr_off + i] = dl;
                    rmq_nodes[curr_off + i] = rmq_nodes[prev_off + i];
                } else {
                    rmq_depths[curr_off + i] = dr;
                    rmq_nodes[curr_off + i] = rmq_nodes[prev_off + i + half];
                }
            }
        }

        Self {
            tin,
            tout,
            depths,
            parents,
            root_dists,
            comp_id,
            first_pos,
            rmq_depths,
            rmq_nodes,
            tour_len,
        }
    }

    #[inline(always)]
    pub fn lca(&self, u: usize, v: usize) -> i32 {
        if self.comp_id[u] < 0 || self.comp_id[u] != self.comp_id[v] {
            return -1;
        }
        if u == v {
            return u as i32;
        }
        let pu = self.first_pos[u];
        let pv = self.first_pos[v];
        let (l, r) = if pu <= pv { (pu, pv) } else { (pv, pu) };
        let k = (r - l + 1).ilog2() as usize;
        let r_idx = r + 1 - (1usize << k);
        let base = k * self.tour_len;
        let dl = unsafe { *self.rmq_depths.get_unchecked(base + l) };
        let dr = unsafe { *self.rmq_depths.get_unchecked(base + r_idx) };
        if dl <= dr {
            unsafe { *self.rmq_nodes.get_unchecked(base + l) }
        } else {
            unsafe { *self.rmq_nodes.get_unchecked(base + r_idx) }
        }
    }
}

// C-ABI Exports -------------------------------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_build_csr_from_parents(
    parents_ptr: *const i32,
    tids_ptr: *const u32,
    ranks_ptr: *const u8,
    supports_ptr: *const u8,
    bl_ptr: *const f64,
    n: usize,
    out: *mut BlPhyloTreesResult,
) {
    if out.is_null() {
        return;
    }
    if n == 0 {
        unsafe {
            *out = BlPhyloTreesResult::from_vecs(
                vec![0u32, 0u32],
                Vec::new(),
                vec![0u32],
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
        }
        return;
    }
    let parents = unsafe { slice_or_empty(parents_ptr, n) };
    let tids = unsafe { slice_or_empty(tids_ptr, n) };
    let ranks = unsafe { slice_or_empty(ranks_ptr, n) };
    let supports = unsafe { slice_or_empty(supports_ptr, n) };
    let bl = unsafe { slice_or_empty(bl_ptr, n) };
    let (nt, ip, tg, et, bl_out) = build_csr_from_parents(parents, tids, ranks, supports, bl);
    unsafe {
        *out = BlPhyloTreesResult::from_vecs(vec![0u32, nt.len() as u32], nt, ip, tg, et, bl_out);
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_euler_tour(
    trees: BlGraphsView,
    bl_ptr: *const f64,
    tree_idx: usize,
    out_tin_ptr: *mut i32,
    out_tout_ptr: *mut i32,
    out_depths_ptr: *mut u16,
    out_parents_ptr: *mut i32,
    out_dists_ptr: *mut f64,
) {
    if tree_idx >= trees.n_graphs || trees.node_offsets.is_null() {
        return;
    }
    let no = unsafe { trees.node_offsets_slice() };
    let n_s = no[tree_idx] as usize;
    let n_e = no[tree_idx + 1] as usize;
    let n = n_e.saturating_sub(n_s);
    if n == 0 {
        return;
    }
    let ip = unsafe { trees.edge_indptr_slice() };
    let tg = unsafe { trees.edge_targets_slice() };
    let et = unsafe { trees.edge_types_slice() };
    let bl = unsafe { slice_or_empty(bl_ptr, trees.total_edges) };
    let tour = EulerTourRmq::build(n_s, n_e, ip, tg, et, bl, false);
    unsafe {
        if !out_tin_ptr.is_null() {
            slice_mut_or_empty(out_tin_ptr, n).copy_from_slice(&tour.tin);
        }
        if !out_tout_ptr.is_null() {
            slice_mut_or_empty(out_tout_ptr, n).copy_from_slice(&tour.tout);
        }
        if !out_depths_ptr.is_null() {
            slice_mut_or_empty(out_depths_ptr, n).copy_from_slice(&tour.depths);
        }
        if !out_parents_ptr.is_null() {
            slice_mut_or_empty(out_parents_ptr, n).copy_from_slice(&tour.parents);
        }
        if !out_dists_ptr.is_null() {
            slice_mut_or_empty(out_dists_ptr, n).copy_from_slice(&tour.root_dists);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_mrca(
    trees: BlGraphsView,
    tree_idx: usize,
    query_ptr: *const i32,
    n_q: usize,
) -> i32 {
    if tree_idx >= trees.n_graphs || trees.node_offsets.is_null() || n_q == 0 || query_ptr.is_null()
    {
        return -1;
    }
    let no = unsafe { trees.node_offsets_slice() };
    let n_s = no[tree_idx] as usize;
    let n_e = no[tree_idx + 1] as usize;
    let n = n_e.saturating_sub(n_s);
    if n == 0 {
        return -1;
    }
    let ip = unsafe { trees.edge_indptr_slice() };
    let tg = unsafe { trees.edge_targets_slice() };
    let et = unsafe { trees.edge_types_slice() };
    let queries = unsafe { slice_or_empty(query_ptr, n_q) };
    let rmq = EulerTourRmq::build(n_s, n_e, ip, tg, et, &[], true);
    let mut curr = queries[0];
    if curr < 0 || (curr as usize) >= n {
        return -1;
    }
    for &q in &queries[1..] {
        if q < 0 || (q as usize) >= n {
            return -1;
        }
        curr = rmq.lca(curr as usize, q as usize);
        if curr < 0 {
            return -1;
        }
    }
    curr
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_patristic_matrices(
    trees: BlGraphsView,
    bl_ptr: *const f64,
    nodes_ptr: *const i32,
    nodes_len: usize,
    tips_only: u8,
    out: *mut BlDistMatricesResult,
) {
    if out.is_null() {
        return;
    }
    let n_trees = trees.n_graphs;
    if n_trees == 0 || trees.node_offsets.is_null() {
        unsafe {
            *out = BlDistMatricesResult::empty();
        }
        return;
    }
    let no = unsafe { trees.node_offsets_slice() };
    let nt = unsafe { trees.node_types_slice() };
    let ip = unsafe { trees.edge_indptr_slice() };
    let tg = unsafe { trees.edge_targets_slice() };
    let et = unsafe { trees.edge_types_slice() };
    let bl = unsafe { slice_or_empty(bl_ptr, trees.total_edges) };
    let explicit_nodes = if !nodes_ptr.is_null() && nodes_len > 0 {
        Some(unsafe { slice_or_empty(nodes_ptr, nodes_len) })
    } else {
        None
    };
    let only_tips = tips_only != 0;

    let mut out_no = Vec::with_capacity(n_trees + 1);
    out_no.push(0u32);
    let mut out_nt = Vec::new();
    let mut selected_nodes = Vec::new();
    let mut out_ip = Vec::new();
    out_ip.push(0u32);
    let mut cur_e = 0usize;

    let pack_dm_node = |gu: usize| -> u32 {
        if gu < nt.len() {
            let (rk, _, tid) = unpack_phylo_node(nt[gu]);
            encode_phylo_node(true, false, rk, UNANNOTATED_SUPPORT, tid)
        } else {
            encode_phylo_node(true, false, 0, UNANNOTATED_SUPPORT, 0)
        }
    };

    for g in 0..n_trees {
        let n_s = no[g] as usize;
        let n_e = no[g + 1] as usize;
        let n = n_e.saturating_sub(n_s);
        let base_g = selected_nodes.len();
        if let Some(q_nodes) = explicit_nodes {
            for &idx in q_nodes {
                if idx >= 0 && (idx as usize) < n {
                    let gu = n_s + (idx as usize);
                    selected_nodes.push(gu as u32);
                    out_nt.push(pack_dm_node(gu));
                }
            }
        } else if only_tips {
            for u_loc in 0..n {
                let gu = n_s + u_loc;
                let is_leaf = if gu < nt.len() {
                    (nt[gu] & 1) != 0
                } else if gu + 1 < ip.len() {
                    ip[gu] == ip[gu + 1]
                } else {
                    true
                };
                if is_leaf {
                    selected_nodes.push(gu as u32);
                    out_nt.push(pack_dm_node(gu));
                }
            }
        } else {
            for u_loc in 0..n {
                let gu = n_s + u_loc;
                selected_nodes.push(gu as u32);
                out_nt.push(pack_dm_node(gu));
            }
        }
        let k_g = selected_nodes.len() - base_g;
        out_no.push(selected_nodes.len() as u32);
        for i in 0..k_g {
            cur_e += k_g - 1 - i;
            out_ip.push(cur_e as u32);
        }
    }

    let mut out_tg = vec![0u32; cur_e];
    let out_et = vec![DIST_EDGE_TYPE; cur_e];
    let mut out_dist = vec![0.0f64; cur_e];

    if cur_e > 0 {
        let p_tg = SendMutPtr(out_tg.as_mut_ptr());
        let p_dist = SendMutPtr(out_dist.as_mut_ptr());
        if n_trees == 1 {
            let n_s = no[0] as usize;
            let n_e = no[1] as usize;
            let k = selected_nodes.len();
            let rmq = EulerTourRmq::build(n_s, n_e, ip, tg, et, bl, true);
            let sel = selected_nodes.as_slice();
            let ip_ref = out_ip.as_slice();
            parallel_for(k, 16, |is, ie| {
                for i in is..ie {
                    let u = (sel[i] as usize) - n_s;
                    let du = rmq.root_dists[u];
                    let row_e = ip_ref[i] as usize;
                    for j in (i + 1)..k {
                        let v = (sel[j] as usize) - n_s;
                        let anc = rmq.lca(u, v);
                        let d = if anc >= 0 {
                            (du + rmq.root_dists[v] - 2.0 * rmq.root_dists[anc as usize]).max(0.0)
                        } else {
                            f64::INFINITY
                        };
                        let pos = row_e + (j - i - 1);
                        unsafe {
                            *p_tg.ptr().add(pos) = j as u32;
                            *p_dist.ptr().add(pos) = d;
                        }
                    }
                }
            });
        } else {
            let sel = selected_nodes.as_slice();
            let no_ref = out_no.as_slice();
            let ip_ref = out_ip.as_slice();
            parallel_for(n_trees, 1, |gs, ge| {
                for g in gs..ge {
                    let base_g = no_ref[g] as usize;
                    let end_g = no_ref[g + 1] as usize;
                    let k_g = end_g - base_g;
                    if k_g <= 1 {
                        continue;
                    }
                    let n_s = no[g] as usize;
                    let n_e = no[g + 1] as usize;
                    let rmq = EulerTourRmq::build(n_s, n_e, ip, tg, et, bl, true);
                    for i in 0..k_g {
                        let u = (sel[base_g + i] as usize) - n_s;
                        let du = rmq.root_dists[u];
                        let row_e = ip_ref[base_g + i] as usize;
                        for j in (i + 1)..k_g {
                            let v = (sel[base_g + j] as usize) - n_s;
                            let anc = rmq.lca(u, v);
                            let d = if anc >= 0 {
                                (du + rmq.root_dists[v] - 2.0 * rmq.root_dists[anc as usize])
                                    .max(0.0)
                            } else {
                                f64::INFINITY
                            };
                            let pos = row_e + (j - i - 1);
                            unsafe {
                                *p_tg.ptr().add(pos) = (base_g + j) as u32;
                                *p_dist.ptr().add(pos) = d;
                            }
                        }
                    }
                }
            });
        }
    }

    unsafe {
        *out = BlDistMatricesResult {
            node_offsets: BlBuf::from_vec(out_no),
            node_types: BlBuf::from_vec(out_nt),
            edge_indptr: BlBuf::from_vec(out_ip),
            edge_targets: BlBuf::from_vec(out_tg),
            edge_types: BlBuf::from_vec(out_et),
            distances: BlBuf::from_vec(out_dist),
            selected_nodes: BlBuf::from_vec(selected_nodes),
        };
    }
}
