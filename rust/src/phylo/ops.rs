//! Phylogenetic tree CSR primitives, `O(1)` Euler-tour sparse-table RMQ LCA, and patristic distances.

use crate::graph::edge_is_directed;
use crate::soa::buf::{BlBuf, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

const F16_MAX: f64 = 65504.0;
pub(crate) const UNANNOTATED_SUPPORT: u8 = 127;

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
pub(crate) fn encode_phylo_edge(bl_f16: u16) -> u32 {
    1u32 | (u32::from(bl_f16) << 1) | (1u32 << 17)
}

#[inline(always)]
pub(crate) fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if ((bits >> 15) & 1) != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let frac = f64::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0.0 {
            0.0
        } else {
            sign * (frac / 1024.0) * 2.0f64.powi(-14)
        }
    } else if exp == 31 {
        sign * F16_MAX
    } else {
        sign * (1.0 + frac / 1024.0) * 2.0f64.powi(exp - 15)
    }
}

#[inline(always)]
pub(crate) fn f64_to_f16_bits(val: f64) -> u16 {
    if val <= 0.0 || val.is_nan() {
        return 0;
    }
    if val >= F16_MAX {
        return 0x7BFF;
    }
    if val < 6.103_515_625e-5 {
        let sub = (val / 2.0f64.powi(-24)).round() as i32;
        return sub.clamp(0, 0x03FF) as u16;
    }
    let mut exp = (val.log2().floor() as i32).clamp(-14, 15);
    let mut frac = ((val / 2.0f64.powi(exp) - 1.0) * 1024.0).round() as i32;
    if frac >= 1024 {
        frac = 0;
        exp += 1;
        if exp > 15 {
            return 0x7BFF;
        }
    }
    ((((exp + 15) & 0x1F) as u16) << 10) | ((frac & 0x03FF) as u16)
}

#[repr(C)]
pub struct BlPhyloTreeResult {
    pub n_nodes: usize,
    pub node_types: BlBuf,
    pub edge_indptr: BlBuf,
    pub edge_targets: BlBuf,
    pub edge_types: BlBuf,
}

impl BlPhyloTreeResult {
    pub(crate) fn empty() -> Self {
        Self {
            n_nodes: 0,
            node_types: BlBuf::empty::<u32>(),
            edge_indptr: BlBuf::from_vec(vec![0u32]),
            edge_targets: BlBuf::empty::<u32>(),
            edge_types: BlBuf::empty::<u32>(),
        }
    }

    pub(crate) fn from_vecs(nt: Vec<u32>, ip: Vec<u32>, tg: Vec<u32>, et: Vec<u32>) -> Self {
        Self {
            n_nodes: nt.len(),
            node_types: BlBuf::from_vec(nt),
            edge_indptr: BlBuf::from_vec(ip),
            edge_targets: BlBuf::from_vec(tg),
            edge_types: BlBuf::from_vec(et),
        }
    }
}

pub(crate) fn build_csr_from_parents(
    parents: &[i32],
    taxon_ids: &[u32],
    ranks: &[u8],
    supports: &[u8],
    bl_f16: &[u16],
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = parents.len();
    if n == 0 {
        return (Vec::new(), vec![0u32], Vec::new(), Vec::new());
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
    let mut et = vec![0u32; total_e];
    let mut write_pos = ip[..n].to_vec();
    for u in 0..n {
        let p = parents[u];
        if p >= 0 && (p as usize) < n && (p as usize) != u {
            let pu = p as usize;
            let pos = write_pos[pu] as usize;
            write_pos[pu] += 1;
            tg[pos] = u as u32;
            et[pos] = encode_phylo_edge(bl_f16[u]);
        }
    }
    (nt, ip, tg, et)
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
                        let gv = edge_targets[k] as usize;
                        let et = edge_types[k];
                        k += 1;
                        if gv >= n_s && gv < n_e {
                            let v_loc = gv - n_s;
                            if v_loc != u_loc && (v_loc as i32) != parents[u_loc] && tin[v_loc] < 0
                            {
                                stack_next[top] = k;
                                parents[v_loc] = u_loc as i32;
                                let d_v = u32::from(depths[u_loc]) + 1;
                                depths[v_loc] = d_v.min(65535) as u16;
                                let bl_bits = ((et >> 1) & 0xFFFF) as u16;
                                root_dists[v_loc] = root_dists[u_loc] + f16_bits_to_f64(bl_bits);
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
    bl_f16_ptr: *const u16,
    n: usize,
    out: *mut BlPhyloTreeResult,
) {
    if out.is_null() {
        return;
    }
    if n == 0 {
        unsafe {
            *out = BlPhyloTreeResult::empty();
        }
        return;
    }
    let parents = unsafe { slice_or_empty(parents_ptr, n) };
    let tids = unsafe { slice_or_empty(tids_ptr, n) };
    let ranks = unsafe { slice_or_empty(ranks_ptr, n) };
    let supports = unsafe { slice_or_empty(supports_ptr, n) };
    let bl = unsafe { slice_or_empty(bl_f16_ptr, n) };
    let (nt, ip, tg, et) = build_csr_from_parents(parents, tids, ranks, supports, bl);
    unsafe {
        *out = BlPhyloTreeResult::from_vecs(nt, ip, tg, et);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_refresh_flags(
    no_ptr: *const u32,
    n_graphs: usize,
    nt_ptr: *const u32,
    nt_len: usize,
    ip_ptr: *const u32,
    ip_len: usize,
    tg_ptr: *const u32,
    edges_len: usize,
    out_nt_ptr: *mut u32,
) {
    if n_graphs == 0 || out_nt_ptr.is_null() {
        return;
    }
    let no = unsafe { slice_or_empty(no_ptr, n_graphs + 1) };
    let n_s = no[0] as usize;
    let n_e = no[n_graphs] as usize;
    let total_v = n_e.saturating_sub(n_s);
    if total_v == 0 {
        return;
    }
    let nt = unsafe { slice_or_empty(nt_ptr, nt_len) };
    let ip = unsafe { slice_or_empty(ip_ptr, ip_len) };
    let tg = unsafe { slice_or_empty(tg_ptr, edges_len) };
    let out_nt = unsafe { slice_mut_or_empty(out_nt_ptr, total_v) };

    let mut in_deg = vec![0i32; total_v];
    for g in 0..n_graphs {
        let gs = no[g] as usize;
        let ge = no[g + 1] as usize;
        for gu in gs..ge {
            for k in (ip[gu] as usize)..(ip[gu + 1] as usize) {
                let gv = tg[k] as usize;
                if gv >= gs && gv < ge && gv != gu {
                    in_deg[gv - n_s] += 1;
                }
            }
        }
    }
    let clear_mask = !3u32;
    for g in 0..n_graphs {
        let gs = no[g] as usize;
        let ge = no[g + 1] as usize;
        for gu in gs..ge {
            let loc = gu - n_s;
            let out_d = ip[gu + 1] - ip[gu];
            let flags = (u32::from(out_d == 0)) | (u32::from(in_deg[loc] == 0) << 1);
            out_nt[loc] = (nt[gu] & clear_mask) | flags;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_euler_tour(
    n_s: usize,
    n_e: usize,
    ip_ptr: *const u32,
    ip_len: usize,
    tg_ptr: *const u32,
    et_ptr: *const u32,
    edges_len: usize,
    out_tin_ptr: *mut i32,
    out_tout_ptr: *mut i32,
    out_depths_ptr: *mut u16,
    out_parents_ptr: *mut i32,
    out_dists_ptr: *mut f64,
) {
    let n = n_e.saturating_sub(n_s);
    if n == 0 {
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, ip_len) };
    let tg = unsafe { slice_or_empty(tg_ptr, edges_len) };
    let et = unsafe { slice_or_empty(et_ptr, edges_len) };
    let tour = EulerTourRmq::build(n_s, n_e, ip, tg, et, false);
    unsafe {
        slice_mut_or_empty(out_tin_ptr, n).copy_from_slice(&tour.tin);
        slice_mut_or_empty(out_tout_ptr, n).copy_from_slice(&tour.tout);
        slice_mut_or_empty(out_depths_ptr, n).copy_from_slice(&tour.depths);
        slice_mut_or_empty(out_parents_ptr, n).copy_from_slice(&tour.parents);
        slice_mut_or_empty(out_dists_ptr, n).copy_from_slice(&tour.root_dists);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_mrca(
    n_s: usize,
    n_e: usize,
    ip_ptr: *const u32,
    ip_len: usize,
    tg_ptr: *const u32,
    et_ptr: *const u32,
    edges_len: usize,
    query_ptr: *const i32,
    n_q: usize,
) -> i32 {
    let n = n_e.saturating_sub(n_s);
    if n == 0 || n_q == 0 || query_ptr.is_null() {
        return -1;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, ip_len) };
    let tg = unsafe { slice_or_empty(tg_ptr, edges_len) };
    let et = unsafe { slice_or_empty(et_ptr, edges_len) };
    let queries = unsafe { slice_or_empty(query_ptr, n_q) };
    let rmq = EulerTourRmq::build(n_s, n_e, ip, tg, et, true);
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

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_patristic_matrix(
    n_s: usize,
    n_e: usize,
    ip_ptr: *const u32,
    ip_len: usize,
    tg_ptr: *const u32,
    et_ptr: *const u32,
    edges_len: usize,
    indices_ptr: *const i32,
    k: usize,
    out_ptr: *mut f64,
) {
    if k == 0 || out_ptr.is_null() {
        return;
    }
    let out = unsafe { slice_mut_or_empty(out_ptr, k * k) };
    out.fill(0.0);
    let n = n_e.saturating_sub(n_s);
    if n == 0 || indices_ptr.is_null() {
        return;
    }
    let ip = unsafe { slice_or_empty(ip_ptr, ip_len) };
    let tg = unsafe { slice_or_empty(tg_ptr, edges_len) };
    let et = unsafe { slice_or_empty(et_ptr, edges_len) };
    let indices = unsafe { slice_or_empty(indices_ptr, k) };
    let rmq = EulerTourRmq::build(n_s, n_e, ip, tg, et, true);
    let p_out = SendMutPtr(out.as_mut_ptr());

    parallel_for(k, 16, |is, ie| {
        for i in is..ie {
            let ui = indices[i];
            if ui < 0 || (ui as usize) >= n {
                continue;
            }
            let u = ui as usize;
            let du = rmq.root_dists[u];
            for j in (i + 1)..k {
                let vj = indices[j];
                let d = if vj >= 0 && (vj as usize) < n {
                    let v = vj as usize;
                    let anc = rmq.lca(u, v);
                    if anc >= 0 {
                        (du + rmq.root_dists[v] - 2.0 * rmq.root_dists[anc as usize]).max(0.0)
                    } else {
                        f64::INFINITY
                    }
                } else {
                    f64::INFINITY
                };
                unsafe {
                    *p_out.ptr().add(i * k + j) = d;
                    *p_out.ptr().add(j * k + i) = d;
                }
            }
        }
    });
}
