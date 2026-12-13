//! Distance-based phylogenetic inference (`UPGMA` via `kodama`, `NeighborJoining`) and 128-bit Zobrist `RobinsonFouldsKernel`.

use crate::math::prng::splitmix64;
use crate::phylo::ops::{
    BlPhyloTreeResult, EulerTourRmq, UNANNOTATED_SUPPORT, build_csr_from_parents, f64_to_f16_bits,
};
use crate::phylo::topology::reroot_midpoint_core;
use crate::soa::buf::{slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map};

// UPGMA (`kodama` O(N^2) Nearest-Neighbor Chain) & Neighbor-Joining Inference -----------------------------------------

fn upgma_core(
    dist_matrix: &[f64],
    n_leaves: usize,
    leaf_tids: &[u32],
    leaf_ranks: &[u8],
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    if n_leaves == 0 {
        return (Vec::new(), vec![0u32], Vec::new(), Vec::new());
    }
    if n_leaves == 1 {
        return build_csr_from_parents(&[-1], leaf_tids, leaf_ranks, &[UNANNOTATED_SUPPORT], &[0]);
    }

    let total_v = 2 * n_leaves - 1;
    let mut parents = vec![-1i32; total_v];
    let mut heights = vec![0.0f64; total_v];
    let mut bl_f16 = vec![0u16; total_v];
    let mut taxon_ids = vec![0u32; total_v];
    let mut ranks = vec![0u8; total_v];
    let supports = vec![UNANNOTATED_SUPPORT; total_v];
    taxon_ids[..n_leaves].copy_from_slice(&leaf_tids[..n_leaves]);
    ranks[..n_leaves].copy_from_slice(&leaf_ranks[..n_leaves]);

    let mut condensed = Vec::with_capacity(n_leaves * (n_leaves - 1) / 2);
    for i in 0..n_leaves {
        let row = &dist_matrix[i * n_leaves..];
        for j in (i + 1)..n_leaves {
            let d = 0.5 * (row[j] + dist_matrix[j * n_leaves + i]);
            condensed.push(if d.is_finite() && d > 0.0 { d } else { 0.0 });
        }
    }

    let dend = kodama::linkage(&mut condensed, n_leaves, kodama::Method::Average);
    for (step_idx, step) in dend.steps().iter().enumerate() {
        let new_u = n_leaves + step_idx;
        let c1 = step.cluster1;
        let c2 = step.cluster2;
        let d = if step.dissimilarity.is_finite() && step.dissimilarity > 0.0 {
            step.dissimilarity
        } else {
            0.0
        };
        let h = (0.5 * d).max(heights[c1]).max(heights[c2]);
        heights[new_u] = h;
        parents[c1] = new_u as i32;
        parents[c2] = new_u as i32;
        bl_f16[c1] = f64_to_f16_bits((h - heights[c1]).max(0.0));
        bl_f16[c2] = f64_to_f16_bits((h - heights[c2]).max(0.0));
    }

    build_csr_from_parents(&parents, &taxon_ids, &ranks, &supports, &bl_f16)
}

fn neighbor_joining_core(
    dist_matrix: &[f64],
    n_leaves: usize,
    leaf_tids: &[u32],
    leaf_ranks: &[u8],
    root_midpoint: bool,
) -> BlPhyloTreeResult {
    if n_leaves <= 2 {
        let (nt, ip, tg, et) = upgma_core(dist_matrix, n_leaves, leaf_tids, leaf_ranks);
        return BlPhyloTreeResult::from_vecs(nt, ip, tg, et);
    }

    let total_v = 2 * n_leaves - 1;
    let mut parents = vec![-1i32; total_v];
    let mut bl_f16 = vec![0u16; total_v];
    let mut taxon_ids = vec![0u32; total_v];
    let mut ranks = vec![0u8; total_v];
    let supports = vec![UNANNOTATED_SUPPORT; total_v];
    taxon_ids[..n_leaves].copy_from_slice(&leaf_tids[..n_leaves]);
    ranks[..n_leaves].copy_from_slice(&leaf_ranks[..n_leaves]);

    let mut active: Vec<usize> = (0..n_leaves).collect();
    let mut d_work = vec![0.0f64; total_v * total_v];
    for i in 0..n_leaves {
        d_work[i * total_v..i * total_v + n_leaves]
            .copy_from_slice(&dist_matrix[i * n_leaves..(i + 1) * n_leaves]);
    }
    let mut r_sum = vec![0.0f64; total_v];
    for i in 0..n_leaves {
        let row = &d_work[i * total_v..i * total_v + n_leaves];
        let mut s = 0.0f64;
        for (k, &v) in row.iter().enumerate() {
            if k != i {
                s += v;
            }
        }
        r_sum[i] = s;
    }

    for step in 0..(n_leaves - 2) {
        let new_u = n_leaves + step;
        let n_active = active.len();
        let denom = (n_active - 2) as f64;
        let mut best_ai = 0usize;
        let mut best_aj = 1usize;
        let mut min_q = f64::INFINITY;
        for ai in 0..n_active {
            let i = active[ai];
            let ri = r_sum[i];
            let row = &d_work[i * total_v..];
            for (aj, &j) in active.iter().enumerate().skip(ai + 1) {
                let q_ij = denom * row[j] - ri - r_sum[j];
                if q_ij < min_q {
                    min_q = q_ij;
                    best_ai = ai;
                    best_aj = aj;
                }
            }
        }

        let best_i = active[best_ai];
        let best_j = active[best_aj];
        let dij = d_work[best_i * total_v + best_j];
        let li = (0.5 * dij + (r_sum[best_i] - r_sum[best_j]) / (2.0 * denom)).max(0.0);
        let lj = (dij - li).max(0.0);
        parents[best_i] = new_u as i32;
        parents[best_j] = new_u as i32;
        bl_f16[best_i] = f64_to_f16_bits(li);
        bl_f16[best_j] = f64_to_f16_bits(lj);

        active.remove(best_aj);
        active.remove(best_ai);

        let mut sum_new = 0.0f64;
        for &k in &active {
            let d_ik = d_work[best_i * total_v + k];
            let d_jk = d_work[best_j * total_v + k];
            let dk = (0.5 * (d_ik + d_jk - dij)).max(0.0);
            d_work[new_u * total_v + k] = dk;
            d_work[k * total_v + new_u] = dk;
            r_sum[k] = (r_sum[k] - d_ik - d_jk + dk).max(0.0);
            sum_new += dk;
        }
        r_sum[new_u] = sum_new;
        active.push(new_u);
    }

    if active.len() >= 2 {
        let rem_a = active[0];
        let rem_b = active[1];
        let root_u = (total_v - 1) as i32;
        let f16_ab = f64_to_f16_bits((0.5 * d_work[rem_a * total_v + rem_b]).max(0.0));
        parents[rem_a] = root_u;
        parents[rem_b] = root_u;
        bl_f16[rem_a] = f16_ab;
        bl_f16[rem_b] = f16_ab;
    }

    let (nt, ip, tg, et) = build_csr_from_parents(&parents, &taxon_ids, &ranks, &supports, &bl_f16);
    if root_midpoint && nt.len() > 2 {
        reroot_midpoint_core(0, nt.len(), &nt, &ip, &tg, &et)
    } else {
        BlPhyloTreeResult::from_vecs(nt, ip, tg, et)
    }
}

// 128-bit Zobrist Clade-Split Hashing for Robinson-Foulds (`O(N)` per Tree) -------------------------------------------

#[inline(always)]
fn taxon_zobrist_128(taxon_id: u32) -> (u64, u64) {
    let lo = splitmix64(u64::from(taxon_id) ^ 0x243F_6A88_85A3_08D3);
    let hi = splitmix64(u64::from(taxon_id) ^ 0x1319_8A2E_0370_7344);
    (lo, hi)
}

struct PreparedTreeTopology {
    post_order: Vec<usize>,
    parents: Vec<i32>,
    node_tids: Vec<u32>,
    sorted_leaf_tids: Vec<u32>,
    n_nodes: usize,
}

impl PreparedTreeTopology {
    fn from_span(
        n_s: usize,
        n_e: usize,
        node_types: &[u32],
        edge_indptr: &[u32],
        edge_targets: &[u32],
        edge_types: &[u32],
    ) -> Self {
        let n = n_e.saturating_sub(n_s);
        if n == 0 {
            return Self {
                post_order: Vec::new(),
                parents: Vec::new(),
                node_tids: Vec::new(),
                sorted_leaf_tids: Vec::new(),
                n_nodes: 0,
            };
        }

        let et_info = EulerTourRmq::build(n_s, n_e, edge_indptr, edge_targets, edge_types, false);
        let mut visited_u: Vec<usize> = (0..n).filter(|&u| et_info.tin[u] >= 0).collect();
        visited_u.sort_unstable_by(|&a, &b| et_info.tin[b].cmp(&et_info.tin[a]));

        let mut node_tids = Vec::with_capacity(n);
        let mut sorted_leaf_tids = Vec::new();
        for u in 0..n {
            let w = node_types[n_s + u];
            let is_leaf = (w & 1) != 0;
            let tid = (w >> 15) & 0x1_FFFF;
            node_tids.push(tid);
            if is_leaf && tid > 0 && et_info.tin[u] >= 0 {
                sorted_leaf_tids.push(tid);
            }
        }
        sorted_leaf_tids.sort_unstable();
        sorted_leaf_tids.dedup();

        Self {
            post_order: visited_u,
            parents: et_info.parents,
            node_tids,
            sorted_leaf_tids,
            n_nodes: n,
        }
    }

    fn extract_splits(&self, shared_sorted: &[u32], unrooted: bool) -> Vec<(u64, u64)> {
        let n_shared = shared_sorted.len();
        if n_shared <= if unrooted { 3 } else { 2 } || self.n_nodes == 0 {
            return Vec::new();
        }

        let mut all_lo = 0u64;
        let mut all_hi = 0u64;
        for &tid in shared_sorted {
            let (lo, hi) = taxon_zobrist_128(tid);
            all_lo ^= lo;
            all_hi ^= hi;
        }

        let mut sub_lo = vec![0u64; self.n_nodes];
        let mut sub_hi = vec![0u64; self.n_nodes];
        let mut sub_cnt = vec![0u32; self.n_nodes];

        let mut seen_tid: Vec<u32> = Vec::with_capacity(n_shared);
        for &u in &self.post_order {
            let tid = self.node_tids[u];
            if tid > 0 && shared_sorted.binary_search(&tid).is_ok() {
                seen_tid.push(tid);
            }
        }
        seen_tid.sort_unstable();
        let has_dup_tids = seen_tid.windows(2).any(|w| w[0] == w[1]);

        if !has_dup_tids {
            for &u in &self.post_order {
                let tid = self.node_tids[u];
                if tid > 0 && shared_sorted.binary_search(&tid).is_ok() {
                    let (lo, hi) = taxon_zobrist_128(tid);
                    sub_lo[u] ^= lo;
                    sub_hi[u] ^= hi;
                    sub_cnt[u] += 1;
                }
                let p = self.parents[u];
                if p >= 0 {
                    let pu = p as usize;
                    sub_lo[pu] ^= sub_lo[u];
                    sub_hi[pu] ^= sub_hi[u];
                    sub_cnt[pu] += sub_cnt[u];
                }
            }
        } else {
            let words = n_shared.div_ceil(64);
            let mut bits = vec![0u64; self.n_nodes * words];
            for &u in &self.post_order {
                let tid = self.node_tids[u];
                if tid > 0
                    && let Ok(pos) = shared_sorted.binary_search(&tid)
                {
                    bits[u * words + (pos >> 6)] |= 1u64 << (pos & 63);
                }
                let p = self.parents[u];
                if p >= 0 {
                    let pu = p as usize;
                    for w in 0..words {
                        bits[pu * words + w] |= bits[u * words + w];
                    }
                }
            }
            for &u in &self.post_order {
                let row = &bits[u * words..(u + 1) * words];
                let mut cnt = 0u32;
                let mut lo_acc = 0u64;
                let mut hi_acc = 0u64;
                for (w_idx, &word) in row.iter().enumerate() {
                    let mut m = word;
                    while m != 0 {
                        let b = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let tid = shared_sorted[w_idx * 64 + b];
                        let (lo, hi) = taxon_zobrist_128(tid);
                        lo_acc ^= lo;
                        hi_acc ^= hi;
                        cnt += 1;
                    }
                }
                sub_lo[u] = lo_acc;
                sub_hi[u] = hi_acc;
                sub_cnt[u] = cnt;
            }
        }

        let max_cnt = if unrooted {
            (n_shared - 1) as u32
        } else {
            n_shared as u32
        };
        let mut splits = Vec::with_capacity(self.n_nodes);
        for &u in &self.post_order {
            let c = sub_cnt[u];
            if c > 1 && c < max_cnt {
                let h = (sub_lo[u], sub_hi[u]);
                let canon = if unrooted {
                    h.min((all_lo ^ h.0, all_hi ^ h.1))
                } else {
                    h
                };
                splits.push(canon);
            }
        }
        splits.sort_unstable();
        splits.dedup();
        splits
    }
}

#[inline]
fn sorted_splits_rf(a: &[(u64, u64)], b: &[(u64, u64)], normalize: bool) -> f64 {
    let na = a.len();
    let nb = b.len();
    if na == 0 && nb == 0 {
        return 0.0;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    let mut common = 0usize;
    while i < na && j < nb {
        match a[i].cmp(&b[j]) {
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
            core::cmp::Ordering::Equal => {
                common += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let sym_diff = (na + nb - 2 * common) as f64;
    if normalize {
        let denom = (na + nb) as f64;
        if denom > 0.0 { sym_diff / denom } else { 0.0 }
    } else {
        sym_diff
    }
}

#[inline]
fn intersect_sorted_u32(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    out.clear();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            core::cmp::Ordering::Less => i += 1,
            core::cmp::Ordering::Greater => j += 1,
            core::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
}

// C-ABI Exports -------------------------------------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_upgma(
    dist_ptr: *const f64,
    n_leaves: usize,
    tids_ptr: *const u32,
    ranks_ptr: *const u8,
    out: *mut BlPhyloTreeResult,
) {
    if out.is_null() {
        return;
    }
    let dist = unsafe { slice_or_empty(dist_ptr, n_leaves * n_leaves) };
    let tids = unsafe { slice_or_empty(tids_ptr, n_leaves) };
    let ranks = unsafe { slice_or_empty(ranks_ptr, n_leaves) };
    let (nt, ip, tg, et) = upgma_core(dist, n_leaves, tids, ranks);
    unsafe {
        *out = BlPhyloTreeResult::from_vecs(nt, ip, tg, et);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_neighbor_joining(
    dist_ptr: *const f64,
    n_leaves: usize,
    tids_ptr: *const u32,
    ranks_ptr: *const u8,
    root_midpoint: u8,
    out: *mut BlPhyloTreeResult,
) {
    if out.is_null() {
        return;
    }
    let dist = unsafe { slice_or_empty(dist_ptr, n_leaves * n_leaves) };
    let tids = unsafe { slice_or_empty(tids_ptr, n_leaves) };
    let ranks = unsafe { slice_or_empty(ranks_ptr, n_leaves) };
    unsafe {
        *out = neighbor_joining_core(dist, n_leaves, tids, ranks, root_midpoint != 0);
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_robinson_foulds(
    x_nt_ptr: *const u32,
    x_nt_len: usize,
    x_no_ptr: *const u32,
    nx: usize,
    x_ip_ptr: *const u32,
    x_ip_len: usize,
    x_tg_ptr: *const u32,
    x_et_ptr: *const u32,
    x_edges_len: usize,
    y_nt_ptr: *const u32,
    y_nt_len: usize,
    y_no_ptr: *const u32,
    ny: usize,
    y_ip_ptr: *const u32,
    y_ip_len: usize,
    y_tg_ptr: *const u32,
    y_et_ptr: *const u32,
    y_edges_len: usize,
    symmetric_flag: u8,
    normalize_flag: u8,
    unrooted_flag: u8,
    out_ptr: *mut f64,
) {
    let is_sym = symmetric_flag != 0;
    let rows = nx;
    let cols = if is_sym { nx } else { ny };
    if rows == 0 || cols == 0 || out_ptr.is_null() {
        return;
    }
    let out = unsafe { slice_mut_or_empty(out_ptr, rows * cols) };
    out.fill(0.0);

    let x_nt = unsafe { slice_or_empty(x_nt_ptr, x_nt_len) };
    let x_no = unsafe { slice_or_empty(x_no_ptr, nx + 1) };
    let x_ip = unsafe { slice_or_empty(x_ip_ptr, x_ip_len) };
    let x_tg = unsafe { slice_or_empty(x_tg_ptr, x_edges_len) };
    let x_et = unsafe { slice_or_empty(x_et_ptr, x_edges_len) };

    let normalize = normalize_flag != 0;
    let unrooted = unrooted_flag != 0;

    let topos_x: Vec<PreparedTreeTopology> = parallel_map(nx, |i| {
        PreparedTreeTopology::from_span(
            x_no[i] as usize,
            x_no[i + 1] as usize,
            x_nt,
            x_ip,
            x_tg,
            x_et,
        )
    });

    if is_sym {
        if nx <= 1 {
            return;
        }
        let ref_leaves = &topos_x[0].sorted_leaf_tids;
        let same_leaves = topos_x[1..]
            .iter()
            .all(|t| &t.sorted_leaf_tids == ref_leaves);

        let p_out = SendMutPtr(out.as_mut_ptr());
        if same_leaves {
            let splits_x: Vec<Vec<(u64, u64)>> =
                parallel_map(nx, |i| topos_x[i].extract_splits(ref_leaves, unrooted));
            parallel_for(nx, 4, |is, ie| {
                for i in is..ie {
                    let si = &splits_x[i];
                    for (j, sj) in splits_x.iter().enumerate().skip(i + 1) {
                        let d = sorted_splits_rf(si, sj, normalize);
                        unsafe {
                            *p_out.ptr().add(i * nx + j) = d;
                            *p_out.ptr().add(j * nx + i) = d;
                        }
                    }
                }
            });
        } else {
            parallel_for(nx, 1, |is, ie| {
                let mut shared = Vec::new();
                for i in is..ie {
                    let ti = &topos_x[i];
                    for (j, tj) in topos_x.iter().enumerate().skip(i + 1) {
                        intersect_sorted_u32(
                            &ti.sorted_leaf_tids,
                            &tj.sorted_leaf_tids,
                            &mut shared,
                        );
                        if shared.len() <= if unrooted { 3 } else { 2 } {
                            continue;
                        }
                        let si = ti.extract_splits(&shared, unrooted);
                        let sj = tj.extract_splits(&shared, unrooted);
                        let d = sorted_splits_rf(&si, &sj, normalize);
                        unsafe {
                            *p_out.ptr().add(i * nx + j) = d;
                            *p_out.ptr().add(j * nx + i) = d;
                        }
                    }
                }
            });
        }
        return;
    }

    let y_nt = unsafe { slice_or_empty(y_nt_ptr, y_nt_len) };
    let y_no = unsafe { slice_or_empty(y_no_ptr, ny + 1) };
    let y_ip = unsafe { slice_or_empty(y_ip_ptr, y_ip_len) };
    let y_tg = unsafe { slice_or_empty(y_tg_ptr, y_edges_len) };
    let y_et = unsafe { slice_or_empty(y_et_ptr, y_edges_len) };

    let topos_y: Vec<PreparedTreeTopology> = parallel_map(ny, |j| {
        PreparedTreeTopology::from_span(
            y_no[j] as usize,
            y_no[j + 1] as usize,
            y_nt,
            y_ip,
            y_tg,
            y_et,
        )
    });

    let ref_leaves = &topos_x[0].sorted_leaf_tids;
    let same_leaves = topos_x[1..]
        .iter()
        .all(|t| &t.sorted_leaf_tids == ref_leaves)
        && topos_y.iter().all(|t| &t.sorted_leaf_tids == ref_leaves);

    let p_out = SendMutPtr(out.as_mut_ptr());
    if same_leaves {
        let splits_x: Vec<Vec<(u64, u64)>> =
            parallel_map(nx, |i| topos_x[i].extract_splits(ref_leaves, unrooted));
        let splits_y: Vec<Vec<(u64, u64)>> =
            parallel_map(ny, |j| topos_y[j].extract_splits(ref_leaves, unrooted));
        parallel_for(nx, 4, |is, ie| {
            for i in is..ie {
                let si = &splits_x[i];
                let row = unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(i * ny), ny) };
                for (j, sj) in splits_y.iter().enumerate() {
                    row[j] = sorted_splits_rf(si, sj, normalize);
                }
            }
        });
    } else {
        parallel_for(nx, 1, |is, ie| {
            let mut shared = Vec::new();
            for i in is..ie {
                let ti = &topos_x[i];
                let row = unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(i * ny), ny) };
                for (j, tj) in topos_y.iter().enumerate() {
                    intersect_sorted_u32(&ti.sorted_leaf_tids, &tj.sorted_leaf_tids, &mut shared);
                    if shared.len() <= if unrooted { 3 } else { 2 } {
                        continue;
                    }
                    let si = ti.extract_splits(&shared, unrooted);
                    let sj = tj.extract_splits(&shared, unrooted);
                    row[j] = sorted_splits_rf(&si, &sj, normalize);
                }
            }
        });
    }
}
