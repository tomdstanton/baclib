//! Distance-based phylogenetic inference (`UPGMA` via `kodama`, `NeighborJoining`) and 128-bit Zobrist `RobinsonFoulds`.

use crate::math::prng::splitmix64;
use crate::phylo::ops::{
    BlPhyloTreeResult, EulerTourRmq, UNANNOTATED_SUPPORT, build_csr_from_parents, f64_to_f16_bits,
    unpack_phylo_node, with_phylo_support,
};
use crate::phylo::topology::reroot_midpoint_core;
use crate::soa::buf::{BlBuf, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map};

type TreeVecs = (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>);

// CSR DistanceMatrix Unpacking & Batched Tree Stitching ---------------------------------------------------------------

#[inline(always)]
fn condensed_idx(n: usize, i: usize, j: usize) -> usize {
    i * (2 * n - i - 1) / 2 + (j - i - 1)
}

fn extract_condensed_from_csr(
    n_s: usize,
    n_e: usize,
    node_types: &[u32],
    edge_indptr: &[u32],
    edge_targets: &[u32],
    distances: &[f64],
    missing_dist: f64,
) -> Result<(Vec<f64>, Vec<u32>, Vec<u8>), ()> {
    let n = n_e.saturating_sub(n_s);
    let mut leaf_tids = Vec::with_capacity(n);
    let mut leaf_ranks = Vec::with_capacity(n);
    for &w in &node_types[n_s..n_e] {
        let (rk, _, tid) = unpack_phylo_node(w);
        leaf_tids.push(tid);
        leaf_ranks.push(rk);
    }
    if n <= 1 {
        return Ok((Vec::new(), leaf_tids, leaf_ranks));
    }

    let n_pairs = n * (n - 1) / 2;
    let mut sums = vec![0.0f64; n_pairs];
    let mut counts = vec![0u32; n_pairs];
    for u in 0..n {
        let e_s = edge_indptr[n_s + u] as usize;
        let e_e = edge_indptr[n_s + u + 1] as usize;
        for idx in e_s..e_e {
            let tg = edge_targets[idx] as usize;
            if tg < n_s || tg >= n_e {
                continue;
            }
            let v = tg - n_s;
            if u == v {
                continue;
            }
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            let p = condensed_idx(n, a, b);
            let d = distances[idx];
            let clean = if d.is_finite() && d > 0.0 { d } else { 0.0 };
            sums[p] += clean;
            counts[p] += 1;
        }
    }

    let allow_missing = !missing_dist.is_nan();
    let fill = if allow_missing && missing_dist.is_finite() && missing_dist > 0.0 {
        missing_dist
    } else {
        0.0
    };
    let mut condensed = Vec::with_capacity(n_pairs);
    for p in 0..n_pairs {
        let c = counts[p];
        if c > 0 {
            condensed.push(sums[p] / f64::from(c));
        } else if allow_missing {
            condensed.push(fill);
        } else {
            return Err(());
        }
    }
    Ok((condensed, leaf_tids, leaf_ranks))
}

fn stitch_phylo_batch(trees: Vec<TreeVecs>) -> (BlBuf, BlPhyloTreeResult) {
    let total_nodes: usize = trees.iter().map(|t| t.0.len()).sum();
    let total_edges: usize = trees.iter().map(|t| t.2.len()).sum();
    let mut out_no = Vec::with_capacity(trees.len() + 1);
    let mut out_nt = Vec::with_capacity(total_nodes);
    let mut out_ip = Vec::with_capacity(total_nodes + 1);
    let mut out_tg = Vec::with_capacity(total_edges);
    let mut out_et = Vec::with_capacity(total_edges);
    out_no.push(0u32);
    out_ip.push(0u32);

    let mut node_off = 0u32;
    let mut edge_off = 0u32;
    for (nt, ip, tg, et) in trees {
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
        node_off += nv;
        edge_off += ne;
        out_no.push(node_off);
    }

    (
        BlBuf::from_vec(out_no),
        BlPhyloTreeResult::from_vecs(out_nt, out_ip, out_tg, out_et),
    )
}

// UPGMA (`kodama` O(N^2) Nearest-Neighbor Chain) & Neighbor-Joining Inference -----------------------------------------

fn upgma_core(
    condensed: &mut [f64],
    n_leaves: usize,
    leaf_tids: &[u32],
    leaf_ranks: &[u8],
) -> TreeVecs {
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

    let dend = kodama::linkage(condensed, n_leaves, kodama::Method::Average);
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
    condensed: &[f64],
    n_leaves: usize,
    leaf_tids: &[u32],
    leaf_ranks: &[u8],
    root_midpoint: bool,
) -> TreeVecs {
    if n_leaves <= 2 {
        let mut c = condensed.to_vec();
        return upgma_core(&mut c, n_leaves, leaf_tids, leaf_ranks);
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
    let mut p = 0usize;
    for i in 0..n_leaves {
        for j in (i + 1)..n_leaves {
            let d = condensed[p];
            d_work[i * total_v + j] = d;
            d_work[j * total_v + i] = d;
            p += 1;
        }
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
        reroot_midpoint_core(0, nt.len(), &nt, &ip, &tg, &et).into_vecs()
    } else {
        (nt, ip, tg, et)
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
    is_leaf: Vec<u8>,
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
                is_leaf: Vec::new(),
                sorted_leaf_tids: Vec::new(),
                n_nodes: 0,
            };
        }

        let et_info = EulerTourRmq::build(n_s, n_e, edge_indptr, edge_targets, edge_types, false);
        let mut visited_u: Vec<usize> = (0..n).filter(|&u| et_info.tin[u] >= 0).collect();
        visited_u.sort_unstable_by(|&a, &b| et_info.tin[b].cmp(&et_info.tin[a]));

        let mut node_tids = Vec::with_capacity(n);
        let mut is_leaf = Vec::with_capacity(n);
        let mut sorted_leaf_tids = Vec::new();
        for u in 0..n {
            let w = node_types[n_s + u];
            let lf = (w & 1) as u8;
            let tid = (w >> 15) & 0x1_FFFF;
            node_tids.push(tid);
            is_leaf.push(lf);
            if lf != 0 && tid > 0 && et_info.tin[u] >= 0 {
                sorted_leaf_tids.push(tid);
            }
        }
        sorted_leaf_tids.sort_unstable();
        sorted_leaf_tids.dedup();

        Self {
            post_order: visited_u,
            parents: et_info.parents,
            node_tids,
            is_leaf,
            sorted_leaf_tids,
            n_nodes: n,
        }
    }

    fn node_splits(&self, shared_sorted: &[u32], unrooted: bool) -> Vec<Option<(u64, u64)>> {
        let mut out = vec![None; self.n_nodes];
        let n_shared = shared_sorted.len();
        if n_shared <= if unrooted { 3 } else { 2 } || self.n_nodes == 0 {
            return out;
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
        for &u in &self.post_order {
            if self.parents[u] < 0 || self.is_leaf[u] != 0 {
                continue;
            }
            let c = sub_cnt[u];
            if c > 1 && c < max_cnt {
                let h = (sub_lo[u], sub_hi[u]);
                let canon = if unrooted {
                    h.min((all_lo ^ h.0, all_hi ^ h.1))
                } else {
                    h
                };
                out[u] = Some(canon);
            }
        }
        out
    }

    fn extract_splits(&self, shared_sorted: &[u32], unrooted: bool) -> Vec<(u64, u64)> {
        let mut splits: Vec<(u64, u64)> = self
            .node_splits(shared_sorted, unrooted)
            .into_iter()
            .flatten()
            .collect();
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

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_upgma(
    no_ptr: *const u32,
    n_mats: usize,
    nt_ptr: *const u32,
    nt_len: usize,
    ip_ptr: *const u32,
    ip_len: usize,
    tg_ptr: *const u32,
    dist_ptr: *const f64,
    edges_len: usize,
    missing_dist: f64,
    out_no: *mut BlBuf,
    out: *mut BlPhyloTreeResult,
) -> i32 {
    if out_no.is_null() || out.is_null() {
        return -1;
    }
    if n_mats == 0 {
        unsafe {
            *out_no = BlBuf::from_vec(vec![0u32]);
            *out = BlPhyloTreeResult::empty();
        }
        return 0;
    }
    let no = unsafe { slice_or_empty(no_ptr, n_mats + 1) };
    let nt = unsafe { slice_or_empty(nt_ptr, nt_len) };
    let ip = unsafe { slice_or_empty(ip_ptr, ip_len) };
    let tg = unsafe { slice_or_empty(tg_ptr, edges_len) };
    let dist = unsafe { slice_or_empty(dist_ptr, edges_len) };

    let results: Vec<Result<TreeVecs, ()>> = parallel_map(n_mats, |b| {
        let n_s = no[b] as usize;
        let n_e = no[b + 1] as usize;
        let (mut condensed, tids, ranks) =
            extract_condensed_from_csr(n_s, n_e, nt, ip, tg, dist, missing_dist)?;
        Ok(upgma_core(
            &mut condensed,
            n_e.saturating_sub(n_s),
            &tids,
            &ranks,
        ))
    });

    let mut trees = Vec::with_capacity(n_mats);
    for res in results {
        match res {
            Ok(t) => trees.push(t),
            Err(()) => {
                unsafe {
                    *out_no = BlBuf::from_vec(vec![0u32]);
                    *out = BlPhyloTreeResult::empty();
                }
                return -1;
            }
        }
    }
    let (buf_no, tree_res) = stitch_phylo_batch(trees);
    unsafe {
        *out_no = buf_no;
        *out = tree_res;
    }
    0
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_neighbor_joining(
    no_ptr: *const u32,
    n_mats: usize,
    nt_ptr: *const u32,
    nt_len: usize,
    ip_ptr: *const u32,
    ip_len: usize,
    tg_ptr: *const u32,
    dist_ptr: *const f64,
    edges_len: usize,
    missing_dist: f64,
    root_midpoint: u8,
    out_no: *mut BlBuf,
    out: *mut BlPhyloTreeResult,
) -> i32 {
    if out_no.is_null() || out.is_null() {
        return -1;
    }
    if n_mats == 0 {
        unsafe {
            *out_no = BlBuf::from_vec(vec![0u32]);
            *out = BlPhyloTreeResult::empty();
        }
        return 0;
    }
    let no = unsafe { slice_or_empty(no_ptr, n_mats + 1) };
    let nt = unsafe { slice_or_empty(nt_ptr, nt_len) };
    let ip = unsafe { slice_or_empty(ip_ptr, ip_len) };
    let tg = unsafe { slice_or_empty(tg_ptr, edges_len) };
    let dist = unsafe { slice_or_empty(dist_ptr, edges_len) };
    let mid = root_midpoint != 0;

    let results: Vec<Result<TreeVecs, ()>> = parallel_map(n_mats, |b| {
        let n_s = no[b] as usize;
        let n_e = no[b + 1] as usize;
        let (condensed, tids, ranks) =
            extract_condensed_from_csr(n_s, n_e, nt, ip, tg, dist, missing_dist)?;
        Ok(neighbor_joining_core(
            &condensed,
            n_e.saturating_sub(n_s),
            &tids,
            &ranks,
            mid,
        ))
    });

    let mut trees = Vec::with_capacity(n_mats);
    for res in results {
        match res {
            Ok(t) => trees.push(t),
            Err(()) => {
                unsafe {
                    *out_no = BlBuf::from_vec(vec![0u32]);
                    *out = BlPhyloTreeResult::empty();
                }
                return -1;
            }
        }
    }
    let (buf_no, tree_res) = stitch_phylo_batch(trees);
    unsafe {
        *out_no = buf_no;
        *out = tree_res;
    }
    0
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

/// Stamp rounded 0..100 clade/bipartition support frequencies from `y` replicates onto `x` trees.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_annotate_supports(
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
    unrooted_flag: u8,
    out_nt: *mut BlBuf,
) {
    if out_nt.is_null() {
        return;
    }
    if x_nt_len == 0 || x_nt_ptr.is_null() {
        unsafe { *out_nt = BlBuf::empty::<u32>() };
        return;
    }
    let x_nt = unsafe { slice_or_empty(x_nt_ptr, x_nt_len) };
    let mut updated = x_nt.to_vec();
    if nx == 0 || ny == 0 || x_no_ptr.is_null() || y_no_ptr.is_null() {
        unsafe { *out_nt = BlBuf::from_vec(updated) };
        return;
    }

    let x_no = unsafe { slice_or_empty(x_no_ptr, nx + 1) };
    let x_ip = unsafe { slice_or_empty(x_ip_ptr, x_ip_len) };
    let x_tg = unsafe { slice_or_empty(x_tg_ptr, x_edges_len) };
    let x_et = unsafe { slice_or_empty(x_et_ptr, x_edges_len) };
    let y_nt = unsafe { slice_or_empty(y_nt_ptr, y_nt_len) };
    let y_no = unsafe { slice_or_empty(y_no_ptr, ny + 1) };
    let y_ip = unsafe { slice_or_empty(y_ip_ptr, y_ip_len) };
    let y_tg = unsafe { slice_or_empty(y_tg_ptr, y_edges_len) };
    let y_et = unsafe { slice_or_empty(y_et_ptr, y_edges_len) };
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

    let p_out = SendMutPtr(updated.as_mut_ptr());
    if same_leaves {
        let rep_splits: Vec<Vec<(u64, u64)>> =
            parallel_map(ny, |j| topos_y[j].extract_splits(ref_leaves, unrooted));
        let total_sp: usize = rep_splits.iter().map(Vec::len).sum();
        let mut all_rep_splits = Vec::with_capacity(total_sp);
        for rs in rep_splits {
            all_rep_splits.extend_from_slice(&rs);
        }
        all_rep_splits.sort_unstable();
        let all_ref = all_rep_splits.as_slice();
        let inv_ny = 100.0 / (ny as f64);

        parallel_for(nx, 1, |is, ie| {
            for i in is..ie {
                let n_s = x_no[i] as usize;
                let ti = &topos_x[i];
                let ns = ti.node_splits(ref_leaves, unrooted);
                for (u, sp_opt) in ns.into_iter().enumerate() {
                    if ti.is_leaf[u] != 0 || ti.parents[u] < 0 {
                        continue;
                    }
                    let sup = if let Some(sp) = sp_opt {
                        let lo = all_ref.partition_point(|&x| x < sp);
                        let hi = all_ref.partition_point(|&x| x <= sp);
                        (((hi - lo) as f64 * inv_ny).round() as u32).min(100) as u8
                    } else {
                        UNANNOTATED_SUPPORT
                    };
                    unsafe {
                        let dst = p_out.ptr().add(n_s + u);
                        *dst = with_phylo_support(*dst, sup);
                    }
                }
            }
        });
    } else {
        let min_leaves = if unrooted { 3 } else { 2 };
        parallel_for(nx, 1, |is, ie| {
            let mut shared = Vec::new();
            for i in is..ie {
                let n_s = x_no[i] as usize;
                let ti = &topos_x[i];
                let mut numer = vec![0u32; ti.n_nodes];
                let mut denom = vec![0u32; ti.n_nodes];
                for tj in &topos_y {
                    intersect_sorted_u32(&ti.sorted_leaf_tids, &tj.sorted_leaf_tids, &mut shared);
                    if shared.len() <= min_leaves {
                        continue;
                    }
                    let ns = ti.node_splits(&shared, unrooted);
                    let rep_sp = tj.extract_splits(&shared, unrooted);
                    for (u, sp_opt) in ns.into_iter().enumerate() {
                        if let Some(sp) = sp_opt {
                            denom[u] += 1;
                            if rep_sp.binary_search(&sp).is_ok() {
                                numer[u] += 1;
                            }
                        }
                    }
                }
                for u in 0..ti.n_nodes {
                    if ti.is_leaf[u] != 0 || ti.parents[u] < 0 {
                        continue;
                    }
                    let sup = if denom[u] > 0 {
                        ((100.0 * f64::from(numer[u]) / f64::from(denom[u])).round() as u32)
                            .min(100) as u8
                    } else {
                        UNANNOTATED_SUPPORT
                    };
                    unsafe {
                        let dst = p_out.ptr().add(n_s + u);
                        *dst = with_phylo_support(*dst, sup);
                    }
                }
            }
        });
    }

    unsafe { *out_nt = BlBuf::from_vec(updated) };
}
