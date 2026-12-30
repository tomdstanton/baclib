//! Phylogenetic subtree induction, outgroup rerooting, and midpoint rerooting.

use crate::graph::edge_is_directed;
use crate::phylo::ops::{
    BlPhyloTreesResult, EulerTourRmq, TreeVecs, UNANNOTATED_SUPPORT, build_csr_from_parents,
    empty_tree_vecs, stitch_phylo_batch, unpack_phylo_node,
};
use crate::soa::buf::{BlGraphsView, slice_or_empty};
use crate::soa::pool::parallel_map;

// Unrooted Adjacency Contraction & Rerooting Helpers ------------------------------------------------------------------

#[inline(always)]
fn merge_support(s1: u8, s2: u8) -> u8 {
    match (s1 < UNANNOTATED_SUPPORT, s2 < UNANNOTATED_SUPPORT) {
        (true, true) => s1.max(s2),
        (true, false) => s1,
        (false, true) => s2,
        (false, false) => UNANNOTATED_SUPPORT,
    }
}

#[allow(clippy::too_many_arguments)]
fn unrooted_adj_with_contraction(
    n_s: usize,
    n_e: usize,
    node_types: &[u32],
    edge_indptr: &[u32],
    edge_targets: &[u32],
    edge_types: &[u32],
    branch_lengths: &[f64],
    preserve_node: i32,
) -> (Vec<u32>, Vec<i32>, Vec<i32>, Vec<f64>, Vec<u8>, Vec<i32>) {
    let n = n_e.saturating_sub(n_s);
    let mut orig_parent = vec![-1i32; n];
    let mut raw_edges: Vec<(u32, u32, f64)> = Vec::with_capacity(n);
    for u in 0..n {
        let gu = n_s + u;
        let ke = (edge_indptr[gu + 1] as usize)
            .min(edge_targets.len())
            .min(edge_types.len());
        for k in (edge_indptr[gu] as usize)..ke {
            let gv = edge_targets[k] as usize;
            if gv >= n_s && gv < n_e {
                let v = gv - n_s;
                if v != u {
                    if edge_is_directed(edge_types[k]) {
                        orig_parent[v] = u as i32;
                    }
                    let d = branch_lengths.get(k).copied().unwrap_or(0.0);
                    let clean_d = if d.is_finite() && d > 0.0 { d } else { 0.0 };
                    let (a, b) = if u < v {
                        (u as u32, v as u32)
                    } else {
                        (v as u32, u as u32)
                    };
                    raw_edges.push((a, b, clean_d));
                }
            }
        }
    }

    raw_edges.sort_unstable_by_key(|&(a, b, _)| (a, b));
    let mut eu = Vec::with_capacity(raw_edges.len());
    let mut ev = Vec::with_capacity(raw_edges.len());
    let mut el = Vec::with_capacity(raw_edges.len());
    let mut esup = Vec::with_capacity(raw_edges.len());
    let mut deg = vec![0i32; n];
    let mut prev: Option<(u32, u32)> = None;
    for (a, b, d) in raw_edges {
        if prev == Some((a, b)) {
            continue;
        }
        prev = Some((a, b));
        let ua = a as usize;
        let ub = b as usize;
        eu.push(a as i32);
        ev.push(b as i32);
        el.push(d);
        let sup_a = unpack_phylo_node(node_types[n_s + ua]).1;
        let sup_b = unpack_phylo_node(node_types[n_s + ub]).1;
        esup.push(if orig_parent[ub] == a as i32 {
            sup_b
        } else if orig_parent[ua] == b as i32 {
            sup_a
        } else {
            merge_support(sup_a, sup_b)
        });
        deg[ua] += 1;
        deg[ub] += 1;
    }
    let ne = eu.len();

    let mut drop_r: i32 = -1;
    if n > 2 {
        for u in 0..n {
            let w = node_types[n_s + u];
            let is_root = ((w >> 1) & 1) != 0;
            let (rk, sup, tid) = unpack_phylo_node(w);
            if (u as i32) != preserve_node
                && deg[u] == 2
                && is_root
                && tid == 0
                && rk == 0
                && sup >= UNANNOTATED_SUPPORT
            {
                drop_r = u as i32;
                break;
            }
        }
    }

    let mut old_to_new = vec![0i32; n];
    let (m, new_nt) = if drop_r < 0 {
        for (u, slot) in old_to_new.iter_mut().enumerate() {
            *slot = u as i32;
        }
        (n, node_types[n_s..n_e].to_vec())
    } else {
        let mut e1: Option<usize> = None;
        let mut e2: Option<usize> = None;
        let mut a = -1i32;
        let mut b = -1i32;
        for e in 0..ne {
            if eu[e] == drop_r || ev[e] == drop_r {
                let nbr = if eu[e] == drop_r { ev[e] } else { eu[e] };
                if e1.is_none() {
                    e1 = Some(e);
                    a = nbr;
                } else {
                    e2 = Some(e);
                    b = nbr;
                }
            }
        }
        let i1 = e1.unwrap();
        let i2 = e2.unwrap();
        let merged_len = el[i1] + el[i2];
        let merged_sup = merge_support(esup[i1], esup[i2]);
        eu[i2] = -1;
        let mut placed = false;
        for e in 0..ne {
            if e != i1 && e != i2 && ((eu[e] == a && ev[e] == b) || (eu[e] == b && ev[e] == a)) {
                el[e] = merged_len;
                esup[e] = merge_support(esup[e], merged_sup);
                eu[i1] = -1;
                placed = true;
                break;
            }
        }
        if !placed {
            eu[i1] = a;
            ev[i1] = b;
            el[i1] = merged_len;
            esup[i1] = merged_sup;
        }
        let mut nnt = Vec::with_capacity(n - 1);
        let mut w_idx = 0i32;
        for u in 0..n {
            if (u as i32) == drop_r {
                old_to_new[u] = -1;
            } else {
                old_to_new[u] = w_idx;
                nnt.push(node_types[n_s + u]);
                w_idx += 1;
            }
        }
        (n - 1, nnt)
    };

    let mut c_deg = vec![0i32; m];
    for e in 0..ne {
        if eu[e] >= 0 {
            let nu = old_to_new[eu[e] as usize];
            let nv = old_to_new[ev[e] as usize];
            eu[e] = nu;
            ev[e] = nv;
            c_deg[nu as usize] += 1;
            c_deg[nv as usize] += 1;
        }
    }
    let mut u_ptr = vec![0i32; m + 1];
    for i in 0..m {
        u_ptr[i + 1] = u_ptr[i] + c_deg[i];
    }
    let nnz = u_ptr[m] as usize;
    let mut u_dst = vec![0i32; nnz];
    let mut u_len = vec![0.0f64; nnz];
    let mut u_sup = vec![UNANNOTATED_SUPPORT; nnz];
    let mut heads = u_ptr[..m].to_vec();
    for e in 0..ne {
        if eu[e] >= 0 {
            let nu = eu[e] as usize;
            let nv = ev[e] as usize;
            let le = el[e];
            let se = esup[e];
            let pa = heads[nu] as usize;
            let pb = heads[nv] as usize;
            u_dst[pa] = nv as i32;
            u_len[pa] = le;
            u_sup[pa] = se;
            heads[nu] += 1;
            u_dst[pb] = nu as i32;
            u_len[pb] = le;
            u_sup[pb] = se;
            heads[nv] += 1;
        }
    }
    (new_nt, u_ptr, u_dst, u_len, u_sup, old_to_new)
}

#[allow(clippy::too_many_arguments)]
fn orient_from_root_or_split(
    nt: &[u32],
    u_ptr: &[i32],
    u_dst: &[i32],
    u_len: &[f64],
    u_sup: &[u8],
    root_a: usize,
    root_b: i32,
    len_a: f64,
    len_b: f64,
) -> TreeVecs {
    let m = nt.len();
    if m == 0 {
        return empty_tree_vecs();
    }
    let split = root_b >= 0 && (root_b as usize) != root_a;
    let out_n = if split { m + 1 } else { m };
    let mut parents = vec![-1i32; out_n];
    let mut bl = vec![0.0f64; out_n];
    let mut supports = vec![UNANNOTATED_SUPPORT; out_n];
    let mut visited = vec![0u8; m];
    let mut queue = Vec::with_capacity(m);

    if split {
        let rb = root_b as usize;
        let syn_r = m as i32;
        let mut split_sup = UNANNOTATED_SUPPORT;
        for k in (u_ptr[root_a] as usize)..(u_ptr[root_a + 1] as usize) {
            if u_dst[k] as usize == rb {
                split_sup = u_sup[k];
                break;
            }
        }
        visited[root_a] = 1;
        visited[rb] = 1;
        parents[root_a] = syn_r;
        parents[rb] = syn_r;
        bl[root_a] = len_a.max(0.0);
        bl[rb] = len_b.max(0.0);
        if u_ptr[root_a + 1] - u_ptr[root_a] > 1 {
            supports[root_a] = split_sup;
        }
        if u_ptr[rb + 1] - u_ptr[rb] > 1 {
            supports[rb] = split_sup;
        }
        queue.push(root_a);
        queue.push(rb);
    } else {
        visited[root_a] = 1;
        queue.push(root_a);
    }

    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        for k in (u_ptr[u] as usize)..(u_ptr[u + 1] as usize) {
            let v = u_dst[k] as usize;
            if visited[v] == 0 {
                visited[v] = 1;
                parents[v] = u as i32;
                bl[v] = u_len[k].max(0.0);
                supports[v] = u_sup[k];
                queue.push(v);
            }
        }
    }

    let mut taxon_ids = vec![0u32; out_n];
    let mut ranks = vec![0u8; out_n];
    for (i, &w) in nt.iter().enumerate() {
        let (rk, _sup, tid) = unpack_phylo_node(w);
        ranks[i] = rk;
        taxon_ids[i] = tid;
    }
    build_csr_from_parents(&parents, &taxon_ids, &ranks, &supports, &bl)
}

fn tree_bfs_farthest(
    start_u: usize,
    u_ptr: &[i32],
    u_dst: &[i32],
    u_len: &[f64],
) -> (usize, Vec<f64>, Vec<i32>) {
    let m = u_ptr.len().saturating_sub(1);
    let mut dists = vec![-1.0f64; m];
    let mut parents = vec![-1i32; m];
    let mut queue = Vec::with_capacity(m);
    dists[start_u] = 0.0;
    queue.push(start_u);
    let mut head = 0usize;
    let mut far_u = start_u;
    let mut max_d = 0.0f64;

    while head < queue.len() {
        let u = queue[head];
        head += 1;
        let du = dists[u];
        if du > max_d {
            max_d = du;
            far_u = u;
        }
        for k in (u_ptr[u] as usize)..(u_ptr[u + 1] as usize) {
            let v = u_dst[k] as usize;
            if dists[v] < 0.0 {
                dists[v] = du + u_len[k];
                parents[v] = u as i32;
                queue.push(v);
            }
        }
    }
    (far_u, dists, parents)
}

#[allow(clippy::too_many_arguments)]
fn reroot_outgroup_core(
    n_s: usize,
    n_e: usize,
    nt_all: &[u32],
    ip: &[u32],
    tg: &[u32],
    et: &[u32],
    bl: &[f64],
    outgroup_loc: i32,
) -> TreeVecs {
    let n = n_e.saturating_sub(n_s);
    if n == 0
        || outgroup_loc < 0
        || (outgroup_loc as usize) >= n
        || n_e > nt_all.len()
        || n_e >= ip.len()
    {
        return empty_tree_vecs();
    }
    if n == 1 {
        return (
            vec![nt_all[n_s]],
            vec![0u32, 0u32],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
    }
    let og_loc = outgroup_loc as usize;

    let mut orig_parent: i32 = -1;
    'outer: for u_loc in 0..n {
        let gu = n_s + u_loc;
        let ke = (ip[gu + 1] as usize).min(tg.len()).min(et.len());
        for k in (ip[gu] as usize)..ke {
            if (tg[k] as usize) == n_s + og_loc && edge_is_directed(et[k]) {
                orig_parent = u_loc as i32;
                break 'outer;
            }
        }
    }

    let (nt, u_ptr, u_dst, u_len, u_sup, old_to_new) =
        unrooted_adj_with_contraction(n_s, n_e, nt_all, ip, tg, et, bl, outgroup_loc);
    let og = old_to_new[og_loc] as usize;
    let s_og = u_ptr[og] as usize;
    let e_og = u_ptr[og + 1] as usize;
    if e_og - s_og == 1 {
        let nbr = u_dst[s_og];
        let half_l = 0.5 * u_len[s_og];
        return orient_from_root_or_split(
            &nt, &u_ptr, &u_dst, &u_len, &u_sup, og, nbr, half_l, half_l,
        );
    }

    if orig_parent >= 0 {
        let mut ing = old_to_new[orig_parent as usize];
        if ing < 0 {
            let g_og = n_s + og_loc;
            for k in s_og..e_og {
                let cand = u_dst[k];
                let mut was_child = false;
                for ko in (ip[g_og] as usize)..(ip[g_og + 1] as usize) {
                    let gv = tg[ko] as usize;
                    if gv >= n_s && gv < n_e {
                        let v_loc = gv - n_s;
                        if old_to_new[v_loc] == cand && edge_is_directed(et[ko]) {
                            was_child = true;
                            break;
                        }
                    }
                }
                if !was_child {
                    ing = cand;
                    break;
                }
            }
        }
        if ing >= 0 {
            for k in s_og..e_og {
                if u_dst[k] == ing {
                    let half_l = 0.5 * u_len[k];
                    return orient_from_root_or_split(
                        &nt, &u_ptr, &u_dst, &u_len, &u_sup, og, ing, half_l, half_l,
                    );
                }
            }
        }
    }

    orient_from_root_or_split(&nt, &u_ptr, &u_dst, &u_len, &u_sup, og, -1, 0.0, 0.0)
}

pub(crate) fn reroot_midpoint_core(
    n_s: usize,
    n_e: usize,
    node_types: &[u32],
    edge_indptr: &[u32],
    edge_targets: &[u32],
    edge_types: &[u32],
    branch_lengths: &[f64],
) -> TreeVecs {
    let n = n_e.saturating_sub(n_s);
    if n == 0 || n_e > node_types.len() || n_e >= edge_indptr.len() {
        return empty_tree_vecs();
    }
    if n == 1 {
        return (
            vec![node_types[n_s]],
            vec![0u32, 0u32],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
    }
    let (nt, u_ptr, u_dst, u_len, u_sup, _) = unrooted_adj_with_contraction(
        n_s,
        n_e,
        node_types,
        edge_indptr,
        edge_targets,
        edge_types,
        branch_lengths,
        -1,
    );
    let m = nt.len();
    if m <= 1 {
        return orient_from_root_or_split(&nt, &u_ptr, &u_dst, &u_len, &u_sup, 0, -1, 0.0, 0.0);
    }

    let (far_a, _, _) = tree_bfs_farthest(0, &u_ptr, &u_dst, &u_len);
    let (far_b, dists, parents) = tree_bfs_farthest(far_a, &u_ptr, &u_dst, &u_len);
    let diameter = dists[far_b];
    if diameter <= 0.0 {
        let mut path = Vec::with_capacity(m);
        let mut curr = far_b as i32;
        while curr >= 0 && path.len() < m {
            path.push(curr as usize);
            curr = parents[curr as usize];
        }
        let mid_u = path[path.len() / 2];
        if u_ptr[mid_u + 1] - u_ptr[mid_u] > 1 {
            return orient_from_root_or_split(
                &nt, &u_ptr, &u_dst, &u_len, &u_sup, mid_u, -1, 0.0, 0.0,
            );
        }
        let p_mid = parents[far_b];
        if p_mid >= 0 {
            return orient_from_root_or_split(
                &nt, &u_ptr, &u_dst, &u_len, &u_sup, far_b, p_mid, 0.0, 0.0,
            );
        }
        return orient_from_root_or_split(&nt, &u_ptr, &u_dst, &u_len, &u_sup, 0, -1, 0.0, 0.0);
    }

    let half_d = 0.5 * diameter;
    let mut curr = far_b as i32;
    while curr >= 0 {
        let cu = curr as usize;
        let p = parents[cu];
        if p < 0 {
            break;
        }
        let pu = p as usize;
        if dists[pu] <= half_d && half_d <= dists[cu] {
            if (dists[cu] - half_d).abs() <= 1e-7 && (u_ptr[cu + 1] - u_ptr[cu]) > 1 {
                return orient_from_root_or_split(
                    &nt, &u_ptr, &u_dst, &u_len, &u_sup, cu, -1, 0.0, 0.0,
                );
            }
            if (dists[pu] - half_d).abs() <= 1e-7 && (u_ptr[pu + 1] - u_ptr[pu]) > 1 {
                return orient_from_root_or_split(
                    &nt, &u_ptr, &u_dst, &u_len, &u_sup, pu, -1, 0.0, 0.0,
                );
            }
            let len_p = (half_d - dists[pu]).max(0.0);
            let len_c = ((dists[cu] - dists[pu]) - len_p).max(0.0);
            return orient_from_root_or_split(
                &nt, &u_ptr, &u_dst, &u_len, &u_sup, pu, cu as i32, len_p, len_c,
            );
        }
        curr = p;
    }
    orient_from_root_or_split(&nt, &u_ptr, &u_dst, &u_len, &u_sup, far_a, -1, 0.0, 0.0)
}

#[inline]
fn empty_single_tree() -> BlPhyloTreesResult {
    BlPhyloTreesResult::from_vecs(
        vec![0u32, 0u32],
        Vec::new(),
        vec![0u32],
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_induce_subtree(
    trees: BlGraphsView,
    bl_ptr: *const f64,
    tree_idx: usize,
    query_ptr: *const i32,
    n_q: usize,
    out: *mut BlPhyloTreesResult,
) {
    if out.is_null() {
        return;
    }
    if tree_idx >= trees.n_graphs || trees.node_offsets.is_null() || n_q == 0 || query_ptr.is_null()
    {
        unsafe {
            *out = empty_single_tree();
        }
        return;
    }
    let no = unsafe { trees.node_offsets_slice() };
    let n_s = no[tree_idx] as usize;
    let n_e = no[tree_idx + 1] as usize;
    let n = n_e.saturating_sub(n_s);
    if n == 0 {
        unsafe {
            *out = empty_single_tree();
        }
        return;
    }
    let nt = unsafe { trees.node_types_slice() };
    let ip = unsafe { trees.edge_indptr_slice() };
    let tg = unsafe { trees.edge_targets_slice() };
    let et = unsafe { trees.edge_types_slice() };
    let bl = unsafe { slice_or_empty(bl_ptr, trees.total_edges) };
    let queries = unsafe { slice_or_empty(query_ptr, n_q) };

    if n_e > nt.len() || n_e >= ip.len() {
        unsafe {
            *out = empty_single_tree();
        }
        return;
    }
    let rmq = EulerTourRmq::build(n_s, n_e, ip, tg, et, bl, true);
    let mut q_keys: Vec<(i32, usize)> = queries
        .iter()
        .filter_map(|&u| {
            if u >= 0 && (u as usize) < n {
                let uu = u as usize;
                Some((rmq.tin[uu], uu))
            } else {
                None
            }
        })
        .collect();
    if q_keys.is_empty() {
        unsafe {
            *out = empty_single_tree();
        }
        return;
    }
    q_keys.sort_unstable();
    q_keys.dedup_by_key(|x| x.1);

    let mut in_vtree = vec![false; n];
    let mut v_list: Vec<(i32, usize)> = Vec::with_capacity(2 * q_keys.len());
    for (idx, &(_, u)) in q_keys.iter().enumerate() {
        if !in_vtree[u] {
            in_vtree[u] = true;
            v_list.push((rmq.tin[u], u));
        }
        if idx > 0 {
            let anc = rmq.lca(q_keys[idx - 1].1, u);
            if anc >= 0 {
                let au = anc as usize;
                if !in_vtree[au] {
                    in_vtree[au] = true;
                    v_list.push((rmq.tin[au], au));
                }
            }
        }
    }
    v_list.sort_unstable();

    let m = v_list.len();
    let mut new_parents = vec![-1i32; m];
    let mut new_bl = vec![0.0f64; m];
    let mut stack: Vec<usize> = Vec::with_capacity(m);

    for (i, &(_, u_orig)) in v_list.iter().enumerate() {
        while let Some(&top_i) = stack.last() {
            let top_orig = v_list[top_i].1;
            if rmq.tin[top_orig] <= rmq.tin[u_orig] && rmq.tout[u_orig] <= rmq.tout[top_orig] {
                break;
            }
            stack.pop();
        }
        if let Some(&p_idx) = stack.last() {
            let p_orig = v_list[p_idx].1;
            new_parents[i] = p_idx as i32;
            new_bl[i] = (rmq.root_dists[u_orig] - rmq.root_dists[p_orig]).max(0.0);
        }
        stack.push(i);
    }

    let mut tids = Vec::with_capacity(m);
    let mut ranks = Vec::with_capacity(m);
    let mut supports = Vec::with_capacity(m);
    for &(_, u_orig) in &v_list {
        let (rk, sup, tid) = unpack_phylo_node(nt[n_s + u_orig]);
        ranks.push(rk);
        supports.push(sup);
        tids.push(tid);
    }
    let (out_nt, out_ip, out_tg, out_et, out_bl) =
        build_csr_from_parents(&new_parents, &tids, &ranks, &supports, &new_bl);
    unsafe {
        *out = BlPhyloTreesResult::from_vecs(
            vec![0u32, out_nt.len() as u32],
            out_nt,
            out_ip,
            out_tg,
            out_et,
            out_bl,
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_reroot_outgroup(
    trees: BlGraphsView,
    bl_ptr: *const f64,
    outgroups_ptr: *const i32,
    out: *mut BlPhyloTreesResult,
) {
    if out.is_null() {
        return;
    }
    let n_graphs = trees.n_graphs;
    if n_graphs == 0 || trees.node_offsets.is_null() || outgroups_ptr.is_null() {
        unsafe {
            *out = BlPhyloTreesResult::empty();
        }
        return;
    }
    let no = unsafe { trees.node_offsets_slice() };
    let nt = unsafe { trees.node_types_slice() };
    let ip = unsafe { trees.edge_indptr_slice() };
    let tg = unsafe { trees.edge_targets_slice() };
    let et = unsafe { trees.edge_types_slice() };
    let bl = unsafe { slice_or_empty(bl_ptr, trees.total_edges) };
    let outgroups = unsafe { slice_or_empty(outgroups_ptr, n_graphs) };

    let per_tree: Vec<TreeVecs> = parallel_map(n_graphs, |g| {
        let n_s = no[g] as usize;
        let n_e = no[g + 1] as usize;
        reroot_outgroup_core(n_s, n_e, nt, ip, tg, et, bl, outgroups[g])
    });

    unsafe {
        *out = stitch_phylo_batch(per_tree);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_reroot_midpoint(
    trees: BlGraphsView,
    bl_ptr: *const f64,
    out: *mut BlPhyloTreesResult,
) {
    if out.is_null() {
        return;
    }
    let n_graphs = trees.n_graphs;
    if n_graphs == 0 || trees.node_offsets.is_null() {
        unsafe {
            *out = BlPhyloTreesResult::empty();
        }
        return;
    }
    let no = unsafe { trees.node_offsets_slice() };
    let nt = unsafe { trees.node_types_slice() };
    let ip = unsafe { trees.edge_indptr_slice() };
    let tg = unsafe { trees.edge_targets_slice() };
    let et = unsafe { trees.edge_types_slice() };
    let bl = unsafe { slice_or_empty(bl_ptr, trees.total_edges) };

    let per_tree: Vec<TreeVecs> = parallel_map(n_graphs, |g| {
        let n_s = no[g] as usize;
        let n_e = no[g + 1] as usize;
        reroot_midpoint_core(n_s, n_e, nt, ip, tg, et, bl)
    });

    unsafe {
        *out = stitch_phylo_batch(per_tree);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_phylo_collapse_to_rank(
    trees: BlGraphsView,
    bl_ptr: *const f64,
    target_rank: u8,
    out: *mut BlPhyloTreesResult,
) {
    if out.is_null() {
        return;
    }
    let n_graphs = trees.n_graphs;
    if n_graphs == 0 || trees.node_offsets.is_null() {
        unsafe {
            *out = BlPhyloTreesResult::empty();
        }
        return;
    }
    let no = unsafe { trees.node_offsets_slice() };
    let nt = unsafe { trees.node_types_slice() };
    let ip = unsafe { trees.edge_indptr_slice() };
    let tg = unsafe { trees.edge_targets_slice() };
    let et = unsafe { trees.edge_types_slice() };
    let bl = unsafe { slice_or_empty(bl_ptr, trees.total_edges) };

    let per_tree: Vec<TreeVecs> = parallel_map(n_graphs, |g| {
        let n_s = no[g] as usize;
        let n_e = no[g + 1] as usize;
        let n_v = n_e.saturating_sub(n_s);
        if n_v == 0 || n_e > nt.len() || n_e >= ip.len() {
            return empty_tree_vecs();
        }
        let tour = EulerTourRmq::build(n_s, n_e, ip, tg, et, &[], false);
        let mut keep = vec![false; n_v];
        for u_loc in 0..n_v {
            let w = nt[n_s + u_loc];
            let rk = ((w >> 2) & 0x3F) as u8;
            let is_root = ((w >> 1) & 1) != 0;
            keep[u_loc] = (rk > 0 && rk <= target_rank) || (is_root && rk == 0);
        }
        for u_loc in 0..n_v {
            if keep[u_loc] {
                let mut curr = tour.parents[u_loc];
                let mut steps = 0usize;
                while curr >= 0 && (curr as usize) < n_v && !keep[curr as usize] && steps <= n_v {
                    keep[curr as usize] = true;
                    curr = tour.parents[curr as usize];
                    steps += 1;
                }
            }
        }
        let mut old_to_new = vec![u32::MAX; n_v];
        let mut kept_u = Vec::with_capacity(n_v);
        for (u_loc, &k_flag) in keep.iter().enumerate() {
            if k_flag {
                old_to_new[u_loc] = kept_u.len() as u32;
                kept_u.push(u_loc);
            }
        }
        let m = kept_u.len();
        if m == 0 {
            return empty_tree_vecs();
        }
        let mut ip_g = Vec::with_capacity(m + 1);
        ip_g.push(0u32);
        let mut in_deg = vec![0u32; m];
        let mut tg_loc = Vec::new();
        let mut et_loc = Vec::new();
        let mut bl_loc = Vec::new();
        for (new_u, &u_loc) in kept_u.iter().enumerate() {
            let gu = n_s + u_loc;
            let ks = ip[gu] as usize;
            let ke = (ip[gu + 1] as usize).min(tg.len()).min(et.len());
            for k in ks..ke {
                let gv = tg[k] as usize;
                if gv >= n_s && gv < n_e {
                    let new_v = old_to_new[gv - n_s];
                    if new_v != u32::MAX {
                        tg_loc.push(new_v);
                        et_loc.push(et[k]);
                        bl_loc.push(bl.get(k).copied().unwrap_or(0.0));
                        if (new_v as usize) != new_u {
                            in_deg[new_v as usize] += 1;
                        }
                    }
                }
            }
            ip_g.push(tg_loc.len() as u32);
        }
        let mut nt_g = Vec::with_capacity(m);
        for (new_u, &u_loc) in kept_u.iter().enumerate() {
            let out_d = ip_g[new_u + 1] - ip_g[new_u];
            let flags = u32::from(out_d == 0) | (u32::from(in_deg[new_u] == 0) << 1);
            nt_g.push((nt[n_s + u_loc] & !3u32) | flags);
        }
        (nt_g, ip_g, tg_loc, et_loc, bl_loc)
    });

    unsafe {
        *out = stitch_phylo_batch(per_tree);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::soa::buf::BlBuf;
    use std::collections::BTreeMap;

    fn take_u32_buf(b: BlBuf) -> Vec<u32> {
        if b.ptr.is_null() || b.cap == 0 {
            Vec::new()
        } else {
            unsafe { Vec::from_raw_parts(b.ptr as *mut u32, b.len, b.cap) }
        }
    }

    fn take_f64_buf(b: BlBuf) -> Vec<f64> {
        if b.ptr.is_null() || b.cap == 0 {
            Vec::new()
        } else {
            unsafe { Vec::from_raw_parts(b.ptr as *mut f64, b.len, b.cap) }
        }
    }

    fn canonical_bipartition_supports(
        nt: &[u32],
        ip: &[u32],
        tg: &[u32],
        all_leaves: &[u32],
    ) -> BTreeMap<Vec<u32>, u8> {
        fn collect(u: usize, nt: &[u32], ip: &[u32], tg: &[u32], out: &mut Vec<Vec<u32>>) {
            let mut leaves = Vec::new();
            let s = ip[u] as usize;
            let e = ip[u + 1] as usize;
            if s == e {
                let (_, _, tid) = unpack_phylo_node(nt[u]);
                leaves.push(tid);
            } else {
                for k in s..e {
                    let v = tg[k] as usize;
                    collect(v, nt, ip, tg, out);
                    leaves.extend_from_slice(&out[v]);
                }
                leaves.sort_unstable();
            }
            out[u] = leaves;
        }

        let n = nt.len();
        let root = (0..n).find(|&u| ((nt[u] >> 1) & 1) != 0).unwrap();
        let mut desc = vec![Vec::new(); n];
        collect(root, nt, ip, tg, &mut desc);

        let mut split_map = BTreeMap::new();
        for u in 0..n {
            let is_leaf = (nt[u] & 1) != 0;
            let is_root = ((nt[u] >> 1) & 1) != 0;
            let (_, sup, _) = unpack_phylo_node(nt[u]);
            if is_root || is_leaf {
                assert_eq!(sup, UNANNOTATED_SUPPORT);
                continue;
            }
            let side_a = &desc[u];
            let side_b: Vec<u32> = all_leaves
                .iter()
                .copied()
                .filter(|t| side_a.binary_search(t).is_err())
                .collect();
            let key = if side_a.len() < side_b.len()
                || (side_a.len() == side_b.len() && side_a < &side_b)
            {
                side_a.clone()
            } else {
                side_b
            };
            if let Some(&prev) = split_map.get(&key) {
                assert_eq!(prev, sup);
            } else {
                split_map.insert(key, sup);
            }
        }
        split_map
    }

    #[test]
    fn reroot_preserves_bipartition_supports() {
        // 6-taxon tree: (((t1, t2):91, t3):82, (t4, (t5, t6):73))
        // Nodes: 0=root, 1=clade123, 2=clade456, 3=clade12, 4=t3, 5=t1, 6=t2, 7=t4, 8=clade56, 9=t5, 10=t6
        let parents = [-1, 0, 0, 1, 1, 3, 3, 2, 2, 8, 8];
        let tids = [0, 0, 0, 0, 3, 1, 2, 4, 0, 5, 6];
        let ranks = [0u8; 11];
        let u = UNANNOTATED_SUPPORT;
        let supports = [u, 82, u, 91, u, u, u, u, 73, u, u];
        let bl = [0.0, 0.2, 0.2, 1.0, 0.2, 0.5, 0.5, 0.2, 0.2, 0.3, 0.3];
        let (nt, ip, tg, et, edge_bl) =
            build_csr_from_parents(&parents, &tids, &ranks, &supports, &bl);
        let all_leaves = [1u32, 2, 3, 4, 5, 6];

        // 1. Outgroup reroot on leaf t1 (index 5) reverses edges along root -> clade123 -> clade12 -> t1.
        let no = [0u32, nt.len() as u32];
        let view = BlGraphsView {
            node_offsets: no.as_ptr(),
            n_graphs: 1,
            node_types: nt.as_ptr(),
            total_nodes: nt.len(),
            edge_indptr: ip.as_ptr(),
            edge_targets: tg.as_ptr(),
            edge_types: et.as_ptr(),
            total_edges: tg.len(),
        };
        let outgroups = [5i32];
        let mut og_res = core::mem::MaybeUninit::<BlPhyloTreesResult>::zeroed();
        unsafe {
            bl_phylo_reroot_outgroup(
                view,
                edge_bl.as_ptr(),
                outgroups.as_ptr(),
                og_res.as_mut_ptr(),
            );
        }
        let og_res = unsafe { og_res.assume_init() };
        let _ = take_u32_buf(og_res.node_offsets);
        let og_nt = take_u32_buf(og_res.node_types);
        let og_ip = take_u32_buf(og_res.edge_indptr);
        let og_tg = take_u32_buf(og_res.edge_targets);
        let _ = take_u32_buf(og_res.edge_types);
        let _ = take_f64_buf(og_res.branch_lengths);
        let og_map = canonical_bipartition_supports(&og_nt, &og_ip, &og_tg, &all_leaves);
        assert_eq!(og_map.get(&vec![1]), Some(&UNANNOTATED_SUPPORT));
        assert_eq!(og_map.get(&vec![1, 2]), Some(&91));
        assert_eq!(og_map.get(&vec![1, 2, 3]), Some(&82));
        assert_eq!(og_map.get(&vec![5, 6]), Some(&73));

        // 2. Midpoint reroot splits internal edge (clade12, clade123) carrying support 91.
        let mut mid_res = core::mem::MaybeUninit::<BlPhyloTreesResult>::zeroed();
        unsafe {
            bl_phylo_reroot_midpoint(view, edge_bl.as_ptr(), mid_res.as_mut_ptr());
        }
        let mid_res = unsafe { mid_res.assume_init() };
        let _ = take_u32_buf(mid_res.node_offsets);
        let mid_nt = take_u32_buf(mid_res.node_types);
        let mid_ip = take_u32_buf(mid_res.edge_indptr);
        let mid_tg = take_u32_buf(mid_res.edge_targets);
        let _ = take_u32_buf(mid_res.edge_types);
        let _ = take_f64_buf(mid_res.branch_lengths);
        let mid_map = canonical_bipartition_supports(&mid_nt, &mid_ip, &mid_tg, &all_leaves);
        assert_eq!(mid_map.get(&vec![1, 2]), Some(&91));
        assert_eq!(mid_map.get(&vec![1, 2, 3]), Some(&82));
        assert_eq!(mid_map.get(&vec![5, 6]), Some(&73));
    }
}
