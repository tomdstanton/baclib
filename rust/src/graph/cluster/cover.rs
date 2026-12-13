//! Greedy CSR dominating-set cover (`GreedyCoverClusterer`).

use crate::soa::buf::slice_or_empty;
use crate::soa::pool::parallel_map;

use super::*;

// 1. Greedy CSR Dominating-Set Cover (`GreedyCoverClusterer`) ---------------------------------------------------------

fn priority_order_slice(n: usize, indptr: &[u32], priorities: Option<&[i64]>) -> Vec<u32> {
    let mut order: Vec<u32> = (0..n as u32).collect();
    if let Some(pri) = priorities {
        order.sort_unstable_by(|&a, &b| {
            let pa = pri[a as usize];
            let pb = pri[b as usize];
            pb.cmp(&pa).then_with(|| a.cmp(&b))
        });
    } else {
        order.sort_unstable_by(|&a, &b| {
            let da = indptr[a as usize + 1].saturating_sub(indptr[a as usize]);
            let db = indptr[b as usize + 1].saturating_sub(indptr[b as usize]);
            db.cmp(&da).then_with(|| a.cmp(&b))
        });
    }
    order
}

fn greedy_cover_single(
    n: usize,
    indptr: &[u32],
    indices: &[u32],
    priorities: Option<&[i64]>,
    base_vertex_out: i32,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let order = priority_order_slice(n, indptr, priorities);
    let mut assigned = vec![0u8; n];
    let mut reps: Vec<i32> = Vec::with_capacity(n);
    let mut members: Vec<i32> = Vec::with_capacity(n);
    let mut offsets: Vec<i32> = Vec::with_capacity(n);
    let mut lengths: Vec<i32> = Vec::with_capacity(n);

    for &u_u32 in &order {
        let u = u_u32 as usize;
        if assigned[u] != 0 {
            continue;
        }
        assigned[u] = 1;
        let c_start = members.len();
        reps.push(base_vertex_out + u as i32);
        offsets.push(c_start as i32);
        members.push(base_vertex_out + u as i32);

        let s = indptr[u] as usize;
        let e = (indptr[u + 1] as usize).min(indices.len());
        for &v_raw in &indices[s..e] {
            let v = v_raw as usize;
            if v < n && assigned[v] == 0 {
                assigned[v] = 1;
                members.push(base_vertex_out + v as i32);
            }
        }
        let c_len = members.len() - c_start;
        if c_len > 1 {
            members[c_start..].sort_unstable();
        }
        lengths.push(c_len as i32);
    }

    (reps, members, offsets, lengths)
}

struct GraphCoverChunk {
    reps: Vec<i32>,
    members: Vec<i32>,
    lengths: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_graphs_greedy_cover(
    n_graphs: usize,
    node_offsets_ptr: *const u32,
    indptr_len: usize,
    edge_indptr_ptr: *const u32,
    nnz: usize,
    edge_targets_ptr: *const u32,
    priorities_ptr: *const i64,
    has_priorities: u8,
    symmetrize: u8,
    out: *mut BlGreedyClustersResult,
) {
    if out.is_null() {
        return;
    }
    if n_graphs == 0 || node_offsets_ptr.is_null() || edge_indptr_ptr.is_null() {
        unsafe { *out = BlGreedyClustersResult::empty() };
        return;
    }
    let node_offsets = unsafe { slice_or_empty(node_offsets_ptr, n_graphs + 1) };
    let base_node = node_offsets[0] as usize;
    let total_nodes = (node_offsets[n_graphs] as usize).saturating_sub(base_node);
    if total_nodes == 0 {
        unsafe { *out = BlGreedyClustersResult::empty() };
        return;
    }
    let edge_indptr = unsafe { slice_or_empty(edge_indptr_ptr, indptr_len) };
    let edge_targets = unsafe { slice_or_empty(edge_targets_ptr, nnz) };
    let priorities = if has_priorities != 0 && !priorities_ptr.is_null() {
        Some(unsafe { slice_or_empty(priorities_ptr, total_nodes) })
    } else {
        None
    };

    let chunks = parallel_map(n_graphs, |g| {
        let n_s = node_offsets[g] as usize;
        let n_e = node_offsets[g + 1] as usize;
        if n_e <= n_s {
            return GraphCoverChunk {
                reps: Vec::new(),
                members: Vec::new(),
                lengths: Vec::new(),
            };
        }
        let n_v = n_e - n_s;
        let loc_s = n_s - base_node;
        let pri_slice = priorities.and_then(|p| p.get(loc_s..loc_s + n_v));

        let mut edges: Vec<u64> = Vec::new();
        for u in 0..n_v {
            let gu = n_s + u;
            if gu + 1 >= edge_indptr.len() {
                break;
            }
            let es = edge_indptr[gu] as usize;
            let ee = (edge_indptr[gu + 1] as usize).min(edge_targets.len());
            for &tv in &edge_targets[es..ee] {
                let v_i = (tv as isize) - (n_s as isize);
                if v_i >= 0 && (v_i as usize) < n_v && (v_i as usize) != u {
                    let v = v_i as usize;
                    edges.push(((u as u64) << 32) | (v as u64));
                    if symmetrize != 0 {
                        edges.push(((v as u64) << 32) | (u as u64));
                    }
                }
            }
        }
        if symmetrize != 0 {
            edges.sort_unstable();
            edges.dedup();
        }
        let mut loc_deg = vec![0u32; n_v];
        for &ek in &edges {
            loc_deg[(ek >> 32) as usize] += 1;
        }
        let mut loc_ip = vec![0u32; n_v + 1];
        for u in 0..n_v {
            loc_ip[u + 1] = loc_ip[u] + loc_deg[u];
        }
        let loc_tg: Vec<u32> = edges.iter().map(|&ek| (ek & 0xFFFF_FFFF) as u32).collect();
        let (reps, members, _offs, lengths) =
            greedy_cover_single(n_v, &loc_ip, &loc_tg, pri_slice, loc_s as i32);
        GraphCoverChunk {
            reps,
            members,
            lengths,
        }
    });

    let tot_c: usize = chunks.iter().map(|c| c.reps.len()).sum();
    let tot_m: usize = chunks.iter().map(|c| c.members.len()).sum();
    let mut reps = Vec::with_capacity(tot_c);
    let mut members = Vec::with_capacity(tot_m);
    let mut offsets = Vec::with_capacity(tot_c);
    let mut lengths = Vec::with_capacity(tot_c);
    let mut cur_off = 0i32;

    for ch in chunks {
        reps.extend_from_slice(&ch.reps);
        members.extend_from_slice(&ch.members);
        for &ln in &ch.lengths {
            offsets.push(cur_off);
            lengths.push(ln);
            cur_off += ln;
        }
    }

    unsafe {
        *out = BlGreedyClustersResult::from_vecs(reps, members, offsets, lengths);
    }
}
