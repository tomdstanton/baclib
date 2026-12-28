//! `ReactionCatalog` DNF evaluation and $O(V + E)$ hypergraph `Pathways` completeness & scope expansion.

use crate::soa::buf::{BlGraphsView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use std::collections::VecDeque;

const META_MOL_ID_SHIFT: u32 = 7;
const META_MOL_ID_MASK: u32 = 0xFFFFF;
const META_CLEAR_MASK: u32 = !(META_MOL_ID_MASK << META_MOL_ID_SHIFT);

const RXN_TRANS_ROLE_SHIFT: u32 = 1;
const RXN_TRANS_ROLE_MASK: u32 = 0x3;
const RXN_CAT_ROLE_SHIFT: u32 = 6;
const RXN_CAT_ROLE_MASK: u32 = 0x1F;
const RXN_SPONT_SHIFT: u32 = 11;
const RXN_ID_SHIFT: u32 = 12;
const RXN_ID_MASK: u32 = 0xFFFF;
const RXN_ID_CLEAR_MASK: u32 = !(RXN_ID_MASK << RXN_ID_SHIFT);
const TRANS_ROLE_COFACTOR: u32 = 2;

#[inline(always)]
fn is_edge_catalyzed(et: u32, active_rxns: &[u8], role_mask: u32) -> bool {
    if ((et >> RXN_SPONT_SHIFT) & 1) != 0 {
        return true;
    }
    let cat_role = (et >> RXN_CAT_ROLE_SHIFT) & RXN_CAT_ROLE_MASK;
    if cat_role > 0 && ((role_mask >> cat_role) & 1) != 0 {
        return true;
    }
    let rxn_id = ((et >> RXN_ID_SHIFT) & RXN_ID_MASK) as usize;
    rxn_id < active_rxns.len() && active_rxns[rxn_id] != 0
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_dnf_evaluate(
    n_rxns: usize,
    rxn_c_ip_ptr: *const u32,
    c_sub_ip_ptr: *const u32,
    n_complexes: usize,
    sub_ids_ptr: *const u32,
    n_subunits: usize,
    cat_present_ptr: *const u8,
    n_cats: usize,
    active_out_ptr: *mut u8,
) {
    if n_rxns == 0 || active_out_ptr.is_null() {
        return;
    }
    let active = unsafe { slice_mut_or_empty(active_out_ptr, n_rxns) };
    active.fill(0);
    if rxn_c_ip_ptr.is_null() {
        return;
    }
    let rxn_c_ip = unsafe { slice_or_empty(rxn_c_ip_ptr, n_rxns + 1) };
    let c_sub_ip = unsafe { slice_or_empty(c_sub_ip_ptr, n_complexes + 1) };
    let sub_ids = unsafe { slice_or_empty(sub_ids_ptr, n_subunits) };
    let cat_present = unsafe { slice_or_empty(cat_present_ptr, n_cats) };

    for r in 0..n_rxns {
        let cs = rxn_c_ip[r] as usize;
        let ce = rxn_c_ip[r + 1] as usize;
        for c in cs..ce {
            let ss = c_sub_ip[c] as usize;
            let se = c_sub_ip[c + 1] as usize;
            if se <= ss {
                continue;
            }
            let mut all_present = true;
            for &cat_u32 in &sub_ids[ss..se] {
                let cid = cat_u32 as usize;
                if cid >= n_cats || cat_present[cid] == 0 {
                    all_present = false;
                    break;
                }
            }
            if all_present {
                active[r] = 1;
                break;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pathways_remap_mols(
    node_types_ptr: *const u32,
    n: usize,
    mol_remap_ptr: *const u32,
    n_remap: usize,
    out_ptr: *mut u32,
) {
    if n == 0 || out_ptr.is_null() {
        return;
    }
    let nt = unsafe { slice_or_empty(node_types_ptr, n) };
    let remap = unsafe { slice_or_empty(mol_remap_ptr, n_remap) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n) };
    for i in 0..n {
        let v = nt[i];
        let old_m = ((v >> META_MOL_ID_SHIFT) & META_MOL_ID_MASK) as usize;
        let new_m = if old_m < n_remap {
            remap[old_m] as usize
        } else {
            old_m
        };
        out[i] = (v & META_CLEAR_MASK) | (((new_m as u32) & META_MOL_ID_MASK) << META_MOL_ID_SHIFT);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pathways_remap_rxns(
    edge_types_ptr: *const u32,
    m: usize,
    rxn_remap_ptr: *const u32,
    n_remap: usize,
    out_ptr: *mut u32,
) {
    if m == 0 || out_ptr.is_null() {
        return;
    }
    let et = unsafe { slice_or_empty(edge_types_ptr, m) };
    let remap = unsafe { slice_or_empty(rxn_remap_ptr, n_remap) };
    let out = unsafe { slice_mut_or_empty(out_ptr, m) };
    for i in 0..m {
        let e = et[i];
        let old_r = ((e >> RXN_ID_SHIFT) & RXN_ID_MASK) as usize;
        let new_r = if old_r < n_remap {
            remap[old_r]
        } else {
            old_r as u32
        };
        out[i] = (e & RXN_ID_CLEAR_MASK) | ((new_r & RXN_ID_MASK) << RXN_ID_SHIFT);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pathways_completeness(
    graphs: BlGraphsView,
    active_rxns_ptr: *const u8,
    n_rxns: usize,
    role_mask: u32,
    main_only: u8,
    out_ptr: *mut f32,
) {
    let n_graphs = graphs.n_graphs;
    if n_graphs == 0 || out_ptr.is_null() {
        return;
    }
    let out = unsafe { slice_mut_or_empty(out_ptr, n_graphs) };
    out.fill(0.0);
    if graphs.node_offsets.is_null() || graphs.edge_indptr.is_null() {
        return;
    }
    let no = unsafe { graphs.node_offsets_slice() };
    let ip = unsafe { graphs.edge_indptr_slice() };
    let et = unsafe { graphs.edge_types_slice() };
    let active_rxns = unsafe { slice_or_empty(active_rxns_ptr, n_rxns) };
    let mo = main_only != 0;
    let p_out = SendMutPtr(out.as_mut_ptr());

    parallel_for(n_graphs, 16, |gs, ge| {
        let mut seen = vec![0u8; n_rxns.max(1)];
        let mut touched = Vec::<usize>::new();
        for g in gs..ge {
            let n_s = no[g] as usize;
            let n_e = no[g + 1] as usize;
            if n_e >= ip.len() {
                continue;
            }
            let e_s = ip[n_s] as usize;
            let e_e = (ip[n_e] as usize).min(et.len());
            if e_e <= e_s {
                continue;
            }
            for &idx in &touched {
                seen[idx] = 0;
            }
            touched.clear();
            let mut total_steps = 0usize;
            let mut active_steps = 0usize;
            for &edge_w in &et[e_s..e_e] {
                if mo
                    && ((edge_w >> RXN_TRANS_ROLE_SHIFT) & RXN_TRANS_ROLE_MASK)
                        == TRANS_ROLE_COFACTOR
                {
                    continue;
                }
                let rxn_id = ((edge_w >> RXN_ID_SHIFT) & RXN_ID_MASK) as usize;
                let hit = is_edge_catalyzed(edge_w, active_rxns, role_mask);
                if n_rxns > 0 && rxn_id < n_rxns {
                    let prev = seen[rxn_id];
                    if prev == 0 {
                        touched.push(rxn_id);
                        total_steps += 1;
                        if hit {
                            seen[rxn_id] = 2;
                            active_steps += 1;
                        } else {
                            seen[rxn_id] = 1;
                        }
                    } else if prev == 1 && hit {
                        seen[rxn_id] = 2;
                        active_steps += 1;
                    }
                } else {
                    total_steps += 1;
                    if hit {
                        active_steps += 1;
                    }
                }
            }
            if total_steps > 0 {
                unsafe { *p_out.ptr().add(g) = (active_steps as f32) / (total_steps as f32) };
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pathways_scope(
    graphs: BlGraphsView,
    init_reach_ptr: *const u8,
    active_rxns_ptr: *const u8,
    n_rxns: usize,
    enforce_catalysts: u8,
    role_mask: u32,
    ignore_cofactors: u8,
    out_reach_ptr: *mut u8,
) {
    let n_graphs = graphs.n_graphs;
    if n_graphs == 0
        || graphs.node_offsets.is_null()
        || out_reach_ptr.is_null()
        || init_reach_ptr.is_null()
    {
        return;
    }
    let no = unsafe { graphs.node_offsets_slice() };
    let base_node = no[0] as usize;
    let active_nodes = (no[n_graphs] as usize).saturating_sub(base_node);
    if active_nodes == 0 {
        return;
    }
    let init_reach = unsafe { slice_or_empty(init_reach_ptr, active_nodes) };
    let out_reach = unsafe { slice_mut_or_empty(out_reach_ptr, active_nodes) };
    out_reach.copy_from_slice(init_reach);
    if graphs.edge_indptr.is_null() {
        return;
    }
    let ip = unsafe { graphs.edge_indptr_slice() };
    let tg = unsafe { graphs.edge_targets_slice() };
    let et = unsafe { graphs.edge_types_slice() };
    let active_rxns = unsafe { slice_or_empty(active_rxns_ptr, n_rxns) };

    let enf_cat = enforce_catalysts != 0;
    let ign_cof = ignore_cofactors != 0;
    let p_out = SendMutPtr(out_reach.as_mut_ptr());

    parallel_for(n_graphs, 4, |gs, ge| {
        let mut triples: Vec<(u64, u32)> = Vec::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        for g in gs..ge {
            let n_s = no[g] as usize;
            let n_e = no[g + 1] as usize;
            let n_v = n_e.saturating_sub(n_s);
            if n_v == 0 || n_e >= ip.len() {
                continue;
            }
            let e_s = ip[n_s] as usize;
            let e_e = ip[n_e] as usize;
            if e_e <= e_s {
                continue;
            }
            let loc_s = n_s - base_node;
            let reach = unsafe { core::slice::from_raw_parts_mut(p_out.ptr().add(loc_s), n_v) };
            let init_g = &init_reach[loc_s..loc_s + n_v];

            triples.clear();
            for u_loc in 0..n_v {
                let gu = n_s + u_loc;
                let ks = ip[gu] as usize;
                let ke = (ip[gu + 1] as usize).min(tg.len()).min(et.len());
                for k in ks..ke {
                    let v_abs = tg[k] as usize;
                    if v_abs < n_s || v_abs >= n_e {
                        continue;
                    }
                    let v_loc = v_abs - n_s;
                    if v_loc == u_loc {
                        continue;
                    }
                    let edge_w = et[k];
                    if ign_cof
                        && ((edge_w >> RXN_TRANS_ROLE_SHIFT) & RXN_TRANS_ROLE_MASK)
                            == TRANS_ROLE_COFACTOR
                    {
                        continue;
                    }
                    if enf_cat && !is_edge_catalyzed(edge_w, active_rxns, role_mask) {
                        continue;
                    }
                    let rxn_id = (edge_w >> RXN_ID_SHIFT) & RXN_ID_MASK;
                    let key = ((v_loc as u64) << 32) | u64::from(rxn_id);
                    triples.push((key, u_loc as u32));
                }
            }
            if triples.is_empty() {
                continue;
            }
            triples.sort_unstable();
            triples.dedup();

            let mut clause_prod: Vec<usize> = Vec::new();
            let mut unmet: Vec<u32> = Vec::new();
            let mut wait_deg = vec![0u32; n_v];
            let mut wait_pairs: Vec<(usize, usize)> = Vec::new();
            queue.clear();

            let mut p = 0usize;
            while p < triples.len() {
                let k0 = triples[p].0;
                let v_loc = (k0 >> 32) as usize;
                let clause_id = clause_prod.len();
                let mut rem = 0u32;
                while p < triples.len() && triples[p].0 == k0 {
                    let u_loc = triples[p].1 as usize;
                    if init_g[u_loc] == 0 {
                        rem += 1;
                        wait_deg[u_loc] += 1;
                        wait_pairs.push((u_loc, clause_id));
                    }
                    p += 1;
                }
                clause_prod.push(v_loc);
                unmet.push(rem);
                if rem == 0 && reach[v_loc] == 0 {
                    reach[v_loc] = 1;
                    queue.push_back(v_loc);
                }
            }

            if queue.is_empty() {
                continue;
            }

            let mut w_ptr = vec![0usize; n_v + 1];
            for u in 0..n_v {
                w_ptr[u + 1] = w_ptr[u] + (wait_deg[u] as usize);
            }
            let mut w_clauses = vec![0usize; w_ptr[n_v]];
            let mut w_head = w_ptr[..n_v].to_vec();
            for &(u_loc, cid) in &wait_pairs {
                let dst = w_head[u_loc];
                w_clauses[dst] = cid;
                w_head[u_loc] = dst + 1;
            }

            while let Some(u) = queue.pop_front() {
                for &cid in &w_clauses[w_ptr[u]..w_ptr[u + 1]] {
                    if unmet[cid] > 0 {
                        unmet[cid] -= 1;
                        if unmet[cid] == 0 {
                            let v_loc = clause_prod[cid];
                            if reach[v_loc] == 0 {
                                reach[v_loc] = 1;
                                queue.push_back(v_loc);
                            }
                        }
                    }
                }
            }
        }
    });
}
