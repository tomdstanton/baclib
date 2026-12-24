//! Hierholzer Eulerian trail decomposition (`EulerianWalker`) and bounded-Dijkstra Open Chinese
//! Postman walk cover (`PostmanWalker`) over directed and bidirected state graphs.

use super::{RawWalk, StateGraph, group_weak_components, raw_walk_from_arcs, uf_find};
use crate::math::sparse::traversal::StampDijkstra;
use std::collections::HashSet;

#[derive(Copy, Clone)]
struct MultiArc {
    src: u32,
    tgt: u32,
    mult: usize,
    cost: i64,
    state_payload: u32,
    twin_arc: u32,
}

struct MultiGraph {
    n_u: usize,
    twin_node: Vec<u32>,
    arcs: Vec<MultiArc>,
}

fn build_multigraph(
    sg: &StateGraph,
    cover_nodes: bool,
    isolated_out: &mut Vec<RawWalk>,
) -> MultiGraph {
    if !cover_nodes {
        let n_u = sg.n_states;
        let twin_node: Vec<u32> = if sg.bidir {
            (0..n_u).map(|x| (x ^ 1) as u32).collect()
        } else {
            vec![u32::MAX; n_u]
        };
        sg.emit_isolated_nodes(isolated_out);
        let mut arcs = Vec::with_capacity(sg.out_tgt.len());
        for x in 0..n_u {
            for a in sg.out_ptr[x]..sg.out_ptr[x + 1] {
                let y = sg.out_tgt[a];
                let extra_nw = if sg.has_node_weights {
                    sg.node_weights[sg.state_node(y)].max(0)
                } else {
                    0
                };
                arcs.push(MultiArc {
                    src: x as u32,
                    tgt: y,
                    mult: 1,
                    cost: sg.out_wt[a].max(0).saturating_add(extra_nw),
                    state_payload: u32::MAX,
                    twin_arc: sg.out_twin[a],
                });
            }
        }
        return MultiGraph {
            n_u,
            twin_node,
            arcs,
        };
    }

    // Node-cover mode: split each state x into pole-ends (2*x = x_in, 2*x + 1 = x_out).
    // Contract complete bipartite transition bicliques (all de Bruijn / adjoint junctions and
    // 1-to-k / k-to-1 branches) into single junction nodes; retain exact transitions on
    // non-biclique components so non-existent edges are never traversed.
    let s = sg.n_states;
    let n_poles = 2 * s;
    let mut parent: Vec<usize> = (0..n_poles).collect();
    let mut uniq_trans = Vec::<(usize, usize)>::with_capacity(sg.out_tgt.len());
    for x in 0..s {
        for p in sg.out_ptr[x]..sg.out_ptr[x + 1] {
            let y = sg.out_tgt[p] as usize;
            uniq_trans.push((2 * x + 1, 2 * y));
        }
    }
    uniq_trans.sort_unstable();
    uniq_trans.dedup();
    for &(pe_out, pe_in) in &uniq_trans {
        let ru = uf_find(&mut parent, pe_out);
        let rv = uf_find(&mut parent, pe_in);
        if ru != rv {
            parent[rv] = ru;
        }
    }

    let mut comp_of_pole = vec![usize::MAX; n_poles];
    let mut comp_out_cnt = Vec::<usize>::new();
    let mut comp_in_cnt = Vec::<usize>::new();
    let mut comp_edge_cnt = Vec::<usize>::new();
    for pe in 0..n_poles {
        let r = uf_find(&mut parent, pe);
        if comp_of_pole[r] == usize::MAX {
            comp_of_pole[r] = comp_out_cnt.len();
            comp_out_cnt.push(0);
            comp_in_cnt.push(0);
            comp_edge_cnt.push(0);
        }
        let cid = comp_of_pole[r];
        comp_of_pole[pe] = cid;
        if (pe & 1) == 1 {
            comp_out_cnt[cid] += 1;
        } else {
            comp_in_cnt[cid] += 1;
        }
    }
    for &(pe_out, _) in &uniq_trans {
        comp_edge_cnt[comp_of_pole[pe_out]] += 1;
    }

    let n_comps = comp_out_cnt.len();
    let is_biclique: Vec<bool> = (0..n_comps)
        .map(|c| {
            comp_out_cnt[c] > 0
                && comp_in_cnt[c] > 0
                && comp_edge_cnt[c] == comp_out_cnt[c].saturating_mul(comp_in_cnt[c])
        })
        .collect();

    let mut pole_to_node = vec![usize::MAX; n_poles];
    let mut biclique_node = vec![usize::MAX; n_comps];
    let mut n_u = 0usize;
    for pe in 0..n_poles {
        let cid = comp_of_pole[pe];
        if is_biclique[cid] {
            if biclique_node[cid] == usize::MAX {
                biclique_node[cid] = n_u;
                n_u += 1;
            }
            pole_to_node[pe] = biclique_node[cid];
        } else {
            pole_to_node[pe] = n_u;
            n_u += 1;
        }
    }

    let mut twin_node = vec![u32::MAX; n_u];
    if sg.bidir {
        // Pole-end twin: entry of x (2*x) <-> exit of twin(x) (2*(x^1) + 1)
        for x in 0..s {
            let pe_in = 2 * x;
            let pe_out = 2 * x + 1;
            let t_in = 2 * (x ^ 1) + 1;
            let t_out = 2 * (x ^ 1);
            twin_node[pole_to_node[pe_in]] = pole_to_node[t_in] as u32;
            twin_node[pole_to_node[pe_out]] = pole_to_node[t_out] as u32;
        }
    }

    let mut arcs = Vec::<MultiArc>::with_capacity(s + uniq_trans.len());
    // Required state-arcs: node(x_in) -> node(x_out)
    for x in 0..s {
        let u = pole_to_node[2 * x] as u32;
        let v = pole_to_node[2 * x + 1] as u32;
        let cost = sg.node_weights[sg.state_node(x as u32)].max(0);
        let twin_arc = if sg.bidir { (x ^ 1) as u32 } else { u32::MAX };
        arcs.push(MultiArc {
            src: u,
            tgt: v,
            mult: 1,
            cost,
            state_payload: x as u32,
            twin_arc,
        });
    }

    // Non-biclique transitions: greedy 1-to-1 matching gets mult=1, others mult=0 (Dijkstra candidates)
    let mut non_bi: Vec<(usize, usize)> = uniq_trans
        .into_iter()
        .filter(|&(pe_out, _)| !is_biclique[comp_of_pole[pe_out]])
        .collect();
    if !non_bi.is_empty() {
        let mut p_out_deg = vec![0usize; n_poles];
        let mut p_in_deg = vec![0usize; n_poles];
        for &(a, b) in &non_bi {
            p_out_deg[a] += 1;
            p_in_deg[b] += 1;
        }
        non_bi.sort_unstable_by_key(|&(a, b)| (p_out_deg[a].min(p_in_deg[b]), a, b));

        let mut used_out = vec![false; n_poles];
        let mut used_in = vec![false; n_poles];
        let mut matched_set = HashSet::<(usize, usize)>::new();
        for &(pe_out, pe_in) in &non_bi {
            if used_out[pe_out] || used_in[pe_in] {
                continue;
            }
            if sg.bidir {
                let x = pe_out >> 1;
                let y = pe_in >> 1;
                let t_out = 2 * (y ^ 1) + 1;
                let t_in = 2 * (x ^ 1);
                if (t_out, t_in) == (pe_out, pe_in) {
                    used_out[pe_out] = true;
                    used_in[pe_in] = true;
                    matched_set.insert((pe_out, pe_in));
                } else if !used_out[t_out] && !used_in[t_in] && t_out != pe_out && t_in != pe_in {
                    used_out[pe_out] = true;
                    used_in[pe_in] = true;
                    used_out[t_out] = true;
                    used_in[t_in] = true;
                    matched_set.insert((pe_out, pe_in));
                    matched_set.insert((t_out, t_in));
                }
            } else {
                used_out[pe_out] = true;
                used_in[pe_in] = true;
                matched_set.insert((pe_out, pe_in));
            }
        }

        // Emit non-biclique transition arcs sorted so twin lookup is O(log m)
        non_bi.sort_unstable();
        let base_idx = arcs.len();
        for &(pe_out, pe_in) in &non_bi {
            let mult = usize::from(matched_set.contains(&(pe_out, pe_in)));
            let twin_arc = if sg.bidir {
                let x = pe_out >> 1;
                let y = pe_in >> 1;
                let t_key = (2 * (y ^ 1) + 1, 2 * (x ^ 1));
                match non_bi.binary_search(&t_key) {
                    Ok(pos) => (base_idx + pos) as u32,
                    Err(_) => u32::MAX,
                }
            } else {
                u32::MAX
            };
            arcs.push(MultiArc {
                src: pole_to_node[pe_out] as u32,
                tgt: pole_to_node[pe_in] as u32,
                mult,
                cost: 0,
                state_payload: u32::MAX,
                twin_arc,
            });
        }
    }

    MultiGraph {
        n_u,
        twin_node,
        arcs,
    }
}

fn augment_postman(
    mg: &mut MultiGraph,
    bidir: bool,
    deduplicate_twins: bool,
    break_cost: i64,
    max_hops: usize,
) {
    if mg.n_u == 0 || mg.arcs.is_empty() || break_cost <= 0 || max_hops == 0 {
        return;
    }
    let n_u = mg.n_u;
    let mut in_m = vec![0i64; n_u];
    let mut out_m = vec![0i64; n_u];
    let mut csr_ptr = vec![0usize; n_u + 1];
    for a in &mg.arcs {
        csr_ptr[a.src as usize + 1] += 1;
        if a.mult > 0 {
            out_m[a.src as usize] += a.mult as i64;
            in_m[a.tgt as usize] += a.mult as i64;
        }
    }
    let mut deficit = vec![0usize; n_u];
    let mut surplus = vec![0usize; n_u];
    let mut has_imbalance = false;
    for u in 0..n_u {
        if in_m[u] > out_m[u] {
            deficit[u] = (in_m[u] - out_m[u]) as usize;
            has_imbalance = true;
        } else if out_m[u] > in_m[u] {
            surplus[u] = (out_m[u] - in_m[u]) as usize;
        }
    }
    if !has_imbalance {
        return;
    }

    for u in 0..n_u {
        csr_ptr[u + 1] += csr_ptr[u];
    }
    let mut heads = csr_ptr[..n_u].to_vec();
    let mut csr_tgt = vec![0u32; mg.arcs.len()];
    let mut csr_wt = vec![0i64; mg.arcs.len()];
    let mut csr_aid = vec![0u32; mg.arcs.len()];
    for (ai, a) in mg.arcs.iter().enumerate() {
        let p = heads[a.src as usize];
        csr_tgt[p] = a.tgt;
        csr_wt[p] = a.cost.max(0);
        csr_aid[p] = ai as u32;
        heads[a.src as usize] += 1;
    }

    let mut dijk = StampDijkstra::new(n_u);
    let mut path_arena = Vec::<u32>::new();
    let mut candidates = Vec::<(i64, u32, u32, usize, usize)>::new();
    let mut tmp_path = Vec::<u32>::new();
    let max_c = break_cost - 1;

    for u in 0..n_u {
        if deficit[u] == 0 {
            continue;
        }
        dijk.search_from(
            u,
            max_c,
            max_hops,
            &csr_ptr,
            &csr_tgt,
            &csr_wt,
            &csr_aid,
            |v, cost, ws| {
                if surplus[v] > 0 {
                    ws.trace_arcs(u, v, &mut tmp_path);
                    if !tmp_path.is_empty() {
                        let ps = path_arena.len();
                        path_arena.extend_from_slice(&tmp_path);
                        candidates.push((cost, u as u32, v as u32, ps, tmp_path.len()));
                    }
                }
            },
        );
    }

    candidates.sort_unstable_by_key(|&(cost, u, v, _, _)| (cost, u, v));
    let mut twin_buf = Vec::<u32>::new();

    for (_, u_u32, v_u32, ps, pl) in candidates {
        let u = u_u32 as usize;
        let v = v_u32 as usize;
        if deficit[u] == 0 || surplus[v] == 0 {
            continue;
        }
        let path = &path_arena[ps..ps + pl];
        if !bidir || !deduplicate_twins {
            let m = deficit[u].min(surplus[v]);
            for &aid in path {
                mg.arcs[aid as usize].mult += m;
            }
            deficit[u] -= m;
            surplus[v] -= m;
        } else {
            twin_buf.clear();
            let mut valid_twin = true;
            for &aid in path.iter().rev() {
                let ta = mg.arcs[aid as usize].twin_arc;
                if ta == u32::MAX {
                    valid_twin = false;
                    break;
                }
                twin_buf.push(ta);
            }
            if !valid_twin {
                continue;
            }
            if twin_buf.as_slice() == path {
                let m = deficit[u].min(surplus[v]);
                if m > 0 {
                    for &aid in path {
                        mg.arcs[aid as usize].mult += m;
                    }
                    deficit[u] -= m;
                    surplus[v] -= m;
                }
            } else {
                let tu = mg.twin_node[v] as usize;
                let tv = mg.twin_node[u] as usize;
                if tu >= n_u || tv >= n_u {
                    continue;
                }
                if u == tu && v == tv {
                    let m = deficit[u].min(surplus[v]) / 2;
                    if m > 0 {
                        for &aid in path {
                            mg.arcs[aid as usize].mult += m;
                        }
                        for &aid in &twin_buf {
                            mg.arcs[aid as usize].mult += m;
                        }
                        deficit[u] -= 2 * m;
                        surplus[v] -= 2 * m;
                    }
                } else {
                    let m = deficit[u].min(surplus[v]).min(deficit[tu]).min(surplus[tv]);
                    if m > 0 {
                        for &aid in path {
                            mg.arcs[aid as usize].mult += m;
                        }
                        for &aid in &twin_buf {
                            mg.arcs[aid as usize].mult += m;
                        }
                        deficit[u] -= m;
                        surplus[v] -= m;
                        deficit[tu] -= m;
                        surplus[tv] -= m;
                    }
                }
            }
        }
    }
}

fn hierholzer_decompose(
    mg: &MultiGraph,
    bidir: bool,
    cover_nodes: bool,
    deduplicate_twins: bool,
    out_walks: &mut Vec<RawWalk>,
) {
    let n_u = mg.n_u;
    if n_u == 0 {
        return;
    }
    let (comp_of, comp_nodes, comp_arcs) = group_weak_components(n_u, mg.arcs.len(), |ai| {
        (mg.arcs[ai].mult > 0).then_some((mg.arcs[ai].src as usize, mg.arcs[ai].tgt as usize))
    });

    let mut local_of = vec![usize::MAX; n_u];
    for (cid, nodes) in comp_nodes.iter().enumerate() {
        if nodes.is_empty() || comp_arcs[cid].is_empty() {
            continue;
        }
        // Skip mirror twin component when disjoint in bidirected deduplicated mode
        if bidir && deduplicate_twins {
            let tu = mg.twin_node[nodes[0]] as usize;
            if tu < n_u {
                let tcid = comp_of[tu];
                if tcid != usize::MAX && tcid != cid && nodes[0] > comp_nodes[tcid][0] {
                    continue;
                }
            }
        }

        let m_u = nodes.len();
        for (li, &gu) in nodes.iter().enumerate() {
            local_of[gu] = li;
        }

        let mut in_deg = vec![0usize; m_u];
        let mut out_deg = vec![0usize; m_u];
        let mut adj = vec![Vec::<(usize, usize)>::new(); m_u]; // (local_tgt, orig_arc_id_or_MAX_for_virtual)
        for &ai in &comp_arcs[cid] {
            let a = mg.arcs[ai];
            let lu = local_of[a.src as usize];
            let lv = local_of[a.tgt as usize];
            out_deg[lu] += a.mult;
            in_deg[lv] += a.mult;
            for _ in 0..a.mult {
                adj[lu].push((lv, ai));
            }
        }

        let mut deficits = Vec::<usize>::new();
        let mut surpluses = Vec::<usize>::new();
        for u in 0..m_u {
            if in_deg[u] > out_deg[u] {
                for _ in 0..(in_deg[u] - out_deg[u]) {
                    deficits.push(u);
                }
            } else if out_deg[u] > in_deg[u] {
                for _ in 0..(out_deg[u] - in_deg[u]) {
                    surpluses.push(u);
                }
            }
        }
        let k_virt = deficits.len();
        for i in 0..k_virt {
            adj[deficits[i]].push((surpluses[i], usize::MAX));
        }

        // Iterative Hierholzer from a node with outgoing edges (preferring a deficit node if k_virt > 0)
        let start_u = if k_virt > 0 {
            deficits[0]
        } else {
            (0..m_u).find(|&u| !adj[u].is_empty()).unwrap_or(0)
        };
        let mut cursor = vec![0usize; m_u];
        let mut stack = vec![(start_u, usize::MAX)]; // (node, incoming_arc)
        let mut rev_tour = Vec::<usize>::new();
        while let Some(&(u, in_e)) = stack.last() {
            if cursor[u] < adj[u].len() {
                let (v, eid) = adj[u][cursor[u]];
                cursor[u] += 1;
                stack.push((v, eid));
            } else {
                stack.pop();
                if !stack.is_empty() {
                    rev_tour.push(in_e);
                }
            }
        }
        rev_tour.reverse();

        let push_walk = |seg: &[usize], is_circular: bool, out: &mut Vec<RawWalk>| {
            if let Some(w) = raw_walk_from_arcs(
                seg,
                cover_nodes,
                is_circular,
                |ai| (mg.arcs[ai].src, mg.arcs[ai].tgt),
                |ai| mg.arcs[ai].state_payload,
            ) {
                out.push(w);
            }
        };
        if k_virt == 0 {
            push_walk(&rev_tour, true, out_walks);
        } else if let Some(first_v) = rev_tour.iter().position(|&e| e == usize::MAX) {
            let n_t = rev_tour.len();
            let mut seg = Vec::<usize>::new();
            for step in 1..=n_t {
                let e = rev_tour[(first_v + step) % n_t];
                if e == usize::MAX {
                    push_walk(&seg, false, out_walks);
                    seg.clear();
                } else {
                    seg.push(e);
                }
            }
            push_walk(&seg, false, out_walks);
        }

        for &gu in nodes {
            local_of[gu] = usize::MAX;
        }
    }
}

pub(super) fn walk_eulerian_or_postman(
    sg: &StateGraph,
    cover_nodes: bool,
    run_postman: bool,
    break_cost: i64,
    max_hops: usize,
    deduplicate_twins: bool,
) -> Vec<RawWalk> {
    let mut walks = Vec::<RawWalk>::new();
    let mut mg = build_multigraph(sg, cover_nodes, &mut walks);
    if run_postman {
        augment_postman(&mut mg, sg.bidir, deduplicate_twins, break_cost, max_hops);
    }
    hierholzer_decompose(&mg, sg.bidir, cover_nodes, deduplicate_twins, &mut walks);
    walks
}
