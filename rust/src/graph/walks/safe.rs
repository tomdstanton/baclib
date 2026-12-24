//! Hydrostructure / KMP forbidden-subwalk SCC engine for `SafeWalker`.
//!
//! Computes all maximal walk-safe walks guaranteed to appear as contiguous subwalks in every
//! covering tour of each strongly connected component, with optional virtual source-sink tip
//! closure (`close_tips`) and macro-arc compaction of non-branching chains.

use super::{RawWalk, StateGraph, group_weak_components, raw_walk_from_arcs};
use crate::math::sparse::traversal::tarjan_scc_raw;
use std::collections::HashSet;

#[derive(Copy, Clone)]
struct BaseArc {
    src: u32,
    tgt: u32,
    required: bool,
    payload_state: u32,
}

struct CompArc {
    src: usize,
    tgt: usize,
    required: bool,
    is_sentinel: bool,
    payload_state: u32,
}

struct MacroArc {
    src: usize,
    tgt: usize,
    is_sentinel: bool,
    has_req: bool,
    req_idx: usize,
    raw_arcs: Vec<usize>,
}

struct Skeleton {
    n_nodes: usize,
    macros: Vec<MacroArc>,
    out_ptr: Vec<usize>,
    out_macros: Vec<usize>,
    in_deg: Vec<usize>,
    out_deg: Vec<usize>,
    n_req_macros: usize,
}

/// Fast V-to-Y univocal safety certificate: returns `true` if `walk` has an internal required
/// core macro-arc `t` with `in_deg == 1` for all internal joins left of `t` and `out_deg == 1`
/// for all internal splits right of `t`.
fn is_univocal_v_to_y(sk: &Skeleton, walk: &[usize]) -> bool {
    let k = walk.len();
    if k == 0 {
        return false;
    }
    if k == 1 {
        return sk.macros[walk[0]].has_req;
    }
    // Find maximal prefix where internal vertices `src(walk[1..=p])` have in_deg == 1
    let mut max_left = 0usize;
    while max_left + 1 < k && sk.in_deg[sk.macros[walk[max_left + 1]].src] == 1 {
        max_left += 1;
    }
    // Find minimal suffix where internal vertices `tgt(walk[s..k-1])` have out_deg == 1
    let mut min_right = k - 1;
    while min_right > 0 && sk.out_deg[sk.macros[walk[min_right - 1]].tgt] == 1 {
        min_right -= 1;
    }
    if min_right > max_left {
        return false;
    }
    (min_right..=max_left).any(|t| sk.macros[walk[t]].has_req)
}

/// Exact KMP forbidden-subwalk SCC oracle: `walk` is safe iff no single SCC of the
/// `(|U_C| + k - 1)`-state `walk`-avoiding KMP automaton covers all required macro-arcs of `sk`.
fn is_macro_walk_safe(sk: &Skeleton, walk: &[usize]) -> bool {
    let k = walk.len();
    if k == 0 || sk.n_req_macros == 0 {
        return false;
    }
    if k == 1 {
        return true;
    }
    if is_univocal_v_to_y(sk, walk) {
        return true;
    }

    // Build KMP failure table over macro-arc IDs in `walk`
    let mut pi = vec![0usize; k];
    for i in 1..k {
        let mut j = pi[i - 1];
        while j > 0 && walk[j] != walk[i] {
            j = pi[j - 1];
        }
        if walk[j] == walk[i] {
            j += 1;
        }
        pi[i] = j;
    }

    let n_u = sk.n_nodes;
    let n_auto = n_u + (k - 1);
    let mut auto_ptr = vec![0usize; n_auto + 1];

    // Pass 1: count allowed transitions per automaton state
    for s_idx in 0..n_auto {
        let (v, match_len) = if s_idx < n_u {
            (s_idx, 0usize)
        } else {
            let l = s_idx - n_u + 1;
            (sk.macros[walk[l - 1]].tgt, l)
        };
        let mut cnt = 0usize;
        for &m in &sk.out_macros[sk.out_ptr[v]..sk.out_ptr[v + 1]] {
            let mut cur = match_len;
            while cur > 0 && walk[cur] != m {
                cur = pi[cur - 1];
            }
            if walk[cur] == m {
                cur += 1;
            }
            if cur < k {
                cnt += 1;
            }
        }
        auto_ptr[s_idx + 1] = auto_ptr[s_idx] + cnt;
    }

    let n_trans = auto_ptr[n_auto];
    let mut auto_tgt = Vec::with_capacity(n_trans);
    let mut auto_macro = Vec::with_capacity(n_trans);
    for s_idx in 0..n_auto {
        let (v, match_len) = if s_idx < n_u {
            (s_idx, 0usize)
        } else {
            let l = s_idx - n_u + 1;
            (sk.macros[walk[l - 1]].tgt, l)
        };
        for &m in &sk.out_macros[sk.out_ptr[v]..sk.out_ptr[v + 1]] {
            let mut cur = match_len;
            while cur > 0 && walk[cur] != m {
                cur = pi[cur - 1];
            }
            if walk[cur] == m {
                cur += 1;
            }
            if cur < k {
                let dst = if cur == 0 {
                    sk.macros[m].tgt
                } else {
                    n_u + (cur - 1)
                };
                auto_tgt.push(dst);
                auto_macro.push(m);
            }
        }
    }

    let mut scc_id = vec![0u32; n_auto];
    let n_scc = tarjan_scc_raw(
        n_auto,
        |u| (auto_ptr[u], auto_ptr[u + 1]),
        |_u, p| Some(auto_tgt[p]),
        &mut scc_id,
    );
    let mut scc_counts = vec![0usize; n_scc];
    let mut req_seen_scc = vec![usize::MAX; sk.n_req_macros];

    // Group edges by SCC without allocating per-SCC vectors: iterate per-SCC via CSR bucket
    let mut scc_node_ptr = vec![0usize; n_scc + 1];
    for &c in &scc_id {
        scc_node_ptr[c as usize + 1] += 1;
    }
    for c in 0..n_scc {
        scc_node_ptr[c + 1] += scc_node_ptr[c];
    }
    let mut scc_heads = scc_node_ptr[..n_scc].to_vec();
    let mut scc_nodes = vec![0usize; n_auto];
    for (u, &c) in scc_id.iter().enumerate() {
        let ci = c as usize;
        scc_nodes[scc_heads[ci]] = u;
        scc_heads[ci] += 1;
    }

    for (c, count_slot) in scc_counts.iter_mut().enumerate().take(n_scc) {
        for &u in &scc_nodes[scc_node_ptr[c]..scc_node_ptr[c + 1]] {
            for p in auto_ptr[u]..auto_ptr[u + 1] {
                if scc_id[auto_tgt[p]] as usize == c {
                    let m = auto_macro[p];
                    if sk.macros[m].has_req {
                        let ri = sk.macros[m].req_idx;
                        if req_seen_scc[ri] != c {
                            req_seen_scc[ri] = c;
                            *count_slot += 1;
                            if *count_slot == sk.n_req_macros {
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }
    true
}

fn expand_arcs_to_states(
    raw_arcs: &[usize],
    comp_arcs: &[CompArc],
    cover_nodes: bool,
    is_circular: bool,
) -> Option<RawWalk> {
    raw_walk_from_arcs(
        raw_arcs,
        cover_nodes,
        is_circular,
        |ai| (comp_arcs[ai].src as u32, comp_arcs[ai].tgt as u32),
        |ai| comp_arcs[ai].payload_state,
    )
}

fn is_contiguous_subslice(needle: &[u32], haystack: &[u32]) -> bool {
    let nl = needle.len();
    let hl = haystack.len();
    if nl == 0 || nl > hl {
        return false;
    }
    haystack.windows(nl).any(|w| w == needle)
}

/// Filter out non-maximal linear walks strictly contained as contiguous subwalks of longer walks.
fn filter_maximal_walks(walks: Vec<RawWalk>) -> Vec<RawWalk> {
    let mut circular = Vec::<RawWalk>::new();
    let mut linear = Vec::<RawWalk>::new();
    let mut seen = HashSet::<(bool, Vec<u32>)>::new();
    for w in walks {
        if !w.states.is_empty() && seen.insert((w.is_circular, w.states.clone())) {
            if w.is_circular {
                circular.push(w);
            } else {
                linear.push(w);
            }
        }
    }
    linear.sort_by(|a, b| {
        b.states
            .len()
            .cmp(&a.states.len())
            .then(a.states.cmp(&b.states))
    });
    let mut kept_linear = Vec::<RawWalk>::with_capacity(linear.len());
    for w in linear {
        let sub_of_linear = kept_linear.iter().any(|k| {
            k.states.len() > w.states.len() && is_contiguous_subslice(&w.states, &k.states)
        });
        let sub_of_circ = !sub_of_linear
            && circular.iter().any(|c| {
                let cl = c.states.len();
                if w.states.len() > cl {
                    return false;
                }
                let mut dbl = Vec::with_capacity(cl * 2);
                dbl.extend_from_slice(&c.states);
                dbl.extend_from_slice(&c.states);
                is_contiguous_subslice(&w.states, &dbl)
            });
        if !sub_of_linear && !sub_of_circ {
            kept_linear.push(w);
        }
    }
    circular.extend(kept_linear);
    circular
}

fn solve_scc(
    scc_nodes: &[usize],
    scc_arcs: &[usize],
    comp_arcs: &[CompArc],
    star_node: Option<usize>,
    cover_nodes: bool,
    out_walks: &mut Vec<RawWalk>,
) {
    let n_local = scc_nodes.len();
    let mut node_map = vec![
        usize::MAX;
        comp_arcs
            .iter()
            .map(|a| a.src.max(a.tgt))
            .max()
            .unwrap_or(0)
            + 1
    ];
    for (li, &gu) in scc_nodes.iter().enumerate() {
        node_map[gu] = li;
    }
    let local_star = star_node
        .and_then(|st| node_map.get(st).copied())
        .filter(|&v| v != usize::MAX);

    let mut out_deg = vec![0usize; n_local];
    let mut in_deg = vec![0usize; n_local];
    let mut touches_sentinel = vec![false; n_local];
    let mut out_list = vec![Vec::<usize>::new(); n_local];
    for (pos, &ai) in scc_arcs.iter().enumerate() {
        let lu = node_map[comp_arcs[ai].src];
        let lv = node_map[comp_arcs[ai].tgt];
        out_deg[lu] += 1;
        in_deg[lv] += 1;
        if comp_arcs[ai].is_sentinel {
            touches_sentinel[lu] = true;
            touches_sentinel[lv] = true;
        }
        out_list[lu].push(pos);
    }

    // Identify skeleton vertices (branching, sentinel, or source/sink adjacent to sentinel)
    let is_skel: Vec<bool> = (0..n_local)
        .map(|u| Some(u) == local_star || touches_sentinel[u] || in_deg[u] != 1 || out_deg[u] != 1)
        .collect();
    let mut skel_map = vec![usize::MAX; n_local];
    let mut n_sk_nodes = 0usize;
    for u in 0..n_local {
        if is_skel[u] {
            skel_map[u] = n_sk_nodes;
            n_sk_nodes += 1;
        }
    }

    // Pure cycle SCC with zero branching or sentinel nodes
    if n_sk_nodes == 0 {
        let mut cycle_arcs = Vec::with_capacity(scc_arcs.len());
        let mut cur = 0usize;
        let mut used = vec![false; scc_arcs.len()];
        loop {
            let pos = out_list[cur][0];
            if used[pos] {
                break;
            }
            used[pos] = true;
            let ai = scc_arcs[pos];
            cycle_arcs.push(ai);
            cur = node_map[comp_arcs[ai].tgt];
        }
        if let Some(w) = expand_arcs_to_states(&cycle_arcs, comp_arcs, cover_nodes, true) {
            out_walks.push(w);
        }
        return;
    }

    // Build contracted macro-arcs between skeleton vertices
    let mut macros = Vec::<MacroArc>::new();
    let mut n_req_macros = 0usize;
    for u in 0..n_local {
        if !is_skel[u] {
            continue;
        }
        for &pos0 in &out_list[u] {
            let ai0 = scc_arcs[pos0];
            let mut raw = vec![ai0];
            let mut is_sent = comp_arcs[ai0].is_sentinel;
            let mut has_req = comp_arcs[ai0].required;
            let mut cur = node_map[comp_arcs[ai0].tgt];
            while !is_skel[cur] {
                let pos = out_list[cur][0];
                let ai = scc_arcs[pos];
                raw.push(ai);
                is_sent |= comp_arcs[ai].is_sentinel;
                has_req |= comp_arcs[ai].required;
                cur = node_map[comp_arcs[ai].tgt];
            }
            let req_idx = if has_req {
                let ri = n_req_macros;
                n_req_macros += 1;
                ri
            } else {
                usize::MAX
            };
            macros.push(MacroArc {
                src: skel_map[u],
                tgt: skel_map[cur],
                is_sentinel: is_sent,
                has_req,
                req_idx,
                raw_arcs: raw,
            });
        }
    }

    if n_req_macros == 0 {
        return;
    }

    // Single-chain SCC closed only by sentinel star (e.g., pure linear chain closed by star)
    if macros.iter().filter(|m| !m.is_sentinel).count() == 1 {
        let real_m = macros.iter().find(|m| !m.is_sentinel).unwrap();
        if let Some(w) = expand_arcs_to_states(&real_m.raw_arcs, comp_arcs, cover_nodes, false) {
            out_walks.push(w);
        }
        return;
    }

    let mut sk_out_ptr = vec![0usize; n_sk_nodes + 1];
    let mut sk_in_deg = vec![0usize; n_sk_nodes];
    let mut sk_out_deg = vec![0usize; n_sk_nodes];
    for m in &macros {
        sk_out_ptr[m.src + 1] += 1;
        sk_out_deg[m.src] += 1;
        sk_in_deg[m.tgt] += 1;
    }
    for u in 0..n_sk_nodes {
        sk_out_ptr[u + 1] += sk_out_ptr[u];
    }
    let mut sk_heads = sk_out_ptr[..n_sk_nodes].to_vec();
    let mut sk_out_macros = vec![0usize; macros.len()];
    for (mi, m) in macros.iter().enumerate() {
        sk_out_macros[sk_heads[m.src]] = mi;
        sk_heads[m.src] += 1;
    }

    let sk = Skeleton {
        n_nodes: n_sk_nodes,
        macros,
        out_ptr: sk_out_ptr,
        out_macros: sk_out_macros,
        in_deg: sk_in_deg,
        out_deg: sk_out_deg,
        n_req_macros,
    };

    // Enumerate right-maximal safe walks starting from every non-sentinel macro-arc
    let max_depth = 2 * sk.macros.len() + 1;
    let mut macro_visits = vec![0u8; sk.macros.len()];
    let mut cur_walk = Vec::<usize>::new();

    for m0 in 0..sk.macros.len() {
        if sk.macros[m0].is_sentinel {
            continue;
        }
        cur_walk.clear();
        cur_walk.push(m0);
        macro_visits[m0] = 1;
        extend_safe_dfs(
            &sk,
            comp_arcs,
            cover_nodes,
            max_depth,
            &mut cur_walk,
            &mut macro_visits,
            out_walks,
        );
        macro_visits[m0] = 0;
    }
}

fn extend_safe_dfs(
    sk: &Skeleton,
    comp_arcs: &[CompArc],
    cover_nodes: bool,
    max_depth: usize,
    cur: &mut Vec<usize>,
    visits: &mut [u8],
    out_walks: &mut Vec<RawWalk>,
) {
    let last_m = *cur.last().unwrap();
    let v = sk.macros[last_m].tgt;
    let mut extended = false;

    if cur.len() < max_depth {
        for &m_next in &sk.out_macros[sk.out_ptr[v]..sk.out_ptr[v + 1]] {
            if sk.macros[m_next].is_sentinel || visits[m_next] >= 2 {
                continue;
            }
            cur.push(m_next);
            if is_macro_walk_safe(sk, cur) {
                extended = true;
                visits[m_next] += 1;
                extend_safe_dfs(
                    sk,
                    comp_arcs,
                    cover_nodes,
                    max_depth,
                    cur,
                    visits,
                    out_walks,
                );
                visits[m_next] -= 1;
            }
            cur.pop();
        }
    }

    if !extended && cur.iter().any(|&m| sk.macros[m].has_req) {
        let mut expanded = Vec::<usize>::new();
        for &m in cur.iter() {
            expanded.extend_from_slice(&sk.macros[m].raw_arcs);
        }
        if let Some(w) = expand_arcs_to_states(&expanded, comp_arcs, cover_nodes, false) {
            out_walks.push(w);
        }
    }
}

/// Univocal V-to-Y extension for required arcs outside SCCs (e.g. `close_tips=false` on DAG tips).
fn emit_non_scc_univocal(
    arc_idx: usize,
    comp_arcs: &[CompArc],
    out_list: &[Vec<usize>],
    in_list: &[Vec<usize>],
    cover_nodes: bool,
    out_walks: &mut Vec<RawWalk>,
) {
    let mut left = Vec::<usize>::new();
    let mut cur_u = comp_arcs[arc_idx].src;
    let mut seen_l = HashSet::<usize>::new();
    seen_l.insert(arc_idx);
    while in_list[cur_u].len() == 1 {
        let prev_a = in_list[cur_u][0];
        if comp_arcs[prev_a].is_sentinel || !seen_l.insert(prev_a) {
            break;
        }
        left.push(prev_a);
        cur_u = comp_arcs[prev_a].src;
    }
    left.reverse();

    let mut chain = left;
    chain.push(arc_idx);
    let mut seen_r = HashSet::<usize>::new();
    seen_r.insert(arc_idx);
    let mut cur_v = comp_arcs[arc_idx].tgt;
    while out_list[cur_v].len() == 1 {
        let next_a = out_list[cur_v][0];
        if comp_arcs[next_a].is_sentinel || !seen_r.insert(next_a) {
            break;
        }
        chain.push(next_a);
        cur_v = comp_arcs[next_a].tgt;
    }
    if let Some(w) = expand_arcs_to_states(&chain, comp_arcs, cover_nodes, false) {
        out_walks.push(w);
    }
}

pub(super) fn walk_safe(sg: &StateGraph, cover_nodes: bool, close_tips: bool) -> Vec<RawWalk> {
    let mut walks = Vec::<RawWalk>::new();
    let (n_u, base_arcs): (usize, Vec<BaseArc>) = if !cover_nodes {
        let mut arcs = Vec::with_capacity(sg.out_tgt.len());
        for x in 0..sg.n_states {
            for p in sg.out_ptr[x]..sg.out_ptr[x + 1] {
                arcs.push(BaseArc {
                    src: x as u32,
                    tgt: sg.out_tgt[p],
                    required: true,
                    payload_state: u32::MAX,
                });
            }
        }
        sg.emit_isolated_nodes(&mut walks);
        (sg.n_states, arcs)
    } else {
        let mut arcs = Vec::with_capacity(sg.n_states + sg.out_tgt.len());
        for x in 0..sg.n_states {
            arcs.push(BaseArc {
                src: (2 * x) as u32,
                tgt: (2 * x + 1) as u32,
                required: true,
                payload_state: x as u32,
            });
        }
        for x in 0..sg.n_states {
            for p in sg.out_ptr[x]..sg.out_ptr[x + 1] {
                let y = sg.out_tgt[p] as usize;
                arcs.push(BaseArc {
                    src: (2 * x + 1) as u32,
                    tgt: (2 * y) as u32,
                    required: false,
                    payload_state: u32::MAX,
                });
            }
        }
        (2 * sg.n_states, arcs)
    };

    if n_u == 0 || base_arcs.is_empty() {
        return walks;
    }

    let (_, comp_nodes_list, comp_arc_lists) = group_weak_components(n_u, base_arcs.len(), |ai| {
        Some((base_arcs[ai].src as usize, base_arcs[ai].tgt as usize))
    });

    let mut global_to_local = vec![usize::MAX; n_u];
    for (cid, nodes) in comp_nodes_list.iter().enumerate() {
        let arc_ids = &comp_arc_lists[cid];
        if arc_ids.is_empty() || !arc_ids.iter().any(|&ai| base_arcs[ai].required) {
            continue;
        }
        let mut m_u = nodes.len();
        for (li, &gu) in nodes.iter().enumerate() {
            global_to_local[gu] = li;
        }
        let mut in_deg = vec![0usize; m_u];
        let mut out_deg = vec![0usize; m_u];
        let mut comp_arcs = Vec::<CompArc>::with_capacity(arc_ids.len() + 8);
        for &ai in arc_ids {
            let a = base_arcs[ai];
            let lu = global_to_local[a.src as usize];
            let lv = global_to_local[a.tgt as usize];
            out_deg[lu] += 1;
            in_deg[lv] += 1;
            comp_arcs.push(CompArc {
                src: lu,
                tgt: lv,
                required: a.required,
                is_sentinel: false,
                payload_state: if cover_nodes { a.payload_state } else { a.src },
            });
        }
        // In edge mode, preserve original state IDs on CompArc::src/tgt via local->global table?
        // Instead, map local back to original state via `nodes[lu]` when emitting!
        // Let's keep `nodes` mapping cleanly by storing original state in CompArc directly ONLY after SCC!
        // Wait: in edge mode `comp_arcs[i].src` is local `0..m_u`, so let's remap emitted states via `nodes`!
        let sources: Vec<usize> = (0..m_u).filter(|&u| in_deg[u] == 0).collect();
        let sinks: Vec<usize> = (0..m_u).filter(|&u| out_deg[u] == 0).collect();
        let star_node = if close_tips && !sources.is_empty() && !sinks.is_empty() {
            let star = m_u;
            m_u += 1;
            for &sk_u in &sinks {
                comp_arcs.push(CompArc {
                    src: sk_u,
                    tgt: star,
                    required: false,
                    is_sentinel: true,
                    payload_state: u32::MAX,
                });
            }
            for &sr_u in &sources {
                comp_arcs.push(CompArc {
                    src: star,
                    tgt: sr_u,
                    required: false,
                    is_sentinel: true,
                    payload_state: u32::MAX,
                });
            }
            Some(star)
        } else {
            None
        };

        let mut c_out_list = vec![Vec::<usize>::new(); m_u];
        let mut c_in_list = vec![Vec::<usize>::new(); m_u];
        for (ai, ca) in comp_arcs.iter().enumerate() {
            c_out_list[ca.src].push(ai);
            c_in_list[ca.tgt].push(ai);
        }

        let mut scc_ids = vec![0u32; m_u];
        let n_scc = tarjan_scc_raw(
            m_u,
            |u| (0, c_out_list[u].len()),
            |u, k| Some(comp_arcs[c_out_list[u][k]].tgt),
            &mut scc_ids,
        );
        let mut scc_node_buckets = vec![Vec::<usize>::new(); n_scc];
        for (u, &sc) in scc_ids.iter().enumerate() {
            scc_node_buckets[sc as usize].push(u);
        }
        let mut scc_arc_buckets = vec![Vec::<usize>::new(); n_scc];
        let mut non_scc_req = Vec::<usize>::new();
        for (ai, ca) in comp_arcs.iter().enumerate() {
            if scc_ids[ca.src] == scc_ids[ca.tgt] {
                scc_arc_buckets[scc_ids[ca.src] as usize].push(ai);
            } else if ca.required {
                non_scc_req.push(ai);
            }
        }

        let mut comp_walks = Vec::<RawWalk>::new();
        for sc in 0..n_scc {
            if scc_arc_buckets[sc].iter().any(|&ai| comp_arcs[ai].required) {
                solve_scc(
                    &scc_node_buckets[sc],
                    &scc_arc_buckets[sc],
                    &comp_arcs,
                    star_node,
                    cover_nodes,
                    &mut comp_walks,
                );
            }
        }
        for ai in non_scc_req {
            emit_non_scc_univocal(
                ai,
                &comp_arcs,
                &c_out_list,
                &c_in_list,
                cover_nodes,
                &mut comp_walks,
            );
        }

        // Map local component node IDs back to original StateGraph state IDs when in edge-cover mode
        if !cover_nodes {
            for w in &mut comp_walks {
                for st in &mut w.states {
                    *st = nodes[*st as usize] as u32;
                }
            }
        }
        walks.extend(filter_maximal_walks(comp_walks));

        for &gu in nodes {
            global_to_local[gu] = usize::MAX;
        }
    }

    walks
}
