//! Shared de Bruijn unitig compaction, iterative tip clipping, 2-path bubble popping,
//! depth pruning, and C-ABI result packing (`compact_state_chains`, `clean_and_recompact`,
//! `pack_unitig_result`).

use crate::seq::assembly::{BlAssembleResult, Unitig};
use crate::soa::buf::BlBuf;
use crate::soa::simd::reverse_complement_slice;

/// Compact maximal 1-to-1 non-branching chains (respecting color boundaries), deduplicate
/// reverse-complement twin chains, and emit remapped links between compacted chains.
pub(super) fn compact_state_chains<'a>(
    n_items: usize,
    canonical: bool,
    has_colors: bool,
    is_alive: impl Fn(usize) -> bool,
    color_of: impl Fn(usize) -> u32,
    in_deg: impl Fn(usize) -> usize,
    out_nbrs: impl Fn(usize) -> &'a [u32],
) -> (Vec<Vec<u32>>, Vec<(usize, u8, usize, u8)>) {
    let n_states = if canonical { 2 * n_items } else { n_items };
    let mut next_c = vec![u32::MAX; n_states];
    let mut prev_c = vec![u32::MAX; n_states];
    for x in 0..n_states {
        let ux = if canonical { x >> 1 } else { x };
        if !is_alive(ux) {
            continue;
        }
        let nbrs = out_nbrs(x);
        if nbrs.len() != 1 {
            continue;
        }
        let y = nbrs[0] as usize;
        let uy = if canonical { y >> 1 } else { y };
        if is_alive(uy)
            && in_deg(y) == 1
            && (!canonical || y != (x ^ 1))
            && (!has_colors || color_of(ux) == color_of(uy))
        {
            next_c[x] = y as u32;
            prev_c[y] = x as u32;
        }
    }

    fn trace_chain(start: usize, next_c: &[u32], visited: &mut [bool]) -> Vec<u32> {
        let mut ch = Vec::new();
        let mut cur = start;
        while !visited[cur] {
            visited[cur] = true;
            ch.push(cur as u32);
            let nxt = next_c[cur];
            if nxt == u32::MAX {
                break;
            }
            cur = nxt as usize;
        }
        ch
    }

    let mut visited = vec![false; n_states];
    let mut raw_chains = Vec::<Vec<u32>>::new();
    for x in 0..n_states {
        let ux = if canonical { x >> 1 } else { x };
        if is_alive(ux) && prev_c[x] == u32::MAX {
            raw_chains.push(trace_chain(x, &next_c, &mut visited));
        }
    }
    for x in 0..n_states {
        let ux = if canonical { x >> 1 } else { x };
        if is_alive(ux) && !visited[x] {
            raw_chains.push(trace_chain(x, &next_c, &mut visited));
        }
    }

    let mut seen_item = vec![false; n_items];
    let mut kept_chains = Vec::<Vec<u32>>::new();
    let mut start_map = vec![(usize::MAX, 0u8); n_states];
    for ch in raw_chains {
        if ch.is_empty() {
            continue;
        }
        let canon_ch = if canonical {
            let rev: Vec<u32> = ch.iter().rev().map(|&s| s ^ 1).collect();
            if rev < ch { rev } else { ch }
        } else {
            ch
        };
        let first_u = if canonical {
            (canon_ch[0] >> 1) as usize
        } else {
            canon_ch[0] as usize
        };
        if seen_item[first_u] {
            continue;
        }
        for &st in &canon_ch {
            seen_item[if canonical {
                (st >> 1) as usize
            } else {
                st as usize
            }] = true;
        }
        let new_id = kept_chains.len();
        let s_first = canon_ch[0] as usize;
        let s_last = *canon_ch.last().unwrap() as usize;
        start_map[s_first] = (new_id, 0);
        if canonical {
            start_map[s_last ^ 1] = (new_id, 1);
        }
        kept_chains.push(canon_ch);
    }

    let mut links = Vec::<(usize, u8, usize, u8)>::new();
    for (nu, ch) in kept_chains.iter().enumerate() {
        let s_last = *ch.last().unwrap() as usize;
        for &y_u32 in out_nbrs(s_last) {
            let (nv, tr) = start_map[y_u32 as usize];
            if nv != usize::MAX {
                links.push((nu, 0, nv, tr));
            }
        }
        if canonical {
            let s_rev_last = (ch[0] as usize) ^ 1;
            for &y_u32 in out_nbrs(s_rev_last) {
                let (nv, tr) = start_map[y_u32 as usize];
                if nv != usize::MAX {
                    links.push((nu, 1, nv, tr));
                }
            }
        }
    }
    (kept_chains, links)
}

fn build_pole_adj(
    unitigs: &[Unitig],
    links: &[(usize, u8, usize, u8, u32)],
    canonical: bool,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<bool>) {
    let n_u = unitigs.len();
    let n_p = if canonical { 2 * n_u } else { n_u };
    let mut out_adj = vec![Vec::<usize>::new(); n_p];
    let mut in_adj = vec![Vec::<usize>::new(); n_p];
    let mut self_loop = vec![false; n_u];
    for &(u, sr, v, tr, _) in links {
        if !unitigs[u].alive || !unitigs[v].alive {
            continue;
        }
        if u == v {
            self_loop[u] = true;
        }
        let ps = if canonical { 2 * u + sr as usize } else { u };
        let pt = if canonical { 2 * v + tr as usize } else { v };
        if !out_adj[ps].contains(&pt) {
            out_adj[ps].push(pt);
            in_adj[pt].push(ps);
        }
    }
    (out_adj, in_adj, self_loop)
}

fn clip_dead_end_tips(
    unitigs: &mut [Unitig],
    links: &[(usize, u8, usize, u8, u32)],
    canonical: bool,
    max_tip_len: usize,
) -> bool {
    let mut removed = false;
    loop {
        let (out_adj, in_adj, self_loop) = build_pole_adj(unitigs, links, canonical);
        let mut to_kill = Vec::<usize>::new();
        for (u, utg) in unitigs.iter().enumerate() {
            if !utg.alive || self_loop[u] || utg.seq.len() > max_tip_len {
                continue;
            }
            let p_fwd = if canonical { 2 * u } else { u };
            let d_u = utg.depth();
            let mut clip = false;
            // 5' dead-end (no incoming, single outgoing to parent pole)
            if in_adj[p_fwd].is_empty() && out_adj[p_fwd].len() == 1 {
                let tgt_p = out_adj[p_fwd][0];
                let parent_u = if canonical { tgt_p >> 1 } else { tgt_p };
                if parent_u != u
                    && in_adj[tgt_p].iter().any(|&sib_p| {
                        let su = if canonical { sib_p >> 1 } else { sib_p };
                        su != u && unitigs[su].depth() >= d_u
                    })
                {
                    clip = true;
                }
            }
            // 3' dead-end (no outgoing, single incoming from parent pole)
            if !clip && out_adj[p_fwd].is_empty() && in_adj[p_fwd].len() == 1 {
                let src_p = in_adj[p_fwd][0];
                let parent_u = if canonical { src_p >> 1 } else { src_p };
                if parent_u != u
                    && out_adj[src_p].iter().any(|&sib_p| {
                        let su = if canonical { sib_p >> 1 } else { sib_p };
                        su != u && unitigs[su].depth() >= d_u
                    })
                {
                    clip = true;
                }
            }
            if clip {
                to_kill.push(u);
            }
        }
        if to_kill.is_empty() {
            break;
        }
        for u in to_kill {
            unitigs[u].alive = false;
        }
        removed = true;
    }
    removed
}

fn pop_simple_bubbles(
    unitigs: &mut [Unitig],
    links: &[(usize, u8, usize, u8, u32)],
    canonical: bool,
    has_colors: bool,
    max_bubble_len: usize,
    max_bubble_depth_ratio: f32,
) -> bool {
    let (out_adj, in_adj, self_loop) = build_pole_adj(unitigs, links, canonical);
    let mut removed = false;
    for (ps, nbrs) in out_adj.iter().enumerate() {
        if nbrs.len() < 2 {
            continue;
        }
        let us = if canonical { ps >> 1 } else { ps };
        if !unitigs[us].alive {
            continue;
        }
        for i in 0..nbrs.len() {
            let pa = nbrs[i];
            let ua = if canonical { pa >> 1 } else { pa };
            if ua == us || !unitigs[ua].alive || self_loop[ua] {
                continue;
            }
            if in_adj[pa].len() != 1 || out_adj[pa].len() != 1 {
                continue;
            }
            let pt = out_adj[pa][0];
            let ut = if canonical { pt >> 1 } else { pt };
            if ut == ua || !unitigs[ut].alive {
                continue;
            }
            for &pb in &nbrs[i + 1..] {
                let ub = if canonical { pb >> 1 } else { pb };
                if ub == ua || ub == us || ub == ut || !unitigs[ub].alive || self_loop[ub] {
                    continue;
                }
                if in_adj[pb].len() != 1 || out_adj[pb].len() != 1 || out_adj[pb][0] != pt {
                    continue;
                }
                if has_colors && unitigs[ua].color_id != unitigs[ub].color_id {
                    continue;
                }
                let la = unitigs[ua].seq.len();
                let lb = unitigs[ub].seq.len();
                if la > max_bubble_len || lb > max_bubble_len {
                    continue;
                }
                if la.min(lb).saturating_mul(5) < la.max(lb).saturating_mul(4) {
                    continue;
                }
                let da = unitigs[ua].depth();
                let db = unitigs[ub].depth();
                let a_wins = match da.total_cmp(&db) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Less => false,
                    std::cmp::Ordering::Equal => (la, usize::MAX - ua) >= (lb, usize::MAX - ub),
                };
                let (minor, d_maj, d_min) = if a_wins { (ub, da, db) } else { (ua, db, da) };
                if d_min <= max_bubble_depth_ratio * d_maj {
                    unitigs[minor].alive = false;
                    removed = true;
                    if minor == ua {
                        break;
                    }
                }
            }
        }
    }
    removed
}

fn recompact_alive_unitigs(
    unitigs: &mut Vec<Unitig>,
    links: &mut Vec<(usize, u8, usize, u8, u32)>,
    canonical: bool,
    has_colors: bool,
    comp_lut: &[u8; 256],
) {
    let n_old = unitigs.len();
    let n_states = if canonical { 2 * n_old } else { n_old };
    let mut out_adj = vec![Vec::<u32>::new(); n_states];
    let mut out_adj_ov = vec![Vec::<u32>::new(); n_states];
    let mut in_deg = vec![0usize; n_states];
    for &(u, sr, v, tr, ov) in links.iter() {
        if !unitigs[u].alive || !unitigs[v].alive {
            continue;
        }
        let x = if canonical { 2 * u + sr as usize } else { u };
        let y = if canonical { 2 * v + tr as usize } else { v };
        let y_u32 = y as u32;
        if !out_adj[x].contains(&y_u32) {
            out_adj[x].push(y_u32);
            out_adj_ov[x].push(ov);
            in_deg[y] += 1;
        }
    }

    let (kept_chains, raw_links) = compact_state_chains(
        n_old,
        canonical,
        has_colors,
        |u| unitigs[u].alive,
        |u| unitigs[u].color_id,
        |x| in_deg[x],
        |x| &out_adj[x],
    );

    let find_ov = |sx: usize, sy: u32| -> u32 {
        out_adj[sx]
            .iter()
            .position(|&y| y == sy)
            .map_or(0, |idx| out_adj_ov[sx][idx])
    };

    let mut new_unitigs = Vec::<Unitig>::with_capacity(kept_chains.len());
    for canon_ch in &kept_chains {
        let first_u = if canonical {
            (canon_ch[0] >> 1) as usize
        } else {
            canon_ch[0] as usize
        };
        let mut seq = Vec::<u8>::new();
        let mut kc = 0u64;
        let mut span = 0usize;
        for (step, &st) in canon_ch.iter().enumerate() {
            let u = if canonical {
                (st >> 1) as usize
            } else {
                st as usize
            };
            let rev = canonical && (st & 1) != 0;
            let raw = &unitigs[u].seq;
            kc = kc.saturating_add(unitigs[u].kc);
            span = span.saturating_add(unitigs[u].span);
            let trim = if step == 0 {
                0
            } else {
                (find_ov(canon_ch[step - 1] as usize, st) as usize).min(raw.len())
            };
            let keep = raw.len().saturating_sub(trim);
            if keep > 0 {
                let dst_start = seq.len();
                seq.resize(dst_start + keep, 0);
                if rev {
                    reverse_complement_slice(&raw[..keep], &mut seq[dst_start..], comp_lut);
                } else {
                    seq[dst_start..].copy_from_slice(&raw[trim..]);
                }
            }
        }
        new_unitigs.push(Unitig {
            seq,
            kc,
            span,
            color_id: unitigs[first_u].color_id,
            alive: true,
        });
    }

    let mut new_links = Vec::with_capacity(raw_links.len());
    for (nu, sr, nv, tr) in raw_links {
        let s_exit = if sr == 0 {
            *kept_chains[nu].last().unwrap() as usize
        } else {
            (kept_chains[nu][0] as usize) ^ 1
        };
        let s_enter = if tr == 0 {
            kept_chains[nv][0]
        } else {
            (*kept_chains[nv].last().unwrap()) ^ 1
        };
        new_links.push((nu, sr, nv, tr, find_ov(s_exit, s_enter)));
    }

    *unitigs = new_unitigs;
    *links = new_links;
}

/// Clean noisy dead-end tips, minor-depth 2-path bubbles, and low-depth unitigs,
/// re-compacting newly unbranched 1-to-1 chains across up to 8 convergence rounds.
#[allow(clippy::too_many_arguments)]
pub(super) fn clean_and_recompact(
    unitigs: &mut Vec<Unitig>,
    links: &mut Vec<(usize, u8, usize, u8, u32)>,
    canonical: bool,
    has_colors: bool,
    max_tip_len: usize,
    max_bubble_len: usize,
    max_bubble_depth_ratio: f32,
    min_depth: f32,
    comp_lut: &[u8; 256],
) {
    for _round in 0..8 {
        let mut removed_round = false;
        if max_tip_len > 0 && !unitigs.is_empty() {
            removed_round |= clip_dead_end_tips(unitigs, links, canonical, max_tip_len);
        }
        if max_bubble_len > 0 && unitigs.len() >= 2 {
            removed_round |= pop_simple_bubbles(
                unitigs,
                links,
                canonical,
                has_colors,
                max_bubble_len,
                max_bubble_depth_ratio,
            );
        }
        if min_depth > 0.0 {
            for utg in unitigs.iter_mut() {
                if utg.alive && utg.depth() < min_depth {
                    utg.alive = false;
                    removed_round = true;
                }
            }
        }
        if !removed_round {
            break;
        }
        recompact_alive_unitigs(unitigs, links, canonical, has_colors, comp_lut);
        if unitigs.is_empty() {
            break;
        }
    }
}

pub(super) fn pack_unitig_result(
    unitigs: &[Unitig],
    links: &[(usize, u8, usize, u8, u32)],
    cs_colors: Vec<i32>,
    cs_offsets: Vec<i32>,
    cs_lengths: Vec<i32>,
) -> BlAssembleResult {
    let n_unitigs = unitigs.len();
    if n_unitigs == 0 {
        return BlAssembleResult::empty();
    }
    let total_bp: usize = unitigs.iter().map(|u| u.seq.len()).sum();
    let mut seqs_out = Vec::<u8>::with_capacity(total_bp);
    let mut offsets_out = Vec::<i32>::with_capacity(n_unitigs);
    let mut lengths_out = Vec::<i32>::with_capacity(n_unitigs);
    let mut kc_out = Vec::<u32>::with_capacity(n_unitigs);
    let mut dp_out = Vec::<f32>::with_capacity(n_unitigs);
    let mut cid_out = Vec::<u32>::with_capacity(n_unitigs);
    for u in unitigs {
        offsets_out.push(seqs_out.len() as i32);
        lengths_out.push(u.seq.len() as i32);
        seqs_out.extend_from_slice(&u.seq);
        kc_out.push(u.kc.min(u32::MAX as u64) as u32);
        dp_out.push(u.depth());
        cid_out.push(u.color_id);
    }

    let mut srcs = Vec::<i32>::with_capacity(links.len());
    let mut tgts = Vec::<i32>::with_capacity(links.len());
    let mut srs = Vec::<u8>::with_capacity(links.len());
    let mut trs = Vec::<u8>::with_capacity(links.len());
    let mut ovs = Vec::<i32>::with_capacity(links.len());
    for &(u, sr, v, tr, ov) in links {
        srcs.push(u as i32);
        tgts.push(v as i32);
        srs.push(sr);
        trs.push(tr);
        ovs.push(ov.min(i32::MAX as u32) as i32);
    }

    BlAssembleResult {
        n_unitigs,
        seqs: BlBuf::from_vec(seqs_out),
        seq_offsets: BlBuf::from_vec(offsets_out),
        seq_lengths: BlBuf::from_vec(lengths_out),
        kmer_counts: BlBuf::from_vec(kc_out),
        depths: BlBuf::from_vec(dp_out),
        color_ids: BlBuf::from_vec(cid_out),
        sources: BlBuf::from_vec(srcs),
        targets: BlBuf::from_vec(tgts),
        src_revs: BlBuf::from_vec(srs),
        tgt_revs: BlBuf::from_vec(trs),
        link_overlaps: BlBuf::from_vec(ovs),
        cs_colors: BlBuf::from_vec(cs_colors),
        cs_offsets: BlBuf::from_vec(cs_offsets),
        cs_lengths: BlBuf::from_vec(cs_lengths),
    }
}
