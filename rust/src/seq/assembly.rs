//! Compacted (and optionally colored) bidirected de Bruijn graph construction (`bl_assemble_cdbg`)
//! and walk-to-sequence spelling (`bl_assembly_spell_walks`).

mod kmer;
pub mod mdbg;
mod spell;

pub use mdbg::*;
pub use spell::*;

use crate::hash::colors::ColorSetInterner;
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};
use crate::soa::simd::reverse_complement_slice;
use crate::soa::sort::radix_sort_u64_keys;
use kmer::{BASE_ASCII, DNA_2BIT, KmerWord, U256};

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlAssembleCfg {
    pub k: usize,
    pub min_count: u32,
    pub min_base_qual: u8,
    pub canonical: u8,
    pub has_colors: u8,
    pub num_colors: i32,
    pub max_tip_len: usize,
    pub min_depth: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlAssembleResult {
    pub n_unitigs: usize,
    pub seqs: BlBuf,
    pub seq_offsets: BlBuf,
    pub seq_lengths: BlBuf,
    pub kmer_counts: BlBuf,
    pub depths: BlBuf,
    pub color_ids: BlBuf,
    pub sources: BlBuf,
    pub targets: BlBuf,
    pub src_revs: BlBuf,
    pub tgt_revs: BlBuf,
    pub link_overlaps: BlBuf,
    pub cs_colors: BlBuf,
    pub cs_offsets: BlBuf,
    pub cs_lengths: BlBuf,
}

impl BlAssembleResult {
    pub const fn empty() -> Self {
        Self {
            n_unitigs: 0,
            seqs: BlBuf::empty::<u8>(),
            seq_offsets: BlBuf::empty::<i32>(),
            seq_lengths: BlBuf::empty::<i32>(),
            kmer_counts: BlBuf::empty::<u32>(),
            depths: BlBuf::empty::<f32>(),
            color_ids: BlBuf::empty::<u32>(),
            sources: BlBuf::empty::<i32>(),
            targets: BlBuf::empty::<i32>(),
            src_revs: BlBuf::empty::<u8>(),
            tgt_revs: BlBuf::empty::<u8>(),
            link_overlaps: BlBuf::empty::<i32>(),
            cs_colors: BlBuf::empty::<i32>(),
            cs_offsets: BlBuf::empty::<i32>(),
            cs_lengths: BlBuf::empty::<i32>(),
        }
    }
}

pub(crate) struct Unitig {
    pub(crate) seq: Vec<u8>,
    pub(crate) kc: u64,
    pub(crate) span: usize,
    pub(crate) color_id: u32,
    pub(crate) alive: bool,
}

impl Unitig {
    #[inline]
    pub(crate) fn depth(&self) -> f32 {
        (self.kc as f64 / self.span.max(1) as f64) as f32
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn extract_tile_kmers<K: KmerWord, const COLORED: bool>(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    start: usize,
    end: usize,
    k: usize,
    min_qual: u8,
    canonical: bool,
    mut emit: impl FnMut(K, i32),
) {
    let check_q = min_qual > 0 && !quals.is_empty();
    for si in start..end {
        let sl = unsafe { seqs.seq_slice(si) };
        if sl.len() < k {
            continue;
        }
        let seq_off = unsafe { *seqs.offsets.add(si) }.max(0) as usize;
        let col = if COLORED && si < seq_colors.len() {
            seq_colors[si]
        } else {
            0
        };
        let mut fwd = K::ZERO;
        let mut rev = K::ZERO;
        let mut valid = 0usize;
        for (j, &ch) in sl.iter().enumerate() {
            let b = DNA_2BIT[ch as usize];
            let q_ok = !check_q || quals[seq_off + j] >= min_qual;
            if b > 3 || !q_ok {
                fwd = K::ZERO;
                rev = K::ZERO;
                valid = 0;
                continue;
            }
            fwd = fwd.push_right(b, k);
            if canonical {
                let cb = b ^ 3;
                if valid < k {
                    rev = rev.push_rev_init(cb, valid);
                } else {
                    rev = rev.shift_rev(cb, k);
                }
            }
            if valid < k {
                valid += 1;
            }
            if valid == k {
                let key = if canonical { fwd.min(rev) } else { fwd };
                emit(key, col);
            }
        }
    }
}

pub(crate) fn collect_tiled<T: Send>(
    seqs: BlSeqsView,
    k: usize,
    fill: impl Fn(usize, usize, &mut Vec<T>) + Sync,
) -> Vec<T> {
    let tiles = if seqs.seqs_len >= 65_536 && seqs.n_seqs > 1 {
        unsafe { seqs.base_tiles(16_384) }
    } else {
        vec![(0, seqs.n_seqs)]
    };
    let n_tiles = tiles.len();
    if n_tiles <= 1 {
        let mut v = Vec::with_capacity(seqs.seqs_len.saturating_sub(k));
        fill(0, seqs.n_seqs, &mut v);
        return v;
    }
    let mut buckets: Vec<Vec<T>> = (0..n_tiles).map(|_| Vec::new()).collect();
    let b_ptr = SendMutPtr(buckets.as_mut_ptr());
    let tiles_ref = &tiles;
    parallel_for(n_tiles, 1, |ts, te| {
        for t in ts..te {
            let (s0, s1) = tiles_ref[t];
            let mut local = Vec::new();
            fill(s0, s1, &mut local);
            unsafe {
                *b_ptr.ptr().add(t) = local;
            }
        }
    });
    let total: usize = buckets.iter().map(Vec::len).sum();
    let mut merged = Vec::with_capacity(total);
    for b in buckets {
        merged.extend(b);
    }
    merged
}

struct SolidKmers<K: KmerWord> {
    kmers: Vec<K>,
    counts: Vec<u32>,
    color_ids: Vec<u32>,
    cs_colors: Vec<i32>,
    cs_offsets: Vec<i32>,
    cs_lengths: Vec<i32>,
}

impl<K: KmerWord> SolidKmers<K> {
    fn empty() -> Self {
        Self {
            kmers: Vec::new(),
            counts: Vec::new(),
            color_ids: Vec::new(),
            cs_colors: Vec::new(),
            cs_offsets: Vec::new(),
            cs_lengths: Vec::new(),
        }
    }
}

fn collect_solid_kmers<K: KmerWord>(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    cfg: &BlAssembleCfg,
    use_u64_radix: bool,
) -> SolidKmers<K> {
    let k = cfg.k;
    let min_count = cfg.min_count.max(1);
    let min_qual = cfg.min_base_qual;
    let canonical = cfg.canonical != 0;
    let has_colors = cfg.has_colors != 0;

    if !has_colors {
        let mut all_kmers = collect_tiled(seqs, k, |s0, s1, out| {
            extract_tile_kmers::<K, false>(
                seqs,
                quals,
                seq_colors,
                s0,
                s1,
                k,
                min_qual,
                canonical,
                |key, _| out.push(key),
            );
        });
        if all_kmers.is_empty() {
            return SolidKmers::empty();
        }
        if use_u64_radix && std::mem::size_of::<K>() == std::mem::size_of::<u64>() {
            let n = all_kmers.len();
            let slice_u64 =
                unsafe { std::slice::from_raw_parts_mut(all_kmers.as_mut_ptr() as *mut u64, n) };
            radix_sort_u64_keys(slice_u64);
        } else {
            all_kmers.sort_unstable();
        }

        let mut kmers = Vec::new();
        let mut counts = Vec::new();
        let mut i = 0usize;
        while i < all_kmers.len() {
            let cur = all_kmers[i];
            let mut j = i + 1;
            while j < all_kmers.len() && all_kmers[j] == cur {
                j += 1;
            }
            let cnt = (j - i).min(u32::MAX as usize) as u32;
            if cnt >= min_count {
                kmers.push(cur);
                counts.push(cnt);
            }
            i = j;
        }
        let color_ids = vec![0u32; kmers.len()];
        return SolidKmers {
            kmers,
            counts,
            color_ids,
            cs_colors: Vec::new(),
            cs_offsets: Vec::new(),
            cs_lengths: Vec::new(),
        };
    }

    // Colored extraction path
    let mut all_pairs = collect_tiled(seqs, k, |s0, s1, out| {
        extract_tile_kmers::<K, true>(
            seqs,
            quals,
            seq_colors,
            s0,
            s1,
            k,
            min_qual,
            canonical,
            |key, col| out.push((key, col)),
        );
    });
    if all_pairs.is_empty() {
        return SolidKmers::empty();
    }

    all_pairs.sort_unstable();
    let mut interner = ColorSetInterner::with_capacity(64);
    let mut kmers = Vec::new();
    let mut counts = Vec::new();
    let mut color_ids = Vec::new();
    let mut row_cols = Vec::<i32>::new();
    let mut i = 0usize;
    while i < all_pairs.len() {
        let cur = all_pairs[i].0;
        let mut j = i + 1;
        while j < all_pairs.len() && all_pairs[j].0 == cur {
            j += 1;
        }
        let cnt = (j - i).min(u32::MAX as usize) as u32;
        if cnt >= min_count {
            row_cols.clear();
            let mut prev = -1i32;
            for &(_, c) in &all_pairs[i..j] {
                if c >= 0 && c != prev {
                    row_cols.push(c);
                    prev = c;
                }
            }
            let cid = interner.intern_sorted(&row_cols);
            kmers.push(cur);
            counts.push(cnt);
            color_ids.push(cid);
        }
        i = j;
    }
    let (cs_colors, cs_offsets, cs_lengths) = interner.into_parts();
    SolidKmers {
        kmers,
        counts,
        color_ids,
        cs_colors,
        cs_offsets,
        cs_lengths,
    }
}

/// Compact maximal 1-to-1 non-branching chains (respecting color boundaries), deduplicate
/// reverse-complement twin chains, and emit remapped links between compacted chains.
pub(crate) fn compact_state_chains<'a>(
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

/// Clean noisy dead-end tips and low-depth unitigs, then re-compact newly unbranched 1-to-1 chains.
#[allow(clippy::too_many_arguments)]
pub(crate) fn clean_and_recompact(
    unitigs: &mut Vec<Unitig>,
    links: &mut Vec<(usize, u8, usize, u8, u32)>,
    canonical: bool,
    has_colors: bool,
    max_tip_len: usize,
    min_depth: f32,
    comp_lut: &[u8; 256],
) {
    let mut removed_any = false;

    // 1. Iterative sibling-aware dead-end tip clipping
    if max_tip_len > 0 && !unitigs.is_empty() {
        loop {
            let n_u = unitigs.len();
            let n_p = if canonical { 2 * n_u } else { n_u };
            let mut out_adj = vec![Vec::<usize>::new(); n_p];
            let mut in_adj = vec![Vec::<usize>::new(); n_p];
            let mut self_loop = vec![false; n_u];
            for &(u, sr, v, tr, _) in links.iter() {
                if !unitigs[u].alive || !unitigs[v].alive {
                    continue;
                }
                if u == v {
                    self_loop[u] = true;
                }
                let ps = if canonical { 2 * u + sr as usize } else { u };
                let pt = if canonical { 2 * v + tr as usize } else { v };
                out_adj[ps].push(pt);
                in_adj[pt].push(ps);
            }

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
            removed_any = true;
        }
    }

    // 2. Minimum mean depth pruning
    if min_depth > 0.0 {
        for utg in unitigs.iter_mut() {
            if utg.alive && utg.depth() < min_depth {
                utg.alive = false;
                removed_any = true;
            }
        }
    }

    if !removed_any {
        return;
    }

    // 3. Re-compact surviving unitigs along newly unbranched 1-to-1 links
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

pub(crate) fn pack_unitig_result(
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

fn build_cdbg_typed<K: KmerWord>(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    comp_lut: &[u8; 256],
    cfg: &BlAssembleCfg,
    use_u64_radix: bool,
) -> BlAssembleResult {
    let k = cfg.k;
    let canonical = cfg.canonical != 0;
    let has_colors = cfg.has_colors != 0;

    let solid = collect_solid_kmers::<K>(seqs, quals, seq_colors, cfg, use_u64_radix);
    let m = solid.kmers.len();
    if m == 0 {
        return BlAssembleResult::empty();
    }

    // Build open-addressed hash table over solid kmers
    let mut cap = 16usize;
    while cap < m.saturating_mul(2) {
        cap <<= 1;
    }
    let mask = cap - 1;
    let mut slots = vec![u32::MAX; cap];
    for (i, &km) in solid.kmers.iter().enumerate() {
        let mut s = (km.hash64() as usize) & mask;
        while slots[s] != u32::MAX {
            s = (s + 1) & mask;
        }
        slots[s] = i as u32;
    }

    let lookup = |key: K| -> Option<usize> {
        let mut s = (key.hash64() as usize) & mask;
        loop {
            let v = slots[s];
            if v == u32::MAX {
                return None;
            }
            if solid.kmers[v as usize] == key {
                return Some(v as usize);
            }
            s = (s + 1) & mask;
        }
    };

    // Probe 4 right-extensions per state into compact inline neighbor lists (deg <= 4)
    let n_states = if canonical { 2 * m } else { m };
    let mut out_deg = vec![0u8; n_states];
    let mut out_nbr = vec![[0u32; 4]; n_states];
    let mut in_deg = vec![0u8; n_states];

    for x in 0..n_states {
        let base_kmer = if canonical {
            let km = solid.kmers[x >> 1];
            if (x & 1) == 0 { km } else { km.rev_comp(k) }
        } else {
            solid.kmers[x]
        };
        let mut deg = 0usize;
        for b in 0u8..4u8 {
            let cand = base_kmer.push_right(b, k);
            let target = if canonical {
                let rc = cand.rev_comp(k);
                let canon = cand.min(rc);
                lookup(canon).map(|j| if canon == cand { 2 * j } else { 2 * j + 1 })
            } else {
                lookup(cand)
            };
            if let Some(y) = target {
                out_nbr[x][deg] = y as u32;
                deg += 1;
                if !canonical {
                    in_deg[y] = in_deg[y].saturating_add(1);
                }
            }
        }
        out_deg[x] = deg as u8;
    }
    if canonical {
        for x in 0..n_states {
            in_deg[x] = out_deg[x ^ 1];
        }
    }

    // Direct 1-to-1 compaction into color-coherent unitigs and outgoing links
    let (kept_chains, raw_links) = compact_state_chains(
        m,
        canonical,
        has_colors,
        |_| true,
        |u| solid.color_ids[u],
        |x| in_deg[x] as usize,
        |x| &out_nbr[x][..out_deg[x] as usize],
    );
    let ov_u32 = k.saturating_sub(1) as u32;
    let mut links: Vec<(usize, u8, usize, u8, u32)> = raw_links
        .into_iter()
        .map(|(u, sr, v, tr)| (u, sr, v, tr, ov_u32))
        .collect();

    let mut unitigs = Vec::<Unitig>::with_capacity(kept_chains.len());
    for canon_ch in &kept_chains {
        let first_idx = if canonical {
            (canon_ch[0] >> 1) as usize
        } else {
            canon_ch[0] as usize
        };
        let mut seq = Vec::<u8>::with_capacity(k + canon_ch.len() - 1);
        let mut kc = 0u64;
        for (step, &st) in canon_ch.iter().enumerate() {
            let ki = if canonical {
                (st >> 1) as usize
            } else {
                st as usize
            };
            kc = kc.saturating_add(u64::from(solid.counts[ki]));
            let word = if canonical && (st & 1) != 0 {
                solid.kmers[ki].rev_comp(k)
            } else {
                solid.kmers[ki]
            };
            if step == 0 {
                word.decode_into(k, &mut seq);
            } else {
                seq.push(BASE_ASCII[word.last_base() as usize]);
            }
        }
        unitigs.push(Unitig {
            seq,
            kc,
            span: canon_ch.len(),
            color_id: solid.color_ids[first_idx],
            alive: true,
        });
    }

    if cfg.max_tip_len > 0 || cfg.min_depth > 0.0 {
        clean_and_recompact(
            &mut unitigs,
            &mut links,
            canonical,
            has_colors,
            cfg.max_tip_len,
            cfg.min_depth,
            comp_lut,
        );
    }

    pack_unitig_result(
        &unitigs,
        &links,
        solid.cs_colors,
        solid.cs_offsets,
        solid.cs_lengths,
    )
}

// C-ABI Entry Point ---------------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_assemble_cdbg(
    seqs: BlSeqsView,
    quals_ptr: *const u8,
    quals_len: usize,
    seq_colors_ptr: *const i32,
    n_seq_colors: usize,
    comp_lut_ptr: *const u8,
    cfg_ptr: *const BlAssembleCfg,
    out: *mut BlAssembleResult,
) {
    if out.is_null() {
        return;
    }
    if cfg_ptr.is_null() || comp_lut_ptr.is_null() || seqs.n_seqs == 0 {
        unsafe {
            *out = BlAssembleResult::empty();
        }
        return;
    }
    let cfg = unsafe { *cfg_ptr };
    if cfg.k == 0 || cfg.k > 128 {
        unsafe {
            *out = BlAssembleResult::empty();
        }
        return;
    }
    let quals = unsafe { slice_or_empty(quals_ptr, quals_len) };
    let seq_colors = unsafe { slice_or_empty(seq_colors_ptr, n_seq_colors) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };

    let res = if cfg.k <= 32 {
        build_cdbg_typed::<u64>(seqs, quals, seq_colors, comp_lut, &cfg, true)
    } else if cfg.k <= 64 {
        build_cdbg_typed::<u128>(seqs, quals, seq_colors, comp_lut, &cfg, false)
    } else {
        build_cdbg_typed::<U256>(seqs, quals, seq_colors, comp_lut, &cfg, false)
    };
    unsafe {
        *out = res;
    }
}
