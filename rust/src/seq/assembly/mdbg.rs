//! Homopolymer-compressed minimizer/syncmer-space bidirected de Bruijn graph assembly (`bl_assemble_mdbg`).

use crate::hash::colors::ColorSetInterner;
use crate::math::prng::splitmix64;
use crate::seq::assembly::kmer::{BASE_ASCII, DNA_2BIT};
use crate::seq::assembly::{
    BlAssembleResult, Unitig, clean_and_recompact, compact_state_chains, pack_unitig_result,
};
use crate::seq::kmers::seeds::{RingDeque, extract_closed_syncmers_seq, extract_minimizers_seq};
use crate::seq::kmers::tables::KmerTables;
use crate::soa::buf::{BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BlMdbgCfg {
    pub k: usize,
    pub seed_k: usize,
    pub seed_param: usize,
    pub seeder_kind: u8,
    pub hasher_kind: u8,
    pub homopolymer_compress: u8,
    pub canonical: u8,
    pub min_count: u32,
    pub min_base_qual: u8,
    pub has_colors: u8,
    pub num_colors: i32,
    pub max_tip_len: usize,
    pub min_depth: f32,
}

#[derive(Copy, Clone)]
struct TupleOcc {
    key: u128,
    seg_off: u64,
    seed_off: u64,
    hpc_len: u32,
    color: i32,
    is_rev: u8,
}

struct TileData {
    hpc_arena: Vec<u8>,
    run_arena: Vec<u16>,
    seed_h: Vec<u64>,
    seed_p: Vec<u32>,
    seed_st: Vec<i8>,
    occs: Vec<TupleOcc>,
}

struct SolidTuple {
    occ_start: usize,
    occ_end: usize,
    count: u32,
    color_id: u32,
    rep_seg_off: usize,
    rep_hpc_len: usize,
    rep_is_rev: bool,
    in_fwd: u128,
    out_fwd: u128,
    in_rev: u128,
    out_rev: u128,
    ov_suff: u32,
    ov_pref: u32,
}

#[inline]
fn hash_oriented_tuple(hashes: &[u64], positions: &[u32], strands: &[i8], rev: bool) -> u128 {
    let m = hashes.len();
    let mut h1 = splitmix64(0x243F_6A88_85A3_08D3u64 ^ (m as u64));
    let mut h2 =
        splitmix64(0x1319_8A2E_0370_7344u64 ^ (m as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for r in 0..m {
        let (sh, st, d) = if !rev {
            let d = if r + 1 < m {
                u64::from(positions[r + 1] - positions[r])
            } else {
                0
            };
            (hashes[r], (i64::from(strands[r]) + 1) as u64, d)
        } else {
            let idx = m - 1 - r;
            let d = if r + 1 < m {
                u64::from(positions[idx] - positions[idx - 1])
            } else {
                0
            };
            (hashes[idx], (i64::from(-strands[idx]) + 1) as u64, d)
        };
        let meta = (d << 2) | (st & 3);
        h1 = splitmix64(h1 ^ sh);
        h1 = splitmix64(h1 ^ meta);
        h2 = splitmix64(h2.rotate_left(17) ^ sh.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        h2 = splitmix64(h2.rotate_left(29) ^ meta.wrapping_mul(0x94D0_49BB_1331_11EB));
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

#[inline]
fn canonical_tuple_key(
    hashes: &[u64],
    positions: &[u32],
    strands: &[i8],
    canonical: bool,
) -> (u128, bool) {
    if !canonical {
        return (
            hash_oriented_tuple(hashes, positions, strands, false),
            false,
        );
    }
    let m = hashes.len();
    let mut is_rev = false;
    for r in 0..m {
        let f_h = hashes[r];
        let r_h = hashes[m - 1 - r];
        if f_h != r_h {
            is_rev = r_h < f_h;
            break;
        }
        let f_st = strands[r];
        let r_st = -strands[m - 1 - r];
        if f_st != r_st {
            is_rev = r_st < f_st;
            break;
        }
        if r + 1 < m {
            let f_d = positions[r + 1] - positions[r];
            let r_d = positions[m - 1 - r] - positions[m - 2 - r];
            if f_d != r_d {
                is_rev = r_d < f_d;
                break;
            }
        }
    }
    (
        hash_oriented_tuple(hashes, positions, strands, is_rev),
        is_rev,
    )
}

#[allow(clippy::too_many_arguments)]
fn flush_segment(
    hpc_seg: &[u8],
    run_seg: &[u16],
    col: i32,
    cfg: &BlMdbgCfg,
    s_tab: &KmerTables,
    k_tab: &KmerTables,
    deque: &mut RingDeque,
    s_ring: &mut Vec<u64>,
    pos_buf: &mut Vec<u32>,
    sh_buf: &mut Vec<u64>,
    sp_buf: &mut Vec<u32>,
    sst_buf: &mut Vec<i8>,
    tile: &mut TileData,
) {
    let k_m = cfg.k;
    let seed_k = cfg.seed_k;
    if hpc_seg.len() < seed_k {
        return;
    }
    sh_buf.clear();
    sp_buf.clear();
    sst_buf.clear();
    let n_seeds = if cfg.seeder_kind == 1 {
        extract_closed_syncmers_seq(
            hpc_seg, s_tab, k_tab, deque, s_ring, pos_buf, sh_buf, sp_buf, sst_buf,
        )
    } else {
        extract_minimizers_seq(
            hpc_seg,
            k_tab,
            cfg.seed_param.max(1),
            deque,
            pos_buf,
            sh_buf,
            sp_buf,
            sst_buf,
        )
    };
    if n_seeds < k_m {
        return;
    }
    let p0 = sp_buf[0] as usize;
    let p_end = (sp_buf[n_seeds - 1] as usize) + seed_k;
    let arena_base = tile.hpc_arena.len() as u64;
    tile.hpc_arena.extend_from_slice(&hpc_seg[p0..p_end]);
    tile.run_arena.extend_from_slice(&run_seg[p0..p_end]);

    let seed_base = tile.seed_h.len() as u64;
    tile.seed_h.extend_from_slice(&sh_buf[..n_seeds]);
    let p0_u32 = p0 as u32;
    for &p in &sp_buf[..n_seeds] {
        tile.seed_p.push(p - p0_u32);
    }
    tile.seed_st.extend_from_slice(&sst_buf[..n_seeds]);

    let canonical = cfg.canonical != 0;
    for t in 0..=(n_seeds - k_m) {
        let rel_start = (sp_buf[t] - p0_u32) as usize;
        let hpc_len = (sp_buf[t + k_m - 1] - sp_buf[t]) as usize + seed_k;
        if hpc_len > u32::MAX as usize {
            continue;
        }
        let (key, is_rev) = canonical_tuple_key(
            &sh_buf[t..t + k_m],
            &sp_buf[t..t + k_m],
            &sst_buf[t..t + k_m],
            canonical,
        );
        tile.occs.push(TupleOcc {
            key,
            seg_off: arena_base + rel_start as u64,
            seed_off: seed_base + t as u64,
            hpc_len: hpc_len as u32,
            color: col,
            is_rev: u8::from(is_rev),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_tile_mdbg(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    start: usize,
    end: usize,
    cfg: &BlMdbgCfg,
    s_tab: &KmerTables,
    k_tab: &KmerTables,
) -> TileData {
    let mut tile = TileData {
        hpc_arena: Vec::new(),
        run_arena: Vec::new(),
        seed_h: Vec::new(),
        seed_p: Vec::new(),
        seed_st: Vec::new(),
        occs: Vec::new(),
    };
    let check_q = cfg.min_base_qual > 0 && !quals.is_empty();
    let has_colors = cfg.has_colors != 0;
    let hpc = cfg.homopolymer_compress != 0;
    let win = if cfg.seeder_kind == 1 {
        cfg.seed_k - cfg.seed_param + 1
    } else {
        cfg.seed_param.max(1)
    };
    let mut deque = RingDeque::with_window(win);
    let mut s_ring = Vec::<u64>::new();
    let mut pos_buf = Vec::<u32>::new();
    let mut sh_buf = Vec::<u64>::new();
    let mut sp_buf = Vec::<u32>::new();
    let mut sst_buf = Vec::<i8>::new();
    let mut hpc_seg = Vec::<u8>::new();
    let mut run_seg = Vec::<u16>::new();

    for si in start..end {
        let raw = unsafe { seqs.seq_slice(si) };
        if raw.len() < cfg.seed_k {
            continue;
        }
        let seq_off = unsafe { *seqs.offsets.add(si) }.max(0) as usize;
        let col = if has_colors && si < seq_colors.len() {
            seq_colors[si]
        } else {
            0
        };
        hpc_seg.clear();
        run_seg.clear();
        if hpc {
            let mut j = 0usize;
            while j < raw.len() {
                let b2 = DNA_2BIT[raw[j] as usize];
                if b2 > 3 {
                    if hpc_seg.len() >= cfg.seed_k {
                        flush_segment(
                            &hpc_seg,
                            &run_seg,
                            col,
                            cfg,
                            s_tab,
                            k_tab,
                            &mut deque,
                            &mut s_ring,
                            &mut pos_buf,
                            &mut sh_buf,
                            &mut sp_buf,
                            &mut sst_buf,
                            &mut tile,
                        );
                    }
                    hpc_seg.clear();
                    run_seg.clear();
                    j += 1;
                    continue;
                }
                let mut j_end = j + 1;
                let mut max_q = if check_q { quals[seq_off + j] } else { 255 };
                while j_end < raw.len() && DNA_2BIT[raw[j_end] as usize] == b2 {
                    if check_q {
                        max_q = max_q.max(quals[seq_off + j_end]);
                    }
                    j_end += 1;
                }
                if check_q && max_q < cfg.min_base_qual {
                    if hpc_seg.len() >= cfg.seed_k {
                        flush_segment(
                            &hpc_seg,
                            &run_seg,
                            col,
                            cfg,
                            s_tab,
                            k_tab,
                            &mut deque,
                            &mut s_ring,
                            &mut pos_buf,
                            &mut sh_buf,
                            &mut sp_buf,
                            &mut sst_buf,
                            &mut tile,
                        );
                    }
                    hpc_seg.clear();
                    run_seg.clear();
                } else {
                    hpc_seg.push(BASE_ASCII[b2 as usize]);
                    run_seg.push((j_end - j).min(u16::MAX as usize) as u16);
                }
                j = j_end;
            }
        } else {
            for (j, &ch) in raw.iter().enumerate() {
                let b2 = DNA_2BIT[ch as usize];
                let q_ok = !check_q || quals[seq_off + j] >= cfg.min_base_qual;
                if b2 > 3 || !q_ok {
                    if hpc_seg.len() >= cfg.seed_k {
                        flush_segment(
                            &hpc_seg,
                            &run_seg,
                            col,
                            cfg,
                            s_tab,
                            k_tab,
                            &mut deque,
                            &mut s_ring,
                            &mut pos_buf,
                            &mut sh_buf,
                            &mut sp_buf,
                            &mut sst_buf,
                            &mut tile,
                        );
                    }
                    hpc_seg.clear();
                    run_seg.clear();
                    continue;
                }
                hpc_seg.push(BASE_ASCII[b2 as usize]);
                run_seg.push(1u16);
            }
        }
        if hpc_seg.len() >= cfg.seed_k {
            flush_segment(
                &hpc_seg,
                &run_seg,
                col,
                cfg,
                s_tab,
                k_tab,
                &mut deque,
                &mut s_ring,
                &mut pos_buf,
                &mut sh_buf,
                &mut sp_buf,
                &mut sst_buf,
                &mut tile,
            );
        }
    }
    tile
}

#[inline]
fn state_hpc_byte(
    solid: &[SolidTuple],
    hpc_arena: &[u8],
    comp_lut: &[u8; 256],
    canonical: bool,
    state: usize,
    pos: usize,
) -> u8 {
    let ti = if canonical { state >> 1 } else { state };
    let st_rev = canonical && (state & 1) != 0;
    let t = &solid[ti];
    if t.rep_is_rev ^ st_rev {
        comp_lut[hpc_arena[t.rep_seg_off + t.rep_hpc_len - 1 - pos] as usize]
    } else {
        hpc_arena[t.rep_seg_off + pos]
    }
}

#[inline]
fn dsu_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let gp = parent[parent[x as usize] as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

#[inline]
fn dsu_union(parent: &mut [u32], a: u32, b: u32) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb as usize] = ra;
        } else {
            parent[ra as usize] = rb;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_mdbg(
    seqs: BlSeqsView,
    quals: &[u8],
    seq_colors: &[i32],
    comp_ascii_lut: &[u8; 256],
    s_tab: &KmerTables,
    k_tab: &KmerTables,
    cfg: &BlMdbgCfg,
) -> BlAssembleResult {
    let k_m = cfg.k;
    let canonical = cfg.canonical != 0;
    let has_colors = cfg.has_colors != 0;
    let hpc = cfg.homopolymer_compress != 0;
    let min_count = cfg.min_count.max(1);

    let tiles = if seqs.seqs_len >= 65_536 && seqs.n_seqs > 1 {
        unsafe { seqs.base_tiles(16_384) }
    } else {
        vec![(0, seqs.n_seqs)]
    };
    let tile_results = parallel_map(tiles.len(), |ti| {
        let (s0, s1) = tiles[ti];
        extract_tile_mdbg(seqs, quals, seq_colors, s0, s1, cfg, s_tab, k_tab)
    });

    let tot_hpc: usize = tile_results.iter().map(|t| t.hpc_arena.len()).sum();
    let tot_seeds: usize = tile_results.iter().map(|t| t.seed_h.len()).sum();
    let tot_occs: usize = tile_results.iter().map(|t| t.occs.len()).sum();
    if tot_occs == 0 {
        return BlAssembleResult::empty();
    }

    let mut hpc_arena = Vec::<u8>::with_capacity(tot_hpc);
    let mut run_arena = Vec::<u16>::with_capacity(tot_hpc);
    let mut seed_h = Vec::<u64>::with_capacity(tot_seeds);
    let mut seed_p = Vec::<u32>::with_capacity(tot_seeds);
    let mut seed_st = Vec::<i8>::with_capacity(tot_seeds);
    let mut occs = Vec::<TupleOcc>::with_capacity(tot_occs);

    for t in tile_results {
        let h_base = hpc_arena.len() as u64;
        let s_base = seed_h.len() as u64;
        hpc_arena.extend(t.hpc_arena);
        run_arena.extend(t.run_arena);
        seed_h.extend(t.seed_h);
        seed_p.extend(t.seed_p);
        seed_st.extend(t.seed_st);
        for mut occ in t.occs {
            occ.seg_off += h_base;
            occ.seed_off += s_base;
            occs.push(occ);
        }
    }

    occs.sort_unstable_by(|a, b| a.key.cmp(&b.key).then_with(|| a.color.cmp(&b.color)));

    // Stage 2: Solid tuple filtering, coloring, and (k_m - 1)-overlap graph
    let mut interner = ColorSetInterner::with_capacity(64);
    let mut row_cols = Vec::<i32>::new();
    let mut solid = Vec::<SolidTuple>::new();
    let mut i = 0usize;
    while i < occs.len() {
        let cur_key = occs[i].key;
        let mut j = i + 1;
        while j < occs.len() && occs[j].key == cur_key {
            j += 1;
        }
        let cnt = (j - i).min(u32::MAX as usize) as u32;
        if cnt >= min_count {
            let cid = if has_colors {
                row_cols.clear();
                let mut prev = -1i32;
                for occ in &occs[i..j] {
                    if occ.color >= 0 && occ.color != prev {
                        row_cols.push(occ.color);
                        prev = occ.color;
                    }
                }
                interner.intern_sorted(&row_cols)
            } else {
                0
            };
            let rep = occs[i];
            let so = rep.seed_off as usize;
            let sh = &seed_h[so..so + k_m];
            let sp = &seed_p[so..so + k_m];
            let sst = &seed_st[so..so + k_m];
            let rep_rev = rep.is_rev != 0;
            let hlen = rep.hpc_len;
            let (in_fwd, out_fwd, in_rev, out_rev, ov_suff, ov_pref) = if !rep_rev {
                let d_first = sp[1] - sp[0];
                let d_last = sp[k_m - 1] - sp[k_m - 2];
                let inf =
                    hash_oriented_tuple(&sh[..k_m - 1], &sp[..k_m - 1], &sst[..k_m - 1], false);
                let outf = hash_oriented_tuple(&sh[1..], &sp[1..], &sst[1..], false);
                let (inr, outr) = if canonical {
                    (
                        hash_oriented_tuple(&sh[1..], &sp[1..], &sst[1..], true),
                        hash_oriented_tuple(&sh[..k_m - 1], &sp[..k_m - 1], &sst[..k_m - 1], true),
                    )
                } else {
                    (0, 0)
                };
                (inf, outf, inr, outr, hlen - d_first, hlen - d_last)
            } else {
                let d_first = sp[1] - sp[0];
                let d_last = sp[k_m - 1] - sp[k_m - 2];
                let inf = hash_oriented_tuple(&sh[1..], &sp[1..], &sst[1..], true);
                let outf =
                    hash_oriented_tuple(&sh[..k_m - 1], &sp[..k_m - 1], &sst[..k_m - 1], true);
                let inr =
                    hash_oriented_tuple(&sh[..k_m - 1], &sp[..k_m - 1], &sst[..k_m - 1], false);
                let outr = hash_oriented_tuple(&sh[1..], &sp[1..], &sst[1..], false);
                (inf, outf, inr, outr, hlen - d_last, hlen - d_first)
            };
            solid.push(SolidTuple {
                occ_start: i,
                occ_end: j,
                count: cnt,
                color_id: cid,
                rep_seg_off: rep.seg_off as usize,
                rep_hpc_len: hlen as usize,
                rep_is_rev: rep_rev,
                in_fwd,
                out_fwd,
                in_rev,
                out_rev,
                ov_suff,
                ov_pref,
            });
        }
        i = j;
    }

    let m = solid.len();
    if m == 0 {
        return BlAssembleResult::empty();
    }
    let (cs_colors, cs_offsets, cs_lengths) = if has_colors {
        interner.into_parts()
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    let n_states = if canonical { 2 * m } else { m };
    let mut out_eps = Vec::<(u128, u32, u32)>::with_capacity(n_states);
    let mut in_eps = Vec::<(u128, u32)>::with_capacity(n_states);
    for (ti, t) in solid.iter().enumerate() {
        if canonical {
            out_eps.push((t.out_fwd, (2 * ti) as u32, t.ov_suff));
            in_eps.push((t.in_fwd, (2 * ti) as u32));
            out_eps.push((t.out_rev, (2 * ti + 1) as u32, t.ov_pref));
            in_eps.push((t.in_rev, (2 * ti + 1) as u32));
        } else {
            out_eps.push((t.out_fwd, ti as u32, t.ov_suff));
            in_eps.push((t.in_fwd, ti as u32));
        }
    }
    out_eps.sort_unstable_by_key(|&(k, s, _)| (k, s));
    in_eps.sort_unstable_by_key(|&(k, s)| (k, s));

    let mut out_adj = vec![Vec::<u32>::new(); n_states];
    let mut out_adj_ov = vec![Vec::<u32>::new(); n_states];
    let mut in_deg = vec![0usize; n_states];

    let (mut oi, mut ii) = (0usize, 0usize);
    while oi < out_eps.len() && ii < in_eps.len() {
        let ko = out_eps[oi].0;
        let ki = in_eps[ii].0;
        if ko < ki {
            oi += 1;
        } else if ki < ko {
            ii += 1;
        } else {
            let mut oe = oi + 1;
            while oe < out_eps.len() && out_eps[oe].0 == ko {
                oe += 1;
            }
            let mut ie = ii + 1;
            while ie < in_eps.len() && in_eps[ie].0 == ki {
                ie += 1;
            }
            for &(_, sx_u32, ov_u32) in &out_eps[oi..oe] {
                let sx = sx_u32 as usize;
                let tx = if canonical { sx >> 1 } else { sx };
                let lx = solid[tx].rep_hpc_len;
                let ov = ov_u32 as usize;
                for &(_, sy_u32) in &in_eps[ii..ie] {
                    let sy = sy_u32 as usize;
                    let ty = if canonical { sy >> 1 } else { sy };
                    let ly = solid[ty].rep_hpc_len;
                    if ov > lx || ov > ly {
                        continue;
                    }
                    let mut ok = true;
                    for p in 0..ov {
                        if state_hpc_byte(
                            &solid,
                            &hpc_arena,
                            comp_ascii_lut,
                            canonical,
                            sx,
                            lx - ov + p,
                        ) != state_hpc_byte(&solid, &hpc_arena, comp_ascii_lut, canonical, sy, p)
                        {
                            ok = false;
                            break;
                        }
                    }
                    if ok && !out_adj[sx].contains(&sy_u32) {
                        out_adj[sx].push(sy_u32);
                        out_adj_ov[sx].push(ov_u32);
                        in_deg[sy] += 1;
                    }
                }
            }
            oi = oe;
            ii = ie;
        }
    }

    let (kept_chains, raw_links) = compact_state_chains(
        m,
        canonical,
        has_colors,
        |_| true,
        |ti| solid[ti].color_id,
        |x| in_deg[x],
        |x| &out_adj[x],
    );
    if kept_chains.is_empty() {
        return BlAssembleResult::empty();
    }

    let find_ov = |sx: usize, sy: u32| -> u32 {
        out_adj[sx]
            .iter()
            .position(|&y| y == sy)
            .map_or(0, |idx| out_adj_ov[sx][idx])
    };

    // Stage 3: Spell initial HPC unitigs and record solid tuple -> (unitig, hpc_off, rev)
    let n_u = kept_chains.len();
    let mut hpc_unitigs = Vec::<Vec<u8>>::with_capacity(n_u);
    let mut u_kc = Vec::<u64>::with_capacity(n_u);
    let mut u_span = Vec::<usize>::with_capacity(n_u);
    let mut u_cid = Vec::<u32>::with_capacity(n_u);
    let mut tuple_loc = vec![(u32::MAX, 0u32, 0u8); m];

    for (u_idx, canon_ch) in kept_chains.iter().enumerate() {
        let first_ti = if canonical {
            (canon_ch[0] >> 1) as usize
        } else {
            canon_ch[0] as usize
        };
        let mut hseq = Vec::<u8>::new();
        let mut kc = 0u64;
        for (step, &st) in canon_ch.iter().enumerate() {
            let st_u = st as usize;
            let ti = if canonical { st_u >> 1 } else { st_u };
            let st_rev = canonical && (st_u & 1) != 0;
            let t = &solid[ti];
            kc = kc.saturating_add(u64::from(t.count));
            let ov = if step == 0 {
                0usize
            } else {
                find_ov(canon_ch[step - 1] as usize, st) as usize
            };
            let hpc_off = hseq.len().saturating_sub(ov);
            tuple_loc[ti] = (u_idx as u32, hpc_off as u32, u8::from(st_rev));
            let start_p = ov.min(t.rep_hpc_len);
            for p in start_p..t.rep_hpc_len {
                hseq.push(state_hpc_byte(
                    &solid,
                    &hpc_arena,
                    comp_ascii_lut,
                    canonical,
                    st_u,
                    p,
                ));
            }
        }
        hpc_unitigs.push(hseq);
        u_kc.push(kc);
        u_span.push(canon_ch.len());
        u_cid.push(solid[first_ti].color_id);
    }

    let mut hpc_links = Vec::<(usize, u8, usize, u8, u32)>::with_capacity(raw_links.len());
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
        hpc_links.push((nu, sr, nv, tr, find_ov(s_exit, s_enter)));
    }

    // Per-HPC-base run-length consensus + Union-Find unification across all link overlaps
    let (mut unitigs, mut links) = if hpc {
        let mut u_off = Vec::<usize>::with_capacity(n_u);
        let mut total_hpc = 0usize;
        for hseq in &hpc_unitigs {
            u_off.push(total_hpc);
            total_hpc += hseq.len();
        }
        let mut run_sum = vec![0u64; total_hpc];
        let mut run_cnt = vec![0u32; total_hpc];
        for (ti, t) in solid.iter().enumerate() {
            let (u_idx, h_off, u_rev) = tuple_loc[ti];
            if u_idx == u32::MAX {
                continue;
            }
            let base = u_off[u_idx as usize] + h_off as usize;
            let len = t.rep_hpc_len;
            for occ in &occs[t.occ_start..t.occ_end] {
                let r_off = occ.seg_off as usize;
                let eff_rev = (occ.is_rev != 0) ^ (u_rev != 0);
                if !eff_rev {
                    for p in 0..len {
                        run_sum[base + p] += u64::from(run_arena[r_off + p]);
                        run_cnt[base + p] = run_cnt[base + p].saturating_add(1);
                    }
                } else {
                    for p in 0..len {
                        run_sum[base + p] += u64::from(run_arena[r_off + len - 1 - p]);
                        run_cnt[base + p] = run_cnt[base + p].saturating_add(1);
                    }
                }
            }
        }

        let mut parent: Vec<u32> = (0..total_hpc as u32).collect();
        for &(u, sr, v, tr, ov_u32) in &hpc_links {
            let ov = ov_u32 as usize;
            let lu = hpc_unitigs[u].len();
            let lv = hpc_unitigs[v].len();
            for t in 0..ov {
                let pu = u_off[u] + if sr == 0 { lu - ov + t } else { ov - 1 - t };
                let pv = u_off[v] + if tr == 0 { t } else { lv - 1 - t };
                dsu_union(&mut parent, pu as u32, pv as u32);
            }
        }
        for p in 0..total_hpc {
            let r = dsu_find(&mut parent, p as u32) as usize;
            if r != p {
                run_sum[r] = run_sum[r].saturating_add(run_sum[p]);
                run_cnt[r] = run_cnt[r].saturating_add(run_cnt[p]);
            }
        }

        let mut exp_run = vec![1usize; total_hpc];
        for p in 0..total_hpc {
            let r = dsu_find(&mut parent, p as u32) as usize;
            let c = u64::from(run_cnt[r]);
            exp_run[p] = (run_sum[r] + c / 2)
                .checked_div(c)
                .map_or(1, |q| q.max(1) as usize);
        }

        let mut out_u = Vec::<Unitig>::with_capacity(n_u);
        for (u, hseq) in hpc_unitigs.iter().enumerate() {
            let base = u_off[u];
            let bp_len: usize = (0..hseq.len()).map(|j| exp_run[base + j]).sum();
            let mut seq = Vec::<u8>::with_capacity(bp_len);
            for (j, &b) in hseq.iter().enumerate() {
                for _ in 0..exp_run[base + j] {
                    seq.push(b);
                }
            }
            out_u.push(Unitig {
                seq,
                kc: u_kc[u],
                span: u_span[u],
                color_id: u_cid[u],
                alive: true,
            });
        }
        let mut out_l = Vec::with_capacity(hpc_links.len());
        for &(u, sr, v, tr, ov_u32) in &hpc_links {
            let ov = ov_u32 as usize;
            let lv = hpc_unitigs[v].len();
            let mut ov_bp = 0u32;
            for t in 0..ov {
                let pv = u_off[v] + if tr == 0 { t } else { lv - 1 - t };
                ov_bp = ov_bp.saturating_add(exp_run[pv] as u32);
            }
            out_l.push((u, sr, v, tr, ov_bp));
        }
        (out_u, out_l)
    } else {
        let out_u: Vec<Unitig> = hpc_unitigs
            .into_iter()
            .enumerate()
            .map(|(u, seq)| Unitig {
                seq,
                kc: u_kc[u],
                span: u_span[u],
                color_id: u_cid[u],
                alive: true,
            })
            .collect();
        (out_u, hpc_links)
    };

    // Stage 4: Tip clipping, depth pruning, base-space re-compaction, and packing
    if cfg.max_tip_len > 0 || cfg.min_depth > 0.0 {
        clean_and_recompact(
            &mut unitigs,
            &mut links,
            canonical,
            has_colors,
            cfg.max_tip_len,
            cfg.min_depth,
            comp_ascii_lut,
        );
    }

    pack_unitig_result(&unitigs, &links, cs_colors, cs_offsets, cs_lengths)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_assemble_mdbg(
    seqs: BlSeqsView,
    quals_ptr: *const u8,
    quals_len: usize,
    seq_colors_ptr: *const i32,
    n_seq_colors: usize,
    lut_ptr: *const u8,
    comp_kmer_lut_ptr: *const u8,
    comp_ascii_lut_ptr: *const u8,
    seed_lut_ptr: *const u64,
    comp_seed_lut_ptr: *const u64,
    cfg_ptr: *const BlMdbgCfg,
    out: *mut BlAssembleResult,
) {
    if out.is_null() {
        return;
    }
    if cfg_ptr.is_null() || comp_ascii_lut_ptr.is_null() || seqs.n_seqs == 0 {
        unsafe {
            *out = BlAssembleResult::empty();
        }
        return;
    }
    let cfg = unsafe { *cfg_ptr };
    let bad_sync = cfg.seeder_kind == 1 && (cfg.seed_param == 0 || cfg.seed_param >= cfg.seed_k);
    let bad_min = cfg.seeder_kind == 0 && cfg.seed_param == 0;
    if cfg.k < 2 || cfg.k > 64 || cfg.seed_k == 0 || bad_sync || bad_min {
        unsafe {
            *out = BlAssembleResult::empty();
        }
        return;
    }
    let quals = unsafe { slice_or_empty(quals_ptr, quals_len) };
    let seq_colors = unsafe { slice_or_empty(seq_colors_ptr, n_seq_colors) };
    let comp_ascii_lut: &[u8; 256] = unsafe { &*(comp_ascii_lut_ptr as *const [u8; 256]) };
    let canonical = cfg.canonical != 0;
    let s_k = if cfg.seeder_kind == 1 {
        cfg.seed_param
    } else {
        1
    };
    let s_tab = unsafe {
        KmerTables::from_ptrs(
            cfg.hasher_kind,
            canonical,
            s_k,
            4,
            2,
            lut_ptr,
            comp_kmer_lut_ptr,
            seed_lut_ptr,
            comp_seed_lut_ptr,
        )
    };
    let k_tab = unsafe {
        KmerTables::from_ptrs(
            cfg.hasher_kind,
            canonical,
            cfg.seed_k,
            4,
            2,
            lut_ptr,
            comp_kmer_lut_ptr,
            seed_lut_ptr,
            comp_seed_lut_ptr,
        )
    };
    let res = build_mdbg(
        seqs,
        quals,
        seq_colors,
        comp_ascii_lut,
        &s_tab,
        &k_tab,
        &cfg,
    );
    unsafe {
        *out = res;
    }
}
