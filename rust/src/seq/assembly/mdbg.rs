//! Homopolymer-compressed minimizer/syncmer-space bidirected de Bruijn graph assembly (`bl_assemble_mdbg`).

use crate::hash::colors::ColorSetInterner;
use crate::math::prng::splitmix64;
use crate::seq::assembly::BlAssembleResult;
use crate::seq::assembly::clean::{clean_and_recompact, compact_state_chains, pack_unitig_result};
use crate::seq::assembly::consensus::spell_mdbg_unitigs;
use crate::seq::assembly::kmer::{BASE_ASCII, DNA_2BIT};
use crate::seq::kmers::seeds::{RingDeque, extract_closed_syncmers_seq, extract_minimizers_seq};
use crate::seq::kmers::tables::KmerTables;
use crate::soa::buf::{BlSeqsView, slice_or_empty};
use crate::soa::pool::parallel_map;
use simd_minimizers::packed_seq::PackedSeqVec;

const N_OCC_SHARDS: usize = 256;
const OCC_SHARD_MASK: usize = N_OCC_SHARDS - 1;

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
    pub max_bubble_len: usize,
    pub max_bubble_depth_ratio: f32,
    pub min_depth: f32,
}

#[derive(Copy, Clone)]
pub(super) struct TupleOcc {
    pub(super) key: u128,
    pub(super) seg_off: u64,
    pub(super) seed_off: u64,
    pub(super) color: i32,
    pub(super) is_rev: u8,
}

struct TileData {
    hpc_arena: Vec<u8>,
    run_arena: Vec<u16>,
    seed_h: Vec<u64>,
    seed_p: Vec<u32>,
    seed_st: Vec<i8>,
    occ_shards: Vec<Vec<TupleOcc>>,
}

pub(super) struct SolidTuple {
    pub(super) occ_start: usize,
    pub(super) occ_end: usize,
    pub(super) count: u32,
    pub(super) color_id: u32,
    in_fwd: u128,
    out_fwd: u128,
    in_rev: u128,
    out_rev: u128,
}

#[inline]
fn hash_oriented_tuple(hashes: &[u64], strands: &[i8], rev: bool) -> u128 {
    let m = hashes.len();
    let mut h1 = splitmix64(0x243F_6A88_85A3_08D3u64 ^ (m as u64));
    let mut h2 =
        splitmix64(0x1319_8A2E_0370_7344u64 ^ (m as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for r in 0..m {
        let (sh, st) = if !rev {
            (hashes[r], (i64::from(strands[r]) + 1) as u64)
        } else {
            let idx = m - 1 - r;
            (hashes[idx], (i64::from(-strands[idx]) + 1) as u64)
        };
        let meta = st & 3;
        h1 = splitmix64(h1 ^ sh);
        h1 = splitmix64(h1 ^ meta);
        h2 = splitmix64(h2.rotate_left(17) ^ sh.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        h2 = splitmix64(h2.rotate_left(29) ^ meta.wrapping_mul(0x94D0_49BB_1331_11EB));
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

#[inline]
fn canonical_tuple_key(hashes: &[u64], strands: &[i8], canonical: bool) -> (u128, bool) {
    if !canonical {
        return (hash_oriented_tuple(hashes, strands, false), false);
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
    }
    (hash_oriented_tuple(hashes, strands, is_rev), is_rev)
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
    packed_buf: &mut PackedSeqVec,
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
            hpc_seg, s_tab, k_tab, deque, s_ring, packed_buf, pos_buf, sh_buf, sp_buf, sst_buf,
        )
    } else {
        extract_minimizers_seq(
            hpc_seg,
            k_tab,
            cfg.seed_param.max(1),
            deque,
            packed_buf,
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
        let (key, is_rev) =
            canonical_tuple_key(&sh_buf[t..t + k_m], &sst_buf[t..t + k_m], canonical);
        let shard = (key as usize) & OCC_SHARD_MASK;
        tile.occ_shards[shard].push(TupleOcc {
            key,
            seg_off: arena_base + rel_start as u64,
            seed_off: seed_base + t as u64,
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
        occ_shards: (0..N_OCC_SHARDS).map(|_| Vec::new()).collect(),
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
    let mut packed_buf = PackedSeqVec::default();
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
                            &mut packed_buf,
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
                            &mut packed_buf,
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
                            &mut packed_buf,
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
                &mut packed_buf,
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

struct SolidShardOut {
    tuples: Vec<SolidTuple>,
    kept_occs: Vec<TupleOcc>,
    cols_flat: Vec<i32>,
    col_lens: Vec<u32>,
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
    let mut tile_results = parallel_map(tiles.len(), |ti| {
        let (s0, s1) = tiles[ti];
        extract_tile_mdbg(seqs, quals, seq_colors, s0, s1, cfg, s_tab, k_tab)
    });

    let tot_hpc: usize = tile_results.iter().map(|t| t.hpc_arena.len()).sum();
    let tot_seeds: usize = tile_results.iter().map(|t| t.seed_h.len()).sum();
    let tot_occs: usize = tile_results
        .iter()
        .map(|t| t.occ_shards.iter().map(Vec::len).sum::<usize>())
        .sum();
    if tot_occs == 0 {
        return BlAssembleResult::empty();
    }

    let mut hpc_arena = Vec::<u8>::with_capacity(tot_hpc);
    let mut run_arena = Vec::<u16>::with_capacity(tot_hpc);
    let mut seed_h = Vec::<u64>::with_capacity(tot_seeds);
    let mut seed_p = Vec::<u32>::with_capacity(tot_seeds);
    let mut seed_st = Vec::<i8>::with_capacity(tot_seeds);
    let mut tile_bases = Vec::<(u64, u64)>::with_capacity(tile_results.len());

    for t in &mut tile_results {
        let h_base = hpc_arena.len() as u64;
        let s_base = seed_h.len() as u64;
        tile_bases.push((h_base, s_base));
        hpc_arena.extend_from_slice(&core::mem::take(&mut t.hpc_arena));
        run_arena.extend_from_slice(&core::mem::take(&mut t.run_arena));
        seed_h.extend_from_slice(&core::mem::take(&mut t.seed_h));
        seed_p.extend_from_slice(&core::mem::take(&mut t.seed_p));
        seed_st.extend_from_slice(&core::mem::take(&mut t.seed_st));
    }

    // Stage 2: Parallel 256-shard solid tuple filtering and (k_m - 1)-overlap endpoint hashing
    let tile_results_ref = &tile_results;
    let tile_bases_ref = &tile_bases;
    let seed_h_ref = &seed_h;
    let seed_st_ref = &seed_st;

    let shard_outs: Vec<SolidShardOut> = parallel_map(N_OCC_SHARDS, |s| {
        let cap: usize = tile_results_ref.iter().map(|t| t.occ_shards[s].len()).sum();
        let mut s_occs = Vec::<TupleOcc>::with_capacity(cap);
        for (ti, t) in tile_results_ref.iter().enumerate() {
            let (h_base, s_base) = tile_bases_ref[ti];
            for &occ in &t.occ_shards[s] {
                s_occs.push(TupleOcc {
                    key: occ.key,
                    seg_off: occ.seg_off + h_base,
                    seed_off: occ.seed_off + s_base,
                    color: occ.color,
                    is_rev: occ.is_rev,
                });
            }
        }
        s_occs.sort_unstable_by(|a, b| a.key.cmp(&b.key).then_with(|| a.color.cmp(&b.color)));

        let mut tuples = Vec::<SolidTuple>::new();
        let mut kept_occs = Vec::<TupleOcc>::new();
        let mut cols_flat = Vec::<i32>::new();
        let mut col_lens = Vec::<u32>::new();

        let mut i = 0usize;
        while i < s_occs.len() {
            let cur_key = s_occs[i].key;
            let mut j = i + 1;
            while j < s_occs.len() && s_occs[j].key == cur_key {
                j += 1;
            }
            let cnt = (j - i).min(u32::MAX as usize) as u32;
            if cnt >= min_count {
                if has_colors {
                    let c_start = cols_flat.len();
                    let mut prev = -1i32;
                    for occ in &s_occs[i..j] {
                        if occ.color >= 0 && occ.color != prev {
                            cols_flat.push(occ.color);
                            prev = occ.color;
                        }
                    }
                    col_lens.push((cols_flat.len() - c_start) as u32);
                }
                let rep = s_occs[i];
                let so = rep.seed_off as usize;
                let sh = &seed_h_ref[so..so + k_m];
                let sst = &seed_st_ref[so..so + k_m];
                let rep_rev = rep.is_rev != 0;
                let (in_fwd, out_fwd, in_rev, out_rev) = if !rep_rev {
                    let inf = hash_oriented_tuple(&sh[..k_m - 1], &sst[..k_m - 1], false);
                    let outf = hash_oriented_tuple(&sh[1..], &sst[1..], false);
                    let (inr, outr) = if canonical {
                        (
                            hash_oriented_tuple(&sh[1..], &sst[1..], true),
                            hash_oriented_tuple(&sh[..k_m - 1], &sst[..k_m - 1], true),
                        )
                    } else {
                        (0, 0)
                    };
                    (inf, outf, inr, outr)
                } else {
                    let inf = hash_oriented_tuple(&sh[1..], &sst[1..], true);
                    let outf = hash_oriented_tuple(&sh[..k_m - 1], &sst[..k_m - 1], true);
                    let inr = hash_oriented_tuple(&sh[..k_m - 1], &sst[..k_m - 1], false);
                    let outr = hash_oriented_tuple(&sh[1..], &sst[1..], false);
                    (inf, outf, inr, outr)
                };
                let occ_start = kept_occs.len();
                kept_occs.extend_from_slice(&s_occs[i..j]);
                let occ_end = kept_occs.len();
                tuples.push(SolidTuple {
                    occ_start,
                    occ_end,
                    count: cnt,
                    color_id: 0,
                    in_fwd,
                    out_fwd,
                    in_rev,
                    out_rev,
                });
            }
            i = j;
        }
        SolidShardOut {
            tuples,
            kept_occs,
            cols_flat,
            col_lens,
        }
    });
    drop(tile_results);

    let total_solid: usize = shard_outs.iter().map(|s| s.tuples.len()).sum();
    if total_solid == 0 {
        return BlAssembleResult::empty();
    }
    let total_kept_occs: usize = shard_outs.iter().map(|s| s.kept_occs.len()).sum();
    let mut solid = Vec::<SolidTuple>::with_capacity(total_solid);
    let mut solid_occs = Vec::<TupleOcc>::with_capacity(total_kept_occs);
    let mut interner = ColorSetInterner::with_capacity(64);
    for sh in shard_outs {
        let occ_base = solid_occs.len();
        solid_occs.extend(sh.kept_occs);
        let mut c_off = 0usize;
        for (idx, mut tup) in sh.tuples.into_iter().enumerate() {
            tup.occ_start += occ_base;
            tup.occ_end += occ_base;
            if has_colors {
                let clen = sh.col_lens[idx] as usize;
                tup.color_id = interner.intern_sorted(&sh.cols_flat[c_off..c_off + clen]);
                c_off += clen;
            }
            solid.push(tup);
        }
    }

    let m = solid.len();
    let (cs_colors, cs_offsets, cs_lengths) = if has_colors {
        interner.into_parts()
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };

    let n_states = if canonical { 2 * m } else { m };
    let mut out_eps = Vec::<(u128, u32)>::with_capacity(n_states);
    let mut in_eps = Vec::<(u128, u32)>::with_capacity(n_states);
    for (ti, t) in solid.iter().enumerate() {
        if canonical {
            out_eps.push((t.out_fwd, (2 * ti) as u32));
            in_eps.push((t.in_fwd, (2 * ti) as u32));
            out_eps.push((t.out_rev, (2 * ti + 1) as u32));
            in_eps.push((t.in_rev, (2 * ti + 1) as u32));
        } else {
            out_eps.push((t.out_fwd, ti as u32));
            in_eps.push((t.in_fwd, ti as u32));
        }
    }
    out_eps.sort_unstable_by_key(|&(k, s)| (k, s));
    in_eps.sort_unstable_by_key(|&(k, s)| (k, s));

    let mut out_adj = vec![Vec::<u32>::new(); n_states];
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
            for &(_, sx_u32) in &out_eps[oi..oe] {
                let sx = sx_u32 as usize;
                for &(_, sy_u32) in &in_eps[ii..ie] {
                    if !out_adj[sx].contains(&sy_u32) {
                        out_adj[sx].push(sy_u32);
                        in_deg[sy_u32 as usize] += 1;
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

    // Stage 3: Parallel modal 2-seed HPC step consensus + Union-Find homopolymer run expansion
    let (mut unitigs, mut links) = spell_mdbg_unitigs(
        &kept_chains,
        &raw_links,
        &solid,
        &solid_occs,
        &hpc_arena,
        &run_arena,
        &seed_p,
        comp_ascii_lut,
        k_m,
        cfg.seed_k,
        canonical,
        hpc,
    );

    // Stage 4: Iterative tip clipping, 2-path bubble popping, depth pruning, and packing
    if cfg.max_tip_len > 0 || cfg.max_bubble_len > 0 || cfg.min_depth > 0.0 {
        clean_and_recompact(
            &mut unitigs,
            &mut links,
            canonical,
            has_colors,
            cfg.max_tip_len,
            cfg.max_bubble_len,
            cfg.max_bubble_depth_ratio,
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
