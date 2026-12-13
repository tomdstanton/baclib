//! Bidirected gene/feature synteny CSR construction and compacted assembly-graph projection (`Genomes`).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::soa::buf::{BlBuf, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for};

// GeneNode / GeneEdge bitfield constants (synchronized with `src/baclib/seq/genome.py`)
const GENE_LENGTH_STEP_BP: i64 = 12;
const GENE_HALF_STEP_BP: i64 = 6;
const GENE_MAX_LENGTH_BINS: i64 = 1023;
const GENE_MAX_ID: i64 = 131_071;
const GENE_MAX_DISTANCE: u64 = 32_767;
const GENE_OPPOSITE_FRAME_DELTA: u32 = 3;

#[repr(C)]
pub struct BlGenomesBuildResult {
    pub n_nodes: usize,
    pub total_edges: usize,
    pub order: BlBuf,
    pub genome_offsets: BlBuf,
    pub node_types: BlBuf,
    pub edge_indptr: BlBuf,
    pub edge_targets: BlBuf,
    pub edge_types: BlBuf,
}

impl BlGenomesBuildResult {
    #[inline]
    pub fn empty(n_assemblies: usize) -> Self {
        Self {
            n_nodes: 0,
            total_edges: 0,
            order: BlBuf::empty::<u32>(),
            genome_offsets: BlBuf::from_vec(vec![0u32; n_assemblies + 1]),
            node_types: BlBuf::empty::<u32>(),
            edge_indptr: BlBuf::from_vec(vec![0u32; 1]),
            edge_targets: BlBuf::empty::<u32>(),
            edge_types: BlBuf::empty::<u32>(),
        }
    }
}

#[derive(Clone, Copy)]
struct ContigLink {
    target: usize,
    tgt_rev: u8,
    overlap: i64,
}

#[derive(Clone, Copy)]
struct RawGeneArc {
    src: u32,
    dst: u32,
    u_3p: u8,
    v_3p: u8,
    is_cross: u8,
    dist: u32,
    et: u32,
}

#[inline(always)]
fn pack_gene_node(
    start: i64,
    end: i64,
    strand: i8,
    id_val: u32,
    is_partial: u8,
    is_frameshifted: u8,
    is_split: u8,
    is_pseudo: u8,
) -> u32 {
    let strand_bit = u32::from(strand >= 0);
    let len_bp = (end - start).max(0);
    let len_bins =
        ((len_bp + GENE_HALF_STEP_BP) / GENE_LENGTH_STEP_BP).clamp(0, GENE_MAX_LENGTH_BINS) as u32;
    let clamped_id = id_val.min(GENE_MAX_ID as u32);
    strand_bit
        | (u32::from(is_partial != 0) << 1)
        | (u32::from(is_frameshifted != 0) << 2)
        | (u32::from(is_split != 0) << 3)
        | (u32::from(is_pseudo != 0) << 4)
        | (len_bins << 5)
        | (clamped_id << 15)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_gene_edge(
    arcs: &mut Vec<RawGeneArc>,
    u: usize,
    v: usize,
    u_3p: bool,
    v_3p: bool,
    gap: i64,
    frame_delta_override: Option<u32>,
    is_cross: bool,
    expand_twins: bool,
) {
    if u == v {
        return;
    }
    let f_delta = frame_delta_override.unwrap_or(if u_3p != v_3p {
        gap.rem_euclid(3) as u32
    } else {
        GENE_OPPOSITE_FRAME_DELTA
    });
    let is_ov = u32::from(gap < 0);
    let dist = gap.unsigned_abs().min(GENE_MAX_DISTANCE) as u32;
    let dir_bit = u32::from(!expand_twins);
    let cross_bit = u32::from(is_cross) << 31;
    let base_bits =
        dir_bit | ((f_delta & 3) << 3) | (is_ov << 5) | (dist << 6) | (1u32 << 21) | cross_bit;

    let s3 = u8::from(u_3p);
    let t3 = u8::from(v_3p);
    let et_uv = base_bits | (u32::from(s3) << 1) | (u32::from(t3) << 2);
    arcs.push(RawGeneArc {
        src: u as u32,
        dst: v as u32,
        u_3p: s3,
        v_3p: t3,
        is_cross: u8::from(is_cross),
        dist,
        et: et_uv,
    });

    if expand_twins {
        let et_vu = base_bits | (u32::from(t3) << 1) | (u32::from(s3) << 2);
        arcs.push(RawGeneArc {
            src: v as u32,
            dst: u as u32,
            u_3p: t3,
            v_3p: s3,
            is_cross: u8::from(is_cross),
            dist,
            et: et_vu,
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_genomes_resolve_cluster_ids(
    cluster_ids_ptr: *const i64,
    n: usize,
    assign_singletons: u8,
    out_ptr: *mut u32,
) {
    if n == 0 || cluster_ids_ptr.is_null() || out_ptr.is_null() {
        return;
    }
    let cids = unsafe { slice_or_empty(cluster_ids_ptr, n) };
    let out = unsafe { slice_mut_or_empty(out_ptr, n) };

    let mut max_c = -1i64;
    for &c in cids {
        if c > max_c {
            max_c = c;
        }
    }
    let mut next_singleton = max_c + 2;
    let do_singletons = assign_singletons != 0;

    for (dst, &c) in out.iter_mut().zip(cids.iter()) {
        let val = if c >= 0 {
            c + 1
        } else if do_singletons {
            let cur = next_singleton;
            next_singleton += 1;
            cur
        } else {
            0
        };
        *dst = val.clamp(0, GENE_MAX_ID) as u32;
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_genomes_build_projected(
    n_features: usize,
    starts_ptr: *const i64,
    ends_ptr: *const i64,
    strands_ptr: *const i8,
    ids_ptr: *const u32,
    is_partial_ptr: *const u8,
    is_frameshifted_ptr: *const u8,
    is_split_ptr: *const u8,
    is_pseudo_ptr: *const u8,
    contig_indices_ptr: *const u32,
    n_assemblies: usize,
    asm_contig_offsets_ptr: *const u32,
    n_contigs: usize,
    contig_lengths_ptr: *const i64,
    circular_ptr: *const u8,
    c_edge_indptr_ptr: *const u32,
    n_c_edges: usize,
    c_edge_targets_ptr: *const u32,
    c_edge_types_ptr: *const u32,
    c_edge_overlaps_ptr: *const i32,
    max_bridge_bp: i64,
    max_bridge_hops: u32,
    max_cross_gap: i64,
    expand_twins: u8,
    out: *mut BlGenomesBuildResult,
) {
    if out.is_null() {
        return;
    }
    if n_assemblies == 0 {
        unsafe { *out = BlGenomesBuildResult::empty(0) };
        return;
    }
    if n_features == 0
        || n_contigs == 0
        || starts_ptr.is_null()
        || ends_ptr.is_null()
        || strands_ptr.is_null()
        || ids_ptr.is_null()
        || contig_indices_ptr.is_null()
        || asm_contig_offsets_ptr.is_null()
    {
        unsafe { *out = BlGenomesBuildResult::empty(n_assemblies) };
        return;
    }

    let in_starts = unsafe { slice_or_empty(starts_ptr, n_features) };
    let in_ends = unsafe { slice_or_empty(ends_ptr, n_features) };
    let in_strands = unsafe { slice_or_empty(strands_ptr, n_features) };
    let in_ids = unsafe { slice_or_empty(ids_ptr, n_features) };
    let in_partial = unsafe { slice_or_empty(is_partial_ptr, n_features) };
    let in_fs = unsafe { slice_or_empty(is_frameshifted_ptr, n_features) };
    let in_split = unsafe { slice_or_empty(is_split_ptr, n_features) };
    let in_pseudo = unsafe { slice_or_empty(is_pseudo_ptr, n_features) };
    let in_cidx = unsafe { slice_or_empty(contig_indices_ptr, n_features) };

    let asm_c_offs = unsafe { slice_or_empty(asm_contig_offsets_ptr, n_assemblies + 1) };
    let contig_lens = if contig_lengths_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(contig_lengths_ptr, n_contigs) }
    };
    let circular = if circular_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(circular_ptr, n_contigs) }
    };
    let c_indptr = if c_edge_indptr_ptr.is_null() {
        &[][..]
    } else {
        unsafe { slice_or_empty(c_edge_indptr_ptr, n_contigs + 1) }
    };
    let c_targets = if c_edge_targets_ptr.is_null() || n_c_edges == 0 {
        &[][..]
    } else {
        unsafe { slice_or_empty(c_edge_targets_ptr, n_c_edges) }
    };
    let c_etypes = if c_edge_types_ptr.is_null() || n_c_edges == 0 {
        &[][..]
    } else {
        unsafe { slice_or_empty(c_edge_types_ptr, n_c_edges) }
    };
    let c_overlaps = if c_edge_overlaps_ptr.is_null() || n_c_edges == 0 {
        &[][..]
    } else {
        unsafe { slice_or_empty(c_edge_overlaps_ptr, n_c_edges) }
    };

    // 1. Bucket features by contig (`0..n_contigs`) and sort within each contig by `(start, -end, orig_idx)`
    let mut c_counts = vec![0usize; n_contigs];
    for &c in in_cidx {
        let cu = c as usize;
        if cu < n_contigs {
            c_counts[cu] += 1;
        }
    }
    let mut contig_feat_offs = vec![0usize; n_contigs + 1];
    for c in 0..n_contigs {
        contig_feat_offs[c + 1] = contig_feat_offs[c] + c_counts[c];
    }
    let valid_n = contig_feat_offs[n_contigs];
    if valid_n == 0 {
        unsafe { *out = BlGenomesBuildResult::empty(n_assemblies) };
        return;
    }

    let mut order = vec![0u32; valid_n];
    let mut heads = contig_feat_offs[..n_contigs].to_vec();
    for (orig_i, &c) in in_cidx.iter().enumerate() {
        let cu = c as usize;
        if cu < n_contigs {
            let p = heads[cu];
            order[p] = orig_i as u32;
            heads[cu] = p + 1;
        }
    }

    for c in 0..n_contigs {
        let f_s = contig_feat_offs[c];
        let f_e = contig_feat_offs[c + 1];
        if f_e - f_s > 1 {
            order[f_s..f_e].sort_by(|&a, &b| {
                let ia = a as usize;
                let ib = b as usize;
                in_starts[ia]
                    .cmp(&in_starts[ib])
                    .then_with(|| in_ends[ib].cmp(&in_ends[ia]))
                    .then_with(|| ia.cmp(&ib))
            });
        }
    }

    // Materialize sorted feature attributes and `genome_offsets`
    let mut starts = vec![0i64; valid_n];
    let mut ends = vec![0i64; valid_n];
    let mut strands = vec![0i8; valid_n];
    let mut node_types = vec![0u32; valid_n];
    for (u, &orig) in order.iter().enumerate() {
        let oi = orig as usize;
        let st = in_starts[oi];
        let en = in_ends[oi];
        let sr = in_strands[oi];
        starts[u] = st;
        ends[u] = en;
        strands[u] = sr;
        node_types[u] = pack_gene_node(
            st,
            en,
            sr,
            in_ids[oi],
            in_partial[oi],
            in_fs[oi],
            in_split[oi],
            in_pseudo[oi],
        );
    }

    let mut genome_offsets = vec![0u32; n_assemblies + 1];
    for b in 0..n_assemblies {
        let cs = (asm_c_offs[b] as usize).min(n_contigs);
        let ce = (asm_c_offs[b + 1] as usize).min(n_contigs);
        genome_offsets[b] = contig_feat_offs[cs] as u32;
        if b + 1 == n_assemblies {
            genome_offsets[n_assemblies] = contig_feat_offs[ce] as u32;
        }
    }
    // Ensure monotonic assembly-aligned offsets even when trailing assemblies have 0 contigs
    for b in 0..n_assemblies {
        let ce = (asm_c_offs[b + 1] as usize).min(n_contigs);
        genome_offsets[b + 1] = contig_feat_offs[ce] as u32;
    }

    let twins = expand_twins != 0;
    let bridge_limit_bp = max_bridge_bp.max(0);

    // 2. Parallel per-assembly intra-contig + cross-contig CSR edge synthesis
    let mut per_asm_arcs: Vec<Vec<RawGeneArc>> = (0..n_assemblies).map(|_| Vec::new()).collect();
    let arcs_ptr = SendMutPtr(per_asm_arcs.as_mut_ptr());

    parallel_for(n_assemblies, 1, |b_start, b_end| {
        for b in b_start..b_end {
            let cs = (asm_c_offs[b] as usize).min(n_contigs);
            let ce = (asm_c_offs[b + 1] as usize).min(n_contigs);
            let g_s = contig_feat_offs[cs];
            let g_e = contig_feat_offs[ce];
            if cs >= ce || g_s >= g_e {
                continue;
            }

            let n_loc_c = ce - cs;
            let mut head_node = vec![usize::MAX; n_loc_c];
            let mut tail_node = vec![usize::MAX; n_loc_c];
            let mut arcs: Vec<RawGeneArc> =
                Vec::with_capacity((g_e - g_s) * if twins { 2 } else { 1 });

            // Step A: Intra-contig outer-envelope chain + contained host attachment
            for lc in 0..n_loc_c {
                let gc = cs + lc;
                let f_s = contig_feat_offs[gc];
                let f_e = contig_feat_offs[gc + 1];
                if f_s >= f_e {
                    continue;
                }
                head_node[lc] = f_s;
                let mut env = f_s;
                for w in (f_s + 1)..f_e {
                    if ends[w] <= ends[env] {
                        // `w` is contained inside outer envelope `env`
                        let gap = -(ends[w] - starts[w]).max(1);
                        let env_fwd = strands[env] >= 0;
                        let w_fwd = strands[w] >= 0;
                        let (u_3p, v_3p, f_override) = if env_fwd == w_fwd {
                            let rel = if env_fwd {
                                starts[w] - starts[env]
                            } else {
                                ends[env] - ends[w]
                            };
                            (true, false, Some(rel.rem_euclid(3) as u32))
                        } else {
                            let mid_2 = starts[w] + ends[w];
                            let env_mid_2 = starts[env] + ends[env];
                            let in_5p_half = if env_fwd {
                                mid_2 <= env_mid_2
                            } else {
                                mid_2 >= env_mid_2
                            };
                            if in_5p_half {
                                (false, false, Some(GENE_OPPOSITE_FRAME_DELTA))
                            } else {
                                (true, true, Some(GENE_OPPOSITE_FRAME_DELTA))
                            }
                        };
                        push_gene_edge(
                            &mut arcs, env, w, u_3p, v_3p, gap, f_override, false, twins,
                        );
                    } else {
                        // `w` advances the outer synteny envelope
                        let gap = starts[w] - ends[env];
                        let u_3p = strands[env] >= 0;
                        let v_3p = strands[w] < 0;
                        push_gene_edge(&mut arcs, env, w, u_3p, v_3p, gap, None, false, twins);
                        env = w;
                    }
                }
                tail_node[lc] = env;
            }

            // Step B: Build oriented contig adjacency (`2 * n_loc_c` states: `2*lc + rev`)
            let mut adj: Vec<Vec<ContigLink>> = vec![Vec::new(); 2 * n_loc_c];
            let mut has_self_loop = vec![false; n_loc_c];
            if !c_indptr.is_empty() {
                for lc in 0..n_loc_c {
                    let gc = cs + lc;
                    let es = c_indptr[gc] as usize;
                    let ee = c_indptr[gc + 1] as usize;
                    for k in es..ee {
                        let gt = c_targets[k] as usize;
                        if gt < cs || gt >= ce {
                            continue;
                        }
                        let lt = gt - cs;
                        let et = c_etypes[k];
                        let sr = ((et >> 1) & 1) as u8;
                        let tr = ((et >> 2) & 1) as u8;
                        let ov = if k < c_overlaps.len() {
                            i64::from(c_overlaps[k].max(0))
                        } else {
                            0
                        };
                        if lc == lt && sr == tr {
                            has_self_loop[lc] = true;
                        }
                        adj[2 * lc + usize::from(sr)].push(ContigLink {
                            target: lt,
                            tgt_rev: tr,
                            overlap: ov,
                        });
                        // Ensure bidirected twin link exists even if input assembly had `expand_twins=False`
                        let twin_sr = 1 - tr;
                        let twin_tr = 1 - sr;
                        if !(lc == lt && sr != tr) {
                            adj[2 * lt + usize::from(twin_sr)].push(ContigLink {
                                target: lc,
                                tgt_rev: twin_tr,
                                overlap: ov,
                            });
                        }
                    }
                }
            }
            if !circular.is_empty() {
                for lc in 0..n_loc_c {
                    let gc = cs + lc;
                    if gc < circular.len() && circular[gc] != 0 && !has_self_loop[lc] {
                        adj[2 * lc].push(ContigLink {
                            target: lc,
                            tgt_rev: 0,
                            overlap: 0,
                        });
                        if twins {
                            adj[2 * lc + 1].push(ContigLink {
                                target: lc,
                                tgt_rev: 1,
                                overlap: 0,
                            });
                        }
                    }
                }
            }

            let any_links = adj.iter().any(|v| !v.is_empty());
            if any_links {
                let mut heap: BinaryHeap<(Reverse<i64>, Reverse<u32>, usize, u8)> =
                    BinaryHeap::new();
                let mut best_target_shift: Vec<i64> = vec![i64::MAX; 2 * n_loc_c];
                let mut best_target_crossed: Vec<bool> = vec![false; 2 * n_loc_c];
                let mut best_bridge_shift: Vec<i64> = vec![i64::MAX; 2 * n_loc_c];
                let mut touched_targets: Vec<usize> = Vec::new();
                let mut touched_bridges: Vec<usize> = Vec::new();

                for ls in 0..n_loc_c {
                    if head_node[ls] == usize::MAX {
                        continue;
                    }
                    let gs = cs + ls;
                    let s_bp = if gs < contig_lens.len() {
                        contig_lens[gs].max(0)
                    } else {
                        0
                    };

                    let exits: [(u8, usize, i64, bool); 2] = [
                        (
                            0,
                            tail_node[ls],
                            if s_bp > 0 {
                                (s_bp - ends[tail_node[ls]]).max(0)
                            } else {
                                0
                            },
                            strands[tail_node[ls]] >= 0,
                        ),
                        (
                            1,
                            head_node[ls],
                            starts[head_node[ls]].max(0),
                            strands[head_node[ls]] < 0,
                        ),
                    ];

                    let max_exit = if twins { 2 } else { 1 };
                    for &(src_rev, u, m_a, u_3p) in &exits[..max_exit] {
                        let start_state = 2 * ls + usize::from(src_rev);
                        if adj[start_state].is_empty() {
                            continue;
                        }

                        heap.clear();
                        for &idx in &touched_targets {
                            best_target_shift[idx] = i64::MAX;
                            best_target_crossed[idx] = false;
                        }
                        touched_targets.clear();
                        for &idx in &touched_bridges {
                            best_bridge_shift[idx] = i64::MAX;
                        }
                        touched_bridges.clear();

                        for link in &adj[start_state] {
                            let st_idx = 2 * link.target + usize::from(link.tgt_rev);
                            let init_shift = -link.overlap;
                            if head_node[link.target] != usize::MAX {
                                if init_shift < best_target_shift[st_idx] {
                                    if best_target_shift[st_idx] == i64::MAX {
                                        touched_targets.push(st_idx);
                                    }
                                    best_target_shift[st_idx] = init_shift;
                                    best_target_crossed[st_idx] = link.target != ls;
                                }
                            } else if max_bridge_hops > 0 {
                                let gr = cs + link.target;
                                let r_bp = if gr < contig_lens.len() {
                                    contig_lens[gr].max(0)
                                } else {
                                    0
                                };
                                let span_after = init_shift + r_bp;
                                if span_after <= bridge_limit_bp
                                    && init_shift < best_bridge_shift[st_idx]
                                {
                                    if best_bridge_shift[st_idx] == i64::MAX {
                                        touched_bridges.push(st_idx);
                                    }
                                    best_bridge_shift[st_idx] = init_shift;
                                    heap.push((
                                        Reverse(span_after),
                                        Reverse(1),
                                        link.target,
                                        link.tgt_rev,
                                    ));
                                }
                            }
                        }

                        while let Some((Reverse(span_after_r), Reverse(hops), lr, r_rev)) =
                            heap.pop()
                        {
                            let r_state = 2 * lr + usize::from(r_rev);
                            let gr = cs + lr;
                            let r_bp = if gr < contig_lens.len() {
                                contig_lens[gr].max(0)
                            } else {
                                0
                            };
                            if span_after_r - r_bp > best_bridge_shift[r_state] {
                                continue;
                            }
                            for link in &adj[r_state] {
                                let nxt_idx = 2 * link.target + usize::from(link.tgt_rev);
                                let nxt_shift = span_after_r - link.overlap;
                                if head_node[link.target] != usize::MAX {
                                    if nxt_shift < best_target_shift[nxt_idx] {
                                        if best_target_shift[nxt_idx] == i64::MAX {
                                            touched_targets.push(nxt_idx);
                                        }
                                        best_target_shift[nxt_idx] = nxt_shift;
                                        best_target_crossed[nxt_idx] = true;
                                    }
                                } else if hops < max_bridge_hops {
                                    let gn = cs + link.target;
                                    let n_bp = if gn < contig_lens.len() {
                                        contig_lens[gn].max(0)
                                    } else {
                                        0
                                    };
                                    let nxt_span = nxt_shift + n_bp;
                                    if nxt_span <= bridge_limit_bp
                                        && nxt_shift < best_bridge_shift[nxt_idx]
                                    {
                                        if best_bridge_shift[nxt_idx] == i64::MAX {
                                            touched_bridges.push(nxt_idx);
                                        }
                                        best_bridge_shift[nxt_idx] = nxt_shift;
                                        heap.push((
                                            Reverse(nxt_span),
                                            Reverse(hops + 1),
                                            link.target,
                                            link.tgt_rev,
                                        ));
                                    }
                                }
                            }
                        }

                        for &st_idx in &touched_targets {
                            let net_shift = best_target_shift[st_idx];
                            let is_cross = best_target_crossed[st_idx];
                            let lt = st_idx >> 1;
                            let tgt_rev = (st_idx & 1) as u8;
                            let gt = cs + lt;
                            let t_bp = if gt < contig_lens.len() {
                                contig_lens[gt].max(0)
                            } else {
                                0
                            };
                            let (v, m_b, v_3p) = if tgt_rev == 0 {
                                let h = head_node[lt];
                                (h, starts[h].max(0), strands[h] < 0)
                            } else {
                                let tl = tail_node[lt];
                                let mb = if t_bp > 0 {
                                    (t_bp - ends[tl]).max(0)
                                } else {
                                    0
                                };
                                (tl, mb, strands[tl] >= 0)
                            };
                            let gap = m_a + net_shift + m_b;
                            if is_cross && max_cross_gap >= 0 && gap > max_cross_gap {
                                continue;
                            }
                            push_gene_edge(&mut arcs, u, v, u_3p, v_3p, gap, None, is_cross, twins);
                        }
                    }
                }
            }

            // Deduplicate & sort CSR arcs by `(src, dst, u_3p, v_3p, is_cross, dist)`
            if arcs.len() > 1 {
                arcs.sort_by(|a, b| {
                    a.src
                        .cmp(&b.src)
                        .then_with(|| a.dst.cmp(&b.dst))
                        .then_with(|| a.u_3p.cmp(&b.u_3p))
                        .then_with(|| a.v_3p.cmp(&b.v_3p))
                        .then_with(|| a.is_cross.cmp(&b.is_cross))
                        .then_with(|| a.dist.cmp(&b.dist))
                });
                arcs.dedup_by(|a, b| {
                    a.src == b.src && a.dst == b.dst && a.u_3p == b.u_3p && a.v_3p == b.v_3p
                });
            }

            unsafe {
                *arcs_ptr.ptr().add(b) = arcs;
            }
        }
    });

    // 3. Assemble global CSR arrays across all assemblies
    let total_e: usize = per_asm_arcs.iter().map(Vec::len).sum();
    let mut edge_indptr = vec![0u32; valid_n + 1];
    let mut edge_targets = Vec::with_capacity(total_e);
    let mut edge_types = Vec::with_capacity(total_e);

    let mut cur_u = 0usize;
    for arcs in &per_asm_arcs {
        for arc in arcs {
            let u = arc.src as usize;
            while cur_u < u {
                edge_indptr[cur_u + 1] = edge_targets.len() as u32;
                cur_u += 1;
            }
            edge_targets.push(arc.dst);
            edge_types.push(arc.et);
        }
    }
    while cur_u < valid_n {
        edge_indptr[cur_u + 1] = edge_targets.len() as u32;
        cur_u += 1;
    }

    unsafe {
        *out = BlGenomesBuildResult {
            n_nodes: valid_n,
            total_edges: edge_targets.len(),
            order: BlBuf::from_vec(order),
            genome_offsets: BlBuf::from_vec(genome_offsets),
            node_types: BlBuf::from_vec(node_types),
            edge_indptr: BlBuf::from_vec(edge_indptr),
            edge_targets: BlBuf::from_vec(edge_targets),
            edge_types: BlBuf::from_vec(edge_types),
        };
    }
}
