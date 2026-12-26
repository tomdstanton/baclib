//! Modal 2-seed step HPC consensus and Union-Find homopolymer run-length expansion
//! for seed-space de Bruijn assembly (`bl_assemble_mdbg`).

use std::cmp::Ordering;

use crate::math::prng::splitmix64;
use crate::seq::assembly::Unitig;
use crate::seq::assembly::mdbg::{SolidTuple, TupleOcc};
use crate::soa::pool::parallel_map_init;

#[derive(Copy, Clone)]
struct StepSupport {
    ti: u32,
    r_step: u16,
    st_rev: u8,
    par_g: u8,
}

#[derive(Copy, Clone)]
struct OccSpan {
    hash: u64,
    h_off: usize,
    len: usize,
    rev: bool,
}

struct RootConsensus {
    hpc: Vec<u8>,
    run_sum: Vec<u64>,
    run_cnt: u32,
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

fn dsu_find_parity(parent: &mut [u32], parity: &mut [u8], mut x: u32) -> (u32, u8) {
    let mut root = x;
    let mut acc = 0u8;
    while parent[root as usize] != root {
        acc ^= parity[root as usize];
        root = parent[root as usize];
    }
    let mut cur_par = acc;
    while parent[x as usize] != root {
        let nxt = parent[x as usize];
        let old_p = parity[x as usize];
        parent[x as usize] = root;
        parity[x as usize] = cur_par;
        cur_par ^= old_p;
        x = nxt;
    }
    (root, acc)
}

fn dsu_union_parity(parent: &mut [u32], parity: &mut [u8], a: u32, b: u32, rel_diff: u8) {
    let (ra, pa) = dsu_find_parity(parent, parity, a);
    let (rb, pb) = dsu_find_parity(parent, parity, b);
    if ra != rb {
        if ra < rb {
            parent[rb as usize] = ra;
            parity[rb as usize] = pa ^ pb ^ rel_diff;
        } else {
            parent[ra as usize] = rb;
            parity[ra as usize] = pa ^ pb ^ rel_diff;
        }
    }
}

#[inline(always)]
fn oriented_byte(
    hpc_arena: &[u8],
    comp_lut: &[u8; 256],
    h_off: usize,
    len: usize,
    rev: bool,
    p: usize,
) -> u8 {
    if rev {
        comp_lut[hpc_arena[h_off + len - 1 - p] as usize]
    } else {
        hpc_arena[h_off + p]
    }
}

#[inline]
fn hash_oriented_span(
    hpc_arena: &[u8],
    comp_lut: &[u8; 256],
    h_off: usize,
    len: usize,
    rev: bool,
) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ (len as u64);
    for p in 0..len {
        let b = oriented_byte(hpc_arena, comp_lut, h_off, len, rev, p);
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    splitmix64(h)
}

#[inline]
fn eq_oriented_spans(hpc_arena: &[u8], comp_lut: &[u8; 256], a: OccSpan, b: OccSpan) -> bool {
    if a.len != b.len {
        return false;
    }
    for p in 0..a.len {
        if oriented_byte(hpc_arena, comp_lut, a.h_off, a.len, a.rev, p)
            != oriented_byte(hpc_arena, comp_lut, b.h_off, b.len, b.rev, p)
        {
            return false;
        }
    }
    true
}

#[inline]
fn cmp_oriented_spans(hpc_arena: &[u8], comp_lut: &[u8; 256], a: OccSpan, b: OccSpan) -> Ordering {
    let min_l = a.len.min(b.len);
    for p in 0..min_l {
        let ba = oriented_byte(hpc_arena, comp_lut, a.h_off, a.len, a.rev, p);
        let bb = oriented_byte(hpc_arena, comp_lut, b.h_off, b.len, b.rev, p);
        if ba != bb {
            return ba.cmp(&bb);
        }
    }
    a.len.cmp(&b.len)
}

#[allow(clippy::too_many_arguments)]
fn solve_root_consensus(
    supports: &[StepSupport],
    solid: &[SolidTuple],
    solid_occs: &[TupleOcc],
    hpc_arena: &[u8],
    run_arena: &[u16],
    seed_p: &[u32],
    comp_lut: &[u8; 256],
    k_m: usize,
    seed_k: usize,
    hpc: bool,
    spans: &mut Vec<OccSpan>,
) -> RootConsensus {
    spans.clear();
    let mut all_same = true;
    let mut first_h = 0u64;
    let mut first_len = 0usize;

    for &sup in supports {
        let t = &solid[sup.ti as usize];
        let r_step = sup.r_step as usize;
        let st_rev = sup.st_rev != 0;
        let par_g = sup.par_g != 0;
        for occ in &solid_occs[t.occ_start..t.occ_end] {
            let occ_vs_u_rev = (occ.is_rev != 0) ^ st_rev;
            let span_rev = occ_vs_u_rev ^ par_g;
            let r_raw = if !occ_vs_u_rev {
                r_step
            } else {
                (k_m - 2) - r_step
            };
            let so = occ.seed_off as usize;
            let rel_p = (seed_p[so + r_raw] - seed_p[so]) as usize;
            let span_len = (seed_p[so + r_raw + 1] - seed_p[so + r_raw]) as usize + seed_k;
            let h_off = occ.seg_off as usize + rel_p;
            let sh = hash_oriented_span(hpc_arena, comp_lut, h_off, span_len, span_rev);
            if spans.is_empty() {
                first_h = sh;
                first_len = span_len;
            } else if sh != first_h || span_len != first_len {
                all_same = false;
            }
            spans.push(OccSpan {
                hash: sh,
                h_off,
                len: span_len,
                rev: span_rev,
            });
        }
    }

    let winner = if all_same {
        spans[0]
    } else {
        spans.sort_unstable_by(|a, b| a.hash.cmp(&b.hash).then_with(|| a.len.cmp(&b.len)));
        let mut best = spans[0];
        let mut best_cnt = 0usize;
        let mut i = 0usize;
        while i < spans.len() {
            let mut j = i + 1;
            while j < spans.len() && spans[j].hash == spans[i].hash && spans[j].len == spans[i].len
            {
                j += 1;
            }
            if j - i == 1 || eq_oriented_spans(hpc_arena, comp_lut, spans[i], spans[j - 1]) {
                let cnt = j - i;
                if cnt > best_cnt
                    || (cnt == best_cnt
                        && cmp_oriented_spans(hpc_arena, comp_lut, spans[i], best)
                            == Ordering::Less)
                {
                    best = spans[i];
                    best_cnt = cnt;
                }
            } else {
                // Rare 64-bit hash collision inside same length bucket: count exact sub-groups
                for a_idx in i..j {
                    let cand = spans[a_idx];
                    if (i..a_idx).any(|p| eq_oriented_spans(hpc_arena, comp_lut, spans[p], cand)) {
                        continue;
                    }
                    let cnt = (a_idx..j)
                        .filter(|&q| eq_oriented_spans(hpc_arena, comp_lut, cand, spans[q]))
                        .count();
                    if cnt > best_cnt
                        || (cnt == best_cnt
                            && cmp_oriented_spans(hpc_arena, comp_lut, cand, best)
                                == Ordering::Less)
                    {
                        best = cand;
                        best_cnt = cnt;
                    }
                }
            }
            i = j;
        }
        best
    };

    let mut modal_hpc = Vec::<u8>::with_capacity(winner.len);
    for p in 0..winner.len {
        modal_hpc.push(oriented_byte(
            hpc_arena,
            comp_lut,
            winner.h_off,
            winner.len,
            winner.rev,
            p,
        ));
    }

    if !hpc {
        return RootConsensus {
            hpc: modal_hpc,
            run_sum: Vec::new(),
            run_cnt: 0,
        };
    }

    let mut run_sum = vec![0u64; winner.len];
    let mut run_cnt = 0u32;
    for &sp in spans.iter() {
        if sp.hash != winner.hash || sp.len != winner.len {
            continue;
        }
        if !all_same && !eq_oriented_spans(hpc_arena, comp_lut, sp, winner) {
            continue;
        }
        run_cnt = run_cnt.saturating_add(1);
        if !sp.rev {
            for (p, slot) in run_sum.iter_mut().enumerate() {
                *slot = slot.saturating_add(u64::from(run_arena[sp.h_off + p]));
            }
        } else {
            for (p, slot) in run_sum.iter_mut().enumerate() {
                *slot = slot.saturating_add(u64::from(run_arena[sp.h_off + winner.len - 1 - p]));
            }
        }
    }

    RootConsensus {
        hpc: modal_hpc,
        run_sum,
        run_cnt,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spell_mdbg_unitigs(
    kept_chains: &[Vec<u32>],
    raw_links: &[(usize, u8, usize, u8)],
    solid: &[SolidTuple],
    solid_occs: &[TupleOcc],
    hpc_arena: &[u8],
    run_arena: &[u16],
    seed_p: &[u32],
    comp_lut: &[u8; 256],
    k_m: usize,
    seed_k: usize,
    canonical: bool,
    hpc: bool,
) -> (Vec<Unitig>, Vec<(usize, u8, usize, u8, u32)>) {
    let n_u = kept_chains.len();
    let mut step_off = Vec::<usize>::with_capacity(n_u);
    let mut step_len_u = Vec::<usize>::with_capacity(n_u);
    let mut total_steps = 0usize;
    for ch in kept_chains {
        step_off.push(total_steps);
        let s_u = ch.len() + k_m - 2;
        step_len_u.push(s_u);
        total_steps += s_u;
    }

    let mut s_parent: Vec<u32> = (0..total_steps as u32).collect();
    let mut s_parity = vec![0u8; total_steps];
    let ov_steps = k_m - 2;
    if ov_steps > 0 {
        for &(u, sr, v, tr) in raw_links {
            let su = step_len_u[u];
            let sv = step_len_u[v];
            for t in 0..ov_steps {
                let (gu, ru) = if sr == 0 {
                    (step_off[u] + su - ov_steps + t, 0u8)
                } else {
                    (step_off[u] + (ov_steps - 1 - t), 1u8)
                };
                let (gv, rv) = if tr == 0 {
                    (step_off[v] + t, 0u8)
                } else {
                    (step_off[v] + sv - 1 - t, 1u8)
                };
                dsu_union_parity(&mut s_parent, &mut s_parity, gu as u32, gv as u32, ru ^ rv);
            }
        }
    }

    let mut roots = vec![0u32; total_steps];
    let mut parities = vec![0u8; total_steps];
    let mut root_to_active = vec![u32::MAX; total_steps];
    let mut n_active = 0usize;
    for g in 0..total_steps {
        let (r, p) = dsu_find_parity(&mut s_parent, &mut s_parity, g as u32);
        roots[g] = r;
        parities[g] = p;
        if r as usize == g {
            root_to_active[g] = n_active as u32;
            n_active += 1;
        }
    }

    // Build CSR of StepSupport grouped by active step root
    let mut csr_counts = vec![0u32; n_active];
    for (u, ch) in kept_chains.iter().enumerate() {
        for c_step in 0..ch.len() {
            for r_step in 0..(k_m - 1) {
                let g = step_off[u] + c_step + r_step;
                let aid = root_to_active[roots[g] as usize] as usize;
                csr_counts[aid] += 1;
            }
        }
    }
    let mut csr_offs = Vec::<usize>::with_capacity(n_active + 1);
    let mut total_sup = 0usize;
    for &c in &csr_counts {
        csr_offs.push(total_sup);
        total_sup += c as usize;
    }
    csr_offs.push(total_sup);
    let mut csr_cursor = csr_offs[..n_active].to_vec();
    let mut csr_items = vec![
        StepSupport {
            ti: 0,
            r_step: 0,
            st_rev: 0,
            par_g: 0,
        };
        total_sup
    ];
    for (u, ch) in kept_chains.iter().enumerate() {
        for (c_step, &st) in ch.iter().enumerate() {
            let ti = if canonical { st >> 1 } else { st };
            let st_rev = u8::from(canonical && (st & 1) != 0);
            for r_step in 0..(k_m - 1) {
                let g = step_off[u] + c_step + r_step;
                let aid = root_to_active[roots[g] as usize] as usize;
                let pos = csr_cursor[aid];
                csr_cursor[aid] = pos + 1;
                csr_items[pos] = StepSupport {
                    ti,
                    r_step: r_step as u16,
                    st_rev,
                    par_g: parities[g],
                };
            }
        }
    }

    let csr_offs_ref = &csr_offs;
    let csr_items_ref = &csr_items;
    let active_cons = parallel_map_init(n_active, Vec::<OccSpan>::new, |spans, aid| {
        solve_root_consensus(
            &csr_items_ref[csr_offs_ref[aid]..csr_offs_ref[aid + 1]],
            solid,
            solid_occs,
            hpc_arena,
            run_arena,
            seed_p,
            comp_lut,
            k_m,
            seed_k,
            hpc,
            spans,
        )
    });

    // Stitch HPC unitigs and exact HPC link overlaps
    let mut hpc_unitigs = Vec::<Vec<u8>>::with_capacity(n_u);
    let mut u_kc = Vec::<u64>::with_capacity(n_u);
    let mut u_span = Vec::<usize>::with_capacity(n_u);
    let mut u_cid = Vec::<u32>::with_capacity(n_u);
    for (u, ch) in kept_chains.iter().enumerate() {
        let first_ti = if canonical {
            (ch[0] >> 1) as usize
        } else {
            ch[0] as usize
        };
        let mut kc = 0u64;
        for &st in ch {
            let ti = if canonical {
                (st >> 1) as usize
            } else {
                st as usize
            };
            kc = kc.saturating_add(u64::from(solid[ti].count));
        }
        let s_u = step_len_u[u];
        let mut hseq = Vec::<u8>::new();
        for q in 0..s_u {
            let g = step_off[u] + q;
            let aid = root_to_active[roots[g] as usize] as usize;
            let par = parities[g] != 0;
            let src = &active_cons[aid].hpc;
            let slen = src.len();
            let start_p = if q == 0 { 0 } else { seed_k.min(slen) };
            if !par {
                hseq.extend_from_slice(&src[start_p..]);
            } else {
                for p in start_p..slen {
                    hseq.push(comp_lut[src[slen - 1 - p] as usize]);
                }
            }
        }
        hpc_unitigs.push(hseq);
        u_kc.push(kc);
        u_span.push(ch.len());
        u_cid.push(solid[first_ti].color_id);
    }

    let mut hpc_links = Vec::<(usize, u8, usize, u8, u32)>::with_capacity(raw_links.len());
    for &(u, sr, v, tr) in raw_links {
        let mut ov_hpc = seed_k;
        let sv = step_len_u[v];
        for t in 0..ov_steps {
            let gv = if tr == 0 {
                step_off[v] + t
            } else {
                step_off[v] + sv - 1 - t
            };
            let aid = root_to_active[roots[gv] as usize] as usize;
            ov_hpc += active_cons[aid].hpc.len().saturating_sub(seed_k);
        }
        let ov_clamped = ov_hpc.min(hpc_unitigs[u].len()).min(hpc_unitigs[v].len()) as u32;
        hpc_links.push((u, sr, v, tr, ov_clamped));
    }

    if !hpc {
        let out_u = hpc_unitigs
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
        return (out_u, hpc_links);
    }

    // Project modal step run-length sums onto HPC unitigs and unify across link overlaps
    let mut u_off = Vec::<usize>::with_capacity(n_u);
    let mut total_hpc = 0usize;
    for hseq in &hpc_unitigs {
        u_off.push(total_hpc);
        total_hpc += hseq.len();
    }
    let mut run_sum = vec![0u64; total_hpc];
    let mut run_cnt = vec![0u32; total_hpc];
    for u in 0..n_u {
        let s_u = step_len_u[u];
        let mut pos = 0usize;
        for q in 0..s_u {
            let g = step_off[u] + q;
            let aid = root_to_active[roots[g] as usize] as usize;
            let par = parities[g] != 0;
            let rsum = &active_cons[aid].run_sum;
            let rcnt = active_cons[aid].run_cnt;
            let slen = rsum.len();
            let base = u_off[u] + pos;
            for p in 0..slen {
                let v_sum = if par { rsum[slen - 1 - p] } else { rsum[p] };
                run_sum[base + p] = run_sum[base + p].saturating_add(v_sum);
                run_cnt[base + p] = run_cnt[base + p].saturating_add(rcnt);
            }
            pos += slen.saturating_sub(seed_k);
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
}
