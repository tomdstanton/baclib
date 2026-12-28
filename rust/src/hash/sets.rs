//! Sorted `u64` set Jaccard/Mash/containment metrics and inverted-index pair filtering.

use crate::soa::buf::{BlBuf, BlPairsResult, BlRaggedView, slice_mut_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map_chunks};
use crate::soa::sort::{find_sorted_ranges_u64_into, radix_sort_u64_into};

#[inline(always)]
pub(crate) fn sorted_u64_intersection_count(a: &[u64], b: &[u64]) -> usize {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut shared = 0usize;
    let na = a.len();
    let nb = b.len();
    while i < na && j < nb {
        let ha = unsafe { *a.get_unchecked(i) };
        let hb = unsafe { *b.get_unchecked(j) };
        if ha == hb {
            shared += 1;
            i += 1;
            j += 1;
        } else if ha < hb {
            i += 1;
        } else {
            j += 1;
        }
    }
    shared
}

#[inline(always)]
fn mash_distance_from_jaccard(jac: f64, inv_k: f64) -> f64 {
    if jac <= 0.0 {
        return 1.0;
    }
    if jac >= 1.0 {
        return 0.0;
    }
    let dist = -((2.0 * jac) / (1.0 + jac)).ln() * inv_k;
    dist.clamp(0.0, 1.0)
}

#[inline(always)]
fn eval_pair_similarity(inter: usize, ql: usize, tl: usize, inv_k: f64, metric: i32) -> f64 {
    if ql == 0 || tl == 0 || inter == 0 {
        return 0.0;
    }
    match metric {
        5 => (inter as f64) / (ql as f64), // ASYMMETRIC_CONTAINMENT
        2 => (inter as f64) / (ql.max(tl) as f64), // MIN_CONTAINMENT
        3 => (inter as f64) / (ql.min(tl) as f64), // MAX_CONTAINMENT
        1 => {
            let union = ql + tl - inter;
            if union > 0 {
                (inter as f64) / (union as f64)
            } else {
                0.0
            }
        }
        _ => {
            let union = ql + tl - inter;
            let jac = if union > 0 {
                (inter as f64) / (union as f64)
            } else {
                0.0
            };
            1.0 - mash_distance_from_jaccard(jac, inv_k)
        }
    }
}

#[inline(always)]
fn eval_pair_metric(inter: usize, ql: usize, tl: usize, inv_k: f64, metric: i32) -> f64 {
    if metric == 4 {
        if ql == 0 || tl == 0 || inter == 0 {
            return 1.0;
        }
        let union = ql + tl - inter;
        let jac = if union > 0 {
            (inter as f64) / (union as f64)
        } else {
            0.0
        };
        return mash_distance_from_jaccard(jac, inv_k);
    }
    eval_pair_similarity(inter, ql, tl, inv_k, metric)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_u64_sets_metrics_matrix(
    queries: BlRaggedView,
    targets: BlRaggedView,
    k: usize,
    metric_id: i32,
    out_ptr: *mut f64,
) {
    let nq = queries.n_records;
    let nt = targets.n_records;
    if nq == 0 || nt == 0 || out_ptr.is_null() {
        return;
    }
    let out = unsafe { slice_mut_or_empty(out_ptr, nq * nt) };
    let default_val = if metric_id == 4 { 1.0 } else { 0.0 };
    out.fill(default_val);
    let p_out = SendMutPtr(out.as_mut_ptr());
    let inv_k = 1.0 / (k.max(1) as f64);

    parallel_for(nq, 1, |is, ie| {
        for i in is..ie {
            let q_sl = unsafe { queries.record_slice::<u64>(i) };
            let ql = q_sl.len();
            if ql == 0 {
                continue;
            }
            let row_base = i * nt;
            for j in 0..nt {
                let t_sl = unsafe { targets.record_slice::<u64>(j) };
                let tl = t_sl.len();
                if tl == 0 {
                    continue;
                }
                let inter = sorted_u64_intersection_count(q_sl, t_sl);
                if inter > 0 {
                    unsafe {
                        *p_out.ptr().add(row_base + j) =
                            eval_pair_metric(inter, ql, tl, inv_k, metric_id);
                    }
                }
            }
        }
    });
}

#[derive(Default)]
struct PairBlock {
    u: Vec<u32>,
    v: Vec<u32>,
    s: Vec<f64>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_u64_sets_filter_pairs(
    queries: BlRaggedView,
    targets: BlRaggedView,
    k: usize,
    metric_id: i32,
    min_similarity: f64,
    min_shared: usize,
    upper_triangle_flag: u8,
    out: *mut BlPairsResult,
) {
    if out.is_null() {
        return;
    }
    let nq = queries.n_records;
    let nt = targets.n_records;
    if nq == 0 || nt == 0 || metric_id == 4 {
        unsafe {
            *out = BlPairsResult::empty::<u32, f64>();
        }
        return;
    }
    let q_hashes = unsafe { queries.data_slice::<u64>() };
    let q_offsets = unsafe { queries.offsets_slice() };
    let q_lengths = unsafe { queries.lengths_slice() };
    let t_hashes = unsafe { targets.data_slice::<u64>() };
    let t_offsets = unsafe { targets.offsets_slice() };
    let t_lengths = unsafe { targets.lengths_slice() };

    let mut q_contig = true;
    let q_base = q_offsets[0].max(0) as usize;
    let mut q_tot = 0usize;
    for i in 0..nq {
        let s = q_offsets[i].max(0) as usize;
        let ln = q_lengths[i].max(0) as usize;
        let act = ln.min(q_hashes.len().saturating_sub(s));
        if s != q_base + q_tot || act != ln {
            q_contig = false;
        }
        q_tot += act;
    }

    let mut t_contig = true;
    let t_base = t_offsets[0].max(0) as usize;
    let mut t_tot = 0usize;
    for j in 0..nt {
        let s = t_offsets[j].max(0) as usize;
        let ln = t_lengths[j].max(0) as usize;
        let act = ln.min(t_hashes.len().saturating_sub(s));
        if s != t_base + t_tot || act != ln {
            t_contig = false;
        }
        t_tot += act;
    }

    if q_tot == 0 || t_tot == 0 {
        unsafe {
            *out = BlPairsResult::empty::<u32, f64>();
        }
        return;
    }

    let mut t_packed = Vec::new();
    let mut t_seq_idx = Vec::with_capacity(t_tot);
    let t_act_h: &[u64] = if t_contig {
        for (ti, &ln_i) in t_lengths.iter().enumerate() {
            let ln = ln_i.max(0) as usize;
            t_seq_idx.resize(t_seq_idx.len() + ln, ti as u32);
        }
        &t_hashes[t_base..t_base + t_tot]
    } else {
        t_packed.reserve(t_tot);
        for ti in 0..nt {
            let sl = unsafe { targets.record_slice::<u64>(ti) };
            t_packed.extend_from_slice(sl);
            t_seq_idx.resize(t_seq_idx.len() + sl.len(), ti as u32);
        }
        &t_packed
    };

    let mut sorted_th = vec![0u64; t_tot];
    let mut sorted_ts = vec![0u32; t_tot];
    unsafe {
        radix_sort_u64_into(
            t_act_h,
            &t_seq_idx,
            &[],
            &mut sorted_th,
            &mut sorted_ts,
            &mut [],
        );
    }

    let mut q_packed = Vec::new();
    let mut q_comp_offs = Vec::new();
    let q_act_h: &[u64] = if q_contig {
        &q_hashes[q_base..q_base + q_tot]
    } else {
        q_packed.reserve(q_tot);
        q_comp_offs.reserve(nq + 1);
        q_comp_offs.push(0usize);
        for qi in 0..nq {
            let sl = unsafe { queries.record_slice::<u64>(qi) };
            q_packed.extend_from_slice(sl);
            q_comp_offs.push(q_packed.len());
        }
        &q_packed
    };

    let mut match_starts = vec![0u32; q_tot];
    let mut match_ends = vec![0u32; q_tot];
    find_sorted_ranges_u64_into(q_act_h, &sorted_th, &mut match_starts, &mut match_ends);

    let inv_k = 1.0 / (k.max(1) as f64);
    let eff_shared = min_shared.max(1);
    let upper = upper_triangle_flag != 0;

    let raw_blocks = parallel_map_chunks(nq, 8, |u_start, u_end| {
        let mut pb = PairBlock::default();
        let mut tgt_hits: Vec<u32> = Vec::new();

        for u in u_start..u_end {
            let (su, eu) = if q_contig {
                let s = (q_offsets[u].max(0) as usize) - q_base;
                let l = q_lengths[u].max(0) as usize;
                (s, s + l)
            } else {
                (q_comp_offs[u], q_comp_offs[u + 1])
            };
            let lu = eu - su;
            if lu < eff_shared {
                continue;
            }
            tgt_hits.clear();
            for idx in su..eu {
                let ms = match_starts[idx] as usize;
                let me = match_ends[idx] as usize;
                if upper {
                    for &v_id in &sorted_ts[ms..me] {
                        if (v_id as usize) > u {
                            tgt_hits.push(v_id);
                        }
                    }
                } else {
                    tgt_hits.extend_from_slice(&sorted_ts[ms..me]);
                }
            }
            if tgt_hits.len() < eff_shared {
                continue;
            }
            tgt_hits.sort_unstable();
            let mut rs = 0usize;
            let nh = tgt_hits.len();
            while rs < nh {
                let v = tgt_hits[rs] as usize;
                let mut re = rs + 1;
                while re < nh && (tgt_hits[re] as usize) == v {
                    re += 1;
                }
                let inter = re - rs;
                rs = re;
                if inter < eff_shared {
                    continue;
                }
                let lv = unsafe { targets.record_slice::<u64>(v) }.len();
                if lv == 0 {
                    continue;
                }
                let sim = eval_pair_similarity(inter, lu, lv, inv_k, metric_id).min(1.0);
                if sim >= min_similarity {
                    pb.u.push(u as u32);
                    pb.v.push(v as u32);
                    pb.s.push(sim);
                }
            }
        }
        pb
    });

    let total_pairs: usize = raw_blocks.iter().map(|b| b.u.len()).sum();
    if total_pairs == 0 {
        unsafe {
            *out = BlPairsResult::empty::<u32, f64>();
        }
        return;
    }

    let mut out_u = Vec::with_capacity(total_pairs);
    let mut out_v = Vec::with_capacity(total_pairs);
    let mut out_s = Vec::with_capacity(total_pairs);
    for b in raw_blocks {
        out_u.extend_from_slice(&b.u);
        out_v.extend_from_slice(&b.v);
        out_s.extend_from_slice(&b.s);
    }
    unsafe {
        *out = BlPairsResult {
            n_pairs: total_pairs,
            first: BlBuf::from_vec(out_u),
            second: BlBuf::from_vec(out_v),
            values: BlBuf::from_vec(out_s),
        };
    }
}
