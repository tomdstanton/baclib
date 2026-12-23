//! Parallel template-aware quorum pseudoalignment (`bl_pseudoalign_quorum`)
//! and equivalence-class merging (`bl_equiv_classes_merge`).

use crate::hash::colors::ColorSetInterner;
use crate::seq::reads::intact_pair_orient;
use crate::soa::buf::{BlBuf, BlRaggedView, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;

pub const PAIR_MODE_INDEPENDENT: u8 = 0;
pub const PAIR_MODE_INTERSECT: u8 = 1;
pub const PAIR_MODE_POOL: u8 = 2;

#[repr(C)]
pub struct BlEquivClassesResult {
    pub num_colors: usize,
    pub n_classes: usize,
    pub n_queries: usize,
    pub n_mapped: usize,
    pub colors: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
    pub counts: BlBuf,
}

impl BlEquivClassesResult {
    pub(crate) const fn empty() -> Self {
        Self {
            num_colors: 0,
            n_classes: 0,
            n_queries: 0,
            n_mapped: 0,
            colors: BlBuf::empty::<i32>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            counts: BlBuf::empty::<f64>(),
        }
    }
}

struct WorkerEcBlock {
    interner: ColorSetInterner,
    counts: Vec<f64>,
    n_queries: usize,
    mapped: usize,
}

#[inline]
fn intersect_sorted_in_place(acc: &mut Vec<i32>, other: &[i32]) {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut w = 0usize;
    let na = acc.len();
    let nb = other.len();
    while i < na && j < nb {
        let a = unsafe { *acc.get_unchecked(i) };
        let b = unsafe { *other.get_unchecked(j) };
        if a == b {
            unsafe { *acc.get_unchecked_mut(w) = a };
            w += 1;
            i += 1;
            j += 1;
        } else if a < b {
            i += 1;
        } else {
            j += 1;
        }
    }
    acc.truncate(w);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn lookup_active_cids(
    q_slice: &[u64],
    uniq_h: &[u64],
    uniq_c: &[u32],
    cs_colors: &BlRaggedView,
    use_cap: bool,
    max_targets_per_seed: usize,
    raw_cids: &mut Vec<u32>,
    out_cids: &mut Vec<u32>,
) {
    raw_cids.clear();
    out_cids.clear();
    for &h in q_slice {
        if let Ok(pos) = uniq_h.binary_search(&h) {
            let cid = unsafe { *uniq_c.get_unchecked(pos) };
            let cs_sl = unsafe { cs_colors.record_slice::<i32>(cid as usize) };
            if !cs_sl.is_empty() {
                raw_cids.push(cid);
            }
        }
    }
    if raw_cids.is_empty() {
        return;
    }
    if use_cap {
        for &cid in raw_cids.iter() {
            if unsafe { cs_colors.record_slice::<i32>(cid as usize) }.len() <= max_targets_per_seed
            {
                out_cids.push(cid);
            }
        }
        if out_cids.is_empty() {
            out_cids.extend_from_slice(raw_cids);
        }
    } else {
        out_cids.extend_from_slice(raw_cids);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_quorum_winners(
    active_cids: &[u32],
    cs_colors: &BlRaggedView,
    num_colors: usize,
    strict: bool,
    min_fraction: f64,
    votes: &mut [u32],
    touched: &mut Vec<i32>,
    winners: &mut Vec<i32>,
) {
    winners.clear();
    let h_cnt = active_cids.len();
    if h_cnt == 0 {
        return;
    }
    let first_cid = active_cids[0];
    if active_cids.iter().all(|&c| c == first_cid) {
        winners.extend_from_slice(unsafe { cs_colors.record_slice::<i32>(first_cid as usize) });
        return;
    }
    if strict {
        let mut best_cid = first_cid;
        let mut best_len = unsafe { cs_colors.record_slice::<i32>(first_cid as usize) }.len();
        for &cid in &active_cids[1..] {
            let ln = unsafe { cs_colors.record_slice::<i32>(cid as usize) }.len();
            if ln < best_len {
                best_len = ln;
                best_cid = cid;
            }
        }
        winners.extend_from_slice(unsafe { cs_colors.record_slice::<i32>(best_cid as usize) });
        for &cid in active_cids {
            if cid == best_cid {
                continue;
            }
            let other = unsafe { cs_colors.record_slice::<i32>(cid as usize) };
            intersect_sorted_in_place(winners, other);
            if winners.is_empty() {
                break;
            }
        }
    } else {
        let req = if min_fraction <= 0.0 {
            1usize
        } else {
            ((min_fraction.clamp(0.0, 1.0) * (h_cnt as f64)).ceil() as usize).clamp(1, h_cnt)
        } as u32;
        touched.clear();
        for &cid in active_cids {
            let cs_sl = unsafe { cs_colors.record_slice::<i32>(cid as usize) };
            for &col in cs_sl {
                let cu = col as usize;
                if cu < num_colors {
                    let v = unsafe { votes.get_unchecked_mut(cu) };
                    if *v == 0 {
                        touched.push(col);
                    }
                    *v += 1;
                }
            }
        }
        for &col in touched.iter() {
            let cu = col as usize;
            let v = unsafe { *votes.get_unchecked(cu) };
            if v >= req {
                winners.push(col);
            }
            unsafe { *votes.get_unchecked_mut(cu) = 0 };
        }
        if winners.len() > 1 {
            winners.sort_unstable();
        }
    }
}

#[inline]
fn record_winners(interner: &mut ColorSetInterner, counts: &mut Vec<f64>, winners: &[i32]) -> bool {
    if winners.is_empty() {
        return false;
    }
    let ec_id = interner.intern_sorted(winners) as usize;
    if ec_id == counts.len() {
        counts.push(1.0);
    } else {
        counts[ec_id] += 1.0;
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pseudoalign_quorum(
    queries: BlRaggedView,
    uniq_hashes_ptr: *const u64,
    uniq_cids_ptr: *const u32,
    n_uniq: usize,
    cs_colors: BlRaggedView,
    num_colors: usize,
    min_fraction: f64,
    min_hits: usize,
    max_targets_per_seed: usize,
    dedup_queries: u8,
    read_infos_ptr: *const u32,
    pair_mode: u8,
    out: *mut BlEquivClassesResult,
) {
    if out.is_null() {
        return;
    }
    let nq = queries.n_records;
    let use_pairs = pair_mode != PAIR_MODE_INDEPENDENT && !read_infos_ptr.is_null();
    let infos: &[u32] = if use_pairs {
        unsafe { slice_or_empty(read_infos_ptr, nq) }
    } else {
        &[]
    };

    if nq == 0
        || n_uniq == 0
        || num_colors == 0
        || uniq_hashes_ptr.is_null()
        || uniq_cids_ptr.is_null()
    {
        let mut n_q_eff = 0usize;
        if use_pairs {
            let mut i = 0usize;
            while i < nq {
                i += if intact_pair_orient(infos, i).is_some() {
                    2
                } else {
                    1
                };
                n_q_eff += 1;
            }
        } else {
            n_q_eff = nq;
        }
        unsafe {
            *out = BlEquivClassesResult {
                num_colors,
                n_queries: n_q_eff,
                ..BlEquivClassesResult::empty()
            };
        }
        return;
    }

    let uniq_h = unsafe { slice_or_empty(uniq_hashes_ptr, n_uniq) };
    let uniq_c = unsafe { slice_or_empty(uniq_cids_ptr, n_uniq) };
    let eff_min_hits = min_hits.max(1);
    let use_cap = max_targets_per_seed > 0 && max_targets_per_seed < num_colors;
    let do_dedup = dedup_queries != 0;
    let strict = min_fraction >= 1.0;

    let blocks = parallel_map_chunks(nq, 64, |mut q_start, mut q_end| {
        if use_pairs {
            if q_start > 0 && intact_pair_orient(infos, q_start - 1).is_some() {
                q_start += 1;
            }
            if q_end < nq && q_end > q_start && intact_pair_orient(infos, q_end - 1).is_some() {
                q_end += 1;
            }
        }

        let mut q_buf: Vec<u64> = Vec::with_capacity(64);
        let mut raw_cids: Vec<u32> = Vec::with_capacity(64);
        let mut cids1: Vec<u32> = Vec::with_capacity(64);
        let mut cids2: Vec<u32> = Vec::with_capacity(64);
        let mut votes: Vec<u32> = vec![0u32; num_colors];
        let mut touched: Vec<i32> = Vec::with_capacity(64);
        let mut winners1: Vec<i32> = Vec::with_capacity(64);
        let mut winners2: Vec<i32> = Vec::with_capacity(64);
        let mut interner = ColorSetInterner::with_capacity(64);
        let mut counts: Vec<f64> = Vec::with_capacity(64);
        let mut local_queries = 0usize;
        let mut mapped = 0usize;

        let mut qi = q_start;
        while qi < q_end {
            local_queries += 1;
            if use_pairs && intact_pair_orient(infos, qi).is_some() {
                let raw1 = unsafe { queries.record_slice::<u64>(qi) };
                let raw2 = unsafe { queries.record_slice::<u64>(qi + 1) };
                qi += 2;
                if raw1.is_empty() && raw2.is_empty() {
                    continue;
                }
                if pair_mode == PAIR_MODE_POOL {
                    q_buf.clear();
                    q_buf.extend_from_slice(raw1);
                    q_buf.extend_from_slice(raw2);
                    if do_dedup && q_buf.len() > 1 {
                        q_buf.sort_unstable();
                        q_buf.dedup();
                    }
                    lookup_active_cids(
                        &q_buf,
                        uniq_h,
                        uniq_c,
                        &cs_colors,
                        use_cap,
                        max_targets_per_seed,
                        &mut raw_cids,
                        &mut cids1,
                    );
                    if cids1.len() < eff_min_hits {
                        continue;
                    }
                    eval_quorum_winners(
                        &cids1,
                        &cs_colors,
                        num_colors,
                        strict,
                        min_fraction,
                        &mut votes,
                        &mut touched,
                        &mut winners1,
                    );
                    if record_winners(&mut interner, &mut counts, &winners1) {
                        mapped += 1;
                    }
                } else {
                    let s1: &[u64] = if do_dedup && raw1.len() > 1 {
                        q_buf.clear();
                        q_buf.extend_from_slice(raw1);
                        q_buf.sort_unstable();
                        q_buf.dedup();
                        &q_buf
                    } else {
                        raw1
                    };
                    lookup_active_cids(
                        s1,
                        uniq_h,
                        uniq_c,
                        &cs_colors,
                        use_cap,
                        max_targets_per_seed,
                        &mut raw_cids,
                        &mut cids1,
                    );
                    let s2: &[u64] = if do_dedup && raw2.len() > 1 {
                        q_buf.clear();
                        q_buf.extend_from_slice(raw2);
                        q_buf.sort_unstable();
                        q_buf.dedup();
                        &q_buf
                    } else {
                        raw2
                    };
                    lookup_active_cids(
                        s2,
                        uniq_h,
                        uniq_c,
                        &cs_colors,
                        use_cap,
                        max_targets_per_seed,
                        &mut raw_cids,
                        &mut cids2,
                    );
                    let h1 = cids1.len();
                    let h2 = cids2.len();
                    if h1 + h2 < eff_min_hits {
                        continue;
                    }
                    if h1 > 0 && h2 == 0 {
                        eval_quorum_winners(
                            &cids1,
                            &cs_colors,
                            num_colors,
                            strict,
                            min_fraction,
                            &mut votes,
                            &mut touched,
                            &mut winners1,
                        );
                    } else if h2 > 0 && h1 == 0 {
                        eval_quorum_winners(
                            &cids2,
                            &cs_colors,
                            num_colors,
                            strict,
                            min_fraction,
                            &mut votes,
                            &mut touched,
                            &mut winners1,
                        );
                    } else {
                        eval_quorum_winners(
                            &cids1,
                            &cs_colors,
                            num_colors,
                            strict,
                            min_fraction,
                            &mut votes,
                            &mut touched,
                            &mut winners1,
                        );
                        eval_quorum_winners(
                            &cids2,
                            &cs_colors,
                            num_colors,
                            strict,
                            min_fraction,
                            &mut votes,
                            &mut touched,
                            &mut winners2,
                        );
                        intersect_sorted_in_place(&mut winners1, &winners2);
                    }
                    if record_winners(&mut interner, &mut counts, &winners1) {
                        mapped += 1;
                    }
                }
            } else {
                let raw_q = unsafe { queries.record_slice::<u64>(qi) };
                qi += 1;
                if raw_q.is_empty() {
                    continue;
                }
                let q_slice: &[u64] = if do_dedup && raw_q.len() > 1 {
                    q_buf.clear();
                    q_buf.extend_from_slice(raw_q);
                    q_buf.sort_unstable();
                    q_buf.dedup();
                    &q_buf
                } else {
                    raw_q
                };
                lookup_active_cids(
                    q_slice,
                    uniq_h,
                    uniq_c,
                    &cs_colors,
                    use_cap,
                    max_targets_per_seed,
                    &mut raw_cids,
                    &mut cids1,
                );
                if cids1.len() < eff_min_hits {
                    continue;
                }
                eval_quorum_winners(
                    &cids1,
                    &cs_colors,
                    num_colors,
                    strict,
                    min_fraction,
                    &mut votes,
                    &mut touched,
                    &mut winners1,
                );
                if record_winners(&mut interner, &mut counts, &winners1) {
                    mapped += 1;
                }
            }
        }

        WorkerEcBlock {
            interner,
            counts,
            n_queries: local_queries,
            mapped,
        }
    });

    let mut global_interner = ColorSetInterner::with_capacity(128);
    let mut global_counts: Vec<f64> = Vec::with_capacity(128);
    let mut total_queries = 0usize;
    let mut total_mapped = 0usize;
    for blk in blocks {
        total_queries += blk.n_queries;
        total_mapped += blk.mapped;
        for (i, &cnt) in blk.counts.iter().enumerate() {
            let sl = blk.interner.slice(i as u32);
            let ec_id = global_interner.intern_sorted(sl) as usize;
            if ec_id == global_counts.len() {
                global_counts.push(cnt);
            } else {
                global_counts[ec_id] += cnt;
            }
        }
    }

    let n_classes = global_interner.len();
    let (colors, offsets, lengths) = global_interner.into_parts();
    unsafe {
        *out = BlEquivClassesResult {
            num_colors,
            n_classes,
            n_queries: total_queries,
            n_mapped: total_mapped,
            colors: BlBuf::from_vec(colors),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
            counts: BlBuf::from_vec(global_counts),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_equiv_classes_merge(
    ecs: BlRaggedView,
    counts_ptr: *const f64,
    min_num_colors: usize,
    out: *mut BlEquivClassesResult,
) {
    if out.is_null() {
        return;
    }
    let n = ecs.n_records;
    if n == 0 || counts_ptr.is_null() {
        unsafe {
            *out = BlEquivClassesResult {
                num_colors: min_num_colors,
                ..BlEquivClassesResult::empty()
            };
        }
        return;
    }
    let counts = unsafe { slice_or_empty(counts_ptr, n) };
    let mut interner = ColorSetInterner::with_capacity(n.clamp(16, 1024));
    let mut merged_counts: Vec<f64> = Vec::with_capacity(n.clamp(16, 1024));
    let mut scratch: Vec<i32> = Vec::new();
    let mut max_col: i32 = -1;

    for (i, &cnt) in counts.iter().enumerate() {
        if cnt <= 0.0 || !cnt.is_finite() {
            continue;
        }
        let raw = unsafe { ecs.record_slice::<i32>(i) };
        let Some(ec_id) = interner.intern_raw_row(raw, &mut scratch, &mut max_col, true) else {
            continue;
        };
        let ec_u = ec_id as usize;
        if ec_u == merged_counts.len() {
            merged_counts.push(cnt);
        } else {
            merged_counts[ec_u] += cnt;
        }
    }

    let num_colors = if max_col >= 0 {
        min_num_colors.max((max_col as usize) + 1)
    } else {
        min_num_colors
    };
    let n_classes = interner.len();
    let (colors, offsets, lengths) = interner.into_parts();
    unsafe {
        *out = BlEquivClassesResult {
            num_colors,
            n_classes,
            n_queries: 0,
            n_mapped: 0,
            colors: BlBuf::from_vec(colors),
            offsets: BlBuf::from_vec(offsets),
            lengths: BlBuf::from_vec(lengths),
            counts: BlBuf::from_vec(merged_counts),
        };
    }
}
