//! Equivalence-class pseudoalignment (`BlEquivClassesResult`, `bl_equiv_classes_*`).

use crate::hash::index::{
    BlU64IndexResult, FNV_OFFSET_BASIS, FNV_PRIME, u64_index_build_core, u64_index_lookup_core,
};
use crate::hash::multiset::ragged_u64_span;
use crate::math::prng::splitmix64;
use crate::math::sparse::{BlCsrResult, CsrOut};
use crate::soa::buf::{BlBuf, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::parallel_fold_reduce;
use crate::soa::sort::radix_sort_u64_into;

#[repr(C)]
pub struct BlEquivClassesResult {
    pub index: BlU64IndexResult,
    pub csr: BlCsrResult,
    pub class_counts: BlBuf,
}

#[inline(always)]
fn hash_i32_slice(slice: &[i32]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    for &v in slice {
        h = (h ^ u64::from(v as u32)).wrapping_mul(FNV_PRIME);
    }
    splitmix64(h ^ (slice.len() as u64))
}

#[inline(always)]
fn ec_row_slice<'a>(ec_ip: &[i32], ec_ix: &'a [i32], c: usize) -> &'a [i32] {
    let s = ec_ip[c].max(0) as usize;
    let e = ec_ip[c + 1].max(0) as usize;
    if s < e && e <= ec_ix.len() {
        &ec_ix[s..e]
    } else {
        &[]
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_equiv_classes_build(
    hashes_ptr: *const u64,
    hashes_len: usize,
    offsets_ptr: *const i32,
    lengths_ptr: *const i32,
    n_targets: usize,
    target_weights_ptr: *const f64,
    has_weights: u8,
    out: *mut BlEquivClassesResult,
) {
    if out.is_null() {
        return;
    }
    let hashes = unsafe { slice_or_empty(hashes_ptr, hashes_len) };
    let offsets = unsafe { slice_or_empty(offsets_ptr, n_targets) };
    let lengths = unsafe { slice_or_empty(lengths_ptr, n_targets) };
    let weights = if has_weights != 0 && !target_weights_ptr.is_null() {
        Some(unsafe { slice_or_empty(target_weights_ptr, n_targets) })
    } else {
        None
    };

    let mut tot_pairs = 0usize;
    for t in 0..n_targets {
        tot_pairs += ragged_u64_span(hashes, offsets, lengths, t).len();
    }
    if n_targets == 0 || tot_pairs == 0 {
        unsafe {
            *out = BlEquivClassesResult {
                index: BlU64IndexResult::empty(),
                csr: BlCsrResult::from_out(
                    0,
                    n_targets,
                    CsrOut {
                        indptr: vec![0i32; 1],
                        indices: Vec::new(),
                        values: Vec::new(),
                    },
                ),
                class_counts: BlBuf::empty::<u32>(),
            };
        }
        return;
    }

    let mut raw_h = Vec::with_capacity(tot_pairs);
    let mut raw_t = Vec::with_capacity(tot_pairs);
    for t in 0..n_targets {
        for &h in ragged_u64_span(hashes, offsets, lengths, t) {
            raw_h.push(h);
            raw_t.push(t as u32);
        }
    }

    let mut sorted_h = vec![0u64; tot_pairs];
    let mut sorted_t = vec![0u32; tot_pairs];
    unsafe {
        radix_sort_u64_into(&raw_h, &raw_t, &[], &mut sorted_h, &mut sorted_t, &mut []);
    }

    let mut uniq_h: Vec<u64> = Vec::with_capacity(tot_pairs / 2 + 16);
    let mut uniq_ec: Vec<u32> = Vec::with_capacity(tot_pairs / 2 + 16);

    let mut ec_indptr: Vec<i32> = vec![0];
    let mut ec_indices: Vec<i32> = Vec::new();
    let mut ec_values: Vec<f64> = Vec::new();
    let mut class_counts: Vec<u32> = Vec::new();

    let mut map_cap = 256usize;
    let mut map_slots = vec![-1i32; map_cap];
    let mut map_hashes: Vec<u64> = Vec::new();
    let mut cur_targets: Vec<i32> = Vec::with_capacity(32);

    let mut i = 0usize;
    while i < tot_pairs {
        let h_val = sorted_h[i];
        cur_targets.clear();
        while i < tot_pairs && sorted_h[i] == h_val {
            let tid = sorted_t[i] as i32;
            if cur_targets.last().copied() != Some(tid) {
                cur_targets.push(tid);
            }
            i += 1;
        }
        if cur_targets.len() > 1 && !cur_targets.is_sorted() {
            cur_targets.sort_unstable();
            cur_targets.dedup();
        }

        let set_hash = hash_i32_slice(&cur_targets);
        if (map_hashes.len() + 1) * 2 >= map_cap {
            map_cap <<= 1;
            map_slots.clear();
            map_slots.resize(map_cap, -1);
            let m = map_cap - 1;
            for (ec_id, &sh) in map_hashes.iter().enumerate() {
                let mut sl = (sh as usize) & m;
                while map_slots[sl] >= 0 {
                    sl = (sl + 1) & m;
                }
                map_slots[sl] = ec_id as i32;
            }
        }

        let mask = map_cap - 1;
        let mut sl = (set_hash as usize) & mask;
        let ec_id = loop {
            let cand = map_slots[sl];
            if cand < 0 {
                let new_id = class_counts.len() as u32;
                map_slots[sl] = new_id as i32;
                map_hashes.push(set_hash);
                class_counts.push(1);
                for &tid in &cur_targets {
                    ec_indices.push(tid);
                    let w = if let Some(ws) = weights {
                        ws[tid as usize]
                    } else {
                        1.0
                    };
                    ec_values.push(w);
                }
                ec_indptr.push(ec_indices.len() as i32);
                break new_id;
            }
            let cid = cand as usize;
            if map_hashes[cid] == set_hash {
                let cs = ec_indptr[cid] as usize;
                let ce = ec_indptr[cid + 1] as usize;
                if &ec_indices[cs..ce] == cur_targets.as_slice() {
                    class_counts[cid] += 1;
                    break cid as u32;
                }
            }
            sl = (sl + 1) & mask;
        };

        uniq_h.push(h_val);
        uniq_ec.push(ec_id);
    }

    let (idx_k, idx_v, idx_slots) = u64_index_build_core(&uniq_h, &uniq_ec);
    let n_ent = idx_k.len();
    let n_classes = class_counts.len();
    unsafe {
        *out = BlEquivClassesResult {
            index: BlU64IndexResult {
                n_entries: n_ent,
                keys: BlBuf::from_vec(idx_k),
                values: BlBuf::from_vec(idx_v),
                slots: BlBuf::from_vec(idx_slots),
            },
            csr: BlCsrResult::from_out(
                n_classes,
                n_targets,
                CsrOut {
                    indptr: ec_indptr,
                    indices: ec_indices,
                    values: ec_values,
                },
            ),
            class_counts: BlBuf::from_vec(class_counts),
        };
    }
}

struct ReadCountAcc {
    ec: Vec<f64>,
    th: Vec<f64>,
    mapped: usize,
    matched_ecs: Vec<u32>,
    buf_a: Vec<i32>,
    buf_b: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_equiv_classes_count_reads(
    idx_keys_ptr: *const u64,
    idx_vals_ptr: *const u32,
    n_entries: usize,
    idx_slots_ptr: *const i32,
    slots_len: usize,
    ec_ip_ptr: *const i32,
    ec_ix_ptr: *const i32,
    n_classes: usize,
    n_targets: usize,
    q_hashes_ptr: *const u64,
    q_hashes_len: usize,
    q_offsets_ptr: *const i32,
    q_lengths_ptr: *const i32,
    n_queries: usize,
    intersect: u8,
    min_hits: usize,
    out_ec_counts_ptr: *mut f64,
    out_target_hits_ptr: *mut f64,
) -> usize {
    if n_classes == 0
        || n_queries == 0
        || n_entries == 0
        || slots_len == 0
        || ec_ip_ptr.is_null()
        || out_ec_counts_ptr.is_null()
    {
        return 0;
    }
    let idx_keys = unsafe { slice_or_empty(idx_keys_ptr, n_entries) };
    let idx_vals = unsafe { slice_or_empty(idx_vals_ptr, n_entries) };
    let idx_slots = unsafe { slice_or_empty(idx_slots_ptr, slots_len) };
    let ec_ip = unsafe { slice_or_empty(ec_ip_ptr, n_classes + 1) };
    let ec_nnz = ec_ip[n_classes].max(0) as usize;
    let ec_ix = unsafe { slice_or_empty(ec_ix_ptr, ec_nnz) };
    let q_hashes = unsafe { slice_or_empty(q_hashes_ptr, q_hashes_len) };
    let q_offs = unsafe { slice_or_empty(q_offsets_ptr, n_queries) };
    let q_lens = unsafe { slice_or_empty(q_lengths_ptr, n_queries) };
    let want_th = !out_target_hits_ptr.is_null() && n_targets > 0;
    let th_len = if want_th { n_targets } else { 0 };

    let mut rev_cap = 16usize;
    while rev_cap < n_classes.saturating_mul(2) {
        rev_cap <<= 1;
    }
    let rev_mask = rev_cap - 1;
    let mut rev_slots = vec![-1i32; rev_cap];
    let mut rev_hashes = vec![0u64; n_classes];
    for c in 0..n_classes {
        let sh = hash_i32_slice(ec_row_slice(ec_ip, ec_ix, c));
        rev_hashes[c] = sh;
        let mut sl = (sh as usize) & rev_mask;
        while rev_slots[sl] >= 0 {
            sl = (sl + 1) & rev_mask;
        }
        rev_slots[sl] = c as i32;
    }

    let do_intersect = intersect != 0;
    let req_hits = min_hits.max(1);

    let final_acc = parallel_fold_reduce(
        n_queries,
        64,
        || ReadCountAcc {
            ec: vec![0.0f64; n_classes],
            th: vec![0.0f64; th_len],
            mapped: 0,
            matched_ecs: Vec::with_capacity(64),
            buf_a: Vec::with_capacity(32),
            buf_b: Vec::with_capacity(32),
        },
        |acc, qs, qe| {
            for q in qs..qe {
                let q_sl = ragged_u64_span(q_hashes, q_offs, q_lens, q);
                if q_sl.is_empty() {
                    continue;
                }
                acc.matched_ecs.clear();
                let mut raw_hits = 0usize;
                for &qh in q_sl {
                    let found = u64_index_lookup_core(idx_keys, idx_vals, idx_slots, qh, -1);
                    if (0..n_classes as i64).contains(&found) {
                        raw_hits += 1;
                        let ec_u = found as u32;
                        if acc.matched_ecs.last().copied() != Some(ec_u) {
                            acc.matched_ecs.push(ec_u);
                        }
                    }
                }
                if raw_hits < req_hits || acc.matched_ecs.is_empty() {
                    continue;
                }
                if acc.matched_ecs.len() == 1 {
                    let c = acc.matched_ecs[0] as usize;
                    acc.ec[c] += 1.0;
                    if want_th {
                        for &tid in ec_row_slice(ec_ip, ec_ix, c) {
                            if (tid as usize) < n_targets {
                                acc.th[tid as usize] += 1.0;
                            }
                        }
                    }
                    acc.mapped += 1;
                    continue;
                }

                if !do_intersect {
                    let w = 1.0 / (acc.matched_ecs.len() as f64);
                    for &ec_u in &acc.matched_ecs {
                        acc.ec[ec_u as usize] += w;
                    }
                    if want_th {
                        acc.buf_a.clear();
                        for &ec_u in &acc.matched_ecs {
                            acc.buf_a
                                .extend_from_slice(ec_row_slice(ec_ip, ec_ix, ec_u as usize));
                        }
                        acc.buf_a.sort_unstable();
                        acc.buf_a.dedup();
                        for &tid in &acc.buf_a {
                            if (tid as usize) < n_targets {
                                acc.th[tid as usize] += 1.0;
                            }
                        }
                    }
                    acc.mapped += 1;
                    continue;
                }

                acc.matched_ecs.sort_unstable();
                acc.matched_ecs.dedup();
                if acc.matched_ecs.len() == 1 {
                    let c = acc.matched_ecs[0] as usize;
                    acc.ec[c] += 1.0;
                    if want_th {
                        for &tid in ec_row_slice(ec_ip, ec_ix, c) {
                            if (tid as usize) < n_targets {
                                acc.th[tid as usize] += 1.0;
                            }
                        }
                    }
                    acc.mapped += 1;
                    continue;
                }

                let mut min_pos = 0usize;
                let mut min_len = usize::MAX;
                for (k_i, &ec_u) in acc.matched_ecs.iter().enumerate() {
                    let clen = ec_row_slice(ec_ip, ec_ix, ec_u as usize).len();
                    if clen < min_len {
                        min_len = clen;
                        min_pos = k_i;
                    }
                }
                let c0 = acc.matched_ecs[min_pos] as usize;
                acc.buf_a.clear();
                acc.buf_a.extend_from_slice(ec_row_slice(ec_ip, ec_ix, c0));

                for (k_i, &ec_u) in acc.matched_ecs.iter().enumerate() {
                    if k_i == min_pos || acc.buf_a.is_empty() {
                        continue;
                    }
                    let other = ec_row_slice(ec_ip, ec_ix, ec_u as usize);
                    acc.buf_b.clear();
                    let mut ia = 0usize;
                    let mut ib = 0usize;
                    while ia < acc.buf_a.len() && ib < other.len() {
                        let va = acc.buf_a[ia];
                        let vb = other[ib];
                        if va == vb {
                            acc.buf_b.push(va);
                            ia += 1;
                            ib += 1;
                        } else if va < vb {
                            ia += 1;
                        } else {
                            ib += 1;
                        }
                    }
                    core::mem::swap(&mut acc.buf_a, &mut acc.buf_b);
                }

                if acc.buf_a.is_empty() {
                    continue;
                }
                acc.mapped += 1;
                if want_th {
                    for &tid in &acc.buf_a {
                        if (tid as usize) < n_targets {
                            acc.th[tid as usize] += 1.0;
                        }
                    }
                }

                let sh = hash_i32_slice(&acc.buf_a);
                let mut sl = (sh as usize) & rev_mask;
                let mut exact_ec: i32 = -1;
                loop {
                    let cand = rev_slots[sl];
                    if cand < 0 {
                        break;
                    }
                    let cid = cand as usize;
                    if rev_hashes[cid] == sh
                        && ec_row_slice(ec_ip, ec_ix, cid) == acc.buf_a.as_slice()
                    {
                        exact_ec = cand;
                        break;
                    }
                    sl = (sl + 1) & rev_mask;
                }
                if exact_ec >= 0 {
                    acc.ec[exact_ec as usize] += 1.0;
                } else {
                    acc.ec[c0] += 1.0;
                }
            }
        },
        |mut a, b| {
            for (da, &sb) in a.ec.iter_mut().zip(b.ec.iter()) {
                *da += sb;
            }
            for (da, &sb) in a.th.iter_mut().zip(b.th.iter()) {
                *da += sb;
            }
            a.mapped += b.mapped;
            a
        },
    );

    let out_ec = unsafe { slice_mut_or_empty(out_ec_counts_ptr, n_classes) };
    out_ec.copy_from_slice(&final_acc.ec);
    if want_th {
        let out_th = unsafe { slice_mut_or_empty(out_target_hits_ptr, n_targets) };
        out_th.copy_from_slice(&final_acc.th);
    }
    final_acc.mapped
}
