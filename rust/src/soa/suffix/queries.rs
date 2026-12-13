//! Suffix-array binary search, repeat discovery, and exact substring count/locate kernels.

use crate::soa::buf::{BlBuf, slice_or_empty};
use crate::soa::pool::{parallel_for, parallel_map_chunks};
use crate::soa::simd::reverse_complement_into;

use super::*;

// 4. Coordinate Resolution & Binary Search Primitives ------------------------------------------------------------------

#[inline]
pub(super) fn resolve_target_coord(
    pos: usize,
    match_len: usize,
    doc_offsets: &[i32],
    n_docs: usize,
    index_both_strands: bool,
    query_strand: i8,
) -> (u32, i32, i8) {
    let raw_doc = match doc_offsets.binary_search(&(pos as i32)) {
        Ok(mut idx) => {
            while idx + 1 < doc_offsets.len() && doc_offsets[idx + 1] == pos as i32 {
                idx += 1;
            }
            idx.min(doc_offsets.len() - 2)
        }
        Err(idx) => idx.saturating_sub(1),
    };
    let doc_s = doc_offsets[raw_doc] as usize;
    let doc_e = doc_offsets[raw_doc + 1] as usize;
    let local_pos = pos - doc_s;
    let doc_len = doc_e - doc_s;
    if index_both_strands && raw_doc >= n_docs {
        let orig_doc = raw_doc - n_docs;
        let fwd_start = doc_len.saturating_sub(local_pos + match_len);
        (orig_doc as u32, fwd_start as i32, -query_strand)
    } else {
        (raw_doc as u32, local_pos as i32, query_strand)
    }
}

#[inline]
pub(super) fn shared_prefix_len<T: Token>(
    tokens: &[T],
    seg_end: &[u32],
    pos: usize,
    query: &[T],
    skip: usize,
) -> usize {
    let avail = ((seg_end[pos] as usize) - pos).min(query.len());
    let mut k = skip.min(avail);
    while k < avail && tokens[pos + k] == query[k] {
        k += 1;
    }
    k
}

pub(super) fn sa_lower_bound<T: Token>(
    tokens: &[T],
    seg_end: &[u32],
    sa: &[i32],
    query: &[T],
) -> (usize, usize) {
    let n = sa.len();
    let mut lo = 0usize;
    let mut hi = n;
    let mut lcp_lo = 0usize;
    let mut lcp_hi = 0usize;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let pos = sa[mid] as usize;
        let avail = (seg_end[pos] as usize) - pos;
        let k = shared_prefix_len(tokens, seg_end, pos, query, lcp_lo.min(lcp_hi));
        let less = if k == query.len() {
            false
        } else if k == avail {
            true
        } else {
            tokens[pos + k] < query[k]
        };
        if less {
            lo = mid + 1;
            lcp_lo = k;
        } else {
            hi = mid;
            lcp_hi = k;
        }
    }
    (lo, lcp_lo.max(lcp_hi))
}

fn sa_search_range<T: Token>(
    tokens: &[T],
    seg_end: &[u32],
    sa: &[i32],
    query: &[T],
    zero_is_stopper: bool,
) -> (usize, usize) {
    if query.is_empty() || sa.is_empty() || (zero_is_stopper && query.iter().any(|t| t.is_zero())) {
        return (0, 0);
    }
    let (lb, _) = sa_lower_bound(tokens, seg_end, sa, query);
    if lb == sa.len() {
        return (0, 0);
    }
    let pos0 = sa[lb] as usize;
    if shared_prefix_len(tokens, seg_end, pos0, query, 0) < query.len() {
        return (0, 0);
    }
    let mut lo = lb + 1;
    let mut hi = sa.len();
    let mut lcp_lo = query.len();
    let mut lcp_hi = 0usize;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let pos = sa[mid] as usize;
        let k = shared_prefix_len(tokens, seg_end, pos, query, lcp_lo.min(lcp_hi));
        if k >= query.len() {
            lo = mid + 1;
            lcp_lo = query.len();
        } else {
            hi = mid;
            lcp_hi = k;
        }
    }
    (lb, lo)
}

// 5. Abouelhoda Bottom-Up LCP-Interval Repeat Discovery ----------------------------------------------------------------

fn find_repeats_core<T: Token>(
    sa: &[i32],
    lcp: &[i32],
    bwt: &[T],
    doc_offsets: &[i32],
    n_docs: usize,
    index_both_strands: bool,
    zero_is_stopper: bool,
    min_length: i32,
    min_occurrences: usize,
    min_docs: usize,
    mode: i32,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let n = sa.len();
    if n < 2 || min_occurrences < 2 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let min_l = min_length.max(1);

    let mut bwt_run_start = vec![0usize; n];
    for r in 1..n {
        let b = bwt[r];
        let same = !(zero_is_stopper && b.is_zero()) && b == bwt[r - 1];
        bwt_run_start[r] = if same { bwt_run_start[r - 1] } else { r };
    }

    let need_docs = min_docs > 1 || n_docs > 1;
    let pos_to_doc: Vec<u32> = if need_docs {
        let mut map = vec![0u32; n];
        for (raw_d, w) in doc_offsets.windows(2).enumerate() {
            let s = (w[0].max(0) as usize).min(n);
            let e = (w[1].max(0) as usize).min(n);
            let orig_d = if index_both_strands && raw_d >= n_docs {
                raw_d - n_docs
            } else {
                raw_d
            } as u32;
            map[s..e].fill(orig_d);
        }
        map
    } else {
        Vec::new()
    };

    let mut seen_doc_stamp = vec![0u32; n_docs.max(1)];
    let mut stamp = 0u32;
    let mut seen_bwt: Vec<T> = Vec::new();

    let mut out_starts = Vec::new();
    let mut out_lens = Vec::new();
    let mut out_depths = Vec::new();
    let mut out_docs = Vec::new();

    // Stack holds `(lb, depth, has_child)`
    let mut stack: Vec<(usize, i32, bool)> = vec![(0, 0, false)];

    for i in 1..=n {
        let cur_lcp = if i < n { lcp[i] } else { 0 };
        let mut lb = i - 1;
        while let Some(&(top_lb, top_d, top_has_child)) = stack.last() {
            if top_d <= cur_lcp {
                break;
            }
            stack.pop();
            lb = top_lb;
            let rb = i - 1;
            let cnt = rb - lb + 1;
            if top_d >= min_l && cnt >= min_occurrences {
                let keep_mode = match mode {
                    REPEAT_SUPERMAXIMAL => {
                        if top_has_child {
                            false
                        } else {
                            seen_bwt.clear();
                            let mut distinct = true;
                            for &b in &bwt[lb..=rb] {
                                if !(zero_is_stopper && b.is_zero()) {
                                    if seen_bwt.contains(&b) {
                                        distinct = false;
                                        break;
                                    }
                                    seen_bwt.push(b);
                                }
                            }
                            distinct
                        }
                    }
                    REPEAT_MAXIMAL => {
                        (zero_is_stopper && bwt[rb].is_zero()) || bwt_run_start[rb] > lb
                    }
                    _ => true,
                };
                if keep_mode {
                    let d_cnt = if n_docs <= 1 {
                        1
                    } else {
                        stamp = stamp.wrapping_add(1);
                        if stamp == 0 {
                            seen_doc_stamp.fill(0);
                            stamp = 1;
                        }
                        let mut dc = 0i32;
                        for &s_pos in &sa[lb..=rb] {
                            let d = pos_to_doc[s_pos as usize] as usize;
                            if seen_doc_stamp[d] != stamp {
                                seen_doc_stamp[d] = stamp;
                                dc += 1;
                            }
                        }
                        dc
                    };
                    if (d_cnt as usize) >= min_docs {
                        out_starts.push(lb as i32);
                        out_lens.push(cnt as i32);
                        out_depths.push(top_d);
                        out_docs.push(d_cnt);
                    }
                }
            }
            if let Some(parent) = stack.last_mut()
                && parent.1 >= cur_lcp
            {
                parent.2 = true;
            }
        }
        if stack.last().is_none_or(|&(_, d, _)| d < cur_lcp) {
            stack.push((lb, cur_lcp, false));
        }
    }
    (out_starts, out_lens, out_depths, out_docs)
}

// 7. Generic Query Batch Runners (`count`, `locate`, `mems`, `mums`) ---------------------------------------------------

pub(super) fn revcomp_u8(seq: &[u8], comp_lut: &[u8], out: &mut Vec<u8>) {
    if let Ok(lut) = <&[u8; 256]>::try_from(comp_lut.get(..256).unwrap_or(&[])) {
        reverse_complement_into(seq, lut, out);
    } else {
        out.clear();
        out.extend(seq.iter().rev().map(|&b| comp_lut[b as usize]));
    }
}

pub(super) fn revcomp_u32(seq: &[u32], oriented: bool, zero_is_stopper: bool, out: &mut Vec<u32>) {
    out.clear();
    out.extend(seq.iter().rev().map(|&v| {
        if (zero_is_stopper && v == 0) || !oriented {
            v
        } else {
            v ^ 1
        }
    }));
}

#[allow(clippy::too_many_arguments)]
fn count_queries_generic<T: Token, F>(
    tokens: &[T],
    doc_offsets: &[i32],
    sa: &[i32],
    zero_is_stopper: bool,
    index_both_strands: bool,
    q_tokens: &[T],
    q_offsets: &[i32],
    q_lengths: &[i32],
    query_rc: bool,
    rc_fn: F,
    out_counts: &mut [u32],
) where
    F: Fn(&[T], &mut Vec<T>) + Sync,
{
    let n_q = q_offsets.len();
    if n_q == 0 {
        return;
    }
    let seg_end = compute_seg_ends(tokens, doc_offsets, zero_is_stopper);
    let out_ptr = crate::soa::pool::SendMutPtr(out_counts.as_mut_ptr());
    parallel_for(n_q, 64, |s, e| {
        let mut rc_buf = Vec::new();
        for qi in s..e {
            let qs = (q_offsets[qi].max(0) as usize).min(q_tokens.len());
            let ql = (q_lengths[qi].max(0) as usize).min(q_tokens.len().saturating_sub(qs));
            let q_slice = &q_tokens[qs..qs + ql];
            let (lb, ub) = sa_search_range(tokens, &seg_end, sa, q_slice, zero_is_stopper);
            let mut cnt = (ub - lb) as u64;
            if query_rc && !index_both_strands && ql > 0 {
                rc_fn(q_slice, &mut rc_buf);
                let (rlb, rub) = sa_search_range(tokens, &seg_end, sa, &rc_buf, zero_is_stopper);
                cnt += (rub - rlb) as u64;
            }
            unsafe {
                *out_ptr.ptr().add(qi) = cnt.min(u32::MAX as u64) as u32;
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn locate_queries_generic<T: Token, F>(
    tokens: &[T],
    doc_offsets: &[i32],
    n_docs: usize,
    sa: &[i32],
    zero_is_stopper: bool,
    index_both_strands: bool,
    q_tokens: &[T],
    q_offsets: &[i32],
    q_lengths: &[i32],
    query_rc: bool,
    max_occurrences: usize,
    rc_fn: F,
) -> BlExactMatchesResult
where
    F: Fn(&[T], &mut Vec<T>) + Sync,
{
    let n_q = q_offsets.len();
    if n_q == 0 || sa.is_empty() {
        return BlExactMatchesResult::empty();
    }
    let seg_end = compute_seg_ends(tokens, doc_offsets, zero_is_stopper);
    let chunks = parallel_map_chunks(n_q, 64, |i_s, i_e| {
        let mut rc_buf = Vec::new();
        let mut loc = Vec::new();
        for qi in i_s..i_e {
            let qs = (q_offsets[qi].max(0) as usize).min(q_tokens.len());
            let ql = (q_lengths[qi].max(0) as usize).min(q_tokens.len().saturating_sub(qs));
            if ql == 0 {
                continue;
            }
            let q_slice = &q_tokens[qs..qs + ql];
            let (lb, ub) = sa_search_range(tokens, &seg_end, sa, q_slice, zero_is_stopper);
            let lim = if max_occurrences > 0 {
                ub.min(lb + max_occurrences)
            } else {
                ub
            };
            for &s_pos in &sa[lb..lim] {
                let (t_doc, t_start, st) = resolve_target_coord(
                    s_pos as usize,
                    ql,
                    doc_offsets,
                    n_docs,
                    index_both_strands,
                    1,
                );
                loc.push(RawMatch {
                    q_idx: qi as u32,
                    t_idx: t_doc,
                    q_start: 0,
                    t_start,
                    len: ql as i32,
                    strand: st,
                    t_raw_start: 0,
                    t_raw_end: 0,
                });
            }
            if query_rc && !index_both_strands {
                rc_fn(q_slice, &mut rc_buf);
                let (rlb, rub) = sa_search_range(tokens, &seg_end, sa, &rc_buf, zero_is_stopper);
                let rlim = if max_occurrences > 0 {
                    rub.min(rlb + max_occurrences)
                } else {
                    rub
                };
                for &s_pos in &sa[rlb..rlim] {
                    let (t_doc, t_start, st) = resolve_target_coord(
                        s_pos as usize,
                        ql,
                        doc_offsets,
                        n_docs,
                        index_both_strands,
                        -1,
                    );
                    loc.push(RawMatch {
                        q_idx: qi as u32,
                        t_idx: t_doc,
                        q_start: 0,
                        t_start,
                        len: ql as i32,
                        strand: st,
                        t_raw_start: 0,
                        t_raw_end: 0,
                    });
                }
            }
        }
        loc
    });

    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut all = Vec::with_capacity(total);
    for ch in chunks {
        all.extend(ch);
    }
    pack_matches(all)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_suffix_count(
    tokens_ptr: *const u8,
    n_tokens: usize,
    elem_size: usize,
    doc_offsets_ptr: *const i32,
    n_doc_offsets: usize,
    sa_ptr: *const i32,
    zero_is_stopper: u8,
    index_both_strands: u8,
    oriented_u32: u8,
    q_tokens_ptr: *const u8,
    n_q_tokens: usize,
    q_offsets_ptr: *const i32,
    q_lengths_ptr: *const i32,
    n_queries: usize,
    query_rc: u8,
    comp_lut_ptr: *const u8,
    out_counts_ptr: *mut u32,
) {
    let doc_offs = unsafe { slice_or_empty(doc_offsets_ptr, n_doc_offsets) };
    let sa = unsafe { slice_or_empty(sa_ptr, n_tokens) };
    let q_offs = unsafe { slice_or_empty(q_offsets_ptr, n_queries) };
    let q_lens = unsafe { slice_or_empty(q_lengths_ptr, n_queries) };
    let out = unsafe { crate::soa::buf::slice_mut_or_empty(out_counts_ptr, n_queries) };
    let (z, ibs, qrc) = (zero_is_stopper != 0, index_both_strands != 0, query_rc != 0);
    if elem_size == 1 {
        let tokens = unsafe { slice_or_empty(tokens_ptr, n_tokens) };
        let q_toks = unsafe { slice_or_empty(q_tokens_ptr, n_q_tokens) };
        let comp = if qrc && !comp_lut_ptr.is_null() {
            unsafe { slice_or_empty(comp_lut_ptr, 256) }
        } else {
            &[]
        };
        count_queries_generic(
            tokens,
            doc_offs,
            sa,
            z,
            ibs,
            q_toks,
            q_offs,
            q_lens,
            qrc && comp.len() == 256,
            |s, b| revcomp_u8(s, comp, b),
            out,
        );
    } else {
        let tokens = unsafe { slice_or_empty(tokens_ptr as *const u32, n_tokens) };
        let q_toks = unsafe { slice_or_empty(q_tokens_ptr as *const u32, n_q_tokens) };
        let ori = oriented_u32 != 0;
        count_queries_generic(
            tokens,
            doc_offs,
            sa,
            z,
            ibs,
            q_toks,
            q_offs,
            q_lens,
            qrc,
            |s, b| revcomp_u32(s, ori, z, b),
            out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_suffix_locate(
    tokens_ptr: *const u8,
    n_tokens: usize,
    elem_size: usize,
    doc_offsets_ptr: *const i32,
    n_doc_offsets: usize,
    n_docs: usize,
    sa_ptr: *const i32,
    zero_is_stopper: u8,
    index_both_strands: u8,
    oriented_u32: u8,
    q_tokens_ptr: *const u8,
    n_q_tokens: usize,
    q_offsets_ptr: *const i32,
    q_lengths_ptr: *const i32,
    n_queries: usize,
    query_rc: u8,
    max_occurrences: usize,
    comp_lut_ptr: *const u8,
    out: *mut BlExactMatchesResult,
) {
    if out.is_null() {
        return;
    }
    let doc_offs = unsafe { slice_or_empty(doc_offsets_ptr, n_doc_offsets) };
    let sa = unsafe { slice_or_empty(sa_ptr, n_tokens) };
    let q_offs = unsafe { slice_or_empty(q_offsets_ptr, n_queries) };
    let q_lens = unsafe { slice_or_empty(q_lengths_ptr, n_queries) };
    let (z, ibs, qrc) = (zero_is_stopper != 0, index_both_strands != 0, query_rc != 0);
    let res = if elem_size == 1 {
        let tokens = unsafe { slice_or_empty(tokens_ptr, n_tokens) };
        let q_toks = unsafe { slice_or_empty(q_tokens_ptr, n_q_tokens) };
        let comp = if qrc && !comp_lut_ptr.is_null() {
            unsafe { slice_or_empty(comp_lut_ptr, 256) }
        } else {
            &[]
        };
        locate_queries_generic(
            tokens,
            doc_offs,
            n_docs,
            sa,
            z,
            ibs,
            q_toks,
            q_offs,
            q_lens,
            qrc && comp.len() == 256,
            max_occurrences,
            |s, b| revcomp_u8(s, comp, b),
        )
    } else {
        let tokens = unsafe { slice_or_empty(tokens_ptr as *const u32, n_tokens) };
        let q_toks = unsafe { slice_or_empty(q_tokens_ptr as *const u32, n_q_tokens) };
        let ori = oriented_u32 != 0;
        locate_queries_generic(
            tokens,
            doc_offs,
            n_docs,
            sa,
            z,
            ibs,
            q_toks,
            q_offs,
            q_lens,
            qrc,
            max_occurrences,
            |s, b| revcomp_u32(s, ori, z, b),
        )
    };
    unsafe { *out = res };
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_suffix_repeats(
    sa_ptr: *const i32,
    lcp_ptr: *const i32,
    bwt_ptr: *const u8,
    n_tokens: usize,
    elem_size: usize,
    doc_offsets_ptr: *const i32,
    n_doc_offsets: usize,
    n_docs: usize,
    index_both_strands: u8,
    zero_is_stopper: u8,
    min_length: i32,
    min_occurrences: usize,
    min_docs: usize,
    mode: i32,
    out: *mut BlRepeatsResult,
) {
    if out.is_null() {
        return;
    }
    let sa = unsafe { slice_or_empty(sa_ptr, n_tokens) };
    let lcp = unsafe { slice_or_empty(lcp_ptr, n_tokens) };
    let doc_offs = unsafe { slice_or_empty(doc_offsets_ptr, n_doc_offsets) };
    let (ibs, z) = (index_both_strands != 0, zero_is_stopper != 0);
    let (s, l, d, dc) = if elem_size == 1 {
        let bwt = unsafe { slice_or_empty(bwt_ptr, n_tokens) };
        find_repeats_core(
            sa,
            lcp,
            bwt,
            doc_offs,
            n_docs,
            ibs,
            z,
            min_length,
            min_occurrences,
            min_docs,
            mode,
        )
    } else {
        let bwt = unsafe { slice_or_empty(bwt_ptr as *const u32, n_tokens) };
        find_repeats_core(
            sa,
            lcp,
            bwt,
            doc_offs,
            n_docs,
            ibs,
            z,
            min_length,
            min_occurrences,
            min_docs,
            mode,
        )
    };
    unsafe {
        *out = BlRepeatsResult {
            n_repeats: s.len(),
            sa_starts: BlBuf::from_vec(s),
            sa_lengths: BlBuf::from_vec(l),
            depths: BlBuf::from_vec(d),
            doc_counts: BlBuf::from_vec(dc),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_suffix_expand_repeats(
    sa_ptr: *const i32,
    n_tokens: usize,
    doc_offsets_ptr: *const i32,
    n_doc_offsets: usize,
    n_docs: usize,
    index_both_strands: u8,
    sa_starts_ptr: *const i32,
    sa_lengths_ptr: *const i32,
    depths_ptr: *const i32,
    n_repeats: usize,
    out: *mut BlExactMatchesResult,
) {
    if out.is_null() {
        return;
    }
    let sa = unsafe { slice_or_empty(sa_ptr, n_tokens) };
    let doc_offs = unsafe { slice_or_empty(doc_offsets_ptr, n_doc_offsets) };
    let starts = unsafe { slice_or_empty(sa_starts_ptr, n_repeats) };
    let lengths = unsafe { slice_or_empty(sa_lengths_ptr, n_repeats) };
    let depths = unsafe { slice_or_empty(depths_ptr, n_repeats) };
    let ibs = index_both_strands != 0;

    let total: usize = lengths.iter().map(|&l| l.max(0) as usize).sum();
    if total == 0 || sa.is_empty() {
        unsafe { *out = BlExactMatchesResult::empty() };
        return;
    }
    let mut qi = Vec::with_capacity(total);
    let mut ti = Vec::with_capacity(total);
    let mut qs = Vec::with_capacity(total);
    let mut ts = Vec::with_capacity(total);
    let mut ln = Vec::with_capacity(total);
    let mut st = Vec::with_capacity(total);
    for r_id in 0..n_repeats {
        let lb = (starts[r_id].max(0) as usize).min(sa.len());
        let ub = (lb + (lengths[r_id].max(0) as usize)).min(sa.len());
        let d = depths[r_id].max(0) as usize;
        for &pos in &sa[lb..ub] {
            let (doc_id, t_start, strand) =
                resolve_target_coord(pos as usize, d, doc_offs, n_docs, ibs, 1);
            qi.push(r_id as u32);
            ti.push(doc_id);
            qs.push(0);
            ts.push(t_start);
            ln.push(d as i32);
            st.push(strand);
        }
    }
    unsafe {
        *out = BlExactMatchesResult {
            n_matches: qi.len(),
            query_indices: BlBuf::from_vec(qi),
            target_indices: BlBuf::from_vec(ti),
            q_starts: BlBuf::from_vec(qs),
            t_starts: BlBuf::from_vec(ts),
            lengths: BlBuf::from_vec(ln),
            strands: BlBuf::from_vec(st),
        };
    }
}
