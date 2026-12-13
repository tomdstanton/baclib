//! Maximal exact match (`MEM`) and maximal unique match (`MUM`) streaming over enhanced suffix arrays.

use crate::soa::buf::{BlBuf, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;

use super::*;

// 6. Streaming MEMs & MUMs (`find_mems_core` / `find_mums_core`) -------------------------------------------------------

#[derive(Copy, Clone)]
pub(super) struct RawMatch {
    pub(super) q_idx: u32,
    pub(super) t_idx: u32,
    pub(super) q_start: i32,
    pub(super) t_start: i32,
    pub(super) len: i32,
    pub(super) strand: i8,
    pub(super) t_raw_start: usize,
    pub(super) t_raw_end: usize,
}

fn best_locus_at<T: Token>(
    tokens: &[T],
    seg_end: &[u32],
    sa: &[i32],
    q_rem: &[T],
) -> Option<(usize, usize)> {
    if sa.is_empty() || q_rem.is_empty() {
        return None;
    }
    let (lb, _) = sa_lower_bound(tokens, seg_end, sa, q_rem);
    let mut best_r = 0usize;
    let mut best_l = 0usize;
    if lb < sa.len() {
        best_r = lb;
        best_l = shared_prefix_len(tokens, seg_end, sa[lb] as usize, q_rem, 0);
    }
    if lb > 0 {
        let l_prev = shared_prefix_len(tokens, seg_end, sa[lb - 1] as usize, q_rem, 0);
        if l_prev > best_l {
            best_r = lb - 1;
            best_l = l_prev;
        }
    }
    if best_l == 0 {
        None
    } else {
        Some((best_r, best_l))
    }
}

#[derive(Copy, Clone)]
struct EsaRef<'a, T> {
    tokens: &'a [T],
    seg_end: &'a [u32],
    sa: &'a [i32],
    lcp: &'a [i32],
    bwt: &'a [T],
    doc_offsets: &'a [i32],
    n_docs: usize,
    index_both_strands: bool,
    zero_is_stopper: bool,
}

#[allow(clippy::too_many_arguments)]
fn stream_query_mems<T: Token>(
    esa: &EsaRef<'_, T>,
    q_seq: &[T],
    q_idx: u32,
    q_orig_len: usize,
    q_strand: i8,
    min_len: usize,
    max_occurrences: usize,
    cross_doc_only: bool,
    is_self: bool,
    out: &mut Vec<RawMatch>,
) {
    let m = q_seq.len();
    if m < min_len || esa.sa.is_empty() {
        return;
    }
    let mut pos = 0usize;
    while pos + min_len <= m {
        if esa.zero_is_stopper && q_seq[pos].is_zero() {
            pos += 1;
            continue;
        }
        let mut q_end_seg = pos;
        while q_end_seg < m && !(esa.zero_is_stopper && q_seq[q_end_seg].is_zero()) {
            q_end_seg += 1;
        }
        if q_end_seg - pos < min_len {
            pos = q_end_seg + 1;
            continue;
        }

        for q in pos..=(q_end_seg - min_len) {
            let Some((r0, l0)) =
                best_locus_at(esa.tokens, esa.seg_end, esa.sa, &q_seq[q..q_end_seg])
            else {
                continue;
            };
            if l0 < min_len {
                continue;
            }
            let q_prev_zero = q == 0 || (esa.zero_is_stopper && q_seq[q - 1].is_zero());
            let q_prev = if q > 0 { q_seq[q - 1] } else { T::default() };

            if max_occurrences > 0 {
                let mut l_cnt = 0usize;
                let mut r = r0;
                while r > 0 && (esa.lcp[r] as usize) >= l0 {
                    l_cnt += 1;
                    if l_cnt >= max_occurrences {
                        break;
                    }
                    r -= 1;
                }
                let mut rr = r0 + 1;
                while rr < esa.sa.len() && (esa.lcp[rr] as usize) >= l0 {
                    l_cnt += 1;
                    if l_cnt >= max_occurrences {
                        break;
                    }
                    rr += 1;
                }
                if l_cnt >= max_occurrences {
                    continue;
                }
            }

            let emit_candidate = |r: usize, match_l: usize, sink: &mut Vec<RawMatch>| {
                let b = esa.bwt[r];
                if !(q_prev_zero || (esa.zero_is_stopper && b.is_zero()) || b != q_prev) {
                    return;
                }
                let t_raw = esa.sa[r] as usize;
                let (t_doc, t_start, eff_strand) = resolve_target_coord(
                    t_raw,
                    match_l,
                    esa.doc_offsets,
                    esa.n_docs,
                    esa.index_both_strands,
                    q_strand,
                );
                let q_fwd_start = if q_strand < 0 {
                    (q_orig_len - (q + match_l)) as i32
                } else {
                    q as i32
                };
                if is_self && cross_doc_only && q_idx == t_doc {
                    return;
                }
                if is_self && q_idx == t_doc && q_fwd_start == t_start && eff_strand > 0 {
                    return;
                }
                if is_self && (q_idx > t_doc || (q_idx == t_doc && q_fwd_start > t_start)) {
                    return;
                }
                sink.push(RawMatch {
                    q_idx,
                    t_idx: t_doc,
                    q_start: q_fwd_start,
                    t_start,
                    len: match_l as i32,
                    strand: eff_strand,
                    t_raw_start: t_raw,
                    t_raw_end: t_raw + match_l,
                });
            };

            emit_candidate(r0, l0, out);

            let mut cur = l0;
            let mut left = r0;
            let mut emitted_at_depth = 1usize;
            while left > 0 {
                cur = cur.min(esa.lcp[left] as usize);
                if cur < min_len {
                    break;
                }
                left -= 1;
                emitted_at_depth += 1;
                if max_occurrences > 0 && emitted_at_depth > max_occurrences {
                    break;
                }
                emit_candidate(left, cur, out);
            }

            cur = l0;
            let mut right = r0 + 1;
            while right < esa.sa.len() {
                cur = cur.min(esa.lcp[right] as usize);
                if cur < min_len {
                    break;
                }
                emitted_at_depth += 1;
                if max_occurrences > 0 && emitted_at_depth > max_occurrences {
                    break;
                }
                emit_candidate(right, cur, out);
                right += 1;
            }
        }
        pos = q_end_seg + 1;
    }
}

fn stream_query_mums_candidates<T: Token>(
    esa: &EsaRef<'_, T>,
    q_seq: &[T],
    q_idx: u32,
    q_orig_len: usize,
    q_strand: i8,
    min_len: usize,
    cands: &mut Vec<RawMatch>,
) {
    let m = q_seq.len();
    if m < min_len || esa.sa.is_empty() {
        return;
    }
    let mut pos = 0usize;
    while pos + min_len <= m {
        if esa.zero_is_stopper && q_seq[pos].is_zero() {
            pos += 1;
            continue;
        }
        let mut q_end_seg = pos;
        while q_end_seg < m && !(esa.zero_is_stopper && q_seq[q_end_seg].is_zero()) {
            q_end_seg += 1;
        }
        if q_end_seg - pos < min_len {
            pos = q_end_seg + 1;
            continue;
        }
        for q in pos..=(q_end_seg - min_len) {
            let Some((r0, l0)) =
                best_locus_at(esa.tokens, esa.seg_end, esa.sa, &q_seq[q..q_end_seg])
            else {
                continue;
            };
            if l0 < min_len {
                continue;
            }
            if (esa.lcp[r0] as usize) >= l0
                || (r0 + 1 < esa.sa.len() && (esa.lcp[r0 + 1] as usize) >= l0)
            {
                continue;
            }
            let q_prev_zero = q == 0 || (esa.zero_is_stopper && q_seq[q - 1].is_zero());
            let b = esa.bwt[r0];
            if !(q_prev_zero || (esa.zero_is_stopper && b.is_zero()) || b != q_seq[q - 1]) {
                continue;
            }
            let t_raw = esa.sa[r0] as usize;
            let (t_doc, t_start, eff_strand) = resolve_target_coord(
                t_raw,
                l0,
                esa.doc_offsets,
                esa.n_docs,
                esa.index_both_strands,
                q_strand,
            );
            let q_fwd_start = if q_strand < 0 {
                (q_orig_len - (q + l0)) as i32
            } else {
                q as i32
            };
            let stride = esa.tokens.len() + 1;
            cands.push(RawMatch {
                q_idx,
                t_idx: t_doc,
                q_start: q_fwd_start,
                t_start,
                len: l0 as i32,
                strand: eff_strand,
                t_raw_start: (t_doc as usize) * stride + (t_start as usize),
                t_raw_end: (t_doc as usize) * stride + (t_start as usize) + l0,
            });
        }
        pos = q_end_seg + 1;
    }
}

fn filter_query_unique_mums(
    cands: &mut [RawMatch],
    cross_doc_only: bool,
    is_self: bool,
    out: &mut Vec<RawMatch>,
) {
    if cands.is_empty() {
        return;
    }
    cands.sort_unstable_by(|a, b| {
        a.t_raw_start
            .cmp(&b.t_raw_start)
            .then_with(|| b.t_raw_end.cmp(&a.t_raw_end))
            .then_with(|| a.q_start.cmp(&b.q_start))
    });
    let mut max_end_before = 0usize;
    let mut i = 0usize;
    while i < cands.len() {
        let mut j = i + 1;
        while j < cands.len()
            && cands[j].t_raw_start == cands[i].t_raw_start
            && cands[j].t_raw_end == cands[i].t_raw_end
        {
            // Deduplicate identical `(q_idx, t_idx, q_start, t_start, len, strand)` when both_strands hits twice
            j += 1;
        }
        let same_coord = cands[i..j].iter().all(|m| {
            m.q_start == cands[i].q_start
                && m.t_start == cands[i].t_start
                && m.strand == cands[i].strand
        });
        let contained_by_prev = cands[i].t_raw_end <= max_end_before;
        if same_coord && !contained_by_prev {
            let m = cands[i];
            let pass_cross = !(is_self && cross_doc_only) || m.q_idx != m.t_idx;
            let pass_self = !is_self
                || (m.q_idx < m.t_idx
                    || (m.q_idx == m.t_idx
                        && (m.q_start < m.t_start || (m.q_start == m.t_start && m.strand < 0))));
            if pass_cross && pass_self {
                out.push(m);
            }
        }
        max_end_before = max_end_before.max(cands[i].t_raw_end);
        i = j;
    }
}

fn self_corpus_mums<T: Token>(
    sa: &[i32],
    lcp: &[i32],
    bwt: &[T],
    doc_offsets: &[i32],
    n_docs: usize,
    index_both_strands: bool,
    zero_is_stopper: bool,
    min_len: usize,
    cross_doc_only: bool,
) -> Vec<RawMatch> {
    let n = sa.len();
    let mut out = Vec::new();
    if n < 2 {
        return out;
    }
    for r in 1..n {
        let d = lcp[r] as usize;
        if d < min_len
            || (r > 1 && (lcp[r - 1] as usize) >= d)
            || (r + 1 < n && (lcp[r + 1] as usize) >= d)
        {
            continue;
        }
        let (b1, b2) = (bwt[r - 1], bwt[r]);
        if !(zero_is_stopper && (b1.is_zero() || b2.is_zero())) && b1 == b2 {
            continue;
        }
        let (d1, s1, st1) = resolve_target_coord(
            sa[r - 1] as usize,
            d,
            doc_offsets,
            n_docs,
            index_both_strands,
            1,
        );
        let (d2, s2, st2) = resolve_target_coord(
            sa[r] as usize,
            d,
            doc_offsets,
            n_docs,
            index_both_strands,
            1,
        );
        if (cross_doc_only && d1 == d2)
            || (index_both_strands && d1 == d2 && s1 == s2 && st1 == -st2)
        {
            continue;
        }
        let rel_strand = if st1 == st2 { 1i8 } else { -1i8 };
        let (qi, ti, qs, ts) = if (d1, s1) <= (d2, s2) {
            (d1, d2, s1, s2)
        } else {
            (d2, d1, s2, s1)
        };
        out.push(RawMatch {
            q_idx: qi,
            t_idx: ti,
            q_start: qs,
            t_start: ts,
            len: d as i32,
            strand: rel_strand,
            t_raw_start: 0,
            t_raw_end: 0,
        });
    }
    out
}

pub(super) fn pack_matches(mut matches: Vec<RawMatch>) -> BlExactMatchesResult {
    if matches.is_empty() {
        return BlExactMatchesResult::empty();
    }
    matches.sort_unstable_by(|a, b| {
        a.q_idx
            .cmp(&b.q_idx)
            .then_with(|| a.q_start.cmp(&b.q_start))
            .then_with(|| a.t_idx.cmp(&b.t_idx))
            .then_with(|| a.t_start.cmp(&b.t_start))
            .then_with(|| b.len.cmp(&a.len))
    });
    matches.dedup_by(|a, b| {
        a.q_idx == b.q_idx
            && a.t_idx == b.t_idx
            && a.q_start == b.q_start
            && a.t_start == b.t_start
            && a.len == b.len
            && a.strand == b.strand
    });
    let k = matches.len();
    let mut qi = Vec::with_capacity(k);
    let mut ti = Vec::with_capacity(k);
    let mut qs = Vec::with_capacity(k);
    let mut ts = Vec::with_capacity(k);
    let mut ln = Vec::with_capacity(k);
    let mut st = Vec::with_capacity(k);
    for m in matches {
        qi.push(m.q_idx);
        ti.push(m.t_idx);
        qs.push(m.q_start);
        ts.push(m.t_start);
        ln.push(m.len);
        st.push(m.strand);
    }
    BlExactMatchesResult {
        n_matches: k,
        query_indices: BlBuf::from_vec(qi),
        target_indices: BlBuf::from_vec(ti),
        q_starts: BlBuf::from_vec(qs),
        t_starts: BlBuf::from_vec(ts),
        lengths: BlBuf::from_vec(ln),
        strands: BlBuf::from_vec(st),
    }
}

fn mems_or_mums_generic<T: Token, F>(
    idx: (&[T], &[i32], usize, &[i32], &[i32], &[T], bool, bool),
    q: (&[T], &[i32], &[i32]),
    opts: (bool, bool, usize, usize, bool, bool),
    rc_fn: F,
) -> BlExactMatchesResult
where
    F: Fn(&[T], &mut Vec<T>) + Sync,
{
    let (tokens, doc_offsets, n_docs, sa, lcp, bwt, zero_is_stopper, index_both_strands) = idx;
    let (q_tokens, q_offsets, q_lengths) = q;
    let (is_self, is_mums, min_length, max_occurrences, query_rc, cross_doc_only) = opts;
    if is_mums && is_self {
        return pack_matches(self_corpus_mums(
            sa,
            lcp,
            bwt,
            doc_offsets,
            n_docs,
            index_both_strands,
            zero_is_stopper,
            min_length.max(1),
            cross_doc_only,
        ));
    }
    let n_q = q_offsets.len();
    if n_q == 0 || sa.is_empty() {
        return BlExactMatchesResult::empty();
    }
    let min_l = min_length.max(1);
    let seg_end = compute_seg_ends(tokens, doc_offsets, zero_is_stopper);
    let esa = EsaRef {
        tokens,
        seg_end: &seg_end,
        sa,
        lcp,
        bwt,
        doc_offsets,
        n_docs,
        index_both_strands,
        zero_is_stopper,
    };
    let chunks = parallel_map_chunks(n_q, 1, |i_s, i_e| {
        let mut rc_buf = Vec::new();
        let mut mum_cands = Vec::new();
        let mut loc = Vec::new();
        for qi in i_s..i_e {
            let qs = (q_offsets[qi].max(0) as usize).min(q_tokens.len());
            let ql = (q_lengths[qi].max(0) as usize).min(q_tokens.len().saturating_sub(qs));
            if ql < min_l {
                continue;
            }
            let q_slice = &q_tokens[qs..qs + ql];
            if is_mums {
                mum_cands.clear();
                stream_query_mums_candidates(
                    &esa,
                    q_slice,
                    qi as u32,
                    ql,
                    1,
                    min_l,
                    &mut mum_cands,
                );
                if query_rc && !index_both_strands {
                    rc_fn(q_slice, &mut rc_buf);
                    stream_query_mums_candidates(
                        &esa,
                        &rc_buf,
                        qi as u32,
                        ql,
                        -1,
                        min_l,
                        &mut mum_cands,
                    );
                }
                filter_query_unique_mums(&mut mum_cands, cross_doc_only, is_self, &mut loc);
            } else {
                stream_query_mems(
                    &esa,
                    q_slice,
                    qi as u32,
                    ql,
                    1,
                    min_l,
                    max_occurrences,
                    cross_doc_only,
                    is_self,
                    &mut loc,
                );
                if query_rc && !index_both_strands {
                    rc_fn(q_slice, &mut rc_buf);
                    stream_query_mems(
                        &esa,
                        &rc_buf,
                        qi as u32,
                        ql,
                        -1,
                        min_l,
                        max_occurrences,
                        cross_doc_only,
                        is_self,
                        &mut loc,
                    );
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
pub unsafe extern "C" fn bl_suffix_matches(
    tokens_ptr: *const u8,
    n_tokens: usize,
    elem_size: usize,
    doc_offsets_ptr: *const i32,
    n_doc_offsets: usize,
    n_docs: usize,
    sa_ptr: *const i32,
    lcp_ptr: *const i32,
    bwt_ptr: *const u8,
    zero_is_stopper: u8,
    index_both_strands: u8,
    oriented_u32: u8,
    q_tokens_ptr: *const u8,
    n_q_tokens: usize,
    q_offsets_ptr: *const i32,
    q_lengths_ptr: *const i32,
    n_queries: usize,
    is_self: u8,
    is_mums: u8,
    min_length: usize,
    max_occurrences: usize,
    query_rc: u8,
    cross_doc_only: u8,
    comp_lut_ptr: *const u8,
    out: *mut BlExactMatchesResult,
) {
    if out.is_null() {
        return;
    }
    let doc_offs = unsafe { slice_or_empty(doc_offsets_ptr, n_doc_offsets) };
    let sa = unsafe { slice_or_empty(sa_ptr, n_tokens) };
    let lcp = unsafe { slice_or_empty(lcp_ptr, n_tokens) };
    let q_offs = unsafe { slice_or_empty(q_offsets_ptr, n_queries) };
    let q_lens = unsafe { slice_or_empty(q_lengths_ptr, n_queries) };
    let (z, ibs, qrc) = (zero_is_stopper != 0, index_both_strands != 0, query_rc != 0);
    let res = if elem_size == 1 {
        let tokens = unsafe { slice_or_empty(tokens_ptr, n_tokens) };
        let bwt = unsafe { slice_or_empty(bwt_ptr, n_tokens) };
        let q_toks = unsafe { slice_or_empty(q_tokens_ptr, n_q_tokens) };
        let comp = if qrc && !comp_lut_ptr.is_null() {
            unsafe { slice_or_empty(comp_lut_ptr, 256) }
        } else {
            &[]
        };
        let opts = (
            is_self != 0,
            is_mums != 0,
            min_length,
            max_occurrences,
            qrc && comp.len() == 256,
            cross_doc_only != 0,
        );
        mems_or_mums_generic(
            (tokens, doc_offs, n_docs, sa, lcp, bwt, z, ibs),
            (q_toks, q_offs, q_lens),
            opts,
            |s, b| revcomp_u8(s, comp, b),
        )
    } else {
        let tokens = unsafe { slice_or_empty(tokens_ptr as *const u32, n_tokens) };
        let bwt = unsafe { slice_or_empty(bwt_ptr as *const u32, n_tokens) };
        let q_toks = unsafe { slice_or_empty(q_tokens_ptr as *const u32, n_q_tokens) };
        let ori = oriented_u32 != 0;
        let opts = (
            is_self != 0,
            is_mums != 0,
            min_length,
            max_occurrences,
            qrc,
            cross_doc_only != 0,
        );
        mems_or_mums_generic(
            (tokens, doc_offs, n_docs, sa, lcp, bwt, z, ibs),
            (q_toks, q_offs, q_lens),
            opts,
            |s, b| revcomp_u32(s, ori, z, b),
        )
    };
    unsafe { *out = res };
}
