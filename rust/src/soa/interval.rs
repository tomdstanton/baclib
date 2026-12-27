//! Multi-contig implicit interval tree (`bl_intervals_overlaps`, `bl_intervals_merge`)
//! and exact $O(N \log N)$ weighted non-overlapping interval scheduling (`bl_intervals_select_non_overlapping`).

use crate::soa::buf::{BlBuf, BlIntervalsResult, BlIntervalsView, slice_or_empty};
use crate::soa::pool::parallel_map_chunks;

#[repr(C)]
pub struct BlIntervalPairsResult {
    pub n_pairs: usize,
    pub idx_a: BlBuf,
    pub idx_b: BlBuf,
}

#[repr(C)]
pub struct BlIntervalsMergeResult {
    pub n_intervals: usize,
    pub seq_ids: BlBuf,
    pub intervals: BlIntervalsResult,
}

#[derive(Copy, Clone)]
struct IvNode {
    seq_id: i32,
    start: i32,
    end: i32,
    max_end: i32,
    strand: i8,
    orig_idx: i32,
}

fn build_implicit_itree(nodes: &mut [IvNode]) {
    let n = nodes.len();
    if n == 0 {
        return;
    }
    for node in nodes.iter_mut() {
        node.max_end = node.end;
    }
    let max_k = (usize::BITS - n.leading_zeros()) as usize;
    for level in 0..max_k {
        let step = 1usize << (level + 1);
        let half = 1usize << level;
        let mut idx = half - 1;
        while idx < n {
            if level > 0 {
                let child_step = 1usize << (level - 1);
                let left = idx - child_step;
                let mut m = nodes[idx].end.max(nodes[left].max_end);
                let right = (idx + child_step).min(n - 1);
                if right > idx {
                    m = m.max(nodes[right].max_end);
                }
                nodes[idx].max_end = m;
            }
            idx += step;
        }
    }
}

fn query_itree_contig(
    tree: &[IvNode],
    q_start: i32,
    q_end: i32,
    q_strand: i8,
    strand_aware: bool,
    stack: &mut Vec<(usize, usize)>,
    out_hits: &mut Vec<i32>,
) {
    let n = tree.len();
    if n == 0 || q_end <= q_start {
        return;
    }
    let max_k = (usize::BITS - n.leading_zeros()) as usize - 1;
    let root = (1usize << max_k) - 1;
    stack.clear();
    stack.push((root, max_k));

    while let Some((x, level)) = stack.pop() {
        if x >= n {
            if level > 0 {
                stack.push((x - (1usize << (level - 1)), level - 1));
            }
            continue;
        }
        let node = tree[x];
        if node.max_end <= q_start {
            continue;
        }
        if level > 0 {
            let child_off = 1usize << (level - 1);
            if node.start < q_end {
                stack.push((x + child_off, level - 1));
            }
            stack.push((x - child_off, level - 1));
        }
        if node.start < q_end
            && node.end > q_start
            && (!strand_aware || q_strand == 0 || node.strand == 0 || q_strand == node.strand)
        {
            out_hits.push(node.orig_idx);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_intervals_overlaps(
    a: BlIntervalsView,
    seq_a_ptr: *const i32,
    b: BlIntervalsView,
    seq_b_ptr: *const i32,
    strand_aware: u8,
    out: *mut BlIntervalPairsResult,
) {
    if out.is_null() {
        return;
    }
    let n_a = a.len;
    let n_b = b.len;
    if n_a == 0 || n_b == 0 {
        unsafe {
            *out = BlIntervalPairsResult {
                n_pairs: 0,
                idx_a: BlBuf::empty::<i32>(),
                idx_b: BlBuf::empty::<i32>(),
            };
        }
        return;
    }

    let sa = unsafe { a.starts_slice() };
    let ea = unsafe { a.ends_slice() };
    let sta = unsafe { a.strands_slice() };
    let c_a = if !seq_a_ptr.is_null() {
        Some(unsafe { slice_or_empty(seq_a_ptr, n_a) })
    } else {
        None
    };

    let sb = unsafe { b.starts_slice() };
    let eb = unsafe { b.ends_slice() };
    let stb = unsafe { b.strands_slice() };
    let c_b = if !seq_b_ptr.is_null() {
        Some(unsafe { slice_or_empty(seq_b_ptr, n_b) })
    } else {
        None
    };

    let mut b_nodes = Vec::with_capacity(n_b);
    for j in 0..n_b {
        if eb[j] > sb[j] {
            b_nodes.push(IvNode {
                seq_id: c_b.map_or(0, |s| s[j]),
                start: sb[j],
                end: eb[j],
                max_end: eb[j],
                strand: stb[j],
                orig_idx: j as i32,
            });
        }
    }
    if b_nodes.is_empty() {
        unsafe {
            *out = BlIntervalPairsResult {
                n_pairs: 0,
                idx_a: BlBuf::empty::<i32>(),
                idx_b: BlBuf::empty::<i32>(),
            };
        }
        return;
    }

    b_nodes.sort_unstable_by(|x, y| {
        x.seq_id
            .cmp(&y.seq_id)
            .then_with(|| x.start.cmp(&y.start))
            .then_with(|| x.end.cmp(&y.end))
            .then_with(|| x.orig_idx.cmp(&y.orig_idx))
    });

    let mut contig_spans: Vec<(i32, usize, usize)> = Vec::new();
    let mut s_pos = 0usize;
    while s_pos < b_nodes.len() {
        let cid = b_nodes[s_pos].seq_id;
        let mut e_pos = s_pos + 1;
        while e_pos < b_nodes.len() && b_nodes[e_pos].seq_id == cid {
            e_pos += 1;
        }
        build_implicit_itree(&mut b_nodes[s_pos..e_pos]);
        contig_spans.push((cid, s_pos, e_pos));
        s_pos = e_pos;
    }

    let sa_flag = strand_aware != 0;
    let parts = parallel_map_chunks(n_a, 256, |i_start, i_end| {
        let mut stack = Vec::with_capacity(64);
        let mut hits = Vec::with_capacity(16);
        let mut loc_a = Vec::new();
        let mut loc_b = Vec::new();
        for i in i_start..i_end {
            if ea[i] <= sa[i] {
                continue;
            }
            let q_cid = c_a.map_or(0, |s| s[i]);
            let Ok(sp_idx) = contig_spans.binary_search_by_key(&q_cid, |t| t.0) else {
                continue;
            };
            let (_, bs, be) = contig_spans[sp_idx];
            hits.clear();
            query_itree_contig(
                &b_nodes[bs..be],
                sa[i],
                ea[i],
                sta[i],
                sa_flag,
                &mut stack,
                &mut hits,
            );
            if hits.len() > 1 {
                hits.sort_unstable();
            }
            for &bj in &hits {
                loc_a.push(i as i32);
                loc_b.push(bj);
            }
        }
        (loc_a, loc_b)
    });

    let tot_pairs: usize = parts.iter().map(|(la, _)| la.len()).sum();
    let mut out_a = Vec::with_capacity(tot_pairs);
    let mut out_b = Vec::with_capacity(tot_pairs);
    for (la, lb) in parts {
        out_a.extend_from_slice(&la);
        out_b.extend_from_slice(&lb);
    }
    unsafe {
        *out = BlIntervalPairsResult {
            n_pairs: tot_pairs,
            idx_a: BlBuf::from_vec(out_a),
            idx_b: BlBuf::from_vec(out_b),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_intervals_merge(
    iv: BlIntervalsView,
    seq_ids_ptr: *const i32,
    max_gap: i32,
    strand_aware: u8,
    out: *mut BlIntervalsMergeResult,
) {
    if out.is_null() {
        return;
    }
    let n = iv.len;
    if n == 0 {
        unsafe {
            *out = BlIntervalsMergeResult {
                n_intervals: 0,
                seq_ids: BlBuf::empty::<i32>(),
                intervals: BlIntervalsResult::empty(),
            };
        }
        return;
    }
    let s_in = unsafe { iv.starts_slice() };
    let e_in = unsafe { iv.ends_slice() };
    let st_in = unsafe { iv.strands_slice() };
    let c_in = if !seq_ids_ptr.is_null() {
        Some(unsafe { slice_or_empty(seq_ids_ptr, n) })
    } else {
        None
    };

    let sa = strand_aware != 0;
    let gap = max_gap.max(0);
    let mut items: Vec<(i32, i8, i32, i32)> = Vec::with_capacity(n);
    for i in 0..n {
        if e_in[i] > s_in[i] {
            let cid = c_in.map_or(0, |c| c[i]);
            let st = if sa { st_in[i] } else { 0 };
            items.push((cid, st, s_in[i], e_in[i]));
        }
    }
    items.sort_unstable();

    let mut out_cid = Vec::new();
    let mut out_s = Vec::new();
    let mut out_e = Vec::new();
    let mut out_st = Vec::new();

    if let Some(&(mut cur_c, mut cur_st, mut cur_s, mut cur_e)) = items.first() {
        for &(cid, st, s, e) in &items[1..] {
            if cid == cur_c && st == cur_st && s <= cur_e.saturating_add(gap) {
                if e > cur_e {
                    cur_e = e;
                }
            } else {
                out_cid.push(cur_c);
                out_s.push(cur_s);
                out_e.push(cur_e);
                out_st.push(cur_st);
                cur_c = cid;
                cur_st = st;
                cur_s = s;
                cur_e = e;
            }
        }
        out_cid.push(cur_c);
        out_s.push(cur_s);
        out_e.push(cur_e);
        out_st.push(cur_st);
    }

    let m = out_s.len();
    unsafe {
        *out = BlIntervalsMergeResult {
            n_intervals: m,
            seq_ids: BlBuf::from_vec(out_cid),
            intervals: BlIntervalsResult::from_vecs(out_s, out_e, out_st),
        };
    }
}

#[derive(Copy, Clone)]
struct SchedIv {
    group_key: i64,
    start: i32,
    end: i32,
    orig_idx: i32,
    score: f64,
}

fn solve_proper_group(group: &[SchedIv], max_overlap: i32, kept: &mut Vec<i32>) {
    let m = group.len();
    if m == 0 {
        return;
    }
    if m == 1 {
        kept.push(group[0].orig_idx);
        return;
    }
    let mut dp = vec![0.0f64; m + 1];
    let mut take = vec![false; m];
    let mut prev = vec![0usize; m];

    for i in 0..m {
        let limit = group[i].start.saturating_add(max_overlap);
        let mut lo = 0usize;
        let mut hi = i;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if group[mid].end <= limit {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        prev[i] = lo;
        let cand = dp[lo] + group[i].score;
        if cand > dp[i] {
            dp[i + 1] = cand;
            take[i] = true;
        } else {
            dp[i + 1] = dp[i];
        }
    }

    let mut cur = m;
    while cur > 0 {
        let i = cur - 1;
        if take[i] {
            kept.push(group[i].orig_idx);
            cur = prev[i];
        } else {
            cur = i;
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_intervals_select_non_overlapping(
    iv: BlIntervalsView,
    seq_ids_ptr: *const i32,
    scores_ptr: *const f64,
    max_overlap: i32,
    strand_aware: u8,
    out_indices: *mut BlBuf,
) {
    if out_indices.is_null() {
        return;
    }
    let n = iv.len;
    if n == 0 || iv.starts.is_null() || iv.ends.is_null() || scores_ptr.is_null() {
        unsafe { *out_indices = BlBuf::empty::<i32>() };
        return;
    }
    let starts = unsafe { iv.starts_slice() };
    let ends = unsafe { iv.ends_slice() };
    let strands = unsafe { iv.strands_slice() };
    let scores = unsafe { slice_or_empty(scores_ptr, n) };
    let seq_ids = if !seq_ids_ptr.is_null() {
        Some(unsafe { slice_or_empty(seq_ids_ptr, n) })
    } else {
        None
    };

    let ov = max_overlap.max(0);
    let sa = strand_aware != 0;

    let mut kept: Vec<i32> = Vec::new();
    let mut proper: Vec<SchedIv> = Vec::with_capacity(n);

    let mut ambig_cids: Vec<i32> = Vec::new();
    if sa {
        for i in 0..n {
            if ends[i] > starts[i] && scores[i] > 0.0 && strands[i] == 0 {
                ambig_cids.push(seq_ids.map_or(0, |c| c[i]));
            }
        }
        ambig_cids.sort_unstable();
        ambig_cids.dedup();
    }

    for i in 0..n {
        let s = starts[i];
        let e = ends[i];
        let w = scores[i];
        if e <= s || w.is_nan() || w <= 0.0 {
            continue;
        }
        let len = e.saturating_sub(s);
        if len <= ov {
            kept.push(i as i32);
            continue;
        }
        let cid_i32 = seq_ids.map_or(0, |c| c[i]);
        let cid = i64::from(cid_i32);
        let contig_ambig = !ambig_cids.is_empty() && ambig_cids.binary_search(&cid_i32).is_ok();
        let st_bucket = if sa && !contig_ambig {
            i64::from(if strands[i] < 0 { -1i8 } else { 1i8 })
        } else {
            0i64
        };
        let gkey = (cid << 3) | (st_bucket + 2);
        proper.push(SchedIv {
            group_key: gkey,
            start: s,
            end: e,
            orig_idx: i as i32,
            score: w,
        });
    }

    if !proper.is_empty() {
        proper.sort_unstable_by(|a, b| {
            a.group_key
                .cmp(&b.group_key)
                .then_with(|| a.end.cmp(&b.end))
                .then_with(|| a.start.cmp(&b.start))
                .then_with(|| a.orig_idx.cmp(&b.orig_idx))
        });

        let mut g_s = 0usize;
        while g_s < proper.len() {
            let gk = proper[g_s].group_key;
            let mut g_e = g_s + 1;
            while g_e < proper.len() && proper[g_e].group_key == gk {
                g_e += 1;
            }
            solve_proper_group(&proper[g_s..g_e], ov, &mut kept);
            g_s = g_e;
        }
    }

    kept.sort_unstable();
    unsafe {
        *out_indices = BlBuf::from_vec(kept);
    }
}
