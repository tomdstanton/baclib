//! Collinear `minimap2`-style concave-gap anchor chaining with LUT-accelerated `log2` and thread-local DP scratch.

use std::sync::OnceLock;

use crate::soa::buf::{BlBuf, BlIntervalsResult, slice_or_empty};
use crate::soa::pool::parallel_map_init;

#[repr(C)]
pub struct BlChainsResult {
    pub n_chains: usize,
    pub query_indices: BlBuf,
    pub target_indices: BlBuf,
    pub scores: BlBuf,
    pub sub_scores: BlBuf,
    pub mapq: BlBuf,
    pub query_intervals: BlIntervalsResult,
    pub target_intervals: BlIntervalsResult,
    pub is_primary: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
    pub anchor_q_pos: BlBuf,
    pub anchor_t_pos: BlBuf,
    pub anchor_spans: BlBuf,
}

impl BlChainsResult {
    #[inline]
    const fn empty() -> Self {
        Self {
            n_chains: 0,
            query_indices: BlBuf::empty::<u32>(),
            target_indices: BlBuf::empty::<u32>(),
            scores: BlBuf::empty::<i32>(),
            sub_scores: BlBuf::empty::<i32>(),
            mapq: BlBuf::empty::<u8>(),
            query_intervals: BlIntervalsResult::empty(),
            target_intervals: BlIntervalsResult::empty(),
            is_primary: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            anchor_q_pos: BlBuf::empty::<i32>(),
            anchor_t_pos: BlBuf::empty::<i32>(),
            anchor_spans: BlBuf::empty::<u16>(),
        }
    }
}

pub(crate) const CHAIN_ROLE_PRIMARY: u8 = 0;
pub(crate) const CHAIN_ROLE_SECONDARY: u8 = 1;
pub(crate) const CHAIN_ROLE_SUPPLEMENTARY: u8 = 2;

#[inline]
pub fn compute_chain_mapq(f1: i32, f2: i32, anchor_cnt: i32, sub_n: u32) -> u8 {
    if f1 <= 0 || f2 >= f1 {
        return 0;
    }
    let f1_d = f64::from(f1);
    let frac = 1.0 - f64::from(f2.max(0)) / f1_d;
    let pen_cm = (f64::from(anchor_cnt.max(1)) / 10.0).clamp(0.2, 1.0);
    let mut mq = 40.0 * frac * pen_cm * f1_d.max(2.0).ln();
    if sub_n > 1 {
        mq -= 4.342_944_819_032_518 * f64::from(sub_n).ln();
    }
    mq.round().clamp(0.0, 60.0) as u8
}

/// Classify descending-score-ordered chains for one query into primary (`0`), secondary (`1`),
/// and non-overlapping supplementary (`2`) roles, populating `out_sub_scores` and `out_mapq`.
pub(crate) fn classify_ordered_chains<F>(
    n: usize,
    mask_level: f64,
    get_chain: F,
    out_roles: &mut Vec<u8>,
    out_sub_scores: &mut Vec<i32>,
    out_mapq: &mut Vec<u8>,
) where
    F: Fn(usize) -> (i32, i32, i32, i32),
{
    out_roles.clear();
    out_sub_scores.clear();
    out_mapq.clear();
    if n == 0 {
        return;
    }
    if n == 1 {
        let (sc, _, _, cnt) = get_chain(0);
        out_roles.push(CHAIN_ROLE_PRIMARY);
        out_sub_scores.push(0);
        out_mapq.push(compute_chain_mapq(sc, 0, cnt, 0));
        return;
    }
    out_roles.resize(n, CHAIN_ROLE_PRIMARY);
    out_sub_scores.resize(n, 0);
    out_mapq.resize(n, 0);
    let mut sub_counts = vec![0u32; n];
    let mut has_primary = false;

    for i in 0..n {
        let (sc_i, qs_i, qe_i, _) = get_chain(i);
        let len_i = (qe_i - qs_i).max(1);
        let mut parent: Option<(usize, i32)> = None;
        for j in 0..i {
            if out_roles[j] == CHAIN_ROLE_SECONDARY {
                continue;
            }
            let (sc_j, qs_j, qe_j, _) = get_chain(j);
            let ovl = qe_i.min(qe_j) - qs_i.max(qs_j);
            if ovl > 0 {
                let min_len = len_i.min((qe_j - qs_j).max(1));
                if f64::from(ovl) >= mask_level * f64::from(min_len) {
                    parent = Some((j, sc_j));
                    break;
                }
            }
        }
        if let Some((pj, sc_p)) = parent {
            out_roles[i] = CHAIN_ROLE_SECONDARY;
            out_sub_scores[pj] = out_sub_scores[pj].max(sc_i);
            sub_counts[pj] += 1;
            out_sub_scores[i] = sc_p;
        } else if !has_primary {
            out_roles[i] = CHAIN_ROLE_PRIMARY;
            has_primary = true;
        } else {
            out_roles[i] = CHAIN_ROLE_SUPPLEMENTARY;
        }
    }

    for i in 0..n {
        if out_roles[i] != CHAIN_ROLE_SECONDARY {
            let (sc_i, _, _, cnt_i) = get_chain(i);
            out_mapq[i] = compute_chain_mapq(sc_i, out_sub_scores[i], cnt_i, sub_counts[i]);
        }
    }
}

pub(crate) fn log2_lut() -> &'static [f64; 8192] {
    static LUT: OnceLock<Box<[f64; 8192]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut arr = Box::new([1.0f64; 8192]);
        for k in 2..8192 {
            arr[k] = (k as f64).log2();
        }
        arr
    })
}

#[inline(always)]
pub(crate) fn fast_log2(l_gap: usize, lut: &[f64; 8192]) -> f64 {
    if l_gap < 2 {
        1.0
    } else if l_gap < 8192 {
        unsafe { *lut.get_unchecked(l_gap) }
    } else {
        (l_gap as f64).log2()
    }
}

#[derive(Copy, Clone)]
pub(crate) struct AnchorRow {
    pub(crate) q_idx: u32,
    pub(crate) t_idx: u32,
    pub(crate) q_pos: i32,
    pub(crate) t_pos: i32,
    pub(crate) span: u16,
    pub(crate) strand: i8,
}

#[derive(Default)]
pub(crate) struct ChainDpScratch {
    dp_f: Vec<i32>,
    dp_p: Vec<i32>,
    dp_v: Vec<i32>,
    used: Vec<u8>,
    order: Vec<usize>,
    chain_nodes: Vec<usize>,
}

#[derive(Copy, Clone)]
pub(crate) struct RawChain {
    pub(crate) t_id: u32,
    pub(crate) strand: i8,
    pub(crate) score: i32,
    pub(crate) qs: i32,
    pub(crate) qe: i32,
    pub(crate) ts: i32,
    pub(crate) te: i32,
    pub(crate) anchor_off: usize,
    pub(crate) anchor_len: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn chain_anchor_slice(
    slice: &[AnchorRow],
    q_tot_len: i32,
    has_qlens: bool,
    max_dist_x: i32,
    max_dist_y: i32,
    max_band: i32,
    min_cnt: usize,
    min_score: i32,
    gap_scale: f64,
    max_skip: usize,
    lut: &[f64; 8192],
    sc: &mut ChainDpScratch,
    chains_out: &mut Vec<RawChain>,
    aq_out: &mut Vec<i32>,
    at_out: &mut Vec<i32>,
    asp_out: &mut Vec<u16>,
) {
    let m = slice.len();
    if m < min_cnt {
        return;
    }
    sc.dp_f.clear();
    sc.dp_f.resize(m, 0);
    sc.dp_p.clear();
    sc.dp_p.resize(m, -1);
    sc.dp_v.clear();
    sc.dp_v.resize(m, 0);
    sc.used.clear();
    sc.used.resize(m, 0);

    for i in 0..m {
        let row_i = unsafe { *slice.get_unchecked(i) };
        let qi = row_i.q_pos;
        let ti = row_i.t_pos;
        let wi = i32::from(row_i.span).max(1);
        let wi_f = f64::from(wi);
        let mut max_f = wi;
        let mut max_j = -1i32;
        let mut n_skip = 0usize;

        for j in (0..i).rev() {
            let row_j = unsafe { *slice.get_unchecked(j) };
            let dx = ti - row_j.t_pos;
            if dx > max_dist_x {
                break;
            }
            if dx <= 0 {
                continue;
            }
            let dy = qi - row_j.q_pos;
            if dy <= 0 || dy > max_dist_y {
                continue;
            }
            let l_gap = (dy - dx).abs();
            if l_gap > max_band {
                continue;
            }
            let alpha = dx.min(dy).min(wi);
            let beta = if l_gap == 0 {
                0
            } else {
                let log_l = fast_log2(l_gap as usize, lut);
                (gap_scale * (0.01 * wi_f * f64::from(l_gap) + 0.5 * log_l)) as i32
            };
            let cand = unsafe { *sc.dp_f.get_unchecked(j) } + alpha - beta;
            if cand > max_f {
                max_f = cand;
                max_j = j as i32;
                n_skip = n_skip.saturating_sub(1);
            } else if unsafe { *sc.dp_v.get_unchecked(j) == *sc.dp_f.get_unchecked(j) } {
                n_skip += 1;
                if n_skip > max_skip {
                    break;
                }
            }
        }

        unsafe {
            *sc.dp_f.get_unchecked_mut(i) = max_f;
            *sc.dp_p.get_unchecked_mut(i) = max_j;
            *sc.dp_v.get_unchecked_mut(i) = max_f;
            if max_j >= 0 {
                let mj = max_j as usize;
                if *sc.dp_v.get_unchecked(mj) < max_f {
                    *sc.dp_v.get_unchecked_mut(mj) = max_f;
                }
            }
        }
    }

    sc.order.clear();
    sc.order.extend(0..m);
    sc.order
        .sort_unstable_by(|&a, &b| sc.dp_f[b].cmp(&sc.dp_f[a]).then_with(|| a.cmp(&b)));

    let first_row = slice[0];
    for idx in 0..sc.order.len() {
        let tip = sc.order[idx];
        if sc.used[tip] != 0 || sc.dp_f[tip] < min_score {
            continue;
        }
        let mut curr = tip as i32;
        let mut cnt = 0usize;
        let mut stop_node = -1i32;
        while curr >= 0 {
            let cu = curr as usize;
            if sc.used[cu] != 0 {
                stop_node = curr;
                break;
            }
            cnt += 1;
            curr = sc.dp_p[cu];
        }
        let chain_sc = sc.dp_f[tip]
            - if stop_node >= 0 {
                sc.dp_f[stop_node as usize]
            } else {
                0
            };
        if cnt >= min_cnt && chain_sc >= min_score {
            sc.chain_nodes.clear();
            let mut c2 = tip as i32;
            while c2 >= 0 && c2 != stop_node {
                let cu = c2 as usize;
                sc.used[cu] = 1;
                sc.chain_nodes.push(cu);
                c2 = sc.dp_p[cu];
            }
            sc.chain_nodes.reverse();

            let first_a = slice[*sc.chain_nodes.first().unwrap()];
            let last_a = slice[*sc.chain_nodes.last().unwrap()];
            let raw_qs = first_a.q_pos;
            let raw_qe = last_a.q_pos + i32::from(last_a.span);
            let (qs, qe) = if first_row.strand < 0 && has_qlens && q_tot_len >= raw_qe {
                (q_tot_len - raw_qe, q_tot_len - raw_qs)
            } else {
                (raw_qs, raw_qe)
            };
            let a_off = aq_out.len();
            for &ai in &sc.chain_nodes {
                let r = slice[ai];
                aq_out.push(r.q_pos);
                at_out.push(r.t_pos);
                asp_out.push(r.span);
            }
            chains_out.push(RawChain {
                t_id: first_row.t_idx,
                strand: first_row.strand,
                score: chain_sc,
                qs,
                qe,
                ts: first_a.t_pos,
                te: last_a.t_pos + i32::from(last_a.span),
                anchor_off: a_off,
                anchor_len: cnt,
            });
        }
    }
}

struct PairChainOut {
    q_id: u32,
    t_id: u32,
    strand: i8,
    scores: Vec<i32>,
    q_starts: Vec<i32>,
    q_ends: Vec<i32>,
    t_starts: Vec<i32>,
    t_ends: Vec<i32>,
    lengths: Vec<i32>,
    aq: Vec<i32>,
    at: Vec<i32>,
    asp: Vec<u16>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_chain_anchors(
    n_anchors: usize,
    q_indices_ptr: *const u32,
    t_indices_ptr: *const u32,
    q_pos_ptr: *const i32,
    t_pos_ptr: *const i32,
    spans_ptr: *const u16,
    strands_ptr: *const i8,
    q_seq_lens_ptr: *const i32,
    n_q_seqs: usize,
    max_dist_x: i32,
    max_dist_y: i32,
    max_band: i32,
    min_cnt: usize,
    min_score: i32,
    gap_scale: f64,
    max_skip: usize,
    mask_level: f64,
    out: *mut BlChainsResult,
) {
    if out.is_null() {
        return;
    }
    if n_anchors == 0 {
        unsafe {
            *out = BlChainsResult::empty();
        }
        return;
    }

    let q_indices = unsafe { slice_or_empty(q_indices_ptr, n_anchors) };
    let t_indices = unsafe { slice_or_empty(t_indices_ptr, n_anchors) };
    let q_pos_in = unsafe { slice_or_empty(q_pos_ptr, n_anchors) };
    let t_pos_in = unsafe { slice_or_empty(t_pos_ptr, n_anchors) };
    let spans_in = unsafe { slice_or_empty(spans_ptr, n_anchors) };
    let strands_in = unsafe { slice_or_empty(strands_ptr, n_anchors) };
    let q_seq_lens = unsafe { slice_or_empty(q_seq_lens_ptr, n_q_seqs) };
    let has_qlens = !q_seq_lens.is_empty();

    let mut is_sorted = true;
    for i in 1..n_anchors {
        let qp = (
            q_indices[i - 1],
            t_indices[i - 1],
            -strands_in[i - 1],
            t_pos_in[i - 1],
            q_pos_in[i - 1],
        );
        let qc = (
            q_indices[i],
            t_indices[i],
            -strands_in[i],
            t_pos_in[i],
            q_pos_in[i],
        );
        if qc < qp {
            is_sorted = false;
            break;
        }
    }

    let mut rows: Vec<AnchorRow> = (0..n_anchors)
        .map(|i| AnchorRow {
            q_idx: q_indices[i],
            t_idx: t_indices[i],
            q_pos: q_pos_in[i],
            t_pos: t_pos_in[i],
            span: spans_in[i],
            strand: strands_in[i],
        })
        .collect();
    if !is_sorted {
        rows.sort_unstable_by(|a, b| {
            (a.q_idx, a.t_idx, -a.strand, a.t_pos, a.q_pos)
                .cmp(&(b.q_idx, b.t_idx, -b.strand, b.t_pos, b.q_pos))
        });
    }

    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(256);
    let mut r_start = 0usize;
    for i in 1..n_anchors {
        let prev = rows[i - 1];
        let curr = rows[i];
        if curr.q_idx != prev.q_idx || curr.t_idx != prev.t_idx || curr.strand != prev.strand {
            if i - r_start >= min_cnt {
                runs.push((r_start, i));
            }
            r_start = i;
        }
    }
    if n_anchors - r_start >= min_cnt {
        runs.push((r_start, n_anchors));
    }

    let n_pairs = runs.len();
    if n_pairs == 0 {
        unsafe {
            *out = BlChainsResult::empty();
        }
        return;
    }

    let lut = log2_lut();
    let pair_outs: Vec<Option<PairChainOut>> = parallel_map_init(
        n_pairs,
        || (ChainDpScratch::default(), Vec::<RawChain>::new()),
        |(dp_sc, raw_chains), p_idx| {
            let (start, end) = runs[p_idx];
            let slice = &rows[start..end];
            if slice.len() < min_cnt {
                return None;
            }
            let first_row = slice[0];
            let q_tot_len = if has_qlens && (first_row.q_idx as usize) < q_seq_lens.len() {
                q_seq_lens[first_row.q_idx as usize]
            } else {
                0
            };
            raw_chains.clear();
            let mut aq = Vec::new();
            let mut at = Vec::new();
            let mut asp = Vec::new();
            chain_anchor_slice(
                slice, q_tot_len, has_qlens, max_dist_x, max_dist_y, max_band, min_cnt, min_score,
                gap_scale, max_skip, lut, dp_sc, raw_chains, &mut aq, &mut at, &mut asp,
            );
            if raw_chains.is_empty() {
                return None;
            }
            let n_c = raw_chains.len();
            let mut pout = PairChainOut {
                q_id: first_row.q_idx,
                t_id: first_row.t_idx,
                strand: first_row.strand,
                scores: Vec::with_capacity(n_c),
                q_starts: Vec::with_capacity(n_c),
                q_ends: Vec::with_capacity(n_c),
                t_starts: Vec::with_capacity(n_c),
                t_ends: Vec::with_capacity(n_c),
                lengths: Vec::with_capacity(n_c),
                aq,
                at,
                asp,
            };
            for rc in raw_chains.iter() {
                pout.scores.push(rc.score);
                pout.q_starts.push(rc.qs);
                pout.q_ends.push(rc.qe);
                pout.t_starts.push(rc.ts);
                pout.t_ends.push(rc.te);
                pout.lengths.push(rc.anchor_len as i32);
            }
            Some(pout)
        },
    );

    let mut total_chains = 0usize;
    let mut total_anchors = 0usize;
    let mut unwrapped: Vec<PairChainOut> = Vec::with_capacity(n_pairs);
    for p in pair_outs.into_iter().flatten() {
        total_chains += p.scores.len();
        total_anchors += p.aq.len();
        unwrapped.push(p);
    }
    if total_chains == 0 {
        unsafe {
            *out = BlChainsResult::empty();
        }
        return;
    }

    let mut out_q = Vec::with_capacity(total_chains);
    let mut out_t = Vec::with_capacity(total_chains);
    let mut out_scores = Vec::with_capacity(total_chains);
    let mut out_qs = Vec::with_capacity(total_chains);
    let mut out_qe = Vec::with_capacity(total_chains);
    let mut out_qst = Vec::with_capacity(total_chains);
    let mut out_ts = Vec::with_capacity(total_chains);
    let mut out_te = Vec::with_capacity(total_chains);
    let mut out_tst = Vec::with_capacity(total_chains);
    let mut out_offs = Vec::with_capacity(total_chains);
    let mut out_lens = Vec::with_capacity(total_chains);
    let mut out_aq = Vec::with_capacity(total_anchors);
    let mut out_at = Vec::with_capacity(total_anchors);
    let mut out_asp = Vec::with_capacity(total_anchors);

    for p in unwrapped {
        let t_st: i8 = if p.strand == 0 { 0 } else { 1 };
        let nc = p.scores.len();
        let mut cur_off = out_aq.len() as i32;
        for c in 0..nc {
            out_q.push(p.q_id);
            out_t.push(p.t_id);
            out_scores.push(p.scores[c]);
            out_qs.push(p.q_starts[c]);
            out_qe.push(p.q_ends[c]);
            out_qst.push(p.strand);
            out_ts.push(p.t_starts[c]);
            out_te.push(p.t_ends[c]);
            out_tst.push(t_st);
            let clen = p.lengths[c];
            out_offs.push(cur_off);
            out_lens.push(clen);
            cur_off += clen;
        }
        out_aq.extend_from_slice(&p.aq);
        out_at.extend_from_slice(&p.at);
        out_asp.extend_from_slice(&p.asp);
    }

    let mut is_primary = vec![1u8; total_chains];
    let mut sub_scores = vec![0i32; total_chains];
    let mut mapq = vec![0u8; total_chains];
    {
        let mut rs = 0usize;
        let mut ord: Vec<usize> = Vec::new();
        let mut roles: Vec<u8> = Vec::new();
        let mut ord_subs: Vec<i32> = Vec::new();
        let mut ord_mq: Vec<u8> = Vec::new();
        while rs < total_chains {
            let q_id = out_q[rs];
            let mut re = rs + 1;
            while re < total_chains && out_q[re] == q_id {
                re += 1;
            }
            ord.clear();
            ord.extend(rs..re);
            if ord.len() > 1 {
                ord.sort_by(|&a, &b| out_scores[b].cmp(&out_scores[a]).then_with(|| a.cmp(&b)));
            }
            classify_ordered_chains(
                ord.len(),
                mask_level,
                |a| {
                    let idx = ord[a];
                    (out_scores[idx], out_qs[idx], out_qe[idx], out_lens[idx])
                },
                &mut roles,
                &mut ord_subs,
                &mut ord_mq,
            );
            for (a, &idx) in ord.iter().enumerate() {
                is_primary[idx] = u8::from(roles[a] != CHAIN_ROLE_SECONDARY);
                sub_scores[idx] = ord_subs[a];
                mapq[idx] = ord_mq[a];
            }
            rs = re;
        }
    }

    unsafe {
        *out = BlChainsResult {
            n_chains: total_chains,
            query_indices: BlBuf::from_vec(out_q),
            target_indices: BlBuf::from_vec(out_t),
            scores: BlBuf::from_vec(out_scores),
            sub_scores: BlBuf::from_vec(sub_scores),
            mapq: BlBuf::from_vec(mapq),
            query_intervals: BlIntervalsResult::from_vecs(out_qs, out_qe, out_qst),
            target_intervals: BlIntervalsResult::from_vecs(out_ts, out_te, out_tst),
            is_primary: BlBuf::from_vec(is_primary),
            offsets: BlBuf::from_vec(out_offs),
            lengths: BlBuf::from_vec(out_lens),
            anchor_q_pos: BlBuf::from_vec(out_aq),
            anchor_t_pos: BlBuf::from_vec(out_at),
            anchor_spans: BlBuf::from_vec(out_asp),
        };
    }
}
