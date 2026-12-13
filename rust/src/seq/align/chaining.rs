//! Collinear `minimap2`-style concave-gap anchor chaining with LUT-accelerated `log2` and thread-local DP scratch.

use std::sync::OnceLock;

use crate::soa::buf::{BlBuf, slice_or_empty};
use crate::soa::pool::parallel_map_init;

#[repr(C)]
pub struct BlChainsResult {
    pub n_chains: usize,
    pub query_indices: BlBuf,
    pub target_indices: BlBuf,
    pub scores: BlBuf,
    pub sub_scores: BlBuf,
    pub mapq: BlBuf,
    pub q_starts: BlBuf,
    pub q_ends: BlBuf,
    pub q_strands: BlBuf,
    pub t_starts: BlBuf,
    pub t_ends: BlBuf,
    pub t_strands: BlBuf,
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
            q_starts: BlBuf::empty::<i32>(),
            q_ends: BlBuf::empty::<i32>(),
            q_strands: BlBuf::empty::<i8>(),
            t_starts: BlBuf::empty::<i32>(),
            t_ends: BlBuf::empty::<i32>(),
            t_strands: BlBuf::empty::<i8>(),
            is_primary: BlBuf::empty::<u8>(),
            offsets: BlBuf::empty::<i32>(),
            lengths: BlBuf::empty::<i32>(),
            anchor_q_pos: BlBuf::empty::<i32>(),
            anchor_t_pos: BlBuf::empty::<i32>(),
            anchor_spans: BlBuf::empty::<u16>(),
        }
    }
}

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

fn log2_lut() -> &'static [f64; 8192] {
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
fn fast_log2(l_gap: usize, lut: &[f64; 8192]) -> f64 {
    if l_gap < 2 {
        1.0
    } else if l_gap < 8192 {
        unsafe { *lut.get_unchecked(l_gap) }
    } else {
        (l_gap as f64).log2()
    }
}

#[derive(Copy, Clone)]
struct AnchorRow {
    q_idx: u32,
    t_idx: u32,
    q_pos: i32,
    t_pos: i32,
    span: u16,
    strand: i8,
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
        || {
            (
                Vec::<i32>::new(),
                Vec::<i32>::new(),
                Vec::<i32>::new(),
                Vec::<u8>::new(),
                Vec::<usize>::new(),
                Vec::<usize>::new(),
            )
        },
        |(dp_f, dp_p, dp_v, used, order, chain_nodes), p_idx| {
            let (start, end) = runs[p_idx];
            let m = end - start;
            if m < min_cnt {
                return None;
            }
            let slice = &rows[start..end];
            dp_f.clear();
            dp_f.resize(m, 0);
            dp_p.clear();
            dp_p.resize(m, -1);
            dp_v.clear();
            dp_v.resize(m, 0);
            used.clear();
            used.resize(m, 0);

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
                    let sc = unsafe { *dp_f.get_unchecked(j) } + alpha - beta;
                    if sc > max_f {
                        max_f = sc;
                        max_j = j as i32;
                        n_skip = n_skip.saturating_sub(1);
                    } else if unsafe { *dp_v.get_unchecked(j) == *dp_f.get_unchecked(j) } {
                        n_skip += 1;
                        if n_skip > max_skip {
                            break;
                        }
                    }
                }

                unsafe {
                    *dp_f.get_unchecked_mut(i) = max_f;
                    *dp_p.get_unchecked_mut(i) = max_j;
                    *dp_v.get_unchecked_mut(i) = max_f;
                    if max_j >= 0 {
                        let mj = max_j as usize;
                        if *dp_v.get_unchecked(mj) < max_f {
                            *dp_v.get_unchecked_mut(mj) = max_f;
                        }
                    }
                }
            }

            order.clear();
            order.extend(0..m);
            order.sort_unstable_by(|&a, &b| dp_f[b].cmp(&dp_f[a]).then_with(|| a.cmp(&b)));

            let first_row = slice[0];
            let q_tot_len = if has_qlens && (first_row.q_idx as usize) < q_seq_lens.len() {
                q_seq_lens[first_row.q_idx as usize]
            } else {
                0
            };

            let mut pout = PairChainOut {
                q_id: first_row.q_idx,
                t_id: first_row.t_idx,
                strand: first_row.strand,
                scores: Vec::new(),
                q_starts: Vec::new(),
                q_ends: Vec::new(),
                t_starts: Vec::new(),
                t_ends: Vec::new(),
                lengths: Vec::new(),
                aq: Vec::new(),
                at: Vec::new(),
                asp: Vec::new(),
            };

            for &tip in order.iter() {
                if used[tip] != 0 || dp_f[tip] < min_score {
                    continue;
                }
                let mut curr = tip as i32;
                let mut cnt = 0usize;
                let mut stop_node = -1i32;
                while curr >= 0 {
                    let cu = curr as usize;
                    if used[cu] != 0 {
                        stop_node = curr;
                        break;
                    }
                    cnt += 1;
                    curr = dp_p[cu];
                }
                let chain_sc = dp_f[tip]
                    - if stop_node >= 0 {
                        dp_f[stop_node as usize]
                    } else {
                        0
                    };
                if cnt >= min_cnt && chain_sc >= min_score {
                    chain_nodes.clear();
                    let mut c2 = tip as i32;
                    while c2 >= 0 && c2 != stop_node {
                        let cu = c2 as usize;
                        used[cu] = 1;
                        chain_nodes.push(cu);
                        c2 = dp_p[cu];
                    }
                    chain_nodes.reverse();

                    let first_a = slice[*chain_nodes.first().unwrap()];
                    let last_a = slice[*chain_nodes.last().unwrap()];
                    let raw_qs = first_a.q_pos;
                    let raw_qe = last_a.q_pos + i32::from(last_a.span);
                    let (qs, qe) = if first_row.strand < 0 && has_qlens && q_tot_len >= raw_qe {
                        (q_tot_len - raw_qe, q_tot_len - raw_qs)
                    } else {
                        (raw_qs, raw_qe)
                    };

                    pout.scores.push(chain_sc);
                    pout.q_starts.push(qs);
                    pout.q_ends.push(qe);
                    pout.t_starts.push(first_a.t_pos);
                    pout.t_ends.push(last_a.t_pos + i32::from(last_a.span));
                    pout.lengths.push(cnt as i32);
                    for &ai in chain_nodes.iter() {
                        let r = slice[ai];
                        pout.aq.push(r.q_pos);
                        pout.at.push(r.t_pos);
                        pout.asp.push(r.span);
                    }
                }
            }

            if pout.scores.is_empty() {
                None
            } else {
                Some(pout)
            }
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
            out_offs.push(out_aq.len() as i32);
            out_lens.push(p.lengths[c]);
        }
        out_aq.extend_from_slice(&p.aq);
        out_at.extend_from_slice(&p.at);
        out_asp.extend_from_slice(&p.asp);
    }

    let mut is_primary = vec![1u8; total_chains];
    let mut sub_scores = vec![0i32; total_chains];
    let mut sub_counts = vec![0u32; total_chains];
    let mut mapq = vec![0u8; total_chains];
    {
        let mut rs = 0usize;
        let mut ord: Vec<usize> = Vec::new();
        while rs < total_chains {
            let q_id = out_q[rs];
            let mut re = rs + 1;
            while re < total_chains && out_q[re] == q_id {
                re += 1;
            }
            if re - rs == 1 {
                mapq[rs] = compute_chain_mapq(out_scores[rs], 0, out_lens[rs], 0);
            } else {
                ord.clear();
                ord.extend(rs..re);
                ord.sort_by(|&a, &b| out_scores[b].cmp(&out_scores[a]).then_with(|| a.cmp(&b)));
                for a in 0..ord.len() {
                    let idx_a = ord[a];
                    let qs_a = out_qs[idx_a];
                    let qe_a = out_qe[idx_a];
                    let len_a = (qe_a - qs_a).max(1);
                    let mut prim = 1u8;
                    for &idx_b in &ord[..a] {
                        if is_primary[idx_b] == 0 {
                            continue;
                        }
                        let ovl = qe_a.min(out_qe[idx_b]) - qs_a.max(out_qs[idx_b]);
                        if ovl > 0 {
                            let len_b = (out_qe[idx_b] - out_qs[idx_b]).max(1);
                            let min_len = len_a.min(len_b);
                            if f64::from(ovl) >= mask_level * f64::from(min_len) {
                                prim = 0;
                                sub_scores[idx_b] = sub_scores[idx_b].max(out_scores[idx_a]);
                                sub_counts[idx_b] += 1;
                                sub_scores[idx_a] = out_scores[idx_b];
                                break;
                            }
                        }
                    }
                    is_primary[idx_a] = prim;
                }
                for &idx_a in &ord {
                    if is_primary[idx_a] != 0 {
                        mapq[idx_a] = compute_chain_mapq(
                            out_scores[idx_a],
                            sub_scores[idx_a],
                            out_lens[idx_a],
                            sub_counts[idx_a],
                        );
                    }
                }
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
            q_starts: BlBuf::from_vec(out_qs),
            q_ends: BlBuf::from_vec(out_qe),
            q_strands: BlBuf::from_vec(out_qst),
            t_starts: BlBuf::from_vec(out_ts),
            t_ends: BlBuf::from_vec(out_te),
            t_strands: BlBuf::from_vec(out_tst),
            is_primary: BlBuf::from_vec(is_primary),
            offsets: BlBuf::from_vec(out_offs),
            lengths: BlBuf::from_vec(out_lens),
            anchor_q_pos: BlBuf::from_vec(out_aq),
            anchor_t_pos: BlBuf::from_vec(out_at),
            anchor_spans: BlBuf::from_vec(out_asp),
        };
    }
}
