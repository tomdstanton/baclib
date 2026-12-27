//! Parallel physical junction-bridging support and soft-clip / split-read breakpoint clustering.

use crate::seq::align::mapper::{MAP_FLAG_PROPER_PAIR, MAP_FLAG_SUPPLEMENTARY};
use crate::seq::align::pileup::coverage::{CovSeg, build_target_depth_profile};
use crate::soa::buf::{BlBuf, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map};

#[repr(C)]
pub struct BlBreakpointsResult {
    pub n_breakpoints: usize,
    pub target_indices: BlBuf,
    pub positions: BlBuf,
    pub left_clip_counts: BlBuf,
    pub right_clip_counts: BlBuf,
    pub split_counts: BlBuf,
    pub local_depths: BlBuf,
    pub weighted_supports: BlBuf,
    pub clip_fractions: BlBuf,
}

impl BlBreakpointsResult {
    #[inline]
    const fn empty() -> Self {
        Self {
            n_breakpoints: 0,
            target_indices: BlBuf::empty::<u32>(),
            positions: BlBuf::empty::<i32>(),
            left_clip_counts: BlBuf::empty::<u32>(),
            right_clip_counts: BlBuf::empty::<u32>(),
            split_counts: BlBuf::empty::<u32>(),
            local_depths: BlBuf::empty::<f32>(),
            weighted_supports: BlBuf::empty::<f32>(),
            clip_fractions: BlBuf::empty::<f32>(),
        }
    }
}

#[derive(Copy, Clone)]
struct JuncAln {
    q_idx: u32,
    ts: i32,
    te: i32,
    pair_id: i32,
    info: u16,
    weight: f32,
}

#[inline]
fn overlap_len(a_s: i32, a_e: i32, b_s: i32, b_e: i32) -> i32 {
    (a_e.min(b_e) - a_s.max(b_s)).max(0)
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_read_mappings_junctions(
    n_mappings: usize,
    map_query_ptr: *const u32,
    map_target_ptr: *const u32,
    map_tstart_ptr: *const i32,
    map_tend_ptr: *const i32,
    map_pair_id_ptr: *const i32,
    map_info_ptr: *const u16,
    map_mapq_ptr: *const u8,
    map_weight_ptr: *const f32,
    n_junctions: usize,
    j_target_ptr: *const u32,
    j_ls_ptr: *const i32,
    j_le_ptr: *const i32,
    j_rs_ptr: *const i32,
    j_re_ptr: *const i32,
    min_anchor_bp: i32,
    min_mapq: u8,
    out_spanning_reads: *mut u32,
    out_spanning_pairs: *mut u32,
    out_template_counts: *mut u32,
    out_weighted_supports: *mut f32,
) {
    if n_junctions == 0
        || (out_spanning_reads.is_null()
            && out_spanning_pairs.is_null()
            && out_template_counts.is_null()
            && out_weighted_supports.is_null())
    {
        return;
    }

    let j_t = unsafe { slice_or_empty(j_target_ptr, n_junctions) };
    let j_ls = unsafe { slice_or_empty(j_ls_ptr, n_junctions) };
    let j_le = unsafe { slice_or_empty(j_le_ptr, n_junctions) };
    let j_rs = unsafe { slice_or_empty(j_rs_ptr, n_junctions) };
    let j_re = unsafe { slice_or_empty(j_re_ptr, n_junctions) };

    let m_q = unsafe { slice_or_empty(map_query_ptr, n_mappings) };
    let m_t = unsafe { slice_or_empty(map_target_ptr, n_mappings) };
    let m_ts = unsafe { slice_or_empty(map_tstart_ptr, n_mappings) };
    let m_te = unsafe { slice_or_empty(map_tend_ptr, n_mappings) };
    let m_pid = unsafe { slice_or_empty(map_pair_id_ptr, n_mappings) };
    let m_info = unsafe { slice_or_empty(map_info_ptr, n_mappings) };
    let m_mq = unsafe { slice_or_empty(map_mapq_ptr, n_mappings) };
    let m_w = unsafe { slice_or_empty(map_weight_ptr, n_mappings) };

    let max_j_tid = j_t
        .iter()
        .copied()
        .max()
        .map_or(0, |t| (t as usize).saturating_add(1));
    let max_m_tid = m_t
        .iter()
        .copied()
        .max()
        .map_or(0, |t| (t as usize).saturating_add(1));
    let max_tid = max_j_tid.min(max_m_tid);

    let mut per_t_reads: Vec<Vec<JuncAln>> = vec![Vec::new(); max_tid];
    for i in 0..n_mappings {
        let tid = m_t[i] as usize;
        if tid >= max_tid || m_mq[i] < min_mapq || m_w[i] <= 0.0 || m_te[i] <= m_ts[i] {
            continue;
        }
        per_t_reads[tid].push(JuncAln {
            q_idx: m_q[i],
            ts: m_ts[i],
            te: m_te[i],
            pair_id: m_pid[i],
            info: m_info[i],
            weight: m_w[i],
        });
    }

    // Sort per-target reads by `ts` and build `lo`-sorted proper-pair envelopes with max spans
    // so each junction binary-searches only candidate overlapping alignments in O(log M).
    let reads_ptr = SendMutPtr(per_t_reads.as_mut_ptr());
    let per_t_meta: Vec<(i64, Vec<(i32, i32, i32, f32)>, i64)> = parallel_map(max_tid, |tid| {
        let reads = unsafe { &mut *reads_ptr.ptr().add(tid) };
        let mut p_rows: Vec<JuncAln> = reads
            .iter()
            .copied()
            .filter(|r| r.pair_id >= 0 && (r.info & MAP_FLAG_PROPER_PAIR) != 0)
            .collect();
        reads.sort_unstable_by_key(|r| r.ts);
        let max_r_span = reads
            .iter()
            .map(|r| i64::from(r.te) - i64::from(r.ts))
            .max()
            .unwrap_or(0);

        p_rows.sort_unstable_by_key(|r| r.pair_id);
        let mut env: Vec<(i32, i32, i32, f32)> = Vec::new();
        let mut i = 0usize;
        while i < p_rows.len() {
            let pid = p_rows[i].pair_id;
            let mut j = i + 1;
            let mut lo = p_rows[i].ts;
            let mut hi = p_rows[i].te;
            let mut w = p_rows[i].weight;
            while j < p_rows.len() && p_rows[j].pair_id == pid {
                lo = lo.min(p_rows[j].ts);
                hi = hi.max(p_rows[j].te);
                w = w.max(p_rows[j].weight);
                j += 1;
            }
            if j - i >= 2 {
                env.push((pid, lo, hi, w));
            }
            i = j;
        }
        env.sort_unstable_by_key(|p| p.1);
        let max_p_span = env
            .iter()
            .map(|&(_, lo, hi, _)| i64::from(hi) - i64::from(lo))
            .max()
            .unwrap_or(0);
        (max_r_span, env, max_p_span)
    });

    let anchor_min = min_anchor_bp.max(1);
    let p_sr = SendMutPtr(out_spanning_reads);
    let p_sp = SendMutPtr(out_spanning_pairs);
    let p_tc = SendMutPtr(out_template_counts);
    let p_ws = SendMutPtr(out_weighted_supports);

    parallel_for(n_junctions, 32, |js, je| {
        let mut templates: Vec<(i64, f32)> = Vec::new();
        for ji in js..je {
            let tid = j_t[ji] as usize;
            let (span_reads, span_pairs, tmpl_cnt, w_sum) = if tid >= max_tid {
                (0u32, 0u32, 0u32, 0.0f32)
            } else {
                let ls = j_ls[ji];
                let le = j_le[ji];
                let rs = j_rs[ji];
                let re = j_re[ji];
                let need_te = i64::from(ls.max(rs)) + i64::from(anchor_min);
                let max_ts = i64::from(le.min(re)) - i64::from(anchor_min);

                let mut sr = 0u32;
                let mut sp = 0u32;
                templates.clear();

                let reads = &per_t_reads[tid];
                let (max_r_span, ref pairs, max_p_span) = per_t_meta[tid];
                let min_r_ts = need_te - max_r_span;
                if !reads.is_empty() && min_r_ts <= max_ts {
                    let lo_r = reads.partition_point(|r| i64::from(r.ts) < min_r_ts);
                    let hi_r = reads.partition_point(|r| i64::from(r.ts) <= max_ts);
                    for r in &reads[lo_r..hi_r] {
                        if overlap_len(r.ts, r.te, ls, le) >= anchor_min
                            && overlap_len(r.ts, r.te, rs, re) >= anchor_min
                        {
                            sr += 1;
                            let key = if r.pair_id >= 0 {
                                i64::from(r.pair_id)
                            } else {
                                -(i64::from(r.q_idx) + 1)
                            };
                            templates.push((key, r.weight));
                        }
                    }
                }

                let min_p_lo = need_te - max_p_span;
                if !pairs.is_empty() && min_p_lo <= max_ts {
                    let lo_p = pairs.partition_point(|p| i64::from(p.1) < min_p_lo);
                    let hi_p = pairs.partition_point(|p| i64::from(p.1) <= max_ts);
                    for &(pid, lo, hi, w) in &pairs[lo_p..hi_p] {
                        if overlap_len(lo, hi, ls, le) >= anchor_min
                            && overlap_len(lo, hi, rs, re) >= anchor_min
                        {
                            sp += 1;
                            templates.push((i64::from(pid), w));
                        }
                    }
                }

                templates.sort_unstable_by_key(|x| x.0);
                let mut tc = 0u32;
                let mut ws = 0.0f64;
                let mut i = 0usize;
                while i < templates.len() {
                    let k = templates[i].0;
                    let mut max_w = templates[i].1;
                    let mut j = i + 1;
                    while j < templates.len() && templates[j].0 == k {
                        max_w = max_w.max(templates[j].1);
                        j += 1;
                    }
                    tc += 1;
                    ws += f64::from(max_w);
                    i = j;
                }
                (sr, sp, tc, ws as f32)
            };
            unsafe {
                if !p_sr.ptr().is_null() {
                    *p_sr.ptr().add(ji) = span_reads;
                }
                if !p_sp.ptr().is_null() {
                    *p_sp.ptr().add(ji) = span_pairs;
                }
                if !p_tc.ptr().is_null() {
                    *p_tc.ptr().add(ji) = tmpl_cnt;
                }
                if !p_ws.ptr().is_null() {
                    *p_ws.ptr().add(ji) = w_sum;
                }
            }
        }
    });
}

#[derive(Copy, Clone)]
struct ClipEvent {
    pos: i32,
    kind: u8, // 0 = left clip, 1 = right clip, 2 = split boundary
    weight: f32,
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_read_mappings_breakpoints(
    n_targets: usize,
    target_lengths_ptr: *const i32,
    n_mappings: usize,
    map_query_ptr: *const u32,
    map_target_ptr: *const u32,
    map_tstart_ptr: *const i32,
    map_tend_ptr: *const i32,
    map_pair_id_ptr: *const i32,
    map_info_ptr: *const u16,
    map_mapq_ptr: *const u8,
    map_clip_left_ptr: *const u16,
    map_clip_right_ptr: *const u16,
    map_weight_ptr: *const f32,
    min_clip_len: u16,
    min_support: u32,
    merge_window: i32,
    min_mapq: u8,
    out: *mut BlBreakpointsResult,
) {
    if out.is_null() {
        return;
    }
    if n_targets == 0 || n_mappings == 0 {
        unsafe { *out = BlBreakpointsResult::empty() };
        return;
    }

    let t_lens = unsafe { slice_or_empty(target_lengths_ptr, n_targets) };
    let m_q = unsafe { slice_or_empty(map_query_ptr, n_mappings) };
    let m_t = unsafe { slice_or_empty(map_target_ptr, n_mappings) };
    let m_ts = unsafe { slice_or_empty(map_tstart_ptr, n_mappings) };
    let m_te = unsafe { slice_or_empty(map_tend_ptr, n_mappings) };
    let m_pid = unsafe { slice_or_empty(map_pair_id_ptr, n_mappings) };
    let m_info = unsafe { slice_or_empty(map_info_ptr, n_mappings) };
    let m_mq = unsafe { slice_or_empty(map_mapq_ptr, n_mappings) };
    let m_cl = unsafe { slice_or_empty(map_clip_left_ptr, n_mappings) };
    let m_cr = unsafe { slice_or_empty(map_clip_right_ptr, n_mappings) };
    let m_w = unsafe { slice_or_empty(map_weight_ptr, n_mappings) };

    // Identify queries that have a supplementary alignment so primary split edges count too.
    let mut split_queries: Vec<u32> = Vec::new();
    for i in 0..n_mappings {
        if (m_info[i] & MAP_FLAG_SUPPLEMENTARY) != 0 {
            split_queries.push(m_q[i]);
        }
    }
    split_queries.sort_unstable();
    split_queries.dedup();

    let mut per_t_events: Vec<Vec<ClipEvent>> = vec![Vec::new(); n_targets];
    let mut per_t_segs: Vec<Vec<CovSeg>> = vec![Vec::new(); n_targets];
    for i in 0..n_mappings {
        let tid = m_t[i] as usize;
        if tid >= n_targets || m_mq[i] < min_mapq || m_w[i] <= 0.0 || m_te[i] <= m_ts[i] {
            continue;
        }
        let w = m_w[i];
        per_t_segs[tid].push(CovSeg {
            start: m_ts[i],
            end: m_te[i],
            pair_id: m_pid[i],
            weight: w,
        });
        let is_split = (m_info[i] & MAP_FLAG_SUPPLEMENTARY) != 0
            || split_queries.binary_search(&m_q[i]).is_ok();
        if m_cl[i] >= min_clip_len {
            per_t_events[tid].push(ClipEvent {
                pos: m_ts[i],
                kind: 0,
                weight: w,
            });
            if is_split {
                per_t_events[tid].push(ClipEvent {
                    pos: m_ts[i],
                    kind: 2,
                    weight: w,
                });
            }
        }
        if m_cr[i] >= min_clip_len {
            per_t_events[tid].push(ClipEvent {
                pos: m_te[i],
                kind: 1,
                weight: w,
            });
            if is_split {
                per_t_events[tid].push(ClipEvent {
                    pos: m_te[i],
                    kind: 2,
                    weight: w,
                });
            }
        }
    }

    let win = merge_window.max(0);
    let min_sup = min_support.max(1);
    let evs_ptr = SendMutPtr(per_t_events.as_mut_ptr());
    let segs_ptr = SendMutPtr(per_t_segs.as_mut_ptr());
    let per_t_bps: Vec<Vec<(u32, i32, u32, u32, u32, f32, f32, f32)>> =
        parallel_map(n_targets, |tid| {
            let mut evs = core::mem::take(unsafe { &mut *evs_ptr.ptr().add(tid) });
            if evs.is_empty() {
                let _ = core::mem::take(unsafe { &mut *segs_ptr.ptr().add(tid) });
                return Vec::new();
            }
            evs.sort_unstable_by_key(|e| e.pos);
            let t_len = t_lens[tid].max(0) as usize;
            let mut segs = core::mem::take(unsafe { &mut *segs_ptr.ptr().add(tid) });
            let depth = build_target_depth_profile(t_len, &mut segs);

            let mut out_t = Vec::new();
            let mut i = 0usize;
            while i < evs.len() {
                let mut j = i + 1;
                while j < evs.len() && evs[j].pos - evs[j - 1].pos <= win {
                    j += 1;
                }
                let mut left_c = 0u32;
                let mut right_c = 0u32;
                let mut split_c = 0u32;
                let mut w_sup = 0.0f64;

                // Modal peak position within cluster [i..j).
                let mut best_pos = evs[i].pos;
                let mut best_cnt = 0usize;
                let mut k = i;
                while k < j {
                    let p = evs[k].pos;
                    let mut k2 = k;
                    let mut clip_cnt = 0usize;
                    while k2 < j && evs[k2].pos == p {
                        match evs[k2].kind {
                            0 => {
                                left_c += 1;
                                w_sup += f64::from(evs[k2].weight);
                                clip_cnt += 1;
                            }
                            1 => {
                                right_c += 1;
                                w_sup += f64::from(evs[k2].weight);
                                clip_cnt += 1;
                            }
                            _ => split_c += 1,
                        }
                        k2 += 1;
                    }
                    if clip_cnt > best_cnt {
                        best_cnt = clip_cnt;
                        best_pos = p;
                    }
                    k = k2;
                }

                let clip_tot = left_c + right_c;
                if clip_tot >= min_sup {
                    let d_idx = if t_len == 0 {
                        0
                    } else {
                        (best_pos.max(0) as usize).min(t_len - 1)
                    };
                    let d_left = if d_idx > 0 { depth[d_idx - 1] } else { 0.0 };
                    let d_at = if d_idx < depth.len() {
                        depth[d_idx]
                    } else {
                        0.0
                    };
                    let loc_d = d_at.max(d_left);
                    let denom = loc_d.max(w_sup as f32).max(1e-6);
                    let frac = ((w_sup as f32) / denom).clamp(0.0, 1.0);
                    out_t.push((
                        tid as u32,
                        best_pos,
                        left_c,
                        right_c,
                        split_c,
                        loc_d,
                        w_sup as f32,
                        frac,
                    ));
                }
                i = j;
            }
            out_t
        });

    let total: usize = per_t_bps.iter().map(Vec::len).sum();
    if total == 0 {
        unsafe { *out = BlBreakpointsResult::empty() };
        return;
    }

    let mut t_idx = Vec::with_capacity(total);
    let mut pos = Vec::with_capacity(total);
    let mut lc = Vec::with_capacity(total);
    let mut rc = Vec::with_capacity(total);
    let mut sc = Vec::with_capacity(total);
    let mut ld = Vec::with_capacity(total);
    let mut ws = Vec::with_capacity(total);
    let mut cf = Vec::with_capacity(total);
    for grp in per_t_bps {
        for (ti, p, l, r, s, d, w, f) in grp {
            t_idx.push(ti);
            pos.push(p);
            lc.push(l);
            rc.push(r);
            sc.push(s);
            ld.push(d);
            ws.push(w);
            cf.push(f);
        }
    }

    unsafe {
        *out = BlBreakpointsResult {
            n_breakpoints: total,
            target_indices: BlBuf::from_vec(t_idx),
            positions: BlBuf::from_vec(pos),
            left_clip_counts: BlBuf::from_vec(lc),
            right_clip_counts: BlBuf::from_vec(rc),
            split_counts: BlBuf::from_vec(sc),
            local_depths: BlBuf::from_vec(ld),
            weighted_supports: BlBuf::from_vec(ws),
            clip_fractions: BlBuf::from_vec(cf),
        };
    }
}
