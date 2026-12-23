//! Shared per-base depth profiles, paired-end interval splitting, and parallel interval coverage summaries.

use crate::soa::buf::slice_or_empty;
use crate::soa::pool::{SendMutPtr, parallel_for};

#[derive(Copy, Clone)]
pub(crate) struct CovSeg {
    pub start: i32,
    pub end: i32,
    pub pair_id: i32,
    pub weight: f32,
}

/// Split up to two mate intervals into disjoint non-overlapping segments, applying `max(w1, w2)`
/// and `min(q1 + q2, 60.0)` over any overlap so paired fragments are never double-counted.
#[inline]
pub(crate) fn add_pair_diff_spans<F>(
    span1: Option<(usize, usize)>,
    w1: f64,
    q1: f64,
    span2: Option<(usize, usize)>,
    w2: f64,
    q2: f64,
    mut emit: F,
) where
    F: FnMut(usize, usize, f64, f64),
{
    let s1 = span1.filter(|&(a, b)| b > a);
    let s2 = span2.filter(|&(a, b)| b > a);
    match (s1, s2) {
        (Some((a0, a1)), Some((b0, b1))) => {
            if a1 <= b0 || b1 <= a0 {
                emit(a0, a1, w1, q1);
                emit(b0, b1, w2, q2);
            } else {
                let ov_s = a0.max(b0);
                let ov_e = a1.min(b1);
                if a0 < ov_s {
                    emit(a0, ov_s, w1, q1);
                } else if b0 < ov_s {
                    emit(b0, ov_s, w2, q2);
                }
                emit(ov_s, ov_e, w1.max(w2), (q1 + q2).min(60.0));
                if a1 > ov_e {
                    emit(ov_e, a1, w1, q1);
                } else if b1 > ov_e {
                    emit(ov_e, b1, w2, q2);
                }
            }
        }
        (Some((a0, a1)), None) => emit(a0, a1, w1, q1),
        (None, Some((b0, b1))) => emit(b0, b1, w2, q2),
        (None, None) => {}
    }
}

/// Accumulate per-base weighted depth on a target of length `t_len` with paired-end overlap deduplication.
pub(crate) fn build_target_depth_profile(t_len: usize, segs: &mut [CovSeg]) -> Vec<f32> {
    if segs.is_empty() || t_len == 0 {
        return vec![0.0f32; t_len];
    }
    let mut diff = vec![0.0f32; t_len + 1];

    let add_span = |d: &mut [f32], s: i32, e: i32, w: f32| {
        let su = (s.max(0) as usize).min(t_len);
        let eu = (e.max(0) as usize).min(t_len);
        if eu > su && w > 0.0 {
            d[su] += w;
            d[eu] -= w;
        }
    };

    segs.sort_unstable_by(|a, b| {
        a.pair_id
            .cmp(&b.pair_id)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });

    let mut i = 0usize;
    while i < segs.len() {
        let pid = segs[i].pair_id;
        if pid < 0 {
            add_span(&mut diff, segs[i].start, segs[i].end, segs[i].weight);
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < segs.len() && segs[j].pair_id == pid {
            j += 1;
        }
        if j - i == 1 {
            add_span(&mut diff, segs[i].start, segs[i].end, segs[i].weight);
        } else {
            let mut cur_s = segs[i].start;
            let mut cur_e = segs[i].end;
            let mut cur_w = segs[i].weight;
            for seg in &segs[i + 1..j] {
                if seg.start < cur_e {
                    if seg.start > cur_s {
                        add_span(&mut diff, cur_s, seg.start, cur_w);
                    }
                    let ovl_e = cur_e.min(seg.end);
                    add_span(&mut diff, seg.start, ovl_e, cur_w.max(seg.weight));
                    if seg.end > cur_e {
                        cur_s = cur_e;
                        cur_e = seg.end;
                        cur_w = seg.weight;
                    } else {
                        cur_s = ovl_e;
                    }
                } else {
                    add_span(&mut diff, cur_s, cur_e, cur_w);
                    cur_s = seg.start;
                    cur_e = seg.end;
                    cur_w = seg.weight;
                }
            }
            if cur_e > cur_s {
                add_span(&mut diff, cur_s, cur_e, cur_w);
            }
        }
        i = j;
    }

    let mut depth = Vec::with_capacity(t_len);
    let mut acc = 0.0f32;
    for &delta in &diff[..t_len] {
        acc += delta;
        depth.push(acc.max(0.0));
    }
    depth
}

/// Reduce a contiguous per-base depth slice into `(mean_depth, breadth, min_depth)`.
#[inline]
pub(crate) fn summarize_depth_slice<T: Copy + Into<f64>>(
    slice: &[T],
    min_depth: f64,
) -> (f32, f32, f32) {
    if slice.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let len_f = slice.len() as f64;
    let mut sum = 0.0f64;
    let mut cov = 0usize;
    let mut min_d = f64::INFINITY;
    for &raw in slice {
        let d: f64 = raw.into();
        sum += d;
        if d >= min_depth {
            cov += 1;
        }
        if d < min_d {
            min_d = d;
        }
    }
    (
        (sum / len_f) as f32,
        (cov as f64 / len_f) as f32,
        if min_d.is_finite() { min_d as f32 } else { 0.0 },
    )
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pileup_interval_coverage(
    counts_fwd_ptr: *const u32,
    counts_rev_ptr: *const u32,
    del_fwd_ptr: *const u32,
    del_rev_ptr: *const u32,
    total_pos: usize,
    n_syms: usize,
    tgt_offsets_ptr: *const i32,
    tgt_lengths_ptr: *const i32,
    n_targets: usize,
    iv_target_ptr: *const u32,
    starts_ptr: *const i32,
    ends_ptr: *const i32,
    n_intervals: usize,
    min_depth: f32,
    include_deletions: u8,
    out_mean_depths: *mut f32,
    out_breadths: *mut f32,
    out_min_depths: *mut f32,
) {
    if n_intervals == 0
        || (out_mean_depths.is_null() && out_breadths.is_null() && out_min_depths.is_null())
    {
        return;
    }
    let cell_len = total_pos.saturating_mul(n_syms);
    let cf = unsafe { slice_or_empty(counts_fwd_ptr, cell_len) };
    let cr = unsafe { slice_or_empty(counts_rev_ptr, cell_len) };
    let df = unsafe { slice_or_empty(del_fwd_ptr, total_pos) };
    let dr = unsafe { slice_or_empty(del_rev_ptr, total_pos) };
    let t_offs = unsafe { slice_or_empty(tgt_offsets_ptr, n_targets) };
    let t_lens = unsafe { slice_or_empty(tgt_lengths_ptr, n_targets) };
    let iv_targets = unsafe { slice_or_empty(iv_target_ptr, n_intervals) };
    let starts = unsafe { slice_or_empty(starts_ptr, n_intervals) };
    let ends = unsafe { slice_or_empty(ends_ptr, n_intervals) };

    let inc_del = include_deletions != 0;
    let req_d = f64::from(min_depth.max(0.0));

    let mut col_depths = vec![0u32; total_pos];
    let cd_ptr = SendMutPtr(col_depths.as_mut_ptr());
    parallel_for(total_pos, 4096, |ps, pe| {
        for p in ps..pe {
            let base = p * n_syms;
            let mut d = 0u32;
            for s in 0..n_syms {
                let c_fwd = cf.get(base + s).copied().unwrap_or(0);
                let c_rev = cr.get(base + s).copied().unwrap_or(0);
                d = d.saturating_add(c_fwd).saturating_add(c_rev);
            }
            if inc_del {
                let d_fwd = df.get(p).copied().unwrap_or(0);
                let d_rev = dr.get(p).copied().unwrap_or(0);
                d = d.saturating_add(d_fwd).saturating_add(d_rev);
            }
            unsafe { *cd_ptr.ptr().add(p) = d };
        }
    });

    let p_md = SendMutPtr(out_mean_depths);
    let p_br = SendMutPtr(out_breadths);
    let p_mn = SendMutPtr(out_min_depths);

    parallel_for(n_intervals, 64, |is, ie| {
        for k in is..ie {
            let t_u = iv_targets.get(k).copied().unwrap_or(u32::MAX) as usize;
            let (md, br, mn) = if t_u < n_targets {
                let t_len = t_lens.get(t_u).copied().unwrap_or(0).max(0) as usize;
                let s = (starts.get(k).copied().unwrap_or(0).max(0) as usize).min(t_len);
                let e = (ends.get(k).copied().unwrap_or(0).max(0) as usize).min(t_len);
                let g_off_i = t_offs.get(t_u).copied().unwrap_or(-1);
                if e > s && g_off_i >= 0 {
                    let g_off = g_off_i as usize;
                    g_off
                        .checked_add(s)
                        .zip(g_off.checked_add(e))
                        .and_then(|(gs, ge)| col_depths.get(gs..ge))
                        .map_or((0.0, 0.0, 0.0), |sl| summarize_depth_slice(sl, req_d))
                } else {
                    (0.0, 0.0, 0.0)
                }
            } else {
                (0.0, 0.0, 0.0)
            };
            unsafe {
                if !p_md.ptr().is_null() {
                    *p_md.ptr().add(k) = md;
                }
                if !p_br.ptr().is_null() {
                    *p_br.ptr().add(k) = br;
                }
                if !p_mn.ptr().is_null() {
                    *p_mn.ptr().add(k) = mn;
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_mappings_interval_coverage(
    n_targets: usize,
    target_lengths_ptr: *const i32,
    n_mappings: usize,
    map_target_ptr: *const u32,
    map_tstart_ptr: *const i32,
    map_tend_ptr: *const i32,
    map_pair_id_ptr: *const i32,
    map_mapq_ptr: *const u8,
    map_weight_ptr: *const f32,
    n_intervals: usize,
    iv_target_ptr: *const u32,
    iv_start_ptr: *const i32,
    iv_end_ptr: *const i32,
    min_depth: f32,
    min_mapq: u8,
    use_weights_flag: u8,
    out_mean_depths: *mut f32,
    out_breadths: *mut f32,
    out_min_depths: *mut f32,
) {
    if n_intervals == 0
        || n_targets == 0
        || (out_mean_depths.is_null() && out_breadths.is_null() && out_min_depths.is_null())
    {
        return;
    }

    let t_lens = unsafe { slice_or_empty(target_lengths_ptr, n_targets) };
    let m_t = unsafe { slice_or_empty(map_target_ptr, n_mappings) };
    let m_ts = unsafe { slice_or_empty(map_tstart_ptr, n_mappings) };
    let m_te = unsafe { slice_or_empty(map_tend_ptr, n_mappings) };
    let m_pid = (!map_pair_id_ptr.is_null())
        .then(|| unsafe { slice_or_empty(map_pair_id_ptr, n_mappings) });
    let m_mq =
        (!map_mapq_ptr.is_null()).then(|| unsafe { slice_or_empty(map_mapq_ptr, n_mappings) });
    let m_w = (use_weights_flag != 0 && !map_weight_ptr.is_null())
        .then(|| unsafe { slice_or_empty(map_weight_ptr, n_mappings) });

    let iv_t = unsafe { slice_or_empty(iv_target_ptr, n_intervals) };
    let iv_s = unsafe { slice_or_empty(iv_start_ptr, n_intervals) };
    let iv_e = unsafe { slice_or_empty(iv_end_ptr, n_intervals) };
    let req_d = f64::from(min_depth);

    let mut per_target_segs: Vec<Vec<CovSeg>> = vec![Vec::new(); n_targets];
    for i in 0..n_mappings {
        let tid = m_t[i] as usize;
        if tid >= n_targets {
            continue;
        }
        let mq = m_mq.map_or(255, |m| m[i]);
        if mq != 255 && mq < min_mapq {
            continue;
        }
        let w = m_w.map_or(1.0f32, |ws| ws[i]);
        if !w.is_finite() || w <= 0.0 || m_te[i] <= m_ts[i] {
            continue;
        }
        per_target_segs[tid].push(CovSeg {
            start: m_ts[i],
            end: m_te[i],
            pair_id: m_pid.map_or(-1, |p| p[i]),
            weight: w,
        });
    }

    let mut per_target_ivs: Vec<Vec<usize>> = vec![Vec::new(); n_targets];
    for (k, &tid_u32) in iv_t.iter().enumerate() {
        let tid = tid_u32 as usize;
        if tid < n_targets {
            per_target_ivs[tid].push(k);
        }
    }

    let segs_ptr = SendMutPtr(per_target_segs.as_mut_ptr());
    let p_md = SendMutPtr(out_mean_depths);
    let p_br = SendMutPtr(out_breadths);
    let p_mn = SendMutPtr(out_min_depths);

    parallel_for(n_targets, 1, |ts, te| {
        for tid in ts..te {
            let ivs = &per_target_ivs[tid];
            if ivs.is_empty() {
                continue;
            }
            let t_len = t_lens[tid].max(0) as usize;
            let segs = unsafe { &mut *segs_ptr.ptr().add(tid) };
            let depth = build_target_depth_profile(t_len, segs);
            for &k in ivs {
                let s = (iv_s[k].max(0) as usize).min(t_len);
                let e = (iv_e[k].max(0) as usize).min(t_len);
                let (md, br, mn) = if e > s {
                    summarize_depth_slice(&depth[s..e], req_d)
                } else {
                    (0.0, 0.0, 0.0)
                };
                unsafe {
                    if !p_md.ptr().is_null() {
                        *p_md.ptr().add(k) = md;
                    }
                    if !p_br.ptr().is_null() {
                        *p_br.ptr().add(k) = br;
                    }
                    if !p_mn.ptr().is_null() {
                        *p_mn.ptr().add(k) = mn;
                    }
                }
            }
        }
    });
}
