//! Pileup interval coverage summaries (`bl_pileup_interval_stats`).

use crate::soa::buf::slice_or_empty;
use crate::soa::pool::{SendMutPtr, parallel_for};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pileup_interval_stats(
    counts_fwd_ptr: *const u32,
    counts_rev_ptr: *const u32,
    del_fwd_ptr: *const u32,
    del_rev_ptr: *const u32,
    total_pos: usize,
    n_syms: usize,
    tgt_offsets_ptr: *const i32,
    tgt_lengths_ptr: *const i32,
    n_targets: usize,
    seq_idx_ptr: *const i32,
    starts_ptr: *const i32,
    ends_ptr: *const i32,
    n_intervals: usize,
    min_depth: u32,
    include_deletions: u8,
    out_mean_depths: *mut f64,
    out_breadths: *mut f64,
    out_min_depths: *mut u32,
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
    let seq_idx = unsafe { slice_or_empty(seq_idx_ptr, n_intervals) };
    let starts = unsafe { slice_or_empty(starts_ptr, n_intervals) };
    let ends = unsafe { slice_or_empty(ends_ptr, n_intervals) };

    let inc_del = include_deletions != 0;
    let req_d = min_depth.max(1);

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
            unsafe {
                *cd_ptr.ptr().add(p) = d;
            }
        }
    });

    let p_md = SendMutPtr(out_mean_depths);
    let p_br = SendMutPtr(out_breadths);
    let p_mn = SendMutPtr(out_min_depths);

    parallel_for(n_intervals, 64, |is, ie| {
        for k in is..ie {
            let write_zero = || unsafe {
                if !p_md.ptr().is_null() {
                    *p_md.ptr().add(k) = 0.0;
                }
                if !p_br.ptr().is_null() {
                    *p_br.ptr().add(k) = 0.0;
                }
                if !p_mn.ptr().is_null() {
                    *p_mn.ptr().add(k) = 0;
                }
            };
            let ti = seq_idx.get(k).copied().unwrap_or(-1);
            if ti < 0 || (ti as usize) >= n_targets {
                write_zero();
                continue;
            }
            let t_u = ti as usize;
            let t_len = t_lens.get(t_u).copied().unwrap_or(0).max(0) as usize;
            let s = starts.get(k).copied().unwrap_or(0).max(0) as usize;
            let e = (ends.get(k).copied().unwrap_or(0).max(0) as usize).min(t_len);
            if e <= s {
                write_zero();
                continue;
            }
            let g_off_i = t_offs.get(t_u).copied().unwrap_or(-1);
            if g_off_i < 0 {
                write_zero();
                continue;
            }
            let g_off = g_off_i as usize;
            let Some(slice) = g_off
                .checked_add(s)
                .zip(g_off.checked_add(e))
                .and_then(|(gs, ge)| col_depths.get(gs..ge))
            else {
                write_zero();
                continue;
            };
            let mut sum_d = 0u64;
            let mut covered = 0usize;
            let mut min_d = u32::MAX;
            for &d in slice {
                sum_d += u64::from(d);
                if d >= req_d {
                    covered += 1;
                }
                if d < min_d {
                    min_d = d;
                }
            }
            let span_f = (e - s) as f64;
            unsafe {
                if !p_md.ptr().is_null() {
                    *p_md.ptr().add(k) = (sum_d as f64) / span_f;
                }
                if !p_br.ptr().is_null() {
                    *p_br.ptr().add(k) = (covered as f64) / span_f;
                }
                if !p_mn.ptr().is_null() {
                    *p_mn.ptr().add(k) = if min_d == u32::MAX { 0 } else { min_d };
                }
            }
        }
    });
}
