//! Pileup interval coverage summaries (`bl_pileup_interval_stats`) and majority-vote consensus (`bl_pileup_consensus`).

use crate::seq::align::cigar::{
    OP_D, OP_EQ, OP_I, OP_M, OP_N, OP_S, OP_X, cigar_span, step_len_usize, step_op,
};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, parallel_for, parallel_map_init};
use crate::soa::simd::reverse_complement_into;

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

// Generalized Parallel CIGAR Pileup Consensus (`PairwiseAlignments.consensus`) ----------------------------------------

#[repr(C)]
pub struct BlConsensusResult {
    pub seqs: BlBuf,
    pub offsets: BlBuf,
    pub lengths: BlBuf,
    pub depths: BlBuf,
}

#[derive(Copy, Clone)]
struct InsEvent {
    t_pos: u32,
    buf_off: u32,
    len: u16,
}

#[derive(Default)]
struct ConsensusScratch {
    votes: Vec<u32>,
    span_diff: Vec<i32>,
    ins_events: Vec<InsEvent>,
    ins_bytes: Vec<u8>,
    q_rc_buf: Vec<u8>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_pileup_consensus(
    queries: BlSeqsView,
    targets: BlSeqsView,
    cigar_ops_ptr: *const u32,
    cigar_ops_len: usize,
    cigar_offs_ptr: *const i32,
    cigar_lens_ptr: *const i32,
    n_aln: usize,
    q_idx_ptr: *const u32,
    t_idx_ptr: *const u32,
    q_starts_ptr: *const i32,
    q_ends_ptr: *const i32,
    q_strands_ptr: *const i8,
    t_starts_ptr: *const i32,
    t_ends_ptr: *const i32,
    kmer_lut_ptr: *const u8,
    comp_lut_ptr: *const u8,
    symbols_ptr: *const u8,
    n_syms: usize,
    min_depth: u32,
    out: *mut BlConsensusResult,
) {
    if out.is_null() {
        return;
    }
    let n_targets = targets.n_seqs;
    if n_targets == 0
        || kmer_lut_ptr.is_null()
        || comp_lut_ptr.is_null()
        || symbols_ptr.is_null()
        || n_syms == 0
    {
        unsafe {
            *out = BlConsensusResult {
                seqs: BlBuf::empty::<u8>(),
                offsets: BlBuf::empty::<i32>(),
                lengths: BlBuf::empty::<i32>(),
                depths: BlBuf::empty::<f32>(),
            };
        }
        return;
    }

    let kmer_lut: &[u8; 256] = unsafe { &*(kmer_lut_ptr as *const [u8; 256]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let symbols = unsafe { slice_or_empty(symbols_ptr, n_syms) };
    let ops = unsafe { slice_or_empty(cigar_ops_ptr, cigar_ops_len) };
    let c_offs = unsafe { slice_or_empty(cigar_offs_ptr, n_aln) };
    let c_lens = unsafe { slice_or_empty(cigar_lens_ptr, n_aln) };
    let q_idx = unsafe { slice_or_empty(q_idx_ptr, n_aln) };
    let t_idx = unsafe { slice_or_empty(t_idx_ptr, n_aln) };
    let q_starts = unsafe { slice_or_empty(q_starts_ptr, n_aln) };
    let q_ends = unsafe { slice_or_empty(q_ends_ptr, n_aln) };
    let q_strands = unsafe { slice_or_empty(q_strands_ptr, n_aln) };
    let t_starts = unsafe { slice_or_empty(t_starts_ptr, n_aln) };
    let t_ends = unsafe { slice_or_empty(t_ends_ptr, n_aln) };

    let mut tgt_deg = vec![0usize; n_targets];
    for a in 0..n_aln {
        let ti = t_idx[a] as usize;
        if ti < n_targets && c_lens[a] > 0 {
            tgt_deg[ti] += 1;
        }
    }
    let mut tgt_ptr = vec![0usize; n_targets + 1];
    for t in 0..n_targets {
        tgt_ptr[t + 1] = tgt_ptr[t] + tgt_deg[t];
    }
    let mut tgt_alns = vec![0u32; tgt_ptr[n_targets]];
    let mut heads = tgt_ptr[..n_targets].to_vec();
    for a in 0..n_aln {
        let ti = t_idx[a] as usize;
        if ti < n_targets && c_lens[a] > 0 {
            let p = heads[ti];
            tgt_alns[p] = a as u32;
            heads[ti] = p + 1;
        }
    }

    let eff_min_d = min_depth.max(1);
    let stride = n_syms + 1;

    let results = parallel_map_init(n_targets, ConsensusScratch::default, |sc, ti| {
        let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
        let t_len = t_seq.len();
        let aln_slice = &tgt_alns[tgt_ptr[ti]..tgt_ptr[ti + 1]];
        if t_len == 0 || aln_slice.is_empty() {
            return (t_seq.to_vec(), 0.0f32);
        }

        sc.votes.clear();
        sc.votes.resize(t_len * stride, 0);
        sc.span_diff.clear();
        sc.span_diff.resize(t_len + 1, 0);
        sc.ins_events.clear();
        sc.ins_bytes.clear();

        for &a_u32 in aln_slice {
            let a = a_u32 as usize;
            let Some(aln_ops) = cigar_span(ops, c_offs, c_lens, a) else {
                continue;
            };
            if aln_ops.is_empty() {
                continue;
            }
            let qi = q_idx[a] as usize;
            let Some(q_seq) = (unsafe { queries.seq_slice_checked(qi) }) else {
                continue;
            };
            let qs = q_starts[a].max(0) as usize;
            let qe = (q_ends[a].max(0) as usize).min(q_seq.len());
            let qst = q_strands[a];
            let ts = t_starts[a].max(0) as usize;
            let te = (t_ends[a].max(0) as usize).min(t_len);
            if qe <= qs || te <= ts {
                continue;
            }
            let q_span = qe - qs;
            let q_sub: &[u8] = if qst < 0 {
                reverse_complement_into(&q_seq[qs..qe], comp_lut, &mut sc.q_rc_buf);
                &sc.q_rc_buf
            } else {
                &q_seq[qs..qe]
            };

            if te > ts + 1 {
                sc.span_diff[ts + 1] += 1;
                sc.span_diff[te] -= 1;
            }

            let mut q_cur = 0usize;
            let mut t_cur = ts;

            for &w in aln_ops {
                let ln = step_len_usize(w);
                let op_c = step_op(w);
                if ln == 0 {
                    continue;
                }
                match op_c {
                    OP_M | OP_EQ | OP_X => {
                        let steps = ln
                            .min(q_span.saturating_sub(q_cur))
                            .min(te.saturating_sub(t_cur));
                        for r in 0..steps {
                            let qb = q_sub[q_cur + r];
                            let sym = kmer_lut[qb as usize] as usize;
                            if sym < n_syms {
                                sc.votes[(t_cur + r) * stride + sym] += 1;
                            }
                        }
                        q_cur += ln;
                        t_cur += ln;
                    }
                    OP_D => {
                        let steps = ln.min(te.saturating_sub(t_cur));
                        for r in 0..steps {
                            sc.votes[(t_cur + r) * stride + n_syms] += 1;
                        }
                        t_cur += ln;
                    }
                    OP_I => {
                        let steps = ln.min(q_span.saturating_sub(q_cur));
                        if steps > 0 && steps <= (u16::MAX as usize) && t_cur > ts && t_cur < te {
                            let b_off = sc.ins_bytes.len() as u32;
                            sc.ins_bytes.extend_from_slice(&q_sub[q_cur..q_cur + steps]);
                            sc.ins_events.push(InsEvent {
                                t_pos: t_cur as u32,
                                buf_off: b_off,
                                len: steps as u16,
                            });
                        }
                        q_cur += ln;
                    }
                    OP_S => q_cur += ln,
                    OP_N => t_cur += ln,
                    _ => {}
                }
            }
        }

        if sc.ins_events.len() > 1 {
            let bytes_ref = &sc.ins_bytes[..];
            sc.ins_events.sort_unstable_by(|x, y| {
                x.t_pos.cmp(&y.t_pos).then_with(|| {
                    let sx =
                        &bytes_ref[x.buf_off as usize..x.buf_off as usize + usize::from(x.len)];
                    let sy =
                        &bytes_ref[y.buf_off as usize..y.buf_off as usize + usize::from(y.len)];
                    sx.cmp(sy)
                })
            });
        }

        let mut consensus: Vec<u8> = Vec::with_capacity(t_len + sc.ins_events.len());
        let mut ins_cursor = 0usize;
        let mut span_cov = 0i32;
        let mut depth_sum = 0u64;

        for p in 0..t_len {
            span_cov += sc.span_diff[p];
            if p > 0
                && ins_cursor < sc.ins_events.len()
                && sc.ins_events[ins_cursor].t_pos == (p as u32)
            {
                let ev_start = ins_cursor;
                while ins_cursor < sc.ins_events.len()
                    && sc.ins_events[ins_cursor].t_pos == (p as u32)
                {
                    ins_cursor += 1;
                }
                let total_ins = (ins_cursor - ev_start) as u32;
                let bridge_cov = (span_cov.max(0) as u32).max(total_ins);
                if bridge_cov >= eff_min_d && total_ins * 2 > bridge_cov {
                    let mut best_off = 0usize;
                    let mut best_len = 0usize;
                    let mut best_cnt = 0u32;
                    let mut r_s = ev_start;
                    while r_s < ins_cursor {
                        let e0 = sc.ins_events[r_s];
                        let s0 = &sc.ins_bytes
                            [e0.buf_off as usize..e0.buf_off as usize + usize::from(e0.len)];
                        let mut r_e = r_s + 1;
                        while r_e < ins_cursor {
                            let ek = sc.ins_events[r_e];
                            let sk = &sc.ins_bytes
                                [ek.buf_off as usize..ek.buf_off as usize + usize::from(ek.len)];
                            if sk != s0 {
                                break;
                            }
                            r_e += 1;
                        }
                        let cnt = (r_e - r_s) as u32;
                        if cnt > best_cnt {
                            best_cnt = cnt;
                            best_off = e0.buf_off as usize;
                            best_len = usize::from(e0.len);
                        }
                        r_s = r_e;
                    }
                    let no_ins_votes = bridge_cov.saturating_sub(total_ins);
                    if best_cnt >= eff_min_d && best_cnt > no_ins_votes {
                        consensus.extend_from_slice(&sc.ins_bytes[best_off..best_off + best_len]);
                    }
                }
            }

            let row = &sc.votes[p * stride..(p + 1) * stride];
            let mut col_cov = 0u32;
            for &v in row {
                col_cov += v;
            }
            depth_sum += u64::from(col_cov);

            if col_cov < eff_min_d {
                consensus.push(t_seq[p]);
            } else {
                let ref_b = t_seq[p];
                let ref_sym = (kmer_lut[ref_b as usize] as usize).min(n_syms);
                let mut best_sym = ref_sym;
                let mut best_v = if ref_sym < n_syms { row[ref_sym] } else { 0 };
                for (sym, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_sym = sym;
                    }
                }
                if best_sym < n_syms {
                    consensus.push(if best_sym == ref_sym && (ref_b.wrapping_sub(b'a') >= 26) {
                        ref_b
                    } else {
                        symbols[best_sym]
                    });
                }
            }
        }

        let mean_depth = ((depth_sum as f64) / (t_len as f64)) as f32;
        (consensus, mean_depth)
    });

    let mut out_lengths = vec![0i32; n_targets];
    let mut out_offsets = vec![0i32; n_targets];
    let mut out_depths = vec![0.0f32; n_targets];
    let mut tot_bytes = 0usize;
    for (i, (v, d)) in results.iter().enumerate() {
        out_offsets[i] = tot_bytes as i32;
        out_lengths[i] = v.len() as i32;
        out_depths[i] = *d;
        tot_bytes += v.len();
    }
    let mut out_seqs = Vec::with_capacity(tot_bytes);
    for (v, _) in results {
        out_seqs.extend_from_slice(&v);
    }

    unsafe {
        *out = BlConsensusResult {
            seqs: BlBuf::from_vec(out_seqs),
            offsets: BlBuf::from_vec(out_offsets),
            lengths: BlBuf::from_vec(out_lengths),
            depths: BlBuf::from_vec(out_depths),
        };
    }
}
