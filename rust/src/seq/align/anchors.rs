//! Parallel seed-to-anchor extraction, single-pass canonical `both_strands` matching, and inline ungapped diagonal prefiltering.

use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::{num_threads, parallel_map_init};
use crate::soa::simd::{reverse_complement_into, score_ungapped_diagonal};

const MODE_TOP: i32 = 0;
const MODE_AGGREGATE: i32 = 1;
const MODE_ALL: i32 = 2;
const MODAL_DIAG_TOL: i32 = 16;
const MIN_UNGAPPED_SPAN: usize = 12;

#[repr(C)]
pub struct BlAnchorsResult {
    pub n_anchors: usize,
    pub query_indices: BlBuf,
    pub target_indices: BlBuf,
    pub scores: BlBuf,
    pub offsets: BlBuf,
    pub q_pos: BlBuf,
    pub t_pos: BlBuf,
    pub spans: BlBuf,
    pub strands: BlBuf,
}

impl BlAnchorsResult {
    #[inline]
    const fn empty() -> Self {
        Self {
            n_anchors: 0,
            query_indices: BlBuf::empty::<u32>(),
            target_indices: BlBuf::empty::<u32>(),
            scores: BlBuf::empty::<u32>(),
            offsets: BlBuf::empty::<i32>(),
            q_pos: BlBuf::empty::<i32>(),
            t_pos: BlBuf::empty::<i32>(),
            spans: BlBuf::empty::<u16>(),
            strands: BlBuf::empty::<i8>(),
        }
    }
}

#[derive(Copy, Clone)]
struct HitItem {
    key: u64,
    q_p: i32,
    t_p: i32,
}

#[derive(Copy, Clone)]
struct EmittedAnchor {
    q_idx: u32,
    t_idx: u32,
    score: u32,
    offset: i32,
    q_pos: i32,
    t_pos: i32,
    strand: i8,
}

#[inline(always)]
fn unpack_diag(key: u64) -> i32 {
    (((key & 0xFFFF_FFFF) as u32) ^ 0x8000_0000) as i32
}

#[inline]
fn modal_diagonal_from_run(
    hits: &[HitItem],
    run_start: usize,
    run_end: usize,
    tol: i32,
    has_seqs: bool,
    eval_all_diags: bool,
    q_seq: &[u8],
    t_seq: &[u8],
    lut: &[i8; 65536],
) -> (i32, i32, i32, i32, usize) {
    let first = unsafe { *hits.get_unchecked(run_start) };
    let d_first = unpack_diag(first.key);
    let min_span = if has_seqs {
        MIN_UNGAPPED_SPAN.min(q_seq.len()).min(t_seq.len())
    } else {
        MIN_UNGAPPED_SPAN
    };
    let last_d = unpack_diag(unsafe { *hits.get_unchecked(run_end - 1) }.key);
    if run_end - run_start == 1 || last_d == d_first {
        let sc0 = if has_seqs {
            score_ungapped_diagonal(q_seq, t_seq, d_first, min_span, lut)
        } else {
            0
        };
        return (d_first, first.q_p, first.t_p, sc0, run_end - run_start);
    }

    let mut best_d = d_first;
    let mut best_q = first.q_p;
    let mut best_t = first.t_p;
    let mut best_votes = 0usize;
    let mut best_sc = -1i32;
    let mut best_abs = d_first.unsigned_abs();

    let mut left = run_start;
    let mut right = run_start;
    for a in run_start..run_end {
        let item_a = unsafe { *hits.get_unchecked(a) };
        let d_a = unpack_diag(item_a.key);
        if a > run_start && d_a == unpack_diag(unsafe { *hits.get_unchecked(a - 1) }.key) {
            continue;
        }
        while left < run_end
            && (d_a as i64 - unpack_diag(unsafe { *hits.get_unchecked(left) }.key) as i64)
                > (tol as i64)
        {
            left += 1;
        }
        while right < run_end
            && (unpack_diag(unsafe { *hits.get_unchecked(right) }.key) as i64 - d_a as i64)
                <= (tol as i64)
        {
            right += 1;
        }
        let votes = right - left;
        let sc = if has_seqs {
            score_ungapped_diagonal(q_seq, t_seq, d_a, min_span, lut)
        } else {
            0
        };
        let abs_d = d_a.unsigned_abs();
        let better = if has_seqs && (eval_all_diags || votes >= best_votes) {
            sc > best_sc
                || (sc == best_sc
                    && (votes > best_votes || (votes == best_votes && abs_d < best_abs)))
        } else {
            votes > best_votes
                || (votes == best_votes && (sc > best_sc || (sc == best_sc && abs_d < best_abs)))
        };
        if better {
            best_sc = sc;
            best_votes = votes;
            best_abs = abs_d;
            best_d = d_a;
            best_q = item_a.q_p;
            best_t = item_a.t_p;
        }
    }
    (best_d, best_q, best_t, best_sc.max(0), best_votes)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_search_seeds(
    num_queries: usize,
    q_seed_offs_ptr: *const i32,
    q_seed_lens_ptr: *const i32,
    q_base: usize,
    q_positions_ptr: *const u32,
    q_strands_ptr: *const i8,
    q_positions_len: usize,
    q_seq_lens_ptr: *const i32,
    match_starts_ptr: *const u32,
    match_ends_ptr: *const u32,
    n_matches: usize,
    t_seq_indices_ptr: *const u32,
    t_positions_ptr: *const u32,
    t_strands_ptr: *const i8,
    n_targets_soa: usize,
    mode: i32,
    k_span: u16,
    min_score: i32,
    min_ungapped_score: i32,
    min_coverage: f64,
    upper_triangle: u8,
    max_occ: usize,
    min_self_shift: i32,
    has_seqs_flag: u8,
    queries: BlSeqsView,
    targets: BlSeqsView,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    strand_val: i8,
    canonical_both_flag: u8,
    use_diag_votes_flag: u8,
    out: *mut BlAnchorsResult,
) {
    if out.is_null() {
        return;
    }
    if num_queries == 0 || lut_ptr.is_null() {
        unsafe {
            *out = BlAnchorsResult::empty();
        }
        return;
    }

    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut_opt: Option<&[u8; 256]> = if comp_lut_ptr.is_null() {
        None
    } else {
        Some(unsafe { &*(comp_lut_ptr as *const [u8; 256]) })
    };
    let q_seed_offs = unsafe { slice_or_empty(q_seed_offs_ptr, num_queries) };
    let q_seed_lens = unsafe { slice_or_empty(q_seed_lens_ptr, num_queries) };
    let q_positions = unsafe { slice_or_empty(q_positions_ptr, q_positions_len) };
    let canonical_both = canonical_both_flag != 0;
    let q_strands = unsafe {
        slice_or_empty(
            q_strands_ptr,
            if canonical_both { q_positions_len } else { 0 },
        )
    };
    let q_seq_lens =
        unsafe { slice_or_empty(q_seq_lens_ptr, if canonical_both { num_queries } else { 0 }) };
    let match_starts = unsafe { slice_or_empty(match_starts_ptr, n_matches) };
    let match_ends = unsafe { slice_or_empty(match_ends_ptr, n_matches) };
    let t_seq_indices = unsafe { slice_or_empty(t_seq_indices_ptr, n_targets_soa) };
    let t_positions = unsafe { slice_or_empty(t_positions_ptr, n_targets_soa) };
    let t_strands = unsafe {
        slice_or_empty(
            t_strands_ptr,
            if canonical_both { n_targets_soa } else { 0 },
        )
    };

    let has_seqs = has_seqs_flag != 0;
    let eff_min_ungapped = if has_seqs { min_ungapped_score } else { 0 };
    let eff_min_cov = if has_seqs { min_coverage } else { 0.0 };
    let upper = upper_triangle != 0;
    let use_diag_votes = use_diag_votes_flag != 0 || canonical_both;
    let eval_all_diags = eff_min_ungapped > 0;
    let by_diag = mode != MODE_ALL;
    let k_i32 = i32::from(k_span);

    let nt = num_threads();
    let n_tiles = (nt * 4).min(num_queries).max(1);
    let tile_size = num_queries.div_ceil(n_tiles);
    let q_match_cap = n_matches
        .min(q_positions.len())
        .min(match_starts.len())
        .min(match_ends.len());
    let t_soa_cap = n_targets_soa
        .min(t_seq_indices.len())
        .min(t_positions.len());

    let tile_results: Vec<Vec<EmittedAnchor>> = parallel_map_init(
        n_tiles,
        || (Vec::<HitItem>::with_capacity(256), Vec::<u8>::new()),
        |(scratch, rc_q_buf), tile_id| {
            let q_lo = tile_id * tile_size;
            let q_hi = (q_lo + tile_size).min(num_queries);
            if q_lo >= q_hi {
                return Vec::new();
            }
            let mut local_out: Vec<EmittedAnchor> = Vec::new();

            for q_idx in q_lo..q_hi {
                let start = (q_seed_offs.get(q_idx).copied().unwrap_or(0) as isize
                    - q_base as isize)
                    .max(0) as usize;
                let len = q_seed_lens.get(q_idx).copied().unwrap_or(0).max(0) as usize;
                let mut end = start.saturating_add(len).min(q_match_cap);
                if canonical_both {
                    end = end.min(q_strands.len());
                }
                let q_len_i32 = if canonical_both {
                    q_seq_lens.get(q_idx).copied().unwrap_or(0)
                } else {
                    0
                };

                scratch.clear();
                for i in start..end {
                    let ms = (match_starts[i] as usize).min(t_soa_cap);
                    let mut me = (match_ends[i] as usize).min(t_soa_cap);
                    if canonical_both {
                        me = me.min(t_strands.len());
                    }
                    if me <= ms {
                        continue;
                    }
                    let span_i = me - ms;
                    if max_occ > 0 && span_i > max_occ {
                        continue;
                    }
                    let raw_qp = q_positions[i] as i32;
                    let q_st = if canonical_both { q_strands[i] } else { 1 };

                    for curr in ms..me {
                        let t_id = t_seq_indices[curr];
                        if upper && (t_id as usize) <= q_idx {
                            continue;
                        }
                        let t_p = t_positions[curr] as i32;

                        if !canonical_both {
                            if min_self_shift > 0
                                && strand_val >= 0
                                && (t_id as usize) == q_idx
                                && (raw_qp - t_p).abs() < min_self_shift
                            {
                                continue;
                            }
                            let low_bits = if by_diag {
                                ((raw_qp.wrapping_sub(t_p)) as u32) ^ 0x8000_0000
                            } else {
                                t_p as u32
                            };
                            scratch.push(HitItem {
                                key: (u64::from(t_id << 1) << 32) | u64::from(low_bits),
                                q_p: raw_qp,
                                t_p,
                            });
                        } else {
                            let t_st = t_strands[curr];
                            let emit_fwd = q_st == 0 || t_st == 0 || q_st == t_st;
                            let emit_rev = q_st == 0 || t_st == 0 || q_st != t_st;

                            if emit_fwd
                                && !(min_self_shift > 0
                                    && (t_id as usize) == q_idx
                                    && (raw_qp - t_p).abs() < min_self_shift)
                            {
                                let low_bits = if by_diag {
                                    ((raw_qp.wrapping_sub(t_p)) as u32) ^ 0x8000_0000
                                } else {
                                    t_p as u32
                                };
                                scratch.push(HitItem {
                                    key: (u64::from(t_id << 1) << 32) | u64::from(low_bits),
                                    q_p: raw_qp,
                                    t_p,
                                });
                            }
                            if emit_rev {
                                let rc_qp = (q_len_i32 - k_i32 - raw_qp).max(0);
                                if !(min_self_shift > 0
                                    && (t_id as usize) == q_idx
                                    && (rc_qp - t_p).abs() < min_self_shift)
                                {
                                    let low_bits = if by_diag {
                                        ((rc_qp.wrapping_sub(t_p)) as u32) ^ 0x8000_0000
                                    } else {
                                        t_p as u32
                                    };
                                    scratch.push(HitItem {
                                        key: (u64::from((t_id << 1) | 1) << 32)
                                            | u64::from(low_bits),
                                        q_p: rc_qp,
                                        t_p,
                                    });
                                }
                            }
                        }
                    }
                }

                let n_keys = scratch.len();
                if n_keys == 0 {
                    if mode == MODE_TOP && min_score <= 0 && eff_min_ungapped <= 0 && !upper {
                        local_out.push(EmittedAnchor {
                            q_idx: q_idx as u32,
                            t_idx: 0,
                            score: 0,
                            offset: 0,
                            q_pos: 0,
                            t_pos: 0,
                            strand: if canonical_both { 1 } else { strand_val },
                        });
                    }
                    continue;
                }

                if (n_keys as i32) < min_score
                    && !(mode == MODE_TOP && min_score <= 0 && eff_min_ungapped <= 0 && !upper)
                {
                    continue;
                }

                if by_diag && !canonical_both {
                    scratch.sort_by_key(|h| h.key);
                } else {
                    scratch
                        .sort_unstable_by(|a, b| a.key.cmp(&b.key).then_with(|| a.q_p.cmp(&b.q_p)));
                }

                let q_seq = if has_seqs {
                    unsafe { queries.seq_slice_checked(q_idx) }.unwrap_or(&[])
                } else {
                    &[]
                };
                let l1 = q_seq.len();
                let mut rc_ready = false;

                let mut best_score = 0i32;
                let mut best_diag_sc = -1i32;
                let mut best_target = 0u32;
                let mut best_strand = if canonical_both { 1i8 } else { strand_val };
                let mut best_rs = 0usize;
                let mut best_re = 0usize;
                let mut best_d_top = 0i32;
                let mut best_q_top = 0i32;
                let mut best_t_top = 0i32;

                let mut run_start = 0usize;
                while run_start < n_keys {
                    let grp = (unsafe { *scratch.get_unchecked(run_start) }.key >> 32) as u32;
                    let mut run_end = run_start + 1;
                    while run_end < n_keys
                        && ((unsafe { *scratch.get_unchecked(run_end) }.key >> 32) as u32) == grp
                    {
                        run_end += 1;
                    }
                    let t_id = grp >> 1;
                    let st_bit = (grp & 1) != 0;
                    let cur_strand = if canonical_both {
                        if st_bit { -1i8 } else { 1i8 }
                    } else {
                        strand_val
                    };
                    let score = (run_end - run_start) as i32;

                    if score >= min_score {
                        let t_seq = if has_seqs {
                            unsafe { targets.seq_slice_checked(t_id as usize) }.unwrap_or(&[])
                        } else {
                            &[]
                        };
                        let l2 = t_seq.len();
                        if has_seqs
                            && eff_min_cov > 0.0
                            && (l1.min(l2) as f64) < eff_min_cov * (l1.max(l2) as f64)
                        {
                            run_start = run_end;
                            continue;
                        }
                        if has_seqs && st_bit && !rc_ready {
                            if let Some(clut) = comp_lut_opt {
                                reverse_complement_into(q_seq, clut, rc_q_buf);
                            } else {
                                rc_q_buf.clear();
                                rc_q_buf.extend_from_slice(q_seq);
                            }
                            rc_ready = true;
                        }
                        let eff_q_seq: &[u8] = if has_seqs && st_bit { rc_q_buf } else { q_seq };

                        if mode == MODE_TOP {
                            if eval_all_diags || use_diag_votes {
                                let (d_val, q_val, t_val, diag_sc, votes) = modal_diagonal_from_run(
                                    scratch,
                                    run_start,
                                    run_end,
                                    MODAL_DIAG_TOL,
                                    has_seqs,
                                    eval_all_diags,
                                    eff_q_seq,
                                    t_seq,
                                    lut,
                                );
                                let eff_sc = if use_diag_votes { votes as i32 } else { score };
                                if eval_all_diags {
                                    if eff_sc >= min_score
                                        && diag_sc >= eff_min_ungapped
                                        && (diag_sc > best_diag_sc
                                            || (diag_sc == best_diag_sc && eff_sc > best_score))
                                    {
                                        best_score = eff_sc;
                                        best_diag_sc = diag_sc;
                                        best_target = t_id;
                                        best_strand = cur_strand;
                                        best_d_top = d_val;
                                        best_q_top = q_val;
                                        best_t_top = t_val;
                                    }
                                } else if eff_sc >= min_score && eff_sc > best_score {
                                    best_score = eff_sc;
                                    best_target = t_id;
                                    best_strand = cur_strand;
                                    best_d_top = d_val;
                                    best_q_top = q_val;
                                    best_t_top = t_val;
                                }
                            } else if score > best_score {
                                best_score = score;
                                best_target = t_id;
                                best_strand = cur_strand;
                                best_rs = run_start;
                                best_re = run_end;
                            }
                        } else if mode == MODE_AGGREGATE {
                            let (d_val, q_val, t_val, diag_sc, votes) = modal_diagonal_from_run(
                                scratch,
                                run_start,
                                run_end,
                                MODAL_DIAG_TOL,
                                has_seqs,
                                eval_all_diags,
                                eff_q_seq,
                                t_seq,
                                lut,
                            );
                            let eff_sc = if use_diag_votes { votes as i32 } else { score };
                            if eff_sc >= min_score
                                && (eff_min_ungapped <= 0 || diag_sc >= eff_min_ungapped)
                            {
                                local_out.push(EmittedAnchor {
                                    q_idx: q_idx as u32,
                                    t_idx: t_id,
                                    score: (if eval_all_diags { diag_sc } else { eff_sc }) as u32,
                                    offset: d_val,
                                    q_pos: q_val,
                                    t_pos: t_val,
                                    strand: cur_strand,
                                });
                            }
                        } else {
                            for item in &scratch[run_start..run_end] {
                                local_out.push(EmittedAnchor {
                                    q_idx: q_idx as u32,
                                    t_idx: t_id,
                                    score: 1,
                                    offset: item.q_p - item.t_p,
                                    q_pos: item.q_p,
                                    t_pos: item.t_p,
                                    strand: cur_strand,
                                });
                            }
                        }
                    }
                    run_start = run_end;
                }

                if mode == MODE_TOP {
                    if eval_all_diags {
                        if best_diag_sc >= eff_min_ungapped {
                            local_out.push(EmittedAnchor {
                                q_idx: q_idx as u32,
                                t_idx: best_target,
                                score: best_diag_sc as u32,
                                offset: best_d_top,
                                q_pos: best_q_top,
                                t_pos: best_t_top,
                                strand: best_strand,
                            });
                        }
                    } else if use_diag_votes {
                        if best_score >= min_score || min_score <= 0 {
                            local_out.push(EmittedAnchor {
                                q_idx: q_idx as u32,
                                t_idx: best_target,
                                score: best_score.max(0) as u32,
                                offset: best_d_top,
                                q_pos: best_q_top,
                                t_pos: best_t_top,
                                strand: best_strand,
                            });
                        }
                    } else if best_score >= min_score || min_score <= 0 {
                        let (d_val, q_val, t_val) = if best_re > best_rs {
                            let t_seq = if has_seqs {
                                unsafe { targets.seq_slice_checked(best_target as usize) }
                                    .unwrap_or(&[])
                            } else {
                                &[]
                            };
                            let (dv, qv, tv, _, _) = modal_diagonal_from_run(
                                scratch,
                                best_rs,
                                best_re,
                                MODAL_DIAG_TOL,
                                has_seqs,
                                false,
                                q_seq,
                                t_seq,
                                lut,
                            );
                            (dv, qv, tv)
                        } else {
                            (0, 0, 0)
                        };
                        local_out.push(EmittedAnchor {
                            q_idx: q_idx as u32,
                            t_idx: best_target,
                            score: best_score.max(0) as u32,
                            offset: d_val,
                            q_pos: q_val,
                            t_pos: t_val,
                            strand: best_strand,
                        });
                    }
                }
            }

            local_out
        },
    );

    let total: usize = tile_results.iter().map(Vec::len).sum();
    if total == 0 {
        unsafe {
            *out = BlAnchorsResult::empty();
        }
        return;
    }

    let mut out_q: Vec<u32> = Vec::with_capacity(total);
    let mut out_t: Vec<u32> = Vec::with_capacity(total);
    let mut out_s: Vec<u32> = Vec::with_capacity(total);
    let mut out_o: Vec<i32> = Vec::with_capacity(total);
    let mut out_qp: Vec<i32> = Vec::with_capacity(total);
    let mut out_tp: Vec<i32> = Vec::with_capacity(total);
    let mut out_st: Vec<i8> = Vec::with_capacity(total);

    for vec in tile_results {
        for a in vec {
            out_q.push(a.q_idx);
            out_t.push(a.t_idx);
            out_s.push(a.score);
            out_o.push(a.offset);
            out_qp.push(a.q_pos);
            out_tp.push(a.t_pos);
            out_st.push(a.strand);
        }
    }

    let spans = vec![k_span; total];

    unsafe {
        *out = BlAnchorsResult {
            n_anchors: total,
            query_indices: BlBuf::from_vec(out_q),
            target_indices: BlBuf::from_vec(out_t),
            scores: BlBuf::from_vec(out_s),
            offsets: BlBuf::from_vec(out_o),
            q_pos: BlBuf::from_vec(out_qp),
            t_pos: BlBuf::from_vec(out_tp),
            spans: BlBuf::from_vec(spans),
            strands: BlBuf::from_vec(out_st),
        };
    }
}
