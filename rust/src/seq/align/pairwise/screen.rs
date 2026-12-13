//! Parallel many-vs-many Farrar striped SIMD local Smith-Waterman screening (`bl_align_scores`, `bl_align_search`).

use crate::seq::align::cigar::left_normalize_cigar_into;
use crate::seq::align::sw_simd::{
    StripedQueryProfile, SwScratch, sw_locate_endpoints, sw_score_only, sw_score_pair_only,
};
use crate::soa::buf::{BlSeqsView, slice_mut_or_empty, slice_or_empty};
use crate::soa::pool::{
    SendMutPtr, num_threads, parallel_for, parallel_for_init, parallel_map, parallel_map_init,
};
use crate::soa::simd::{ExactMatchLut, reverse_complement_into};

use super::batch::pack_alignments_tiled;
use super::zscores::compute_pair_zscore;
use super::{
    AlignScratch, BlAlignmentsResult, PairOutcome, block_global_pair, block_local_pair,
    build_aa_matrix, make_gaps,
};

const PREBUILD_QUERY_CAP: usize = 256;
const TARGET_TILE_SIZE: usize = 128;

pub(super) struct QueryProfPair {
    pub(super) fwd: StripedQueryProfile,
    rc: Option<StripedQueryProfile>,
}

impl QueryProfPair {
    pub(super) fn new(
        seq: &[u8],
        lut: &[i8; 65536],
        comp_lut: &[u8; 256],
        both_strands: bool,
    ) -> Self {
        let fwd = StripedQueryProfile::new(seq, lut);
        let rc = if both_strands && !seq.is_empty() {
            let mut rc_bytes = Vec::with_capacity(seq.len());
            reverse_complement_into(seq, comp_lut, &mut rc_bytes);
            Some(StripedQueryProfile::new(&rc_bytes, lut))
        } else {
            None
        };
        Self { fwd, rc }
    }

    #[inline]
    pub(super) fn score(
        &self,
        target: &[u8],
        gap_open: i32,
        gap_extend: i32,
        sc: &mut SwScratch,
    ) -> (i32, i8) {
        let s_fwd = sw_score_only(&self.fwd, target, gap_open, gap_extend, sc);
        if let Some(rc_prof) = &self.rc {
            let s_rc = sw_score_only(rc_prof, target, gap_open, gap_extend, sc);
            if s_rc > s_fwd {
                return (s_rc, -1);
            }
        }
        (s_fwd, 1)
    }

    #[inline]
    pub(super) fn score_pair(
        &self,
        t0: &[u8],
        t1: &[u8],
        gap_open: i32,
        gap_extend: i32,
        sc: &mut SwScratch,
    ) -> ((i32, i8), (i32, i8)) {
        let (f0, f1) = sw_score_pair_only(&self.fwd, t0, t1, gap_open, gap_extend, sc);
        if let Some(rc_prof) = &self.rc {
            let (r0, r1) = sw_score_pair_only(rc_prof, t0, t1, gap_open, gap_extend, sc);
            let p0 = if r0 > f0 { (r0, -1) } else { (f0, 1) };
            let p1 = if r1 > f1 { (r1, -1) } else { (f1, 1) };
            (p0, p1)
        } else {
            ((f0, 1), (f1, 1))
        }
    }
}

#[derive(Copy, Clone)]
struct CandidateHit {
    t_idx: u32,
    score: i32,
    strand: i8,
}

#[derive(Copy, Clone)]
struct SurvivingPair {
    q_idx: u32,
    t_idx: u32,
    score: i32,
    strand: i8,
    mapq: u8,
}

#[inline]
fn estimate_mapq(best: i32, second: i32) -> u8 {
    if best <= 0 || second >= best {
        return 0;
    }
    let uniq = f64::from(best - second.max(0)) / f64::from(best);
    let scale = (f64::from(best) / 40.0).min(1.0);
    ((60.0 * uniq * scale).round() as i32).clamp(1, 60) as u8
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn scan_target_range(
    qi: usize,
    prof: &QueryProfPair,
    targets: BlSeqsView,
    t_lo: usize,
    t_hi: usize,
    q_min: i32,
    default_strand: i8,
    exclude_self: bool,
    gap_open: i32,
    gap_extend: i32,
    sc: &mut SwScratch,
) -> (i32, i32, Vec<CandidateHit>) {
    let mut best1 = 0i32;
    let mut best2 = 0i32;
    let mut cands = Vec::new();
    let mut record_hit = |ti: usize, s: i32, raw_st: i8| {
        if s > best1 {
            best2 = best1;
            best1 = s;
        } else if s > best2 {
            best2 = s;
        }
        if s >= q_min {
            let st = if default_strand == 0 { 0 } else { raw_st };
            cands.push(CandidateHit {
                t_idx: ti as u32,
                score: s,
                strand: st,
            });
        }
    };

    let mut ti = t_lo;
    while ti + 1 < t_hi {
        if exclude_self && (ti == qi || ti + 1 == qi) {
            if ti != qi {
                let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
                let (s, st) = prof.score(t_seq, gap_open, gap_extend, sc);
                record_hit(ti, s, st);
            }
            if ti + 1 != qi {
                let t_seq = unsafe { targets.seq_slice_checked(ti + 1) }.unwrap_or(&[]);
                let (s, st) = prof.score(t_seq, gap_open, gap_extend, sc);
                record_hit(ti + 1, s, st);
            }
        } else {
            let s0 = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
            let s1 = unsafe { targets.seq_slice_checked(ti + 1) }.unwrap_or(&[]);
            let ((v0, st0), (v1, st1)) = prof.score_pair(s0, s1, gap_open, gap_extend, sc);
            record_hit(ti, v0, st0);
            record_hit(ti + 1, v1, st1);
        }
        ti += 2;
    }
    if ti < t_hi && !(exclude_self && ti == qi) {
        let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
        let (s, st) = prof.score(t_seq, gap_open, gap_extend, sc);
        record_hit(ti, s, st);
    }
    (best1, best2, cands)
}

/// Score-only striped SIMD local Smith-Waterman (`all_pairs = 1` -> `N_q x N_t` dense matrix;
/// `all_pairs = 0` -> `n_pairs` explicit `(q_indices, t_indices)` or `1-to-1` pairs).
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_align_scores(
    queries: BlSeqsView,
    targets: BlSeqsView,
    all_pairs_flag: u8,
    n_pairs: usize,
    has_indices_flag: u8,
    q_indices_ptr: *const u32,
    t_indices_ptr: *const u32,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    gap_open: i32,
    gap_extend: i32,
    both_strands_flag: u8,
    out_scores_ptr: *mut i32,
) {
    if out_scores_ptr.is_null() || lut_ptr.is_null() || comp_lut_ptr.is_null() {
        return;
    }
    let n_q = queries.n_seqs;
    let n_t = targets.n_seqs;
    let all_pairs = all_pairs_flag != 0;
    let total_out = if all_pairs {
        n_q.saturating_mul(n_t)
    } else {
        n_pairs
    };
    if total_out == 0 || n_q == 0 || n_t == 0 {
        return;
    }

    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let both = both_strands_flag != 0;
    let out_slice = unsafe { slice_mut_or_empty(out_scores_ptr, total_out) };
    let p_out = SendMutPtr(out_slice.as_mut_ptr());

    if all_pairs {
        if n_q <= PREBUILD_QUERY_CAP && n_t > TARGET_TILE_SIZE {
            let profs: Vec<QueryProfPair> = parallel_map(n_q, |qi| {
                let qs = unsafe { queries.seq_slice_checked(qi) }.unwrap_or(&[]);
                QueryProfPair::new(qs, lut, comp_lut, both)
            });
            let t_tiles = n_t.div_ceil(TARGET_TILE_SIZE);
            let total_tiles = n_q * t_tiles;
            parallel_for_init(total_tiles, 1, SwScratch::new, |sc, ts, te| {
                for tid in ts..te {
                    let qi = tid / t_tiles;
                    let tb = tid % t_tiles;
                    let t_lo = tb * TARGET_TILE_SIZE;
                    let t_hi = (t_lo + TARGET_TILE_SIZE).min(n_t);
                    let prof = &profs[qi];
                    let row_base = qi * n_t;
                    let mut ti = t_lo;
                    while ti + 1 < t_hi {
                        let s0 = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
                        let s1 = unsafe { targets.seq_slice_checked(ti + 1) }.unwrap_or(&[]);
                        let ((v0, _), (v1, _)) = prof.score_pair(s0, s1, gap_open, gap_extend, sc);
                        unsafe {
                            *p_out.ptr().add(row_base + ti) = v0;
                            *p_out.ptr().add(row_base + ti + 1) = v1;
                        }
                        ti += 2;
                    }
                    if ti < t_hi {
                        let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
                        let v = prof.score(t_seq, gap_open, gap_extend, sc).0;
                        unsafe { *p_out.ptr().add(row_base + ti) = v };
                    }
                }
            });
        } else {
            parallel_for_init(n_q, 1, SwScratch::new, |sc, qs_i, qe_i| {
                for qi in qs_i..qe_i {
                    let q_seq = unsafe { queries.seq_slice_checked(qi) }.unwrap_or(&[]);
                    let prof = QueryProfPair::new(q_seq, lut, comp_lut, both);
                    let row_base = qi * n_t;
                    let mut ti = 0usize;
                    while ti + 1 < n_t {
                        let s0 = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
                        let s1 = unsafe { targets.seq_slice_checked(ti + 1) }.unwrap_or(&[]);
                        let ((v0, _), (v1, _)) = prof.score_pair(s0, s1, gap_open, gap_extend, sc);
                        unsafe {
                            *p_out.ptr().add(row_base + ti) = v0;
                            *p_out.ptr().add(row_base + ti + 1) = v1;
                        }
                        ti += 2;
                    }
                    if ti < n_t {
                        let t_seq = unsafe { targets.seq_slice_checked(ti) }.unwrap_or(&[]);
                        let v = prof.score(t_seq, gap_open, gap_extend, sc).0;
                        unsafe { *p_out.ptr().add(row_base + ti) = v };
                    }
                }
            });
        }
        return;
    }

    let has_indices = has_indices_flag != 0;
    if has_indices && (q_indices_ptr.is_null() || t_indices_ptr.is_null()) {
        out_slice.fill(0);
        return;
    }
    let q_indices = if has_indices {
        unsafe { slice_or_empty(q_indices_ptr, n_pairs) }
    } else {
        &[]
    };
    let t_indices = if has_indices {
        unsafe { slice_or_empty(t_indices_ptr, n_pairs) }
    } else {
        &[]
    };

    if has_indices && n_pairs > n_q.saturating_mul(2) {
        let mut counts = vec![0u32; n_q];
        for &qi in q_indices {
            if (qi as usize) < n_q {
                counts[qi as usize] += 1;
            }
        }
        let mut offs = vec![0usize; n_q + 1];
        for q in 0..n_q {
            offs[q + 1] = offs[q] + (counts[q] as usize);
        }
        let mut cursor = offs[..n_q].to_vec();
        let mut order = vec![0u32; n_pairs];
        for (pos, &qi) in q_indices.iter().enumerate() {
            let q = qi as usize;
            if q < n_q {
                order[cursor[q]] = pos as u32;
                cursor[q] += 1;
            } else {
                unsafe { *p_out.ptr().add(pos) = 0 };
            }
        }
        let active_q: Vec<usize> = (0..n_q).filter(|&q| offs[q + 1] > offs[q]).collect();
        parallel_for(active_q.len(), 1, |as_i, ae_i| {
            let mut sc = SwScratch::new();
            for &qi in &active_q[as_i..ae_i] {
                let q_seq = unsafe { queries.seq_slice_checked(qi) }.unwrap_or(&[]);
                let prof = QueryProfPair::new(q_seq, lut, comp_lut, both);
                for &pos_u32 in &order[offs[qi]..offs[qi + 1]] {
                    let pos = pos_u32 as usize;
                    let ti = t_indices[pos] as usize;
                    let s = if let Some(t_seq) = unsafe { targets.seq_slice_checked(ti) } {
                        prof.score(t_seq, gap_open, gap_extend, &mut sc).0
                    } else {
                        0
                    };
                    unsafe { *p_out.ptr().add(pos) = s };
                }
            }
        });
    } else {
        let nt = num_threads();
        let grain = (n_pairs / (nt * 4).max(1)).max(16);
        parallel_for(n_pairs, grain, |lo, hi| {
            let mut sc = SwScratch::new();
            let mut cached_q = usize::MAX;
            let mut cached_prof: Option<QueryProfPair> = None;
            for idx in lo..hi {
                let qi = if has_indices {
                    q_indices[idx] as usize
                } else {
                    idx
                };
                let ti = if has_indices {
                    t_indices[idx] as usize
                } else {
                    idx
                };
                let (Some(q_seq), Some(t_seq)) =
                    (unsafe { queries.seq_slice_checked(qi) }, unsafe {
                        targets.seq_slice_checked(ti)
                    })
                else {
                    unsafe { *p_out.ptr().add(idx) = 0 };
                    continue;
                };
                if qi != cached_q {
                    cached_prof = Some(QueryProfPair::new(q_seq, lut, comp_lut, both));
                    cached_q = qi;
                }
                let s = cached_prof
                    .as_ref()
                    .unwrap()
                    .score(t_seq, gap_open, gap_extend, &mut sc)
                    .0;
                unsafe { *p_out.ptr().add(idx) = s };
            }
        });
    }
}

/// Two-pass many-vs-many local alignment search:
/// Pass 1 screens `queries x targets` via Farrar striped SIMD Smith-Waterman;
/// optional Pass 1.5 filters candidates via deterministic `SplitMix64` target-shuffled `Z-scores`;
/// Pass 2 runs endpoint localization + `block-aligner` SIMD traceback only on surviving hits.
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_align_search(
    queries: BlSeqsView,
    targets: BlSeqsView,
    min_scores_ptr: *const i32,
    max_hits: usize,
    use_zscore_flag: u8,
    min_zscore: f64,
    n_shuffles: usize,
    seed: u64,
    exclude_self_flag: u8,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    gap_open: i32,
    gap_extend: i32,
    k: i32,
    block_size: i32,
    z_drop: i32,
    emit_cigar_flag: u8,
    both_strands_flag: u8,
    default_strand: i8,
    out: *mut BlAlignmentsResult,
) {
    if out.is_null() {
        return;
    }
    let n_q = queries.n_seqs;
    let n_t = targets.n_seqs;
    if n_q == 0
        || n_t == 0
        || min_scores_ptr.is_null()
        || lut_ptr.is_null()
        || comp_lut_ptr.is_null()
    {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    }

    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let min_scores = unsafe { slice_or_empty(min_scores_ptr, n_q) };
    let both = both_strands_flag != 0;
    let emit_cigar = emit_cigar_flag != 0;
    let exclude_self = exclude_self_flag != 0;
    let use_zscore = use_zscore_flag != 0;

    // Pass 1 (+ optional Pass 1.5 Z-score filter): collect surviving `(q_idx, t_idx, score, strand, mapq)`.
    let per_query_survivors: Vec<Vec<SurvivingPair>> = if n_q <= PREBUILD_QUERY_CAP
        && n_t > TARGET_TILE_SIZE
    {
        let profs: Vec<QueryProfPair> = parallel_map(n_q, |qi| {
            let qs = unsafe { queries.seq_slice_checked(qi) }.unwrap_or(&[]);
            QueryProfPair::new(qs, lut, comp_lut, both)
        });
        let t_tiles = n_t.div_ceil(TARGET_TILE_SIZE);
        let total_tiles = n_q * t_tiles;
        let tile_cands: Vec<(i32, i32, Vec<CandidateHit>)> =
            parallel_map_init(total_tiles, SwScratch::new, |sc, tid| {
                let qi = tid / t_tiles;
                let tb = tid % t_tiles;
                let t_lo = tb * TARGET_TILE_SIZE;
                let t_hi = (t_lo + TARGET_TILE_SIZE).min(n_t);
                scan_target_range(
                    qi,
                    &profs[qi],
                    targets,
                    t_lo,
                    t_hi,
                    min_scores[qi].max(1),
                    default_strand,
                    exclude_self,
                    gap_open,
                    gap_extend,
                    sc,
                )
            });

        parallel_map_init(
            n_q,
            || (SwScratch::new(), Vec::new(), Vec::new()),
            |(sc, shuf_buf, shuf2), qi| {
                let mut best1 = 0i32;
                let mut best2 = 0i32;
                let mut all_cands = Vec::new();
                for tb in 0..t_tiles {
                    let (b1, b2, ref tc) = tile_cands[qi * t_tiles + tb];
                    for v in [b1, b2] {
                        if v > best1 {
                            best2 = best1;
                            best1 = v;
                        } else if v > best2 {
                            best2 = v;
                        }
                    }
                    all_cands.extend_from_slice(tc);
                }
                finalize_query_candidates(
                    qi as u32, &profs[qi], targets, all_cands, best1, best2, max_hits, use_zscore,
                    min_zscore, n_shuffles, seed, gap_open, gap_extend, shuf_buf, shuf2, sc,
                )
            },
        )
    } else {
        parallel_map_init(
            n_q,
            || (SwScratch::new(), Vec::new(), Vec::new()),
            |(sc, shuf_buf, shuf2), qi| {
                let q_seq = unsafe { queries.seq_slice_checked(qi) }.unwrap_or(&[]);
                let prof = QueryProfPair::new(q_seq, lut, comp_lut, both);
                let (best1, best2, cands) = scan_target_range(
                    qi,
                    &prof,
                    targets,
                    0,
                    n_t,
                    min_scores[qi].max(1),
                    default_strand,
                    exclude_self,
                    gap_open,
                    gap_extend,
                    sc,
                );
                finalize_query_candidates(
                    qi as u32, &prof, targets, cands, best1, best2, max_hits, use_zscore,
                    min_zscore, n_shuffles, seed, gap_open, gap_extend, shuf_buf, shuf2, sc,
                )
            },
        )
    };

    let n_surv: usize = per_query_survivors.iter().map(Vec::len).sum();
    if n_surv == 0 {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    }
    let mut pairs = Vec::with_capacity(n_surv);
    for chunk in per_query_survivors {
        pairs.extend_from_slice(&chunk);
    }

    // Pass 2: parallel endpoint localization + `block-aligner` SIMD traceback on surviving pairs only.
    let em = ExactMatchLut::from_lut(lut);
    let aa_mat = build_aa_matrix(lut);
    let gaps = make_gaps(gap_open, gap_extend);

    let out_q_idx: Vec<u32> = pairs.iter().map(|p| p.q_idx).collect();
    let out_t_idx: Vec<u32> = pairs.iter().map(|p| p.t_idx).collect();

    let res_batch = pack_alignments_tiled(
        n_surv,
        out_q_idx,
        out_t_idx,
        0,
        default_strand,
        emit_cigar,
        || {
            (
                AlignScratch::new(),
                SwScratch::new(),
                Vec::<u32>::new(),
                u32::MAX,
                127i8,
                Option::<StripedQueryProfile>::None,
            )
        },
        |(aln_sc, sw_sc, pair_cigar, last_q_idx, last_strand, cached_prof),
         lo,
         hi,
         ptrs,
         local_cigar| {
            for (offset, sp) in pairs[lo..hi].iter().enumerate() {
                let idx = lo + offset;
                unsafe { *ptrs.mq.ptr().add(idx) = sp.mapq };
                let (Some(seq1), Some(seq2)) = (
                    unsafe { queries.seq_slice_checked(sp.q_idx as usize) },
                    unsafe { targets.seq_slice_checked(sp.t_idx as usize) },
                ) else {
                    unsafe { *ptrs.qst.ptr().add(idx) = sp.strand };
                    continue;
                };
                let len1 = seq1.len() as i32;
                pair_cigar.clear();

                let mut rc_tmp = core::mem::take(&mut aln_sc.rc_seq);
                if sp.q_idx != *last_q_idx || sp.strand != *last_strand || cached_prof.is_none() {
                    if sp.strand < 0 {
                        reverse_complement_into(seq1, comp_lut, &mut rc_tmp);
                        *cached_prof = Some(StripedQueryProfile::new(&rc_tmp, lut));
                    } else {
                        *cached_prof = Some(StripedQueryProfile::new(seq1, lut));
                    }
                    *last_q_idx = sp.q_idx;
                    *last_strand = sp.strand;
                } else if sp.strand < 0 && rc_tmp.len() != seq1.len() {
                    reverse_complement_into(seq1, comp_lut, &mut rc_tmp);
                }

                let q_work: &[u8] = if sp.strand < 0 { &rc_tmp } else { seq1 };
                let q_prof = cached_prof.as_ref().unwrap();
                let (ep_sc, qs0, qe0, ts0, te0) =
                    sw_locate_endpoints(q_prof, lut, q_work, seq2, gap_open, gap_extend, sw_sc);

                let mut res = if ep_sc == sp.score && qe0 > qs0 && te0 > ts0 {
                    let g_out = block_global_pair(
                        &q_work[qs0..qe0],
                        &seq2[ts0..te0],
                        &aa_mat,
                        lut,
                        &em,
                        gaps,
                        block_size,
                        emit_cigar,
                        pair_cigar,
                        aln_sc,
                    );
                    if g_out.score == sp.score {
                        PairOutcome {
                            score: sp.score,
                            matches: g_out.matches,
                            mismatches: g_out.mismatches,
                            gaps: g_out.gaps,
                            qs: qs0 as i32,
                            qe: qe0 as i32,
                            ts: ts0 as i32,
                            te: te0 as i32,
                        }
                    } else {
                        pair_cigar.clear();
                        block_local_pair(
                            q_work, seq2, &aa_mat, lut, &em, gaps, k, block_size, z_drop, false, 0,
                            false, emit_cigar, pair_cigar, aln_sc,
                        )
                    }
                } else {
                    block_local_pair(
                        q_work, seq2, &aa_mat, lut, &em, gaps, k, block_size, z_drop, false, 0,
                        false, emit_cigar, pair_cigar, aln_sc,
                    )
                };
                aln_sc.rc_seq = rc_tmp;
                if res.score < sp.score {
                    res.score = sp.score;
                }

                let (mut qs, mut qe) = (res.qs, res.qe);
                if sp.strand < 0 && qe > qs {
                    qs = len1 - qe;
                    qe = len1 - res.qs;
                }
                res.qs = qs;
                res.qe = qe;
                if emit_cigar && !pair_cigar.is_empty() && qe > qs && res.te > res.ts {
                    let mut norm_stack = core::mem::take(&mut aln_sc.norm_stack);
                    let mut norm_cig = core::mem::take(&mut aln_sc.norm_cigar);
                    left_normalize_cigar_into(
                        seq1,
                        qs as usize,
                        qe as usize,
                        sp.strand,
                        seq2,
                        res.ts as usize,
                        res.te as usize,
                        comp_lut,
                        pair_cigar,
                        &mut norm_stack,
                        &mut norm_cig,
                    );
                    core::mem::swap(pair_cigar, &mut norm_cig);
                    aln_sc.norm_stack = norm_stack;
                    aln_sc.norm_cigar = norm_cig;
                }

                unsafe {
                    ptrs.write_row(idx, res, sp.strand, pair_cigar, emit_cigar, local_cigar);
                }
            }
        },
    );

    unsafe {
        *out = res_batch;
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_query_candidates(
    q_idx: u32,
    prof: &QueryProfPair,
    targets: BlSeqsView,
    mut cands: Vec<CandidateHit>,
    best1: i32,
    best2: i32,
    max_hits: usize,
    use_zscore: bool,
    min_zscore: f64,
    n_shuffles: usize,
    seed: u64,
    gap_open: i32,
    gap_extend: i32,
    shuf_buf: &mut Vec<u8>,
    shuf2: &mut Vec<u8>,
    sw_sc: &mut SwScratch,
) -> Vec<SurvivingPair> {
    if cands.is_empty() {
        return Vec::new();
    }
    cands.sort_unstable_by(|a, b| b.score.cmp(&a.score).then_with(|| a.t_idx.cmp(&b.t_idx)));
    let top_mq = estimate_mapq(best1, best2);

    if !use_zscore {
        if max_hits > 0 && cands.len() > max_hits {
            cands.truncate(max_hits);
        }
        return cands
            .into_iter()
            .enumerate()
            .map(|(rank, c)| SurvivingPair {
                q_idx,
                t_idx: c.t_idx,
                score: c.score,
                strand: c.strand,
                mapq: if rank == 0 && c.score == best1 {
                    top_mq
                } else {
                    0
                },
            })
            .collect();
    }

    let z_thresh = min_zscore as f32;
    let mut out = Vec::with_capacity(if max_hits > 0 { max_hits } else { cands.len() });
    for c in cands {
        let Some(t_seq) = (unsafe { targets.seq_slice_checked(c.t_idx as usize) }) else {
            continue;
        };
        let z = compute_pair_zscore(
            prof, t_seq, c.score, gap_open, gap_extend, n_shuffles, seed, q_idx, c.t_idx, shuf_buf,
            shuf2, sw_sc,
        );
        if z >= z_thresh {
            let mq = if out.is_empty() && c.score == best1 {
                top_mq
            } else {
                0
            };
            out.push(SurvivingPair {
                q_idx,
                t_idx: c.t_idx,
                score: c.score,
                strand: c.strand,
                mapq: mq,
            });
            if max_hits > 0 && out.len() >= max_hits {
                break;
            }
        }
    }
    out
}
