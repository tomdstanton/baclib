//! Parallel batched pairwise sequence alignment (`BlAlignmentsResult`, `bl_align_batched`).

use crate::seq::align::cigar::{left_normalize_cigar_into, lengths_to_offsets};
use crate::soa::buf::{BlBuf, BlSeqsView, slice_or_empty};
use crate::soa::pool::{SendMutPtr, num_threads, parallel_map_init};
use crate::soa::simd::{ExactMatchLut, reverse_complement_into};

use super::*;

#[repr(C)]
pub struct BlAlignmentsResult {
    pub n_pairs: usize,
    pub query_indices: BlBuf,
    pub target_indices: BlBuf,
    pub scores: BlBuf,
    pub matches: BlBuf,
    pub mismatches: BlBuf,
    pub gaps: BlBuf,
    pub mapq: BlBuf,
    pub q_starts: BlBuf,
    pub q_ends: BlBuf,
    pub q_strands: BlBuf,
    pub t_starts: BlBuf,
    pub t_ends: BlBuf,
    pub t_strands: BlBuf,
    pub cigar_ops: BlBuf,
    pub cigar_offsets: BlBuf,
    pub cigar_lengths: BlBuf,
}

impl BlAlignmentsResult {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            n_pairs: 0,
            query_indices: BlBuf::empty::<u32>(),
            target_indices: BlBuf::empty::<u32>(),
            scores: BlBuf::empty::<i32>(),
            matches: BlBuf::empty::<i32>(),
            mismatches: BlBuf::empty::<i32>(),
            gaps: BlBuf::empty::<i32>(),
            mapq: BlBuf::empty::<u8>(),
            q_starts: BlBuf::empty::<i32>(),
            q_ends: BlBuf::empty::<i32>(),
            q_strands: BlBuf::empty::<i8>(),
            t_starts: BlBuf::empty::<i32>(),
            t_ends: BlBuf::empty::<i32>(),
            t_strands: BlBuf::empty::<i8>(),
            cigar_ops: BlBuf::empty::<u32>(),
            cigar_offsets: BlBuf::empty::<i32>(),
            cigar_lengths: BlBuf::empty::<i32>(),
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct AlignmentBatchPtrs {
    pub sc: SendMutPtr<i32>,
    pub m: SendMutPtr<i32>,
    pub mm: SendMutPtr<i32>,
    pub g: SendMutPtr<i32>,
    pub mq: SendMutPtr<u8>,
    pub qs: SendMutPtr<i32>,
    pub qe: SendMutPtr<i32>,
    pub qst: SendMutPtr<i8>,
    pub ts: SendMutPtr<i32>,
    pub te: SendMutPtr<i32>,
    pub cl: SendMutPtr<i32>,
}

impl AlignmentBatchPtrs {
    #[inline(always)]
    pub(crate) unsafe fn write_row(
        &self,
        idx: usize,
        res: PairOutcome,
        qst: i8,
        pair_cigar: &[u32],
        emit_cigar: bool,
        local_cigar: &mut Vec<u32>,
    ) {
        unsafe {
            *self.sc.ptr().add(idx) = res.score;
            *self.m.ptr().add(idx) = res.matches;
            *self.mm.ptr().add(idx) = res.mismatches;
            *self.g.ptr().add(idx) = res.gaps;
            *self.qs.ptr().add(idx) = res.qs;
            *self.qe.ptr().add(idx) = res.qe;
            *self.qst.ptr().add(idx) = qst;
            *self.ts.ptr().add(idx) = res.ts;
            *self.te.ptr().add(idx) = res.te;
            if emit_cigar {
                *self.cl.ptr().add(idx) = pair_cigar.len() as i32;
                local_cigar.extend_from_slice(pair_cigar);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_alignments_tiled<S>(
    n_pairs: usize,
    out_q_idx: Vec<u32>,
    out_t_idx: Vec<u32>,
    default_mapq: u8,
    default_strand: i8,
    emit_cigar: bool,
    init: impl Fn() -> S + Sync + Send,
    work: impl Fn(&mut S, usize, usize, AlignmentBatchPtrs, &mut Vec<u32>) + Sync,
) -> BlAlignmentsResult {
    if n_pairs == 0 {
        return BlAlignmentsResult::empty();
    }
    let mut out_scores = vec![0i32; n_pairs];
    let mut out_matches = vec![0i32; n_pairs];
    let mut out_mismatches = vec![0i32; n_pairs];
    let mut out_gaps = vec![0i32; n_pairs];
    let mut out_mapq = vec![default_mapq; n_pairs];
    let mut out_qs = vec![0i32; n_pairs];
    let mut out_qe = vec![0i32; n_pairs];
    let mut out_qst = vec![0i8; n_pairs];
    let mut out_ts = vec![0i32; n_pairs];
    let mut out_te = vec![0i32; n_pairs];
    let out_tst = vec![if default_strand == 0 { 0i8 } else { 1i8 }; n_pairs];
    let mut cig_lens = vec![0i32; n_pairs];

    let ptrs = AlignmentBatchPtrs {
        sc: SendMutPtr(out_scores.as_mut_ptr()),
        m: SendMutPtr(out_matches.as_mut_ptr()),
        mm: SendMutPtr(out_mismatches.as_mut_ptr()),
        g: SendMutPtr(out_gaps.as_mut_ptr()),
        mq: SendMutPtr(out_mapq.as_mut_ptr()),
        qs: SendMutPtr(out_qs.as_mut_ptr()),
        qe: SendMutPtr(out_qe.as_mut_ptr()),
        qst: SendMutPtr(out_qst.as_mut_ptr()),
        ts: SendMutPtr(out_ts.as_mut_ptr()),
        te: SendMutPtr(out_te.as_mut_ptr()),
        cl: SendMutPtr(cig_lens.as_mut_ptr()),
    };

    let nt = num_threads();
    let n_tiles = (nt * 4).min(n_pairs).max(1);
    let tile_size = n_pairs.div_ceil(n_tiles);

    let tile_cigars: Vec<Vec<u32>> = parallel_map_init(n_tiles, init, |state, tile_id| {
        let lo = tile_id * tile_size;
        let hi = (lo + tile_size).min(n_pairs);
        let mut local_cigar = Vec::new();
        if lo < hi {
            work(state, lo, hi, ptrs, &mut local_cigar);
        }
        if emit_cigar { local_cigar } else { Vec::new() }
    });

    let (cigar_ops_buf, cigar_offs_buf, cigar_lens_buf) = if emit_cigar {
        let (offs, tot) = lengths_to_offsets(&cig_lens);
        let mut all_ops = Vec::with_capacity(tot);
        for chunk in tile_cigars {
            all_ops.extend_from_slice(&chunk);
        }
        (
            BlBuf::from_vec(all_ops),
            BlBuf::from_vec(offs),
            BlBuf::from_vec(cig_lens),
        )
    } else {
        (
            BlBuf::empty::<u32>(),
            BlBuf::from_vec(vec![0i32; n_pairs]),
            BlBuf::from_vec(cig_lens),
        )
    };

    BlAlignmentsResult {
        n_pairs,
        query_indices: BlBuf::from_vec(out_q_idx),
        target_indices: BlBuf::from_vec(out_t_idx),
        scores: BlBuf::from_vec(out_scores),
        matches: BlBuf::from_vec(out_matches),
        mismatches: BlBuf::from_vec(out_mismatches),
        gaps: BlBuf::from_vec(out_gaps),
        mapq: BlBuf::from_vec(out_mapq),
        q_starts: BlBuf::from_vec(out_qs),
        q_ends: BlBuf::from_vec(out_qe),
        q_strands: BlBuf::from_vec(out_qst),
        t_starts: BlBuf::from_vec(out_ts),
        t_ends: BlBuf::from_vec(out_te),
        t_strands: BlBuf::from_vec(out_tst),
        cigar_ops: cigar_ops_buf,
        cigar_offsets: cigar_offs_buf,
        cigar_lengths: cigar_lens_buf,
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_align_batched(
    queries: BlSeqsView,
    targets: BlSeqsView,
    n_pairs: usize,
    has_indices_flag: u8,
    is_seeded_flag: u8,
    q_indices_ptr: *const u32,
    t_indices_ptr: *const u32,
    diag_offsets_ptr: *const i32,
    anchor_strands_ptr: *const i8,
    lut_ptr: *const i8,
    comp_lut_ptr: *const u8,
    gap_open: i32,
    gap_extend: i32,
    k: i32,
    block_size: i32,
    z_drop: i32,
    mode_id: i32,
    emit_cigar_flag: u8,
    both_strands_flag: u8,
    default_strand: i8,
    out: *mut BlAlignmentsResult,
) {
    if out.is_null() {
        return;
    }
    if n_pairs == 0 || lut_ptr.is_null() || comp_lut_ptr.is_null() {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    }

    let is_seeded = is_seeded_flag != 0;
    let has_indices = has_indices_flag != 0 || is_seeded;
    if has_indices && (q_indices_ptr.is_null() || t_indices_ptr.is_null()) {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    }
    if is_seeded && diag_offsets_ptr.is_null() {
        unsafe { *out = BlAlignmentsResult::empty() };
        return;
    }

    let lut: &[i8; 65536] = unsafe { &*(lut_ptr as *const [i8; 65536]) };
    let comp_lut: &[u8; 256] = unsafe { &*(comp_lut_ptr as *const [u8; 256]) };
    let em = ExactMatchLut::from_lut(lut);
    let aa_mat = build_aa_matrix(lut);
    let gaps = make_gaps(gap_open, gap_extend);
    let emit_cigar = emit_cigar_flag != 0;
    let both_strands = both_strands_flag != 0;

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
    let diag_offsets = if is_seeded {
        unsafe { slice_or_empty(diag_offsets_ptr, n_pairs) }
    } else {
        &[]
    };
    let a_strands = if is_seeded && !anchor_strands_ptr.is_null() {
        unsafe { slice_or_empty(anchor_strands_ptr, n_pairs) }
    } else {
        &[]
    };

    let out_q_idx: Vec<u32> = if has_indices {
        q_indices.to_vec()
    } else {
        (0..n_pairs as u32).collect()
    };
    let out_t_idx: Vec<u32> = if has_indices {
        t_indices.to_vec()
    } else {
        (0..n_pairs as u32).collect()
    };

    let res_batch = pack_alignments_tiled(
        n_pairs,
        out_q_idx,
        out_t_idx,
        255,
        default_strand,
        emit_cigar,
        || (AlignScratch::new(), Vec::<u32>::new()),
        |(sc, pair_cigar), lo, hi, ptrs, local_cigar| {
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
                let mut st = if is_seeded && !a_strands.is_empty() {
                    if default_strand == 0 {
                        0i8
                    } else {
                        a_strands[idx]
                    }
                } else {
                    default_strand
                };
                let (Some(seq1), Some(seq2)) = (unsafe { queries.seq_slice_checked(qi) }, unsafe {
                    targets.seq_slice_checked(ti)
                }) else {
                    unsafe { *ptrs.qst.ptr().add(idx) = st };
                    continue;
                };
                let len1 = seq1.len() as i32;
                let diag_off = if is_seeded { diag_offsets[idx] } else { 0 };

                pair_cigar.clear();
                let mut res = if is_seeded && st < 0 {
                    let mut rc_tmp = core::mem::take(&mut sc.rc_seq);
                    reverse_complement_into(seq1, comp_lut, &mut rc_tmp);
                    let r = align_one_pair_with_ctx(
                        &rc_tmp, seq2, &aa_mat, lut, &em, gaps, gap_open, gap_extend, k,
                        block_size, z_drop, is_seeded, diag_off, mode_id, emit_cigar, pair_cigar,
                        sc,
                    );
                    sc.rc_seq = rc_tmp;
                    r
                } else {
                    align_one_pair_with_ctx(
                        seq1, seq2, &aa_mat, lut, &em, gaps, gap_open, gap_extend, k, block_size,
                        z_drop, is_seeded, diag_off, mode_id, emit_cigar, pair_cigar, sc,
                    )
                };

                if !is_seeded && both_strands && !seq1.is_empty() && !seq2.is_empty() {
                    let mut rc_tmp = core::mem::take(&mut sc.rc_seq);
                    let mut rc_cig = core::mem::take(&mut sc.rc_cigar);
                    reverse_complement_into(seq1, comp_lut, &mut rc_tmp);
                    rc_cig.clear();
                    let r_rc = align_one_pair_with_ctx(
                        &rc_tmp,
                        seq2,
                        &aa_mat,
                        lut,
                        &em,
                        gaps,
                        gap_open,
                        gap_extend,
                        k,
                        block_size,
                        z_drop,
                        false,
                        0,
                        mode_id,
                        emit_cigar,
                        &mut rc_cig,
                        sc,
                    );
                    if r_rc.score > res.score {
                        res = r_rc;
                        st = -1;
                        if emit_cigar {
                            pair_cigar.clear();
                            pair_cigar.extend_from_slice(&rc_cig);
                        }
                    }
                    sc.rc_seq = rc_tmp;
                    sc.rc_cigar = rc_cig;
                }

                let (mut qs, mut qe) = (res.qs, res.qe);
                if st < 0 && qe > qs {
                    qs = len1 - qe;
                    qe = len1 - res.qs;
                }
                res.qs = qs;
                res.qe = qe;
                if emit_cigar && !pair_cigar.is_empty() && qe > qs && res.te > res.ts {
                    let mut norm_stack = core::mem::take(&mut sc.norm_stack);
                    let mut norm_cig = core::mem::take(&mut sc.norm_cigar);
                    left_normalize_cigar_into(
                        seq1,
                        qs as usize,
                        qe as usize,
                        st,
                        seq2,
                        res.ts as usize,
                        res.te as usize,
                        comp_lut,
                        pair_cigar,
                        &mut norm_stack,
                        &mut norm_cig,
                    );
                    core::mem::swap(pair_cigar, &mut norm_cig);
                    sc.norm_stack = norm_stack;
                    sc.norm_cigar = norm_cig;
                }

                unsafe {
                    ptrs.write_row(idx, res, st, pair_cigar, emit_cigar, local_cigar);
                }
            }
        },
    );

    unsafe {
        *out = res_batch;
    }
}
