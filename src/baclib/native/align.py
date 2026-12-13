r"""Typed zero-copy Rust `SIMD` wrappers (`NativeAlign`) for anchors, CIGARs, pairwise/profile alignment, and motifs."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.native.loader import BlBuf, BlSeqsView, Native
from baclib.native.seq import BlSeedsResult, NativeSeq
from baclib.types import Types


class BlCigarsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_cigar_parse_spans`, `bl_cigar_normalize`, `bl_cigar_left_normalize`, and `bl_refine_cigars`."""

    _fields_ = (("ops", BlBuf), ("offsets", BlBuf), ("lengths", BlBuf))


class BlAnchorsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_search_seeds`."""

    _fields_ = (
        ("n_anchors", ctypes.c_size_t),
        *((k, BlBuf) for k in "query_indices target_indices scores offsets q_pos t_pos spans strands".split()),
    )


class BlChainsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_chain_anchors`."""

    _fields_ = (
        ("n_chains", ctypes.c_size_t),
        *(
            (k, BlBuf)
            for k in (
                "query_indices target_indices scores sub_scores mapq q_starts q_ends q_strands "
                "t_starts t_ends t_strands is_primary offsets lengths anchor_q_pos anchor_t_pos anchor_spans"
            ).split()
        ),
    )


class BlAlignmentsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_align_batched`, `bl_align_search`, `bl_align_chains`, and `bl_profile_align_batched`."""

    _fields_ = (
        ("n_pairs", ctypes.c_size_t),
        *(
            (k, BlBuf)
            for k in (
                "query_indices target_indices scores matches mismatches gaps mapq q_starts q_ends "
                "q_strands t_starts t_ends t_strands cigar_ops cigar_offsets cigar_lengths"
            ).split()
        ),
    )


class BlProfilesResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_profile_from_msas` and `bl_profile_from_alignments`."""

    _fields_ = (
        ("n_profiles", ctypes.c_size_t),
        ("total_len", ctypes.c_size_t),
        ("n_syms", ctypes.c_size_t),
        *((k, BlBuf) for k in "probs log_odds gap_open_del gap_open_ins neff offsets lengths".split()),
    )


class BlMotifScanResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_motif_scan`."""

    _fields_ = (
        ("n_hits", ctypes.c_size_t),
        *((k, BlBuf) for k in "seq_indices motif_indices starts ends strands scores pvalues window_counts".split()),
    )


@final
class NativeAlign:
    r"""Static namespace wrapping `baclib_simd` alignment, CIGAR, profile, and motif entry points."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeAlign is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i8 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_int8
        u16, i32, u64, f64 = ctypes.c_uint16, ctypes.c_int32, ctypes.c_uint64, ctypes.c_double
        p_buf, p_cig = ctypes.POINTER(BlBuf), ctypes.POINTER(BlCigarsResult)
        p_prof, p_seeds = ctypes.POINTER(BlProfilesResult), ctypes.POINTER(BlSeedsResult)
        p_aln, p_mot = ctypes.POINTER(BlAlignmentsResult), ctypes.POINTER(BlMotifScanResult)
        prof_head = [sz, vp, vp, sz, vp, sz, sz, vp, vp, BlSeqsView, sz, vp, vp, f64, i8, sz, u8, u8]
        prof_args = [*prof_head, *[vp] * 4, *[i32] * 6, u8, u8, i8, p_aln]
        s_head = [sz, vp, vp, sz, vp, vp, sz, *[vp] * 3, sz, *[vp] * 3, sz]
        s_tail = [i32, u16, i32, i32, f64, u8, sz, i32, u8, BlSeqsView, BlSeqsView, vp, vp, i8, u8, u8]
        search_args = [*s_head, *s_tail, ctypes.POINTER(BlAnchorsResult)]
        return (
            ("bl_cigar_parse_spans", [vp, sz, vp, vp, sz, p_cig], u8),
            ("bl_cigar_format_bytes", [vp, sz, vp, vp, sz, p_buf, p_buf, p_buf], None),
            ("bl_cigar_span_lengths", [vp, sz, vp, vp, sz, *[vp] * 4], None),
            ("bl_cigar_op_stats", [vp, sz, vp, vp, sz, vp, vp], None),
            ("bl_cigar_reverse", [vp, sz, vp, vp, sz, u8, p_buf, p_buf], None),
            ("bl_cigar_normalize", [vp, sz, vp, vp, sz, u8, u8, p_cig], None),
            ("bl_cigar_left_normalize", [BlSeqsView, BlSeqsView, vp, sz, vp, vp, sz, *[vp] * 8, p_cig], None),
            ("bl_cigar_with_soft_clips", [vp, sz, *[vp] * 5, sz, p_cig], None),
            ("bl_score_diagonals", [BlSeqsView, BlSeqsView, vp, vp, vp, sz, i32, sz, vp, vp, vp], None),
            ("bl_score_cigars", [BlSeqsView, BlSeqsView, vp, sz, vp, vp, sz, *[vp] * 9, *[i32] * 4, *[vp] * 4], None),
            ("bl_refine_cigars", [BlSeqsView, BlSeqsView, vp, sz, vp, vp, sz, *[vp] * 9, p_cig], None),
            ("bl_search_seeds", search_args, None),
            (
                "bl_chain_anchors",
                [sz, *[vp] * 7, sz, i32, i32, i32, sz, i32, f64, sz, f64, ctypes.POINTER(BlChainsResult)],
                None,
            ),
            ("bl_align_batched", [BlSeqsView, BlSeqsView, sz, u8, u8, *[vp] * 6, *[i32] * 6, u8, u8, i8, p_aln], None),
            ("bl_align_scores", [BlSeqsView, BlSeqsView, u8, sz, u8, *[vp] * 4, i32, i32, u8, vp], None),
            (
                "bl_align_search",
                [BlSeqsView, BlSeqsView, vp, sz, u8, f64, sz, u64, u8, vp, vp, *[i32] * 5, u8, u8, i8, p_aln],
                None,
            ),
            ("bl_align_zscores", [BlSeqsView, BlSeqsView, *[vp] * 3, sz, vp, vp, i32, i32, u8, sz, u64, vp], None),
            (
                "bl_align_chains",
                [BlSeqsView, BlSeqsView, sz, *[vp] * 10, sz, vp, vp, *[i32] * 5, *[u8] * 3, p_aln],
                None,
            ),
            ("bl_profile_from_msas", [BlSeqsView, sz, vp, sz, *[vp] * 3, f64, i32, f64, f64, u8, u8, p_prof], None),
            (
                "bl_profile_from_alignments",
                [BlSeqsView, BlSeqsView, sz, *[vp] * 8, sz, vp, vp, sz, *[vp] * 4, f64, i32, f64, u8, p_prof],
                None,
            ),
            (
                "bl_profile_extract_seeds",
                [sz, vp, sz, vp, vp, sz, f64, sz, f64, sz, *[u8] * 3, *[vp] * 3, u8, p_seeds],
                None,
            ),
            ("bl_profile_align_batched", prof_args, None),
            ("bl_motifs_score_thresholds", [vp, sz, vp, vp, sz, sz, vp, vp, vp], None),
            ("bl_motifs_pvalues", [vp, sz, vp, vp, sz, sz, vp, vp, vp, sz, vp], None),
            ("bl_motif_scan", [BlSeqsView, vp, vp, sz, vp, vp, sz, vp, sz, *[vp] * 3, u8, p_mot], None),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @staticmethod
    def _unpack_alignments(
        res: BlAlignmentsResult,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        t = Native.take_array
        return (
            t(res.query_indices, np.uint32),
            t(res.target_indices, np.uint32),
            t(res.scores, np.int32),
            t(res.matches, np.int32),
            t(res.mismatches, np.int32),
            t(res.gaps, np.int32),
            t(res.mapq, np.uint8),
            t(res.q_starts, np.int32),
            t(res.q_ends, np.int32),
            t(res.q_strands, np.int8),
            t(res.t_starts, np.int32),
            t(res.t_ends, np.int32),
            t(res.t_strands, np.int8),
            t(res.cigar_ops, np.uint32),
            t(res.cigar_offsets, np.int32),
            t(res.cigar_lengths, np.int32),
        )

    # 1. Scoring, Seed Search, Chaining, & Batched Alignment -----------------------------------------------------------
    @classmethod
    def score_diagonals(
        cls,
        queries: Any,
        targets: Any,
        q_idx: Types.UInt32Array,
        t_idx: Types.UInt32Array,
        diags: Types.Int32Array,
        window: int,
        min_span: int,
        lut: Types.Int8Array[int, int],
    ) -> tuple[Types.Int32Array, Types.Int32Array]:
        n = len(q_idx)
        if n == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32
        out_sc, out_off = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32)
        p = Native.ptr
        args = (p(q_idx), p(t_idx), p(diags), n, max(0, int(window)), max(0, int(min_span)), p(lut))
        cls._lib().bl_score_diagonals(
            Native.seqs_view(queries), Native.seqs_view(targets), *args, p(out_sc), p(out_off)
        )
        return out_sc, out_off

    @classmethod
    def score_cigars(
        cls,
        queries: Any,
        targets: Any,
        cigars: Any,
        q_idx: Types.UInt32Array,
        t_idx: Types.UInt32Array,
        qs: Types.Int32Array,
        qe: Types.Int32Array,
        qst: Types.Int8Array,
        ts: Types.Int32Array,
        te: Types.Int32Array,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
        gap_open: int,
        gap_extend: int,
        gap_open2: int,
        gap_extend2: int,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        n = len(cigars)
        if n == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32
        out_sc, out_m = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
        out_mm, out_g = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
        p = Native.ptr
        c_in = (p(cigars.ops), len(cigars.ops), p(cigars.offsets), p(cigars.lengths), n)
        iv_in = (p(q_idx), p(t_idx), p(qs), p(qe), p(qst), p(ts), p(te), p(lut), p(comp_lut))
        g_in = (int(gap_open), int(gap_extend), int(gap_open2), int(gap_extend2))
        outs = (p(out_sc), p(out_m), p(out_mm), p(out_g))
        cls._lib().bl_score_cigars(Native.seqs_view(queries), Native.seqs_view(targets), *c_in, *iv_in, *g_in, *outs)
        return out_sc, out_m, out_mm, out_g

    @classmethod
    def refine_cigars(
        cls,
        queries: Any,
        targets: Any,
        cigars: Any,
        q_idx: Types.UInt32Array,
        t_idx: Types.UInt32Array,
        qs: Types.Int32Array,
        qe: Types.Int32Array,
        qst: Types.Int8Array,
        ts: Types.Int32Array,
        te: Types.Int32Array,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
    ) -> tuple[Types.UInt32Array, Types.Int32Array, Types.Int32Array]:
        res = BlCigarsResult()
        p = Native.ptr
        c_in = (p(cigars.ops), len(cigars.ops), p(cigars.offsets), p(cigars.lengths), len(cigars))
        iv_in = (p(q_idx), p(t_idx), p(qs), p(qe), p(qst), p(ts), p(te), p(lut), p(comp_lut))
        cls._lib().bl_refine_cigars(
            Native.seqs_view(queries), Native.seqs_view(targets), *c_in, *iv_in, ctypes.byref(res)
        )
        return cls._unpack_cigars(res)

    @classmethod
    def search_seeds(
        cls,
        num_queries: int,
        q_seed_offs: Types.Int32Array,
        q_seed_lens: Types.Int32Array,
        q_base: int,
        q_positions: Types.UInt32Array,
        q_strands: Types.Int8Array,
        q_seq_lens: Types.Int32Array,
        match_starts: Types.UInt32Array,
        match_ends: Types.UInt32Array,
        t_seq_indices: Types.UInt32Array,
        t_positions: Types.UInt32Array,
        t_strands: Types.Int8Array,
        mode: int,
        k_span: int,
        min_score: int,
        min_ungapped_score: int,
        min_coverage: float,
        upper_triangle: bool,
        max_occ: int,
        min_self_shift: int,
        has_seqs: bool,
        queries: Any,
        targets: Any,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
        strand_val: int,
        canonical_both: bool,
        use_diag_votes: bool,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt16Array,
        Types.Int8Array,
    ]:
        res = BlAnchorsResult()
        p = Native.ptr
        qv = Native.seqs_view(queries) if has_seqs else Native.empty_seqs_view()
        tv = Native.seqs_view(targets) if has_seqs else Native.empty_seqs_view()
        q1 = (int(num_queries), p(q_seed_offs), p(q_seed_lens), int(q_base))
        q2 = (p(q_positions), p(q_strands), len(q_positions), p(q_seq_lens))
        m1 = (p(match_starts), p(match_ends), len(match_starts), p(t_seq_indices))
        m2 = (p(t_positions), p(t_strands), len(t_seq_indices), int(mode), int(k_span))
        c1 = (int(min_score), int(min_ungapped_score), float(min_coverage), int(bool(upper_triangle)))
        c2 = (int(max_occ), int(min_self_shift), int(bool(has_seqs)), qv, tv, p(lut), p(comp_lut))
        c3 = (int(strand_val), int(bool(canonical_both)), int(bool(use_diag_votes)), ctypes.byref(res))
        cls._lib().bl_search_seeds(*q1, *q2, *m1, *m2, *c1, *c2, *c3)
        t = Native.take_array
        return (
            t(res.query_indices, np.uint32),
            t(res.target_indices, np.uint32),
            t(res.scores, np.uint32),
            t(res.offsets, np.int32),
            t(res.q_pos, np.int32),
            t(res.t_pos, np.int32),
            t(res.spans, np.uint16),
            t(res.strands, np.int8),
        )

    @classmethod
    def chain_anchors(
        cls,
        anchors: Any,
        q_lens: Types.Int32Array,
        max_dist_x: int,
        max_dist_y: int,
        max_band: int,
        min_cnt: int,
        min_score: int,
        gap_scale: float,
        max_skip: int,
        mask_level: float,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.BoolArray,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt16Array,
    ]:
        res = BlChainsResult()
        p = Native.ptr
        a1 = (len(anchors), p(anchors.query_indices), p(anchors.target_indices), p(anchors.q_pos))
        a2 = (p(anchors.t_pos), p(anchors.spans), p(anchors.strands), p(q_lens), len(q_lens))
        c1 = (int(max_dist_x), int(max_dist_y), int(max_band), max(1, int(min_cnt)), int(min_score))
        c2 = (float(gap_scale), max(0, int(max_skip)), float(mask_level), ctypes.byref(res))
        cls._lib().bl_chain_anchors(*a1, *a2, *c1, *c2)
        t = Native.take_array
        return (
            t(res.query_indices, np.uint32),
            t(res.target_indices, np.uint32),
            t(res.scores, np.int32),
            t(res.sub_scores, np.int32),
            t(res.mapq, np.uint8),
            t(res.q_starts, np.int32),
            t(res.q_ends, np.int32),
            t(res.q_strands, np.int8),
            t(res.t_starts, np.int32),
            t(res.t_ends, np.int32),
            t(res.t_strands, np.int8),
            t(res.is_primary, np.bool_),
            t(res.offsets, np.int32),
            t(res.lengths, np.int32),
            t(res.anchor_q_pos, np.int32),
            t(res.anchor_t_pos, np.int32),
            t(res.anchor_spans, np.uint16),
        )

    @classmethod
    def align_batched(
        cls,
        queries: Any,
        targets: Any,
        n_pairs: int,
        has_idx: bool,
        is_seeded: bool,
        q_ptr: int,
        t_ptr: int,
        offs_ptr: int,
        strands_ptr: int,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
        gap_open: int,
        gap_extend: int,
        k: int,
        block_size: int,
        z_drop: int,
        mode_id: int,
        emit_cigar: bool,
        both_strands: bool,
        def_st: int,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        res = BlAlignmentsResult()
        p1 = (int(n_pairs), int(bool(has_idx)), int(bool(is_seeded)), int(q_ptr), int(t_ptr))
        p2 = (int(offs_ptr), int(strands_ptr), Native.ptr(lut), Native.ptr(comp_lut))
        c1 = (int(gap_open), int(gap_extend), int(k), int(block_size), int(z_drop), int(mode_id))
        c2 = (int(bool(emit_cigar)), int(bool(both_strands)), int(def_st), ctypes.byref(res))
        cls._lib().bl_align_batched(Native.seqs_view(queries), Native.seqs_view(targets), *p1, *p2, *c1, *c2)
        return cls._unpack_alignments(res)

    @classmethod
    def align_scores(
        cls,
        queries: Any,
        targets: Any,
        all_pairs: bool,
        n_pairs: int,
        has_idx: bool,
        q_ptr: int,
        t_ptr: int,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
        gap_open: int,
        gap_extend: int,
        both_strands: bool,
        out_scores: Types.Int32Array,
    ) -> None:
        ptrs = (int(bool(all_pairs)), int(n_pairs), int(bool(has_idx)), int(q_ptr), int(t_ptr))
        cfg = (Native.ptr(lut), Native.ptr(comp_lut), int(gap_open), int(gap_extend), int(bool(both_strands)))
        cls._lib().bl_align_scores(
            Native.seqs_view(queries), Native.seqs_view(targets), *ptrs, *cfg, Native.ptr(out_scores)
        )

    @classmethod
    def align_search(
        cls,
        queries: Any,
        targets: Any,
        min_scores: Types.Int32Array,
        max_hits: int,
        use_zscore: bool,
        min_zscore: float,
        n_shuffles: int,
        seed: int,
        exclude_self: bool,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
        gap_open: int,
        gap_extend: int,
        k: int,
        block_size: int,
        z_drop: int,
        emit_cigar: bool,
        both_strands: bool,
        def_st: int,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        res = BlAlignmentsResult()
        filt = (Native.ptr(min_scores), int(max_hits), int(bool(use_zscore)), float(min_zscore), int(n_shuffles))
        luts = (int(seed) & 0xFFFF_FFFF_FFFF_FFFF, int(bool(exclude_self)), Native.ptr(lut), Native.ptr(comp_lut))
        cfg = (int(gap_open), int(gap_extend), int(k), int(block_size), int(z_drop))
        flgs = (int(bool(emit_cigar)), int(bool(both_strands)), int(def_st))
        cls._lib().bl_align_search(
            Native.seqs_view(queries), Native.seqs_view(targets), *filt, *luts, *cfg, *flgs, ctypes.byref(res)
        )
        return cls._unpack_alignments(res)

    @classmethod
    def align_zscores(
        cls,
        queries: Any,
        targets: Any,
        q_indices: Types.UInt32Array,
        t_indices: Types.UInt32Array,
        scores: Types.Int32Array,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
        gap_open: int,
        gap_extend: int,
        both_strands: bool,
        n_shuffles: int,
        seed: int,
    ) -> Types.Float32Array:
        n = len(scores)
        if n == 0:
            return Types.EMPTY_F32
        out = np.zeros(n, dtype=np.float32)
        p = Native.ptr
        ptrs = (p(q_indices), p(t_indices), p(scores), n, p(lut), p(comp_lut))
        cfg = (
            int(gap_open),
            int(gap_extend),
            int(bool(both_strands)),
            int(n_shuffles),
            int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
        )
        cls._lib().bl_align_zscores(Native.seqs_view(queries), Native.seqs_view(targets), *ptrs, *cfg, p(out))
        return out

    @classmethod
    def align_chains(
        cls,
        queries: Any,
        targets: Any,
        chains: Any,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
        gap_open: int,
        gap_extend: int,
        k: int,
        block_size: int,
        z_drop: int,
        emit_cigar: bool,
        split_on_zdrop: bool,
        is_stranded: bool,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        res = BlAlignmentsResult()
        p = Native.ptr
        c_a = (
            len(chains),
            p(chains.query_indices),
            p(chains.target_indices),
            p(chains.query_intervals.strands),
            p(chains.target_intervals.strands),
            p(chains.mapq),
        )
        c_b = (
            p(chains.offsets),
            p(chains.lengths),
            p(chains.anchor_q_pos),
            p(chains.anchor_t_pos),
            p(chains.anchor_spans),
            len(chains.anchor_q_pos),
            p(lut),
            p(comp_lut),
        )
        cfg = (
            int(gap_open),
            int(gap_extend),
            int(k),
            int(block_size),
            int(z_drop),
            int(bool(emit_cigar)),
            int(bool(is_stranded)),
            int(bool(split_on_zdrop)),
        )
        cls._lib().bl_align_chains(
            Native.seqs_view(queries), Native.seqs_view(targets), *c_a, *c_b, *cfg, ctypes.byref(res)
        )
        return cls._unpack_alignments(res)

    # 2. CIGAR Codec & Algebra -----------------------------------------------------------------------------------------
    @staticmethod
    def _prep_cigar(ops: Types.UInt32Array, offsets: Types.Int32Array, lengths: Types.Int32Array) -> tuple[Any, ...]:
        op_c = np.ascontiguousarray(ops, dtype=np.uint32)
        of_c = np.ascontiguousarray(offsets, dtype=np.int32)
        ln_c = np.ascontiguousarray(lengths, dtype=np.int32)
        return op_c, of_c, ln_c, Native.ptr(op_c), len(op_c), Native.ptr(of_c), Native.ptr(ln_c), len(of_c)

    @staticmethod
    def _unpack_cigars(res: BlCigarsResult) -> tuple[Types.UInt32Array, Types.Int32Array, Types.Int32Array]:
        t = Native.take_array
        return t(res.ops, np.uint32), t(res.offsets, np.int32), t(res.lengths, np.int32)

    @classmethod
    def cigar_parse_spans(
        cls, buf: Types.UInt8Array, starts: Types.Int32Array, ends: Types.Int32Array
    ) -> tuple[bool, Types.UInt32Array, Types.Int32Array, Types.Int32Array]:
        b_c = np.ascontiguousarray(buf, dtype=np.uint8)
        s_c, e_c = np.ascontiguousarray(starts, dtype=np.int32), np.ascontiguousarray(ends, dtype=np.int32)
        res = BlCigarsResult()
        ok = bool(
            cls._lib().bl_cigar_parse_spans(
                Native.ptr(b_c), len(b_c), Native.ptr(s_c), Native.ptr(e_c), len(s_c), ctypes.byref(res)
            )
        )
        ops, offs, lens = cls._unpack_cigars(res)
        return ok, ops, offs, lens

    @classmethod
    def cigar_format_bytes(
        cls, ops: Types.UInt32Array, offsets: Types.Int32Array, lengths: Types.Int32Array
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        _, _, _, op_p, op_n, of_p, ln_p, n = cls._prep_cigar(ops, offsets, lengths)
        b_buf, o_buf, l_buf = BlBuf(), BlBuf(), BlBuf()
        cls._lib().bl_cigar_format_bytes(
            op_p, op_n, of_p, ln_p, n, ctypes.byref(b_buf), ctypes.byref(o_buf), ctypes.byref(l_buf)
        )
        t = Native.take_array
        return t(b_buf, np.uint8), t(o_buf, np.int32), t(l_buf, np.int32)

    @classmethod
    def cigar_span_lengths(
        cls, ops: Types.UInt32Array, offsets: Types.Int32Array, lengths: Types.Int32Array
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        _, _, _, op_p, op_n, of_p, ln_p, n = cls._prep_cigar(ops, offsets, lengths)
        if n == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32
        ql, tl, al = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32)
        ov = np.full(n, -1, dtype=np.int32)
        cls._lib().bl_cigar_span_lengths(
            op_p, op_n, of_p, ln_p, n, Native.ptr(ql), Native.ptr(tl), Native.ptr(al), Native.ptr(ov)
        )
        return ql, tl, al, ov

    @classmethod
    def cigar_op_stats(
        cls, ops: Types.UInt32Array, offsets: Types.Int32Array, lengths: Types.Int32Array
    ) -> tuple[Types.Int32Array[int, int], Types.Int32Array]:
        _, _, _, op_p, op_n, of_p, ln_p, n = cls._prep_cigar(ops, offsets, lengths)
        counts = np.zeros((n, 9), dtype=np.int32)
        if n == 0:
            return counts, Types.EMPTY_I32
        gap_opens = np.zeros(n, dtype=np.int32)
        cls._lib().bl_cigar_op_stats(op_p, op_n, of_p, ln_p, n, Native.ptr(counts), Native.ptr(gap_opens))
        return counts, gap_opens

    @classmethod
    def cigar_reverse(
        cls, ops: Types.UInt32Array, offsets: Types.Int32Array, lengths: Types.Int32Array, swap_indels: bool
    ) -> tuple[Types.UInt32Array, Types.Int32Array]:
        _, _, _, op_p, op_n, of_p, ln_p, n = cls._prep_cigar(ops, offsets, lengths)
        o_ops, o_offs = BlBuf(), BlBuf()
        cls._lib().bl_cigar_reverse(
            op_p, op_n, of_p, ln_p, n, int(bool(swap_indels)), ctypes.byref(o_ops), ctypes.byref(o_offs)
        )
        return Native.take_array(o_ops, np.uint32), Native.take_array(o_offs, np.int32)

    @classmethod
    def cigar_normalize(
        cls,
        ops: Types.UInt32Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        collapse_eqx: bool,
        strip_clip: bool,
    ) -> tuple[Types.UInt32Array, Types.Int32Array, Types.Int32Array]:
        _, _, _, op_p, op_n, of_p, ln_p, n = cls._prep_cigar(ops, offsets, lengths)
        res = BlCigarsResult()
        cls._lib().bl_cigar_normalize(
            op_p, op_n, of_p, ln_p, n, int(bool(collapse_eqx)), int(bool(strip_clip)), ctypes.byref(res)
        )
        return cls._unpack_cigars(res)

    @classmethod
    def cigar_left_normalize(
        cls,
        queries: Any,
        targets: Any,
        ops: Types.UInt32Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        q_idx: Types.UInt32Array,
        t_idx: Types.UInt32Array,
        qs: Types.Int32Array,
        qe: Types.Int32Array,
        qst: Types.Int8Array,
        ts: Types.Int32Array,
        te: Types.Int32Array,
        comp_lut: Types.UInt8Array,
    ) -> tuple[Types.UInt32Array, Types.Int32Array, Types.Int32Array]:
        _, _, _, op_p, op_n, of_p, ln_p, n = cls._prep_cigar(ops, offsets, lengths)
        res = BlCigarsResult()
        p = Native.ptr
        iv_in = (p(q_idx), p(t_idx), p(qs), p(qe), p(qst), p(ts), p(te), p(comp_lut))
        cls._lib().bl_cigar_left_normalize(
            Native.seqs_view(queries), Native.seqs_view(targets), op_p, op_n, of_p, ln_p, n, *iv_in, ctypes.byref(res)
        )
        return cls._unpack_cigars(res)

    @classmethod
    def cigar_with_soft_clips(
        cls,
        ops: Types.UInt32Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        q_starts: Types.Int32Array,
        q_ends: Types.Int32Array,
        q_lens: Types.Int32Array,
    ) -> tuple[Types.UInt32Array, Types.Int32Array, Types.Int32Array]:
        _, _, _, op_p, op_n, of_p, ln_p, n = cls._prep_cigar(ops, offsets, lengths)
        res = BlCigarsResult()
        cls._lib().bl_cigar_with_soft_clips(
            op_p, op_n, of_p, ln_p, Native.ptr(q_starts), Native.ptr(q_ends), Native.ptr(q_lens), n, ctypes.byref(res)
        )
        return cls._unpack_cigars(res)

    # 3. Sequence Profiles, Neighborhood Seeding & Profile Alignment ---------------------------------------------------
    @staticmethod
    def _unpack_profiles(
        res: BlProfilesResult,
    ) -> tuple[
        Types.Float32Array[int, int],
        Types.Float32Array[int, int],
        Types.Int8Array,
        Types.Int8Array,
        Types.Float32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        n_syms, tot_len = max(int(res.n_syms), 1), int(res.total_len)
        t = Native.take_array
        return (
            t(res.probs, np.float32).reshape(tot_len, n_syms),
            t(res.log_odds, np.float32).reshape(tot_len, n_syms),
            t(res.gap_open_del, np.int8),
            t(res.gap_open_ins, np.int8),
            t(res.neff, np.float32),
            t(res.offsets, np.int32),
            t(res.lengths, np.int32),
        )

    @classmethod
    def profile_from_msas(
        cls,
        seqs: Any,
        msa_indptr: Types.Int32Array,
        matrix: Any,
        bg: Types.Float32Array,
        cond: Types.Float32Array[int, int],
        *,
        base_gap_open: int,
        pseudocount_beta: float,
        min_col_occupancy: float,
        use_henikoff: bool,
        comp_bias: bool,
    ) -> tuple[
        Types.Float32Array[int, int],
        Types.Float32Array[int, int],
        Types.Int8Array,
        Types.Int8Array,
        Types.Float32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        alph = matrix.alphabet
        res = BlProfilesResult()
        p = Native.ptr
        a1 = (Native.seqs_view(seqs), max(0, len(msa_indptr) - 1), p(msa_indptr), len(alph))
        a2 = (p(alph.kmer_lut), p(bg), p(cond), float(matrix.lambda_), int(base_gap_open))
        a3 = (float(pseudocount_beta), float(min_col_occupancy), int(bool(use_henikoff)), int(bool(comp_bias)))
        cls._lib().bl_profile_from_msas(*a1, *a2, *a3, ctypes.byref(res))
        return cls._unpack_profiles(res)

    @classmethod
    def profile_from_alignments(
        cls,
        queries: Any,
        targets: Any,
        alns: Any,
        matrix: Any,
        bg: Types.Float32Array,
        cond: Types.Float32Array[int, int],
        *,
        base_gap_open: int,
        pseudocount_beta: float,
        comp_bias: bool,
    ) -> tuple[
        Types.Float32Array[int, int],
        Types.Float32Array[int, int],
        Types.Int8Array,
        Types.Int8Array,
        Types.Float32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        alph = matrix.alphabet
        c_ptr = Native.ptr(alph.complement_lut) if alph.supports_canonical else 0
        res = BlProfilesResult()
        p = Native.ptr
        qi, ti, cig = alns.query_intervals, alns.target_intervals, alns.cigars
        a1 = (len(alns), p(alns.query_indices), p(alns.target_indices), p(qi.starts), p(qi.ends))
        a2 = (p(qi.strands), p(ti.starts), p(ti.ends), p(cig.ops), len(cig.ops), p(cig.offsets))
        c1 = (p(cig.lengths), len(alph), p(alph.kmer_lut), c_ptr, p(bg), p(cond))
        cfg = (float(matrix.lambda_), int(base_gap_open), float(pseudocount_beta), int(bool(comp_bias)))
        cls._lib().bl_profile_from_alignments(
            Native.seqs_view(queries), Native.seqs_view(targets), *a1, *a2, *c1, *cfg, ctypes.byref(res)
        )
        return cls._unpack_profiles(res)

    @classmethod
    def profile_extract_seeds(
        cls,
        log_odds: Types.Float32Array[int, int],
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        *,
        score_scale: float,
        k: int,
        min_score: float,
        max_kmer_per_pos: int,
        hasher_kind: int,
        canonical: bool,
        bits_per_char: int,
        comp_sym_idx: Types.UInt8Array | None,
        sym_seeds: Types.UInt64Array | None,
        comp_sym_seeds: Types.UInt64Array | None,
        sort_by_hash: bool,
    ) -> tuple[Types.UInt64Array, Types.UInt32Array, Types.Int8Array, Types.Int32Array, Types.Int32Array]:
        tot_len, n_syms = log_odds.shape
        res = BlSeedsResult()
        p = Native.ptr
        in_a = (
            len(offsets),
            p(log_odds),
            tot_len,
            p(offsets),
            p(lengths),
            n_syms,
            float(score_scale),
            int(k),
            float(min_score),
        )
        in_b = (int(max_kmer_per_pos), int(hasher_kind), int(bool(canonical)), int(bits_per_char))
        in_c = (
            0 if comp_sym_idx is None else p(comp_sym_idx),
            0 if sym_seeds is None else p(sym_seeds),
            0 if comp_sym_seeds is None else p(comp_sym_seeds),
            int(bool(sort_by_hash)),
        )
        cls._lib().bl_profile_extract_seeds(*in_a, *in_b, *in_c, ctypes.byref(res))
        return NativeSeq._unpack_seeds(res)

    @classmethod
    def profile_align_batched(
        cls,
        aligner: Any,
        queries: Any,
        targets: Any,
        *,
        comp_lut: Types.UInt8Array | None,
        score_scale: float,
        unknown_score: int,
        n_pairs: int,
        has_indices: bool,
        is_seeded: bool,
        pair_q_idx: Types.UInt32Array | None,
        pair_t_idx: Types.UInt32Array | None,
        diag_offsets: Types.Int32Array | None,
        anchor_strands: Types.Int8Array | None,
        mode_id: int,
        emit_cigar: bool,
        both_strands: bool,
        default_strand: int,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        res = BlAlignmentsResult()
        p = Native.ptr
        q_gd, q_gi = getattr(queries, "gap_open_del", None), getattr(queries, "gap_open_ins", None)
        gd_p = 0 if q_gd is None or len(q_gd) == 0 else p(q_gd)
        gi_p = 0 if q_gi is None or len(q_gi) == 0 else p(q_gi)
        c_p = 0 if comp_lut is None or len(comp_lut) == 0 else p(comp_lut)
        p_head = (
            len(queries.offsets),
            p(queries.log_odds),
            gd_p,
            0 if q_gd is None else len(q_gd),
            gi_p,
            0 if q_gi is None else len(q_gi),
            len(queries.log_odds),
            p(queries.offsets),
            p(queries.lengths),
        )
        p_mid = (Native.seqs_view(targets), len(queries.symbols), p(queries.symbols), c_p, float(score_scale))
        p_idx = (
            int(unknown_score),
            int(n_pairs),
            int(bool(has_indices)),
            int(bool(is_seeded)),
            0 if pair_q_idx is None else p(pair_q_idx),
            0 if pair_t_idx is None else p(pair_t_idx),
            0 if diag_offsets is None else p(diag_offsets),
            0 if anchor_strands is None else p(anchor_strands),
        )
        p_cfg = (int(aligner.gap_open), int(aligner.gap_extend), int(aligner.k), int(aligner.block_size), int(mode_id))
        p_flg = (int(aligner.z_drop), int(bool(emit_cigar)), int(bool(both_strands)), int(default_strand))
        cls._lib().bl_profile_align_batched(*p_head, *p_mid, *p_idx, *p_cfg, *p_flg, ctypes.byref(res))
        return cls._unpack_alignments(res)

    # 4. `TFM-PVALUE` Exact Motif Thresholds/P-Values & SIMD `MotifScanner` --------------------------------------------
    @classmethod
    def motifs_score_thresholds(cls, motifs: Any, pvalues: Types.Float32Array) -> Types.Float32Array:
        n_m = len(motifs.offsets)
        if n_m == 0:
            return Types.EMPTY_F32
        out = np.zeros(n_m, dtype=np.float32)
        if len(motifs.symbols) == 0:
            return out
        pv_c = np.ascontiguousarray(pvalues, dtype=np.float32).ravel()
        p = Native.ptr
        cls._lib().bl_motifs_score_thresholds(
            p(motifs.log_odds),
            len(motifs.log_odds),
            p(motifs.offsets),
            p(motifs.lengths),
            n_m,
            len(motifs.symbols),
            p(motifs.background),
            p(pv_c),
            p(out),
        )
        return out

    @classmethod
    def motifs_pvalues(
        cls, motifs: Any, scores: Types.Float32Array, motif_indices: Types.UInt32Array
    ) -> Types.Float32Array:
        n_q = len(scores)
        if n_q == 0:
            return Types.EMPTY_F32
        out = np.ones(n_q, dtype=np.float32)
        if len(motifs.offsets) == 0 or len(motifs.symbols) == 0:
            return out
        sc_c = np.ascontiguousarray(scores, dtype=np.float32).ravel()
        mi_c = np.ascontiguousarray(motif_indices, dtype=np.uint32).ravel()
        p = Native.ptr
        in_a = (
            p(motifs.log_odds),
            len(motifs.log_odds),
            p(motifs.offsets),
            p(motifs.lengths),
            len(motifs.offsets),
            len(motifs.symbols),
        )
        cls._lib().bl_motifs_pvalues(*in_a, p(motifs.background), p(sc_c), p(mi_c), n_q, p(out))
        return out

    @classmethod
    def motif_scan(
        cls,
        seqs: Any,
        motifs: Any,
        thresholds: Types.Float32Array,
        comp_lut: Types.UInt8Array | None,
        both_strands: bool,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.Float32Array,
        Types.Float32Array,
        Types.UInt64Array,
    ]:
        th_c = np.ascontiguousarray(thresholds, dtype=np.float32).ravel()
        res = BlMotifScanResult()
        p = Native.ptr
        m_in = (
            p(motifs.probs),
            p(motifs.log_odds),
            len(motifs.probs),
            p(motifs.offsets),
            p(motifs.lengths),
            len(motifs.offsets),
            p(motifs.symbols),
            len(motifs.symbols),
            p(motifs.background),
        )
        cls._lib().bl_motif_scan(
            Native.seqs_view(seqs),
            *m_in,
            p(th_c),
            0 if comp_lut is None else p(comp_lut),
            int(bool(both_strands)),
            ctypes.byref(res),
        )
        t = Native.take_array
        return (
            t(res.seq_indices, np.uint32),
            t(res.motif_indices, np.uint32),
            t(res.starts, np.int32),
            t(res.ends, np.int32),
            t(res.strands, np.int8),
            t(res.scores, np.float32),
            t(res.pvalues, np.float32),
            t(res.window_counts, np.uint64),
        )
