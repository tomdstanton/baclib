r"""Typed zero-copy Rust `SIMD` wrappers (`NativeVariants`) for `Pileups`, CIGAR `Variants`, and `bcftools csq`."""

import ctypes
from collections.abc import Sequence
from typing import Any, final

import numpy as np

from baclib._native.loader import (
    BlAllelesResult,
    BlBuf,
    BlIntervalsView,
    BlRaggedView,
    BlSeqsView,
    Native,
    _NativeNamespace,
)
from baclib._native.reads import BlErrorModelView, NativeReads
from baclib.types import Types


class BlAlnInputView(ctypes.Structure):
    r"""C-ABI borrowed alignment, sequence, quality, alphabet, and filter input block."""

    _fields_ = (
        ("queries", BlSeqsView),
        ("quals_ptr", ctypes.c_void_p),
        ("quals_len", ctypes.c_size_t),
        ("q_infos_ptr", ctypes.c_void_p),
        ("q_infos_len", ctypes.c_size_t),
        ("targets", BlSeqsView),
        ("cigars", BlRaggedView),
        ("q_idx_ptr", ctypes.c_void_p),
        ("t_idx_ptr", ctypes.c_void_p),
        ("q_intervals", BlIntervalsView),
        ("t_intervals", BlIntervalsView),
        ("pair_ids_ptr", ctypes.c_void_p),
        ("mapq_ptr", ctypes.c_void_p),
        ("weights_ptr", ctypes.c_void_p),
        ("kmer_lut_ptr", ctypes.c_void_p),
        ("comp_lut_ptr", ctypes.c_void_p),
        ("n_syms", ctypes.c_size_t),
        ("min_fident", ctypes.c_double),
        ("edge_trim", ctypes.c_size_t),
        ("min_mapq", ctypes.c_uint8),
        ("min_baseq", ctypes.c_uint8),
        ("default_qual", ctypes.c_uint8),
    )


class BlPileupsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_pileup_build`."""

    _fields_ = (
        ("n_targets", ctypes.c_size_t),
        ("total_pos", ctypes.c_size_t),
        ("n_syms", ctypes.c_size_t),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
        ("counts_fwd", BlBuf),
        ("counts_rev", BlBuf),
        ("qual_sums", BlBuf),
        ("del_fwd", BlBuf),
        ("del_rev", BlBuf),
        ("span_depths", BlBuf),
        ("n_indels", ctypes.c_size_t),
        ("indel_target_indices", BlBuf),
        ("indel_positions", BlBuf),
        ("indel_ref_lengths", BlBuf),
        ("indel_alt_bytes", BlBuf),
        ("indel_offsets", BlBuf),
        ("indel_lengths", BlBuf),
        ("indel_counts_fwd", BlBuf),
        ("indel_counts_rev", BlBuf),
        ("indel_qual_sums", BlBuf),
    )


class BlPileupConsensusInput(ctypes.Structure):
    r"""C-ABI input struct for `bl_pileup_consensus`."""

    _fields_ = (
        ("targets", BlSeqsView),
        ("counts_fwd_ptr", ctypes.c_void_p),
        ("counts_rev_ptr", ctypes.c_void_p),
        ("qual_sums_ptr", ctypes.c_void_p),
        ("span_depths_ptr", ctypes.c_void_p),
        ("total_rows", ctypes.c_size_t),
        ("n_syms", ctypes.c_size_t),
        ("pile_offsets_ptr", ctypes.c_void_p),
        ("pile_lengths_ptr", ctypes.c_void_p),
        ("indel_target_indices_ptr", ctypes.c_void_p),
        ("indel_positions_ptr", ctypes.c_void_p),
        ("indel_ref_lengths_ptr", ctypes.c_void_p),
        ("indel_alts", BlRaggedView),
        ("indel_counts_fwd_ptr", ctypes.c_void_p),
        ("indel_counts_rev_ptr", ctypes.c_void_p),
        ("indel_qual_sums_ptr", ctypes.c_void_p),
        ("symbols_ptr", ctypes.c_void_p),
        ("min_depth", ctypes.c_uint32),
        ("min_indel_depth", ctypes.c_uint32),
        ("min_indel_fraction", ctypes.c_double),
        ("substitutions", ctypes.c_uint8),
        ("indels", ctypes.c_uint8),
    )


class BlVariantCallCfg(ctypes.Structure):
    r"""C-ABI configuration struct for `bl_variants_from_alignments`."""

    _fields_ = (
        ("prior", ctypes.c_double),
        ("min_qual", ctypes.c_double),
        ("min_alt_count", ctypes.c_double),
        ("min_af", ctypes.c_double),
        ("models_ptr", ctypes.c_void_p),
        ("n_models", ctypes.c_size_t),
        ("phase_window", ctypes.c_int32),
        ("mode", ctypes.c_uint8),
        ("phasing", ctypes.c_uint8),
    )


class BlVariantsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_variants_from_alignments`."""

    _fields_ = (
        ("n_variants", ctypes.c_size_t),
        ("seq_indices", BlBuf),
        ("positions", BlBuf),
        ("refs", BlAllelesResult),
        ("alts", BlAllelesResult),
        ("qualities", BlBuf),
        ("frequencies", BlBuf),
        ("depths", BlBuf),
        ("alt_depths", BlBuf),
        ("haplotype_ids", BlBuf),
    )


class BlConsequencesResult(ctypes.Structure):
    r"""C-ABI output block matching `Consequences`."""

    _fields_ = (
        ("feature_indices", BlBuf),
        ("haplotype_ids", BlBuf),
        ("kinds", BlBuf),
        ("aa_positions", BlBuf),
        ("wt_lengths_aa", BlBuf),
        ("mut_lengths_aa", BlBuf),
        ("retained_fractions", BlBuf),
        ("ref_aa", BlAllelesResult),
        ("alt_aa", BlAllelesResult),
        ("variant_indices", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlCsqResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_variants_csq`."""

    _fields_ = (
        ("n_records", ctypes.c_size_t),
        ("csq", BlConsequencesResult),
        ("mut_prot_seqs", BlBuf),
        ("mut_prot_offsets", BlBuf),
        ("mut_prot_lengths", BlBuf),
    )


class BlVariantsApplyResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_variants_apply`."""

    _fields_ = (
        ("status", ctypes.c_uint8),
        ("err_var_idx", ctypes.c_size_t),
        ("seqs", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


@final
class NativeVariants(_NativeNamespace):
    r"""Static namespace wrapping `baclib-core` pileup, variant extraction, and `csq` entry points."""

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8
        return (
            (
                "bl_pileup_build",
                [ctypes.POINTER(BlAlnInputView), ctypes.POINTER(BlPileupsResult)],
                None,
            ),
            (
                "bl_pileup_interval_coverage",
                [vp, vp, vp, vp, sz, sz, vp, vp, sz, vp, vp, vp, sz, ctypes.c_float, u8, vp, vp, vp],
                None,
            ),
            (
                "bl_pileup_consensus",
                [ctypes.POINTER(BlPileupConsensusInput), ctypes.POINTER(BlAllelesResult)],
                None,
            ),
            (
                "bl_mappings_interval_coverage",
                [sz, vp, sz, *[vp] * 6, sz, *[vp] * 3, ctypes.c_float, u8, u8, vp, vp, vp],
                None,
            ),
            (
                "bl_variants_from_alignments",
                [
                    ctypes.POINTER(BlAlnInputView),
                    ctypes.POINTER(BlVariantCallCfg),
                    ctypes.POINTER(BlVariantsResult),
                ],
                None,
            ),
            (
                "bl_error_model_fit",
                [ctypes.POINTER(BlAlnInputView), ctypes.c_double, ctypes.c_uint32, u8, sz, vp, sz],
                None,
            ),
            (
                "bl_variants_csq",
                [
                    BlSeqsView,
                    vp,
                    vp,
                    vp,
                    BlIntervalsView,
                    vp,
                    u8,
                    vp,
                    vp,
                    BlRaggedView,
                    BlRaggedView,
                    vp,
                    vp,
                    vp,
                    vp,
                    vp,
                    u8,
                    sz,
                    u8,
                    ctypes.POINTER(BlCsqResult),
                ],
                None,
            ),
            (
                "bl_variants_apply",
                [
                    BlSeqsView,
                    vp,
                    vp,
                    BlRaggedView,
                    BlRaggedView,
                    vp,
                    vp,
                    vp,
                    vp,
                    ctypes.c_float,
                    ctypes.c_float,
                    u8,
                    ctypes.c_int32,
                    u8,
                    ctypes.POINTER(BlVariantsApplyResult),
                ],
                None,
            ),
        )

    @staticmethod
    def _prepare_aln_input(
        queries: Any,
        targets: Any,
        alignments: Any,
        pair_ids: Any,
        weights: Any,
        alphabet: Any,
        min_mapq: int,
        min_baseq: int,
        min_fident: float,
        edge_trim: int,
        default_qual: int,
        *,
        op_name: str,
        len_label: str,
    ) -> tuple[BlAlnInputView, tuple[Any, ...]]:
        quals = getattr(queries, "quals", None)
        q_infos = getattr(queries, "infos", None)
        cigars = alignments.cigars
        q_idx = alignments.query_indices
        t_idx = alignments.target_indices
        q_intervals = alignments.query_intervals
        t_intervals = alignments.target_intervals
        eff_pair_ids = getattr(alignments, "pair_ids", None) if pair_ids is None else pair_ids
        mapq = getattr(alignments, "mapq", None)
        eff_weights = getattr(alignments, "weights", None) if weights is None else weights

        n_aln = len(cigars)
        if n_aln > 0 and np.any(q_intervals.strands < 0) and not alphabet.supports_canonical:
            raise ValueError(f"Reverse-strand {op_name} requires a complement-capable alphabet, got {alphabet}.")

        has_q = quals is not None and len(quals) > 0
        q_arr = np.ascontiguousarray(quals, dtype=np.uint8) if has_q else Types.EMPTY_U8
        has_qi = q_infos is not None and len(q_infos) > 0
        qi_arr = np.ascontiguousarray(q_infos, dtype=np.uint32) if has_qi else Types.EMPTY_U32

        p_arr = Types.EMPTY_I32
        has_p = False
        if eff_pair_ids is not None:
            p_arr = np.ascontiguousarray(eff_pair_ids, dtype=np.int32).ravel()
            if len(p_arr) != n_aln:
                raise ValueError(f"pair_ids length must match {len_label}.")
            has_p = len(p_arr) > 0

        m_arr = Types.EMPTY_U8
        has_m = False
        if mapq is not None:
            m_arr = np.ascontiguousarray(mapq, dtype=np.uint8).ravel()
            if len(m_arr) != n_aln:
                raise ValueError(f"mapq length must match {len_label}.")
            has_m = len(m_arr) > 0

        w_arr = Types.EMPTY_F32
        has_w = False
        if eff_weights is not None:
            w_arr = np.ascontiguousarray(eff_weights, dtype=np.float32).ravel()
            if len(w_arr) != n_aln:
                raise ValueError(f"weights length must match {len_label}.")
            if n_aln > 0 and (not bool(np.all(np.isfinite(w_arr))) or bool(np.any(w_arr < 0.0))):
                raise ValueError("weights must be finite and non-negative.")
            has_w = len(w_arr) > 0

        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Types.IDENT_U8
        view = BlAlnInputView(
            queries=Native.seqs_view(queries),
            quals_ptr=Native.ptr(q_arr) if has_q else 0,
            quals_len=len(q_arr),
            q_infos_ptr=Native.ptr(qi_arr) if has_qi else 0,
            q_infos_len=len(qi_arr),
            targets=Native.seqs_view(targets),
            cigars=Native.ragged_view(cigars),
            q_idx_ptr=Native.ptr(q_idx),
            t_idx_ptr=Native.ptr(t_idx),
            q_intervals=Native.intervals_view(q_intervals),
            t_intervals=Native.intervals_view(t_intervals),
            pair_ids_ptr=Native.ptr(p_arr) if has_p else 0,
            mapq_ptr=Native.ptr(m_arr) if has_m else 0,
            weights_ptr=Native.ptr(w_arr) if has_w else 0,
            kmer_lut_ptr=Native.ptr(alphabet.kmer_lut),
            comp_lut_ptr=Native.ptr(comp_lut),
            n_syms=len(alphabet.symbols),
            min_fident=float(min_fident),
            edge_trim=max(0, int(edge_trim)),
            min_mapq=max(0, min(int(min_mapq), 60)),
            min_baseq=max(0, min(int(min_baseq), 93)),
            default_qual=max(1, min(int(default_qual), 93)),
        )
        keepalive = (
            queries,
            targets,
            alignments,
            cigars,
            q_idx,
            t_idx,
            q_intervals,
            t_intervals,
            q_arr,
            qi_arr,
            p_arr,
            m_arr,
            w_arr,
            comp_lut,
            alphabet.kmer_lut,
        )
        return view, keepalive

    @classmethod
    def pileup_build(
        cls,
        queries: Any,
        targets: Any,
        alignments: Any,
        pair_ids: Any,
        weights: Any,
        alphabet: Any,
        min_mapq: int,
        min_baseq: int,
        min_fident: float,
        edge_trim: int,
        default_qual: int,
        pileups_cls: type[Any],
        indels_cls: type[Any],
    ) -> Any:
        aln_view, _keep = cls._prepare_aln_input(
            queries,
            targets,
            alignments,
            pair_ids,
            weights,
            alphabet,
            min_mapq,
            min_baseq,
            min_fident,
            edge_trim,
            default_qual,
            op_name="pileup",
            len_label="len(alignments)",
        )
        res = BlPileupsResult()
        cls._lib().bl_pileup_build(ctypes.byref(aln_view), ctypes.byref(res))
        t = Native.take_array
        k = max(int(res.n_syms), 1)
        tot = int(res.total_pos)
        cf = t(res.counts_fwd, np.uint32).reshape(tot, k)
        cr = t(res.counts_rev, np.uint32).reshape(tot, k)
        qs = t(res.qual_sums, np.uint32).reshape(tot, k)
        cf.flags.writeable = False
        cr.flags.writeable = False
        qs.flags.writeable = False
        indels = indels_cls._from_native(
            target_indices=t(res.indel_target_indices, np.uint32),
            positions=t(res.indel_positions, np.int32),
            ref_lengths=t(res.indel_ref_lengths, np.int32),
            alt_bytes=t(res.indel_alt_bytes, np.uint8),
            offsets=t(res.indel_offsets, np.int32),
            lengths=t(res.indel_lengths, np.int32),
            counts_fwd=t(res.indel_counts_fwd, np.uint32),
            counts_rev=t(res.indel_counts_rev, np.uint32),
            qual_sums=t(res.indel_qual_sums, np.uint32),
        )
        return pileups_cls._from_native(
            counts_fwd=cf,
            counts_rev=cr,
            qual_sums=qs,
            del_fwd=t(res.del_fwd, np.uint32),
            del_rev=t(res.del_rev, np.uint32),
            span_depths=t(res.span_depths, np.uint32),
            offsets=t(res.offsets, np.int32),
            lengths=t(res.lengths, np.int32),
            indels=indels,
        )

    @classmethod
    def pileup_interval_coverage(
        cls,
        counts_fwd: Types.UInt32Array[int, int],
        counts_rev: Types.UInt32Array[int, int],
        del_fwd: Types.UInt32Array,
        del_rev: Types.UInt32Array,
        tgt_offsets: Types.Int32Array,
        tgt_lengths: Types.Int32Array,
        iv_targets: Types.UInt32Array,
        intervals: Any,
        min_depth: float,
        include_deletions: bool,
        out_cls: type[Any],
    ) -> Any:
        m = len(intervals)
        mean_d = np.zeros(m, dtype=np.float32)
        breadth = np.zeros(m, dtype=np.float32)
        min_d = np.zeros(m, dtype=np.float32)
        if m > 0:
            total_pos, n_syms = counts_fwd.shape
            cls._lib().bl_pileup_interval_coverage(
                Native.ptr(counts_fwd),
                Native.ptr(counts_rev),
                Native.ptr(del_fwd),
                Native.ptr(del_rev),
                total_pos,
                n_syms,
                Native.ptr(tgt_offsets),
                Native.ptr(tgt_lengths),
                len(tgt_offsets),
                Native.ptr(iv_targets),
                Native.ptr(intervals.starts),
                Native.ptr(intervals.ends),
                m,
                float(min_depth),
                int(bool(include_deletions)),
                Native.ptr(mean_d),
                Native.ptr(breadth),
                Native.ptr(min_d),
            )
        return out_cls(
            target_indices=iv_targets,
            intervals=intervals,
            mean_depths=mean_d,
            breadths=breadth,
            min_depths=min_d,
        )

    @classmethod
    def pileup_consensus(
        cls,
        pileups: Any,
        targets: Any,
        alphabet: Any,
        *,
        min_depth: int,
        min_indel_depth: int,
        min_indel_fraction: float,
        substitutions: bool,
        indels: bool,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        total_rows, n_syms = pileups.counts_fwd.shape
        ind = pileups.indels
        syms = alphabet.symbols
        inp = BlPileupConsensusInput(
            targets=Native.seqs_view(targets),
            counts_fwd_ptr=Native.ptr(pileups.counts_fwd),
            counts_rev_ptr=Native.ptr(pileups.counts_rev),
            qual_sums_ptr=Native.ptr(pileups.qual_sums),
            span_depths_ptr=Native.ptr(pileups.span_depths),
            total_rows=int(total_rows),
            n_syms=int(n_syms),
            pile_offsets_ptr=Native.ptr(pileups.offsets),
            pile_lengths_ptr=Native.ptr(pileups.lengths),
            indel_target_indices_ptr=Native.ptr(ind.target_indices),
            indel_positions_ptr=Native.ptr(ind.positions),
            indel_ref_lengths_ptr=Native.ptr(ind.ref_lengths),
            indel_alts=Native.ragged_view(ind, ind.alt_bytes),
            indel_counts_fwd_ptr=Native.ptr(ind.counts_fwd),
            indel_counts_rev_ptr=Native.ptr(ind.counts_rev),
            indel_qual_sums_ptr=Native.ptr(ind.qual_sums),
            symbols_ptr=Native.ptr(syms),
            min_depth=max(1, int(min_depth)),
            min_indel_depth=max(1, int(min_indel_depth)),
            min_indel_fraction=float(min_indel_fraction),
            substitutions=int(bool(substitutions)),
            indels=int(bool(indels)),
        )
        res = BlAllelesResult()
        cls._lib().bl_pileup_consensus(ctypes.byref(inp), ctypes.byref(res))
        _keep = (pileups, targets, ind, syms)
        t = Native.take_array
        return t(res.values, np.uint8), t(res.offsets, np.int32), t(res.lengths, np.int32)

    @classmethod
    def mappings_interval_coverage(
        cls,
        target_lengths: Types.Int32Array,
        target_indices: Types.UInt32Array,
        target_intervals: Any,
        pair_ids: Types.Int32Array | None,
        mapq: Types.UInt8Array | None,
        weights: Types.Float32Array | None,
        iv_targets: Types.UInt32Array,
        intervals: Any,
        min_depth: float,
        min_mapq: int,
        weighted: bool,
        out_cls: type[Any],
    ) -> Any:
        m = len(intervals)
        mean_d = np.zeros(m, dtype=np.float32)
        breadth = np.zeros(m, dtype=np.float32)
        min_d = np.zeros(m, dtype=np.float32)
        if m > 0 and len(target_lengths) > 0:
            p = Native.ptr
            has_p = pair_ids is not None and len(pair_ids) == len(target_indices)
            has_m = mapq is not None and len(mapq) == len(target_indices)
            has_w = weighted and weights is not None and len(weights) == len(target_indices)
            cls._lib().bl_mappings_interval_coverage(
                len(target_lengths),
                p(target_lengths),
                len(target_indices),
                p(target_indices),
                p(target_intervals.starts),
                p(target_intervals.ends),
                p(pair_ids) if has_p and pair_ids is not None else 0,
                p(mapq) if has_m and mapq is not None else 0,
                p(weights) if has_w and weights is not None else 0,
                m,
                p(iv_targets),
                p(intervals.starts),
                p(intervals.ends),
                float(min_depth),
                max(0, min(int(min_mapq), 60)),
                int(has_w),
                p(mean_d),
                p(breadth),
                p(min_d),
            )
        return out_cls(
            target_indices=iv_targets,
            intervals=intervals,
            mean_depths=mean_d,
            breadths=breadth,
            min_depths=min_d,
        )

    @classmethod
    def variants_from_alignments(
        cls,
        queries: Any,
        targets: Any,
        alignments: Any,
        pair_ids: Any,
        weights: Any,
        alphabet: Any,
        min_mapq: int,
        min_baseq: int,
        min_fident: float,
        edge_trim: int,
        default_qual: int,
        mode_code: int,
        prior: float,
        min_qual: float,
        min_alt_count: float,
        min_af: float,
        phasing_code: int,
        phase_window: int,
        out_cls: type[Any],
        *,
        error_models: Sequence[Any] | None = None,
    ) -> Any:
        aln_view, _keep = cls._prepare_aln_input(
            queries,
            targets,
            alignments,
            pair_ids,
            weights,
            alphabet,
            min_mapq,
            min_baseq,
            min_fident,
            edge_trim,
            default_qual,
            op_name="variant extraction",
            len_label="len(alignments)",
        )
        m_keep: list[Any] = []
        if error_models:
            c_models = (BlErrorModelView * len(error_models))()
            for idx, em in enumerate(error_models):
                mv, em_keep = NativeReads._pack_error_model(em)
                c_models[idx] = mv
                m_keep.append(em_keep)
            m_keep.append(c_models)
            models_ptr = ctypes.addressof(c_models)
            n_models = len(error_models)
        else:
            models_ptr = 0
            n_models = 0
        cfg = BlVariantCallCfg(
            prior=float(prior),
            min_qual=float(min_qual),
            min_alt_count=float(min_alt_count),
            min_af=float(min_af),
            models_ptr=models_ptr,
            n_models=n_models,
            phase_window=max(1, int(phase_window)),
            mode=int(mode_code),
            phasing=int(phasing_code),
        )
        res = BlVariantsResult()
        cls._lib().bl_variants_from_alignments(ctypes.byref(aln_view), ctypes.byref(cfg), ctypes.byref(res))
        return Native.take_struct(res, out_cls)

    @classmethod
    def error_model_fit(
        cls,
        queries: Any,
        targets: Any,
        alignments: Any,
        pair_ids: Any,
        weights: Any,
        alphabet: Any,
        *,
        min_mapq: int,
        min_baseq: int,
        min_fident: float,
        edge_trim: int,
        default_qual: int,
        mask_variants: bool,
        max_site_af: float,
        min_site_depth: int,
        n_regimes: int = 1,
    ) -> tuple[
        int,
        int,
        int,
        int,
        int,
        Types.Float64Array[int, int],
        Types.Float64Array,
        Types.Float64Array,
        Types.Float64Array,
        Types.Float64Array,
        Types.Float64Array,
        Types.Float64Array,
        Types.Float64Array,
        bool,
        Types.Float64Array[int, int],
        Types.Float64Array[int, int],
    ]:
        aln_view, _keep = cls._prepare_aln_input(
            queries,
            targets,
            alignments,
            pair_ids,
            weights,
            alphabet,
            min_mapq,
            min_baseq,
            min_fident,
            edge_trim,
            default_qual,
            op_name="error model fitting",
            len_label="len(alignments)",
        )
        k = len(alphabet.symbols)
        k2 = k * k
        buf = np.zeros(5 + k2 + 381, dtype=np.float64)
        cls._lib().bl_error_model_fit(
            ctypes.byref(aln_view),
            float(max_site_af),
            max(1, int(min_site_depth)),
            int(bool(mask_variants)),
            max(1, int(n_regimes)),
            Native.ptr(buf),
            len(buf),
        )
        o_hpe = 5 + k2
        o_hpi, o_pc, o_ps, o_ps2, o_po, o_pe = (
            o_hpe + 32,
            o_hpe + 64,
            o_hpe + 96,
            o_hpe + 128,
            o_hpe + 160,
            o_hpe + 254,
        )
        o_rok = o_pe + 94
        o_rtr, o_rpa = o_rok + 1, o_rok + 17
        return (
            int(buf[0]),
            int(buf[1]),
            int(buf[2]),
            int(buf[3]),
            int(buf[4]),
            buf[5:o_hpe].reshape(k, k),
            buf[o_hpe:o_hpi],
            buf[o_hpi:o_pc],
            buf[o_pc:o_ps],
            buf[o_ps:o_ps2],
            buf[o_ps2:o_po],
            buf[o_po:o_pe],
            buf[o_pe:o_rok],
            bool(buf[o_rok] > 0.5),
            buf[o_rtr:o_rpa].reshape(4, 4),
            buf[o_rpa : o_rpa + 16].reshape(4, 4),
        )

    @classmethod
    def variants_csq(
        cls,
        contigs: Any,
        circular_u8: Types.UInt8Array,
        feat_seq_idx: Types.Int32Array,
        feat_keys: Types.UInt8Array,
        feat_intervals: Any,
        feat_codon_shifts: Types.UInt8Array,
        cds_feature_key: int,
        variants: Any,
        alphabet: Any,
        code: Any,
        start_mask_64: Types.UInt8Array,
        readthrough_bp: int,
        emit_proteins: bool,
        out_cls: type[Any],
    ) -> tuple[Any, tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]]:
        res = BlCsqResult()
        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Types.IDENT_U8
        cls._lib().bl_variants_csq(
            Native.seqs_view(contigs),
            Native.ptr(circular_u8),
            Native.ptr(feat_seq_idx),
            Native.ptr(feat_keys),
            Native.intervals_view(feat_intervals),
            Native.ptr(feat_codon_shifts),
            int(cds_feature_key),
            Native.ptr(variants.seq_indices),
            Native.ptr(variants.positions),
            Native.ragged_view(variants.refs),
            Native.ragged_view(variants.alts),
            Native.ptr(variants.haplotype_ids),
            Native.ptr(alphabet.kmer_lut),
            Native.ptr(comp_lut),
            Native.ptr(code.codon_map),
            Native.ptr(start_mask_64),
            int(code.STOP_BYTE),
            max(0, int(readthrough_bp)),
            int(bool(emit_proteins)),
            ctypes.byref(res),
        )
        t = Native.take_array
        return Native.take_struct(res.csq, out_cls), (
            t(res.mut_prot_seqs, np.uint8),
            t(res.mut_prot_offsets, np.int32),
            t(res.mut_prot_lengths, np.int32),
        )

    @classmethod
    def variants_apply(
        cls,
        targets: Any,
        variants: Any,
        *,
        min_qual: float,
        min_af: float,
        use_haplotype: bool,
        haplotype_id: int,
        verify_ref: bool,
    ) -> tuple[int, int, Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        res = BlVariantsApplyResult()
        cls._lib().bl_variants_apply(
            Native.seqs_view(targets),
            Native.ptr(variants.seq_indices),
            Native.ptr(variants.positions),
            Native.ragged_view(variants.refs),
            Native.ragged_view(variants.alts),
            Native.ptr(variants.qualities),
            Native.ptr(variants.frequencies),
            Native.ptr(variants.alt_depths),
            Native.ptr(variants.haplotype_ids),
            float(min_qual),
            float(min_af),
            int(bool(use_haplotype)),
            int(haplotype_id),
            int(bool(verify_ref)),
            ctypes.byref(res),
        )
        t = Native.take_array
        return (
            int(res.status),
            int(res.err_var_idx),
            t(res.seqs, np.uint8),
            t(res.offsets, np.int32),
            t(res.lengths, np.int32),
        )
