r"""Typed zero-copy Rust `SIMD` wrappers (`NativeVariants`) for `Pileups`, CIGAR `Variants`, and `bcftools csq`."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlAllelesResult, BlBuf, BlIntervalsView, BlRaggedView, BlSeqsView, Native
from baclib.types import Types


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


@final
class NativeVariants:
    r"""Static namespace wrapping `baclib-core` pileup, variant extraction, and `csq` entry points."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeVariants is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, u32, f64 = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.c_uint32,
            ctypes.c_double,
        )
        return (
            (
                "bl_pileup_build",
                [
                    BlSeqsView,
                    vp,
                    sz,
                    BlSeqsView,
                    BlRaggedView,
                    vp,
                    vp,
                    BlIntervalsView,
                    BlIntervalsView,
                    vp,
                    vp,
                    vp,
                    vp,
                    sz,
                    u8,
                    u8,
                    f64,
                    sz,
                    u8,
                    ctypes.POINTER(BlPileupsResult),
                ],
                None,
            ),
            (
                "bl_pileup_interval_stats",
                [vp, vp, vp, vp, sz, sz, vp, vp, sz, vp, vp, vp, sz, u32, u8, vp, vp, vp],
                None,
            ),
            (
                "bl_variants_from_alignments",
                [
                    BlSeqsView,
                    vp,
                    sz,
                    BlSeqsView,
                    BlRaggedView,
                    vp,
                    vp,
                    BlIntervalsView,
                    BlIntervalsView,
                    vp,
                    vp,
                    sz,
                    u8,
                    u8,
                    u32,
                    f64,
                    u8,
                    ctypes.POINTER(BlVariantsResult),
                ],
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
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @classmethod
    def pileup_build(
        cls,
        queries: Any,
        quals: Types.UInt8Array | None,
        targets: Any,
        cigars: Any,
        q_idx: Types.UInt32Array,
        t_idx: Types.UInt32Array,
        q_intervals: Any,
        t_intervals: Any,
        pair_ids: Types.Int32Array | None,
        mapq: Types.UInt8Array | None,
        alphabet: Any,
        min_mapq: int,
        min_baseq: int,
        min_pident: float,
        edge_trim: int,
        default_qual: int,
        pileups_cls: type[Any],
        indels_cls: type[Any],
    ) -> Any:
        has_q = quals is not None and len(quals) > 0
        q_arr = np.ascontiguousarray(quals, dtype=np.uint8) if has_q else Types.EMPTY_U8
        p_arr = np.ascontiguousarray(pair_ids, dtype=np.int32) if pair_ids is not None else Types.EMPTY_I32
        has_m = mapq is not None and len(mapq) > 0
        m_arr = np.ascontiguousarray(mapq, dtype=np.uint8) if has_m else Types.EMPTY_U8
        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Types.IDENT_U8
        res = BlPileupsResult()
        cls._lib().bl_pileup_build(
            Native.seqs_view(queries),
            Native.ptr(q_arr) if has_q else 0,
            len(q_arr),
            Native.seqs_view(targets),
            Native.ragged_view(cigars),
            Native.ptr(q_idx),
            Native.ptr(t_idx),
            Native.intervals_view(q_intervals),
            Native.intervals_view(t_intervals),
            Native.ptr(p_arr) if pair_ids is not None else 0,
            Native.ptr(m_arr) if has_m else 0,
            Native.ptr(alphabet.kmer_lut),
            Native.ptr(comp_lut),
            len(alphabet.symbols),
            max(0, min(int(min_mapq), 60)),
            max(0, min(int(min_baseq), 60)),
            float(min_pident),
            max(0, int(edge_trim)),
            max(1, min(int(default_qual), 60)),
            ctypes.byref(res),
        )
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
    def pileup_interval_stats(
        cls,
        counts_fwd: Types.UInt32Array[int, int],
        counts_rev: Types.UInt32Array[int, int],
        del_fwd: Types.UInt32Array,
        del_rev: Types.UInt32Array,
        tgt_offsets: Types.Int32Array,
        tgt_lengths: Types.Int32Array,
        seq_indices: Types.Int32Array,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        min_depth: int,
        include_deletions: bool,
    ) -> tuple[Types.Float64Array, Types.Float64Array, Types.UInt32Array]:
        m = len(starts)
        if m == 0:
            return Types.EMPTY_F64, Types.EMPTY_F64, Types.EMPTY_U32
        mean_d = np.zeros(m, dtype=np.float64)
        breadth = np.zeros(m, dtype=np.float64)
        min_d = np.zeros(m, dtype=np.uint32)
        total_pos, n_syms = counts_fwd.shape
        cls._lib().bl_pileup_interval_stats(
            Native.ptr(counts_fwd),
            Native.ptr(counts_rev),
            Native.ptr(del_fwd),
            Native.ptr(del_rev),
            total_pos,
            n_syms,
            Native.ptr(tgt_offsets),
            Native.ptr(tgt_lengths),
            len(tgt_offsets),
            Native.ptr(seq_indices),
            Native.ptr(starts),
            Native.ptr(ends),
            m,
            max(1, int(min_depth)),
            int(bool(include_deletions)),
            Native.ptr(mean_d),
            Native.ptr(breadth),
            Native.ptr(min_d),
        )
        return mean_d, breadth, min_d

    @classmethod
    def variants_from_alignments(
        cls,
        queries: Any,
        quals: Types.UInt8Array | None,
        targets: Any,
        alignments: Any,
        alphabet: Any,
        min_baseq: int,
        default_qual: int,
        min_alt_count: int,
        min_af: float,
        assign_haplotypes: bool,
        out_cls: type[Any],
    ) -> Any:
        has_q = quals is not None and len(quals) > 0
        q_arr = np.ascontiguousarray(quals, dtype=np.uint8) if has_q else Types.EMPTY_U8
        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Types.IDENT_U8
        res = BlVariantsResult()
        cls._lib().bl_variants_from_alignments(
            Native.seqs_view(queries),
            Native.ptr(q_arr) if has_q else 0,
            len(q_arr),
            Native.seqs_view(targets),
            Native.ragged_view(alignments.cigars),
            Native.ptr(alignments.query_indices),
            Native.ptr(alignments.target_indices),
            Native.intervals_view(alignments.query_intervals),
            Native.intervals_view(alignments.target_intervals),
            Native.ptr(alphabet.kmer_lut),
            Native.ptr(comp_lut),
            len(alphabet.symbols),
            max(0, min(int(min_baseq), 60)),
            max(1, min(int(default_qual), 60)),
            max(1, int(min_alt_count)),
            float(min_af),
            int(bool(assign_haplotypes)),
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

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
