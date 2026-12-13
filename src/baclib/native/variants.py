r"""Typed zero-copy Rust `SIMD` wrappers (`NativeVariants`) for `Pileups`, CIGAR `Variants`, and `bcftools csq`."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.native.loader import BlBuf, BlSeqsView, Native
from baclib.types import Types


class BlConsensusResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_pileup_consensus`."""

    _fields_ = (("seqs", BlBuf), ("offsets", BlBuf), ("lengths", BlBuf), ("depths", BlBuf))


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
        ("ref_bytes", BlBuf),
        ("ref_offsets", BlBuf),
        ("ref_lengths", BlBuf),
        ("alt_bytes", BlBuf),
        ("alt_offsets", BlBuf),
        ("alt_lengths", BlBuf),
        ("qualities", BlBuf),
        ("frequencies", BlBuf),
        ("depths", BlBuf),
        ("alt_depths", BlBuf),
        ("haplotype_ids", BlBuf),
    )


class BlCsqResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_variants_csq`."""

    _fields_ = (
        ("n_records", ctypes.c_size_t),
        ("feature_indices", BlBuf),
        ("haplotype_ids", BlBuf),
        ("kinds", BlBuf),
        ("aa_positions", BlBuf),
        ("wt_lengths_aa", BlBuf),
        ("mut_lengths_aa", BlBuf),
        ("retained_fractions", BlBuf),
        ("ref_aa_bytes", BlBuf),
        ("ref_aa_offsets", BlBuf),
        ("ref_aa_lengths", BlBuf),
        ("alt_aa_bytes", BlBuf),
        ("alt_aa_offsets", BlBuf),
        ("alt_aa_lengths", BlBuf),
        ("var_indices", BlBuf),
        ("var_offsets", BlBuf),
        ("var_lengths", BlBuf),
        ("mut_prot_seqs", BlBuf),
        ("mut_prot_offsets", BlBuf),
        ("mut_prot_lengths", BlBuf),
    )


@final
class NativeVariants:
    r"""Static namespace wrapping `baclib_simd` pileup, variant extraction, and `csq` entry points."""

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
                "bl_pileup_consensus",
                [
                    BlSeqsView,
                    BlSeqsView,
                    vp,
                    sz,
                    vp,
                    vp,
                    sz,
                    *[vp] * 10,
                    sz,
                    u32,
                    ctypes.POINTER(BlConsensusResult),
                ],
                None,
            ),
            (
                "bl_pileup_build",
                [
                    BlSeqsView,
                    vp,
                    sz,
                    BlSeqsView,
                    vp,
                    sz,
                    vp,
                    vp,
                    sz,
                    *[vp] * 8,
                    u8,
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
                    vp,
                    sz,
                    vp,
                    vp,
                    sz,
                    *[vp] * 9,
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
                    *[vp] * 6,
                    sz,
                    u8,
                    vp,
                    vp,
                    vp,
                    sz,
                    vp,
                    vp,
                    vp,
                    sz,
                    vp,
                    vp,
                    vp,
                    sz,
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
    def pileup_consensus(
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
        alphabet: Any,
        min_depth: int,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array, Types.Float32Array]:
        res = BlConsensusResult()
        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Types.IDENT_U8
        cls._lib().bl_pileup_consensus(
            Native.seqs_view(queries),
            Native.seqs_view(targets),
            Native.ptr(cigars.ops),
            len(cigars.ops),
            Native.ptr(cigars.offsets),
            Native.ptr(cigars.lengths),
            len(cigars),
            Native.ptr(q_idx),
            Native.ptr(t_idx),
            Native.ptr(qs),
            Native.ptr(qe),
            Native.ptr(qst),
            Native.ptr(ts),
            Native.ptr(te),
            Native.ptr(alphabet.kmer_lut),
            Native.ptr(comp_lut),
            Native.ptr(alphabet.symbols),
            len(alphabet.symbols),
            max(1, int(min_depth)),
            ctypes.byref(res),
        )
        return (
            Native.take_array(res.seqs, np.uint8),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
            Native.take_array(res.depths, np.float32),
        )

    @classmethod
    def pileup_build(
        cls,
        queries: Any,
        quals: Types.UInt8Array | None,
        targets: Any,
        cigars: Any,
        q_idx: Types.UInt32Array,
        t_idx: Types.UInt32Array,
        q_starts: Types.Int32Array,
        q_ends: Types.Int32Array,
        q_strands: Types.Int8Array,
        t_starts: Types.Int32Array,
        t_ends: Types.Int32Array,
        pair_ids: Types.Int32Array | None,
        mapq: Types.UInt8Array | None,
        alphabet: Any,
        min_mapq: int,
        min_baseq: int,
        min_pident: float,
        edge_trim: int,
        default_qual: int,
    ) -> tuple[
        Types.UInt32Array[int, int],
        Types.UInt32Array[int, int],
        Types.UInt32Array[int, int],
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
    ]:
        has_q = quals is not None and len(quals) > 0
        q_arr = np.ascontiguousarray(quals, dtype=np.uint8) if has_q else Types.EMPTY_U8
        has_p = pair_ids is not None
        p_arr = np.ascontiguousarray(pair_ids, dtype=np.int32) if has_p else Types.EMPTY_I32
        has_m = mapq is not None and len(mapq) > 0
        m_arr = np.ascontiguousarray(mapq, dtype=np.uint8) if has_m else Types.EMPTY_U8
        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Types.IDENT_U8
        res = BlPileupsResult()
        cls._lib().bl_pileup_build(
            Native.seqs_view(queries),
            Native.ptr(q_arr) if has_q else 0,
            len(q_arr),
            Native.seqs_view(targets),
            Native.ptr(cigars.ops),
            len(cigars.ops),
            Native.ptr(cigars.offsets),
            Native.ptr(cigars.lengths),
            len(q_idx),
            Native.ptr(q_idx),
            Native.ptr(t_idx),
            Native.ptr(q_starts),
            Native.ptr(q_ends),
            Native.ptr(q_strands),
            Native.ptr(t_starts),
            Native.ptr(t_ends),
            Native.ptr(p_arr) if has_p else 0,
            int(has_p),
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
        return (
            t(res.counts_fwd, np.uint32).reshape(tot, k),
            t(res.counts_rev, np.uint32).reshape(tot, k),
            t(res.qual_sums, np.uint32).reshape(tot, k),
            t(res.del_fwd, np.uint32),
            t(res.del_rev, np.uint32),
            t(res.span_depths, np.uint32),
            t(res.offsets, np.int32),
            t(res.lengths, np.int32),
            t(res.indel_target_indices, np.uint32),
            t(res.indel_positions, np.int32),
            t(res.indel_ref_lengths, np.int32),
            t(res.indel_alt_bytes, np.uint8),
            t(res.indel_offsets, np.int32),
            t(res.indel_lengths, np.int32),
            t(res.indel_counts_fwd, np.uint32),
            t(res.indel_counts_rev, np.uint32),
            t(res.indel_qual_sums, np.uint32),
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
        cigars: Any,
        q_idx: Types.UInt32Array,
        t_idx: Types.UInt32Array,
        q_starts: Types.Int32Array,
        q_ends: Types.Int32Array,
        q_strands: Types.Int8Array,
        t_starts: Types.Int32Array,
        t_ends: Types.Int32Array,
        alphabet: Any,
        min_baseq: int,
        default_qual: int,
        min_alt_count: int,
        min_af: float,
        assign_haplotypes: bool,
    ) -> tuple[
        Types.UInt32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Float32Array,
        Types.Float32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
    ]:
        has_q = quals is not None and len(quals) > 0
        q_arr = np.ascontiguousarray(quals, dtype=np.uint8) if has_q else Types.EMPTY_U8
        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Types.IDENT_U8
        res = BlVariantsResult()
        cls._lib().bl_variants_from_alignments(
            Native.seqs_view(queries),
            Native.ptr(q_arr) if has_q else 0,
            len(q_arr),
            Native.seqs_view(targets),
            Native.ptr(cigars.ops),
            len(cigars.ops),
            Native.ptr(cigars.offsets),
            Native.ptr(cigars.lengths),
            len(q_idx),
            Native.ptr(q_idx),
            Native.ptr(t_idx),
            Native.ptr(q_starts),
            Native.ptr(q_ends),
            Native.ptr(q_strands),
            Native.ptr(t_starts),
            Native.ptr(t_ends),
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
        t = Native.take_array
        return (
            t(res.seq_indices, np.uint32),
            t(res.positions, np.int32),
            t(res.ref_bytes, np.uint8),
            t(res.ref_offsets, np.int32),
            t(res.ref_lengths, np.int32),
            t(res.alt_bytes, np.uint8),
            t(res.alt_offsets, np.int32),
            t(res.alt_lengths, np.int32),
            t(res.qualities, np.float32),
            t(res.frequencies, np.float32),
            t(res.depths, np.uint32),
            t(res.alt_depths, np.uint32),
            t(res.haplotype_ids, np.int32),
        )

    @classmethod
    def variants_csq(
        cls,
        contigs: Any,
        circular_u8: Types.UInt8Array,
        feat_seq_idx: Types.Int32Array,
        feat_keys: Types.UInt8Array,
        feat_starts: Types.Int32Array,
        feat_ends: Types.Int32Array,
        feat_strands: Types.Int8Array,
        feat_codon_shifts: Types.UInt8Array,
        cds_feature_key: int,
        variants: Any,
        alphabet: Any,
        code: Any,
        start_mask_64: Types.UInt8Array,
        readthrough_bp: int,
        emit_proteins: bool,
    ) -> tuple[
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Float32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        res = BlCsqResult()
        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Types.IDENT_U8
        refs = getattr(variants, "refs", None)
        if refs is not None:
            ref_vals, ref_offs, ref_lens = refs.values, refs.offsets, refs.lengths
        else:
            ref_vals, ref_offs, ref_lens = variants.ref_bytes, variants.ref_offsets, variants.ref_lengths
        alts = getattr(variants, "alts", None)
        if alts is not None:
            alt_vals, alt_offs, alt_lens = alts.values, alts.offsets, alts.lengths
        else:
            alt_vals, alt_offs, alt_lens = variants.alt_bytes, variants.alt_offsets, variants.alt_lengths
        cls._lib().bl_variants_csq(
            Native.seqs_view(contigs),
            Native.ptr(circular_u8),
            Native.ptr(feat_seq_idx),
            Native.ptr(feat_keys),
            Native.ptr(feat_starts),
            Native.ptr(feat_ends),
            Native.ptr(feat_strands),
            Native.ptr(feat_codon_shifts),
            len(feat_starts),
            int(cds_feature_key),
            Native.ptr(variants.seq_indices),
            Native.ptr(variants.positions),
            Native.ptr(ref_vals),
            len(ref_vals),
            Native.ptr(ref_offs),
            Native.ptr(ref_lens),
            Native.ptr(alt_vals),
            len(alt_vals),
            Native.ptr(alt_offs),
            Native.ptr(alt_lens),
            Native.ptr(variants.haplotype_ids),
            len(variants),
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
        return (
            t(res.feature_indices, np.int32),
            t(res.haplotype_ids, np.int32),
            t(res.kinds, np.uint32),
            t(res.aa_positions, np.int32),
            t(res.wt_lengths_aa, np.int32),
            t(res.mut_lengths_aa, np.int32),
            t(res.retained_fractions, np.float32),
            t(res.ref_aa_bytes, np.uint8),
            t(res.ref_aa_offsets, np.int32),
            t(res.ref_aa_lengths, np.int32),
            t(res.alt_aa_bytes, np.uint8),
            t(res.alt_aa_offsets, np.int32),
            t(res.alt_aa_lengths, np.int32),
            t(res.var_indices, np.int32),
            t(res.var_offsets, np.int32),
            t(res.var_lengths, np.int32),
            t(res.mut_prot_seqs, np.uint8),
            t(res.mut_prot_offsets, np.int32),
            t(res.mut_prot_lengths, np.int32),
        )
