r"""Typed zero-copy Rust wrappers (`NativeOrf`) for exact 6-frame `OrfFinder` and Prodigal `GeneFinder`."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, BlSeqsView, Native
from baclib.types import Types


class BlOrfFindResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_orf_find_6frame`."""

    _fields_ = (
        ("n_orfs", ctypes.c_size_t),
        ("starts", BlBuf),
        ("ends", BlBuf),
        ("strands", BlBuf),
        ("contig_indices", BlBuf),
        ("partial_5p", BlBuf),
        ("partial_3p", BlBuf),
        ("cds_seqs", BlBuf),
        ("cds_offsets", BlBuf),
        ("cds_lengths", BlBuf),
    )


class BlProdigalTrainResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_prodigal_train`."""

    _fields_ = (
        ("ok", ctypes.c_uint8),
        ("uses_sd", ctypes.c_uint8),
        ("gc", ctypes.c_double),
        ("training_bytes", BlBuf),
    )


class BlGeneFindResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_gene_find_prodigal`."""

    _fields_ = (
        ("ok", ctypes.c_uint8),
        ("n_genes", ctypes.c_size_t),
        ("starts", BlBuf),
        ("ends", BlBuf),
        ("strands", BlBuf),
        ("contig_indices", BlBuf),
        ("partial_5p", BlBuf),
        ("partial_3p", BlBuf),
        ("translation_tables", BlBuf),
        ("scores", BlBuf),
        ("cds_seqs", BlBuf),
        ("cds_offsets", BlBuf),
        ("cds_lengths", BlBuf),
    )


@final
class NativeOrf:
    r"""Static namespace wrapping `baclib-core` 6-frame ORF and Prodigal gene-finding kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeOrf is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8
        i32, f64 = ctypes.c_int32, ctypes.c_double
        return (
            (
                "bl_orf_find_6frame",
                [BlSeqsView, vp, vp, vp, vp, vp, sz, u8, u8, u8, u8, ctypes.POINTER(BlOrfFindResult)],
                None,
            ),
            (
                "bl_prodigal_train",
                [BlSeqsView, vp, u8, u8, sz, i32, sz, sz, sz, u8, f64, ctypes.POINTER(BlProdigalTrainResult)],
                None,
            ),
            (
                "bl_gene_find_prodigal",
                [
                    BlSeqsView,
                    vp,
                    vp,
                    u8,
                    u8,
                    u8,
                    sz,
                    i32,
                    sz,
                    sz,
                    sz,
                    u8,
                    f64,
                    vp,
                    sz,
                    ctypes.POINTER(BlGeneFindResult),
                ],
                None,
            ),
        )

    @staticmethod
    def _circ_ptr(circular: Types.BoolArray | None) -> tuple[Types.UInt8Array, int]:
        if circular is None or len(circular) == 0:
            return Types.EMPTY_U8, 0
        arr = np.ascontiguousarray(circular, dtype=np.uint8)
        return arr, Native.ptr(arr)

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @classmethod
    def find_6frame(
        cls,
        seqs: Any,
        kmer_lut: Types.UInt8Array,
        comp_lut: Types.UInt8Array,
        start_mask_64: Types.UInt8Array,
        stop_mask_64: Types.UInt8Array,
        min_length: int,
        require_start: bool,
        longest_per_stop: bool,
        include_partial: bool,
        both_strands: bool,
        circular: Types.BoolArray | None = None,
    ) -> tuple[
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.UInt32Array,
        Types.BoolArray,
        Types.BoolArray,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        res = BlOrfFindResult()
        _c_arr, c_ptr = cls._circ_ptr(circular)
        kl_c = np.ascontiguousarray(kmer_lut, dtype=np.uint8)
        cl_c = np.ascontiguousarray(comp_lut, dtype=np.uint8)
        sm_c = np.ascontiguousarray(start_mask_64, dtype=np.uint8)
        stm_c = np.ascontiguousarray(stop_mask_64, dtype=np.uint8)
        cls._lib().bl_orf_find_6frame(
            Native.seqs_view(seqs),
            Native.ptr(kl_c),
            Native.ptr(cl_c),
            Native.ptr(sm_c),
            Native.ptr(stm_c),
            c_ptr,
            max(3, int(min_length)),
            int(bool(require_start)),
            int(bool(longest_per_stop)),
            int(bool(include_partial)),
            int(bool(both_strands)),
            ctypes.byref(res),
        )
        t = Native.take_array
        return (
            t(res.starts, np.int32),
            t(res.ends, np.int32),
            t(res.strands, np.int8),
            t(res.contig_indices, np.uint32),
            t(res.partial_5p, np.bool_),
            t(res.partial_3p, np.bool_),
            t(res.cds_seqs, np.uint8),
            t(res.cds_offsets, np.int32),
            t(res.cds_lengths, np.int32),
        )

    @classmethod
    def prodigal_train(
        cls,
        seqs: Any,
        closed: bool,
        mask: bool,
        min_mask: int,
        translation_table: int,
        min_gene: int,
        min_edge_gene: int,
        max_overlap: int,
        force_nonsd: bool,
        start_weight: float,
        circular: Types.BoolArray | None = None,
    ) -> tuple[bool, bool, float, Types.UInt8Array]:
        res = BlProdigalTrainResult()
        _c_arr, c_ptr = cls._circ_ptr(circular)
        cls._lib().bl_prodigal_train(
            Native.seqs_view(seqs),
            c_ptr,
            int(bool(closed)),
            int(bool(mask)),
            max(1, int(min_mask)),
            int(translation_table),
            max(3, int(min_gene)),
            max(3, int(min_edge_gene)),
            max(0, int(max_overlap)),
            int(bool(force_nonsd)),
            float(start_weight),
            ctypes.byref(res),
        )
        weights = Native.take_array(res.training_bytes, np.uint8)
        return bool(res.ok), bool(res.uses_sd), float(res.gc), weights

    @classmethod
    def find_prodigal(
        cls,
        seqs: Any,
        comp_lut: Types.UInt8Array,
        meta: bool,
        closed: bool,
        mask: bool,
        min_mask: int,
        translation_table: int,
        min_gene: int,
        min_edge_gene: int,
        max_overlap: int,
        force_nonsd: bool,
        start_weight: float,
        training_weights: Types.UInt8Array | None,
        circular: Types.BoolArray | None = None,
    ) -> tuple[
        bool,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.UInt32Array,
        Types.BoolArray,
        Types.BoolArray,
        Types.UInt8Array,
        Types.Float32Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        res = BlGeneFindResult()
        _c_arr, c_ptr = cls._circ_ptr(circular)
        cl_c = np.ascontiguousarray(comp_lut, dtype=np.uint8)
        has_t = training_weights is not None and len(training_weights) > 0
        t_arr = np.ascontiguousarray(training_weights, dtype=np.uint8) if has_t else Types.EMPTY_U8
        cls._lib().bl_gene_find_prodigal(
            Native.seqs_view(seqs),
            Native.ptr(cl_c),
            c_ptr,
            int(bool(meta)),
            int(bool(closed)),
            int(bool(mask)),
            max(1, int(min_mask)),
            int(translation_table),
            max(3, int(min_gene)),
            max(3, int(min_edge_gene)),
            max(0, int(max_overlap)),
            int(bool(force_nonsd)),
            float(start_weight),
            Native.ptr(t_arr) if has_t else 0,
            len(t_arr) if has_t else 0,
            ctypes.byref(res),
        )
        t = Native.take_array
        return (
            bool(res.ok),
            t(res.starts, np.int32),
            t(res.ends, np.int32),
            t(res.strands, np.int8),
            t(res.contig_indices, np.uint32),
            t(res.partial_5p, np.bool_),
            t(res.partial_3p, np.bool_),
            t(res.translation_tables, np.uint8),
            t(res.scores, np.float32),
            t(res.cds_seqs, np.uint8),
            t(res.cds_offsets, np.int32),
            t(res.cds_lengths, np.int32),
        )
