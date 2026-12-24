r"""Typed zero-copy Rust `SIMD` wrappers (`NativeReads`) for `Reads` quality extraction, QC stats, and trimming."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, BlSeqsView, Native
from baclib.types import Types


class BlReadsTrimCfg(ctypes.Structure):
    r"""C-ABI configuration struct for `bl_reads_trim`."""

    _fields_ = (
        ("trim_qual", ctypes.c_double),
        ("min_mean_qual", ctypes.c_double),
        ("max_ee", ctypes.c_double),
        ("crop_front", ctypes.c_size_t),
        ("crop_tail", ctypes.c_size_t),
        ("max_crop_length", ctypes.c_size_t),
        ("window_size", ctypes.c_size_t),
        ("poly_g_min_len", ctypes.c_size_t),
        ("min_length", ctypes.c_size_t),
        ("max_length", ctypes.c_size_t),
        ("max_n_count", ctypes.c_int64),
        ("mode", ctypes.c_uint8),
        ("cut_front", ctypes.c_uint8),
        ("cut_tail", ctypes.c_uint8),
        ("trim_n", ctypes.c_uint8),
        ("keep_orphans", ctypes.c_uint8),
    )


class BlReadsTrimResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_reads_trim`."""

    _fields_ = (
        ("status", ctypes.c_uint8),
        ("n_kept", ctypes.c_size_t),
        ("kept_indices", BlBuf),
        ("seqs", BlBuf),
        ("quals", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


@final
class NativeReads:
    r"""Static namespace wrapping `baclib-core` quality-scored read extraction, QC, and trimming kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeReads is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        return (
            ("bl_reads_extract_quals", [vp, sz, vp, vp, sz, *[vp] * 4, sz, vp, vp], BlBuf),
            ("bl_reads_qc_stats", [vp, sz, vp, vp, sz, vp, vp, vp], None),
            (
                "bl_reads_trim",
                [
                    BlSeqsView,
                    vp,
                    sz,
                    vp,
                    sz,
                    vp,
                    ctypes.POINTER(BlReadsTrimCfg),
                    ctypes.POINTER(BlReadsTrimResult),
                ],
                None,
            ),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @classmethod
    def reads_extract_quals(
        cls,
        quals: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        indices: Types.Int32Array,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        strands: Types.Int8Array,
        out_offsets: Types.Int32Array,
        out_lengths: Types.Int32Array,
    ) -> Types.UInt8Array:
        idx_c = np.ascontiguousarray(indices, dtype=np.int32).ravel()
        st_c = np.ascontiguousarray(starts, dtype=np.int32).ravel()
        en_c = np.ascontiguousarray(ends, dtype=np.int32).ravel()
        sd_c = np.ascontiguousarray(strands, dtype=np.int8).ravel()
        buf = cls._lib().bl_reads_extract_quals(
            Native.ptr(quals),
            len(quals),
            Native.ptr(offsets),
            Native.ptr(lengths),
            len(offsets),
            Native.ptr(idx_c),
            Native.ptr(st_c),
            Native.ptr(en_c),
            Native.ptr(sd_c),
            len(idx_c),
            Native.ptr(out_offsets),
            Native.ptr(out_lengths),
        )
        return Native.take_array(buf, np.uint8)

    @classmethod
    def reads_qc_stats(
        cls,
        quals: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        err_lut: Types.Float64Array,
        *,
        want_means: bool = True,
        want_ees: bool = True,
    ) -> tuple[Types.Float32Array, Types.Float32Array]:
        n = len(offsets)
        means = np.zeros(n, dtype=np.float32) if (want_means and n > 0) else Types.EMPTY_F32
        ees = np.zeros(n, dtype=np.float32) if (want_ees and n > 0) else Types.EMPTY_F32
        if n > 0:
            cls._lib().bl_reads_qc_stats(
                Native.ptr(quals),
                len(quals),
                Native.ptr(offsets),
                Native.ptr(lengths),
                n,
                Native.ptr(err_lut),
                Native.ptr(means) if want_means else 0,
                Native.ptr(ees) if want_ees else 0,
            )
        return means, ees

    @classmethod
    def reads_trim(
        cls,
        reads: Any,
        err_lut: Types.Float64Array,
        *,
        mode_code: int,
        trim_qual: float,
        window_size: int,
        cut_front: bool,
        cut_tail: bool,
        crop_front: int,
        crop_tail: int,
        max_crop_length: int,
        trim_n: bool,
        poly_g_min_len: int,
        min_length: int,
        max_length: int,
        min_mean_qual: float,
        max_ee: float,
        max_n_count: int,
        keep_orphans: bool,
    ) -> tuple[
        int,
        int,
        Types.Int32Array,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        cfg = BlReadsTrimCfg(
            trim_qual=float(trim_qual),
            min_mean_qual=float(min_mean_qual),
            max_ee=float(max_ee),
            crop_front=max(0, int(crop_front)),
            crop_tail=max(0, int(crop_tail)),
            max_crop_length=max(0, int(max_crop_length)),
            window_size=max(1, int(window_size)),
            poly_g_min_len=max(0, int(poly_g_min_len)),
            min_length=max(1, int(min_length)),
            max_length=max(0, int(max_length)),
            max_n_count=int(max_n_count),
            mode=int(mode_code),
            cut_front=int(bool(cut_front)),
            cut_tail=int(bool(cut_tail)),
            trim_n=int(bool(trim_n)),
            keep_orphans=int(bool(keep_orphans)),
        )
        res = BlReadsTrimResult()
        cls._lib().bl_reads_trim(
            Native.seqs_view(reads),
            Native.ptr(reads.quals),
            len(reads.quals),
            Native.ptr(reads.infos),
            len(reads.infos),
            Native.ptr(err_lut),
            ctypes.byref(cfg),
            ctypes.byref(res),
        )
        t = Native.take_array
        return (
            int(res.status),
            int(res.n_kept),
            t(res.kept_indices, np.int32),
            t(res.seqs, np.uint8),
            t(res.quals, np.uint8),
            t(res.offsets, np.int32),
            t(res.lengths, np.int32),
        )
