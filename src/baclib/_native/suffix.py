r"""Typed zero-copy C-ABI wrappers (`NativeSuffix`) for `rust/src/soa/suffix.rs` Enhanced Suffix Array kernels."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, Native
from baclib.types import Types


class BlSuffixBuildResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_suffix_build`."""

    _fields_ = (
        ("n", ctypes.c_size_t),
        ("sa", BlBuf),
        ("lcp", BlBuf),
        ("bwt", BlBuf),
    )


class BlExactMatchesResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_suffix_locate`, `bl_suffix_matches`, and `bl_suffix_expand_repeats`."""

    _fields_ = (
        ("n_matches", ctypes.c_size_t),
        ("query_indices", BlBuf),
        ("target_indices", BlBuf),
        ("q_starts", BlBuf),
        ("t_starts", BlBuf),
        ("lengths", BlBuf),
        ("strands", BlBuf),
    )


class BlRepeatsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_suffix_repeats`."""

    _fields_ = (
        ("n_repeats", ctypes.c_size_t),
        ("sa_starts", BlBuf),
        ("sa_lengths", BlBuf),
        ("depths", BlBuf),
        ("doc_counts", BlBuf),
    )


@final
class NativeSuffix:
    r"""Static namespace binding `bl_suffix_*` C-ABI Enhanced Suffix Array (`ESA`) kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeSuffix is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_int32
        p_build = ctypes.POINTER(BlSuffixBuildResult)
        p_matches = ctypes.POINTER(BlExactMatchesResult)
        p_repeats = ctypes.POINTER(BlRepeatsResult)
        return (
            ("bl_suffix_build", [vp, sz, sz, vp, sz, u8, p_build], None),
            ("bl_suffix_count", [vp, sz, sz, vp, sz, vp, u8, u8, u8, vp, sz, vp, vp, sz, u8, vp, vp], None),
            (
                "bl_suffix_locate",
                [vp, sz, sz, vp, sz, sz, vp, u8, u8, u8, vp, sz, vp, vp, sz, u8, sz, vp, p_matches],
                None,
            ),
            ("bl_suffix_repeats", [vp, vp, vp, sz, sz, vp, sz, sz, u8, u8, i32, sz, sz, i32, p_repeats], None),
            (
                "bl_suffix_matches",
                [
                    vp,
                    sz,
                    sz,
                    vp,
                    sz,
                    sz,
                    vp,
                    vp,
                    vp,
                    u8,
                    u8,
                    u8,
                    vp,
                    sz,
                    vp,
                    vp,
                    sz,
                    u8,
                    u8,
                    sz,
                    sz,
                    u8,
                    u8,
                    vp,
                    p_matches,
                ],
                None,
            ),
            ("bl_suffix_expand_repeats", [vp, sz, vp, sz, sz, u8, vp, vp, vp, sz, p_matches], None),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @staticmethod
    def _coerce_tokens(arr: Any) -> np.ndarray[Any, Any]:
        out = np.ascontiguousarray(arr)
        if out.dtype not in (np.dtype(np.uint8), np.dtype(np.uint32)):
            raise TypeError(f"Unsupported suffix token dtype: {out.dtype}")
        return out

    @classmethod
    def build(
        cls,
        tokens: Types.UInt8Array | Types.UInt32Array,
        doc_offsets: Types.Int32Array,
        *,
        zero_is_stopper: bool,
        out_cls: type[Any],
        **scalars: Any,
    ) -> Any:
        t_c = cls._coerce_tokens(tokens)
        doc_c = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        res = BlSuffixBuildResult()
        cls._lib().bl_suffix_build(
            Native.ptr(t_c),
            len(t_c),
            int(t_c.dtype.itemsize),
            Native.ptr(doc_c),
            len(doc_c),
            int(bool(zero_is_stopper)),
            ctypes.byref(res),
        )
        return Native.take_struct(
            res,
            out_cls,
            tokens=t_c,
            doc_offsets=doc_c,
            zero_is_stopper=bool(zero_is_stopper),
            **scalars,
        )

    @classmethod
    def count(
        cls,
        tokens: Types.UInt8Array | Types.UInt32Array,
        doc_offsets: Types.Int32Array,
        sa: Types.Int32Array,
        *,
        zero_is_stopper: bool,
        index_both_strands: bool,
        oriented_u32: bool,
        q_tokens: Types.UInt8Array | Types.UInt32Array,
        q_offsets: Types.Int32Array,
        q_lengths: Types.Int32Array,
        query_rc: bool,
        comp_lut: Types.UInt8Array | None = None,
    ) -> Types.UInt32Array:
        t_c = cls._coerce_tokens(tokens)
        q_c = np.ascontiguousarray(q_tokens, dtype=t_c.dtype)
        doc_c = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        sa_c = np.ascontiguousarray(sa, dtype=np.int32)
        qo_c = np.ascontiguousarray(q_offsets, dtype=np.int32)
        ql_c = np.ascontiguousarray(q_lengths, dtype=np.int32)
        cl_c = np.ascontiguousarray(comp_lut, dtype=np.uint8) if comp_lut is not None else None
        n = min(len(t_c), len(sa_c))
        n_q = min(len(qo_c), len(ql_c))
        out = np.zeros(n_q, dtype=np.uint32)
        if n_q > 0 and n > 0:
            cls._lib().bl_suffix_count(
                Native.ptr(t_c),
                n,
                int(t_c.dtype.itemsize),
                Native.ptr(doc_c),
                len(doc_c),
                Native.ptr(sa_c),
                int(bool(zero_is_stopper)),
                int(bool(index_both_strands)),
                int(bool(oriented_u32)),
                Native.ptr(q_c),
                len(q_c),
                Native.ptr(qo_c),
                Native.ptr(ql_c),
                n_q,
                int(bool(query_rc)),
                Native.ptr(cl_c) if cl_c is not None and len(cl_c) == 256 else 0,
                Native.ptr(out),
            )
        return out

    @classmethod
    def locate(
        cls,
        tokens: Types.UInt8Array | Types.UInt32Array,
        doc_offsets: Types.Int32Array,
        n_docs: int,
        sa: Types.Int32Array,
        *,
        zero_is_stopper: bool,
        index_both_strands: bool,
        oriented_u32: bool,
        q_tokens: Types.UInt8Array | Types.UInt32Array,
        q_offsets: Types.Int32Array,
        q_lengths: Types.Int32Array,
        query_rc: bool,
        max_occurrences: int,
        out_cls: type[Any],
        comp_lut: Types.UInt8Array | None = None,
    ) -> Any:
        t_c = cls._coerce_tokens(tokens)
        q_c = np.ascontiguousarray(q_tokens, dtype=t_c.dtype)
        doc_c = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        sa_c = np.ascontiguousarray(sa, dtype=np.int32)
        qo_c = np.ascontiguousarray(q_offsets, dtype=np.int32)
        ql_c = np.ascontiguousarray(q_lengths, dtype=np.int32)
        cl_c = np.ascontiguousarray(comp_lut, dtype=np.uint8) if comp_lut is not None else None
        n = min(len(t_c), len(sa_c))
        n_q = min(len(qo_c), len(ql_c))
        res = BlExactMatchesResult()
        cls._lib().bl_suffix_locate(
            Native.ptr(t_c),
            n,
            int(t_c.dtype.itemsize),
            Native.ptr(doc_c),
            len(doc_c),
            int(n_docs),
            Native.ptr(sa_c),
            int(bool(zero_is_stopper)),
            int(bool(index_both_strands)),
            int(bool(oriented_u32)),
            Native.ptr(q_c),
            len(q_c),
            Native.ptr(qo_c),
            Native.ptr(ql_c),
            n_q,
            int(bool(query_rc)),
            max(0, int(max_occurrences)),
            Native.ptr(cl_c) if cl_c is not None and len(cl_c) == 256 else 0,
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def repeats(
        cls,
        sa: Types.Int32Array,
        lcp: Types.Int32Array,
        bwt: Types.UInt8Array | Types.UInt32Array,
        doc_offsets: Types.Int32Array,
        n_docs: int,
        *,
        index_both_strands: bool,
        zero_is_stopper: bool,
        min_length: int,
        min_occurrences: int,
        min_docs: int,
        mode: int,
        out_cls: type[Any],
    ) -> Any:
        sa_c = np.ascontiguousarray(sa, dtype=np.int32)
        lcp_c = np.ascontiguousarray(lcp, dtype=np.int32)
        bwt_c = cls._coerce_tokens(bwt)
        doc_c = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        n = min(len(sa_c), len(lcp_c), len(bwt_c))
        res = BlRepeatsResult()
        cls._lib().bl_suffix_repeats(
            Native.ptr(sa_c),
            Native.ptr(lcp_c),
            Native.ptr(bwt_c),
            n,
            int(bwt_c.dtype.itemsize),
            Native.ptr(doc_c),
            len(doc_c),
            int(n_docs),
            int(bool(index_both_strands)),
            int(bool(zero_is_stopper)),
            int(min_length),
            max(2, int(min_occurrences)),
            max(1, int(min_docs)),
            int(mode),
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def matches(
        cls,
        tokens: Types.UInt8Array | Types.UInt32Array,
        doc_offsets: Types.Int32Array,
        n_docs: int,
        sa: Types.Int32Array,
        lcp: Types.Int32Array,
        bwt: Types.UInt8Array | Types.UInt32Array,
        *,
        zero_is_stopper: bool,
        index_both_strands: bool,
        oriented_u32: bool,
        q_tokens: Types.UInt8Array | Types.UInt32Array,
        q_offsets: Types.Int32Array,
        q_lengths: Types.Int32Array,
        is_self: bool,
        is_mums: bool,
        min_length: int,
        max_occurrences: int,
        query_rc: bool,
        cross_doc_only: bool,
        out_cls: type[Any],
        comp_lut: Types.UInt8Array | None = None,
    ) -> Any:
        t_c = cls._coerce_tokens(tokens)
        q_c = np.ascontiguousarray(q_tokens, dtype=t_c.dtype)
        doc_c = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        sa_c = np.ascontiguousarray(sa, dtype=np.int32)
        lcp_c = np.ascontiguousarray(lcp, dtype=np.int32)
        bwt_c = np.ascontiguousarray(bwt, dtype=t_c.dtype)
        qo_c = np.ascontiguousarray(q_offsets, dtype=np.int32)
        ql_c = np.ascontiguousarray(q_lengths, dtype=np.int32)
        cl_c = np.ascontiguousarray(comp_lut, dtype=np.uint8) if comp_lut is not None else None
        n = min(len(t_c), len(sa_c), len(lcp_c), len(bwt_c))
        n_q = min(len(qo_c), len(ql_c))
        res = BlExactMatchesResult()
        cls._lib().bl_suffix_matches(
            Native.ptr(t_c),
            n,
            int(t_c.dtype.itemsize),
            Native.ptr(doc_c),
            len(doc_c),
            int(n_docs),
            Native.ptr(sa_c),
            Native.ptr(lcp_c),
            Native.ptr(bwt_c),
            int(bool(zero_is_stopper)),
            int(bool(index_both_strands)),
            int(bool(oriented_u32)),
            Native.ptr(q_c),
            len(q_c),
            Native.ptr(qo_c),
            Native.ptr(ql_c),
            n_q,
            int(bool(is_self)),
            int(bool(is_mums)),
            max(1, int(min_length)),
            max(0, int(max_occurrences)),
            int(bool(query_rc)),
            int(bool(cross_doc_only)),
            Native.ptr(cl_c) if cl_c is not None and len(cl_c) == 256 else 0,
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def expand_repeats(
        cls,
        sa: Types.Int32Array,
        doc_offsets: Types.Int32Array,
        n_docs: int,
        *,
        index_both_strands: bool,
        sa_starts: Types.Int32Array,
        sa_lengths: Types.Int32Array,
        depths: Types.Int32Array,
        out_cls: type[Any],
    ) -> Any:
        sa_c = np.ascontiguousarray(sa, dtype=np.int32)
        doc_c = np.ascontiguousarray(doc_offsets, dtype=np.int32)
        ss_c = np.ascontiguousarray(sa_starts, dtype=np.int32)
        sl_c = np.ascontiguousarray(sa_lengths, dtype=np.int32)
        dp_c = np.ascontiguousarray(depths, dtype=np.int32)
        n_rep = min(len(ss_c), len(sl_c), len(dp_c))
        res = BlExactMatchesResult()
        cls._lib().bl_suffix_expand_repeats(
            Native.ptr(sa_c),
            len(sa_c),
            Native.ptr(doc_c),
            len(doc_c),
            int(n_docs),
            int(bool(index_both_strands)),
            Native.ptr(ss_c),
            Native.ptr(sl_c),
            Native.ptr(dp_c),
            n_rep,
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)
