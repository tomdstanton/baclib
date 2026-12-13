r"""Typed zero-copy C-ABI wrappers (`NativeSuffix`) for `rust/src/soa/suffix.rs` Enhanced Suffix Array kernels."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.native.loader import BlBuf, Native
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
    def _unpack_matches(
        res: BlExactMatchesResult,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
    ]:
        return (
            Native.take_array(res.query_indices, np.uint32),
            Native.take_array(res.target_indices, np.uint32),
            Native.take_array(res.q_starts, np.int32),
            Native.take_array(res.t_starts, np.int32),
            Native.take_array(res.lengths, np.int32),
            Native.take_array(res.strands, np.int8),
        )

    @classmethod
    def build_u8(
        cls, tokens: Types.UInt8Array, doc_offsets: Types.Int32Array, *, zero_is_stopper: bool
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt8Array]:
        res = BlSuffixBuildResult()
        cls._lib().bl_suffix_build(
            Native.ptr(tokens),
            len(tokens),
            1,
            Native.ptr(doc_offsets),
            len(doc_offsets),
            int(bool(zero_is_stopper)),
            ctypes.byref(res),
        )
        return (
            Native.take_array(res.sa, np.int32),
            Native.take_array(res.lcp, np.int32),
            Native.take_array(res.bwt, np.uint8),
        )

    @classmethod
    def build_u32(
        cls, tokens: Types.UInt32Array, doc_offsets: Types.Int32Array, *, zero_is_stopper: bool
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt32Array]:
        res = BlSuffixBuildResult()
        cls._lib().bl_suffix_build(
            Native.ptr(tokens),
            len(tokens),
            4,
            Native.ptr(doc_offsets),
            len(doc_offsets),
            int(bool(zero_is_stopper)),
            ctypes.byref(res),
        )
        return (
            Native.take_array(res.sa, np.int32),
            Native.take_array(res.lcp, np.int32),
            Native.take_array(res.bwt, np.uint32),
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
        n_q = len(q_offsets)
        out = np.zeros(n_q, dtype=np.uint32)
        if n_q > 0 and len(tokens) > 0:
            cls._lib().bl_suffix_count(
                Native.ptr(tokens),
                len(tokens),
                int(tokens.dtype.itemsize),
                Native.ptr(doc_offsets),
                len(doc_offsets),
                Native.ptr(sa),
                int(bool(zero_is_stopper)),
                int(bool(index_both_strands)),
                int(bool(oriented_u32)),
                Native.ptr(q_tokens),
                len(q_tokens),
                Native.ptr(q_offsets),
                Native.ptr(q_lengths),
                n_q,
                int(bool(query_rc)),
                Native.ptr(comp_lut) if comp_lut is not None and len(comp_lut) == 256 else 0,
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
        comp_lut: Types.UInt8Array | None = None,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
    ]:
        res = BlExactMatchesResult()
        cls._lib().bl_suffix_locate(
            Native.ptr(tokens),
            len(tokens),
            int(tokens.dtype.itemsize),
            Native.ptr(doc_offsets),
            len(doc_offsets),
            int(n_docs),
            Native.ptr(sa),
            int(bool(zero_is_stopper)),
            int(bool(index_both_strands)),
            int(bool(oriented_u32)),
            Native.ptr(q_tokens),
            len(q_tokens),
            Native.ptr(q_offsets),
            Native.ptr(q_lengths),
            len(q_offsets),
            int(bool(query_rc)),
            max(0, int(max_occurrences)),
            Native.ptr(comp_lut) if comp_lut is not None and len(comp_lut) == 256 else 0,
            ctypes.byref(res),
        )
        return cls._unpack_matches(res)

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
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        res = BlRepeatsResult()
        cls._lib().bl_suffix_repeats(
            Native.ptr(sa),
            Native.ptr(lcp),
            Native.ptr(bwt),
            len(sa),
            int(bwt.dtype.itemsize),
            Native.ptr(doc_offsets),
            len(doc_offsets),
            int(n_docs),
            int(bool(index_both_strands)),
            int(bool(zero_is_stopper)),
            int(min_length),
            max(2, int(min_occurrences)),
            max(1, int(min_docs)),
            int(mode),
            ctypes.byref(res),
        )
        return (
            Native.take_array(res.sa_starts, np.int32),
            Native.take_array(res.sa_lengths, np.int32),
            Native.take_array(res.depths, np.int32),
            Native.take_array(res.doc_counts, np.int32),
        )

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
        comp_lut: Types.UInt8Array | None = None,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
    ]:
        res = BlExactMatchesResult()
        cls._lib().bl_suffix_matches(
            Native.ptr(tokens),
            len(tokens),
            int(tokens.dtype.itemsize),
            Native.ptr(doc_offsets),
            len(doc_offsets),
            int(n_docs),
            Native.ptr(sa),
            Native.ptr(lcp),
            Native.ptr(bwt),
            int(bool(zero_is_stopper)),
            int(bool(index_both_strands)),
            int(bool(oriented_u32)),
            Native.ptr(q_tokens),
            len(q_tokens),
            Native.ptr(q_offsets),
            Native.ptr(q_lengths),
            len(q_offsets),
            int(bool(is_self)),
            int(bool(is_mums)),
            max(1, int(min_length)),
            max(0, int(max_occurrences)),
            int(bool(query_rc)),
            int(bool(cross_doc_only)),
            Native.ptr(comp_lut) if comp_lut is not None and len(comp_lut) == 256 else 0,
            ctypes.byref(res),
        )
        return cls._unpack_matches(res)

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
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
    ]:
        res = BlExactMatchesResult()
        cls._lib().bl_suffix_expand_repeats(
            Native.ptr(sa),
            len(sa),
            Native.ptr(doc_offsets),
            len(doc_offsets),
            int(n_docs),
            int(bool(index_both_strands)),
            Native.ptr(sa_starts),
            Native.ptr(sa_lengths),
            Native.ptr(depths),
            len(sa_starts),
            ctypes.byref(res),
        )
        return cls._unpack_matches(res)
