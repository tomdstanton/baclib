r"""Typed zero-copy Rust `SIMD` wrappers (`NativeHash`) for 64-bit hashers, `BytesIndex`, `BloomFilter`, and `CountingBloomFilter`."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.native.loader import BlBuf, BlCsrResult, Native
from baclib.types import Types


class BlU64IndexResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_u64_index_build`."""

    _fields_ = (
        ("n_entries", ctypes.c_size_t),
        ("keys", BlBuf),
        ("values", BlBuf),
        ("slots", BlBuf),
    )


class BlEquivClassesResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_equiv_classes_build`."""

    _fields_ = (
        ("index", BlU64IndexResult),
        ("csr", BlCsrResult),
        ("class_counts", BlBuf),
    )


@final
class NativeHash:
    r"""Static namespace wrapping `baclib_simd` hashing, `BytesIndex`, `UInt64Index`, and blocked Bloom filter entry points."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeHash is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, i64, u64 = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_uint64,
        )
        return (
            ("bl_splitmix64_batch", [vp, sz, vp], None),
            ("bl_wang64_batch", [vp, sz, vp], None),
            ("bl_fnv1a64_batch", [vp, sz, vp], None),
            ("bl_fnv1a64_bytes", [vp, sz], u64),
            ("bl_fnv1a64_ragged", [vp, sz, vp, vp, sz, vp], None),
            ("bl_bytes_index_build", [vp, sz, sz, u8, u8], BlBuf),
            ("bl_bytes_index_lookup_one", [vp, sz, sz, vp, sz, u8, vp, sz], i32),
            ("bl_bytes_index_lookup_batch", [vp, sz, sz, vp, sz, u8, vp, sz, sz, vp], None),
            ("bl_u64_index_build", [vp, vp, sz, ctypes.POINTER(BlU64IndexResult)], None),
            ("bl_u64_index_lookup_one", [vp, vp, sz, vp, sz, u64, i64], i64),
            ("bl_u64_index_lookup_batch", [vp, vp, sz, vp, sz, vp, sz, i64, vp], None),
            ("bl_equiv_classes_build", [vp, sz, vp, vp, sz, vp, u8, ctypes.POINTER(BlEquivClassesResult)], None),
            (
                "bl_equiv_classes_count_reads",
                [vp, vp, sz, vp, sz, vp, vp, sz, sz, vp, sz, vp, vp, sz, u8, sz, vp, vp],
                sz,
            ),
            ("bl_u64_multiset_gram_sym", [vp, sz, vp, vp, sz, u8, vp], None),
            ("bl_u64_multiset_gram_cross", [vp, sz, vp, vp, sz, vp, sz, vp, vp, sz, u8, vp], None),
            ("bl_bloom_insert_row", [vp, sz, sz, vp, sz], None),
            ("bl_bloom_contains_one", [vp, sz, sz, u64], u8),
            ("bl_bloom_contains_batch", [vp, sz, sz, vp, sz, vp], None),
            ("bl_cbf_insert_row", [vp, sz, sz, u8, vp, sz], None),
            ("bl_cbf_counts_batch", [vp, sz, sz, vp, sz, vp], None),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    # 1. Batch 64-Bit Hashers ------------------------------------------------------------------------------------------
    @classmethod
    def splitmix64_batch(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        k_c = np.ascontiguousarray(keys, dtype=np.uint64)
        n = len(k_c)
        if n == 0:
            return Types.EMPTY_U64
        out = np.empty(n, dtype=np.uint64)
        cls._lib().bl_splitmix64_batch(Native.ptr(k_c), n, Native.ptr(out))
        return out

    @classmethod
    def wang64_batch(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        k_c = np.ascontiguousarray(keys, dtype=np.uint64)
        n = len(k_c)
        if n == 0:
            return Types.EMPTY_U64
        out = np.empty(n, dtype=np.uint64)
        cls._lib().bl_wang64_batch(Native.ptr(k_c), n, Native.ptr(out))
        return out

    @classmethod
    def fnv1a64_batch(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        k_c = np.ascontiguousarray(keys, dtype=np.uint64)
        n = len(k_c)
        if n == 0:
            return Types.EMPTY_U64
        out = np.empty(n, dtype=np.uint64)
        cls._lib().bl_fnv1a64_batch(Native.ptr(k_c), n, Native.ptr(out))
        return out

    @classmethod
    def fnv1a64_bytes(cls, arr: Types.UInt8Array) -> int:
        u8 = np.ascontiguousarray(arr, dtype=np.uint8)
        return int(cls._lib().bl_fnv1a64_bytes(Native.ptr(u8), len(u8)))

    @classmethod
    def fnv1a64_ragged(
        cls,
        data: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
    ) -> Types.UInt64Array:
        o_c = np.ascontiguousarray(offsets, dtype=np.int32)
        n = len(o_c)
        if n == 0:
            return Types.EMPTY_U64
        d_c = np.ascontiguousarray(data, dtype=np.uint8)
        l_c = np.ascontiguousarray(lengths, dtype=np.int32)
        out = np.empty(n, dtype=np.uint64)
        cls._lib().bl_fnv1a64_ragged(Native.ptr(d_c), len(d_c), Native.ptr(o_c), Native.ptr(l_c), n, Native.ptr(out))
        return out

    # 2. Open-Addressed `BytesIndex` -----------------------------------------------------------------------------------
    @classmethod
    def bytes_index_build(
        cls,
        raw: Types.UInt8Array[int, int],
        strip_whitespace: bool,
        skip_empty: bool,
    ) -> Types.Int32Array:
        n_rows, itemsize = raw.shape
        r_c = np.ascontiguousarray(raw, dtype=np.uint8)
        buf = cls._lib().bl_bytes_index_build(
            Native.ptr(r_c), n_rows, itemsize, int(bool(strip_whitespace)), int(bool(skip_empty))
        )
        return Native.take_array(buf, np.int32)

    @classmethod
    def bytes_index_lookup_one(
        cls,
        raw: Types.UInt8Array[int, int],
        slots: Types.Int32Array,
        strip_whitespace: bool,
        query: Types.UInt8Array,
    ) -> int:
        n_rows, itemsize = raw.shape
        q_c = np.ascontiguousarray(query, dtype=np.uint8)
        return int(
            cls._lib().bl_bytes_index_lookup_one(
                Native.ptr(raw),
                n_rows,
                itemsize,
                Native.ptr(slots),
                len(slots),
                int(bool(strip_whitespace)),
                Native.ptr(q_c),
                len(q_c),
            )
        )

    @classmethod
    def bytes_index_lookup_batch(
        cls,
        raw: Types.UInt8Array[int, int],
        slots: Types.Int32Array,
        strip_whitespace: bool,
        queries_raw: Types.UInt8Array[int, int],
    ) -> Types.Int32Array:
        m, q_itemsize = queries_raw.shape
        if m == 0:
            return Types.EMPTY_I32
        n_rows, itemsize = raw.shape
        q_c = np.ascontiguousarray(queries_raw, dtype=np.uint8)
        out = np.empty(m, dtype=np.int32)
        cls._lib().bl_bytes_index_lookup_batch(
            Native.ptr(raw),
            n_rows,
            itemsize,
            Native.ptr(slots),
            len(slots),
            int(bool(strip_whitespace)),
            Native.ptr(q_c),
            m,
            q_itemsize,
            Native.ptr(out),
        )
        return out

    # 3. 512-Bit Blocked `BloomFilter` & 4-Bit `CountingBloomFilter` ---------------------------------------------------
    @classmethod
    def bloom_insert_row(
        cls,
        row: Types.UInt64Array,
        hashes: Types.UInt64Array,
        n_blocks: int,
        k: int,
    ) -> None:
        if len(hashes) == 0 or n_blocks == 0:
            return
        h_c = np.ascontiguousarray(hashes, dtype=np.uint64)
        cls._lib().bl_bloom_insert_row(Native.ptr(row), int(n_blocks), int(k), Native.ptr(h_c), len(h_c))

    @classmethod
    def bloom_contains_one(cls, row: Types.UInt64Array, key: int, n_blocks: int, k: int) -> bool:
        r_c = np.ascontiguousarray(row, dtype=np.uint64)
        return bool(
            cls._lib().bl_bloom_contains_one(Native.ptr(r_c), int(n_blocks), int(k), int(key) & 0xFFFFFFFFFFFFFFFF)
        )

    @classmethod
    def bloom_contains_batch(
        cls,
        row: Types.UInt64Array,
        queries: Types.UInt64Array,
        n_blocks: int,
        k: int,
    ) -> Types.BoolArray:
        q_c = np.ascontiguousarray(queries, dtype=np.uint64)
        m = len(q_c)
        if m == 0:
            return Types.EMPTY_BOOL
        r_c = np.ascontiguousarray(row, dtype=np.uint64)
        out = np.empty(m, dtype=np.uint8)
        cls._lib().bl_bloom_contains_batch(Native.ptr(r_c), int(n_blocks), int(k), Native.ptr(q_c), m, Native.ptr(out))
        return out.view(np.bool_)

    @classmethod
    def cbf_insert_row(
        cls,
        row: Types.UInt64Array,
        hashes: Types.UInt64Array,
        n_blocks: int,
        k: int,
        conservative: bool,
    ) -> None:
        if len(hashes) == 0 or n_blocks == 0:
            return
        h_c = np.ascontiguousarray(hashes, dtype=np.uint64)
        cls._lib().bl_cbf_insert_row(
            Native.ptr(row), int(n_blocks), int(k), int(bool(conservative)), Native.ptr(h_c), len(h_c)
        )

    @classmethod
    def cbf_counts_batch(
        cls,
        row: Types.UInt64Array,
        queries: Types.UInt64Array,
        n_blocks: int,
        k: int,
    ) -> Types.UInt8Array:
        q_c = np.ascontiguousarray(queries, dtype=np.uint64)
        m = len(q_c)
        if m == 0:
            return Types.EMPTY_U8
        r_c = np.ascontiguousarray(row, dtype=np.uint64)
        out = np.empty(m, dtype=np.uint8)
        cls._lib().bl_cbf_counts_batch(Native.ptr(r_c), int(n_blocks), int(k), Native.ptr(q_c), m, Native.ptr(out))
        return out

    # 4. `UInt64Index`, Equivalence-Class Pseudoalignment, & Multiset Gram Matrices ------------------------------------
    @classmethod
    def u64_index_build(
        cls,
        keys: Types.UInt64Array,
        values: Types.UInt32Array,
    ) -> tuple[Types.UInt64Array, Types.UInt32Array, Types.Int32Array]:
        k_c = np.ascontiguousarray(keys, dtype=np.uint64)
        v_c = np.ascontiguousarray(values, dtype=np.uint32)
        res = BlU64IndexResult()
        cls._lib().bl_u64_index_build(Native.ptr(k_c), Native.ptr(v_c), min(len(k_c), len(v_c)), ctypes.byref(res))
        return (
            Native.take_array(res.keys, np.uint64),
            Native.take_array(res.values, np.uint32),
            Native.take_array(res.slots, np.int32),
        )

    @classmethod
    def u64_index_lookup_one(
        cls,
        keys: Types.UInt64Array,
        values: Types.UInt32Array,
        slots: Types.Int32Array,
        query: int,
        default: int = -1,
    ) -> int:
        return int(
            cls._lib().bl_u64_index_lookup_one(
                Native.ptr(keys),
                Native.ptr(values),
                len(keys),
                Native.ptr(slots),
                len(slots),
                int(query) & 0xFFFFFFFFFFFFFFFF,
                int(default),
            )
        )

    @classmethod
    def u64_index_lookup_batch(
        cls,
        keys: Types.UInt64Array,
        values: Types.UInt32Array,
        slots: Types.Int32Array,
        queries: Types.UInt64Array,
        default: int = -1,
    ) -> Types.Int64Array:
        q_c = np.ascontiguousarray(queries, dtype=np.uint64)
        m = len(q_c)
        if m == 0:
            return Types.EMPTY_I64
        out = np.empty(m, dtype=np.int64)
        cls._lib().bl_u64_index_lookup_batch(
            Native.ptr(keys),
            Native.ptr(values),
            len(keys),
            Native.ptr(slots),
            len(slots),
            Native.ptr(q_c),
            m,
            int(default),
            Native.ptr(out),
        )
        return out

    @classmethod
    def equiv_classes_build(
        cls,
        hashes: Types.UInt64Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        target_weights: Types.Float64Array | None = None,
    ) -> tuple[
        Types.UInt64Array,
        Types.UInt32Array,
        Types.Int32Array,
        int,
        int,
        Types.Int32Array,
        Types.Int32Array,
        Types.Float64Array,
        Types.UInt32Array,
    ]:
        h_c = np.ascontiguousarray(hashes, dtype=np.uint64)
        o_c = np.ascontiguousarray(offsets, dtype=np.int32)
        l_c = np.ascontiguousarray(lengths, dtype=np.int32)
        n_targets = len(o_c)
        has_w = target_weights is not None
        w_c = np.ascontiguousarray(target_weights, dtype=np.float64) if has_w else Types.EMPTY_F64
        res = BlEquivClassesResult()
        cls._lib().bl_equiv_classes_build(
            Native.ptr(h_c),
            len(h_c),
            Native.ptr(o_c),
            Native.ptr(l_c),
            n_targets,
            Native.ptr(w_c) if has_w else 0,
            int(has_w),
            ctypes.byref(res),
        )
        ip, ix, vl = Native.take_csr(res.csr)
        return (
            Native.take_array(res.index.keys, np.uint64),
            Native.take_array(res.index.values, np.uint32),
            Native.take_array(res.index.slots, np.int32),
            int(res.csr.n_rows),
            int(res.csr.n_cols),
            ip,
            ix,
            vl,
            Native.take_array(res.class_counts, np.uint32),
        )

    @classmethod
    def equiv_classes_count_reads(
        cls,
        idx_keys: Types.UInt64Array,
        idx_values: Types.UInt32Array,
        idx_slots: Types.Int32Array,
        ec_indptr: Types.Int32Array,
        ec_indices: Types.Int32Array,
        n_classes: int,
        n_targets: int,
        q_hashes: Types.UInt64Array,
        q_offsets: Types.Int32Array,
        q_lengths: Types.Int32Array,
        intersect: bool,
        min_hits: int,
    ) -> tuple[Types.Float64Array, Types.Float64Array, int]:
        n_q = len(q_offsets)
        ec_counts = np.zeros(n_classes, dtype=np.float64)
        target_hits = np.zeros(n_targets, dtype=np.float64)
        if n_q == 0 or n_classes == 0 or len(idx_keys) == 0:
            return ec_counts, target_hits, 0
        qh_c = np.ascontiguousarray(q_hashes, dtype=np.uint64)
        qo_c = np.ascontiguousarray(q_offsets, dtype=np.int32)
        ql_c = np.ascontiguousarray(q_lengths, dtype=np.int32)
        mapped = int(
            cls._lib().bl_equiv_classes_count_reads(
                Native.ptr(idx_keys),
                Native.ptr(idx_values),
                len(idx_keys),
                Native.ptr(idx_slots),
                len(idx_slots),
                Native.ptr(ec_indptr),
                Native.ptr(ec_indices),
                int(n_classes),
                int(n_targets),
                Native.ptr(qh_c),
                len(qh_c),
                Native.ptr(qo_c),
                Native.ptr(ql_c),
                n_q,
                int(bool(intersect)),
                max(1, int(min_hits)),
                Native.ptr(ec_counts),
                Native.ptr(target_hits),
            )
        )
        return ec_counts, target_hits, mapped

    @classmethod
    def u64_multiset_gram_sym(
        cls,
        hashes: Types.UInt64Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        *,
        normalize: bool = False,
    ) -> Types.Float64Array[int, int]:
        n = len(offsets)
        out = np.zeros((n, n), dtype=np.float64)
        if n == 0:
            return out
        h_c = np.ascontiguousarray(hashes, dtype=np.uint64)
        o_c = np.ascontiguousarray(offsets, dtype=np.int32)
        l_c = np.ascontiguousarray(lengths, dtype=np.int32)
        cls._lib().bl_u64_multiset_gram_sym(
            Native.ptr(h_c), len(h_c), Native.ptr(o_c), Native.ptr(l_c), n, int(bool(normalize)), Native.ptr(out)
        )
        return out

    @classmethod
    def u64_multiset_gram_cross(
        cls,
        hx: Types.UInt64Array,
        ox: Types.Int32Array,
        lx: Types.Int32Array,
        hy: Types.UInt64Array,
        oy: Types.Int32Array,
        ly: Types.Int32Array,
        *,
        normalize: bool = False,
    ) -> Types.Float64Array[int, int]:
        nx, ny = len(ox), len(oy)
        out = np.zeros((nx, ny), dtype=np.float64)
        if nx == 0 or ny == 0:
            return out
        hx_c = np.ascontiguousarray(hx, dtype=np.uint64)
        ox_c = np.ascontiguousarray(ox, dtype=np.int32)
        lx_c = np.ascontiguousarray(lx, dtype=np.int32)
        hy_c = np.ascontiguousarray(hy, dtype=np.uint64)
        oy_c = np.ascontiguousarray(oy, dtype=np.int32)
        ly_c = np.ascontiguousarray(ly, dtype=np.int32)
        cls._lib().bl_u64_multiset_gram_cross(
            Native.ptr(hx_c),
            len(hx_c),
            Native.ptr(ox_c),
            Native.ptr(lx_c),
            nx,
            Native.ptr(hy_c),
            len(hy_c),
            Native.ptr(oy_c),
            Native.ptr(ly_c),
            ny,
            int(bool(normalize)),
            Native.ptr(out),
        )
        return out
