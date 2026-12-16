r"""Typed zero-copy Rust `SIMD` wrappers (`NativeHash`) for 64-bit hashers, `BytesIndex`, `BloomFilter`, and `CountingBloomFilter`."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, Native
from baclib.types import Types


class BlU64IndexResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_u64_index_build`."""

    _fields_ = (
        ("n_entries", ctypes.c_size_t),
        ("keys", BlBuf),
        ("values", BlBuf),
        ("slots", BlBuf),
    )


@final
class NativeHash:
    r"""Static namespace wrapping `baclib-core` hashing, `BytesIndex`, `UInt64Index`, and blocked Bloom filter entry points."""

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
            ("bl_bytes_index_build", [vp, sz, sz, u8, u8], BlBuf),
            ("bl_bytes_index_lookup_one", [vp, sz, sz, vp, sz, u8, vp, sz], i32),
            ("bl_bytes_index_lookup_batch", [vp, sz, sz, vp, sz, u8, vp, sz, sz, vp], None),
            ("bl_u64_index_build", [vp, vp, sz, ctypes.POINTER(BlU64IndexResult)], None),
            ("bl_u64_index_lookup_one", [vp, vp, sz, vp, sz, u64, i64], i64),
            ("bl_u64_index_lookup_batch", [vp, vp, sz, vp, sz, vp, sz, i64, vp], None),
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

    # 4. Open-Addressed `UInt64Index` ----------------------------------------------------------------------------------
    @classmethod
    def u64_index_build(
        cls,
        keys: Types.UInt64Array,
        values: Types.UInt32Array,
        out_cls: type[Any],
    ) -> Any:
        k_c = np.ascontiguousarray(keys, dtype=np.uint64)
        v_c = np.ascontiguousarray(values, dtype=np.uint32)
        res = BlU64IndexResult()
        cls._lib().bl_u64_index_build(Native.ptr(k_c), Native.ptr(v_c), min(len(k_c), len(v_c)), ctypes.byref(res))
        return Native.take_struct(res, out_cls)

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
