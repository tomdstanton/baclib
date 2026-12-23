r"""Typed zero-copy Rust `SIMD` wrappers (`NativeHash`) for 64-bit hashers, `BytesIndex`, `BloomFilter`, and `CountingBloomFilter`."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, BlRaggedView, Native
from baclib.types import Types


class BlU64IndexResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_u64_index_build`."""

    _fields_ = (
        ("n_entries", ctypes.c_size_t),
        ("keys", BlBuf),
        ("values", BlBuf),
        ("slots", BlBuf),
    )


class BlColorInternResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_color_sets_from_pairs` and `bl_color_sets_from_ragged`."""

    _fields_ = (
        ("num_colors", ctypes.c_size_t),
        ("n_classes", ctypes.c_size_t),
        ("item_color_ids", BlBuf),
        ("colors", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlColoredHashesResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_color_u64_ragged`."""

    _fields_ = (
        ("num_colors", ctypes.c_size_t),
        ("n_classes", ctypes.c_size_t),
        ("n_unique", ctypes.c_size_t),
        ("item_color_ids", BlBuf),
        ("unique_hashes", BlBuf),
        ("unique_color_ids", BlBuf),
        ("colors", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlEquivClassesResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_pseudoalign_quorum` and `bl_equiv_classes_merge`."""

    _fields_ = (
        ("num_colors", ctypes.c_size_t),
        ("n_classes", ctypes.c_size_t),
        ("n_queries", ctypes.c_size_t),
        ("n_mapped", ctypes.c_size_t),
        ("colors", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
        ("counts", BlBuf),
    )


@final
class NativeHash:
    r"""Static namespace wrapping `baclib-core` hashing, `BytesIndex`, `UInt64Index`, and blocked Bloom filter entry points."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    PAIR_MODE_INDEPENDENT: ClassVar[int] = 0
    PAIR_MODE_INTERSECT: ClassVar[int] = 1
    PAIR_MODE_POOL: ClassVar[int] = 2

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeHash is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, i64, u64, f64 = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_uint64,
            ctypes.c_double,
        )
        p_ci = ctypes.POINTER(BlColorInternResult)
        p_ch = ctypes.POINTER(BlColoredHashesResult)
        p_ec = ctypes.POINTER(BlEquivClassesResult)
        p_buf = ctypes.POINTER(BlBuf)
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
            ("bl_color_sets_from_pairs", [sz, vp, vp, sz, sz, p_ci], None),
            ("bl_color_sets_from_ragged", [BlRaggedView, sz, p_ci], None),
            ("bl_color_u64_ragged", [BlRaggedView, p_ch], None),
            ("bl_dedup_u64_u32", [vp, vp, sz, p_buf, p_buf], None),
            (
                "bl_pseudoalign_quorum",
                [BlRaggedView, vp, vp, sz, BlRaggedView, sz, f64, sz, sz, u8, vp, u8, p_ec],
                None,
            ),
            ("bl_equiv_classes_merge", [BlRaggedView, vp, sz, p_ec], None),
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

    # 5. Color-Set Interning, Hash Coloring, & Quorum Pseudoalignment --------------------------------------------------
    @classmethod
    def color_sets_from_pairs(
        cls,
        n_items: int,
        item_ids: Types.UInt32Array,
        colors: Types.Int32Array,
        min_num_colors: int,
    ) -> tuple[int, Types.UInt32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        it_c = np.ascontiguousarray(item_ids, dtype=np.uint32)
        cl_c = np.ascontiguousarray(colors, dtype=np.int32)
        res = BlColorInternResult()
        cls._lib().bl_color_sets_from_pairs(
            max(0, int(n_items)),
            Native.ptr(it_c),
            Native.ptr(cl_c),
            min(len(it_c), len(cl_c)),
            max(0, int(min_num_colors)),
            ctypes.byref(res),
        )
        return (
            int(res.num_colors),
            Native.take_array(res.item_color_ids, np.uint32),
            Native.take_array(res.colors, np.int32),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
        )

    @classmethod
    def color_sets_from_ragged(
        cls,
        colors: Types.Int32Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        min_num_colors: int,
    ) -> tuple[int, Types.UInt32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        c_c = np.ascontiguousarray(colors, dtype=np.int32)
        o_c = np.ascontiguousarray(offsets, dtype=np.int32)
        l_c = np.ascontiguousarray(lengths, dtype=np.int32)
        view = BlRaggedView(
            data=Native.ptr(c_c),
            data_len=len(c_c),
            offsets=Native.ptr(o_c),
            lengths=Native.ptr(l_c),
            n_records=len(o_c),
        )
        res = BlColorInternResult()
        cls._lib().bl_color_sets_from_ragged(view, max(0, int(min_num_colors)), ctypes.byref(res))
        return (
            int(res.num_colors),
            Native.take_array(res.item_color_ids, np.uint32),
            Native.take_array(res.colors, np.int32),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
        )

    @classmethod
    def color_u64_ragged(
        cls,
        hashes: Types.UInt64Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
    ) -> tuple[
        int,
        Types.UInt32Array,
        Types.UInt64Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        h_c = np.ascontiguousarray(hashes, dtype=np.uint64)
        o_c = np.ascontiguousarray(offsets, dtype=np.int32)
        l_c = np.ascontiguousarray(lengths, dtype=np.int32)
        view = BlRaggedView(
            data=Native.ptr(h_c),
            data_len=len(h_c),
            offsets=Native.ptr(o_c),
            lengths=Native.ptr(l_c),
            n_records=len(o_c),
        )
        res = BlColoredHashesResult()
        cls._lib().bl_color_u64_ragged(view, ctypes.byref(res))
        return (
            int(res.num_colors),
            Native.take_array(res.item_color_ids, np.uint32),
            Native.take_array(res.unique_hashes, np.uint64),
            Native.take_array(res.unique_color_ids, np.uint32),
            Native.take_array(res.colors, np.int32),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
        )

    @classmethod
    def dedup_u64_u32(
        cls,
        hashes: Types.UInt64Array,
        color_ids: Types.UInt32Array,
    ) -> tuple[Types.UInt64Array, Types.UInt32Array]:
        h_c = np.ascontiguousarray(hashes, dtype=np.uint64)
        c_c = np.ascontiguousarray(color_ids, dtype=np.uint32)
        n = min(len(h_c), len(c_c))
        if n == 0:
            return Types.EMPTY_U64, Types.EMPTY_U32
        out_h, out_c = BlBuf(), BlBuf()
        cls._lib().bl_dedup_u64_u32(Native.ptr(h_c), Native.ptr(c_c), n, ctypes.byref(out_h), ctypes.byref(out_c))
        return Native.take_array(out_h, np.uint64), Native.take_array(out_c, np.uint32)

    @classmethod
    def pseudoalign_quorum(
        cls,
        queries: Any,
        uniq_hashes: Types.UInt64Array,
        uniq_cids: Types.UInt32Array,
        color_sets: Any,
        min_fraction: float,
        min_hits: int,
        max_targets_per_seed: int,
        dedup_queries: bool,
        read_infos: Types.UInt32Array | None = None,
        pair_mode: int = 0,
    ) -> tuple[int, int, int, Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        uh_c = np.ascontiguousarray(uniq_hashes, dtype=np.uint64)
        uc_c = np.ascontiguousarray(uniq_cids, dtype=np.uint32)
        q_view = Native.ragged_view(queries, queries.hashes)
        cs_view = Native.ragged_view(color_sets, color_sets.colors)
        ri_c = (
            np.ascontiguousarray(read_infos, dtype=np.uint32)
            if (read_infos is not None and len(read_infos) == len(queries))
            else None
        )
        res = BlEquivClassesResult()
        cls._lib().bl_pseudoalign_quorum(
            q_view,
            Native.ptr(uh_c),
            Native.ptr(uc_c),
            min(len(uh_c), len(uc_c)),
            cs_view,
            int(color_sets.num_colors),
            float(min_fraction),
            max(1, int(min_hits)),
            max(0, int(max_targets_per_seed)),
            int(bool(dedup_queries)),
            Native.ptr(ri_c) if ri_c is not None else 0,
            int(pair_mode),
            ctypes.byref(res),
        )
        return (
            int(res.num_colors),
            int(res.n_queries),
            int(res.n_mapped),
            Native.take_array(res.colors, np.int32),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
            Native.take_array(res.counts, np.float64),
        )

    @classmethod
    def equiv_classes_merge(
        cls,
        colors: Types.Int32Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        counts: Types.Float64Array,
        min_num_colors: int,
    ) -> tuple[int, Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        c_c = np.ascontiguousarray(colors, dtype=np.int32)
        o_c = np.ascontiguousarray(offsets, dtype=np.int32)
        l_c = np.ascontiguousarray(lengths, dtype=np.int32)
        w_c = np.ascontiguousarray(counts, dtype=np.float64)
        view = BlRaggedView(
            data=Native.ptr(c_c),
            data_len=len(c_c),
            offsets=Native.ptr(o_c),
            lengths=Native.ptr(l_c),
            n_records=min(len(o_c), len(w_c)),
        )
        res = BlEquivClassesResult()
        cls._lib().bl_equiv_classes_merge(view, Native.ptr(w_c), max(0, int(min_num_colors)), ctypes.byref(res))
        return (
            int(res.num_colors),
            Native.take_array(res.colors, np.int32),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
            Native.take_array(res.counts, np.float64),
        )
