r"""Zero-copy C-ABI loader, PEP 688 `BlBuf` memory marshaler, and `soa` / `Intervals` / `Arrow` primitives (`Native`)."""

import ctypes
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Buffer, Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.types import Types


class BlBuf(ctypes.Structure):
    r"""C-ABI owned vector buffer `(ptr, len, cap, elem_size, elem_align)` returned by `baclib_simd`."""

    _fields_ = (
        ("ptr", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
        ("elem_size", ctypes.c_size_t),
        ("elem_align", ctypes.c_size_t),
    )


class BlSeqsView(ctypes.Structure):
    r"""Zero-copy C-ABI borrow over a `Seqs` Structure-of-Arrays container."""

    _fields_ = (
        ("seqs", ctypes.c_void_p),
        ("seqs_len", ctypes.c_size_t),
        ("offsets", ctypes.c_void_p),
        ("lengths", ctypes.c_void_p),
        ("n_seqs", ctypes.c_size_t),
    )


class BlCsrResult(ctypes.Structure):
    r"""C-ABI output struct for CSR matrix builders and SpGEMM / coarsening kernels."""

    _fields_ = (
        ("n_rows", ctypes.c_size_t),
        ("n_cols", ctypes.c_size_t),
        ("nnz", ctypes.c_size_t),
        ("indptr", BlBuf),
        ("indices", BlBuf),
        ("values", BlBuf),
    )


class BlPairsResult(ctypes.Structure):
    r"""C-ABI output struct for 2-array or 3-array index/value pair kernels."""

    _fields_ = (
        ("n_pairs", ctypes.c_size_t),
        ("first", BlBuf),
        ("second", BlBuf),
        ("values", BlBuf),
    )


class BlGreedyClustersResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_clusters_from_labels`, `bl_graphs_*`, and `bl_align_greedy_cluster`."""

    _fields_ = (
        ("n_clusters", ctypes.c_size_t),
        ("n_members", ctypes.c_size_t),
        ("representatives", BlBuf),
        ("members", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlIntervalPairsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_intervals_overlaps`."""

    _fields_ = (
        ("n_pairs", ctypes.c_size_t),
        ("idx_a", BlBuf),
        ("idx_b", BlBuf),
    )


class BlIntervalsMergeResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_intervals_merge`."""

    _fields_ = (
        ("n_intervals", ctypes.c_size_t),
        ("seq_ids", BlBuf),
        ("starts", BlBuf),
        ("ends", BlBuf),
        ("strands", BlBuf),
    )


@final
class _RustBufOwner(Buffer):
    r"""PEP 688 zero-copy `Buffer` view releasing a Rust `BlBuf` allocation upon garbage collection."""

    __slots__ = ("_buf", "_lib", "_nbytes", "_raw")

    def __init__(self, buf: BlBuf, lib: ctypes.CDLL, nbytes: int) -> None:
        self._buf: BlBuf | None = buf
        self._lib = lib
        self._nbytes = int(nbytes)
        self._raw = (ctypes.c_uint8 * self._nbytes).from_address(int(buf.ptr))

    def __len__(self) -> int:
        return self._nbytes

    def __buffer__(self, flags: int, /) -> memoryview:
        del flags
        return memoryview(self._raw)

    def __del__(self) -> None:
        buf = self._buf
        if buf is not None:
            self._buf = None
            self._lib.bl_free_buf(ctypes.byref(buf))


@final
class Native:
    r"""Static C-ABI loader, editable-checkout Cargo auto-builder, and zero-copy `soa` / `Intervals` / `Arrow` marshaler."""

    _lock: ClassVar[threading.Lock] = threading.Lock()
    _lib: ClassVar[ctypes.CDLL | None] = None
    _EMPTY_BY_DTYPE: ClassVar[dict[np.dtype[Any], np.ndarray[Any, Any]]] = {
        np.dtype(np.bool_): Types.EMPTY_BOOL,
        np.dtype(np.int8): Types.EMPTY_I8,
        np.dtype(np.uint8): Types.EMPTY_U8,
        np.dtype(np.int16): Types.EMPTY_I16,
        np.dtype(np.uint16): Types.EMPTY_U16,
        np.dtype(np.int32): Types.EMPTY_I32,
        np.dtype(np.uint32): Types.EMPTY_U32,
        np.dtype(np.int64): Types.EMPTY_I64,
        np.dtype(np.uint64): Types.EMPTY_U64,
        np.dtype(np.float32): Types.EMPTY_F32,
        np.dtype(np.float64): Types.EMPTY_F64,
    }

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("Native is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _lib_filenames() -> tuple[str, str]:
        match sys.platform:
            case "darwin":
                return "libbaclib_simd.dylib", "_baclib_simd.dylib"
            case "win32":
                return "baclib_simd.dll", "_baclib_simd.dll"
            case _:
                return "libbaclib_simd.so", "_baclib_simd.so"

    @staticmethod
    def _find_cargo() -> str:
        if found := shutil.which("cargo"):
            return found
        fallback = Path.home() / ".cargo" / "bin" / ("cargo.exe" if sys.platform == "win32" else "cargo")
        if fallback.is_file():
            return str(fallback)
        raise RuntimeError("`cargo` executable not found; install Rust (>= 1.85) to build baclib_simd.")

    @classmethod
    def _maybe_rebuild_dev_lib(cls, native_dir: Path, dst_lib: Path, built_name: str) -> None:
        if dst_lib.is_file() and os.environ.get("BACLIB_SKIP_REBUILD"):
            return
        repo_root = native_dir.parent.parent.parent
        rust_dir = repo_root / "rust"
        manifest = rust_dir / "Cargo.toml"
        src_dir = rust_dir / "src"
        if not manifest.is_file() or not src_dir.is_dir():
            return
        vendor_dir = rust_dir / "vendor"
        build_rs = rust_dir / "build.rs"
        watched = [manifest, *src_dir.rglob("*.rs")]
        if build_rs.is_file():
            watched.append(build_rs)
        if vendor_dir.is_dir():
            watched.extend(vendor_dir.rglob("*.c"))
            watched.extend(vendor_dir.rglob("*.h"))
        newest_src = max(p.stat().st_mtime for p in watched)
        if dst_lib.is_file() and dst_lib.stat().st_mtime >= newest_src:
            return
        cargo = cls._find_cargo()
        env = dict(os.environ)
        env["RUSTC_WRAPPER"] = ""
        env["PATH"] = f"{Path(cargo).parent}{os.pathsep}{env.get('PATH', '')}"
        try:
            subprocess.run(
                [cargo, "build", "--config", 'build.rustc-wrapper=""', "--release", "--manifest-path", str(manifest)],
                check=True,
                env=env,
            )
        except subprocess.CalledProcessError, OSError:
            if dst_lib.is_file():
                return
            raise
        tmp_dst = dst_lib.with_name(f"{dst_lib.name}.tmp.{os.getpid()}")
        shutil.copy2(rust_dir / "target" / "release" / built_name, tmp_dst)
        os.replace(tmp_dst, dst_lib)

    @staticmethod
    def bind_specs(
        lib: ctypes.CDLL,
        specs: Sequence[tuple[str, list[Any], Any]],
    ) -> ctypes.CDLL:
        r"""Bind `(symbol, argtypes, restype)` C-ABI declarations onto `lib`."""
        for fn_name, argtypes, restype in specs:
            fn = getattr(lib, fn_name)
            fn.argtypes = argtypes
            fn.restype = restype
        return lib

    @classmethod
    def bind_lazy(
        cls,
        owner: Any,
        specs_fn: Callable[[], Sequence[tuple[str, list[Any], Any]]],
    ) -> ctypes.CDLL:
        r"""Lazily bind `specs_fn()` once per `(owner, CDLL)` under `Native._lock`."""
        lib = cls.lib()
        if getattr(owner, "_bound_lib", None) is lib:
            return lib
        with cls._lock:
            if getattr(owner, "_bound_lib", None) is not lib:
                cls.bind_specs(lib, specs_fn())
                owner._bound_lib = lib
        return lib

    @classmethod
    def _bind_signatures(cls, lib: ctypes.CDLL) -> None:
        vp, sz, u8, i32, f64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_int32, ctypes.c_double
        p_buf = ctypes.POINTER(BlBuf)
        p_cl = ctypes.POINTER(BlGreedyClustersResult)

        specs: tuple[tuple[str, list[Any], Any], ...] = (
            ("bl_free_buf", [p_buf], None),
            ("bl_ragged_expand_offsets_u32", [vp, vp, sz, sz, vp], None),
            ("bl_ragged_expand_indices", [vp, sz, vp, vp, vp, sz, sz, vp], None),
            ("bl_ragged_gather_bytes", [vp, sz, sz, vp, sz, vp, vp, vp, sz, sz, vp], None),
            ("bl_bucket_by_u32", [vp, sz, sz, p_buf, p_buf], None),
            ("bl_ragged_reduce_f64", [vp, sz, sz, vp, vp, sz, i32, vp], None),
            ("bl_ragged_reduce_bwd_f64", [vp, vp, sz, sz, vp, vp, sz, i32, vp], None),
            ("bl_ragged_compress_bytes", [vp, sz, sz, vp, vp, sz, vp, sz, u8, p_buf, p_buf, p_buf], None),
            ("bl_arrow_pack_fixed_bytes", [vp, vp, sz, vp, sz, sz, vp], None),
            ("bl_arrow_unpack_fixed_bytes", [vp, sz, sz, u8, p_buf, p_buf, p_buf], None),
            ("bl_arrow_decode_binary_view", [vp, sz, vp, sz, p_buf, p_buf, p_buf], None),
            ("bl_radix_sort_u64", [vp, vp, vp, sz, u8, vp, vp, vp], None),
            ("bl_radix_sort_u64_i8", [vp, vp, vp, vp, sz, u8, u8, vp, vp, vp, vp], None),
            ("bl_find_sorted_ranges_u64", [vp, sz, vp, sz, vp, vp], None),
            ("bl_clusters_from_labels", [vp, sz, p_cl], None),
            ("bl_format_prefixed_ids", [vp, sz, sz, sz, sz, vp, sz], None),
            ("bl_format_f32_fixed", [vp, sz, sz, p_buf, p_buf, p_buf], None),
            (
                "bl_intervals_overlaps",
                [vp, vp, vp, vp, u8, sz, vp, vp, vp, vp, u8, sz, u8, ctypes.POINTER(BlIntervalPairsResult)],
                None,
            ),
            (
                "bl_intervals_merge",
                [vp, vp, vp, vp, u8, sz, i32, u8, ctypes.POINTER(BlIntervalsMergeResult)],
                None,
            ),
            (
                "bl_intervals_ragged_stats",
                [sz, vp, u8, vp, vp, vp, sz, vp, vp, sz, f64, vp, vp, vp],
                None,
            ),
            (
                "bl_intervals_select_non_overlapping",
                [vp, vp, vp, vp, u8, vp, sz, i32, u8, p_buf],
                None,
            ),
        )
        cls.bind_specs(lib, specs)

    @classmethod
    def lib(cls) -> ctypes.CDLL:
        r"""Return the singleton `ctypes.CDLL` handle, compiling in dev checkouts if `.rs` sources changed."""
        if (loaded := cls._lib) is not None:
            return loaded
        with cls._lock:
            if (loaded := cls._lib) is not None:
                return loaded
            native_dir = Path(__file__).resolve().parent
            built_name, dst_name = cls._lib_filenames()
            dst_lib = native_dir / dst_name
            cls._maybe_rebuild_dev_lib(native_dir, dst_lib, built_name)
            if not dst_lib.is_file():
                raise FileNotFoundError(f"Missing native SIMD library at {dst_lib}")
            loaded = ctypes.CDLL(str(dst_lib))
            cls._bind_signatures(loaded)
            cls._lib = loaded
            return loaded

    @staticmethod
    def ptr(arr: np.ndarray[Any, Any]) -> int:
        r"""Return the raw memory address (`0` for empty arrays) of a contiguous NumPy array."""
        return int(arr.ctypes.data) if arr.size > 0 else 0

    @staticmethod
    def empty_seqs_view() -> BlSeqsView:
        r"""Return an empty `BlSeqsView` borrow descriptor."""
        return BlSeqsView(seqs=0, seqs_len=0, offsets=0, lengths=0, n_seqs=0)

    @classmethod
    def seqs_view(cls, seqs: Any) -> BlSeqsView:
        r"""Construct a zero-copy `BlSeqsView` descriptor over a `Seqs` batch."""
        if seqs is None:
            return cls.empty_seqs_view()
        return BlSeqsView(
            seqs=cls.ptr(seqs.seqs),
            seqs_len=len(seqs.seqs),
            offsets=cls.ptr(seqs.offsets),
            lengths=cls.ptr(seqs.lengths),
            n_seqs=len(seqs.offsets),
        )

    @classmethod
    def take_array(cls, buf: BlBuf, dtype: Any) -> np.ndarray[Any, Any]:
        r"""Adopt an owned `BlBuf` as a zero-copy read-only `np.ndarray` tied to Python GC."""
        dt = np.dtype(dtype)
        lib = cls.lib()
        n = int(buf.len)
        if n == 0 or not buf.ptr:
            if buf.ptr:
                lib.bl_free_buf(ctypes.byref(buf))
            if (cached := cls._EMPTY_BY_DTYPE.get(dt)) is not None:
                return cached
            out = np.empty(0, dtype=dt)
            out.flags.writeable = False
            return out
        owner = _RustBufOwner(buf, lib, n * dt.itemsize)
        arr = np.frombuffer(owner, dtype=dt, count=n)
        arr.flags.writeable = False
        return arr

    @classmethod
    def take_buffer(cls, buf: BlBuf) -> Buffer:
        r"""Adopt an owned `BlBuf` of `u8` as a zero-copy PEP 688 `Buffer` without copying into Python `bytes`."""
        lib = cls.lib()
        n = int(buf.len) * max(int(buf.elem_size), 1)
        if n == 0 or not buf.ptr:
            if buf.ptr:
                lib.bl_free_buf(ctypes.byref(buf))
            return b""
        return _RustBufOwner(buf, lib, n)

    @classmethod
    def take_bytes(cls, buf: BlBuf) -> bytes:
        r"""Copy an owned `BlBuf` of `u8` into Python `bytes` and immediately release the Rust buffer."""
        lib = cls.lib()
        n = int(buf.len)
        if n == 0 or not buf.ptr:
            if buf.ptr:
                lib.bl_free_buf(ctypes.byref(buf))
            return b""
        try:
            return ctypes.string_at(int(buf.ptr), n)
        finally:
            lib.bl_free_buf(ctypes.byref(buf))

    @classmethod
    def take_csr(
        cls,
        res: BlCsrResult,
        idx_dtype: Any = np.int32,
        val_dtype: Any = np.float64,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        r"""Drain a `BlCsrResult` into `(indptr, indices, values)` arrays."""
        return (
            cls.take_array(res.indptr, idx_dtype),
            cls.take_array(res.indices, idx_dtype),
            cls.take_array(res.values, val_dtype),
        )

    @classmethod
    def take_clusters(
        cls,
        res: BlGreedyClustersResult,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        r"""Drain a `BlGreedyClustersResult` into `(representatives, members, offsets, lengths)` arrays."""
        return (
            cls.take_array(res.representatives, np.int32),
            cls.take_array(res.members, np.int32),
            cls.take_array(res.offsets, np.int32),
            cls.take_array(res.lengths, np.int32),
        )

    @classmethod
    def take_pairs(
        cls,
        res: BlPairsResult,
        idx_dtype: Any = np.uint32,
        val_dtype: Any = np.float64,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        r"""Drain a `BlPairsResult` into `(first, second, values)` arrays without leaking unused buffers."""
        return (
            cls.take_array(res.first, idx_dtype),
            cls.take_array(res.second, idx_dtype),
            cls.take_array(res.values, val_dtype),
        )

    @classmethod
    def clusters_from_labels(
        cls,
        labels: Types.Int32Array,
        n_items: int | None = None,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        r"""Group a 1D `int32` label vector into `(representatives, members, offsets, lengths)` in $O(N)$."""
        l_c = np.ascontiguousarray(labels, dtype=np.int32).ravel()
        n = len(l_c) if n_items is None else min(max(0, int(n_items)), len(l_c))
        if n == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32
        res = BlGreedyClustersResult()
        cls.lib().bl_clusters_from_labels(cls.ptr(l_c), n, ctypes.byref(res))
        return cls.take_clusters(res)

    @classmethod
    def format_prefixed_ids(
        cls,
        prefix: bytes,
        n: int,
        *,
        pad_width: int = 5,
        start: int = 1,
    ) -> Types.BytesArray:
        r"""Format `n` fixed-stride `|S{stride}` IDs `<prefix><0-padded index>` starting at `start` in parallel."""
        count = max(0, int(n))
        if count == 0:
            return Types.EMPTY_BYTES
        start_idx = max(0, int(start))
        pw = max(0, int(pad_width))
        max_digits = max(pw, len(str(start_idx + count - 1)))
        p_arr = np.frombuffer(prefix, dtype=np.uint8)
        stride = max(1, len(p_arr) + max_digits)
        out = np.empty(count, dtype=f"|S{stride}")
        cls.lib().bl_format_prefixed_ids(
            cls.ptr(p_arr),
            len(p_arr),
            count,
            pw,
            start_idx,
            cls.ptr(out.view(np.uint8)),
            stride,
        )
        return out

    @classmethod
    def format_f32_fixed(
        cls,
        vals: Types.Float32Array,
        decimals: int = 2,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        r"""Format 1D `float32` scalars to fixed decimal ASCII `(data, offsets, lengths)` buffers in parallel."""
        v_c = np.ascontiguousarray(vals, dtype=np.float32).ravel()
        n = len(v_c)
        if n == 0:
            return Types.EMPTY_U8, Types.EMPTY_I32, Types.EMPTY_I32
        d_buf, o_buf, l_buf = BlBuf(), BlBuf(), BlBuf()
        cls.lib().bl_format_f32_fixed(
            cls.ptr(v_c),
            n,
            max(0, int(decimals)),
            ctypes.byref(d_buf),
            ctypes.byref(o_buf),
            ctypes.byref(l_buf),
        )
        return cls.take_array(d_buf, np.uint8), cls.take_array(o_buf, np.int32), cls.take_array(l_buf, np.int32)

    # 1. Parallel Radix Sort & Sorted Range Queries --------------------------------------------------------------------
    @classmethod
    def radix_sort_u64(
        cls,
        keys: Types.UInt64Array,
        vals1: Types.UInt32Array,
        vals2: Types.UInt32Array,
    ) -> tuple[Types.UInt64Array, Types.UInt32Array, Types.UInt32Array]:
        r"""Parallel 8-pass LSD radix sort over `uint64` keys and up to two `uint32` satellite arrays."""
        n = len(keys)
        if n == 0:
            return Types.EMPTY_U64, Types.EMPTY_U32, Types.EMPTY_U32
        k_c = np.ascontiguousarray(keys, dtype=np.uint64)
        v1_c = np.ascontiguousarray(vals1, dtype=np.uint32)
        has_v2 = len(vals2) == n
        v2_c = np.ascontiguousarray(vals2, dtype=np.uint32) if has_v2 else Types.EMPTY_U32
        out_k, out_1 = np.empty(n, dtype=np.uint64), np.empty(n, dtype=np.uint32)
        out_2 = np.empty(n, dtype=np.uint32) if has_v2 else Types.EMPTY_U32
        cls.lib().bl_radix_sort_u64(
            cls.ptr(k_c), cls.ptr(v1_c), cls.ptr(v2_c), n, int(has_v2), cls.ptr(out_k), cls.ptr(out_1), cls.ptr(out_2)
        )
        return out_k, out_1, out_2

    @classmethod
    def radix_sort_u64_i8(
        cls,
        keys: Types.UInt64Array,
        vals1: Types.UInt32Array,
        vals2: Types.UInt32Array,
        vals3: Types.Int8Array,
    ) -> tuple[Types.UInt64Array, Types.UInt32Array, Types.UInt32Array, Types.Int8Array]:
        r"""Parallel 8-pass LSD radix sort over `uint64` keys, two `uint32` arrays, and an `int8` strand array."""
        n = len(keys)
        if n == 0:
            return Types.EMPTY_U64, Types.EMPTY_U32, Types.EMPTY_U32, Types.EMPTY_I8
        k_c = np.ascontiguousarray(keys, dtype=np.uint64)
        v1_c, v2_c = np.ascontiguousarray(vals1, dtype=np.uint32), np.ascontiguousarray(vals2, dtype=np.uint32)
        v3_c = np.ascontiguousarray(vals3, dtype=np.int8)
        out_k, out_1 = np.empty(n, dtype=np.uint64), np.empty(n, dtype=np.uint32)
        out_2, out_3 = np.empty(n, dtype=np.uint32), np.empty(n, dtype=np.int8)
        cls.lib().bl_radix_sort_u64_i8(
            cls.ptr(k_c),
            cls.ptr(v1_c),
            cls.ptr(v2_c),
            cls.ptr(v3_c),
            n,
            1,
            1,
            cls.ptr(out_k),
            cls.ptr(out_1),
            cls.ptr(out_2),
            cls.ptr(out_3),
        )
        return out_k, out_1, out_2, out_3

    @classmethod
    def find_sorted_ranges_u64(
        cls,
        queries: Types.UInt64Array,
        sorted_targets: Types.UInt64Array,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        r"""Parallel binary search for `[start, end)` equal-key spans in `sorted_targets`."""
        n_q = len(queries)
        if n_q == 0:
            return Types.EMPTY_U32, Types.EMPTY_U32
        q_c = np.ascontiguousarray(queries, dtype=np.uint64)
        t_c = np.ascontiguousarray(sorted_targets, dtype=np.uint64)
        starts, ends = np.empty(n_q, dtype=np.uint32), np.empty(n_q, dtype=np.uint32)
        cls.lib().bl_find_sorted_ranges_u64(cls.ptr(q_c), n_q, cls.ptr(t_c), len(t_c), cls.ptr(starts), cls.ptr(ends))
        return starts, ends

    # 2. Generic `RaggedBatch` Gather, Bucketing, Compression, & Segmented Readouts ------------------------------------
    @classmethod
    def ragged_expand_offsets_u32(
        cls,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
    ) -> Types.UInt32Array:
        r"""Expand per-record `(offsets, lengths)` into a flat `uint32` record-index array."""
        n_recs = len(offsets)
        if n_recs == 0:
            return Types.EMPTY_U32
        offs_c = np.ascontiguousarray(offsets, dtype=np.int32)
        lens_c = np.ascontiguousarray(lengths, dtype=np.int32)
        total = int(offs_c[n_recs - 1]) + int(lens_c[n_recs - 1]) - int(offs_c[0])
        if total <= 0:
            return Types.EMPTY_U32
        out = np.empty(total, dtype=np.uint32)
        cls.lib().bl_ragged_expand_offsets_u32(cls.ptr(offs_c), cls.ptr(lens_c), n_recs, total, cls.ptr(out))
        return out

    @classmethod
    def ragged_expand_indices(
        cls,
        offsets: Types.Int32Array,
        new_offsets: Types.Int32Array,
        new_lengths: Types.Int32Array,
        indices: Types.Int32Array,
        total_len: int,
    ) -> Types.Int32Array:
        r"""Expand selected record indices and their `(offset, length)` spans into flat element indices."""
        if total_len <= 0 or len(indices) == 0:
            return Types.EMPTY_I32
        offs_c = np.ascontiguousarray(offsets, dtype=np.int32)
        no_c = np.ascontiguousarray(new_offsets, dtype=np.int32)
        nl_c = np.ascontiguousarray(new_lengths, dtype=np.int32)
        idx_c = np.ascontiguousarray(indices, dtype=np.int32)
        out = np.empty(total_len, dtype=np.int32)
        cls.lib().bl_ragged_expand_indices(
            cls.ptr(offs_c),
            len(offs_c),
            cls.ptr(no_c),
            cls.ptr(nl_c),
            cls.ptr(idx_c),
            len(idx_c),
            total_len,
            cls.ptr(out),
        )
        return out

    @classmethod
    def ragged_gather(
        cls,
        data: np.ndarray[Any, Any],
        offsets: Types.Int32Array,
        new_offsets: Types.Int32Array,
        new_lengths: Types.Int32Array,
        indices: Types.Int32Array,
        total_len: int,
    ) -> np.ndarray[Any, Any]:
        r"""Gather and compact 1D or 2D ragged slices for any fixed-size NumPy dtype in parallel."""
        out_shape = (total_len, *data.shape[1:])
        out = np.empty(out_shape, dtype=data.dtype)
        if total_len <= 0 or len(indices) == 0 or data.size == 0:
            return out
        src_c = np.ascontiguousarray(data)
        trailing = int(np.prod(src_c.shape[1:])) if src_c.ndim > 1 else 1
        elem_bytes = int(src_c.dtype.itemsize) * trailing
        if elem_bytes == 0:
            return out
        offs_c = np.ascontiguousarray(offsets, dtype=np.int32)
        no_c = np.ascontiguousarray(new_offsets, dtype=np.int32)
        nl_c = np.ascontiguousarray(new_lengths, dtype=np.int32)
        idx_c = np.ascontiguousarray(indices, dtype=np.int32)
        cls.lib().bl_ragged_gather_bytes(
            cls.ptr(src_c),
            int(src_c.shape[0]),
            elem_bytes,
            cls.ptr(offs_c),
            len(offs_c),
            cls.ptr(no_c),
            cls.ptr(nl_c),
            cls.ptr(idx_c),
            len(idx_c),
            total_len,
            cls.ptr(out),
        )
        return out

    @classmethod
    def bucket_by_u32(
        cls,
        keys: Types.UInt32Array,
        n_buckets: int,
    ) -> tuple[Types.Int32Array, Types.UInt32Array]:
        r"""Group `uint32` bucket keys in `[0, n_buckets)` into `(indptr, order)` in $O(N + K)$."""
        nb = max(int(n_buckets), 0)
        if nb == 0 or len(keys) == 0:
            ip = Types.ZERO_INDPTR_I32 if nb == 0 else np.zeros(nb + 1, dtype=np.int32)
            return ip, Types.EMPTY_U32
        k_c = np.ascontiguousarray(keys, dtype=np.uint32).ravel()
        ip_buf, ord_buf = BlBuf(), BlBuf()
        cls.lib().bl_bucket_by_u32(cls.ptr(k_c), len(k_c), nb, ctypes.byref(ip_buf), ctypes.byref(ord_buf))
        return cls.take_array(ip_buf, np.int32), cls.take_array(ord_buf, np.uint32)

    @classmethod
    def ragged_reduce_f64(
        cls,
        values: Types.Float64Array[int, int],
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        mode_id: int,
    ) -> Types.Float64Array[int, int]:
        r"""Segmented 2D `f64` readout (`0=MEAN`, `1=SUM`, `2=MAX`, `3=MIN`) across `(offsets, lengths)`."""
        n_items = len(offsets)
        dim = int(values.shape[1]) if values.ndim == 2 else 0
        out = np.zeros((n_items, dim), dtype=np.float64)
        if n_items == 0 or dim == 0 or values.shape[0] == 0:
            return out
        v_c = np.ascontiguousarray(values, dtype=np.float64)
        o_c = np.ascontiguousarray(offsets, dtype=np.int32)
        l_c = np.ascontiguousarray(lengths, dtype=np.int32)
        cls.lib().bl_ragged_reduce_f64(
            cls.ptr(v_c), v_c.shape[0], dim, cls.ptr(o_c), cls.ptr(l_c), n_items, int(mode_id), cls.ptr(out)
        )
        return out

    @classmethod
    def ragged_reduce_bwd_f64(
        cls,
        values: Types.Float64Array[int, int],
        grad_out: Types.Float64Array[int, int],
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        mode_id: int,
    ) -> Types.Float64Array[int, int]:
        r"""Backward pass for `ragged_reduce_f64`."""
        total_rows = int(values.shape[0])
        dim = int(values.shape[1]) if values.ndim == 2 else 0
        grad_in = np.zeros((total_rows, dim), dtype=np.float64)
        if total_rows == 0 or dim == 0 or len(offsets) == 0:
            return grad_in
        v_c = np.ascontiguousarray(values, dtype=np.float64)
        go_c = np.ascontiguousarray(grad_out, dtype=np.float64)
        o_c = np.ascontiguousarray(offsets, dtype=np.int32)
        l_c = np.ascontiguousarray(lengths, dtype=np.int32)
        cls.lib().bl_ragged_reduce_bwd_f64(
            cls.ptr(v_c),
            cls.ptr(go_c),
            total_rows,
            dim,
            cls.ptr(o_c),
            cls.ptr(l_c),
            len(o_c),
            int(mode_id),
            cls.ptr(grad_in),
        )
        return grad_in

    @classmethod
    def ragged_compress(
        cls,
        data: np.ndarray[Any, Any],
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        mask: Types.BoolArray,
        *,
        compact_mask: bool = True,
    ) -> tuple[np.ndarray[Any, Any], Types.Int32Array, Types.Int32Array]:
        r"""Filter ragged elements by boolean `mask` in 1 pass, returning `(new_data, new_offsets, new_lengths)`."""
        n_items = len(offsets)
        trailing = data.shape[1:]
        if n_items == 0:
            return np.empty((0, *trailing), dtype=data.dtype), Types.EMPTY_I32, Types.EMPTY_I32
        src_c = np.ascontiguousarray(data)
        trail_elems = int(np.prod(trailing)) if src_c.ndim > 1 else 1
        elem_bytes = int(src_c.dtype.itemsize) * trail_elems
        offs_c = np.ascontiguousarray(offsets, dtype=np.int32)
        lens_c = np.ascontiguousarray(lengths, dtype=np.int32)
        mask_u8 = np.ascontiguousarray(mask, dtype=np.uint8).ravel()
        d_buf, o_buf, l_buf = BlBuf(), BlBuf(), BlBuf()
        cls.lib().bl_ragged_compress_bytes(
            cls.ptr(src_c),
            int(src_c.shape[0]),
            elem_bytes,
            cls.ptr(offs_c),
            cls.ptr(lens_c),
            n_items,
            cls.ptr(mask_u8),
            len(mask_u8),
            int(bool(compact_mask)),
            ctypes.byref(d_buf),
            ctypes.byref(o_buf),
            ctypes.byref(l_buf),
        )
        new_offs = cls.take_array(o_buf, np.int32)
        new_lens = cls.take_array(l_buf, np.int32)
        raw_u8 = cls.take_array(d_buf, np.uint8)
        kept = int(new_offs[-1] + new_lens[-1]) if len(new_offs) > 0 else 0
        out_arr = raw_u8.view(src_c.dtype).reshape((kept, *trailing))
        return out_arr, new_offs, new_lens

    # 3. `Arrow` Fixed-Width & `BinaryView` Codecs ---------------------------------------------------------------------
    @classmethod
    def arrow_pack_fixed_bytes(
        cls,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        data: Types.UInt8Array,
        width: int,
    ) -> Types.UInt8Array[int, int]:
        r"""Pack variable-length byte slices `(offsets, lengths, data)` into a `(n, width)` `uint8` matrix in one pass."""
        n = len(offsets)
        if n == 0 or width <= 0:
            return np.zeros((n, max(width, 0)), dtype=np.uint8)
        if len(data) == 0:
            return np.zeros((n, width), dtype=np.uint8)
        out = np.empty((n, width), dtype=np.uint8)
        offs_c = np.ascontiguousarray(offsets, dtype=np.int32)
        lens_c = np.ascontiguousarray(lengths, dtype=np.int32)
        data_c = np.ascontiguousarray(data, dtype=np.uint8)
        cls.lib().bl_arrow_pack_fixed_bytes(
            cls.ptr(offs_c),
            cls.ptr(lens_c),
            n,
            cls.ptr(data_c),
            len(data_c),
            width,
            cls.ptr(out),
        )
        return out

    @classmethod
    def arrow_unpack_fixed_bytes(
        cls,
        arr: Types.BytesArray,
        *,
        strip: bool = False,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt8Array]:
        r"""Unpack a 1D `|S{width}` `BytesArray` into `(offsets, lengths, data)` with SIMD NUL/whitespace trimming."""
        n = len(arr)
        if n == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_U8
        arr_c = np.ascontiguousarray(arr)
        width = int(arr_c.dtype.itemsize)
        raw_u8 = arr_c.view(np.uint8) if width > 0 else Types.EMPTY_U8
        o_buf, l_buf, d_buf = BlBuf(), BlBuf(), BlBuf()
        cls.lib().bl_arrow_unpack_fixed_bytes(
            cls.ptr(raw_u8),
            n,
            width,
            int(bool(strip)),
            ctypes.byref(o_buf),
            ctypes.byref(l_buf),
            ctypes.byref(d_buf),
        )
        return cls.take_array(o_buf, np.int32), cls.take_array(l_buf, np.int32), cls.take_array(d_buf, np.uint8)

    @classmethod
    def arrow_decode_binary_view(
        cls,
        views_addr: int,
        n_rows: int,
        buf_ptrs: Types.UInt64Array,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt8Array]:
        r"""Decode Arrow 1.4 `BinaryView` / `Utf8View` 16-byte descriptors + variadic data buffers in parallel."""
        if n_rows <= 0 or not views_addr:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_U8
        ptrs_c = np.ascontiguousarray(buf_ptrs, dtype=np.uintp)
        o_buf, l_buf, d_buf = BlBuf(), BlBuf(), BlBuf()
        cls.lib().bl_arrow_decode_binary_view(
            int(views_addr),
            int(n_rows),
            cls.ptr(ptrs_c),
            len(ptrs_c),
            ctypes.byref(o_buf),
            ctypes.byref(l_buf),
            ctypes.byref(d_buf),
        )
        return cls.take_array(o_buf, np.int32), cls.take_array(l_buf, np.int32), cls.take_array(d_buf, np.uint8)

    # 4. Multi-Contig `Intervals` Spatial Tree, Window Reductions, & Exact Weighted Scheduling ------------------------
    @classmethod
    def intervals_overlaps(
        cls,
        starts_a: Types.Int32Array,
        ends_a: Types.Int32Array,
        strands_a: Types.Int8Array,
        seq_ids_a: Types.Int32Array | None,
        starts_b: Types.Int32Array,
        ends_b: Types.Int32Array,
        strands_b: Types.Int8Array,
        seq_ids_b: Types.Int32Array | None,
        strand_aware: bool,
    ) -> tuple[Types.Int32Array, Types.Int32Array]:
        has_a = seq_ids_a is not None
        has_b = seq_ids_b is not None
        ca = np.ascontiguousarray(seq_ids_a, dtype=np.int32) if has_a else Types.EMPTY_I32
        cb = np.ascontiguousarray(seq_ids_b, dtype=np.int32) if has_b else Types.EMPTY_I32
        sa_c = np.ascontiguousarray(starts_a, dtype=np.int32)
        ea_c = np.ascontiguousarray(ends_a, dtype=np.int32)
        sta_c = np.ascontiguousarray(strands_a, dtype=np.int8)
        sb_c = np.ascontiguousarray(starts_b, dtype=np.int32)
        eb_c = np.ascontiguousarray(ends_b, dtype=np.int32)
        stb_c = np.ascontiguousarray(strands_b, dtype=np.int8)
        res = BlIntervalPairsResult()
        cls.lib().bl_intervals_overlaps(
            cls.ptr(sa_c),
            cls.ptr(ea_c),
            cls.ptr(sta_c),
            cls.ptr(ca) if has_a else 0,
            int(has_a),
            len(sa_c),
            cls.ptr(sb_c),
            cls.ptr(eb_c),
            cls.ptr(stb_c),
            cls.ptr(cb) if has_b else 0,
            int(has_b),
            len(sb_c),
            int(bool(strand_aware)),
            ctypes.byref(res),
        )
        return cls.take_array(res.idx_a, np.int32), cls.take_array(res.idx_b, np.int32)

    @classmethod
    def intervals_merge(
        cls,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        strands: Types.Int8Array,
        seq_ids: Types.Int32Array | None,
        max_gap: int,
        strand_aware: bool,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int8Array]:
        has_c = seq_ids is not None
        cc = np.ascontiguousarray(seq_ids, dtype=np.int32) if has_c else Types.EMPTY_I32
        s_c = np.ascontiguousarray(starts, dtype=np.int32)
        e_c = np.ascontiguousarray(ends, dtype=np.int32)
        st_c = np.ascontiguousarray(strands, dtype=np.int8)
        res = BlIntervalsMergeResult()
        cls.lib().bl_intervals_merge(
            cls.ptr(s_c),
            cls.ptr(e_c),
            cls.ptr(st_c),
            cls.ptr(cc) if has_c else 0,
            int(has_c),
            len(s_c),
            int(max_gap),
            int(bool(strand_aware)),
            ctypes.byref(res),
        )
        return (
            cls.take_array(res.seq_ids, np.int32),
            cls.take_array(res.starts, np.int32),
            cls.take_array(res.ends, np.int32),
            cls.take_array(res.strands, np.int8),
        )

    @classmethod
    def intervals_ragged_stats(
        cls,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        seq_ids: Types.Int32Array | None,
        values: Types.Float64Array,
        tgt_offsets: Types.Int32Array,
        tgt_lengths: Types.Int32Array,
        min_value: float,
    ) -> tuple[Types.Float64Array, Types.Float64Array, Types.Float64Array]:
        n = len(starts)
        means = np.zeros(n, dtype=np.float64)
        breadths = np.zeros(n, dtype=np.float64)
        mins = np.zeros(n, dtype=np.float64)
        if n == 0 or len(values) == 0 or len(tgt_offsets) == 0:
            return means, breadths, mins
        has_c = seq_ids is not None
        cc = np.ascontiguousarray(seq_ids, dtype=np.int32) if has_c else Types.EMPTY_I32
        s_c = np.ascontiguousarray(starts, dtype=np.int32)
        e_c = np.ascontiguousarray(ends, dtype=np.int32)
        v_c = np.ascontiguousarray(values, dtype=np.float64).ravel()
        to_c = np.ascontiguousarray(tgt_offsets, dtype=np.int32)
        tl_c = np.ascontiguousarray(tgt_lengths, dtype=np.int32)
        cls.lib().bl_intervals_ragged_stats(
            n,
            cls.ptr(cc) if has_c else 0,
            int(has_c),
            cls.ptr(s_c),
            cls.ptr(e_c),
            cls.ptr(v_c),
            len(v_c),
            cls.ptr(to_c),
            cls.ptr(tl_c),
            len(to_c),
            float(min_value),
            cls.ptr(means),
            cls.ptr(breadths),
            cls.ptr(mins),
        )
        return means, breadths, mins

    @classmethod
    def intervals_select_non_overlapping(
        cls,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        strands: Types.Int8Array,
        seq_ids: Types.Int32Array | None,
        scores: Types.Float64Array,
        max_overlap: int,
        strand_aware: bool,
    ) -> Types.Int32Array:
        n = len(starts)
        if n == 0:
            return Types.EMPTY_I32
        has_c = seq_ids is not None
        cc = np.ascontiguousarray(seq_ids, dtype=np.int32) if has_c else Types.EMPTY_I32
        s_c = np.ascontiguousarray(starts, dtype=np.int32)
        e_c = np.ascontiguousarray(ends, dtype=np.int32)
        st_c = np.ascontiguousarray(strands, dtype=np.int8)
        sc_c = np.ascontiguousarray(scores, dtype=np.float64).ravel()
        idx_buf = BlBuf()
        cls.lib().bl_intervals_select_non_overlapping(
            cls.ptr(s_c),
            cls.ptr(e_c),
            cls.ptr(st_c),
            cls.ptr(cc) if has_c else 0,
            int(has_c),
            cls.ptr(sc_c),
            n,
            max(0, int(max_overlap)),
            int(bool(strand_aware)),
            ctypes.byref(idx_buf),
        )
        return cls.take_array(idx_buf, np.int32)
