r"""Typed zero-copy Rust/C FFI bindings (`NativeZstd`) for `zeekstd` Seekable Zstandard and streaming `.npy(.zst)`."""

import ctypes
import weakref
from collections.abc import Buffer
from pathlib import Path
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, Native
from baclib.types import Types


@final
class ZstdEncoderHandle:
    r"""RAII owner for a streaming `zeekstd` `ZstdEncoderHandle` in `baclib-core`."""

    __slots__ = ("ptr", "_finalizer", "__weakref__")

    def __init__(self, ptr: int) -> None:
        self.ptr: int = int(ptr)
        self._finalizer = weakref.finalize(self, NativeZstd._encoder_free_raw, self.ptr) if self.ptr else None

    def close_raw(self) -> None:
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        self.ptr = 0


@final
class ZstdReaderHandle:
    r"""RAII owner for a random-access `zeekstd` `ZstdReaderHandle` in `baclib-core`."""

    __slots__ = ("ptr", "n_frames", "uncomp_size", "_finalizer", "__weakref__")

    def __init__(self, ptr: int, n_frames: int, uncomp_size: int) -> None:
        self.ptr: int = int(ptr)
        self.n_frames: int = int(n_frames)
        self.uncomp_size: int = int(uncomp_size)
        self._finalizer = weakref.finalize(self, NativeZstd._reader_free_raw, self.ptr) if self.ptr else None

    def close_raw(self) -> None:
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        self.ptr = 0


@final
class NpyWriterHandle:
    r"""RAII owner for a single-pass streaming `.npy(.zst)` `NpyWriterHandle` in `baclib-core`."""

    __slots__ = ("ptr", "_finalizer", "__weakref__")

    def __init__(self, ptr: int) -> None:
        self.ptr: int = int(ptr)
        self._finalizer = weakref.finalize(self, NativeZstd._npy_writer_free_raw, self.ptr) if self.ptr else None

    def close_raw(self) -> None:
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        self.ptr = 0


@final
class NpyReaderHandle:
    r"""RAII owner for a random-access `.npy(.zst)` `NpyReaderHandle` in `baclib-core`."""

    __slots__ = (
        "ptr",
        "n_rows",
        "elem_size",
        "row_stride",
        "is_compressed",
        "descr",
        "inner_shape",
        "_finalizer",
        "__weakref__",
    )

    def __init__(
        self,
        ptr: int,
        n_rows: int,
        elem_size: int,
        row_stride: int,
        is_compressed: bool,
        descr: str,
        inner_shape: tuple[int, ...],
    ) -> None:
        self.ptr: int = int(ptr)
        self.n_rows: int = int(n_rows)
        self.elem_size: int = int(elem_size)
        self.row_stride: int = int(row_stride)
        self.is_compressed: bool = bool(is_compressed)
        self.descr: str = descr
        self.inner_shape: tuple[int, ...] = inner_shape
        self._finalizer = weakref.finalize(self, NativeZstd._npy_reader_free_raw, self.ptr) if self.ptr else None

    def close_raw(self) -> None:
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        self.ptr = 0


@final
class NativeZstd:
    r"""Static FFI namespace wrapping `zeekstd` Seekable Zstandard and `.npy(.zst)` kernels in `baclib-core`."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeZstd is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, u32, u64 = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint64,
        )
        p_buf = ctypes.POINTER(BlBuf)
        p_sz = ctypes.POINTER(sz)
        p_u8 = ctypes.POINTER(u8)
        p_u32 = ctypes.POINTER(u32)
        p_u64 = ctypes.POINTER(u64)
        return (
            ("bl_zstd_compress_seekable", [vp, sz, i32, u32, p_buf], u8),
            ("bl_zstd_decompress_bytes", [vp, sz, p_buf], u8),
            ("bl_zstd_decompress_file", [vp, sz, p_buf], u8),
            ("bl_zstd_encoder_open_path", [vp, sz, i32, u32], vp),
            ("bl_zstd_encoder_open_mem", [i32, u32], vp),
            ("bl_zstd_encoder_write", [vp, vp, sz, p_buf], u8),
            ("bl_zstd_encoder_flush_frame", [vp, p_buf], u8),
            ("bl_zstd_encoder_finish", [vp, p_buf], u8),
            ("bl_zstd_encoder_free", [vp], None),
            ("bl_zstd_reader_open_path", [vp, sz, p_u32, p_u64, p_u64], vp),
            ("bl_zstd_reader_open_bytes", [vp, sz, p_u32, p_u64, p_u64], vp),
            ("bl_zstd_reader_read_at", [vp, u64, vp, sz, p_sz], u8),
            ("bl_zstd_reader_gather_ranges", [vp, vp, vp, sz, p_buf], u8),
            ("bl_zstd_reader_read_all", [vp, p_buf], u8),
            ("bl_zstd_reader_free", [vp], None),
            ("bl_npy_writer_open", [vp, sz, vp, sz, vp, sz, sz, u8, i32, u32], vp),
            ("bl_npy_writer_append", [vp, vp, sz, u64], u8),
            ("bl_npy_writer_finish", [vp], u8),
            ("bl_npy_writer_free", [vp], None),
            ("bl_npy_reader_open", [vp, sz, p_u64, p_sz, p_sz, p_u8, p_buf, p_buf], vp),
            ("bl_npy_reader_read_slice", [vp, u64, u64, p_buf], u8),
            ("bl_npy_reader_gather_rows", [vp, vp, sz, p_buf], u8),
            ("bl_npy_reader_free", [vp], None),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @staticmethod
    def _buf_view(data: Buffer) -> tuple[np.ndarray[Any, Any], int, int]:
        arr = np.frombuffer(data, dtype=np.uint8)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.uint8)
        return arr, Native.ptr(arr), len(arr)

    @staticmethod
    def _path_bytes(path: str | Path) -> tuple[np.ndarray[Any, Any], int, int]:
        raw = str(path).encode("utf-8")
        arr = np.frombuffer(raw, dtype=np.uint8)
        return arr, Native.ptr(arr), len(arr)

    # One-Shot Seekable Compression & Parallel Decompression ----------------------------------------------------------
    @classmethod
    def compress_seekable(cls, data: Buffer, *, level: int = 3, frame_size: int = 65_536) -> bytes:
        lib = cls._lib()
        arr, ptr, n = cls._buf_view(data)
        out = BlBuf()
        ok = int(lib.bl_zstd_compress_seekable(ptr, n, int(level), int(frame_size), ctypes.byref(out)))
        del arr
        if not ok:
            raise RuntimeError("NativeZstd.compress_seekable failed.")
        return Native.take_bytes(out)

    @classmethod
    def decompress_bytes(cls, data: Buffer) -> bytes:
        lib = cls._lib()
        arr, ptr, n = cls._buf_view(data)
        out = BlBuf()
        ok = int(lib.bl_zstd_decompress_bytes(ptr, n, ctypes.byref(out)))
        del arr
        if not ok:
            raise ValueError("Invalid or truncated Zstandard stream.")
        return Native.take_bytes(out)

    @classmethod
    def decompress_buffer(cls, data: Buffer) -> Buffer:
        lib = cls._lib()
        arr, ptr, n = cls._buf_view(data)
        out = BlBuf()
        ok = int(lib.bl_zstd_decompress_bytes(ptr, n, ctypes.byref(out)))
        del arr
        if not ok:
            raise ValueError("Invalid or truncated Zstandard stream.")
        return Native.take_buffer(out)

    @classmethod
    def decompress_file_buffer(cls, path: str | Path) -> Buffer:
        lib = cls._lib()
        arr, ptr, n = cls._path_bytes(path)
        out = BlBuf()
        ok = int(lib.bl_zstd_decompress_file(ptr, n, ctypes.byref(out)))
        del arr
        if not ok:
            raise ValueError(f"Failed to read or decompress Zstandard file: {path}")
        return Native.take_buffer(out)

    # Streaming Seekable Encoder --------------------------------------------------------------------------------------
    @classmethod
    def _encoder_free_raw(cls, ptr: int) -> None:
        if ptr:
            cls._lib().bl_zstd_encoder_free(int(ptr))

    @classmethod
    def encoder_open_path(cls, path: str | Path, *, level: int = 3, frame_size: int = 65_536) -> ZstdEncoderHandle:
        lib = cls._lib()
        arr, ptr, n = cls._path_bytes(path)
        h = lib.bl_zstd_encoder_open_path(ptr, n, int(level), int(frame_size))
        del arr
        if not h:
            raise OSError(f"Failed to open Seekable Zstandard file for writing: {path}")
        return ZstdEncoderHandle(int(h))

    @classmethod
    def encoder_open_mem(cls, *, level: int = 3, frame_size: int = 65_536) -> ZstdEncoderHandle:
        h = cls._lib().bl_zstd_encoder_open_mem(int(level), int(frame_size))
        if not h:
            raise RuntimeError("Failed to initialize in-memory Seekable Zstandard encoder.")
        return ZstdEncoderHandle(int(h))

    @classmethod
    def encoder_write(cls, handle: ZstdEncoderHandle, data: Buffer, *, drain: bool) -> bytes:
        lib = cls._lib()
        arr, ptr, n = cls._buf_view(data)
        chunk = BlBuf()
        ok = int(lib.bl_zstd_encoder_write(handle.ptr, ptr, n, ctypes.byref(chunk) if drain else None))
        del arr
        if not ok:
            raise OSError("Seekable Zstandard write failed.")
        return Native.take_bytes(chunk) if drain else b""

    @classmethod
    def encoder_flush_frame(cls, handle: ZstdEncoderHandle, *, drain: bool) -> bytes:
        lib = cls._lib()
        chunk = BlBuf()
        ok = int(lib.bl_zstd_encoder_flush_frame(handle.ptr, ctypes.byref(chunk) if drain else None))
        if not ok:
            raise OSError("Seekable Zstandard frame flush failed.")
        return Native.take_bytes(chunk) if drain else b""

    @classmethod
    def encoder_finish(cls, handle: ZstdEncoderHandle, *, drain: bool) -> bytes:
        lib = cls._lib()
        chunk = BlBuf()
        ok = int(lib.bl_zstd_encoder_finish(handle.ptr, ctypes.byref(chunk) if drain else None))
        handle.close_raw()
        if not ok:
            raise OSError("Seekable Zstandard stream finalization failed.")
        return Native.take_bytes(chunk) if drain else b""

    # Random-Access Seekable Reader -----------------------------------------------------------------------------------
    @classmethod
    def _reader_free_raw(cls, ptr: int) -> None:
        if ptr:
            cls._lib().bl_zstd_reader_free(int(ptr))

    @classmethod
    def reader_open_path(cls, path: str | Path) -> ZstdReaderHandle | None:
        lib = cls._lib()
        arr, ptr, n = cls._path_bytes(path)
        nf = ctypes.c_uint32(0)
        d_len = ctypes.c_uint64(0)
        c_len = ctypes.c_uint64(0)
        h = lib.bl_zstd_reader_open_path(ptr, n, ctypes.byref(nf), ctypes.byref(d_len), ctypes.byref(c_len))
        del arr
        if not h:
            return None
        return ZstdReaderHandle(int(h), int(nf.value), int(d_len.value))

    @classmethod
    def reader_open_bytes(cls, data: Buffer) -> ZstdReaderHandle | None:
        lib = cls._lib()
        arr, ptr, n = cls._buf_view(data)
        nf = ctypes.c_uint32(0)
        d_len = ctypes.c_uint64(0)
        c_len = ctypes.c_uint64(0)
        h = lib.bl_zstd_reader_open_bytes(ptr, n, ctypes.byref(nf), ctypes.byref(d_len), ctypes.byref(c_len))
        del arr
        if not h:
            return None
        return ZstdReaderHandle(int(h), int(nf.value), int(d_len.value))

    @classmethod
    def reader_read_into(cls, handle: ZstdReaderHandle, offset: int, dst: Buffer) -> int:
        lib = cls._lib()
        mv = memoryview(dst).cast("B")
        if mv.readonly:
            raise TypeError("readinto() requires a writable buffer.")
        n = len(mv)
        if n == 0:
            return 0
        arr = np.frombuffer(mv, dtype=np.uint8)
        got = ctypes.c_size_t(0)
        ok = int(lib.bl_zstd_reader_read_at(handle.ptr, int(offset), Native.ptr(arr), n, ctypes.byref(got)))
        if not ok:
            raise OSError("Corrupted Seekable Zstandard frame encountered during read.")
        return int(got.value)

    @classmethod
    def reader_read_at(cls, handle: ZstdReaderHandle, offset: int, size: int) -> bytes:
        if size <= 0 or offset >= handle.uncomp_size:
            return b""
        eff = min(int(size), handle.uncomp_size - int(offset))
        buf = bytearray(eff)
        got = cls.reader_read_into(handle, offset, buf)
        return bytes(buf) if got == eff else bytes(memoryview(buf)[:got])

    @classmethod
    def reader_gather_ranges(
        cls,
        handle: ZstdReaderHandle,
        offsets: Types.UInt64Array,
        lengths: Types.UInt32Array,
    ) -> Types.UInt8Array:
        lib = cls._lib()
        offs = np.ascontiguousarray(offsets, dtype=np.uint64).ravel()
        lens = np.ascontiguousarray(lengths, dtype=np.uint32).ravel()
        if len(offs) != len(lens):
            raise ValueError(f"offsets ({len(offs)}) and lengths ({len(lens)}) must have equal length.")
        if len(offs) == 0:
            return Types.EMPTY_U8
        out = BlBuf()
        ok = int(
            lib.bl_zstd_reader_gather_ranges(
                handle.ptr, Native.ptr(offs), Native.ptr(lens), len(offs), ctypes.byref(out)
            )
        )
        if not ok:
            raise ValueError("Out-of-bounds or corrupted range in Seekable Zstandard gather.")
        return Native.take_array(out, np.uint8)

    @classmethod
    def reader_read_all_bytes(cls, handle: ZstdReaderHandle) -> bytes:
        out = BlBuf()
        ok = int(cls._lib().bl_zstd_reader_read_all(handle.ptr, ctypes.byref(out)))
        if not ok:
            raise OSError("Failed to parallel-decompress Seekable Zstandard stream.")
        return Native.take_bytes(out)

    # Streaming & Seekable .npy(.zst) ---------------------------------------------------------------------------------
    @classmethod
    def _npy_writer_free_raw(cls, ptr: int) -> None:
        if ptr:
            cls._lib().bl_npy_writer_free(int(ptr))

    @classmethod
    def _npy_reader_free_raw(cls, ptr: int) -> None:
        if ptr:
            cls._lib().bl_npy_reader_free(int(ptr))

    @classmethod
    def npy_writer_open(
        cls,
        path: str | Path,
        dtype: np.dtype[Any],
        inner_shape: tuple[int, ...],
        *,
        compress: bool = True,
        level: int = 3,
        frame_size: int = 65_536,
    ) -> NpyWriterHandle:
        lib = cls._lib()
        p_arr, p_ptr, p_len = cls._path_bytes(path)
        descr_b = dtype.str.encode("ascii")
        d_arr = np.frombuffer(descr_b, dtype=np.uint8)
        dims_arr = np.ascontiguousarray(inner_shape, dtype=np.uint64).ravel()
        h = lib.bl_npy_writer_open(
            p_ptr,
            p_len,
            Native.ptr(d_arr),
            len(d_arr),
            Native.ptr(dims_arr),
            len(dims_arr),
            int(dtype.itemsize),
            1 if compress else 0,
            int(level),
            int(frame_size),
        )
        del p_arr, d_arr, dims_arr
        if not h:
            raise OSError(f"Failed to open streaming .npy writer at {path} (dtype={dtype.str}, inner={inner_shape}).")
        return NpyWriterHandle(int(h))

    @classmethod
    def npy_writer_append(cls, handle: NpyWriterHandle, arr: np.ndarray[Any, Any]) -> None:
        c_arr = np.ascontiguousarray(arr)
        n_rows = int(c_arr.shape[0])
        u8_view = c_arr.view(np.uint8).ravel()
        ok = int(cls._lib().bl_npy_writer_append(handle.ptr, Native.ptr(u8_view), len(u8_view), n_rows))
        if not ok:
            raise OSError("Failed to append array chunk to .npy(.zst) writer.")

    @classmethod
    def npy_writer_finish(cls, handle: NpyWriterHandle) -> None:
        ok = int(cls._lib().bl_npy_writer_finish(handle.ptr))
        handle.close_raw()
        if not ok:
            raise OSError("Failed to finalize streaming .npy(.zst) header and seek table.")

    @classmethod
    def npy_reader_open(cls, path: str | Path) -> NpyReaderHandle:
        lib = cls._lib()
        p_arr, p_ptr, p_len = cls._path_bytes(path)
        n_rows = ctypes.c_uint64(0)
        elem_sz = ctypes.c_size_t(0)
        row_stride = ctypes.c_size_t(0)
        is_comp = ctypes.c_uint8(0)
        descr_buf = BlBuf()
        dims_buf = BlBuf()
        h = lib.bl_npy_reader_open(
            p_ptr,
            p_len,
            ctypes.byref(n_rows),
            ctypes.byref(elem_sz),
            ctypes.byref(row_stride),
            ctypes.byref(is_comp),
            ctypes.byref(descr_buf),
            ctypes.byref(dims_buf),
        )
        del p_arr
        if not h:
            Native.take_bytes(descr_buf)
            Native.take_array(dims_buf, np.uint64)
            raise OSError(f"Failed to open seekable .npy(.zst) array at {path}.")
        descr_str = Native.take_bytes(descr_buf).decode("ascii")
        inner_u64 = Native.take_array(dims_buf, np.uint64)
        inner_shape = tuple(int(x) for x in inner_u64.tolist())
        return NpyReaderHandle(
            int(h),
            int(n_rows.value),
            int(elem_sz.value),
            int(row_stride.value),
            bool(is_comp.value),
            descr_str,
            inner_shape,
        )

    @classmethod
    def npy_read_slice(
        cls, handle: NpyReaderHandle, start: int, count: int, dtype: np.dtype[Any]
    ) -> np.ndarray[Any, Any]:
        out = BlBuf()
        ok = int(cls._lib().bl_npy_reader_read_slice(handle.ptr, int(start), int(count), ctypes.byref(out)))
        if not ok:
            raise IndexError(f"Slice [{start}:{start + count}] out of bounds or unreadable (n_rows={handle.n_rows}).")
        raw = Native.take_array(out, np.uint8)
        arr = raw.view(dtype).reshape((int(count), *handle.inner_shape))
        arr.flags.writeable = False
        return arr

    @classmethod
    def npy_gather_rows(
        cls, handle: NpyReaderHandle, indices: Types.Int64Array, dtype: np.dtype[Any]
    ) -> np.ndarray[Any, Any]:
        idx_c = np.ascontiguousarray(indices, dtype=np.int64).ravel()
        out = BlBuf()
        ok = int(cls._lib().bl_npy_reader_gather_rows(handle.ptr, Native.ptr(idx_c), len(idx_c), ctypes.byref(out)))
        if not ok:
            raise IndexError("Index out of bounds during seekable .npy(.zst) row gather.")
        raw = Native.take_array(out, np.uint8)
        arr = raw.view(dtype).reshape((len(idx_c), *handle.inner_shape))
        arr.flags.writeable = False
        return arr
