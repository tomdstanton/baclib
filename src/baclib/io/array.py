r"""Single-pass streaming `.npy(.zst)` writer (`NpyWriter`) and seekable `Struct` reader (`NpyReader`)."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np

from baclib._native.zstd import NativeZstd, NpyReaderHandle, NpyWriterHandle
from baclib.struct import Struct
from baclib.types import Types


@dataclass(slots=True, init=False)
class NpyWriter:
    r"""Single-pass $O(1)$-RAM streaming writer for uncompressed `.npy` and seekable `.npy.zst` arrays.

    In compressed mode (`compress=True`), Frame 0 is emitted as a fixed 137-byte RFC-8878 `Raw_Block` Zstandard
    frame holding a 128-byte `.npy` v1.0 header, followed by `frame_size`-chunked `zeekstd` data frames and an
    official `0x8F92EAB1` seek table. On [`close`][baclib.io.array.NpyWriter.close], Frame 0 is patched in-place
    at byte offset `9` with the finalized row count so the resulting `.npy.zst` decodes cleanly with `zstd -d` or
    `compression.zstd` into a standard `np.load`-compatible `.npy` file.
    """

    path: Path
    dtype: np.dtype[Any] | None
    inner_shape: tuple[int, ...]
    compress: bool
    level: int
    frame_size: int
    n_rows: int
    closed: bool
    _inner_set: bool
    _handle: NpyWriterHandle | None

    def __init__(
        self,
        path: str | Path,
        *,
        dtype: np.dtype[Any] | type[Any] | str | None = None,
        inner_shape: tuple[int, ...] | None = None,
        compress: bool = True,
        level: int = 3,
        frame_size: int = 65_536,
    ) -> None:
        if frame_size < 1024:
            raise ValueError(f"frame_size must be >= 1024 bytes, got {frame_size}.")
        self.path = Path(path)
        self.dtype = self._normalize_dtype(np.dtype(dtype)) if dtype is not None else None
        self.inner_shape = tuple(int(d) for d in inner_shape) if inner_shape is not None else ()
        self.compress = bool(compress)
        self.level = int(level)
        self.frame_size = int(frame_size)
        self.n_rows = 0
        self.closed = False
        self._inner_set = inner_shape is not None
        self._handle = None

    @staticmethod
    def _normalize_dtype(dt: np.dtype[Any]) -> np.dtype[Any]:
        if dt.kind == "O" or dt.hasobject:
            raise TypeError(f"NpyWriter does not support Python object dtype {dt}.")
        if dt.itemsize == 0:
            raise ValueError(f"NpyWriter requires non-zero itemsize dtype, got {dt}.")
        if dt.byteorder == ">" and dt.itemsize > 1:
            return dt.newbyteorder("<")
        return dt

    def _ensure_open(self, dt: np.dtype[Any], inner: tuple[int, ...]) -> NpyWriterHandle:
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.dtype = dt
            self.inner_shape = inner
            self._inner_set = True
            self._handle = NativeZstd.npy_writer_open(
                self.path,
                dt,
                inner,
                compress=self.compress,
                level=self.level,
                frame_size=self.frame_size,
            )
        return self._handle

    def write(self, arr: np.ndarray[Any, Any] | Sequence[Any]) -> int:
        r"""Append a chunk of rows along axis 0 and return the number of rows written."""
        if self.closed:
            raise ValueError("Cannot write to a closed NpyWriter.")
        c_arr = np.asarray(arr, dtype=self.dtype) if self.dtype is not None else np.asarray(arr)
        if c_arr.ndim < 1:
            raise ValueError(f"NpyWriter.write expects at least a 1D array, got shape {c_arr.shape}.")
        dt = self._normalize_dtype(c_arr.dtype)
        if self.dtype is not None and dt != self.dtype:
            raise TypeError(f"Chunk dtype {dt} does not match NpyWriter dtype {self.dtype}.")
        inner = tuple(int(d) for d in c_arr.shape[1:])
        if self._inner_set and inner != self.inner_shape:
            raise ValueError(f"Chunk trailing shape {inner} does not match expected {self.inner_shape}.")

        rows = int(c_arr.shape[0])
        if rows == 0 and self._handle is None and any(d == 0 for d in inner):
            self.dtype = dt
            return 0
        handle = self._ensure_open(dt, inner)
        if rows > 0:
            NativeZstd.npy_writer_append(handle, np.ascontiguousarray(c_arr, dtype=dt))
            self.n_rows += rows
        return rows

    def close(self) -> None:
        r"""Flush compressed frames, write the `0x8F92EAB1` seek table, and patch Frame 0's `.npy` header."""
        if self.closed:
            return
        try:
            if self._handle is None:
                if self.dtype is None:
                    raise RuntimeError("Cannot finalize NpyWriter when dtype was omitted and no arrays were written.")
                self._ensure_open(self.dtype, self.inner_shape)
            assert self._handle is not None
            handle = self._handle
            self._handle = None
            NativeZstd.npy_writer_finish(handle)
        finally:
            self.closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, _exc: object, _tb: object) -> None:
        if exc_type is not None:
            if self._handle is not None:
                self._handle.close_raw()
                self._handle = None
            self.closed = True
            return
        self.close()


class NpyReader(Struct, init=False):
    r"""Immutable random-access [`Struct`][baclib.struct.Struct] handle over an on-disk `.npy` or `.npy.zst` array.

    Supports $O(1)$ metadata inspection, contiguous slice reads, strided slices, boolean masks, and Rayon-parallel
    multi-frame fancy row gathering without decompressing untouched Zstandard frames.
    """

    path: Path
    dtype: np.dtype[Any]
    inner_shape: tuple[int, ...]
    n_rows: int
    is_compressed: bool
    _handle: NpyReaderHandle = field(repr=False, compare=False, hash=False)

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(p)
        h = NativeZstd.npy_reader_open(p)
        object.__setattr__(self, "path", p)
        object.__setattr__(self, "dtype", np.dtype(h.descr))
        object.__setattr__(self, "inner_shape", h.inner_shape)
        object.__setattr__(self, "n_rows", h.n_rows)
        object.__setattr__(self, "is_compressed", h.is_compressed)
        object.__setattr__(self, "_handle", h)

    @classmethod
    def open(cls, path: str | Path) -> Self:
        r"""Open an uncompressed `.npy` or seekable `.npy.zst` array file in $O(1)$ RAM."""
        return cls(path)

    def _check_open(self) -> None:
        if self._handle.ptr == 0:
            raise ValueError("Operation on closed NpyReader.")

    @property
    def closed(self) -> bool:
        return self._handle.ptr == 0

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.n_rows, *self.inner_shape)

    @property
    def ndim(self) -> int:
        return 1 + len(self.inner_shape)

    def __len__(self) -> int:
        return self.n_rows

    def read_slice(self, start: int, count: int) -> np.ndarray[Any, Any]:
        r"""Read `count` contiguous rows starting at 0-based `start`."""
        self._check_open()
        if count <= 0:
            out = np.empty((0, *self.inner_shape), dtype=self.dtype)
            out.flags.writeable = False
            return out
        return NativeZstd.npy_read_slice(self._handle, int(start), int(count), self.dtype)

    def gather_rows(self, indices: Types.Int64Array | Sequence[int]) -> np.ndarray[Any, Any]:
        r"""Gather rows at 1D integer `indices` (supporting negative, unsorted, and duplicate indices) in parallel."""
        self._check_open()
        idx_arr = np.ascontiguousarray(indices, dtype=np.int64).ravel()
        if len(idx_arr) == 0:
            out = np.empty((0, *self.inner_shape), dtype=self.dtype)
            out.flags.writeable = False
            return out
        return NativeZstd.npy_gather_rows(self._handle, idx_arr, self.dtype)

    def to_numpy(self) -> np.ndarray[Any, Any]:
        r"""Materialize the entire `.npy(.zst)` array into a read-only NumPy array."""
        return self.read_slice(0, self.n_rows)

    def iter_chunks(self, chunk_rows: int = 65_536) -> Iterator[np.ndarray[Any, Any]]:
        r"""Stream contiguous read-only array chunks of at most `chunk_rows` rows."""
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}.")
        step = int(chunk_rows)
        for start in range(0, self.n_rows, step):
            yield self.read_slice(start, min(step, self.n_rows - start))

    def __getitem__(
        self,
        item: int | np.integer[Any] | slice | np.ndarray[Any, Any] | Sequence[int] | Sequence[bool],
    ) -> Any:
        self._check_open()
        n = self.n_rows
        if isinstance(item, (int, np.integer)):
            idx = int(item) + n if int(item) < 0 else int(item)
            if idx < 0 or idx >= n:
                raise IndexError(f"Index {int(item)} is out of bounds for axis 0 with size {n}")
            return self.read_slice(idx, 1)[0]

        if isinstance(item, slice):
            start, stop, step = item.indices(n)
            if step == 1:
                return self.read_slice(start, max(0, stop - start))
            return self.gather_rows(np.arange(start, stop, step, dtype=np.int64))

        if isinstance(item, (np.ndarray, Sequence)) and not isinstance(item, (str, bytes, bytearray)):
            arr = np.asarray(item)
            if arr.dtype.kind == "b":
                if arr.ndim != 1 or len(arr) != n:
                    raise IndexError(f"Boolean index shape {arr.shape} does not match axis 0 length {n}")
                return self.gather_rows(np.flatnonzero(arr).astype(np.int64, copy=False))
            if arr.ndim != 1:
                raise IndexError(f"NpyReader supports 1D index arrays, got {arr.ndim}D.")
            return self.gather_rows(arr.astype(np.int64, copy=False))

        raise TypeError(f"Unsupported NpyReader index type: {type(item).__name__}")

    def close(self) -> None:
        self._handle.close_raw()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
