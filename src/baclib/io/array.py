r"""Single-pass streaming `.npy`/`.npy.zst` array writer (`NpyWriter`) and seekable reader (`NpyReader`).

Dense matrices produced by microbial genomics and machine-learning pipelines (such as
per-isolate genome embeddings, [k-mer](https://en.wikipedia.org/wiki/K-mer) frequency matrices,
or pairwise ANI rows across large strain cohorts) often exceed available RAM if materialized as a
single [NumPy](https://numpy.org/) array before calling `np.save()`. This module provides
out-of-core, bounded-RAM streaming writes and $O(\log F)$ random-access row reads for standard
`.npy` files and RFC 8878 multi-frame
[Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
`.npy.zst` archives.

### Binary `.npy.zst` Frame Layout

```text
+--------------------------------------+-----------------------+-----+-----------------------------------+
| Frame 0 (fixed 137 B Raw_Block)      | Zstd Data Frame 1     | ... | Skippable Seek Table Frame        |
| [9 B RFC-8878 single-segment prefix] | (<= frame_size bytes  |     | (0x184D2A5E / 0x8F92EAB1)         |
| + [128 B .npy v1.0 header @ off 9]   |  uncompressed payload)|     | [F x (comp_size, decomp_size)]    |
+--------------------------------------+-----------------------+-----+-----------------------------------+
```

- **$O(1)$-RAM single-pass header patching**: Frame 0 stores a fixed 128-byte space-padded
  `.npy` v1.0 header inside an uncompressed RFC 8878 raw block
  [Zstandard](https://facebook.github.io/zstd/) frame (9-byte prefix + 128-byte payload). As row
  chunks stream through [`NpyWriter.write`][baclib.io.array.NpyWriter.write], only
  `frame_size`-sized blocks are compressed and flushed to disk. On
  [`close`][baclib.io.array.NpyWriter.close], `NpyWriter` patches the finalized row count in
  place at byte offset 9 (or 0 when `compress=False`) without rewriting any data frames.
- **Standard ecosystem compatibility**: Decompressing any `.npy.zst` file with `zstd -d`
  or Python's `compression.zstd` yields a standard `.npy` v1.0 file directly readable by
  `np.load()`.
- **$O(\log F)$ random row reads and [Rayon](https://github.com/rayon-rs/rayon)-parallel gathering**:
  [`NpyReader`][baclib.io.array.NpyReader] opens in $O(1)$ RAM by inspecting only Frame 0 and
  the trailing seek table, then reads contiguous slices or gathers arbitrary unsorted or
  duplicate row indices across threads without inflating untouched Zstandard frames.

Examples:
    Stream 2D genome feature rows in chunks into a seekable `.npy.zst` file, verify metadata,
    and slice or gather rows directly from disk:

    ```python
    from pathlib import Path
    import numpy as np
    from baclib.io.array import NpyReader, NpyWriter

    out = Path("embeddings.npy.zst")
    chunk0 = np.arange(12, dtype=np.float32).reshape(3, 4)
    chunk1 = np.arange(12, 20, dtype=np.float32).reshape(2, 4)

    with NpyWriter(out, compress=True, frame_size=1024) as w:
        assert w.write(chunk0) == 3
        assert w.write(chunk1) == 2
        assert w.n_rows == 5

    with NpyReader.open(out) as r:
        assert r.shape == (5, 4) and r.ndim == 2 and r.is_compressed
        assert np.array_equal(r[1:4], np.vstack([chunk0, chunk1])[1:4])
        assert np.array_equal(r[[4, 0]], np.vstack([chunk1[1:], chunk0[:1]]))
        assert sum(len(c) for c in r.iter_chunks(chunk_rows=2)) == 5
    ```
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np

from baclib._native.zstd import NativeZstd, NpyReaderHandle, NpyWriterHandle
from baclib.io.codec import BaczCodec
from baclib.types import Types


@dataclass(slots=True, init=False)
class NpyWriter:
    r"""Single-pass $O(1)$-RAM streaming writer for uncompressed `.npy` and seekable `.npy.zst` arrays.

    Appends row chunks along axis 0 without materializing the full array in memory. In
    compressed mode (`compress=True`), Frame 0 is emitted as a fixed 137-byte uncompressed
    RFC 8878 [Zstandard](https://facebook.github.io/zstd/) raw-block frame holding a 128-byte
    `.npy` v1.0 header, followed by `frame_size`-chunked
    [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
    data frames and a `0x8F92EAB1` seek table. On
    [`close`][baclib.io.array.NpyWriter.close], Frame 0 is patched in place at byte offset 9
    with the finalized row count so the resulting `.npy.zst` decodes with `zstd -d` or
    `compression.zstd` into a standard `np.load`-compatible `.npy` file.

    When `dtype` or `inner_shape` is omitted at construction, both are inferred lazily from
    the first chunk passed to [`write`][baclib.io.array.NpyWriter.write]. Big-endian multi-byte
    dtypes are normalized to little-endian on write.

    Attributes:
        path: Destination filesystem path for the `.npy` or `.npy.zst` file.
        dtype: Resolved little-endian [NumPy](https://numpy.org/) element `dtype`, or `None`
            until the first chunk is written.
        inner_shape: Trailing row dimensions after axis 0 (empty tuple for 1D arrays).
        compress: Whether data frames are wrapped in Seekable Zstandard.
        level: Zstandard compression level used when `compress=True`.
        frame_size: Uncompressed byte budget per independent Zstandard data frame.
        n_rows: Cumulative number of rows written along axis 0.
        closed: Whether this writer has been finalized or aborted and closed.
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
        """Configure a streaming `.npy` or `.npy.zst` writer targeting `path`.

        Args:
            path: Destination file path (parent directories are created automatically when the
                first chunk is written or on `close()`).
            dtype: [NumPy](https://numpy.org/) element dtype inferred from the first chunk when
                `None`. Python `object` dtypes and zero-itemsize dtypes are rejected.
            inner_shape: Trailing shape after axis 0, inferred from the first chunk when `None`.
            compress: If `True`, write
                [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
                `.npy.zst`; if `False`, write uncompressed `.npy`.
            level: [Zstandard](https://facebook.github.io/zstd/) compression level when
                `compress=True`.
            frame_size: Uncompressed byte budget per independent Zstandard data frame when
                `compress=True` (minimum 1,024).

        Raises:
            ValueError: If `frame_size` is less than 1,024 or `dtype` has zero itemsize.
            TypeError: If `dtype` is a Python `object` dtype.
        """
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

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        dtype: np.dtype[Any] | type[Any] | str | None = None,
        inner_shape: tuple[int, ...] | None = None,
        compress: bool = True,
        level: int = 3,
        frame_size: int = 65_536,
    ) -> Self:
        """Open a streaming `.npy` or seekable `.npy.zst` array writer targeting `path`.

        Args:
            path: Destination file path.
            dtype: [NumPy](https://numpy.org/) element dtype inferred from the first chunk when
                `None`.
            inner_shape: Trailing shape after axis 0, inferred from the first chunk when `None`.
            compress: If `True`, write
                [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
                `.npy.zst`; if `False`, write uncompressed `.npy`.
            level: [Zstandard](https://facebook.github.io/zstd/) compression level when
                `compress=True`.
            frame_size: Uncompressed byte budget per independent Zstandard data frame when
                `compress=True` (minimum 1,024).

        Returns:
            Configured [`NpyWriter`][baclib.io.array.NpyWriter] handle ready for `write()` calls.
        """
        return cls(
            path,
            dtype=dtype,
            inner_shape=inner_shape,
            compress=compress,
            level=level,
            frame_size=frame_size,
        )

    @staticmethod
    def _normalize_dtype(dt: np.dtype[Any]) -> np.dtype[Any]:
        le = BaczCodec.le_dtype(dt)
        if le.itemsize == 0:
            raise ValueError(f"NpyWriter requires non-zero itemsize dtype, got {dt}.")
        return le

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
        """Append a chunk of rows along axis 0 and return the number of rows written.

        Infers `dtype` and `inner_shape` from the first chunk if omitted at initialization,
        validates shape and dtype compatibility on subsequent chunks, and streams C-contiguous
        little-endian bytes directly to the [Rust](https://www.rust-lang.org/) writer.

        Args:
            arr: At least 1D [NumPy](https://numpy.org/) array or nested sequence whose trailing
                dimensions match `inner_shape`.

        Returns:
            Number of rows appended along axis 0 (`arr.shape[0]`).

        Raises:
            ValueError: If this writer is closed, `arr` is 0D, or `arr.shape[1:]` disagrees
                with `inner_shape`.
            TypeError: If `arr.dtype` is incompatible with the writer's `dtype` or is an
                unsupported object dtype.
        """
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
        r"""Flush compressed frames, append the `0x8F92EAB1` seek table, and patch Frame 0's `.npy` header.

        Idempotent on repeated calls. Patches the finalized row count into the 128-byte `.npy`
        v1.0 header in place so `np.load()` (after `zstd -d`) and `NpyReader` observe the exact
        final array shape.

        Raises:
            RuntimeError: If `dtype` was omitted and zero chunks were written before `close()`.
        """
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
        """Enter the context manager and return this writer."""
        return self

    def __exit__(self, exc_type: object, _exc: object, _tb: object) -> None:
        """Finalize on normal exit, or abort cleanly without patching Frame 0 and unlink any partial file on error."""
        if exc_type is not None:
            had_handle = self._handle is not None
            if self._handle is not None:
                self._handle.close_raw()
                self._handle = None
            if had_handle:
                self.path.unlink(missing_ok=True)
            self.closed = True
            return
        self.close()


@dataclass(slots=True, init=False)
class NpyReader:
    r"""Random-access reader handle over an on-disk `.npy` or `.npy.zst` array.

    Opens uncompressed `.npy` files and RFC 8878
    [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
    `.npy.zst` archives in $O(1)$ RAM by reading only the `.npy` header and (when compressed) the
    trailing `0x8F92EAB1` seek table. Supports contiguous slices, strided slices, boolean masks,
    and [Rayon](https://github.com/rayon-rs/rayon)-parallel multi-frame fancy row gathering
    without decompressing untouched frames.

    Attributes:
        path: Filesystem path to the backing `.npy` or `.npy.zst` file.
        dtype: Element [NumPy](https://numpy.org/) `dtype` parsed from the `.npy` header.
        inner_shape: Trailing dimensions after axis 0.
        n_rows: Total number of rows along axis 0.
        is_compressed: Whether the backing file is a Seekable Zstandard `.npy.zst` archive
            (`False` for uncompressed `.npy`).
    """

    path: Path
    dtype: np.dtype[Any]
    inner_shape: tuple[int, ...]
    n_rows: int
    is_compressed: bool
    _handle: NpyReaderHandle = field(repr=False, compare=False, hash=False)

    def __init__(self, path: str | Path) -> None:
        r"""Open an on-disk `.npy` or seekable `.npy.zst` file and parse its header in $O(1)$ RAM.

        Args:
            path: Path to an existing `.npy` or seekable `.npy.zst` file.

        Raises:
            FileNotFoundError: If `path` does not exist or is not a regular file.
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(p)
        h = NativeZstd.npy_reader_open(p)
        self.path = p
        self.dtype = np.dtype(h.descr)
        self.inner_shape = h.inner_shape
        self.n_rows = h.n_rows
        self.is_compressed = h.is_compressed
        self._handle = h

    @classmethod
    def open(cls, path: str | Path) -> Self:
        r"""Open an uncompressed `.npy` or seekable `.npy.zst` array file in $O(1)$ RAM.

        Args:
            path: Path to an existing `.npy` or seekable `.npy.zst` file.

        Returns:
            Open [`NpyReader`][baclib.io.array.NpyReader] handle.

        Raises:
            FileNotFoundError: If `path` does not exist or is not a regular file.
        """
        return cls(path)

    def _check_open(self) -> None:
        if self._handle.ptr == 0:
            raise ValueError("Operation on closed NpyReader.")

    @property
    def closed(self) -> bool:
        """Whether the underlying native reader handle has been closed."""
        return self._handle.ptr == 0

    @property
    def shape(self) -> tuple[int, ...]:
        """Full array shape `(n_rows, *inner_shape)` read from the `.npy` header."""
        return (self.n_rows, *self.inner_shape)

    @property
    def ndim(self) -> int:
        """Total number of array dimensions (`1 + len(inner_shape)`)."""
        return 1 + len(self.inner_shape)

    def __len__(self) -> int:
        """Return total number of rows along axis 0 (`n_rows`)."""
        return self.n_rows

    def read_slice(self, start: int, count: int) -> np.ndarray[Any, Any]:
        """Read `count` contiguous rows starting at 0-based `start` into a read-only [NumPy](https://numpy.org/) array.

        Args:
            start: 0-based inclusive start row along axis 0.
            count: Number of consecutive rows to read (non-positive values return an empty
                read-only array).

        Returns:
            Read-only NumPy array of shape `(max(count, 0), *inner_shape)` with dtype `self.dtype`.

        Raises:
            ValueError: If this reader has been closed.
        """
        self._check_open()
        if count <= 0:
            out = np.empty((0, *self.inner_shape), dtype=self.dtype)
            out.flags.writeable = False
            return out
        return NativeZstd.npy_read_slice(self._handle, int(start), int(count), self.dtype)

    def gather_rows(self, indices: Types.Int64Array | Sequence[int]) -> np.ndarray[Any, Any]:
        """Gather rows at arbitrary 1D integer `indices` in parallel across [Rayon](https://github.com/rayon-rs/rayon) threads.

        Supports negative, unsorted, and duplicate indices while decompressing each touched
        [Zstandard](https://facebook.github.io/zstd/) frame at most once per call.

        Args:
            indices: 1D sequence or integer array of row indices along axis 0.

        Returns:
            Read-only [NumPy](https://numpy.org/) array of shape `(len(indices), *inner_shape)`
            ordered identically to `indices`.

        Raises:
            ValueError: If this reader has been closed.
        """
        self._check_open()
        idx_arr = np.ascontiguousarray(indices, dtype=np.int64).ravel()
        if len(idx_arr) == 0:
            out = np.empty((0, *self.inner_shape), dtype=self.dtype)
            out.flags.writeable = False
            return out
        return NativeZstd.npy_gather_rows(self._handle, idx_arr, self.dtype)

    def to_numpy(self) -> np.ndarray[Any, Any]:
        """Materialize the entire `.npy` or `.npy.zst` file into a read-only [NumPy](https://numpy.org/) array.

        Returns:
            Read-only NumPy array of shape `self.shape` with dtype `self.dtype`.
        """
        return self.read_slice(0, self.n_rows)

    def iter_chunks(self, chunk_rows: int = 65_536) -> Iterator[np.ndarray[Any, Any]]:
        r"""Stream contiguous read-only array chunks of at most `chunk_rows` rows in $O(\text{chunk\_rows})$ RAM.

        Args:
            chunk_rows: Maximum number of rows yielded per chunk (must be at least 1).

        Yields:
            Read-only [NumPy](https://numpy.org/) array chunks of at most `chunk_rows` rows
            with trailing shape `inner_shape`.

        Raises:
            ValueError: If `chunk_rows` is less than 1 or this reader is closed.
        """
        self._check_open()
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}.")
        return self._iter_chunks_gen(int(chunk_rows))

    def _iter_chunks_gen(self, step: int) -> Iterator[np.ndarray[Any, Any]]:
        self._check_open()
        for start in range(0, self.n_rows, step):
            yield self.read_slice(start, min(step, self.n_rows - start))

    def __getitem__(
        self,
        item: int | np.integer[Any] | slice | np.ndarray[Any, Any] | Sequence[int] | Sequence[bool],
    ) -> Any:
        """Index rows along axis 0 using [NumPy](https://numpy.org/)-style scalar, slice, fancy integer, or boolean indexing.

        Translates contiguous slices (`step == 1`) directly into `read_slice()` and dispatches
        strided slices, 1D integer arrays/sequences, and 1D boolean masks to
        [Rayon](https://github.com/rayon-rs/rayon)-parallel `gather_rows()` without inflating
        untouched frames.

        Args:
            item: Row index (supporting negative indexing), slice, 1D integer index sequence, or
                1D boolean mask of length `n_rows`.

        Returns:
            Single row view/scalar for integer indexing, or a read-only NumPy array of selected
            rows for slice, integer array, and boolean mask indexing.

        Raises:
            ValueError: If this reader is closed.
            IndexError: If a scalar index is out of bounds, a boolean mask length mismatches
                `n_rows`, or an index array is not 1D.
            TypeError: If `item` has an unsupported index type.

        Examples:
            ```python
            from pathlib import Path
            import numpy as np
            from baclib.io.array import NpyReader, NpyWriter

            p = Path("scores.npy.zst")
            data = np.array([[10, 20], [30, 40], [50, 60]], dtype=np.int32)
            with NpyWriter(p, compress=True) as w:
                w.write(data)

            with NpyReader.open(p) as r:
                assert r[-1].tolist() == [50, 60]
                assert r[0:3:2].tolist() == [[10, 20], [50, 60]]
                assert r[[True, False, True]].tolist() == [[10, 20], [50, 60]]
            ```
        """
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
        """Close the native [Rust](https://www.rust-lang.org/) reader handle and release underlying file descriptors."""
        self._handle.close_raw()

    def __enter__(self) -> Self:
        """Enter the context manager and return this reader."""
        return self

    def __exit__(self, *_: object) -> None:
        """Exit the context manager and close the native reader handle."""
        self.close()
