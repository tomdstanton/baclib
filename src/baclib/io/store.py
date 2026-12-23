r"""Single-file Parquet-style out-of-core columnar `.bacz` writer (`BatchWriter`) and store (`BatchStore`).

Analyzing cohorts of hundreds of thousands of bacterial chromosomes, plasmids, or predicted
genes routinely exceeds available RAM if loaded monolithically, yet re-parsing flat FASTA or
GenBank files for every subset query wastes minutes of CPU time. This module pairs
[`BatchWriter`][baclib.io.store.BatchWriter] and [`BatchStore`][baclib.io.store.BatchStore]
to store any columnar Structure-of-Arrays [`Batch`][baclib.struct.Batch],
[`RaggedBatch`][baclib.struct.RaggedBatch], or `GraphBatch` in a single `.bacz` file
supporting out-of-core streaming, column projection, and fast random access:

- **Single-pass $O(\text{row\_group\_size})$-RAM writes** ([`BatchWriter`][baclib.io.store.BatchWriter]):
  buffers incoming `Batch` chunks up to `row_group_size` records (default `65_536`), flushes
  each physical column stream on its own Seekable Zstandard frame boundary (`flush_frame()`),
  and appends the binary schema footer, 16-byte `<QI4s` trailer, and `0x8F92EAB1` seek table
  on `close()` with zero backward seeks.
- **$O(1)$-RAM opening & $O(\log R + \log F)$ random access** ([`BatchStore`][baclib.io.store.BatchStore]):
  opening reads only the seek table and trailing footer metadata without decompressing any
  data columns. Indexing (`store[i]`, `store[a:b]`, `store[indices]`, `store[b"NC_000913.3"]`)
  locates touched Row Groups via binary search over `rg_row_starts` ($R$ Row Groups) and
  fetches only the required column frames across Rayon threads ($F$ Zstandard frames).
- **Column projection & lazy key indexing**: `store.read_column("lengths")` reads only the
  requested column frames across Row Groups without inflating sequence bytes; `store.key_index()`
  projects only the primary identifier column (`ids`, `names`, or `seqs.ids`) to build an
  $O(1)$ [`BytesIndex`][baclib.hashing.BytesIndex].
- **Compressed vs. `mmap` backing**: `compress=True` (default) minimizes disk footprint with
  multi-threaded seekable frame decompression; `compress=False` maps uncompressed 8-byte
  aligned columns via OS `mmap` for zero-copy page-cached reads.

Examples:
    Stream bacterial contigs into a multi-Row-Group `.bacz` store, project a single column,
    query by byte identifier and fancy indices, and stream back in bounded chunks:

    ```python
    from pathlib import Path
    from baclib.io.store import BatchStore, BatchWriter
    from baclib.seq.models import Seqs

    path = Path("cohort.bacz")
    batch = Seqs.from_parts(
        [b"NC_000913.3_dnaA", b"NC_000913.3_recA", b"NC_000913.3_cirA", b"NC_000913.3_gyrB"],
        [b"ATGTCACTTTCG", b"ATGGCTATCGAC", b"ATGAACAAACCA", b"ATGTCGAATTCT"],
    )

    with BatchWriter(path, Seqs, row_group_size=2) as w:
        w.write(batch)
        assert w.n_rows == 4 and w.n_row_groups == 2

    with BatchStore.open(path, Seqs) as store:
        assert len(store) == 4
        assert store.read_column("lengths").tolist() == [12, 12, 12, 12]
        assert b"NC_000913.3_cirA" in store
        assert store[b"NC_000913.3_cirA"].seq.tobytes() == b"ATGAACAAACCA"
        assert store[[3, 0]].ids.tolist() == [b"NC_000913.3_gyrB", b"NC_000913.3_dnaA"]
        assert [len(rg) for rg in store.iter_batches()] == [2, 2]
    ```
"""

import mmap
import struct as binstruct
from collections.abc import Buffer, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from io import BufferedIOBase, RawIOBase
from pathlib import Path
from typing import IO, Any, Self, cast, overload

import numpy as np

from baclib._native.loader import Native
from baclib._native.zstd import NativeZstd, ZstdReaderHandle
from baclib.hashing import BytesIndex, KeyedBase
from baclib.io.bacz import BaczCodec
from baclib.io.zstd import SeekableZstdFile
from baclib.struct import Batch, RaggedBatch, Struct
from baclib.types import Types


@dataclass(slots=True, init=False)
class BatchWriter[B: Batch[Any]]:
    r"""Single-pass Parquet-style Row-Group streaming writer producing a single seekable `.bacz` file.

    Buffers incoming `Batch` chunks up to `row_group_size` records and emits each Row Group's
    physical column streams on independent Seekable Zstandard frame boundaries (via
    `flush_frame()`), guaranteeing that downstream column projections (`store.read_column()`)
    and point lookups (`store[i]`) decompress only the exact frames touched. Appends the
    binary schema footer, 16-byte `<QI4s` trailer, and RFC-8878 `0x8F92EAB1` seek table on
    [`close`][baclib.io.store.BatchWriter.close] with zero backward seeks, so non-seekable
    output streams are supported as well as regular files.

    Attributes:
        path: Output filesystem path, or `None` when writing to an arbitrary binary stream.
        batch_type: Concrete columnar `Batch` subclass enforced on every `write()` call.
        row_group_size: Target number of records emitted per Row Group.
        compress: Whether payload blocks and footer are wrapped in Seekable Zstandard frames.
        level: Zstandard compression level used when `compress=True`.
        frame_size: Uncompressed byte budget per independent Zstandard frame.
        n_rows: Cumulative number of records accepted by `write()` so far.
        n_row_groups: Number of Row Groups flushed to the output stream so far.
        closed: Whether this writer has been finalized or aborted and closed.
    """

    path: Path | None
    batch_type: type[B]
    row_group_size: int
    compress: bool
    level: int
    frame_size: int
    n_rows: int
    n_row_groups: int
    closed: bool
    _zstd: SeekableZstdFile | None
    _raw_fp: Any
    _close_raw: bool
    _cur_off: int
    _schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]]
    _rg_row_starts: list[int]
    _rg_entries: list[list[tuple[int, int]]]
    _shared_meta: dict[str, Any]
    _extra_meta: dict[str, Any]
    _has_meta: bool
    _pending: list[B]
    _pending_rows: int

    def __init__(
        self,
        dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        batch_cls: type[B],
        *,
        row_group_size: int = 65_536,
        compress: bool = True,
        level: int = 3,
        frame_size: int = 65_536,
        overwrite: bool = True,
    ) -> None:
        """Open a single-pass `.bacz` writer targeting a file path or writable binary stream.

        Args:
            dest: Destination filesystem path or open writable binary stream (`IO[bytes]`).
            batch_cls: Concrete columnar `Batch` subclass (for example `Seqs`, `AnnotatedSeqs`,
                `Features`, or `Assemblies`).
            row_group_size: Number of logical records buffered per Row Group (default `65_536`;
                must be `>= 1`). Smaller values tighten single-record random-access latency;
                larger values improve compression ratio and bulk scan throughput.
            compress: If `True` (default), write RFC-8878 multi-frame Seekable Zstandard; if
                `False`, write uncompressed 8-byte aligned `.bacz` suitable for zero-copy
                `mmap`.
            level: Zstandard compression level when `compress=True` (default `3`).
            frame_size: Target uncompressed byte budget per independent Zstandard frame
                (default `65_536`, minimum `1024`).
            overwrite: When `dest` is an existing file path, overwrite it if `True` (default)
                or raise `FileExistsError` if `False`.

        Raises:
            TypeError: If `batch_cls` is not a columnar `Batch` subclass or `dest` is invalid.
            ValueError: If `row_group_size < 1` or `frame_size < 1024`.
            FileExistsError: If `dest` exists and `overwrite=False`.
            IsADirectoryError: If `dest` points to an existing directory.
        """
        if not isinstance(batch_cls, type) or not issubclass(batch_cls, Batch):
            raise TypeError(f"batch_cls must be a Batch subclass, got {batch_cls!r}.")
        if not batch_cls._IS_COLUMNAR_BATCH:
            raise TypeError(f"{batch_cls.__name__} uses non-record CSR indexing; use Struct.save('.bacz') instead.")
        if row_group_size < 1:
            raise ValueError(f"row_group_size must be >= 1, got {row_group_size}.")
        if frame_size < 1024:
            raise ValueError(f"frame_size must be >= 1024 bytes, got {frame_size}.")

        self.batch_type = batch_cls
        self.row_group_size = int(row_group_size)
        self.compress = bool(compress)
        self.level = int(level)
        self.frame_size = int(frame_size)
        self.n_rows = 0
        self.n_row_groups = 0
        self.closed = False

        if isinstance(dest, (str, Path)):
            out_path = Path(dest)
            if out_path.exists():
                if not overwrite:
                    raise FileExistsError(f"BACZ archive already exists: {out_path}")
                if out_path.is_dir():
                    raise IsADirectoryError(f"Destination exists as a directory: {out_path}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self.path = out_path
            if self.compress:
                self._zstd = SeekableZstdFile(out_path, "wb", level=self.level, frame_size=self.frame_size)
                self._raw_fp = None
                self._close_raw = False
            else:
                self._zstd = None
                self._raw_fp = out_path.open("wb")
                self._close_raw = True
        elif hasattr(dest, "write"):
            self.path = None
            if self.compress:
                self._zstd = SeekableZstdFile(dest, "wb", level=self.level, frame_size=self.frame_size)
                self._raw_fp = None
            else:
                self._zstd = None
                self._raw_fp = dest
            self._close_raw = False
        else:
            raise TypeError("BatchWriter requires a destination file path or writable binary stream.")

        proto = batch_cls.empty()
        self._schema = BaczCodec.build_batch_schema(batch_cls, proto)
        self._shared_meta, self._extra_meta = BaczCodec.capture_batch_meta(proto)
        self._has_meta = False
        self._rg_row_starts = [0]
        self._rg_entries = []
        self._pending = []
        self._pending_rows = 0
        self._cur_off = 0
        self._write_raw(BaczCodec.BACZ_MAGIC)

    def _write_raw(self, data: Buffer) -> None:
        mv = memoryview(data).cast("B")
        n = len(mv)
        if n == 0:
            return
        if self._zstd is not None:
            self._zstd.write(mv)
        else:
            self._raw_fp.write(mv)
        self._cur_off += n

    def _emit_col_block(self, mv: Buffer) -> int:
        if self._zstd is not None and self._cur_off > 8:
            self._zstd.flush_frame()
        pad = (-self._cur_off) & 7
        if pad:
            self._write_raw(b"\x00" * pad)
        start = self._cur_off
        self._write_raw(mv)
        return start

    def _emit_meta_block(self, mv: Buffer) -> int:
        pad = (-self._cur_off) & 7
        if pad:
            self._write_raw(b"\x00" * pad)
        start = self._cur_off
        self._write_raw(mv)
        return start

    def _emit_one_rg(self, rg_batch: B) -> None:
        entries = BaczCodec.emit_row_group(rg_batch, self._schema, self._emit_col_block)
        self._rg_row_starts.append(self._rg_row_starts[-1] + len(rg_batch))
        self._rg_entries.append(entries)
        self.n_row_groups += 1

    def write(self, batch: B) -> int:
        r"""Buffer `batch` and emit complete `row_group_size`-record Row Groups as rows accumulate.

        Captures shared batch metadata (such as `Alphabet` or `_genetic_code`) from the first
        batch written, and automatically splits oversized batches or merges small chunks so
        emitted Row Groups stay uniform in size.

        Args:
            batch: Concrete `Batch` instance whose exact runtime class matches `batch_type`.

        Returns:
            Number of logical records accepted from `batch`.

        Raises:
            ValueError: If this writer has already been closed.
            TypeError: If `type(batch)` does not match `self.batch_type`.
        """
        if self.closed:
            raise ValueError("Cannot write to a closed BatchWriter.")
        if type(batch) is not self.batch_type:
            raise TypeError(f"Expected batch of exact type {self.batch_type.__name__}, got {type(batch).__name__}.")
        n = len(batch)
        if n == 0:
            if not self._has_meta:
                self._shared_meta, self._extra_meta = BaczCodec.capture_batch_meta(batch)
            return 0
        if not self._has_meta:
            self._schema = BaczCodec.build_batch_schema(self.batch_type, batch)
            self._shared_meta, self._extra_meta = BaczCodec.capture_batch_meta(batch)
            self._has_meta = True
        self._pending.append(batch)
        self._pending_rows += n
        self.n_rows += n
        rg_sz = self.row_group_size
        if self._pending_rows >= rg_sz:
            merged = self._pending[0] if len(self._pending) == 1 else self.batch_type.concat(self._pending)
            self._pending.clear()
            pos = 0
            tot = len(merged)
            while tot - pos >= rg_sz:
                sub = merged if (pos == 0 and tot == rg_sz) else merged[pos : pos + rg_sz]
                self._emit_one_rg(sub)
                pos += rg_sz
            if pos < tot:
                self._pending.append(merged[pos:])
            self._pending_rows = tot - pos
        return n

    def flush_row_group(self) -> None:
        r"""Emit any remaining buffered records (`< row_group_size`) immediately as a Row Group.

        Useful when callers want an explicit Row-Group boundary aligned with biological units
        (for example, one Row Group per isolate or project cohort) before continuing to write.

        Raises:
            ValueError: If this writer has already been closed.
        """
        if self.closed:
            raise ValueError("Cannot flush a closed BatchWriter.")
        if not self._pending:
            return
        rg_batch = self._pending[0] if len(self._pending) == 1 else self.batch_type.concat(self._pending)
        self._pending.clear()
        self._pending_rows = 0
        self._emit_one_rg(rg_batch)

    def close(self) -> None:
        r"""Flush buffered rows, emit the `.bacz` footer and 16-byte trailer, and finalize the seek table.

        Idempotent on repeated calls. Writes the schema/stream-table footer on its own
        Zstandard frame boundary (when compressed) so `BatchStore.open()` reads only the
        trailing footer frame in $O(1)$ disk I/O.
        """
        if self.closed:
            return
        try:
            self.flush_row_group()
            rg_starts_arr = np.array(self._rg_row_starts, dtype=np.int64)
            tbl_arr = (
                np.array(self._rg_entries, dtype=np.uint64)
                if self._rg_entries
                else np.empty((0, len(self._schema), 2), dtype=np.uint64)
            )
            fbuf = BaczCodec.pack_batch_footer(
                self.batch_type,
                self.n_rows,
                rg_starts_arr,
                self._schema,
                tbl_arr,
                self._shared_meta,
                self._extra_meta,
                self._emit_meta_block,
            )
            if self._zstd is not None:
                self._zstd.flush_frame()
            footer_off = self._cur_off
            self._write_raw(fbuf)
            self._write_raw(binstruct.pack("<QI4s", footer_off, len(fbuf), BaczCodec.TRAILER_MAGIC))
            if self._zstd is not None:
                self._zstd.close()
                self._zstd = None
            elif self._raw_fp is not None:
                if hasattr(self._raw_fp, "flush"):
                    self._raw_fp.flush()
                if self._close_raw:
                    self._raw_fp.close()
                self._raw_fp = None
        finally:
            self.closed = True

    def __enter__(self) -> Self:
        """Enter the context manager and return this writer."""
        return self

    def __exit__(self, exc_type: object, _exc: object, _tb: object) -> None:
        """Finalize on normal exit, or abort cleanly without emitting a footer if an exception occurred."""
        if exc_type is not None:
            self._pending.clear()
            self._pending_rows = 0
            if self._zstd is not None:
                if self._zstd._enc is not None:
                    self._zstd._enc.close_raw()
                    self._zstd._enc = None
                self._zstd._closed = True
                self._zstd = None
            if self._close_raw and self._raw_fp is not None:
                self._raw_fp.close()
                self._raw_fp = None
            self.closed = True
            return
        self.close()


class BatchStore[B: Batch[Any]](Struct):
    r"""Immutable single-file Parquet-style random-access [`Struct`][baclib.struct.Struct] over a `.bacz` archive.

    Opens any `.bacz` archive written by [`BatchWriter`][baclib.io.store.BatchWriter],
    [`BatchStore.from_batch`][baclib.io.store.BatchStore.from_batch], or `batch.save(...)` in
    $O(1)$ RAM by reading only the trailing `0x8F92EAB1` seek table and binary footer frame
    (or mapping uncompressed archives via OS `mmap`). Designed for cohort-scale bacterial
    sequence, annotation, and assembly graph stores exceeding RAM, `BatchStore` supports:

    - Scalar record cursor access (`store[i]`, `store[-1]`, `store[b"NC_000913.3"]`).
    - Contiguous and strided slices (`store[a:b]`, `store[a:b:s]`) across Row-Group boundaries.
    - Rayon-parallel multi-frame fancy integer, boolean mask, and byte-key gathering
      (`store[indices]`, `store[mask]`, `store[[b"dnaA", b"recA"]]`).
    - Column projection (`store.read_column("lengths")`) reading only target column frames.
    - Lazy $O(1)$ byte-key indexing (`store.key_index()`, `b"id" in store`) without
      decompressing sequence or feature payload streams.
    - Out-of-core Row-Group or fixed-window streaming (`store.iter_batches()`).

    Attributes:
        path: Backing filesystem path on disk, or `None` when opened from an in-memory buffer.
        batch_type: Concrete `Batch` subclass stored in this archive.
        n_rows: Total number of logical records across all Row Groups.
        n_row_groups: Number of Row Groups recorded in the archive footer.
        is_compressed: Whether the backing `.bacz` stream uses Seekable Zstandard compression
            (`False` when backed by uncompressed `mmap` or an uncompressed memory buffer).
    """

    path: Path | None
    batch_type: type[B]
    n_rows: int
    n_row_groups: int
    is_compressed: bool
    _zstd_rdr: ZstdReaderHandle | None = field(repr=False, compare=False, hash=False)
    _raw_buf: Any = field(repr=False, compare=False, hash=False)
    _mmap_obj: mmap.mmap | None = field(repr=False, compare=False, hash=False)
    _rg_row_starts: Types.Int64Array = field(repr=False, compare=False, hash=False)
    _schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]] = field(repr=False, compare=False, hash=False)
    _stream_idx: dict[str, int] = field(repr=False, compare=False, hash=False)
    _stream_table: Types.UInt64Array[int, int, int] = field(repr=False, compare=False, hash=False)
    _shared_vals: dict[str, Any] = field(repr=False, compare=False, hash=False)
    _extra_vals: dict[str, Any] = field(repr=False, compare=False, hash=False)
    _key_col: str | None = field(repr=False, compare=False, hash=False)
    _key_strip_ws: bool = field(repr=False, compare=False, hash=False)
    _key_skip_empty: bool = field(repr=False, compare=False, hash=False)
    _key_index: BytesIndex | None = field(default=None, init=False, repr=False, compare=False, hash=False)
    _is_closed: bool = field(default=False, init=False, repr=False, compare=False, hash=False)

    @staticmethod
    def _detect_key_column(cls: type[Batch[Any]]) -> tuple[str | None, bool, bool]:
        if issubclass(cls, KeyedBase):
            kf = cls._key_field
            if getattr(cls, "_IS_GRAPH_BATCH", False):
                rec_fields: tuple[str, ...] = getattr(cls, "_record_fields", ())
                if kf in rec_fields and cls._field_dtypes[kf].kind == "S":
                    return kf, bool(cls._key_strip_whitespace), bool(cls._key_skip_empty)
            elif kf in cls._field_dtypes and cls._field_dtypes[kf].kind == "S":
                return kf, bool(cls._key_strip_whitespace), bool(cls._key_skip_empty)
        if getattr(cls, "_IS_GRAPH_BATCH", False):
            rec_fields = getattr(cls, "_record_fields", ())
            for cand in ("ids", "codes", "names", "network_ids"):
                if cand in rec_fields and cls._field_dtypes[cand].kind == "S":
                    return cand, False, False
            return None, False, False
        if "ids" in cls._field_dtypes and cls._field_dtypes["ids"].kind == "S":
            return "ids", False, False
        if "seqs" in cls._nested_fields:
            seq_cls = cls._nested_fields["seqs"]
            if "ids" in seq_cls._field_dtypes and seq_cls._field_dtypes["ids"].kind == "S":
                return "seqs.ids", False, False
        return None, False, False

    @classmethod
    def from_batch(
        cls,
        path: str | Path,
        batch: B,
        *,
        row_group_size: int = 65_536,
        compress: bool = True,
        level: int = 3,
        frame_size: int = 65_536,
        overwrite: bool = True,
    ) -> BatchStore[B]:
        r"""Write `batch` to a single-file `.bacz` archive at `path` and open it as a `BatchStore`.

        Args:
            path: Destination `.bacz` file path on disk.
            batch: Concrete columnar `Batch` instance to persist.
            row_group_size: Number of logical records per Row Group (default `65_536`).
            compress: Whether to wrap the archive in Seekable Zstandard frames (default `True`).
            level: Zstandard compression level when `compress=True` (default `3`).
            frame_size: Target uncompressed byte budget per Zstandard frame (default `65_536`).
            overwrite: Whether to overwrite an existing file at `path` (default `True`).

        Returns:
            Open [`BatchStore`][baclib.io.store.BatchStore] handle bound to `path`.

        Examples:
            ```python
            from pathlib import Path
            from baclib.io.store import BatchStore
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts([b"dnaA", b"recA"], [b"ATGTCACTTTCG", b"ATGGCTATCGAC"])
            with BatchStore.from_batch(Path("genes.bacz"), seqs, compress=False) as store:
                assert not store.is_compressed
                assert store[0].id == b"dnaA"
            ```
        """
        with BatchWriter(
            path,
            type(batch),
            row_group_size=row_group_size,
            compress=compress,
            level=level,
            frame_size=frame_size,
            overwrite=overwrite,
        ) as writer:
            writer.write(batch)
        return cls.open(path, type(batch))

    @classmethod
    def _build_from_sources(
        cls,
        path: Path | None,
        batch_cls: type[B] | None,
        zstd_rdr: ZstdReaderHandle | None,
        raw_buf: Any,
        mmap_obj: mmap.mmap | None,
    ) -> BatchStore[B]:
        if zstd_rdr is not None:
            total_sz = zstd_rdr.uncomp_size
            hdr8 = NativeZstd.reader_read_at(zstd_rdr, 0, 8)
            if hdr8 != BaczCodec.BACZ_MAGIC:
                zstd_rdr.close_raw()
                raise ValueError("Decompressed Zstandard stream does not carry a BACZ header.")
            tail16 = NativeZstd.reader_read_at(zstd_rdr, total_sz - 16, 16)
            f_off, f_len = BaczCodec.parse_trailer(total_sz, tail16)
            f_bytes = NativeZstd.reader_read_at(zstd_rdr, f_off, f_len)
            f_mv = memoryview(f_bytes)

            def read_meta_block(off: int, nbytes: int) -> Buffer:
                return NativeZstd.reader_read_at(zstd_rdr, off, nbytes)
        else:
            mv_all = memoryview(raw_buf).cast("B")
            total_sz = len(mv_all)
            if total_sz < 24 or bytes(mv_all[:8]) != BaczCodec.BACZ_MAGIC:
                if mmap_obj is not None:
                    mmap_obj.close()
                raise ValueError("Invalid uncompressed BACZ archive header.")
            f_off, f_len = BaczCodec.parse_trailer(total_sz, mv_all[total_sz - 16 :])
            f_mv = mv_all[f_off : f_off + f_len]

            def read_meta_block(off: int, nbytes: int) -> Buffer:
                return mv_all[off : off + nbytes]

        if int(f_mv[0]) != BaczCodec.MODE_BATCH:
            if zstd_rdr is not None:
                zstd_rdr.close_raw()
            if mmap_obj is not None:
                mmap_obj.close()
            raise TypeError("BACZ archive contains a scalar Struct snapshot, not a Batch; use Struct.load() instead.")

        resolved_cls, n_rows, rg_starts, schema, tbl, shared_vals, extra_vals = BaczCodec.unpack_batch_footer(
            f_mv, read_meta_block
        )
        if not isinstance(resolved_cls, type) or not issubclass(resolved_cls, Batch):
            raise TypeError(f"Decoded BACZ type {resolved_cls!r} is not a Batch subclass.")
        if batch_cls is not None and not issubclass(resolved_cls, batch_cls):
            raise TypeError(
                f"Store contains {resolved_cls.__name__}, incompatible with requested {batch_cls.__name__}."
            )

        stream_idx = {name: i for i, (name, _, _) in enumerate(schema)}
        key_col, key_strip_ws, key_skip_empty = cls._detect_key_column(resolved_cls)
        return cls(
            path=path,
            batch_type=resolved_cls,
            n_rows=n_rows,
            n_row_groups=len(rg_starts) - 1,
            is_compressed=zstd_rdr is not None,
            _zstd_rdr=zstd_rdr,
            _raw_buf=raw_buf,
            _mmap_obj=mmap_obj,
            _rg_row_starts=rg_starts,
            _schema=schema,
            _stream_idx=stream_idx,
            _stream_table=tbl,
            _shared_vals=shared_vals,
            _extra_vals=extra_vals,
            _key_col=key_col,
            _key_strip_ws=key_strip_ws,
            _key_skip_empty=key_skip_empty,
        )

    @classmethod
    def open(cls, path: str | Path, batch_cls: type[B] | None = None) -> BatchStore[B]:
        r"""Open a single-file `.bacz` archive on disk in $O(1)$ RAM.

        Detects Seekable Zstandard compression automatically from the leading 4-byte magic
        (`\x28\xb5\x2f\xfd`); uncompressed archives are mapped read-only via OS `mmap`.

        Args:
            path: Path to an existing `.bacz` archive written in `MODE_BATCH`.
            batch_cls: Optional expected `Batch` class (or base class) checked against the
                stored schema on open.

        Returns:
            Open [`BatchStore`][baclib.io.store.BatchStore] handle.

        Raises:
            FileNotFoundError: If `path` does not exist or is not a regular file.
            ValueError: If the archive header, trailer, or seek table is missing or corrupt.
            TypeError: If the archive stores a scalar `Struct` snapshot or a `Batch` class
                incompatible with `batch_cls`.
        """
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(in_path)
        with in_path.open("rb") as fh:
            hdr4 = fh.read(4)
            if hdr4 == BaczCodec.ZSTD_MAGIC:
                rdr = NativeZstd.reader_open_path(in_path)
                if rdr is None:
                    raise ValueError(f"Zstandard file at {in_path} is missing a 0x8F92EAB1 seek table.")
                return cls._build_from_sources(in_path, batch_cls, rdr, None, None)
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        return cls._build_from_sources(in_path, batch_cls, None, mm, mm)

    @classmethod
    def from_bytes(
        cls,
        data: Buffer,
        batch_cls: type[B] | None = None,
        *,
        compressed: bool | None = None,
    ) -> BatchStore[B]:  # type: ignore[override]
        r"""Open an in-memory `.bacz` buffer as a seekable `BatchStore` without full decompression.

        Args:
            data: PEP 688 byte buffer holding a compressed (seekable `.zst`) or uncompressed
                `.bacz` archive.
            batch_cls: Optional expected `Batch` subclass verified against the stored type.
            compressed: Optional explicit flag overriding leading magic-byte auto-detection.

        Returns:
            Open [`BatchStore`][baclib.io.store.BatchStore] backed by `data`.

        Raises:
            ValueError: If `data` is missing a `0x8F92EAB1` seek table or carries invalid
                `.bacz` framing.
            TypeError: If the stored type is incompatible with `batch_cls`.
        """
        mv = memoryview(data).cast("B")
        is_zst = bytes(mv[:4]) == BaczCodec.ZSTD_MAGIC if compressed is None else bool(compressed)
        if is_zst:
            rdr = NativeZstd.reader_open_bytes(mv)
            if rdr is None:
                raise ValueError("In-memory Zstandard buffer is missing a 0x8F92EAB1 seek table.")
            return cls._build_from_sources(None, batch_cls, rdr, None, None)
        return cls._build_from_sources(None, batch_cls, None, data, None)

    def to_bytes(self, *, compress: bool = True, level: int = 3, frame_size: int = 65_536) -> bytes:
        """Materialize and re-encode this store as a single `.bacz` byte buffer.

        Args:
            compress: Whether to apply Seekable Zstandard compression (default `True`).
            level: Zstandard compression level when `compress=True`.
            frame_size: Uncompressed bytes per independent Zstandard frame.

        Returns:
            Serialized `.bacz` archive as `bytes`.
        """
        return self.to_batch().to_bytes(compress=compress, level=level, frame_size=frame_size)

    def save(self, path: str | Path, *, compress: bool = True) -> None:
        """Materialize and write this store's batch to a `.bacz` file at `path`.

        Args:
            path: Destination file path on disk.
            compress: Whether to compress the output archive with Seekable Zstandard.
        """
        self.to_batch().save(path, compress=compress)

    def _check_open(self) -> None:
        if self._is_closed:
            raise ValueError("Operation on closed BatchStore.")

    @property
    def closed(self) -> bool:
        """Whether this store has been closed and its native reader / `mmap` handles released."""
        return self._is_closed

    @property
    def streams(self) -> tuple[str, ...]:
        r"""Tuple of physical column stream names stored inside each Row Group."""
        return tuple(name for name, _, _ in self._schema)

    def __len__(self) -> int:
        """Return total number of logical records across all Row Groups."""
        return self.n_rows

    def _gather_raw_bytes(self, offs_u64: Types.UInt64Array, lens_u32: Types.UInt32Array) -> Buffer:
        if len(offs_u64) == 0:
            return b""
        if self._zstd_rdr is not None:
            return NativeZstd.reader_gather_ranges(self._zstd_rdr, offs_u64, lens_u32)
        mv = memoryview(self._raw_buf).cast("B")
        if len(offs_u64) == 1:
            o0 = int(offs_u64[0])
            return mv[o0 : o0 + int(lens_u32[0])]
        return b"".join(
            bytes(mv[int(o) : int(o) + int(ln)]) for o, ln in zip(offs_u64.tolist(), lens_u32.tolist(), strict=True)
        )

    def read_column(self, name: str) -> np.ndarray[Any, Any]:
        r"""Project a single physical or `|S` byte-string column across all Row Groups.

        Reads only the column's frames without decompressing unrelated streams (for example,
        computing genome length histograms or filtering by `ids` without touching sequence
        bytes). Automatically reconstructs global cumulative offsets (`offsets`,
        `node_offsets`, `edge_offsets`, auxiliary `indptr`) and globally rebased
        `edge_targets` across Row-Group boundaries, and repacks split `|S` columns
        (`.__bytes__` / `.__lengths__`) via Rust `arrow_pack_fixed_bytes`.

        Args:
            name: Physical stream name in `self.streams`, dotted nested column name (such as
                `"seqs.ids"`), or logical `|S` byte-string column name (such as `"ids"`).

        Returns:
            Contiguous read-only NumPy array containing all values of column `name` across the
            entire store.

        Raises:
            ValueError: If the store is closed.
            KeyError: If `name` does not match any physical or `|S` column in the schema.

        Examples:
            ```python
            from baclib.io.store import BatchStore
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts([b"c1", b"c2"], [b"ATGC", b"ATGCATGC"])
            with BatchStore.from_bytes(seqs.to_bytes(), Seqs) as store:
                assert store.read_column("ids").tolist() == [b"c1", b"c2"]
                assert store.read_column("lengths").tolist() == [4, 8]
            ```
        """
        self._check_open()
        if name in self._stream_idx:
            if (name == "node_offsets" or name.endswith(".node_offsets")) and f"{name[:-7]}lengths" in self._stream_idx:
                arr = np.cumulative_sum(
                    self.read_column(f"{name[:-7]}lengths").astype(np.int64, copy=False),
                    dtype=np.int64,
                    include_initial=True,
                )
                arr.flags.writeable = False
                return arr
            if f"{name}_lengths" in self._stream_idx:
                arr = np.cumulative_sum(
                    self.read_column(f"{name}_lengths").astype(np.int64, copy=False),
                    dtype=np.int64,
                    include_initial=True,
                )
                arr.flags.writeable = False
                return arr
            if (
                name in ("offsets", "edge_offsets") or name.endswith((".offsets", ".edge_offsets"))
            ) and f"{name[:-7]}lengths" in self._stream_idx:
                lens_i32 = self.read_column(f"{name[:-7]}lengths")
                offs_i64 = (
                    np.cumulative_sum(lens_i32[:-1].astype(np.int64, copy=False), dtype=np.int64, include_initial=True)
                    if len(lens_i32) > 0
                    else Types.EMPTY_I64
                )
                offs_i64.flags.writeable = False
                return offs_i64

        if (sid := self._stream_idx.get(name)) is not None:
            _, dt, inner = self._schema[sid]
            if self.n_row_groups == 0:
                arr = np.empty((0, *inner), dtype=dt)
                arr.flags.writeable = False
                return arr
            stride = BaczCodec.row_stride(dt, inner)
            counts = self._stream_table[:, sid, 1]
            tot_items = int(np.sum(counts, dtype=np.uint64))
            if tot_items == 0 or stride == 0:
                arr = np.empty((tot_items, *inner), dtype=dt)
                arr.flags.writeable = False
                return arr
            offs_l: list[int] = []
            lens_l: list[int] = []
            for g in range(self.n_row_groups):
                rem = int(counts[g]) * stride
                cur = int(self._stream_table[g, sid, 0])
                while rem > 0:
                    ch = min(rem, BaczCodec.MAX_CHUNK_U32)
                    offs_l.append(cur)
                    lens_l.append(ch)
                    cur += ch
                    rem -= ch
            raw = self._gather_raw_bytes(np.array(offs_l, dtype=np.uint64), np.array(lens_l, dtype=np.uint32))
            arr = np.frombuffer(raw, dtype=dt).reshape((tot_items, *inner))
            if (
                self.n_row_groups > 1
                and (name == "edge_targets" or name.endswith(".edge_targets"))
                and (nt_sid := self._stream_idx.get(f"{name[:-12]}node_types")) is not None
            ):
                v_counts = self._stream_table[:, nt_sid, 1].astype(np.uint64)
                v_starts = np.zeros(self.n_row_groups, dtype=np.uint32)
                v_starts[1:] = np.cumsum(v_counts[:-1], dtype=np.uint64).astype(np.uint32)
                arr = arr + np.repeat(v_starts, counts.astype(np.int64))
            arr.flags.writeable = False
            return arr

        if f"{name}.__lengths__" in self._stream_idx:
            lens_i32 = self.read_column(f"{name}.__lengths__").astype(np.int32, copy=False)
            n_items = len(lens_i32)
            if n_items == 0:
                return Types.EMPTY_BYTES
            raw_u8 = self.read_column(f"{name}.__bytes__")
            max_w = max(1, int(np.max(lens_i32)))
            if len(raw_u8) == 0:
                z = np.zeros(n_items, dtype=f"|S{max_w}")
                z.flags.writeable = False
                return z
            loc_offs = RaggedBatch.lengths_to_offsets(lens_i32)
            packed = Native.arrow_pack_fixed_bytes(loc_offs, lens_i32, raw_u8, max_w)
            arr = packed.view(f"|S{max_w}").reshape((n_items,))
            arr.flags.writeable = False
            return arr

        raise KeyError(f"Unknown BatchStore column {name!r}; available streams: {self.streams}")

    def _attach_extras(self, batch: Any) -> B:
        if (gc := self._extra_vals.get("_genetic_code")) is not None and callable(
            fn := getattr(batch, "with_genetic_code", None)
        ):
            return fn(gc)  # type: ignore[no-any-return]
        return batch  # type: ignore[no-any-return]

    @staticmethod
    def _expand_spans_i64(offs_i64: Types.Int64Array, lens_i32: Types.Int32Array, total_elems: int) -> Types.Int64Array:
        if total_elems == 0:
            return Types.EMPTY_I64
        nz = lens_i32 > 0
        o_nz = offs_i64[nz]
        l_nz = lens_i32[nz]
        starts_out = np.empty(len(l_nz), dtype=np.int64)
        starts_out[0] = 0
        if len(l_nz) > 1:
            np.cumsum(l_nz[:-1], dtype=np.int64, out=starts_out[1:])
        idx = np.ones(total_elems, dtype=np.int64)
        idx[0] = o_nz[0]
        if len(o_nz) > 1:
            idx[starts_out[1:]] = o_nz[1:] - (o_nz[:-1] + l_nz[:-1]) + 1
        np.cumsum(idx, dtype=np.int64, out=idx)
        return idx

    def _empty_field_val(self, node_cls: type[Any], prefix: str, field_name: str) -> Any:
        if field_name in node_cls._field_dtypes:
            dt = node_cls._field_dtypes[field_name]
            if dt.kind == "S":
                return Types.EMPTY_BYTES
            _, _, inner = self._schema[self._stream_idx[f"{prefix}{field_name}"]]
            return np.empty((0, *inner), dtype=dt)
        return self._empty_node(node_cls._nested_fields[field_name], f"{prefix}{field_name}.")

    def _empty_node(self, node_cls: type[Any], prefix: str) -> Batch[Any]:
        if getattr(node_cls, "_IS_GRAPH_BATCH", False):
            base = node_cls.empty()
            if node_cls._shared_fields:
                return base.replace(**{f: self._shared_vals[f"{prefix}{f}"] for f in node_cls._shared_fields})
            return base
        kw: dict[str, Any] = {f: self._shared_vals[f"{prefix}{f}"] for f in node_cls._shared_fields}
        sh = node_cls._shared_fields_set
        for f, dt in node_cls._field_dtypes.items():
            if f in sh:
                continue
            if dt.kind == "S":
                kw[f] = Types.EMPTY_BYTES
            elif issubclass(node_cls, RaggedBatch) and f in ("offsets", "lengths"):
                kw[f] = Types.EMPTY_I32
            else:
                _, _, inner = self._schema[self._stream_idx[f"{prefix}{f}"]]
                kw[f] = np.empty((0, *inner), dtype=dt)
        for f, child_cls in node_cls._nested_fields.items():
            if f not in sh:
                kw[f] = self._empty_node(child_cls, f"{prefix}{f}.")
        return node_cls(**kw)

    def _nested_rg_has_rows(self, child_cls: type[Any], prefix: str, rg_s2: Types.UInt64Array) -> bool:
        cs = BaczCodec.first_count_stream(child_cls, prefix)
        return True if cs is None else int(rg_s2[self._stream_idx[cs], 1]) > 0

    def _read_rg_span_fields(
        self,
        node_cls: type[Any],
        prefix: str,
        field_names: tuple[str, ...],
        rg_s2: Types.UInt64Array,
        offs_i64: Types.Int64Array,
        lens_i32: Types.Int32Array,
        tot: int,
        contiguous: bool,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if tot == 0:
            for f in field_names:
                out[f] = self._empty_field_val(node_cls, prefix, f)
            return out
        if contiguous:
            sl = (int(offs_i64[0]), tot)
            for f in field_names:
                if f in node_cls._field_dtypes:
                    out[f] = self._read_rg_col(rg_s2, f"{prefix}{f}", node_cls._field_dtypes[f], sl)
                else:
                    c_cls = node_cls._nested_fields[f]
                    out[f] = (
                        self._materialize_rg_node(c_cls, f"{prefix}{f}.", rg_s2, sl)
                        if self._nested_rg_has_rows(c_cls, f"{prefix}{f}.", rg_s2)
                        else self._empty_node(c_cls, f"{prefix}{f}.")
                    )
            return out
        exp: Types.Int64Array | None = None
        for f in field_names:
            if f in node_cls._field_dtypes:
                dt = node_cls._field_dtypes[f]
                if dt.kind == "S":
                    if exp is None:
                        exp = self._expand_spans_i64(offs_i64, lens_i32, tot)
                    out[f] = self._read_rg_fixed_bytes(rg_s2, f"{prefix}{f}", exp)
                else:
                    arr = self._read_rg_ragged(rg_s2, f"{prefix}{f}", offs_i64, lens_i32, tot)
                    out[f] = arr if arr.dtype == dt else arr.astype(dt, copy=False)
            else:
                c_cls = node_cls._nested_fields[f]
                if not self._nested_rg_has_rows(c_cls, f"{prefix}{f}.", rg_s2):
                    out[f] = self._empty_node(c_cls, f"{prefix}{f}.")
                else:
                    if exp is None:
                        exp = self._expand_spans_i64(offs_i64, lens_i32, tot)
                    out[f] = self._materialize_rg_node(c_cls, f"{prefix}{f}.", rg_s2, exp)
        return out

    def _materialize_rg_graph(
        self,
        node_cls: type[Any],
        prefix: str,
        rg_s2: Types.UInt64Array,
        sel: tuple[int, int] | Types.Int64Array,
    ) -> Batch[Any]:
        kw: dict[str, Any] = {f: self._shared_vals[f"{prefix}{f}"] for f in node_cls._shared_fields}
        for f in node_cls._record_fields:
            kw[f] = self._read_rg_col(rg_s2, f"{prefix}{f}", node_cls._field_dtypes[f], sel)
        for f, child_cls in node_cls._record_nested_fields.items():
            kw[f] = (
                self._materialize_rg_node(child_cls, f"{prefix}{f}.", rg_s2, sel)
                if self._nested_rg_has_rows(child_cls, f"{prefix}{f}.", rg_s2)
                else self._empty_node(child_cls, f"{prefix}{f}.")
            )
        n_offs = self._read_rg_dense(rg_s2, f"{prefix}node_offsets", sel)
        n_lens = self._read_rg_dense(rg_s2, f"{prefix}node_lengths", sel).astype(np.int32, copy=False)
        e_offs = self._read_rg_dense(rg_s2, f"{prefix}edge_offsets", sel)
        e_lens = self._read_rg_dense(rg_s2, f"{prefix}edge_lengths", sel).astype(np.int32, copy=False)
        tot_v, tot_e = int(np.sum(n_lens, dtype=np.int64)), int(np.sum(e_lens, dtype=np.int64))
        new_no = np.cumulative_sum(n_lens.astype(np.uint32), dtype=np.uint32, include_initial=True)
        kw["node_offsets"] = new_no
        contig = isinstance(sel, tuple)

        def read_u32(col: str, offs: Types.Int64Array, lens: Types.Int32Array, tot: int) -> Types.UInt32Array:
            raw = (
                self._read_rg_dense(rg_s2, col, (int(offs[0]), tot))
                if contig
                else self._read_rg_ragged(rg_s2, col, offs, lens, tot)
            )
            return raw.astype(np.uint32, copy=False)

        if tot_v == 0:
            kw["node_types"] = kw["edge_targets"] = kw["edge_types"] = Types.EMPTY_U32
            kw["edge_indptr"] = Types.ZERO_INDPTR_U32
        else:
            kw["node_types"] = read_u32(f"{prefix}node_types", n_offs, n_lens, tot_v)
            degs = read_u32(f"{prefix}node_degrees", n_offs, n_lens, tot_v)
            kw["edge_indptr"] = np.cumulative_sum(degs, dtype=np.uint32, include_initial=True)
            if tot_e == 0:
                kw["edge_targets"] = kw["edge_types"] = Types.EMPTY_U32
            else:
                raw_tg = read_u32(f"{prefix}edge_targets", e_offs, e_lens, tot_e)
                if contig:
                    v_start = int(n_offs[0])
                    kw["edge_targets"] = raw_tg if v_start == 0 else (raw_tg - np.uint32(v_start))
                else:
                    delta = np.repeat(new_no[:-1].astype(np.int64) - n_offs, e_lens)
                    kw["edge_targets"] = (raw_tg.astype(np.int64) + delta).astype(np.uint32)
                kw["edge_types"] = read_u32(f"{prefix}edge_types", e_offs, e_lens, tot_e)
        kw.update(
            self._read_rg_span_fields(node_cls, prefix, node_cls._node_fields, rg_s2, n_offs, n_lens, tot_v, contig)
        )
        kw.update(
            self._read_rg_span_fields(node_cls, prefix, node_cls._edge_fields, rg_s2, e_offs, e_lens, tot_e, contig)
        )
        for ip_f, ch_f in node_cls._aux_indptr_fields:
            p_offs = self._read_rg_dense(rg_s2, f"{prefix}{ip_f}", sel)
            p_lens = self._read_rg_dense(rg_s2, f"{prefix}{ip_f}_lengths", sel).astype(np.int32, copy=False)
            kw[ip_f] = np.cumulative_sum(p_lens.astype(np.uint32), dtype=np.uint32, include_initial=True)
            kw.update(
                self._read_rg_span_fields(
                    node_cls, prefix, (ch_f,), rg_s2, p_offs, p_lens, int(np.sum(p_lens, dtype=np.int64)), contig
                )
            )
        return node_cls(**kw)

    def _read_rg_dense(
        self,
        rg_s2: Types.UInt64Array,
        s_name: str,
        sel: tuple[int, int] | Types.Int64Array,
    ) -> np.ndarray[Any, Any]:
        sid = self._stream_idx[s_name]
        _, dt, inner = self._schema[sid]
        base_off = int(rg_s2[sid, 0])
        stride = BaczCodec.row_stride(dt, inner)
        if isinstance(sel, tuple):
            st, cnt = sel
            if cnt <= 0 or stride == 0:
                arr = np.empty((max(cnt, 0), *inner), dtype=dt)
                arr.flags.writeable = False
                return arr
            cur = base_off + st * stride
            rem = cnt * stride
            offs_l: list[int] = []
            lens_l: list[int] = []
            while rem > 0:
                ch = min(rem, BaczCodec.MAX_CHUNK_U32)
                offs_l.append(cur)
                lens_l.append(ch)
                cur += ch
                rem -= ch
            raw = self._gather_raw_bytes(np.array(offs_l, dtype=np.uint64), np.array(lens_l, dtype=np.uint32))
            arr = np.frombuffer(raw, dtype=dt).reshape((cnt, *inner))
            arr.flags.writeable = False
            return arr
        if len(sel) == 0 or stride == 0:
            arr = np.empty((len(sel), *inner), dtype=dt)
            arr.flags.writeable = False
            return arr
        offs_u64 = np.uint64(base_off) + sel.astype(np.uint64) * np.uint64(stride)
        lens_u32 = np.full(len(sel), stride, dtype=np.uint32)
        raw = self._gather_raw_bytes(offs_u64, lens_u32)
        arr = np.frombuffer(raw, dtype=dt).reshape((len(sel), *inner))
        arr.flags.writeable = False
        return arr

    def _read_rg_ragged(
        self,
        rg_s2: Types.UInt64Array,
        s_name: str,
        offs_i64: Types.Int64Array,
        lens_i32: Types.Int32Array,
        tot: int,
    ) -> np.ndarray[Any, Any]:
        sid = self._stream_idx[s_name]
        _, dt, inner = self._schema[sid]
        base_off = int(rg_s2[sid, 0])
        stride = BaczCodec.row_stride(dt, inner)
        if tot == 0 or stride == 0:
            arr = np.empty((tot, *inner), dtype=dt)
            arr.flags.writeable = False
            return arr
        nz = lens_i32 > 0
        b_offs = np.uint64(base_off) + offs_i64[nz].astype(np.uint64) * np.uint64(stride)
        b_lens = lens_i32[nz].astype(np.uint64) * np.uint64(stride)
        if bool(np.any(b_lens > BaczCodec.MAX_CHUNK_U32)):
            o_parts: list[int] = []
            l_parts: list[int] = []
            for bo, bl in zip(b_offs.tolist(), b_lens.tolist(), strict=True):
                cur, rem = int(bo), int(bl)
                while rem > 0:
                    ch = min(rem, BaczCodec.MAX_CHUNK_U32)
                    o_parts.append(cur)
                    l_parts.append(ch)
                    cur += ch
                    rem -= ch
            raw = self._gather_raw_bytes(np.array(o_parts, dtype=np.uint64), np.array(l_parts, dtype=np.uint32))
        else:
            raw = self._gather_raw_bytes(b_offs, b_lens.astype(np.uint32))
        arr = np.frombuffer(raw, dtype=dt).reshape((tot, *inner))
        arr.flags.writeable = False
        return arr

    def _read_rg_fixed_bytes(
        self,
        rg_s2: Types.UInt64Array,
        col_key: str,
        sel: tuple[int, int] | Types.Int64Array,
    ) -> Types.BytesArray:
        offs_i64 = self._read_rg_dense(rg_s2, f"{col_key}.__offsets__", sel)
        lens_i32 = self._read_rg_dense(rg_s2, f"{col_key}.__lengths__", sel).astype(np.int32, copy=False)
        n_items = len(lens_i32)
        if n_items == 0:
            return Types.EMPTY_BYTES
        tot_b = int(np.sum(lens_i32, dtype=np.int64))
        max_w = max(1, int(np.max(lens_i32)))
        if tot_b == 0:
            z = np.zeros(n_items, dtype=f"|S{max_w}")
            z.flags.writeable = False
            return z
        packed_u8 = self._read_rg_ragged(rg_s2, f"{col_key}.__bytes__", offs_i64, lens_i32, tot_b)
        loc_offs = RaggedBatch.lengths_to_offsets(lens_i32)
        packed = Native.arrow_pack_fixed_bytes(loc_offs, lens_i32, packed_u8, max_w)
        arr = packed.view(f"|S{max_w}").reshape((n_items,))
        arr.flags.writeable = False
        return arr

    def _read_rg_col(
        self,
        rg_s2: Types.UInt64Array,
        col_key: str,
        dt: np.dtype[Any],
        sel: tuple[int, int] | Types.Int64Array,
    ) -> np.ndarray[Any, Any]:
        if dt.kind == "S":
            return self._read_rg_fixed_bytes(rg_s2, col_key, sel)
        arr = self._read_rg_dense(rg_s2, col_key, sel)
        return arr if arr.dtype == dt else arr.astype(dt, copy=False)

    def _materialize_rg_node(
        self,
        node_cls: type[Batch[Any]],
        prefix: str,
        rg_s2: Types.UInt64Array,
        sel: tuple[int, int] | Types.Int64Array,
    ) -> Batch[Any]:
        k = sel[1] if isinstance(sel, tuple) else len(sel)
        if k == 0:
            return self._empty_node(node_cls, prefix)
        if getattr(node_cls, "_IS_GRAPH_BATCH", False):
            return self._materialize_rg_graph(node_cls, prefix, rg_s2, sel)

        kwargs: dict[str, Any] = {f: self._shared_vals[f"{prefix}{f}"] for f in node_cls._shared_fields}
        if not issubclass(node_cls, RaggedBatch):
            sh = node_cls._shared_fields_set
            for f, dt in node_cls._field_dtypes.items():
                if f not in sh:
                    kwargs[f] = self._read_rg_col(rg_s2, f"{prefix}{f}", dt, sel)
            for f, child_cls in node_cls._nested_fields.items():
                if f not in sh:
                    kwargs[f] = self._materialize_rg_node(child_cls, f"{prefix}{f}.", rg_s2, sel)
            return node_cls(**kwargs)

        for f in node_cls._record_fields:
            kwargs[f] = self._read_rg_col(rg_s2, f"{prefix}{f}", node_cls._field_dtypes[f], sel)
        for f, child_cls in node_cls._record_nested_fields.items():
            kwargs[f] = self._materialize_rg_node(child_cls, f"{prefix}{f}.", rg_s2, sel)

        offs_i64 = self._read_rg_dense(rg_s2, f"{prefix}offsets", sel)
        lens_i32 = self._read_rg_dense(rg_s2, f"{prefix}lengths", sel).astype(np.int32, copy=False)
        tot_elems = int(np.sum(lens_i32, dtype=np.int64))
        if tot_elems > 2_147_483_647:
            raise OverflowError(f"Materialized RaggedBatch slice exceeds int32 limit ({tot_elems} > 2,147,483,647).")
        kwargs["offsets"] = RaggedBatch.lengths_to_offsets(lens_i32)
        kwargs["lengths"] = lens_i32
        r_fields = (*node_cls._ragged_array_fields, *node_cls._ragged_nested_fields)
        kwargs.update(
            self._read_rg_span_fields(
                node_cls, prefix, r_fields, rg_s2, offs_i64, lens_i32, tot_elems, isinstance(sel, tuple)
            )
        )
        return node_cls(**kwargs)

    def _materialize_rg(self, g: int, sel: tuple[int, int] | Types.Int64Array) -> B:
        rg_s2 = self._stream_table[g] if self.n_row_groups > 0 else np.zeros((len(self._schema), 2), dtype=np.uint64)
        return cast(B, self._materialize_rg_node(self.batch_type, "", rg_s2, sel))

    def read_range(self, start: int, count: int) -> B:
        r"""Materialize `count` contiguous records starting at 0-based `start` across touched Row Groups.

        Locates the first and last intersecting Row Groups via $O(\log R)$ binary search over
        `rg_row_starts` and reads only the overlapping sub-ranges from those Row Groups.

        Args:
            start: 0-based inclusive start record index (`0 <= start <= n_rows`).
            count: Number of contiguous records to materialize (`count >= 0`,
                `start + count <= n_rows`).

        Returns:
            Concrete `Batch` `B` containing `count` records (with any stored `_genetic_code`
            metadata attached).

        Raises:
            ValueError: If the store is closed.
            IndexError: If `[start : start + count]` falls outside `[0, n_rows]`.
        """
        self._check_open()
        if start < 0 or count < 0 or start + count > self.n_rows:
            raise IndexError(f"Range [{start}:{start + count}] out of bounds for BatchStore of length {self.n_rows}.")
        if count == 0:
            return self._attach_extras(self._materialize_rg(0, (0, 0)))
        end = start + count
        rs = self._rg_row_starts
        g_first = int(np.searchsorted(rs[1:], start, side="right"))
        g_last = int(np.searchsorted(rs[1:], end - 1, side="right"))
        if g_first == g_last:
            return self._attach_extras(self._materialize_rg(g_first, (start - int(rs[g_first]), count)))
        parts = [
            self._materialize_rg(
                g, (max(start, int(rs[g])) - int(rs[g]), min(end, int(rs[g + 1])) - max(start, int(rs[g])))
            )
            for g in range(g_first, g_last + 1)
        ]
        return self._attach_extras(self.batch_type.concat(parts))

    def _gather_indices(self, idx_i64: Types.Int64Array) -> B:
        if len(idx_i64) == 0:
            return self.read_range(0, 0)
        if self.n_row_groups == 1:
            return self._attach_extras(self._materialize_rg(0, idx_i64))
        rs = self._rg_row_starts
        rg_ids = np.searchsorted(rs[1:], idx_i64, side="right")
        uniq_rgs = np.unique(rg_ids)
        if len(uniq_rgs) == 1:
            g0 = int(uniq_rgs[0])
            return self._attach_extras(self._materialize_rg(g0, idx_i64 - rs[g0]))
        parts: list[B] = []
        pos_parts: list[Types.Int64Array] = []
        for g in uniq_rgs.tolist():
            pos = np.flatnonzero(rg_ids == g)
            parts.append(self._materialize_rg(int(g), idx_i64[pos] - rs[int(g)]))
            pos_parts.append(pos)
        merged = self.batch_type.concat(parts)
        order = np.concatenate(pos_parts)
        inv_perm = np.empty(len(idx_i64), dtype=np.int32)
        inv_perm[order] = np.arange(len(idx_i64), dtype=np.int32)
        return self._attach_extras(merged[inv_perm])

    def key_index(self) -> BytesIndex:
        r"""Lazily project the primary identifier column and build an $O(1)$ `BytesIndex`.

        Projects only the detected primary key column (`ids`, `names`, `seqs.ids`, or graph
        record ID column) on first invocation and caches the resulting
        [`BytesIndex`][baclib.hashing.BytesIndex] on the store instance without inflating
        sequence, coordinate, or graph payload columns.

        Returns:
            Cached [`BytesIndex`][baclib.hashing.BytesIndex] mapping byte identifiers to
            0-based record positions.

        Raises:
            ValueError: If the store is closed.
            TypeError: If `batch_type` does not declare a byte-key identifier column.
        """
        self._check_open()
        if self._key_col is None:
            raise TypeError(f"{self.batch_type.__name__} does not declare an 'ids' or 'names' byte-key column.")
        if self._key_index is None:
            keys_arr = Types.EMPTY_BYTES if self.n_rows == 0 else self.read_column(self._key_col)
            idx = BytesIndex.build(keys_arr, strip_whitespace=self._key_strip_ws, skip_empty=self._key_skip_empty)
            object.__setattr__(self, "_key_index", idx)
        assert self._key_index is not None
        return self._key_index

    @overload
    def index(self, key_or_keys: bytes | np.bytes_) -> int: ...

    @overload
    def index(self, key_or_keys: Types.BytesArray | Iterable[bytes]) -> Types.Int32Array: ...

    def index(self, key_or_keys: bytes | np.bytes_ | Types.BytesArray | Iterable[bytes]) -> int | Types.Int32Array:
        r"""Resolve one or many byte identifiers to 0-based integer record indices via `key_index()`.

        Args:
            key_or_keys: Single `bytes`/`np.bytes_` identifier or an iterable / `|S` array of
                byte identifiers.

        Returns:
            0-based Python `int` for a scalar key, or contiguous `int32` NumPy array of indices
            for a batch of keys.

        Raises:
            KeyError: If any requested identifier is not present in the store.
            TypeError: If `batch_type` does not declare a byte-key column.
        """
        resolved = self.key_index().resolve_batch(key_or_keys, label=f"{self.batch_type.__name__} key")
        if isinstance(key_or_keys, (bytes, np.bytes_)):
            return int(resolved[0])
        return resolved

    def __contains__(self, key: object) -> bool:
        """Return `True` if a byte key exists in `key_index()`."""
        self._check_open()
        if isinstance(key, (bytes, np.bytes_)):
            return False if self._key_col is None else (key in self.key_index())
        return False

    def to_batch(self) -> B:
        r"""Materialize the entire `.bacz` archive into a single in-memory `Batch` `B`.

        Returns:
            Full in-memory `Batch` containing all `n_rows` records.
        """
        return self.read_range(0, self.n_rows)

    def iter_batches(self, batch_size: int | None = None) -> Iterator[B]:
        r"""Stream `Batch` chunks out-of-core in $O(\text{row\_group\_size})$ or $O(\text{batch\_size})$ RAM.

        When `batch_size` is `None` (default), yields one complete Row Group per iteration so
        every Zstandard frame is decoded exactly once with zero cross-Row-Group concatenation.
        When `batch_size` is set, yields contiguous windows of at most `batch_size` records.

        Args:
            batch_size: Optional fixed number of records per yielded `Batch` (`>= 1`), or
                `None` to align yields with on-disk Row Groups.

        Yields:
            Concrete `Batch` `B` chunks covering all records in order.

        Raises:
            ValueError: If the store is closed or `batch_size < 1`.
        """
        self._check_open()
        if batch_size is None:
            rs = self._rg_row_starts
            for g in range(self.n_row_groups):
                st, en = int(rs[g]), int(rs[g + 1])
                if en > st:
                    yield self.read_range(st, en - st)
            return
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        step = int(batch_size)
        for start in range(0, self.n_rows, step):
            yield self.read_range(start, min(step, self.n_rows - start))

    def __iter__(self) -> Iterator[Any]:
        """Iterate over scalar `View` cursors across all records in Row-Group streaming order."""
        for chunk in self.iter_batches():
            yield from chunk

    def __getitem__(
        self,
        item: int | np.integer[Any] | bytes | np.bytes_ | slice | np.ndarray[Any, Any] | Sequence[Any],
    ) -> Any:
        r"""Fetch a single `View` cursor or gathered `Batch` slice directly from disk without full load.

        Dispatches across six indexing forms while reading only touched Row Groups and frames:

        - `int` / `np.integer`: returns a single scalar `View` cursor (supports negative indices).
        - `bytes` / `np.bytes_`: resolves the identifier via lazy [`key_index`][baclib.io.store.BatchStore.key_index]
          and returns the matching scalar `View`.
        - `slice`: returns a `Batch` via contiguous `read_range()` (`step == 1`) or multi-frame
          gather (`step != 1`).
        - 1D integer `ndarray` or `Sequence[int]`: gathers arbitrary (possibly negative,
          unsorted, or duplicate) positions across Row Groups in Rayon-parallel range reads,
          preserving the exact requested order.
        - 1D boolean `ndarray` or `Sequence[bool]`: selects matching records into a `Batch`.
        - `|S` `ndarray` or `Sequence[bytes]`: resolves all byte keys via `key_index()` and
          gathers the corresponding records into a `Batch`.

        Args:
            item: Scalar integer, byte key, slice, 1D integer/boolean array, or sequence of
                indices or byte keys.

        Returns:
            Scalar `View` cursor for `int` or `bytes` keys, or a concrete `Batch` `B` for slice,
            array, mask, and sequence selections.

        Raises:
            ValueError: If the store is closed.
            IndexError: If any integer index is out of bounds, a boolean mask shape mismatches
                `n_rows`, or an index array is not 1D.
            KeyError: If any requested byte identifier is absent.
            TypeError: If `item` has an unsupported index type.

        Examples:
            ```python
            import numpy as np
            from baclib.io.store import BatchStore
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts(
                [b"dnaA", b"recA", b"cirA"],
                [b"ATGTCACTTTCG", b"ATGGCTATCGAC", b"ATGAACAAACCA"],
            )
            with BatchStore.from_bytes(seqs.to_bytes(), Seqs) as store:
                assert store[-1].id == b"cirA"
                assert store[b"recA"].seq.tobytes() == b"ATGGCTATCGAC"
                assert store[0:2].ids.tolist() == [b"dnaA", b"recA"]
                assert store[[b"cirA", b"dnaA"]].ids.tolist() == [b"cirA", b"dnaA"]
                assert store[np.array([True, False, True])].ids.tolist() == [b"dnaA", b"cirA"]
            ```
        """
        self._check_open()
        n = self.n_rows

        if isinstance(item, (bytes, np.bytes_)):
            return self.read_range(self.index(item), 1)[0]

        if isinstance(item, (int, np.integer)):
            idx = int(item) + n if int(item) < 0 else int(item)
            if idx < 0 or idx >= n:
                raise IndexError(f"{self.batch_type.__name__} index {int(item)} out of range for length {n}")
            return self.read_range(idx, 1)[0]

        if isinstance(item, slice):
            start, stop, step = item.indices(n)
            if step == 1:
                return self.read_range(start, max(0, stop - start))
            return self._gather_indices(np.arange(start, stop, step, dtype=np.int64))

        if isinstance(item, np.ndarray):
            return self._gather_indices(self._resolve_array_idx(item, n))

        if isinstance(item, Sequence) and not isinstance(item, (str, bytearray)):
            if len(item) == 0:
                return self.read_range(0, 0)
            idx_i64 = (
                self.index(item).astype(np.int64, copy=False)
                if isinstance(item[0], (bytes, np.bytes_))
                else self._resolve_array_idx(np.asarray(item), n)
            )
            return self._gather_indices(idx_i64)

        raise TypeError(f"Unsupported BatchStore index type: {type(item).__name__}")

    def _resolve_array_idx(self, arr: np.ndarray[Any, Any], n: int) -> Types.Int64Array:
        if arr.dtype.kind in ("S", "a"):
            return self.index(arr).astype(np.int64, copy=False)
        if arr.dtype.kind == "b":
            if arr.ndim != 1 or len(arr) != n:
                raise IndexError(f"Boolean mask shape {arr.shape} does not match store length {n}")
            return np.flatnonzero(arr).astype(np.int64, copy=False)
        if arr.ndim != 1:
            raise IndexError(f"BatchStore expects a 1D index array, got {arr.ndim}D.")
        return self._normalize_i64(arr, n)

    @staticmethod
    def _normalize_i64(arr: np.ndarray[Any, Any], n: int) -> Types.Int64Array:
        if len(arr) == 0:
            return Types.EMPTY_I64
        idx = np.ascontiguousarray(arr, dtype=np.int64).ravel()
        if bool(np.any(idx < 0)):
            idx = np.where(idx < 0, idx + n, idx)
        if bool(np.any((idx < 0) | (idx >= n))):
            bad = int(idx[int(np.flatnonzero((idx < 0) | (idx >= n))[0])])
            raise IndexError(f"BatchStore index {bad} out of bounds for length {n}")
        return idx

    def close(self) -> None:
        """Release the underlying Seekable Zstandard reader, OS `mmap`, and cached key index."""
        if not self._is_closed:
            if self._zstd_rdr is not None:
                self._zstd_rdr.close_raw()
            if self._mmap_obj is not None:
                try:
                    self._mmap_obj.close()
                except BufferError:
                    pass
            object.__setattr__(self, "_raw_buf", None)
            object.__setattr__(self, "_key_index", None)
            object.__setattr__(self, "_is_closed", True)

    def __enter__(self) -> Self:
        """Enter the context manager and return this store."""
        return self

    def __exit__(self, *_: object) -> None:
        """Exit the context manager and close this store."""
        self.close()
