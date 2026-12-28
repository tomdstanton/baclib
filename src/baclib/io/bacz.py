r"""First-class streaming `.bacz` v2 reader (`BaczReader`) and atomic Row-Group writer (`BaczWriter`).

Registers [`BioFormat.BACZ`][baclib.io.base.BioFormat] on [`BioIO`][baclib.io.auto.BioIO] so `.bacz`
archives stream Row Groups in $O(\text{row\_group\_size})$ RAM over regular files, in-memory
buffers, Unix pipes, and stdin/stdout while remaining compatible with $O(1)$ random-access
queries via [`BatchStore`][baclib.io.store.BatchStore].

Examples:
    Stream `Seqs` chunks through `BaczWriter` and read them back with `BaczReader`:

    ```python
    from io import BytesIO
    from baclib.io.bacz import BaczReader, BaczWriter
    from baclib.seq.models import Seqs

    seqs = Seqs.from_parts([b"dnaA", b"recA", b"gyrB"], [b"ATGTCACTTTCG", b"ATGGCTATCGAC", b"ATGAACAAACCA"])
    buf = BytesIO()
    with BaczWriter(buf, Seqs, row_group_size=2) as writer:
        writer.write(seqs)

    with BaczReader.from_bytes(buf.getvalue()) as reader:
        chunks = list(reader.iter_batches())
    assert [len(c) for c in chunks] == [2, 1]
    assert Seqs.concat(chunks) == seqs
    ```
"""

import os
import struct as binstruct
import sys
import tempfile
from collections.abc import Buffer, Iterable, Iterator
from compression import zstd
from io import BufferedIOBase, BytesIO, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar, Self, cast

import numpy as np

from baclib.io.base import BaseReader, BaseWriter, BioFormat, PeekableReader
from baclib.io.codec import BaczCodec
from baclib.io.zstd import SeekableZstdFile
from baclib.struct import Batch, Struct, View


class BaczReader(BaseReader[View[Any], Batch[Any]]):
    r"""Sequential Row-Group streaming reader for `.bacz` v2 (`BioFormat.BACZ`) archives.

    Reads the inline `BaczCodec.TAG_BATCH_HEADER` at byte 8 and yields self-delimiting
    `BaczCodec.TAG_ROW_GROUP` chunks in $O(\text{row\_group\_size})$ RAM with zero backward seeks,
    enabling live pipe and stdin streaming. Rejects scalar `BaczCodec.MODE_STRUCT` snapshots
    immediately at byte 8 with a `TypeError` directing callers to `Struct.load()`.
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.BACZ

    __slots__ = (
        "_hdr_parsed",
        "_batch_type",
        "_schema",
        "_stream_idx",
        "_shared_vals",
        "_extra_vals",
        "_cur_off",
        "_eof",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        """Initialize the streaming `.bacz` v2 reader over a decompressed binary stream."""
        self._hdr_parsed: bool = False
        self._batch_type: type[Batch[Any]] | None = None
        self._schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]] = []
        self._stream_idx: dict[str, int] = {}
        self._shared_vals: dict[str, Any] = {}
        self._extra_vals: dict[str, Any] = {}
        self._cur_off: int = 0
        self._eof: bool = False
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Return `True` if leading uncompressed bytes start with the 8-byte `b"BACZ\x02"` magic."""
        return len(peek) >= 8 and peek[:8] == BaczCodec.BACZ_MAGIC

    def _read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        buf = bytearray()
        rem = n
        while rem > 0:
            chunk = self._handle.read(rem)
            if not chunk:
                raise ValueError(f"Truncated BACZ stream: expected {n} bytes, got {len(buf)}.")
            buf.extend(chunk)
            rem -= len(chunk)
        return bytes(buf)

    @property
    def batch_type(self) -> type[Batch[Any]]:
        """Concrete `Batch` subclass declared in the leading `.bacz` inline header."""
        self._ensure_header()
        assert self._batch_type is not None
        return self._batch_type

    def _ensure_header(self) -> None:
        if self._hdr_parsed:
            return
        pre9 = self._read_exact(9)
        if pre9[:8] != BaczCodec.BACZ_MAGIC:
            raise ValueError("Invalid BACZ header magic.")
        if pre9[8] == BaczCodec.TAG_STRUCT_BODY:
            raise TypeError("BACZ archive contains a scalar Struct snapshot, not a Batch; use Struct.load() instead.")
        if pre9[8] != BaczCodec.TAG_BATCH_HEADER:
            raise ValueError(f"Corrupt BACZ stream: expected batch header tag, got {pre9[8]}.")
        rest15 = self._read_exact(15)
        meta_blob_len, hdr_len, _ = binstruct.unpack("<3xIII", rest15)
        body = self._read_exact(meta_blob_len + hdr_len)
        b_cls, schema, shared_vals, extra_vals, hdr_end = BaczCodec.parse_inline_header(
            memoryview(pre9 + rest15 + body)
        )
        self._batch_type = b_cls
        self._schema = schema
        self._stream_idx = {name: i for i, (name, _, _) in enumerate(schema)}
        self._shared_vals = shared_vals
        self._extra_vals = extra_vals
        self._cur_off = hdr_end
        self._hdr_parsed = True

    def _empty_batch(self) -> Batch[Any]:
        self._ensure_header()
        assert self._batch_type is not None
        return cast(
            Batch[Any],
            BaczCodec.attach_extras(
                BaczCodec.decode_full_rg(
                    self._batch_type, "", self._stream_idx, self._schema, None, self._shared_vals, memoryview(b"")
                ),
                self._extra_vals,
            ),
        )

    def _iter_row_groups(self) -> Iterator[Batch[Any]]:
        self._ensure_header()
        assert self._batch_type is not None
        n_streams = len(self._schema)
        prefix_fmt = f"<Q{n_streams}Q"
        prefix_size = 8 + 8 * n_streams
        while not self._eof:
            tag = self._read_exact(1)[0]
            self._cur_off += 1
            if tag == BaczCodec.TAG_BATCH_FOOTER:
                self._eof = True
                return
            if tag != BaczCodec.TAG_ROW_GROUP:
                raise ValueError(f"Corrupt BACZ stream: expected row-group or footer tag, got {tag}.")
            unpacked = binstruct.unpack(prefix_fmt, self._read_exact(prefix_size))
            self._cur_off += prefix_size
            rg_rows = int(unpacked[0])
            n_items = unpacked[1:]

            rg_base = self._cur_off
            sim_off = rg_base
            lead_pad = rg_base & 7
            rg_s2 = np.zeros((n_streams, 2), dtype=np.uint64)
            for sid, (_, dt, inner) in enumerate(self._schema):
                cnt = int(n_items[sid])
                nbytes = cnt * BaczCodec.row_stride(dt, inner)
                if nbytes > 0:
                    pad = (-sim_off) & 7
                    sim_off += pad
                    rg_s2[sid, 0] = (sim_off - rg_base) + lead_pad
                    rg_s2[sid, 1] = cnt
                    sim_off += nbytes
                else:
                    rg_s2[sid, 0] = 0
                    rg_s2[sid, 1] = cnt

            rg_raw = self._read_exact(sim_off - rg_base)
            rg_buf = (b"\x00" * lead_pad + rg_raw) if lead_pad else rg_raw
            self._cur_off = sim_off
            if rg_rows > 0:
                rg_batch = BaczCodec.decode_full_rg(
                    self._batch_type,
                    "",
                    self._stream_idx,
                    self._schema,
                    rg_s2,
                    self._shared_vals,
                    memoryview(rg_buf),
                )
                yield cast(Batch[Any], BaczCodec.attach_extras(rg_batch, self._extra_vals))

    def _iter_records(self) -> Iterator[View[Any]]:
        for rg in self._iter_row_groups():
            yield from rg

    def iter_batches(self, batch_size: int | None = None) -> Iterator[Batch[Any]]:
        r"""Stream Row Groups from the `.bacz` stream in $O(\text{row\_group\_size})$ RAM.

        When `batch_size` is `None`, yields each stored Row Group directly without slicing or
        concatenation. When `batch_size` is positive, yields Row Groups of at most `batch_size`
        records immediately as they arrive (never stalling live pipes) and slices larger Row
        Groups into contiguous windows of at most `batch_size` records.

        Args:
            batch_size: Maximum number of records per yielded `Batch` (at least 1), or `None` to
                align yields directly with stored Row Groups.

        Yields:
            Contiguous [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch`
            instances.

        Raises:
            ValueError: If `batch_size` is provided and less than 1.
        """
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        step = int(batch_size) if batch_size is not None else None
        for rg in self._iter_row_groups():
            if step is None or len(rg) <= step:
                yield rg
            else:
                for pos in range(0, len(rg), step):
                    yield rg[pos : pos + step]

    def _can_bulk_read(self) -> bool:
        if self._hdr_parsed or self._stream_started:
            return False
        if self._raw_bytes is not None and isinstance(self._handle, BytesIO) and self._handle.tell() == 0:
            return True
        if isinstance(self._handle, SeekableZstdFile) and self._handle.is_seekable_zstd and self._handle.tell() == 0:
            return self._handle.path is not None
        return (
            not isinstance(self._handle, (BytesIO, SeekableZstdFile))
            and hasattr(self._handle, "seekable")
            and bool(self._handle.seekable())
            and hasattr(self._handle, "fileno")
        )

    def load(self, limit: int | None = None) -> Batch[Any]:
        """Load remaining records from the `.bacz` stream into a single contiguous `Batch`.

        Uses [Rayon](https://github.com/rayon-rs/rayon)-parallel decompression or zero-copy
        [memory-mapped](https://en.wikipedia.org/wiki/Memory-mapped_file) I/O for unread full-file
        loads when `limit is None`, and streams only the required leading Row Groups when `limit`
        is set or when reading from a non-seekable pipe.

        Args:
            limit: Maximum number of records to load (non-positive values return an empty batch
                of the stored `Batch` class with shared metadata preserved).

        Returns:
            Materialized `Batch` instance.
        """
        if limit is not None and limit <= 0:
            return self._empty_batch()
        if limit is None and self._can_bulk_read():
            raw = self._read_all_bytes()
            return cast(Batch[Any], BaczCodec.decode_bytes(raw, Batch, compressed=False))
        chunks: list[Batch[Any]] = []
        acc = 0
        for rg in self._iter_row_groups():
            if limit is not None and acc + len(rg) > limit:
                rem = int(limit) - acc
                if rem > 0:
                    chunks.append(rg[:rem])
                    acc += rem
                break
            chunks.append(rg)
            acc += len(rg)
            if limit is not None and acc >= limit:
                break
        if not chunks:
            return self._empty_batch()
        assert self._batch_type is not None
        return chunks[0] if len(chunks) == 1 else self._batch_type.concat(chunks)

    @staticmethod
    def _drain_stream(stream: Any) -> None:
        if getattr(stream, "closed", False) or not hasattr(stream, "read"):
            return
        try:
            while stream.read(65_536):
                pass
        except OSError, ValueError, EOFError, zstd.ZstdError:
            pass

    def close(self) -> None:
        """Drain trailing footer and seek-table bytes on non-seekable pipes at EOF, then close."""
        if not self.closed and self._eof:
            chain: list[Any] = [self._handle]
            cur: Any = self._handle
            while isinstance(cur, (PeekableReader, SeekableZstdFile)):
                if isinstance(cur, SeekableZstdFile) and cur.is_seekable_zstd:
                    cur = None
                    break
                cur = cur.raw if isinstance(cur, PeekableReader) else cur.raw_stream
                if cur is not None:
                    chain.append(cur)
            try:
                non_seekable = cur is not None and not (hasattr(cur, "seekable") and bool(cur.seekable()))
            except OSError, ValueError:
                non_seekable = True
            if non_seekable:
                for st in chain:
                    self._drain_stream(st)
        super().close()


class BaczWriter[B: Batch[Any]](BaseWriter[View[Any], B]):
    """Single-pass streaming and crash-safe atomic Row-Group writer for `.bacz` v2 (`BioFormat.BACZ`).

    Buffers incoming `Batch` chunks up to `row_group_size` records, writes a self-delimiting
    inline `BaczCodec.TAG_BATCH_HEADER` followed by `BaczCodec.TAG_ROW_GROUP` blocks on
    independent
    [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
    frame boundaries, and appends the EOF `BaczCodec.TAG_BATCH_FOOTER` index, 16-byte `"<QI4s"`
    trailer, and `0x8F92EAB1` seek table on [`close`][baclib.io.bacz.BaczWriter.close].

    When targeting a regular filesystem path, writes to a sibling temporary file in `path.parent`
    and atomically swaps it into place with `os.replace` on clean `close()`. If an exception
    occurs before completion, the temporary file is unlinked so partial archives are never exposed.

    Attributes:
        path: Destination filesystem path, or `None` when targeting stdout or a binary stream.
        batch_type: Concrete columnar `Batch` subclass enforced on every write (inferred on the
            first `write()` call when omitted from `__init__`).
        row_group_size: Target number of records emitted per Row Group.
        compress: Whether frames are wrapped in RFC 8878 Seekable Zstandard.
        level: [Zstandard](https://facebook.github.io/zstd/) compression level when `compress=True`.
        frame_size: Target uncompressed byte budget per independent Zstandard frame.
        n_rows: Cumulative number of records accepted so far.
        n_row_groups: Number of Row Groups flushed so far.
        bytes_written: Total bytes written to the destination once finalized.
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.BACZ
    DEFAULT_FRAME_SIZE: ClassVar[int] = 65_536
    PIPE_FRAME_SIZE: ClassVar[int] = 1_048_576

    __slots__ = (
        "path",
        "batch_type",
        "row_group_size",
        "compress",
        "level",
        "frame_size",
        "n_rows",
        "n_row_groups",
        "bytes_written",
        "_closed",
        "_zstd",
        "_raw_fp",
        "_close_raw",
        "_tmp_path",
        "_start_pos",
        "_cur_off",
        "_hdr_end",
        "_hdr_emitted",
        "_schema",
        "_rg_row_starts",
        "_rg_entries",
        "_shared_meta",
        "_extra_meta",
        "_has_meta",
        "_pending",
        "_pending_rows",
    )

    def __init__(
        self,
        dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        batch_cls: type[B] | None = None,
        *,
        row_group_size: int = 65_536,
        compress: bool = True,
        level: int = 3,
        frame_size: int | None = None,
        overwrite: bool = True,
    ) -> None:
        """Open a streaming `.bacz` v2 writer targeting a file path, stdout, or stream.

        Args:
            dest: Destination filesystem path, `"-"` or `"/dev/stdout"` (`sys.stdout.buffer`),
                or writable binary stream.
            batch_cls: Concrete columnar `Batch` subclass to enforce, or `None` to infer it from
                the first `write()` call.
            row_group_size: Number of logical records buffered per Row Group (at least 1).
            compress: If `True`, wrap in RFC 8878
                [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
                frames; if `False`, write uncompressed 8-byte-aligned `.bacz` v2 bytes.
            level: [Zstandard](https://facebook.github.io/zstd/) compression level when
                `compress=True`.
            frame_size: Target uncompressed byte budget per Zstandard frame (minimum 1,024).
                Defaults to `DEFAULT_FRAME_SIZE` (65,536) for regular files and seekable streams,
                or `PIPE_FRAME_SIZE` (1,048,576) for non-seekable pipes and special device paths.
            overwrite: When `dest` is an existing file path, replace it atomically on `close()` if
                `True` or raise `FileExistsError` if `False`.

        Raises:
            TypeError: If `batch_cls` is not a columnar `Batch` subclass or `dest` is invalid.
            ValueError: If `row_group_size` is less than 1 or `frame_size` is less than 1,024.
            FileExistsError: If `dest` exists and `overwrite=False`.
            IsADirectoryError: If `dest` points to an existing directory.
        """
        if batch_cls is not None:
            if not isinstance(batch_cls, type) or not issubclass(batch_cls, Batch):
                raise TypeError(f"batch_cls must be a Batch subclass, got {batch_cls!r}.")
            if not batch_cls._IS_COLUMNAR_BATCH:
                raise TypeError(f"{batch_cls.__name__} uses non-record CSR indexing; use Struct.save('.bacz') instead.")
        if row_group_size < 1:
            raise ValueError(f"row_group_size must be >= 1, got {row_group_size}.")
        if frame_size is not None and frame_size < 1024:
            raise ValueError(f"frame_size must be >= 1024 bytes, got {frame_size}.")

        self.batch_type: type[B] | None = batch_cls
        self.row_group_size: int = int(row_group_size)
        self.compress: bool = bool(compress)
        self.level: int = int(level)
        self.n_rows: int = 0
        self.n_row_groups: int = 0
        self.bytes_written: int = 0
        self._closed: bool = False
        self._tmp_path: Path | None = None
        self._start_pos: int | None = None

        explicit_fs = int(frame_size) if frame_size is not None else None
        if self.is_stdout(dest):
            dest = sys.stdout.buffer

        if isinstance(dest, (str, Path)):
            out_path = Path(dest)
            is_special = False
            if out_path.exists():
                if not overwrite:
                    raise FileExistsError(f"BACZ archive already exists: {out_path}")
                if out_path.is_dir():
                    raise IsADirectoryError(f"Destination exists as a directory: {out_path}")
                is_special = not out_path.is_file() and not out_path.is_symlink()
            self.frame_size: int = explicit_fs or (self.PIPE_FRAME_SIZE if is_special else self.DEFAULT_FRAME_SIZE)
            self.path: Path | None = out_path
            if is_special:
                write_target = out_path
            else:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_str = tempfile.mkstemp(dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp")
                os.close(fd)
                write_target = Path(tmp_str)
                self._tmp_path = write_target
            try:
                if self.compress:
                    self._zstd: SeekableZstdFile | None = SeekableZstdFile(
                        write_target, "wb", level=self.level, frame_size=self.frame_size
                    )
                    self._raw_fp: Any = None
                    self._close_raw: bool = False
                else:
                    self._zstd = None
                    self._raw_fp = write_target.open("wb")
                    self._close_raw = True
            except BaseException:
                if self._tmp_path is not None:
                    self._tmp_path.unlink(missing_ok=True)
                    self._tmp_path = None
                raise
        elif hasattr(dest, "write"):
            self.path = None
            if hasattr(dest, "seekable") and bool(dest.seekable()):
                try:
                    self._start_pos = int(dest.tell())
                except OSError, ValueError:
                    self._start_pos = None
            self.frame_size = explicit_fs or (
                self.DEFAULT_FRAME_SIZE if self._start_pos is not None else self.PIPE_FRAME_SIZE
            )
            self._zstd = (
                SeekableZstdFile(dest, "wb", level=self.level, frame_size=self.frame_size) if self.compress else None
            )
            self._raw_fp = dest
            self._close_raw = False
        else:
            raise TypeError(
                "BaczWriter requires a destination file path, '-', '/dev/stdout', or writable binary stream."
            )

        super().__init__(cast(IO[bytes], self._zstd if self._zstd is not None else self._raw_fp))
        self._close_handle = False

        self._schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]] = []
        self._shared_meta: dict[str, Any] = {}
        self._extra_meta: dict[str, Any] = {}
        self._has_meta: bool = False
        if batch_cls is not None:
            proto = batch_cls.empty()
            self._schema = BaczCodec.build_batch_schema(batch_cls, proto)
            self._shared_meta, self._extra_meta = BaczCodec.capture_batch_meta(proto)
        self._rg_row_starts: list[int] = [0]
        self._rg_entries: list[list[tuple[int, int]]] = []
        self._pending: list[B] = []
        self._pending_rows: int = 0
        self._cur_off: int = 0
        self._hdr_end: int = 0
        self._hdr_emitted: bool = False
        self._write_raw(BaczCodec.BACZ_MAGIC)

    @classmethod
    def from_file(
        cls,
        filepath: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        compression: str | None = None,
        **kwargs: Any,
    ) -> Self:
        """Open a `.bacz` v2 writer on `filepath`, `"-"` (stdout), or a binary stream.

        Maps `compression="zst"` and `compression=None` directly onto native
        [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
        framing (`compress=True`) and preserves atomic sibling temp-file replacement for
        filesystem paths. Rejects external [gzip](https://www.gnu.org/software/gzip/),
        [bzip2](https://sourceware.org/bzip2/), or [XZ](https://tukaani.org/xz/) wrappers.
        """
        norm_comp = cls.normalize_compression(compression)
        if norm_comp is not None:
            if norm_comp != "zst":
                raise ValueError(
                    "BioFormat.BACZ uses native Seekable Zstandard framing (or compress=False); "
                    f"external {norm_comp!r} wrappers are not supported."
                )
            if kwargs.get("compress") is False:
                raise ValueError("Conflicting compression='zst' and compress=False for BaczWriter.")
            kwargs["compress"] = True
        return cls(filepath, **kwargs)

    @property
    def closed(self) -> bool:
        """Whether this writer has been finalized or aborted and closed."""
        return self._closed

    def getvalue(self) -> bytes:
        """Return serialized `.bacz` bytes when backed by an in-memory `BytesIO` buffer."""
        if isinstance(self._raw_fp, BytesIO):
            return self._raw_fp.getvalue()
        raise TypeError("BaczWriter is not backed by an in-memory BytesIO buffer.")

    def flush(self) -> None:
        """Flush buffered compressed bytes to the underlying output stream."""
        if self._zstd is not None:
            self._zstd.flush()
        elif self._raw_fp is not None and hasattr(self._raw_fp, "flush"):
            self._raw_fp.flush()

    def _format_scalar(self, item: View[Any]) -> bytes:
        raise NotImplementedError("BaczWriter serializes columnar Row Groups directly via write().")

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

    def _emit_header(self) -> None:
        if self._hdr_emitted:
            return
        if self.batch_type is None:
            raise ValueError("Cannot emit BACZ header without batch_cls or at least one written Batch.")
        prefix16, meta_parts, hbuf = BaczCodec.pack_batch_header(
            self.batch_type, self._schema, self._shared_meta, self._extra_meta
        )
        self._write_raw(prefix16)
        for mp in meta_parts:
            self._write_raw(mp)
        self._write_raw(hbuf)
        self._hdr_end = self._cur_off
        self._hdr_emitted = True
        if self._zstd is not None:
            self._zstd.flush_frame()

    def _emit_col_block(self, mv: Buffer) -> int:
        if self._zstd is not None and self._cur_off > self._hdr_end:
            self._zstd.flush_frame()
        pad = (-self._cur_off) & 7
        if pad:
            self._write_raw(b"\x00" * pad)
        start = self._cur_off
        self._write_raw(mv)
        return start

    def _emit_one_rg(self, rg_batch: B) -> None:
        cols = BaczCodec.prepare_row_group(rg_batch, self._schema)
        self._emit_header()
        entries = BaczCodec.write_row_group(len(rg_batch), cols, self._write_raw, self._emit_col_block)
        if self._zstd is not None:
            self._zstd.flush_frame()
        elif self._raw_fp is not None and hasattr(self._raw_fp, "flush"):
            self._raw_fp.flush()
        self._rg_row_starts.append(self._rg_row_starts[-1] + len(rg_batch))
        self._rg_entries.append(entries)
        self.n_row_groups += 1

    def _write_batch(self, batch: B) -> int:
        b_cls = type(batch)
        if not getattr(b_cls, "_IS_COLUMNAR_BATCH", False):
            raise TypeError(f"{b_cls.__name__} uses non-record CSR indexing; use Struct.save('.bacz') instead.")
        if self.batch_type is None:
            self.batch_type = b_cls
            self._schema = BaczCodec.build_batch_schema(b_cls, batch)
            self._shared_meta, self._extra_meta = BaczCodec.capture_batch_meta(batch)
            self._has_meta = len(batch) > 0
        elif b_cls is not self.batch_type:
            raise TypeError(f"Expected batch of exact type {self.batch_type.__name__}, got {b_cls.__name__}.")
        n = len(batch)
        if n == 0:
            if not self._has_meta:
                self._shared_meta, self._extra_meta = BaczCodec.capture_batch_meta(batch)
            return 0
        if not self._has_meta:
            self._schema = BaczCodec.build_batch_schema(self.batch_type, batch)
            self._shared_meta, self._extra_meta = BaczCodec.capture_batch_meta(batch)
            self._has_meta = True
        prev_off = self._cur_off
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
        return self._cur_off - prev_off

    def write(self, data: View[Any] | B | Iterable[View[Any] | B]) -> int:
        """Write a `Batch`, scalar `View`, or iterable of `Batch`/`View` items to the `.bacz` stream.

        Args:
            data: Columnar `Batch`, scalar `View` cursor (promoted via `.to_batch()`), or iterable
                of `Batch` chunks or `View` cursors.

        Returns:
            Number of uncompressed logical payload bytes flushed during this call (0 when buffered
            below `row_group_size` or when `data` is empty).

        Raises:
            ValueError: If this writer has already been closed.
            TypeError: If `data` is a non-`Batch` scalar `Struct` or mismatches `batch_type`.
        """
        if self._closed:
            raise ValueError("Cannot write to a closed BaczWriter.")
        if isinstance(data, Batch):
            return self._write_batch(cast(B, data))
        if isinstance(data, View):
            return self._write_batch(cast(B, data.to_batch()))
        if isinstance(data, Struct):
            raise TypeError(
                "BioFormat.BACZ writers only accept Batch containers or View cursors, not scalar Struct models; "
                "use Struct.save() instead."
            )
        if not isinstance(data, Iterable) or isinstance(data, (bytes, bytearray, str)):
            raise TypeError(f"Unsupported input type {type(data).__name__} for BaczWriter.write().")
        it = iter(data)
        first = next(it, None)
        if first is None:
            return 0
        if isinstance(first, Batch):
            total = self._write_batch(cast(B, first))
            for chunk in it:
                total += self.write(chunk)
            return total
        if isinstance(first, View):
            items: list[View[Any]] = [first]
            for item in it:
                if not isinstance(item, View):
                    raise TypeError(f"Expected View cursor in scalar iterable, got {type(item).__name__}.")
                items.append(item)
            b_cls = cast(type[B], first.to_batch().__class__)
            return self._write_batch(b_cls.from_list(items))
        raise TypeError(f"Unsupported item type {type(first).__name__} in BaczWriter.write() iterable.")

    def flush_row_group(self) -> None:
        """Emit any remaining buffered records (fewer than `row_group_size`) immediately as a Row Group."""
        if self._closed:
            raise ValueError("Cannot flush a closed BaczWriter.")
        if not self._pending:
            return
        assert self.batch_type is not None
        rg_batch = self._pending[0] if len(self._pending) == 1 else self.batch_type.concat(self._pending)
        self._pending.clear()
        self._pending_rows = 0
        self._emit_one_rg(rg_batch)

    def _abort_handles(self) -> None:
        self._pending.clear()
        self._pending_rows = 0
        if self._zstd is not None:
            self._zstd.abort()
            self._zstd = None
        if self._close_raw and self._raw_fp is not None:
            self._raw_fp.close()
            self._raw_fp = None
        if self._tmp_path is not None:
            self._tmp_path.unlink(missing_ok=True)
            self._tmp_path = None
        self._closed = True

    def close(self) -> None:
        r"""Flush buffered rows, emit the EOF index footer and trailer, and atomically commit files."""
        if self._closed:
            return
        try:
            self.flush_row_group()
            self._emit_header()
            rg_starts_arr = np.array(self._rg_row_starts, dtype=np.int64)
            tbl_arr = (
                np.array(self._rg_entries, dtype=np.uint64)
                if self._rg_entries
                else np.empty((0, len(self._schema), 2), dtype=np.uint64)
            )
            fbuf = BaczCodec.pack_batch_footer(
                self.n_rows,
                self._hdr_end,
                rg_starts_arr,
                len(self._schema),
                tbl_arr,
            )
            if self._zstd is not None:
                self._zstd.flush_frame()
            footer_off = self._cur_off
            self._write_raw(fbuf)
            self._write_raw(binstruct.pack("<QI4s", footer_off, len(fbuf), BaczCodec.TRAILER_MAGIC))
            if self._zstd is not None:
                self._zstd.close()
                self._zstd = None
            if self._raw_fp is not None:
                if hasattr(self._raw_fp, "flush"):
                    self._raw_fp.flush()
                if self._close_raw:
                    self._raw_fp.close()
            if self._tmp_path is not None and self.path is not None:
                os.replace(self._tmp_path, self.path)
                self._tmp_path = None
            if self.path is not None and self.path.is_file():
                self.bytes_written = int(self.path.stat().st_size)
            elif self._raw_fp is not None and self._start_pos is not None:
                try:
                    self.bytes_written = int(self._raw_fp.tell()) - self._start_pos
                except OSError, ValueError:
                    self.bytes_written = self._cur_off
            else:
                self.bytes_written = self._cur_off
            self._closed = True
        except BaseException:
            self._abort_handles()
            raise

    def __exit__(self, *args: object) -> None:
        """Finalize atomically on normal exit, or abort and remove any temp file on exception."""
        if args and args[0] is not None:
            self._abort_handles()
            return
        self.close()
