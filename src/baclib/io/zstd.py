r"""RFC 8878 multi-frame [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) streams (`SeekableZstdFile`) and parallel codecs (`SeekableZstd`).

Conventional [gzip](https://www.gnu.org/software/gzip/) or single-frame
[Zstandard](https://facebook.github.io/zstd/) archives compress an entire genome catalog as one
monolithic stream, forcing $O(N)$ sequential decompression from byte 0 even when extracting a
single 1 kb gene or one column from a multi-gigabyte bacterial cohort. This module implements
the Seekable Zstandard format (RFC 8878 with skippable Seek Table frame `0x184D2A5E` and footer
magic `0x8F92EAB1`) backed by [Rust](https://www.rust-lang.org/) and
[Rayon](https://github.com/rayon-rs/rayon):

```text
+---------------+---------------+-----+---------------+----------------------------------+
| Zstd Frame 0  | Zstd Frame 1  | ... | Zstd Frame F-1| Skippable Frame (0x184D2A5E)     |
| (<= frame_sz) | (<= frame_sz) |     | (<= frame_sz) | [F x (comp_sz, decomp_sz)]       |
|               |               |     |               | + footer (F, flags, 0x8F92EAB1)  |
+---------------+---------------+-----+---------------+----------------------------------+
```

Key properties:

- **RFC 8878 interoperability**: Standard tools (`zstd -d`, Python's `compression.zstd`)
  automatically skip the trailing `0x184D2A5E` skippable frame and decode the concatenated
  frames as a normal `.zst` file.
- **$O(\log F)$ random byte-offset reads**: Opening a seekable `.zst` file reads only the
  trailing seek table ($O(F)$ metadata for $F$ frames) without inflating any payload frames.
  `seek()` updates the logical position in $O(1)$, and subsequent `read()` calls locate the
  enclosing frame via binary search over cumulative uncompressed frame boundaries and issue
  lock-free positional reads (pread on Unix).
- **Rayon-parallel multi-frame decoding**: [`SeekableZstdFile.read_ranges`][baclib.io.zstd.SeekableZstdFile.read_ranges],
  [`SeekableZstd.decompress`][baclib.io.zstd.SeekableZstd.decompress], and
  [`SeekableZstd.decompress_file`][baclib.io.zstd.SeekableZstd.decompress_file] decompress
  independent frames concurrently across worker threads; each touched frame is inflated at most
  once per gather batch.
- **Compression ratio vs. random-access latency**: Smaller `frame_size` values (64 KiB by
  default) keep per-seek inflation latency low at a slight ratio penalty; larger frames
  (256 KiB to 1 MiB) approach monolithic compression ratios while preserving multi-threaded
  decoding. Call [`flush_frame`][baclib.io.zstd.SeekableZstdFile.flush_frame] to place explicit
  seek boundaries (used by [`BaczWriter`][baclib.io.bacz.BaczWriter] to isolate individual
  columns).
- **Transparent fallback**: Legacy single-frame `.zst` files lacking a `0x8F92EAB1` seek table
  transparently fall back to `compression.zstd.ZstdFile`.

Examples:
    Write a multi-frame seekable `.zst` file with explicit frame boundaries, seek directly to a
    byte offset without inflating earlier frames, and gather arbitrary spans in parallel:

    ```python
    from pathlib import Path
    from baclib.io.zstd import SeekableZstd

    archive = Path("contigs.fna.zst")
    rec0 = b">NC_000913.3_dnaA\nATGTCACTTTCG\n"
    rec1 = b">NC_000913.3_recA\nATGGCTATCGAC\n"

    with SeekableZstd.open(archive, "wb", frame_size=4096) as w:
        w.write(rec0)
        w.flush_frame()
        w.write(rec1)

    with SeekableZstd.open(archive, "rb") as r:
        assert r.is_seekable_zstd
        assert r.n_frames == 2
        assert r.uncompressed_size == len(rec0) + len(rec1)
        r.seek(len(rec0))
        assert r.read(len(rec1)) == rec1
        gathered = r.read_ranges([0, len(rec0)], [17, 17])
        assert bytes(gathered) == b">NC_000913.3_dnaA>NC_000913.3_recA"
    ```
"""

import io
from collections.abc import Buffer, Sequence
from compression import zstd
from io import BufferedIOBase, BytesIO, RawIOBase
from os import fstat
from pathlib import Path
from stat import S_ISREG
from typing import IO, Any, ClassVar, Never, final

import numpy as np

from baclib._native.zstd import NativeZstd, ZstdEncoderHandle, ZstdReaderHandle
from baclib.types import Types


class SeekableZstdFile(BufferedIOBase):
    r"""Binary stream supporting block-compressed random-access [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) reading and writing.

    In write mode (`"wb"` / `"xb"`), buffers incoming bytes into independent
    [Zstandard](https://facebook.github.io/zstd/) frames (64 KiB uncompressed per frame by
    default, or terminated early via [`flush_frame`][baclib.io.zstd.SeekableZstdFile.flush_frame])
    and emits the RFC 8878 skippable Seek Table frame (`0x184D2A5E` / `0x8F92EAB1`) on
    [`close`][baclib.io.zstd.SeekableZstdFile.close].

    In read mode (`"rb"`), parses the trailing seek table in $O(1)$ disk seeks to support
    $O(1)$ logical [`seek`][baclib.io.zstd.SeekableZstdFile.seek], $O(\log F)$ random frame
    lookup with a 64 KiB read-ahead cache, and [Rayon](https://github.com/rayon-rs/rayon)-parallel
    batch span gathering via [`read_ranges`][baclib.io.zstd.SeekableZstdFile.read_ranges].
    Standard single-frame `.zst` inputs without a seek table automatically fall back to
    `compression.zstd.ZstdFile`.
    """

    _READ_BUF_BYTES: ClassVar[int] = 65_536

    __slots__ = (
        "_closed",
        "_enc",
        "_fallback",
        "_fp",
        "_mode",
        "_path",
        "_pos",
        "_rbuf",
        "_rbuf_off",
        "_rdr",
    )

    def __init__(
        self,
        file: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        /,
        mode: str = "rb",
        *,
        level: int = 3,
        frame_size: int = 65_536,
    ) -> None:
        """Open a [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) file path or binary stream for reading or writing.

        Args:
            file: Filesystem path or open binary stream.
            mode: Binary stream mode (`"rb"`/`"r"` for reading, `"wb"`/`"w"` for creating or
                overwriting, or `"xb"`/`"x"` for exclusive creation).
            level: [Zstandard](https://facebook.github.io/zstd/) compression level used in write
                mode.
            frame_size: Target uncompressed byte budget per independent Zstandard frame in write
                mode (minimum 1,024).

        Raises:
            ValueError: If `mode` is invalid or `frame_size` is less than 1,024.
            FileExistsError: If `mode="xb"` and `file` already exists.
            FileNotFoundError: If `mode="rb"` and `file` path does not exist.
            TypeError: If `file` is neither a path nor a compatible binary stream object.
        """
        if not isinstance(mode, str):
            raise ValueError("mode must be a str.")
        norm_mode = mode.removesuffix("b")
        if norm_mode not in ("r", "w", "x"):
            raise ValueError(f"Invalid SeekableZstdFile mode {mode!r}; expected 'rb', 'wb', or 'xb'.")
        if frame_size < 1024:
            raise ValueError(f"frame_size must be >= 1024 bytes, got {frame_size}.")

        self._closed: bool = False
        self._mode: str = norm_mode
        self._pos: int = 0
        self._path: Path | None = None
        self._fp: Any = None
        self._enc: ZstdEncoderHandle | None = None
        self._rdr: ZstdReaderHandle | None = None
        self._fallback: zstd.ZstdFile | None = None
        self._rbuf: bytes = b""
        self._rbuf_off: int = 0

        if norm_mode in ("w", "x"):
            if isinstance(file, (str, Path)):
                out_path = Path(file)
                if norm_mode == "x" and out_path.exists():
                    raise FileExistsError(f"File already exists: {out_path}")
                self._path = out_path
                self._enc = NativeZstd.encoder_open_path(out_path, level=level, frame_size=frame_size)
            elif hasattr(file, "write"):
                self._fp = file
                self._enc = NativeZstd.encoder_open_mem(level=level, frame_size=frame_size)
            else:
                raise TypeError("Writable SeekableZstdFile requires a file path or writable binary file object.")
            return

        # Read mode ('r' / 'rb'): attempt zero-scan O(1) Seekable Zstd open first, else fall back to streaming ZstdFile
        if isinstance(file, (str, Path)):
            in_path = Path(file)
            self._path = in_path
            if not in_path.is_file():
                raise FileNotFoundError(in_path)
            rdr = NativeZstd.reader_open_path(in_path)
            if rdr is not None:
                self._rdr = rdr
            else:
                self._fallback = zstd.ZstdFile(in_path, mode="rb")
        elif isinstance(file, BytesIO) and file.tell() == 0:
            self._fp = file
            rdr = NativeZstd.reader_open_bytes(file.getbuffer())
            if rdr is not None:
                self._rdr = rdr
            else:
                self._fallback = zstd.ZstdFile(file, mode="rb")
        elif hasattr(file, "read"):
            self._fp = file
            rdr = self._try_open_handle_seekable(file)
            if rdr is not None:
                self._rdr = rdr
            else:
                self._fallback = zstd.ZstdFile(file, mode="rb")
        else:
            raise TypeError("Readable SeekableZstdFile requires a file path or readable binary file object.")

    @staticmethod
    def _try_open_handle_seekable(handle: Any) -> ZstdReaderHandle | None:
        try:
            if handle.tell() != 0:
                return None
            name = getattr(handle, "name", None)
            if isinstance(name, (str, Path)):
                fd = handle.fileno()
                if S_ISREG(fstat(fd).st_mode):
                    return NativeZstd.reader_open_path(name)
        except OSError, ValueError, AttributeError, io.UnsupportedOperation:
            return None
        return None

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("I/O operation on closed SeekableZstdFile.")

    @property
    def closed(self) -> bool:
        """Whether this stream has been closed."""
        return self._closed

    @property
    def path(self) -> Path | None:
        """Backing filesystem path if opened from a path, else `None`."""
        return self._path

    @property
    def raw_stream(self) -> Any:
        """Underlying file object wrapped by this stream, or `None` if opened from a path."""
        return self._fp

    @property
    def name(self) -> str:
        """Filesystem path or underlying stream name associated with this handle."""
        self._check_open()
        if self._path is not None:
            return str(self._path)
        if self._fallback is not None:
            return str(self._fallback.name)
        return str(getattr(self._fp, "name", ""))

    @property
    def is_seekable_zstd(self) -> bool:
        """Whether this stream is backed by an indexed multi-frame `0x8F92EAB1` [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) archive."""
        return self._rdr is not None or self._enc is not None

    @property
    def n_frames(self) -> int:
        """Number of independent [Zstandard](https://facebook.github.io/zstd/) frames recorded in the seek table (0 for fallback streams)."""
        return self._rdr.n_frames if self._rdr is not None else 0

    @property
    def uncompressed_size(self) -> int:
        """Exact total uncompressed byte length from the seek table (-1 for non-seekable fallback streams)."""
        return self._rdr.uncomp_size if self._rdr is not None else -1

    def readable(self) -> bool:
        """Return `True` if this stream was opened for reading."""
        self._check_open()
        return self._mode == "r"

    def writable(self) -> bool:
        """Return `True` if this stream was opened for writing."""
        self._check_open()
        return self._mode != "r"

    def seekable(self) -> bool:
        """Return `True` if this stream supports random-access `seek()`."""
        self._check_open()
        if self._rdr is not None:
            return True
        if self._fallback is not None:
            if self._path is not None:
                return True
            return bool(self._fp is not None and hasattr(self._fp, "seekable") and self._fp.seekable())
        return False

    def tell(self) -> int:
        """Return the current uncompressed logical byte offset in the stream."""
        self._check_open()
        if self._fallback is not None:
            return int(self._fallback.tell())
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        r"""Reposition the logical uncompressed read cursor in $O(1)$ without decompressing data.

        Args:
            offset: Byte offset relative to `whence`.
            whence: Reference origin (`io.SEEK_SET`, `io.SEEK_CUR`, or `io.SEEK_END`).

        Returns:
            New absolute uncompressed byte offset from the start of the stream.

        Raises:
            io.UnsupportedOperation: If the stream is opened in write mode.
            ValueError: If `whence` is invalid or the computed position is negative.
        """
        self._check_open()
        if self._mode != "r":
            raise io.UnsupportedOperation("SeekableZstdFile does not support seeking in write mode.")
        if self._fallback is not None:
            return int(self._fallback.seek(offset, whence))
        assert self._rdr is not None
        total = self._rdr.uncomp_size
        match int(whence):
            case io.SEEK_SET:
                target = int(offset)
            case io.SEEK_CUR:
                target = self._pos + int(offset)
            case io.SEEK_END:
                target = total + int(offset)
            case _:
                raise ValueError(f"Invalid whence value: {whence}")
        if target < 0:
            raise ValueError(f"Negative seek position {target}")
        self._pos = target
        return self._pos

    def read(self, size: int | None = -1) -> bytes:
        """Read and decompress up to `size` uncompressed bytes from the current position.

        Reads under 64 KiB populate a 64 KiB read-ahead window to amortize frame decompression
        across sequential scans; reading the full stream from offset 0 (`size=-1` or `None`)
        dispatches to [Rayon](https://github.com/rayon-rs/rayon)-parallel multi-frame
        decompression.

        Args:
            size: Maximum number of uncompressed bytes to read (`None` or negative values read
                to EOF).

        Returns:
            Decompressed byte slice (empty `b""` at EOF or when `size == 0`).

        Raises:
            io.UnsupportedOperation: If the stream is not open for reading.
        """
        self._check_open()
        if self._mode != "r":
            raise io.UnsupportedOperation("File not open for reading.")
        if self._fallback is not None:
            return self._fallback.read(-1 if size is None else size)
        assert self._rdr is not None
        total = self._rdr.uncomp_size
        if self._pos >= total or size == 0:
            return b""

        if size is None or size < 0:
            if self._pos == 0:
                out = NativeZstd.reader_read_all_bytes(self._rdr)
                self._pos = total
                return out
            rem = total - self._pos
            out = NativeZstd.reader_read_at(self._rdr, self._pos, rem)
            self._pos += len(out)
            return out

        req = min(int(size), total - self._pos)
        buf_end = self._rbuf_off + len(self._rbuf)
        if self._rbuf_off <= self._pos and self._pos + req <= buf_end:
            rel = self._pos - self._rbuf_off
            self._pos += req
            return self._rbuf[rel : rel + req]

        if req >= self._READ_BUF_BYTES:
            out = NativeZstd.reader_read_at(self._rdr, self._pos, req)
            self._pos += len(out)
            return out

        fill = min(max(self._READ_BUF_BYTES, req), total - self._pos)
        self._rbuf_off = self._pos
        self._rbuf = NativeZstd.reader_read_at(self._rdr, self._pos, fill)
        take = min(req, len(self._rbuf))
        self._pos += take
        return self._rbuf[:take]

    def read1(self, size: int = -1) -> bytes:
        """Read up to `size` uncompressed bytes (using a 64 KiB window when negative).

        Args:
            size: Maximum uncompressed bytes to return (negative values read up to 64 KiB).

        Returns:
            Decompressed byte chunk.
        """
        self._check_open()
        if self._fallback is not None:
            return self._fallback.read1(size)
        eff = self._READ_BUF_BYTES if size < 0 else size
        return self.read(eff)

    def readinto(self, b: Buffer) -> int:
        """Decompress bytes directly into a pre-allocated writable buffer `b`.

        Args:
            b: Writable PEP 688 byte buffer (`bytearray`, writable `memoryview`, or
                [NumPy](https://numpy.org/) array).

        Returns:
            Number of uncompressed bytes written into `b` (0 at EOF).

        Raises:
            io.UnsupportedOperation: If the stream is not open for reading.
        """
        self._check_open()
        if self._mode != "r":
            raise io.UnsupportedOperation("File not open for reading.")
        if self._fallback is not None:
            return int(self._fallback.readinto(b))
        assert self._rdr is not None
        mv = memoryview(b).cast("B")
        n = len(mv)
        if n == 0 or self._pos >= self._rdr.uncomp_size:
            return 0
        buf_end = self._rbuf_off + len(self._rbuf)
        if self._rbuf_off <= self._pos < buf_end:
            rel = self._pos - self._rbuf_off
            take = min(n, len(self._rbuf) - rel)
            mv[:take] = self._rbuf[rel : rel + take]
            self._pos += take
            if take == n or self._pos >= self._rdr.uncomp_size:
                return take
            got_rest = NativeZstd.reader_read_into(self._rdr, self._pos, mv[take:])
            self._pos += got_rest
            return take + got_rest
        got = NativeZstd.reader_read_into(self._rdr, self._pos, mv)
        self._pos += got
        return got

    def peek(self, size: int = 8192) -> bytes:
        """Return upcoming uncompressed bytes without advancing the logical read position.

        Args:
            size: Minimum number of uncompressed lookahead bytes requested.

        Returns:
            Non-consuming byte slice starting at the current stream offset (empty at EOF).

        Raises:
            io.UnsupportedOperation: If the stream is not open for reading.
        """
        self._check_open()
        if self._mode != "r":
            raise io.UnsupportedOperation("File not open for reading.")
        if self._fallback is not None:
            return self._fallback.peek(size)
        assert self._rdr is not None
        if self._pos >= self._rdr.uncomp_size:
            return b""
        want = max(1, self._READ_BUF_BYTES if size <= 0 else int(size))
        buf_end = self._rbuf_off + len(self._rbuf)
        if self._rbuf_off <= self._pos and self._pos + want <= buf_end:
            rel = self._pos - self._rbuf_off
            return self._rbuf[rel:]
        fill = min(max(self._READ_BUF_BYTES, want), self._rdr.uncomp_size - self._pos)
        self._rbuf_off = self._pos
        self._rbuf = NativeZstd.reader_read_at(self._rdr, self._pos, fill)
        return self._rbuf

    def readline(self, size: int | None = -1) -> bytes:
        r"""Read and return a single `b"\n"`-terminated line of uncompressed bytes.

        Args:
            size: Maximum number of bytes to read (`None` or negative values for unlimited).

        Returns:
            Next line including the trailing `b"\n"` (unless EOF or `size` is reached first).

        Raises:
            io.UnsupportedOperation: If the stream is not open for reading.
        """
        self._check_open()
        if self._mode != "r":
            raise io.UnsupportedOperation("File not open for reading.")
        if self._fallback is not None:
            return self._fallback.readline(-1 if size is None else size)
        assert self._rdr is not None
        limit = -1 if size is None else int(size)
        if limit == 0 or self._pos >= self._rdr.uncomp_size:
            return b""

        parts: list[bytes] = []
        rem = limit
        while self._pos < self._rdr.uncomp_size:
            buf_end = self._rbuf_off + len(self._rbuf)
            if not (self._rbuf_off <= self._pos < buf_end):
                fill = min(self._READ_BUF_BYTES, self._rdr.uncomp_size - self._pos)
                self._rbuf_off = self._pos
                self._rbuf = NativeZstd.reader_read_at(self._rdr, self._pos, fill)
                if not self._rbuf:
                    break
            rel = self._pos - self._rbuf_off
            max_scan = len(self._rbuf) if rem < 0 else min(len(self._rbuf), rel + rem)
            nl = self._rbuf.find(b"\n", rel, max_scan)
            if nl >= 0:
                seg = self._rbuf[rel : nl + 1]
                self._pos += len(seg)
                return seg if not parts else b"".join((*parts, seg))
            seg = self._rbuf[rel:max_scan]
            self._pos += len(seg)
            parts.append(seg)
            if rem >= 0:
                rem -= len(seg)
                if rem <= 0:
                    break
        return b"".join(parts)

    def read_ranges(
        self,
        offsets: Types.UInt64Array | Sequence[int],
        lengths: Types.UInt32Array | Sequence[int],
    ) -> Types.UInt8Array:
        r"""Gather multiple uncompressed `(offset, length)` spans in parallel across [Rayon](https://github.com/rayon-rs/rayon) threads.

        Maps every requested byte span onto the seek table in $O(K \log F)$ time, deduplicates
        touched frames so each compressed frame is inflated at most once across threads, and
        copies the concatenated slices into a contiguous read-only byte array without altering
        the stream's `tell()` cursor.

        Args:
            offsets: 1D sequence or integer array of uncompressed start byte offsets.
            lengths: 1D sequence or integer array of byte lengths matching `offsets`.

        Returns:
            Contiguous [NumPy](https://numpy.org/) byte array of length `sum(lengths)`
            containing all gathered spans in the exact order requested.

        Raises:
            io.UnsupportedOperation: If the stream is not backed by an indexed `0x8F92EAB1`
                seekable archive.

        Examples:
            ```python
            from io import BytesIO
            from baclib.io.zstd import SeekableZstd, SeekableZstdFile

            blob = SeekableZstd.compress(b"ATGTCACTTTCGATGGCTATCGAC", frame_size=1024)
            with SeekableZstdFile(BytesIO(blob), "rb") as zf:
                out = zf.read_ranges([12, 0], [12, 12])
            assert bytes(out) == b"ATGGCTATCGACATGTCACTTTCG"
            ```
        """
        self._check_open()
        if self._rdr is None:
            raise io.UnsupportedOperation("read_ranges() requires a Seekable Zstandard stream (`0x8F92EAB1`).")
        offs = np.ascontiguousarray(offsets, dtype=np.uint64).ravel()
        lens = np.ascontiguousarray(lengths, dtype=np.uint32).ravel()
        return NativeZstd.reader_gather_ranges(self._rdr, offs, lens)

    def write(self, data: Buffer, /) -> int:
        """Compress and write `data` into the active [Zstandard](https://facebook.github.io/zstd/) frame stream.

        Automatically rolls over into a new independent frame whenever uncompressed bytes in
        the current frame reach `frame_size`.

        Args:
            data: PEP 688 byte buffer to compress and append.

        Returns:
            Number of uncompressed bytes accepted from `data`.

        Raises:
            io.UnsupportedOperation: If the stream is opened in read mode.
        """
        self._check_open()
        if self._mode == "r" or self._enc is None:
            raise io.UnsupportedOperation("File not open for writing.")
        n = memoryview(data).nbytes
        if n == 0:
            return 0
        chunk = NativeZstd.encoder_write(self._enc, data, drain=self._fp is not None)
        if chunk and self._fp is not None:
            self._fp.write(chunk)
        self._pos += n
        return n

    def flush_frame(self) -> None:
        """Terminate the current [Zstandard](https://facebook.github.io/zstd/) frame immediately to place an explicit seek boundary.

        Subsequent writes begin a fresh independent frame recorded as its own entry in the
        trailing `0x8F92EAB1` seek table. Columnar writers such as
        [`BaczWriter`][baclib.io.bacz.BaczWriter] call `flush_frame()` between column blocks
        so column projection never inflates adjacent columns. No-op in read mode.
        """
        self._check_open()
        if self._mode == "r" or self._enc is None:
            return
        chunk = NativeZstd.encoder_flush_frame(self._enc, drain=self._fp is not None)
        if self._fp is not None:
            if chunk:
                self._fp.write(chunk)
            if hasattr(self._fp, "flush"):
                self._fp.flush()

    def flush(self) -> None:
        """Flush buffered compressed bytes to the underlying writable stream, if any."""
        self._check_open()
        if self._mode != "r" and self._fp is not None and hasattr(self._fp, "flush"):
            self._fp.flush()

    def abort(self) -> None:
        """Abort any active encoder or reader cleanly without emitting a trailing seek table."""
        if self._closed:
            return
        try:
            if self._enc is not None:
                enc = self._enc
                self._enc = None
                enc.close_raw()
            if self._rdr is not None:
                self._rdr.close_raw()
                self._rdr = None
            if self._fallback is not None:
                self._fallback.close()
                self._fallback = None
        finally:
            self._rbuf = b""
            self._fp = None
            self._closed = True

    def close(self) -> None:
        r"""Finalize any active encoder frame, append the `0x8F92EAB1` seek table, and release resources."""
        if self._closed:
            return
        try:
            if self._enc is not None:
                enc = self._enc
                self._enc = None
                tail = NativeZstd.encoder_finish(enc, drain=self._fp is not None)
                if self._fp is not None:
                    if tail:
                        self._fp.write(tail)
                    if hasattr(self._fp, "flush"):
                        self._fp.flush()
            if self._rdr is not None:
                self._rdr.close_raw()
                self._rdr = None
            if self._fallback is not None:
                self._fallback.close()
                self._fallback = None
        finally:
            self._rbuf = b""
            self._fp = None
            self._closed = True


@final
class SeekableZstd:
    """Static namespace for opening, compressing, and parallel-decompressing [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) streams.

    Provides one-shot helpers over the [Rust](https://www.rust-lang.org/) and
    [Rayon](https://github.com/rayon-rs/rayon) engine so callers can create RFC 8878 multi-frame
    `0x8F92EAB1` archives or inflate entire files into zero-copy PEP 688 buffers without
    instantiating a file wrapper manually.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        """Forbid instantiation of the static `SeekableZstd` namespace."""
        raise TypeError("SeekableZstd is a static namespace class and cannot be instantiated.")

    @staticmethod
    def open(
        file: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        mode: str = "rb",
        *,
        level: int = 3,
        frame_size: int = 65_536,
    ) -> SeekableZstdFile:
        """Open a `SeekableZstdFile` stream in `"rb"`, `"wb"`, or `"xb"` mode.

        Args:
            file: Filesystem path or binary file object.
            mode: Stream mode (`"rb"`, `"wb"`, or `"xb"`).
            level: [Zstandard](https://facebook.github.io/zstd/) compression level for write
                modes.
            frame_size: Uncompressed bytes per independent frame for write modes.

        Returns:
            Open [`SeekableZstdFile`][baclib.io.zstd.SeekableZstdFile] handle.
        """
        return SeekableZstdFile(file, mode, level=level, frame_size=frame_size)

    @staticmethod
    def compress(data: Buffer, *, level: int = 3, frame_size: int = 65_536) -> bytes:
        """Compress `data` into a multi-frame RFC 8878 [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) (`0x8F92EAB1`) payload.

        Args:
            data: Uncompressed PEP 688 byte buffer to compress.
            level: [Zstandard](https://facebook.github.io/zstd/) compression level.
            frame_size: Uncompressed bytes per independent Zstandard frame.

        Returns:
            Compressed bytes ending with a `0x184D2A5E` / `0x8F92EAB1` skippable Seek Table
            frame.

        Examples:
            ```python
            from baclib.io.zstd import SeekableZstd

            raw = b"ATGTCACTTTCG" * 512
            compressed = SeekableZstd.compress(raw, frame_size=1024)
            assert len(compressed) < len(raw)
            assert SeekableZstd.decompress(compressed) == raw
            ```
        """
        return NativeZstd.compress_seekable(data, level=level, frame_size=frame_size)

    @staticmethod
    def decompress(data: Buffer) -> bytes:
        """Decompress a single-frame or multi-frame [Zstandard](https://facebook.github.io/zstd/) buffer in parallel across [Rayon](https://github.com/rayon-rs/rayon) threads.

        When `data` carries a `0x8F92EAB1` seek table, decodes independent frames concurrently;
        otherwise falls back to streaming single-frame decompression.

        Args:
            data: Compressed Zstandard PEP 688 byte buffer.

        Returns:
            Decompressed payload.
        """
        return NativeZstd.decompress_bytes(data)

    @staticmethod
    def decompress_file(path: str | Path) -> Buffer:
        """Read and parallel-decompress an entire `.zst` file into a zero-copy PEP 688 `Buffer`.

        Returns a [Rust](https://www.rust-lang.org/)-owned memory buffer directly to Python
        (avoiding an extra `bytes` allocation), used by [`BaseReader`][baclib.io.base.BaseReader]
        to feed Rust [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
        parsers directly from disk.

        Args:
            path: Path to the `.zst` file on disk.

        Returns:
            Read-only PEP 688 `Buffer` holding the full decompressed file bytes.
        """
        return NativeZstd.decompress_file_buffer(path)
