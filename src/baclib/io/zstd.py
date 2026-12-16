r"""`bgzip`-style Seekable Zstandard (`zeekstd`, RFC-8878 + `0x8F92EAB1`) streams (`SeekableZstd`, `SeekableZstdFile`)."""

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
    r"""Binary file stream providing `bgzip`-style random-access Seekable Zstandard reading and frame-chunked writing.

    Files written by `SeekableZstdFile` emit independent Zstandard frames (default `64 KiB` uncompressed) followed by
    the official RFC-8878 skippable Seek Table frame (`0x184D2A5E` / `0x8F92EAB1`), remaining 100% compatible with
    `zstd -d` and stdlib `compression.zstd` while supporting $O(1)$ `.seek()` + $O(\log M)$ random frame reads and
    Rayon-parallel multi-frame decompression. Legacy single-frame `.zst` inputs fall back transparently to
    `compression.zstd.ZstdFile`.
    """

    _READ_BUF_BYTES: ClassVar[int] = 65_536

    __slots__ = (
        "_closed",
        "_close_fp",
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
        if not isinstance(mode, str):
            raise ValueError("mode must be a str.")
        norm_mode = mode.removesuffix("b")
        if norm_mode not in ("r", "w", "x"):
            raise ValueError(f"Invalid SeekableZstdFile mode {mode!r}; expected 'rb', 'wb', or 'xb'.")
        if frame_size < 1024:
            raise ValueError(f"frame_size must be >= 1024 bytes, got {frame_size}.")

        self._closed: bool = False
        self._close_fp: bool = False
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
            rdr = NativeZstd.reader_open_bytes(file.getbuffer())
            if rdr is not None:
                self._rdr = rdr
                self._fp = file
            else:
                self._fallback = zstd.ZstdFile(file, mode="rb")
        elif hasattr(file, "read"):
            rdr = self._try_open_handle_seekable(file)
            if rdr is not None:
                self._rdr = rdr
                self._fp = file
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
        return self._closed

    @property
    def name(self) -> str:
        self._check_open()
        if self._path is not None:
            return str(self._path)
        if self._fallback is not None:
            return str(self._fallback.name)
        return str(getattr(self._fp, "name", ""))

    @property
    def is_seekable_zstd(self) -> bool:
        r"""Return `True` when backed by an indexed multi-frame `0x8F92EAB1` Seekable Zstandard stream."""
        return self._rdr is not None or self._enc is not None

    @property
    def n_frames(self) -> int:
        r"""Number of independent Zstandard frames in the seek table (`0` for non-seekable fallback streams)."""
        return self._rdr.n_frames if self._rdr is not None else 0

    @property
    def uncompressed_size(self) -> int:
        r"""Exact total uncompressed byte length from the seek table (`-1` if non-seekable fallback)."""
        return self._rdr.uncomp_size if self._rdr is not None else -1

    def readable(self) -> bool:
        self._check_open()
        return self._mode == "r"

    def writable(self) -> bool:
        self._check_open()
        return self._mode != "r"

    def seekable(self) -> bool:
        self._check_open()
        if self._rdr is not None:
            return True
        if self._fallback is not None:
            return bool(self._fallback.seekable())
        return False

    def tell(self) -> int:
        self._check_open()
        if self._fallback is not None:
            return int(self._fallback.tell())
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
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
        self._check_open()
        if self._fallback is not None:
            return self._fallback.read1(size)
        eff = self._READ_BUF_BYTES if size < 0 else size
        return self.read(eff)

    def readinto(self, b: Buffer) -> int:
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
        r"""Gather multiple uncompressed `(offset, length)` byte spans in parallel across Rayon threads."""
        self._check_open()
        if self._rdr is None:
            raise io.UnsupportedOperation("read_ranges() requires a Seekable Zstandard stream (`0x8F92EAB1`).")
        offs = np.ascontiguousarray(offsets, dtype=np.uint64).ravel()
        lens = np.ascontiguousarray(lengths, dtype=np.uint32).ravel()
        return NativeZstd.reader_gather_ranges(self._rdr, offs, lens)

    def write(self, data: Buffer, /) -> int:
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
        r"""Terminate the current independent Zstandard frame immediately to establish a seek boundary."""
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
        self._check_open()
        if self._mode != "r" and self._fp is not None and hasattr(self._fp, "flush"):
            self._fp.flush()

    def close(self) -> None:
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
            self._closed = True
            if self._close_fp and self._fp is not None:
                fp = self._fp
                self._fp = None
                fp.close()
            else:
                self._fp = None


@final
class SeekableZstd:
    r"""Static utilities for one-shot Seekable Zstandard (`0x8F92EAB1`) compression and parallel decompression."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("SeekableZstd is a static namespace class and cannot be instantiated.")

    @staticmethod
    def open(
        file: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        mode: str = "rb",
        *,
        level: int = 3,
        frame_size: int = 65_536,
    ) -> SeekableZstdFile:
        r"""Open a Seekable Zstandard binary stream (`mode='rb'`, `'wb'`, or `'xb'`)."""
        return SeekableZstdFile(file, mode, level=level, frame_size=frame_size)

    @staticmethod
    def compress(data: Buffer, *, level: int = 3, frame_size: int = 65_536) -> bytes:
        r"""Compress `data` into a multi-frame RFC-8878 Seekable Zstandard (`0x8F92EAB1`) `bytes` payload."""
        return NativeZstd.compress_seekable(data, level=level, frame_size=frame_size)

    @staticmethod
    def decompress(data: Buffer) -> bytes:
        r"""Decompress a single-frame or multi-frame Seekable Zstandard buffer (parallel across Rayon threads)."""
        return NativeZstd.decompress_bytes(data)

    @staticmethod
    def decompress_file(path: str | Path) -> Buffer:
        r"""Read and parallel-decompress an entire `.zst` file into a zero-copy PEP 688 `Buffer`."""
        return NativeZstd.decompress_file_buffer(path)
