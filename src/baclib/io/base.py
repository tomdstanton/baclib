"""Abstract base classes for streaming, magic-byte decompression, `mmap`, and Structure-of-Arrays batch I/O."""

import mmap
import sys
from abc import ABC, abstractmethod
from collections.abc import Buffer, Callable, Iterable, Iterator
from compression import bz2, gzip, lzma, zstd
from enum import StrEnum
from io import BufferedIOBase, BytesIO, RawIOBase
from itertools import islice
from os import fstat
from pathlib import Path
from re import IGNORECASE, Pattern
from re import compile as re_compile
from re import escape as re_escape
from stat import S_ISREG
from typing import IO, Any, ClassVar, Self, TypeIs, cast, get_args, get_origin

from baclib.io.zstd import SeekableZstd, SeekableZstdFile
from baclib.struct import Batch, View


class BioFormat(StrEnum):
    r"""Genomic, alignment, motif, and phylogenetic file formats managed by [`BioIO`][baclib.io.auto.BioIO]."""

    FASTA = "fasta"
    FASTQ = "fastq"
    GENBANK = "genbank"
    GFF = "gff"
    GFA = "gfa"
    MEME = "meme"
    TRANSFAC = "transfac"
    PAF = "paf"
    BED = "bed"
    VCF = "vcf"
    HMM = "hmm"
    NEWICK = "newick"

    @property
    def extensions(self) -> tuple[str, ...]:
        r"""Canonical file extensions (without leading dot) associated with this format."""
        return _BaseIO.FORMAT_EXTENSIONS[self]

    @property
    def reader_cls(self) -> type[BaseReader[Any, Any]]:
        r"""Registered [`BaseReader`][baclib.io.base.BaseReader] subclass for this format."""
        if (cls_r := _BaseIO._READER_REGISTRY.get(self)) is None:
            raise LookupError(f"No BaseReader registered for BioFormat.{self.name}.")
        return cls_r

    @property
    def writer_cls(self) -> type[BaseWriter[Any, Any]] | None:
        r"""Registered [`BaseWriter`][baclib.io.base.BaseWriter] subclass for this format (or `None` if read-only)."""
        return _BaseIO._WRITER_REGISTRY.get(self)

    @classmethod
    def resolve(cls, fmt: BioFormat | str) -> BioFormat:
        r"""Resolve a `BioFormat`, format name (`'fasta'`), or file extension (`'.fna.gz'`, `'gff3'`) to `BioFormat`."""
        if isinstance(fmt, cls):
            return fmt
        token = str(fmt).strip().lower()
        if not token:
            raise ValueError("Empty biological format specifier.")
        if token in cls._value2member_map_:
            return cls(token)
        upper = token.upper()
        if upper in cls.__members__:
            return cls.__members__[upper]
        stem, _ = _BaseIO.strip_compression(token)
        ext = stem.rsplit(".", 1)[-1].lstrip(".")
        if (by_ext := _BaseIO.EXT_TO_FORMAT.get(ext)) is not None:
            return by_ext
        raise ValueError(f"Unknown biological file format: {fmt!r}.")

    @classmethod
    def from_path(cls, filepath: str | Path) -> BioFormat | None:
        r"""Infer `BioFormat` from a file path's extension (ignoring `.gz`/`.bz2`/`.xz`/`.zst`/`.zstd`), or `None`."""
        name = Path(filepath).name
        if not name or name == "-":
            return None
        stem, _ = _BaseIO.strip_compression(name)
        if "." not in stem:
            return None
        ext = stem.rsplit(".", 1)[-1].lower()
        return _BaseIO.EXT_TO_FORMAT.get(ext)


class PeekableReader(BufferedIOBase):
    r"""Non-consuming lookahead binary stream wrapper supporting format & magic-byte header sniffing."""

    __slots__ = ("_raw", "_buf", "_owned", "_close_raw")

    def __init__(
        self,
        raw: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        owned: tuple[Any, ...] = (),
        close_raw: bool = True,
    ) -> None:
        super().__init__()
        self._raw = raw
        self._buf = bytearray()
        self._owned = owned
        self._close_raw = bool(close_raw)

    def readable(self) -> bool:
        return True

    @property
    def name(self) -> Any:
        return getattr(self._raw, "name", "")

    def fileno(self) -> int:
        return int(self._raw.fileno())

    def tell(self) -> int:
        return int(self._raw.tell()) - len(self._buf)

    def peek(self, size: int = 8192) -> bytes:
        r"""Return up to `size` upcoming bytes without advancing the stream position."""
        target = max(int(size), 1)
        while len(self._buf) < target:
            chunk = self._raw.read(max(target - len(self._buf), 8192))
            if not chunk:
                break
            self._buf.extend(chunk)
        return bytes(self._buf[:target])

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            rest = self._raw.read()
            if not self._buf:
                return rest if isinstance(rest, bytes) else bytes(rest)
            out = bytes(self._buf) + (rest if isinstance(rest, bytes) else bytes(rest))
            self._buf.clear()
            return out
        if size == 0:
            return b""
        if len(self._buf) >= size:
            out = bytes(self._buf[:size])
            del self._buf[:size]
            return out
        parts: list[bytes] = []
        rem = size
        if self._buf:
            parts.append(bytes(self._buf))
            rem -= len(self._buf)
            self._buf.clear()
        while rem > 0:
            chunk = self._raw.read(rem)
            if not chunk:
                break
            b_chunk = chunk if isinstance(chunk, bytes) else bytes(chunk)
            parts.append(b_chunk)
            rem -= len(b_chunk)
        return b"".join(parts) if len(parts) != 1 else parts[0]

    def read1(self, size: int = -1) -> bytes:
        if self._buf:
            if size < 0 or size >= len(self._buf):
                out = bytes(self._buf)
                self._buf.clear()
                return out
            out = bytes(self._buf[:size])
            del self._buf[:size]
            return out
        n = 65536 if size < 0 else size
        chunk = self._raw.read(n)
        return chunk if isinstance(chunk, bytes) else bytes(chunk)

    def readinto(self, b: Buffer) -> int:
        mv = memoryview(b).cast("B")
        data = self.read(len(mv))
        n = len(data)
        mv[:n] = data
        return n

    def close(self) -> None:
        if not self.closed:
            self._buf.clear()
            try:
                if self._close_raw:
                    self._raw.close()
            finally:
                for fh in reversed(self._owned):
                    fh.close()
                super().close()


class _BaseIO:
    r"""Shared file-extension validation, magic-byte compression detection, and generic type introspection."""

    _FORMAT: ClassVar[BioFormat | None] = None
    _EXTENSIONS: ClassVar[tuple[str, ...]] = ()
    _FILE_REGEX: ClassVar[Pattern[str] | None] = None
    _scalar_cls: ClassVar[Any] = None
    _batch_cls: ClassVar[Any] = None

    FORMAT_EXTENSIONS: ClassVar[dict[BioFormat, tuple[str, ...]]] = {
        BioFormat.FASTA: ("fasta", "fa", "fna", "ffn", "fas", "faa"),
        BioFormat.FASTQ: ("fastq", "fq"),
        BioFormat.GENBANK: ("gb", "gbk", "gbff", "genbank"),
        BioFormat.GFF: ("gff", "gff3", "gtf"),
        BioFormat.GFA: ("gfa",),
        BioFormat.MEME: ("meme",),
        BioFormat.TRANSFAC: ("transfac", "tf", "pfm"),
        BioFormat.PAF: ("paf",),
        BioFormat.BED: ("bed",),
        BioFormat.VCF: ("vcf",),
        BioFormat.HMM: ("hmm",),
        BioFormat.NEWICK: ("nwk", "newick", "nhx", "tree", "tre"),
    }
    EXT_TO_FORMAT: ClassVar[dict[str, BioFormat]] = {
        ext: fmt for fmt, exts in FORMAT_EXTENSIONS.items() for ext in exts
    }
    _READER_REGISTRY: ClassVar[dict[BioFormat, type[BaseReader[Any, Any]]]] = {}
    _WRITER_REGISTRY: ClassVar[dict[BioFormat, type[BaseWriter[Any, Any]]]] = {}

    MAGIC_GZIP: ClassVar[bytes] = b"\x1f\x8b"
    MAGIC_BZIP2: ClassVar[bytes] = b"BZh"
    MAGIC_XZ: ClassVar[bytes] = b"\xfd7zXZ\x00"
    MAGIC_ZSTD: ClassVar[bytes] = b"\x28\xb5\x2f\xfd"

    _OPENERS: ClassVar[dict[str, Callable[..., Any]]] = {
        "gz": gzip.open,
        "gzip": gzip.open,
        "bz2": bz2.open,
        "bzip2": bz2.open,
        "xz": lzma.open,
        "lzma": lzma.open,
        "zst": SeekableZstd.open,
        "zstd": SeekableZstd.open,
    }
    _COMPRESSION_SUFFIXES: ClassVar[dict[str, str]] = {
        "gz": "gz",
        "gzip": "gz",
        "bz2": "bz2",
        "bzip2": "bz2",
        "xz": "xz",
        "lzma": "xz",
        "zst": "zst",
        "zstd": "zst",
    }

    __slots__ = ()

    @property
    def format(self) -> BioFormat:
        r"""Canonical [`BioFormat`][baclib.io.base.BioFormat] handled by this reader or writer."""
        if (fmt := type(self)._FORMAT) is None:
            raise AttributeError(f"{type(self).__name__} does not declare a BioFormat.")
        return fmt

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls._FORMAT is not None and not cls._EXTENSIONS:
            cls._EXTENSIONS = cls.FORMAT_EXTENSIONS[cls._FORMAT]
        if cls._EXTENSIONS and "_FILE_REGEX" not in cls.__dict__:
            ext_pat = "|".join(re_escape(ext.lstrip(".")) for ext in cls._EXTENSIONS)
            comp_pat = "|".join(re_escape(comp) for comp in cls._OPENERS)
            cls._FILE_REGEX = re_compile(
                rf"\.(?P<ext>{ext_pat})(\.(?P<compression>{comp_pat}))?$",
                IGNORECASE,
            )

        for base in getattr(cls, "__orig_bases__", ()):
            origin = get_origin(base)
            if origin is not None and isinstance(origin, type) and issubclass(origin, _BaseIO):
                args = get_args(base)
                if len(args) >= 2:
                    scalar_cand = get_origin(args[0]) or args[0]
                    batch_cand = get_origin(args[1]) or args[1]
                    if isinstance(scalar_cand, type) and issubclass(scalar_cand, View):
                        cls._scalar_cls = scalar_cand
                    if isinstance(batch_cand, type) and issubclass(batch_cand, Batch):
                        cls._batch_cls = batch_cand
                break

        if cls._FORMAT is not None and not getattr(cls, "__abstractmethods__", None):
            if "BaseReader" in globals() and issubclass(cls, BaseReader):
                cls._READER_REGISTRY[cls._FORMAT] = cls
            elif "BaseWriter" in globals() and issubclass(cls, BaseWriter):
                cls._WRITER_REGISTRY[cls._FORMAT] = cls

    @staticmethod
    def _norm_bytes(val: Buffer | str) -> bytes:
        r"""Coerce `str` (UTF-8) or `Buffer` (`bytes`, `np.bytes_`, `bytearray`, `memoryview`) to `bytes`."""
        return val.encode("utf-8") if isinstance(val, str) else bytes(val)

    @classmethod
    def normalize_compression(cls, compression: str | None) -> str | None:
        r"""Normalize a compression specifier (`'gz'`, `'zst'`, `'xz'`, `'bz2'`, or `None`) to canonical form."""
        if compression is None:
            return None
        key = compression.strip().lstrip(".").lower()
        if not key or key in ("none", "raw", "plain"):
            return None
        if (canon := cls._COMPRESSION_SUFFIXES.get(key)) is not None:
            return canon
        raise ValueError(f"Unsupported compression codec {compression!r}; expected 'gz', 'bz2', 'xz', or 'zst'.")

    @classmethod
    def strip_compression(cls, name: str | Path) -> tuple[str, str | None]:
        r"""Split an optional trailing compression suffix (`.gz`, `.bz2`, `.xz`, `.zst`) from `name`."""
        s = str(name)
        if "." not in s:
            return s, None
        stem, tail = s.rsplit(".", 1)
        if (canon := cls._COMPRESSION_SUFFIXES.get(tail.lower())) is not None and stem:
            return stem, canon
        return s, None

    @classmethod
    def wrap_compressor(cls, handle: IO[bytes] | BufferedIOBase | RawIOBase, compression: str) -> IO[bytes]:
        r"""Wrap writable `handle` in a streaming `.gz`, `.bz2`, `.xz`, or `.zst` compressor."""
        canon = cls.normalize_compression(compression)
        match canon:
            case "gz":
                return cast(IO[bytes], gzip.GzipFile(fileobj=handle, mode="wb"))
            case "bz2":
                return cast(IO[bytes], bz2.BZ2File(cast(IO[bytes], handle), mode="wb"))
            case "xz":
                return cast(IO[bytes], lzma.LZMAFile(cast(IO[bytes], handle), mode="wb"))
            case "zst":
                return cast(IO[bytes], SeekableZstdFile(handle, mode="wb"))
            case _:
                raise ValueError(f"Unsupported compression codec: {compression!r}.")

    @classmethod
    def open_output_stream(
        cls,
        dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        compression: str | None = None,
    ) -> tuple[IO[bytes], bool]:
        r"""Open `dest` (`Path`, `'-'` for `stdout`, or writable `IO[bytes]`) and return `(handle, close_on_exit)`."""
        explicit_comp = cls.normalize_compression(compression)
        if isinstance(dest, (str, Path)):
            if str(dest) == "-":
                if explicit_comp is not None:
                    return cls.wrap_compressor(sys.stdout.buffer, explicit_comp), True
                return sys.stdout.buffer, False
            path = Path(dest)
            _, ext_comp = cls.strip_compression(path.name)
            eff_comp = explicit_comp if explicit_comp is not None else ext_comp
            opener = cls._OPENERS[eff_comp] if eff_comp is not None else open
            return cast(IO[bytes], opener(path, mode="wb")), True
        if explicit_comp is not None:
            return cls.wrap_compressor(dest, explicit_comp), True
        return cast(IO[bytes], dest), False

    @classmethod
    def detect_compression(cls, header: bytes) -> str | None:
        r"""Identify `.gz`, `.bz2`, `.xz`, or `.zst` compression strictly from leading magic bytes."""
        if header.startswith(cls.MAGIC_GZIP):
            return "gz"
        if header.startswith(cls.MAGIC_ZSTD):
            return "zst"
        if header.startswith(cls.MAGIC_BZIP2):
            return "bz2"
        if header.startswith(cls.MAGIC_XZ):
            return "xz"
        return None

    @classmethod
    def wrap_decompressor(cls, handle: IO[bytes] | BufferedIOBase | RawIOBase) -> PeekableReader:
        r"""Wrap `handle` in a `PeekableReader`, transparently layering decompressors when magic bytes match."""
        owned: list[Any] = []
        cur: PeekableReader = handle if isinstance(handle, PeekableReader) else PeekableReader(handle)
        for _ in range(4):
            comp = cls.detect_compression(cur.peek(6))
            if comp is None:
                break
            owned.append(cur)
            match comp:
                case "gz":
                    dec: Any = gzip.GzipFile(fileobj=cur, mode="rb")
                case "bz2":
                    dec = bz2.BZ2File(cur, mode="rb")
                case "xz":
                    dec = lzma.LZMAFile(cast(IO[bytes], cur), mode="rb")
                case _:
                    dec = SeekableZstdFile(cur, mode="rb")
            cur = PeekableReader(dec, owned=tuple(owned))
            owned = []
        return cur

    @classmethod
    def _open_path(cls, filepath: str | Path, mode: str) -> IO[bytes]:
        r"""Open a plain or compressed binary handle, supporting magic-byte decompression & content sniffing on read."""
        path = Path(filepath)
        m = cls._FILE_REGEX.search(path.name) if cls._FILE_REGEX is not None else None
        if "r" not in mode:
            if m is None:
                raise NotImplementedError(f"Unsupported format: {path}")
            comp = m.group("compression")
            opener = cls._OPENERS.get(comp.lower() if comp else "", open)
            return opener(path, mode=mode)

        raw_fh = open(path, "rb")
        try:
            hdr = raw_fh.peek(6)[:6]
            magic_comp = cls.detect_compression(hdr)
            ext_comp = m.group("compression") if m is not None else None
            if magic_comp is not None:
                raw_fh.close()
                fh: IO[bytes] = cls._OPENERS[magic_comp](path, mode="rb")
            elif ext_comp:
                raw_fh.close()
                fh = cls._OPENERS[ext_comp.lower()](path, mode="rb")
            else:
                fh = raw_fh
        except Exception:
            raw_fh.close()
            raise

        if m is not None:
            return fh

        peek_fh = PeekableReader(fh)
        if issubclass(cls, BaseReader) and cls.sniff(peek_fh.peek(8192)):
            return cast(IO[bytes], peek_fh)
        peek_fh.close()
        raise NotImplementedError(f"Unsupported format: {path}")


class BaseReader[T: View, B: Batch[Any]](_BaseIO, Iterator[T], ABC):
    r"""Abstract base class for chunked binary stream readers and SoA batch loaders.

    Subclasses declare `_EXTENSIONS` and implement [`_iter_records`][baclib.io.base.BaseReader._iter_records]
    (and optionally override [`load`][baclib.io.base.BaseReader.load] for vectorized batch loading).

    Args:
        handle: Open binary stream (`IO[bytes]`).
        chunk_size: Read buffer size in bytes for streaming iteration (default 4 MiB).
    """

    __slots__ = (
        "_handle",
        "_chunk_size",
        "_stream",
        "_stream_started",
        "_raw_bytes",
        "_mmap",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        """Initialize the stateful stream reader."""
        self._handle = handle
        self._chunk_size = chunk_size
        self._raw_bytes: Buffer | None = None
        self._mmap: mmap.mmap | None = None
        self._stream_started: bool = False
        self._stream: Iterator[T] = self._iter_records()

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Return `True` when `peek` matches this reader's uncompressed leading byte grammar."""
        del peek
        return False

    @classmethod
    def from_bytes(
        cls,
        data: Buffer,
        **kwargs: Any,
    ) -> Self:
        """Construct a reader from an in-memory binary buffer (`bytes`, `bytearray`, `memoryview`, or `Buffer`)."""
        hdr = bytes(memoryview(data)[:6])
        if cls.detect_compression(hdr) is not None:
            return cls(cls.wrap_decompressor(BytesIO(data)), **kwargs)
        inst = cls(BytesIO(data), **kwargs)
        inst._raw_bytes = data
        return inst

    def _read_all_bytes(self) -> Buffer:
        """Return the entire remaining payload as a zero-copy `Buffer` (`mmap`, `raw_bytes`, or `bytes`)."""
        if self._raw_bytes is not None and isinstance(self._handle, BytesIO) and self._handle.tell() == 0:
            raw = self._raw_bytes
            self._handle.seek(memoryview(raw).nbytes)
            return raw

        if isinstance(self._handle, SeekableZstdFile) and self._handle.is_seekable_zstd and self._handle.tell() == 0:
            if self._handle._path is not None:
                buf = SeekableZstd.decompress_file(self._handle._path)
                self._handle.seek(self._handle.uncompressed_size)
                return buf

        if self._mmap is None and not isinstance(
            self._handle,
            (BytesIO, PeekableReader, gzip.GzipFile, bz2.BZ2File, lzma.LZMAFile, zstd.ZstdFile, SeekableZstdFile),
        ):
            try:
                if self._handle.tell() == 0:
                    fd = self._handle.fileno()
                    st = fstat(fd)
                    if S_ISREG(st.st_mode):
                        if st.st_size == 0:
                            return b""
                        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                        self._handle.seek(st.st_size)
                        self._mmap = mm
                        return mm
            except OSError, ValueError:
                pass

        return self._handle.read()

    @classmethod
    def from_file(
        cls,
        filepath: str | Path,
        **kwargs: Any,
    ) -> Self:
        """Open a plain or compressed (`.gz`, `.bz2`, `.xz`, `.zst`, `.zstd`) file for reading."""
        return cls(cls._open_path(filepath, mode="rb"), **kwargs)

    def __iter__(self) -> Self:
        """Return the stateful iterator object itself."""
        return self

    def __next__(self) -> T:
        """Fetch the next scalar record from the stream."""
        self._stream_started = True
        return next(self._stream)

    def __enter__(self) -> Self:
        """Enter the runtime context for the reader."""
        return self

    def __exit__(self, *_: object) -> None:
        """Exit the runtime context and close the underlying binary stream."""
        self.close()

    @property
    def closed(self) -> bool:
        """Whether the underlying binary stream is closed."""
        return bool(getattr(self._handle, "closed", False))

    def close(self) -> None:
        """Close any memory-mapped view and the underlying binary stream."""
        if self._mmap is not None:
            mm = self._mmap
            self._mmap = None
            try:
                mm.close()
            except BufferError:
                pass
        self._handle.close()

    def _iter_line_chunks(self) -> Iterator[bytes]:
        r"""Yield newline-aligned byte blocks (~`_chunk_size` bytes) from `self._handle`."""
        buf = bytearray()
        while chunk := self._handle.read(self._chunk_size):
            buf.extend(chunk)
            if (nl := buf.rfind(b"\n")) >= 0:
                block = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                yield block
        if buf:
            yield bytes(buf)

    @abstractmethod
    def _iter_records(self) -> Iterator[T]:
        """Stateful generator yielding scalar view records across chunk boundaries."""

    def iter_batches(self, batch_size: int = 4096) -> Iterator[B]:
        r"""Stream contiguous Structure-of-Arrays `Batch` chunks of up to `batch_size` records."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if (batch_cls := type(self)._batch_cls) is None:
            raise TypeError(f"{type(self).__name__} must parameterize BaseReader[T, B] or override iter_batches().")
        step = int(batch_size)
        while chunk := list(islice(self, step)):
            yield batch_cls.from_list(chunk)

    def load(self, limit: int | None = None) -> B:
        """Load the stream into memory as a contiguous Structure-of-Arrays `Batch` (up to `limit` records)."""
        if (batch_cls := type(self)._batch_cls) is None:
            raise TypeError(f"{type(self).__name__} must parameterize BaseReader[T, B] or override load().")
        if limit is not None:
            return batch_cls.empty() if limit <= 0 else batch_cls.from_list(list(islice(self, int(limit))))
        return batch_cls.from_list(list(self))


class BaseWriter[T: View, B: Batch[Any]](_BaseIO, ABC):
    r"""Abstract base class for binary stream writers and one-shot byte/file serializers.

    Subclasses declare `_EXTENSIONS` and implement [`_format_scalar`][baclib.io.base.BaseWriter._format_scalar]
    (plus optional [`_header`][baclib.io.base.BaseWriter._header] and vectorized
    [`_format_batch`][baclib.io.base.BaseWriter._format_batch]).

    Args:
        handle: Open writable binary stream (`IO[bytes]`).
    """

    __slots__ = (
        "_handle",
        "_wrote_header",
        "_close_handle",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
    ) -> None:
        """Initialize the stateful stream writer."""
        self._handle = handle
        self._wrote_header = False
        self._close_handle = True

    @classmethod
    def from_bytes(
        cls,
        buf: BytesIO | None = None,
        **kwargs: Any,
    ) -> Self:
        """Construct a writer backed by an in-memory `BytesIO` buffer."""
        return cls(buf if buf is not None else BytesIO(), **kwargs)

    @classmethod
    def from_file(
        cls,
        filepath: str | Path,
        **kwargs: Any,
    ) -> Self:
        """Open a plain or compressed (`.gz`, `.bz2`, `.xz`, `.zst`, `.zstd`) file for writing."""
        return cls(cls._open_path(filepath, mode="wb"), **kwargs)

    def __enter__(self) -> Self:
        """Enter the runtime context for the writer."""
        return self

    def __exit__(self, *_: object) -> None:
        """Exit the runtime context and close the underlying binary stream."""
        self.close()

    def flush(self) -> None:
        """Flush buffered bytes to the underlying stream."""
        self._handle.flush()

    @property
    def closed(self) -> bool:
        """Whether the underlying binary stream is closed."""
        return bool(getattr(self._handle, "closed", False))

    def close(self) -> None:
        """Flush or close the underlying binary stream."""
        if self._close_handle:
            self._handle.close()
        else:
            self._handle.flush()

    def getvalue(self) -> bytes:
        """Return the written bytes when backed by an in-memory `BytesIO` buffer."""
        if isinstance(self._handle, BytesIO):
            return self._handle.getvalue()
        raise TypeError(f"{type(self).__name__} is not backed by an in-memory BytesIO buffer.")

    def _header(self) -> bytes:
        """Optional format header written once before the first record or batch."""
        return b""

    @abstractmethod
    def _format_scalar(self, item: T) -> bytes:
        """Format a single scalar view record as `bytes` (including trailing newline)."""

    def _format_scalar_buffer(self, item: T) -> Buffer:
        """Format a single scalar view record as a `Buffer` when backed by Rust `BlBuf`."""
        return self._format_scalar(item)

    def _format_batch(self, batch: B) -> bytes:
        """Format a Structure-of-Arrays `Batch` of records as `bytes`."""
        return b"".join(self._format_scalar(item) for item in batch)

    def _format_batch_buffer(self, batch: B) -> Buffer:
        """Format a Structure-of-Arrays `Batch` as a zero-copy `Buffer` when backed by Rust `BlBuf`."""
        return self._format_batch(batch)

    def _is_batch(self, data: object) -> TypeIs[B]:
        return isinstance(data, type(self)._batch_cls or Batch)

    def _is_scalar(self, data: object) -> TypeIs[T]:
        return isinstance(data, type(self)._scalar_cls or View)

    def write(self, data: T | B | Iterable[T]) -> int:
        """Write a scalar record, a `Batch`, or an iterable of records to the stream.

        Returns:
            int: Total number of bytes written in this call.
        """
        written = 0
        if not self._wrote_header:
            self._wrote_header = True
            if hdr := self._header():
                written += self._handle.write(hdr)

        if self._is_batch(data):
            payload: Buffer = self._format_batch_buffer(data)
        elif self._is_scalar(data):
            payload = self._format_scalar_buffer(data)
        else:
            payload = b"".join(self._format_scalar(item) for item in data)

        if memoryview(payload).nbytes > 0:
            written += self._handle.write(payload)
        return written

    @classmethod
    def to_bytes(
        cls,
        data: T | B | Iterable[T],
        **kwargs: Any,
    ) -> bytes:
        """Serialize a scalar record, `Batch`, or iterable of records directly to `bytes`."""
        buf = BytesIO()
        writer = cls(buf, **kwargs)
        writer.write(data)
        return buf.getvalue()

    @classmethod
    def to_file(
        cls,
        filepath: str | Path,
        data: T | B | Iterable[T],
        **kwargs: Any,
    ) -> Path:
        """Serialize a scalar record, `Batch`, or iterable of records to a plain or compressed file."""
        path = Path(filepath)
        with cls.from_file(path, **kwargs) as writer:
            writer.write(data)
        return path
