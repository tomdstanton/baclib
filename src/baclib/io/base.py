r"""Abstract streaming I/O base classes, format registry, and transparent magic-byte decompression.

This module defines the shared I/O substrate underneath every biological file parser and
serializer in baclib. Microbial genomics repositories mix uncompressed assemblies,
[gzip](https://www.gnu.org/software/gzip/)-compressed
[GenBank](https://www.ncbi.nlm.nih.gov/genbank/) records, and
[Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
sequence archives across local disks, object stores, and Unix pipes (stdin/stdout). `_BaseIO`,
`BaseReader`, and `BaseWriter` unify four capabilities:

- **Format registry and extension mapping** ([`BioFormat`][baclib.io.base.BioFormat]): maps
  standard bioinformatics and binary columnar formats ([FASTA](https://en.wikipedia.org/wiki/FASTA_format),
  [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format), GenBank,
  [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md),
  [GFA](https://gfa-spec.github.io/GFA-spec/), [MEME](https://meme-suite.org/),
  [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC),
  [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md),
  [BED](https://samtools.github.io/hts-specs/BEDv1.pdf),
  [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf), [HMMER](http://hmmer.org/),
  [Newick](https://en.wikipedia.org/wiki/Newick_format), TSV, and `.bacz`) to their canonical
  file extensions and auto-registers concrete `BaseReader` and `BaseWriter` subclasses via
  `__init_subclass__`.
- **Magic-byte compression dispatch**: identifies `.gz` (`b"\x1f\x8b"`),
  [bzip2](https://sourceware.org/bzip2/) `.bz2` (`b"BZh"`), [XZ](https://tukaani.org/xz/) `.xz`
  (`b"\xfd7zXZ\x00"`), and [Zstandard](https://facebook.github.io/zstd/) `.zst`
  (`b"\x28\xb5\x2f\xfd"`) from leading stream bytes, even on non-seekable pipes or
  extensionless paths, using [`PeekableReader`][baclib.io.base.PeekableReader] to preserve
  lookahead bytes.
- **Bounded-memory streaming**: reads arbitrarily large cohort files in fixed chunks
  ($O(\text{chunk\_size} + \text{batch\_size})$ RAM) via `iter_batches()` and scalar iteration.
- **Zero-copy bulk loading**: when loading an unread regular file via `BaseReader.load()`,
  `BaseReader` reads plain files through
  [memory-mapped](https://en.wikipedia.org/wiki/Memory-mapped_file) I/O, parallel-decompresses
  seekable `.zst` files via
  [`SeekableZstd.decompress_file`][baclib.io.zstd.SeekableZstd.decompress_file], or borrows
  in-memory `Buffer` objects directly without copying into intermediate Python `bytes`.

Examples:
    Resolve format enums, strip compression suffixes, and inspect compressed streams without
    consuming payload bytes:

    ```python
    import gzip
    from io import BytesIO
    from baclib.io.base import BioFormat, PeekableReader, _BaseIO

    assert BioFormat.from_path("GCF_000005845.2_genomic.fna.gz") is BioFormat.FASTA
    assert BioFormat.resolve("gff3") is BioFormat.GFF
    assert _BaseIO.strip_compression("NC_000913.3.gbff.zst") == ("NC_000913.3.gbff", "zst")

    gz_payload = gzip.compress(b">NC_000913.3 dnaA\nATGTCACTTTCG\n")
    assert _BaseIO.detect_compression(gz_payload[:6]) == "gz"

    with _BaseIO.wrap_decompressor(BytesIO(gz_payload)) as stream:
        assert isinstance(stream, PeekableReader)
        assert stream.peek(12) == b">NC_000913.3"
        assert stream.read() == b">NC_000913.3 dnaA\nATGTCACTTTCG\n"
    ```
"""

import importlib
import mmap
import sys
from abc import ABC, abstractmethod
from collections.abc import Buffer, Callable, Iterable, Iterator, Mapping, Sequence
from compression import bz2, gzip, lzma, zstd
from enum import StrEnum
from io import BufferedIOBase, BytesIO, RawIOBase
from os import fstat
from pathlib import Path
from re import IGNORECASE, Pattern
from re import compile as re_compile
from re import escape as re_escape
from stat import S_ISREG
from types import MappingProxyType
from typing import IO, Any, ClassVar, Literal, Self, TypeIs, cast, get_args, get_origin

from baclib.io.zstd import SeekableZstd, SeekableZstdFile
from baclib.struct import Batch, Struct, View


class BioFormat(StrEnum):
    """Enumeration of biological file formats managed by [`BioIO`][baclib.io.auto.BioIO].

    Each member identifies a canonical bioinformatics text or binary format and exposes its
    registered file extensions, [`BaseReader`][baclib.io.base.BaseReader] subclass, and
    [`BaseWriter`][baclib.io.base.BaseWriter] subclass. String values are lowercase format names
    (for example `"fasta"` or `"genbank"`), making `BioFormat` directly usable in CLI options
    and configuration files.

    Attributes:
        FASTA: Unaligned nucleotide or protein sequences in
            [FASTA](https://en.wikipedia.org/wiki/FASTA_format) format (`.fasta`, `.fa`, `.fna`,
            `.ffn`, `.fas`, `.faa`).
        FASTQ: Sequencing reads with per-base Phred quality scores in
            [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) format (`.fastq`, `.fq`).
        GENBANK: Annotated bacterial chromosomes and plasmids in
            [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) flatfile format (`.gb`, `.gbk`,
            `.gbff`, `.genbank`). Read-only; serialize via `BioFormat.GFF`.
        GFF: [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)
            or GTF genomic annotations with optional embedded `b"##FASTA"` sequences (`.gff`,
            `.gff3`, `.gtf`).
        GFA: [GFA](https://gfa-spec.github.io/GFA-spec/) sequence and link graphs (`.gfa`).
        MEME: [MEME](https://meme-suite.org/) position probability matrices (`.meme`).
        TRANSFAC: [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) position frequency / count
            matrices (`.transfac`, `.tf`, `.pfm`).
        PAF: [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) tab-delimited sequence
            alignments (`.paf`).
        BED: [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) 0-based half-open genomic
            intervals (`.bed`).
        VCF: [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) single-nucleotide and indel
            variant records (`.vcf`).
        HMM: [HMMER](http://hmmer.org/) profile hidden Markov models (`.hmm`).
        NEWICK: [Newick](https://en.wikipedia.org/wiki/Newick_format) parenthetic phylogenetic
            tree strings (`.nwk`, `.newick`, `.nhx`, `.tree`, `.tre`).
        TABULAR: Tab-separated, comma-separated, or custom-delimited columnar tables (`.tsv`,
            `.tab`, `.csv`). Serialize any `Batch` with
            [`TabularWriter`][baclib.io.tabular.TabularWriter], or subclass
            [`TabularReader`][baclib.io.tabular.TabularReader] for Rayon-parallel reading.
        BACZ: Binary columnar `.bacz` v2 archives (`.bacz`) supporting both sequential Row-Group
            streaming via [`BaczReader`][baclib.io.bacz.BaczReader] /
            [`BaczWriter`][baclib.io.bacz.BaczWriter] and random access via
            [`BatchStore`][baclib.io.store.BatchStore].
    """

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
    TABULAR = "tabular"
    BACZ = "bacz"

    @property
    def extensions(self) -> tuple[str, ...]:
        r"""Canonical file extensions (without leading dot) associated with this format."""
        return _BaseIO.FORMAT_EXTENSIONS[self]

    @property
    def reader_cls(self) -> type[BaseReader[Any, Any]]:
        r"""Registered [`BaseReader`][baclib.io.base.BaseReader] subclass for this format.

        Raises:
            LookupError: If the reader module for this format has not been imported and
                registered.
        """
        if (cls_r := _BaseIO._READER_REGISTRY.get(self)) is None:
            raise LookupError(f"No BaseReader registered for BioFormat.{self.name}.")
        return cls_r

    @property
    def writer_cls(self) -> type[BaseWriter[Any, Any]] | None:
        r"""Registered [`BaseWriter`][baclib.io.base.BaseWriter] subclass, or `None` if read-only."""
        return _BaseIO._WRITER_REGISTRY.get(self)

    @classmethod
    def resolve(cls, fmt: BioFormat | str) -> BioFormat:
        r"""Resolve a format enum, name, or filename extension to a `BioFormat` member.

        Accepts case-insensitive format names (`"fasta"`, `"GENBANK"`), bare or dotted file
        extensions (`"fna"`, `".gff3"`), and compressed suffixes (`"contigs.fna.gz"`).

        Args:
            fmt: Existing `BioFormat` member, format name, or filename/extension string.

        Returns:
            Matching canonical `BioFormat` enum member.

        Raises:
            ValueError: If `fmt` is empty or does not match any supported format or extension.

        Examples:
            ```python
            from baclib.io.base import BioFormat

            assert BioFormat.resolve("FASTA") is BioFormat.FASTA
            assert BioFormat.resolve(".fna.zst") is BioFormat.FASTA
            assert BioFormat.resolve("gbff") is BioFormat.GENBANK
            ```
        """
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
        """Infer `BioFormat` from a file path's extension, ignoring trailing compression suffixes.

        Strips any recognized trailing compression suffix (`.gz`, `.gzip`, `.bz2`, `.bzip2`,
        `.xz`, `.lzma`, `.zst`, `.zstd`) before matching the remaining extension against
        `_BaseIO.EXT_TO_FORMAT`. Returns `None` for standard stream sentinels (`"-"`,
        `"/dev/stdin"`, `"/dev/stdout"`), extensionless paths, or unrecognized extensions.

        Args:
            filepath: Filesystem path or filename string to inspect.

        Returns:
            Inferred `BioFormat` member, or `None` when the extension is absent or unknown.

        Examples:
            ```python
            from baclib.io.base import BioFormat

            assert BioFormat.from_path("NC_000913.3.gbk.gz") is BioFormat.GENBANK
            assert BioFormat.from_path("assembly.gfa.zst") is BioFormat.GFA
            assert BioFormat.from_path("-") is None
            ```
        """
        if _BaseIO.is_stdin(filepath) or _BaseIO.is_stdout(filepath):
            return None
        name = Path(filepath).name
        if not name:
            return None
        stem, _ = _BaseIO.strip_compression(name)
        if "." not in stem:
            return None
        ext = stem.rsplit(".", 1)[-1].lower()
        return _BaseIO.EXT_TO_FORMAT.get(ext)


class PeekableReader(BufferedIOBase):
    r"""Non-consuming lookahead binary stream wrapper for magic-byte and format sniffing.

    Standard Python pipes (`sys.stdin.buffer`), sockets, and streaming decompressors do not
    support arbitrary `seek()` rewind after reading a header block. `PeekableReader` buffers
    peeked bytes in an internal `bytearray` and replays them transparently on subsequent
    `read()`, `read1()`, or `readinto()` calls, enabling multi-layer compression detection and
    8 KiB format grammar sniffing in a single forward pass.

    Examples:
        Peek at leading bytes of an in-memory [FASTA](https://en.wikipedia.org/wiki/FASTA_format)
        stream without advancing the read cursor:

        ```python
        from io import BytesIO
        from baclib.io.base import PeekableReader

        with PeekableReader(BytesIO(b">dnaA\nATGGCG\n")) as reader:
            assert reader.peek(5) == b">dnaA"
            assert reader.tell() == 0
            assert reader.read(5) == b">dnaA"
            assert reader.read() == b"\nATGGCG\n"
        ```
    """

    __slots__ = ("_raw", "_buf", "_owned", "_close_raw")

    def __init__(
        self,
        raw: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        owned: tuple[Any, ...] = (),
        close_raw: bool = True,
    ) -> None:
        """Initialize the peekable stream wrapper around a binary handle.

        Args:
            raw: Underlying readable binary stream.
            owned: Additional outer streams or handles to close in reverse order when this
                reader closes (used when layering nested decompressors).
            close_raw: Whether closing this wrapper also closes `raw`. Set `False` when
                wrapping shared process streams such as `sys.stdin.buffer`.
        """
        super().__init__()
        self._raw = raw
        self._buf = bytearray()
        self._owned = owned
        self._close_raw = bool(close_raw)

    def readable(self) -> bool:
        """Return `True`, indicating this stream supports binary reads."""
        return True

    @property
    def name(self) -> Any:
        """Underlying stream name or path, or an empty string if unnamed."""
        return getattr(self._raw, "name", "")

    def fileno(self) -> int:
        """Return the underlying operating-system file descriptor."""
        return int(self._raw.fileno())

    def tell(self) -> int:
        """Return the logical byte position adjusted for unread lookahead buffer bytes."""
        return int(self._raw.tell()) - len(self._buf)

    @property
    def raw(self) -> IO[bytes] | BufferedIOBase | RawIOBase:
        """Underlying binary stream wrapped by this lookahead reader."""
        return self._raw

    @property
    def is_seekable_raw(self) -> bool:
        """Whether the underlying wrapped stream supports random-access `seek()`."""
        return bool(hasattr(self._raw, "seekable") and self._raw.seekable())

    def peek(self, size: int = 8192) -> bytes:
        """Return up to `size` upcoming bytes without advancing the logical stream position.

        On seekable streams, buffers up to `max(size, 1)` bytes or until EOF. On non-seekable
        streams (pipes, sockets, stdin, or streaming decompressors), returns immediately once at
        least `min(size, 8)` bytes are available so live IPC streams never stall waiting for
        8 KiB of read-ahead.

        Args:
            size: Minimum number of lookahead bytes requested.

        Returns:
            Byte slice of at most `max(size, 1)` bytes.
        """
        target = max(int(size), 1)
        min_need = target if self.is_seekable_raw else min(target, 8)
        while len(self._buf) < min_need:
            req = max(target - len(self._buf), 8192)
            read1 = getattr(self._raw, "read1", None)
            chunk = read1(req) if callable(read1) else self._raw.read(req)
            if not chunk:
                break
            self._buf.extend(chunk)
        return bytes(self._buf[:target])

    def read(self, size: int | None = -1) -> bytes:
        """Read and return up to `size` bytes, draining any buffered lookahead bytes first.

        Args:
            size: Maximum number of bytes to read. When `None` or negative, reads until EOF.

        Returns:
            Byte payload drained from the lookahead buffer and underlying stream.
        """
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
        if not self.is_seekable_raw:
            if self._buf:
                out = bytes(self._buf)
                self._buf.clear()
                return out
            read1 = getattr(self._raw, "read1", None)
            chunk = read1(size) if callable(read1) else self._raw.read(size)
            return chunk if isinstance(chunk, bytes) else bytes(chunk)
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
        """Read up to `size` bytes using at most one underlying stream read call.

        Args:
            size: Maximum byte count to return; when negative, returns all currently buffered
                lookahead bytes or performs a single 64 KiB read from the underlying stream.

        Returns:
            Chunk of bytes read from the lookahead buffer or a single underlying `read()`.
        """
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
        """Read bytes into a pre-allocated writable buffer `b`.

        Args:
            b: Writable PEP 688 byte buffer (such as `bytearray` or writable `memoryview`).

        Returns:
            Number of bytes copied into `b` (0 at EOF).
        """
        mv = memoryview(b).cast("B")
        data = self.read(len(mv))
        n = len(data)
        mv[:n] = data
        return n

    def close(self) -> None:
        """Clear buffered lookahead bytes and close owned handles and (if enabled) `raw`."""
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
    r"""Shared format registry, compression codec dispatcher, and generic type mixin.

    Subclasses inherit automatic filename-regex compilation, generic `[T, B]` scalar/batch type
    extraction, and registration into the central `_READER_REGISTRY` / `_WRITER_REGISTRY`
    tables via `__init_subclass__`. Compression codecs are normalized to four canonical keys
    (`"gz"`, `"bz2"`, `"xz"`, `"zst"`), with `.zst` routed through
    [`SeekableZstd`][baclib.io.zstd.SeekableZstd] so multi-frame
    [Zstandard](https://facebook.github.io/zstd/) files support parallel decompression and
    $O(\log F)$ random access.

    Attributes:
        FORMAT_EXTENSIONS: Mapping from each [`BioFormat`][baclib.io.base.BioFormat] to its
            canonical lowercase filename extensions (without leading dots).
        EXT_TO_FORMAT: Reverse lookup table mapping lowercase extensions to `BioFormat`.
        MAGIC_GZIP: Leading 2-byte [gzip](https://www.gnu.org/software/gzip/) magic header
            (`b"\x1f\x8b"`).
        MAGIC_BZIP2: Leading 3-byte [bzip2](https://sourceware.org/bzip2/) magic header
            (`b"BZh"`).
        MAGIC_XZ: Leading 6-byte [XZ](https://tukaani.org/xz/) magic header
            (`b"\xfd7zXZ\x00"`).
        MAGIC_ZSTD: Leading 4-byte Zstandard frame magic (`b"\x28\xb5\x2f\xfd"`).
    """

    type Compression = Literal["gz", "bz2", "xz", "zst"]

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
        BioFormat.TABULAR: ("tsv", "tab", "csv"),
        BioFormat.BACZ: ("bacz",),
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
    STDIN_SENTINELS: ClassVar[frozenset[str]] = frozenset({"-", "/dev/stdin"})
    STDOUT_SENTINELS: ClassVar[frozenset[str]] = frozenset({"-", "/dev/stdout"})

    @classmethod
    def is_stdin(cls, value: object) -> bool:
        """Return `True` if `value` is a canonical standard-input path sentinel (`"-"` or `"/dev/stdin"`)."""
        return isinstance(value, (str, Path)) and str(value) in cls.STDIN_SENTINELS

    @classmethod
    def is_stdout(cls, value: object) -> bool:
        """Return `True` if `value` is a canonical standard-output path sentinel (`"-"` or `"/dev/stdout"`)."""
        return isinstance(value, (str, Path)) and str(value) in cls.STDOUT_SENTINELS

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
    _COMPRESSION_SUFFIXES: ClassVar[dict[str, Compression]] = {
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
        r"""Canonical [`BioFormat`][baclib.io.base.BioFormat] handled by this reader or writer.

        Raises:
            AttributeError: If the concrete subclass does not declare `_FORMAT`.
        """
        if (fmt := type(self)._FORMAT) is None:
            raise AttributeError(f"{type(self).__name__} does not declare a BioFormat.")
        return fmt

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Compile format filename regexes, bind generic `[T, B]` types, and register concrete subclasses."""
        super().__init_subclass__(**kwargs)
        if cls._FORMAT is not None and "_EXTENSIONS" not in cls.__dict__:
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

        fmt = cls.__dict__.get("_FORMAT")
        if isinstance(fmt, BioFormat) and not getattr(cls, "__abstractmethods__", None):
            if "BaseReader" in globals() and issubclass(cls, BaseReader):
                cls._READER_REGISTRY[fmt] = cls
            elif "BaseWriter" in globals() and issubclass(cls, BaseWriter):
                cls._WRITER_REGISTRY[fmt] = cls

    @staticmethod
    def _norm_bytes(val: Buffer | str) -> bytes:
        r"""Coerce `str` (UTF-8) or `Buffer` (`bytes`, `np.bytes_`, `bytearray`, `memoryview`) to `bytes`."""
        return val.encode("utf-8") if isinstance(val, str) else bytes(val)

    @classmethod
    def normalize_compression(cls, compression: str | None) -> Compression | None:
        """Normalize a compression specifier to a canonical `_BaseIO.Compression` key or `None`.

        Args:
            compression: Compression codec name or suffix (for example `".gzip"`, `"zstd"`,
                `"none"`, `"plain"`, or `None`).

        Returns:
            Canonical `_BaseIO.Compression` key, or `None` for uncompressed I/O.

        Raises:
            ValueError: If `compression` is not a recognized codec name.
        """
        if compression is None:
            return None
        key = compression.strip().lstrip(".").lower()
        if not key or key in ("none", "raw", "plain"):
            return None
        if (canon := cls._COMPRESSION_SUFFIXES.get(key)) is not None:
            return canon
        raise ValueError(f"Unsupported compression codec {compression!r}; expected 'gz', 'bz2', 'xz', or 'zst'.")

    @classmethod
    def strip_compression(cls, name: str | Path) -> tuple[str, Compression | None]:
        r"""Split an optional trailing compression suffix from a path or filename string.

        Args:
            name: File path or filename to inspect (for example `"NC_000913.3.fna.zst"`).

        Returns:
            Tuple `(stem, codec)` where `stem` has the recognized compression extension removed
            and `codec` is a canonical `_BaseIO.Compression` key or `None`.
        """
        s = str(name)
        if "." not in s:
            return s, None
        stem, tail = s.rsplit(".", 1)
        if (canon := cls._COMPRESSION_SUFFIXES.get(tail.lower())) is not None and stem:
            return stem, canon
        return s, None

    @classmethod
    def wrap_compressor(cls, handle: IO[bytes] | BufferedIOBase | RawIOBase, compression: str) -> IO[bytes]:
        r"""Wrap a writable binary handle in a streaming compressor for the requested codec.

        Routes `"zst"` through [`SeekableZstdFile`][baclib.io.zstd.SeekableZstdFile] so
        compressed outputs automatically include independent frames and a `0x8F92EAB1` seek
        table.

        Args:
            handle: Writable binary output stream.
            compression: Supported compression codec name or alias (`_BaseIO.Compression`).

        Returns:
            Writable compressed binary stream wrapping `handle`.

        Raises:
            ValueError: If `compression` is unsupported or resolves to `None`.
        """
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
        """Open a writable binary stream for a path, stdout (`"-"`), or existing handle.

        When `dest` is a filesystem path and `compression` is `None`, compression is inferred
        from any recognized trailing suffix. Explicit `compression` always takes precedence.

        Args:
            dest: Destination filesystem path, `"-"` or `"/dev/stdout"` for `sys.stdout.buffer`,
                or an open writable binary handle.
            compression: Explicit compression codec (`_BaseIO.Compression` or alias), or `None`.

        Returns:
            Tuple `(handle, close_on_exit)` indicating the opened writable binary stream and
            whether the caller owns closing it (`False` for raw stdout or caller-owned handles
            without a newly added compressor wrapper).
        """
        explicit_comp = cls.normalize_compression(compression)
        if isinstance(dest, (str, Path)):
            if cls.is_stdout(dest):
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
    def detect_compression(cls, header: bytes) -> Compression | None:
        r"""Identify compression codec strictly from leading magic bytes.

        Checks [gzip](https://www.gnu.org/software/gzip/) (`b"\x1f\x8b"`),
        [Zstandard](https://facebook.github.io/zstd/) (`b"\x28\xb5\x2f\xfd"`),
        [bzip2](https://sourceware.org/bzip2/) (`b"BZh"`), and [XZ](https://tukaani.org/xz/)
        (`b"\xfd7zXZ\x00"`) signatures in at most 6 leading bytes.

        Args:
            header: Leading byte slice (up to 6 bytes) peeked from a stream or buffer.

        Returns:
            Canonical `_BaseIO.Compression` key, or `None` if uncompressed.
        """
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
        """Wrap `handle` in a `PeekableReader`, layering decompressors whenever magic bytes match.

        Peeks up to 6 bytes per layer and recursively wraps matching
        [gzip](https://www.gnu.org/software/gzip/), [bzip2](https://sourceware.org/bzip2/),
        [XZ](https://tukaani.org/xz/), or
        [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
        decompressors (up to 4 nested layers) without losing lookahead bytes.

        Args:
            handle: Readable binary stream (compressed or plain, seekable or non-seekable).

        Returns:
            `PeekableReader` positioned at byte 0 of the decompressed payload.
        """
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
    def _open_path(cls, filepath: str | Path) -> IO[bytes]:
        r"""Open a plain or compressed binary read handle with magic-byte decompression and content sniffing."""
        is_in = cls.is_stdin(filepath)
        path = Path(filepath)
        m = None if is_in else (cls._FILE_REGEX.search(path.name) if cls._FILE_REGEX is not None else None)

        if is_in:
            fh: Any = cls.wrap_decompressor(PeekableReader(sys.stdin.buffer, close_raw=False))
        else:
            raw_fh = open(path, "rb")
            try:
                if not raw_fh.seekable():
                    fh = cls.wrap_decompressor(PeekableReader(raw_fh))
                else:
                    magic_comp = cls.detect_compression(raw_fh.peek(6)[:6])
                    ext_comp = m.group("compression") if m is not None else None
                    comp_key = magic_comp or (ext_comp.lower() if ext_comp else None)
                    if comp_key is not None:
                        raw_fh.close()
                        fh = cls._OPENERS[comp_key](path, mode="rb")
                    else:
                        fh = raw_fh
            except Exception:
                raw_fh.close()
                raise

        if m is not None:
            return cast(IO[bytes], fh)
        peek_fh = fh if isinstance(fh, PeekableReader) else PeekableReader(fh)
        if issubclass(cls, BaseReader) and cls.sniff(peek_fh.peek(8192)):
            return cast(IO[bytes], peek_fh)
        peek_fh.close()
        raise NotImplementedError(f"Unsupported format: {filepath if is_in else path}")


class BaseReader[T: View, B: Batch[Any]](_BaseIO, Iterator[T], ABC):
    r"""Abstract base class for chunked binary stream readers and [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) batch loaders.

    Concrete subclasses (such as [`FastaReader`][baclib.io.fasta.FastaReader]) declare `_FORMAT`,
    implement `sniff()`, and override `_parse_raw_bytes()` / `_pull_chunk_batch()` to dispatch
    directly to [Rust](https://www.rust-lang.org/)
    [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) batch parsers. Unread
    regular files opened with [`from_file`][baclib.io.base.BaseReader.from_file] automatically
    take a zero-copy [memory-mapped](https://en.wikipedia.org/wiki/Memory-mapped_file) path (or
    [Rayon](https://github.com/rayon-rs/rayon)-parallel decompression for seekable `.zst` files)
    during bulk `load()`.

    Examples:
        Read records either as a single contiguous `Batch` or in bounded streaming chunks:

        ```python
        from baclib.io.fasta import FastaReader

        raw = b">NC_000913.3_dnaA\nATGTCACTTTCG\n>NC_000913.3_recA\nATGGCTATCGAC\n"
        with FastaReader.from_bytes(raw) as reader:
            batch = reader.load()
        assert len(batch) == 2
        assert batch.ids.tolist() == [b"NC_000913.3_dnaA", b"NC_000913.3_recA"]
        ```
    """

    __slots__ = (
        "_handle",
        "_chunk_size",
        "_stream",
        "_stream_started",
        "_raw_bytes",
        "_mmap",
        "_rem",
        "_chunk_buf",
        "_chunk_eof",
        "_chunk_scan_pos",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        """Initialize the stateful binary stream reader.

        Args:
            handle: Open readable binary stream positioned at the start of the payload.
            chunk_size: Read buffer size in bytes for chunked streaming iteration.
        """
        self._handle = handle
        self._chunk_size = chunk_size
        self._raw_bytes: Buffer | None = None
        self._mmap: mmap.mmap | None = None
        self._stream_started: bool = False
        self._rem: B | None = None
        self._chunk_buf = bytearray()
        self._chunk_eof: bool = False
        self._chunk_scan_pos: int = 0
        self._stream: Iterator[T] = self._iter_records()

    @classmethod
    def registered_readers(cls) -> Mapping[BioFormat, type[BaseReader[Any, Any]]]:
        """Return a read-only mapping from `BioFormat` to registered `BaseReader` subclasses."""
        return MappingProxyType(cls._READER_REGISTRY)

    @classmethod
    def matches_filename(cls, name: str) -> bool:
        """Return `True` when `name` matches this reader's registered extension pattern."""
        return cls._FILE_REGEX is not None and cls._FILE_REGEX.search(name) is not None

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Return `True` when `peek` matches this reader's uncompressed leading byte grammar.

        Args:
            peek: Leading uncompressed byte slice (typically up to 8 KiB) from a candidate
                stream.

        Returns:
            `True` if `peek` conforms to this format's header signature, else `False`.
        """
        del peek
        return False

    @classmethod
    def from_bytes(
        cls,
        data: Buffer,
        **kwargs: Any,
    ) -> Self:
        """Construct a reader from an in-memory binary buffer with automatic decompression.

        Inspects leading magic bytes of `data`; if compressed, wraps a `BytesIO` stream in
        `wrap_decompressor()`. For uncompressed buffers, retains a direct zero-copy reference
        to `data` so bulk `load()` avoids copying bytes.

        Args:
            data: In-memory PEP 688 byte buffer (`bytes`, `bytearray`, `memoryview`, etc.).
            **kwargs: Format-specific keyword arguments forwarded to `__init__`.

        Returns:
            Initialized reader positioned at byte 0 of `data`.
        """
        hdr = bytes(memoryview(data)[:6])
        if cls.detect_compression(hdr) is not None:
            return cls(cls.wrap_decompressor(BytesIO(data)), **kwargs)
        inst = cls(BytesIO(data), **kwargs)
        inst._raw_bytes = data
        return inst

    @classmethod
    def parse_bytes(cls, raw: Buffer, *, limit: int | None = None) -> B:
        """Parse an in-memory byte buffer into a contiguous `Batch`.

        Args:
            raw: Uncompressed or magic-compressed PEP 688 byte buffer.
            limit: Maximum number of records to parse (`None` parses all records).

        Returns:
            Contiguous [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch`.
        """
        with cls.from_bytes(raw) as reader:
            return reader.load(limit=limit)

    def _read_all_bytes(self) -> Buffer:
        """Return the entire remaining payload as a zero-copy `Buffer` (`mmap.mmap`, `_raw_bytes`, or `bytes`)."""
        if self._raw_bytes is not None and isinstance(self._handle, BytesIO) and self._handle.tell() == 0:
            raw = self._raw_bytes
            self._handle.seek(memoryview(raw).nbytes)
            return raw

        if isinstance(self._handle, SeekableZstdFile) and self._handle.is_seekable_zstd and self._handle.tell() == 0:
            if self._handle.path is not None:
                buf = SeekableZstd.decompress_file(self._handle.path)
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
        """Open a plain or compressed file for streaming or batch reading.

        Detects `.gz`, `.bz2`, `.xz`, and `.zst` compression from magic bytes first (falling
        back to filename suffix) and accepts extensionless paths when `cls.sniff()` matches.

        Args:
            filepath: Path to the input file on disk.
            **kwargs: Format-specific keyword arguments forwarded to `__init__`.

        Returns:
            Open reader ready for iteration, `iter_batches()`, or `load()`.

        Raises:
            FileNotFoundError: If `filepath` does not exist.
            NotImplementedError: If neither the filename extension nor sniffed header matches
                this reader's format.
        """
        handle = cls._open_path(filepath)
        try:
            return cls(handle, **kwargs)
        except BaseException:
            handle.close()
            raise

    def __iter__(self) -> Self:
        """Return the stateful iterator object itself."""
        return self

    def __next__(self) -> T:
        """Fetch the next scalar `View` record from the stream."""
        self._stream_started = True
        return next(self._stream)

    def __enter__(self) -> Self:
        """Enter the context manager and return this reader."""
        return self

    def __exit__(self, *_: object) -> None:
        """Exit the context manager and close any [memory-mapped](https://en.wikipedia.org/wiki/Memory-mapped_file) view and underlying stream."""
        self.close()

    @property
    def closed(self) -> bool:
        """Whether the underlying binary stream is closed."""
        return bool(getattr(self._handle, "closed", False))

    def close(self) -> None:
        """Release any [memory-mapped](https://en.wikipedia.org/wiki/Memory-mapped_file) view and close the underlying binary stream."""
        if self._mmap is not None:
            mm = self._mmap
            self._mmap = None
            try:
                mm.close()
            except BufferError:
                pass
        self._handle.close()

    def _pull_line_chunk_bytes(self) -> bytes | None:
        r"""Read the next newline-aligned byte block (~`_chunk_size` bytes) from `self._handle`, or `None` at EOF."""
        buf = self._chunk_buf
        while not self._chunk_eof:
            chunk = self._handle.read(self._chunk_size)
            if not chunk:
                self._chunk_eof = True
                break
            buf.extend(chunk)
            if (nl := buf.rfind(b"\n")) >= 0:
                block = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                return block
        if buf:
            tail = bytes(buf)
            buf.clear()
            return tail
        return None

    @staticmethod
    def _find_slash_terminator(buf: bytearray | bytes, scan_pos: int = 0) -> tuple[int, int]:
        r"""Locate the next horizontal-whitespace-trimmed `//` terminator line in `buf`.

        Returns `(rec_end_exclusive, next_scan_pos)` where `rec_end_exclusive >= 0` is `nl + 1`
        after a `[ \t]*//[ \t\r]*\n` line, or `(-1, next_scan_pos)` advancing past non-terminator
        `//` lines while keeping trailing partial lines resumable across chunk boundaries.
        """
        pos = max(0, scan_pos)
        while True:
            sep = buf.find(b"//", pos)
            if sep < 0:
                tail_nl = buf.rfind(b"\n", pos)
                return -1, (tail_nl + 1 if tail_nl >= 0 else pos)
            line_start = buf.rfind(b"\n", 0, sep) + 1
            if buf[line_start:sep].strip(b" \t") != b"":
                nl = buf.find(b"\n", sep + 2)
                if nl < 0:
                    return -1, sep + 2
                pos = nl + 1
                continue
            nl = buf.find(b"\n", sep + 2)
            if nl < 0:
                return -1, line_start
            if buf[sep + 2 : nl].strip(b" \t\r") == b"":
                return nl + 1, nl + 1
            pos = nl + 1

    def _pull_slash_chunk_bytes(self) -> bytes | None:
        r"""Read complete column-0 `//`-terminated record block(s) from `self._handle`, or `None` at EOF."""
        buf = self._chunk_buf
        while not self._chunk_eof:
            rec_end, next_pos = self._find_slash_terminator(buf, self._chunk_scan_pos)
            if rec_end >= 0:
                last_end = rec_end
                scan = next_pos
                while True:
                    nxt_end, scan = self._find_slash_terminator(buf, scan)
                    if nxt_end < 0:
                        break
                    last_end = nxt_end
                block = bytes(buf[:last_end])
                del buf[:last_end]
                self._chunk_scan_pos = 0
                return block
            self._chunk_scan_pos = next_pos
            chunk = self._handle.read(self._chunk_size)
            if not chunk:
                self._chunk_eof = True
                break
            buf.extend(chunk)
        if buf:
            tail = bytes(buf)
            buf.clear()
            self._chunk_scan_pos = 0
            return tail if tail.strip() else None
        return None

    @staticmethod
    def _iter_rechunked[C: Batch[Any]](
        pull_fn: Callable[[], C | None],
        batch_size: int,
        concat_fn: Callable[[Sequence[C]], C],
        set_rem: Callable[[C | None], None],
    ) -> Iterator[C]:
        r"""Re-slice chunked batches from `pull_fn` into exact `batch_size`-record chunks while preserving remainder state."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        target = int(batch_size)
        acc: list[C] = []
        acc_n = 0
        while (batch := pull_fn()) is not None:
            pos = 0
            n_b = len(batch)
            while pos < n_b:
                need = target - acc_n
                take = min(need, n_b - pos)
                sub = batch if (pos == 0 and take == n_b) else batch[pos : pos + take]
                pos += take
                if acc_n == 0 and take == target:
                    out: C | None = sub
                else:
                    acc.append(sub)
                    acc_n += take
                    out = None if acc_n < target else (acc[0] if len(acc) == 1 else concat_fn(acc))
                    if out is not None:
                        acc.clear()
                        acc_n = 0
                if out is not None:
                    if pos < n_b:
                        set_rem(batch[pos:])
                    yield out
                    break
        if acc:
            yield acc[0] if len(acc) == 1 else concat_fn(acc)

    def _empty_batch(self) -> B:
        """Return a 0-record `Batch` matching this reader's parameterized batch type."""
        if (batch_cls := type(self)._batch_cls) is None:
            raise TypeError(f"{type(self).__name__} must parameterize BaseReader[T, B] or override _empty_batch().")
        return cast(B, batch_cls.empty())

    @staticmethod
    def _concat_batches(batches: Sequence[B]) -> B:
        """Concatenate one or more homogeneous `Batch` chunks in Structure-of-Arrays form."""
        return batches[0] if len(batches) == 1 else type(batches[0]).concat(batches)

    def _parse_raw_bytes(self, raw: Buffer, *, limit: int | None = None) -> B:
        """Parse an uncompressed byte buffer using this reader instance's configured options."""
        return self.parse_bytes(raw, limit=limit)

    def _pull_chunk_batch(self) -> B | None:
        """Pull the next non-empty SoA `Batch` chunk from `self._handle`, or `None` at EOF."""
        if self._chunk_eof:
            return None
        self._chunk_eof = True
        batch = self._parse_raw_bytes(self._read_all_bytes())
        return batch if len(batch) > 0 else None

    def _next_chunk_batch(self) -> B | None:
        """Drain any buffered remainder slice first, otherwise pull the next parsed chunk batch."""
        self._stream_started = True
        if self._rem is not None:
            rem = self._rem
            self._rem = None
            if len(rem) > 0:
                return rem
        return self._pull_chunk_batch()

    def _set_rem(self, rem: B | None) -> None:
        self._rem = rem

    def _can_bulk_load(self) -> bool:
        return not self._stream_started and not self._chunk_eof and not self._chunk_buf and self._rem is None

    def _iter_records(self) -> Iterator[T]:
        """Yield scalar `View` cursors across chunk boundaries while keeping unread slices in `_rem`."""
        while (batch := self._next_chunk_batch()) is not None:
            n = len(batch)
            for i in range(n):
                self._rem = batch[i + 1 :] if i + 1 < n else None
                yield batch[i]

    def iter_batches(self, batch_size: int | None = 4096) -> Iterator[B]:
        r"""Stream contiguous [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch` chunks of at most `batch_size` records.

        Keeps peak memory proportional to `batch_size` ($O(\text{batch\_size})$ RAM) rather than
        total file size, allowing cohort-scale streaming into downstream
        [`Tool`][baclib.pipeline.Tool] pipelines or [`BaczWriter`][baclib.io.bacz.BaczWriter]
        stores. Pass `batch_size=None` to yield raw parsed chunks directly without re-slicing.

        Args:
            batch_size: Maximum number of records per yielded `Batch` (at least 1), or `None` to
                yield underlying chunk batches directly.

        Yields:
            Contiguous Structure of Arrays `Batch` instances.

        Raises:
            ValueError: If `batch_size` is provided and less than 1.
        """
        if batch_size is None:
            while (batch := self._next_chunk_batch()) is not None:
                yield batch
            return
        yield from self._iter_rechunked(self._next_chunk_batch, batch_size, self._concat_batches, self._set_rem)

    def load(self, limit: int | None = None) -> B:
        """Load remaining records from the stream into a single contiguous `Batch`.

        When called on an unread reader with `limit=None`, uses the zero-copy bulk fast path
        (OS `mmap` for plain regular files, [Rayon](https://github.com/rayon-rs/rayon)-parallel
        decompression for seekable `.zst` files, or direct `Buffer` reuse from `from_bytes()`).

        Args:
            limit: Maximum number of records to read. When `None`, reads until EOF; non-positive
                values return an empty `Batch`.

        Returns:
            Contiguous [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch`
            containing the loaded records.
        """
        if limit is not None and limit <= 0:
            return self._empty_batch()
        if limit is None and self._can_bulk_load():
            self._chunk_eof = True
            self._stream_started = True
            return self._parse_raw_bytes(self._read_all_bytes())
        if limit is not None:
            return next(self.iter_batches(int(limit)), self._empty_batch())
        parts: list[B] = []
        while (batch := self._next_chunk_batch()) is not None:
            parts.append(batch)
        return self._concat_batches(parts) if parts else self._empty_batch()


class BaseWriter[T: View, B: Batch[Any]](_BaseIO, ABC):
    r"""Abstract base class for batch-first binary stream writers and one-shot byte/file serializers.

    Concrete subclasses declare `_FORMAT` and implement `_format_batch_buffer()` for zero-copy
    [Rust](https://www.rust-lang.org/)
    [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) batch serialization,
    and may also implement `_header()` for one-time header emission. File outputs opened through
    [`from_file`][baclib.io.base.BaseWriter.from_file] or
    [`to_file`][baclib.io.base.BaseWriter.to_file] automatically apply `.gz`, `.bz2`, `.xz`, or
    seekable `.zst` compression based on the destination suffix.

    Examples:
        Serialize a `Seqs` batch to [FASTA](https://en.wikipedia.org/wiki/FASTA_format) bytes via
        `FastaWriter`:

        ```python
        from baclib.io.fasta import FastaWriter
        from baclib.seq.models import Seqs

        seqs = Seqs.from_parts([b"NC_000913.3"], [b"ATGTCACTTTCG"])
        payload = FastaWriter.to_bytes(seqs)
        assert payload == b">NC_000913.3\nATGTCACTTTCG\n"
        ```
    """

    __slots__ = (
        "_handle",
        "_wrote_header",
        "_close_handle",
        "bytes_written",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
    ) -> None:
        """Initialize the stateful binary stream writer.

        Args:
            handle: Open writable binary stream receiving serialized bytes.
        """
        self._handle = handle
        self._wrote_header = False
        self._close_handle = True
        self.bytes_written: int = 0

    @classmethod
    def registered_writers(cls) -> Mapping[BioFormat, type[BaseWriter[Any, Any]]]:
        """Return a read-only mapping from `BioFormat` to registered `BaseWriter` subclasses."""
        return MappingProxyType(cls._WRITER_REGISTRY)

    @classmethod
    def from_bytes(
        cls,
        buf: BytesIO | None = None,
        **kwargs: Any,
    ) -> Self:
        """Construct a writer backed by an in-memory `BytesIO` buffer.

        Args:
            buf: Existing `BytesIO` buffer to append into, or `None` to allocate a fresh buffer.
            **kwargs: Format-specific keyword arguments forwarded to `__init__`.

        Returns:
            Initialized writer targeting the in-memory `BytesIO` buffer.
        """
        target = buf if buf is not None else BytesIO()
        writer = cls(target, **kwargs)
        writer._close_handle = False
        return writer

    @classmethod
    def from_file(
        cls,
        filepath: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        compression: str | None = None,
        **kwargs: Any,
    ) -> Self:
        """Open a plain file, compressed file, stdout (`"-"`), or binary stream for writing.

        Routes through `open_output_stream`, automatically wrapping `.gz`, `.bz2`, `.xz`, or
        [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
        (`.zst`) compressors from the filename suffix or explicit `compression` override while
        accepting arbitrary destination paths and `"-"` (stdout).

        Args:
            filepath: Destination file path, `"-"` for stdout, or open writable binary handle.
            compression: Explicit compression codec (`_BaseIO.Compression` or alias), overriding
                any extension-derived codec.
            **kwargs: Format-specific keyword arguments forwarded to `__init__`.

        Returns:
            Open writer ready for `write()` calls.
        """
        handle, close_on_exit = cls.open_output_stream(filepath, compression=compression)
        try:
            writer = cls(handle, **kwargs)
        except Exception:
            if close_on_exit:
                handle.close()
            raise
        writer._close_handle = close_on_exit
        return writer

    def __enter__(self) -> Self:
        """Enter the context manager and return this writer."""
        return self

    def __exit__(self, *_: object) -> None:
        """Exit the context manager and flush or close the underlying stream."""
        self.close()

    def flush(self) -> None:
        """Flush buffered bytes to the underlying output stream."""
        self._handle.flush()

    @property
    def closed(self) -> bool:
        """Whether the underlying binary stream is closed."""
        return bool(getattr(self._handle, "closed", False))

    def close(self) -> None:
        """Close owned output streams or flush borrowed streams such as stdout."""
        if self._close_handle:
            self._handle.close()
        else:
            self._handle.flush()

    def getvalue(self) -> bytes:
        """Return all serialized bytes when backed by an in-memory `BytesIO` buffer.

        Returns:
            Concatenated `bytes` written to the in-memory buffer so far.

        Raises:
            TypeError: If this writer is backed by a file or non-`BytesIO` stream.
        """
        if isinstance(self._handle, BytesIO):
            return self._handle.getvalue()
        raise TypeError(f"{type(self).__name__} is not backed by an in-memory BytesIO buffer.")

    def _header(self) -> bytes:
        """Optional format header written once before the first record or batch."""
        return b""

    def _write_raw_buf(self, data: Buffer) -> int:
        if memoryview(data).nbytes == 0:
            return 0
        n = self._handle.write(data)
        self.bytes_written += n
        return n

    def _emit_header(self) -> int:
        if not self._wrote_header:
            self._wrote_header = True
            if hdr := self._header():
                return self._write_raw_buf(hdr)
        return 0

    @abstractmethod
    def _format_batch_buffer(self, batch: B) -> Buffer:
        """Format a [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch` as a zero-copy `Buffer`."""

    def _format_batch(self, batch: B) -> bytes:
        """Format a [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch` of records as `bytes`."""
        buf = self._format_batch_buffer(batch)
        return buf if isinstance(buf, bytes) else bytes(buf)

    def _format_scalar_buffer(self, item: T) -> Buffer:
        """Format a single scalar view record as a zero-copy `Buffer` via its 1-record `Batch`."""
        return self._format_batch_buffer(cast(B, item.to_batch()))

    def _format_scalar(self, item: T) -> bytes:
        """Format a single scalar view record as `bytes` (including trailing newline)."""
        buf = self._format_scalar_buffer(item)
        return buf if isinstance(buf, bytes) else bytes(buf)

    def _is_batch(self, data: object) -> TypeIs[B]:
        return isinstance(data, type(self)._batch_cls or Batch)

    def _is_scalar(self, data: object) -> TypeIs[T]:
        return isinstance(data, type(self)._scalar_cls or View)

    def _write_batch(self, batch: B) -> int:
        written = self._emit_header()
        written += self._write_raw_buf(self._format_batch_buffer(batch))
        return written

    def _write_scalar(self, item: T) -> int:
        written = self._emit_header()
        written += self._write_raw_buf(self._format_scalar_buffer(item))
        return written

    def _write_empty_iterable(self) -> int:
        return self._emit_header()

    def write(self, data: T | B | Iterable[T | B]) -> int:
        """Write a scalar record, a `Batch`, or an iterable of records or batches to the stream.

        Emits the format header once on the first call if `_header()` is non-empty, dispatches
        `Batch` inputs to `_write_batch()`, packs scalar iterables into one SoA `Batch`, and
        streams iterables of `Batch` chunks one chunk at a time in bounded RAM.

        Args:
            data: Single scalar `View` record, full `Batch`, or iterable of scalar records or
                `Batch` chunks.

        Returns:
            Total number of bytes written to the underlying stream in this call.
        """
        if self.closed:
            raise ValueError(f"Cannot write to a closed {type(self).__name__}.")
        if self._is_batch(data):
            return self._write_batch(data)
        if self._is_scalar(data):
            return self._write_scalar(data)
        if isinstance(data, Struct):
            raise TypeError(
                f"{type(self).__name__} only serializes Batch containers or View cursors, not scalar Struct models; "
                "use Struct.save() instead."
            )
        if not isinstance(data, Iterable) or isinstance(data, (bytes, bytearray, str)):
            raise TypeError(f"Unsupported input type {type(data).__name__} for {type(self).__name__}.write().")
        it = iter(data)
        first = next(it, None)
        if first is None:
            return self._write_empty_iterable()
        if self._is_batch(first):
            total = self._write_batch(first)
            for chunk in it:
                total += self.write(chunk)
            return total
        if self._is_scalar(first):
            items: list[T] = [first]
            for item in it:
                if not self._is_scalar(item):
                    raise TypeError(f"Expected View cursor in scalar iterable, got {type(item).__name__}.")
                items.append(item)
            batch_cls = cast(type[B], type(first.to_batch()))
            return self._write_batch(batch_cls.from_list(items))
        raise TypeError(f"Unsupported item type {type(first).__name__} in {type(self).__name__}.write() iterable.")

    @classmethod
    def to_bytes(
        cls,
        data: T | B | Iterable[T | B],
        **kwargs: Any,
    ) -> bytes:
        """Serialize a scalar record, `Batch`, or iterable of records/batches directly to `bytes`.

        Args:
            data: Record, `Batch`, or iterable of records or batches to serialize.
            **kwargs: Format-specific keyword arguments forwarded to `__init__`.

        Returns:
            Serialized payload as a `bytes` object.
        """
        buf = BytesIO()
        with cls.from_bytes(buf, **kwargs) as writer:
            writer.write(data)
        return buf.getvalue()

    @classmethod
    def to_file(
        cls,
        dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        data: T | B | Iterable[T | B],
        *,
        compression: str | None = None,
        **kwargs: Any,
    ) -> int:
        """Serialize a scalar record, `Batch`, or iterable of records to a file, stdout, or binary stream.

        Args:
            dest: Output file path, `"-"` (stdout), or open writable binary stream. Compression is
                inferred automatically from any recognized path suffix unless overridden.
            data: Record, `Batch`, or iterable of records or batches to serialize.
            compression: Explicit compression codec (`_BaseIO.Compression` or alias), or `None`.
            **kwargs: Format-specific keyword arguments forwarded to `__init__`.

        Returns:
            Total number of bytes written to `dest`.
        """
        with cls.from_file(dest, compression=compression, **kwargs) as writer:
            writer.write(data)
        return writer.bytes_written

    @classmethod
    def from_store(
        cls,
        source: str | Path | Any,
        dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        compression: str | None = None,
        **kwargs: Any,
    ) -> int:
        """Stream batches from a `.bacz` archive or open `BatchStore` directly through this writer.

        Reads Row Groups sequentially in bounded memory and writes them to `dest` (supporting
        filesystem paths, `"-"` for stdout, open binary streams, and transparent
        `.gz`/`.bz2`/`.xz`/`.zst` compression). When the source contains zero rows, writes the
        empty `Batch` once so format headers are still emitted.

        Args:
            source: Path to a `.bacz` archive or an already-open
                [`BatchStore`][baclib.io.store.BatchStore] (borrowed without closing).
            dest: Destination file path, `"-"` (stdout), or open writable binary stream.
            compression: Explicit compression codec (`_BaseIO.Compression` or alias), or `None`.
            **kwargs: Format-specific keyword arguments forwarded to `__init__`.

        Returns:
            Total number of bytes written to `dest`.
        """
        wrote_any = False
        with cls.from_file(dest, compression=compression, **kwargs) as writer:
            if isinstance(source, (str, Path)):
                if BioFormat.BACZ not in _BaseIO._READER_REGISTRY:
                    importlib.import_module("baclib.io.bacz")
                with BioFormat.BACZ.reader_cls.from_file(source) as rdr:
                    for chunk in cast(Any, rdr).iter_batches(batch_size=None):
                        wrote_any = True
                        writer.write(chunk)
                    if not wrote_any:
                        writer.write(rdr.load(limit=0))
            else:
                for chunk in source.iter_batches():
                    wrote_any = True
                    writer.write(chunk)
                if not wrote_any:
                    writer.write(source.to_batch())
        return writer.bytes_written
