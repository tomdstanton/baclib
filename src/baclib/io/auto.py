r"""Unified auto-sniffing biological file dispatcher (`BioIO`) for reading, streaming, and writing.

Microbial genomics pipelines ingest heterogeneous files (RefSeq `.fna.gz` chromosomes, Prokka
`.gff3`/`.gbff` annotations, assembly `.gfa` graphs, alignment `.paf` tables, `.vcf` variant
calls, and [HMMER](http://hmmer.org/) `.hmm` models) across local paths, in-memory buffers, and
Unix pipes (stdin/stdout) with arbitrary compression layers. [`BioIO`][baclib.io.auto.BioIO]
dispatches all of them through a single interface:

- **Magic-byte decompression**: peeks leading bytes through
  [`PeekableReader`][baclib.io.base.PeekableReader] and automatically strips
  [gzip](https://www.gnu.org/software/gzip/), [bzip2](https://sourceware.org/bzip2/),
  [XZ](https://tukaani.org/xz/), or
  [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
  layers (up to 4 nested wrappers), regardless of filename extension.
- **Deterministic header grammar sniffing**: inspects up to 8 KiB of uncompressed header bytes
  in strict specificity order (`SNIFF_ORDER`, from unambiguous directives such as `b"HMMER3"`,
  `b"MEME"` for [MEME](https://meme-suite.org/), `b"##fileformat=VCF"` for
  [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf), and `b"LOCUS"` for
  [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) down to permissive formats such as
  [FASTA](https://en.wikipedia.org/wiki/FASTA_format) and
  [Newick](https://en.wikipedia.org/wiki/Newick_format)), falling back to the file extension
  when content is empty or ambiguous.
- **Cross-format batch coercion**: loads into each format's native
  [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA)
  [`Batch`][baclib.struct.Batch] or coerces compatible sources on the fly (for example,
  extracting [`Seqs`][baclib.seq.models.Seqs] from FASTA,
  [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format), GenBank,
  [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)
  (`b"##FASTA"`), or [GFA](https://gfa-spec.github.io/GFA-spec/) contigs) and streams bounded
  $O(\text{batch\_size})$ chunks via [`BioIO.iter_batches`][baclib.io.auto.BioIO.iter_batches].

Note:
    `.bacz` v2 archives (`BioFormat.BACZ`) are first-class streaming formats in `BioIO` via
    [`BaczReader`][baclib.io.bacz.BaczReader] and [`BaczWriter`][baclib.io.bacz.BaczWriter]. For
    $O(1)$ random-access indexing, column projection, and byte-key queries on disk, open the same
    `.bacz` file with [`BatchStore`][baclib.io.store.BatchStore].

Examples:
    Write a Seekable Zstandard multi-FASTA file, sniff its format automatically, load it into
    `Seqs`, and stream it in bounded batches:

    ```python
    from pathlib import Path
    from baclib.io.auto import BioIO
    from baclib.io.base import BioFormat
    from baclib.seq.models import Seqs

    seqs = Seqs.from_parts(
        [b"NC_000913.3_dnaA", b"NC_000913.3_recA"],
        [b"ATGTCACTTTCGCTTTGGCAGCAG", b"ATGGCTATCGACGAAAACAAACAG"],
    )
    out = Path("cohort.fna.zst")
    BioIO.write(out, seqs)

    assert BioIO.sniff(out) is BioFormat.FASTA
    loaded = BioIO.read(out, Seqs)
    assert loaded.ids.tolist() == [b"NC_000913.3_dnaA", b"NC_000913.3_recA"]

    chunks = list(BioIO.iter_batches(out, Seqs, batch_size=1))
    assert len(chunks) == 2 and len(chunks[0]) == 1
    ```
"""

import sys
from collections.abc import Buffer, Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from io import BufferedIOBase, BytesIO, RawIOBase
from itertools import chain
from pathlib import Path
from typing import IO, Any, ClassVar, Literal, Never, cast, final, overload

import numpy as np

from baclib.io.bacz import BaczReader
from baclib.io.base import BaseReader, BaseWriter, BioFormat, PeekableReader, _BaseIO
from baclib.io.bed import BedReader
from baclib.io.fasta import FastaReader
from baclib.io.fastq import FastqReader
from baclib.io.genbank import GenBankReader
from baclib.io.gfa import GfaReader
from baclib.io.gff import GffReader
from baclib.io.hmm import HmmReader
from baclib.io.motif import MemeReader, TransfacReader
from baclib.io.newick import NewickReader
from baclib.io.paf import PafReader
from baclib.io.vcf import VcfReader
from baclib.phylo.models import PhyloTree, PhyloTrees
from baclib.seq.align.hmm import HmmProfile, HmmProfiles
from baclib.seq.align.pairwise import PairwiseAlignment, PairwiseAlignments
from baclib.seq.annotated import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.assembly import Assemblies, Assembly
from baclib.seq.models import Feature, Features, Seq, Seqs
from baclib.seq.motifs import Motif, Motifs
from baclib.seq.reads.models import Read, Reads
from baclib.seq.variants import Variant, Variants
from baclib.struct import Batch, Struct, View
from baclib.types import Types


@final
class BioIO:
    """Static namespace for auto-sniffing biological file reading, streaming, and serialization.

    Accepts filesystem paths, `"-"` (stdin/stdout), in-memory PEP 688 `Buffer` objects,
    open binary `IO[bytes]` handles, [`PeekableReader`][baclib.io.base.PeekableReader] wrappers,
    and already-opened [`BaseReader`][baclib.io.base.BaseReader] instances (`BioIO.Source`),
    dispatching to the corresponding [Rust](https://www.rust-lang.org/)-accelerated reader or
    writer without requiring callers to import individual format classes.

    When reading regular uncompressed files with a matching extension, `open_reader` delegates
    to `reader_cls.from_file()` to preserve the zero-copy
    [memory-mapped](https://en.wikipedia.org/wiki/Memory-mapped_file) fast path; when reading
    compressed or extensionless streams, it layers magic-byte decompression transparently.

    Attributes:
        SNIFF_ORDER: Deterministic `(BioFormat, BaseReader)` probing sequence ordered from most
            specific header magic/directives (`BioFormat.HMM`, `BioFormat.MEME`,
            `BioFormat.VCF`, `BioFormat.GENBANK`) to most permissive grammars
            (`BioFormat.FASTA`, `BioFormat.NEWICK`).
    """

    type Source = str | Path | Buffer | IO[bytes] | BufferedIOBase | RawIOBase | PeekableReader | BaseReader[Any, Any]
    type Dest = str | Path | IO[bytes] | BufferedIOBase | RawIOBase
    type NativeBatch = (
        Seqs[Any]
        | Reads
        | AnnotatedSeqs
        | Features
        | Assemblies
        | Motifs[Any]
        | PairwiseAlignments
        | Variants
        | HmmProfiles
        | PhyloTrees
        | Batch[Any]
    )

    SNIFF_ORDER: ClassVar[tuple[tuple[BioFormat, type[BaseReader[Any, Any]]], ...]] = (
        (BioFormat.BACZ, BaczReader),
        (BioFormat.HMM, HmmReader),
        (BioFormat.MEME, MemeReader),
        (BioFormat.VCF, VcfReader),
        (BioFormat.GENBANK, GenBankReader),
        (BioFormat.TRANSFAC, TransfacReader),
        (BioFormat.GFF, GffReader),
        (BioFormat.GFA, GfaReader),
        (BioFormat.PAF, PafReader),
        (BioFormat.BED, BedReader),
        (BioFormat.FASTQ, FastqReader),
        (BioFormat.FASTA, FastaReader),
        (BioFormat.NEWICK, NewickReader),
    )
    STDIN_SENTINELS: ClassVar[frozenset[str]] = _BaseIO.STDIN_SENTINELS
    STDOUT_SENTINELS: ClassVar[frozenset[str]] = _BaseIO.STDOUT_SENTINELS
    _TARGET_FORMATS: ClassVar[dict[type[Any], tuple[BioFormat, ...]]] = {
        Reads: (BioFormat.FASTQ, BioFormat.FASTA, BioFormat.GENBANK, BioFormat.GFF, BioFormat.GFA),
        Seqs: (BioFormat.FASTA, BioFormat.FASTQ, BioFormat.GENBANK, BioFormat.GFF, BioFormat.GFA),
        AnnotatedSeqs: (BioFormat.GENBANK, BioFormat.GFF, BioFormat.FASTA, BioFormat.FASTQ, BioFormat.GFA),
        Features: (BioFormat.GFF, BioFormat.BED, BioFormat.GENBANK),
        Assemblies: (BioFormat.GFA, BioFormat.GENBANK, BioFormat.GFF, BioFormat.FASTA, BioFormat.FASTQ),
        Motifs: (BioFormat.MEME, BioFormat.TRANSFAC),
        PairwiseAlignments: (BioFormat.PAF,),
        Variants: (BioFormat.VCF,),
        HmmProfiles: (BioFormat.HMM,),
        PhyloTrees: (BioFormat.NEWICK,),
    }
    _READS_PROMO_KWARGS: ClassVar[tuple[str, ...]] = ("default_qual", "chemistry", "is_long", "run_name")
    _FASTQ_ONLY_KWARGS: ClassVar[frozenset[str]] = frozenset(
        {
            "phred_offset",
            "bloom",
            "seeder",
            "hasher",
            "k",
            "canonical",
            "min_hits",
            "pair_mode",
            "interleaved",
            "validate_mates",
            "orientation",
        }
    )

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        """Forbid instantiation of the static `BioIO` namespace."""
        raise TypeError("BioIO is a static namespace class and cannot be instantiated.")

    @classmethod
    def is_stdin(cls, value: object) -> bool:
        """Return `True` if `value` is a canonical standard-input path sentinel (`"-"` or `"/dev/stdin"`)."""
        return _BaseIO.is_stdin(value)

    @classmethod
    def is_stdout(cls, value: object) -> bool:
        """Return `True` if `value` is a canonical standard-output path sentinel (`"-"` or `"/dev/stdout"`)."""
        return _BaseIO.is_stdout(value)

    @classmethod
    def strip_compression(cls, name: str | Path) -> tuple[str, _BaseIO.Compression | None]:
        """Split an optional trailing compression suffix from a path or filename string."""
        return _BaseIO.strip_compression(name)

    @classmethod
    def open_stream(cls, source: Source) -> PeekableReader:
        """Open any binary source as a magic-decompressed `PeekableReader`.

        Automatically detects and peels `.gz`, `.bz2`, `.xz`, and `.zst` compression layers
        from leading magic bytes without consuming payload data. When `source` is `"-"` or
        `"/dev/stdin"`, wraps `sys.stdin.buffer` with `close_raw=False` so closing the reader
        does not close process stdin.

        Args:
            source: File path, `"-"` or `"/dev/stdin"` for stdin, in-memory `Buffer`, binary
                handle, or existing `PeekableReader`.

        Returns:
            `PeekableReader` positioned at byte 0 of the decompressed binary stream.

        Raises:
            TypeError: If `source` is already an open `BaseReader` instance.
        """
        if isinstance(source, BaseReader):
            raise TypeError("source is already an open BaseReader; pass it directly to BioIO.read or r.load().")
        if isinstance(source, PeekableReader):
            return _BaseIO.wrap_decompressor(source)
        if isinstance(source, (str, Path)):
            if cls.is_stdin(source):
                return _BaseIO.wrap_decompressor(PeekableReader(sys.stdin.buffer, close_raw=False))
            raw_fh = open(Path(source), "rb")
            try:
                return _BaseIO.wrap_decompressor(PeekableReader(raw_fh))
            except Exception:
                raw_fh.close()
                raise
        if isinstance(source, Buffer):
            return _BaseIO.wrap_decompressor(BytesIO(source))
        return _BaseIO.wrap_decompressor(source)

    @classmethod
    def sniff_bytes(cls, peek: Buffer, *, fallback: BioFormat | None = None) -> BioFormat:
        """Identify `BioFormat` from a raw or magic-compressed leading byte slice.

        If `peek` begins with compressed magic bytes, decompresses up to 8 KiB via
        `open_stream` before evaluating each reader's `sniff()` predicate in `SNIFF_ORDER`.

        Args:
            peek: Leading byte buffer from a file or stream (at least 6 bytes for compressed
                detection; up to 8 KiB inspected for header grammar).
            fallback: Format returned when no header grammar matches (for example, inferred
                from a filename extension on an empty file).

        Returns:
            Detected canonical [`BioFormat`][baclib.io.base.BioFormat].

        Raises:
            ValueError: If no format matches `peek` and `fallback` is `None`.
        """
        mv = memoryview(peek)
        hdr = bytes(mv[:6])
        if _BaseIO.detect_compression(hdr) is not None:
            with cls.open_stream(peek) as st:
                raw_peek = st.peek(8192)
        else:
            raw_peek = bytes(mv[:8192])

        for fmt, reader_cls in cls.SNIFF_ORDER:
            if reader_cls.sniff(raw_peek):
                return fmt
        if fallback is not None:
            return fallback
        raise ValueError("Unable to infer biological file format from stream header.")

    @staticmethod
    def _fallback_from_handle(source: object) -> BioFormat | None:
        if isinstance(name := getattr(source, "name", None), (str, Path)):
            return BioFormat.from_path(name)
        return None

    @classmethod
    def sniff(cls, source: Source) -> BioFormat:
        r"""Non-destructively identify the `BioFormat` of a path, buffer, reader, or seekable stream.

        Rewinds seekable streams back to their original byte offset after inspecting up to
        8 KiB, and falls back to filename extension hints when available.

        Args:
            source: Path, in-memory `Buffer`, `PeekableReader`, open `BaseReader`, or seekable
                binary stream.

        Returns:
            Detected canonical [`BioFormat`][baclib.io.base.BioFormat].

        Raises:
            TypeError: If `source` is `"-"` (stdin) or another non-seekable stream that cannot
                be probed in place without consuming bytes.
            ValueError: If the biological format cannot be determined from header bytes or
                filename extension.

        Examples:
            ```python
            import gzip
            from baclib.io.auto import BioIO
            from baclib.io.base import BioFormat

            gz_fasta = gzip.compress(b">NC_000913.3\nATGTCACTTTCG\n")
            assert BioIO.sniff(gz_fasta) is BioFormat.FASTA
            ```
        """
        if isinstance(source, BaseReader):
            return source.format
        if isinstance(source, PeekableReader):
            return cls.sniff_bytes(source.peek(8192), fallback=cls._fallback_from_handle(source.raw))
        if isinstance(source, Buffer):
            return cls.sniff_bytes(source)
        if isinstance(source, (str, Path)):
            if cls.is_stdin(source):
                raise TypeError("Cannot sniff stdin without consuming bytes; use `with BioIO.open('-') as r:` instead.")
            with cls.open_stream(source) as st:
                return cls.sniff_bytes(st.peek(8192), fallback=BioFormat.from_path(source))
        if source.seekable():
            pos = source.tell()
            try:
                sample = source.read(8192)
            finally:
                source.seek(pos)
            return cls.sniff_bytes(sample, fallback=cls._fallback_from_handle(source))
        raise TypeError(
            "Cannot sniff non-seekable stream in-place; use `with BioIO.open(source) as r:` and inspect `r.format`."
        )

    @staticmethod
    def _check_paired_target(as_type: type[Any] | None, caller: str) -> None:
        if as_type is not None:
            if not (isinstance(as_type, type) and issubclass(as_type, Batch)):
                raise TypeError(f"Unsupported {caller} target Batch type: {as_type!r}.")
            if as_type not in (Reads, Seqs):
                raise ValueError(f"Paired r2 input cannot be coerced to {as_type.__name__}; expected Reads or Seqs.")

    @classmethod
    def _open_paired_fastq(
        cls,
        source: Source,
        r2: Source,
        *,
        fmt: BioFormat | str | None = None,
        **kwargs: Any,
    ) -> FastqReader:
        if fmt is not None and BioFormat.resolve(fmt) is not BioFormat.FASTQ:
            raise ValueError(f"Paired r2 input requires BioFormat.FASTQ, got {BioFormat.resolve(fmt).name}.")
        if cls.is_stdin(source) and cls.is_stdin(r2):
            raise ValueError("Cannot stream both R1 and R2 from stdin; use an interleaved FASTQ stream instead.")
        owned: list[PeekableReader] = []
        src1: Any = source
        src2: Any = r2
        try:
            if cls.is_stdin(source):
                src1 = cls.open_stream(source)
                owned.append(src1)
            if cls.is_stdin(r2):
                src2 = cls.open_stream(r2)
                owned.append(src2)
            return FastqReader.from_paired(src1, src2, **kwargs)
        except BaseException:
            for h in owned:
                h.close()
            raise

    @staticmethod
    def _get_reader_cls(fmt: BioFormat) -> type[BaseReader[Any, Any]]:
        if (reader_cls := BaseReader.registered_readers().get(fmt)) is None:
            raise NotImplementedError(f"BioFormat.{fmt.name} is write-only and has no registered reader.")
        return reader_cls

    @classmethod
    def open_reader(
        cls,
        source: Source,
        *,
        r2: Source | None = None,
        fmt: BioFormat | str | None = None,
        **kwargs: Any,
    ) -> BaseReader[Any, Any]:
        """Open the matching `BaseReader` subclass for `source` with automatic decompression.

        Resolves `fmt` (or sniffs it from `source`) and constructs the registered reader. For
        regular paths with a matching extension, delegates to `reader_cls.from_file()` so plain
        files retain the zero-copy
        [memory-mapped](https://en.wikipedia.org/wiki/Memory-mapped_file) fast path and seekable
        `.zst` files use parallel frame decompression. Pass `r2` to open a lockstep paired-end
        [`FastqReader`][baclib.io.fastq.FastqReader].

        Args:
            source: File path, `"-"` for stdin, `Buffer`, binary stream, `PeekableReader`, or
                existing `BaseReader`.
            r2: Optional reverse-mate (R2) FASTQ source paired lockstep with `source`.
            fmt: Explicit `BioFormat`, format name, or extension overriding sniffing.
            **kwargs: Format-specific keyword arguments forwarded to the concrete reader
                constructor (for example `uppercase=False` or `chunk_size`).

        Returns:
            Context-managed [`BaseReader`][baclib.io.base.BaseReader] instance with `.format`
            resolved.

        Raises:
            ValueError: If `source` is an open `BaseReader` whose `.format` disagrees with an
                explicit `fmt`, if `r2` is combined with a non-FASTQ `fmt`, or if format sniffing
                fails.
        """
        if r2 is not None:
            return cls._open_paired_fastq(source, r2, fmt=fmt, **kwargs)
        if isinstance(source, BaseReader):
            if fmt is not None and source.format != BioFormat.resolve(fmt):
                raise ValueError(f"Open reader has format {source.format!r}, expected {BioFormat.resolve(fmt)!r}.")
            return source
        if isinstance(source, (str, Path)) and not cls.is_stdin(source):
            resolved_fmt = BioFormat.resolve(fmt) if fmt is not None else cls.sniff(source)
            reader_cls = cls._get_reader_cls(resolved_fmt)
            if reader_cls.matches_filename(Path(source).name):
                return reader_cls.from_file(source, **kwargs)
            stream = cls.open_stream(source)
            try:
                return reader_cls(stream, **kwargs)
            except Exception:
                stream.close()
                raise
        if isinstance(source, Buffer):
            resolved_fmt = BioFormat.resolve(fmt) if fmt is not None else cls.sniff_bytes(source)
            return cls._get_reader_cls(resolved_fmt).from_bytes(source, **kwargs)
        stream = cls.open_stream(source)
        try:
            resolved_fmt = (
                BioFormat.resolve(fmt)
                if fmt is not None
                else cls.sniff_bytes(stream.peek(8192), fallback=cls._fallback_from_handle(source))
            )
            return cls._get_reader_cls(resolved_fmt)(stream, **kwargs)
        except Exception:
            stream.close()
            raise

    @classmethod
    def open_writer(
        cls,
        dest: Dest,
        *,
        fmt: BioFormat | str | None = None,
        compression: str | None = None,
        **kwargs: Any,
    ) -> BaseWriter[Any, Any]:
        """Open the matching `BaseWriter` subclass for `dest` with optional transparent compression.

        Infers both format and compression codec (`.gz`, `.bz2`, `.xz`, `.zst`) from path
        extensions when not supplied explicitly, and supports `"-"` for streaming to stdout.

        Args:
            dest: Destination file path, `"-"` for stdout, or writable binary stream.
            fmt: Explicit `BioFormat`, format name, or extension (required when `dest` is `"-"`
                or an unnamed stream).
            compression: Explicit compression codec overriding any extension-derived suffix.
            **kwargs: Format-specific keyword arguments forwarded to the concrete writer
                constructor.

        Returns:
            Context-managed [`BaseWriter`][baclib.io.base.BaseWriter] instance.

        Raises:
            ValueError: If the output `BioFormat` cannot be inferred from `dest` or `fmt`.
            NotImplementedError: If the resolved format is read-only (for example
                `BioFormat.GENBANK`).
        """
        resolved_fmt = (
            BioFormat.resolve(fmt)
            if fmt is not None
            else (BioFormat.from_path(dest) if isinstance(dest, (str, Path)) else None)
        )
        if resolved_fmt is None:
            raise ValueError("Unable to infer output BioFormat from dest; pass fmt=... explicitly.")
        writer_cls = BaseWriter.registered_writers().get(resolved_fmt)
        if writer_cls is None:
            raise NotImplementedError(
                f"BioFormat.{resolved_fmt.name} is read-only; serialize AnnotatedSeqs via BioFormat.GFF instead."
            )
        if resolved_fmt is BioFormat.TABULAR and "sep" not in kwargs and isinstance(dest, (str, Path)):
            stem, _ = _BaseIO.strip_compression(Path(dest).name)
            if stem.lower().endswith(".csv"):
                kwargs = {**kwargs, "sep": b","}
        return writer_cls.from_file(dest, compression=compression, **kwargs)

    @overload
    @classmethod
    def open(
        cls,
        target: Source,
        mode: Literal["r"] = "r",
        *,
        fmt: BioFormat | str | None = None,
        **kwargs: Any,
    ) -> BaseReader[Any, Any]: ...

    @overload
    @classmethod
    def open(
        cls,
        target: Dest,
        mode: Literal["w"],
        *,
        fmt: BioFormat | str | None = None,
        compression: str | None = None,
        **kwargs: Any,
    ) -> BaseWriter[Any, Any]: ...

    @classmethod
    def open(
        cls,
        target: Any,
        mode: Literal["r", "w"] = "r",
        *,
        fmt: BioFormat | str | None = None,
        compression: str | None = None,
        **kwargs: Any,
    ) -> BaseReader[Any, Any] | BaseWriter[Any, Any]:
        """Open a context-managed `BaseReader` (`mode="r"`) or `BaseWriter` (`mode="w"`).

        Args:
            target: Input source (when `mode="r"`) or output destination (when `mode="w"`).
            mode: Read or write access mode.
            fmt: Explicit `BioFormat`, format name, or extension.
            compression: Output compression codec (`mode="w"` only; read decompression is always
                automatic).
            **kwargs: Format-specific keyword arguments forwarded to the reader or writer.

        Returns:
            Open [`BaseReader`][baclib.io.base.BaseReader] for `mode="r"` or
            [`BaseWriter`][baclib.io.base.BaseWriter] for `mode="w"`.

        Raises:
            ValueError: If `mode` is invalid or `compression` is passed with `mode="r"`.
        """
        match mode:
            case "r":
                if compression is not None:
                    raise ValueError("compression=... is only supported for mode='w'; read decompression is automatic.")
                return cls.open_reader(target, fmt=fmt, **kwargs)
            case "w":
                return cls.open_writer(target, fmt=fmt, compression=compression, **kwargs)
            case _:
                raise ValueError(f"Unsupported BioIO.open mode {mode!r}; expected 'r' or 'w'.")

    @classmethod
    @contextmanager
    def _borrow_reader(
        cls,
        source: Source,
        *,
        fmt: BioFormat | str | None = None,
    ) -> Generator[tuple[BioFormat, Source, bool]]:
        r"""Resolve `(resolved_fmt, reusable_source, should_close)` in one pass without double-opening streams."""
        if isinstance(source, BaseReader):
            if fmt is not None and source.format != BioFormat.resolve(fmt):
                raise ValueError(f"Open reader has format {source.format!r}, expected {BioFormat.resolve(fmt)!r}.")
            yield source.format, source, False
            return
        if isinstance(source, (str, Path)) and not cls.is_stdin(source):
            resolved = BioFormat.resolve(fmt) if fmt is not None else cls.sniff(source)
            yield resolved, source, False
            return
        if isinstance(source, Buffer):
            resolved = BioFormat.resolve(fmt) if fmt is not None else cls.sniff_bytes(source)
            yield resolved, source, False
            return
        if isinstance(source, PeekableReader):
            resolved = (
                BioFormat.resolve(fmt)
                if fmt is not None
                else cls.sniff_bytes(source.peek(8192), fallback=cls._fallback_from_handle(source.raw))
            )
            yield resolved, source, False
            return
        stream = cls.open_stream(source)
        try:
            resolved = (
                BioFormat.resolve(fmt)
                if fmt is not None
                else cls.sniff_bytes(stream.peek(8192), fallback=cls._fallback_from_handle(source))
            )
            yield resolved, stream, True
        finally:
            stream.close()

    @classmethod
    @contextmanager
    def _reader_scope(
        cls,
        reusable: Source,
        *,
        fmt: BioFormat,
        **kwargs: Any,
    ) -> Generator[BaseReader[Any, Any]]:
        if isinstance(reusable, BaseReader):
            yield reusable
            return
        with cls.open_reader(reusable, fmt=fmt, **kwargs) as rdr:
            yield rdr

    @overload
    @classmethod
    def read(
        cls,
        source: Source,
        as_type: None = None,
        *,
        r2: Source,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Reads: ...

    @overload
    @classmethod
    def read(
        cls,
        source: Source,
        as_type: None = None,
        *,
        r2: Source | None = None,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> NativeBatch: ...

    @overload
    @classmethod
    def read[B: Batch[Any]](
        cls,
        source: Source,
        as_type: type[B],
        *,
        r2: Source | None = None,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> B: ...

    @classmethod
    def read(
        cls,
        source: Source,
        as_type: type[Any] | None = None,
        *,
        r2: Source | None = None,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Any:
        r"""Auto-sniff and load `source` into its native `Batch` or coerce it to `as_type`.

        When `as_type` is `None`, returns the format's canonical batch type (`Seqs`, `Reads`,
        `AnnotatedSeqs`, `Features`, `Assemblies`, `Motifs`, `PairwiseAlignments`, `Variants`,
        `HmmProfiles`, or `PhyloTrees`). When `as_type` is supplied, performs cross-format
        extraction where compatible (for example loading `Seqs` directly from
        [GenBank](https://www.ncbi.nlm.nih.gov/genbank/),
        [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md), or
        [GFA](https://gfa-spec.github.io/GFA-spec/) files).

        Args:
            source: File path, `"-"` (stdin), `Buffer`, binary handle, `PeekableReader`, or
                open `BaseReader`.
            as_type: Target `Batch` subclass to coerce into.
            r2: Optional reverse-mate (R2) FASTQ source paired lockstep with `source`.
            fmt: Explicit `BioFormat`, format name, or extension overriding sniffing.
            limit: Maximum number of records to load (non-positive values return an empty batch).
            **kwargs: Format-specific keyword arguments forwarded to the underlying loader.

        Returns:
            Loaded [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch`
            instance (of type `as_type` when specified).

        Raises:
            TypeError: If `as_type` is not a supported `Batch` class.
            ValueError: If `source` cannot be sniffed or is incompatible with `as_type`, `r2`, or
                `fmt`.

        Examples:
            ```python
            from baclib.io.auto import BioIO
            from baclib.seq.annotated import AnnotatedSeqs
            from baclib.seq.models import Seqs

            raw = b">GCF_000005845.2_c1\nATGTCACTTTCG\n"
            seqs = BioIO.read(raw, Seqs)
            ann = BioIO.read(raw, AnnotatedSeqs)
            assert len(seqs) == 1 and len(ann) == 1
            assert len(ann.features) == 0
            ```
        """
        if r2 is not None:
            cls._check_paired_target(as_type, "BioIO.read")
            if limit is not None and limit <= 0:
                return Reads.empty()
            with cls._open_paired_fastq(source, r2, fmt=fmt, **kwargs) as rdr:
                return rdr.load(limit=limit)
        if as_type is None:
            if isinstance(source, BaseReader):
                if fmt is not None and source.format != BioFormat.resolve(fmt):
                    raise ValueError(f"Open reader has format {source.format!r}, expected {BioFormat.resolve(fmt)!r}.")
                return source.load(limit=limit)
            with cls.open_reader(source, fmt=fmt, **kwargs) as rdr:
                return rdr.load(limit=limit)
        if not (isinstance(as_type, type) and issubclass(as_type, Batch)):
            raise TypeError(f"Unsupported BioIO.read target Batch type: {as_type!r}.")
        if limit is not None and limit <= 0:
            return as_type.empty()

        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            reader_kw, promo_kw, per_record, expand_twins = cls._prepare_target_kwargs(
                as_type, resolved_fmt, kwargs, "BioIO.read"
            )
            with cls._reader_scope(src, fmt=resolved_fmt, **reader_kw) as rdr:
                if as_type is Features and resolved_fmt is BioFormat.GFF:
                    return cast(GffReader, rdr).load_features(limit=limit)
                expanding = cls._is_expanding_coercion(as_type, resolved_fmt, rdr)
                if expanding and limit is not None:
                    parts: list[Any] = []
                    acc = 0
                    for chunk in rdr.iter_batches(batch_size=None):
                        coerced = cls._coerce_batch(
                            chunk, as_type, promo_kw=promo_kw, per_record=per_record, expand_twins=expand_twins
                        )
                        if len(coerced) == 0:
                            continue
                        if acc + len(coerced) > limit:
                            parts.append(coerced[: limit - acc])
                            break
                        parts.append(coerced)
                        acc += len(coerced)
                        if acc >= limit:
                            break
                    if not parts:
                        return as_type.empty()
                    return parts[0] if len(parts) == 1 else as_type.concat(parts)
                loaded = rdr.load(limit=None if expanding else limit)
            return cls._coerce_batch(
                loaded, as_type, promo_kw=promo_kw, per_record=per_record, expand_twins=expand_twins
            )

    @overload
    @classmethod
    def iter_batches(
        cls,
        source: Source,
        as_type: None = None,
        *,
        r2: Source,
        batch_size: int = 4096,
        fmt: BioFormat | str | None = None,
        **kwargs: Any,
    ) -> Iterator[Reads]: ...

    @overload
    @classmethod
    def iter_batches(
        cls,
        source: Source,
        as_type: None = None,
        *,
        r2: Source | None = None,
        batch_size: int = 4096,
        fmt: BioFormat | str | None = None,
        **kwargs: Any,
    ) -> Iterator[NativeBatch]: ...

    @overload
    @classmethod
    def iter_batches[B: Batch[Any]](
        cls,
        source: Source,
        as_type: type[B],
        *,
        r2: Source | None = None,
        batch_size: int = 4096,
        fmt: BioFormat | str | None = None,
        **kwargs: Any,
    ) -> Iterator[B]: ...

    @classmethod
    def iter_batches(
        cls,
        source: Source,
        as_type: type[Any] | None = None,
        *,
        r2: Source | None = None,
        batch_size: int = 4096,
        fmt: BioFormat | str | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        r"""Stream `source` in bounded [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch` chunks in $O(\text{batch\_size})$ RAM.

        Avoids materializing multi-gigabyte bacterial genome cohorts in memory while supporting
        the same transparent compression detection and cross-format coercion matrix as
        [`BioIO.read`][baclib.io.auto.BioIO.read]. Pass `r2` for lockstep paired-end FASTQ
        streaming (`as_type` of `None`, `Reads`, or `Seqs`).

        Args:
            source: File path, `"-"` (stdin), `Buffer`, binary handle, `PeekableReader`, or
                open `BaseReader`.
            as_type: Target `Batch` subclass to coerce each yielded chunk into.
            r2: Optional reverse-mate (R2) FASTQ source paired lockstep with `source`.
            batch_size: Maximum number of records per yielded `Batch` (at least 1).
            fmt: Explicit `BioFormat`, format name, or extension overriding sniffing.
            **kwargs: Format-specific keyword arguments forwarded to the underlying reader.

        Yields:
            Contiguous Structure of Arrays `Batch` chunks of at most `batch_size` records.

        Raises:
            ValueError: If `batch_size` is less than 1, `r2` is incompatible with `as_type` or
                `fmt`, or the source format cannot be coerced to `as_type`.
            TypeError: If `as_type` is not a supported `Batch` subclass.

        Examples:
            ```python
            from baclib.io.auto import BioIO
            from baclib.seq.models import Seqs

            raw = b">c1\nATGC\n>c2\nGGCC\n>c3\nTTAA\n"
            sizes = [len(b) for b in BioIO.iter_batches(raw, Seqs, batch_size=2)]
            assert sizes == [2, 1]
            ```
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        step = int(batch_size)
        if r2 is not None:
            cls._check_paired_target(as_type, "BioIO.iter_batches")
            with cls._open_paired_fastq(source, r2, fmt=fmt, **kwargs) as rdr:
                yield from rdr.iter_batches(batch_size=step)
            return
        if as_type is None:
            if isinstance(source, BaseReader):
                if fmt is not None and source.format != BioFormat.resolve(fmt):
                    raise ValueError(f"Open reader has format {source.format!r}, expected {BioFormat.resolve(fmt)!r}.")
                yield from source.iter_batches(batch_size=step)
                return
            with cls.open_reader(source, fmt=fmt, **kwargs) as rdr:
                yield from rdr.iter_batches(batch_size=step)
            return
        if not (isinstance(as_type, type) and issubclass(as_type, Batch)):
            raise TypeError(f"Unsupported BioIO.iter_batches target Batch type: {as_type!r}.")

        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            reader_kw, promo_kw, per_record, expand_twins = cls._prepare_target_kwargs(
                as_type, resolved_fmt, kwargs, "BioIO.iter_batches"
            )
            with cls._reader_scope(src, fmt=resolved_fmt, **reader_kw) as rdr:
                if as_type is Features and resolved_fmt is BioFormat.GFF:
                    yield from cast(GffReader, rdr).iter_feature_batches(batch_size=step)
                    return
                for chunk in rdr.iter_batches(batch_size=step):
                    yield from cls._yield_sliced(
                        cls._coerce_batch(
                            chunk, as_type, promo_kw=promo_kw, per_record=per_record, expand_twins=expand_twins
                        ),
                        step,
                    )

    @staticmethod
    def _yield_sliced(batch: Any, step: int) -> Iterator[Any]:
        if len(batch) <= step:
            if len(batch) > 0:
                yield batch
            return
        for pos in range(0, len(batch), step):
            yield batch[pos : pos + step]

    @staticmethod
    def _assemblies_contigs(graphs: Assemblies) -> Seqs:
        if len(graphs) == 0:
            return Seqs.empty()
        return graphs[0].contigs if len(graphs) == 1 else Seqs.concat(g.contigs for g in graphs)

    @staticmethod
    def _seqs_to_annotated(loaded_seqs: Seqs[Any], circular: Types.BoolArray | None = None) -> AnnotatedSeqs:
        n = len(loaded_seqs)
        if n == 0:
            return AnnotatedSeqs.empty()
        plain = Seqs(loaded_seqs.ids, loaded_seqs.seqs, loaded_seqs.offsets, loaded_seqs.lengths)
        z = np.zeros(n, dtype=np.int32)
        circ = np.zeros(n, dtype=np.bool_) if circular is None else np.ascontiguousarray(circular, dtype=np.bool_)
        return AnnotatedSeqs(plain, circ, Features.empty(), z, z.copy())

    @classmethod
    def _prepare_target_kwargs(
        cls,
        as_type: type[Any],
        resolved_fmt: BioFormat,
        kwargs: dict[str, Any],
        caller: str,
    ) -> tuple[dict[str, Any], dict[str, Any], bool, bool]:
        if resolved_fmt is not BioFormat.BACZ:
            allowed = cls._TARGET_FORMATS.get(as_type)
            if allowed is None and issubclass(as_type, Motifs):
                allowed = cls._TARGET_FORMATS[Motifs]
            if allowed is None:
                raise ValueError(
                    f"{caller}(..., {as_type.__name__}) only supports BioFormat.BACZ, got {resolved_fmt.name}."
                )
            if resolved_fmt not in allowed:
                raise ValueError(f"{caller}(..., {as_type.__name__}) does not support format {resolved_fmt.name}.")

        reader_kw = dict(kwargs)
        promo_kw: dict[str, Any] = {}
        per_record = False
        expand_twins = True

        if as_type is Reads and resolved_fmt is not BioFormat.FASTQ:
            if bad := sorted(reader_kw.keys() & cls._FASTQ_ONLY_KWARGS):
                raise TypeError(
                    f"{caller}() got unexpected FASTQ-only keyword argument(s) for format {resolved_fmt.name}: {bad!r}."
                )
            for key in cls._READS_PROMO_KWARGS:
                if key in reader_kw:
                    promo_kw[key] = reader_kw.pop(key)
        if as_type in (Seqs, Reads) and resolved_fmt is BioFormat.GFA:
            reader_kw.setdefault("expand_twins", False)
        if as_type is Assemblies:
            per_record = bool(reader_kw.pop("per_record", False))
            if resolved_fmt is not BioFormat.GFA:
                expand_twins = bool(reader_kw.pop("expand_twins", True))
        return reader_kw, promo_kw, per_record, expand_twins

    @staticmethod
    def _is_expanding_coercion(as_type: type[Any], resolved_fmt: BioFormat, rdr: BaseReader[Any, Any]) -> bool:
        if resolved_fmt is BioFormat.BACZ:
            b_type = cast(BaczReader, rdr).batch_type
            return (as_type is Features and issubclass(b_type, AnnotatedSeqs)) or (
                as_type in (Seqs, Reads, AnnotatedSeqs) and issubclass(b_type, Assemblies)
            )
        return (as_type is Features and resolved_fmt is BioFormat.GENBANK) or (
            as_type in (Seqs, Reads, AnnotatedSeqs) and resolved_fmt is BioFormat.GFA
        )

    @classmethod
    def _coerce_batch(
        cls,
        chunk: Batch[Any],
        as_type: type[Any],
        *,
        promo_kw: dict[str, Any] | None = None,
        per_record: bool = False,
        expand_twins: bool = True,
    ) -> Batch[Any]:
        if as_type is Reads:
            kw = promo_kw or {}
            if isinstance(chunk, Reads):
                return Reads.from_seqs(chunk, **kw) if kw else chunk
            if isinstance(chunk, (Seqs, AnnotatedSeqs, Assemblies)):
                seqs_b = (
                    chunk
                    if isinstance(chunk, Seqs)
                    else (chunk.seqs if isinstance(chunk, AnnotatedSeqs) else cls._assemblies_contigs(chunk))
                )
                return Reads.from_seqs(seqs_b, **kw)
            raise ValueError(f"Cannot coerce {type(chunk).__name__} batch to Reads.")
        if isinstance(chunk, as_type):
            return chunk
        if as_type is Seqs and isinstance(chunk, (AnnotatedSeqs, Assemblies)):
            return chunk.seqs if isinstance(chunk, AnnotatedSeqs) else cls._assemblies_contigs(chunk)
        if as_type is AnnotatedSeqs and isinstance(chunk, (Seqs, Assemblies)):
            return (
                cls._seqs_to_annotated(chunk)
                if isinstance(chunk, Seqs)
                else cls._seqs_to_annotated(chunk.active_contigs, circular=chunk.is_circular_nodes)
            )
        if as_type is Features and isinstance(chunk, AnnotatedSeqs):
            return chunk.features
        if as_type is Assemblies and isinstance(chunk, AnnotatedSeqs):
            return Assemblies.from_annotated(chunk, per_record=per_record, expand_twins=expand_twins)
        if as_type is Assemblies and isinstance(chunk, Seqs):
            return Assemblies.from_seqs(chunk, per_record=per_record, expand_twins=expand_twins)
        if as_type in cls._TARGET_FORMATS:
            raise ValueError(f"Cannot coerce {type(chunk).__name__} batch to {as_type.__name__}.")
        raise TypeError(f"Loaded {type(chunk).__name__} batch, expected {as_type.__name__}.")

    @classmethod
    def _infer_write_format(
        cls,
        dest: Dest | None,
        data: Any,
        fmt: BioFormat | str | None = None,
    ) -> BioFormat:
        if fmt is not None:
            return BioFormat.resolve(fmt)
        if isinstance(dest, (str, Path)) and not cls.is_stdout(dest):
            if (by_path := BioFormat.from_path(dest)) is not None:
                return by_path
        probe = (
            data[0] if isinstance(data, Sequence) and not isinstance(data, (bytes, bytearray, str)) and data else data
        )
        for types_t, inferred in (
            ((Read, Reads), BioFormat.FASTQ),
            ((Seq, Seqs), BioFormat.FASTA),
            ((AnnotatedSeq, AnnotatedSeqs, Feature, Features), BioFormat.GFF),
            ((Assembly, Assemblies), BioFormat.GFA),
            ((Motif, Motifs), BioFormat.MEME),
            ((HmmProfile, HmmProfiles), BioFormat.HMM),
            ((PairwiseAlignment, PairwiseAlignments), BioFormat.PAF),
            ((Variant, Variants), BioFormat.VCF),
            ((PhyloTree, PhyloTrees), BioFormat.NEWICK),
            ((Batch, View), BioFormat.TABULAR),
        ):
            if isinstance(probe, types_t):
                return inferred
        raise ValueError("Unable to infer output BioFormat; pass fmt=... or a destination path with a known extension.")

    @classmethod
    def write(
        cls,
        dest: Dest,
        data: Any,
        *,
        fmt: BioFormat | str | None = None,
        compression: str | None = None,
        **kwargs: Any,
    ) -> int:
        """Serialize a `Batch`, `View`, or iterable of records to a file, stdout, or stream.

        Infers the output format from `fmt`, the destination file extension, or the runtime
        type of `data` (`Reads` to `BioFormat.FASTQ`, `Seqs` to `BioFormat.FASTA`,
        `AnnotatedSeqs` / `Features` to `BioFormat.GFF`, `Assemblies` to `BioFormat.GFA`,
        `Motifs` to `BioFormat.MEME`, `HmmProfiles` to `BioFormat.HMM`, `PairwiseAlignments`
        to `BioFormat.PAF`, `Variants` to `BioFormat.VCF`, `PhyloTrees` to `BioFormat.NEWICK`,
        and any other `Batch` / `View` to `BioFormat.TABULAR`).

        Args:
            dest: Destination file path, `"-"` (stdout), or writable binary handle.
            data: `Batch`, scalar `View`, or iterable of scalar records to serialize.
            fmt: Explicit `BioFormat`, format name, or extension.
            compression: Explicit compression codec. When `None` and `dest` is a path, inferred
                from any trailing compression suffix.
            **kwargs: Format-specific keyword arguments forwarded to the writer constructor.

        Returns:
            Total number of bytes written to the output stream.

        Raises:
            ValueError: If the output format cannot be inferred from `fmt`, `dest`, or `data`.
            NotImplementedError: If the resolved format is read-only.
        """
        payload: Any = data
        probe: Any = data
        if not isinstance(data, (Batch, View, Struct, Sequence, bytes, bytearray, str)) and isinstance(data, Iterable):
            it = iter(data)
            first = next(it, None)
            probe = () if first is None else first
            payload = () if first is None else chain((first,), it)
        if isinstance(probe, Struct) and not isinstance(probe, Batch):
            raise TypeError(
                "BioIO.write only serializes Batch containers or View cursors, not scalar Struct models; "
                "use Struct.save() instead."
            )
        resolved_fmt = cls._infer_write_format(dest, probe, fmt)
        with cls.open_writer(dest, fmt=resolved_fmt, compression=compression, **kwargs) as writer:
            writer.write(payload)
        return writer.bytes_written

    @classmethod
    def to_bytes(
        cls,
        data: Any,
        *,
        fmt: BioFormat | str | None = None,
        compression: str | None = None,
        **kwargs: Any,
    ) -> bytes:
        """Serialize a `Batch`, `View`, or iterable of records or batches to an in-memory `bytes` payload.

        Args:
            data: `Batch`, scalar `View`, or iterable of scalar records or `Batch` chunks.
            fmt: Explicit `BioFormat`, format name, or extension; inferred from `data` when
                omitted.
            compression: Compression codec (`"gz"`, `"bz2"`, `"xz"`, `"zst"`, or `None`).
            **kwargs: Format-specific keyword arguments forwarded to the writer constructor.

        Returns:
            Serialized (and optionally compressed) payload.

        Raises:
            ValueError: If the output format cannot be inferred from `fmt` or `data`.
            NotImplementedError: If the resolved format is read-only.

        Examples:
            ```python
            from baclib.io.auto import BioIO
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts([b"cirA"], [b"ATGTCACTTTCG"])
            zst_bytes = BioIO.to_bytes(seqs, compression="zst")
            assert BioIO.read(zst_bytes, Seqs).ids.tolist() == [b"cirA"]
            ```
        """
        buf = BytesIO()
        cls.write(buf, data, fmt=fmt, compression=compression, **kwargs)
        return buf.getvalue()
