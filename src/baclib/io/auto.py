r"""Magic-byte stream opener, header grammar sniffer (`BioFormat`), and symmetric `BioIO` read/write dispatch."""

import sys
from collections.abc import Buffer, Generator, Iterator, Sequence
from contextlib import contextmanager
from io import BufferedIOBase, BytesIO, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar, Literal, Never, cast, final, overload

import numpy as np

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
from baclib.seq.assembly import Assemblies, Assembly
from baclib.seq.genome import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.models import Feature, Features, Read, Reads, Seq, Seqs
from baclib.seq.motifs import Motif, Motifs
from baclib.seq.variants import Variant, Variants
from baclib.struct import Batch
from baclib.types import Types


@final
class BioIO:
    r"""Auto-sniffing stream opener and symmetric Structure-of-Arrays biological file intake and serialization."""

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
    )

    SNIFF_ORDER: ClassVar[tuple[tuple[BioFormat, type[BaseReader[Any, Any]]], ...]] = (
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

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("BioIO is a static namespace class and cannot be instantiated.")

    @classmethod
    def open_stream(cls, source: Source) -> PeekableReader:
        r"""Open `source` (`Path`, `'-'` for `stdin`, `Buffer`, or `IO[bytes]`) as a magic-decompressed `PeekableReader`."""
        if isinstance(source, BaseReader):
            raise TypeError("source is already an open BaseReader; pass it directly to BioIO.read or r.load().")
        if isinstance(source, PeekableReader):
            return _BaseIO.wrap_decompressor(source)
        if isinstance(source, (str, Path)):
            if str(source) == "-":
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
        r"""Identify [`BioFormat`][baclib.io.base.BioFormat] from a raw or magic-compressed byte slice."""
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
        r"""Non-destructively sniff the [`BioFormat`][baclib.io.base.BioFormat] of a path, buffer, reader, or seekable stream."""
        if isinstance(source, BaseReader):
            return source.format
        if isinstance(source, PeekableReader):
            return cls.sniff_bytes(source.peek(8192), fallback=cls._fallback_from_handle(source._raw))
        if isinstance(source, Buffer):
            return cls.sniff_bytes(source)
        if isinstance(source, (str, Path)):
            if str(source) == "-":
                raise TypeError(
                    "Cannot sniff stdin ('-') without consuming bytes; use `with BioIO.open('-') as r:` and inspect `r.format`."
                )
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

    @classmethod
    def open_reader(
        cls,
        source: Source,
        *,
        fmt: BioFormat | str | None = None,
        **kwargs: Any,
    ) -> BaseReader[Any, Any]:
        r"""Open the matching `BaseReader` subclass for `source` (`r.format` resolved; `mmap` on plain regular files)."""
        if isinstance(source, BaseReader):
            if fmt is not None and source.format != BioFormat.resolve(fmt):
                raise ValueError(f"Open reader has format {source.format!r}, expected {BioFormat.resolve(fmt)!r}.")
            return source
        if isinstance(source, (str, Path)) and str(source) != "-":
            resolved_fmt = BioFormat.resolve(fmt) if fmt is not None else cls.sniff(source)
            reader_cls = _BaseIO._READER_REGISTRY[resolved_fmt]
            if reader_cls._FILE_REGEX is not None and reader_cls._FILE_REGEX.search(Path(source).name):
                return reader_cls.from_file(source, **kwargs)
            stream = cls.open_stream(source)
            try:
                return reader_cls(stream, **kwargs)
            except Exception:
                stream.close()
                raise
        if isinstance(source, Buffer):
            resolved_fmt = BioFormat.resolve(fmt) if fmt is not None else cls.sniff_bytes(source)
            reader_cls = _BaseIO._READER_REGISTRY[resolved_fmt]
            return reader_cls.from_bytes(source, **kwargs)
        stream = cls.open_stream(source)
        try:
            resolved_fmt = (
                BioFormat.resolve(fmt)
                if fmt is not None
                else cls.sniff_bytes(stream.peek(8192), fallback=cls._fallback_from_handle(source))
            )
            reader_cls = _BaseIO._READER_REGISTRY[resolved_fmt]
            return reader_cls(stream, **kwargs)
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
        r"""Open the matching `BaseWriter` subclass for `dest` (`'-'` -> `stdout`, auto `.gz`/`.bz2`/`.xz`/`.zst`)."""
        resolved_fmt = (
            BioFormat.resolve(fmt)
            if fmt is not None
            else (BioFormat.from_path(dest) if isinstance(dest, (str, Path)) else None)
        )
        if resolved_fmt is None:
            raise ValueError("Unable to infer output BioFormat from dest; pass fmt=... explicitly.")
        writer_cls = _BaseIO._WRITER_REGISTRY.get(resolved_fmt)
        if writer_cls is None:
            raise NotImplementedError(
                f"BioFormat.{resolved_fmt.name} is read-only; serialize AnnotatedSeqs via BioFormat.GFF instead."
            )
        handle, close_on_exit = _BaseIO.open_output_stream(dest, compression=compression)
        try:
            writer = writer_cls(handle, **kwargs)
            writer._close_handle = close_on_exit
            return writer
        except Exception:
            if close_on_exit:
                handle.close()
            raise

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
        r"""Open a context-managed `BaseReader` (`mode='r'`) or `BaseWriter` (`mode='w'`) with `.format` resolved."""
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
        if isinstance(source, (str, Path)) and str(source) != "-":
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
                else cls.sniff_bytes(source.peek(8192), fallback=cls._fallback_from_handle(source._raw))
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
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Any:
        r"""Auto-sniff and load `source` into its native SoA `Batch` (or coerce into `as_type` when specified)."""
        if as_type is None:
            if isinstance(source, BaseReader):
                if fmt is not None and source.format != BioFormat.resolve(fmt):
                    raise ValueError(f"Open reader has format {source.format!r}, expected {BioFormat.resolve(fmt)!r}.")
                return source.load(limit=limit)
            with cls.open_reader(source, fmt=fmt, **kwargs) as rdr:
                return rdr.load(limit=limit)

        if as_type is Seqs:
            return cls.read_seqs(source, fmt=fmt, limit=limit, **kwargs)
        if as_type is Reads:
            loaded = cls.read_seqs(source, fmt=fmt, limit=limit, **kwargs)
            return loaded if isinstance(loaded, Reads) else Reads.from_seqs(loaded)
        if as_type is AnnotatedSeqs:
            return cls.read_annotated(source, fmt=fmt, limit=limit, **kwargs)
        if as_type is Features:
            return cls.read_features(source, fmt=fmt, limit=limit, **kwargs)
        if as_type is Motifs or (isinstance(as_type, type) and issubclass(as_type, Motifs)):
            return cls.read_motifs(source, fmt=fmt, limit=limit, **kwargs)
        if as_type is PairwiseAlignments:
            return cls.read_alignments(source, fmt=fmt, limit=limit, **kwargs)
        if as_type is Variants:
            return cls.read_variants(source, fmt=fmt, limit=limit, **kwargs)
        if as_type is HmmProfiles:
            return cls.read_hmms(source, fmt=fmt, limit=limit, **kwargs)
        if as_type is Assemblies:
            return cls.read_assemblies(source, fmt=fmt, limit=limit, **kwargs)
        if as_type is PhyloTrees:
            return cls.read_trees(source, fmt=fmt, limit=limit, **kwargs)
        raise TypeError(f"Unsupported BioIO.read target Batch type: {as_type!r}.")

    @overload
    @classmethod
    def iter_batches(
        cls,
        source: Source,
        as_type: None = None,
        *,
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
        batch_size: int = 4096,
        fmt: BioFormat | str | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        r"""Stream `source` in contiguous SoA `Batch` chunks of up to `batch_size` records in $O(\text{batch\_size})$ RAM."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        step = int(batch_size)
        if as_type is None:
            if isinstance(source, BaseReader):
                if fmt is not None and source.format != BioFormat.resolve(fmt):
                    raise ValueError(f"Open reader has format {source.format!r}, expected {BioFormat.resolve(fmt)!r}.")
                yield from source.iter_batches(batch_size=step)
                return
            with cls.open_reader(source, fmt=fmt, **kwargs) as rdr:
                yield from rdr.iter_batches(batch_size=step)
            return

        if as_type is Reads:
            for chunk in cls.iter_batches(source, Seqs, batch_size=step, fmt=fmt, **kwargs):
                yield chunk if isinstance(chunk, Reads) else Reads.from_seqs(chunk)
            return

        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            if as_type is Seqs:
                match resolved_fmt:
                    case BioFormat.FASTA | BioFormat.FASTQ:
                        with cls._reader_scope(src, fmt=resolved_fmt, **kwargs) as rdr:
                            yield from rdr.iter_batches(batch_size=step)
                    case BioFormat.GENBANK | BioFormat.GFF:
                        with cls._reader_scope(src, fmt=resolved_fmt, **kwargs) as rdr:
                            for ann in rdr.iter_batches(batch_size=step):
                                yield ann.seqs
                    case BioFormat.GFA:
                        with cls._reader_scope(src, fmt=BioFormat.GFA, expand_twins=False, **kwargs) as rdr:
                            for graphs in rdr.iter_batches(batch_size=step):
                                if len(graphs) > 0:
                                    ctgs = (
                                        graphs[0].contigs
                                        if len(graphs) == 1
                                        else Seqs.concat(g.contigs for g in graphs)
                                    )
                                    for pos in range(0, len(ctgs), step):
                                        yield ctgs[pos : pos + step]
                    case _:
                        raise ValueError(f"BioIO.iter_batches(..., Seqs) does not support format {resolved_fmt.name}.")
                return

            if as_type is AnnotatedSeqs:
                match resolved_fmt:
                    case BioFormat.GENBANK | BioFormat.GFF:
                        with cls._reader_scope(src, fmt=resolved_fmt, **kwargs) as rdr:
                            yield from rdr.iter_batches(batch_size=step)
                    case BioFormat.FASTA | BioFormat.FASTQ:
                        with cls._reader_scope(src, fmt=resolved_fmt, **kwargs) as rdr:
                            for loaded_seqs in rdr.iter_batches(batch_size=step):
                                n = len(loaded_seqs)
                                plain = Seqs(
                                    loaded_seqs.ids, loaded_seqs.seqs, loaded_seqs.offsets, loaded_seqs.lengths
                                )
                                zeros = np.zeros(n, dtype=np.int32)
                                yield AnnotatedSeqs(
                                    plain, np.zeros(n, dtype=np.bool_), Features.empty(), zeros, zeros.copy()
                                )
                    case _:
                        raise ValueError(
                            f"BioIO.iter_batches(..., AnnotatedSeqs) does not support format {resolved_fmt.name}."
                        )
                return

            if as_type is Features:
                match resolved_fmt:
                    case BioFormat.GFF:
                        with cls._reader_scope(src, fmt=BioFormat.GFF, **kwargs) as rdr:
                            yield from cast(GffReader, rdr).iter_feature_batches(batch_size=step)
                    case BioFormat.BED:
                        with cls._reader_scope(src, fmt=BioFormat.BED, **kwargs) as rdr:
                            yield from rdr.iter_batches(batch_size=step)
                    case BioFormat.GENBANK:
                        with cls._reader_scope(src, fmt=BioFormat.GENBANK, **kwargs) as rdr:
                            for ann in rdr.iter_batches(batch_size=step):
                                feats = ann.features
                                for pos in range(0, len(feats), step):
                                    yield feats[pos : pos + step]
                    case _:
                        raise ValueError(
                            f"BioIO.iter_batches(..., Features) does not support format {resolved_fmt.name}."
                        )
                return

            if as_type is Assemblies:
                per_record = bool(kwargs.pop("per_record", False))
                expand_twins = bool(kwargs.pop("expand_twins", True))
                match resolved_fmt:
                    case BioFormat.GFA:
                        with cls._reader_scope(src, fmt=BioFormat.GFA, expand_twins=expand_twins, **kwargs) as rdr:
                            yield from rdr.iter_batches(batch_size=step)
                    case BioFormat.GENBANK | BioFormat.GFF:
                        with cls._reader_scope(src, fmt=resolved_fmt, **kwargs) as rdr:
                            for ann in rdr.iter_batches(batch_size=step):
                                yield Assemblies.from_annotated(ann, per_record=per_record, expand_twins=expand_twins)
                    case BioFormat.FASTA | BioFormat.FASTQ:
                        with cls._reader_scope(src, fmt=resolved_fmt, **kwargs) as rdr:
                            for seq_b in rdr.iter_batches(batch_size=step):
                                yield Assemblies.from_seqs(seq_b, per_record=per_record, expand_twins=expand_twins)
                    case _:
                        raise ValueError(
                            f"BioIO.iter_batches(..., Assemblies) does not support format {resolved_fmt.name}."
                        )
                return

            allowed: dict[type[Any], tuple[BioFormat, ...]] = {
                Motifs: (BioFormat.MEME, BioFormat.TRANSFAC),
                PairwiseAlignments: (BioFormat.PAF,),
                Variants: (BioFormat.VCF,),
                HmmProfiles: (BioFormat.HMM,),
                PhyloTrees: (BioFormat.NEWICK,),
            }
            for target_cls, fmts in allowed.items():
                if as_type is target_cls or (isinstance(as_type, type) and issubclass(as_type, target_cls)):
                    if resolved_fmt not in fmts:
                        raise ValueError(
                            f"BioIO.iter_batches(..., {target_cls.__name__}) does not support format {resolved_fmt.name}."
                        )
                    with cls._reader_scope(src, fmt=resolved_fmt, **kwargs) as rdr:
                        yield from rdr.iter_batches(batch_size=step)
                    return
            raise TypeError(f"Unsupported BioIO.iter_batches target Batch type: {as_type!r}.")

    @classmethod
    def read_seqs(
        cls,
        source: Source,
        *,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
        uppercase: bool = True,
    ) -> Seqs:
        r"""Load `Seqs` (or `Reads` for FASTQ) from `FASTA`, `FASTQ`, `GENBANK`, `GFF` (`##FASTA`), or `GFA`."""
        if limit is not None and limit <= 0:
            return Seqs.empty()
        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            match resolved_fmt:
                case BioFormat.FASTA | BioFormat.FASTQ:
                    with cls._reader_scope(src, fmt=resolved_fmt, uppercase=uppercase) as rdr:
                        return rdr.load(limit=limit)
                case BioFormat.GENBANK | BioFormat.GFF:
                    with cls._reader_scope(src, fmt=resolved_fmt, uppercase=uppercase) as rdr:
                        return rdr.load(limit=limit).seqs
                case BioFormat.GFA:
                    with cls._reader_scope(src, fmt=BioFormat.GFA, uppercase=uppercase, expand_twins=False) as rdr:
                        graphs = rdr.load()
                    if len(graphs) == 0:
                        return Seqs.empty()
                    ctgs = graphs[0].contigs if len(graphs) == 1 else Seqs.concat(g.contigs for g in graphs)
                    return ctgs if limit is None else ctgs[:limit]
                case _:
                    raise ValueError(f"BioIO.read_seqs does not support format {resolved_fmt.name}.")

    @classmethod
    def read_annotated(
        cls,
        source: Source,
        *,
        seqs: Seqs | None = None,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
        uppercase: bool = True,
    ) -> AnnotatedSeqs:
        r"""Load `AnnotatedSeqs` from `GENBANK`, `GFF`, `FASTA`, or `FASTQ`."""
        if limit is not None and limit <= 0:
            return AnnotatedSeqs.empty()
        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            match resolved_fmt:
                case BioFormat.GENBANK:
                    with cls._reader_scope(src, fmt=BioFormat.GENBANK, uppercase=uppercase) as rdr:
                        return rdr.load(limit=limit)
                case BioFormat.GFF:
                    with cls._reader_scope(src, fmt=BioFormat.GFF, seqs=seqs, uppercase=uppercase) as rdr:
                        return rdr.load(limit=limit)
                case BioFormat.FASTA | BioFormat.FASTQ:
                    loaded_seqs = cls.read_seqs(src, fmt=resolved_fmt, limit=limit, uppercase=uppercase)
                    n = len(loaded_seqs)
                    if n == 0:
                        return AnnotatedSeqs.empty()
                    plain_seqs = Seqs(
                        ids=loaded_seqs.ids,
                        seqs=loaded_seqs.seqs,
                        offsets=loaded_seqs.offsets,
                        lengths=loaded_seqs.lengths,
                    )
                    zeros = np.zeros(n, dtype=np.int32)
                    return AnnotatedSeqs(
                        seqs=plain_seqs,
                        circular=np.zeros(n, dtype=np.bool_),
                        features=Features.empty(),
                        offsets=zeros,
                        lengths=zeros.copy(),
                    )
                case _:
                    raise ValueError(f"BioIO.read_annotated does not support format {resolved_fmt.name}.")

    @classmethod
    def read_features(
        cls,
        source: Source,
        *,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
    ) -> Features:
        r"""Load flat `Features` from `GFF`, `BED`, or `GENBANK`."""
        if limit is not None and limit <= 0:
            return Features.empty()
        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            match resolved_fmt:
                case BioFormat.GFF:
                    with cls._reader_scope(src, fmt=BioFormat.GFF) as rdr:
                        return cast(GffReader, rdr).load_features(limit=limit)
                case BioFormat.BED:
                    with cls._reader_scope(src, fmt=BioFormat.BED) as rdr:
                        return rdr.load(limit=limit)
                case BioFormat.GENBANK:
                    with cls._reader_scope(src, fmt=BioFormat.GENBANK) as rdr:
                        feats = rdr.load().features
                    return feats if limit is None else feats[:limit]
                case _:
                    raise ValueError(f"BioIO.read_features does not support format {resolved_fmt.name}.")

    @classmethod
    def read_motifs(
        cls,
        source: Source,
        *,
        fmt: BioFormat | str | None = None,
        pseudocount: float = 0.0,
        limit: int | None = None,
    ) -> Motifs:
        r"""Load `Motifs` from `MEME` or `TRANSFAC` files, streams, or byte buffers."""
        if limit is not None and limit <= 0:
            return Motifs.empty()
        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            match resolved_fmt:
                case BioFormat.MEME | BioFormat.TRANSFAC:
                    with cls._reader_scope(src, fmt=resolved_fmt, pseudocount=pseudocount) as rdr:
                        return rdr.load(limit=limit)
                case _:
                    raise ValueError(f"BioIO.read_motifs does not support format {resolved_fmt.name}.")

    @classmethod
    def read_alignments(
        cls,
        source: Source,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
    ) -> PairwiseAlignments:
        r"""Load `PairwiseAlignments` from `PAF` files, streams, or byte buffers."""
        if limit is not None and limit <= 0:
            return PairwiseAlignments.empty()
        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            match resolved_fmt:
                case BioFormat.PAF:
                    with cls._reader_scope(src, fmt=BioFormat.PAF, queries=queries, targets=targets) as rdr:
                        return rdr.load(limit=limit)
                case _:
                    raise ValueError(f"BioIO.read_alignments does not support format {resolved_fmt.name}.")

    @classmethod
    def read_variants(
        cls,
        source: Source,
        *,
        seqs: Seqs[Any] | None = None,
        pass_only: bool = False,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
    ) -> Variants:
        r"""Load `Variants` from `VCF` files, streams, or byte buffers."""
        if limit is not None and limit <= 0:
            return Variants.empty()
        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            match resolved_fmt:
                case BioFormat.VCF:
                    with cls._reader_scope(src, fmt=BioFormat.VCF, seqs=seqs, pass_only=pass_only) as rdr:
                        return rdr.load(limit=limit)
                case _:
                    raise ValueError(f"BioIO.read_variants does not support format {resolved_fmt.name}.")

    @classmethod
    def read_hmms(
        cls,
        source: Source,
        *,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
    ) -> HmmProfiles:
        r"""Load `HmmProfiles` from HMMER3 `.hmm` files, streams, or byte buffers."""
        if limit is not None and limit <= 0:
            return HmmProfiles.empty()
        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            match resolved_fmt:
                case BioFormat.HMM:
                    with cls._reader_scope(src, fmt=BioFormat.HMM) as rdr:
                        return rdr.load(limit=limit)
                case _:
                    raise ValueError(f"BioIO.read_hmms does not support format {resolved_fmt.name}.")

    @classmethod
    def read_assemblies(
        cls,
        source: Source,
        *,
        seqs: Seqs | None = None,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
        uppercase: bool = True,
        per_record: bool = False,
        expand_twins: bool = True,
    ) -> Assemblies:
        r"""Load `Assemblies` from `GFA`, `GENBANK`, `GFF` (`##FASTA`), `FASTA`, or `FASTQ`."""
        if limit is not None and limit <= 0:
            return Assemblies.empty()
        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            match resolved_fmt:
                case BioFormat.GFA:
                    with cls._reader_scope(
                        src, fmt=BioFormat.GFA, uppercase=uppercase, expand_twins=expand_twins
                    ) as rdr:
                        return rdr.load(limit=limit)
                case BioFormat.GENBANK | BioFormat.GFF:
                    ann = cls.read_annotated(src, seqs=seqs, fmt=resolved_fmt, limit=limit, uppercase=uppercase)
                    return Assemblies.from_annotated(ann, per_record=per_record, expand_twins=expand_twins)
                case BioFormat.FASTA | BioFormat.FASTQ:
                    loaded_seqs = cls.read_seqs(src, fmt=resolved_fmt, limit=limit, uppercase=uppercase)
                    return Assemblies.from_seqs(loaded_seqs, per_record=per_record, expand_twins=expand_twins)
                case _:
                    raise ValueError(f"BioIO.read_assemblies does not support format {resolved_fmt.name}.")

    @classmethod
    def read_trees(
        cls,
        source: Source,
        *,
        taxa: Sequence[bytes | str] | Types.BytesArray | None = None,
        fmt: BioFormat | str | None = None,
        limit: int | None = None,
    ) -> PhyloTrees:
        r"""Load `PhyloTrees` from `NEWICK` files, streams, or byte buffers."""
        if limit is not None and limit <= 0:
            return PhyloTrees.empty()
        with cls._borrow_reader(source, fmt=fmt) as (resolved_fmt, src, _):
            match resolved_fmt:
                case BioFormat.NEWICK:
                    with cls._reader_scope(src, fmt=BioFormat.NEWICK, taxa=taxa) as rdr:
                        return rdr.load(limit=limit)
                case _:
                    raise ValueError(f"BioIO.read_trees does not support format {resolved_fmt.name}.")

    @classmethod
    def _infer_write_format(
        cls,
        dest: Dest | None,
        data: Any,
        fmt: BioFormat | str | None = None,
    ) -> BioFormat:
        if fmt is not None:
            return BioFormat.resolve(fmt)
        if isinstance(dest, (str, Path)) and str(dest) != "-":
            if (by_path := BioFormat.from_path(dest)) is not None:
                return by_path
        probe = (
            data[0] if isinstance(data, Sequence) and not isinstance(data, (bytes, bytearray, str)) and data else data
        )
        if isinstance(probe, (Read, Reads)):
            return BioFormat.FASTQ
        if isinstance(probe, (Seq, Seqs)):
            return BioFormat.FASTA
        if isinstance(probe, (AnnotatedSeq, AnnotatedSeqs, Feature, Features)):
            return BioFormat.GFF
        if isinstance(probe, (Assembly, Assemblies)):
            return BioFormat.GFA
        if isinstance(probe, (Motif, Motifs)):
            return BioFormat.MEME
        if isinstance(probe, (HmmProfile, HmmProfiles)):
            return BioFormat.HMM
        if isinstance(probe, (PairwiseAlignment, PairwiseAlignments)):
            return BioFormat.PAF
        if isinstance(probe, (Variant, Variants)):
            return BioFormat.VCF
        if isinstance(probe, (PhyloTree, PhyloTrees)):
            return BioFormat.NEWICK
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
        r"""Serialize `data` (`Batch`, `View`, or iterable) to `dest` (`Path`, `'-'` for `stdout`, or `IO[bytes]`)."""
        resolved_fmt = cls._infer_write_format(dest, data, fmt)
        with cls.open_writer(dest, fmt=resolved_fmt, compression=compression, **kwargs) as writer:
            return writer.write(data)

    @classmethod
    def to_bytes(
        cls,
        data: Any,
        *,
        fmt: BioFormat | str | None = None,
        compression: str | None = None,
        **kwargs: Any,
    ) -> bytes:
        r"""Serialize `data` (`Batch`, `View`, or iterable) in-memory to `bytes` (with optional `.gz`/`.zst` compression)."""
        resolved_fmt = cls._infer_write_format(None, data, fmt)
        buf = BytesIO()
        cls.write(buf, data, fmt=resolved_fmt, compression=compression, **kwargs)
        return buf.getvalue()
