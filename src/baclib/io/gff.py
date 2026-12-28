r"""[GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) genomic annotation streaming readers and writers for `Features` and `AnnotatedSeqs`.

Generic Feature Format Version 3 (GFF3) is the standard 9-column tab-delimited annotation
format emitted by microbial genome annotators to store genes, CDSs, rRNAs, tRNAs, and
regulatory elements alongside optional `##FASTA`
([FASTA](https://en.wikipedia.org/wiki/FASTA_format)) replicon sequences.

Coordinate, strand & attribute conventions:
    - **1-based closed $\leftrightarrow$ 0-based half-open**: GFF3 columns 4-5 use **1-based
      closed** intervals $[s_1, e_1]$. [`GffReader`][baclib.io.gff.GffReader] converts every
      record into baclib's **0-based half-open** representation $[s_1 - 1, e_1)$, and
      [`GffWriter`][baclib.io.gff.GffWriter] converts back via $[s_0 + 1, e_0]$. Circular
      origin-wrapping intervals retain `end > seq_len`.
    - **Strand mapping**: GFF3 column 7 maps `+` $\to$ +1 (`Strand.FORWARD`), `-` $\to$ -1
      (`Strand.REVERSE`), and `.` or `?` $\to$ 0 (`Strand.UNSTRANDED`).
    - **URL percent-unescaping**: Column-9 `key=value` attributes (`ID`, `Parent`, `locus_tag`,
      `gene`, `product`, `Is_circular`) are split on `;` and comma-separated multi-values, with
      [RFC 3986](https://datatracker.ietf.org/doc/html/rfc3986) percent-escapes (`%3B`, `%3D`,
      `%2C`, `%25`) decoded into raw bytes on read and re-escaped on write.
    - **Multi-contig & circular metadata**: `##sequence-region` directives, `Is_circular=true`
      attributes on `region` features, and embedded `##FASTA` blocks are combined by
      [`GffReader.parse_bytes`][baclib.io.gff.GffReader.parse_bytes] into a multi-contig
      [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch.

Examples:
    Parse a circular replicon GFF3 with embedded `##FASTA`, verify 1-based to 0-based
    coordinate conversion and percent-unescaping, then round-trip with `GffWriter`:

    ```python
    from baclib.io.gff import GffReader, GffWriter

    gff = (
        b"##gff-version 3\n"
        b"##sequence-region NC_000913.3 1 20\n"
        b"NC_000913.3\tProdigal\tregion\t1\t20\t.\t+\t.\tID=ctg1;Is_circular=true\n"
        b"NC_000913.3\tProdigal\tCDS\t1\t18\t.\t+\t0\tID=b0001;gene=dnaA;product=DnaA%2C%20initiator\n"
        b"##FASTA\n"
        b">NC_000913.3\n"
        b"ATGCGTACGTAGCTAGCTAG\n"
    )
    ann = GffReader.parse_bytes(gff)
    assert len(ann) == 1 and bool(ann.circular[0])
    cds = ann[0].features[1]
    assert (int(cds.interval.start), int(cds.interval.end)) == (0, 18)
    assert cds.qualifiers.get(b"product") == b"DnaA, initiator"

    roundtrip = GffReader.parse_bytes(GffWriter.to_bytes(ann))
    assert len(roundtrip) == 1 and len(roundtrip.features) == 2
    ```
"""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, RawIOBase
from typing import IO, ClassVar, TypeIs

import numpy as np

from baclib._native.io import NativeIO
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.annotated import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.models import Feature, Features, Seqs


class GffReader(BaseReader[AnnotatedSeq, AnnotatedSeqs]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) reader producing multi-contig `AnnotatedSeqs` or flat `Features`.

    Supports two complementary access patterns:

    - **Contig-grouped genome loading** ([`parse_bytes`][baclib.io.gff.GffReader.parse_bytes],
      [`load`][baclib.io.base.BaseReader.load], and record iteration): Groups annotations by
      `seqid`, resolves circularity (`Is_circular=true`) and contig spans (`##sequence-region`),
      and joins sequences from an embedded `##FASTA` section or an externally supplied `seqs`
      batch into [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs].
    - **Flat streaming feature loading** ([`parse_features`][baclib.io.gff.GffReader.parse_features],
      [`iter_feature_batches`][baclib.io.gff.GffReader.iter_feature_batches],
      [`load_features`][baclib.io.gff.GffReader.load_features]): Streams 9-column rows directly
      into contig-agnostic [`Features`][baclib.seq.models.Features] batches, stopping at any
      `##FASTA` trailer.

    All coordinates are converted from 1-based closed [start, end] to baclib 0-based
    half-open [start - 1, end), and [RFC 3986](https://datatracker.ietf.org/doc/html/rfc3986)
    percent-escapes in column-9 attributes are decoded automatically.

    Examples:
        Parse flat features from a GFF3 snippet without an embedded `##FASTA` section:

        ```python
        from baclib.interval import Strand
        from baclib.io.gff import GffReader

        gff = (
            b"##gff-version 3\n"
            b"NC_000913.3\tPGAP\tCDS\t10\t99\t.\t-\t0\tID=b0002;locus_tag=b0002\n"
        )
        feats = GffReader.parse_features(gff)
        assert len(feats) == 1
        assert (int(feats.intervals.starts[0]), int(feats.intervals.ends[0])) == (9, 99)
        assert int(feats.intervals.strands[0]) == int(Strand.REVERSE)
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.GFF
    __slots__ = ("_seqs", "_uppercase", "_feat_buf", "_feat_eof", "_feat_stopped", "_feat_rem")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        seqs: Seqs | None = None,
        uppercase: bool = True,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) stream reader.

        Args:
            handle: Open binary stream yielding uncompressed GFF3 bytes.
            seqs: External [`Seqs`][baclib.seq.models.Seqs] batch paired by contig ID when the
                GFF3 file omits a `##FASTA` section (or to supply sequences ahead of `##FASTA`).
            uppercase: Normalize embedded `##FASTA` nucleotide sequences to uppercase.
            chunk_size: Read buffer size in bytes for incremental streaming chunks.
        """
        self._seqs = seqs
        self._uppercase = bool(uppercase)
        self._feat_buf = bytearray()
        self._feat_eof = False
        self._feat_stopped = False
        self._feat_rem: Features | None = None
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) header or 9-column syntax.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when `peek` starts with `b"##gff-version"` or `b"#!gff"` or its first
            non-comment data row has 9 tab-separated columns with integer coordinates and a
            valid strand.
        """
        s = peek.lstrip(b" \t\r\n")
        if s.startswith((b"##gff-version", b"#!gff")):
            return True
        for raw_ln in s.splitlines()[:32]:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith(b"##FASTA"):
                return False
            if ln.startswith(b"#"):
                continue
            cols = ln.split(b"\t")
            return len(cols) == 9 and cols[3].isdigit() and cols[4].isdigit() and cols[6] in (b"+", b"-", b".", b"?")
        return False

    @classmethod
    def parse_features(cls, raw: Buffer, *, limit: int | None = None) -> Features:
        r"""Parse an in-memory [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) byte buffer into a flat contig-agnostic `Features` batch.

        Converts 1-based closed [start, end] coordinates to 0-based half-open [start - 1, end),
        decodes URL percent-escaped column-9 attributes, and stops if a `##FASTA` directive is
        reached.

        Args:
            raw: Uncompressed GFF3 byte buffer.
            limit: Maximum number of feature rows to parse (`None` parses all rows).

        Returns:
            Contiguous [`Features`][baclib.seq.models.Features] batch (empty when `raw` has no
            feature rows or `limit <= 0`).

        Examples:
            Load the first feature row from a multi-feature GFF3 buffer:

            ```python
            from baclib.io.gff import GffReader

            gff = (
                b"##gff-version 3\n"
                b"ctg1\t.\tCDS\t1\t30\t.\t+\t0\tID=cds1;gene=dnaA\n"
                b"ctg1\t.\tCDS\t40\t90\t.\t-\t0\tID=cds2;gene=recA\n"
            )
            feats = GffReader.parse_features(gff, limit=1)
            assert len(feats) == 1
            assert feats[0].qualifiers.get(b"gene") == b"dnaA"
            ```
        """
        if limit is not None and limit <= 0:
            return Features.empty()
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(mv, dtype=np.uint8)
        if len(u8) == 0:
            return Features.empty()
        unpacked = NativeIO.gff_parse_features(u8, int(limit) if limit is not None else 0)
        return Features.from_unpacked(unpacked)

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        seqs: Seqs | None = None,
        uppercase: bool = True,
        limit: int | None = None,
    ) -> AnnotatedSeqs:
        r"""Parse multi-contig [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) bytes into an `AnnotatedSeqs` batch.

        Groups feature rows by `seqid`, reads `##sequence-region` bounds and `Is_circular=true`
        flags, and associates nucleotide sequences from an embedded `##FASTA` section or the
        `seqs` argument.

        Args:
            raw: Uncompressed GFF3 byte buffer (with or without a trailing `##FASTA` block).
            seqs: External [`Seqs`][baclib.seq.models.Seqs] batch matched by contig ID.
            uppercase: Normalize embedded `##FASTA` sequences to uppercase.
            limit: Maximum number of annotated contigs to return (`None` returns all contigs).

        Returns:
            Multi-contig [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch with 0-based
            half-open feature intervals.

        Examples:
            Pair a sequence-free GFF3 file with an external `Seqs` batch:

            ```python
            from baclib.io.gff import GffReader
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts([b"ctg1"], [b"ATGCGTACGTAGCTAGCTAG"])
            gff = b"##gff-version 3\nctg1\t.\tCDS\t4\t15\t.\t+\t0\tID=b0001\n"
            ann = GffReader.parse_bytes(gff, seqs=seqs)
            assert len(ann) == 1
            assert ann[0].seq.seq.tobytes() == b"ATGCGTACGTAGCTAGCTAG"
            assert (int(ann.features.intervals.starts[0]), int(ann.features.intervals.ends[0])) == (3, 15)
            ```
        """
        if limit is not None and limit <= 0:
            return AnnotatedSeqs.empty()
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(mv, dtype=np.uint8)
        if len(u8) == 0 and (seqs is None or len(seqs) == 0):
            return AnnotatedSeqs.empty()
        unpacked = NativeIO.gff_parse_annotated(u8, seqs, bool(uppercase))
        ann = AnnotatedSeqs.from_unpacked(unpacked)
        return ann if limit is None else ann[:limit]

    def _pull_feature_chunk(self) -> Features | None:
        if self._feat_rem is not None and len(self._feat_rem) > 0:
            out = self._feat_rem
            self._feat_rem = None
            return out
        buf = self._feat_buf
        while not self._feat_stopped:
            if not self._feat_eof:
                chunk = self._handle.read(self._chunk_size)
                if not chunk:
                    self._feat_eof = True
                else:
                    buf.extend(chunk)
            if not buf:
                return None
            if self._feat_eof:
                block = bytes(buf)
                buf.clear()
                self._feat_stopped = True
            else:
                nl = buf.rfind(b"\n")
                if nl < 0:
                    continue
                block = bytes(buf[: nl + 1])
                del buf[: nl + 1]

            if block.lstrip(b" \t\r\n").startswith(b"##FASTA"):
                self._feat_stopped = True
                return None
            if (fa_pos := block.find(b"\n##FASTA")) >= 0:
                block = block[:fa_pos]
                self._feat_stopped = True

            batch = self.parse_features(block)
            if len(batch) > 0:
                return batch
        return None

    def _set_feat_rem(self, rem: Features | None) -> None:
        self._feat_rem = rem

    def iter_feature_batches(self, batch_size: int | None = 4096) -> Iterator[Features]:
        r"""Stream flat contig-agnostic [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) `Features` batches of up to `batch_size` rows.

        Reads the stream incrementally without materializing an entire multi-contig genome in
        memory, halting cleanly at any `##FASTA` section boundary.

        Args:
            batch_size: Maximum number of feature rows yielded per batch (at least 1), or `None`
                to yield parsed chunk batches directly.

        Yields:
            Contiguous [`Features`][baclib.seq.models.Features] batches.

        Raises:
            ValueError: If `batch_size` is provided and less than 1.

        Examples:
            Stream feature rows in batches of 1 from a GFF3 buffer:

            ```python
            from baclib.io.gff import GffReader

            gff = (
                b"##gff-version 3\n"
                b"ctg1\t.\tCDS\t1\t12\t.\t+\t0\tID=f1\n"
                b"ctg1\t.\tCDS\t15\t27\t.\t-\t0\tID=f2\n"
            )
            with GffReader.from_bytes(gff) as reader:
                chunks = list(reader.iter_feature_batches(batch_size=1))
            assert [len(c) for c in chunks] == [1, 1]
            ```
        """
        if batch_size is None:
            while (batch := self._pull_feature_chunk()) is not None:
                yield batch
            return
        yield from self._iter_rechunked(self._pull_feature_chunk, batch_size, Features.concat, self._set_feat_rem)

    def load_features(self, limit: int | None = None) -> Features:
        r"""Load flat contig-agnostic [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) features into a single `Features` batch.

        Args:
            limit: Maximum number of feature rows to load (`None` loads all remaining feature
                rows before EOF or `##FASTA`).

        Returns:
            Contiguous [`Features`][baclib.seq.models.Features] batch.
        """
        if limit is not None and limit <= 0:
            return Features.empty()
        if (
            limit is None
            and not self._feat_eof
            and not self._feat_stopped
            and not self._feat_buf
            and self._feat_rem is None
            and not self._stream_started
        ):
            self._feat_eof = True
            self._feat_stopped = True
            return self.parse_features(self._read_all_bytes())
        if limit is not None:
            return next(self.iter_feature_batches(int(limit)), Features.empty())
        parts = list(self.iter_feature_batches(batch_size=None))
        if not parts:
            return Features.empty()
        return parts[0] if len(parts) == 1 else Features.concat(parts)

    def _parse_raw_bytes(self, raw: Buffer, *, limit: int | None = None) -> AnnotatedSeqs:
        return self.parse_bytes(raw, seqs=self._seqs, uppercase=self._uppercase, limit=limit)


class GffWriter(BaseWriter[AnnotatedSeq | Feature, AnnotatedSeqs | Features]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated binary [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) stream writer for `AnnotatedSeqs` and `Features`.

    Converts baclib 0-based half-open intervals [start, end) back into standard GFF3
    1-based closed [start + 1, end] coordinates, encodes strands as `+`/`-`/`.`, and
    percent-escapes reserved column-9 characters (`;`, `=`, `,`, `%`).

    Accepts both multi-contig [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] (optionally
    emitting `##gff-version 3`, `##sequence-region`, circular `region` landmarks, and a
    single deferred `##FASTA` trailer on [`close`][baclib.io.gff.GffWriter.close]) and flat
    [`Features`][baclib.seq.models.Features] batches.

    Examples:
        Serialize a flat `Features` batch with explicit `seqid` and `source`:

        ```python
        from baclib.interval import Interval, Strand
        from baclib.io.gff import GffReader, GffWriter
        from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers

        feats = Features.from_list(
            [Feature(FeatureKey.CDS, Interval(0, 18, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"b0001"}))]
        )
        raw = GffWriter.to_bytes(feats, seqid=b"NC_000913.3", source=b"baclib")
        assert b"##gff-version 3\n" in raw
        assert b"NC_000913.3\tbaclib\tCDS\t1\t18\t.\t+\t" in raw
        assert len(GffReader.parse_features(raw)) == 1
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.GFF

    __slots__ = (
        "_seqid",
        "_source",
        "_with_header",
        "_include_fasta",
        "_emit_region_features",
        "_score",
        "_phase",
        "_deferred_fasta",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        seqid: bytes | str = b"contig_1",
        source: bytes | str = b".",
        *,
        header: bool = True,
        include_fasta: bool = True,
        emit_region_features: bool = False,
        score: bytes | str | float | None = None,
        phase: bytes | str | int | None = None,
    ) -> None:
        r"""Initialize the stateful [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) stream writer.

        Args:
            handle: Open writable binary stream for formatted GFF3 output.
            seqid: Fallback column-1 sequence identifier used when writing flat
                [`Features`][baclib.seq.models.Features] (ignored for
                [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs], which carry per-contig IDs).
            source: Column-2 annotation source token (for example, `b"baclib"` or `b"."`).
            header: Emit `b"##gff-version 3\n"` once before the first record.
            include_fasta: Defer contig sequences and append a single `##FASTA` trailer on
                `close()` when writing `AnnotatedSeq` or `AnnotatedSeqs`.
            emit_region_features: Emit explicit `region` feature rows for every contig
                (circular contigs always emit `Is_circular=true` metadata).
            score: Column-6 score override for flat `Features` writes (floats are formatted to
                two decimals; `None` uses qualifier or `.` defaults).
            phase: Column-8 CDS frame phase override (0, 1, or 2; `None` infers or uses `.`).
        """
        super().__init__(handle)
        self._seqid = self._norm_bytes(seqid) or b"contig_1"
        self._source = self._norm_bytes(source) or b"."
        self._with_header = bool(header)
        self._include_fasta = bool(include_fasta)
        self._emit_region_features = bool(emit_region_features)
        self._score = score
        self._phase = phase
        self._deferred_fasta: list[Buffer] = []

    @property
    def header(self) -> bool:
        r"""Whether `b"##gff-version 3\n"` is emitted once before the first record."""
        return self._with_header

    def _header(self) -> bytes:
        return b"##gff-version 3\n" if self._with_header else b""

    def _is_batch(self, data: object) -> TypeIs[AnnotatedSeqs | Features]:
        return isinstance(data, (AnnotatedSeqs, Features))

    def _is_scalar(self, data: object) -> TypeIs[AnnotatedSeq | Feature]:
        return isinstance(data, (AnnotatedSeq, Feature))

    def _resolve_overrides(self) -> tuple[bytes | None, bytes | None]:
        match self._score:
            case None:
                sc_b = None
            case int() | float() as sc:
                sc_b = f"{sc:.2f}".encode("ascii")
            case sc:
                sc_b = self._norm_bytes(sc)

        match self._phase:
            case None:
                ph_b = None
            case int() as ph:
                ph_b = b"%d" % ph
            case ph:
                ph_b = self._norm_bytes(ph)
        return sc_b, ph_b

    def _format_features_buffer(self, batch: Features) -> Buffer:
        if len(batch) == 0:
            return b""
        sc_b, ph_b = self._resolve_overrides()
        return NativeIO.gff_format_features(self._seqid, self._source, sc_b, ph_b, batch, as_buffer=True)

    def _format_batch_buffer(self, batch: AnnotatedSeqs | Features) -> Buffer:
        if isinstance(batch, Features):
            return self._format_features_buffer(batch)
        return NativeIO.gff_format_annotated(
            batch,
            self._source,
            False,
            False,
            self._emit_region_features,
            as_buffer=True,
        )

    def _defer_fasta(self, seqs: Seqs) -> None:
        n_s = len(seqs)
        if n_s == 0 or seqs.total_elements == 0:
            return
        stride = max(int(seqs.ids.dtype.itemsize), 1)
        ids_u8 = np.ascontiguousarray(seqs.ids).view(np.uint8).reshape(n_s, stride)
        fa_buf = NativeIO.fasta_format_batch(
            ids_u8,
            n_s,
            stride,
            seqs.seqs,
            seqs.offsets,
            seqs.lengths,
            False,
            0,
            as_buffer=True,
        )
        if memoryview(fa_buf).nbytes > 0:
            self._deferred_fasta.append(fa_buf)

    def _write_features_batch(self, batch: Features) -> int:
        written = self._emit_header()
        written += self._write_raw_buf(self._format_features_buffer(batch))
        return written

    def write_annotated(
        self,
        data: AnnotatedSeq | AnnotatedSeqs,
        *,
        include_fasta: bool | None = None,
        emit_region_features: bool | None = None,
    ) -> int:
        r"""Write an `AnnotatedSeq` or `AnnotatedSeqs` batch to the underlying [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) stream.

        Feature rows are written immediately without emitting `##FASTA` mid-file; when
        `include_fasta` is enabled, contig sequences are deferred and appended once under a
        single `##FASTA` header on [`close`][baclib.io.gff.GffWriter.close].

        Args:
            data: Single [`AnnotatedSeq`][baclib.seq.annotated.AnnotatedSeq] or multi-contig
                [`AnnotatedSeqs`][baclib.seq.annotated.AnnotatedSeqs] batch to serialize.
            include_fasta: Per-call override for deferring contig sequences into the final
                `##FASTA` section (`None` inherits the writer setting).
            emit_region_features: Per-call override for emitting per-contig `region` rows
                (`None` inherits the writer setting).

        Returns:
            Number of feature/header bytes written to the underlying binary stream in this call.

        Examples:
            Write an `AnnotatedSeqs` batch into an in-memory buffer without `##FASTA`:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.io.gff import GffWriter
            from baclib.seq.annotated import AnnotatedSeq
            from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

            seq = Seqs.from_parts([b"ctg1"], [b"ATGCGTACGTAGCTAGCTAG"])[0]
            feat = Feature(FeatureKey.CDS, Interval(0, 18, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"f1"}))
            ann = AnnotatedSeq(seq, Features.from_list([feat]), is_circular=False)
            writer = GffWriter.from_bytes()
            n_bytes = writer.write_annotated(ann, include_fasta=False)
            assert n_bytes > 0 and b"##FASTA" not in writer.getvalue()
            ```
        """
        ann = data.to_batch() if isinstance(data, AnnotatedSeq) else data
        inc_hdr = self._with_header and not self._wrote_header
        self._wrote_header = True
        inc_fa = self._include_fasta if include_fasta is None else bool(include_fasta)
        emit_reg = self._emit_region_features if emit_region_features is None else bool(emit_region_features)
        payload = NativeIO.gff_format_annotated(
            ann,
            self._source,
            inc_hdr,
            False,
            emit_reg,
            as_buffer=True,
        )
        written = self._write_raw_buf(payload)
        if inc_fa:
            self._defer_fasta(ann.seqs)
        return written

    def _write_batch(self, batch: AnnotatedSeqs | Features) -> int:
        if isinstance(batch, Features):
            return self._write_features_batch(batch)
        return self.write_annotated(batch)

    def _write_scalar(self, item: AnnotatedSeq | Feature) -> int:
        return self._write_batch(item.to_batch())

    def close(self) -> None:
        r"""Emit any deferred `##FASTA` sequences once, then flush or close the underlying stream."""
        if not self.closed and self._deferred_fasta:
            blocks = self._deferred_fasta
            self._deferred_fasta = []
            self._write_raw_buf(b"##FASTA\n")
            for blk in blocks:
                self._write_raw_buf(blk)
        super().close()
