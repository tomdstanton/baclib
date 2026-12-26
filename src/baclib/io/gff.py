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
      [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch.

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

    roundtrip = GffReader.parse_bytes(GffWriter.to_annotated_bytes(ann))
    assert len(roundtrip) == 1 and len(roundtrip.features) == 2
    ```
"""

from collections.abc import Buffer, Iterable, Iterator
from io import BufferedIOBase, RawIOBase
from typing import IO, ClassVar, cast

import numpy as np

from baclib._native.io import NativeIO
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.genome import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.models import Feature, Features, Seqs


class _BaseGff:
    r"""Shared [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) format tag for `GffReader` and `GffWriter`."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.GFF
    __slots__ = ()


class GffReader(_BaseGff, BaseReader[AnnotatedSeq, AnnotatedSeqs]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) reader producing multi-contig `AnnotatedSeqs` or flat `Features`.

    Supports two complementary access patterns:

    - **Contig-grouped genome loading** ([`parse_bytes`][baclib.io.gff.GffReader.parse_bytes],
      [`load`][baclib.io.gff.GffReader.load], and record iteration): Groups annotations by
      `seqid`, resolves circularity (`Is_circular=true`) and contig spans (`##sequence-region`),
      and joins sequences from an embedded `##FASTA` section or an externally supplied `seqs`
      batch into [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs].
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
        return Features._from_unpacked(unpacked)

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
            Multi-contig [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch with 0-based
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
        ann = AnnotatedSeqs._from_unpacked(unpacked)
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

    def iter_feature_batches(self, batch_size: int = 4096) -> Iterator[Features]:
        r"""Stream flat contig-agnostic [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) `Features` batches of up to `batch_size` rows.

        Reads the stream incrementally without materializing an entire multi-contig genome in
        memory, halting cleanly at any `##FASTA` section boundary.

        Args:
            batch_size: Maximum number of feature rows yielded per batch (must be at least 1).

        Yields:
            Contiguous [`Features`][baclib.seq.models.Features] batches of up to `batch_size`
            records each.

        Raises:
            ValueError: If `batch_size < 1`.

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
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        target = int(batch_size)
        acc: list[Features] = []
        acc_n = 0
        while (batch := self._pull_feature_chunk()) is not None:
            pos = 0
            n_b = len(batch)
            while pos < n_b:
                need = target - acc_n
                take = min(need, n_b - pos)
                sub = batch if (pos == 0 and take == n_b) else batch[pos : pos + take]
                pos += take
                if acc_n == 0 and take == target:
                    if pos < n_b:
                        self._feat_rem = batch[pos:]
                    yield sub
                    if self._feat_rem is not None:
                        batch = self._feat_rem
                        self._feat_rem = None
                        pos, n_b = 0, len(batch)
                    continue
                acc.append(sub)
                acc_n += take
                if acc_n == target:
                    out = acc[0] if len(acc) == 1 else Features.concat(acc)
                    acc.clear()
                    acc_n = 0
                    if pos < n_b:
                        self._feat_rem = batch[pos:]
                    yield out
                    if self._feat_rem is not None:
                        batch = self._feat_rem
                        self._feat_rem = None
                        pos, n_b = 0, len(batch)
        if acc:
            yield acc[0] if len(acc) == 1 else Features.concat(acc)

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
        parts = list(self.iter_feature_batches())
        if not parts:
            return Features.empty()
        return parts[0] if len(parts) == 1 else Features.concat(parts)

    def _iter_records(self) -> Iterator[AnnotatedSeq]:
        r"""Yield per-contig `AnnotatedSeq` records parsed from the [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) stream."""
        yield from self.parse_bytes(self._read_all_bytes(), seqs=self._seqs, uppercase=self._uppercase)

    def load(self, limit: int | None = None) -> AnnotatedSeqs:
        r"""Load the [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) stream into a multi-contig `AnnotatedSeqs` batch.

        Args:
            limit: Maximum number of annotated contigs to load (`None` loads all contigs).

        Returns:
            Contiguous [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch.
        """
        if limit is not None and limit <= 0:
            return AnnotatedSeqs.empty()
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes(), seqs=self._seqs, uppercase=self._uppercase)
        return super().load(limit=limit)


class GffWriter(_BaseGff, BaseWriter[AnnotatedSeq, AnnotatedSeqs]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated binary [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) stream writer for `AnnotatedSeqs` and `Features`.

    Converts baclib 0-based half-open intervals [start, end) back into standard GFF3
    1-based closed [start + 1, end] coordinates, encodes strands as `+`/`-`/`.`, and
    percent-escapes reserved column-9 characters (`;`, `=`, `,`, `%`).

    Accepts both multi-contig [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] (optionally
    emitting `##gff-version 3`, `##sequence-region`, circular `region` landmarks, and a
    `##FASTA` trailer) and flat [`Features`][baclib.seq.models.Features] batches.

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

    type Writable = (
        AnnotatedSeq | AnnotatedSeqs | Feature | Features | Iterable[AnnotatedSeq | AnnotatedSeqs | Feature | Features]
    )

    __slots__ = (
        "_seqid",
        "_source",
        "_include_header",
        "_include_fasta",
        "_emit_region_features",
        "_score",
        "_phase",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        seqid: bytes | str = b"contig_1",
        source: bytes | str = b".",
        *,
        include_header: bool = True,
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
                [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs], which carry per-contig IDs).
            source: Column-2 annotation source token (for example, `b"baclib"` or `b"."`).
            include_header: Emit `b"##gff-version 3\n"` once before the first record.
            include_fasta: Append a `##FASTA` block containing contig sequences when writing
                `AnnotatedSeq` or `AnnotatedSeqs`.
            emit_region_features: Emit explicit `region` feature rows for every contig
                (circular contigs always emit `Is_circular=true` metadata).
            score: Column-6 score override for flat `Features` writes (floats are formatted to
                two decimals; `None` uses qualifier or `.` defaults).
            phase: Column-8 CDS frame phase override (0, 1, or 2; `None` infers or uses `.`).
        """
        super().__init__(handle)
        self._seqid = self._norm_bytes(seqid) or b"contig_1"
        self._source = self._norm_bytes(source) or b"."
        self._include_header = bool(include_header)
        self._include_fasta = bool(include_fasta)
        self._emit_region_features = bool(emit_region_features)
        self._score = score
        self._phase = phase

    def _header(self) -> bytes:
        return b"##gff-version 3\n" if self._include_header else b""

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

    def _format_batch_buffer(self, batch: AnnotatedSeqs) -> Buffer:
        return NativeIO.gff_format_annotated(
            batch,
            self._source,
            False,
            self._include_fasta,
            self._emit_region_features,
            as_buffer=True,
        )

    def _format_batch(self, batch: AnnotatedSeqs) -> bytes:
        out = NativeIO.gff_format_annotated(
            batch,
            self._source,
            False,
            self._include_fasta,
            self._emit_region_features,
            as_buffer=False,
        )
        return out if isinstance(out, bytes) else bytes(out)

    def _format_scalar(self, item: AnnotatedSeq) -> bytes:
        return self._format_batch(item.to_batch())

    def _write_features_batch(self, batch: Features) -> int:
        written = 0
        if not self._wrote_header:
            self._wrote_header = True
            if hdr := self._header():
                written += self._handle.write(hdr)
        payload = self._format_features_buffer(batch)
        if memoryview(payload).nbytes > 0:
            written += self._handle.write(payload)
        return written

    def write_annotated(
        self,
        data: AnnotatedSeq | AnnotatedSeqs,
        *,
        include_fasta: bool | None = None,
        emit_region_features: bool | None = None,
    ) -> int:
        r"""Write an `AnnotatedSeq` or `AnnotatedSeqs` batch to the underlying [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) stream.

        Args:
            data: Single [`AnnotatedSeq`][baclib.seq.genome.AnnotatedSeq] or multi-contig
                [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch to serialize.
            include_fasta: Per-call override for appending the `##FASTA` sequence section
                (`None` inherits the writer setting).
            emit_region_features: Per-call override for emitting per-contig `region` rows
                (`None` inherits the writer setting).

        Returns:
            Number of bytes written to the underlying binary stream.

        Examples:
            Write an `AnnotatedSeqs` batch into an in-memory buffer without `##FASTA`:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.io.gff import GffWriter
            from baclib.seq.genome import AnnotatedSeq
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
        inc_hdr = self._include_header and not self._wrote_header
        self._wrote_header = True
        inc_fa = self._include_fasta if include_fasta is None else bool(include_fasta)
        emit_reg = self._emit_region_features if emit_region_features is None else bool(emit_region_features)
        payload = NativeIO.gff_format_annotated(
            ann,
            self._source,
            inc_hdr,
            inc_fa,
            emit_reg,
            as_buffer=True,
        )
        return self._handle.write(payload) if memoryview(payload).nbytes > 0 else 0

    def write(self, data: Writable) -> int:
        r"""Write annotated contigs or flat features to the [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) stream.

        Args:
            data: Annotated contigs, flat features, or an iterable of them.

        Returns:
            Number of bytes written to the underlying binary stream.
        """
        if isinstance(data, (AnnotatedSeq, AnnotatedSeqs)):
            return self.write_annotated(data)
        if isinstance(data, Features):
            return self._write_features_batch(data)
        if isinstance(data, Feature):
            return self._write_features_batch(data.to_batch())
        it = iter(data)
        first = next(it, None)
        if first is None:
            if not self._wrote_header:
                self._wrote_header = True
                if hdr := self._header():
                    return self._handle.write(hdr)
            return 0
        if isinstance(first, Features):
            total = self._write_features_batch(first)
            for chunk in it:
                total += self.write(chunk)
            return total
        if isinstance(first, AnnotatedSeqs):
            if not self._include_fasta:
                total = self.write_annotated(first)
                for chunk in it:
                    total += self.write(chunk)
                return total
            batches = [first, *(cast(AnnotatedSeqs, c) for c in it)]
            return self.write_annotated(AnnotatedSeqs.concat(batches))
        items = [first, *it]
        if isinstance(first, AnnotatedSeq):
            return self.write_annotated(AnnotatedSeqs.from_list(cast(list[AnnotatedSeq], items)))
        return self._write_features_batch(Features.from_list(cast(list[Feature], items)))

    @classmethod
    def to_annotated_bytes(
        cls,
        data: AnnotatedSeq | AnnotatedSeqs,
        *,
        source: bytes | str = b".",
        include_header: bool = True,
        include_fasta: bool = True,
        emit_region_features: bool = False,
    ) -> bytes:
        r"""Format an `AnnotatedSeq` or `AnnotatedSeqs` batch directly into [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) bytes.

        Args:
            data: Single [`AnnotatedSeq`][baclib.seq.genome.AnnotatedSeq] or
                [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch.
            source: Column-2 annotation source token.
            include_header: Prepend `b"##gff-version 3\n"`.
            include_fasta: Append a `##FASTA` block with replicon sequences.
            emit_region_features: Emit `region` landmark rows for every contig.

        Returns:
            Encoded GFF3 payload.

        Examples:
            Format a circular annotated replicon into GFF3 bytes:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.io.gff import GffReader, GffWriter
            from baclib.seq.genome import AnnotatedSeq
            from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs

            seq = Seqs.from_parts([b"NC_000913.3"], [b"ATGCGTACGTAGCTAGCTAG"])[0]
            feat = Feature(FeatureKey.CDS, Interval(0, 18, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"dnaA"}))
            ann = AnnotatedSeq(seq, Features.from_list([feat]), is_circular=True)
            raw = GffWriter.to_annotated_bytes(ann, source=b"baclib")
            rt = GffReader.parse_bytes(raw)
            assert bool(rt.circular[0]) and rt[0].features[0].qualifiers.get(b"gene") == b"dnaA"
            ```
        """
        ann = data.to_batch() if isinstance(data, AnnotatedSeq) else data
        src_b = cls._norm_bytes(source) or b"."
        out = NativeIO.gff_format_annotated(
            ann,
            src_b,
            bool(include_header),
            bool(include_fasta),
            bool(emit_region_features),
            as_buffer=False,
        )
        return out if isinstance(out, bytes) else bytes(out)
