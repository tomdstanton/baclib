r"""Read-only [INSDC](https://www.insdc.org/) [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) (`.gb`, `.gbk`, `.gbff`) flat-file reader for `AnnotatedSeqs`.

GenBank flat files are the primary archival format distributed by INSDC databases (NCBI
GenBank, [ENA](https://www.ebi.ac.uk/ena/), [DDBJ](https://www.ddbj.nig.ac.jp/)) for complete
microbial chromosomes, plasmids, and annotated assemblies, combining header metadata (`LOCUS`,
`ACCESSION`, `VERSION`, `ORGANISM`), structured `FEATURES` location/qualifier tables, and
`ORIGIN` nucleotide sequences in `//`-delimited records.

Coordinate & format notes:
    - **1-based closed $\to$ 0-based half-open**: Feature locations `a..b` convert into
      baclib 0-based half-open intervals $[a - 1, b)$ (single-base `a` $\to$ $[a - 1, a)$).
    - **Strand & compound locations**: `complement(...)` maps to
      [`Strand.REVERSE`][baclib.interval.Strand] (-1), while uncomplemented locations use
      [`Strand.FORWARD`][baclib.interval.Strand] (+1). Collinear `join(...)` / `order(...)`
      expressions and circular origin-wrapping features (for example, `join(16..20,1..4)` on a
      20 bp circular replicon) are represented directly as `Interval(start, seq_len + wrap_end)`
      ([15, 24)).
    - **Topology & record scope**: `LOCUS` circular vs. linear topology is preserved in
      `AnnotatedSeqs.circular`. Only nucleotide records are supported; protein (aa) GenPept
      records raise `ValueError`.
    - **Read-only format**: baclib provides [`GenBankReader`][baclib.io.genbank.GenBankReader]
      for ingestion; use [`GffWriter`][baclib.io.gff.GffWriter] to export annotated replicons
      with embedded sequences.

Examples:
    Parse a circular microbial replicon containing forward, reverse-strand, and
    origin-wrapping CDS features:

    ```python
    from baclib.interval import Strand
    from baclib.io.genbank import GenBankReader

    gbk = (
        b"LOCUS       NC_000913               20 bp    DNA     circular BCT 01-JAN-2026\n"
        b"VERSION     NC_000913.3\n"
        b"FEATURES             Location/Qualifiers\n"
        b"     CDS             1..9\n"
        b'                     /gene="dnaA"\n'
        b'                     /locus_tag="b0001"\n'
        b"     CDS             complement(10..15)\n"
        b'                     /gene="recA"\n'
        b"     CDS             join(16..20,1..4)\n"
        b'                     /gene="cirA"\n'
        b"ORIGIN\n"
        b"        1 atgcgtacgt agctagctag\n"
        b"//\n"
    )
    ann = GenBankReader.parse_bytes(gbk)
    assert len(ann) == 1 and bool(ann.circular[0])
    assert ann[0].seq.id == b"NC_000913.3"
    assert ann[0].seq.seq.tobytes() == b"ATGCGTACGTAGCTAGCTAG"
    ivs = ann[0].features.intervals
    assert (int(ivs.starts[0]), int(ivs.ends[0]), int(ivs.strands[0])) == (0, 9, int(Strand.FORWARD))
    assert (int(ivs.starts[1]), int(ivs.ends[1]), int(ivs.strands[1])) == (9, 15, int(Strand.REVERSE))
    assert (int(ivs.starts[2]), int(ivs.ends[2])) == (15, 24)
    ```
"""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, RawIOBase
from typing import IO, ClassVar

import numpy as np

from baclib._native.io import NativeIO
from baclib.io.base import BaseReader, BioFormat
from baclib.seq.genome import AnnotatedSeq, AnnotatedSeqs


class GenBankReader(BaseReader[AnnotatedSeq, AnnotatedSeqs]):
    r"""Read-only nucleotide [INSDC](https://www.insdc.org/) [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) stream iterator and 1-pass [Rust](https://www.rust-lang.org/) `AnnotatedSeqs` loader.

    Implements a subset of the INSDC GenBank flat-file specification in Rust:

    - **Multi-record streaming**: Delimited by column-0 `//` terminators with transparent
      `.gz`/`.bz2`/`.xz`/`.zst` decompression via [`BaseReader`][baclib.io.base.BaseReader].
    - **Header & topology parsing**: Tokenized `LOCUS` (`circular` vs. `linear`; rejects
      protein (aa) GenPept records with `ValueError`), identifier priority
      (`VERSION` $\to$ `ACCESSION` $\to$ `LOCUS`), and `ORGANISM` / taxonomy lineage /
      `PUBMED` / [BioSample](https://www.ncbi.nlm.nih.gov/biosample/) promotion onto
      `FeatureKey.SOURCE` qualifiers.
    - **Locations**: 1-based closed `a..b` converted to 0-based half-open $[a - 1, b)$,
      single-base `a`, `complement(...)`, `<`/`>` partial boundary indicators, collinear
      `join(...)` / `order(...)`, and circular origin-wrapping `join(...)` encoded as
      `Interval(start, seq_len + wrap_end)`.
    - **Qualifiers & `ORIGIN`**: Column-5/21 state machine (`""` quote unescaping, whitespace
      stripping on `/translation`, single-space prose continuation joining, and `b""` on bare
      flags such as `/pseudo`) plus [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
      `ORIGIN` digit/whitespace stripping and optional uppercase normalization.

    Note:
        GenBank I/O is intentionally read-only. To write annotated replicons to disk, serialize
        [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] with
        [`GffWriter`][baclib.io.gff.GffWriter].

    Examples:
        Stream `AnnotatedSeq` records from an in-memory multi-record GenBank payload:

        ```python
        from baclib.io.genbank import GenBankReader

        rec1 = (
            b"LOCUS       ctg1                     12 bp    DNA     linear BCT 01-JAN-2026\n"
            b"FEATURES             Location/Qualifiers\n"
            b"     CDS             1..12\n"
            b'                     /locus_tag="b0001"\n'
            b"ORIGIN\n"
            b"        1 atgcgtacgtag\n"
            b"//\n"
        )
        rec2 = (
            b"LOCUS       ctg2                     12 bp    DNA     circular BCT 01-JAN-2026\n"
            b"ORIGIN\n"
            b"        1 gctagctagcta\n"
            b"//\n"
        )
        with GenBankReader.from_bytes(rec1 + rec2) as reader:
            records = list(reader)
        assert [r.seq.id for r in records] == [b"ctg1", b"ctg2"]
        assert not records[0].is_circular and records[1].is_circular
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.GENBANK

    __slots__ = ("_uppercase",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        uppercase: bool = True,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful nucleotide [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) stream reader.

        Args:
            handle: Open binary stream yielding uncompressed [INSDC](https://www.insdc.org/)
                GenBank bytes.
            uppercase: Normalize `ORIGIN` nucleotide bases to uppercase ASCII.
            chunk_size: Read buffer size in bytes for streaming chunk reads.
        """
        self._uppercase = bool(uppercase)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match an [INSDC](https://www.insdc.org/) [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) `LOCUS` header.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when `peek` starts with `b"LOCUS "` or `b"LOCUS\t"` (after optional
            whitespace) or contains `b"\nLOCUS "` within its first 2048 bytes.
        """
        s = peek.lstrip(b" \t\r\n")
        return s.startswith((b"LOCUS ", b"LOCUS\t")) or b"\nLOCUS " in peek[:2048]

    @staticmethod
    def _find_record_end(buf: bytearray | bytes, search_from: int = 0) -> tuple[int, int]:
        r"""Locate the next column-0 `//` record terminator in `buf`, returning `(rec_end, next_pos)` or `(-1, -1)`."""
        pos = search_from
        while True:
            slash = buf.find(b"\n//", pos)
            if slash < 0:
                return -1, -1
            after = slash + 3
            nl = buf.find(b"\n", after)
            if nl < 0:
                return -1, -1
            if buf[after:nl].strip(b"\r ") == b"":
                return slash, nl + 1
            pos = after

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        uppercase: bool = True,
        limit: int | None = None,
    ) -> AnnotatedSeqs:
        r"""Parse an in-memory [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) byte buffer into a contiguous `AnnotatedSeqs` batch.

        Args:
            raw: Uncompressed [INSDC](https://www.insdc.org/) GenBank flat-file bytes containing
                one or more `//`-delimited nucleotide records.
            uppercase: Normalize `ORIGIN` nucleotide bases to uppercase.
            limit: Maximum number of GenBank records to parse (`None` parses all records).

        Returns:
            Contiguous [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch with 0-based
            half-open feature intervals.

        Raises:
            ValueError: If any record declares a protein (aa) `LOCUS` line.

        Examples:
            Parse a single nucleotide GenBank record and inspect its normalized sequence:

            ```python
            from baclib.io.genbank import GenBankReader

            gbk = (
                b"LOCUS       AB307_1                  10 bp    DNA     linear BCT 01-JAN-2026\n"
                b"ORIGIN\n"
                b"        1 atgcgtacgt\n"
                b"//\n"
            )
            batch = GenBankReader.parse_bytes(gbk)
            assert len(batch) == 1
            assert batch[0].seq.seq.tobytes() == b"ATGCGTACGT"
            ```
        """
        if limit is not None and limit <= 0:
            return AnnotatedSeqs.empty()
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(mv, dtype=np.uint8)
        if len(u8) == 0:
            return AnnotatedSeqs.empty()
        unpacked = NativeIO.genbank_parse(u8, bool(uppercase), int(limit) if limit is not None else 0)
        if unpacked[0] == 1:
            raise ValueError("GenBankReader supports nucleotide records only; got protein ('aa') LOCUS.")
        return AnnotatedSeqs._from_unpacked(unpacked)

    def _iter_records(self) -> Iterator[AnnotatedSeq]:
        r"""Stream `AnnotatedSeq` records across chunk boundaries in linear time."""
        buf = bytearray()
        scan_pos = 0
        while chunk := self._handle.read(self._chunk_size):
            buf.extend(chunk)
            while True:
                rec_end, next_pos = self._find_record_end(buf, scan_pos)
                if rec_end < 0:
                    scan_pos = max(0, len(buf) - 64)
                    break
                raw_rec = bytes(buf[:rec_end])
                del buf[:next_pos]
                scan_pos = 0
                batch = self.parse_bytes(raw_rec, uppercase=self._uppercase, limit=1)
                if len(batch) > 0:
                    yield batch[0]

        tail = bytes(buf).strip()
        if tail:
            batch = self.parse_bytes(tail, uppercase=self._uppercase, limit=1)
            if len(batch) > 0:
                yield batch[0]

    def load(self, limit: int | None = None) -> AnnotatedSeqs:
        r"""Load the [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) stream into a contiguous `AnnotatedSeqs` batch.

        Args:
            limit: Maximum number of GenBank records to load (`None` loads all remaining
                records in a single [Rust](https://www.rust-lang.org/) pass when unread).

        Returns:
            Contiguous [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] batch.

        Raises:
            ValueError: If any record declares a protein (aa) `LOCUS` line.
        """
        if limit is not None and limit <= 0:
            return AnnotatedSeqs.empty()
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes(), uppercase=self._uppercase)
        return super().load(limit=limit)
