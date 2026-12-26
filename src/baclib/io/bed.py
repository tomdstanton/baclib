r"""Browser Extensible Data ([BED](https://samtools.github.io/hts-specs/BEDv1.pdf)) streaming readers and writers for `Features` and `Intervals`.

BED is a compact tab-delimited interval format used in microbial genomics for genomic islands,
prophage coordinates, read-depth windows, repeat masks, and target capture regions.

Coordinate, strand & qualifier conventions:
    - **Native 0-based half-open intervals**: BED columns 2-3 (`chromStart`, `chromEnd`) use
      **0-based half-open** intervals [chromStart, chromEnd), matching baclib's
      [`Intervals`][baclib.interval.Intervals] directly with zero coordinate translation.
    - **Strand column (BED6+)**: Column 6 maps `+` $\to$ +1 (`Strand.FORWARD`),
      `-` $\to$ -1 (`Strand.REVERSE`), and `.` $\to$ 0 (`Strand.UNSTRANDED`); BED3-BED5
      records without a strand column default to `Strand.UNSTRANDED` (0).
    - **Headers & comments**: Lines beginning with `#`, `track`, or `browser` are skipped.
    - **Qualifiers & feature keys**: [`BedReader`][baclib.io.bed.BedReader] stores `chrom`
      (column 1), optional `ID` (column 4), and optional `score` (column 5) in
      [`Qualifiers`][baclib.seq.models.Qualifiers]. Recognized feature type names in column 4
      map to [`FeatureKey`][baclib.seq.models.FeatureKey] (defaulting to `FeatureKey.REGION`).

Examples:
    Round-trip BED6 features and BED3 intervals while preserving native 0-based half-open
    coordinates:

    ```python
    import numpy as np
    from baclib.interval import Interval, Intervals, Strand
    from baclib.io.bed import BedReader, BedWriter
    from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers

    feats = Features.from_list(
        [
            Feature(
                FeatureKey.CDS,
                Interval(10, 100, Strand.FORWARD),
                Qualifiers.from_mapping({b"ID": b"dnaA", b"score": b"50"}),
            ),
            Feature(
                FeatureKey.GENE,
                Interval(200, 350, Strand.REVERSE),
                Qualifiers.from_mapping({b"ID": b"recA", b"score": b"80"}),
            ),
        ]
    )
    bed6 = BedWriter.to_bytes(feats, seqid=b"NC_000913.3")
    parsed, chroms = BedReader.parse_with_chroms(bed6)
    assert chroms.tolist() == [b"NC_000913.3", b"NC_000913.3"]
    np.testing.assert_array_equal(parsed.intervals.starts, np.array([10, 200], dtype=np.int32))
    np.testing.assert_array_equal(parsed.intervals.strands, np.array([1, -1], dtype=np.int8))

    bed3 = BedWriter.intervals_to_bytes(
        Intervals(np.array([0], dtype=np.int32), np.array([42], dtype=np.int32), np.array([0], dtype=np.int8))
    )
    ivs = BedReader.parse_intervals(bed3)
    assert (int(ivs.starts[0]), int(ivs.ends[0])) == (0, 42)
    ```
"""

from collections.abc import Buffer, Iterator, Sequence
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar

import numpy as np

from baclib.interval import Interval, Intervals, Strand
from baclib.io.base import BaseReader, BioFormat
from baclib.io.tsv import TsvWriter
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers
from baclib.types import Types


class _BaseBed:
    r"""Shared [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) format constants and qualifier keys.

    Attributes:
        CHROM_KEY: Qualifier key storing BED column 1 (`chrom`).
        ID_KEY: Qualifier key storing BED column 4 (`name`).
        SCORE_KEY: Qualifier key storing BED column 5 (`score`).
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.BED
    CHROM_KEY: ClassVar[bytes] = b"chrom"
    ID_KEY: ClassVar[bytes] = b"ID"
    SCORE_KEY: ClassVar[bytes] = b"score"

    __slots__ = ()


class BedReader(_BaseBed, BaseReader[Feature, Features]):
    r"""Streaming and batch [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) (BED3-BED12) reader producing `Features` or `Intervals`.

    Parses native 0-based half-open [chromStart, chromEnd) rows while skipping `#` comment
    lines and [UCSC](https://genome.ucsc.edu/) `track`/`browser` directives. Use
    [`parse_intervals`][baclib.io.bed.BedReader.parse_intervals] to load coordinates directly
    into [`Intervals`][baclib.interval.Intervals], or
    [`parse_with_chroms`][baclib.io.bed.BedReader.parse_with_chroms] /
    [`parse_bytes`][baclib.io.bed.BedReader.parse_bytes] to retain feature qualifiers and
    chromosome names.

    Examples:
        Parse a BED6 buffer and inspect native 0-based coordinates and strands:

        ```python
        from baclib.interval import Strand
        from baclib.io.bed import BedReader

        raw = (
            b"track name=islands\n"
            b"NC_000913.3\t100\t250\tCDS\t90\t+\n"
            b"NC_000913.3\t400\t600\tb0002\t.\t-\n"
        )
        feats = BedReader.parse_bytes(raw)
        assert len(feats) == 2
        assert (int(feats.intervals.starts[0]), int(feats.intervals.ends[0])) == (100, 250)
        assert int(feats.intervals.strands[1]) == int(Strand.REVERSE)
        ```
    """

    __slots__ = ()

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match the 0-based [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) (BED3-BED12) grammar.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when non-header lines contain 3 to 12 tab-separated fields with ordered
            non-negative integer start and end bounds, valid column-6 strand when present,
            and do not match [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)
            (9-column) or [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) (12-column) layouts.
        """
        checked = 0
        for raw_ln in peek[:8192].splitlines()[:32]:
            ln = raw_ln.strip()
            if not ln or ln.startswith((b"#", b"track ", b"track\t", b"browser ", b"browser\t")):
                continue
            cols = ln.split(b"\t")
            ncols = len(cols)
            if not (3 <= ncols <= 12):
                return False
            if ncols == 9 and cols[3].isdigit() and cols[4].isdigit() and cols[6] in (b"+", b"-", b".", b"?"):
                return False
            if ncols == 12 and cols[4] in (b"+", b"-") and cols[6].isdigit() and cols[11].isdigit():
                return False
            if not (cols[1].isdigit() and cols[2].isdigit()):
                return False
            if int(cols[1]) > int(cols[2]):
                return False
            if ncols >= 6 and cols[5] not in (b"+", b"-", b"."):
                return False
            checked += 1
            if checked >= 4:
                return True
        return checked > 0

    @classmethod
    def parse_with_chroms(cls, raw: Buffer, *, limit: int | None = None) -> tuple[Features, Types.BytesArray]:
        r"""Parse [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) bytes into a `(Features, per_feature_chrom_ids)` pair.

        Args:
            raw: Uncompressed BED3-BED12 byte buffer.
            limit: Maximum number of BED rows to parse (`None` parses all rows).

        Returns:
            Tuple of the parsed [`Features`][baclib.seq.models.Features] batch (with native
            0-based half-open intervals and `chrom`/`ID`/`score` qualifiers) and a 1D byte
            array of column-1 chromosome names aligned to each feature row.

        Raises:
            ValueError: If a non-header BED line has fewer than 3 columns or an invalid
                interval (negative start or end before start).

        Examples:
            Recover per-feature chromosome IDs alongside parsed `Features`:

            ```python
            from baclib.io.bed import BedReader

            raw = b"ctg1\t0\t50\treg1\t10\t+\nctg2\t20\t80\treg2\t20\t-\n"
            feats, chroms = BedReader.parse_with_chroms(raw)
            assert len(feats) == 2
            assert chroms.tolist() == [b"ctg1", b"ctg2"]
            ```
        """
        if limit is not None and limit <= 0:
            return Features.empty(), Types.EMPTY_BYTES
        text = bytes(raw)
        if not text.strip():
            return Features.empty(), Types.EMPTY_BYTES

        chroms: list[bytes] = []
        starts: list[int] = []
        ends: list[int] = []
        strands: list[int] = []
        f_keys: list[int] = []
        q_pairs: list[tuple[bytes, bytes]] = []
        q_lens: list[int] = []

        for raw_ln in text.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith((b"#", b"track ", b"track\t", b"browser ", b"browser\t")):
                continue
            cols = ln.split(b"\t")
            if len(cols) < 3:
                raise ValueError(f"Malformed BED line with {len(cols)} columns (expected >= 3).")
            chrom = cols[0]
            st = int(cols[1])
            en = int(cols[2])
            if st < 0 or en < st:
                raise ValueError(f"Invalid 0-based BED interval [{st}, {en}).")

            name = cols[3].strip() if len(cols) >= 4 else b""
            score = cols[4].strip() if len(cols) >= 5 else b""
            strand = Strand.parse_bytes(cols[5].strip()) if len(cols) >= 6 else Strand.UNSTRANDED

            fk = FeatureKey.REGION
            cnt = 1
            q_pairs.append((cls.CHROM_KEY, chrom))
            if name and name != b".":
                norm = name.upper().replace(b"-", b"_").replace(b" ", b"_")
                fk = Features.TYPE_TO_FEATURE_KEY.get(norm, FeatureKey.REGION)
                q_pairs.append((cls.ID_KEY, name))
                cnt += 1
            if score and score != b".":
                q_pairs.append((cls.SCORE_KEY, score))
                cnt += 1

            chroms.append(chrom)
            starts.append(st)
            ends.append(en)
            strands.append(int(strand))
            f_keys.append(int(fk))
            q_lens.append(cnt)

            if limit is not None and len(starts) >= limit:
                break

        if not starts:
            return Features.empty(), Types.EMPTY_BYTES

        lens_arr = np.array(q_lens, dtype=np.int32)
        offs_arr = Features.lengths_to_offsets(lens_arr)
        feats = Features(
            keys=np.array(f_keys, dtype=np.uint8),
            intervals=Intervals(
                starts=np.array(starts, dtype=np.int32),
                ends=np.array(ends, dtype=np.int32),
                strands=np.array(strands, dtype=np.int8),
            ),
            qualifiers=Qualifiers.from_mapping(q_pairs),
            offsets=offs_arr,
            lengths=lens_arr,
        )
        return feats, np.array(chroms, dtype="S")

    @classmethod
    def parse_bytes(cls, raw: Buffer, *, limit: int | None = None) -> Features:
        r"""Parse an in-memory [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) byte buffer into a `Features` batch.

        Args:
            raw: Uncompressed BED3-BED12 byte buffer.
            limit: Maximum number of BED records to parse (`None` parses all rows).

        Returns:
            Contiguous [`Features`][baclib.seq.models.Features] batch.

        Raises:
            ValueError: If a BED line has fewer than 3 columns or invalid interval bounds.

        Examples:
            Load the first record from a BED buffer:

            ```python
            from baclib.io.bed import BedReader

            raw = b"ctg1\t5\t25\tf1\t100\t+\nctg1\t30\t60\tf2\t50\t-\n"
            feats = BedReader.parse_bytes(raw, limit=1)
            assert len(feats) == 1 and int(feats.intervals.starts[0]) == 5
            ```
        """
        return cls.parse_with_chroms(raw, limit=limit)[0]

    @classmethod
    def parse_intervals(cls, raw: Buffer, *, limit: int | None = None) -> Intervals:
        r"""Parse an in-memory [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) byte buffer directly into `Intervals`.

        Args:
            raw: Uncompressed BED3-BED12 byte buffer.
            limit: Maximum number of intervals to parse (`None` parses all rows).

        Returns:
            Contiguous 0-based half-open [`Intervals`][baclib.interval.Intervals] batch with
            strands decoded from column 6 (0 when absent).

        Raises:
            ValueError: If a BED line has fewer than 3 columns or invalid interval bounds.

        Examples:
            Extract intervals directly from BED3 lines:

            ```python
            from baclib.io.bed import BedReader

            ivs = BedReader.parse_intervals(b"NC_000913.3\t10\t40\nNC_000913.3\t50\t90\n")
            assert len(ivs) == 2
            assert (int(ivs.starts[1]), int(ivs.ends[1]), int(ivs.strands[1])) == (50, 90, 0)
            ```
        """
        return cls.parse_with_chroms(raw, limit=limit)[0].intervals

    def _iter_records(self) -> Iterator[Feature]:
        for block in self._iter_line_chunks():
            yield from self.parse_bytes(block)

    def load(self, limit: int | None = None) -> Features:
        r"""Load the [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) stream into a contiguous `Features` batch.

        Args:
            limit: Maximum number of feature records to load (`None` loads all remaining rows).

        Returns:
            Contiguous [`Features`][baclib.seq.models.Features] batch.
        """
        if limit is not None and limit <= 0:
            return Features.empty()
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes())
        return super().load(limit=limit)


class BedWriter(_BaseBed, TsvWriter[Feature | Interval, Features | Intervals]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) (BED3/BED6) writer subclassing `TsvWriter` for `Features` and `Intervals`.

    Writes native 0-based half-open [start, end) intervals through the
    [Rayon](https://github.com/rayon-rs/rayon)-parallel TSV formatter. In BED6 mode
    (`bed6=True`), column 1 resolves from a feature's `chrom` qualifier (falling back to
    `seqid`), column 4 resolves from `ID`/`Name`/`locus_tag`/`gene` (falling back to the
    feature type name or `.` for raw `Intervals`), column 5 uses `score` (falling back to 0),
    and column 6 encodes the strand as `+`, `-`, or `.`.

    Attributes:
        BED3_COLUMNS: Canonical 3-column BED3 schema (`chrom`, `start`, `end`).
        BED6_COLUMNS: Canonical 6-column BED6 schema (`chrom`, `start`, `end`, `name`, `score`,
            `strand`).

    Examples:
        Format features as minimal 3-column BED3 records:

        ```python
        from baclib.interval import Interval, Strand
        from baclib.io.bed import BedWriter
        from baclib.seq.models import Feature, FeatureKey, Features

        feats = Features.from_list([Feature(FeatureKey.REGION, Interval(12, 48, Strand.FORWARD))])
        raw = BedWriter.to_bytes(feats, seqid=b"NC_000913.3", bed6=False)
        assert raw == b"NC_000913.3\t12\t48\n"
        ```
    """

    BED3_COLUMNS: ClassVar[tuple[str, ...]] = ("chrom", "start", "end")
    BED6_COLUMNS: ClassVar[tuple[str, ...]] = ("chrom", "start", "end", "name", "score", "strand")

    __slots__ = ("_seqid", "_bed6")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        seqid: bytes | str = b"contig_1",
        *,
        bed6: bool = True,
        columns: Sequence[str] | None = None,
        header: bool = False,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b".",
    ) -> None:
        r"""Initialize the stateful [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) stream writer.

        Args:
            handle: Open writable binary stream for formatted BED output.
            seqid: Fallback column-1 chromosome/contig identifier used when a feature lacks a
                `chrom` qualifier or when serializing `Intervals`.
            bed6: When `True`, emit 6-column BED6 (`chrom`, `start`, `end`, `name`, `score`,
                `strand`); when `False`, emit 3-column BED3 (`chrom`, `start`, `end`).
            columns: Ordered subset of BED column names to emit.
            header: Emit a delimited header line before BED rows.
            sep: Column delimiter.
            na_rep: Missing-value placeholder token.
        """
        self._seqid = self._norm_bytes(seqid) or b"contig_1"
        self._bed6 = bool(bed6)
        super().__init__(handle, columns=columns, header=header, sep=sep, na_rep=na_rep)

    def _default_columns(self, batch: Any = None) -> tuple[str, ...]:
        return self.BED6_COLUMNS if self._bed6 else self.BED3_COLUMNS

    @staticmethod
    def _strand_column(strands: Types.Int8Array) -> Types.BytesArray:
        lut = np.array([b".", b"+", b"-"], dtype="|S1")
        return lut[np.clip(strands, -1, 1)]

    def _extract_columns(self, batch: Features | Intervals, names: tuple[str, ...]) -> dict[str, Any]:
        needed = set(names)
        out: dict[str, Any] = {}
        if isinstance(batch, Intervals):
            n = len(batch)
            if "chrom" in needed:
                out["chrom"] = self.const_column(self._seqid, n)
            if "start" in needed:
                out["start"] = batch.starts
            if "end" in needed:
                out["end"] = batch.ends
            if "name" in needed:
                out["name"] = self.const_column(b".", n)
            if "score" in needed:
                out["score"] = self.const_column(b"0", n)
            if "strand" in needed:
                out["strand"] = self._strand_column(batch.strands)
            return out

        n = len(batch)
        ivs = batch.intervals
        if "start" in needed:
            out["start"] = ivs.starts
        if "end" in needed:
            out["end"] = ivs.ends
        if "strand" in needed:
            out["strand"] = self._strand_column(ivs.strands)

        need_chrom = "chrom" in needed
        need_name = "name" in needed
        need_score = "score" in needed
        if not (need_chrom or need_name or need_score):
            return out

        quals = batch.qualifiers
        if len(quals) == 0:
            if need_chrom:
                out["chrom"] = self.const_column(self._seqid, n)
            if need_score:
                out["score"] = self.const_column(b"0", n)
            if need_name:
                out["name"] = [Features.FEATURE_KEY_TYPES.get(FeatureKey(int(k)), b".") for k in batch.keys.tolist()]
            return out

        chroms: list[bytes] = []
        names_col: list[bytes] = []
        scores: list[bytes] = []
        offs = batch.offsets.tolist()
        lens = batch.lengths.tolist()
        fkeys = batch.keys.tolist() if need_name else []
        for i in range(n):
            qs = offs[i]
            qe = qs + lens[i]
            chrom = self._seqid
            name = b""
            score = b"0"
            for q_idx in range(qs, qe):
                qk = bytes(quals.keys[q_idx])
                if need_chrom and qk == self.CHROM_KEY:
                    chrom = quals._value_at(q_idx) or self._seqid
                elif need_name and not name and qk in (self.ID_KEY, b"Name", b"locus_tag", b"gene"):
                    name = quals._value_at(q_idx)
                elif need_score and qk == self.SCORE_KEY:
                    score = quals._value_at(q_idx) or b"0"
            if need_chrom:
                chroms.append(chrom)
            if need_name:
                names_col.append(name or Features.FEATURE_KEY_TYPES.get(FeatureKey(int(fkeys[i])), b"."))
            if need_score:
                scores.append(score)

        if need_chrom:
            out["chrom"] = chroms
        if need_name:
            out["name"] = names_col
        if need_score:
            out["score"] = scores
        return out

    @classmethod
    def intervals_to_bytes(
        cls,
        data: Intervals | Interval,
        *,
        seqid: bytes | str = b"contig_1",
        bed6: bool = False,
    ) -> bytes:
        r"""Format `Intervals` or a single `Interval` directly into [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) (BED3 or BED6) bytes.

        Args:
            data: [`Intervals`][baclib.interval.Intervals] batch or scalar
                [`Interval`][baclib.interval.Interval] to serialize.
            seqid: Column-1 chromosome/contig identifier written on every emitted row.
            bed6: When `True`, emit 6 columns with placeholder `.` name, score 0, and `+`/`-`/`.`
                strand; when `False`, emit 3-column BED3.

        Returns:
            Encoded BED payload.

        Examples:
            Serialize a reverse-strand `Interval` as BED6 bytes:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.io.bed import BedWriter

            raw = BedWriter.intervals_to_bytes(Interval(10, 50, Strand.REVERSE), seqid=b"ctg1", bed6=True)
            assert raw == b"ctg1\t10\t50\t.\t0\t-\n"
            ```
        """
        return cls.to_bytes(data, seqid=seqid, bed6=bed6)
