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

    bed3 = BedWriter.to_bytes(
        Intervals(np.array([0], dtype=np.int32), np.array([42], dtype=np.int32), np.array([0], dtype=np.int8)),
        bed6=False,
    )
    ivs = BedReader.parse_intervals(bed3)
    assert (int(ivs.starts[0]), int(ivs.ends[0])) == (0, 42)
    ```
"""

from collections.abc import Buffer, Sequence
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar

import numpy as np

from baclib.arrow import Arrow
from baclib.hashing import BytesIndex
from baclib.interval import Interval, Intervals, Strand
from baclib.io.base import BioFormat
from baclib.io.tabular import TabularColumn, TabularReader, TabularSpec, TabularWriter
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers
from baclib.types import Types


class _BaseBed:
    r"""Shared [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) format constants and qualifier keys.

    Attributes:
        CHROM_KEY: Qualifier key storing BED column 1 (`chrom`).
        ID_KEY: Qualifier key storing BED column 4 (`name`).
        SCORE_KEY: Qualifier key storing BED column 5 (`score`).
    """

    CHROM_KEY: ClassVar[bytes] = b"chrom"
    ID_KEY: ClassVar[bytes] = b"ID"
    SCORE_KEY: ClassVar[bytes] = b"score"

    __slots__ = ()


class BedReader(_BaseBed, TabularReader[Feature, Features]):
    r"""Streaming and batch [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) (BED3-BED12) reader producing `Features` or `Intervals`.

    Subclasses [`TabularReader`][baclib.io.tabular.TabularReader] for
    [Rayon](https://github.com/rayon-rs/rayon)-parallel column parsing of native 0-based half-open
    [chromStart, chromEnd) rows while skipping `#` comment lines and
    [UCSC](https://genome.ucsc.edu/) `track`/`browser` directives. Use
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

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.BED
    MIN_COLS: ClassVar[int] = 3
    COMMENT_PREFIXES: ClassVar[tuple[bytes, ...]] = (b"#", b"track ", b"track\t", b"browser ", b"browser\t")
    SPECS: ClassVar[tuple[TabularSpec, ...]] = (
        TabularSpec.col(0, bytes),
        TabularSpec.col(1, np.int32),
        TabularSpec.col(2, np.int32),
        TabularSpec.col(3, bytes, optional=True),
        TabularSpec.col(4, bytes, optional=True),
        TabularSpec.col(5, bytes, optional=True),
    )
    _INTERVAL_SPECS: ClassVar[tuple[TabularSpec, ...]] = (
        TabularSpec.col(1, np.int32),
        TabularSpec.col(2, np.int32),
        TabularSpec.col(5, bytes, optional=True),
    )
    _TYPE_LOOKUP: ClassVar[tuple[BytesIndex, Types.UInt8Array] | None] = None

    __slots__ = ()

    @classmethod
    def _type_lookup(cls) -> tuple[BytesIndex, Types.UInt8Array]:
        if cls._TYPE_LOOKUP is None:
            items = list(Features.TYPE_TO_FEATURE_KEY.items())
            keys = np.array([k for k, _ in items], dtype="S")
            vals = Types.locked(np.array([int(v) for _, v in items], dtype=np.uint8))
            cls._TYPE_LOOKUP = (BytesIndex.build(keys), vals)
        return cls._TYPE_LOOKUP

    @staticmethod
    def _decode_strands(strand_bytes: Types.BytesArray) -> Types.Int8Array:
        return np.where(
            strand_bytes == b"+",
            int(Strand.FORWARD),
            np.where(strand_bytes == b"-", int(Strand.REVERSE), int(Strand.UNSTRANDED)),
        ).astype(np.int8)

    @classmethod
    def _build_from_cols(cls, n_rows: int, cols: tuple[Any, ...]) -> tuple[Features, Types.BytesArray]:
        if n_rows == 0:
            return Features.empty(), Types.EMPTY_BYTES
        chroms, starts, ends, names, scores, strand_b = cols
        if bool(np.any((starts < 0) | (ends < starts))):
            bad = int(np.flatnonzero((starts < 0) | (ends < starts))[0])
            raise ValueError(f"Invalid 0-based BED interval [{int(starts[bad])}, {int(ends[bad])}).")

        has_name = (names != b"") & (names != b".")
        has_score = (scores != b"") & (scores != b".")
        f_keys = np.full(n_rows, int(FeatureKey.REGION), dtype=np.uint8)
        if bool(np.any(has_name)):
            valid_names = names[has_name]
            width = max(int(valid_names.dtype.itemsize), 1)
            u8 = np.ascontiguousarray(valid_names).view(np.uint8).copy()
            lower_m = (u8 >= 97) & (u8 <= 122)
            u8[lower_m] -= 32
            u8[(u8 == 45) | (u8 == 32)] = 95
            norm_names = u8.view(f"|S{width}").reshape(len(valid_names))
            type_idx, type_vals = cls._type_lookup()
            hits = type_idx.lookup_batch(norm_names)
            f_keys[has_name] = np.where(hits >= 0, type_vals[np.maximum(hits, 0)], int(FeatureKey.REGION))

        q_counts = 1 + has_name.astype(np.int32) + has_score.astype(np.int32)
        f_offs = Features.lengths_to_offsets(q_counts)
        total_q = int(q_counts.sum())
        c_pos = f_offs
        n_pos = f_offs[has_name] + 1
        s_pos = f_offs[has_score] + 1 + has_name[has_score].astype(np.int32)

        q_keys = np.empty(total_q, dtype="|S5")
        q_keys[c_pos] = cls.CHROM_KEY
        q_keys[n_pos] = cls.ID_KEY
        q_keys[s_pos] = cls.SCORE_KEY

        max_w = max(int(chroms.dtype.itemsize), int(names.dtype.itemsize), int(scores.dtype.itemsize), 1)
        q_packed = np.empty(total_q, dtype=f"|S{max_w}")
        q_packed[c_pos] = chroms
        q_packed[n_pos] = names[has_name]
        q_packed[s_pos] = scores[has_score]
        q_offs, q_lens, q_vals = Arrow.unpack_fixed_bytes(q_packed)

        feats = Features(
            keys=f_keys,
            intervals=Intervals(starts=starts, ends=ends, strands=cls._decode_strands(strand_b)),
            qualifiers=Qualifiers(keys=q_keys, values=q_vals, offsets=q_offs, lengths=q_lens),
            offsets=f_offs,
            lengths=q_counts,
        )
        return feats, chroms

    def _build_batch(self, raw_u8: Types.UInt8Array, n_rows: int, cols: tuple[Any, ...]) -> Features:
        del raw_u8
        return self._build_from_cols(n_rows, cols)[0]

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
        n_rows, _, cols = cls.parse_columns(raw, cls.SPECS, limit=limit)
        return cls._build_from_cols(n_rows, cols)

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
        n_rows, _, cols = cls.parse_columns(raw, cls._INTERVAL_SPECS, limit=limit)
        if n_rows == 0:
            return Intervals.empty()
        starts, ends, strand_b = cols
        if bool(np.any((starts < 0) | (ends < starts))):
            bad = int(np.flatnonzero((starts < 0) | (ends < starts))[0])
            raise ValueError(f"Invalid 0-based BED interval [{int(starts[bad])}, {int(ends[bad])}).")
        return Intervals(starts=starts, ends=ends, strands=cls._decode_strands(strand_b))


class BedWriter(_BaseBed, TabularWriter[Feature | Interval, Features | Intervals]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [BED](https://samtools.github.io/hts-specs/BEDv1.pdf) (BED3/BED6) writer subclassing `TabularWriter` for `Features` and `Intervals`.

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

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.BED
    BED3_COLUMNS: ClassVar[tuple[str, ...]] = ("chrom", "start", "end")
    BED6_COLUMNS: ClassVar[tuple[str, ...]] = ("chrom", "start", "end", "name", "score", "strand")
    _KEY_NAME_CACHE: ClassVar[tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array] | None] = None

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

    @classmethod
    def _key_name_lut(cls) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        if cls._KEY_NAME_CACHE is not None:
            return cls._KEY_NAME_CACHE
        parts: list[bytes] = [b"."]
        offs = np.zeros(256, dtype=np.int32)
        lens = np.ones(256, dtype=np.int32)
        cursor = 1
        for key, label in Features.FEATURE_KEY_TYPES.items():
            idx = int(key)
            offs[idx] = cursor
            lens[idx] = len(label)
            parts.append(label)
            cursor += len(label)
        buf = Types.locked(np.frombuffer(b"".join(parts), dtype=np.uint8).copy())
        cls._KEY_NAME_CACHE = (buf, Types.locked(offs), Types.locked(lens))
        return cls._KEY_NAME_CACHE

    @classmethod
    def _extract_qual_column(
        cls,
        n: int,
        owners: Types.UInt32Array,
        mask: Types.BoolArray,
        q_vals: Types.UInt8Array,
        q_offs: Types.Int32Array,
        q_lens: Types.Int32Array,
        *,
        first: bool,
        fallback_buf: Types.UInt8Array,
        fallback_offs: Types.Int32Array | int,
        fallback_lens: Types.Int32Array | int,
    ) -> TabularColumn:
        hits = np.flatnonzero(mask & (q_lens > 0) if first else mask)
        if len(hits) == 0:
            if isinstance(fallback_offs, int) or isinstance(fallback_lens, int):
                return cls.const_column(fallback_buf.tobytes(), n)
            return cls.ragged_column(fallback_buf, fallback_offs, fallback_lens)
        sel_q = np.full(n, -1, dtype=np.int32)
        order = hits[::-1] if first else hits
        sel_q[owners[order]] = order
        has_hit = sel_q >= 0 if first else ((sel_q >= 0) & (q_lens[np.maximum(sel_q, 0)] > 0))
        if bool(np.all(has_hit)):
            return cls.ragged_column(q_vals, q_offs[sel_q], q_lens[sel_q])
        base = len(q_vals)
        buf = np.concatenate((q_vals, fallback_buf))
        safe_q = np.where(has_hit, sel_q, 0)
        col_offs = np.where(has_hit, q_offs[safe_q], base + fallback_offs).astype(np.int32, copy=False)
        col_lens = np.where(has_hit, q_lens[safe_q], fallback_lens).astype(np.int32, copy=False)
        return cls.ragged_column(buf, col_offs, col_lens)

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
        owners = (
            batch.expand_offsets_u32(batch.offsets, batch.lengths) if (n > 0 and len(quals) > 0) else Types.EMPTY_U32
        )
        if len(owners) == 0:
            if need_chrom:
                out["chrom"] = self.const_column(self._seqid, n)
            if need_score:
                out["score"] = self.const_column(b"0", n)
            if need_name:
                k_buf, k_offs, k_lens = self._key_name_lut()
                out["name"] = self.ragged_column(k_buf, k_offs[batch.keys], k_lens[batch.keys])
            return out

        base_off = int(batch.offsets[0])
        end_off = base_off + len(owners)
        q_keys = quals.keys[base_off:end_off]
        q_offs = quals.offsets[base_off:end_off]
        q_lens = quals.lengths[base_off:end_off]
        q_vals = quals.values

        if need_chrom:
            out["chrom"] = self._extract_qual_column(
                n,
                owners,
                q_keys == self.CHROM_KEY,
                q_vals,
                q_offs,
                q_lens,
                first=False,
                fallback_buf=np.frombuffer(self._seqid, dtype=np.uint8),
                fallback_offs=0,
                fallback_lens=len(self._seqid),
            )
        if need_name:
            k_buf, k_offs, k_lens = self._key_name_lut()
            name_mask = (q_keys == self.ID_KEY) | (q_keys == b"Name") | (q_keys == b"locus_tag") | (q_keys == b"gene")
            out["name"] = self._extract_qual_column(
                n,
                owners,
                name_mask,
                q_vals,
                q_offs,
                q_lens,
                first=True,
                fallback_buf=k_buf,
                fallback_offs=k_offs[batch.keys],
                fallback_lens=k_lens[batch.keys],
            )
        if need_score:
            out["score"] = self._extract_qual_column(
                n,
                owners,
                q_keys == self.SCORE_KEY,
                q_vals,
                q_offs,
                q_lens,
                first=False,
                fallback_buf=np.frombuffer(b"0", dtype=np.uint8),
                fallback_offs=0,
                fallback_lens=1,
            )
        return out
