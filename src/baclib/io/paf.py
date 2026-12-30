r"""Pairwise mApping Format ([PAF](https://github.com/lh3/miniasm/blob/master/PAF.md)) streaming readers and writers for `PairwiseAlignments`.

PAF is the 12-column tab-delimited alignment format popularized by
[Minimap2](https://github.com/lh3/minimap2) for long-read mapping, bacterial whole-genome
synteny, and contig-to-reference comparisons, with optional
[SAM](https://samtools.github.io/hts-specs/SAMv1.pdf)-style auxiliary tags (`cg:Z:`, `NM:i:`,
`AS:i:`).

Coordinate, strand & tag conventions:
    - **Native 0-based half-open intervals**: Both query [qstart, qend) (columns 3-4) and
      target [tstart, tend) (columns 8-9) coordinates are 0-based half-open in PAF and map
      directly into [`Intervals`][baclib.interval.Intervals] without offset conversion.
    - **Relative strand**: Column 5 (`+` $\to$ +1, `-` $\to$ -1) is stored on
      `PairwiseAlignments.query_intervals.strands`; `target_intervals.strands` is always
      [`Strand.FORWARD`][baclib.interval.Strand] (+1).
    - **Auxiliary tags & gap inference**: [`PafReader`][baclib.io.paf.PafReader] parses
      `cg:Z:` into packed [`Cigars`][baclib.seq.align.cigar.Cigars], `NM:i:` as edit distance,
      and `AS:i:` as alignment score (falling back to column 10 `nmatch` when `AS:i:` is
      absent). Gap counts are computed from
      [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) operations when
      available or geometrically from alignment block length and spans
      (`max(0, 2 * alen - q_span - t_span)`).
    - **Round-trip fidelity**: [`PafWriter`][baclib.io.paf.PafWriter] writes all 12 core
      columns and, when `emit_tags=True`, appends `NM:i:`, `AS:i:`, and `cg:Z:` (for records
      with CIGARs).

Examples:
    Round-trip a pairwise alignment with CIGAR operations through `PafWriter` and `PafReader`:

    ```python
    from baclib.interval import Interval, Strand
    from baclib.io.paf import PafReader, PafWriter
    from baclib.seq.align.cigar import Cigars
    from baclib.seq.align.pairwise import PairwiseAlignment
    from baclib.seq.models import Seqs

    queries = Seqs.from_parts([b"read_1"], [b"ACGTACGTACGTACGT"])
    targets = Seqs.from_parts([b"NC_000913.3"], [b"AAAAACGTACGTACGTACGTGGGG"])
    aln = PairwiseAlignment(
        score=30,
        matches=15,
        mismatches=1,
        gaps=0,
        query_interval=Interval(0, 16, Strand.FORWARD),
        target_interval=Interval(4, 20, Strand.FORWARD),
        cigar=Cigars.parse([b"10=1X5="])[0],
        query_index=0,
        target_index=0,
        mapq=60,
    ).to_batch()
    paf_bytes = PafWriter.to_bytes(aln, queries=queries, targets=targets)
    parsed, q_ids, q_lens, t_ids, t_lens = PafReader.parse_with_names(paf_bytes)
    assert q_ids.tolist() == [b"read_1"] and t_ids.tolist() == [b"NC_000913.3"]
    assert parsed[0].score == 30 and parsed[0].matches == 15 and parsed[0].mismatches == 1
    assert parsed.cigars.to_bytes_list() == [b"10=1X5="]
    ```
"""

from collections.abc import Buffer, Sequence
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar

import numpy as np

from baclib.interval import Intervals, Strand
from baclib.io.base import BioFormat
from baclib.io.tabular import TabularReader, TabularSpec, TabularWriter
from baclib.seq.align.base import AlignedBase, MappedBase, PairMatchBase
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pairwise import PairwiseAlignment, PairwiseAlignments
from baclib.seq.models import Seqs
from baclib.struct import Batch
from baclib.types import Types


class PafReader(TabularReader[PairwiseAlignment, PairwiseAlignments]):
    r"""Streaming and batch [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) ([Minimap2](https://github.com/lh3/minimap2)) reader producing `PairwiseAlignments`.

    Subclasses [`TabularReader`][baclib.io.tabular.TabularReader] to parse 12-column PAF
    records and optional `cg:Z:`, `NM:i:`, and `AS:i:` tags in parallel via Rust, handing
    `cg:Z:` spans zero-copy into [`Cigars.parse_spans`][baclib.seq.align.cigar.Cigars.parse_spans].

    When `queries` and/or `targets` [`Seqs`][baclib.seq.models.Seqs] batches are supplied,
    sequence names in columns 1 and 6 are resolved directly via Rust `BytesIndex`; otherwise,
    indices are assigned in first-seen order and can be retrieved alongside parsed alignments
    via [`parse_with_names`][baclib.io.paf.PafReader.parse_with_names].

    Examples:
        Parse a raw PAF line with a reverse-strand alignment and `cg:Z:`
        [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) tag:

        ```python
        from baclib.interval import Strand
        from baclib.io.paf import PafReader

        paf = b"q1\t100\t10\t90\t-\tNC_000913.3\t1000\t200\t280\t78\t80\t60\tNM:i:2\tAS:i:150\tcg:Z:40=2X38=\n"
        alns = PafReader.parse_bytes(paf)
        assert len(alns) == 1
        assert int(alns.query_intervals.strands[0]) == int(Strand.REVERSE)
        assert int(alns.target_intervals.starts[0]) == 200
        assert alns[0].score == 150 and alns[0].mismatches == 2
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.PAF
    MIN_COLS: ClassVar[int] = 12
    COMMENT_PREFIXES: ClassVar[tuple[bytes, ...]] = (b"#",)
    SPECS: ClassVar[tuple[TabularSpec, ...]] = (
        TabularSpec.col(0, bytes),
        TabularSpec.col(1, np.int32),
        TabularSpec.col(2, np.int32),
        TabularSpec.col(3, np.int32),
        TabularSpec.col(4, bytes),
        TabularSpec.col(5, bytes),
        TabularSpec.col(6, np.int32),
        TabularSpec.col(7, np.int32),
        TabularSpec.col(8, np.int32),
        TabularSpec.col(9, np.int32),
        TabularSpec.col(10, np.int32),
        TabularSpec.col(11, np.int32),
        TabularSpec.tag(b"NM:i:", np.int32, start_col=12, default_int=-1),
        TabularSpec.tag(b"AS:i:", np.int32, start_col=12, default_int=0, track_present=True),
        TabularSpec.tag(b"cg:Z:", TabularSpec.SPANS, start_col=12),
    )

    __slots__ = ("_queries", "_targets", "_q_map", "_t_map")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) stream reader.

        Args:
            handle: Open binary stream yielding uncompressed PAF bytes.
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch used to map column-1 query
                names to `query_indices`.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch used to map column-6 target
                names to `target_indices`.
            chunk_size: Read buffer size in bytes for streaming chunk reads.
        """
        self._queries = queries
        self._targets = targets
        self._q_map: dict[bytes, int] | None = {} if queries is None else None
        self._t_map: dict[bytes, int] | None = {} if targets is None else None
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match the 12-column [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) grammar.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when non-comment lines have at least 12 tab-separated fields, valid `+`/`-`
            strand in column 5, ordered 0-based bounds (`0 <= start <= end <= len`), MAPQ in
            0 to 255, and well-formed `TAG:TYPE:VALUE` optional columns.
        """
        checked = 0
        for raw_ln in peek[:8192].splitlines()[:32]:
            ln = raw_ln.strip()
            if not ln or ln.startswith(b"#"):
                continue
            cols = ln.split(b"\t")
            if len(cols) < 12 or cols[4] not in (b"+", b"-"):
                return False
            if not (
                cols[1].isdigit()
                and cols[2].isdigit()
                and cols[3].isdigit()
                and cols[6].isdigit()
                and cols[7].isdigit()
                and cols[8].isdigit()
                and cols[9].isdigit()
                and cols[10].isdigit()
                and cols[11].isdigit()
            ):
                return False
            qlen, qs, qe = int(cols[1]), int(cols[2]), int(cols[3])
            tlen, ts, te = int(cols[6]), int(cols[7]), int(cols[8])
            mq = int(cols[11])
            if not (0 <= qs <= qe <= qlen and 0 <= ts <= te <= tlen and 0 <= mq <= 255):
                return False
            for extra in cols[12:]:
                if len(extra) < 5 or extra[2] != 58 or extra[4] != 58:
                    return False
            checked += 1
            if checked >= 4:
                return True
        return checked > 0

    @classmethod
    def parse_with_names(
        cls,
        raw: Buffer,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        limit: int | None = None,
    ) -> tuple[PairwiseAlignments, Types.BytesArray, Types.Int32Array, Types.BytesArray, Types.Int32Array]:
        r"""Parse [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) bytes into alignments alongside query and target name/length tables.

        Args:
            raw: Uncompressed PAF byte buffer.
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch used to resolve column-1
                names to integer `query_indices` (auto-discovered when `None`).
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch used to resolve column-6
                names to integer `target_indices` (auto-discovered when `None`).
            limit: Maximum number of PAF rows to parse (`None` parses all rows).

        Returns:
            5-tuple `(alignments, query_ids, query_lengths, target_ids, target_lengths)` where
            `alignments` is a [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments]
            batch and the four arrays supply the IDs and sequence lengths indexed by
            `query_indices` and `target_indices`.

        Raises:
            ValueError: If a non-comment PAF line contains fewer than 12 tab-separated columns.

        Examples:
            Parse PAF records without pre-loaded sequences and recover sequence IDs and lengths:

            ```python
            from baclib.io.paf import PafReader

            paf = b"ctgA\t500\t0\t200\t+\tctgB\t800\t100\t300\t195\t200\t60\n"
            alns, q_ids, q_lens, t_ids, t_lens = PafReader.parse_with_names(paf)
            assert len(alns) == 1
            assert q_ids.tolist() == [b"ctgA"] and int(q_lens[0]) == 500
            assert t_ids.tolist() == [b"ctgB"] and int(t_lens[0]) == 800
            ```
        """
        return cls._parse_with_maps(raw, queries=queries, targets=targets, limit=limit)

    @staticmethod
    def _resolve_names(
        names: Types.BytesArray,
        lens: Types.Int32Array,
        known: Seqs[Any] | None,
        name_map: dict[bytes, int],
    ) -> tuple[Types.UInt32Array, Types.BytesArray, Types.Int32Array]:
        if known is not None:
            return known.index(names).astype(np.uint32), known.ids, known.lengths
        uniq, first_idx, inv = np.unique(names, return_index=True, return_inverse=True)
        order = np.argsort(first_idx, kind="stable")
        mapped = np.empty(len(uniq), dtype=np.uint32)
        new_names: list[bytes] = []
        new_lens: list[int] = []
        for u_pos in order.tolist():
            tok = bytes(uniq[u_pos])
            idx = name_map.get(tok)
            if idx is None:
                idx = len(name_map)
                name_map[tok] = idx
                new_names.append(tok)
                new_lens.append(int(lens[int(first_idx[u_pos])]))
            mapped[u_pos] = idx
        out_ids = np.array(new_names, dtype="S") if new_names else Types.EMPTY_BYTES
        out_lens = np.array(new_lens, dtype=np.int32) if new_lens else Types.EMPTY_I32
        return mapped[inv], out_ids, out_lens

    @classmethod
    def _build_with_maps(
        cls,
        raw_u8: Types.UInt8Array,
        n: int,
        cols: tuple[Any, ...],
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        q_map: dict[bytes, int] | None = None,
        t_map: dict[bytes, int] | None = None,
    ) -> tuple[PairwiseAlignments, Types.BytesArray, Types.Int32Array, Types.BytesArray, Types.Int32Array]:
        if n == 0:
            return (
                PairwiseAlignments.empty(),
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
            )
        (
            qnames,
            qlens,
            qs_arr,
            qe_arr,
            strand_b,
            tnames,
            tlens,
            ts_arr,
            te_arr,
            matches_arr,
            alen_arr,
            mapq_raw,
            nm_arr,
            (as_arr, has_as_arr),
            (cg_starts, cg_ends),
        ) = cols
        q_indices, out_q_ids, out_q_lens = cls._resolve_names(qnames, qlens, queries, {} if q_map is None else q_map)
        t_indices, out_t_ids, out_t_lens = cls._resolve_names(tnames, tlens, targets, {} if t_map is None else t_map)
        q_strands = np.where(strand_b == b"-", int(Strand.REVERSE), int(Strand.FORWARD)).astype(np.int8)
        mapq_arr = np.clip(mapq_raw, 0, 255).astype(np.uint8)

        any_cigar = bool(np.any(cg_ends > cg_starts))
        cigars = Cigars.parse_spans(raw_u8, cg_starts, cg_ends) if any_cigar else Cigars.unannotated(n)
        geom_gaps = np.maximum(0, 2 * alen_arr - (qe_arr - qs_arr) - (te_arr - ts_arr))
        if any_cigar:
            has_cig = cigars.lengths > 0
            cig_gaps = np.maximum(0, 2 * cigars.alignment_lengths - cigars.query_lengths - cigars.target_lengths)
            gaps_arr = np.where(has_cig, cig_gaps, geom_gaps).astype(np.int32)
        else:
            gaps_arr = geom_gaps.astype(np.int32)

        mm_from_alen = np.maximum(0, alen_arr - gaps_arr - matches_arr)
        mismatches_arr = np.where(nm_arr >= 0, np.maximum(0, nm_arr - gaps_arr), mm_from_alen).astype(np.int32)
        scores_arr = np.where(has_as_arr, as_arr, matches_arr).astype(np.int32)

        alns = PairwiseAlignments(
            query_indices=q_indices,
            target_indices=t_indices,
            scores=scores_arr,
            matches=matches_arr,
            mismatches=mismatches_arr,
            gaps=gaps_arr,
            mapq=mapq_arr,
            query_intervals=Intervals(qs_arr, qe_arr, q_strands),
            target_intervals=Intervals(ts_arr, te_arr, np.full(n, int(Strand.FORWARD), dtype=np.int8)),
            cigars=cigars,
        )
        return alns, out_q_ids, out_q_lens, out_t_ids, out_t_lens

    @classmethod
    def _parse_with_maps(
        cls,
        raw: Buffer,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        limit: int | None = None,
        q_map: dict[bytes, int] | None = None,
        t_map: dict[bytes, int] | None = None,
    ) -> tuple[PairwiseAlignments, Types.BytesArray, Types.Int32Array, Types.BytesArray, Types.Int32Array]:
        n, raw_u8, cols = cls.parse_columns(raw, cls.SPECS, limit=limit)
        return cls._build_with_maps(raw_u8, n, cols, queries=queries, targets=targets, q_map=q_map, t_map=t_map)

    def _build_batch(self, raw_u8: Types.UInt8Array, n_rows: int, cols: tuple[Any, ...]) -> PairwiseAlignments:
        return self._build_with_maps(
            raw_u8,
            n_rows,
            cols,
            queries=self._queries,
            targets=self._targets,
            q_map=self._q_map,
            t_map=self._t_map,
        )[0]

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        limit: int | None = None,
    ) -> PairwiseAlignments:
        r"""Parse an in-memory [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) byte buffer into a `PairwiseAlignments` batch.

        Args:
            raw: Uncompressed PAF byte buffer.
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch for `query_indices`
                resolution.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch for `target_indices`
                resolution.
            limit: Maximum number of alignment records to parse (`None` parses all records).

        Returns:
            Contiguous [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments]
            batch.

        Raises:
            ValueError: If a non-comment PAF line contains fewer than 12 tab-separated columns.

        Examples:
            Parse PAF records mapped directly against known query and target `Seqs`:

            ```python
            from baclib.io.paf import PafReader
            from baclib.seq.models import Seqs

            queries = Seqs.from_parts([b"r1", b"r2"], [b"ACGTACGT", b"GGGGCCCC"])
            targets = Seqs.from_parts([b"ref1"], [b"TTACGTACGTAA"])
            paf = b"r2\t8\t0\t8\t+\tref1\t12\t2\t10\t6\t8\t40\tcg:Z:8M\n"
            alns = PafReader.parse_bytes(paf, queries=queries, targets=targets)
            assert int(alns.query_indices[0]) == 1 and int(alns.target_indices[0]) == 0
            ```
        """
        return cls.parse_with_names(raw, queries=queries, targets=targets, limit=limit)[0]


class PafWriter(TabularWriter[Any, Batch[Any]]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) writer subclassing `TabularWriter` for `PairMatchBase` mappings and alignments.

    Accepts [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments],
    [`ReadMappings`][baclib.seq.align.mapper.ReadMappings],
    [`Chains`][baclib.seq.align.chaining.Chains], and
    [`HmmHits`][baclib.seq.align.hmm.HmmHits] batches directly. Emits 0-based half-open query and
    target intervals through the parallel TSV formatter, computes relative strand as `-` when
    query and target strand signs differ (`+` otherwise), and resolves sequence names and lengths
    from `queries`/`targets` or explicit `query_ids`/`target_ids` arrays (falling back to
    `q{i}`/`t{i}` and alignment end coordinates when omitted). Optional trailing `cg:Z:` tags
    omit both separator and payload on coordinate-only mappings or records without a
    [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) string.

    Attributes:
        CORE_COLUMNS: Canonical 12-column PAF core schema (`qname` through `mapq`).
        TAG_COLUMNS: Extended 15-column schema appending `NM`, `AS`, and optional `cg`.

    Examples:
        Serialize a pairwise alignment with explicit query/target metadata:

        ```python
        from baclib.interval import Interval, Strand
        from baclib.io.paf import PafWriter
        from baclib.seq.align.cigar import Cigars
        from baclib.seq.align.pairwise import PairwiseAlignment

        aln = PairwiseAlignment(
            query_index=0,
            target_index=0,
            score=20,
            matches=10,
            mismatches=0,
            gaps=0,
            query_interval=Interval(0, 10, Strand.FORWARD),
            target_interval=Interval(5, 15, Strand.FORWARD),
            cigar=Cigars.parse([b"10="])[0],
        )
        raw = PafWriter.to_bytes(
            aln,
            query_ids=[b"read_1"],
            query_lengths=[10],
            target_ids=[b"NC_000913.3"],
            target_lengths=[100],
        )
        assert raw.startswith(b"read_1\t10\t0\t10\t+\tNC_000913.3\t100\t5\t15\t10\t10\t")
        assert b"\tcg:Z:10=\n" in raw
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.PAF
    CORE_COLUMNS: ClassVar[tuple[str, ...]] = (
        "qname",
        "qlen",
        "qstart",
        "qend",
        "strand",
        "tname",
        "tlen",
        "tstart",
        "tend",
        "nmatch",
        "alen",
        "mapq",
    )
    TAG_COLUMNS: ClassVar[tuple[str, ...]] = (*CORE_COLUMNS, "NM", "AS", "cg")

    __slots__ = ("_q_ids", "_q_lens", "_t_ids", "_t_lens", "_emit_tags")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        *,
        query_ids: Sequence[bytes | str] | Types.BytesArray | None = None,
        query_lengths: Sequence[int] | Types.Int32Array | None = None,
        target_ids: Sequence[bytes | str] | Types.BytesArray | None = None,
        target_lengths: Sequence[int] | Types.Int32Array | None = None,
        emit_tags: bool = True,
        columns: Sequence[str] | None = None,
        header: bool = False,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b"*",
    ) -> None:
        r"""Initialize the stateful [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) stream writer.

        Args:
            handle: Open writable binary stream for formatted PAF output.
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch supplying query names and
                sequence lengths (takes precedence over `query_ids`/`query_lengths`).
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch supplying target names and
                sequence lengths (takes precedence over `target_ids`/`target_lengths`).
            query_ids: Fallback sequence of query identifiers indexed by `query_indices`.
            query_lengths: Fallback sequence of full query lengths (`qend` is used when omitted).
            target_ids: Fallback sequence of target identifiers indexed by `target_indices`.
            target_lengths: Fallback sequence of full target lengths (`tend` is used when omitted).
            emit_tags: Append `NM:i:`, `AS:i:`, and (when available) `cg:Z:` tags after column
                12; when `False`, emit only the 12 core PAF columns.
            columns: Ordered subset of PAF column names to emit.
            header: Emit a delimited header row before PAF records.
            sep: Column delimiter.
            na_rep: Missing-value placeholder token.
        """
        self._q_ids: Types.BytesArray | None = (
            queries.ids
            if queries is not None
            else (np.array([self._norm_bytes(x) for x in query_ids], dtype="S") if query_ids is not None else None)
        )
        self._q_lens: Types.Int32Array | None = (
            queries.lengths
            if queries is not None
            else (np.asarray(query_lengths, dtype=np.int32) if query_lengths is not None else None)
        )
        self._t_ids: Types.BytesArray | None = (
            targets.ids
            if targets is not None
            else (np.array([self._norm_bytes(x) for x in target_ids], dtype="S") if target_ids is not None else None)
        )
        self._t_lens: Types.Int32Array | None = (
            targets.lengths
            if targets is not None
            else (np.asarray(target_lengths, dtype=np.int32) if target_lengths is not None else None)
        )
        self._emit_tags = bool(emit_tags)
        super().__init__(handle, columns=columns, header=header, sep=sep, na_rep=na_rep)

    def _default_columns(self, batch: Any = None) -> tuple[str, ...]:
        return self.TAG_COLUMNS if self._emit_tags else self.CORE_COLUMNS

    @staticmethod
    def _lookup_names(
        indices: Types.UInt32Array,
        table: Types.BytesArray | None,
        prefix: bytes,
    ) -> Any:
        if table is not None and len(table) > 0 and int(indices.max()) < len(table):
            return table[indices]
        n_tbl = len(table) if table is not None else 0
        return [
            bytes(table[i]) if (table is not None and i < n_tbl) else (b"%s%d" % (prefix, i)) for i in indices.tolist()
        ]

    @staticmethod
    def _lookup_lengths(
        indices: Types.UInt32Array,
        table: Types.Int32Array | None,
        fallback: Types.Int32Array,
    ) -> Types.Int32Array:
        if table is None:
            return fallback
        if len(table) > 0 and int(indices.max()) < len(table):
            return table[indices]
        n_tbl = len(table)
        return np.array(
            [int(table[i]) if i < n_tbl else int(fallback[r]) for r, i in enumerate(indices.tolist())],
            dtype=np.int32,
        )

    def _extract_columns(self, batch: Any, names: tuple[str, ...]) -> dict[str, Any]:
        if not isinstance(batch, PairMatchBase):
            raise TypeError(f"PafWriter expects a PairMatchBase batch, got {type(batch).__name__}.")
        n = len(batch)
        needed = set(names)
        q_ivs = batch.query_intervals
        t_ivs = batch.target_intervals
        qi = batch.query_indices
        ti = batch.target_indices
        is_aligned = isinstance(batch, AlignedBase)
        out: dict[str, Any] = {}

        if "qname" in needed:
            out["qname"] = self._lookup_names(qi, self._q_ids, b"q")
        if "qlen" in needed:
            out["qlen"] = self._lookup_lengths(qi, self._q_lens, q_ivs.ends)
        if "qstart" in needed:
            out["qstart"] = q_ivs.starts
        if "qend" in needed:
            out["qend"] = q_ivs.ends
        if "strand" in needed:
            out["strand"] = np.where((q_ivs.strands < 0) ^ (t_ivs.strands < 0), b"-", b"+").astype("|S1", copy=False)
        if "tname" in needed:
            out["tname"] = self._lookup_names(ti, self._t_ids, b"t")
        if "tlen" in needed:
            out["tlen"] = self._lookup_lengths(ti, self._t_lens, t_ivs.ends)
        if "tstart" in needed:
            out["tstart"] = t_ivs.starts
        if "tend" in needed:
            out["tend"] = t_ivs.ends
        if "nmatch" in needed:
            out["nmatch"] = batch.matches if is_aligned else np.maximum(0, batch.scores)
        if "alen" in needed:
            span_max = np.maximum(q_ivs.ends - q_ivs.starts, t_ivs.ends - t_ivs.starts)
            out["alen"] = (
                np.maximum(batch.matches.astype(np.int64) + batch.mismatches + batch.gaps, span_max)
                if is_aligned
                else span_max
            )
        if "mapq" in needed:
            out["mapq"] = (
                batch.mapq
                if isinstance(batch, MappedBase) or hasattr(batch, "mapq")
                else np.full(n, 255, dtype=np.uint8)
            )
        if "NM" in needed:
            if is_aligned:
                out["NM"] = [b"NM:i:%d" % x for x in batch.edit_distances.astype(np.int64).tolist()]
            else:
                out["NM"] = self.const_column(b"", n, omit_if_empty=True)
        if "AS" in needed:
            out["AS"] = [b"AS:i:%d" % x for x in batch.scores.tolist()]
        if "cg" in needed:
            if is_aligned and batch.has_cigars:
                cig_strs = batch.cigars.to_bytes_list()
                out["cg"] = self.optional_trailing([(b"cg:Z:%s" % c) if (c and c != b"*") else b"" for c in cig_strs])
            else:
                out["cg"] = self.const_column(b"", n, omit_if_empty=True)
        return out
