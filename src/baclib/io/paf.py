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

from collections.abc import Buffer, Iterator, Sequence
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar

import numpy as np

from baclib.interval import Intervals, Strand
from baclib.io.base import BaseReader, BioFormat
from baclib.io.tsv import TsvWriter
from baclib.seq.align.base import AlignedBase, MappedBase, PairMatchBase
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pairwise import PairwiseAlignment, PairwiseAlignments
from baclib.seq.models import Seqs
from baclib.struct import Batch
from baclib.types import Types


class _BasePaf:
    r"""Shared [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) format constants."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.PAF
    __slots__ = ()


class PafReader(_BasePaf, BaseReader[PairwiseAlignment, PairwiseAlignments]):
    r"""Streaming and batch [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) ([Minimap2](https://github.com/lh3/minimap2)) reader producing `PairwiseAlignments`.

    Parses 12-column PAF records and optional `cg:Z:`, `NM:i:`, and `AS:i:` tags into
    [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batches with native
    0-based half-open query and target intervals.

    When `queries` and/or `targets` [`Seqs`][baclib.seq.models.Seqs] batches are supplied,
    sequence names in columns 1 and 6 are resolved directly to their integer row indices;
    otherwise, indices are assigned in first-seen order and can be retrieved alongside parsed
    alignments via [`parse_with_names`][baclib.io.paf.PafReader.parse_with_names].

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

    __slots__ = ("_queries", "_targets")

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
        if limit is not None and limit <= 0:
            return (
                PairwiseAlignments.empty(),
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
            )

        text = bytes(raw)
        if not text.strip():
            return (
                PairwiseAlignments.empty(),
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
            )

        q_map = {} if q_map is None else q_map
        t_map = {} if t_map is None else t_map
        q_names: list[bytes] = []
        q_seq_lens: list[int] = []
        t_names: list[bytes] = []
        t_seq_lens: list[int] = []

        raw_qnames: list[bytes] = []
        raw_tnames: list[bytes] = []
        q_idx_list: list[int] = []
        t_idx_list: list[int] = []
        qs_list: list[int] = []
        qe_list: list[int] = []
        qst_list: list[int] = []
        ts_list: list[int] = []
        te_list: list[int] = []
        matches_list: list[int] = []
        alen_list: list[int] = []
        mapq_list: list[int] = []
        nm_list: list[int] = []
        as_list: list[int] = []
        has_as_list: list[bool] = []
        cigar_strs: list[bytes] = []
        any_cigar = False

        for raw_ln in text.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith(b"#"):
                continue
            cols = ln.split(b"\t")
            if len(cols) < 12:
                raise ValueError(f"Malformed PAF line with {len(cols)} columns (expected >= 12).")
            qname, qlen_b, qs_b, qe_b, strand_b = cols[0], cols[1], cols[2], cols[3], cols[4]
            tname, tlen_b, ts_b, te_b, nmatch_b, alen_b, mq_b = (
                cols[5],
                cols[6],
                cols[7],
                cols[8],
                cols[9],
                cols[10],
                cols[11],
            )
            if queries is not None:
                raw_qnames.append(qname)
            else:
                qi_opt = q_map.get(qname)
                if qi_opt is None:
                    qi = len(q_map)
                    q_map[qname] = qi
                    q_names.append(qname)
                    q_seq_lens.append(int(qlen_b))
                else:
                    qi = qi_opt
                q_idx_list.append(qi)

            if targets is not None:
                raw_tnames.append(tname)
            else:
                ti_opt = t_map.get(tname)
                if ti_opt is None:
                    ti = len(t_map)
                    t_map[tname] = ti
                    t_names.append(tname)
                    t_seq_lens.append(int(tlen_b))
                else:
                    ti = ti_opt
                t_idx_list.append(ti)

            qs, qe = int(qs_b), int(qe_b)
            ts, te = int(ts_b), int(te_b)
            nmatch, alen = int(nmatch_b), int(alen_b)
            mq = max(0, min(255, int(mq_b)))
            st_i = int(Strand.REVERSE) if strand_b == b"-" else int(Strand.FORWARD)

            nm_val = -1
            as_val = 0
            has_as = False
            cg_val = b"*"
            for tag in cols[12:]:
                if tag.startswith(b"cg:Z:"):
                    cg_val = tag[5:] or b"*"
                    if cg_val != b"*":
                        any_cigar = True
                elif tag.startswith(b"NM:i:"):
                    nm_val = int(tag[5:])
                elif tag.startswith(b"AS:i:"):
                    as_val = int(tag[5:])
                    has_as = True

            qs_list.append(qs)
            qe_list.append(qe)
            qst_list.append(st_i)
            ts_list.append(ts)
            te_list.append(te)
            matches_list.append(nmatch)
            alen_list.append(alen)
            mapq_list.append(mq)
            nm_list.append(nm_val)
            as_list.append(as_val)
            has_as_list.append(has_as)
            cigar_strs.append(cg_val)

            if limit is not None and len(qs_list) >= limit:
                break

        n = len(qs_list)
        if n == 0:
            return (
                PairwiseAlignments.empty(),
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
                Types.EMPTY_BYTES,
                Types.EMPTY_I32,
            )

        q_indices = (
            queries.index(raw_qnames).astype(np.uint32)
            if queries is not None
            else np.array(q_idx_list, dtype=np.uint32)
        )
        t_indices = (
            targets.index(raw_tnames).astype(np.uint32)
            if targets is not None
            else np.array(t_idx_list, dtype=np.uint32)
        )

        qs_arr = np.array(qs_list, dtype=np.int32)
        qe_arr = np.array(qe_list, dtype=np.int32)
        ts_arr = np.array(ts_list, dtype=np.int32)
        te_arr = np.array(te_list, dtype=np.int32)
        matches_arr = np.array(matches_list, dtype=np.int32)
        alen_arr = np.array(alen_list, dtype=np.int32)
        nm_arr = np.array(nm_list, dtype=np.int32)
        as_arr = np.array(as_list, dtype=np.int32)
        has_as_arr = np.array(has_as_list, dtype=np.bool_)

        cigars = Cigars.parse(cigar_strs) if any_cigar else Cigars.unannotated(n)
        q_span = qe_arr - qs_arr
        t_span = te_arr - ts_arr
        geom_gaps = np.maximum(0, 2 * alen_arr - q_span - t_span)
        if any_cigar:
            has_cig = cigars.lengths > 0
            cig_aln = cigars.alignment_lengths
            cig_gaps = np.maximum(0, 2 * cig_aln - cigars.query_lengths - cigars.target_lengths)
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
            mapq=np.array(mapq_list, dtype=np.uint8),
            query_intervals=Intervals(qs_arr, qe_arr, np.array(qst_list, dtype=np.int8)),
            target_intervals=Intervals(ts_arr, te_arr, np.full(n, int(Strand.FORWARD), dtype=np.int8)),
            cigars=cigars,
        )

        out_q_ids = (
            queries.ids if queries is not None else (np.array(q_names, dtype="S") if q_names else Types.EMPTY_BYTES)
        )
        out_q_lens = queries.lengths if queries is not None else np.array(q_seq_lens, dtype=np.int32)
        out_t_ids = (
            targets.ids if targets is not None else (np.array(t_names, dtype="S") if t_names else Types.EMPTY_BYTES)
        )
        out_t_lens = targets.lengths if targets is not None else np.array(t_seq_lens, dtype=np.int32)
        return alns, out_q_ids, out_q_lens, out_t_ids, out_t_lens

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

    def _iter_records(self) -> Iterator[PairwiseAlignment]:
        q_map: dict[bytes, int] | None = {} if self._queries is None else None
        t_map: dict[bytes, int] | None = {} if self._targets is None else None
        for block in self._iter_line_chunks():
            yield from self._parse_with_maps(
                block,
                queries=self._queries,
                targets=self._targets,
                q_map=q_map,
                t_map=t_map,
            )[0]

    def load(self, limit: int | None = None) -> PairwiseAlignments:
        r"""Load the [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) stream into a contiguous `PairwiseAlignments` batch.

        Args:
            limit: Maximum number of alignment records to load (`None` loads all records).

        Returns:
            Contiguous [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments]
            batch.
        """
        if limit is not None and limit <= 0:
            return PairwiseAlignments.empty()
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes(), queries=self._queries, targets=self._targets)
        return super().load(limit=limit)


class PafWriter(_BasePaf, TsvWriter[Any, Batch[Any]]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [PAF](https://github.com/lh3/miniasm/blob/master/PAF.md) writer subclassing `TsvWriter` for `PairMatchBase` mappings and alignments.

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
