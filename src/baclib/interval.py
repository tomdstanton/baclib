r"""Genomic intervals, strand orientations, and [Rust](https://www.rust-lang.org/)-accelerated [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) spatial operations.

Every genomic interval in baclib (coding sequences such as dnaA, recA, cirA, polycistronic operons,
insertion sequences, promoter motifs, and alignment hits along replicons like NC_000913.3) uses the
0-based, half-open [start, end) convention shared by Python slicing and
[BED](https://en.wikipedia.org/wiki/BED_(file_format)) files:

- The base-pair length of an interval $[a, b)$ is $b - a$ (empty when $a = b$).
- Two non-empty intervals $[a_1, b_1)$ and $[a_2, b_2)$ overlap if and only if
  $a_1 < b_2 \land a_2 < b_1$.
- Two intervals are adjacent when $b_1 = a_2$ and merge under gap tolerance $g \ge 0$ whenever
  $a_2 \le b_1 + g$.

[`Intervals`][baclib.interval.Intervals] stores `starts`, `ends`, and `strands` as parallel
C-contiguous [NumPy](https://numpy.org/) arrays backed by Rust spatial kernels: an implicit max-end
augmented [interval tree](https://en.wikipedia.org/wiki/Interval_tree) (`overlaps`), an
$O(N \log N)$ [sweep-line](https://en.wikipedia.org/wiki/Sweep_line_algorithm) merger (`merge`),
and exact $O(N \log N)$ [weighted interval scheduling](https://en.wikipedia.org/wiki/Interval_scheduling#Weighted)
(`select_non_overlapping`). Single-record indexing yields zero-copy
[`Interval`][baclib.interval.Interval] cursors with [`Strand`][baclib.interval.Strand] orientation.

Examples:
    Represent operon gene spans on NC_000913.3, merge adjacent features, query overlaps against
    candidate motifs, and select maximum-weight non-overlapping calls:

    ```python
    import numpy as np
    from baclib.interval import Intervals, Strand

    # Three CDS intervals (e.g. adjacent operon genes plus a downstream locus)
    genes = Intervals(
        starts=np.array([100, 350, 900], dtype=np.int32),
        ends=np.array([350, 700, 1200], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )
    assert genes.lengths.tolist() == [250, 350, 300]
    assert len(genes[0]) == 250 and genes[2].strand is Strand.REVERSE

    # Coalesce book-ended operon genes into a single span
    merged = genes.merge(max_gap=0)
    assert merged.starts.tolist() == [100, 900]
    assert merged.ends.tolist() == [700, 1200]

    # Query overlaps against a promoter/motif batch
    motifs = Intervals(
        starts=np.array([200, 750], dtype=np.int32),
        ends=np.array([220, 950], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )
    g_idx, m_idx = genes.overlaps(motifs, strand_aware=True)
    assert g_idx.tolist() == [0, 2] and m_idx.tolist() == [0, 1]
    ```
"""

from collections.abc import Sequence
from enum import IntEnum
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib._native.loader import Native
from baclib.struct import Batch, Column, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class Strand(IntEnum):
    r"""Signed 8-bit integer enum encoding genomic strand orientation (+1, -1, or 0).

    Compatible with [NumPy](https://numpy.org/) signed 8-bit columns (`Intervals.strands`) and
    direct sign negation (`-Strand.FORWARD == Strand.REVERSE`).

    Attributes:
        FORWARD: Forward (sense / Watson) strand (+1).
        REVERSE: Reverse (antisense / Crick) strand (-1).
        UNSTRANDED: Unstranded, bidirectional, or unknown orientation (0).
    """

    FORWARD = 1
    REVERSE = -1
    UNSTRANDED = 0

    @classmethod
    def parse_bytes(cls, raw: bytes | np.bytes_, *, strict: bool = False) -> Strand:
        r"""Parse single-byte ASCII strand notation (`b"+"`, `b"-"`, or `b"."`) into a `Strand`.

        Args:
            raw: Single-byte ASCII strand token (such as a [GFF3](https://en.wikipedia.org/wiki/General_feature_format)
                or [BED](https://en.wikipedia.org/wiki/BED_(file_format)) strand value).
            strict: If `True`, raise `ValueError` on unrecognized tokens; if `False`, map them to
                `Strand.UNSTRANDED`.

        Returns:
            Parsed [`Strand`][baclib.interval.Strand] enum member.

        Raises:
            ValueError: If `strict` is `True` and `raw` is not one of `b"+"`, `b"-"`, `b"."`,
                `b""`, or `b"?"`.
        """
        match bytes(raw):
            case b"+":
                return cls.FORWARD
            case b"-":
                return cls.REVERSE
            case b"." | b"" | b"?":
                return cls.UNSTRANDED
            case _ if not strict:
                return cls.UNSTRANDED
            case other:
                raise ValueError(f"Invalid strand byte string: {other!r}")

    @classmethod
    def parse(cls, raw: Any) -> Strand:
        r"""Parse loose scalar strand tokens (`+`, `-`, `1`, `-1`, `forward`, `reverse`, `plus`, `minus`) into `Strand`."""
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, (int, np.integer)):
            val = int(raw)
            return cls.FORWARD if val > 0 else (cls.REVERSE if val < 0 else cls.UNSTRANDED)
        if isinstance(raw, (bytes, bytearray, np.bytes_)):
            tok = bytes(raw).strip().lower()
            if tok in (b"+", b"1", b"+1", b"f", b"fwd", b"forward", b"plus", b"sense"):
                return cls.FORWARD
            if tok in (b"-", b"-1", b"r", b"rev", b"reverse", b"minus", b"antisense"):
                return cls.REVERSE
            return cls.UNSTRANDED
        if isinstance(raw, str):
            tok_s = raw.strip().lower()
            if tok_s in ("+", "1", "+1", "f", "fwd", "forward", "plus", "sense"):
                return cls.FORWARD
            if tok_s in ("-", "-1", "r", "rev", "reverse", "minus", "antisense"):
                return cls.REVERSE
        return cls.UNSTRANDED

    def __bytes__(self) -> bytes:
        r"""Return the single-byte ASCII strand symbol (`b'+'`, `b'-'`, or `b'.'`)."""
        return (b".", b"+", b"-")[self]

    def __str__(self) -> str:
        r"""Return the single-character ASCII strand symbol (`'+'`, `'-'`, or `'.'`)."""
        return (".", "+", "-")[self]


# Classes --------------------------------------------------------------------------------------------------------------
class Interval(View["Intervals"]):
    r"""Immutable zero-copy cursor over a single 0-based half-open [start, end) span in [`Intervals`][baclib.interval.Intervals].

    Exposes scalar [`Column`][baclib.struct.Column] accessors for `start`, `end`, and `strand`
    without copying the backing [NumPy](https://numpy.org/) arrays.

    Attributes:
        start: Zero-based inclusive start coordinate (`Intervals.starts[i]`).
        end: Zero-based exclusive end coordinate (`Intervals.ends[i]`).
        strand: Genomic strand orientation (`Strand(Intervals.strands[i])`).
    """

    __slots__ = ()
    _batch: Intervals
    start: Column[int] = Column("starts", int)
    end: Column[int] = Column("ends", int)
    strand: Column[Strand] = Column("strands", Strand)

    def __init__(
        self,
        start: int,
        end: int,
        strand: Strand | int = Strand.UNSTRANDED,
    ) -> None:
        self._bind_row(start=int(start), end=int(end), strand=int(strand))

    def __len__(self) -> int:
        r"""Return the interval span length in base pairs (`end - start`)."""
        return int(self._batch.ends[self._index] - self._batch.starts[self._index])


class Intervals(Batch[Interval]):
    r"""[Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) batch of 0-based half-open [start, end) genomic intervals.

    Stores parallel `starts`, `ends`, and `strands` columns for bulk coordinate transforms and
    [Rust](https://www.rust-lang.org/) spatial algorithms: implicit
    [interval trees](https://en.wikipedia.org/wiki/Interval_tree) (`overlaps`),
    [sweep-line](https://en.wikipedia.org/wiki/Sweep_line_algorithm) coalescing (`merge`), and
    exact [weighted interval scheduling](https://en.wikipedia.org/wiki/Interval_scheduling#Weighted)
    (`select_non_overlapping`).

    Attributes:
        starts: Zero-based inclusive start coordinates.
        ends: Zero-based exclusive end coordinates.
        strands: [`Strand`][baclib.interval.Strand] orientations (+1, -1, 0).

    Examples:
        Construct a batch of intervals and inspect vectorized lengths and single-record cursors:

        ```python
        import numpy as np
        from baclib.interval import Intervals, Strand

        iv = Intervals(
            starts=np.array([190, 337], dtype=np.int32),
            ends=np.array([255, 2799], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.FORWARD], dtype=np.int8),
        )
        assert len(iv) == 2
        assert iv.lengths.tolist() == [65, 2462]
        assert iv[1].start == 337 and iv[1].end == 2799
        ```
    """

    starts: Types.Int32Array
    ends: Types.Int32Array
    strands: Types.Int8Array

    @classmethod
    def unstranded(
        cls,
        starts: Types.Int32Array | Sequence[int],
        ends: Types.Int32Array | Sequence[int],
    ) -> Self:
        r"""Construct an unstranded (`Strand.UNSTRANDED`) `Intervals` batch from `(starts, ends)`."""
        s = np.ascontiguousarray(starts, dtype=np.int32).ravel()
        e = np.ascontiguousarray(ends, dtype=np.int32).ravel()
        return cls(starts=s, ends=e, strands=np.zeros(len(s), dtype=np.int8))

    @property
    def lengths(self) -> Types.Int32Array:
        r"""Per-interval lengths in base pairs (`ends - starts`)."""
        return self.ends - self.starts

    def overlaps(
        self,
        other: Intervals,
        *,
        strand_aware: bool = False,
        seq_ids_self: Types.Int32Array | Types.UInt32Array | None = None,
        seq_ids_other: Types.Int32Array | Types.UInt32Array | None = None,
    ) -> tuple[Types.Int32Array, Types.Int32Array]:
        r"""Find all overlapping `(idx_self, idx_other)` interval pairs using a [Rust](https://www.rust-lang.org/) implicit [interval tree](https://en.wikipedia.org/wiki/Interval_tree).

        Partitions `other` by contig ID (when `seq_ids_*` are supplied), sorts each contig's target
        intervals by start coordinate, augments them in place into an implicit `max_end` binary
        tree ([cgranges](https://github.com/lh3/cgranges) IITree; Li, 2018), and queries `self` in
        parallel. Two non-empty intervals $[a_1, b_1)$ and $[a_2, b_2)$ overlap iff
        $a_1 < b_2 \land a_2 < b_1$. Runs in $O((N + M) \log M + K)$ time for
        $N = \lvert\text{self}\rvert$, $M = \lvert\text{other}\rvert$, and $K$ intersecting pairs.

        Args:
            other: Target [`Intervals`][baclib.interval.Intervals] batch to index and intersect against.
            strand_aware: If `True`, require compatible strands (`s_a == s_b`, or either interval is
                `Strand.UNSTRANDED`). If `False`, ignore strand signs.
            seq_ids_self: Optional contig or replicon IDs of length `len(self)` restricting overlaps
                to matching contigs.
            seq_ids_other: Optional contig or replicon IDs of length `len(other)`.

        Returns:
            Pair `(idx_self, idx_other)` of length-$K$ arrays giving 0-based indices into `self`
            and `other` for every overlapping pair.

        Raises:
            ValueError: If `seq_ids_self` does not match `len(self)` or `seq_ids_other` does not
                match `len(other)`.

        References:
            - Li, H. (2018). cgranges: fast genomic interval overlap queries via implicit augmented
              interval trees (IITree).

        Examples:
            Intersect annotated genes on two replicons (0 = chromosome, 1 = plasmid) with query
            regions:

            ```python
            import numpy as np
            from baclib.interval import Intervals, Strand

            genes = Intervals(
                starts=np.array([100, 500, 100], dtype=np.int32),
                ends=np.array([400, 800, 300], dtype=np.int32),
                strands=np.array([Strand.FORWARD, Strand.REVERSE, Strand.FORWARD], dtype=np.int8),
            )
            probes = Intervals(
                starts=np.array([250, 250], dtype=np.int32),
                ends=np.array([350, 350], dtype=np.int32),
                strands=np.array([Strand.FORWARD, Strand.FORWARD], dtype=np.int8),
            )
            a, b = genes.overlaps(
                probes,
                seq_ids_self=np.array([0, 0, 1], dtype=np.int32),
                seq_ids_other=np.array([0, 1], dtype=np.int32),
            )
            assert a.tolist() == [0, 2] and b.tolist() == [0, 1]
            ```
        """
        if len(self) == 0 or len(other) == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32
        ca: Types.Int32Array | None = None
        cb: Types.Int32Array | None = None
        if seq_ids_self is not None:
            ca = np.ascontiguousarray(seq_ids_self, dtype=np.int32).ravel()
            if len(ca) != len(self):
                raise ValueError(f"seq_ids_self length ({len(ca)}) must match len(self) ({len(self)}).")
        if seq_ids_other is not None:
            cb = np.ascontiguousarray(seq_ids_other, dtype=np.int32).ravel()
            if len(cb) != len(other):
                raise ValueError(f"seq_ids_other length ({len(cb)}) must match len(other) ({len(other)}).")
        return Native.intervals_overlaps(self, ca, other, cb, bool(strand_aware))

    @overload
    def merge(
        self,
        *,
        seq_ids: None = None,
        max_gap: int = 0,
        strand_aware: bool = False,
    ) -> Self: ...

    @overload
    def merge(
        self,
        *,
        seq_ids: Types.Int32Array | Types.UInt32Array,
        max_gap: int = 0,
        strand_aware: bool = False,
    ) -> tuple[Self, Types.Int32Array]: ...

    def merge(
        self,
        *,
        seq_ids: Types.Int32Array | Types.UInt32Array | None = None,
        max_gap: int = 0,
        strand_aware: bool = False,
    ) -> Self | tuple[Self, Types.Int32Array]:
        r"""Coalesce overlapping or nearby intervals separated by at most `max_gap` bp in $O(N \log N)$ time.

        Performs an $O(N \log N)$ [sweep-line](https://en.wikipedia.org/wiki/Sweep_line_algorithm)
        sort-and-merge in [Rust](https://www.rust-lang.org/) per contig (and optionally strand),
        coalescing consecutive intervals whenever $a_{\text{next}} \le b_{\text{cur}} + \text{max\_gap}$.

        Args:
            seq_ids: Optional contig or replicon IDs of length `len(self)`. When provided,
                intervals merge independently per contig and merged contig IDs are returned.
            max_gap: Maximum allowed gap in base pairs between adjacent intervals to merge (0
                merges overlapping and adjacent intervals).
            strand_aware: If `True`, partition the sweep by strand so forward and reverse intervals
                never merge; if `False`, ignore strand boundaries.

        Returns:
            Merged `Intervals` batch when `seq_ids` is `None`, or `(merged, merged_seq_ids)` with
            contig IDs aligned to `merged`.

        Raises:
            ValueError: If `seq_ids` is provided and its length does not match `len(self)`.

        Examples:
            Collapse blocks separated by $\le 50$ bp while keeping opposite strands separate:

            ```python
            import numpy as np
            from baclib.interval import Intervals, Strand

            iv = Intervals(
                starts=np.array([100, 320, 340], dtype=np.int32),
                ends=np.array([300, 500, 600], dtype=np.int32),
                strands=np.array([Strand.FORWARD, Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
            )
            merged, cids = iv.merge(
                seq_ids=np.array([0, 0, 0], dtype=np.int32),
                max_gap=50,
                strand_aware=True,
            )
            assert merged.starts.tolist() == [340, 100] or merged.starts.tolist() == [100, 340]
            assert len(merged) == 2 and len(cids) == 2
            ```
        """
        if len(self) == 0:
            empty_iv = self.empty()
            return empty_iv if seq_ids is None else (empty_iv, Types.EMPTY_I32)
        c_arr: Types.Int32Array | None = None
        if seq_ids is not None:
            c_arr = np.ascontiguousarray(seq_ids, dtype=np.int32).ravel()
            if len(c_arr) != len(self):
                raise ValueError(f"seq_ids length ({len(c_arr)}) must match len(self) ({len(self)}).")
        merged, out_c = Native.intervals_merge(self, c_arr, int(max_gap), bool(strand_aware), type(self))
        return merged if seq_ids is None else (merged, out_c)

    def select_non_overlapping(
        self,
        scores: Types.Float64Array | Types.Float32Array | Sequence[float],
        *,
        max_overlap: int = 0,
        seq_ids: Types.Int32Array | Types.UInt32Array | Sequence[int] | None = None,
        strand_aware: bool = False,
    ) -> Types.Int32Array:
        r"""Select an exact maximum-weight subset of intervals overlapping by at most `max_overlap` bp.

        Solves [weighted interval scheduling](https://en.wikipedia.org/wiki/Interval_scheduling#Weighted)
        in $O(N \log N)$ time via [Rust](https://www.rust-lang.org/)
        [dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming) over end-sorted
        intervals within each partition (Kleinberg & Tardos, 2006), using binary search to locate
        the rightmost predecessor ending at or before $a_i + \delta$ where
        $\delta = \max(\text{max\_overlap}, 0)$. Intervals with empty span or non-positive/NaN
        weight are discarded; positive-weight intervals with length at most $\delta$ cannot violate
        the overlap constraint and are retained automatically. Used for resolving overlapping
        bacterial [ORF](https://en.wikipedia.org/wiki/Open_reading_frame) candidates, domain hits,
        or synteny anchors.

        Args:
            scores: Per-interval scalar weights of length `len(self)`.
            max_overlap: Maximum permitted base-pair overlap $\delta \ge 0$ between kept intervals
                (for example 4 bp for ATGA start/stop translational coupling).
            seq_ids: Optional contig or replicon IDs of length `len(self)` so scheduling runs
                independently per replicon.
            strand_aware: If `True` (and no positive-weight interval is `Strand.UNSTRANDED`),
                schedule forward and reverse strands independently.

        Returns:
            Zero-based indices into `self` forming a maximum-weight compatible subset.

        Raises:
            ValueError: If `scores` or `seq_ids` does not match `len(self)`.

        References:
            - Kleinberg, J. & Tardos, E. (2006). *Algorithm Design*, Section 6.1: Weighted Interval
              Scheduling. Pearson.

        Examples:
            Resolve competing candidate ORFs on a locus where two non-overlapping genes outscore a
            single bridging false-positive ORF:

            ```python
            import numpy as np
            from baclib.interval import Intervals, Strand

            candidates = Intervals(
                starts=np.array([0, 200, 450], dtype=np.int32),
                ends=np.array([400, 600, 850], dtype=np.int32),
                strands=np.array([Strand.FORWARD, Strand.FORWARD, Strand.FORWARD], dtype=np.int8),
            )
            scores = np.array([50.0, 80.0, 50.0], dtype=np.float64)
            keep = candidates.select_non_overlapping(scores, max_overlap=0)
            assert sorted(keep.tolist()) == [0, 2]
            ```
        """
        if len(self) == 0:
            return Types.EMPTY_I32
        sc_arr = np.ascontiguousarray(scores, dtype=np.float64).ravel()
        if len(sc_arr) != len(self):
            raise ValueError(f"scores length ({len(sc_arr)}) must match len(self) ({len(self)}).")
        c_arr: Types.Int32Array | None = None
        if seq_ids is not None:
            c_arr = np.ascontiguousarray(seq_ids, dtype=np.int32).ravel()
            if len(c_arr) != len(self):
                raise ValueError(f"seq_ids length ({len(c_arr)}) must match len(self) ({len(self)}).")
        return Native.intervals_select_non_overlapping(self, c_arr, sc_arr, int(max_overlap), bool(strand_aware))


class LocusBase:
    r"""Zero-slot (`__slots__ = ()`) mixin equipping single-locus genomic batches with spatial and extraction operations.

    Subclasses expose a 1-to-1 [`Intervals`][baclib.interval.Intervals] batch (as a stored field or
    synthesized `@property`, such as on [`Variants`][baclib.seq.variants.Variants],
    [`Indels`][baclib.seq.align.pileup.Indels], and [`Breakpoints`][baclib.seq.align.mapper.Breakpoints])
    and optionally name their 0-based parent-sequence index column via `_seq_index_field`. Provides
    zero-copy `starts`, `ends`, and `strands` shortcuts, contig-aware overlap queries (`overlaps`,
    `overlapping`), exact $O(N \log N)$ weighted non-overlapping scheduling
    (`select_non_overlapping`), and oriented sub-sequence extraction (`extract_sequences`).
    """

    __slots__ = ()
    _seq_index_field: ClassVar[str | None] = None
    _score_field: ClassVar[str | None] = None
    _score_shift_positive: ClassVar[bool] = False

    def __len__(self) -> int:
        r"""Number of loci in this batch."""
        raise NotImplementedError

    def __getitem__(self, item: Any) -> Any:
        r"""Index or slice loci from this batch."""
        raise NotImplementedError

    @property
    def intervals(self) -> Intervals:
        r"""1-to-1 0-based half-open [`Intervals`][baclib.interval.Intervals] for every locus in this batch."""
        raise NotImplementedError

    @property
    def locus_seq_indices(self) -> Types.UInt32Array | None:
        r"""Optional parent sequence/contig index array referenced by `_seq_index_field`."""
        return None if (f := self._seq_index_field) is None else getattr(self, f)

    @property
    def starts(self) -> Types.Int32Array:
        r"""Zero-based inclusive start coordinates (`self.intervals.starts`)."""
        return self.intervals.starts

    @property
    def ends(self) -> Types.Int32Array:
        r"""Zero-based exclusive end coordinates (`self.intervals.ends`)."""
        return self.intervals.ends

    @property
    def strands(self) -> Types.Int8Array:
        r"""[`Strand`][baclib.interval.Strand] orientations (`self.intervals.strands`)."""
        return self.intervals.strands

    def overlaps(
        self,
        other: LocusBase | Intervals,
        *,
        strand_aware: bool = False,
        seq_ids_self: Types.Int32Array | Types.UInt32Array | None = None,
        seq_ids_other: Types.Int32Array | Types.UInt32Array | None = None,
    ) -> tuple[Types.Int32Array, Types.Int32Array]:
        r"""Find all overlapping `(idx_self, idx_other)` locus pairs via [Rust](https://www.rust-lang.org/) implicit [interval trees](https://en.wikipedia.org/wiki/Interval_tree).

        Automatically passes `self.locus_seq_indices` and `other.locus_seq_indices` into
        [`Intervals.overlaps`][baclib.interval.Intervals.overlaps] so loci on distinct contigs
        never collide.

        Args:
            other: Target [`LocusBase`][baclib.interval.LocusBase] or
                [`Intervals`][baclib.interval.Intervals] batch.
            strand_aware: If `True`, require compatible strands (`s_a == s_b`, or either locus is
                `Strand.UNSTRANDED`).
            seq_ids_self: Optional override for 0-based contig/sequence IDs of `self`.
            seq_ids_other: Optional override for 0-based contig/sequence IDs of `other`.

        Returns:
            Pair `(idx_self, idx_other)` listing every intersecting pair.

        Raises:
            ValueError: If an unindexed locus batch is intersected against a multi-contig batch
                without explicit `seq_ids_self` / `seq_ids_other`.
        """
        other_iv = other if isinstance(other, Intervals) else other.intervals
        eff_a = self.locus_seq_indices if seq_ids_self is None else seq_ids_self
        eff_b = (
            (other.locus_seq_indices if isinstance(other, LocusBase) else None)
            if seq_ids_other is None
            else seq_ids_other
        )
        if (eff_a is None) != (eff_b is None):
            present = eff_a if eff_a is not None else eff_b
            if present is not None and len(present) > 0 and int(np.max(present)) > 0:
                raise ValueError(
                    "Explicit seq_ids_self/seq_ids_other required when intersecting unindexed loci against multi-contig loci."
                )
        return self.intervals.overlaps(other_iv, strand_aware=strand_aware, seq_ids_self=eff_a, seq_ids_other=eff_b)

    def overlapping(
        self,
        other: LocusBase | Intervals,
        *,
        strand_aware: bool = False,
        invert: bool = False,
        seq_ids_self: Types.Int32Array | Types.UInt32Array | None = None,
        seq_ids_other: Types.Int32Array | Types.UInt32Array | None = None,
    ) -> Self:
        r"""Filter `self` to loci overlapping `other` (or non-overlapping loci when `invert=True`).

        Preserves original row order in $O((N + M) \log M + K)$ time. For example,
        `variants.overlapping(genes)` retains genic calls while
        `variants.overlapping(genes, invert=True)` retains strictly intergenic calls.

        Args:
            other: Target [`LocusBase`][baclib.interval.LocusBase] or
                [`Intervals`][baclib.interval.Intervals] batch.
            strand_aware: If `True`, require compatible strands.
            invert: If `True`, retain loci that do *not* overlap any interval in `other`.
            seq_ids_self: Optional override for 0-based contig/sequence IDs of `self`.
            seq_ids_other: Optional override for 0-based contig/sequence IDs of `other`.

        Returns:
            Filtered sub-batch of the same type as `self`.
        """
        n = len(self)
        if n == 0:
            return self
        idx_a, _ = self.overlaps(
            other,
            strand_aware=strand_aware,
            seq_ids_self=seq_ids_self,
            seq_ids_other=seq_ids_other,
        )
        mask = np.zeros(n, dtype=np.bool_)
        if len(idx_a) > 0:
            mask[idx_a] = True
        return self[~mask] if invert else self[mask]

    def select_non_overlapping(
        self,
        scores: Types.Float32Array | Types.Float64Array | Sequence[float] | None = None,
        *,
        max_overlap: int = 0,
        strand_aware: bool = False,
        seq_ids: Types.Int32Array | Types.UInt32Array | Sequence[int] | None = None,
    ) -> Self:
        r"""Select an exact maximum-weight subset of loci per sequence overlapping by at most `max_overlap` bp.

        Delegates to [`Intervals.select_non_overlapping`][baclib.interval.Intervals.select_non_overlapping]
        in $O(N \log N)$ time per contig. When `scores` is `None`, uses `_score_field` (shifting
        non-positive finite scores strictly above 0 when `_score_shift_positive` is `True`) or falls
        back to interval base-pair lengths.

        Args:
            scores: Optional per-locus scalar weights.
            max_overlap: Maximum permitted base-pair overlap between two retained loci.
            strand_aware: If `True`, schedule forward and reverse strands independently.
            seq_ids: Optional override for per-locus contig/sequence IDs (uses `locus_seq_indices`
                when `None`).

        Returns:
            Filtered sub-batch containing the maximum-weight compatible loci.
        """
        if len(self) == 0:
            return self
        if scores is not None:
            w = np.ascontiguousarray(scores, dtype=np.float64).ravel()
        elif (sf := self._score_field) is not None:
            w = np.ascontiguousarray(getattr(self, sf), dtype=np.float64).ravel()
            if self._score_shift_positive and len(w) > 0:
                finite = np.isfinite(w)
                if bool(np.any(finite)) and (min_sc := float(np.min(w[finite]))) <= 0.0:
                    w = w + (abs(min_sc) + 1.0)
        else:
            w = self.intervals.lengths.astype(np.float64)
        eff_seq = self.locus_seq_indices if seq_ids is None else np.ascontiguousarray(seq_ids, dtype=np.int32).ravel()
        kept = self.intervals.select_non_overlapping(
            w,
            max_overlap=int(max_overlap),
            seq_ids=eff_seq,
            strand_aware=bool(strand_aware),
        )
        return self[kept]

    def extract_sequences(
        self,
        seqs: Any,
        new_ids: tuple[bytes, ...] | Types.BytesArray | list[bytes] | None = None,
        *,
        alphabet: Any = None,
        seq_indices: Types.Int32Array | Types.UInt32Array | Sequence[int] | None = None,
    ) -> Any:
        r"""Extract oriented sub-sequences for every locus in `self` from `seqs` (or `Reads`).

        Delegates to `seqs.extract(...)`, handling reverse complementation on `Strand.REVERSE`,
        circular origin wrap-around when `end > len(parent)`, and
        [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) quality extraction when `seqs` is
        a [`Reads`][baclib.seq.reads.models.Reads] batch.

        Args:
            seqs: Parent [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.reads.models.Reads] batch.
            new_ids: Optional byte identifiers for the extracted sub-sequences.
            alphabet: Optional complement-capable [`Alphabet`][baclib.seq.alphabet.Alphabet] override
                (uses `Alphabet.DNA` when `None`).
            seq_indices: Optional 0-based parent sequence indices (uses `locus_seq_indices`, or all
                0 when `len(seqs) <= 1`).

        Returns:
            Extracted [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.reads.models.Reads] batch
            aligned 1-to-1 with `self`.

        Raises:
            ValueError: If `self` has no `_seq_index_field` and `seq_indices` is omitted for a
                multi-sequence `seqs` batch.
        """
        raw_idx = self.locus_seq_indices if seq_indices is None else seq_indices
        if raw_idx is None:
            if len(self) > 0 and len(seqs) > 1:
                raise ValueError(
                    f"{type(self).__name__} has no sequence index column; pass seq_indices= when extracting from multi-sequence batches."
                )
            idx_i32 = np.zeros(len(self), dtype=np.int32)
        else:
            idx_i32 = np.ascontiguousarray(raw_idx, dtype=np.int32).ravel()
        iv = self.intervals
        if alphabet is None:
            return seqs.extract(idx_i32, iv.starts, iv.ends, iv.strands, new_ids=new_ids)
        return seqs.extract(idx_i32, iv.starts, iv.ends, iv.strands, new_ids=new_ids, alphabet=alphabet)
