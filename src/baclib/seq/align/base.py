r"""Orthogonal zero-slot mixins (`PairMatchBase`, `MappedBase`, `AlignedBase`) for sequence mappings and alignments.

In computational genomics (Li, 2016, 2018), genomic coordinate mapping and base-level sequence
alignment are distinct, composable properties:

- [`PairMatchBase`][baclib.seq.align.base.PairMatchBase]: Shared interval-correspondence contract
  (`query_indices`, `target_indices`, `scores`, `query_intervals`, `target_intervals`) providing
  vectorized `strands`, per-query best-hit selection (`top_hits`), and paired sequence gathering
  (`extract_sequences`).
- [`MappedBase`][baclib.seq.align.base.MappedBase]: Genomic locus-placement mixin (`mapq`,
  `is_primary`, `primary()`, `filter_mapq()`) shared by coordinate-only
  [`Chains`][baclib.seq.align.chaining.Chains] and full
  [`ReadMappings`][baclib.seq.align.mapper.ReadMappings].
- [`AlignedBase`][baclib.seq.align.base.AlignedBase]: Base- or state-level edit-path mixin
  (`matches`, `mismatches`, `gaps`, `cigars`, `has_cigars`, `edit_distances`, `pidents`,
  `left_normalize()`, `pileup()`) shared by
  [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments],
  [`HmmHits`][baclib.seq.align.hmm.HmmHits], and
  [`ReadMappings`][baclib.seq.align.mapper.ReadMappings].

Examples:
    Verify orthogonal `AlignedBase` and `MappedBase` capabilities on pairwise alignments:

    ```python
    from baclib.seq.align.base import AlignedBase, PairMatchBase
    from baclib.seq.align.pairwise import PairwiseAligner
    from baclib.seq.align.score import SubstitutionMatrix
    from baclib.seq.models import Seqs

    q = Seqs.from_parts([b"q0"], [b"ACGTACGTACGTACGT"])
    t = Seqs.from_parts([b"t0"], [b"ACGTACGTATGTACGT"])
    alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, emit_cigar=True)(q, t)
    assert isinstance(alns, AlignedBase) and isinstance(alns, PairMatchBase)
    assert int(alns.edit_distances[0]) == 1 and float(alns.pidents[0]) > 90.0
    ```
"""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np

from baclib._native.variants import NativeVariants
from baclib.interval import Intervals, Strand
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pileup import IntervalCoverages, Pileups
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.types import Types


class PairMatchBase:
    r"""Zero-slot (`__slots__ = ()`) mixin shared across interval-paired sequence hit batches.

    Equips [`Batch`][baclib.struct.Batch] and [`RaggedBatch`][baclib.struct.RaggedBatch] containers
    holding `(query_indices, target_indices, scores, query_intervals, target_intervals)` with
    unified `_input_index_fields`, strand extraction, best-hit selection per query, and matched
    sequence gathering.
    """

    __slots__ = ()

    @property
    def query_indices(self) -> Types.UInt32Array:
        r"""1D `uint32` query sequence index per hit."""
        raise NotImplementedError

    @property
    def target_indices(self) -> Types.UInt32Array:
        r"""1D `uint32` target sequence index per hit."""
        raise NotImplementedError

    @property
    def scores(self) -> Types.Int32Array:
        r"""1D `int32` score per hit."""
        raise NotImplementedError

    @property
    def query_intervals(self) -> Intervals:
        r"""Aligned or mapped query [`Intervals`][baclib.interval.Intervals]."""
        raise NotImplementedError

    @property
    def target_intervals(self) -> Intervals:
        r"""Aligned or mapped target [`Intervals`][baclib.interval.Intervals]."""
        raise NotImplementedError

    def __len__(self) -> int:
        r"""Number of hit records in this batch."""
        raise NotImplementedError

    def __getitem__(self, item: Any) -> Any:
        r"""Index or slice records from this batch."""
        raise NotImplementedError

    def replace(self, **changes: Any) -> Self:
        r"""Return a shallow immutable copy with specified fields replaced."""
        raise NotImplementedError

    @staticmethod
    def _select_top_per_query(
        query_indices: Types.UInt32Array,
        scores: np.ndarray[Any, Any],
    ) -> Types.Int64Array:
        r"""Return sorted row indices selecting the highest-scoring record per unique `query_index`."""
        neg_scores = ~scores if scores.dtype == np.uint32 else -scores.astype(np.int64, copy=False)
        order = np.lexsort((neg_scores, query_indices))
        sorted_q = query_indices[order]
        unique_mask = np.empty(len(sorted_q), dtype=np.bool_)
        unique_mask[0] = True
        unique_mask[1:] = sorted_q[1:] != sorted_q[:-1]
        best_idx = order[unique_mask].astype(np.int64, copy=False)
        best_idx.sort()
        return best_idx

    @property
    def strands(self) -> Types.Int8Array:
        r"""1D `int8` array of query strand orientations (`+1`, `-1`, or `0`) per record."""
        return self.query_intervals.strands

    def top_hits(self, min_score: int | None = None) -> Self:
        r"""Select the single highest-scoring record per unique `query_index` in $O(n \log n)$ time.

        Args:
            min_score: Optional minimum `score` threshold applied after selecting each query's
                winning hit (`None` retains all winning hits regardless of score).

        Returns:
            Filtered sub-batch containing at most one winning record per unique query index,
            preserving original batch order.
        """
        if len(self) == 0:
            return self
        best: Self = self[self._select_top_per_query(self.query_indices, self.scores)]
        if min_score is not None:
            return best[best.scores >= int(min_score)]
        return best

    def extract_sequences(self, queries: Seqs[Any], targets: Seqs[Any]) -> tuple[Seqs[Any], Seqs[Any]]:
        r"""Gather parallel `(query, target)` sequence batches aligned row-for-row with `self`.

        Args:
            queries: Source query [`Seqs`][baclib.seq.models.Seqs] batch indexed by
                `self.query_indices`.
            targets: Source target [`Seqs`][baclib.seq.models.Seqs] batch indexed by
                `self.target_indices`.

        Returns:
            Two-tuple `(matched_queries, matched_targets)` aligned 1-to-1 with `self`.
        """
        return queries[self.query_indices], targets[self.target_indices]

    @staticmethod
    def _coerce_target_lengths(targets: Seqs[Any] | Types.Int32Array | Sequence[int]) -> Types.Int32Array:
        if isinstance(targets, Seqs):
            return targets.lengths
        return np.ascontiguousarray(targets, dtype=np.int32).ravel()

    def interval_coverage(
        self,
        targets: Seqs[Any] | Types.Int32Array | Sequence[int],
        intervals: Intervals | None = None,
        *,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        min_depth: float = 1.0,
        min_mapq: int = 0,
        use_weights: bool = True,
    ) -> IntervalCoverages:
        r"""Compute coordinate-level interval `(mean_depth, breadth, min_depth)` in parallel in Rust.

        Works directly from `self.target_intervals` without requiring base-level CIGARs. When
        `self` carries `pair_ids` (such as [`ReadMappings`][baclib.seq.align.mapper.ReadMappings]),
        overlapping mates sharing a non-negative `pair_id` on the same target are reconciled so each
        template contributes $\max(w_1, w_2)$ once across overlapping bases; when `self` carries
        `mapq` or posterior `weights`, `min_mapq` and `use_weights` are honored automatically.

        Args:
            targets: Reference [`Seqs`][baclib.seq.models.Seqs] batch or 1D `int32` target lengths.
            intervals: Optional query [`Intervals`][baclib.interval.Intervals] (defaults to full
                target spans `[0, L_t)` for every target in `targets`).
            target_indices: Optional 1D target index per interval (defaults to `0..len(targets)-1`
                when `intervals is None`, or all `0` when `intervals` is supplied).
            min_depth: Minimum fractional depth threshold used to compute coverage breadth.
            min_mapq: Inclusive minimum `mapq` required when `self` carries mapping qualities.
            use_weights: If `True` (default), weight depth by `self.weights` when available; if
                `False`, count every passing template as weight `1.0`.

        Returns:
            [`IntervalCoverages`][baclib.seq.align.pileup.IntervalCoverages] batch aligned 1-to-1
            with `intervals`.
        """
        t_lens = self._coerce_target_lengths(targets)
        if intervals is None:
            n_t = len(t_lens)
            iv_t = np.arange(n_t, dtype=np.uint32)
            ivs = Intervals(
                starts=np.zeros(n_t, dtype=np.int32),
                ends=t_lens,
                strands=np.full(n_t, int(Strand.FORWARD), dtype=np.int8),
            )
        else:
            ivs = intervals
            if target_indices is None:
                iv_t = np.zeros(len(ivs), dtype=np.uint32)
            else:
                raw_t = np.ascontiguousarray(target_indices).ravel()
                if len(raw_t) != len(ivs):
                    raise ValueError(f"target_indices length ({len(raw_t)}) must match len(intervals) ({len(ivs)}).")
                if len(raw_t) > 0 and np.any(raw_t < 0):
                    raise ValueError("target_indices must be non-negative.")
                iv_t = np.ascontiguousarray(raw_t, dtype=np.uint32)
        return NativeVariants.mappings_interval_coverage(
            t_lens,
            self.target_indices,
            self.target_intervals,
            getattr(self, "pair_ids", None),
            getattr(self, "mapq", None),
            getattr(self, "weights", None),
            iv_t,
            ivs,
            float(min_depth),
            int(min_mapq),
            bool(use_weights),
            IntervalCoverages,
        )


class MappedBase(PairMatchBase):
    r"""Zero-slot (`__slots__ = ()`) mixin for coordinate-level genomic locus mappings.

    Provides mapping-quality (`mapq`) and primary-placement (`is_primary`) filtering across
    coordinate-only [`Chains`][baclib.seq.align.chaining.Chains] and read-level
    [`ReadMappings`][baclib.seq.align.mapper.ReadMappings].
    """

    __slots__ = ()

    @property
    def mapq(self) -> Types.UInt8Array:
        r"""1D `uint8` Phred-scaled mapping quality (`0..60`, or `255` when unavailable)."""
        raise NotImplementedError

    @property
    def is_primary(self) -> Types.BoolArray:
        r"""1D boolean mask distinguishing primary placements (`True`) from secondary/supplementary hits."""
        raise NotImplementedError

    def primary(self) -> Self:
        r"""Filter `self` down to primary placements only (`self[self.is_primary]`).

        Returns:
            Sub-batch retaining only records with `is_primary == True`.
        """
        return self[self.is_primary]

    def filter_mapq(self, min_mapq: int) -> Self:
        r"""Filter `self` to placements with `mapq >= min_mapq`.

        Args:
            min_mapq: Inclusive minimum Phred mapping quality threshold.

        Returns:
            Sub-batch containing only placements meeting `min_mapq`.
        """
        return self[self.mapq >= int(min_mapq)]


class AlignedBase(PairMatchBase):
    r"""Zero-slot (`__slots__ = ()`) mixin for base- or state-level residue alignments.

    Equips [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments],
    [`HmmHits`][baclib.seq.align.hmm.HmmHits], and
    [`ReadMappings`][baclib.seq.align.mapper.ReadMappings] with vectorized edit distance
    (`edit_distances`), percent identity (`pidents`), `has_cigars`, $5'$ CIGAR left-normalization
    (`left_normalize`), and base-resolution [`Pileups`][baclib.seq.align.pileup.Pileups]
    accumulation (`pileup`).
    """

    __slots__ = ()

    @property
    def matches(self) -> Types.Int32Array:
        r"""1D `int32` exact matching residue/base count per alignment."""
        raise NotImplementedError

    @property
    def mismatches(self) -> Types.Int32Array:
        r"""1D `int32` aligned mismatch count per alignment."""
        raise NotImplementedError

    @property
    def gaps(self) -> Types.Int32Array:
        r"""1D `int32` total inserted and deleted column count per alignment."""
        raise NotImplementedError

    @property
    def cigars(self) -> Cigars:
        r"""BAM-packed [`Cigars`][baclib.seq.align.cigar.Cigars] batch aligned 1-to-1 with `self`."""
        raise NotImplementedError

    @property
    def has_cigars(self) -> bool:
        r"""Whether at least one record in `self.cigars` stores non-empty CIGAR operations."""
        return self.cigars.total_elements > 0

    @property
    def edit_distances(self) -> Types.Int32Array:
        r"""Vectorized SAM/PAF `NM:i:` edit distance (`mismatches + gaps`) as `int32`."""
        return (self.mismatches + self.gaps).astype(np.int32, copy=False)

    @property
    def pidents(self) -> Types.Float32Array:
        r"""Vectorized percent identity $100 \cdot n_{=} / (n_{=} + n_{\mathrm{X}} + n_{\mathrm{gaps}})$ as `float32`."""
        total = self.matches + self.mismatches + self.gaps
        return np.divide(self.matches * 100.0, total, out=np.zeros(len(total), dtype=np.float32), where=total > 0)

    def left_normalize(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> Self:
        r"""Return a copy of `self` with all non-empty CIGARs $5'$ left-normalized in $O(L)$.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] supplying complement
                mapping for reverse-strand alignments.

        Returns:
            New alignment batch with canonically $5'$ left-aligned CIGARs (or `self` unchanged if
            empty or without CIGARs).
        """
        if len(self) == 0 or not self.has_cigars:
            return self
        return self.replace(
            cigars=self.cigars.left_normalize(
                queries,
                targets,
                query_intervals=self.query_intervals,
                target_intervals=self.target_intervals,
                query_indices=self.query_indices,
                target_indices=self.target_indices,
                alphabet=alphabet,
            )
        )

    def pileup(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        pair_ids: Types.Int32Array | Sequence[int] | None = None,
        weights: Types.Float32Array | Types.Float64Array | Sequence[float] | None = None,
        alphabet: Alphabet = Alphabet.DNA,
        min_mapq: int = 0,
        min_baseq: int = 13,
        min_pident: float = 0.0,
        edge_trim: int = 0,
        default_qual: int = 30,
    ) -> Pileups:
        r"""Accumulate base-resolution [`Pileups`][baclib.seq.align.pileup.Pileups] across `targets` from `self`.

        Forwards `self.cigars`, aligned intervals, indices, `mapq` (when present), paired-end
        `pair_ids` (defaulting automatically to `self.pair_ids` on `ReadMappings` for overlap
        deduplication), and posterior `weights` (defaulting automatically to `self.weights` on
        `ReadMappings`) directly to
        [`Pileups.from_alignments`][baclib.seq.align.pileup.Pileups.from_alignments].

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.reads.Reads]
                batch.
            targets: Reference target [`Seqs`][baclib.seq.models.Seqs] batch.
            pair_ids: Optional 1D `int32` fragment identifiers for paired-end overlap
                deduplication (defaults to `self.pair_ids` when available).
            weights: Optional 1D non-negative alignment observation weights (defaults to
                `self.weights` when available).
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] defining pileup column
                symbols.
            min_mapq: Minimum alignment `mapq` required to contribute to the pileup.
            min_baseq: Minimum Phred base quality required to count a base observation.
            min_pident: Minimum alignment identity fraction in `[0.0, 1.0]` required per alignment.
            edge_trim: Number of bases to mask at both ends of each aligned query read.
            default_qual: Default Phred quality assigned when `queries` has no quality scores.

        Returns:
            [`Pileups`][baclib.seq.align.pileup.Pileups] batch covering every target sequence in
            `targets`.
        """
        eff_pair_ids = getattr(self, "pair_ids", None) if pair_ids is None else pair_ids
        eff_mapq = getattr(self, "mapq", None)
        eff_weights = getattr(self, "weights", None) if weights is None else weights
        return Pileups.from_alignments(
            queries,
            targets,
            self.cigars,
            self.query_intervals,
            self.target_intervals,
            query_indices=self.query_indices,
            target_indices=self.target_indices,
            pair_ids=eff_pair_ids,
            mapq=eff_mapq,
            weights=eff_weights,
            alphabet=alphabet,
            min_mapq=min_mapq,
            min_baseq=min_baseq,
            min_pident=min_pident,
            edge_trim=edge_trim,
            default_qual=default_qual,
        )
