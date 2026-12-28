r"""Orthogonal mixins (`PairMatchBase`, `MappedBase`, `AlignedBase`) for sequence mappings and alignments.

Separates coordinate-level mapping and base-level sequence alignment into three composable mixins:

- [`PairMatchBase`][baclib.seq.align.base.PairMatchBase]: Shared interval-correspondence contract
  (`query_indices`, `target_indices`, `scores`, `query_intervals`, `target_intervals`) providing
  vectorized `strands`, per-query best-hit selection (`top_hits`), paired sequence gathering
  (`extract_sequences`), and coordinate-level `interval_coverage`.
- [`MappedBase`][baclib.seq.align.base.MappedBase]: Genomic locus-placement mixin (`mapq`,
  `is_primary`, `primary()`, `filter_mapq()`) shared by coordinate-only
  [`Chains`][baclib.seq.align.chaining.Chains] and full
  [`ReadMappings`][baclib.seq.align.mapper.ReadMappings].
- [`AlignedBase`][baclib.seq.align.base.AlignedBase]: Base- or state-level edit-path mixin
  (`matches`, `mismatches`, `gaps`, `cigars`, `has_cigars`, `edit_distances`, `fidents`) shared by
  [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments],
  [`HmmHits`][baclib.seq.align.hmm.HmmHits], and
  [`ReadMappings`][baclib.seq.align.mapper.ReadMappings].

Examples:
    Verify orthogonal `AlignedBase` and `PairMatchBase` capabilities on pairwise alignments:

    ```python
    from baclib.seq.align.base import AlignedBase, PairMatchBase
    from baclib.seq.align.pairwise import PairwiseAligner
    from baclib.seq.align.score import SubstitutionMatrix
    from baclib.seq.models import Seqs

    q = Seqs.from_parts([b"q0"], [b"ACGTACGTACGTACGT"])
    t = Seqs.from_parts([b"t0"], [b"ACGTACGTATGTACGT"])
    alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, emit_cigar=True)(q, t)
    assert isinstance(alns, AlignedBase) and isinstance(alns, PairMatchBase)
    assert int(alns.edit_distances[0]) == 1 and float(alns.fidents[0]) > 0.9
    ```
"""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np

import baclib.seq.align.pileup
from baclib._native.variants import NativeVariants
from baclib.interval import Intervals, LocusBase
from baclib.math.sparse import PairHitsBase
from baclib.seq.align.cigar import Cigars
from baclib.seq.models import Seqs
from baclib.types import Types


class PairMatchBase(PairHitsBase):
    r"""Composable mixin shared across interval-paired sequence hit batches.

    Extends [`PairHitsBase`][baclib.math.sparse.PairHitsBase] (`query_indices`, `target_indices`,
    `scores`, `_input_index_fields`, `top_hits`, `to_csr`) with paired genomic
    `query_intervals`/`target_intervals`, vectorized `strands`, matched sequence gathering
    (`extract_sequences`), and coordinate-level `interval_coverage`.
    """

    __slots__ = ()

    @property
    def query_intervals(self) -> Intervals:
        r"""Aligned or mapped query [`Intervals`][baclib.interval.Intervals]."""
        raise NotImplementedError

    @property
    def target_intervals(self) -> Intervals:
        r"""Aligned or mapped target [`Intervals`][baclib.interval.Intervals]."""
        raise NotImplementedError

    def replace(self, **changes: Any) -> Self:
        r"""Return a shallow immutable copy with specified fields replaced."""
        raise NotImplementedError

    @property
    def strands(self) -> Types.Int8Array:
        r"""Query strand orientations (+1 forward, -1 reverse, or 0 unstranded) per record."""
        return self.query_intervals.strands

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
        intervals: Intervals | LocusBase | None = None,
        *,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        min_depth: float = 1.0,
        min_mapq: int = 0,
        weighted: bool = True,
    ) -> baclib.seq.align.pileup.IntervalCoverages:
        r"""Compute coordinate-level interval `(mean_depth, breadth, min_depth)` in parallel in [Rust](https://www.rust-lang.org/).

        Operates directly on `self.target_intervals` without requiring base-level
        [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) strings. When
        `self` carries `pair_ids` (such as [`ReadMappings`][baclib.seq.align.mapper.ReadMappings]),
        overlapping mates sharing a non-negative `pair_id` on the same target are reconciled so each
        template contributes $\max(w_1, w_2)$ once across overlapping bases; when `self` carries
        `mapq` or posterior `weights`, `min_mapq` and `weighted` are applied automatically.

        Args:
            targets: Reference [`Seqs`][baclib.seq.models.Seqs] batch or target sequence lengths.
            intervals: Query [`Intervals`][baclib.interval.Intervals] or
                [`LocusBase`][baclib.interval.LocusBase] batch; spans full targets when `None`.
            target_indices: Target index per interval; uses `intervals.locus_seq_indices` for an
                indexed `LocusBase`, all targets when `intervals is None`, or 0 otherwise.
            min_depth: Minimum fractional depth threshold for computing coverage breadth.
            min_mapq: Inclusive minimum `mapq` required when `self` carries mapping qualities.
            weighted: If `True`, weight depth by `self.weights` when available; if `False`, count
                every passing template with weight 1.0.

        Returns:
            [`IntervalCoverages`][baclib.seq.align.pileup.IntervalCoverages] batch aligned 1-to-1
            with `intervals`.
        """
        cov_cls = baclib.seq.align.pileup.IntervalCoverages
        t_lens = self._coerce_target_lengths(targets)
        ivs, iv_t = cov_cls._resolve_intervals(t_lens, intervals, target_indices)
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
            bool(weighted),
            cov_cls,
        )


class MappedBase(PairMatchBase):
    r"""Composable mixin for coordinate-level genomic locus mappings.

    Provides mapping-quality (`mapq`) and primary-placement (`is_primary`) filtering across
    coordinate-only [`Chains`][baclib.seq.align.chaining.Chains] and read-level
    [`ReadMappings`][baclib.seq.align.mapper.ReadMappings].
    """

    __slots__ = ()

    @property
    def mapq(self) -> Types.UInt8Array:
        r"""[Phred-scaled](https://en.wikipedia.org/wiki/Phred_quality_score) mapping quality (0 to 60, or 255 when unavailable)."""
        raise NotImplementedError

    @property
    def is_primary(self) -> Types.BoolArray:
        r"""Mask distinguishing primary placements (`True`) from secondary or supplementary hits."""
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
            min_mapq: Inclusive minimum [Phred](https://en.wikipedia.org/wiki/Phred_quality_score)
                mapping quality threshold.

        Returns:
            Sub-batch containing only placements meeting `min_mapq`.
        """
        return self[self.mapq >= int(min_mapq)]


class AlignedBase(PairMatchBase):
    r"""Composable mixin for base- or state-level residue alignments.

    Equips [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments],
    [`HmmHits`][baclib.seq.align.hmm.HmmHits], and
    [`ReadMappings`][baclib.seq.align.mapper.ReadMappings] with vectorized edit distance
    (`edit_distances`), fractional identity (`fidents`), and `has_cigars`.
    """

    __slots__ = ()

    @property
    def matches(self) -> Types.Int32Array:
        r"""Exact matching residue or base count per alignment."""
        raise NotImplementedError

    @property
    def mismatches(self) -> Types.Int32Array:
        r"""Aligned mismatch count per alignment."""
        raise NotImplementedError

    @property
    def gaps(self) -> Types.Int32Array:
        r"""Total inserted and deleted column count per alignment."""
        raise NotImplementedError

    @property
    def cigars(self) -> Cigars:
        r"""BAM-packed [`Cigars`][baclib.seq.align.cigar.Cigars] batch aligned 1-to-1 with `self`."""
        raise NotImplementedError

    @property
    def has_cigars(self) -> bool:
        r"""Whether at least one record in `self.cigars` stores non-empty [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) operations."""
        return self.cigars.total_elements > 0

    @property
    def edit_distances(self) -> Types.Int32Array:
        r"""Vectorized SAM/PAF edit distance (`mismatches + gaps`)."""
        return (self.mismatches + self.gaps).astype(np.int32, copy=False)

    @property
    def fidents(self) -> Types.Float32Array:
        r"""Vectorized fractional identity $n_{=} / (n_{=} + n_{\mathrm{X}} + n_{\mathrm{gaps}}) \in [0, 1]$."""
        total = self.matches + self.mismatches + self.gaps
        return np.divide(self.matches, total, out=np.zeros(len(total), dtype=np.float32), where=total > 0)
