r"""Orthogonal mixins (`PairMatchBase`, `MappedBase`, `AlignedBase`) for sequence mappings and alignments.

Separates coordinate-level mapping and base-level sequence alignment into three composable mixins:

- [`PairMatchBase`][baclib.seq.align.base.PairMatchBase]: Shared interval-correspondence contract
  (`query_indices`, `target_indices`, `scores`, `query_intervals`, `target_intervals`) providing
  vectorized `strands`, per-query best-hit selection (`top_hits`), and paired sequence gathering
  (`extract_sequences`).
- [`MappedBase`][baclib.seq.align.base.MappedBase]: Genomic locus-placement mixin (`mapq`,
  `is_primary`, `primary()`, `filter_mapq()`) shared by coordinate-only
  [`Chains`][baclib.seq.align.chaining.Chains] and full
  [`ReadMappings`][baclib.seq.align.mapper.ReadMappings].
- [`AlignedBase`][baclib.seq.align.base.AlignedBase]: Base- or state-level edit-path mixin
  (`matches`, `mismatches`, `gaps`, `cigars`, `has_cigars`, `edit_distances`, `fidents`,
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
    assert int(alns.edit_distances[0]) == 1 and float(alns.fidents[0]) > 0.9
    ```
"""

from collections.abc import Sequence
from typing import Any, Self

import numpy as np

from baclib._native.variants import NativeVariants
from baclib.interval import Intervals, LocusBase, Strand
from baclib.math.sparse import PairHitsBase
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pileup import IntervalCoverages, Pileups
from baclib.seq.alphabet import Alphabet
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
        use_weights: bool = True,
    ) -> IntervalCoverages:
        r"""Compute coordinate-level interval `(mean_depth, breadth, min_depth)` in parallel in [Rust](https://www.rust-lang.org/).

        Operates directly on `self.target_intervals` without requiring base-level
        [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) strings. When
        `self` carries `pair_ids` (such as [`ReadMappings`][baclib.seq.align.mapper.ReadMappings]),
        overlapping mates sharing a non-negative `pair_id` on the same target are reconciled so each
        template contributes $\max(w_1, w_2)$ once across overlapping bases; when `self` carries
        `mapq` or posterior `weights`, `min_mapq` and `use_weights` are applied automatically.

        Args:
            targets: Reference [`Seqs`][baclib.seq.models.Seqs] batch or target sequence lengths.
            intervals: Query [`Intervals`][baclib.interval.Intervals] or
                [`LocusBase`][baclib.interval.LocusBase] batch; spans full targets when `None`.
            target_indices: Target index per interval; uses `intervals.locus_seq_indices` for an
                indexed `LocusBase`, all targets when `intervals is None`, or 0 otherwise.
            min_depth: Minimum fractional depth threshold for computing coverage breadth.
            min_mapq: Inclusive minimum `mapq` required when `self` carries mapping qualities.
            use_weights: If `True`, weight depth by `self.weights` when available; if `False`,
                count every passing template with weight 1.0.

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
            if isinstance(intervals, LocusBase):
                ivs = intervals.intervals
                eff_t = intervals.locus_seq_indices if target_indices is None else target_indices
            else:
                ivs = intervals
                eff_t = target_indices
            if eff_t is None:
                iv_t = np.zeros(len(ivs), dtype=np.uint32)
            else:
                raw_t = np.ascontiguousarray(eff_t).ravel()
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
    (`edit_distances`), fractional identity (`fidents`), `has_cigars`, $5'$
    [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) left-normalization
    (`left_normalize`), and base-resolution [`Pileups`][baclib.seq.align.pileup.Pileups]
    accumulation (`pileup`).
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

    def left_normalize(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> Self:
        r"""Return a copy of `self` with all non-empty [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) strings $5'$ left-normalized in $O(L)$.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] supplying complement
                mapping for reverse-strand alignments.

        Returns:
            New alignment batch with $5'$ left-aligned CIGARs, or `self` unchanged if empty or
            without CIGARs.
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
        min_fident: float = 0.0,
        edge_trim: int = 0,
        default_qual: int = 30,
    ) -> Pileups:
        r"""Accumulate base-resolution [`Pileups`][baclib.seq.align.pileup.Pileups] across `targets` from `self`.

        Forwards `self.cigars`, aligned intervals, indices, `mapq` (when present), paired-end
        `pair_ids` (inheriting `self.pair_ids` on `ReadMappings` for overlap deduplication), and
        posterior `weights` (inheriting `self.weights` on `ReadMappings`) directly to
        [`Pileups.from_alignments`][baclib.seq.align.pileup.Pileups.from_alignments].

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.reads.models.Reads]
                batch.
            targets: Reference target [`Seqs`][baclib.seq.models.Seqs] batch.
            pair_ids: Fragment identifiers for paired-end overlap deduplication; inherits
                `self.pair_ids` when `None`.
            weights: Non-negative alignment observation weights; inherits `self.weights` when
                `None`.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] defining pileup column
                symbols.
            min_mapq: Minimum alignment `mapq` required to contribute to the pileup.
            min_baseq: Minimum [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) base
                quality required to count a base observation.
            min_fident: Minimum alignment identity fraction in [0, 1] required per alignment.
            edge_trim: Number of bases to mask at both ends of each aligned query read.
            default_qual: Uniform Phred quality assigned when `queries` has no quality scores.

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
            min_fident=min_fident,
            edge_trim=edge_trim,
            default_qual=default_qual,
        )
