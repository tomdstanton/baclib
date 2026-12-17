r"""Collinear anchor chaining (`minimap2`-style concave-gap Rust DP) and `Intervals`-backed ragged SoA containers.

This module implements parallel collinear anchor chaining ([`Chainer`][baclib.seq.align.chaining.Chainer])
and its ragged Structure-of-Arrays (SoA) output containers ([`Chain`][baclib.seq.align.chaining.Chain],
[`Chains`][baclib.seq.align.chaining.Chains]). Chaining groups scattered seed hits from
[`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder] (in `mode="all"`) or exact matches from
[`Anchors.from_matches`][baclib.seq.align.anchors.Anchors.from_matches] into globally ordered
syntenic backbones before base-level alignment in
[`PairwiseAligner.align_chains`][baclib.seq.align.pairwise.PairwiseAligner.align_chains].

In microbial genomics, concave logarithmic gap penalties allow a single collinear chain to bridge
point substitutions, small indels, and large structural disruptions, such as IS-element insertions,
prophage integrations, or mobile gene cassettes, across bacterial chromosomes and plasmids without
fragmenting the alignment.

Dynamic programming recurrence:
    Within each `(query_index, target_index, strand)` group, anchors are sorted by `(t_pos, q_pos)`
    and scored via the `minimap2` collinear recurrence (Li, 2018):

    $$
    f(i) = \max\!\left\{ w_i,\; \max_{\substack{j < i \\ 0 < \Delta x \le D_x,\; 0 < \Delta y \le D_y \\ |\Delta y - \Delta x| \le W}} \bigl(f(j) + \alpha(j, i) - \beta(j, i)\bigr) \right\}
    $$

    where $\Delta x = t_i - t_j$, $\Delta y = q_i - q_j$, $w_i = \text{span}_i$, the overlap-capped
    match gain is $\alpha(j, i) = \min(\Delta x, \Delta y, w_i)$, the gap length is
    $\ell = |\Delta y - \Delta x|$, and the concave logarithmic gap penalty with
    $\gamma = \text{gap\_scale}$ is:

    $$
    \beta(j, i) = \begin{cases}
        0 & \text{if } \ell = 0, \\
        \left\lfloor \gamma \cdot \bigl(0.01\, w_i\, \ell + 0.5\, \log_2 \max(2, \ell)\bigr) \right\rfloor & \text{if } \ell > 0.
    \end{cases}
    $$

    Each primary chain receives a heuristic mapping quality (`MAPQ`) derived from its score $f_1$,
    the best competing secondary chain score $f_2$, its anchor count $n_a$, and the number of
    competing secondary chains $n_{\mathrm{sub}}$:

    $$
    \mathrm{MAPQ} = \operatorname{clamp}_{[0, 60]}\!\left(\operatorname{round}\!\left(40 \left(1 - \frac{\max(0, f_2)}{f_1}\right) \operatorname{clamp}_{[0.2, 1]}\!\left(\frac{n_a}{10}\right) \ln \max(2, f_1) - \frac{10}{\ln 10} \ln \max(1, n_{\mathrm{sub}})\right)\right)
    $$

References:
    - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences. *Bioinformatics*,
      34(18), 3094-3100.

Examples:
    Chain seed anchors across two bacterial contigs separated by a 30 bp deletion and inspect
    primary status, chain coordinates, and `MAPQ`:

    ```python
    from baclib.seq.align.anchors import AnchorFinder
    from baclib.seq.align.chaining import Chainer
    from baclib.seq.align.score import SubstitutionMatrix
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.kmers.seeds import MinimizerSeeder
    from baclib.seq.models import Seqs

    parts = Seqs.random(Alphabet.DNA, n_seqs=2, length=60, rng=31)
    left, right = parts[0].seq.tobytes(), parts[1].seq.tobytes()
    gap = b"CCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"
    target = Seqs.from_parts([b"NC_000913_locus"], [left + gap + right])
    query = Seqs.from_parts([b"del_strain"], [left + right])

    seeder = MinimizerSeeder(k=9, w=2)
    anchors = AnchorFinder(k=9, mode="all", matrix=SubstitutionMatrix.DNA)(seeder(query), seeder(target))
    chains = Chainer(min_score=20, min_cnt=2)(anchors, queries=query)
    assert len(chains) == 1
    assert bool(chains.is_primary[0])
    assert int(chains.scores[0]) >= 50
    assert int(chains.mapq[0]) > 0
    ```
"""

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from baclib._native.align import NativeAlign
from baclib.interval import Interval, Intervals
from baclib.pipeline import Tool
from baclib.seq.align.anchors import Anchors
from baclib.seq.models import Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class Chain(View["Chains"]):
    r"""Immutable zero-copy cursor over a single collinear anchor chain between a query and target.

    Backed by a parent [`Chains`][baclib.seq.align.chaining.Chains] batch, exposing scalar chain
    metadata (`query_index`, `target_index`, `score`, `sub_score`, `mapq`, `query_interval`,
    `target_interval`, `is_primary`) and zero-copy 1D views of its ordered anchor coordinates
    (`q_pos`, `t_pos`, `spans`).
    """

    __slots__ = ()
    _batch: Chains
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    score: Column[int] = Column("scores", int)
    sub_score: Column[int] = Column("sub_scores", int)
    mapq: Column[int] = Column("mapq", int)
    query_interval: Column[Interval] = Column("query_intervals")
    target_interval: Column[Interval] = Column("target_intervals")
    is_primary: Column[bool] = Column("is_primary", bool)

    def __init__(
        self,
        query_index: int,
        target_index: int,
        score: int,
        query_interval: Interval,
        target_interval: Interval,
        is_primary: bool,
        q_pos: Types.Int32Array | Sequence[int],
        t_pos: Types.Int32Array | Sequence[int],
        spans: Types.UInt16Array | Sequence[int],
        *,
        sub_score: int = 0,
        mapq: int | None = None,
    ) -> None:
        qp_arr = np.ascontiguousarray(q_pos, dtype=np.int32).ravel()
        tp_arr = np.ascontiguousarray(t_pos, dtype=np.int32).ravel()
        sp_arr = np.ascontiguousarray(spans, dtype=np.uint16).ravel()
        eff_mq = (60 if is_primary else 0) if mapq is None else max(0, min(int(mapq), 255))
        self._bind_row(
            query_indices=query_index,
            target_indices=target_index,
            scores=score,
            sub_scores=sub_score,
            mapq=eff_mq,
            query_intervals=query_interval.to_batch(),
            target_intervals=target_interval.to_batch(),
            is_primary=is_primary,
            offsets=0,
            lengths=len(qp_arr),
            anchor_q_pos=qp_arr,
            anchor_t_pos=tp_arr,
            anchor_spans=sp_arr,
        )

    @property
    def q_pos(self) -> Types.Int32Array:
        r"""Zero-copy 1D array view of anchor query start coordinates (in $5' \to 3'$ oriented query space)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.anchor_q_pos[off : off + int(self._batch.lengths[self._index])]

    @property
    def t_pos(self) -> Types.Int32Array:
        r"""Zero-copy 1D array view of anchor target start coordinates."""
        off = int(self._batch.offsets[self._index])
        return self._batch.anchor_t_pos[off : off + int(self._batch.lengths[self._index])]

    @property
    def spans(self) -> Types.UInt16Array:
        r"""Zero-copy 1D array view of anchor match spans (`k`)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.anchor_spans[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the number of anchors in this chain."""
        return int(self._batch.lengths[self._index])


class Chains(RaggedBatch[Chain]):
    r"""Ragged Structure-of-Arrays (SoA) batch container for collinear anchor chains.

    Packs variable-length ordered anchor backbones (`anchor_q_pos`, `anchor_t_pos`, `anchor_spans`)
    into flat contiguous arrays indexed by per-chain `offsets` and `lengths`, paired with
    [`Intervals`][baclib.interval.Intervals] spans and `minimap2`-style primary/secondary
    classifications and `MAPQ` estimates.

    Attributes:
        query_indices: 1D `uint32` query sequence index per chain.
        target_indices: 1D `uint32` target sequence index per chain.
        scores: 1D `int32` optimal collinear DP chain score $f(i_{\mathrm{end}})$.
        sub_scores: 1D `int32` score of the highest-scoring competing secondary chain on the same
            query (`0` when no competing secondary chain exists).
        mapq: 1D `uint8` heuristic Phred-scaled mapping quality in `[0, 60]` (`0` for secondary
            chains).
        query_intervals: [`Intervals`][baclib.interval.Intervals] span covered on each query
            (projected back to forward genomic query coordinates when `queries` lengths were passed
            to [`Chainer.__call__`][baclib.seq.align.chaining.Chainer.__call__]).
        target_intervals: [`Intervals`][baclib.interval.Intervals] span covered on each target.
        is_primary: 1D boolean mask distinguishing primary chains (`True`) from overlapping
            secondary chains (`False`).
        offsets: 1D `int32` start offset of each chain's anchors in the flat anchor arrays.
        lengths: 1D `int32` number of anchors forming each chain.
        anchor_q_pos: Flat 1D `int32` anchor query start coordinates in $5' \to 3'$ oriented query
            space.
        anchor_t_pos: Flat 1D `int32` anchor target start coordinates in forward target space.
        anchor_spans: Flat 1D `uint16` anchor match spans (`k`).

    Examples:
        Construct a `Chains` batch from a single `Chain` cursor and convert it to pair-level
        `Anchors`:

        ```python
        from baclib.interval import Interval, Strand
        from baclib.seq.align.chaining import Chain, Chains

        ch = Chain(
            query_index=0,
            target_index=1,
            score=48,
            query_interval=Interval(0, 60, Strand.FORWARD),
            target_interval=Interval(100, 160, Strand.FORWARD),
            is_primary=True,
            q_pos=[0, 25, 45],
            t_pos=[100, 125, 145],
            spans=[15, 15, 15],
        )
        chains = ch.to_batch()
        assert len(chains) == 1 and len(chains.primary()) == 1
        anchors = chains.to_anchors()
        assert int(anchors.offsets[0]) == -100
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("anchor_q_pos", "anchor_t_pos", "anchor_spans")
    _input_index_fields: ClassVar[tuple[str, ...]] = ("query_indices", "target_indices")

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    scores: Types.Int32Array
    sub_scores: Types.Int32Array
    mapq: Types.UInt8Array
    query_intervals: Intervals
    target_intervals: Intervals
    is_primary: Types.BoolArray
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    anchor_q_pos: Types.Int32Array
    anchor_t_pos: Types.Int32Array
    anchor_spans: Types.UInt16Array

    @property
    def strands(self) -> Types.Int8Array:
        r"""1D `int8` array of query strand orientations (`+1`, `-1`, or `0`) per chain."""
        return self.query_intervals.strands

    def primary(self) -> Chains:
        r"""Filter the batch down to primary chains only (`self[self.is_primary]`).

        Returns:
            [`Chains`][baclib.seq.align.chaining.Chains] slice containing only chains marked
            `is_primary == True`.
        """
        return self[self.is_primary]

    def top_chains(self) -> Chains:
        r"""Select the single highest-scoring chain for each unique query sequence.

        Runs in $O(n \log n)$ via lexicographic sorting on `(query_indices, -scores)`.

        Returns:
            [`Chains`][baclib.seq.align.chaining.Chains] subset with at most one winning chain per
            unique `query_index`.
        """
        if len(self) == 0:
            return self
        return self[Anchors._select_top_per_query(self.query_indices, self.scores)]

    def to_anchors(self) -> Anchors:
        r"""Convert chains into pair-level consensus [`Anchors`][baclib.seq.align.anchors.Anchors].

        Emits one anchor per chain anchored at its first oriented anchor coordinate with
        `offset = q_oriented - t_start`, `score = max(0, score)`, and `span` clamped to `uint16`.
        Useful for feeding chained hits into anchor-guided aligners.

        Returns:
            [`Anchors`][baclib.seq.align.anchors.Anchors] batch with one entry per chain in `self`.
        """
        if len(self) == 0:
            return Anchors.empty()
        has_a = (self.lengths > 0) & (len(self.anchor_q_pos) > 0)
        safe_off = np.clip(self.offsets, 0, max(len(self.anchor_q_pos) - 1, 0))
        q_oriented = np.where(has_a, self.anchor_q_pos[safe_off], self.query_intervals.starts).astype(np.int32)
        t_starts = self.target_intervals.starts
        spans = np.minimum(np.iinfo(np.uint16).max, np.maximum(1, self.query_intervals.lengths)).astype(np.uint16)
        return Anchors(
            query_indices=self.query_indices,
            target_indices=self.target_indices,
            scores=np.maximum(0, self.scores).astype(np.uint32),
            offsets=(q_oriented - t_starts).astype(np.int32),
            q_pos=q_oriented,
            t_pos=t_starts,
            spans=spans,
            strands=self.query_intervals.strands,
        )

    def extract_sequences(self, queries: Seqs, targets: Seqs) -> tuple[Seqs, Seqs]:
        r"""Gather parallel `(query, target)` sequence batches aligned with this `Chains` batch.

        Args:
            queries: Source query [`Seqs`][baclib.seq.models.Seqs] batch indexed by
                `self.query_indices`.
            targets: Source target [`Seqs`][baclib.seq.models.Seqs] batch indexed by
                `self.target_indices`.

        Returns:
            Two-tuple `(matched_queries, matched_targets)` aligned row-for-row with `self`.
        """
        return queries[self.query_indices], targets[self.target_indices]


class Chainer(Tool[Anchors, Chains]):
    r"""Collinear anchor chaining engine backed by `minimap2`-style concave-gap Rust DP.

    Partitions input [`Anchors`][baclib.seq.align.anchors.Anchors] by
    `(query_index, target_index, strand)`, runs LUT-accelerated $\log_2$ concave-gap dynamic
    programming across Rayon threads with early-termination skip pruning (`max_skip`), extracts
    disjoint maximal chains via greedy score-ordered backtracking, and classifies overlapping
    query chains into primary vs. secondary hits using `mask_level`. Typical time complexity is
    $O(m \log m + m \cdot \text{max\_skip})$ per `(query, target, strand)` pair of $m$ anchors.

    Attributes:
        max_dist_x: Maximum target distance $\Delta x = t_i - t_j$ allowed between consecutive
            chained anchors.
        max_dist_y: Maximum query distance $\Delta y = q_i - q_j$ allowed between consecutive
            chained anchors.
        max_band: Maximum diagonal deviation $|\Delta y - \Delta x|$ (indel band width $W$)
            between consecutive chained anchors.
        min_cnt: Minimum number of anchors required to emit a chain.
        min_score: Minimum DP chain score required to emit a chain.
        gap_scale: Multiplier $\gamma$ scaling the concave gap penalty
            $\beta(j, i) = \lfloor \gamma (0.01 w_i \ell + 0.5 \log_2 \max(2, \ell)) \rfloor$.
        max_skip: Maximum number of consecutive non-improving predecessor anchors evaluated during
            lookback before terminating the inner DP loop (`minimap2` `-h` heuristic).
        mask_level: Query-span overlap fraction threshold in `[0.0, 1.0]` above which a lower-scoring
            chain on the same query is flagged as secondary (`is_primary=False`) and contributes to
            the primary chain's `sub_score` and `MAPQ`.

    References:
        - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences. *Bioinformatics*,
          34(18), 3094-3100.

    Examples:
        Chain unaggregated minimizer anchors across a syntenic DNA segment:

        ```python
        from baclib.seq.align.anchors import AnchorFinder
        from baclib.seq.align.chaining import Chainer
        from baclib.seq.align.score import SubstitutionMatrix
        from baclib.seq.kmers.seeds import MinimizerSeeder
        from baclib.seq.models import Seqs

        ref = Seqs.from_parts([b"ref"], [b"ACGTACGTACGTGGGGCCCCAAAATTTTACGTACGTACGTACGT"])
        qry = Seqs.from_parts([b"qry"], [b"ACGTACGTACGTGGGCCCCAAAATTTTACGTACGTACGTACGT"])
        seeder = MinimizerSeeder(k=7, w=2)
        anchors = AnchorFinder(k=7, mode="all", matrix=SubstitutionMatrix.DNA)(seeder(qry), seeder(ref))
        chains = Chainer(min_cnt=2, min_score=10)(anchors, queries=qry, primary_only=True)
        assert len(chains) == 1
        assert len(chains[0]) >= 2
        ```
    """

    _preserves_input_indices: ClassVar[bool] = True

    max_dist_x: int = 5000
    max_dist_y: int = 5000
    max_band: int = 500
    min_cnt: int = 2
    min_score: int = 20
    gap_scale: float = 1.0
    max_skip: int = 25
    mask_level: float = 0.5

    def __call__(
        self,
        anchors: Anchors,
        *,
        queries: Seqs[Any] | Types.Int32Array | Sequence[int] | None = None,
        primary_only: bool = False,
    ) -> Chains:
        r"""Chain unaggregated [`Anchors`][baclib.seq.align.anchors.Anchors] into collinear [`Chains`][baclib.seq.align.chaining.Chains].

        Args:
            anchors: Input [`Anchors`][baclib.seq.align.anchors.Anchors] batch (typically produced
                by [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder] with `mode='all'` or
                [`Anchors.from_matches`][baclib.seq.align.anchors.Anchors.from_matches]).
            queries: Optional query [`Seqs`][baclib.seq.models.Seqs] batch or 1D `int32` sequence
                length array. Supplying `queries` projects reverse-strand chain `query_intervals`
                back into forward genomic query coordinates (`[L_q - q_end, L_q - q_start)`).
            primary_only: If `True`, drop secondary overlapping chains and return only chains with
                `is_primary == True`.

        Returns:
            [`Chains`][baclib.seq.align.chaining.Chains] batch sorted by `(query_index, -score)`
            with primary flags, secondary scores, and `MAPQ` populated.

        Examples:
            Chain forward and reverse-complement anchors while recovering forward genomic query
            intervals:

            ```python
            from baclib.interval import Strand
            from baclib.seq.align.anchors import AnchorFinder
            from baclib.seq.align.chaining import Chainer
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.kmers.seeds import MinimizerSeeder
            from baclib.seq.models import Seqs

            t = Seqs.from_parts([b"t"], [b"ATGCTAGCTAGCGATCGATCGTAGCTAGCTAGCGATCGATCG"])
            q = t.reverse_complement()
            seeder = MinimizerSeeder(k=9, w=2, canonical=True)
            anchors = AnchorFinder(k=9, mode="all", matrix=SubstitutionMatrix.DNA, both_strands=True)(
                seeder(q), seeder(t), queries=q, targets=t
            )
            chains = Chainer(min_score=15)(anchors, queries=q, primary_only=True)
            assert len(chains) == 1
            assert chains[0].query_interval.strand == Strand.REVERSE
            ```
        """
        if len(anchors) == 0:
            return Chains.empty()

        if queries is None:
            q_lens_arg = Types.EMPTY_I32
        elif isinstance(queries, Seqs):
            q_lens_arg = np.ascontiguousarray(queries.lengths, dtype=np.int32)
        else:
            q_lens_arg = np.ascontiguousarray(queries, dtype=np.int32).ravel()

        chains = NativeAlign.chain_anchors(
            anchors,
            q_lens_arg,
            int(self.max_dist_x),
            int(self.max_dist_y),
            int(self.max_band),
            int(self.min_cnt),
            int(self.min_score),
            float(self.gap_scale),
            int(self.max_skip),
            float(self.mask_level),
            Chains,
        )
        return chains.primary() if primary_only and len(chains) > 0 else chains
