r"""Alignment anchor Structure-of-Arrays (SoA) batch containers (`Anchor`, `Anchors`) and Rust SIMD `AnchorFinder` engine.

This module bridges k-mer seeding ([`Seeds`][baclib.seq.kmers.seeds.Seeds]) and exact match
indexes ([`ExactMatches`][baclib.suffix.ExactMatches]) with downstream collinear chaining
([`Chainer`][baclib.seq.align.chaining.Chainer]) and guided sequence alignment
([`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner],
[`ProfileAligner`][baclib.seq.align.profile.ProfileAligner]).

In microbial genomics, seed-hit joins rapidly locate homologous contigs, plasmids, and operons
across thousands of genomes while filtering out high-copy repetitive elements, such as multi-copy
16S/23S rRNA loci and IS-elements, via target-frequency caps (`max_occurrences`), optional
Bloom-filter pre-screening, and ungapped diagonal prefiltering.

Seed-hit join and modal diagonal model:
    Every exact 64-bit hash match between a query seed $(q_i, p_q, s_q)$ and a target seed
    $(t_i, p_t, s_t)$ induces a candidate anchor $(q_i, t_i, p_q^{\mathrm{ori}}, p_t, k, \sigma)$
    with relative strand $\sigma = s_q \cdot s_t \in \{+1, -1\}$ and oriented query coordinate:

    $$
    p_q^{\mathrm{ori}} = \begin{cases}
        p_q & \text{if } \sigma = +1, \\
        L_q - (p_q + k) & \text{if } \sigma = -1,
    \end{cases}
    \qquad
    d = p_q^{\mathrm{ori}} - p_t
    $$

    In `AGGREGATE` and `TOP` modes, hits for each `(query, target, strand)` group are clustered
    across diagonals within tolerance $|d_a - d_b| \le \Delta_{\mathrm{tol}}$
    (`MODAL_DIAG_TOL = 16`), selecting the modal diagonal (or highest ungapped substitution score
    when sequences are supplied). High-frequency repeat hashes whose target posting list exceeds
    `max_occurrences` are discarded in $O(1)$ before hit enumeration.

References:
    - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence searching for
      the analysis of massive data sets. *Nature Biotechnology*, 35(11), 1026-1028.
    - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences. *Bioinformatics*,
      34(18), 3094-3100.

Examples:
    Seed forward and reverse-complement bacterial contigs with canonical minimizers and extract
    anchors on both strands:

    ```python
    from baclib.interval import Strand
    from baclib.seq.align.anchors import AnchorFinder
    from baclib.seq.align.score import SubstitutionMatrix
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.kmers.seeds import MinimizerSeeder
    from baclib.seq.models import Seqs

    target = Seqs.random(Alphabet.DNA, n_seqs=1, length=80, rng=13)
    queries = Seqs.concat([target, target.reverse_complement()])

    seeder = MinimizerSeeder(k=9, w=3, canonical=True)
    finder = AnchorFinder(k=9, mode="aggregate", matrix=SubstitutionMatrix.DNA, both_strands=True)
    anchors = finder(seeder(queries), seeder(target), queries=queries, targets=target)
    assert len(anchors) == 2
    assert anchors[0].strand == Strand.FORWARD
    assert anchors[1].strand == Strand.REVERSE
    ```
"""

from collections.abc import Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib._native.align import NativeAlign
from baclib._native.loader import Native
from baclib.interval import Strand
from baclib.pipeline import Tool
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder, Seeds
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, View
from baclib.suffix import ExactMatches
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class AnchorMode(IntEnum):
    r"""Seed-to-anchor aggregation modes for [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder].

    Controls whether `AnchorFinder` emits only the single best diagonal per query (`TOP`), one
    modal diagonal per `(query, target, strand)` pair (`AGGREGATE`), or every unaggregated seed
    hit (`ALL`) for downstream collinear chaining.
    """

    TOP = 0
    AGGREGATE = 1
    ALL = 2

    @classmethod
    def resolve(cls, mode: AnchorMode | str) -> AnchorMode:
        r"""Normalize an `AnchorMode` enum or case-insensitive mode name into an `AnchorMode`.

        Args:
            mode: `AnchorMode` member or string (`'top'`, `'aggregate'`, or `'all'`).

        Returns:
            Resolved `AnchorMode` enum member.

        Raises:
            ValueError: If `mode` is not a recognized mode identifier.
        """
        if isinstance(mode, cls):
            return mode
        if isinstance(mode, str):
            match mode.strip().lower():
                case "top":
                    return cls.TOP
                case "aggregate":
                    return cls.AGGREGATE
                case "all":
                    return cls.ALL
        raise ValueError(f"Unsupported AnchorFinder mode: {mode!r}. Expected 'aggregate', 'top', 'all', or AnchorMode.")


# Containers -----------------------------------------------------------------------------------------------------------
class Anchor(View):
    r"""Immutable zero-copy cursor for a single alignment anchor between a query and target sequence.

    Backed by a parent [`Anchors`][baclib.seq.align.anchors.Anchors] batch, exposing scalar
    `query_index`, `target_index`, `score`, diagonal `offset`, oriented `q_pos`, target `t_pos`,
    `span`, and `strand`.
    """

    __slots__ = ()
    _batch: Anchors
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    score: Column[int] = Column("scores", int)
    offset: Column[int] = Column("offsets", int)
    q_pos: Column[int] = Column("q_pos", int)
    t_pos: Column[int] = Column("t_pos", int)
    span: Column[int] = Column("spans", int)
    strand: Column[Strand] = Column("strands", Strand)

    def __init__(
        self,
        query_index: int,
        target_index: int,
        score: int,
        offset: int,
        q_pos: int | None = None,
        t_pos: int | None = None,
        span: int = 1,
        strand: Strand | int = Strand.FORWARD,
    ) -> None:
        off_i = int(offset)
        self._bind_row(
            query_index=query_index,
            target_index=target_index,
            score=score,
            offset=off_i,
            q_pos=max(0, off_i) if q_pos is None else int(q_pos),
            t_pos=max(0, -off_i) if t_pos is None else int(t_pos),
            span=span,
            strand=int(strand),
        )


class Anchors(Batch[Anchor]):
    r"""Pure Structure-of-Arrays (SoA) batch container for alignment anchors.

    Stores candidate seed hits or aggregated modal diagonals in parallel contiguous arrays. Query
    coordinates (`q_pos`) are always oriented $5' \to 3'$ on the matched `strand` so that every
    anchor satisfies the diagonal invariant $d = \text{offset} = q_{\mathrm{pos}} - t_{\mathrm{pos}}$
    regardless of strand.

    Attributes:
        query_indices: 1D `uint32` index of the matched query sequence per anchor.
        target_indices: 1D `uint32` index of the matched target sequence per anchor.
        scores: 1D `uint32` anchor weight (seed vote count, ungapped score, or match span).
        offsets: 1D `int32` diagonal offset $d = q_{\mathrm{pos}} - t_{\mathrm{pos}}$ per anchor.
        q_pos: 1D `int32` anchor start coordinate in $5' \to 3'$ oriented query space.
        t_pos: 1D `int32` anchor start coordinate in forward target space.
        spans: 1D `uint16` seed or exact-match span length $k \in [1, 65\,535]$.
        strands: 1D `int8` relative strand orientation (`+1` forward, `-1` reverse, `0` unstranded).

    Examples:
        Construct an `Anchors` batch and retain the highest-scoring hit per query:

        ```python
        import numpy as np
        from baclib.seq.align.anchors import Anchors

        anchors = Anchors(
            query_indices=np.array([0, 0, 1], dtype=np.uint32),
            target_indices=np.array([2, 5, 3], dtype=np.uint32),
            scores=np.array([4, 12, 7], dtype=np.uint32),
            offsets=np.array([0, -10, 5], dtype=np.int32),
        )
        best = anchors.top_hits(min_score=5)
        assert best.target_indices.tolist() == [5, 3]
        assert best.scores.tolist() == [12, 7]
        ```
    """

    _input_index_fields: ClassVar[tuple[str, ...]] = ("query_indices", "target_indices")

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    scores: Types.UInt32Array
    offsets: Types.Int32Array
    q_pos: Types.Int32Array = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    t_pos: Types.Int32Array = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    spans: Types.UInt16Array = field(default_factory=lambda: np.empty(0, dtype=np.uint16))
    strands: Types.Int8Array = field(default_factory=lambda: np.empty(0, dtype=np.int8))

    def __post_init__(self) -> None:
        r"""Populate default anchor coordinates and strands if constructed with 4- or 7-argument signature."""
        n = len(self.query_indices)
        if n > 0 and len(self.q_pos) == 0:
            object.__setattr__(self, "q_pos", np.maximum(0, self.offsets).astype(np.int32))
            object.__setattr__(self, "t_pos", np.maximum(0, -self.offsets).astype(np.int32))
        if n > 0 and len(self.spans) == 0:
            object.__setattr__(self, "spans", np.ones(n, dtype=np.uint16))
        if n > 0 and len(self.strands) == 0:
            object.__setattr__(self, "strands", np.ones(n, dtype=np.int8))

    @staticmethod
    def _select_top_per_query(
        query_indices: Types.UInt32Array,
        scores: np.ndarray[Any, Any],
    ) -> Types.Int64Array:
        r"""Return sorted batch indices selecting the highest-scoring entry per unique `query_index`."""
        neg_scores = ~scores if scores.dtype == np.uint32 else -scores.astype(np.int64, copy=False)
        order = np.lexsort((neg_scores, query_indices))
        sorted_q = query_indices[order]
        unique_mask = np.empty(len(sorted_q), dtype=np.bool_)
        unique_mask[0] = True
        unique_mask[1:] = sorted_q[1:] != sorted_q[:-1]
        best_idx = order[unique_mask].astype(np.int64, copy=False)
        best_idx.sort()
        return best_idx

    def top_hits(self, min_score: int = 1) -> Anchors:
        r"""Reduce the batch to the single highest-scoring anchor per unique query sequence.

        Runs in $O(n \log n)$ via vectorized lexicographic sorting on `(query_indices, -scores)`.

        Args:
            min_score: Minimum `score` required to retain a query's winning anchor (`<= 0` keeps
                all winners regardless of score).

        Returns:
            Filtered [`Anchors`][baclib.seq.align.anchors.Anchors] batch containing at most one
            anchor per query index, ordered by original batch position.
        """
        if len(self) == 0:
            return self
        best_batch = self[self._select_top_per_query(self.query_indices, self.scores)]
        if min_score > 0:
            return best_batch.filter(best_batch.scores >= min_score)
        return best_batch

    def extract_sequences(self, queries: Seqs, targets: Seqs) -> tuple[Seqs, Seqs]:
        r"""Gather parallel `(query, target)` sequence batches aligned with this anchor batch.

        Args:
            queries: Source query [`Seqs`][baclib.seq.models.Seqs] batch indexed by
                `self.query_indices`.
            targets: Source target [`Seqs`][baclib.seq.models.Seqs] batch indexed by
                `self.target_indices`.

        Returns:
            Two-tuple `(matched_queries, matched_targets)` where row `i` corresponds to `self[i]`.
        """
        return queries[self.query_indices], targets[self.target_indices]

    @classmethod
    def from_matches(
        cls,
        matches: ExactMatches,
        *,
        queries: Seqs[Any] | Types.Int32Array | Sequence[int] | None = None,
        max_span: int = 65_535,
    ) -> Self:
        r"""Convert [`ExactMatches`][baclib.suffix.ExactMatches] into chaining-ready [`Anchors`][baclib.seq.align.anchors.Anchors].

        Translates variable-length suffix-array exact matches (such as MUMs or MEMs across whole
        bacterial chromosomes) into `uint16`-span anchors. Matches longer than `max_span` (capped
        at `65_535`) are tiled into consecutive collinear sub-anchors so chaining weights remain
        exact. Reverse-strand matches are re-oriented into $5' \to 3'$ query space via
        $q_{\mathrm{ori}} = L_q - (q_{\mathrm{start}} + \ell)$. Runs in $O(n_{\text{tiles}})$
        time.

        Args:
            matches: Input [`ExactMatches`][baclib.suffix.ExactMatches] batch.
            queries: Query [`Seqs`][baclib.seq.models.Seqs] or 1D sequence length array. Required
                whenever `matches` contains any reverse-strand (`strand < 0`) entries.
            max_span: Maximum `uint16` span per emitted anchor tile (clamped to `[1, 65_535]`).

        Returns:
            [`Anchors`][baclib.seq.align.anchors.Anchors] batch ready for
            [`Chainer`][baclib.seq.align.chaining.Chainer] or
            [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner].

        Raises:
            ValueError: If `matches` includes reverse-strand hits and `queries` is not provided.

        Examples:
            Convert an exact match exceeding `max_span` into consecutive tiled anchors:

            ```python
            import numpy as np
            from baclib.seq.align.anchors import Anchors
            from baclib.suffix import ExactMatches

            matches = ExactMatches(
                query_indices=np.array([0], dtype=np.uint32),
                target_indices=np.array([0], dtype=np.uint32),
                q_starts=np.array([10], dtype=np.int32),
                t_starts=np.array([20], dtype=np.int32),
                lengths=np.array([25], dtype=np.int32),
                strands=np.array([1], dtype=np.int8),
            )
            tiled = Anchors.from_matches(matches, max_span=10)
            assert tiled.spans.tolist() == [10, 10, 5]
            assert tiled.offsets.tolist() == [-10, -10, -10]
            ```
        """
        if len(matches) == 0:
            return cls.empty()
        cap = max(1, min(int(max_span), 65_535))
        if queries is None:
            q_lens = None
        elif isinstance(queries, Seqs):
            q_lens = np.ascontiguousarray(queries.lengths, dtype=np.int32)
        else:
            q_lens = np.ascontiguousarray(queries, dtype=np.int32).ravel()

        has_rev = bool(np.any(matches.strands < 0))
        if has_rev and q_lens is None:
            raise ValueError(
                "Reverse-strand ExactMatches require `queries` (`Seqs` or lengths) to orient Anchor.q_pos."
            )

        lens = np.maximum(1, matches.lengths)
        q_oriented = matches.q_starts.copy()
        if has_rev and q_lens is not None:
            rev = matches.strands < 0
            q_oriented[rev] = q_lens[matches.query_indices[rev]] - (matches.q_starts[rev] + lens[rev])
        if int(np.max(lens)) <= cap:
            return cls(
                query_indices=matches.query_indices.copy(),
                target_indices=matches.target_indices.copy(),
                scores=lens.astype(np.uint32),
                offsets=(q_oriented - matches.t_starts).astype(np.int32),
                q_pos=q_oriented,
                t_pos=matches.t_starts.copy(),
                spans=lens.astype(np.uint16),
                strands=matches.strands.copy(),
            )

        n_tiles = (lens + (cap - 1)) // cap
        reps = n_tiles.astype(np.intp)
        tot = int(np.sum(reps))
        cum = np.cumsum(reps)
        tile_k = (np.arange(tot, dtype=np.int64) - np.repeat(cum - reps, reps)).astype(np.int32)
        step_off = tile_k * np.int32(cap)
        sp_out = np.minimum(np.int32(cap), np.repeat(lens, reps) - step_off).astype(np.uint16)
        qp_out = np.repeat(q_oriented, reps) + step_off
        tp_out = np.repeat(matches.t_starts, reps) + step_off
        return cls(
            query_indices=np.repeat(matches.query_indices, reps),
            target_indices=np.repeat(matches.target_indices, reps),
            scores=sp_out.astype(np.uint32),
            offsets=(qp_out - tp_out).astype(np.int32),
            q_pos=qp_out,
            t_pos=tp_out,
            spans=sp_out,
            strands=np.repeat(matches.strands, reps),
        )


# Engine ---------------------------------------------------------------------------------------------------------------
class AnchorFinder(Tool[Seeds | tuple[Seeds, Seeds], Anchors]):
    r"""Seed-to-anchor relational join, ungapped diagonal prefiltering, and diagonal refinement engine.

    Joins query [`Seeds`][baclib.seq.kmers.seeds.Seeds] against a sorted target seed index via
    parallel Rust binary range searches (`O(M_q \log M_t + H \log H)` where $M_q, M_t$ are seed
    counts and $H$ is the number of surviving seed hits). Supports high-frequency repeat masking
    (`max_occurrences`), optional Bloom-filter rejection (`use_bloom_filter`), single-pass
    canonical both-strand matching (`both_strands`), inline MMseqs2-style ungapped diagonal
    prefiltering (`min_ungapped_score`), and local diagonal refinement (`window`).

    Attributes:
        MODAL_DIAG_TOL: Diagonal clustering half-width ($\Delta_{\mathrm{tol}} = 16$) used when
            accumulating modal diagonal votes in `TOP` and `AGGREGATE` modes.
        k: Seed k-mer span length recorded on emitted anchors and used for reverse-strand
            coordinate orientation ($q_{\mathrm{ori}} = L_q - (p_q + k)$).
        min_score: Minimum seed vote count required to emit an anchor.
        min_ungapped_score: Minimum ungapped diagonal substitution score (scored via `matrix.lut`
            when `queries` and `targets` are supplied) required to retain a candidate pair.
        min_coverage: Minimum fraction of a query's seeds that must hit a target diagonal in
            `[0.0, 1.0]`.
        upper_triangle: If `True`, emit only pairs with `query_index < target_index` during
            all-vs-all self-comparisons (e.g., sequence clustering or duplicate removal).
        mode: Aggregation mode (`'aggregate'`, `'top'`, `'all'`, or
            [`AnchorMode`][baclib.seq.align.anchors.AnchorMode]). Use `'all'` before
            [`Chainer`][baclib.seq.align.chaining.Chainer].
        matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] used for ungapped
            diagonal prefiltering and [`refine`][baclib.seq.align.anchors.AnchorFinder.refine].
        window: Local diagonal refinement half-width applied automatically after search when
            `window > 0`, `queries`/`targets` are supplied, and `mode != 'all'`.
        max_occurrences: Repeat-masking threshold; target hashes occurring more than
            `max_occurrences` times are skipped (`0` disables filtering). Useful for suppressing
            multi-copy rRNA operons and IS-elements.
        min_self_shift: Minimum diagonal shift $|q - t|$ required for self-hits during
            self-searches (`0` disables self-diagonal exclusion).
        use_bloom_filter: If `True`, pre-screen query hashes through the target `Seeds` Bloom
            filter before binary search to accelerate low-hit-rate database queries.
        both_strands: If `True`, match both forward (`+1`) and reverse-complement (`-1`) strands
            for complement-capable alphabets (single-pass when both seed batches are canonical).

    References:
        - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence searching
          for the analysis of massive data sets. *Nature Biotechnology*, 35(11), 1026-1028.
        - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences. *Bioinformatics*,
          34(18), 3094-3100.

    Examples:
        Find all unaggregated seed anchors between two homologous DNA sequences while filtering
        high-copy repeats:

        ```python
        from baclib.seq.align.anchors import AnchorFinder
        from baclib.seq.align.score import SubstitutionMatrix
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.seeds import MinimizerSeeder
        from baclib.seq.models import Seqs

        core = Seqs.random(Alphabet.DNA, n_seqs=1, length=60, rng=29)[0].seq.tobytes()
        seqs = Seqs.from_parts([b"contig_a", b"contig_b"], [core, b"GG" + core])
        seeds = MinimizerSeeder(k=9, w=2)(seqs)
        finder = AnchorFinder(
            k=9, mode="all", upper_triangle=True, max_occurrences=10, matrix=SubstitutionMatrix.DNA
        )
        anchors = finder(seeds)
        assert len(anchors) >= 1
        assert all(int(a.offset) == -2 for a in anchors)
        ```
    """

    streamable: ClassVar[bool] = False
    MODAL_DIAG_TOL: ClassVar[int] = 16

    k: int = 10
    min_score: int = 1
    min_ungapped_score: int = 0
    min_coverage: float = 0.0
    upper_triangle: bool = False
    mode: AnchorMode | Literal["aggregate", "top", "all"] = "aggregate"
    matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62
    window: int = 0
    max_occurrences: int = 0
    min_self_shift: int = 0
    use_bloom_filter: bool = False
    both_strands: bool = False

    def __post_init__(self) -> None:
        AnchorMode.resolve(self.mode)

    def _run_search(
        self,
        query_seeds: Seeds,
        t_seeds: Seeds,
        q_seqs_eff: Seqs[Any] | None,
        t_seqs_eff: Seqs[Any] | None,
        mode_enum: AnchorMode,
        strand_val: int,
        is_self: bool,
        use_diag_votes: bool,
        canonical_both: bool,
        already_oriented: bool,
    ) -> Anchors:
        if len(query_seeds) == 0 or query_seeds.total_elements == 0 or t_seeds.total_elements == 0:
            return Anchors.empty()
        has_seqs = q_seqs_eff is not None and t_seqs_eff is not None
        t_hashes, t_seq_indices, t_positions, t_strands = t_seeds.sorted_soa()

        n_queries = len(query_seeds.offsets)
        q_base = int(query_seeds.offsets[0]) if n_queries > 0 else 0
        q_total = query_seeds.total_elements
        q_slice = query_seeds.hashes[q_base : q_base + q_total]
        q_pos_slice = query_seeds.positions[q_base : q_base + q_total]
        q_st_slice = query_seeds.strands[q_base : q_base + q_total] if canonical_both else Types.EMPTY_I8
        q_seq_lens = (
            np.ascontiguousarray(q_seqs_eff.lengths, dtype=np.int32)
            if (canonical_both and q_seqs_eff is not None)
            else Types.EMPTY_I32
        )

        if not is_self and (self.use_bloom_filter or t_seeds._bloom_cache is not None):
            hit_idx = np.flatnonzero(t_seeds.bloom_filter().contains(q_slice))
            if len(hit_idx) == 0 and not (
                mode_enum == AnchorMode.TOP and self.min_score <= 0 and self.min_ungapped_score <= 0
            ):
                return Anchors.empty()
            match_starts = np.zeros(len(q_slice), dtype=np.uint32)
            match_ends = np.zeros(len(q_slice), dtype=np.uint32)
            if len(hit_idx) > 0:
                sub_s, sub_e = Native.find_sorted_ranges_u64(q_slice[hit_idx], t_hashes)
                match_starts[hit_idx], match_ends[hit_idx] = sub_s, sub_e
        else:
            match_starts, match_ends = Native.find_sorted_ranges_u64(q_slice, t_hashes)

        alph = self.matrix.alphabet
        comp_lut = alph.complement_lut if (canonical_both and alph.supports_canonical) else Types.EMPTY_U8
        anchors = NativeAlign.search_seeds(
            n_queries,
            query_seeds.offsets,
            query_seeds.lengths,
            q_base,
            q_pos_slice,
            q_st_slice,
            q_seq_lens,
            match_starts,
            match_ends,
            t_seq_indices,
            t_positions,
            t_strands if canonical_both else Types.EMPTY_I8,
            int(mode_enum),
            max(1, min(65535, int(self.k))),
            int(self.min_score),
            int(self.min_ungapped_score),
            float(self.min_coverage),
            bool(self.upper_triangle),
            max(0, int(self.max_occurrences)),
            max(0, int(self.min_self_shift)) if is_self else 0,
            has_seqs,
            q_seqs_eff,
            t_seqs_eff,
            self.matrix.lut,
            comp_lut,
            int(strand_val),
            canonical_both,
            use_diag_votes,
            Anchors,
        )
        if len(anchors) > 0 and self.window > 0 and has_seqs and mode_enum != AnchorMode.ALL:
            assert q_seqs_eff is not None and t_seqs_eff is not None
            return self.refine(anchors, q_seqs_eff, t_seqs_eff, _already_oriented=already_oriented)
        return anchors

    def __call__(
        self,
        query_seeds: Seeds,
        target_seeds: Seeds | None = None,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        rc_query_seeds: Seeds | None = None,
    ) -> Anchors:
        r"""Join `query_seeds` against `target_seeds` to extract [`Anchors`][baclib.seq.align.anchors.Anchors].

        When `target_seeds` is omitted, executes an all-vs-all self-join of `query_seeds` against
        itself (honoring `upper_triangle` and `min_self_shift`). When `both_strands=True` and both
        seed batches were built with `canonical=True`, forward and reverse-complement hits are
        resolved in a single pass inside Rust; otherwise, reverse-complement seeds are searched in
        a second pass and merged.

        Args:
            query_seeds: Query [`Seeds`][baclib.seq.kmers.seeds.Seeds] batch.
            target_seeds: Optional target [`Seeds`][baclib.seq.kmers.seeds.Seeds] batch (defaults
                to `query_seeds` for self-comparison).
            queries: Optional query [`Seqs`][baclib.seq.models.Seqs] batch required for inline
                ungapped diagonal scoring, `window > 0` refinement, or canonical `both_strands`
                coordinate orientation.
            targets: Optional target [`Seqs`][baclib.seq.models.Seqs] batch paired with `queries`
                for ungapped scoring and refinement.
            rc_query_seeds: Optional precomputed reverse-complement query seeds (avoids re-seeding
                reverse-complemented queries when calling repeatedly, e.g., in
                [`ProfileAligner.search`][baclib.seq.align.profile.ProfileAligner.search]).

        Returns:
            [`Anchors`][baclib.seq.align.anchors.Anchors] batch sorted by
            `(query_index, target_index, -strand, t_pos, q_pos)` (or one top hit per query when
            `mode='top'`).

        Raises:
            ValueError: If `both_strands=True` (or `rc_query_seeds` is given) with a
                non-complementable alphabet and ungapped scoring enabled, or if `both_strands=True`
                without `queries` or `rc_query_seeds`.

        Examples:
            Perform an aggregate seed-hit search with ungapped diagonal prefiltering:

            ```python
            from baclib.seq.align.anchors import AnchorFinder
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.kmers.seeds import MinimizerSeeder
            from baclib.seq.models import Seqs

            q = Seqs.from_parts([b"q"], [b"ATGCTAGCTAGCGATCGATCGTAG"])
            t = Seqs.from_parts([b"t"], [b"CCATGCTAGCTAGCGATCGATCGTAG"])
            seeder = MinimizerSeeder(k=7, w=2)
            finder = AnchorFinder(k=7, min_ungapped_score=20, matrix=SubstitutionMatrix.DNA)
            hits = finder(seeder(q), seeder(t), queries=q, targets=t)
            assert len(hits) == 1 and int(hits.offsets[0]) == -2
            ```
        """
        t_seeds = query_seeds if target_seeds is None else target_seeds
        eff_finder = self
        alph = eff_finder.matrix.alphabet
        search_rc = eff_finder.both_strands or rc_query_seeds is not None
        if search_rc and not alph.supports_canonical:
            if eff_finder.min_ungapped_score <= 0 and eff_finder.matrix is SubstitutionMatrix.BLOSUM62:
                eff_finder = eff_finder.replace(matrix=SubstitutionMatrix.DNA)
                alph = Alphabet.DNA
            else:
                raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")

        mode_enum = AnchorMode.resolve(eff_finder.mode)
        q_seqs_eff = queries if queries is not None else (targets if target_seeds is None else None)
        t_seqs_eff = targets if targets is not None else (queries if target_seeds is None else None)
        is_self = (
            target_seeds is None or target_seeds is query_seeds or (q_seqs_eff is not None and q_seqs_eff is t_seqs_eff)
        )
        fwd_strand = int(Strand.FORWARD if alph.supports_canonical else Strand.UNSTRANDED)

        if not search_rc:
            return eff_finder._run_search(
                query_seeds, t_seeds, q_seqs_eff, t_seqs_eff, mode_enum, fwd_strand, is_self, False, False, True
            )

        if rc_query_seeds is None and q_seqs_eff is None:
            raise ValueError("both_strands=True requires `queries` or `rc_query_seeds` to search `-` strand.")

        # Single-pass canonical strand resolution directly inside `bl_search_seeds`!
        if rc_query_seeds is None and query_seeds._is_canonical and t_seeds._is_canonical:
            return eff_finder._run_search(
                query_seeds, t_seeds, q_seqs_eff, t_seqs_eff, mode_enum, fwd_strand, is_self, True, True, False
            )

        fwd_anchors = eff_finder._run_search(
            query_seeds, t_seeds, q_seqs_eff, t_seqs_eff, mode_enum, fwd_strand, is_self, True, False, True
        )
        rc_q_seqs = q_seqs_eff.reverse_complement(alph) if q_seqs_eff is not None else None
        if rc_query_seeds is not None:
            rc_seeds_eff = rc_query_seeds
        else:
            assert rc_q_seqs is not None
            rc_seeds_eff = MinimizerSeeder(alphabet=alph, k=eff_finder.k, w=1, canonical=t_seeds._is_canonical)(
                rc_q_seqs
            )

        rc_anchors = eff_finder._run_search(
            rc_seeds_eff, t_seeds, rc_q_seqs, t_seqs_eff, mode_enum, int(Strand.REVERSE), is_self, True, False, True
        )
        if len(rc_anchors) == 0:
            return fwd_anchors
        if len(fwd_anchors) == 0:
            return rc_anchors
        merged = Anchors.concat((fwd_anchors, rc_anchors))
        if mode_enum == AnchorMode.TOP:
            return merged.top_hits(min_score=max(eff_finder.min_score, 0))
        order = np.lexsort((merged.q_pos, merged.t_pos, -merged.strands, merged.target_indices, merged.query_indices))
        return merged[order]

    def refine(
        self,
        anchors: Anchors,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        window: int | None = None,
        matrix: SubstitutionMatrix | None = None,
        _already_oriented: bool = False,
    ) -> Anchors:
        r"""Refine anchor diagonal `offsets` by local ungapped scanning around each seed diagonal.

        Evaluates `[offset - w, offset + w]` via
        [`SubstitutionMatrix.score_diagonals`][baclib.seq.align.score.SubstitutionMatrix.score_diagonals]
        (automatically reverse-complementing `queries` for `-1` strand anchors) and replaces each
        anchor's `offset` with the highest-scoring neighboring diagonal.

        Args:
            anchors: Input [`Anchors`][baclib.seq.align.anchors.Anchors] batch to refine.
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            window: Half-width $w$ of neighboring diagonals to test (defaults to `self.window` when
                positive, else `MODAL_DIAG_TOL = 16`). Values `<= 0` return `anchors` unchanged.
            matrix: Optional [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix]
                override (defaults to `self.matrix`).
            _already_oriented: Internal flag indicating `queries` is already reverse-complemented
                for reverse-strand anchors.

        Returns:
            New [`Anchors`][baclib.seq.align.anchors.Anchors] batch carrying the refined diagonal
            `offsets`.

        Examples:
            Correct a perturbed anchor offset by scanning a $\pm 3$ diagonal window:

            ```python
            import numpy as np
            from baclib.seq.align.anchors import AnchorFinder, Anchors
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            q = Seqs.from_parts([b"q"], [b"ATGCTAGCTAGCGATCGATC"])
            t = Seqs.from_parts([b"t"], [b"AAAATGCTAGCTAGCGATCGATC"])
            raw = Anchors(
                query_indices=np.array([0], dtype=np.uint32),
                target_indices=np.array([0], dtype=np.uint32),
                scores=np.array([5], dtype=np.uint32),
                offsets=np.array([-1], dtype=np.int32),
            )
            refined = AnchorFinder(matrix=SubstitutionMatrix.DNA).refine(raw, q, t, window=4)
            assert int(refined.offsets[0]) == -3
            ```
        """
        eff_win = (self.window if self.window > 0 else self.MODAL_DIAG_TOL) if window is None else int(window)
        if len(anchors) == 0 or eff_win <= 0:
            return anchors
        eff_mat = self.matrix if matrix is None else matrix
        if _already_oriented or not np.any(anchors.strands < 0):
            _, refined_offsets = eff_mat.score_diagonals(
                queries,
                targets,
                anchors.query_indices,
                anchors.target_indices,
                anchors.offsets,
                window=eff_win,
            )
        else:
            refined_offsets = anchors.offsets.copy()
            fwd_m = anchors.strands >= 0
            if np.any(fwd_m):
                _, refined_offsets[fwd_m] = eff_mat.score_diagonals(
                    queries,
                    targets,
                    anchors.query_indices[fwd_m],
                    anchors.target_indices[fwd_m],
                    anchors.offsets[fwd_m],
                    window=eff_win,
                )
            rev_m = ~fwd_m
            if np.any(rev_m):
                rc_queries = queries.reverse_complement(eff_mat.alphabet)
                _, refined_offsets[rev_m] = eff_mat.score_diagonals(
                    rc_queries,
                    targets,
                    anchors.query_indices[rev_m],
                    anchors.target_indices[rev_m],
                    anchors.offsets[rev_m],
                    window=eff_win,
                )
        return Anchors(
            anchors.query_indices,
            anchors.target_indices,
            anchors.scores,
            refined_offsets,
            anchors.q_pos,
            anchors.t_pos,
            anchors.spans,
            anchors.strands,
        )
