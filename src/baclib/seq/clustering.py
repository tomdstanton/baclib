r"""Sequence clustering engines (`SeqClusterer`, `SeederClusterer`, `SketcherClusterer`, `AlignerClusterer`).

Bridges biological sequence representation and alignment engines ([`SeederBase`][baclib.seq.kmers.seeds.SeederBase],
[`SketcherBase`][baclib.seq.kmers.sketches.SketcherBase], [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder],
[`Chainer`][baclib.seq.align.chaining.Chainer], [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner])
with mathematical CSR graph community detection ([`GraphClusterer`][baclib.graph.clustering.GraphClusterer],
defaulting to [`LeidenClusterer`][baclib.graph.clustering.LeidenClusterer]) and CD-HIT / Linclust-style
longest-first greedy representative clustering.
"""

from abc import ABC, abstractmethod
from enum import IntEnum
from typing import Any

import numpy as np

from baclib._native.seq import NativeSeq
from baclib.graph.clustering import GraphClusterer, GreedyCoverClusterer, LeidenClusterer
from baclib.graph.models import Graphs
from baclib.math.clustering import Clusters
from baclib.math.sparse import CSRMatrix
from baclib.seq.align.anchors import AnchorFinder, Anchors
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.pairwise import AlignMode, PairwiseAligner, PairwiseAlignments
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder, SeederBase
from baclib.seq.kmers.sketches import FracMinHashSketcher, SketcherBase, SketchMetric
from baclib.seq.models import Seqs
from baclib.struct import Struct
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class CoverageMode(IntEnum):
    r"""Sequence length and aligned-span coverage evaluation modes (CD-HIT / MMseqs2 conventions)."""

    BIDIRECTIONAL = 0
    SHORTER = 1
    LONGER = 2
    UNIDIRECTIONAL = 3


class SeedMetric(IntEnum):
    r"""Pairwise similarity and edge-weighting metrics for [`SeederClusterer`][baclib.seq.clustering.SeederClusterer]."""

    SHARED_SEEDS = 0
    CONTAINMENT = 1
    JACCARD = 2
    UNGAPPED_SCORE = 3


class AlignmentMetric(IntEnum):
    r"""Pairwise edge-weighting metrics for [`AlignerClusterer`][baclib.seq.clustering.AlignerClusterer]."""

    IDENTITY = 0
    BITSCORE = 1
    SCORE = 2
    NORMALIZED_SCORE = 3


# Base Class -----------------------------------------------------------------------------------------------------------
class SeqClusterer(Struct, ABC, kw_only=True):
    r"""Abstract base class for sequence clustering engines."""

    graph_clusterer: GraphClusterer | None = LeidenClusterer()
    greedy: bool = False
    max_neighbors: int = 0
    weight_scale: float = 1000.0

    def _validate_base(self, min_coverage: float, coverage_mode: CoverageMode | int) -> None:
        if not (0.0 <= min_coverage <= 1.0):
            raise ValueError(f"min_coverage must be in [0.0, 1.0]; got {min_coverage}.")
        if self.weight_scale <= 0.0:
            raise ValueError(f"weight_scale must be > 0.0; got {self.weight_scale}.")
        CoverageMode(int(coverage_mode))

    @classmethod
    def _discover_sketch_edges_for(
        cls,
        sketcher: SketcherBase,
        seqs: Seqs,
        *,
        metric: SketchMetric,
        min_similarity: float,
        min_shared: int,
        min_coverage: float,
        cov_mode: CoverageMode,
        weight_scale: float = 1000.0,
        pack_weights: bool = True,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        r"""Sketch `seqs` with `sketcher` and extract sparse upper-triangle edges `(u_idx, v_idx, edge_types)`."""
        sketches = sketcher(seqs)
        if len(sketches) <= 1 or sketches.total_elements == 0:
            return Types.EMPTY_U32, Types.EMPTY_U32, Types.EMPTY_U32
        u_idx, v_idx, sims = sketches.filter_pairs(
            min_containment=min_similarity,
            min_shared=min_shared,
            metric=metric,
            k=sketcher._resolve_params()[0],
            upper_triangle=True,
        )
        return NativeSeq.cluster_filter_sketch_edges(
            u_idx,
            v_idx,
            sims,
            seqs.lengths,
            float(min_coverage),
            int(cov_mode),
            float(weight_scale),
            pack_weights,
        )

    @abstractmethod
    def build_graph(self, seqs: Seqs, /) -> Graphs[Any]:
        r"""Construct a 1-graph undirected sequence similarity [`Graphs`][baclib.graph.models.Graphs] batch for `seqs`."""
        ...

    @abstractmethod
    def build_matrix(
        self,
        queries: Seqs,
        targets: Seqs | None = None,
        *,
        include_diagonal: bool = True,
    ) -> CSRMatrix:
        r"""Construct a sparse `float64` similarity [`CSRMatrix`][baclib.math.sparse.CSRMatrix] for `queries`.

        When `targets is None` (self-search), returns a square `(len(queries), len(queries))` matrix with
        symmetric off-diagonal entries, optional `max_neighbors` row pruning on off-diagonal neighbors, and
        self-similarity diagonal entries when `include_diagonal=True`. When `targets is not None` (cross-search),
        returns a rectangular `(len(queries), len(targets))` matrix (`include_diagonal` is ignored).
        """
        ...

    def _finalize_similarity_matrix(
        self,
        n_rows: int,
        n_cols: int,
        rows: Types.Int32Array,
        cols: Types.Int32Array,
        vals: Types.Float64Array,
        *,
        is_self: bool,
        diag: Types.Float64Array | None,
    ) -> CSRMatrix:
        csr = (
            CSRMatrix.from_coo(n_rows, n_cols, rows, cols, vals, dup_op="max", drop_diagonal=is_self)
            if len(rows) > 0
            else CSRMatrix.empty(n_rows, n_cols)
        )
        if self.max_neighbors > 0 and csr.nnz > 0:
            csr = csr.prune(0.0, int(self.max_neighbors), drop_diagonal=is_self)
        if is_self and diag is not None:
            csr = csr.with_diagonal(diag)
        return csr

    def _cluster_greedy(self, seqs: Seqs) -> Clusters:
        r"""Partition `seqs` via longest-first greedy representative cover over `self.build_graph(seqs)`."""
        graph = self.build_graph(seqs)
        return GreedyCoverClusterer(symmetrize=False).cluster(graph, priorities=seqs.lengths)

    def cluster(self, seqs: Seqs, /) -> Clusters:
        r"""Partition `seqs` into disjoint sequence clusters ([`Clusters`][baclib.math.clustering.Clusters])."""
        n = len(seqs)
        if n == 0:
            return Clusters.empty()
        if n == 1:
            return Clusters(
                representatives=np.zeros(1, dtype=np.int32),
                members=np.zeros(1, dtype=np.int32),
                offsets=np.zeros(1, dtype=np.int32),
                lengths=np.ones(1, dtype=np.int32),
            )
        if self.greedy or self.graph_clusterer is None:
            return self._cluster_greedy(seqs)
        graph = self.build_graph(seqs)
        if self.max_neighbors > 0 and graph.total_nnz > 0:
            pruned = graph.to_csr(use_weights=True).prune(0.0, int(self.max_neighbors), True)
            graph = Graphs.from_csr(pruned, node_types=graph.node_types, directed=True)
        return self.graph_clusterer.cluster(graph)

    def __call__(self, seqs: Seqs, /) -> Clusters:
        r"""Partition `seqs` into disjoint sequence clusters ([`Clusters`][baclib.math.clustering.Clusters])."""
        return self.cluster(seqs)


# 1. SeederClusterer ---------------------------------------------------------------------------------------------------
class SeederClusterer(SeqClusterer):
    r"""Positional seed-based sequence clusterer (`MinimizerSeeder`, `SyncmerSeeder`, `RandstrobeSeeder`)."""

    seeder: SeederBase = MinimizerSeeder()
    anchor_finder: AnchorFinder | None = None
    metric: SeedMetric | int = SeedMetric.CONTAINMENT
    min_shared_seeds: int = 1
    min_similarity: float = 0.0
    min_coverage: float = 0.8
    coverage_mode: CoverageMode | int = CoverageMode.BIDIRECTIONAL

    def __post_init__(self) -> None:
        if self.min_shared_seeds < 1:
            raise ValueError(f"min_shared_seeds must be >= 1; got {self.min_shared_seeds}.")
        if self.min_similarity < 0.0:
            raise ValueError(f"min_similarity must be >= 0.0; got {self.min_similarity}.")
        self._validate_base(self.min_coverage, self.coverage_mode)
        SeedMetric(int(self.metric))

    def build_graph(self, seqs: Seqs, /) -> Graphs[Any]:
        r"""Build a 1-graph undirected similarity [`Graphs`][baclib.graph.models.Graphs] batch from shared seeds."""
        n = len(seqs)
        if n == 0:
            return Graphs.empty()

        seeds = self.seeder(seqs)
        if seeds.total_elements == 0:
            return Graphs.from_coo(n, Types.EMPTY_U32, Types.EMPTY_U32, directed=False)

        metric_enum = SeedMetric(int(self.metric))
        cov_enum = CoverageMode(int(self.coverage_mode))
        bidir_cov = float(self.min_coverage) if cov_enum == CoverageMode.BIDIRECTIONAL else 0.0
        eff_finder = (
            self.anchor_finder.replace(
                min_score=self.min_shared_seeds,
                min_coverage=bidir_cov,
                upper_triangle=True,
                mode="aggregate",
            )
            if self.anchor_finder is not None
            else AnchorFinder(
                k=self.seeder.k,
                min_score=self.min_shared_seeds,
                min_coverage=bidir_cov,
                upper_triangle=True,
                mode="aggregate",
            )
        )

        need_seqs = metric_enum == SeedMetric.UNGAPPED_SCORE or eff_finder.min_ungapped_score > 0
        anchors = eff_finder(
            seeds,
            queries=seqs if need_seqs else None,
            targets=seqs if need_seqs else None,
        )
        if len(anchors) == 0:
            return Graphs.from_coo(n, Types.EMPTY_U32, Types.EMPTY_U32, directed=False)

        anchor_scores = anchors.scores
        if metric_enum == SeedMetric.UNGAPPED_SCORE:
            diag_scores, _ = eff_finder.matrix.score_diagonals(
                seqs, seqs, anchors.query_indices, anchors.target_indices, anchors.offsets, window=eff_finder.window
            )
            anchor_scores = np.maximum(0, diag_scores).astype(np.uint32)

        u_idx, v_idx, et_arr = NativeSeq.cluster_filter_seed_anchors(
            anchors.query_indices,
            anchors.target_indices,
            anchor_scores,
            seeds.lengths,
            seqs.lengths,
            int(metric_enum),
            int(self.min_shared_seeds),
            float(self.min_similarity),
            float(self.min_coverage),
            int(cov_enum),
            float(self.weight_scale),
        )
        return Graphs.from_coo(n, u_idx, v_idx, et_arr, directed=False, expand_undirected=True)

    def build_matrix(
        self,
        queries: Seqs,
        targets: Seqs | None = None,
        *,
        include_diagonal: bool = True,
    ) -> CSRMatrix:
        r"""Build a `float64` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] from shared seeds (self or cross-search)."""
        is_self = targets is None
        eff_targets = queries if is_self else targets
        n_q, n_t = len(queries), len(eff_targets)
        if n_q == 0 or n_t == 0:
            return CSRMatrix.empty(n_q, n_t)

        metric_enum = SeedMetric(int(self.metric))
        cov_enum = CoverageMode(int(self.coverage_mode))
        bidir_cov = float(self.min_coverage) if cov_enum == CoverageMode.BIDIRECTIONAL else 0.0
        eff_finder = (
            self.anchor_finder.replace(
                min_score=self.min_shared_seeds,
                min_coverage=bidir_cov,
                upper_triangle=is_self,
                mode="aggregate",
            )
            if self.anchor_finder is not None
            else AnchorFinder(
                k=self.seeder.k,
                min_score=self.min_shared_seeds,
                min_coverage=bidir_cov,
                upper_triangle=is_self,
                mode="aggregate",
            )
        )
        q_seeds = self.seeder(queries)
        t_seeds = q_seeds if is_self else self.seeder(eff_targets)

        diag: Types.Float64Array | None = None
        if is_self and include_diagonal:
            if metric_enum in (SeedMetric.CONTAINMENT, SeedMetric.JACCARD):
                diag = np.where(q_seeds.lengths > 0, 1.0, 0.0).astype(np.float64)
            elif metric_enum == SeedMetric.SHARED_SEEDS:
                diag = q_seeds.lengths.astype(np.float64)
            else:
                diag = np.maximum(0, eff_finder.matrix.self_scores(queries)).astype(np.float64)

        if q_seeds.total_elements == 0 or t_seeds.total_elements == 0 or (is_self and n_q <= 1):
            return self._finalize_similarity_matrix(
                n_q, n_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_F64, is_self=is_self, diag=diag
            )

        need_seqs = metric_enum == SeedMetric.UNGAPPED_SCORE or eff_finder.min_ungapped_score > 0
        anchors = eff_finder(
            q_seeds,
            None if is_self else t_seeds,
            queries=queries if need_seqs else None,
            targets=eff_targets if need_seqs else None,
        )
        if len(anchors) == 0:
            return self._finalize_similarity_matrix(
                n_q, n_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_F64, is_self=is_self, diag=diag
            )

        anchor_scores = anchors.scores
        if metric_enum == SeedMetric.UNGAPPED_SCORE:
            diag_scores, _ = eff_finder.matrix.score_diagonals(
                queries,
                eff_targets,
                anchors.query_indices,
                anchors.target_indices,
                anchors.offsets,
                window=eff_finder.window,
            )
            anchor_scores = np.maximum(0, diag_scores).astype(np.uint32)

        rows, cols, vals = NativeSeq.cluster_seed_matrix_pairs(
            anchors.query_indices,
            anchors.target_indices,
            anchor_scores,
            q_seeds.lengths,
            queries.lengths,
            t_seeds.lengths,
            eff_targets.lengths,
            int(metric_enum),
            int(self.min_shared_seeds),
            float(self.min_similarity),
            float(self.min_coverage),
            int(cov_enum),
            is_self,
        )
        return self._finalize_similarity_matrix(n_q, n_t, rows, cols, vals, is_self=is_self, diag=diag)


# 2. SketcherClusterer -------------------------------------------------------------------------------------------------
class SketcherClusterer(SeqClusterer):
    r"""Coordinate-free k-mer sketch sequence clusterer (`FracMinHashSketcher`, `MinHashSketcher`)."""

    sketcher: SketcherBase = FracMinHashSketcher()
    metric: SketchMetric | int = SketchMetric.ANI
    min_similarity: float = 0.9
    min_shared: int = 1
    min_coverage: float = 0.0
    coverage_mode: CoverageMode | int = CoverageMode.BIDIRECTIONAL

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_similarity <= 1.0):
            raise ValueError(f"min_similarity must be in [0.0, 1.0]; got {self.min_similarity}.")
        if self.min_shared < 1:
            raise ValueError(f"min_shared must be >= 1; got {self.min_shared}.")
        self._validate_base(self.min_coverage, self.coverage_mode)
        if SketchMetric(int(self.metric)) == SketchMetric.MASH_DISTANCE:
            raise ValueError(
                "SketcherClusterer requires a similarity metric; use SketchMetric.ANI instead of MASH_DISTANCE."
            )

    def build_graph(self, seqs: Seqs, /) -> Graphs[Any]:
        r"""Build a 1-graph undirected similarity [`Graphs`][baclib.graph.models.Graphs] batch from k-mer sketches."""
        n = len(seqs)
        if n == 0:
            return Graphs.empty()

        u_idx, v_idx, et_arr = self._discover_sketch_edges_for(
            self.sketcher,
            seqs,
            metric=SketchMetric(int(self.metric)),
            min_similarity=self.min_similarity,
            min_shared=self.min_shared,
            min_coverage=self.min_coverage,
            cov_mode=CoverageMode(int(self.coverage_mode)),
            weight_scale=self.weight_scale,
            pack_weights=True,
        )
        return Graphs.from_coo(n, u_idx, v_idx, et_arr, directed=False, expand_undirected=True)

    def build_matrix(
        self,
        queries: Seqs,
        targets: Seqs | None = None,
        *,
        include_diagonal: bool = True,
    ) -> CSRMatrix:
        r"""Build a `float64` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] from k-mer sketches (self or cross-search)."""
        is_self = targets is None
        eff_targets = queries if is_self else targets
        n_q, n_t = len(queries), len(eff_targets)
        if n_q == 0 or n_t == 0:
            return CSRMatrix.empty(n_q, n_t)

        q_sk = self.sketcher(queries)
        t_sk = q_sk if is_self else self.sketcher(eff_targets)
        diag = np.where(q_sk.lengths > 0, 1.0, 0.0).astype(np.float64) if (is_self and include_diagonal) else None
        if q_sk.total_elements == 0 or t_sk.total_elements == 0 or (is_self and n_q <= 1):
            return self._finalize_similarity_matrix(
                n_q, n_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_F64, is_self=is_self, diag=diag
            )
        u_idx, v_idx, sims = q_sk.filter_pairs(
            None if is_self else t_sk,
            min_containment=self.min_similarity,
            min_shared=self.min_shared,
            metric=SketchMetric(int(self.metric)),
            k=self.sketcher._resolve_params()[0],
            upper_triangle=is_self,
        )
        rows, cols, vals = NativeSeq.cluster_sketch_matrix_pairs(
            u_idx,
            v_idx,
            sims,
            queries.lengths,
            eff_targets.lengths,
            float(self.min_coverage),
            int(CoverageMode(int(self.coverage_mode))),
            is_self,
        )
        return self._finalize_similarity_matrix(n_q, n_t, rows, cols, vals, is_self=is_self, diag=diag)


# 3. AlignerClusterer --------------------------------------------------------------------------------------------------
class AlignerClusterer(SeqClusterer):
    r"""Base-level pairwise alignment sequence clusterer with optional sketch, seed-anchor, or chain prefiltering."""

    sketcher: SketcherBase | None = None
    seeder: SeederBase | None = None
    anchor_finder: AnchorFinder | None = None
    chainer: Chainer | None = None
    aligner: PairwiseAligner = PairwiseAligner()
    metric: AlignmentMetric | int = AlignmentMetric.IDENTITY
    min_identity: float = 0.9
    min_coverage: float = 0.8
    coverage_mode: CoverageMode | int = CoverageMode.BIDIRECTIONAL
    min_score: int = 0
    min_bitscore: float = 0.0
    min_prefilter_similarity: float = 0.0
    min_prefilter_shared: int = 1

    def __post_init__(self) -> None:
        if self.sketcher is not None and (
            self.seeder is not None or self.anchor_finder is not None or self.chainer is not None
        ):
            raise ValueError("AlignerClusterer cannot specify both 'sketcher' and 'seeder'/'anchor_finder'/'chainer'.")
        if not (0.0 <= self.min_identity <= 1.0):
            raise ValueError(f"min_identity must be in [0.0, 1.0]; got {self.min_identity}.")
        if not (0.0 <= self.min_prefilter_similarity <= 1.0):
            raise ValueError(f"min_prefilter_similarity must be in [0.0, 1.0]; got {self.min_prefilter_similarity}.")
        if self.min_prefilter_shared < 1:
            raise ValueError(f"min_prefilter_shared must be >= 1; got {self.min_prefilter_shared}.")
        self._validate_base(self.min_coverage, self.coverage_mode)
        AlignmentMetric(int(self.metric))

    def _resolve_seed_engines(self, *, upper_triangle: bool = True) -> tuple[SeederBase, AnchorFinder]:
        r"""Resolve effective `(seeder, anchor_finder)` when seed/anchor/chain prefiltering is active."""
        eff_mat = self.aligner.effective_matrix
        default_alpha = Alphabet.DNA if eff_mat.alphabet.supports_canonical else Alphabet.MMSEQS
        default_k = (
            self.anchor_finder.k if self.anchor_finder is not None else (11 if default_alpha == Alphabet.DNA else 5)
        )
        eff_seeder = (
            self.seeder
            if self.seeder is not None
            else MinimizerSeeder(alphabet=default_alpha, k=default_k, w=1, canonical=default_alpha.supports_canonical)
        )
        target_mode = "all" if self.chainer is not None else "aggregate"
        if self.anchor_finder is not None:
            eff_finder = self.anchor_finder.replace(
                upper_triangle=upper_triangle,
                mode=target_mode if self.chainer is not None else self.anchor_finder.mode,
            )
        else:
            eff_finder = AnchorFinder(
                k=eff_seeder.k,
                min_score=self.min_prefilter_shared,
                upper_triangle=upper_triangle,
                mode=target_mode,
                matrix=eff_mat,
            )
        return eff_seeder, eff_finder

    def _prefilter_sketch_pairs(
        self,
        queries: Seqs,
        cov_enum: CoverageMode,
        targets: Seqs | None = None,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        assert self.sketcher is not None
        if targets is None:
            u_idx, v_idx, _ = self._discover_sketch_edges_for(
                self.sketcher,
                queries,
                metric=SketchMetric.MAX_CONTAINMENT,
                min_similarity=self.min_prefilter_similarity,
                min_shared=self.min_prefilter_shared,
                min_coverage=self.min_coverage,
                cov_mode=cov_enum,
                pack_weights=False,
            )
            return u_idx, v_idx
        q_sk = self.sketcher(queries)
        t_sk = self.sketcher(targets)
        if q_sk.total_elements == 0 or t_sk.total_elements == 0:
            return Types.EMPTY_U32, Types.EMPTY_U32
        u_idx, v_idx, sims = q_sk.filter_pairs(
            t_sk,
            min_containment=self.min_prefilter_similarity,
            min_shared=self.min_prefilter_shared,
            metric=SketchMetric.MAX_CONTAINMENT,
            k=self.sketcher._resolve_params()[0],
            upper_triangle=False,
        )
        rows, cols, _ = NativeSeq.cluster_sketch_matrix_pairs(
            u_idx,
            v_idx,
            sims,
            queries.lengths,
            targets.lengths,
            float(self.min_coverage),
            int(cov_enum),
            False,
        )
        return rows.astype(np.uint32, copy=False), cols.astype(np.uint32, copy=False)

    def _prefilter_seed_anchors(
        self,
        queries: Seqs,
        cov_enum: CoverageMode,
        *,
        targets: Seqs | None = None,
        aggregate_only: bool = False,
    ) -> Anchors:
        is_self = targets is None
        eff_targets = queries if is_self else targets
        eff_seeder, eff_finder = self._resolve_seed_engines(upper_triangle=is_self)
        q_seeds = eff_seeder(queries)
        t_seeds = q_seeds if is_self else eff_seeder(eff_targets)
        if q_seeds.total_elements == 0 or t_seeds.total_elements == 0:
            return Anchors.empty()
        bidir_cov = float(self.min_coverage) if cov_enum == CoverageMode.BIDIRECTIONAL else 0.0
        updates: dict[str, Any] = {"min_coverage": bidir_cov, "upper_triangle": is_self}
        if aggregate_only:
            updates["mode"] = "aggregate"
        return eff_finder.replace(**updates)(
            q_seeds,
            None if is_self else t_seeds,
            queries=queries,
            targets=eff_targets,
        )

    def _prefilter_and_align(
        self,
        queries: Seqs,
        cov_enum: CoverageMode,
        targets: Seqs | None = None,
    ) -> PairwiseAlignments:
        r"""Run configured prefilter (`sketcher`, `seeder`/`anchor_finder`/`chainer`, or all-pairs) and align pairs."""
        is_self = targets is None
        eff_targets = queries if is_self else targets
        if self.sketcher is not None:
            u_idx, v_idx = self._prefilter_sketch_pairs(queries, cov_enum, targets)
            return (
                PairwiseAlignments.empty()
                if len(u_idx) == 0
                else self.aligner(queries, eff_targets, query_indices=u_idx, target_indices=v_idx, emit_cigar=False)
            )

        if self.seeder is not None or self.anchor_finder is not None or self.chainer is not None:
            anchors = self._prefilter_seed_anchors(queries, cov_enum, targets=targets)
            if len(anchors) == 0:
                return PairwiseAlignments.empty()
            if self.chainer is not None:
                if len(chains := self.chainer(anchors, queries=queries, primary_only=True).top_chains()) == 0:
                    return PairwiseAlignments.empty()
                return self.aligner.align_chains(queries, eff_targets, chains, emit_cigar=False)
            return self.aligner(queries, eff_targets, guide=anchors, emit_cigar=False)

        if is_self:
            u_idx, v_idx = NativeSeq.cluster_upper_triangle_pairs(
                queries.lengths, float(self.min_coverage), int(cov_enum)
            )
        else:
            u_idx, v_idx = NativeSeq.cluster_cross_pairs(
                queries.lengths, eff_targets.lengths, float(self.min_coverage), int(cov_enum)
            )
        return (
            PairwiseAlignments.empty()
            if len(u_idx) == 0
            else self.aligner(queries, eff_targets, query_indices=u_idx, target_indices=v_idx, emit_cigar=False)
        )

    def build_graph(self, seqs: Seqs, /) -> Graphs[Any]:
        r"""Build a 1-graph undirected similarity [`Graphs`][baclib.graph.models.Graphs] batch from pairwise alignments."""
        n = len(seqs)
        if n == 0:
            return Graphs.empty()

        metric_enum = AlignmentMetric(int(self.metric))
        cov_enum = CoverageMode(int(self.coverage_mode))
        alns = self._prefilter_and_align(seqs, cov_enum)
        if len(alns) == 0:
            empty = np.empty(0, dtype=np.uint32)
            return Graphs.from_coo(n, empty, empty, directed=False)

        mat = self.aligner.effective_matrix
        self_sc = mat.self_scores(seqs) if metric_enum == AlignmentMetric.NORMALIZED_SCORE else None
        kept_u, kept_v, et_arr = NativeSeq.cluster_filter_alignments(
            alns,
            seqs.lengths,
            self_sc,
            mat.lambda_,
            mat.ln_k,
            int(metric_enum),
            float(self.min_identity),
            float(self.min_coverage),
            int(cov_enum),
            int(self.min_score),
            float(self.min_bitscore),
            float(self.weight_scale),
        )
        return Graphs.from_coo(n, kept_u, kept_v, et_arr, directed=False, expand_undirected=True)

    def build_matrix(
        self,
        queries: Seqs,
        targets: Seqs | None = None,
        *,
        include_diagonal: bool = True,
    ) -> CSRMatrix:
        r"""Build a `float64` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] from pairwise alignments (self or cross-search)."""
        is_self = targets is None
        eff_targets = queries if is_self else targets
        n_q, n_t = len(queries), len(eff_targets)
        if n_q == 0 or n_t == 0:
            return CSRMatrix.empty(n_q, n_t)

        metric_enum = AlignmentMetric(int(self.metric))
        cov_enum = CoverageMode(int(self.coverage_mode))
        mat = self.aligner.effective_matrix
        need_q_self = metric_enum == AlignmentMetric.NORMALIZED_SCORE or (
            is_self and include_diagonal and metric_enum in (AlignmentMetric.SCORE, AlignmentMetric.BITSCORE)
        )
        q_self = mat.self_scores(queries) if need_q_self else None
        t_self = (
            q_self
            if is_self
            else (mat.self_scores(eff_targets) if metric_enum == AlignmentMetric.NORMALIZED_SCORE else None)
        )

        diag: Types.Float64Array | None = None
        if is_self and include_diagonal:
            if metric_enum == AlignmentMetric.IDENTITY:
                diag = np.where(queries.lengths > 0, 1.0, 0.0).astype(np.float64)
            elif metric_enum == AlignmentMetric.NORMALIZED_SCORE:
                assert q_self is not None
                diag = np.where(q_self > 0, 1.0, 0.0).astype(np.float64)
            elif metric_enum == AlignmentMetric.SCORE:
                assert q_self is not None
                diag = np.maximum(0, q_self).astype(np.float64)
            else:
                assert q_self is not None
                diag = mat.bitscore(q_self).astype(np.float64)

        if is_self and n_q <= 1:
            return self._finalize_similarity_matrix(
                n_q, n_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_F64, is_self=is_self, diag=diag
            )

        alns = self._prefilter_and_align(queries, cov_enum, targets)
        if len(alns) == 0:
            return self._finalize_similarity_matrix(
                n_q, n_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_F64, is_self=is_self, diag=diag
            )

        rows, cols, vals = NativeSeq.cluster_alignment_matrix_pairs(
            alns,
            queries.lengths,
            q_self if metric_enum == AlignmentMetric.NORMALIZED_SCORE else None,
            eff_targets.lengths,
            t_self if metric_enum == AlignmentMetric.NORMALIZED_SCORE else None,
            mat.lambda_,
            mat.ln_k,
            int(metric_enum),
            float(self.min_identity),
            float(self.min_coverage),
            int(cov_enum),
            int(self.min_score),
            float(self.min_bitscore),
            is_self,
        )
        return self._finalize_similarity_matrix(n_q, n_t, rows, cols, vals, is_self=is_self, diag=diag)

    def _cluster_greedy(self, seqs: Seqs) -> Clusters:
        r"""Fused parallel Rust CD-HIT / MMseqs2 longest-first greedy clustering."""
        n = len(seqs)
        if n == 0:
            return Clusters.empty()
        if self.chainer is not None:
            return super()._cluster_greedy(seqs)

        mat = self.aligner.effective_matrix
        alph = mat.alphabet
        if self.aligner.both_strands and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")

        cov_enum = CoverageMode(int(self.coverage_mode))
        metric_enum = AlignmentMetric(int(self.metric))
        has_prefilter = False
        use_seeded_guide = False
        cand_indptr = np.zeros(1, dtype=np.uint32)
        cand_targets = np.empty(0, dtype=np.uint32)
        cand_offsets = np.empty(0, dtype=np.int32)

        if self.sketcher is not None:
            has_prefilter = True
            u_idx, v_idx = self._prefilter_sketch_pairs(seqs, cov_enum)
            cand_indptr, cand_targets, cand_offsets = NativeSeq.cluster_candidate_csr(
                n, u_idx, v_idx, np.zeros(len(u_idx), dtype=np.int32)
            )
        elif self.seeder is not None or self.anchor_finder is not None:
            has_prefilter = True
            use_seeded_guide = True
            anchors = self._prefilter_seed_anchors(seqs, cov_enum, aggregate_only=True)
            cand_indptr, cand_targets, cand_offsets = NativeSeq.cluster_candidate_csr(
                n, anchors.query_indices, anchors.target_indices, anchors.offsets
            )

        mode_id = int(AlignMode.resolve(self.aligner.mode))
        comp_lut = alph.complement_lut if alph.supports_canonical else Alphabet.DNA.complement_lut

        return NativeSeq.align_greedy_cluster(
            seqs,
            has_prefilter=has_prefilter,
            use_seeded_guide=use_seeded_guide,
            cand_indptr=cand_indptr,
            cand_targets=cand_targets,
            cand_offsets=cand_offsets,
            lut=mat.lut,
            comp_lut=comp_lut,
            gap_open=int(self.aligner.gap_open),
            gap_extend=int(self.aligner.gap_extend),
            k=int(self.aligner.k),
            block_size=int(self.aligner.block_size),
            z_drop=int(self.aligner.z_drop),
            mode_id=mode_id,
            both_strands=bool(self.aligner.both_strands),
            lambda_=mat.lambda_,
            ln_k=mat.ln_k,
            metric_id=int(metric_enum),
            min_identity=float(self.min_identity),
            min_coverage=float(self.min_coverage),
            cov_mode=int(cov_enum),
            min_score=int(self.min_score),
            min_bitscore=float(self.min_bitscore),
            out_cls=Clusters,
        )
