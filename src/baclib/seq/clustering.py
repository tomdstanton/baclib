r"""Sequence clustering pipelines bridging seeding, [k-mer](https://en.wikipedia.org/wiki/K-mer) sketching, pairwise alignment, and graph partitioning.

Microbial genomics spans multiple clustering regimes: dereplicating bacterial assemblies at
species-level ANI ($\ge 95\%$), grouping predicted prokaryotic CDSs into pangenome gene families,
and removing near-identical redundancy in the style of
[CD-HIT](https://sites.google.com/view/cd-hit) and
[MMseqs2](https://github.com/soedinglab/MMseqs2) (including Linclust).

This module composes baclib sequence representations
([`SeederBase`][baclib.seq.kmers.seeds.SeederBase],
[`SketcherBase`][baclib.seq.kmers.sketches.SketcherBase],
[`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder],
[`Chainer`][baclib.seq.align.chaining.Chainer],
[`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner]) with
[Compressed Sparse Row (CSR)](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
graph community detection ([`GraphClusterer`][baclib.graph.clustering.GraphClusterer],
defaulting to the [Leiden algorithm](https://en.wikipedia.org/wiki/Leiden_algorithm) via
[`LeidenClusterer`][baclib.graph.clustering.LeidenClusterer]) and longest-first greedy
representative clustering (`greedy=True`) inside a [`Pipeline`][baclib.pipeline.Pipeline]:

- [`SketcherClusterer`][baclib.seq.clustering.SketcherClusterer]: Alignment-free k-mer sketch
  clustering via an $O(\text{hits})$ radix-sorted inverted index.
- [`SeederClusterer`][baclib.seq.clustering.SeederClusterer]: Positional seed-anchor
  clustering over minimizers, syncmers, or randstrobes (with optional diagonal ungapped
  scoring).
- [`AlignerClusterer`][baclib.seq.clustering.AlignerClusterer]: Cascaded prefilter
  (`sketcher` or `seeder`/`anchor_finder`/`chainer`),
  [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) base-level pairwise
  alignment verification, and graph partitioning or a fused parallel
  [Rust](https://www.rust-lang.org/) longest-first greedy cover.

Mathematical Model:
    Given aligned query/target spans $a_q, a_t$ and sequence lengths $\ell_q, \ell_t$ with
    fractional coverages $c_q = a_q / \ell_q$ and $c_t = a_t / \ell_t$, the four CD-HIT /
    MMseqs2 `SeqClusterer.CoverageMode` criteria evaluate:

    - `"bidirectional"`: $\min(c_q, c_t) \ge c_{\min}$ (length prefilter:
      $\min(\ell_q, \ell_t) / \max(\ell_q, \ell_t) \ge c_{\min}$).
    - `"shorter"`: $c_{\text{short}} \ge c_{\min}$.
    - `"longer"`: $c_{\text{long}} \ge c_{\min}$ (same length-ratio prefilter as `"bidirectional"`).
    - `"unidirectional"`: $\max(c_q, c_t) \ge c_{\min}$.

    For verified alignments with $m$ matches, $\text{mm}$ mismatches, $g$ gap columns, raw
    score $S$, and Karlin-Altschul parameters $(\lambda, \ln K)$, edge weights are computed
    under `AlignerClusterer.Metric` as identity $I = m / (m + \text{mm} + g)$, bitscore
    $S' = (\lambda S - \ln K) / \ln 2$, raw score $S$, or self-normalized score
    $S_{\text{norm}} = 2 S / (S_{qq} + S_{tt}) \in [0, 1]$, then quantized to 31-bit integer
    CSR weights via $\operatorname{clip}(\lfloor w \cdot \text{weight\_scale} + 0.5 \rfloor, 1, 2^{31} - 1)$.

References:
    - Li, W., & Godzik, A. (2006). Cd-hit: a fast program for clustering and comparing large
      sets of protein or nucleotide sequences. *Bioinformatics*, 22(13), 1658-1659.
    - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence
      searching for the analysis of massive data sets. *Nature Biotechnology*, 35(11),
      1026-1028.
    - Steinegger, M., & Söding, J. (2018). Clustering huge protein sequence sets in linear
      time. *Nature Communications*, 9, 2542.
    - Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden:
      guaranteeing well-connected communities. *Scientific Reports*, 9, 5233.

Examples:
    Cluster two bacterial protein families with cascaded alignment verification:

    ```python
    from baclib.seq.align.pairwise import PairwiseAligner
    from baclib.seq.align.score import SubstitutionMatrix
    from baclib.seq.clustering import AlignerClusterer
    from baclib.seq.models import Seqs

    prots = Seqs.from_parts(
        [b"dnaA_1", b"dnaA_2", b"recA_1", b"recA_2"],
        [
            b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ",
            b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGAGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRR",
            b"MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGIL",
            b"MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGIV",
        ],
    )
    clusterer = AlignerClusterer(
        aligner=PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62),
        min_identity=0.85,
        min_coverage=0.8,
        greedy=True,
    )
    clusters = clusterer(prots)
    assert len(clusters) == 2
    assert clusterer.build_matrix(prots).shape == (4, 4)
    ```
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal

import numpy as np

from baclib._native.seq import NativeSeq
from baclib.graph.clustering import GraphClusterer, GreedyCoverClusterer, LeidenClusterer
from baclib.graph.models import Graphs
from baclib.math.clustering import Clusters
from baclib.math.sparse import CSRMatrix
from baclib.pipeline import Pipeline
from baclib.seq.align.anchors import AnchorFinder, Anchors
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseAlignments
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder, SeederBase
from baclib.seq.kmers.sketches import FracMinHashSketcher, SketcherBase, Sketches
from baclib.seq.models import Seqs
from baclib.types import Types


# Base Class -----------------------------------------------------------------------------------------------------------
class SeqClusterer(Pipeline[Seqs, Clusters], ABC):
    r"""Abstract base class for sequence clustering pipelines transforming [`Seqs`][baclib.seq.models.Seqs] into [`Clusters`][baclib.math.clustering.Clusters].

    Concrete subclasses ([`SeederClusterer`][baclib.seq.clustering.SeederClusterer],
    [`SketcherClusterer`][baclib.seq.clustering.SketcherClusterer],
    [`AlignerClusterer`][baclib.seq.clustering.AlignerClusterer]) implement sparse similarity
    discovery via [`build_graph`][baclib.seq.clustering.SeqClusterer.build_graph] and
    [`build_matrix`][baclib.seq.clustering.SeqClusterer.build_matrix], while this base class
    handles top-`max_neighbors` row pruning and partitioning via either a
    [`GraphClusterer`][baclib.graph.clustering.GraphClusterer] or longest-first greedy cover.

    Attributes:
        streamable: Always `False` because clustering requires global access to all sequences.
        graph_clusterer: [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
            graph partitioning engine used when `greedy=False` (`None` falls back to greedy cover).
        greedy: If `True`, run longest-first greedy representative clustering
            ([CD-HIT](https://sites.google.com/view/cd-hit) /
            [MMseqs2](https://github.com/soedinglab/MMseqs2) Linclust style) instead of community
            detection on the similarity graph.
        max_neighbors: Cap ($> 0$) keeping at most this many highest-weight off-diagonal
            neighbors per sequence (0 disables pruning).
        weight_scale: Positive multiplier mapping continuous similarity weights into quantized
            31-bit CSR integer edge weights.
    """

    type CoverageMode = Literal["bidirectional", "shorter", "longer", "unidirectional"]
    _COVERAGE_OPCODES: ClassVar[dict[str, int]] = {
        "bidirectional": 0,
        "shorter": 1,
        "longer": 2,
        "unidirectional": 3,
    }

    streamable: ClassVar[bool] = False

    graph_clusterer: GraphClusterer | None = LeidenClusterer()
    greedy: bool = False
    max_neighbors: int = 0
    weight_scale: float = 1000.0

    def __post_init__(self) -> None:
        if self.max_neighbors < 0:
            raise ValueError(f"max_neighbors must be >= 0; got {self.max_neighbors}.")

    @classmethod
    def _resolve_coverage_mode(cls, mode: str) -> int:
        if not isinstance(mode, str) or (cov_id := cls._COVERAGE_OPCODES.get(mode)) is None:
            raise ValueError(f"Unsupported coverage mode: {mode!r}. Expected one of {tuple(cls._COVERAGE_OPCODES)}.")
        return cov_id

    def _validate_base(self, min_coverage: float, coverage_mode: str) -> None:
        if self.max_neighbors < 0:
            raise ValueError(f"max_neighbors must be >= 0; got {self.max_neighbors}.")
        if not (0.0 <= min_coverage <= 1.0):
            raise ValueError(f"min_coverage must be in [0.0, 1.0]; got {min_coverage}.")
        if self.weight_scale <= 0.0:
            raise ValueError(f"weight_scale must be > 0.0; got {self.weight_scale}.")
        self._resolve_coverage_mode(coverage_mode)

    @staticmethod
    def _dedup_max_edges(
        u_idx: Types.UInt32Array,
        v_idx: Types.UInt32Array,
        et_arr: Types.UInt32Array,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        if len(u_idx) <= 1:
            return u_idx, v_idx, et_arr
        order = np.lexsort((v_idx, u_idx))
        su, sv, se = u_idx[order], v_idx[order], et_arr[order]
        starts_mask = np.empty(len(order), dtype=np.bool_)
        starts_mask[0] = True
        starts_mask[1:] = (su[1:] != su[:-1]) | (sv[1:] != sv[:-1])
        if bool(np.all(starts_mask)):
            return u_idx, v_idx, et_arr
        starts = np.flatnonzero(starts_mask)
        return su[starts], sv[starts], np.maximum.reduceat(se, starts)

    @classmethod
    def _discover_sketch_edges_for(
        cls,
        sketcher: SketcherBase,
        seqs: Seqs,
        *,
        metric: Sketches.SimilarityMetric,
        min_similarity: float,
        min_shared: int,
        min_coverage: float,
        cov_mode: SeqClusterer.CoverageMode,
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
            k=sketcher.resolve_params()[0],
            upper_triangle=True,
        )
        return NativeSeq.cluster_filter_sketch_edges(
            u_idx,
            v_idx,
            sims,
            seqs.lengths,
            float(min_coverage),
            cls._resolve_coverage_mode(cov_mode),
            float(weight_scale),
            pack_weights,
        )

    @abstractmethod
    def build_graph(self, seqs: Seqs, /) -> Graphs[Any]:
        r"""Construct a 1-graph undirected sequence similarity [`Graphs`][baclib.graph.models.Graphs] batch for `seqs`.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch of $N$ sequences.

        Returns:
            A 1-record undirected [`Graphs`][baclib.graph.models.Graphs] batch with $N$
            vertices and quantized positive edge weights scaled by `self.weight_scale`.
        """
        ...

    @abstractmethod
    def build_matrix(
        self,
        queries: Seqs,
        targets: Seqs | None = None,
        *,
        include_diagonal: bool = True,
    ) -> CSRMatrix:
        r"""Construct a sparse similarity [`CSRMatrix`][baclib.math.sparse.CSRMatrix] for `queries`.

        When `targets is None` (self-search), returns a square `(len(queries), len(queries))`
        matrix with symmetric off-diagonal entries, optional `max_neighbors` row pruning on
        off-diagonal neighbors, and self-similarity diagonal entries when
        `include_diagonal=True`. When `targets is not None` (cross-search), returns a
        rectangular `(len(queries), len(targets))` matrix (`include_diagonal` is ignored).

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] defining matrix rows.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] defining matrix columns (`None`
                performs symmetric all-versus-all self-search).
            include_diagonal: If `True` during self-search, populate the main diagonal with
                each sequence's metric-specific self-similarity.

        Returns:
            A sparse [`CSRMatrix`][baclib.math.sparse.CSRMatrix] of surviving pairwise similarity
            scores.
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
        return GreedyCoverClusterer(symmetrize=False)(graph, priorities=seqs.lengths)

    def __call__(self, seqs: Seqs, /) -> Clusters:
        r"""Partition `seqs` into disjoint sequence clusters ([`Clusters`][baclib.math.clustering.Clusters]).

        Dispatches to longest-first greedy representative cover when `self.greedy=True` or
        `self.graph_clusterer is None`; otherwise builds the similarity graph via
        [`build_graph`][baclib.seq.clustering.SeqClusterer.build_graph], optionally prunes
        each row to `self.max_neighbors` top neighbors, and applies `self.graph_clusterer`.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch to partition.

        Returns:
            A [`Clusters`][baclib.math.clustering.Clusters] partition indexing every input
            sequence in 0 to `len(seqs) - 1`.

        Raises:
            ValueError: If clustering configuration is incompatible with the sequence alphabet
                (for example `both_strands=True` on a non-complementable alphabet).
        """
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
        return self.graph_clusterer(graph)


# 1. SeederClusterer ---------------------------------------------------------------------------------------------------
class SeederClusterer(SeqClusterer):
    r"""Positional seed-based sequence clusterer over minimizers, syncmers, or randstrobes.

    Extracts positional seeds with `seeder`, discovers diagonal-aggregated candidate pairs via
    [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder], filters by `min_shared_seeds`,
    `min_similarity`, and length-ratio coverage, and clusters the resulting sparse graph
    without running full gapped dynamic programming. Useful for fast pre-clustering of
    redundant bacterial CDSs, contigs, or long reads.

    Attributes:
        seeder: Positional [`SeederBase`][baclib.seq.kmers.seeds.SeederBase] extractor.
        anchor_finder: Custom [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder] template
            (scoring matrix and diagonal window are inherited when provided; `None` constructs a
            default aggregate finder matching `seeder.k`).
        metric: Similarity metric governing thresholding and graph/matrix edge weights. Let $c$
            denote the co-linear shared-seed count on the best diagonal between sequences $u$ and
            $v$ having $|S_u|$ and $|S_v|$ extracted seeds:

            - `"shared_seeds"`: Raw shared seed count $c$.
            - `"max_containment"`: Overlap-normalized seed containment
              $\min(1,\, c / \min(|S_u|, |S_v|))$.
            - `"jaccard"`: Seed [Jaccard index](https://en.wikipedia.org/wiki/Jaccard_index)
              $\min(1,\, c / (|S_u| + |S_v| - c))$.
            - `"ungapped_score"`: Maximum diagonal ungapped substitution score evaluated via
              `AnchorFinder.matrix.score_diagonals`.
        min_shared_seeds: Minimum co-linear shared seeds required per candidate pair ($\ge 1$).
        min_similarity: Minimum metric value required to retain an edge ($\ge 0$).
        min_coverage: Minimum sequence length-ratio coverage in [0, 1].
        coverage_mode: Length-ratio test mode (`SeqClusterer.CoverageMode`).

    Examples:
        Cluster closely related DNA loci using canonical minimizers:

        ```python
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.clustering import SeederClusterer
        from baclib.seq.kmers.seeds import MinimizerSeeder
        from baclib.seq.models import Seqs

        a = Seqs.random(Alphabet.DNA, n_seqs=1, length=400, rng=1)[0].seq.tobytes()
        b = Seqs.random(Alphabet.DNA, n_seqs=1, length=400, rng=2)[0].seq.tobytes()
        seqs = Seqs.from_parts([b"a1", b"a2", b"b1"], [a, a[:200] + b"G" + a[201:], b])
        clust = SeederClusterer(
            seeder=MinimizerSeeder(k=13, w=5, canonical=True),
            metric="max_containment",
            min_shared_seeds=5,
            min_similarity=0.5,
            greedy=True,
        )
        res = clust(seqs)
        assert len(res) == 2
        ```
    """

    type Metric = Literal["shared_seeds", "max_containment", "jaccard", "ungapped_score"]
    _METRIC_OPCODES: ClassVar[dict[str, int]] = {
        "shared_seeds": 0,
        "max_containment": 1,
        "jaccard": 2,
        "ungapped_score": 3,
    }

    seeder: SeederBase = MinimizerSeeder()
    anchor_finder: AnchorFinder | None = None
    metric: Metric = "max_containment"
    min_shared_seeds: int = 1
    min_similarity: float = 0.0
    min_coverage: float = 0.8
    coverage_mode: SeqClusterer.CoverageMode = "bidirectional"

    @classmethod
    def _resolve_metric(cls, metric: str) -> int:
        if not isinstance(metric, str) or (metric_id := cls._METRIC_OPCODES.get(metric)) is None:
            raise ValueError(
                f"Unsupported seed clustering metric: {metric!r}. Expected one of {tuple(cls._METRIC_OPCODES)}."
            )
        return metric_id

    def __post_init__(self) -> None:
        if self.min_shared_seeds < 1:
            raise ValueError(f"min_shared_seeds must be >= 1; got {self.min_shared_seeds}.")
        if self.min_similarity < 0.0:
            raise ValueError(f"min_similarity must be >= 0.0; got {self.min_similarity}.")
        self._validate_base(self.min_coverage, self.coverage_mode)
        self._resolve_metric(self.metric)

    def _resolve_finder(self, *, upper_triangle: bool) -> AnchorFinder:
        bidir_cov = float(self.min_coverage) if self.coverage_mode == "bidirectional" else 0.0
        if self.anchor_finder is not None:
            return self.anchor_finder.replace(
                min_score=self.min_shared_seeds,
                min_coverage=bidir_cov,
                upper_triangle=upper_triangle,
                mode="aggregate",
            )
        default_mat = (
            SubstitutionMatrix.DNA
            if self.seeder.alphabet in (Alphabet.DNA, Alphabet.RNA)
            else SubstitutionMatrix.BLOSUM62
        )
        return AnchorFinder(
            k=self.seeder.k,
            min_score=self.min_shared_seeds,
            min_coverage=bidir_cov,
            upper_triangle=upper_triangle,
            mode="aggregate",
            matrix=default_mat.for_alphabet(self.seeder.alphabet),
            both_strands=self.seeder.is_canonical,
        )

    @staticmethod
    def _score_anchor_diagonals(
        eff_finder: AnchorFinder,
        anchors: Anchors,
        queries: Seqs,
        targets: Seqs,
    ) -> Types.UInt32Array:
        mat = eff_finder.matrix
        neg = anchors.strands < 0
        if not bool(np.any(neg)):
            diag_scores, _ = mat.score_diagonals(
                queries,
                targets,
                anchors.query_indices,
                anchors.target_indices,
                anchors.offsets,
                window=eff_finder.window,
            )
            return np.maximum(0, diag_scores).astype(np.uint32)
        diag_scores = np.zeros(len(anchors), dtype=np.int32)
        pos = ~neg
        if bool(np.any(pos)):
            diag_scores[pos], _ = mat.score_diagonals(
                queries,
                targets,
                anchors.query_indices[pos],
                anchors.target_indices[pos],
                anchors.offsets[pos],
                window=eff_finder.window,
            )
        rc_q = queries.reverse_complement(mat.alphabet)
        diag_scores[neg], _ = mat.score_diagonals(
            rc_q,
            targets,
            anchors.query_indices[neg],
            anchors.target_indices[neg],
            anchors.offsets[neg],
            window=eff_finder.window,
        )
        return np.maximum(0, diag_scores).astype(np.uint32)

    def build_graph(self, seqs: Seqs, /) -> Graphs[Any]:
        r"""Build a 1-graph undirected similarity [`Graphs`][baclib.graph.models.Graphs] batch from shared seeds.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch.

        Returns:
            A 1-graph undirected [`Graphs`][baclib.graph.models.Graphs] batch weighted by
            `self.metric` scaled by `self.weight_scale`.
        """
        n = len(seqs)
        if n == 0:
            return Graphs.empty()

        seeds = self.seeder(seqs)
        if seeds.total_elements == 0:
            return Graphs.from_coo(n, Types.EMPTY_U32, Types.EMPTY_U32, directed=False)

        metric_id = self._resolve_metric(self.metric)
        cov_id = self._resolve_coverage_mode(self.coverage_mode)
        eff_finder = self._resolve_finder(upper_triangle=True)

        need_seqs = (
            self.metric == "ungapped_score"
            or eff_finder.min_ungapped_score > 0
            or eff_finder.both_strands
            or eff_finder.window > 0
        )
        rc_q_seeds = (
            self.seeder(seqs.reverse_complement(self.seeder.alphabet))
            if (eff_finder.both_strands and not seeds.is_canonical and self.seeder.alphabet.supports_canonical)
            else None
        )
        anchors = eff_finder(
            seeds,
            queries=seqs if need_seqs else None,
            targets=seqs if need_seqs else None,
            rc_query_seeds=rc_q_seeds,
        )
        if len(anchors) == 0:
            return Graphs.from_coo(n, Types.EMPTY_U32, Types.EMPTY_U32, directed=False)

        anchor_scores = (
            self._score_anchor_diagonals(eff_finder, anchors, seqs, seqs)
            if self.metric == "ungapped_score"
            else anchors.scores
        )

        u_idx, v_idx, et_arr = NativeSeq.cluster_filter_seed_anchors(
            anchors.query_indices,
            anchors.target_indices,
            anchor_scores,
            seeds.lengths,
            seqs.lengths,
            metric_id,
            int(self.min_shared_seeds),
            float(self.min_similarity),
            float(self.min_coverage),
            cov_id,
            float(self.weight_scale),
        )
        u_idx, v_idx, et_arr = self._dedup_max_edges(u_idx, v_idx, et_arr)
        return Graphs.from_coo(n, u_idx, v_idx, et_arr, directed=False, expand_undirected=True)

    def build_matrix(
        self,
        queries: Seqs,
        targets: Seqs | None = None,
        *,
        include_diagonal: bool = True,
    ) -> CSRMatrix:
        r"""Build a sparse [`CSRMatrix`][baclib.math.sparse.CSRMatrix] from shared seeds (self or cross-search).

        During self-search with `include_diagonal=True`, diagonal entries are 1.0 for
        `"max_containment"`/`"jaccard"` (when `seed_count > 0`), raw seed counts for
        `"shared_seeds"`, or substitution self-scores for `"ungapped_score"`.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] defining rows.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] defining columns (`None` for
                symmetric self-search).
            include_diagonal: Whether to populate diagonal entries on self-search.

        Returns:
            A sparse [`CSRMatrix`][baclib.math.sparse.CSRMatrix] of seed similarities.
        """
        is_self = targets is None
        eff_targets = queries if is_self else targets
        n_q, n_t = len(queries), len(eff_targets)
        if n_q == 0 or n_t == 0:
            return CSRMatrix.empty(n_q, n_t)

        metric_id = self._resolve_metric(self.metric)
        cov_id = self._resolve_coverage_mode(self.coverage_mode)
        eff_finder = self._resolve_finder(upper_triangle=is_self)
        q_seeds = self.seeder(queries)
        t_seeds = q_seeds if is_self else self.seeder(eff_targets)

        diag: Types.Float64Array | None = None
        if is_self and include_diagonal:
            if self.metric in ("max_containment", "jaccard"):
                diag = np.where(q_seeds.lengths > 0, 1.0, 0.0).astype(np.float64)
            elif self.metric == "shared_seeds":
                diag = q_seeds.lengths.astype(np.float64)
            else:
                diag = np.maximum(0, eff_finder.matrix.self_scores(queries)).astype(np.float64)

        if q_seeds.total_elements == 0 or t_seeds.total_elements == 0 or (is_self and n_q <= 1):
            return self._finalize_similarity_matrix(
                n_q, n_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_F64, is_self=is_self, diag=diag
            )

        need_seqs = (
            self.metric == "ungapped_score"
            or eff_finder.min_ungapped_score > 0
            or eff_finder.both_strands
            or eff_finder.window > 0
        )
        rc_q_seeds = (
            self.seeder(queries.reverse_complement(self.seeder.alphabet))
            if (eff_finder.both_strands and not q_seeds.is_canonical and self.seeder.alphabet.supports_canonical)
            else None
        )
        anchors = eff_finder(
            q_seeds,
            None if is_self else t_seeds,
            queries=queries if need_seqs else None,
            targets=eff_targets if need_seqs else None,
            rc_query_seeds=rc_q_seeds,
        )
        if len(anchors) == 0:
            return self._finalize_similarity_matrix(
                n_q, n_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_F64, is_self=is_self, diag=diag
            )

        anchor_scores = (
            self._score_anchor_diagonals(eff_finder, anchors, queries, eff_targets)
            if self.metric == "ungapped_score"
            else anchors.scores
        )

        rows, cols, vals = NativeSeq.cluster_seed_matrix_pairs(
            anchors.query_indices,
            anchors.target_indices,
            anchor_scores,
            q_seeds.lengths,
            queries.lengths,
            t_seeds.lengths,
            eff_targets.lengths,
            metric_id,
            int(self.min_shared_seeds),
            float(self.min_similarity),
            float(self.min_coverage),
            cov_id,
            is_self,
        )
        return self._finalize_similarity_matrix(n_q, n_t, rows, cols, vals, is_self=is_self, diag=diag)


# 2. SketcherClusterer -------------------------------------------------------------------------------------------------
class SketcherClusterer(SeqClusterer):
    r"""Coordinate-free [k-mer](https://en.wikipedia.org/wiki/K-mer) sketch sequence clusterer (`FracMinHashSketcher` or `MinHashSketcher`).

    Sketches every sequence in parallel with [MinHash](https://en.wikipedia.org/wiki/MinHash) /
    FracMinHash, queries the radix-sorted inverted index via
    [`Sketches.filter_pairs`][baclib.seq.kmers.sketches.Sketches.filter_pairs] in $O(\text{hits})$
    time, applies optional length-ratio coverage filtering, and partitions the sparse graph for
    species-level ANI dereplication ($\widehat{\text{ANI}} \ge 0.95$) across microbial genomes,
    plasmids, or metagenome-assembled genomes (MAGs).

    Note:
        `metric` must be a similarity metric (`"mash_distance"` is rejected; use `"ani"` with
        `min_similarity = 1 - max_distance`).

    Attributes:
        sketcher: Coordinate-free [`SketcherBase`][baclib.seq.kmers.sketches.SketcherBase] engine.
        metric: Similarity metric evaluated per pair (`Sketches.SimilarityMetric`).
        min_similarity: Minimum similarity in [0, 1] required to keep an edge.
        min_shared: Minimum shared sketch hashes required per pair ($\ge 1$).
        min_coverage: Minimum sequence length-ratio coverage in [0, 1].
        coverage_mode: Length-filtering mode (`SeqClusterer.CoverageMode`).

    Examples:
        Dereplicate synthetic chromosomes at 95% ANI using FracMinHash sketches:

        ```python
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.clustering import SketcherClusterer
        from baclib.seq.kmers.sketches import FracMinHashSketcher
        from baclib.seq.models import Seqs

        ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=2500, rng=7)[0].seq.tobytes()
        var = bytearray(ref)
        for pos in range(100, 2400, 120):
            var[pos] = ord("A") if var[pos] != ord("A") else ord("T")
        out = Seqs.random(Alphabet.DNA, n_seqs=1, length=2500, rng=8)[0].seq.tobytes()
        seqs = Seqs.from_parts([b"K12_a", b"K12_b", b"Z2491"], [ref, bytes(var), out])

        clust = SketcherClusterer(
            sketcher=FracMinHashSketcher(k=15, scaled=5),
            metric="ani",
            min_similarity=0.95,
            min_shared=5,
        )
        clusters = clust(seqs)
        assert len(clusters) == 2
        ```
    """

    sketcher: SketcherBase = FracMinHashSketcher()
    metric: Sketches.SimilarityMetric = "ani"
    min_similarity: float = 0.9
    min_shared: int = 1
    min_coverage: float = 0.0
    coverage_mode: SeqClusterer.CoverageMode = "bidirectional"

    def __post_init__(self) -> None:
        if not (0.0 <= self.min_similarity <= 1.0):
            raise ValueError(f"min_similarity must be in [0.0, 1.0]; got {self.min_similarity}.")
        if self.min_shared < 1:
            raise ValueError(f"min_shared must be >= 1; got {self.min_shared}.")
        self._validate_base(self.min_coverage, self.coverage_mode)
        Sketches.resolve_metric(self.metric, allow_distance=False)

    def build_graph(self, seqs: Seqs, /) -> Graphs[Any]:
        r"""Build a 1-graph undirected similarity [`Graphs`][baclib.graph.models.Graphs] batch from [k-mer](https://en.wikipedia.org/wiki/K-mer) sketches.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch.

        Returns:
            A 1-graph undirected [`Graphs`][baclib.graph.models.Graphs] batch weighted by
            `self.metric` scaled by `self.weight_scale`.
        """
        n = len(seqs)
        if n == 0:
            return Graphs.empty()

        u_idx, v_idx, et_arr = self._discover_sketch_edges_for(
            self.sketcher,
            seqs,
            metric=self.metric,
            min_similarity=self.min_similarity,
            min_shared=self.min_shared,
            min_coverage=self.min_coverage,
            cov_mode=self.coverage_mode,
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
        r"""Build a sparse [`CSRMatrix`][baclib.math.sparse.CSRMatrix] from [k-mer](https://en.wikipedia.org/wiki/K-mer) sketches (self or cross-search).

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] defining rows.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] defining columns (`None` for
                symmetric self-search).
            include_diagonal: If `True` on self-search, set diagonal entries to 1.0 for
                non-empty sketches and 0.0 for empty sketches.

        Returns:
            A sparse [`CSRMatrix`][baclib.math.sparse.CSRMatrix] of sketch similarities.
        """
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
            metric=self.metric,
            k=self.sketcher.resolve_params()[0],
            upper_triangle=is_self,
        )
        rows, cols, vals = NativeSeq.cluster_sketch_matrix_pairs(
            u_idx,
            v_idx,
            sims,
            queries.lengths,
            eff_targets.lengths,
            float(self.min_coverage),
            self._resolve_coverage_mode(self.coverage_mode),
            is_self,
        )
        return self._finalize_similarity_matrix(n_q, n_t, rows, cols, vals, is_self=is_self, diag=diag)


# 3. AlignerClusterer --------------------------------------------------------------------------------------------------
class AlignerClusterer(SeqClusterer):
    r"""Cascaded base-level pairwise alignment sequence clusterer ([MMseqs2](https://github.com/soedinglab/MMseqs2) / [CD-HIT](https://sites.google.com/view/cd-hit) style).

    Verifies candidate sequence pairs with exact
    [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) dynamic-programming
    alignment ([`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner]) using one of
    three candidate-generation regimes:

    - **Sketch prefilter** (`sketcher` set): Discovers candidate pairs via `"max_containment"`
      sketch filtering before alignment.
    - **Seed / anchor / chain prefilter** (`seeder`, `anchor_finder`, or `chainer` set):
      Extracts positional seeds and diagonal anchors (optionally chaining with `chainer`) to
      guide banded alignment, mirroring MMseqs2/Linclust cascaded prefiltering.
    - **All-pairs fallback** (none set): Evaluates all length-compatible pairs directly for
      exact clustering on small gene families.

    When `greedy=True` (and `chainer is None`), bypasses full graph materialization and runs
    a fused parallel [Rust](https://www.rust-lang.org/) longest-first greedy representative
    kernel that skips alignments against already-covered sequences.

    Note:
        `sketcher` and `seeder`/`anchor_finder`/`chainer` are mutually exclusive; configuring
        both raises `ValueError`.

    Attributes:
        sketcher: Coordinate-free [`SketcherBase`][baclib.seq.kmers.sketches.SketcherBase]
            prefilter (mutually exclusive with `seeder`/`anchor_finder`/`chainer`).
        seeder: Positional [`SeederBase`][baclib.seq.kmers.seeds.SeederBase] prefilter.
        anchor_finder: [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder] prefilter.
        chainer: [`Chainer`][baclib.seq.align.chaining.Chainer] for chain-guided alignment
            (`PairwiseAligner.align_chains`).
        aligner: Pairwise DP [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner]
            scoring candidate pairs.
        metric: Edge-weight metric (`AlignerClusterer.Metric`):

            - `"identity"`: Fractional alignment identity $I = m / (m + \text{mm} + g) \in [0, 1]$.
            - `"bitscore"`: Karlin-Altschul bitscore $S' = \max(0,\, (\lambda S - \ln K) / \ln 2)$.
            - `"score"`: Raw integer alignment substitution score $S$.
            - `"normalized_score"`: Self-score normalized similarity $2 S / (S_{qq} + S_{tt}) \in [0, 1]$.
        min_identity: Minimum fractional alignment identity $I \in [0, 1]$.
        min_coverage: Minimum aligned-span coverage $c_{\min} \in [0, 1]$.
        coverage_mode: Coverage mode (`SeqClusterer.CoverageMode`) applied to aligned spans and
            length prefilters.
        min_score: Minimum raw integer alignment score required to keep an edge.
        min_bitscore: Minimum Karlin-Altschul bitscore required to keep an edge.
        min_prefilter_similarity: Minimum `"max_containment"` similarity threshold when
            `sketcher` prefiltering is enabled.
        min_prefilter_shared: Minimum shared sketch hashes or seed hits required to pass
            prefiltering ($\ge 1$).

    References:
        - Li, W., & Godzik, A. (2006). Cd-hit: a fast program for clustering and comparing large
          sets of protein or nucleotide sequences. *Bioinformatics*, 22(13), 1658-1659.
        - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence
          searching for the analysis of massive data sets. *Nature Biotechnology*, 35(11),
          1026-1028.
        - Steinegger, M., & Söding, J. (2018). Clustering huge protein sequence sets in linear
          time. *Nature Communications*, 9, 2542.

    Examples:
        Cluster protein alleles via seed prefiltering followed by
        [BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM) alignment and export a self-normalized
        similarity matrix:

        ```python
        from baclib.seq.align.pairwise import PairwiseAligner
        from baclib.seq.align.score import SubstitutionMatrix
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.clustering import AlignerClusterer
        from baclib.seq.kmers.seeds import MinimizerSeeder
        from baclib.seq.models import Seqs

        prots = Seqs.from_parts(
            [b"p0", b"p1", b"p2"],
            [
                b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ",
                b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGAGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRR",
                b"MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGIL",
            ],
        )
        clust = AlignerClusterer(
            seeder=MinimizerSeeder(alphabet=Alphabet.MMSEQS, k=5, w=1, canonical=False),
            aligner=PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62),
            metric="normalized_score",
            min_identity=0.80,
            min_coverage=0.80,
        )
        res = clust(prots)
        mat = clust.build_matrix(prots)
        assert len(res) == 2
        assert mat.nnz == 5
        ```
    """

    type Metric = Literal["identity", "bitscore", "score", "normalized_score"]
    _METRIC_OPCODES: ClassVar[dict[str, int]] = {
        "identity": 0,
        "bitscore": 1,
        "score": 2,
        "normalized_score": 3,
    }

    sketcher: SketcherBase | None = None
    seeder: SeederBase | None = None
    anchor_finder: AnchorFinder | None = None
    chainer: Chainer | None = None
    aligner: PairwiseAligner = PairwiseAligner()
    metric: Metric = "identity"
    min_identity: float = 0.9
    min_coverage: float = 0.8
    coverage_mode: SeqClusterer.CoverageMode = "bidirectional"
    min_score: int = 0
    min_bitscore: float = 0.0
    min_prefilter_similarity: float = 0.0
    min_prefilter_shared: int = 1

    @classmethod
    def _resolve_metric(cls, metric: str) -> int:
        if not isinstance(metric, str) or (metric_id := cls._METRIC_OPCODES.get(metric)) is None:
            raise ValueError(
                f"Unsupported alignment clustering metric: {metric!r}. Expected one of {tuple(cls._METRIC_OPCODES)}."
            )
        return metric_id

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
        self._resolve_metric(self.metric)

    def _resolve_seed_engines(self, *, upper_triangle: bool = True) -> tuple[SeederBase, AnchorFinder]:
        r"""Resolve effective `(seeder, anchor_finder)` when seed/anchor/chain prefiltering is active."""
        eff_mat = self.aligner.effective_matrix
        eff_both = bool(self.aligner.both_strands)
        default_alpha = Alphabet.DNA if eff_mat.alphabet.supports_canonical else Alphabet.MMSEQS
        default_k = (
            self.anchor_finder.k if self.anchor_finder is not None else (11 if default_alpha == Alphabet.DNA else 5)
        )
        eff_seeder = (
            self.seeder
            if self.seeder is not None
            else MinimizerSeeder(alphabet=default_alpha, k=default_k, w=1, canonical=eff_both)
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
                both_strands=eff_both,
            )
        return eff_seeder, eff_finder

    def _prefilter_sketch_pairs(
        self,
        queries: Seqs,
        cov_mode: SeqClusterer.CoverageMode,
        targets: Seqs | None = None,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        assert self.sketcher is not None
        if targets is None:
            u_idx, v_idx, _ = self._discover_sketch_edges_for(
                self.sketcher,
                queries,
                metric="max_containment",
                min_similarity=self.min_prefilter_similarity,
                min_shared=self.min_prefilter_shared,
                min_coverage=self.min_coverage,
                cov_mode=cov_mode,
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
            metric="max_containment",
            k=self.sketcher.resolve_params()[0],
            upper_triangle=False,
        )
        rows, cols, _ = NativeSeq.cluster_sketch_matrix_pairs(
            u_idx,
            v_idx,
            sims,
            queries.lengths,
            targets.lengths,
            float(self.min_coverage),
            self._resolve_coverage_mode(cov_mode),
            False,
        )
        return rows.astype(np.uint32, copy=False), cols.astype(np.uint32, copy=False)

    def _prefilter_seed_anchors(
        self,
        queries: Seqs,
        cov_mode: SeqClusterer.CoverageMode,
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
        bidir_cov = float(self.min_coverage) if cov_mode == "bidirectional" else 0.0
        updates: dict[str, Any] = {"min_coverage": bidir_cov, "upper_triangle": is_self}
        if aggregate_only:
            updates["mode"] = "aggregate"
        rc_q_seeds = (
            eff_seeder(queries.reverse_complement(eff_seeder.alphabet))
            if (eff_finder.both_strands and not q_seeds.is_canonical and eff_seeder.alphabet.supports_canonical)
            else None
        )
        return eff_finder.replace(**updates)(
            q_seeds,
            None if is_self else t_seeds,
            queries=queries,
            targets=eff_targets,
            rc_query_seeds=rc_q_seeds,
        )

    def _prefilter_and_align(
        self,
        queries: Seqs,
        cov_mode: SeqClusterer.CoverageMode,
        targets: Seqs | None = None,
    ) -> PairwiseAlignments:
        r"""Run configured prefilter (`sketcher`, `seeder`/`anchor_finder`/`chainer`, or all-pairs) and align pairs."""
        is_self = targets is None
        eff_targets = queries if is_self else targets
        if self.sketcher is not None:
            u_idx, v_idx = self._prefilter_sketch_pairs(queries, cov_mode, targets)
            return (
                PairwiseAlignments.empty()
                if len(u_idx) == 0
                else self.aligner(queries, eff_targets, query_indices=u_idx, target_indices=v_idx, emit_cigar=False)
            )

        if self.seeder is not None or self.anchor_finder is not None or self.chainer is not None:
            anchors = self._prefilter_seed_anchors(queries, cov_mode, targets=targets)
            if len(anchors) == 0:
                return PairwiseAlignments.empty()
            if self.chainer is not None:
                if len(chains := self.chainer(anchors, queries=queries, primary_only=True).top_hits()) == 0:
                    return PairwiseAlignments.empty()
                return self.aligner.align_chains(queries, eff_targets, chains, emit_cigar=False)
            return self.aligner(queries, eff_targets, guide=anchors, emit_cigar=False)

        cov_id = self._resolve_coverage_mode(cov_mode)
        if is_self:
            u_idx, v_idx = NativeSeq.cluster_upper_triangle_pairs(queries.lengths, float(self.min_coverage), cov_id)
        else:
            u_idx, v_idx = NativeSeq.cluster_cross_pairs(
                queries.lengths, eff_targets.lengths, float(self.min_coverage), cov_id
            )
        return (
            PairwiseAlignments.empty()
            if len(u_idx) == 0
            else self.aligner(queries, eff_targets, query_indices=u_idx, target_indices=v_idx, emit_cigar=False)
        )

    def build_graph(self, seqs: Seqs, /) -> Graphs[Any]:
        r"""Build a 1-graph undirected similarity [`Graphs`][baclib.graph.models.Graphs] batch from verified pairwise alignments.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch.

        Returns:
            A 1-graph undirected [`Graphs`][baclib.graph.models.Graphs] batch containing edges
            passing `min_identity`, `min_coverage`, `min_score`, and `min_bitscore`, weighted
            by `self.metric` scaled by `self.weight_scale`.
        """
        n = len(seqs)
        if n == 0:
            return Graphs.empty()

        metric_id = self._resolve_metric(self.metric)
        cov_id = self._resolve_coverage_mode(self.coverage_mode)
        alns = self._prefilter_and_align(seqs, self.coverage_mode)
        if len(alns) == 0:
            empty = np.empty(0, dtype=np.uint32)
            return Graphs.from_coo(n, empty, empty, directed=False)

        mat = self.aligner.effective_matrix
        self_sc = mat.self_scores(seqs) if self.metric == "normalized_score" else None
        kept_u, kept_v, et_arr = NativeSeq.cluster_filter_alignments(
            alns,
            seqs.lengths,
            self_sc,
            mat.lambda_,
            mat.ln_k,
            metric_id,
            float(self.min_identity),
            float(self.min_coverage),
            cov_id,
            int(self.min_score),
            float(self.min_bitscore),
            float(self.weight_scale),
        )
        kept_u, kept_v, et_arr = self._dedup_max_edges(kept_u, kept_v, et_arr)
        return Graphs.from_coo(n, kept_u, kept_v, et_arr, directed=False, expand_undirected=True)

    def build_matrix(
        self,
        queries: Seqs,
        targets: Seqs | None = None,
        *,
        include_diagonal: bool = True,
    ) -> CSRMatrix:
        r"""Build a sparse [`CSRMatrix`][baclib.math.sparse.CSRMatrix] from verified pairwise alignments (self or cross-search).

        During self-search with `include_diagonal=True`, diagonal entries are 1.0 for
        `"identity"` / `"normalized_score"` (for non-empty / positive-self-score sequences), raw
        self-alignment scores for `"score"`, or self-bitscores for `"bitscore"`.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] defining rows.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] defining columns (`None` for
                symmetric all-versus-all self-search).
            include_diagonal: Whether to populate diagonal entries on self-search.

        Returns:
            A sparse [`CSRMatrix`][baclib.math.sparse.CSRMatrix] of alignment scores passing all
            configured identity, coverage, score, and bitscore cutoffs.
        """
        is_self = targets is None
        eff_targets = queries if is_self else targets
        n_q, n_t = len(queries), len(eff_targets)
        if n_q == 0 or n_t == 0:
            return CSRMatrix.empty(n_q, n_t)

        metric_id = self._resolve_metric(self.metric)
        cov_id = self._resolve_coverage_mode(self.coverage_mode)
        mat = self.aligner.effective_matrix
        need_q_self = self.metric == "normalized_score" or (
            is_self and include_diagonal and self.metric in ("score", "bitscore")
        )
        q_self = mat.self_scores(queries) if need_q_self else None
        t_self = q_self if is_self else (mat.self_scores(eff_targets) if self.metric == "normalized_score" else None)

        diag: Types.Float64Array | None = None
        if is_self and include_diagonal:
            if self.metric == "identity":
                diag = np.where(queries.lengths > 0, 1.0, 0.0).astype(np.float64)
            elif self.metric == "normalized_score":
                assert q_self is not None
                diag = np.where(q_self > 0, 1.0, 0.0).astype(np.float64)
            elif self.metric == "score":
                assert q_self is not None
                diag = np.maximum(0, q_self).astype(np.float64)
            else:
                assert q_self is not None
                diag = mat.bitscore(q_self).astype(np.float64)

        if is_self and n_q <= 1:
            return self._finalize_similarity_matrix(
                n_q, n_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_F64, is_self=is_self, diag=diag
            )

        alns = self._prefilter_and_align(queries, self.coverage_mode, targets)
        if len(alns) == 0:
            return self._finalize_similarity_matrix(
                n_q, n_t, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_F64, is_self=is_self, diag=diag
            )

        rows, cols, vals = NativeSeq.cluster_alignment_matrix_pairs(
            alns,
            queries.lengths,
            q_self if self.metric == "normalized_score" else None,
            eff_targets.lengths,
            t_self if self.metric == "normalized_score" else None,
            mat.lambda_,
            mat.ln_k,
            metric_id,
            float(self.min_identity),
            float(self.min_coverage),
            cov_id,
            int(self.min_score),
            float(self.min_bitscore),
            is_self,
        )
        return self._finalize_similarity_matrix(n_q, n_t, rows, cols, vals, is_self=is_self, diag=diag)

    def _cluster_greedy(self, seqs: Seqs) -> Clusters:
        r"""Fused parallel [Rust](https://www.rust-lang.org/) [CD-HIT](https://sites.google.com/view/cd-hit) / [MMseqs2](https://github.com/soedinglab/MMseqs2) longest-first greedy clustering."""
        n = len(seqs)
        if n == 0:
            return Clusters.empty()
        if self.chainer is not None:
            return super()._cluster_greedy(seqs)

        mat = self.aligner.effective_matrix
        alph = mat.alphabet
        if self.aligner.both_strands and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")

        cov_id = self._resolve_coverage_mode(self.coverage_mode)
        metric_id = self._resolve_metric(self.metric)
        has_prefilter = False
        use_seeded_guide = False
        cand_indptr = np.zeros(1, dtype=np.uint32)
        cand_targets = np.empty(0, dtype=np.uint32)
        cand_offsets = np.empty(0, dtype=np.int32)
        cand_strands: Types.Int8Array | None = None

        if self.sketcher is not None:
            has_prefilter = True
            u_idx, v_idx = self._prefilter_sketch_pairs(seqs, self.coverage_mode)
            cand_indptr, cand_targets, cand_offsets, cand_strands = NativeSeq.cluster_candidate_csr(
                n, u_idx, v_idx, np.zeros(len(u_idx), dtype=np.int32)
            )
        elif self.seeder is not None or self.anchor_finder is not None:
            has_prefilter = True
            use_seeded_guide = True
            anchors = self._prefilter_seed_anchors(seqs, self.coverage_mode, aggregate_only=True)
            cand_indptr, cand_targets, cand_offsets, cand_strands = NativeSeq.cluster_candidate_csr(
                n, anchors.query_indices, anchors.target_indices, anchors.offsets, anchors.strands, seqs.lengths
            )

        mode_id = PairwiseAligner.resolve_mode(self.aligner.mode)
        comp_lut = alph.complement_lut if alph.supports_canonical else Alphabet.DNA.complement_lut

        return NativeSeq.align_greedy_cluster(
            seqs,
            has_prefilter=has_prefilter,
            use_seeded_guide=use_seeded_guide,
            cand_indptr=cand_indptr,
            cand_targets=cand_targets,
            cand_offsets=cand_offsets,
            cand_strands=cand_strands,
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
            metric_id=metric_id,
            min_identity=float(self.min_identity),
            min_coverage=float(self.min_coverage),
            cov_mode=cov_id,
            min_score=int(self.min_score),
            min_bitscore=float(self.min_bitscore),
            out_cls=Clusters,
        )
