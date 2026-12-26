r"""Batched graph community detection engines (`LeidenClusterer`, `MarkovClusterer`, `GreedyCoverClusterer`).

Provides [Rayon](https://github.com/rayon-rs/rayon)-parallelized graph clustering
[`Tool`][baclib.pipeline.Tool] engines that partition a
[Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
(CSR) [`Graphs`][baclib.graph.models.Graphs] batch into a ragged
[`Clusters`][baclib.math.clustering.Clusters] partition:

- **[`LeidenClusterer`][baclib.graph.clustering.LeidenClusterer]**: three-phase
  multi-level [Leiden algorithm](https://en.wikipedia.org/wiki/Leiden_algorithm)
  optimization (Traag, Waltman & van Eck, 2019) guaranteeing well-connected communities
  under Newman-Girvan [Modularity](https://en.wikipedia.org/wiki/Modularity_(networks))
  $Q$ or the resolution-limit-free Constant Potts Model (CPM) $H$.
- **[`MarkovClusterer`][baclib.graph.clustering.MarkovClusterer]**: sparse column-pruned
  [Markov Cluster Algorithm](https://en.wikipedia.org/wiki/Markov_cluster_algorithm)
  (MCL; van Dongen, 2000) alternating random-walk expansion and Hadamard inflation with
  scale-invariant max-neighbor self-loops.
- **[`GreedyCoverClusterer`][baclib.graph.clustering.GreedyCoverClusterer]**: priority- or
  degree-ordered greedy dominating-set star cover ([CD-HIT](https://github.com/weizhongli/cdhit),
  [MMseqs2](https://github.com/soedinglab/MMseqs2) Linclust, and Taylor-Butina style) for
  linear-time dereplication of dense similarity graphs.

In bacterial genomics, these engines partition protein homology networks into ortholog/COG
gene families (such as separating paralogs within wzy or ABC-transporter superfamilies),
cluster genome or plasmid k-mer similarity graphs into clonal lineages and plasmid
clusters, and detect conserved operon modules in synteny graphs.

Examples:
    ```python
    import numpy as np
    from baclib.graph.clustering import GraphClusterer, LeidenClusterer, MarkovClusterer
    from baclib.graph.models import Graphs

    # Two tightly connected 3-gene cliques bridged by one weak edge
    g = Graphs.from_coo(
        6,
        sources=[0, 0, 1, 3, 3, 4, 2],
        targets=[1, 2, 2, 4, 5, 5, 3],
        directed=False,
    )
    leiden = LeidenClusterer(resolution=1.0, seed=7)
    clusters = leiden(g)
    q = GraphClusterer.modularity(g, clusters)
    assert len(clusters) == 2 and float(q[0]) > 0.3

    mcl_clusters = MarkovClusterer(inflation=2.0)(g)
    assert len(mcl_clusters) == 2
    ```
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal

from baclib._native.graph import NativeGraph
from baclib.graph.models import Graphs
from baclib.hashing import SplitMix64
from baclib.math.clustering import Clusters
from baclib.pipeline import Tool
from baclib.types import Types


# Abstract Base Class --------------------------------------------------------------------------------------------------
class GraphClusterer(Tool[Graphs, Clusters], ABC):
    r"""Abstract stateless graph clustering engine partitioning [`Graphs`][baclib.graph.models.Graphs] into [`Clusters`][baclib.math.clustering.Clusters].

    Subclasses implement [`__call__`][baclib.graph.clustering.GraphClusterer.__call__]
    over a batched [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
    (CSR) graph container, producing global vertex partitions where each graph's
    communities are disjoint and concatenated in batch order.
    """

    type Objective = Literal["modularity", "cpm"]
    _OBJECTIVE_OPCODES: ClassVar[dict[str, int]] = {"modularity": 0, "cpm": 1}

    streamable: ClassVar[bool] = False

    @classmethod
    def _resolve_objective(cls, objective: str) -> int:
        if not isinstance(objective, str) or (obj_id := cls._OBJECTIVE_OPCODES.get(objective)) is None:
            raise ValueError(
                f"Unsupported graph clustering objective: {objective!r}. "
                f"Expected one of {tuple(cls._OBJECTIVE_OPCODES)}."
            )
        return obj_id

    @abstractmethod
    def __call__(self, graphs: Graphs[Any], /) -> Clusters:
        r"""Partition all vertices across `graphs` into disjoint communities.

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch to cluster.

        Returns:
            Ragged [`Clusters`][baclib.math.clustering.Clusters] partition covering all
            active vertices across `graphs`.
        """
        ...

    @classmethod
    def modularity(
        cls,
        graphs: Graphs[Any],
        clusters: Clusters,
        *,
        resolution: float = 1.0,
        objective: GraphClusterer.Objective = "modularity",
        weighted: bool = True,
    ) -> Types.Float64Array:
        r"""Evaluate Newman-Girvan [Modularity](https://en.wikipedia.org/wiki/Modularity_(networks)) $Q$ or Constant Potts Model $H$ per graph.

        Scores the quality of `clusters` on each graph in `graphs` in $O(V + E)$ parallel
        time over the symmetrized weighted adjacency matrix with resolution $\gamma > 0$:

        - `"modularity"`: Newman-Girvan Modularity $Q$ (Newman & Girvan, 2004; Reichardt &
          Bornholdt, 2006).
        - `"cpm"`: Resolution-limit-free Constant Potts Model (CPM) objective $H$
          penalizing community density at rate $\gamma$ (Traag, Van Dooren & Nesterov, 2011).

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch.
            clusters: [`Clusters`][baclib.math.clustering.Clusters] partition whose
                `n_nodes` equals `graphs.total_nodes`.
            resolution: Positive resolution parameter $\gamma > 0$ controlling community
                granularity.
            objective: Community quality objective to evaluate.
            weighted: When `True`, unpack edge weights from `graphs`; when `False`, treat
                every edge as unit weight.

        Returns:
            Per-graph objective values of length `len(graphs)` (0.0 for edgeless graphs
            under `"modularity"`).

        Raises:
            ValueError: If `resolution <= 0`, `objective` is unsupported, or
                `graphs.total_nodes != clusters.n_nodes`.

        References:
            - Newman, M. E. J., & Girvan, M. (2004). Finding and evaluating community
              structure in networks. *Physical Review E*, 69(2), 026113.
            - Traag, V. A., Van Dooren, P., & Nesterov, Y. (2011). Narrow scope for
              resolution-limit-free community detection. *Physical Review E*, 84(1), 016114.

        Examples:
            ```python
            from baclib.graph.clustering import GraphClusterer
            from baclib.graph.models import Graphs
            from baclib.math.clustering import Clusters

            g = Graphs.from_coo(4, [0, 2], [1, 3], directed=False)
            part = Clusters.from_labels([0, 0, 1, 1])
            q = GraphClusterer.modularity(g, part, objective="modularity")
            assert float(q[0]) == 0.5
            ```
        """
        res = float(resolution)
        if res <= 0.0:
            raise ValueError(f"resolution must be > 0, got {res}.")
        obj_id = cls._resolve_objective(objective)
        if len(graphs) == 0:
            return Types.EMPTY_F64
        if graphs.total_nodes != clusters.n_nodes:
            raise ValueError(
                f"graphs.total_nodes ({graphs.total_nodes}) must match Clusters.n_nodes ({clusters.n_nodes})."
            )
        w_sh, w_mx = graphs._edge_weight_spec(use_weights=weighted)
        return NativeGraph.batch_modularity(
            graphs.node_offsets,
            graphs.edge_indptr,
            graphs.edge_targets,
            graphs.edge_types,
            clusters.cluster_ids,
            res,
            obj_id,
            w_sh,
            w_mx,
        )


# 1. Leiden Community Detection (Traag, Waltman & van Eck, 2019) -------------------------------------------------------
class LeidenClusterer(GraphClusterer):
    r"""Three-phase multi-level [Leiden algorithm](https://en.wikipedia.org/wiki/Leiden_algorithm) community detection engine (Traag, Waltman & van Eck, 2019).

    Partitions each graph in a [`Graphs`][baclib.graph.models.Graphs] batch independently
    in parallel by maximizing either Newman-Girvan
    [Modularity](https://en.wikipedia.org/wiki/Modularity_(networks)) $Q$ or the Constant
    Potts Model (CPM) $H$ across three coupled phases per hierarchy level:

    1. **Fast local moving**: queue-driven greedy vertex moves improving the objective by
       more than `tol`.
    2. **Well-connected refinement**: splits each tentative community into internally
       well-connected sub-communities using Boltzmann-weighted random merges governed by
       temperature `theta`, preventing disconnected communities produced by the
       [Louvain method](https://en.wikipedia.org/wiki/Louvain_method).
    3. **Graph aggregation**: contracts refined sub-communities into super-nodes while
       preserving the aggregate partition as the initial state for the next level.

    Attributes:
        resolution: Positive resolution parameter $\gamma > 0$; higher values yield
            smaller, tighter communities.
        objective: Community quality objective to maximize.
        weighted: Whether to unpack edge weights from `graphs` rather than treating edges
            as unweighted.
        max_levels: Maximum multi-level coarsening depth per iteration.
        theta: Refinement randomness temperature $\theta \ge 0$ ($\theta = 0$ selects
            deterministically greedy merges).
        n_iterations: Number of full multi-level Leiden restarts starting from the
            previous partition.
        tol: Minimum strict objective gain required to accept a move or level improvement.
        seed: Deterministic PRNG seed mixed via [`SplitMix64`][baclib.hashing.SplitMix64]
            controlling vertex visitation order and refinement sampling.

    References:
        - Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden:
          guaranteeing well-connected communities. *Scientific Reports*, 9, 5233.

    Examples:
        ```python
        from baclib.graph.clustering import LeidenClusterer
        from baclib.graph.models import Graphs

        g = Graphs.from_coo(6, [0, 0, 1, 3, 3, 4], [1, 2, 2, 4, 5, 5], directed=False)
        engine = LeidenClusterer(resolution=0.5, objective="cpm", seed=0)
        clusters = engine(g)
        assert len(clusters) == 2 and clusters.n_nodes == 6
        ```
    """

    resolution: float = 1.0
    objective: GraphClusterer.Objective = "modularity"
    weighted: bool = True
    max_levels: int = 20
    theta: float = 0.01
    n_iterations: int = 2
    tol: float = 1e-7
    seed: int = 42

    def __post_init__(self) -> None:
        res = float(self.resolution)
        GraphClusterer._resolve_objective(self.objective)
        if res <= 0.0:
            raise ValueError(f"resolution must be > 0, got {res}.")
        if self.max_levels < 1:
            raise ValueError(f"max_levels must be >= 1, got {self.max_levels}.")
        if self.theta < 0.0:
            raise ValueError(f"theta must be >= 0, got {self.theta}.")
        if self.n_iterations < 1:
            raise ValueError(f"n_iterations must be >= 1, got {self.n_iterations}.")
        if self.tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {self.tol}.")
        object.__setattr__(self, "resolution", res)
        object.__setattr__(self, "weighted", bool(self.weighted))
        object.__setattr__(self, "max_levels", int(self.max_levels))
        object.__setattr__(self, "theta", float(self.theta))
        object.__setattr__(self, "n_iterations", int(self.n_iterations))
        object.__setattr__(self, "tol", float(self.tol))
        object.__setattr__(self, "seed", int(self.seed))

    def __call__(self, graphs: Graphs[Any], /) -> Clusters:
        r"""Partition all vertices across `graphs` using the three-phase [Leiden algorithm](https://en.wikipedia.org/wiki/Leiden_algorithm).

        Symmetrizes each graph's active [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
        adjacency in [Rust](https://www.rust-lang.org/), executes `n_iterations` passes of
        fast local moving, well-connected refinement, and multi-level aggregation in $O(E)$
        empirical work per pass, and packs communities across all graphs into one
        contiguous [`Clusters`][baclib.math.clustering.Clusters] batch.

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch.

        Returns:
            Ragged [`Clusters`][baclib.math.clustering.Clusters] partition covering all
            `graphs.total_nodes` active vertices (or `Clusters.empty()` when `graphs` is
            empty).

        Examples:
            ```python
            from baclib.graph.clustering import LeidenClusterer
            from baclib.graph.models import Graphs

            g = Graphs.from_coo(4, [0, 2], [1, 3], directed=False)
            res = LeidenClusterer(seed=42)(g)
            assert len(res) == 2 and res.cluster_ids[0] == res.cluster_ids[1]
            ```
        """
        if len(graphs) == 0 or graphs.total_nodes == 0:
            return Clusters.empty()
        w_sh, w_mx = graphs._edge_weight_spec(use_weights=self.weighted)
        reps, members, offsets, lengths = NativeGraph.cluster_leiden(
            graphs.node_offsets,
            graphs.edge_indptr,
            graphs.edge_targets,
            graphs.edge_types,
            w_sh,
            w_mx,
            self.resolution,
            GraphClusterer._OBJECTIVE_OPCODES[self.objective],
            self.max_levels,
            self.n_iterations,
            self.theta,
            self.tol,
            int(SplitMix64.seed_u64(self.seed)),
        )
        return Clusters(representatives=reps, members=members, offsets=offsets, lengths=lengths)


# 2. Sparse Column-Pruned Markov Clustering (`MCL`; van Dongen, 2000) --------------------------------------------------
class MarkovClusterer(GraphClusterer):
    r"""Sparse column-pruned [Markov Cluster Algorithm](https://en.wikipedia.org/wiki/Markov_cluster_algorithm) (MCL; van Dongen, 2000) engine.

    Simulates stochastic flow on each graph by constructing a column-stochastic Markov
    transition matrix with scale-invariant diagonal self-loops scaled by `loop_weight`
    times each vertex's maximum incident edge weight, then alternating two operators until
    $\|M^{(t+1)} - M^{(t)}\|_\infty < \text{tol}$:

    1. **Expansion**: squares the transition matrix ($M \leftarrow M^2$) to reinforce
       random-walk flow within dense clusters.
    2. **Inflation and column pruning**: raises each entry to power $r = \text{inflation} > 1$,
       re-normalizes columns, drops entries below `prune_threshold`, and retains at most
       `max_neighbors` largest entries per column to preserve $O(V k^2)$ sparse work.

    Mirrors the flow-clustering step of [MCL](https://micans.org/mcl/), TribeMCL,
    OrthoMCL, and Panaroo for partitioning bacterial protein families and ortholog groups.

    Attributes:
        inflation: Inflation exponent $r > 1.0$ controlling cluster granularity (typically
            1.4 to 4.0; larger $r$ produces finer clusters).
        loop_weight: Non-negative multiplier applied to each vertex's maximum incident edge
            weight when initializing diagonal self-loops.
        max_neighbors: Maximum non-zero entries kept per column after each expansion step
            (0 disables top-$k$ truncation).
        prune_threshold: Minimum column probability kept prior to re-normalization.
        max_iter: Maximum expansion-inflation iterations before extracting attractors.
        tol: Convergence tolerance on the maximum entrywise matrix difference.
        weighted: Whether to unpack edge weights from `graphs` rather than treating edges
            as unit weight.

    References:
        - van Dongen, S. (2000). *Graph clustering by flow simulation* (PhD thesis).
          University of Utrecht.
        - Enright, A. J., Van Dongen, S., & Ouzounis, C. A. (2002). An efficient algorithm
          for large-scale detection of protein families. *Nucleic Acids Research*, 30(7),
          1575-1584.

    Examples:
        ```python
        from baclib.graph.clustering import MarkovClusterer
        from baclib.graph.models import Graphs

        g = Graphs.from_coo(6, [0, 0, 1, 3, 3, 4], [1, 2, 2, 4, 5, 5], directed=False)
        clusters = MarkovClusterer(inflation=2.5)(g)
        assert len(clusters) == 2 and clusters.n_nodes == 6
        ```
    """

    inflation: float = 2.0
    loop_weight: float = 1.0
    max_neighbors: int = 250
    prune_threshold: float = 1e-4
    max_iter: int = 100
    tol: float = 1e-5
    weighted: bool = True

    def __post_init__(self) -> None:
        if self.inflation <= 1.0:
            raise ValueError(f"inflation must be > 1.0, got {self.inflation}.")
        if self.loop_weight < 0.0:
            raise ValueError(f"loop_weight must be >= 0.0, got {self.loop_weight}.")
        if self.max_neighbors < 0:
            raise ValueError(f"max_neighbors must be >= 0, got {self.max_neighbors}.")
        if self.prune_threshold < 0.0:
            raise ValueError(f"prune_threshold must be >= 0.0, got {self.prune_threshold}.")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        if self.tol <= 0.0:
            raise ValueError(f"tol must be > 0.0, got {self.tol}.")
        object.__setattr__(self, "inflation", float(self.inflation))
        object.__setattr__(self, "loop_weight", float(self.loop_weight))
        object.__setattr__(self, "max_neighbors", int(self.max_neighbors))
        object.__setattr__(self, "prune_threshold", float(self.prune_threshold))
        object.__setattr__(self, "max_iter", int(self.max_iter))
        object.__setattr__(self, "tol", float(self.tol))
        object.__setattr__(self, "weighted", bool(self.weighted))

    def __call__(self, graphs: Graphs[Any], /) -> Clusters:
        r"""Partition all vertices across `graphs` via sparse column-pruned [Markov Cluster Algorithm](https://en.wikipedia.org/wiki/Markov_cluster_algorithm) (MCL).

        Runs independent expansion-inflation flow simulations in parallel across all
        graphs in `graphs`, extracts attractor components upon convergence, and returns a
        single packed [`Clusters`][baclib.math.clustering.Clusters] partition.

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch.

        Returns:
            Ragged [`Clusters`][baclib.math.clustering.Clusters] partition covering all
            `graphs.total_nodes` active vertices (or `Clusters.empty()` when `graphs` is
            empty).

        Examples:
            ```python
            from baclib.graph.clustering import MarkovClusterer
            from baclib.graph.models import Graphs

            g = Graphs.from_coo(4, [0, 2], [1, 3], directed=False)
            res = MarkovClusterer(inflation=2.0)(g)
            assert len(res) == 2 and res.cluster_ids[0] != res.cluster_ids[2]
            ```
        """
        if len(graphs) == 0 or graphs.total_nodes == 0:
            return Clusters.empty()
        w_sh, w_mx = graphs._edge_weight_spec(use_weights=self.weighted)
        reps, members, offsets, lengths = NativeGraph.cluster_mcl(
            graphs.node_offsets,
            graphs.edge_indptr,
            graphs.edge_targets,
            graphs.edge_types,
            w_sh,
            w_mx,
            self.inflation,
            self.loop_weight,
            self.max_neighbors,
            self.prune_threshold,
            self.max_iter,
            self.tol,
        )
        return Clusters(representatives=reps, members=members, offsets=offsets, lengths=lengths)


# 3. Priority / Degree-Ordered Greedy Dominating-Set Cover -------------------------------------------------------------
class GreedyCoverClusterer(GraphClusterer):
    r"""Priority- or degree-ordered greedy dominating-set graph clusterer.

    Iterates vertices in descending order of explicit `priorities` (or vertex degree when
    `priorities=None`, breaking ties by lowest index). Each unassigned vertex $u$ seeds a
    new star cluster with representative $u$ and absorbs all currently unassigned
    neighbors $v \in N(u)$ in a single $O(V \log V + E)$ pass.

    Mirrors the greedy representative-selection step of
    [CD-HIT](https://github.com/weizhongli/cdhit),
    [MMseqs2](https://github.com/soedinglab/MMseqs2) Linclust, and Taylor-Butina
    clustering, for example prioritizing longer dnaA/recA alleles or higher-N50 genome
    assemblies as cluster representatives.

    Attributes:
        symmetrize: When `True`, treat edges as undirected by mirroring `(u, v)` to
            `(v, u)` before computing degrees and absorbing neighbors.

    References:
        - Li, W., & Godzik, A. (2006). Cd-hit: a fast program for clustering and comparing
          large sets of protein or nucleotide sequences. *Bioinformatics*, 22(13),
          1658-1659.
        - Steinegger, M., & Söding, J. (2018). Clustering huge protein sequence sets in
          linear time. *Nature Communications*, 9, 2542.

    Examples:
        ```python
        import numpy as np
        from baclib.graph.clustering import GreedyCoverClusterer
        from baclib.graph.models import Graphs

        # Star graph centered on vertex 1 (higher priority than leaves)
        g = Graphs.from_coo(4, [1, 1, 1], [0, 2, 3], directed=False)
        clusters = GreedyCoverClusterer()(g, priorities=np.array([10, 50, 20, 15], dtype=np.int64))
        assert len(clusters) == 1 and int(clusters.representatives[0]) == 1
        ```
    """

    symmetrize: bool = True

    def __call__(
        self,
        graphs: Graphs[Any],
        /,
        *,
        priorities: Types.Int64Array | Types.Int32Array | None = None,
    ) -> Clusters:
        r"""Partition vertices across `graphs` via priority- or degree-ordered greedy star cover.

        Processes each graph in `graphs` in parallel in $O(V \log V + E)$ time, sorting
        vertices by descending `priorities` (or descending degree when `priorities` is
        `None`) and greedily absorbing unassigned neighbors into star clusters around each
        selected representative.

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch.
            priorities: Optional per-vertex priority vector of length `graphs.total_nodes`
                (such as sequence lengths or assembly N50 scores); larger values are
                chosen as cluster representatives first.

        Returns:
            Ragged [`Clusters`][baclib.math.clustering.Clusters] partition with
            `representatives` set to each chosen star center.

        Raises:
            ValueError: If `priorities` is provided and its length differs from
                `graphs.total_nodes`.

        Examples:
            ```python
            from baclib.graph.clustering import GreedyCoverClusterer
            from baclib.graph.models import Graphs

            g = Graphs.from_coo(5, [0, 0, 3], [1, 2, 4], directed=False)
            res = GreedyCoverClusterer(symmetrize=True)(g)
            assert len(res) == 2 and int(res.representatives[0]) == 0
            ```
        """
        if len(graphs) == 0 or graphs.total_nodes == 0:
            return Clusters.empty()
        if priorities is not None and len(priorities) != graphs.total_nodes:
            raise ValueError(
                f"priorities length ({len(priorities)}) must match graphs.total_nodes ({graphs.total_nodes})."
            )
        reps, members, offsets, lengths = NativeGraph.graphs_greedy_cover(
            graphs.node_offsets,
            graphs.edge_indptr,
            graphs.edge_targets,
            priorities=priorities,
            symmetrize=bool(self.symmetrize),
        )
        return Clusters(representatives=reps, members=members, offsets=offsets, lengths=lengths)
