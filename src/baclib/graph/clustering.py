r"""CSR batch-native graph clustering (`PottsObjective`, `LeidenClusterer`, `MarkovClusterer`, and `GreedyCoverClusterer`)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from baclib.graph.models import Graphs
from baclib.math.clustering import Clusters
from baclib.math.functions import PRNG
from baclib.native.graph import NativeGraph
from baclib.struct import Struct
from baclib.types import Types


class PottsObjective(IntEnum):
    r"""Community quality objective function tokens for spin-glass Potts Hamiltonians (`LeidenClusterer`)."""

    MODULARITY = 0
    CPM = 1


# Abstract Base Class --------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class GraphClusterer(Struct, ABC):
    r"""Abstract stateless graph clustering engine partitioning a [`Graphs`][baclib.graph.models.Graphs] batch into [`Clusters`][baclib.math.clustering.Clusters]."""

    @abstractmethod
    def cluster(self, graphs: Graphs[Any], /) -> Clusters:
        r"""Partition vertices across `graphs` into disjoint communities (`Clusters`)."""
        ...

    def __call__(self, graphs: Graphs[Any], /) -> Clusters:
        return self.cluster(graphs)

    @classmethod
    def modularity(
        cls,
        graphs: Graphs[Any],
        clusters: Clusters,
        *,
        resolution: float = 1.0,
        objective: PottsObjective | int = PottsObjective.MODULARITY,
        weighted: bool = True,
    ) -> Types.Float64Array:
        r"""Evaluate Newman-Girvan Modularity $Q$ or Constant Potts Model $H$ for each graph in `graphs` under `clusters`."""
        res = float(resolution)
        if res <= 0.0:
            raise ValueError(f"resolution must be > 0, got {res}.")
        obj = PottsObjective(int(objective))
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
            int(obj),
            w_sh,
            w_mx,
        )


# 1. Leiden Community Detection (Traag, Waltman & van Eck, 2019) -------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class LeidenClusterer(GraphClusterer):
    r"""Zero-dependency 3-phase multi-level Leiden community detection engine (Traag, Waltman & van Eck, 2019)."""

    resolution: float = 1.0
    objective: PottsObjective = PottsObjective.MODULARITY
    weighted: bool = True
    max_levels: int = 20
    theta: float = 0.01
    n_iterations: int = 2
    tol: float = 1e-7
    seed: int = 42

    def __post_init__(self) -> None:
        res = float(self.resolution)
        obj = PottsObjective(int(self.objective))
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
        object.__setattr__(self, "objective", obj)
        object.__setattr__(self, "weighted", bool(self.weighted))
        object.__setattr__(self, "max_levels", int(self.max_levels))
        object.__setattr__(self, "theta", float(self.theta))
        object.__setattr__(self, "n_iterations", int(self.n_iterations))
        object.__setattr__(self, "tol", float(self.tol))
        object.__setattr__(self, "seed", int(self.seed))

    def cluster(self, graphs: Graphs[Any], /) -> Clusters:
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
            int(self.objective),
            self.max_levels,
            self.n_iterations,
            self.theta,
            self.tol,
            int(PRNG.seed_u64(self.seed)),
        )
        return Clusters(representatives=reps, members=members, offsets=offsets, lengths=lengths)


# 2. Sparse Column-Pruned Markov Clustering (`MCL`; van Dongen, 2000) --------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class MarkovClusterer(GraphClusterer):
    r"""Sparse column-pruned Markov Clustering engine (`MCL`; van Dongen, 2000) with scale-invariant max-neighbor self-loops."""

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

    def cluster(self, graphs: Graphs[Any], /) -> Clusters:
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
@dataclass(frozen=True, slots=True)
class GreedyCoverClusterer(GraphClusterer):
    r"""Priority- or degree-ordered greedy dominating-set graph clusterer (Taylor-Butina / CD-HIT / Linclust)."""

    symmetrize: bool = True

    def cluster(
        self,
        graphs: Graphs[Any],
        /,
        *,
        priorities: Types.Int64Array | Types.Int32Array | None = None,
    ) -> Clusters:
        r"""Partition vertices across `graphs` via priority- or degree-ordered greedy star cover in Rust."""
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
