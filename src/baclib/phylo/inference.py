r"""Stateless phylogenetic distance-matrix inference engines (`TreeInferrer`, `UPGMA`, `NeighborJoining`) and `RobinsonFouldsKernel`."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from baclib.native.phylo import NativePhylo
from baclib.phylo.models import PhyloTree, PhyloTrees
from baclib.struct import Struct
from baclib.types import Types


@dataclass(frozen=True, slots=True)
class TreeInferrer(Struct, ABC):
    r"""Abstract stateless distance-matrix phylogenetic tree inference engine producing [`PhyloTrees`][baclib.phylo.models.PhyloTrees]."""

    @staticmethod
    def _validate_dist_inputs(
        dist_matrix: Types.Float64Array[int, int] | ArrayLike,
        taxon_ids: Sequence[int] | Types.UInt32Array | None,
        ranks: Sequence[int] | Types.UInt8Array | None,
    ) -> tuple[Types.Float64Array[int, int], Types.UInt32Array, Types.UInt8Array]:
        d_mat = np.ascontiguousarray(dist_matrix, dtype=np.float64)
        if d_mat.ndim != 2 or d_mat.shape[0] != d_mat.shape[1]:
            raise ValueError(f"dist_matrix must be a square 2D array, got shape {d_mat.shape}")
        n = d_mat.shape[0]
        t_arr = (
            np.zeros(n, dtype=np.uint32)
            if taxon_ids is None
            else np.ascontiguousarray(taxon_ids, dtype=np.uint32).ravel()
        )
        r_arr = np.zeros(n, dtype=np.uint8) if ranks is None else np.ascontiguousarray(ranks, dtype=np.uint8).ravel()
        if len(t_arr) != n or len(r_arr) != n:
            raise ValueError(f"taxon_ids ({len(t_arr)}) and ranks ({len(r_arr)}) must match dist_matrix size ({n}).")
        return d_mat, t_arr, r_arr

    @abstractmethod
    def infer(
        self,
        dist_matrix: Types.Float64Array[int, int] | ArrayLike,
        /,
        *,
        taxon_ids: Sequence[int] | Types.UInt32Array | None = None,
        ranks: Sequence[int] | Types.UInt8Array | None = None,
    ) -> PhyloTrees:
        r"""Reconstruct a 1-tree [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch from `dist_matrix`."""
        ...

    def __call__(
        self,
        dist_matrix: Types.Float64Array[int, int] | ArrayLike,
        /,
        *,
        taxon_ids: Sequence[int] | Types.UInt32Array | None = None,
        ranks: Sequence[int] | Types.UInt8Array | None = None,
    ) -> PhyloTrees:
        return self.infer(dist_matrix, taxon_ids=taxon_ids, ranks=ranks)


@dataclass(frozen=True, slots=True)
class UPGMA(TreeInferrer):
    r"""Stateless Unweighted Pair Group Method with Arithmetic Mean (UPGMA) ultrametric tree inference engine."""

    def infer(
        self,
        dist_matrix: Types.Float64Array[int, int] | ArrayLike,
        /,
        *,
        taxon_ids: Sequence[int] | Types.UInt32Array | None = None,
        ranks: Sequence[int] | Types.UInt8Array | None = None,
    ) -> PhyloTrees:
        r"""Reconstruct a 1-tree ultrametric [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch from `dist_matrix` via UPGMA."""
        d_mat, t_arr, r_arr = self._validate_dist_inputs(dist_matrix, taxon_ids, ranks)
        nt, indptr, targets, etypes = NativePhylo.upgma(d_mat, t_arr, r_arr)
        return PhyloTrees._make_single(nt, indptr, targets, etypes)


@dataclass(frozen=True, slots=True)
class NeighborJoining(TreeInferrer):
    r"""Stateless Saitou-Nei Neighbor-Joining additive phylogenetic tree inference engine."""

    root_midpoint: bool = True

    def infer(
        self,
        dist_matrix: Types.Float64Array[int, int] | ArrayLike,
        /,
        *,
        taxon_ids: Sequence[int] | Types.UInt32Array | None = None,
        ranks: Sequence[int] | Types.UInt8Array | None = None,
    ) -> PhyloTrees:
        r"""Reconstruct a 1-tree additive [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch via Neighbor-Joining."""
        d_mat, t_arr, r_arr = self._validate_dist_inputs(dist_matrix, taxon_ids, ranks)
        nt, indptr, targets, etypes = NativePhylo.neighbor_joining(
            d_mat, t_arr, r_arr, root_midpoint=bool(self.root_midpoint)
        )
        return PhyloTrees._make_single(nt, indptr, targets, etypes)


@dataclass(frozen=True, slots=True)
class RobinsonFouldsKernel(Struct):
    r"""Zobrist-hashed Robinson-Foulds symmetric clade-bipartition distance engine over [`PhyloTrees`][baclib.phylo.models.PhyloTrees]."""

    normalize: bool = False
    unrooted: bool = False

    @staticmethod
    def _as_batch(obj: PhyloTrees | PhyloTree) -> PhyloTrees:
        return obj.to_batch() if isinstance(obj, PhyloTree) else obj

    def pair_distance(self, tree_a: PhyloTree, tree_b: PhyloTree) -> float:
        r"""Compute the scalar Robinson-Foulds distance between `tree_a` and `tree_b` over shared leaf `taxon_ids`."""
        return float(self.distance(tree_a, tree_b)[0, 0])

    def distance(
        self, x: PhyloTrees | PhyloTree, y: PhyloTrees | PhyloTree | None = None
    ) -> Types.Float64Array[int, int]:
        r"""Compute the `(len(x), len(y))` pairwise Robinson-Foulds distance matrix."""
        bx = self._as_batch(x)
        if y is None:
            by_nt = by_no = by_ip = by_tg = by_et = None
        else:
            by = self._as_batch(y)
            by_nt, by_no, by_ip, by_tg, by_et = (
                by.node_types,
                by.node_offsets,
                by.edge_indptr,
                by.edge_targets,
                by.edge_types,
            )
        return NativePhylo.robinson_foulds(
            bx.node_types,
            bx.node_offsets,
            bx.edge_indptr,
            bx.edge_targets,
            bx.edge_types,
            by_nt,
            by_no,
            by_ip,
            by_tg,
            by_et,
            normalize=bool(self.normalize),
            unrooted=bool(self.unrooted),
        )
