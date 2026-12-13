r"""CSR-native phylogenetic and taxonomic tree models (`PhyloNode`, `PhyloEdge`, `PhyloTree`, `PhyloTrees`)."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import numpy as np

from baclib.bitfield import BitField
from baclib.graph.models import Edge, Graph, Graphs, Node
from baclib.native.phylo import NativePhylo
from baclib.phylo.ranks import TaxonomicRank
from baclib.types import Types


# Bit-Packed Tree Elements ---------------------------------------------------------------------------------------------
class PhyloNode(Node, total_bits=32):
    r"""32-bit bit-packed phylogenetic or taxonomic vertex word stored in `PhyloTrees.node_types`."""

    __slots__ = ()
    IS_LEAF = BitField(shift=0, width=1)
    IS_ROOT = BitField(shift=1, width=1)
    RANK = BitField(shift=2, width=6)
    SUPPORT = BitField(shift=8, width=7)
    TAXON_ID = BitField(shift=15, width=17)

    UNANNOTATED_SUPPORT: ClassVar[int] = 127
    MAX_RANK: ClassVar[int] = RANK.max_val
    MAX_TAXON_ID: ClassVar[int] = TAXON_ID.max_val
    TAXONOMIC_MASK: ClassVar[int] = int(RANK.mask | TAXON_ID.mask)

    def __new__(
        cls,
        val: int | np.integer[Any] | None = None,
        *,
        taxon_id: int = 0,
        rank: TaxonomicRank | int = TaxonomicRank.NO_RANK,
        support: int | None = None,
        is_leaf: bool = False,
        is_root: bool = False,
        raw: bool = False,
    ) -> Self:
        if raw and val is not None:
            return super().__new__(cls, int(val) & cls._type_mask)
        if val is not None and taxon_id == 0 and int(rank) == 0 and support is None and not is_leaf and not is_root:
            return super().__new__(cls, int(val) & cls._type_mask)
        return super().__new__(
            cls, cls.pack(taxon_id=taxon_id, rank=rank, support=support, is_leaf=is_leaf, is_root=is_root)
        )

    @classmethod
    def pack(
        cls,
        taxon_id: int = 0,
        rank: TaxonomicRank | int = TaxonomicRank.NO_RANK,
        support: int | None = None,
        is_leaf: bool | int = False,
        is_root: bool | int = False,
        **_kwargs: int,
    ) -> int:
        tid = int(taxon_id)
        if not (0 <= tid <= cls.MAX_TAXON_ID):
            raise ValueError(f"taxon_id must be in [0, {cls.MAX_TAXON_ID}], got {taxon_id}")
        rk = min(max(int(rank), 0), cls.MAX_RANK)
        sup = cls.UNANNOTATED_SUPPORT if support is None else min(max(int(support), 0), 100)
        return (
            cls.IS_LEAF.pack(int(bool(is_leaf)))
            | cls.IS_ROOT.pack(int(bool(is_root)))
            | cls.RANK.pack(rk)
            | cls.SUPPORT.pack(sup)
            | cls.TAXON_ID.pack(tid)
        )

    @property
    def is_leaf(self) -> bool:
        return bool(PhyloNode.IS_LEAF.extract(int(self)))

    @property
    def is_root(self) -> bool:
        return bool(PhyloNode.IS_ROOT.extract(int(self)))

    @property
    def rank(self) -> TaxonomicRank:
        return TaxonomicRank(PhyloNode.RANK.extract(int(self)))

    @property
    def support(self) -> int | None:
        raw = PhyloNode.SUPPORT.extract(int(self))
        return None if raw >= self.UNANNOTATED_SUPPORT else raw

    @property
    def taxon_id(self) -> int:
        return PhyloNode.TAXON_ID.extract(int(self))

    def __repr__(self) -> str:
        role = "root" if self.is_root else ("leaf" if self.is_leaf else "clade")
        sup_str = f", support={self.support}" if self.support is not None else ""
        return f"PhyloNode({role}, taxon_id={self.taxon_id}, rank={self.rank}{sup_str})"


class PhyloEdge(Edge, total_bits=64):
    r"""64-bit bit-packed phylogenetic branch (`(source, target)` + 32-bit evolutionary branch payload)."""

    __slots__ = ()
    BRANCH_LENGTH_F16 = BitField(shift=1, width=16)
    WEIGHT = BitField(shift=17, width=15)

    F16_MAX: ClassVar[float] = 65504.0
    MAX_WEIGHT: ClassVar[int] = WEIGHT.max_val

    @staticmethod
    def _encode_branch_length(length: float) -> int:
        f16 = np.float16(min(max(0.0, float(length)), PhyloEdge.F16_MAX))
        return int(f16.view(np.uint16))

    @staticmethod
    def _decode_branch_length(bits: int) -> float:
        return float(np.uint16(bits & PhyloEdge.BRANCH_LENGTH_F16.max_val).view(np.float16))

    def __new__(
        cls,
        source: int = 0,
        target: int | None = None,
        edge_type: int | None = None,
        *,
        branch_length: float = 1.0,
        directed: bool = True,
        weight: int = 1,
    ) -> Self:
        if target is None and edge_type is None:
            return super().__new__(cls, int(source))
        src, tgt = int(source), (0 if target is None else int(target))
        payload = (
            (int(edge_type) & cls._type_mask) if edge_type is not None else cls.pack(branch_length, directed, weight)
        )
        return super().__new__(cls, src, tgt, payload)

    @classmethod
    def pack(cls, branch_length: float = 1.0, directed: bool | int = True, weight: int = 1, **_kwargs: int) -> int:
        bl_bits = cls._encode_branch_length(branch_length)
        w_clamped = min(max(int(weight), 0), cls.MAX_WEIGHT)
        return cls.DIRECTED.pack(int(bool(directed))) | cls.BRANCH_LENGTH_F16.pack(bl_bits) | cls.WEIGHT.pack(w_clamped)

    @property
    def branch_length(self) -> float:
        return self._decode_branch_length(PhyloEdge.BRANCH_LENGTH_F16.extract(int(self)))

    def __repr__(self) -> str:
        arrow = "->" if self.directed else "--"
        return f"PhyloEdge({self.source}{arrow}{self.target}, branch_length={self.branch_length:.4g}, weight={self.weight})"


# Tree Graph View & SoA Batch ------------------------------------------------------------------------------------------
class PhyloTree[B: PhyloTrees = Any](Graph[B]):
    r"""Zero-copy CSR-backed cursor view of a phylogenetic or taxonomic tree in [`PhyloTrees`][baclib.phylo.models.PhyloTrees]."""

    __slots__ = ()
    _batch: B
    _node_cls: ClassVar[type[Any]] = PhyloNode
    _edge_cls: ClassVar[type[Edge]] = PhyloEdge
    _type_mask: ClassVar[int] = PhyloNode.TAXONOMIC_MASK


@dataclass(slots=True, frozen=True)
class PhyloTrees[T: PhyloTree = PhyloTree](Graphs[T]):
    r"""CSR-native 5-array Structure-of-Arrays (SoA) batch container for [`PhyloTree`][baclib.phylo.models.PhyloTree]s."""

    _type_mask: ClassVar[int] = PhyloNode.TAXONOMIC_MASK

    @staticmethod
    def _decode_f16_array(edge_types: Types.UInt32Array) -> Types.Float32Array:
        return (
            PhyloEdge.BRANCH_LENGTH_F16.extract_array(edge_types).astype(np.uint16).view(np.float16).astype(np.float32)
        )

    @property
    def is_leaf(self) -> Types.BoolArray:
        return PhyloNode.IS_LEAF.extract_array(self.active_node_types).astype(np.bool_)

    @property
    def is_root(self) -> Types.BoolArray:
        return PhyloNode.IS_ROOT.extract_array(self.active_node_types).astype(np.bool_)

    @property
    def ranks(self) -> Types.UInt8Array:
        return PhyloNode.RANK.extract_array(self.active_node_types).astype(np.uint8)

    @property
    def supports(self) -> Types.UInt8Array:
        return PhyloNode.SUPPORT.extract_array(self.active_node_types).astype(np.uint8)

    @property
    def taxon_ids(self) -> Types.UInt32Array:
        return PhyloNode.TAXON_ID.extract_array(self.active_node_types)

    @property
    def edge_branch_lengths(self) -> Types.Float32Array:
        return self._decode_f16_array(self.active_edge_types)

    # Euler-RMQ LCA, Subtree Induction & Rerooting Methods -------------------------------------------------------------
    def _tree_span(self, tree_idx: int = 0) -> tuple[int, int]:
        n_g = len(self)
        t = int(tree_idx) + n_g if int(tree_idx) < 0 else int(tree_idx)
        if not (0 <= t < n_g):
            raise IndexError(f"tree_idx {tree_idx} out of range for PhyloTrees batch of length {n_g}.")
        return int(self.node_offsets[t]), int(self.node_offsets[t + 1])

    def euler_tour(
        self, tree_idx: int = 0
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt16Array, Types.Int32Array, Types.Float64Array]:
        r"""Compute `(tin, tout, depths, parents, root_distances)` across tree `tree_idx` in $O(V)$ time."""
        n_s, n_e = self._tree_span(tree_idx)
        return NativePhylo.euler_tour(n_s, n_e, self.edge_indptr, self.edge_targets, self.edge_types)

    def lca(self, u: int, v: int, *, tree_idx: int = 0) -> int:
        n_s, n_e = self._tree_span(tree_idx)
        n = n_e - n_s
        if not (0 <= u < n and 0 <= v < n):
            raise IndexError(f"Vertex indices ({u}, {v}) out of range for tree with {n} nodes.")
        q = np.array([int(u), int(v)], dtype=np.int32)
        return NativePhylo.mrca(n_s, n_e, self.edge_indptr, self.edge_targets, self.edge_types, q)

    def mrca(self, nodes: Iterable[int], *, tree_idx: int = 0) -> int:
        raw = nodes if isinstance(nodes, (np.ndarray, Sequence)) else list(nodes)
        if len(arr := np.asarray(raw, dtype=np.int32).ravel()) == 0:
            return -1
        n_s, n_e = self._tree_span(tree_idx)
        n = n_e - n_s
        if int(np.min(arr)) < 0 or int(np.max(arr)) >= n:
            raise IndexError(f"Node indices out of range for tree with {n} nodes.")
        return NativePhylo.mrca(n_s, n_e, self.edge_indptr, self.edge_targets, self.edge_types, arr)

    def lineage(self, node: int, *, tree_idx: int = 0) -> Types.Int32Array:
        n_s, n_e = self._tree_span(tree_idx)
        n = n_e - n_s
        if not (0 <= node < n):
            raise IndexError(f"node {node} out of range for tree with {n} nodes.")
        _, _, _, parents, _ = self.euler_tour(tree_idx)
        path: list[int] = []
        curr, steps = int(node), 0
        while curr >= 0 and steps <= n:
            path.append(curr)
            curr = int(parents[curr])
            steps += 1
        path.reverse()
        return np.array(path, dtype=np.int32)

    def induce(self, nodes: Sequence[int] | Types.Int32Array, *, tree_idx: int = 0) -> Self:
        n_s, n_e = self._tree_span(tree_idx)
        if len(arr := np.asarray(nodes, dtype=np.int32).ravel()) == 0:
            return self._make_single(Types.EMPTY_U32, Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32)
        n = n_e - n_s
        if int(np.min(arr)) < 0 or int(np.max(arr)) >= n:
            raise IndexError(f"Node indices out of range for tree with {n} nodes.")
        nt, indptr, targets, etypes = NativePhylo.induce_subtree(
            n_s, n_e, self.node_types, self.edge_indptr, self.edge_targets, self.edge_types, arr
        )
        return self._make_single(nt, indptr, targets, etypes)

    def patristic_distances(
        self,
        nodes: Iterable[int] | Types.Int32Array | None = None,
        *,
        tips_only: bool = False,
        tree_idx: int = 0,
    ) -> Types.Float64Array[int, int]:
        n_s, n_e = self._tree_span(tree_idx)
        n = n_e - n_s
        if nodes is not None:
            raw = nodes if isinstance(nodes, (np.ndarray, Sequence)) else list(nodes)
            indices = np.ascontiguousarray(raw, dtype=np.int32).ravel()
            if len(indices) > 0 and (int(np.min(indices)) < 0 or int(np.max(indices)) >= n):
                raise IndexError(f"Node indices out of range for tree with {n} nodes.")
        elif tips_only:
            is_lf = PhyloNode.IS_LEAF.extract_array(self.node_types[n_s:n_e]).astype(np.bool_)
            indices = np.flatnonzero(is_lf).astype(np.int32)
        else:
            indices = np.arange(n, dtype=np.int32)
        return NativePhylo.patristic_matrix(n_s, n_e, self.edge_indptr, self.edge_targets, self.edge_types, indices)

    def root_at_outgroup(self, outgroup: int | Sequence[int] | Types.Int32Array) -> Self:
        if len(self) == 0:
            return self
        outs = (
            np.full(len(self), int(outgroup), dtype=np.int32)
            if isinstance(outgroup, (int, np.integer))
            else np.ascontiguousarray(outgroup, dtype=np.int32).ravel()
        )
        if len(outs) != len(self):
            raise ValueError(f"outgroup length ({len(outs)}) must match PhyloTrees length ({len(self)}).")
        parts: list[Self] = []
        for g in range(len(self)):
            n_s, n_e = int(self.node_offsets[g]), int(self.node_offsets[g + 1])
            n, og = n_e - n_s, int(outs[g])
            if not (0 <= og < n):
                raise IndexError(f"outgroup {og} out of range for tree {g} with {n} nodes.")
            if n <= 1:
                parts.append(self[g : g + 1])
                continue
            nt, indptr, targets, etypes = NativePhylo.reroot_outgroup(
                n_s, n_e, self.node_types, self.edge_indptr, self.edge_targets, self.edge_types, og
            )
            parts.append(self._make_single(nt, indptr, targets, etypes))
        return self.concat(parts, _copy_single=True)

    def root_at_midpoint(self) -> Self:
        if len(self) == 0:
            return self
        parts: list[Self] = []
        for g in range(len(self)):
            n_s, n_e = int(self.node_offsets[g]), int(self.node_offsets[g + 1])
            if n_e - n_s <= 1:
                parts.append(self[g : g + 1])
                continue
            nt, indptr, targets, etypes = NativePhylo.reroot_midpoint(
                n_s, n_e, self.node_types, self.edge_indptr, self.edge_targets, self.edge_types
            )
            parts.append(self._make_single(nt, indptr, targets, etypes))
        return self.concat(parts, _copy_single=True)

    def collapse_to_rank(self, rank: TaxonomicRank | int) -> Self:
        r"""Prune vertices strictly below taxonomic `rank` across all trees in `self`."""
        if len(self) == 0 or self.total_nodes == 0:
            return self
        no, nt, ip, tg, et = NativePhylo.collapse_to_rank(
            self.node_offsets,
            self.node_types,
            self.edge_indptr,
            self.edge_targets,
            self.edge_types,
            int(rank),
        )
        return type(self)(node_types=nt, node_offsets=no, edge_indptr=ip, edge_targets=tg, edge_types=et)

    @classmethod
    def from_parents(
        cls,
        parents: Sequence[int] | Types.Int32Array,
        *,
        taxon_ids: Sequence[int] | Types.UInt32Array | None = None,
        ranks: Sequence[int] | Types.UInt8Array | None = None,
        supports: Sequence[int] | Types.UInt8Array | None = None,
        branch_lengths: Sequence[float] | Types.Float32Array | Types.Float64Array | None = None,
    ) -> Self:
        p_arr = np.ascontiguousarray(parents, dtype=np.int32).ravel()
        n = len(p_arr)
        t_arr = (
            np.zeros(n, dtype=np.uint32)
            if taxon_ids is None
            else np.ascontiguousarray(taxon_ids, dtype=np.uint32).ravel()
        )
        r_arr = np.zeros(n, dtype=np.uint8) if ranks is None else np.ascontiguousarray(ranks, dtype=np.uint8).ravel()
        s_arr = (
            np.full(n, PhyloNode.UNANNOTATED_SUPPORT, dtype=np.uint8)
            if supports is None
            else np.ascontiguousarray(supports, dtype=np.uint8).ravel()
        )
        if branch_lengths is None:
            bl_arr = np.full(n, np.float16(1.0).view(np.uint16), dtype=np.uint16)
            bl_arr[p_arr < 0] = np.uint16(0)
        else:
            bl_f32 = np.clip(np.asarray(branch_lengths, dtype=np.float32).ravel(), 0.0, PhyloEdge.F16_MAX)
            bl_arr = np.ascontiguousarray(bl_f32.astype(np.float16).view(np.uint16))

        if len(t_arr) != n or len(r_arr) != n or len(s_arr) != n or len(bl_arr) != n:
            raise ValueError(f"All node attribute arrays must match parents length ({n}).")

        nt, indptr, targets, etypes = NativePhylo.build_csr_from_parents(p_arr, t_arr, r_arr, s_arr, bl_arr)
        return cls._make_single(nt, indptr, targets, etypes)
