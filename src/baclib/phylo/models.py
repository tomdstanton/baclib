r"""CSR-native phylogenetic/taxonomic trees and pairwise evolutionary distance matrices.

Extends [`Graphs`][baclib.graph.models.Graphs] with compact, zero-copy
[Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
(CSR) containers for phylogenetics, taxonomy, and pairwise genome distances:

- **Bit-packed tree primitives**: [`PhyloNode`][baclib.phylo.models.PhyloNode] packs
  leaf/root flags, 6-bit [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank], 7-bit
  bootstrap support (0 to 100), and a 17-bit `taxon_id` into one 32-bit word;
  [`PhyloEdge`][baclib.phylo.models.PhyloEdge] packs orientation,
  [IEEE-754 binary16](https://en.wikipedia.org/wiki/Half-precision_floating-point_format)
  `branch_length`, and edge weight into one 64-bit word.
- **Batched phylogenetic trees**: [`PhyloTrees`][baclib.phylo.models.PhyloTrees] (cursor
  [`PhyloTree`][baclib.phylo.models.PhyloTree]) stores rooted or unrooted trees in five
  contiguous unsigned 32-bit CSR arrays, providing [Rust](https://www.rust-lang.org/)
  $O(V)$ [Euler tours](https://en.wikipedia.org/wiki/Euler_tour_technique),
  [Lowest common ancestor](https://en.wikipedia.org/wiki/Lowest_common_ancestor) (LCA)
  and MRCA queries ([`lca`][baclib.phylo.models.PhyloTrees.lca],
  [`mrca`][baclib.phylo.models.PhyloTrees.mrca]), patristic distance matrices, minimal
  subtree induction, outgroup/midpoint rerooting, and taxonomic rank collapsing.
- **Pairwise evolutionary distance matrices**:
  [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] (cursor
  [`DistanceMatrix`][baclib.phylo.models.DistanceMatrix]) stores dense or sparse
  upper-triangular symmetric distance matrices with leaf taxonomic metadata, feeding into
  [`UPGMA`][baclib.phylo.inference.UPGMA] and
  [`NeighborJoining`][baclib.phylo.inference.NeighborJoining].

Examples:
    ```python
    import numpy as np
    from baclib.phylo.models import PhyloTrees

    # Rooted 3-leaf tree: root 0 -> (leaf 1, internal 2 -> (leaf 3, leaf 4))
    trees = PhyloTrees.from_parents(
        parents=[-1, 0, 0, 2, 2],
        taxon_ids=[0, 101, 0, 102, 103],
        branch_lengths=[0.0, 0.4, 0.2, 0.1, 0.3],
    )
    assert trees.lca(3, 4) == 2
    assert np.array_equal(trees.lineage(3), [0, 2, 3])
    pat = trees.patristic_distances(tips_only=True)
    assert pat.shape == (3, 3)
    assert np.isclose(pat[0, 1], 0.7, atol=1e-3)
    assert np.isclose(pat[1, 2], 0.4, atol=1e-3)
    ```
"""

from collections.abc import Iterable, Sequence
from dataclasses import field
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.phylo import NativePhylo
from baclib.bitfield import BitField
from baclib.graph.models import Edge, Graph, Graphs, Node
from baclib.math.sparse import CSRMatrix
from baclib.phylo.ranks import TaxonomicRank
from baclib.types import Types


# Bit-Packed Tree Elements ---------------------------------------------------------------------------------------------
class PhyloNode(Node, total_bits=32):
    """32-bit bit-packed phylogenetic or taxonomic vertex word stored in `PhyloTrees.node_types`.

    Packs `IS_LEAF` (bit 0), `IS_ROOT` (bit 1), `RANK` (bits 2 to 7,
    [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank]), `SUPPORT` (bits 8 to 14,
    bootstrap percentage 0 to 100 or `UNANNOTATED_SUPPORT`), and `TAXON_ID` (bits 15 to 31).

    Attributes:
        IS_LEAF: 1-bit flag marking tip/leaf vertices.
        IS_ROOT: 1-bit flag marking the root vertex of a rooted tree.
        RANK: 6-bit [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank] field.
        SUPPORT: 7-bit branch/clade support (0 to 100, or `UNANNOTATED_SUPPORT`).
        TAXON_ID: 17-bit taxon identifier.
        UNANNOTATED_SUPPORT: Sentinel value representing missing support (`None`).
        MAX_RANK: Maximum 6-bit rank code.
        MAX_TAXON_ID: Maximum 17-bit taxon ID.
        TAXONOMIC_MASK: Bitmask combining `RANK` and `TAXON_ID` for quotient/matching ops.
    """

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
        """Construct a 32-bit packed `PhyloNode` from a raw word or taxonomic/tree attributes."""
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
        r"""Pack phylogenetic vertex metadata into a 32-bit unsigned integer word.

        Args:
            taxon_id: Integer taxon identifier in $[0, \text{MAX\_TAXON\_ID}]$.
            rank: Taxonomic rank code (clamped to $[0, \text{MAX\_RANK}]$).
            support: Optional bootstrap/clade support percentage clamped to 0 to 100
                (`UNANNOTATED_SUPPORT` when `None`).
            is_leaf: Whether the vertex is a terminal tip.
            is_root: Whether the vertex is the tree root.

        Returns:
            Packed 32-bit word compatible with `PhyloTrees.node_types`.

        Raises:
            ValueError: If `taxon_id` lies outside $[0, \text{MAX\_TAXON\_ID}]$.
        """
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
        """Whether this vertex is a leaf/tip node."""
        return bool(PhyloNode.IS_LEAF.extract(int(self)))

    @property
    def is_root(self) -> bool:
        """Whether this vertex is the root node."""
        return bool(PhyloNode.IS_ROOT.extract(int(self)))

    @property
    def rank(self) -> TaxonomicRank:
        """Unpacked [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank] enum value."""
        return TaxonomicRank(PhyloNode.RANK.extract(int(self)))

    @property
    def support(self) -> int | None:
        """Bootstrap/clade support in 0 to 100, or `None` if unannotated."""
        raw = PhyloNode.SUPPORT.extract(int(self))
        return None if raw >= self.UNANNOTATED_SUPPORT else raw

    @property
    def taxon_id(self) -> int:
        """Unpacked 17-bit integer taxon identifier."""
        return PhyloNode.TAXON_ID.extract(int(self))

    def __repr__(self) -> str:
        role = "root" if self.is_root else ("leaf" if self.is_leaf else "clade")
        sup_str = f", support={self.support}" if self.support is not None else ""
        return f"PhyloNode({role}, taxon_id={self.taxon_id}, rank={self.rank}{sup_str})"


class PhyloEdge(Edge, total_bits=64):
    """64-bit bit-packed phylogenetic branch (`(source, target)` plus 32-bit evolutionary payload).

    Stores `DIRECTED` (bit 0), an [IEEE-754 binary16](https://en.wikipedia.org/wiki/Half-precision_floating-point_format)
    evolutionary branch length in `BRANCH_LENGTH_F16` (bits 1 to 16), and a 15-bit integer
    `WEIGHT` (bits 17 to 31) inside the low 32-bit `edge_type` word.

    Attributes:
        BRANCH_LENGTH_F16: 16-bit IEEE-754 binary16 bit pattern encoding non-negative
            evolutionary branch length.
        WEIGHT: 15-bit unsigned integer edge weight.
        F16_MAX: Maximum finite binary16 branch length.
        MAX_WEIGHT: Maximum 15-bit integer weight.
    """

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
        """Construct a 64-bit packed `PhyloEdge` from a raw word or `(source, target)` branch attributes."""
        if target is None and edge_type is None:
            return super().__new__(cls, int(source))
        src, tgt = int(source), (0 if target is None else int(target))
        payload = (
            (int(edge_type) & cls._type_mask) if edge_type is not None else cls.pack(branch_length, directed, weight)
        )
        return super().__new__(cls, src, tgt, payload)

    @classmethod
    def pack(cls, branch_length: float = 1.0, directed: bool | int = True, weight: int = 1, **_kwargs: int) -> int:
        r"""Pack branch length, orientation, and integer weight into the low 32-bit `edge_type` word.

        Args:
            branch_length: Non-negative evolutionary branch length (clamped to
                $[0, \text{F16\_MAX}]$ and encoded as
                [IEEE-754 binary16](https://en.wikipedia.org/wiki/Half-precision_floating-point_format)).
            directed: Whether the parent-to-child branch is directed.
            weight: Non-negative integer weight clamped to $[0, \text{MAX\_WEIGHT}]$.

        Returns:
            Packed 32-bit unsigned integer payload compatible with `PhyloTrees.edge_types`.
        """
        bl_bits = cls._encode_branch_length(branch_length)
        w_clamped = min(max(int(weight), 0), cls.MAX_WEIGHT)
        return cls.DIRECTED.pack(int(bool(directed))) | cls.BRANCH_LENGTH_F16.pack(bl_bits) | cls.WEIGHT.pack(w_clamped)

    @property
    def branch_length(self) -> float:
        """Decoded evolutionary branch length unpacked from `BRANCH_LENGTH_F16`."""
        return self._decode_branch_length(PhyloEdge.BRANCH_LENGTH_F16.extract(int(self)))

    def __repr__(self) -> str:
        arrow = "->" if self.directed else "--"
        return f"PhyloEdge({self.source}{arrow}{self.target}, branch_length={self.branch_length:.4g}, weight={self.weight})"


# Tree Graph View & SoA Batch ------------------------------------------------------------------------------------------
class PhyloTree[B: PhyloTrees = Any](Graph[B]):
    """Zero-copy [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))-backed cursor view of a single phylogenetic or taxonomic tree in [`PhyloTrees`][baclib.phylo.models.PhyloTrees].

    Inherits zero-copy CSR array access (`node_types`, `edge_indptr`, `edge_targets`,
    `edge_types`) and uses [`PhyloNode`][baclib.phylo.models.PhyloNode] and
    [`PhyloEdge`][baclib.phylo.models.PhyloEdge] bit layouts.
    """

    __slots__ = ()
    _batch: B
    _node_cls: ClassVar[type[Any]] = PhyloNode
    _edge_cls: ClassVar[type[Edge]] = PhyloEdge
    _type_mask: ClassVar[int] = PhyloNode.TAXONOMIC_MASK


class PhyloTrees[T: PhyloTree = PhyloTree](Graphs[T]):
    r"""[Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) [Structure of arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) (SoA) batch of phylogenetic and taxonomic trees.

    Stores rooted or unrooted trees (such as core-genome phylogenies, per-ortholog gene-tree
    forests for dnaA, recA, or wzy, or [NCBI Taxonomy](https://www.ncbi.nlm.nih.gov/taxonomy)
    and [GTDB](https://gtdb.ecogenomic.org/) hierarchies) in the five block-diagonal arrays
    inherited from [`Graphs`][baclib.graph.models.Graphs]. Node metadata (`is_leaf`,
    `is_root`, `ranks`, `supports`, `taxon_ids`) and edge branch lengths
    (`edge_branch_lengths`) unpack directly from bit-packed words.

    Provides [Rust](https://www.rust-lang.org/)-backed $O(V)$
    [Euler tours](https://en.wikipedia.org/wiki/Euler_tour_technique),
    [LCA](https://en.wikipedia.org/wiki/Lowest_common_ancestor)/MRCA queries, patristic
    distance matrices, minimal subtree induction, outgroup and midpoint rerooting, and
    taxonomic rank collapsing.

    Examples:
        ```python
        import numpy as np
        from baclib.phylo.models import PhyloTrees
        from baclib.phylo.ranks import TaxonomicRank

        tree = PhyloTrees.from_parents(
            parents=[-1, 0, 1],
            taxon_ids=[1, 2, 3],
            ranks=[TaxonomicRank.GENUS, TaxonomicRank.SPECIES, TaxonomicRank.STRAIN],
            branch_lengths=[0.0, 0.1, 0.05],
        )
        collapsed = tree.collapse_to_rank(TaxonomicRank.SPECIES)
        assert collapsed.total_nodes == 2
        assert np.array_equal(collapsed.taxon_ids, [1, 2])
        ```
    """

    _type_mask: ClassVar[int] = PhyloNode.TAXONOMIC_MASK

    @staticmethod
    def _decode_f16_array(edge_types: Types.UInt32Array) -> Types.Float32Array:
        return (
            PhyloEdge.BRANCH_LENGTH_F16.extract_array(edge_types).astype(np.uint16).view(np.float16).astype(np.float32)
        )

    @property
    def is_leaf(self) -> Types.BoolArray:
        """Boolean mask marking leaf/tip vertices across the active batch."""
        return PhyloNode.IS_LEAF.extract_array(self.active_node_types).astype(np.bool_)

    @property
    def is_root(self) -> Types.BoolArray:
        """Boolean mask marking root vertices across the active batch."""
        return PhyloNode.IS_ROOT.extract_array(self.active_node_types).astype(np.bool_)

    @property
    def ranks(self) -> Types.UInt8Array:
        """[`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank] codes unpacked across active vertices."""
        return PhyloNode.RANK.extract_array(self.active_node_types).astype(np.uint8)

    @property
    def supports(self) -> Types.UInt8Array:
        """Branch/clade support values (0 to 100, or `PhyloNode.UNANNOTATED_SUPPORT`)."""
        return PhyloNode.SUPPORT.extract_array(self.active_node_types).astype(np.uint8)

    @property
    def taxon_ids(self) -> Types.UInt32Array:
        """17-bit taxon IDs unpacked across active vertices."""
        return PhyloNode.TAXON_ID.extract_array(self.active_node_types)

    @property
    def edge_branch_lengths(self) -> Types.Float32Array:
        """Decoded evolutionary branch lengths aligned with `active_edge_types`."""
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
        r"""Compute [Euler tour](https://en.wikipedia.org/wiki/Euler_tour_technique) [DFS](https://en.wikipedia.org/wiki/Depth-first_search) timestamps, depths, parents, and root distances for tree `tree_idx` in $O(V)$ time.

        Vertex $v$ lies in the subtree rooted at $u$ if and only if
        $\text{tin}[u] \le \text{tin}[v] \le \text{tout}[u]$, enabling $O(1)$
        ancestor/descendant checks and linear-time postorder dynamic programming.

        Args:
            tree_idx: Index of the tree inside `self` (supports negative indexing).

        Returns:
            5-tuple `(tin, tout, depths, parents, root_distances)` of length-$V$ arrays
            holding DFS entry times, exit times, hop depths, parent vertex indices (-1 for
            the root), and cumulative evolutionary distances from the root.

        Raises:
            IndexError: If `tree_idx` is out of bounds for `self`.
        """
        n_s, n_e = self._tree_span(tree_idx)
        return NativePhylo.euler_tour(n_s, n_e, self.edge_indptr, self.edge_targets, self.edge_types)

    def lca(self, u: int, v: int, *, tree_idx: int = 0) -> int:
        r"""Find the [Lowest common ancestor](https://en.wikipedia.org/wiki/Lowest_common_ancestor) (LCA) of vertices `u` and `v` in tree `tree_idx`.

        Args:
            u: Local 0-based vertex index of the first vertex.
            v: Local 0-based vertex index of the second vertex.
            tree_idx: Index of the tree inside `self`.

        Returns:
            Local 0-based vertex index of $\operatorname{LCA}(u, v)$.

        Raises:
            IndexError: If `tree_idx`, `u`, or `v` is out of bounds.
        """
        n_s, n_e = self._tree_span(tree_idx)
        n = n_e - n_s
        if not (0 <= u < n and 0 <= v < n):
            raise IndexError(f"Vertex indices ({u}, {v}) out of range for tree with {n} nodes.")
        q = np.array([int(u), int(v)], dtype=np.int32)
        return NativePhylo.mrca(n_s, n_e, self.edge_indptr, self.edge_targets, self.edge_types, q)

    def mrca(self, nodes: Iterable[int], *, tree_idx: int = 0) -> int:
        """Find the Most Recent Common Ancestor (MRCA) of vertex set `nodes` in tree `tree_idx`.

        Identifies the deepest shared clade or taxonomic rank spanning `nodes` (such as
        isolates carrying wzy or a shared plasmid replicon).

        Args:
            nodes: Iterable of local 0-based vertex indices in tree `tree_idx`.
            tree_idx: Index of the tree inside `self`.

        Returns:
            Local 0-based vertex index of the MRCA, or -1 if `nodes` is empty.

        Raises:
            IndexError: If `tree_idx` or any index in `nodes` is out of bounds.
        """
        raw = nodes if isinstance(nodes, (np.ndarray, Sequence)) else list(nodes)
        if len(arr := np.asarray(raw, dtype=np.int32).ravel()) == 0:
            return -1
        n_s, n_e = self._tree_span(tree_idx)
        n = n_e - n_s
        if int(np.min(arr)) < 0 or int(np.max(arr)) >= n:
            raise IndexError(f"Node indices out of range for tree with {n} nodes.")
        return NativePhylo.mrca(n_s, n_e, self.edge_indptr, self.edge_targets, self.edge_types, arr)

    def lineage(self, node: int, *, tree_idx: int = 0) -> Types.Int32Array:
        """Trace the ancestor path from the root down to `node` in tree `tree_idx`.

        Args:
            node: Local 0-based target vertex index.
            tree_idx: Index of the tree inside `self`.

        Returns:
            Local vertex indices ordered from root (`[0]`) to `node` (`[-1]`).

        Raises:
            IndexError: If `tree_idx` or `node` is out of bounds.
        """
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
        r"""Prune tree `tree_idx` to the minimal induced subtree spanning `nodes`.

        Retains the specified vertices and their branching MRCAs while contracting
        unbranched degree-2 internal paths and summing their evolutionary branch lengths
        so pairwise patristic distances among `nodes` are preserved exactly.

        Args:
            nodes: Local 0-based vertex indices to retain in the induced subtree.
            tree_idx: Index of the source tree inside `self`.

        Returns:
            1-tree batch of type `cls` containing the contracted induced subtree.

        Raises:
            IndexError: If `tree_idx` or any index in `nodes` is out of bounds.
        """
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
        r"""Compute the symmetric pairwise patristic distance matrix over `nodes` in tree `tree_idx`.

        Evaluates exact tree-path distances via root distances and
        [Lowest common ancestor](https://en.wikipedia.org/wiki/Lowest_common_ancestor)
        (LCA) as $d_{\text{root}}(u) + d_{\text{root}}(v) - 2 d_{\text{root}}(\operatorname{LCA}(u, v))$
        in $O(V + K^2)$ time for $K$ queried vertices.

        Args:
            nodes: Optional iterable of local 0-based vertex indices to measure; takes
                precedence over `tips_only`.
            tips_only: When `True` and `nodes is None`, compute distances solely among
                leaf/tip vertices (`IS_LEAF == 1`).
            tree_idx: Index of the tree inside `self`.

        Returns:
            Symmetric 2D `(K, K)` matrix of pairwise evolutionary path lengths.

        Raises:
            IndexError: If `tree_idx` or any index in `nodes` is out of bounds.
        """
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
        r"""Reroot every tree in `self` on the branch leading to its designated `outgroup` vertex.

        Splits the edge incident to `outgroup` (preserving total pairwise patristic
        distances) and re-orients all edges away from the new root in $O(V)$ time per tree.

        Args:
            outgroup: Single local 0-based outgroup vertex index broadcast to all trees,
                or a length-`len(self)` sequence specifying one outgroup vertex per tree.

        Returns:
            New `PhyloTrees` batch of the same length with rerooted topologies.

        Raises:
            ValueError: If `outgroup` is a sequence whose length mismatches `len(self)`.
            IndexError: If any outgroup vertex index is out of bounds for its tree.
        """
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
        r"""Reroot every tree in `self` at the exact midpoint of its longest patristic diameter.

        Locates the farthest pair of leaves $(u^*, v^*)$ via two linear-time
        [BFS](https://en.wikipedia.org/wiki/Breadth-first_search) sweeps in $O(V)$ time
        per tree and places the root at distance $\frac{1}{2} d_{\text{pat}}(u^*, v^*)$
        along the diameter path.

        Returns:
            New `PhyloTrees` batch of the same length with midpoint-rooted trees.
        """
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
        r"""Prune all vertices strictly more specific than taxonomic `rank` across all trees.

        Removes vertices whose packed `PhyloNode.RANK` exceeds `int(rank)` in $O(V + E)$
        time (for example, collapsing strain/isolate leaves up to `TaxonomicRank.SPECIES`
        or `TaxonomicRank.GENUS` in a [GTDB](https://gtdb.ecogenomic.org/) or
        [NCBI Taxonomy](https://www.ncbi.nlm.nih.gov/taxonomy) tree).

        Args:
            rank: Deepest [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank] (or integer
                code) to retain.

        Returns:
            New `PhyloTrees` batch with vertices deeper than `rank` pruned.
        """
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
        r"""Construct a 1-tree `PhyloTrees` batch from a parent-pointer array in $O(V)$ time.

        Sets `IS_ROOT` on vertices with `parents[u] < 0` and `IS_LEAF` on vertices with
        zero children, packing node attributes and half-precision branch lengths into
        [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
        adjacency lists in [Rust](https://www.rust-lang.org/).

        Args:
            parents: Length-$V$ parent array where `parents[u] == -1` marks a root vertex
                and `parents[u] >= 0` is the parent index of `u`.
            taxon_ids: Optional length-$V$ taxon identifiers (all 0 when `None`).
            ranks: Optional length-$V$ [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank]
                codes (`TaxonomicRank.NO_RANK` when `None`).
            supports: Optional length-$V$ support values in 0 to 100
                (`PhyloNode.UNANNOTATED_SUPPORT` when `None`).
            branch_lengths: Optional length-$V$ non-negative incoming branch lengths
                (1.0 for non-roots and 0.0 for roots when `None`).

        Returns:
            1-tree [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch.

        Raises:
            ValueError: If any optional attribute array differs in length from `parents`.
        """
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


# Pairwise Distance Matrix View & CSR SoA Batch ------------------------------------------------------------------------
class DistanceMatrix[B: DistanceMatrices = Any](Graph[B]):
    """Zero-copy [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))-backed cursor view of one symmetric pairwise distance matrix in [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices].

    Exposes zero-copy upper-triangular `distances` alongside leaf `taxon_ids` and `ranks`
    unpacked from the parent batch.
    """

    __slots__ = ()
    _batch: B
    _node_cls: ClassVar[type[Any]] = PhyloNode
    _edge_cls: ClassVar[type[Edge]] = Edge
    _type_mask: ClassVar[int] = PhyloNode.TAXONOMIC_MASK

    @property
    def distances(self) -> Types.Float64Array:
        """Zero-copy view of stored pairwise distances for this matrix."""
        n_s, n_e = self._node_span()
        b = self._batch
        return b.distances[int(b.edge_indptr[n_s]) : int(b.edge_indptr[n_e])]

    @property
    def taxon_ids(self) -> Types.UInt32Array:
        """Leaf taxon IDs unpacked from `self.node_types`."""
        return PhyloNode.TAXON_ID.extract_array(self.node_types)

    @property
    def ranks(self) -> Types.UInt8Array:
        """Leaf taxonomic ranks unpacked from `self.node_types`."""
        return PhyloNode.RANK.extract_array(self.node_types).astype(np.uint8)


class DistanceMatrices[T: DistanceMatrix = DistanceMatrix](Graphs[T]):
    r"""[Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) [Structure of arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) (SoA) batch of dense or sparse upper-triangular symmetric distance matrices.

    Represents each $N \times N$ symmetric evolutionary distance matrix (such as pairwise
    Mash/ANI divergences, core-SNP distances, or
    [Robinson-Foulds](https://en.wikipedia.org/wiki/Robinson%E2%80%93Foulds_metric) tree
    distances) as an undirected graph storing strictly upper-triangular pairs $i < j$ in
    CSR form, with lossless floating-point weights in `distances` and leaf `taxon_id`/
    `rank` metadata packed into `node_types` via [`PhyloNode`][baclib.phylo.models.PhyloNode].

    Attributes:
        distances: Non-negative upper-triangular pairwise distances aligned with
            `edge_targets`.

    Examples:
        ```python
        import numpy as np
        from baclib.phylo.models import DistanceMatrices

        mat = np.array([[0.0, 0.2, 0.6], [0.2, 0.0, 0.6], [0.6, 0.6, 0.0]])
        dm = DistanceMatrices.from_dense(mat, taxon_ids=[10, 20, 30])
        assert len(dm) == 1 and dm.total_nodes == 3
        assert np.allclose(dm.to_dense(0), mat)
        ```
    """

    _edge_fields: ClassVar[tuple[str, ...]] = ("distances",)
    _type_mask: ClassVar[int] = PhyloNode.TAXONOMIC_MASK

    distances: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)

    @property
    def active_distances(self) -> Types.Float64Array:
        """View of stored pairwise distances across the active slice of `self`."""
        if len(self.node_offsets) <= 1:
            return Types.EMPTY_F64
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return self.distances[int(self.edge_indptr[n_s]) : int(self.edge_indptr[n_e])]

    @property
    def taxon_ids(self) -> Types.UInt32Array:
        """Leaf taxon IDs across all active matrices."""
        return PhyloNode.TAXON_ID.extract_array(self.active_node_types)

    @property
    def ranks(self) -> Types.UInt8Array:
        """Leaf taxonomic ranks across all active matrices."""
        return PhyloNode.RANK.extract_array(self.active_node_types).astype(np.uint8)

    def _matrix_span(self, matrix_idx: int = 0) -> tuple[int, int]:
        n_g = len(self)
        m = int(matrix_idx) + n_g if int(matrix_idx) < 0 else int(matrix_idx)
        if not (0 <= m < n_g):
            raise IndexError(f"matrix_idx {matrix_idx} out of range for DistanceMatrices batch of length {n_g}.")
        return int(self.node_offsets[m]), int(self.node_offsets[m + 1])

    @staticmethod
    def _pack_leaf_nodes(
        n: int,
        taxon_ids: Sequence[int] | Types.UInt32Array | None = None,
        ranks: Sequence[int] | Types.UInt8Array | None = None,
    ) -> Types.UInt32Array:
        if n == 0:
            return Types.EMPTY_U32
        t_arr = (
            (np.arange(1, n + 1, dtype=np.uint32) if n <= PhyloNode.MAX_TAXON_ID else np.zeros(n, dtype=np.uint32))
            if taxon_ids is None
            else np.ascontiguousarray(taxon_ids, dtype=np.uint64).ravel()
        )
        r_arr = np.zeros(n, dtype=np.uint8) if ranks is None else np.ascontiguousarray(ranks, dtype=np.int64).ravel()
        if len(t_arr) != n or len(r_arr) != n:
            raise ValueError(f"taxon_ids ({len(t_arr)}) and ranks ({len(r_arr)}) must match leaf count ({n}).")
        if int(t_arr.max()) > PhyloNode.MAX_TAXON_ID:
            raise ValueError(f"taxon_ids must be in [0, {PhyloNode.MAX_TAXON_ID}], got {int(t_arr.max())}.")
        t_u32 = t_arr.astype(np.uint32, copy=False)
        r_u32 = np.clip(r_arr, 0, PhyloNode.MAX_RANK).astype(np.uint32)
        base = np.uint32(PhyloNode.IS_LEAF.pack(1) | PhyloNode.SUPPORT.pack(PhyloNode.UNANNOTATED_SUPPORT))
        return base | PhyloNode.RANK.pack_array(r_u32) | PhyloNode.TAXON_ID.pack_array(t_u32)

    @classmethod
    def from_upper_coo(
        cls,
        n_leaves: int,
        rows: Graphs.IntSeq,
        cols: Graphs.IntSeq,
        distances: ArrayLike,
        *,
        node_types: Graphs.IntSeq | None = None,
        taxon_ids: Sequence[int] | Types.UInt32Array | None = None,
        ranks: Sequence[int] | Types.UInt8Array | None = None,
    ) -> Self:
        r"""Build a 1-matrix upper-triangular [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) `DistanceMatrices` batch from [COO](https://en.wikipedia.org/wiki/Sparse_matrix#Coordinate_list_(COO)) triplets.

        Canonicalizes every off-diagonal pair to `(min(r, c), max(r, c))`, drops diagonal
        entries, clamps non-finite/negative distances to 0.0, and averages duplicate
        `(u, v)` observations.

        Args:
            n_leaves: Number of taxa/leaves $N \ge 0$.
            rows: Row indices in $[0, \text{n\_leaves})$.
            cols: Column indices in $[0, \text{n\_leaves})$ matching `rows`.
            distances: Pairwise distances matching `rows`.
            node_types: Optional pre-packed length-`n_leaves` `PhyloNode` words
                (overrides `taxon_ids` and `ranks`).
            taxon_ids: Optional length-`n_leaves` leaf taxon IDs in
                $[0, \text{PhyloNode.MAX\_TAXON\_ID}]$.
            ranks: Optional length-`n_leaves` [`TaxonomicRank`][baclib.phylo.ranks.TaxonomicRank]
                codes.

        Returns:
            1-matrix [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch.

        Raises:
            ValueError: If `n_leaves < 0`, array lengths mismatch, or `taxon_ids` exceed
                `PhyloNode.MAX_TAXON_ID`.
            IndexError: If any `(row, col)` index lies outside $[0, \text{n\_leaves})$.
        """
        n = int(n_leaves)
        if n < 0:
            raise ValueError(f"n_leaves must be >= 0, got {n}.")
        if n == 0:
            return cls.empty()
        if node_types is not None:
            nt = np.ascontiguousarray(node_types, dtype=np.uint32).ravel()
            if len(nt) != n:
                raise ValueError(f"node_types length ({len(nt)}) must match n_leaves ({n}).")
        else:
            nt = cls._pack_leaf_nodes(n, taxon_ids=taxon_ids, ranks=ranks)
        r_arr = np.ascontiguousarray(rows, dtype=np.int64).ravel()
        c_arr = np.ascontiguousarray(cols, dtype=np.int64).ravel()
        d_arr = np.ascontiguousarray(distances, dtype=np.float64).ravel()
        if len(r_arr) != len(c_arr) or len(r_arr) != len(d_arr):
            raise ValueError(
                f"rows ({len(r_arr)}), cols ({len(c_arr)}), and distances ({len(d_arr)}) must have equal length."
            )
        if len(r_arr) == 0:
            return cls(
                node_types=nt,
                node_offsets=np.array([0, n], dtype=np.uint32),
                edge_indptr=np.zeros(n + 1, dtype=np.uint32),
                edge_targets=Types.EMPTY_U32,
                edge_types=Types.EMPTY_U32,
                distances=Types.EMPTY_F64,
            )
        if int(r_arr.min()) < 0 or int(r_arr.max()) >= n or int(c_arr.min()) < 0 or int(c_arr.max()) >= n:
            raise IndexError(f"Distance pair index out of bounds for n_leaves={n}.")
        u = np.minimum(r_arr, c_arr)
        v = np.maximum(r_arr, c_arr)
        off = u != v
        u, v, d_arr = u[off], v[off], d_arr[off]
        if len(u) == 0:
            return cls(
                node_types=nt,
                node_offsets=np.array([0, n], dtype=np.uint32),
                edge_indptr=np.zeros(n + 1, dtype=np.uint32),
                edge_targets=Types.EMPTY_U32,
                edge_types=Types.EMPTY_U32,
                distances=Types.EMPTY_F64,
            )
        d_clean = np.where(np.isfinite(d_arr) & (d_arr > 0.0), d_arr, 0.0)
        order = np.lexsort((v, u))
        u_s, v_s, d_s = u[order], v[order], d_clean[order]
        if len(u_s) > 1:
            is_new = np.empty(len(u_s), dtype=np.bool_)
            is_new[0] = True
            is_new[1:] = (u_s[1:] != u_s[:-1]) | (v_s[1:] != v_s[:-1])
            if not bool(np.all(is_new)):
                starts = np.flatnonzero(is_new)
                counts = np.diff(np.append(starts, len(u_s)))
                u_s = u_s[starts]
                v_s = v_s[starts]
                d_s = np.add.reduceat(d_s, starts) / counts.astype(np.float64)
        ip = np.cumulative_sum(np.bincount(u_s, minlength=n), dtype=np.uint32, include_initial=True)
        et = np.full(len(u_s), Edge.WEIGHT.encode(1), dtype=np.uint32)
        return cls(
            node_types=nt,
            node_offsets=np.array([0, n], dtype=np.uint32),
            edge_indptr=ip,
            edge_targets=v_s.astype(np.uint32),
            edge_types=et,
            distances=np.ascontiguousarray(d_s, dtype=np.float64),
        )

    @staticmethod
    def _split_per_matrix_meta(meta: Any, n_mats: int, sizes: list[int], name: str) -> list[Any]:
        if meta is None:
            return [None] * n_mats
        if isinstance(meta, np.ndarray):
            if meta.ndim == 2:
                if len(meta) != n_mats:
                    raise ValueError(f"{name} batch size ({len(meta)}) must match matrix count ({n_mats}).")
                return [meta[i] for i in range(n_mats)]
            if meta.ndim == 1 and all(sz == len(meta) for sz in sizes):
                return [meta] * n_mats
            raise ValueError(f"{name} shape {meta.shape} does not match matrix sizes {sizes}.")
        if isinstance(meta, Sequence):
            if len(meta) > 0 and not isinstance(meta[0], (int, np.integer)):
                if len(meta) != n_mats:
                    raise ValueError(f"{name} batch size ({len(meta)}) must match matrix count ({n_mats}).")
                return list(meta)
            if all(sz == len(meta) for sz in sizes):
                return [meta] * n_mats
        raise ValueError(f"{name} does not match matrix sizes {sizes}.")

    @classmethod
    def from_dense(
        cls,
        matrices: Types.Float64Array[int, int] | Sequence[ArrayLike] | ArrayLike,
        *,
        taxon_ids: Sequence[int] | Sequence[Sequence[int]] | Types.UInt32Array | None = None,
        ranks: Sequence[int] | Sequence[Sequence[int]] | Types.UInt8Array | None = None,
        max_distance: float | None = None,
    ) -> Self:
        r"""Build a `DistanceMatrices` batch from a single 2D `(N, N)` matrix or batch of square matrices.

        Symmetrizes each input matrix via $\frac{1}{2}(D + D^\top)$, extracts its
        strictly upper-triangular entries $i < j$, and optionally sparsifies by dropping
        pairs exceeding `max_distance`.

        Args:
            matrices: Single 2D `(N, N)` array-like, 3D `(B, N, N)` array, or sequence of
                possibly variable-sized square 2D distance matrices.
            taxon_ids: Optional 1D leaf taxon IDs (broadcast across uniform matrices) or
                per-matrix sequence or 2D array of leaf taxon IDs.
            ranks: Optional 1D or per-matrix leaf taxonomic ranks.
            max_distance: Optional non-negative distance cutoff; pairs with
                $d_{ij} > \text{max\_distance}$ are omitted from
                [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
                storage.

        Returns:
            [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch containing
            one CSR record per input matrix.

        Raises:
            ValueError: If `max_distance < 0`, any matrix is not square 2D, or metadata
                shapes do not match matrix sizes.
        """
        if max_distance is not None and float(max_distance) < 0.0:
            raise ValueError(f"max_distance must be >= 0.0, got {max_distance}.")
        mat_list: list[Types.Float64Array[int, int]]
        is_single = False
        if isinstance(matrices, np.ndarray):
            if matrices.ndim == 2:
                mat_list = [np.ascontiguousarray(matrices, dtype=np.float64)]
                is_single = True
            elif matrices.ndim == 3:
                mat_list = [np.ascontiguousarray(matrices[i], dtype=np.float64) for i in range(len(matrices))]
            else:
                raise ValueError(f"from_dense expects a 2D or 3D array, got shape {matrices.shape}.")
        elif isinstance(matrices, Sequence):
            if len(matrices) == 0:
                return cls.empty()
            first = np.asarray(matrices[0])
            if first.ndim == 1:
                mat_list = [np.ascontiguousarray(matrices, dtype=np.float64)]
                is_single = True
            else:
                mat_list = [np.ascontiguousarray(m, dtype=np.float64) for m in matrices]
        else:
            arr = np.ascontiguousarray(matrices, dtype=np.float64)
            if arr.ndim == 2:
                mat_list = [arr]
                is_single = True
            elif arr.ndim == 3:
                mat_list = [arr[i] for i in range(len(arr))]
            else:
                raise ValueError(f"from_dense expects a 2D or 3D array, got shape {arr.shape}.")

        if not mat_list:
            return cls.empty()
        sizes: list[int] = []
        for m in mat_list:
            if m.ndim != 2 or m.shape[0] != m.shape[1]:
                raise ValueError(f"Each distance matrix must be a square 2D array, got shape {m.shape}.")
            sizes.append(m.shape[0])

        tids_list = (
            [taxon_ids] if is_single else cls._split_per_matrix_meta(taxon_ids, len(mat_list), sizes, "taxon_ids")
        )
        ranks_list = [ranks] if is_single else cls._split_per_matrix_meta(ranks, len(mat_list), sizes, "ranks")

        parts: list[Self] = []
        cap = None if max_distance is None else float(max_distance)
        for m, tids, rks in zip(mat_list, tids_list, ranks_list, strict=True):
            n = m.shape[0]
            nt = cls._pack_leaf_nodes(n, taxon_ids=tids, ranks=rks)
            if n <= 1:
                parts.append(
                    cls(
                        node_types=nt,
                        node_offsets=np.array([0, n], dtype=np.uint32),
                        edge_indptr=np.zeros(n + 1, dtype=np.uint32),
                        edge_targets=Types.EMPTY_U32,
                        edge_types=Types.EMPTY_U32,
                        distances=Types.EMPTY_F64,
                    )
                )
                continue
            sym = 0.5 * (m + m.T)
            u_idx, v_idx = np.triu_indices(n, k=1)
            vals = sym[u_idx, v_idx]
            vals = np.where(np.isfinite(vals) & (vals > 0.0), vals, 0.0)
            if cap is not None:
                keep = vals <= cap
                u_idx, v_idx, vals = u_idx[keep], v_idx[keep], vals[keep]
            ip = np.cumulative_sum(np.bincount(u_idx, minlength=n), dtype=np.uint32, include_initial=True)
            et = np.full(len(u_idx), Edge.WEIGHT.encode(1), dtype=np.uint32)
            parts.append(
                cls(
                    node_types=nt,
                    node_offsets=np.array([0, n], dtype=np.uint32),
                    edge_indptr=ip,
                    edge_targets=v_idx.astype(np.uint32),
                    edge_types=et,
                    distances=np.ascontiguousarray(vals, dtype=np.float64),
                )
            )
        return cls.concat(parts)

    @classmethod
    def from_csr(
        cls,
        csr: CSRMatrix,
        *,
        node_types: Graphs.IntSeq | None = None,
        directed: bool = False,
        weight_scale: float = 1.0,
        taxon_ids: Sequence[int] | Types.UInt32Array | None = None,
        ranks: Sequence[int] | Types.UInt8Array | None = None,
    ) -> Self:
        """Build a 1-matrix [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) `DistanceMatrices` batch losslessly from a square [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Stores raw distances directly without bitfield quantization, collapsing symmetric
        `(i, j)` and `(j, i)` pairs via averaging into upper-triangular CSR form.

        Args:
            csr: Square `(N, N)` sparse distance matrix.
            node_types: Optional length-`N` pre-packed `PhyloNode` words.
            directed: Accepted for [`Graphs.from_csr`][baclib.graph.models.Graphs.from_csr]
                signature compatibility; ignored because distance matrices are symmetric.
            weight_scale: Accepted for [`Graphs.from_csr`][baclib.graph.models.Graphs.from_csr]
                signature compatibility; ignored because values are stored losslessly.
            taxon_ids: Optional length-`N` leaf taxon IDs.
            ranks: Optional length-`N` leaf taxonomic ranks.

        Returns:
            1-matrix [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch.

        Raises:
            ValueError: If `csr` is not square.
        """
        del directed, weight_scale
        if csr.n_rows != csr.n_cols:
            raise ValueError(f"DistanceMatrices.from_csr requires a square CSRMatrix, got shape {csr.shape}.")
        if (n := csr.n_rows) == 0:
            return cls.empty()
        if csr.nnz == 0:
            return cls.from_upper_coo(
                n,
                Types.EMPTY_U32,
                Types.EMPTY_U32,
                Types.EMPTY_F64,
                node_types=node_types,
                taxon_ids=taxon_ids,
                ranks=ranks,
            )
        rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(csr.indptr))
        return cls.from_upper_coo(
            n, rows, csr.indices, csr.values, node_types=node_types, taxon_ids=taxon_ids, ranks=ranks
        )

    def to_csr(
        self,
        *,
        symmetrize: bool = True,
        use_weights: bool = True,
        sum_duplicates: bool = False,
        drop_self_loops: bool = True,
        matrix_idx: int | None = None,
    ) -> CSRMatrix:
        """Export the active batch (or a single matrix `matrix_idx`) as a lossless [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Args:
            symmetrize: When `True`, mirror upper-triangular distances `(i, j)` to `(j, i)`.
            use_weights: When `True`, populate values from `self.distances`; when `False`,
                emit weight 1.0 per stored pair.
            sum_duplicates: When `True`, sum duplicate entries; when `False`, take the
                maximum.
            drop_self_loops: When `True`, omit diagonal entries `i == j`.
            matrix_idx: Optional index of a single matrix inside `self`; when `None`,
                exports the entire active batch as a block-diagonal `CSRMatrix`.

        Returns:
            Square [`CSRMatrix`][baclib.math.sparse.CSRMatrix].
        """
        if len(self) == 0 or self.total_nodes == 0:
            return CSRMatrix.empty(0, 0)
        n_s, n_e = (
            (int(self.node_offsets[0]), int(self.node_offsets[-1]))
            if matrix_idx is None
            else self._matrix_span(matrix_idx)
        )
        n = n_e - n_s
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
        if n == 0 or e_e <= e_s:
            return CSRMatrix.empty(n, n)
        ip_loc = self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)
        rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(ip_loc))
        cols = (self.edge_targets[e_s:e_e] - np.uint32(n_s)).astype(np.int32)
        vals = self.distances[e_s:e_e] if use_weights else np.ones(e_e - e_s, dtype=np.float64)
        if symmetrize:
            off = rows != cols
            rows = np.concatenate((rows, cols[off]))
            cols = np.concatenate((cols, rows[: len(vals)][off]))
            vals = np.concatenate((vals, vals[off]))
        return CSRMatrix.from_coo(
            n, n, rows, cols, vals, dup_op="sum" if sum_duplicates else "max", drop_diagonal=drop_self_loops
        )

    def to_dense(self, matrix_idx: int = 0, *, missing_distance: float = np.nan) -> Types.Float64Array[int, int]:
        """Materialize matrix `matrix_idx` as a dense symmetric `(N, N)` [NumPy](https://numpy.org/) array.

        Sets the main diagonal to 0.0 and fills structurally absent off-diagonal entries
        with `missing_distance`.

        Args:
            matrix_idx: Index of the matrix inside `self` (supports negative indexing).
            missing_distance: Fill value for unobserved off-diagonal pairs.

        Returns:
            Dense symmetric `(N, N)` distance matrix.

        Raises:
            IndexError: If `matrix_idx` is out of bounds for `self`.
        """
        n_s, n_e = self._matrix_span(matrix_idx)
        n = n_e - n_s
        mat = np.full((n, n), float(missing_distance), dtype=np.float64)
        np.fill_diagonal(mat, 0.0)
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
        if n > 0 and e_e > e_s:
            ip_loc = self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)
            rows = np.repeat(np.arange(n, dtype=np.intp), np.diff(ip_loc))
            cols = (self.edge_targets[e_s:e_e] - np.uint32(n_s)).astype(np.intp)
            d = self.distances[e_s:e_e]
            mat[rows, cols] = d
            mat[cols, rows] = d
        return mat
