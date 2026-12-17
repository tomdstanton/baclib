r"""Phylogenetic distance-matrix tree inference (`UPGMA`, `NeighborJoining`) and tree comparison (`RobinsonFoulds`).

This module provides Rayon-parallelized [`Tool`][baclib.pipeline.Tool] engines that
reconstruct bacterial core-genome, k-mer-sketch, or gene-family phylogenies from
[`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] and quantify topological
concordance across [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batches:

- **[`UPGMA`][baclib.phylo.inference.UPGMA]**: Unweighted Pair Group Method with
  Arithmetic Mean (Sokal & Michener, 1958) constructing molecular-clock ultrametric trees
  in $O(N^2)$ time per matrix.
- **[`NeighborJoining`][baclib.phylo.inference.NeighborJoining]**: Saitou–Nei
  Neighbor-Joining (Saitou & Nei, 1987) reconstructing additive evolutionary trees under
  unequal branch rates via the $Q$-criterion
  $Q_{ij} = (n - 2) d_{ij} - \sum_k d_{ik} - \sum_k d_{jk}$ in $O(N^3)$ time per matrix,
  with optional automatic midpoint rerooting.
- **[`RobinsonFoulds`][baclib.phylo.inference.RobinsonFoulds]**: $O(N)$ postorder
  128-bit SplitMix64 Zobrist clade-bipartition hashing (Robinson & Foulds, 1981;
  Pattengale et al., 2007) computing rooted or unrooted symmetric split differences
  $d_{\text{RF}}(T_1, T_2) = |B(T_1) \triangle B(T_2)|$ across gene-tree forests and
  bootstrap replicates.

Examples:
    ```python
    import numpy as np
    from baclib.phylo.inference import NeighborJoining, RobinsonFoulds, UPGMA
    from baclib.phylo.models import DistanceMatrices, PhyloTrees

    # Exact ultrametric 4-taxon distance matrix (e.g., 4 bacterial strains)
    d = np.array(
        [
            [0.0, 0.2, 0.6, 0.6],
            [0.2, 0.0, 0.6, 0.6],
            [0.6, 0.6, 0.0, 0.4],
            [0.6, 0.6, 0.4, 0.0],
        ]
    )
    dm = DistanceMatrices.from_dense(d, taxon_ids=[1, 2, 3, 4])
    t_upgma = UPGMA()(dm)
    t_nj = NeighborJoining()(dm)
    assert np.allclose(t_nj.patristic_distances(tips_only=True), d, atol=1e-2)

    rf = RobinsonFoulds(unrooted=True).pair_distance(t_upgma[0], t_nj[0])
    assert rf == 0.0
    ```
"""

from abc import ABC, abstractmethod
from typing import ClassVar

from baclib._native.phylo import NativePhylo
from baclib.phylo.models import DistanceMatrices, PhyloTree, PhyloTrees
from baclib.pipeline import Tool


class TreeInferrer(Tool[DistanceMatrices, PhyloTrees], ABC):
    r"""Abstract Rayon-batched distance-matrix phylogenetic inference engine producing [`PhyloTrees`][baclib.phylo.models.PhyloTrees].

    Subclasses consume a [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch
    (dense or sparse upper-triangular `float64` pairwise distances) and reconstruct one
    [`PhyloTree`][baclib.phylo.models.PhyloTree] per matrix in parallel, preserving leaf
    `taxon_ids` and `ranks`.

    Attributes:
        missing_distance: Optional non-negative fallback distance imputed for structurally
            absent off-diagonal pairs in sparse distance matrices. When `None`, missing
            pairs default to the maximum observed finite distance in that matrix (or `0.0`
            if none exist).
    """

    streamable: ClassVar[bool] = True

    missing_distance: float | None = None

    def __post_init__(self) -> None:
        if self.missing_distance is not None and float(self.missing_distance) < 0.0:
            raise ValueError(f"missing_distance must be >= 0.0, got {self.missing_distance}.")

    @abstractmethod
    def __call__(self, distances: DistanceMatrices, /) -> PhyloTrees:
        r"""Reconstruct one phylogenetic tree per distance matrix in `distances`.

        Args:
            distances: Input [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices]
                batch.

        Returns:
            [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch of length
            `len(distances)`.
        """
        ...


class UPGMA(TreeInferrer):
    r"""Unweighted Pair Group Method with Arithmetic Mean (UPGMA) ultrametric tree inference engine.

    Performs agglomerative average-linkage hierarchical clustering (Sokal & Michener,
    1958) on each $N \times N$ distance matrix in $O(N^2)$ time per matrix. At each merge
    of the closest clusters $(C_a, C_b)$, creates a parent node $u$ at ultrametric height
    $h(u) = \max\!\left(\frac{1}{2} d(C_a, C_b),\, h(a),\, h(b)\right)$ with branch
    lengths $\ell(c) = h(u) - h(c)$ and updates inter-cluster distances by size-weighted
    arithmetic mean:

    $$d(C_a \cup C_b, C_k) = \frac{|C_a|\, d(C_a, C_k) + |C_b|\, d(C_b, C_k)}{|C_a| + |C_b|}.$$

    Well suited for rapid ultrametric clustering of Mash/ANI genome distances and
    whole-genome MLST allelic profiles when evolutionary rates are approximately
    clock-like.

    References:
        Sokal, R. R., & Michener, C. D. (1958). A statistical method for evaluating
        systematic relationships. *University of Kansas Science Bulletin*, 38(22),
        1409–1438.

    Examples:
        ```python
        import numpy as np
        from baclib.phylo.inference import UPGMA
        from baclib.phylo.models import DistanceMatrices

        d = np.array([[0.0, 0.2, 0.8], [0.2, 0.0, 0.8], [0.8, 0.8, 0.0]])
        trees = UPGMA()(DistanceMatrices.from_dense(d, taxon_ids=[1, 2, 3]))
        assert len(trees) == 1 and trees.total_nodes == 5
        assert np.allclose(trees.patristic_distances(tips_only=True), d, atol=1e-2)
        ```
    """

    def __call__(self, distances: DistanceMatrices, /) -> PhyloTrees:
        r"""Reconstruct ultrametric [`PhyloTrees`][baclib.phylo.models.PhyloTrees] from `distances` via Rayon-batched UPGMA.

        Processes every matrix in `distances` concurrently across Rayon threads,
        imputing any unobserved sparse pairs using `self.missing_distance` and packing the
        resulting $2N - 1$ node binary trees into one CSR batch.

        Args:
            distances: Input [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices]
                batch.

        Returns:
            [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch containing one rooted
            ultrametric tree per matrix (or `PhyloTrees.empty()` if `distances` is empty).

        Examples:
            ```python
            import numpy as np
            from baclib.phylo.inference import UPGMA
            from baclib.phylo.models import DistanceMatrices

            dm = DistanceMatrices.from_dense([[0.0, 0.4], [0.4, 0.0]], taxon_ids=[10, 20])
            t = UPGMA()(dm)
            assert len(t) == 1 and np.allclose(t.patristic_distances(tips_only=True)[0, 1], 0.4, atol=1e-2)
            ```
        """
        if len(distances) == 0:
            return PhyloTrees.empty()
        no, nt, ip, tg, et = NativePhylo.upgma(
            distances.node_offsets,
            distances.node_types,
            distances.edge_indptr,
            distances.edge_targets,
            distances.distances,
            missing_distance=self.missing_distance,
        )
        return PhyloTrees(node_types=nt, node_offsets=no, edge_indptr=ip, edge_targets=tg, edge_types=et)


class NeighborJoining(TreeInferrer):
    r"""Saitou–Nei Neighbor-Joining additive phylogenetic tree inference engine.

    Reconstructs additive evolutionary trees under heterogeneous substitution rates
    (Saitou & Nei, 1987) in $O(N^3)$ time per $N \times N$ matrix. At each step with $n$
    active taxa and net divergences $r_i = \sum_{k \neq i} d_{ik}$, selects the pair
    $(i, j)$ minimizing the $Q$-criterion:

    $$Q_{ij} = (n - 2)\, d_{ij} - r_i - r_j,$$

    joins them under a new ancestor $u$ with non-negative clamped branch lengths and
    updated additive distances:

    $$\ell_i = \max\!\left(0,\; \frac{1}{2} d_{ij} + \frac{r_i - r_j}{2(n - 2)}\right), \quad \ell_j = \max(0,\, d_{ij} - \ell_i), \quad d_{uk} = \max\!\left(0,\; \frac{1}{2}(d_{ik} + d_{jk} - d_{ij})\right).$$

    When `root_midpoint=True` (default), each inferred tree is automatically midpoint-rooted
    along its longest patristic diameter. Ideal for core-genome SNP and aligned-gene
    phylogenies where branch lengths vary across bacterial clades.

    Attributes:
        root_midpoint: When `True`, midpoint-root every reconstructed tree with more than
            2 vertices; when `False`, retain the arbitrary final-join root.

    References:
        Saitou, N., & Nei, M. (1987). The neighbor-joining method: a new method for
        reconstructing phylogenetic trees. *Molecular Biology and Evolution*, 4(4),
        406–425.

    Examples:
        ```python
        import numpy as np
        from baclib.phylo.inference import NeighborJoining
        from baclib.phylo.models import DistanceMatrices

        # Non-ultrametric additive 4-taxon tree with unequal tip branch lengths
        d = np.array(
            [
                [0.0, 0.3, 0.7, 0.9],
                [0.3, 0.0, 0.8, 1.0],
                [0.7, 0.8, 0.0, 0.6],
                [0.9, 1.0, 0.6, 0.0],
            ]
        )
        trees = NeighborJoining(root_midpoint=True)(DistanceMatrices.from_dense(d, taxon_ids=[1, 2, 3, 4]))
        assert np.allclose(trees.patristic_distances(tips_only=True), d, atol=1e-2)
        ```
    """

    root_midpoint: bool = True

    def __call__(self, distances: DistanceMatrices, /) -> PhyloTrees:
        r"""Reconstruct additive [`PhyloTrees`][baclib.phylo.models.PhyloTrees] from `distances` via Rayon-batched Neighbor-Joining.

        Reconstructs one additive tree per matrix in `distances` concurrently in Rust,
        imputing missing sparse pairs from `self.missing_distance` and applying midpoint
        rerooting when `self.root_midpoint=True`.

        Args:
            distances: Input [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices]
                batch.

        Returns:
            [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch containing one additive
            tree per input matrix (or `PhyloTrees.empty()` if `distances` is empty).

        Examples:
            ```python
            import numpy as np
            from baclib.phylo.inference import NeighborJoining
            from baclib.phylo.models import DistanceMatrices

            d = np.array([[0.0, 0.2, 0.5], [0.2, 0.0, 0.5], [0.5, 0.5, 0.0]])
            t = NeighborJoining()(DistanceMatrices.from_dense(d, taxon_ids=[1, 2, 3]))
            assert len(t) == 1 and np.allclose(t.patristic_distances(tips_only=True), d, atol=1e-2)
            ```
        """
        if len(distances) == 0:
            return PhyloTrees.empty()
        no, nt, ip, tg, et = NativePhylo.neighbor_joining(
            distances.node_offsets,
            distances.node_types,
            distances.edge_indptr,
            distances.edge_targets,
            distances.distances,
            root_midpoint=bool(self.root_midpoint),
            missing_distance=self.missing_distance,
        )
        return PhyloTrees(node_types=nt, node_offsets=no, edge_indptr=ip, edge_targets=tg, edge_types=et)


class RobinsonFoulds(Tool[PhyloTrees, DistanceMatrices]):
    r"""$O(N)$ 128-bit Zobrist-hashed Robinson–Foulds tree distance engine over [`PhyloTrees`][baclib.phylo.models.PhyloTrees].

    Computes the symmetric clade-bipartition difference between phylogenetic trees
    restricted to their shared leaf `taxon_ids` (Robinson & Foulds, 1981). Each shared
    leaf `taxon_id` is assigned an independent 128-bit SplitMix64 Zobrist fingerprint, and
    every internal clade's bipartition hash is accumulated in a single $O(N)$ postorder
    XOR sweep (Pattengale et al., 2007), comparing sorted split sets in linear time without
    materializing bitsets:

    $$d_{\text{RF}}(T_1, T_2) = |B(T_1) \triangle B(T_2)| = |B(T_1)| + |B(T_2)| - 2\,|B(T_1) \cap B(T_2)|.$$

    When `normalize=True`, divides by the total number of non-trivial splits
    $|B(T_1)| + |B(T_2)|$ so $d_{\text{RF}}^{\text{norm}} \in [0, 1]$. Useful for
    quantifying gene-tree vs. species-tree discordance (horizontal gene transfer or
    recombination across loci such as `dnaA`, `recA`, and `wzy`) and comparing bootstrap
    tree replicates.

    Attributes:
        normalize: When `True`, normalize symmetric differences to $[0, 1]$ by dividing by
            $|B(T_1)| + |B(T_2)|$ (`0.0` when neither tree has non-trivial splits).
        unrooted: When `True`, canonicalize each split against its complement
            $h \mapsto \min(h,\, h_{\text{all}} \oplus h)$ so distance depends solely on
            unrooted bipartitions; when `False`, compare rooted clades.

    References:
        Robinson, D. F., & Foulds, L. R. (1981). Comparison of phylogenetic trees.
        *Mathematical Biosciences*, 53(1–2), 131–147.

        Pattengale, N. D., Gottlieb, E. J., & Moret, B. M. E. (2007). Efficiently
        computing the Robinson–Foulds metric. *Journal of Computational Biology*, 14(6),
        724–735.

    Examples:
        ```python
        from baclib.phylo.inference import RobinsonFoulds
        from baclib.phylo.models import PhyloTrees

        # Two rooted 4-leaf trees differing by one clade split: ((1,2),(3,4)) vs ((1,3),(2,4))
        t1 = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 2, 3, 4])
        t2 = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 3, 2, 4])
        forest = PhyloTrees.concat([t1, t2])
        dm = RobinsonFoulds(normalize=True)(forest)
        assert dm.to_dense(0)[0, 1] == 1.0
        ```
    """

    streamable: ClassVar[bool] = False

    normalize: bool = False
    unrooted: bool = False

    def pair_distance(self, tree_a: PhyloTree, tree_b: PhyloTree) -> float:
        r"""Compute the scalar Robinson–Foulds distance between `tree_a` and `tree_b`.

        Restricts both trees automatically to their shared leaf `taxon_ids` and evaluates
        rooted or unrooted clade symmetric difference in $O(N \log N)$ time.

        Args:
            tree_a: First [`PhyloTree`][baclib.phylo.models.PhyloTree] cursor.
            tree_b: Second [`PhyloTree`][baclib.phylo.models.PhyloTree] cursor.

        Returns:
            Non-negative `float` Robinson–Foulds distance (in `[0.0, 1.0]` when
            `self.normalize=True`).
        """
        bx, by = tree_a.to_batch(), tree_b.to_batch()
        mat = NativePhylo.robinson_foulds(
            bx.node_types,
            bx.node_offsets,
            bx.edge_indptr,
            bx.edge_targets,
            bx.edge_types,
            by.node_types,
            by.node_offsets,
            by.edge_indptr,
            by.edge_targets,
            by.edge_types,
            normalize=bool(self.normalize),
            unrooted=bool(self.unrooted),
        )
        return float(mat[0, 0])

    def __call__(self, trees: PhyloTrees, /) -> DistanceMatrices:
        r"""Compute the all-pairs Robinson–Foulds [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch across `trees`.

        Evaluates all $\binom{M}{2}$ pairwise Robinson–Foulds distances among $M$ trees
        in `trees` concurrently across Rayon threads using 128-bit Zobrist split hashes.

        Args:
            trees: Input [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch of $M$ trees.

        Returns:
            1-matrix [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch
            encoding the symmetric `(M, M)` Robinson–Foulds distance matrix (or
            `DistanceMatrices.empty()` when `trees` is empty).

        Examples:
            ```python
            import numpy as np
            from baclib.phylo.inference import RobinsonFoulds
            from baclib.phylo.models import PhyloTrees

            t1 = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 2, 3, 4])
            t2 = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 2, 3, 4])
            mat = RobinsonFoulds()(PhyloTrees.concat([t1, t2])).to_dense(0)
            assert np.allclose(mat, [[0.0, 0.0], [0.0, 0.0]])
            ```
        """
        if len(trees) == 0:
            return DistanceMatrices.empty()
        rf_mat = NativePhylo.robinson_foulds(
            trees.node_types,
            trees.node_offsets,
            trees.edge_indptr,
            trees.edge_targets,
            trees.edge_types,
            None,
            None,
            None,
            None,
            None,
            normalize=bool(self.normalize),
            unrooted=bool(self.unrooted),
        )
        return DistanceMatrices.from_dense(rf_mat)
