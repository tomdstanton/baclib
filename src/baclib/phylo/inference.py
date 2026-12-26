r"""Phylogenetic distance-matrix tree inference (`UPGMA`, `NeighborJoining`) and tree comparison (`RobinsonFoulds`).

Provides [Rayon](https://github.com/rayon-rs/rayon)-parallelized [`Tool`][baclib.pipeline.Tool]
engines that reconstruct phylogenies from [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices]
and measure topological concordance across [`PhyloTrees`][baclib.phylo.models.PhyloTrees]:

- **[`UPGMA`][baclib.phylo.inference.UPGMA]**: [UPGMA](https://en.wikipedia.org/wiki/UPGMA)
  (Sokal & Michener, 1958) constructing molecular-clock ultrametric trees in $O(N^2)$ time
  per matrix.
- **[`NeighborJoining`][baclib.phylo.inference.NeighborJoining]**: Saitou-Nei
  [Neighbor joining](https://en.wikipedia.org/wiki/Neighbor_joining) (Saitou & Nei, 1987)
  reconstructing additive evolutionary trees under unequal branch rates in $O(N^3)$ time
  per matrix, with optional midpoint rerooting.
- **[`RobinsonFoulds`][baclib.phylo.inference.RobinsonFoulds]**: $O(N)$ postorder 128-bit
  SplitMix64 [Zobrist](https://en.wikipedia.org/wiki/Zobrist_hashing) clade-bipartition
  hashing for the [Robinson-Foulds metric](https://en.wikipedia.org/wiki/Robinson%E2%80%93Foulds_metric)
  (Robinson & Foulds, 1981; Pattengale et al., 2007), computing rooted or unrooted
  symmetric split differences $|B(T_1) \triangle B(T_2)|$ across gene-tree forests and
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
from typing import Any, ClassVar

from baclib._native.phylo import NativePhylo
from baclib.math.resampling import Resampler
from baclib.phylo.models import DistanceMatrices, PhyloTree, PhyloTrees
from baclib.pipeline import Pipeline, Tool
from baclib.struct import Batch


class TreeInferrer(Tool[DistanceMatrices, PhyloTrees], ABC):
    """Abstract [Rayon](https://github.com/rayon-rs/rayon)-batched distance-matrix phylogenetic inference engine producing [`PhyloTrees`][baclib.phylo.models.PhyloTrees].

    Subclasses consume a [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch
    (dense or sparse upper-triangular pairwise distances) and reconstruct one
    [`PhyloTree`][baclib.phylo.models.PhyloTree] per matrix in parallel, preserving leaf
    `taxon_ids` and `ranks`.

    Attributes:
        missing_distance: Optional non-negative fallback distance imputed for structurally
            absent off-diagonal pairs in sparse distance matrices. When `None`, missing
            pairs use the maximum observed finite distance in that matrix (or 0.0 if none
            exist).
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
    r"""[UPGMA](https://en.wikipedia.org/wiki/UPGMA) ultrametric phylogenetic tree inference engine.

    Performs agglomerative average-linkage hierarchical clustering (Sokal & Michener,
    1958) on each $N \times N$ distance matrix in $O(N^2)$ time per matrix, merging the
    closest cluster pair $(C_a, C_b)$ at ultrametric height
    $\max(\frac{1}{2} d(C_a, C_b), h(a), h(b))$ and updating inter-cluster distances by
    cluster-size-weighted arithmetic mean.

    References:
        - Sokal, R. R., & Michener, C. D. (1958). A statistical method for evaluating
          systematic relationships. *University of Kansas Science Bulletin*, 38(22),
          1409-1438.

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
        r"""Reconstruct ultrametric [`PhyloTrees`][baclib.phylo.models.PhyloTrees] from `distances` via [Rayon](https://github.com/rayon-rs/rayon)-batched [UPGMA](https://en.wikipedia.org/wiki/UPGMA).

        Processes every matrix in `distances` concurrently across Rayon threads, imputing
        unobserved sparse pairs using `self.missing_distance` and packing the resulting
        $2N - 1$ node binary trees into one
        [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
        batch.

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
    r"""Saitou-Nei [Neighbor joining](https://en.wikipedia.org/wiki/Neighbor_joining) additive phylogenetic tree inference engine.

    Reconstructs additive evolutionary trees under heterogeneous substitution rates
    (Saitou & Nei, 1987) in $O(N^3)$ time per $N \times N$ matrix, iteratively joining the
    active pair minimizing the Saitou-Nei $Q$-criterion with non-negative clamped branch
    lengths. When `root_midpoint=True`, each inferred tree is midpoint-rooted along its
    longest patristic diameter.

    Attributes:
        root_midpoint: When `True`, midpoint-root every reconstructed tree with more than
            2 vertices; when `False`, retain the arbitrary final-join root.

    References:
        - Saitou, N., & Nei, M. (1987). The neighbor-joining method: a new method for
          reconstructing phylogenetic trees. *Molecular Biology and Evolution*, 4(4),
          406-425.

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
        """Reconstruct additive [`PhyloTrees`][baclib.phylo.models.PhyloTrees] from `distances` via [Rayon](https://github.com/rayon-rs/rayon)-batched [Neighbor joining](https://en.wikipedia.org/wiki/Neighbor_joining).

        Reconstructs one additive tree per matrix in `distances` concurrently in
        [Rust](https://www.rust-lang.org/), imputing missing sparse pairs from
        `self.missing_distance` and applying midpoint rerooting when
        `self.root_midpoint=True`.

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
    r"""$O(N)$ 128-bit [Zobrist](https://en.wikipedia.org/wiki/Zobrist_hashing)-hashed [Robinson-Foulds metric](https://en.wikipedia.org/wiki/Robinson%E2%80%93Foulds_metric) engine over [`PhyloTrees`][baclib.phylo.models.PhyloTrees].

    Computes the symmetric clade-bipartition difference $|B(T_1) \triangle B(T_2)|$
    between phylogenetic trees restricted to their shared leaf `taxon_ids` (Robinson &
    Foulds, 1981). Each shared leaf `taxon_id` receives a 128-bit SplitMix64 Zobrist
    fingerprint, and internal clade hashes are accumulated in a single $O(N)$ postorder
    XOR sweep (Pattengale et al., 2007) without materializing bitsets. Useful for
    measuring gene-tree versus species-tree discordance (across loci such as dnaA, recA,
    and wzy) and comparing bootstrap replicates.

    Attributes:
        normalize: When `True`, normalize symmetric differences to $[0, 1]$ by dividing by
            $|B(T_1)| + |B(T_2)|$ (0.0 when neither tree has non-trivial splits).
        unrooted: When `True`, canonicalize each split against its complement
            $h \mapsto \min(h,\, h_{\text{all}} \oplus h)$ so distance depends solely on
            unrooted bipartitions; when `False`, compare rooted clades.

    References:
        - Robinson, D. F., & Foulds, L. R. (1981). Comparison of phylogenetic trees.
          *Mathematical Biosciences*, 53(1-2), 131-147.
        - Pattengale, N. D., Gottlieb, E. J., & Moret, B. M. E. (2007). Efficiently
          computing the Robinson-Foulds metric. *Journal of Computational Biology*, 14(6),
          724-735.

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
        r"""Compute the scalar [Robinson-Foulds](https://en.wikipedia.org/wiki/Robinson%E2%80%93Foulds_metric) distance between `tree_a` and `tree_b`.

        Restricts both trees automatically to their shared leaf `taxon_ids` and evaluates
        rooted or unrooted clade symmetric difference in $O(N \log N)$ time.

        Args:
            tree_a: First [`PhyloTree`][baclib.phylo.models.PhyloTree] cursor.
            tree_b: Second [`PhyloTree`][baclib.phylo.models.PhyloTree] cursor.

        Returns:
            Non-negative Robinson-Foulds distance (in $[0, 1]$ when `self.normalize=True`).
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
        r"""Compute the all-pairs [Robinson-Foulds](https://en.wikipedia.org/wiki/Robinson%E2%80%93Foulds_metric) [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch across `trees`.

        Evaluates all $\binom{M}{2}$ pairwise Robinson-Foulds distances among $M$ trees
        in `trees` concurrently across [Rayon](https://github.com/rayon-rs/rayon) threads
        using 128-bit [Zobrist](https://en.wikipedia.org/wiki/Zobrist_hashing) split hashes.

        Args:
            trees: Input [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch of $M$ trees.

        Returns:
            1-matrix [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch
            encoding the symmetric `(M, M)` Robinson-Foulds distance matrix (or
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


class SupportAnnotator(Tool[tuple[PhyloTrees, PhyloTrees], PhyloTrees]):
    r"""Zobrist split-frequency clade support annotator stamping 0 to 100 supports onto [`PhyloTrees`][baclib.phylo.models.PhyloTrees].

    Evaluates every non-trivial internal clade or unrooted bipartition of each reference tree
    against a batch of replicate trees (such as bootstrap, jackknife, or multi-locus gene trees)
    using 128-bit SplitMix64 [Zobrist](https://en.wikipedia.org/wiki/Zobrist_hashing) split hashes
    in [Rust](https://www.rust-lang.org/), writing rounded percentage frequencies (0 to 100) into
    [`PhyloNode.SUPPORT`][baclib.phylo.models.PhyloNode] while leaving leaves, roots, and trivial
    terminal edges unannotated.

    Attributes:
        unrooted: When `True`, match unrooted bipartitions invariant to root placement; when
            `False`, match rooted clades strictly.

    Examples:
        Project split frequencies from 4 replicate trees onto a reference quartet:

        ```python
        from baclib.phylo.inference import SupportAnnotator
        from baclib.phylo.models import PhyloTrees

        ref = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 2, 3, 4])
        alt = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 3, 2, 4])
        reps = PhyloTrees.concat([ref, ref, ref, alt])
        annotated = SupportAnnotator(unrooted=True)(ref, reps)
        assert annotated.supports.tolist()[1:3] == [75, 75]
        ```
    """

    streamable: ClassVar[bool] = False

    unrooted: bool = True

    def __call__(self, trees: PhyloTrees, replicates: PhyloTrees, /) -> PhyloTrees:
        r"""Stamp rounded 0 to 100 clade support values from `replicates` onto `trees`.

        Args:
            trees: Reference [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch to annotate.
            replicates: Replicate or gene-tree [`PhyloTrees`][baclib.phylo.models.PhyloTrees]
                batch providing split counts.

        Returns:
            New [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch sharing topology and branch
            lengths with `trees` and updated `PhyloNode.SUPPORT` fields.
        """
        if len(trees) == 0 or len(replicates) == 0:
            return trees
        new_nt = NativePhylo.annotate_supports(
            trees.node_types,
            trees.node_offsets,
            trees.edge_indptr,
            trees.edge_targets,
            trees.edge_types,
            replicates.node_types,
            replicates.node_offsets,
            replicates.edge_indptr,
            replicates.edge_targets,
            replicates.edge_types,
            unrooted=bool(self.unrooted),
        )
        return trees.replace(node_types=new_nt)


class PhyloSupport[In = Any](Pipeline[In, PhyloTrees]):
    r"""Composable phylogenetic confidence [`Pipeline`][baclib.pipeline.Pipeline] pairing tree inference with resampling support projection.

    Infers a primary phylogeny via `estimator`, generates replicate phylogenies via `resampler`
    (automatically binding `estimator` onto `resampler` when `resampler.estimator` is `None`),
    and projects replicate split support frequencies (0 to 100) onto the primary tree via
    [`SupportAnnotator`][baclib.phylo.inference.SupportAnnotator]. Supports both
    [Mashtree](https://github.com/lskatz/mashtree)-style 50% hash jackknifing and multi-seed
    bootstrapping as declarative `.bacz`-serializable pipelines.

    Attributes:
        estimator: Unary [`Tool`][baclib.pipeline.Tool] or [`Pipeline`][baclib.pipeline.Pipeline]
            producing [`PhyloTrees`][baclib.phylo.models.PhyloTrees].
        resampler: [`Bootstrap`][baclib.math.resampling.Bootstrap] or
            [`Jackknife`][baclib.math.resampling.Jackknife] resampler controlling replicate axis,
            count, and seed.
        unrooted: When `True`, project unrooted bipartition frequencies; when `False`, project
            rooted clade frequencies.

    Examples:
        Run a Mashtree-style 50% hash jackknife pipeline from sequences to a support-annotated tree:

        ```python
        from baclib.math.resampling import Jackknife
        from baclib.phylo.inference import NeighborJoining, PhyloSupport
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.sketches import MinHashSketcher, SketchDistancer
        from baclib.seq.models import Seqs

        a0 = Seqs.random(Alphabet.DNA, n_seqs=1, length=2500, rng=1)[0].seq.tobytes()
        b0 = Seqs.random(Alphabet.DNA, n_seqs=1, length=2500, rng=2)[0].seq.tobytes()
        a1 = bytearray(a0)
        b1 = bytearray(b0)
        for p in range(0, 2500, 100):
            a1[p] = ord("C") if a1[p] != ord("C") else ord("G")
            b1[p] = ord("A") if b1[p] != ord("A") else ord("T")
        seqs = Seqs.from_parts([b"a0", b"a1", b"b0", b"b1"], [a0, bytes(a1), b0, bytes(b1)])

        pipe = MinHashSketcher(k=15, num_hashes=200) | PhyloSupport(
            estimator=SketchDistancer(k=15) | NeighborJoining(),
            resampler=Jackknife(axis="elements", fraction=0.5, n_replicates=10, seed=7),
        )
        tree = pipe(seqs)
        assert len(tree) == 1 and int(tree.supports[tree.supports < 127].max()) == 100
        ```
    """

    _IS_DYNAMIC_WRAPPER: ClassVar[bool] = True
    streamable: ClassVar[bool] = False

    estimator: Tool[Any, PhyloTrees]
    resampler: Resampler[Any, Any]
    unrooted: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.estimator, Tool):
            raise TypeError(f"PhyloSupport.estimator must be a Tool instance, got {type(self.estimator).__name__}.")
        if not self.estimator.unary_input_types:
            raise TypeError(f"PhyloSupport.estimator {type(self.estimator).__name__} must accept a unary Batch input.")
        if not issubclass(self.estimator.out_type, PhyloTrees):
            raise TypeError(f"PhyloSupport.estimator must output PhyloTrees, got {self.estimator.out_type.__name__}.")
        if not isinstance(self.resampler, Resampler):
            raise TypeError(
                f"PhyloSupport.resampler must be a Resampler instance, got {type(self.resampler).__name__}."
            )
        if self.resampler.estimator is None:
            object.__setattr__(self, "resampler", self.resampler.replace(estimator=self.estimator))
        elif not issubclass(self.resampler.out_type, PhyloTrees):
            raise TypeError(
                f"PhyloSupport.resampler.estimator must output PhyloTrees, got {self.resampler.out_type.__name__}."
            )

    @property
    def tools(self) -> tuple[Tool[Any, Any], ...]:
        r"""Constituent primary `estimator` and bound `resampler` tools."""
        return (self.estimator, self.resampler)

    @property
    def in_type(self) -> Any:
        r"""Runtime input `Batch` type specification forwarded from `self.estimator`."""
        return self.estimator.in_type

    @property
    def unary_input_types(self) -> tuple[type[Batch[Any]], ...]:
        r"""Concrete unary `Batch` subclasses forwarded from `self.estimator`."""
        return self.estimator.unary_input_types

    @property
    def out_type(self) -> type[Batch[Any]]:
        r"""Always [`PhyloTrees`][baclib.phylo.models.PhyloTrees]."""
        return PhyloTrees

    def __call__(self, batch: In, /) -> PhyloTrees:
        r"""Infer primary trees from `batch` and stamp replicate clade supports in 0 to 100.

        Args:
            batch: Input `Batch` matching `self.in_type`.

        Returns:
            Primary [`PhyloTrees`][baclib.phylo.models.PhyloTrees] annotated with replicate
            clade support frequencies.
        """
        ref = self.estimator(batch)
        if len(ref) == 0:
            return ref
        reps = self.resampler(batch)
        return SupportAnnotator(unrooted=self.unrooted)(ref, reps)
