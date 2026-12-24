r"""Oriented graph walk containers (`Walk`, `Walks`) and pure graph-theoretic walk-cover engines (`GraphWalker`).

This module provides `baclib`'s domain-agnostic representation for oriented walks across any
[`Graphs`][baclib.graph.models.Graphs] batch ([`Walks`][baclib.graph.walks.Walks] and its
zero-copy scalar cursor [`Walk`][baclib.graph.walks.Walk]), together with four Rust-backed
[`Tool`][baclib.pipeline.Tool] engines sharing the abstract base class
[`GraphWalker`][baclib.graph.walks.GraphWalker]:

- **[`NonBranchingWalker`][baclib.graph.walks.NonBranchingWalker]**: partitions all vertices
  into maximal 1-to-1 non-branching walks ($d^+(u) = d^-(v) = 1$) and isolated pure cycles.
  In sequence assembly graphs, spelling these walks yields unitigs; in synteny graphs, it
  compacts collinear gene chains.
- **[`SafeWalker`][baclib.graph.walks.SafeWalker]**: computes maximal walk-safe walks
  (Tomescu & Medvedev, 2017; Cairo et al., 2019) guaranteed to appear as contiguous subwalks
  of every covering tour of each strongly connected component, using macro-arc compaction and
  an exact KMP forbidden-subwalk SCC oracle with optional virtual source-sink tip closure.
  Spelling safe walks on assembly graphs yields omnitigs.
- **[`EulerianWalker`][baclib.graph.walks.EulerianWalker]**: decomposes a graph into the
  minimum number of disjoint trails via degree-balancing and Hierholzer's algorithm
  ($K = \sum_v \max(d^+(v) - d^-(v), 0)$ open walks per imbalanced component, or one closed
  Eulerian tour when balanced). Spelling node-covering Eulerian walks on de Bruijn graphs
  yields eulertigs.
- **[`PostmanWalker`][baclib.graph.walks.PostmanWalker]**: solves the Open / Multiple Chinese
  Postman walk-cover problem via bounded generation-stamped Dijkstra shortest-path matching
  between degree-imbalanced poles followed by Hierholzer decomposition, repeating short
  paths whenever their traversal cost is strictly below `break_cost`. Spelling node-covering
  Postman walks weighted by unique contig lengths yields matchtigs.

All four walkers operate uniformly over standard directed [`Graphs`][baclib.graph.models.Graphs]
($V$ states, strand `+1`) as well as bidirected [`Assemblies`][baclib.seq.assembly.Assemblies]
and [`Genomes`][baclib.seq.genome.Genomes] ($2V$ skew-symmetric oriented poles with automatic
reverse-complement twin deduplication), emit 0-based graph-local vertex indices, and support
chunked streaming (`.stream()` / `.to_store()`) via `_input_index_fields = ("graph_indices",)`.

References:
    - Hierholzer, C., & Wiener, C. (1873). Ueber die Moeglichkeit, einen Linienzug ohne
      Wiederholung und ohne Unterbrechung zu umfahren. *Mathematische Annalen*, 6(1), 30-32.
    - Edmonds, J., & Johnson, E. L. (1973). Matching, Euler tours and the Chinese postman.
      *Mathematical Programming*, 5(1), 88-124.
    - Tomescu, A. I., & Medvedev, P. (2017). Safe and complete contig assembly through
      omnitigs. *Journal of Computational Biology*, 24(6), 590-602.
    - Cairo, M., Medvedev, P., Acosta, N. O., Rizzi, R., & Tomescu, A. I. (2019). An optimal
      $O(nm)$ algorithm for enumerating all walk-safe walks in graphs. *ACM Transactions on
      Algorithms*.
    - Schmidt, S., & Alanko, J. N. (2022). Eulertigs: minimum plain text representation of
      k-mer sets without repetitions in linear time. *WABI 2022*.
    - Schmidt, S., Khan, S., Alanko, J., Pibiri, G. E., & Tomescu, A. I. (2023). Matchtigs:
      minimum plain text representation of k-mer sets. *Genome Research*, 33(3), 406-416.

Examples:
    ```python
    from baclib.graph.models import Graphs
    from baclib.graph.walks import EulerianWalker, NonBranchingWalker, PostmanWalker, SafeWalker

    # Figure-8 Eulerian graph (0 -> 1 -> 0 -> 2 -> 0)
    g = Graphs.from_coo(3, [0, 1, 0, 2], [1, 0, 2, 0], directed=True)
    tour = EulerianWalker()(g)
    assert len(tour) == 1 and bool(tour.is_circular[0]) is True and len(tour[0]) == 4

    # Linear chain compacted into one walk
    chain = Graphs.from_coo(4, [0, 1, 2], [1, 2, 3], directed=True)
    nb = NonBranchingWalker()(chain)
    assert len(nb) == 1 and nb[0].nodes.tolist() == [0, 1, 2, 3]
    ```
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Literal

import numpy as np

from baclib._native.graph import NativeGraph
from baclib.graph.models import Graphs
from baclib.hashing import KeyedBase
from baclib.pipeline import Tool
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


# Walk Containers ------------------------------------------------------------------------------------------------------
class Walk(View["Walks"]):
    r"""Zero-copy scalar cursor over one oriented graph walk in [`Walks`][baclib.graph.walks.Walks].

    Stores a sequence of 0-based graph-local vertex indices and step orientations (`+1` forward,
    `-1` reverse) together with owning graph index and circularity metadata.

    Attributes:
        id: ASCII walk identifier bytes.
        graph_index: 0-based index of the owning graph within the source [`Graphs`][baclib.graph.models.Graphs] batch.
        is_circular: Whether this walk closes back from its final vertex to its initial vertex
            without duplicating the starting vertex in `nodes`.
    """

    __slots__ = ()
    _batch: Walks
    id: Column[bytes] = Column("ids", bytes)
    graph_index: Column[int] = Column("graph_indices", int)
    is_circular: Column[bool] = Column("is_circular", bool)

    def __init__(
        self,
        id: bytes,
        nodes: Types.Int32Array | Sequence[int],
        strands: Types.Int8Array | Sequence[int] | None = None,
        *,
        graph_index: int = 0,
        is_circular: bool = False,
    ) -> None:
        r"""Construct a 1-record [`Walks`][baclib.graph.walks.Walks] batch and bind this cursor to it.

        Args:
            id: ASCII identifier bytes for this walk (e.g., `b"w0"` or `b"chr_walk_1"`).
            nodes: 1D sequence or `int32` array of 0-based graph-local vertex indices.
            strands: Optional 1D sequence or `int8` array of step orientations (`+1` forward,
                `-1` reverse). Defaults to all `+1` when `None`.
            graph_index: Non-negative owning graph index (default `0`).
            is_circular: Whether the walk closes into a cycle (default `False`).

        Raises:
            ValueError: If `nodes` and `strands` differ in length or `graph_index < 0`.
        """
        n_arr = np.ascontiguousarray(nodes, dtype=np.int32).ravel()
        s_arr = (
            np.ones(len(n_arr), dtype=np.int8)
            if strands is None
            else np.ascontiguousarray(strands, dtype=np.int8).ravel()
        )
        if len(n_arr) != len(s_arr):
            raise ValueError(f"Walk nodes ({len(n_arr)}) and strands ({len(s_arr)}) must have equal length.")
        gi = int(graph_index)
        if gi < 0:
            raise ValueError(f"Walk graph_index must be >= 0, got {graph_index}.")
        raw_id = bytes(id)
        ids_a = np.array([raw_id], dtype=f"|S{max(len(raw_id), 1)}")
        self._bind_batch(
            Walks(
                ids_a,
                n_arr,
                s_arr,
                np.zeros(1, dtype=np.int32),
                np.array([len(n_arr)], dtype=np.int32),
                np.array([gi], dtype=np.uint32),
                np.array([bool(is_circular)], dtype=np.bool_),
            ),
            0,
        )

    @property
    def nodes(self) -> Types.Int32Array:
        r"""Zero-copy 1D `int32` view of 0-based graph-local vertex indices visited along this walk."""
        off = int(self._batch.offsets[self._index])
        return self._batch.nodes[off : off + int(self._batch.lengths[self._index])]

    @property
    def strands(self) -> Types.Int8Array:
        r"""Zero-copy 1D `int8` view of traversal orientations (`+1` forward, `-1` reverse) per step."""
        off = int(self._batch.offsets[self._index])
        return self._batch.strands[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the number of oriented vertex steps in this walk."""
        return int(self._batch.lengths[self._index])


class Walks(RaggedBatch[Walk], KeyedBase):
    r"""Ragged Structure-of-Arrays (SoA) batch of oriented walks over [`Graphs`][baclib.graph.models.Graphs].

    Stores variable-length sequences of 0-based graph-local vertex indices and orientations in flat
    contiguous NumPy tapes, serving as both the output batch of [`GraphWalker`][baclib.graph.walks.GraphWalker]
    engines and the scaffold/haplotype path container (`Assemblies.paths`) for GFA `P` and `W` records.

    Attributes:
        ids: Fixed-width byte string array of walk identifiers.
        nodes: Flat 1D `int32` array of 0-based graph-local vertex indices concatenated across walks.
        strands: Flat 1D `int8` array of step orientations (`+1` forward, `-1` reverse).
        offsets: 1D `int32` start offsets per walk into `nodes` and `strands`.
        lengths: 1D `int32` step counts per walk.
        graph_indices: 1D `uint32` array mapping each walk to its 0-based owning graph index.
        is_circular: 1D `bool` array indicating closed circular walks (whose final vertex closes
            back to the first without repeating the start vertex).

    Examples:
        Construct a two-walk batch and index by byte identifier:

        ```python
        from baclib.graph.walks import Walk, Walks

        walks = Walks.from_list(
            [
                Walk(b"w0", [0, 1], [1, -1]),
                Walk(b"p1", [2, 3, 4], is_circular=True, graph_index=1),
            ]
        )
        assert len(walks) == 2
        assert walks[b"w0"].strands.tolist() == [1, -1]
        assert walks[b"p1"].is_circular is True and walks[b"p1"].graph_index == 1
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("nodes", "strands")
    _input_index_fields: ClassVar[tuple[str, ...]] = ("graph_indices",)

    ids: Types.BytesArray
    nodes: Types.Int32Array
    strands: Types.Int8Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    graph_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    is_circular: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)

    def __post_init__(self) -> None:
        n = len(self.offsets)
        if n > 0:
            if len(self.graph_indices) == 0:
                object.__setattr__(self, "graph_indices", np.zeros(n, dtype=np.uint32))
            elif len(self.graph_indices) != n:
                raise ValueError(f"Walks.graph_indices length ({len(self.graph_indices)}) must match len(Walks) ({n}).")
            if len(self.is_circular) == 0:
                object.__setattr__(self, "is_circular", np.zeros(n, dtype=np.bool_))
            elif len(self.is_circular) != n:
                raise ValueError(f"Walks.is_circular length ({len(self.is_circular)}) must match len(Walks) ({n}).")
        super().__post_init__()


# Abstract GraphWalker Base Class --------------------------------------------------------------------------------------
class GraphWalker(Tool[Graphs, Walks], ABC):
    r"""Abstract stateless graph walk-cover engine mapping [`Graphs`][baclib.graph.models.Graphs] to [`Walks`][baclib.graph.walks.Walks].

    All concrete subclasses operate independently on each graph record in a batch (parallelized
    via Rayon in Rust) and emit graph-local 0-based vertex indices paired with `graph_indices`,
    so every `GraphWalker` is natively `streamable = True` across `.stream()` and `.to_store()`.
    """

    type Cover = Literal["edges", "nodes"]
    _COVER_OPCODES: ClassVar[dict[str, int]] = {"edges": 0, "nodes": 1}

    streamable: ClassVar[bool] = True

    @classmethod
    def _resolve_cover(cls, cover: str) -> bool:
        if not isinstance(cover, str) or (code := cls._COVER_OPCODES.get(cover)) is None:
            raise ValueError(f"Unsupported walk cover mode: {cover!r}. Expected one of {tuple(cls._COVER_OPCODES)}.")
        return bool(code)

    @staticmethod
    def _run_walk(
        graphs: Graphs[Any],
        *,
        algo: int,
        cover_nodes: bool = False,
        close_tips: bool = True,
        deduplicate_twins: bool = True,
        use_weights: bool = False,
        break_cost: int = 0,
        max_hops: int = 0,
        node_weights: Types.Int32Array | Types.Int64Array | None = None,
    ) -> Walks:
        if len(graphs) == 0 or graphs.total_nodes == 0:
            return Walks.empty()
        nw_arr: Types.Int64Array | None = None
        if node_weights is not None:
            nw_arr = np.ascontiguousarray(node_weights, dtype=np.int64).ravel()
            if len(nw_arr) != graphs.total_nodes:
                raise ValueError(
                    f"node_weights length ({len(nw_arr)}) must match graphs.total_nodes ({graphs.total_nodes})."
                )
            n_s = int(graphs.node_offsets[0])
            if n_s > 0:
                padded = np.zeros(int(graphs.node_offsets[-1]), dtype=np.int64)
                padded[n_s:] = nw_arr
                nw_arr = padded
        w_shift, w_max = graphs._edge_weight_spec(use_weights=use_weights)
        bidir_mode = int(graphs._edge_cls._bidir_mode)
        ids, nodes, strands, offsets, lengths, graph_indices, is_circular = NativeGraph.graphs_walk(
            graphs.node_offsets,
            graphs.edge_indptr,
            graphs.edge_targets,
            graphs.edge_types,
            algo=algo,
            bidir_mode=bidir_mode,
            cover_nodes=cover_nodes,
            close_tips=close_tips,
            deduplicate_twins=deduplicate_twins,
            use_weights=use_weights,
            weight_shift=w_shift,
            weight_max=w_max,
            break_cost=break_cost,
            max_hops=max_hops,
            node_weights=nw_arr,
        )
        return Walks(
            ids=ids,
            nodes=nodes,
            strands=strands,
            offsets=offsets,
            lengths=lengths,
            graph_indices=graph_indices,
            is_circular=is_circular,
        )

    @abstractmethod
    def __call__(self, graphs: Graphs[Any], /) -> Walks:
        r"""Decompose every graph in `graphs` into oriented walks.

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch.

        Returns:
            Ragged [`Walks`][baclib.graph.walks.Walks] batch with 0-based graph-local vertex
            indices and per-walk `graph_indices` and `is_circular` flags.
        """
        ...


# Concrete Walk-Cover Engines ------------------------------------------------------------------------------------------
class NonBranchingWalker(GraphWalker):
    r"""Maximal 1-to-1 non-branching walk partitioner (compacting paths and isolated cycles).

    Contracts every non-branching bridge arc $(u \to v)$ satisfying $d^+(u) = 1$ and $d^-(v) = 1$
    (excluding self-conjugate hairpin arcs $u^+ \to u^-$ on bidirected graphs) so every vertex
    belongs to exactly one maximal linear chain or pure isolated circular cycle (`is_circular=True`).
    In microbial genomics, spelling these walks on compacted de Bruijn graphs produces unitigs,
    while running on [`Genomes`][baclib.seq.genome.Genomes] extracts maximal collinear operon chains.

    Attributes:
        deduplicate_twins: On bidirected graphs ([`Assemblies`][baclib.seq.assembly.Assemblies],
            [`Genomes`][baclib.seq.genome.Genomes]), keep one canonical representative per
            reverse-complement twin pair $(W, \overline{W})$ (default `True`).

    Examples:
        ```python
        from baclib.graph.models import Graphs
        from baclib.graph.walks import NonBranchingWalker

        # Two inputs (0, 1) join at 2 -> 3 then split into (4, 5)
        g = Graphs.from_coo(6, [0, 1, 2, 3, 3], [2, 2, 3, 4, 5], directed=True)
        walks = NonBranchingWalker()(g)
        assert sorted(w.nodes.tolist() for w in walks) == [[0], [1], [2, 3], [4], [5]]
        ```
    """

    deduplicate_twins: bool = True

    def __call__(self, graphs: Graphs[Any], /) -> Walks:
        r"""Partition all vertices across `graphs` into maximal non-branching walks and pure cycles.

        Runs in $O(V + E)$ time per graph in Rust, parallelized across multi-graph batches.

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch (directed or bidirected).

        Returns:
            [`Walks`][baclib.graph.walks.Walks] batch containing one maximal linear or circular
            walk per compacted chain.
        """
        return self._run_walk(graphs, algo=0, deduplicate_twins=bool(self.deduplicate_twins))


class SafeWalker(GraphWalker):
    r"""Maximal walk-safe walk enumerator (Hydrostructure / KMP forbidden-subwalk SCC oracle).

    Finds every maximal walk $W$ that is guaranteed to appear as a contiguous subwalk of *every*
    valid covering tour of each strongly connected component, extending safely beyond branching
    vertices without introducing false chimeric joins across ambiguous repeats.

    Mathematical Model:
        For a candidate macro-arc walk $W = (a_0, \dots, a_{k-1})$ inside a strongly connected
        component $C$ with required arc set $A_{\text{req}}$, construct the $(|U_C| + k - 1)$-state
        KMP prefix automaton $C_{\neg W}$ that tracks the longest matched prefix of $W$ and omits
        the accepting $k$-th transition. Then $W$ is safe if and only if no single strongly
        connected component of $C_{\neg W}$ covers all arcs in $A_{\text{req}}$. When
        `close_tips=True`, dead-end sources ($d^- = 0$) and sinks ($d^+ = 0$) within each
        component are connected through a virtual sentinel vertex so linear boundaries (such as
        targeted `KL1` / `OCL1` cassette flanks) preserve maximal safe source-to-sink walks.

    Attributes:
        cover: Whether tours must cover every directed edge (`"edges"`, default) or every vertex
            (`"nodes"`, via entry/exit vertex splitting).
        close_tips: When `True` (default), close dead-end source and sink tips through a virtual
            sentinel vertex before computing safe walks; when `False`, restrict SCC safety checks
            to strictly cyclic components and extend non-SCC arcs univocally.
        deduplicate_twins: Deduplicate reverse-complement twin walks on bidirected graphs
            (default `True`).

    Examples:
        ```python
        from baclib.graph.models import Graphs
        from baclib.graph.walks import SafeWalker

        # Non-univocal safe walk spanning join at 1 and split at 2 (contains 0 -> 1 -> 2 -> 3)
        g = Graphs.from_coo(6, [0, 4, 1, 2, 2, 3, 5], [1, 1, 2, 3, 5, 4, 0], directed=True)
        walks = SafeWalker()(g)
        assert any(w.nodes.tolist() == [2, 5, 0, 1, 2, 3, 4, 1, 2] for w in walks)
        ```
    """

    cover: GraphWalker.Cover = "edges"
    close_tips: bool = True
    deduplicate_twins: bool = True

    def __call__(self, graphs: Graphs[Any], /) -> Walks:
        r"""Enumerate all maximal walk-safe walks across every graph in `graphs`.

        Compacts non-branching chains into macro-arcs before testing KMP-SCC safety, then filters
        out non-maximal subwalks and deduplicates bidirected twin walks when `deduplicate_twins=True`.

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch (directed or bidirected).

        Returns:
            [`Walks`][baclib.graph.walks.Walks] batch of maximal safe walks per graph.

        Raises:
            ValueError: If `cover` is not `"edges"` or `"nodes"`.
        """
        cover_nodes = self._resolve_cover(self.cover)
        return self._run_walk(
            graphs,
            algo=1,
            cover_nodes=cover_nodes,
            close_tips=bool(self.close_tips),
            deduplicate_twins=bool(self.deduplicate_twins),
        )


class EulerianWalker(GraphWalker):
    r"""Minimum disjoint Eulerian trail decomposer via degree-balancing and Hierholzer's algorithm.

    Decomposes each connected component into the exact minimum number of disjoint trails covering
    every required element once without duplication. On any weakly connected multigraph with
    vertex balance $\Delta(v) = d^+(v) - d^-(v)$, balanced components ($\Delta \equiv 0$) yield a
    single closed Eulerian tour (`is_circular=True`), while imbalanced components yield exactly
    $K = \sum_v \max(\Delta(v), 0)$ open trails (`is_circular=False`) in $O(V + E)$ time.

    Under `cover="nodes"`, complete bipartite transition bicliques (including all de Bruijn /
    adjoint graphs) are contracted into junction vertices so Hierholzer produces minimum-count
    vertex-disjoint covers (eulertigs when spelled on compacted assembly graphs), while
    non-biclique junctions use valid degree-prioritized 1-to-1 matchings so non-existent edges
    are never traversed.

    Attributes:
        cover: Cover every directed edge (`"edges"`, default, classical Hierholzer trail cover)
            or every vertex (`"nodes"`, vertex-disjoint walk cover).
        deduplicate_twins: Deduplicate reverse-complement twin walks on bidirected graphs
            (default `True`).

    Examples:
        ```python
        from baclib.graph.models import Graphs
        from baclib.graph.walks import EulerianWalker

        # Balanced figure-8 graph yields one closed Eulerian tour covering all 4 edges
        g = Graphs.from_coo(3, [0, 1, 0, 2], [1, 0, 2, 0], directed=True)
        walks = EulerianWalker()(g)
        assert len(walks) == 1 and bool(walks.is_circular[0]) is True and len(walks[0]) == 4
        ```
    """

    cover: GraphWalker.Cover = "edges"
    deduplicate_twins: bool = True

    def __call__(self, graphs: Graphs[Any], /) -> Walks:
        r"""Decompose each graph in `graphs` into the minimum number of disjoint Eulerian walks.

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch (directed or bidirected).

        Returns:
            [`Walks`][baclib.graph.walks.Walks] batch covering all edges (`cover="edges"`) or
            vertices (`cover="nodes"`) without repeating covered elements.

        Raises:
            ValueError: If `cover` is not `"edges"` or `"nodes"`.
        """
        cover_nodes = self._resolve_cover(self.cover)
        return self._run_walk(
            graphs,
            algo=2,
            cover_nodes=cover_nodes,
            deduplicate_twins=bool(self.deduplicate_twins),
        )


class PostmanWalker(GraphWalker):
    r"""Open / Multiple Chinese Postman minimum-cost walk-cover engine.

    Extends [`EulerianWalker`][baclib.graph.walks.EulerianWalker] by running generation-stamped
    bounded Dijkstra shortest-path searches from degree-deficit vertices ($d^- > d^+$, where
    trails terminate) to degree-surplus vertices ($d^+ > d^-$, where trails start), greedily
    duplicating bridging paths $P: u \leadsto v$ whenever their total traversal cost satisfies

    $$\sum_{a \in P} c(a) < C_{\text{break}},$$

    reducing the global walk-cover objective $\sum_a \mu(a)\,c(a) + K \cdot C_{\text{break}}$
    before decomposing the augmented multigraph via Hierholzer's algorithm. On compacted
    assembly graphs with `cover="nodes"`, passing `node_weights = contig_lengths - (k - 1)`
    and `break_cost = k - 1` produces greedy matchtigs without leaking sequence assumptions into
    the graph layer.

    Attributes:
        cover: Cover every directed edge (`"edges"`, default) or every vertex (`"nodes"`).
        break_cost: Optional non-negative penalty $C_{\text{break}}$ incurred when terminating a
            walk instead of bridging across repeated edges/vertices (`None` defaults to `2` on
            generic `Graphs`, or to the assembly overlap `k - 1` inside
            [`WalkSpeller`][baclib.seq.assembly.WalkSpeller]).
        max_hops: Maximum hop depth explored per bounded Dijkstra search from each deficit pole
            (default `64`).
        use_weights: When `True` (default), unpack integer `Edge.WEIGHT` costs under
            `cover="edges"`; when `False`, use unit edge cost `1`.
        deduplicate_twins: Maintain skew-symmetric multiplicities and deduplicate reverse-complement
            twin walks on bidirected graphs (default `True`).

    Examples:
        ```python
        import numpy as np
        from baclib.graph.models import Graphs
        from baclib.graph.walks import EulerianWalker, PostmanWalker

        # X-repeat (0, 1) -> 2 -> (3, 4): duplicating cheap node 2 (weight 1 < break_cost 3)
        # merges 3 disjoint walks into 2 walks of lower total cost
        g = Graphs.from_coo(5, [0, 1, 2, 2], [2, 2, 3, 4], directed=True)
        nw = np.array([5, 5, 1, 5, 5], dtype=np.int32)
        eul = EulerianWalker(cover="nodes")(g)
        pm = PostmanWalker(cover="nodes", break_cost=3)(g, node_weights=nw)
        assert len(eul) == 3 and len(pm) == 2
        ```
    """

    cover: GraphWalker.Cover = "edges"
    break_cost: int | None = None
    max_hops: int = 64
    use_weights: bool = True
    deduplicate_twins: bool = True

    def __call__(
        self,
        graphs: Graphs[Any],
        /,
        *,
        node_weights: Types.Int32Array | Types.Int64Array | None = None,
    ) -> Walks:
        r"""Compute a minimum-cost open Chinese Postman walk cover across every graph in `graphs`.

        Pairs degree-deficit poles with nearby degree-surplus poles within `(break_cost - 1,
        max_hops)` using reusable stamp-generation Dijkstra, augments bridging paths symmetrically,
        and decomposes the resulting multigraph via Hierholzer's algorithm.

        Args:
            graphs: Input [`Graphs`][baclib.graph.models.Graphs] batch (directed or bidirected).
            node_weights: Optional 1D non-negative integer cost array of length
                `graphs.total_nodes`. Under `cover="nodes"`, sets per-vertex duplication costs
                (defaulting to `1`); under `cover="edges"`, adds target-vertex traversal cost on
                top of edge weights.

        Returns:
            [`Walks`][baclib.graph.walks.Walks] batch minimizing total duplicated traversal cost
            plus `break_cost` per open walk.

        Raises:
            ValueError: If `cover` is invalid, `break_cost < 0`, `max_hops < 0`, or
                `node_weights` length does not match `graphs.total_nodes`.
        """
        cover_nodes = self._resolve_cover(self.cover)
        bc = 2 if self.break_cost is None else int(self.break_cost)
        mh = int(self.max_hops)
        if bc < 0:
            raise ValueError(f"break_cost must be >= 0, got {self.break_cost}.")
        if mh < 0:
            raise ValueError(f"max_hops must be >= 0, got {self.max_hops}.")
        return self._run_walk(
            graphs,
            algo=3,
            cover_nodes=cover_nodes,
            deduplicate_twins=bool(self.deduplicate_twins),
            use_weights=bool(self.use_weights),
            break_cost=bc,
            max_hops=mh,
            node_weights=node_weights,
        )
