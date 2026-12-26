r"""Batched CSR graph representations, bit-packed node/edge words, and vectorized SoA containers.

Stores multi-graph datasets in a zero-copy, block-diagonal
[Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
(CSR) layout backed by five contiguous unsigned 32-bit arrays (`node_types`,
`node_offsets`, `edge_indptr`, `edge_targets`, `edge_types`), paired with bit-packed
primitives ([`Node`][baclib.graph.models.Node], [`Edge`][baclib.graph.models.Edge]),
zero-copy scalar views ([`Graph`][baclib.graph.models.Graph],
[`QuotientGraph`][baclib.graph.models.QuotientGraph]), and
[Structure of arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) (SoA) batches
([`Graphs`][baclib.graph.models.Graphs],
[`QuotientGraphs`][baclib.graph.models.QuotientGraphs]).

Domain subclasses such as metabolic [`Pathways`][baclib.graph.pathway.Pathways],
phylogenetic [`PhyloTrees`][baclib.phylo.models.PhyloTrees], and symmetric
[`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] share this C-ABI layout for
connected components, induced subgraphs, quotient collapse, sparse matrix export,
community detection, and attributed graph matching.

Examples:
    ```python
    import numpy as np
    from baclib.graph.models import Edge, Graph, Graphs, Node

    # Build a small directed 3-gene operon graph (dnaA -> dnaN -> recF)
    g = Graph(
        nodes=[Node(1), Node(2), Node(3)],
        edges=[Edge(0, 1, weight=5), Edge(1, 2, weight=3)],
    )
    batch = Graphs.concat([g.to_batch(), g.to_batch()])
    assert len(batch) == 2 and batch.total_nodes == 6 and batch.total_edges == 4

    n_comps, comp_ids = batch.connected_components()
    assert np.array_equal(n_comps, [1, 1])
    assert len(comp_ids) == 6
    ```
"""

from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.graph import NativeGraph
from baclib._native.loader import Native
from baclib.bitfield import BitField, BitPacked
from baclib.math.clustering import Clusters
from baclib.math.sparse import CSRMatrix
from baclib.struct import Batch, Column, RaggedBatch, Struct, View
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class Node(BitPacked, total_bits=32):
    r"""32-bit bit-packed unsigned integer word representing a typed graph vertex.

    Domain subclasses (such as [`MetaboliteNode`][baclib.graph.pathway.MetaboliteNode]
    and [`PhyloNode`][baclib.phylo.models.PhyloNode]) partition the 32 bits into named
    [`BitField`][baclib.bitfield.BitField] slices stored directly in
    [`Graphs.node_types`][baclib.graph.models.Graphs].
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({int(self)})"


class Edge(BitPacked, total_bits=64):
    r"""64-bit bit-packed integer representing an edge `(source, target)` plus 32-bit attribute payload.

    Packs the low 32 bits as the [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
    `edge_types` payload (`DIRECTED` at bit 0 and 31-bit `WEIGHT` at bits 1 to 31) and
    the high 32 bits as local 16-bit endpoint indices (`SOURCE` at bits 32 to 47,
    `TARGET` at bits 48 to 63). Domain subclasses such as
    [`ReactionEdge`][baclib.graph.pathway.ReactionEdge] and
    [`PhyloEdge`][baclib.phylo.models.PhyloEdge] subdivide the low 32-bit payload while
    preserving `DIRECTED`, `SOURCE`, and `TARGET`.

    Attributes:
        DIRECTED: 1-bit orientation flag at bit 0 (1 for directed, 0 for undirected).
        WEIGHT: 31-bit unsigned integer weight field at bits 1 to 31.
        SOURCE: 16-bit local source vertex index at bits 32 to 47.
        TARGET: 16-bit local target vertex index at bits 48 to 63.
    """

    __slots__ = ()
    DIRECTED = BitField(shift=0, width=1)
    WEIGHT = BitField(shift=1, width=31)
    SOURCE = BitField(shift=32, width=16)
    TARGET = BitField(shift=48, width=16)
    _match_mask: ClassVar[int] = 0
    _bidir_mode: ClassVar[int] = 0

    def __new__(
        cls,
        source: int = 0,
        target: int | None = None,
        edge_type: int | None = None,
        *,
        directed: bool = True,
        weight: int = 1,
    ) -> Self:
        """Construct a 64-bit packed `Edge` from a raw word or `(source, target)` plus attributes."""
        if target is None and edge_type is None:
            return super().__new__(cls, int(source))
        src, tgt = int(source), (0 if target is None else int(target))
        if src < 0 or tgt < 0:
            raise ValueError(f"{cls.__name__} endpoints must be non-negative, got ({src}, {tgt}).")
        if edge_type is not None:
            payload = int(edge_type) & cls._type_mask
        elif (w_bf := cls._fields.get("WEIGHT")) is not None:
            payload = cls.DIRECTED.pack(int(bool(directed))) | w_bf.pack(int(weight))
        else:
            payload = cls.DIRECTED.pack(int(bool(directed)))
        return super().__new__(cls, payload | cls.SOURCE.pack(src) | cls.TARGET.pack(tgt))

    @classmethod
    def weight_spec(cls, *, use_weights: bool = True) -> tuple[int, int]:
        r"""Return `(bit_shift, max_value)` describing how `WEIGHT` is packed in `edge_types`.

        Args:
            use_weights: When `False`, disables weight unpacking and returns `(-1, 0)`.

        Returns:
            Tuple `(shift, max_val)` for extracting unsigned edge weights, or `(-1, 0)`
            when weights are disabled or the subclass omits a `WEIGHT` field.
        """
        if not use_weights or (bf := cls._fields.get("WEIGHT")) is None:
            return -1, 0
        return bf.shift, bf.max_val

    @property
    def source(self) -> int:
        """Local 0-based source vertex index unpacked from bits 32 to 47."""
        return Edge.SOURCE.extract(int(self))

    @property
    def target(self) -> int:
        """Local 0-based target vertex index unpacked from bits 48 to 63."""
        return Edge.TARGET.extract(int(self))

    @property
    def directed(self) -> bool:
        """Whether this edge is directed (`True`) or undirected (`False`)."""
        return bool(Edge.DIRECTED.extract(int(self)))

    @property
    def weight(self) -> int:
        """Unsigned integer edge weight unpacked from `WEIGHT` (or 1 if absent)."""
        return 1 if (bf := type(self)._fields.get("WEIGHT")) is None else bf.extract(int(self))

    @property
    def edge_type(self) -> int:
        """Low 32-bit attribute payload stored in `Graphs.edge_types`."""
        return self.type_id

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.source}{'->' if self.directed else '--'}{self.target}, edge_type=0x{self.edge_type:x})"


class Graph[B: Graphs[Any] = Any](View[B]):
    r"""Zero-copy [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))-backed scalar cursor view of a single graph inside a [`Graphs`][baclib.graph.models.Graphs] batch.

    Provides local 0-based views of `node_types`, `edge_indptr`, `edge_targets`, and
    `edge_types` without duplicating batch buffers, and can be instantiated directly from
    sequences of [`Node`][baclib.graph.models.Node] and [`Edge`][baclib.graph.models.Edge]
    words to build a 1-graph batch.
    """

    __slots__ = ()
    _CSR_VIEW_FIELDS: ClassVar[tuple[str, ...]] = ("node_types", "edge_indptr", "edge_targets", "edge_types")
    _view_fields: ClassVar[tuple[str, ...]] = _CSR_VIEW_FIELDS
    _node_cls: ClassVar[type[Any]] = Node
    _edge_cls: ClassVar[type[Edge]] = Edge
    _type_mask: ClassVar[int] = 0xFFFFFFFF

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        mro = list(reversed(cls.__mro__))
        gi = next(i for i, b in enumerate(mro) if "_CSR_VIEW_FIELDS" in b.__dict__)
        extra = [
            k
            for b in mro[gi + 1 :]
            for k, v in b.__dict__.items()
            if not k.startswith("_") and isinstance(v, (Column, property))
        ]
        extra.extend(k for k in cls.__dict__.get("_view_fields", ()) if k not in ("nodes", "edges") and hasattr(cls, k))
        cls._view_fields = tuple(dict.fromkeys((*cls._CSR_VIEW_FIELDS, *extra)))

    @classmethod
    def _graph_batch_cls(cls) -> type[Graphs[Any]]:
        return b if isinstance(b := cls._batch_type, type) and issubclass(b, Graphs) else Graphs

    @classmethod
    def _pack_nodes_and_edges(
        cls,
        nodes: Sequence[int] | Types.UInt32Array = (),
        edges: Sequence[int] | Types.UInt64Array = (),
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        if (n := len(nodes)) == 0:
            return Types.EMPTY_U32, Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32
        nt = np.ascontiguousarray(np.asarray(nodes, dtype=np.uint64) & np.uint64(0xFFFFFFFF), dtype=np.uint32)
        if len(edges) == 0:
            return nt, np.zeros(n + 1, dtype=np.uint32), Types.EMPTY_U32, Types.EMPTY_U32
        ew = np.asarray(edges, dtype=np.uint64).ravel()
        src = Edge.SOURCE.extract_array(ew).astype(np.uint32, copy=False)
        dst = Edge.TARGET.extract_array(ew).astype(np.uint32, copy=False)
        if int(src.max()) >= n or int(dst.max()) >= n:
            raise ValueError(f"Edge endpoint out of bounds for {n} nodes.")
        et = (ew & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        b = Graphs.from_coo(n, src, dst, et, node_types=nt, expand_undirected=True)
        return b.node_types, b.edge_indptr, b.edge_targets, b.edge_types

    def __init__(self, nodes: Sequence[int] = (), edges: Sequence[int] = ()) -> None:
        nt, ip, tg, et = self._pack_nodes_and_edges(nodes, edges)
        self._bind_batch(self._graph_batch_cls()._make_single(nt, ip, tg, et), 0)

    def __len__(self) -> int:
        return self.num_nodes

    def __repr__(self) -> str:
        return f"<{type(self).__name__} num_nodes={self.num_nodes} nnz={self.nnz}>"

    def _node_span(self) -> tuple[int, int]:
        offs = self._batch.node_offsets
        return int(offs[self._index]), int(offs[self._index + 1])

    def _edge_span(self) -> tuple[int, int, int]:
        n_s, n_e = self._node_span()
        ip = self._batch.edge_indptr
        return n_s, int(ip[n_s]), int(ip[n_e])

    @property
    def num_nodes(self) -> int:
        """Number of vertices in this graph."""
        n_s, n_e = self._node_span()
        return n_e - n_s

    @property
    def nnz(self) -> int:
        """Number of stored directed CSR adjacency entries in this graph."""
        _, e_s, e_e = self._edge_span()
        return e_e - e_s

    def _node_slice[D: np.generic](self, arr: Types.Array[D]) -> Types.Array[D]:
        n_s, n_e = self._node_span()
        return arr[n_s:n_e]

    def _node_batch_slice[C: Batch[Any]](self, child: C) -> C:
        if len(child) == 0:
            return child.empty()
        n_s, n_e = self._node_span()
        return child[n_s:n_e]

    @property
    def node_types(self) -> Types.UInt32Array:
        """Zero-copy slice of packed vertex words for this graph."""
        return self._node_slice(self._batch.node_types)

    @property
    def edge_indptr(self) -> Types.UInt32Array:
        """Local 0-based CSR row pointer array of length `num_nodes + 1`."""
        n_s, n_e = self._node_span()
        ptr = self._batch.edge_indptr
        base = ptr[n_s]
        sl = ptr[n_s : n_e + 1]
        return sl if base == 0 else sl - base

    @property
    def edge_targets(self) -> Types.UInt32Array:
        """Local 0-based CSR target vertex indices of length `nnz`."""
        n_s, e_s, e_e = self._edge_span()
        sl = self._batch.edge_targets[e_s:e_e]
        return sl if n_s == 0 else sl - np.uint32(n_s)

    @property
    def edge_types(self) -> Types.UInt32Array:
        """Zero-copy slice of packed edge attribute payloads of length `nnz`."""
        _, e_s, e_e = self._edge_span()
        return self._batch.edge_types[e_s:e_e]


class Graphs[T: Graph = Graph](Batch[T]):
    r"""[Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) [Structure of arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) (SoA) batch container for multi-graph datasets.

    Packs $B$ graphs into a single disjoint block-diagonal CSR representation over global
    vertex indices $0 \dots \text{total\_nodes} - 1$. Graph $g \in [0, B-1]$ owns vertex
    span `node_offsets[g] : node_offsets[g + 1]`, and each vertex $u$ owns outgoing CSR
    edge slice `edge_indptr[u] : edge_indptr[u + 1]` targeting global vertex indices in
    `edge_targets` with packed 32-bit payloads in `edge_types`.

    Slicing a `Graphs` batch (`batch[i:j]`) is $O(1)$ zero-copy: it slices only
    `node_offsets` and per-record fields while active properties (`active_node_types`,
    `active_edge_targets`, `total_nodes`) project to the sliced span.

    Attributes:
        node_types: Packed 32-bit vertex attribute words across all nodes.
        node_offsets: Monotonic prefix-sum array of length $B + 1$ delimiting each
            graph's vertex range in `node_types` and `edge_indptr`.
        edge_indptr: CSR row-pointer array of length `len(node_types) + 1`.
        edge_targets: Global target vertex indices for every stored CSR edge.
        edge_types: Packed 32-bit edge attribute words aligned with `edge_targets`.

    Examples:
        ```python
        import numpy as np
        from baclib.graph.models import Graphs

        g = Graphs.from_coo(
            4,
            sources=[0, 1, 2],
            targets=[1, 2, 3],
            node_types=[10, 20, 10, 30],
            directed=True,
        )
        assert len(g) == 1 and g.total_nodes == 4 and g.total_edges == 3
        sub = g.subgraph([0, 1, 2])
        assert sub.total_nodes == 3 and sub.total_edges == 2
        ```
    """

    _GRAPH_FIELDS: ClassVar[tuple[str, ...]] = (
        "node_types",
        "node_offsets",
        "edge_indptr",
        "edge_targets",
        "edge_types",
    )
    _IS_GRAPH_BATCH: ClassVar[bool] = True
    _node_fields: ClassVar[tuple[str, ...]] = ()
    _node_fields_set: ClassVar[frozenset[str]] = frozenset()
    _edge_fields: ClassVar[tuple[str, ...]] = ()
    _edge_fields_set: ClassVar[frozenset[str]] = frozenset()
    _aux_indptr_fields: ClassVar[tuple[tuple[str, str], ...]] = ()
    _aux_indptr_set: ClassVar[frozenset[str]] = frozenset()
    _aux_child_set: ClassVar[frozenset[str]] = frozenset()
    _record_fields: ClassVar[tuple[str, ...]] = ()
    _record_nested_fields: ClassVar[dict[str, type[Any]]] = {}
    _shared_fields: ClassVar[tuple[str, ...]] = ()
    _empty_field_shapes: ClassVar[dict[str, tuple[int, ...]]] = {}
    _view_type: ClassVar[type[Any] | None] = Graph
    _node_cls: ClassVar[type[Any]] = Node
    _edge_cls: ClassVar[type[Edge]] = Edge
    _type_mask: ClassVar[int] = 0xFFFFFFFF
    _primary_field: ClassVar[str] = "node_offsets"
    type IntSeq = np.ndarray[Any, Any] | Sequence[int]

    node_types: Types.UInt32Array
    node_offsets: Types.UInt32Array
    edge_indptr: Types.UInt32Array
    edge_targets: Types.UInt32Array
    edge_types: Types.UInt32Array

    @classmethod
    def _init_struct_metadata(cls) -> None:
        super()._init_struct_metadata()
        if (vc := cls._view_type) is not None:
            if "_node_cls" not in cls.__dict__ and (vn := getattr(vc, "_node_cls", Node)) is not Node:
                cls._node_cls = vn
            if "_edge_cls" not in cls.__dict__ and (ve := getattr(vc, "_edge_cls", Edge)) is not Edge:
                cls._edge_cls = ve
        cls._node_fields_set = frozenset(cls._node_fields)
        cls._edge_fields_set = frozenset(cls._edge_fields)
        cls._aux_indptr_set = frozenset(ip for ip, _ in cls._aux_indptr_fields)
        cls._aux_child_set = frozenset(ch for _, ch in cls._aux_indptr_fields)
        if "__dataclass_fields__" in cls.__dict__:
            if "_record_fields" not in cls.__dict__:
                skip = (
                    set(cls._GRAPH_FIELDS)
                    | cls._node_fields_set
                    | cls._edge_fields_set
                    | cls._aux_indptr_set
                    | cls._shared_fields_set
                )
                cls._record_fields = tuple(f for f in cls._field_dtypes if f not in skip)
            else:
                inh = [
                    f
                    for b in reversed(cls.__mro__[1:])
                    if getattr(b, "_IS_GRAPH_BATCH", False)
                    for f in getattr(b, "_record_fields", ())
                ]
                cls._record_fields = tuple(dict.fromkeys((*inh, *cls._record_fields)))
        skip_n = cls._node_fields_set | cls._edge_fields_set | cls._aux_child_set | cls._shared_fields_set
        cls._record_nested_fields = {f: c for f, c in cls._nested_fields.items() if f not in skip_n}

    def _edge_weight_spec(self, *, use_weights: bool = True) -> tuple[int, int]:
        return self._edge_cls.weight_spec(use_weights=use_weights)

    def __len__(self) -> int:
        return len(self.node_offsets) - 1

    def _active_node_batch[C: Batch[Any]](self, child: C) -> C:
        if len(child) == 0 or len(self.node_offsets) <= 1:
            return child.empty()
        s, e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return child if (s == 0 and e == len(child)) else child[s:e]

    @staticmethod
    def _zero_field_array(owner_cls: type[Any], field_name: str, n: int) -> np.ndarray[Any, Any]:
        dt = owner_cls._field_dtypes[field_name]
        if dt.kind == "S" and dt.itemsize == 0:
            dt = np.dtype("|S1")
        sh = owner_cls._empty_field_shapes.get(field_name) or ((0,) * owner_cls._field_ndims.get(field_name, 1))
        return np.zeros((n, *sh[1:]), dtype=dt)

    @classmethod
    def _placeholder_node_batch(cls, child_cls: type[Batch[Any]], n: int) -> Any:
        if n <= 0:
            return child_cls.empty()
        sh_set = child_cls._shared_fields_set
        if issubclass(child_cls, RaggedBatch):
            kw: dict[str, Any] = {
                "offsets": np.zeros(n, dtype=np.int32),
                "lengths": np.zeros(n, dtype=np.int32),
                **{rf: cls._zero_field_array(child_cls, rf, 0) for rf in child_cls._ragged_array_fields},
                **{rf: c.empty() for rf, c in child_cls._ragged_nested_fields.items()},
                **{rf: cls._zero_field_array(child_cls, rf, n) for rf in child_cls._record_fields},
                **{rf: cls._placeholder_node_batch(c, n) for rf, c in child_cls._record_nested_fields.items()},
            }
        else:
            kw = {
                **{rf: cls._zero_field_array(child_cls, rf, n) for rf in child_cls._field_dtypes if rf not in sh_set},
                **{
                    rf: cls._placeholder_node_batch(c, n)
                    for rf, c in child_cls._nested_fields.items()
                    if rf not in sh_set
                },
            }
        if child_cls._shared_fields:
            proto = child_cls.empty()
            kw.update({sf: getattr(proto, sf) for sf in child_cls._shared_fields})
        return child_cls(**kw)

    def _spans(self) -> tuple[int, int, int, int]:
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return n_s, n_e, int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])

    @staticmethod
    def _take_batch(ch: Any, idx: Types.Int32Array) -> Any:
        return ch.empty() if (len(ch) == 0 or len(idx) == 0) else ch[idx]

    @staticmethod
    def _coo_to_csr(
        n: int,
        u: Types.UInt32Array,
        v: Types.UInt32Array,
        et: Types.UInt32Array,
        *,
        expand_undirected: bool,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        if expand_undirected and np.any(rev := (u != v) & (Edge.DIRECTED.extract_array(et) == 0)):
            u, v, et = np.concatenate((u, v[rev])), np.concatenate((v, u[rev])), np.concatenate((et, et[rev]))
        order = np.argsort(u, kind="stable")
        ip = np.cumulative_sum(np.bincount(u, minlength=n), dtype=np.uint32, include_initial=True)
        return ip, v[order], et[order]

    def _container_eq(self, other: object) -> bool:
        if type(self) is not type(other) or not isinstance(other, Graphs) or len(self) != len(other):
            return False
        if not (
            np.array_equal(self.node_lengths, other.node_lengths)
            and np.array_equal(self.nnz_lengths, other.nnz_lengths)
        ):
            return False
        n_s1, n_e1, e_s1, e_e1 = self._spans()
        n_s2, n_e2, e_s2, e_e2 = other._spans()
        arr_fields = (*self._record_fields, *(f for f in self._shared_fields if f in self._field_dtypes))
        skip_nested = self._node_fields_set | self._edge_fields_set | self._aux_child_set
        return (
            np.array_equal(self.node_types[n_s1:n_e1], other.node_types[n_s2:n_e2])
            and np.array_equal(self.edge_indptr[n_s1 : n_e1 + 1] - e_s1, other.edge_indptr[n_s2 : n_e2 + 1] - e_s2)
            and np.array_equal(self.edge_types[e_s1:e_e1], other.edge_types[e_s2:e_e2])
            and np.array_equal(self.edge_targets[e_s1:e_e1] - n_s1, other.edge_targets[e_s2:e_e2] - n_s2)
            and all(
                Struct._arrays_equal(getattr(self, f)[n_s1:n_e1], getattr(other, f)[n_s2:n_e2])
                if f in self._field_dtypes
                else self._active_node_batch(getattr(self, f)) == other._active_node_batch(getattr(other, f))
                for f in self._node_fields
            )
            and all(
                Struct._arrays_equal(getattr(self, f)[e_s1:e_e1], getattr(other, f)[e_s2:e_e2])
                if f in self._field_dtypes
                else (
                    (a[e_s1:e_e1] if len(a := getattr(self, f)) else a)
                    == (b[e_s2:e_e2] if len(b := getattr(other, f)) else b)
                )
                for f in self._edge_fields
            )
            and all(
                np.array_equal(np.diff(getattr(self, ip_f)), np.diff(getattr(other, ip_f)))
                and getattr(self, ch_f)[int(getattr(self, ip_f)[0]) : int(getattr(self, ip_f)[-1])]
                == getattr(other, ch_f)[int(getattr(other, ip_f)[0]) : int(getattr(other, ip_f)[-1])]
                for ip_f, ch_f in self._aux_indptr_fields
            )
            and all(Struct._arrays_equal(getattr(self, f), getattr(other, f)) for f in arr_fields)
            and all(getattr(self, f) == getattr(other, f) for f in self._nested_fields if f not in skip_nested)
        )

    # Properties -------------------------------------------------------------------------------------------------------
    @property
    def total_nodes(self) -> int:
        """Total number of active vertices across all graphs in the batch."""
        return int(self.node_offsets[-1] - self.node_offsets[0]) if len(self.node_offsets) > 1 else 0

    @property
    def total_nnz(self) -> int:
        """Total number of stored CSR adjacency entries across the active batch slice."""
        if len(self.node_offsets) <= 1:
            return 0
        _, _, e_s, e_e = self._spans()
        return e_e - e_s

    @property
    def total_edges(self) -> int:
        """Total number of logical edges (counting each symmetric undirected edge pair once)."""
        return 0 if len(self.node_offsets) <= 1 else int(np.sum(self.edge_lengths))

    @property
    def active_node_types(self) -> Types.UInt32Array:
        """Zero-copy slice of packed `node_types` for the active batch span."""
        return (
            Types.EMPTY_U32
            if len(self.node_offsets) <= 1
            else self.node_types[int(self.node_offsets[0]) : int(self.node_offsets[-1])]
        )

    @property
    def active_edge_types(self) -> Types.UInt32Array:
        """Zero-copy slice of packed `edge_types` for the active batch span."""
        if len(self.node_offsets) <= 1:
            return Types.EMPTY_U32
        _, _, e_s, e_e = self._spans()
        return self.edge_types[e_s:e_e]

    @property
    def active_edge_targets(self) -> Types.UInt32Array:
        r"""Active target vertex indices in $[0, \text{total\_nodes})$ aligned with `active_edge_types`."""
        if len(self.node_offsets) <= 1:
            return Types.EMPTY_U32
        n_s, _, e_s, e_e = self._spans()
        if e_s >= e_e:
            return Types.EMPTY_U32
        sl = self.edge_targets[e_s:e_e]
        return sl if n_s == 0 else sl - np.uint32(n_s)

    @property
    def edge_sources(self) -> Types.UInt32Array:
        r"""Active source vertex indices in $[0, \text{total\_nodes})$ aligned with `active_edge_types`."""
        if len(self.node_offsets) <= 1 or self.total_nodes == 0:
            return Types.EMPTY_U32
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return np.repeat(np.arange(n_e - n_s, dtype=np.uint32), np.diff(self.edge_indptr[n_s : n_e + 1]))

    @property
    def graph_indices(self) -> Types.UInt32Array:
        r"""0-based owning graph index for each active vertex in $[0, \text{total\_nodes})$."""
        if len(self.node_offsets) <= 1 or self.total_nodes == 0:
            return Types.EMPTY_U32
        n_lens = self.node_lengths.astype(np.int32, copy=False)
        return RaggedBatch.expand_offsets_u32(RaggedBatch.lengths_to_offsets(n_lens), n_lens)

    @property
    def node_lengths(self) -> Types.UInt32Array:
        """Vertex count of each graph in the batch."""
        return np.diff(self.node_offsets)

    @property
    def nnz_lengths(self) -> Types.UInt32Array:
        """Stored CSR entry count (`nnz`) of each graph in the batch."""
        return Types.EMPTY_U32 if len(self.node_offsets) <= 1 else np.diff(self.edge_indptr[self.node_offsets])

    @property
    def edge_lengths(self) -> Types.UInt32Array:
        """Logical edge count of each graph, deduplicating symmetric undirected pairs."""
        if len(self.node_offsets) <= 1:
            return Types.EMPTY_U32
        return NativeGraph.logical_edge_lengths(self.node_offsets, self.edge_indptr, self.edge_targets, self.edge_types)

    # Batch Topology & Transform Methods -------------------------------------------------------------------------------
    def _local_components(self, *, strong: bool) -> tuple[Types.Int32Array, Types.Int32Array]:
        n_g, n_tot = len(self), self.total_nodes
        n_comps = np.zeros(n_g, dtype=np.int32)
        if n_g == 0 or n_tot == 0:
            return n_comps, np.zeros(n_tot, dtype=np.int32)
        csr = self.to_csr(symmetrize=False, use_weights=False, drop_self_loops=True)
        all_lbl, _ = csr.strongly_connected_components(0.0) if strong else csr.connected_components(0.0)
        lens = self.node_lengths.astype(np.int64)
        nz = lens > 0
        comp_starts = np.cumulative_sum(lens[nz], dtype=np.int64, include_initial=True)[:-1]
        local_lbl = all_lbl - np.repeat(np.minimum.reduceat(all_lbl, comp_starts), lens[nz])
        n_comps[nz] = np.maximum.reduceat(local_lbl, comp_starts) + 1
        return n_comps, local_lbl

    def connected_components(self) -> tuple[Types.Int32Array, Types.Int32Array]:
        r"""Compute weakly connected components for every graph in the batch in $O(V + E)$ time.

        Treats directed and undirected edges as symmetric connectivity and assigns each
        graph its own 0-based local component IDs (for example, splitting assembly graphs
        into chromosomes and plasmids or separating disjoint synteny blocks).

        Returns:
            Tuple `(n_components, local_labels)` with component counts per graph (length
            `len(self)`) and per-graph 0-based component IDs (length `total_nodes`).

        Examples:
            ```python
            import numpy as np
            from baclib.graph.models import Graphs

            g = Graphs.from_coo(4, [0, 2], [1, 3], directed=False)
            n_comps, labels = g.connected_components()
            assert int(n_comps[0]) == 2
            assert labels[0] == labels[1] and labels[2] == labels[3] and labels[0] != labels[2]
            ```
        """
        return self._local_components(strong=False)

    def strongly_connected_components(self) -> tuple[Types.Int32Array, Types.Int32Array]:
        r"""Compute directed [strongly connected components](https://en.wikipedia.org/wiki/Strongly_connected_component) (SCCs) for every graph in $O(V + E)$ time.

        Executes iterative [Tarjan's algorithm](https://en.wikipedia.org/wiki/Tarjan%27s_strongly_connected_components_algorithm)
        across directed [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
        adjacency, returning per-graph 0-based SCC identifiers ordered topologically
        (`local_labels[u] <= local_labels[v]` for every directed edge `u -> v`).

        Returns:
            Tuple `(n_components, local_labels)` with SCC counts per graph (length
            `len(self)`) and per-graph 0-based topological SCC IDs (length `total_nodes`).

        Examples:
            ```python
            from baclib.graph.models import Graphs

            g = Graphs.from_coo(3, [0, 1, 1], [1, 0, 2], directed=True)
            n_scc, labels = g.strongly_connected_components()
            assert int(n_scc[0]) == 2 and labels[0] == labels[1] and labels[1] < labels[2]
            ```
        """
        return self._local_components(strong=True)

    def shortest_paths(
        self,
        sources: int | Sequence[int] | Types.Int32Array,
        *,
        max_cost: float = float("inf"),
        max_hops: int | None = None,
        use_weights: bool = True,
    ) -> tuple[Types.Float64Array, Types.Int32Array, Types.Int32Array]:
        r"""Compute single- or multi-source shortest paths across this batched [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) graph container.

        Delegates to [`CSRMatrix.shortest_paths`][baclib.math.sparse.CSRMatrix.shortest_paths]
        over the block-diagonal directed CSR matrix of active vertices
        ($0 \dots \text{total\_nodes} - 1$), so paths never cross between distinct graphs
        in the batch.

        Args:
            sources: Single 0-based batch vertex index or sequence/array of batch vertex
                indices in $[0, \text{total\_nodes})$.
            max_cost: Maximum cumulative path cost to explore.
            max_hops: Optional maximum edge-hop budget (`None` disables the hop limit).
            use_weights: When `True`, unpack integer `Edge.WEIGHT` costs and run
                [Dijkstra's algorithm](https://en.wikipedia.org/wiki/Dijkstra%27s_algorithm);
                when `False`, treat every edge as unit cost and run linear-time
                [BFS](https://en.wikipedia.org/wiki/Breadth-first_search).

        Returns:
            Tuple `(distances, predecessors, roots)` of length-`total_nodes` arrays.

        Examples:
            ```python
            import numpy as np
            from baclib.graph.models import Edge, Graphs

            et = Edge.WEIGHT.pack_array(np.array([2, 3], dtype=np.uint32)) | Edge.DIRECTED.encode(1)
            g = Graphs.from_coo(3, [0, 1], [1, 2], et, directed=True)
            dist, pred, roots = g.shortest_paths(0)
            assert dist.tolist() == [0.0, 2.0, 5.0] and pred.tolist() == [-1, 0, 1]
            ```
        """
        return self.to_csr(symmetrize=False, use_weights=use_weights, drop_self_loops=True).shortest_paths(
            sources, max_cost=max_cost, max_hops=max_hops, unweighted=not use_weights
        )

    def _refresh_node_types(
        self,
        nt: Types.UInt32Array,
        ip: Types.UInt32Array,
        tg: Types.UInt32Array,
        et: Types.UInt32Array,
        kept_global: Types.Int64Array,
    ) -> Types.UInt32Array:
        del ip, tg, et, kept_global
        return nt

    def _rebuild_subgraph(
        self,
        nt: Types.UInt32Array,
        no: Types.UInt32Array,
        ip: Types.UInt32Array,
        tg: Types.UInt32Array,
        et: Types.UInt32Array,
        kept_global: Types.Int64Array,
        kept_edges: Types.Int64Array | None = None,
        parent_graphs: Types.Int64Array | None = None,
    ) -> Self:
        nt = self._refresh_node_types(nt, ip, tg, et, kept_global)
        kw: dict[str, Any] = dict(zip(self._GRAPH_FIELDS, (nt, no, ip, tg, et), strict=True))
        kept_i32 = kept_global.astype(np.int32, copy=False)
        for f in self._node_fields:
            v = getattr(self, f)
            kw[f] = v[kept_global] if f in self._field_dtypes else self._take_batch(v, kept_i32)
        ke_i32 = kept_edges.astype(np.int32, copy=False) if kept_edges is not None else None
        for f in self._edge_fields:
            v = getattr(self, f)
            kw[f] = (
                (v if kept_edges is None else v[kept_edges])
                if f in self._field_dtypes
                else (v if ke_i32 is None else self._take_batch(v, ke_i32))
            )
        reset_aux = parent_graphs is not None or len(kept_global) != self.total_nodes
        for ip_f, ch_f in self._aux_indptr_fields:
            if reset_aux:
                kw[ip_f], kw[ch_f] = np.zeros(len(no), dtype=self._field_dtypes[ip_f]), getattr(self, ch_f).empty()
            else:
                ip_a, ch = getattr(self, ip_f), getattr(self, ch_f)
                p_s, p_e = int(ip_a[0]), int(ip_a[-1])
                kw[ip_f] = ip_a if p_s == 0 else ip_a - np.uint32(p_s)
                kw[ch_f] = ch if (p_s == 0 and p_e == len(ch)) else ch[p_s:p_e]
        for f in self._record_fields:
            if parent_graphs is None:
                kw[f] = getattr(self, f)
            elif len(self) > 0 and len(parent_graphs) > 0:
                kw[f] = getattr(self, f)[parent_graphs]
            else:
                kw[f] = self._zero_field_array(type(self), f, len(parent_graphs))
        kw.update({f: getattr(self, f) for f in self._shared_fields if f in self._field_dtypes})
        skip_n = self._node_fields_set | self._edge_fields_set | self._aux_child_set
        kw.update({f: getattr(self, f) for f in self._nested_fields if f not in skip_n})
        if parent_graphs is not None:
            pg_i32 = parent_graphs.astype(np.int32, copy=False)
            kw.update({f: self._take_batch(getattr(self, f), pg_i32) for f in self._record_nested_fields})
        return type(self)(**kw)

    def filter_edges(self, keep_mask: Types.BoolArray | Sequence[bool]) -> Self:
        r"""Return a new batch retaining only stored [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) edges where `keep_mask` is `True`.

        Preserves all vertices, node attributes, and per-graph boundaries while pruning
        edges and any aligned subclass edge-level fields in $O(V + E)$ time.

        Args:
            keep_mask: Mask of length `total_nnz` aligned with `active_edge_types`.

        Returns:
            New batch of the same concrete `Graphs` subclass containing only the retained
            CSR edges.

        Raises:
            ValueError: If `keep_mask` is not 1D or its length differs from `total_nnz`.
        """
        if len(self) == 0:
            return self._empty_preserving_shared()
        mask = np.ascontiguousarray(keep_mask, dtype=np.bool_)
        if mask.ndim != 1 or len(mask) != self.total_nnz:
            raise ValueError(f"keep_mask length ({len(mask)}) must match total_nnz ({self.total_nnz}).")
        n_s, n_e, e_s, e_e = self._spans()
        old_ptr = (self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)).astype(np.int64)
        new_ip = np.cumulative_sum(mask, dtype=np.uint32, include_initial=True)[old_ptr]
        new_no, new_tg = self.node_offsets - np.uint32(n_s), self.edge_targets[e_s:e_e][mask] - np.uint32(n_s)
        kept_g, kept_e = np.arange(n_s, n_e, dtype=np.int64), np.flatnonzero(mask).astype(np.int64) + e_s
        return self._rebuild_subgraph(
            self.node_types[n_s:n_e].copy(), new_no, new_ip, new_tg, self.edge_types[e_s:e_e][mask], kept_g, kept_e
        )

    def add_edges(
        self,
        sources: IntSeq,
        targets: IntSeq,
        edge_types: IntSeq | None = None,
        *,
        expand_undirected: bool = False,
    ) -> Self:
        r"""Merge additional intra-graph edges `(sources, targets)` into a new batch.

        Appends edges indexed relative to the active batch ($0 \dots \text{total\_nodes} - 1$),
        stably re-sorts [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
        adjacency lists, and preserves all vertex and record fields. Every edge must
        connect two vertices belonging to the same graph in `self`.

        Args:
            sources: Active source vertex indices in $[0, \text{total\_nodes})$.
            targets: Active target vertex indices matching `sources`.
            edge_types: Optional packed 32-bit edge payloads (unit-weight directed edges,
                or undirected when `expand_undirected=True`, if `None`).
            expand_undirected: When `True`, duplicate any undirected edge (`DIRECTED == 0`
                with `u != v`) into both `(u, v)` and `(v, u)` CSR entries.

        Returns:
            New batch of the same `Graphs` subclass containing the union of existing and
            newly added edges.

        Raises:
            ValueError: If array lengths mismatch or an edge spans two distinct graphs.
            IndexError: If any vertex index lies outside $[0, \text{total\_nodes})$.
        """
        src = np.ascontiguousarray(sources, dtype=np.int64).ravel()
        dst = np.ascontiguousarray(targets, dtype=np.int64).ravel()
        if (m := len(src)) != len(dst):
            raise ValueError(f"sources ({m}) and targets ({len(dst)}) must have equal length.")
        def_et = np.uint32(Edge.WEIGHT.encode(1) | Edge.DIRECTED.encode(int(not expand_undirected)))
        et_new = (
            np.full(m, def_et, dtype=np.uint32)
            if edge_types is None
            else np.ascontiguousarray(edge_types, dtype=np.uint32).ravel()
        )
        if len(et_new) != m:
            raise ValueError(f"edge_types length ({len(et_new)}) must match sources length ({m}).")
        if m == 0:
            return self
        n_tot = self.total_nodes
        if int(np.min(src)) < 0 or int(np.max(src)) >= n_tot or int(np.min(dst)) < 0 or int(np.max(dst)) >= n_tot:
            raise IndexError(f"Edge endpoint out of bounds for batch with total_nodes={n_tot}.")
        node_g = np.repeat(np.arange(len(self), dtype=np.int32), self.node_lengths)
        if np.any(node_g[src] != node_g[dst]):
            raise ValueError("Cannot add edges spanning distinct graphs within the batch.")
        u_new, v_new = src.astype(np.uint32), dst.astype(np.uint32)
        if expand_undirected and np.any(rev := (u_new != v_new) & (Edge.DIRECTED.extract_array(et_new) == 0)):
            u_new, v_new, et_new = (
                np.concatenate((u_new, v_new[rev])),
                np.concatenate((v_new, u_new[:m][rev])),
                np.concatenate((et_new, et_new[rev])),
            )
        new_ip, new_tg, new_et = self._coo_to_csr(
            n_tot,
            np.concatenate((self.edge_sources, u_new)),
            np.concatenate((self.active_edge_targets, v_new)),
            np.concatenate((self.active_edge_types, et_new)),
            expand_undirected=False,
        )
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return self._rebuild_subgraph(
            self.node_types[n_s:n_e].copy(),
            self.node_offsets - np.uint32(n_s),
            new_ip,
            new_tg,
            new_et,
            np.arange(n_s, n_e, dtype=np.int64),
        )

    def to_csr(
        self,
        *,
        symmetrize: bool = False,
        use_weights: bool = True,
        sum_duplicates: bool = False,
        drop_self_loops: bool = False,
    ) -> CSRMatrix:
        r"""Export the active batch as a block-diagonal `(total_nodes, total_nodes)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Unpacks edge weights according to `self._edge_cls.weight_spec` in
        $O(V + E \log \bar{d})$ time via a [Rust](https://www.rust-lang.org/) pass for
        sparse linear algebra and [GraphBLAS](https://graphblas.org/) semirings.

        Args:
            symmetrize: When `True`, mirror every edge `(u, v)` to `(v, u)`.
            use_weights: When `True`, unpack integer weights from `edge_types`; when
                `False`, emit weight 1.0 per edge.
            sum_duplicates: When `True`, sum weights of parallel edges `(u, v)`; when
                `False`, keep the maximum weight.
            drop_self_loops: When `True`, omit diagonal entries `u == v`.

        Returns:
            Square `(total_nodes, total_nodes)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix].
        """
        if len(self) == 0 or self.total_nodes == 0:
            return CSRMatrix.empty(0, 0)
        w_sh, w_mx = self._edge_weight_spec(use_weights=use_weights)
        s, e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        ip, ix, vl, _ = NativeGraph.slice_csr(
            s,
            e,
            self.edge_indptr,
            self.edge_targets,
            self.edge_types,
            symmetrize=bool(symmetrize),
            sum_duplicates=bool(sum_duplicates),
            drop_self_loops=bool(drop_self_loops),
            weight_shift=w_sh,
            weight_max=w_mx,
        )
        return CSRMatrix(e - s, e - s, ip, ix, vl)

    # Batch Constructors & Slicing -------------------------------------------------------------------------------------
    @classmethod
    def from_csr(
        cls, csr: CSRMatrix, *, node_types: IntSeq | None = None, directed: bool = True, weight_scale: float = 1.0
    ) -> Self:
        r"""Construct a 1-graph `Graphs` batch from a square positive-weight [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Quantizes positive entries via `round(value * weight_scale)` into the packed
        `Edge.WEIGHT` bitfield (clamped to $[1, \text{Edge.WEIGHT.max\_val}]$) for graph
        clustering with [`LeidenClusterer`][baclib.graph.clustering.LeidenClusterer] or
        [`MarkovClusterer`][baclib.graph.clustering.MarkovClusterer].

        Args:
            csr: Square `(N, N)` sparse adjacency matrix.
            node_types: Optional length-`N` packed vertex attribute words (all 1 when
                `None`).
            directed: When `True`, preserve edge orientation; when `False`, symmetrize
                by taking the maximum and expand undirected edges into symmetric CSR pairs.
            weight_scale: Multiplicative scale applied before rounding weights to integer
                bitfield values (for example, 1000.0 for similarities in $[0, 1]$).

        Returns:
            1-graph batch of type `cls` (or `cls.empty()` if `csr.n_rows == 0`).

        Raises:
            ValueError: If `csr` is not square or `node_types` length mismatches `N`.
        """
        if csr.n_rows != csr.n_cols:
            raise ValueError(f"Graphs.from_csr requires a square CSRMatrix, got shape {csr.shape}.")
        if (n := csr.n_rows) == 0:
            return cls.empty()
        row_ids = np.repeat(np.arange(n, dtype=np.int32), np.diff(csr.indptr))
        if not directed and csr.nnz > 0:
            sym = CSRMatrix.from_coo(
                n,
                n,
                np.ascontiguousarray(np.concatenate((row_ids, csr.indices)), dtype=np.int32),
                np.ascontiguousarray(np.concatenate((csr.indices, row_ids)), dtype=np.int32),
                np.ascontiguousarray(np.concatenate((csr.values, csr.values)), dtype=np.float64),
                dup_op="max",
            )
            row_ids, csr = np.repeat(np.arange(n, dtype=np.int32), np.diff(sym.indptr)), sym
        keep = (csr.values > 0.0) & (True if directed else (row_ids <= csr.indices))
        if not np.any(keep):
            return cls.from_coo(n, Types.EMPTY_U32, Types.EMPTY_U32, node_types=node_types, directed=directed)
        w_int = np.clip(np.rint(csr.values[keep] * float(weight_scale)), 1.0, float(Edge.WEIGHT.max_val)).astype(
            np.uint32
        )
        et = Edge.WEIGHT.pack_array(w_int) | np.uint32(Edge.DIRECTED.encode(int(bool(directed))))
        return cls.from_coo(
            n,
            row_ids[keep],
            csr.indices[keep],
            et,
            node_types=node_types,
            directed=directed,
            expand_undirected=not directed,
        )

    @classmethod
    def from_coo(
        cls,
        num_nodes: int,
        sources: IntSeq,
        targets: IntSeq,
        edge_types: IntSeq | None = None,
        *,
        node_types: IntSeq | None = None,
        directed: bool = True,
        expand_undirected: bool = True,
    ) -> Self:
        r"""Construct a 1-graph `Graphs` batch from a [Coordinate list](https://en.wikipedia.org/wiki/Sparse_matrix#Coordinate_list_(COO)) (COO) edge list in $O(E \log E)$ time.

        Args:
            num_nodes: Number of vertices $V \ge 0$.
            sources: Source vertex indices in $[0, \text{num\_nodes})$.
            targets: Target vertex indices matching `sources`.
            edge_types: Optional packed 32-bit edge payloads matching `sources`
                (unit-weight edges oriented by `directed` when `None`).
            node_types: Optional packed 32-bit vertex words of length `num_nodes` (all 1
                when `None`).
            directed: Default orientation flag when `edge_types` is `None`.
            expand_undirected: When `True`, mirror undirected edges (`DIRECTED == 0` and
                `u != v`) into both [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
                directions.

        Returns:
            1-graph batch of type `cls` (or `cls.empty()` if `num_nodes == 0`).

        Raises:
            ValueError: If `num_nodes < 0` or input array lengths mismatch.
        """
        if (n := int(num_nodes)) < 0:
            raise ValueError(f"num_nodes must be >= 0, got {n}.")
        if n == 0:
            return cls.empty()
        nt = np.ones(n, dtype=np.uint32) if node_types is None else np.ascontiguousarray(node_types, dtype=np.uint32)
        if len(nt) != n:
            raise ValueError(f"node_types length ({len(nt)}) must match num_nodes ({n}).")
        src, dst = np.ascontiguousarray(sources, dtype=np.uint32), np.ascontiguousarray(targets, dtype=np.uint32)
        if (m := len(src)) != len(dst):
            raise ValueError(f"sources ({m}) and targets ({len(dst)}) must have equal length.")
        def_et = np.uint32(Edge.WEIGHT.encode(1) | Edge.DIRECTED.encode(int(bool(directed))))
        et = (
            np.full(m, def_et, dtype=np.uint32)
            if edge_types is None
            else np.ascontiguousarray(edge_types, dtype=np.uint32)
        )
        if len(et) != m:
            raise ValueError(f"edge_types length ({len(et)}) must match edges length ({m}).")
        if m == 0:
            return cls._make_single(nt, np.zeros(n + 1, dtype=np.uint32), Types.EMPTY_U32, Types.EMPTY_U32)
        ip, tg, et_out = cls._coo_to_csr(n, src, dst, et, expand_undirected=expand_undirected)
        return cls._make_single(nt, ip, tg, et_out)

    @classmethod
    def _default_extra_fields(cls, n_nodes: int, n_recs: int, n_edges: int = 0) -> dict[str, Any]:
        counts = (
            *((k, n_nodes) for k in cls._node_fields if k in cls._field_dtypes),
            *((k, n_edges) for k in cls._edge_fields if k in cls._field_dtypes),
            *((k, n_recs) for k in cls._record_fields),
            *((k, 0) for k in cls._shared_fields if k in cls._field_dtypes),
        )
        return {
            **{f: cls._zero_field_array(cls, f, n) for f, n in counts},
            **{ip_f: np.zeros(n_recs + 1, dtype=cls._field_dtypes[ip_f]) for ip_f, _ in cls._aux_indptr_fields},
            **{f: c.empty() for f, c in cls._nested_fields.items()},
        }

    @classmethod
    def _make_single(
        cls, nt: Types.UInt32Array, ip: Types.UInt32Array, tg: Types.UInt32Array, et: Types.UInt32Array
    ) -> Self:
        base = dict(zip(cls._GRAPH_FIELDS, (nt, np.array([0, len(nt)], dtype=np.uint32), ip, tg, et), strict=True))
        return cls(**base, **cls._default_extra_fields(len(nt), 1, len(tg)))

    @classmethod
    def _empty_graph_base(cls) -> dict[str, Any]:
        e0, z1 = Types.EMPTY_U32, Types.ZERO_INDPTR_U32
        return dict(zip(cls._GRAPH_FIELDS, (e0, z1, z1, e0, e0), strict=True))

    @classmethod
    def empty(cls) -> Self:
        """Construct an empty 0-graph batch of type `cls` with canonical zero indptrs."""
        return cls(**cls._empty_graph_base(), **cls._default_extra_fields(0, 0))

    def _empty_preserving_shared(self) -> Self:
        kw = {**self._empty_graph_base(), **self._default_extra_fields(0, 0)}
        kw.update({f: getattr(self, f) for f in self._shared_fields})
        return type(self)(**kw)

    @classmethod
    def concat(cls, batches: Iterable[Self], *, _copy_single: bool = False) -> Self:
        r"""Concatenate an iterable of `Graphs` batches into one contiguous [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) batch.

        Rebases `node_offsets`, `edge_indptr`, and global `edge_targets` across all
        non-empty input batches while concatenating aligned per-node, per-edge, and
        per-record fields and preserving shared metadata tables.

        Args:
            batches: Iterable of `Graphs` batches of type `cls` to concatenate.

        Returns:
            Single contiguous batch of type `cls` containing all input graphs in order.
        """
        all_b = list(batches)
        if not (bl := [b for b in all_b if len(b) > 0]):
            return all_b[0]._empty_preserving_shared() if all_b else cls.empty()
        if len(bl) == 1 and not _copy_single:
            return bl[0]
        kw: dict[str, Any] = dict(zip(cls._GRAPH_FIELDS, cls._concat_soa_base(bl), strict=True))
        spans = [(b, s, e) for b in bl if (e := int(b.node_offsets[-1])) > (s := int(b.node_offsets[0]))]
        e_spans = [(b, es, ee) for b, s, e in spans if (ee := int(b.edge_indptr[e])) > (es := int(b.edge_indptr[s]))]
        for fields, sp in ((cls._node_fields, spans), (cls._edge_fields, e_spans)):
            for f in fields:
                if f in cls._field_dtypes:
                    kw[f] = np.concatenate([getattr(b, f)[a:z] for b, a, z in sp]) if sp else getattr(bl[0], f)[:0]
                elif sp and any(len(getattr(b, f)) > 0 for b, _, _ in sp):
                    cc = cls._nested_fields[f]
                    parts = [
                        c[a:z] if len(c := getattr(b, f)) else cls._placeholder_node_batch(cc, z - a) for b, a, z in sp
                    ]
                    kw[f] = cc.concat(parts)
                else:
                    kw[f] = cls._nested_fields[f].empty()
        kw.update({f: np.concatenate([getattr(b, f) for b in bl]) for f in cls._record_fields})
        kw.update({f: getattr(bl[0], f) for f in cls._shared_fields if f in cls._field_dtypes})
        for ip_f, ch_f in cls._aux_indptr_fields:
            cc = cls._nested_fields[ch_f]
            p_sp = [
                getattr(b, ch_f)[s:e] for b in bl if (e := int(getattr(b, ip_f)[-1])) > (s := int(getattr(b, ip_f)[0]))
            ]
            kw[ch_f] = cc.concat(p_sp) if p_sp else cc.empty()
            kw[ip_f] = np.cumulative_sum(
                np.concatenate([np.diff(getattr(b, ip_f)) for b in bl]),
                dtype=cls._field_dtypes[ip_f],
                include_initial=True,
            )
        skip_n = cls._node_fields_set | cls._edge_fields_set | cls._aux_child_set
        for f, cc in cls._nested_fields.items():
            if f not in skip_n:
                kw[f] = (
                    getattr(bl[0], f)
                    if f in cls._shared_fields_set
                    else (cc.concat([getattr(b, f) for b in bl]) if any(len(getattr(b, f)) for b in bl) else cc.empty())
                )
        return cls(**kw)

    @classmethod
    def random(
        cls,
        n_graphs: int = 10,
        n_nodes: int | tuple[int, int] = (5, 15),
        p: float = 0.25,
        *,
        n_node_types: int = 8,
        n_edge_types: int = 4,
        directed: bool = True,
        allow_self_loops: bool = False,
        rng: np.random.Generator | int | None = None,
    ) -> Self:
        r"""Sample a batch of [Erdős-Rényi](https://en.wikipedia.org/wiki/Erd%C5%91s%E2%80%93R%C3%A9nyi_model) random graphs $G(n, p)$ with random node types and edge weights.

        Args:
            n_graphs: Number of random graphs to generate.
            n_nodes: Fixed vertex count per graph or inclusive `(min_nodes, max_nodes)`
                uniform range.
            p: Independent edge inclusion probability $p \in [0, 1]$.
            n_node_types: Number of discrete positive node-type IDs ($1 \dots \text{n\_node\_types}$).
            n_edge_types: Maximum random integer edge weight ($1 \dots \text{n\_edge\_types}$).
            directed: Whether generated edges are directed (`True`) or undirected (`False`).
            allow_self_loops: When `True`, permit diagonal edges `u == u`.
            rng: Optional [NumPy](https://numpy.org/) `Generator`, integer seed, or `None`.

        Returns:
            Batch of `n_graphs` sampled graphs of type `cls`.

        Raises:
            ValueError: If `n_graphs < 0`, `p` is outside $[0, 1]$, type counts are less
                than 1, or `n_nodes` bounds are invalid.
        """
        if n_graphs < 0 or not (0.0 <= p <= 1.0) or n_node_types < 1 or n_edge_types < 1:
            raise ValueError("Invalid Erdős-Rényi parameters.")
        if n_graphs == 0:
            return cls.empty()
        gen = np.random.default_rng(rng)
        is_int = isinstance(n_nodes, (int, np.integer))
        min_n, max_n = (int(n_nodes), int(n_nodes)) if is_int else (int(n_nodes[0]), int(n_nodes[1]))
        if min_n < 0 or max_n < min_n:
            raise ValueError(f"Invalid n_nodes specification: {n_nodes}.")
        node_lens = (
            np.full(n_graphs, min_n, dtype=np.uint32)
            if is_int
            else gen.integers(min_n, max_n + 1, size=n_graphs, dtype=np.uint32)
        )
        dir_bit, e0, z1 = np.uint32(Edge.DIRECTED.encode(int(bool(directed)))), Types.EMPTY_U32, Types.ZERO_INDPTR_U32
        parts: list[Self] = []
        for nv in node_lens.tolist():
            if nv == 0:
                parts.append(cls._make_single(e0, z1, e0, e0))
                continue
            nt = gen.integers(1, n_node_types + 1, size=nv, dtype=np.uint32)
            mask = gen.random((nv, nv)) < p
            if not directed:
                mask = np.triu(mask, k=0 if allow_self_loops else 1)
            elif not allow_self_loops:
                np.fill_diagonal(mask, False)
            u_idx, v_idx = np.nonzero(mask)
            w = gen.integers(1, n_edge_types + 1, size=len(u_idx), dtype=np.uint32)
            et = Edge.WEIGHT.pack_array(w) | dir_bit
            parts.append(
                cls.from_coo(nv, u_idx, v_idx, et, node_types=nt, directed=directed, expand_undirected=not directed)
            )
        return cls.concat(parts)

    def _slice_span(self, start: int, stop: int) -> Self:
        nt, ip, tg, et = self.node_types, self.edge_indptr, self.edge_targets, self.edge_types
        kw: dict[str, Any] = dict(
            zip(self._GRAPH_FIELDS, (nt, self.node_offsets[start : stop + 1], ip, tg, et), strict=True)
        )
        for f in (*self._node_fields, *self._edge_fields, *(k for k in self._shared_fields if k in self._field_dtypes)):
            kw[f] = getattr(self, f)
        for f in self._record_fields:
            kw[f] = getattr(self, f)[start:stop]
        skip_nested = self._node_fields_set | self._edge_fields_set | self._aux_child_set
        for f in self._nested_fields:
            if f not in skip_nested:
                kw[f] = getattr(self, f) if f in self._shared_fields_set else getattr(self, f)[start:stop]
        return type(self)(**kw)

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        if isinstance(item, slice) and item.step in (None, 1):
            start, stop, _ = item.indices(len(self))
            return self._empty_preserving_shared() if stop <= start else self._slice_span(start, stop)
        if len(indices := self._normalize_indices(item)) == 0:
            return self._empty_preserving_shared()
        return type(self).concat((self._slice_span(int(i), int(i) + 1) for i in indices), _copy_single=True)

    def _filter_edge_weights(
        self, valid_e: Types.BoolArray, et: Types.UInt32Array, min_edge_weight: int
    ) -> Types.BoolArray:
        if (min_w := max(int(min_edge_weight), 1)) <= 1:
            return valid_e
        w_shift, w_max = self._edge_weight_spec(use_weights=True)
        if w_shift < 0:
            return np.zeros_like(valid_e)
        return valid_e & (np.maximum((et >> np.uint32(w_shift)) & np.uint32(w_max), np.uint32(1)) >= np.uint32(min_w))

    def subgraph(
        self,
        nodes: Types.BoolArray | IntSeq,
        *,
        remove_self_loops: bool = False,
        min_edge_weight: int = 1,
        drop_isolated: bool = False,
    ) -> Self:
        r"""Extract the vertex-induced subgraph over `nodes` across all graphs in the batch.

        Retains vertices selected by `nodes` and all intra-graph edges whose endpoints are
        retained, remaps vertex indices and
        [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
        pointers compactly in $O(V + E)$ time, and slices aligned subclass per-node and
        per-edge fields in lockstep.

        Args:
            nodes: Boolean mask of length `total_nodes` or sequence of active vertex
                indices in $[0, \text{total\_nodes})$ to keep.
            remove_self_loops: When `True`, exclude edges with `u == v`.
            min_edge_weight: Minimum unpacked integer edge weight required to retain an
                edge.
            drop_isolated: When `True`, drop retained vertices that have zero incident
                edges after edge filtering.

        Returns:
            Induced subgraph batch of the same `Graphs` subclass and length `len(self)`.

        Raises:
            ValueError: If a boolean mask is not 1D or does not match `total_nodes`.
            IndexError: If any integer vertex index is outside $[0, \text{total\_nodes})$.
        """
        if len(self) == 0:
            return self._empty_preserving_shared()
        n_s, n_e, e_s, e_e = self._spans()
        n_total = n_e - n_s
        arr = np.asarray(nodes)
        if arr.dtype == np.bool_:
            if arr.ndim != 1 or len(arr) != n_total:
                raise ValueError(f"Boolean node mask length ({len(arr)}) must match total_nodes ({n_total}).")
            keep_mask = np.ascontiguousarray(arr, dtype=np.bool_)
        else:
            idx_arr = np.asarray(arr, dtype=np.int64).ravel()
            if len(idx_arr) > 0 and (int(np.min(idx_arr)) < 0 or int(np.max(idx_arr)) >= n_total):
                raise IndexError(f"Node indices out of bounds for batch with total_nodes={n_total}.")
            keep_mask = np.zeros(n_total, dtype=np.bool_)
            keep_mask[idx_arr] = True
        if n_total == 0:
            e, no = Types.EMPTY_U32, np.zeros(len(self) + 1, dtype=np.uint32)
            return self._rebuild_subgraph(e, no, Types.ZERO_INDPTR_U32, e, e, Types.EMPTY_I64)
        old_ptr = (self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)).astype(np.int64)
        row_u = np.repeat(np.arange(n_total, dtype=np.int64), np.diff(old_ptr))
        col_v, et = self.edge_targets[e_s:e_e].astype(np.int64) - n_s, self.edge_types[e_s:e_e]
        node_g, safe_v = self.graph_indices, np.clip(col_v, 0, n_total - 1)
        valid_e = (
            (col_v >= 0) & (col_v < n_total) & (node_g[row_u] == node_g[safe_v]) & keep_mask[row_u] & keep_mask[safe_v]
        )
        if remove_self_loops:
            valid_e &= row_u != col_v
        valid_e = self._filter_edge_weights(valid_e, et, min_edge_weight)
        eff_keep = keep_mask
        if drop_isolated:
            eff_keep = np.zeros(n_total, dtype=np.bool_)
            eff_keep[row_u[valid_e]] = eff_keep[col_v[valid_e]] = True
        kept_loc = np.flatnonzero(eff_keep)
        kept_global = kept_loc + n_s
        old_to_new = np.cumsum(eff_keep, dtype=np.uint32) - np.uint32(1)
        new_offs = np.cumulative_sum(eff_keep, dtype=np.uint32, include_initial=True)[
            (self.node_offsets - self.node_offsets[0]).astype(np.int64)
        ]
        e_csum = np.cumulative_sum(valid_e, dtype=np.uint32, include_initial=True)
        new_ip = np.cumulative_sum(
            e_csum[old_ptr[kept_loc + 1]] - e_csum[old_ptr[kept_loc]], dtype=np.uint32, include_initial=True
        )
        kept_e = np.flatnonzero(valid_e).astype(np.int64) + e_s
        return self._rebuild_subgraph(
            self.node_types[kept_global], new_offs, new_ip, old_to_new[col_v[valid_e]], et[valid_e], kept_global, kept_e
        )

    def subgraphs(
        self,
        subsets: Sequence[IntSeq] | Clusters | None = None,
        *,
        remove_self_loops: bool = False,
        min_edge_weight: int = 1,
    ) -> Self:
        r"""Partition or project `self` into a new multi-record batch of vertex-induced subgraphs.

        Creates one output graph record per vertex subset in `subsets`, copying per-node,
        per-edge, and parent per-record metadata cleanly into a single contiguous
        [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
        batch. When `subsets` is `None`, splits every graph into its weakly
        [`connected_components`][baclib.graph.models.Graphs.connected_components] in
        $O(V + E)$ time.

        Args:
            subsets: Optional [`Clusters`][baclib.math.clustering.Clusters] partition or
                sequence of active vertex index sequences in $[0, \text{total\_nodes})$.
                Each non-empty subset must contain unique vertices belonging to a single
                source graph in `self`; overlapping subsets across distinct output records
                are supported. When `None`, defaults to all weakly connected components.
            remove_self_loops: When `True`, exclude edges with `u == v`.
            min_edge_weight: Minimum unpacked integer edge weight required to retain an
                edge.

        Returns:
            New batch of type `type(self)` with one record per requested subset.

        Raises:
            IndexError: If any vertex index lies outside $[0, \text{total\_nodes})$.
            ValueError: If a subset mixes vertices from distinct source graphs or repeats a
                vertex within the same subset.
        """
        if subsets is None:
            if len(self) == 0 or self.total_nodes == 0:
                return self._empty_preserving_shared()
            n_comps, local_lbl = self.connected_components()
            comp_base = np.repeat(
                np.cumulative_sum(n_comps, dtype=np.int32, include_initial=True)[:-1], self.node_lengths
            )
            subsets = Clusters.from_labels(local_lbl + comp_base)
        if (k := len(subsets)) == 0:
            return self._empty_preserving_shared()
        if isinstance(subsets, Clusters):
            sub_lens = subsets.lengths.astype(np.int32, copy=False)
            v_out = int(np.sum(sub_lens))
            flat_idx = Native.ragged_expand_indices(
                subsets.offsets, RaggedBatch.lengths_to_offsets(sub_lens), sub_lens, np.arange(k, dtype=np.int32), v_out
            )
            flat_loc = subsets.members[flat_idx].astype(np.int64, copy=False)
        else:
            parts = [np.asarray(s, dtype=np.int64).ravel() for s in subsets]
            sub_lens = np.array([len(p) for p in parts], dtype=np.int32)
            v_out = int(np.sum(sub_lens))
            flat_loc = np.concatenate(parts) if v_out > 0 else Types.EMPTY_I64
        n_s, n_e, e_s, e_e = self._spans()
        n_total, new_no = n_e - n_s, np.cumulative_sum(sub_lens, dtype=np.uint32, include_initial=True)
        if v_out == 0:
            e = Types.EMPTY_U32
            return self._rebuild_subgraph(
                e, new_no, Types.ZERO_INDPTR_U32, e, e, Types.EMPTY_I64, Types.EMPTY_I64, np.zeros(k, dtype=np.int64)
            )
        if int(np.min(flat_loc)) < 0 or int(np.max(flat_loc)) >= n_total:
            raise IndexError(f"Subgraph vertex indices out of bounds for batch with total_nodes={n_total}.")
        out_sub = np.repeat(np.arange(k, dtype=np.int64), sub_lens)
        vert_g = self.graph_indices.astype(np.int64, copy=False)[flat_loc]
        parent_g, nz = np.zeros(k, dtype=np.int64), sub_lens > 0
        parent_g[nz] = vert_g[new_no[:-1][nz].astype(np.int64)]
        if np.any(vert_g != parent_g[out_sub]):
            raise ValueError("Each subgraph subset must draw vertices from a single source graph.")
        pair_keys = (out_sub.astype(np.uint64) << np.uint64(32)) | flat_loc.astype(np.uint64)
        sort_ord = np.argsort(pair_keys)
        sorted_keys = pair_keys[sort_ord]
        if v_out > 1 and np.any(sorted_keys[1:] == sorted_keys[:-1]):
            raise ValueError("Duplicate vertex index within a subgraph subset.")
        old_ptr = (self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)).astype(np.int32)
        cand_deg, kept_global = np.diff(old_ptr)[flat_loc], flat_loc + n_s
        cand_e_loc = Native.ragged_expand_indices(
            old_ptr[:-1],
            RaggedBatch.lengths_to_offsets(cand_deg),
            cand_deg,
            flat_loc.astype(np.int32),
            int(np.sum(cand_deg)),
        )
        cand_u_out = np.repeat(np.arange(v_out, dtype=np.int64), cand_deg)
        cand_v_loc = self.edge_targets[e_s:e_e][cand_e_loc].astype(np.int64) - n_s
        cand_et = self.edge_types[e_s:e_e][cand_e_loc]
        q_keys = (out_sub[cand_u_out].astype(np.uint64) << np.uint64(32)) | np.clip(cand_v_loc, 0, n_total - 1).astype(
            np.uint64
        )
        s_pos = np.minimum(np.searchsorted(sorted_keys, q_keys), v_out - 1)
        valid_e = (cand_v_loc >= 0) & (cand_v_loc < n_total) & (sorted_keys[s_pos] == q_keys)
        new_tg_all = sort_ord[s_pos].astype(np.uint32, copy=False)
        if remove_self_loops:
            valid_e &= cand_u_out != new_tg_all
        valid_e = self._filter_edge_weights(valid_e, cand_et, min_edge_weight)
        new_ip = np.cumulative_sum(
            np.bincount(cand_u_out[valid_e], minlength=v_out), dtype=np.uint32, include_initial=True
        )
        nt_k, tg_k, et_k = self.node_types[kept_global], new_tg_all[valid_e], cand_et[valid_e]
        kept_e = cand_e_loc[valid_e].astype(np.int64) + e_s
        return self._rebuild_subgraph(nt_k, new_no, new_ip, tg_k, et_k, kept_global, kept_e, parent_g)

    def _resolve_node_mask(self, node_mask: int | None = None) -> np.uint32:
        if node_mask is not None:
            return np.uint32(int(node_mask) & 0xFFFFFFFF)
        m = int(self._type_mask)
        if m == 0xFFFFFFFF and self._view_type is not None:
            m = int(getattr(self._view_type, "_type_mask", 0xFFFFFFFF))
        return np.uint32(m & 0xFFFFFFFF)

    def _resolve_edge_mask(self, edge_mask: int | None = None) -> np.uint32:
        m = self._edge_cls._match_mask if edge_mask is None else int(edge_mask)
        return np.uint32(m & 0xFFFFFFFF)

    def quotient(self, node_mask: int | None = None, *, accumulate_weights: bool = False) -> QuotientGraphs:
        r"""Collapse all graphs in `self` into a single [quotient graph](https://en.wikipedia.org/wiki/Quotient_graph) $G / {\sim}$ grouped by masked node types.

        Equivalence classes are formed by `node_type & node_mask`, merging every occurrence
        of the same gene family, metabolite species, or taxon ID across the batch into one
        quotient vertex and aggregating parallel edges into edge weights.

        Args:
            node_mask: Optional 32-bit bitmask applied to `node_types` to define vertex
                equivalence classes (uses the batch `_type_mask` when `None`).
            accumulate_weights: When `True`, sum unpacked edge weights across merged edges;
                when `False`, count distinct merged edge occurrences.

        Returns:
            1-graph [`QuotientGraphs`][baclib.graph.models.QuotientGraphs] batch with
            per-vertex occurrence counts (`node_counts`), distinct source-graph prevalence
            (`graph_counts`), and total collapsed graph count (`source_counts`).

        Examples:
            ```python
            import numpy as np
            from baclib.graph.models import Graphs

            g1 = Graphs.from_coo(2, [0], [1], node_types=[10, 20])
            g2 = Graphs.from_coo(2, [0], [1], node_types=[10, 30])
            q = Graphs.concat([g1, g2]).quotient()
            assert q.total_nodes == 3
            assert np.array_equal(q.node_counts, [2, 1, 1])
            assert np.array_equal(q.graph_counts, [2, 1, 1])
            ```
        """
        mask_u32, acc_w = self._resolve_node_mask(node_mask), bool(accumulate_weights)
        w_shift, w_max = self._edge_weight_spec(use_weights=acc_w)
        n_s, n_e, e_s, e_e = self._spans()
        total_v, src_cnt = n_e - n_s, np.array([len(self)], dtype=np.uint32)
        if total_v == 0:
            e, no = Types.EMPTY_U32, np.zeros(2, dtype=np.uint32)
            return QuotientGraphs(e, no, Types.ZERO_INDPTR_U32, e, e, e, e, src_cnt)
        q_nodes, inv_idx, q_nc_i64 = np.unique(
            self.node_types[n_s:n_e] & mask_u32, return_inverse=True, return_counts=True
        )
        num_q, q_nc = len(q_nodes), q_nc_i64.astype(np.uint32)
        g_ids = self.graph_indices.astype(np.uint64)
        uniq_pairs = np.unique((inv_idx.astype(np.uint64) << np.uint64(32)) | g_ids) >> np.uint64(32)
        q_gc = np.bincount(uniq_pairs, minlength=num_q).astype(np.uint32)
        q_ip, q_tg, q_ty = np.zeros(num_q + 1, dtype=np.uint32), Types.EMPTY_U32, Types.EMPTY_U32
        if e_e > e_s:
            u_loc = np.repeat(np.arange(total_v, dtype=np.int32), np.diff(self.edge_indptr[n_s : n_e + 1]))
            v_loc, et = self.edge_targets[e_s:e_e].astype(np.int32) - n_s, self.edge_types[e_s:e_e]
            keep = (v_loc >= 0) & (v_loc < total_v) & ((Edge.DIRECTED.extract_array(et) != 0) | (u_loc <= v_loc))
            if np.any(keep):
                et_k = et[keep]
                vals = (
                    np.maximum((et_k >> np.uint32(w_shift)) & np.uint32(w_max), np.uint32(1)).astype(np.float64)
                    if (acc_w and w_shift >= 0)
                    else np.ones(len(et_k), dtype=np.float64)
                )
                u_q = np.ascontiguousarray(inv_idx[u_loc[keep]], dtype=np.int32)
                v_q = np.ascontiguousarray(inv_idx[v_loc[keep]], dtype=np.int32)
                c_csr = CSRMatrix.from_coo(num_q, num_q, u_q, v_q, vals, dup_op="sum")
                w_pack = np.clip(np.rint(c_csr.values), 1.0, float(Edge.WEIGHT.max_val)).astype(np.uint32)
                q_ip, q_tg = c_csr.indptr.astype(np.uint32), c_csr.indices.astype(np.uint32)
                q_ty = Edge.WEIGHT.pack_array(w_pack) | np.uint32(Edge.DIRECTED.encode(1))
        return QuotientGraphs(q_nodes, np.array([0, num_q], dtype=np.uint32), q_ip, q_tg, q_ty, q_nc, q_gc, src_cnt)

    @classmethod
    def _concat_soa_base(
        cls, batches: Sequence[Any]
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        if not batches:
            return Types.EMPTY_U32, Types.ZERO_INDPTR_U32, Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32
        node_c, ptr_c, tgt_c, et_c = [], [], [], []
        new_no = np.zeros(sum(len(b) for b in batches) + 1, dtype=np.uint32)
        n_sh = e_sh = g_cur = 0
        for b in batches:
            n_g = len(b)
            n_s, n_e = int(b.node_offsets[0]), int(b.node_offsets[-1])
            e_s, e_e = int(b.edge_indptr[n_s]), int(b.edge_indptr[n_e])
            if n_e > n_s:
                node_c.append(b.node_types[n_s:n_e])
                ptr_c.append((b.edge_indptr[n_s + 1 : n_e + 1] - np.uint32(e_s)) + np.uint32(e_sh))
            if e_e > e_s:
                et_c.append(b.edge_types[e_s:e_e])
                sh = n_sh - n_s
                tg = b.edge_targets[e_s:e_e]
                tgt_c.append(tg if sh == 0 else (tg.astype(np.int64) + sh).astype(np.uint32))
            if n_g > 0:
                new_no[g_cur + 1 : g_cur + 1 + n_g] = (b.node_offsets[1:] - np.uint32(n_s)) + np.uint32(n_sh)
                g_cur += n_g
            n_sh += n_e - n_s
            e_sh += e_e - e_s
        new_ip, e0 = np.zeros(n_sh + 1, dtype=np.uint32), Types.EMPTY_U32
        if ptr_c:
            new_ip[1:] = np.concatenate(ptr_c)
        nt = np.concatenate(node_c) if node_c else e0
        return nt, new_no, new_ip, (np.concatenate(tgt_c) if tgt_c else e0), (np.concatenate(et_c) if et_c else e0)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}({len(self):,} items | {self.total_nodes:,} nodes, {self.total_edges:,} edges)"
        )


class QuotientGraph[B: QuotientGraphs[Any] = Any](Graph[B]):
    r"""Zero-copy [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))-backed scalar cursor view of a collapsed [quotient graph](https://en.wikipedia.org/wiki/Quotient_graph) $G / {\sim}$ in [`QuotientGraphs`][baclib.graph.models.QuotientGraphs].

    Exposes zero-copy per-equivalence-class occurrence counts (`node_counts`) and
    distinct source-graph prevalence counts (`graph_counts`) alongside standard CSR arrays.
    """

    __slots__ = ()

    @property
    def node_counts(self) -> Types.UInt32Array:
        """Total vertex multiplicity collapsed into each quotient vertex."""
        return self._node_slice(self._batch.node_counts)

    @property
    def graph_counts(self) -> Types.UInt32Array:
        """Number of distinct input graphs containing each quotient vertex."""
        return self._node_slice(self._batch.graph_counts)


class QuotientGraphs[T: QuotientGraph = QuotientGraph](Graphs[T]):
    r"""[CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) [Structure of arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) batch for collapsed [quotient graphs](https://en.wikipedia.org/wiki/Quotient_graph) produced by [`Graphs.quotient`][baclib.graph.models.Graphs.quotient].

    Stores a consensus graph where each vertex represents a unique masked `node_type`
    equivalence class across one or more input graphs, tracking both total occurrence
    multiplicity and graph-level prevalence (such as core versus accessory gene frequency
    in a pangenome synteny graph).

    Attributes:
        node_counts: Total number of source vertices merged into each quotient vertex.
        graph_counts: Number of distinct source graphs contributing to each quotient vertex.
        source_counts: Per-record total number of source graphs collapsed into each
            quotient graph.
    """

    _node_fields: ClassVar[tuple[str, ...]] = ("node_counts", "graph_counts")
    _view_type: ClassVar[type[Any] | None] = QuotientGraph

    node_counts: Types.UInt32Array
    graph_counts: Types.UInt32Array
    source_counts: Types.UInt32Array
