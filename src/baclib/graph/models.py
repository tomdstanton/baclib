"""Core CSR-native graph representations, bitfield packing, and vectorized SoA containers."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.graph import NativeGraph
from baclib.arrow import Arrow
from baclib.bitfield import BitField, BitPacked
from baclib.math.sparse import CSRMatrix
from baclib.struct import Batch, Column, RaggedBatch, Struct, View
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class Node(BitPacked, total_bits=32):
    r"""32-bit bit-packed integer representing a graph node."""

    __slots__ = ()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({int(self)})"


class Edge(BitPacked, total_bits=64):
    r"""64-bit bit-packed integer representing a graph edge (`(source, target)` + 32-bit attribute payload)."""

    __slots__ = ()
    DIRECTED = BitField(shift=0, width=1)
    WEIGHT = BitField(shift=1, width=31)
    SOURCE = BitField(shift=32, width=16)
    TARGET = BitField(shift=48, width=16)
    _match_mask: ClassVar[int] = 0

    def __new__(
        cls,
        source: int = 0,
        target: int | None = None,
        edge_type: int | None = None,
        *,
        directed: bool = True,
        weight: int = 1,
    ) -> Self:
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
        if not use_weights or (bf := cls._fields.get("WEIGHT")) is None:
            return -1, 0
        return bf.shift, bf.max_val

    @property
    def source(self) -> int:
        return Edge.SOURCE.extract(int(self))

    @property
    def target(self) -> int:
        return Edge.TARGET.extract(int(self))

    @property
    def directed(self) -> bool:
        return bool(Edge.DIRECTED.extract(int(self)))

    @property
    def weight(self) -> int:
        return 1 if (bf := type(self)._fields.get("WEIGHT")) is None else bf.extract(int(self))

    @property
    def edge_type(self) -> int:
        return self.type_id

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.source}{'->' if self.directed else '--'}{self.target}, edge_type=0x{self.edge_type:x})"


class Graph[B: Graphs[Any] = Any](View[B]):
    r"""Zero-copy CSR-backed cursor view representing a single graph."""

    __slots__ = ()
    _CSR_VIEW_FIELDS: ClassVar[tuple[str, ...]] = ("node_types", "edge_indptr", "edge_targets", "edge_types")
    _view_fields: ClassVar[tuple[str, ...]] = _CSR_VIEW_FIELDS
    _node_cls: ClassVar[type[Any]] = Node
    _edge_cls: ClassVar[type[Edge]] = Edge
    _type_mask: ClassVar[int] = 0xFFFFFFFF

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        seen_graph = False
        extra: list[str] = []
        for base in reversed(cls.__mro__):
            if "_CSR_VIEW_FIELDS" in base.__dict__:
                seen_graph = True
                continue
            if seen_graph:
                extra.extend(
                    k for k, v in base.__dict__.items() if not k.startswith("_") and isinstance(v, (Column, property))
                )
        for k in cls.__dict__.get("_view_fields", ()):
            if k not in ("nodes", "edges") and hasattr(cls, k):
                extra.append(k)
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

    @property
    def num_nodes(self) -> int:
        n_s, n_e = self._node_span()
        return n_e - n_s

    @property
    def nnz(self) -> int:
        n_s, n_e = self._node_span()
        return int(self._batch.edge_indptr[n_e] - self._batch.edge_indptr[n_s])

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
        return self._node_slice(self._batch.node_types)

    @property
    def edge_indptr(self) -> Types.UInt32Array:
        n_s, n_e = self._node_span()
        ptr = self._batch.edge_indptr
        base = ptr[n_s]
        sl = ptr[n_s : n_e + 1]
        return sl if base == 0 else sl - base

    @property
    def edge_targets(self) -> Types.UInt32Array:
        n_s, n_e = self._node_span()
        b = self._batch
        sl = b.edge_targets[int(b.edge_indptr[n_s]) : int(b.edge_indptr[n_e])]
        return sl if n_s == 0 else sl - np.uint32(n_s)

    @property
    def edge_types(self) -> Types.UInt32Array:
        n_s, n_e = self._node_span()
        b = self._batch
        return b.edge_types[int(b.edge_indptr[n_s]) : int(b.edge_indptr[n_e])]


class Graphs[T: Graph = Graph](Batch[T]):
    r"""CSR-native Structure-of-Arrays (SoA) container for batched graph datasets."""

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
        if "__dataclass_fields__" in cls.__dict__ and "_record_fields" not in cls.__dict__:
            cls._record_fields = tuple(
                f
                for f in cls._field_dtypes
                if f not in cls._GRAPH_FIELDS
                and f not in cls._node_fields_set
                and f not in cls._edge_fields_set
                and f not in cls._aux_indptr_set
                and f not in cls._shared_fields_set
            )
        cls._record_nested_fields = {
            f: c
            for f, c in cls._nested_fields.items()
            if f not in cls._node_fields_set
            and f not in cls._edge_fields_set
            and f not in cls._aux_child_set
            and f not in cls._shared_fields_set
        }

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
        kw: dict[str, Any] = {}
        if issubclass(child_cls, RaggedBatch):
            kw["offsets"] = np.zeros(n, dtype=np.int32)
            kw["lengths"] = np.zeros(n, dtype=np.int32)
            for rf in child_cls._ragged_array_fields:
                kw[rf] = cls._zero_field_array(child_cls, rf, 0)
            for rf, sub_c in child_cls._ragged_nested_fields.items():
                kw[rf] = sub_c.empty()
            for rf in child_cls._record_fields:
                kw[rf] = cls._zero_field_array(child_cls, rf, n)
            for rf, sub_c in child_cls._record_nested_fields.items():
                kw[rf] = cls._placeholder_node_batch(sub_c, n)
        else:
            for rf in child_cls._field_dtypes:
                if rf not in child_cls._shared_fields_set:
                    kw[rf] = cls._zero_field_array(child_cls, rf, n)
            for rf, sub_c in child_cls._nested_fields.items():
                if rf not in child_cls._shared_fields_set:
                    kw[rf] = cls._placeholder_node_batch(sub_c, n)
        if child_cls._shared_fields:
            proto = child_cls.empty()
            for sf in child_cls._shared_fields:
                kw[sf] = getattr(proto, sf)
        return child_cls(**kw)

    def _container_eq(self, other: object) -> bool:
        if type(self) is not type(other) or not isinstance(other, Graphs) or len(self) != len(other):
            return False
        if not np.array_equal(self.node_lengths, other.node_lengths) or not np.array_equal(
            self.nnz_lengths, other.nnz_lengths
        ):
            return False
        n_s1, n_e1 = int(self.node_offsets[0]), int(self.node_offsets[-1])
        n_s2, n_e2 = int(other.node_offsets[0]), int(other.node_offsets[-1])
        e_s1, e_e1 = int(self.edge_indptr[n_s1]), int(self.edge_indptr[n_e1])
        e_s2, e_e2 = int(other.edge_indptr[n_s2]), int(other.edge_indptr[n_e2])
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
                    (getattr(self, f)[e_s1:e_e1] if len(getattr(self, f)) > 0 else getattr(self, f))
                    == (getattr(other, f)[e_s2:e_e2] if len(getattr(other, f)) > 0 else getattr(other, f))
                )
                for f in self._edge_fields
            )
            and all(
                np.array_equal(np.diff(getattr(self, ip_f)), np.diff(getattr(other, ip_f)))
                and getattr(self, ch_f)[int(getattr(self, ip_f)[0]) : int(getattr(self, ip_f)[-1])]
                == getattr(other, ch_f)[int(getattr(other, ip_f)[0]) : int(getattr(other, ip_f)[-1])]
                for ip_f, ch_f in self._aux_indptr_fields
            )
            and all(Struct._arrays_equal(getattr(self, f), getattr(other, f)) for f in self._record_fields)
            and all(
                Struct._arrays_equal(getattr(self, f), getattr(other, f))
                for f in self._shared_fields
                if f in self._field_dtypes
            )
            and all(
                getattr(self, f) == getattr(other, f)
                for f in self._nested_fields
                if f not in self._node_fields_set and f not in self._edge_fields_set and f not in self._aux_child_set
            )
        )

    # Properties -------------------------------------------------------------------------------------------------------
    @property
    def total_nodes(self) -> int:
        return int(self.node_offsets[-1] - self.node_offsets[0]) if len(self.node_offsets) > 1 else 0

    @property
    def total_nnz(self) -> int:
        if len(self.node_offsets) <= 1:
            return 0
        return int(self.edge_indptr[int(self.node_offsets[-1])] - self.edge_indptr[int(self.node_offsets[0])])

    @property
    def total_edges(self) -> int:
        return 0 if len(self.node_offsets) <= 1 else int(np.sum(self.edge_lengths))

    @property
    def active_node_types(self) -> Types.UInt32Array:
        if len(self.node_offsets) <= 1:
            return Types.EMPTY_U32
        return self.node_types[int(self.node_offsets[0]) : int(self.node_offsets[-1])]

    @property
    def active_edge_types(self) -> Types.UInt32Array:
        if len(self.node_offsets) <= 1:
            return Types.EMPTY_U32
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return self.edge_types[int(self.edge_indptr[n_s]) : int(self.edge_indptr[n_e])]

    @property
    def active_edge_targets(self) -> Types.UInt32Array:
        r"""1D `uint32` array of active target node indices (`0 .. total_nodes - 1`) aligned with `active_edge_types`."""
        if len(self.node_offsets) <= 1:
            return Types.EMPTY_U32
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
        if e_s >= e_e:
            return Types.EMPTY_U32
        sl = self.edge_targets[e_s:e_e]
        return sl if n_s == 0 else sl - np.uint32(n_s)

    @property
    def edge_sources(self) -> Types.UInt32Array:
        r"""1D `uint32` array of active source node indices (`0 .. total_nodes - 1`) aligned with `active_edge_types`."""
        if len(self.node_offsets) <= 1 or self.total_nodes == 0:
            return Types.EMPTY_U32
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return np.repeat(np.arange(n_e - n_s, dtype=np.uint32), np.diff(self.edge_indptr[n_s : n_e + 1]))

    @property
    def node_lengths(self) -> Types.UInt32Array:
        return np.diff(self.node_offsets)

    @property
    def nnz_lengths(self) -> Types.UInt32Array:
        return Types.EMPTY_U32 if len(self.node_offsets) <= 1 else np.diff(self.edge_indptr[self.node_offsets])

    @property
    def edge_lengths(self) -> Types.UInt32Array:
        if len(self.node_offsets) <= 1:
            return Types.EMPTY_U32
        return NativeGraph.logical_edge_lengths(self.node_offsets, self.edge_indptr, self.edge_targets, self.edge_types)

    # Batch Topology & Transform Methods -------------------------------------------------------------------------------
    def connected_components(self) -> tuple[Types.Int32Array, Types.Int32Array]:
        n_g, n_tot = len(self), self.total_nodes
        n_comps = np.zeros(n_g, dtype=np.int32)
        if n_g == 0 or n_tot == 0:
            return n_comps, np.zeros(n_tot, dtype=np.int32)
        all_lbl, _ = self.to_csr(symmetrize=False, use_weights=False, drop_self_loops=True).connected_components(0.0)
        lens = self.node_lengths.astype(np.int64)
        nz = lens > 0
        starts = (self.node_offsets[:-1] - self.node_offsets[0]).astype(np.int64)[nz]
        local_lbl = all_lbl - np.repeat(all_lbl[starts], lens[nz])
        comp_starts = np.cumulative_sum(lens[nz], dtype=np.int64, include_initial=True)[:-1]
        n_comps[nz] = np.maximum.reduceat(local_lbl, comp_starts) + 1
        return n_comps, local_lbl

    def _rebuild_subgraph(
        self,
        nt: Types.UInt32Array,
        no: Types.UInt32Array,
        ip: Types.UInt32Array,
        tg: Types.UInt32Array,
        et: Types.UInt32Array,
        kept_global: Types.Int64Array,
        kept_edges: Types.Int64Array | None = None,
    ) -> Self:
        kw: dict[str, Any] = dict(zip(self._GRAPH_FIELDS, (nt, no, ip, tg, et), strict=True))
        kept_i32 = kept_global.astype(np.int32, copy=False)
        for f in self._node_fields:
            if f in self._field_dtypes:
                kw[f] = getattr(self, f)[kept_global]
            else:
                child = getattr(self, f)
                kw[f] = child.empty() if (len(child) == 0 or len(kept_i32) == 0) else child[kept_i32]
        ke_i32 = kept_edges.astype(np.int32, copy=False) if kept_edges is not None else None
        for f in self._edge_fields:
            if f in self._field_dtypes:
                kw[f] = getattr(self, f)[kept_edges] if kept_edges is not None else getattr(self, f)
            else:
                child = getattr(self, f)
                if ke_i32 is None:
                    kw[f] = child
                else:
                    kw[f] = child.empty() if (len(child) == 0 or len(ke_i32) == 0) else child[ke_i32]
        for ip_f, ch_f in self._aux_indptr_fields:
            kw[ip_f] = getattr(self, ip_f)
            kw[ch_f] = getattr(self, ch_f)
        for f in self._record_fields:
            kw[f] = getattr(self, f)
        for f in self._shared_fields:
            if f in self._field_dtypes:
                kw[f] = getattr(self, f)
        kw.update(self._subgraph_nested_fields(no, kept_global))
        return type(self)(**kw)

    def filter_edges(self, keep_mask: Types.BoolArray | Sequence[bool]) -> Self:
        r"""Return a new batch retaining only stored CSR edges where `keep_mask` (`len == total_nnz`) is `True`."""
        if len(self) == 0:
            return self._empty_preserving_shared()
        mask = np.ascontiguousarray(keep_mask, dtype=np.bool_)
        if mask.ndim != 1 or len(mask) != self.total_nnz:
            raise ValueError(f"keep_mask length ({len(mask)}) must match total_nnz ({self.total_nnz}).")
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
        old_ptr = (self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)).astype(np.int64)
        new_ip = np.cumulative_sum(mask, dtype=np.uint32, include_initial=True)[old_ptr]
        new_no, new_tg = self.node_offsets - np.uint32(n_s), self.edge_targets[e_s:e_e][mask] - np.uint32(n_s)
        kept_g = np.arange(n_s, n_e, dtype=np.int64)
        kept_e = np.flatnonzero(mask).astype(np.int64) + e_s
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
        r"""Return a new batch merging CSR `sources -> targets` (`0 .. total_nodes - 1`) into `self`."""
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
            u_new = np.concatenate((u_new, v_new[rev]))
            v_new = np.concatenate((v_new, u_new[: len(src)][rev]))
            et_new = np.concatenate((et_new, et_new[rev]))
        all_u = np.concatenate((self.edge_sources, u_new))
        all_v = np.concatenate((self.active_edge_targets, v_new))
        all_et = np.concatenate((self.active_edge_types, et_new))
        order = np.argsort(all_u, kind="stable")
        new_ip = np.cumulative_sum(np.bincount(all_u, minlength=n_tot), dtype=np.uint32, include_initial=True)
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return self._rebuild_subgraph(
            self.node_types[n_s:n_e].copy(),
            self.node_offsets - np.uint32(n_s),
            new_ip,
            all_v[order],
            all_et[order],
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
        if csr.n_rows != csr.n_cols:
            raise ValueError(f"Graphs.from_csr requires a square CSRMatrix, got shape {csr.shape}.")
        if (n := csr.n_rows) == 0:
            return cls.empty()
        if csr.nnz == 0:
            return cls.from_coo(n, Types.EMPTY_U32, Types.EMPTY_U32, node_types=node_types, directed=directed)
        row_ids = np.repeat(np.arange(n, dtype=np.int32), np.diff(csr.indptr))
        if directed:
            keep = csr.values > 0.0
            u_idx, v_idx, weights = row_ids[keep], csr.indices[keep], csr.values[keep]
        else:
            r2 = np.ascontiguousarray(np.concatenate((row_ids, csr.indices)), dtype=np.int32)
            c2 = np.ascontiguousarray(np.concatenate((csr.indices, row_ids)), dtype=np.int32)
            v2 = np.ascontiguousarray(np.concatenate((csr.values, csr.values)), dtype=np.float64)
            sym = CSRMatrix.from_coo(n, n, r2, c2, v2, dup_op="max")
            sym_rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(sym.indptr))
            keep = (sym_rows <= sym.indices) & (sym.values > 0.0)
            u_idx, v_idx, weights = sym_rows[keep], sym.indices[keep], sym.values[keep]
        if len(u_idx) == 0:
            return cls.from_coo(n, Types.EMPTY_U32, Types.EMPTY_U32, node_types=node_types, directed=directed)
        w_int = np.clip(np.rint(weights * float(weight_scale)), 1.0, float(Edge.WEIGHT.max_val)).astype(np.uint32)
        et = Edge.WEIGHT.pack_array(w_int) | np.uint32(Edge.DIRECTED.encode(int(bool(directed))))
        return cls.from_coo(
            n, u_idx, v_idx, et, node_types=node_types, directed=directed, expand_undirected=not directed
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
        if expand_undirected and np.any(rev := (src != dst) & (Edge.DIRECTED.extract_array(et) == 0)):
            src, dst, et = (
                np.concatenate((src, dst[rev])),
                np.concatenate((dst, src[rev])),
                np.concatenate((et, et[rev])),
            )
        order = np.argsort(src, kind="stable")
        ip = np.cumulative_sum(np.bincount(src, minlength=n), dtype=np.uint32, include_initial=True)
        return cls._make_single(nt, ip, dst[order], et[order])

    @classmethod
    def _default_extra_fields(cls, n_nodes: int, n_recs: int, n_edges: int = 0) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        for f, n in (
            *((k, n_nodes) for k in cls._node_fields if k in cls._field_dtypes),
            *((k, n_edges) for k in cls._edge_fields if k in cls._field_dtypes),
            *((k, n_recs) for k in cls._record_fields),
        ):
            kw[f] = cls._zero_field_array(cls, f, n)
        for ip_f, _ in cls._aux_indptr_fields:
            kw[ip_f] = np.zeros(n_recs + 1, dtype=cls._field_dtypes[ip_f])
        for f in cls._shared_fields:
            if f in cls._field_dtypes:
                kw[f] = cls._zero_field_array(cls, f, 0)
        for f, child_cls in cls._nested_fields.items():
            kw[f] = child_cls.empty()
        return kw

    @classmethod
    def _make_single(
        cls, nt: Types.UInt32Array, ip: Types.UInt32Array, tg: Types.UInt32Array, et: Types.UInt32Array
    ) -> Self:
        base = dict(zip(cls._GRAPH_FIELDS, (nt, np.array([0, len(nt)], dtype=np.uint32), ip, tg, et), strict=True))
        return cls(**base, **cls._default_extra_fields(len(nt), 1, len(tg)))

    @classmethod
    def empty(cls) -> Self:
        base = dict(
            zip(
                cls._GRAPH_FIELDS,
                (Types.EMPTY_U32, Types.ZERO_INDPTR_U32, Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32),
                strict=True,
            )
        )
        return cls(**base, **cls._default_extra_fields(0, 0))

    def _empty_preserving_shared(self) -> Self:
        kw = dict(
            zip(
                self._GRAPH_FIELDS,
                (Types.EMPTY_U32, Types.ZERO_INDPTR_U32, Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32),
                strict=True,
            )
        )
        kw.update(self._default_extra_fields(0, 0))
        for f in self._shared_fields:
            kw[f] = getattr(self, f)
        return type(self)(**kw)

    @classmethod
    def concat(cls, batches: Iterable[Self], *, _copy_single: bool = False) -> Self:
        all_b = list(batches)
        if not (bl := [b for b in all_b if len(b) > 0]):
            return all_b[0]._empty_preserving_shared() if all_b else cls.empty()
        if len(bl) == 1 and not _copy_single:
            return bl[0]
        kw: dict[str, Any] = dict(zip(cls._GRAPH_FIELDS, cls._concat_soa_base(bl), strict=True))
        spans = [(b, s, e) for b in bl if (e := int(b.node_offsets[-1])) > (s := int(b.node_offsets[0]))]
        for f in cls._node_fields:
            if f in cls._field_dtypes:
                kw[f] = np.concatenate([getattr(b, f)[s:e] for b, s, e in spans]) if spans else getattr(bl[0], f)[:0]
            else:
                child_cls = cls._nested_fields[f]
                kw[f] = (
                    child_cls.concat(
                        [
                            c[s:e] if len(c := getattr(b, f)) > 0 else cls._placeholder_node_batch(child_cls, e - s)
                            for b, s, e in spans
                        ]
                    )
                    if (spans and any(len(getattr(b, f)) > 0 for b, _, _ in spans))
                    else child_cls.empty()
                )
        for f in cls._record_fields:
            kw[f] = np.concatenate([getattr(b, f) for b in bl])
        for f in cls._shared_fields:
            if f in cls._field_dtypes:
                kw[f] = getattr(bl[0], f)
        for f, child_cls in cls._nested_fields.items():
            if f not in cls._node_fields_set:
                kw[f] = (
                    getattr(bl[0], f) if f in cls._shared_fields_set else child_cls.concat([getattr(b, f) for b in bl])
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
        if n_graphs < 0 or not (0.0 <= p <= 1.0) or n_node_types < 1 or n_edge_types < 1:
            raise ValueError("Invalid Erdős–Rényi parameters.")
        if n_graphs == 0:
            return cls.empty()
        gen = np.random.default_rng(rng)
        if isinstance(n_nodes, (int, np.integer)):
            if int(n_nodes) < 0:
                raise ValueError(f"n_nodes must be >= 0; got {n_nodes}.")
            node_lens = np.full(n_graphs, int(n_nodes), dtype=np.uint32)
        else:
            min_n, max_n = int(n_nodes[0]), int(n_nodes[1])
            if min_n < 0 or max_n < min_n:
                raise ValueError(f"Invalid n_nodes range ({min_n}, {max_n}).")
            node_lens = gen.integers(min_n, max_n + 1, size=n_graphs, dtype=np.uint32)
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
        vals = (
            self.node_types,
            self.node_offsets[start : stop + 1],
            self.edge_indptr,
            self.edge_targets,
            self.edge_types,
        )
        kw: dict[str, Any] = dict(zip(self._GRAPH_FIELDS, vals, strict=True))
        for f in self._node_fields:
            kw[f] = getattr(self, f)
        for f in self._record_fields:
            kw[f] = getattr(self, f)[start:stop]
        for f in self._shared_fields:
            if f in self._field_dtypes:
                kw[f] = getattr(self, f)
        for f in self._nested_fields:
            if f not in self._node_fields_set:
                kw[f] = getattr(self, f) if f in self._shared_fields_set else getattr(self, f)[start:stop]
        return type(self)(**kw)

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        if isinstance(item, slice) and item.step in (None, 1):
            start, stop, _ = item.indices(len(self))
            return self._empty_preserving_shared() if stop <= start else self._slice_span(start, stop)
        if len(indices := self._normalize_indices(item)) == 0:
            return self._empty_preserving_shared()
        return type(self).concat((self._slice_span(int(i), int(i) + 1) for i in indices), _copy_single=True)

    def _subgraph_nested_fields(
        self, new_node_offsets: Types.UInt32Array, kept_global_nodes: Types.Int64Array
    ) -> dict[str, Any]:
        del new_node_offsets, kept_global_nodes
        return {
            f: getattr(self, f)
            for f in self._nested_fields
            if f not in self._node_fields_set and f not in self._edge_fields_set and f not in self._aux_child_set
        }

    def subgraph(
        self,
        nodes: Types.BoolArray | IntSeq,
        *,
        remove_self_loops: bool = False,
        min_edge_weight: int = 1,
        drop_isolated: bool = False,
    ) -> Self:
        if len(self) == 0:
            return self._empty_preserving_shared()
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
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
            if len(idx_arr) > 0:
                keep_mask[idx_arr] = True
        if n_total == 0:
            e, no = Types.EMPTY_U32, np.zeros(len(self) + 1, dtype=np.uint32)
            return self._rebuild_subgraph(e, no, Types.ZERO_INDPTR_U32, e, e, Types.EMPTY_I64)
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
        old_ptr = (self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)).astype(np.int64)
        row_u = np.repeat(np.arange(n_total, dtype=np.int64), np.diff(old_ptr))
        col_v, et = self.edge_targets[e_s:e_e].astype(np.int64) - n_s, self.edge_types[e_s:e_e]
        node_g = np.repeat(np.arange(len(self), dtype=np.int32), self.node_lengths)
        safe_v = np.clip(col_v, 0, n_total - 1)
        valid_e = (
            (col_v >= 0) & (col_v < n_total) & (node_g[row_u] == node_g[safe_v]) & keep_mask[row_u] & keep_mask[safe_v]
        )
        if remove_self_loops:
            valid_e &= row_u != col_v
        if (min_w := max(int(min_edge_weight), 1)) > 1:
            w_shift, w_max = self._edge_weight_spec(use_weights=True)
            if w_shift < 0:
                valid_e[:] = False
            else:
                valid_e &= np.maximum((et >> np.uint32(w_shift)) & np.uint32(w_max), np.uint32(1)) >= np.uint32(min_w)
        eff_keep = keep_mask
        if drop_isolated:
            eff_keep = np.zeros(n_total, dtype=np.bool_)
            eff_keep[row_u[valid_e]] = True
            eff_keep[col_v[valid_e]] = True
        kept_loc = np.flatnonzero(eff_keep)
        kept_global = kept_loc + n_s
        old_to_new = np.cumsum(eff_keep, dtype=np.uint32) - np.uint32(1)
        loc_offs = (self.node_offsets - self.node_offsets[0]).astype(np.int64)
        new_offs = np.cumulative_sum(eff_keep, dtype=np.uint32, include_initial=True)[loc_offs]
        e_csum = np.cumulative_sum(valid_e, dtype=np.uint32, include_initial=True)
        kept_deg = e_csum[old_ptr[kept_loc + 1]] - e_csum[old_ptr[kept_loc]]
        new_ip = np.cumulative_sum(kept_deg, dtype=np.uint32, include_initial=True)
        kept_e = np.flatnonzero(valid_e).astype(np.int64) + e_s
        return self._rebuild_subgraph(
            self.node_types[kept_global], new_offs, new_ip, old_to_new[col_v[valid_e]], et[valid_e], kept_global, kept_e
        )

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
        mask_u32 = self._resolve_node_mask(node_mask)
        acc_w = bool(accumulate_weights)
        w_shift, w_max = self._edge_weight_spec(use_weights=acc_w)
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        total_v, src_cnt = n_e - n_s, np.array([len(self)], dtype=np.uint32)
        if total_v == 0:
            e, no = Types.EMPTY_U32, np.zeros(2, dtype=np.uint32)
            return QuotientGraphs(e, no, Types.ZERO_INDPTR_U32, e, e, e, e, src_cnt)
        q_nodes, inv_idx, q_nc_i64 = np.unique(
            self.node_types[n_s:n_e] & mask_u32, return_inverse=True, return_counts=True
        )
        num_q, q_nc = len(q_nodes), q_nc_i64.astype(np.uint32)
        g_ids = np.repeat(np.arange(len(self), dtype=np.uint64), self.node_lengths)
        uniq_pairs = np.unique((inv_idx.astype(np.uint64) << np.uint64(32)) | g_ids) >> np.uint64(32)
        q_gc = np.bincount(uniq_pairs, minlength=num_q).astype(np.uint32)
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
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
        no = np.array([0, num_q], dtype=np.uint32)
        return QuotientGraphs(q_nodes, no, q_ip, q_tg, q_ty, q_nc, q_gc, src_cnt)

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

    @staticmethod
    def _wrap_shared_arrow_col(n_g: int, val: Any) -> Arrow.Column:
        if n_g <= 0:
            return Arrow.Column(Types.EMPTY_I32, Types.EMPTY_I32, val, binary=False)
        v_len = len(val)
        offs = np.full(n_g, v_len, dtype=np.int32)
        offs[0] = 0
        lens = np.zeros(n_g, dtype=np.int32)
        lens[0] = v_len
        return Arrow.Column(offs, lens, val, binary=False)

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        has_slack = len(self.node_offsets) > 1 and (
            int(self.node_offsets[0]) > 0 or int(self.node_offsets[-1]) < len(self.node_types)
        )
        norm = self.concat([self], _copy_single=True) if has_slack else self
        n_g = len(norm)
        n_offs = norm.node_offsets[:-1].astype(np.int32)
        n_lens = np.diff(norm.node_offsets).astype(np.int32)
        e_offs = norm.edge_indptr[norm.node_offsets[:-1]].astype(np.int32)
        e_lens = np.diff(norm.edge_indptr[norm.node_offsets]).astype(np.int32)
        cols: dict[str, Any] = {
            f"{prefix}node_types": Arrow.Column(n_offs, n_lens, norm.node_types, binary=False),
            f"{prefix}node_degrees": Arrow.Column(n_offs, n_lens, np.diff(norm.edge_indptr), binary=False),
            f"{prefix}edge_targets": Arrow.Column(e_offs, e_lens, norm.edge_targets, binary=False),
            f"{prefix}edge_types": Arrow.Column(e_offs, e_lens, norm.edge_types, binary=False),
        }
        for f in self._node_fields:
            if f in self._field_dtypes:
                cols[f"{prefix}{f}"] = Arrow.Column(n_offs, n_lens, getattr(norm, f), binary=False)
        for f in self._edge_fields:
            if f in self._field_dtypes:
                cols[f"{prefix}{f}"] = Arrow.Column(e_offs, e_lens, getattr(norm, f), binary=False)
        for f in self._record_fields:
            cols[f"{prefix}{f}"] = getattr(norm, f)
        for f in self._shared_fields:
            if f in self._field_dtypes:
                cols[f"{prefix}{f}"] = self._wrap_shared_arrow_col(n_g, getattr(norm, f))
        aux_ip_by_child = {ch_f: ip_f for ip_f, ch_f in self._aux_indptr_fields}
        for f in self._nested_fields:
            child = getattr(norm, f)
            if f in self._node_fields_set:
                if len(child) > 0 and len(child) == norm.total_nodes:
                    for ck, cv in Arrow.to_columns(child).items():
                        cols[f"{prefix}{f}.{ck}"] = Arrow.Column(n_offs, n_lens, cv, binary=False)
            elif f in self._edge_fields_set:
                if len(child) > 0 and len(child) == norm.total_nnz:
                    for ck, cv in Arrow.to_columns(child).items():
                        cols[f"{prefix}{f}.{ck}"] = Arrow.Column(e_offs, e_lens, cv, binary=False)
            elif f in aux_ip_by_child:
                ip_arr = getattr(norm, aux_ip_by_child[f])
                p_offs = ip_arr[:-1].astype(np.int32)
                p_lens = np.diff(ip_arr).astype(np.int32)
                if len(child) > 0:
                    for ck, cv in Arrow.to_columns(child).items():
                        cols[f"{prefix}{f}.{ck}"] = Arrow.Column(p_offs, p_lens, cv, binary=False)
            elif f in self._shared_fields_set:
                for ck, cv in Arrow.to_columns(child).items():
                    cols[f"{prefix}{f}.{ck}"] = self._wrap_shared_arrow_col(n_g, cv)
            elif isinstance(child, Batch) and len(child) == n_g:
                cols.update(Arrow.to_columns(child, prefix=f"{prefix}{f}."))
        return cols

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        def unwrap(raw: Any, dt: np.dtype[Any]) -> np.ndarray[Any, Any]:
            return Arrow.coerce_column(raw.values if isinstance(raw, Arrow.Column) else raw, dt)

        nt_raw = cols[f"{prefix}node_types"]
        n_lens = nt_raw.lengths if isinstance(nt_raw, Arrow.Column) else np.array([len(nt_raw)], dtype=np.int32)
        nt, degs = unwrap(nt_raw, np.dtype(np.uint32)), unwrap(cols[f"{prefix}node_degrees"], np.dtype(np.uint32))
        tg, et = (
            unwrap(cols[f"{prefix}edge_targets"], np.dtype(np.uint32)),
            unwrap(cols[f"{prefix}edge_types"], np.dtype(np.uint32)),
        )
        no = (
            np.cumulative_sum(n_lens.astype(np.uint32), dtype=np.uint32, include_initial=True)
            if len(n_lens) > 0
            else Types.ZERO_INDPTR_U32
        )
        ip = np.cumulative_sum(degs, dtype=np.uint32, include_initial=True) if len(degs) > 0 else Types.ZERO_INDPTR_U32
        kw: dict[str, Any] = dict(zip(cls._GRAPH_FIELDS, (nt, no, ip, tg, et), strict=True))
        kw.update(cls._default_extra_fields(len(nt), len(n_lens), len(tg)))
        for f in (*cls._node_fields, *cls._edge_fields, *cls._record_fields, *cls._shared_fields):
            if f in cls._field_dtypes and f"{prefix}{f}" in cols:
                kw[f] = unwrap(cols[f"{prefix}{f}"], cls._field_dtypes[f])
        aux_ip_by_child = {ch_f: ip_f for ip_f, ch_f in cls._aux_indptr_fields}
        nested_wrapped = cls._shared_fields_set | cls._node_fields_set | cls._edge_fields_set | aux_ip_by_child.keys()
        for f, child_cls in cls._nested_fields.items():
            sub_prefix = f"{prefix}{f}."
            if not any(ck.startswith(sub_prefix) for ck in cols):
                continue
            if f not in nested_wrapped:
                kw[f] = Arrow.from_columns(child_cls, cols, prefix=sub_prefix)
                continue
            sub_cols: dict[str, Any] = {}
            for ck, cv in cols.items():
                if ck.startswith(sub_prefix):
                    if f in aux_ip_by_child and isinstance(cv, Arrow.Column):
                        kw[aux_ip_by_child[f]] = np.cumulative_sum(
                            cv.lengths.astype(np.uint32), dtype=np.uint32, include_initial=True
                        )
                    sub_cols[ck[len(sub_prefix) :]] = (
                        cv.values if isinstance(cv, Arrow.Column) and not cv.binary else cv
                    )
            kw[f] = Arrow.from_columns(child_cls, sub_cols)
        return cls(**kw)


class QuotientGraph[B: QuotientGraphs[Any] = Any](Graph[B]):
    r"""Zero-copy CSR-backed cursor view representing a quotient graph $G / {\sim}$."""

    __slots__ = ()

    @property
    def node_counts(self) -> Types.UInt32Array:
        return self._node_slice(self._batch.node_counts)

    @property
    def graph_counts(self) -> Types.UInt32Array:
        return self._node_slice(self._batch.graph_counts)


class QuotientGraphs[T: QuotientGraph = QuotientGraph](Graphs[T]):
    r"""CSR-native Structure-of-Arrays (SoA) batch container for [`QuotientGraph`][baclib.graph.models.QuotientGraph]s."""

    _node_fields: ClassVar[tuple[str, ...]] = ("node_counts", "graph_counts")
    _view_type: ClassVar[type[Any] | None] = QuotientGraph

    node_counts: Types.UInt32Array
    graph_counts: Types.UInt32Array
    source_counts: Types.UInt32Array
