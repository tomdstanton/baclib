r"""CSR-native bidirected gene/feature synteny graphs (`GeneNode`, `GeneEdge`, `Genome`, `Genomes`) and `AnnotatedSeq(s)`."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, ClassVar, Self, cast

import numpy as np

from baclib.arrow import Arrow
from baclib.bitfield import BitField
from baclib.graph.models import Edge, Graph, Graphs, Node
from baclib.interval import Intervals, Strand
from baclib.native.loader import Native
from baclib.native.seq import NativeSeq
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


class IntergenicOrientation(IntEnum):
    r"""Relative transcriptional orientation between two positionally adjacent genes or features."""

    CODIRECTIONAL = 0
    CONVERGENT = 1
    DIVERGENT = 2


class GeneEdge(Edge, total_bits=64):
    r"""64-bit bit-packed bidirected positional edge (`DIRECTED`, `SRC_3P`, `TGT_3P`, `FRAME_DELTA`, `IS_OVERLAP`, `DISTANCE`, `WEIGHT`, `IS_CROSS_CONTIG`)."""

    __slots__ = ()
    SRC_3P = BitField(shift=1, width=1)
    TGT_3P = BitField(shift=2, width=1)
    FRAME_DELTA = BitField(shift=3, width=2)
    IS_OVERLAP = BitField(shift=5, width=1)
    DISTANCE = BitField(shift=6, width=15)
    WEIGHT = BitField(shift=21, width=10)
    IS_CROSS_CONTIG = BitField(shift=31, width=1)

    MAX_DISTANCE: ClassVar[int] = DISTANCE.max_val
    MAX_WEIGHT: ClassVar[int] = WEIGHT.max_val
    OPPOSITE_FRAME_DELTA: ClassVar[int] = 3

    def __new__(
        cls,
        source: int = 0,
        target: int | None = None,
        edge_type: int | None = None,
        *,
        orientation: IntergenicOrientation | int = IntergenicOrientation.CODIRECTIONAL,
        src_3p: bool | None = None,
        tgt_3p: bool | None = None,
        frame_delta: int | None = None,
        gap: int = 0,
        directed: bool = False,
        weight: int = 1,
        is_cross_contig: bool = False,
    ) -> Self:
        if target is None and edge_type is None:
            return super().__new__(cls, int(source))
        src, tgt = int(source), (0 if target is None else int(target))
        if src < 0 or tgt < 0:
            raise ValueError(f"{cls.__name__} endpoints must be non-negative, got ({src}, {tgt}).")
        if edge_type is not None:
            payload = int(edge_type) & 0xFFFFFFFF
        else:
            gap_i = int(gap)
            if src_3p is None and tgt_3p is None:
                orient = IntergenicOrientation(int(orientation))
                s3, t3 = int(orient != IntergenicOrientation.DIVERGENT), int(orient == IntergenicOrientation.CONVERGENT)
            else:
                s3, t3 = int(True if src_3p is None else bool(src_3p)), int(False if tgt_3p is None else bool(tgt_3p))
            fd_def = gap_i % 3 if s3 != t3 else cls.OPPOSITE_FRAME_DELTA
            f_delta = fd_def if frame_delta is None else (int(frame_delta) & cls.FRAME_DELTA.max_val)
            payload = (
                cls.DIRECTED.pack(int(bool(directed)))
                | cls.SRC_3P.pack(s3)
                | cls.TGT_3P.pack(t3)
                | cls.FRAME_DELTA.pack(f_delta)
                | cls.IS_OVERLAP.pack(int(gap_i < 0))
                | cls.DISTANCE.pack(min(abs(gap_i), cls.MAX_DISTANCE))
                | cls.WEIGHT.pack(min(max(int(weight), 0), cls.MAX_WEIGHT))
                | cls.IS_CROSS_CONTIG.pack(int(bool(is_cross_contig)))
            )
        return super().__new__(cls, payload | cls.SOURCE.pack(src) | cls.TARGET.pack(tgt))

    @property
    def src_3p(self) -> bool:
        return bool(GeneEdge.SRC_3P.extract(self))

    @property
    def tgt_3p(self) -> bool:
        return bool(GeneEdge.TGT_3P.extract(self))

    @property
    def orientation(self) -> IntergenicOrientation:
        s, t = int(self.src_3p), int(self.tgt_3p)
        return IntergenicOrientation((1 - (s ^ t)) * (2 - s))

    @property
    def is_cross_contig(self) -> bool:
        return bool(GeneEdge.IS_CROSS_CONTIG.extract(self))

    @property
    def is_overlap(self) -> bool:
        return bool(GeneEdge.IS_OVERLAP.extract(self))

    @property
    def gap(self) -> int:
        d = int(self.DISTANCE)
        return -d if self.is_overlap else d

    def __repr__(self) -> str:
        arrow = "->" if self.directed else "--"
        cross = ", cross_contig=True" if self.is_cross_contig else ""
        return (
            f"{self.__class__.__name__}({self.source}{arrow}{self.target}, orientation={self.orientation.name}, "
            f"gap={self.gap}, frame_delta={int(self.FRAME_DELTA)}, weight={self.weight}{cross})"
        )


class GeneNode(Node, total_bits=32):
    r"""32-bit bit-packed gene/feature vertex word stored in `Graphs.node_types`."""

    __slots__ = ()
    STRAND = BitField(shift=0, width=1)
    IS_PARTIAL = BitField(shift=1, width=1)
    IS_FRAMESHIFTED = BitField(shift=2, width=1)
    IS_SPLIT = BitField(shift=3, width=1)
    IS_PSEUDO = BitField(shift=4, width=1)
    LENGTH = BitField(shift=5, width=10)
    ID = BitField(shift=15, width=17)

    LENGTH_STEP_AA: ClassVar[int] = 4
    LENGTH_STEP_BP: ClassVar[int] = 12
    MAX_LENGTH_BINS: ClassVar[int] = LENGTH.max_val
    MAX_ID: ClassVar[int] = ID.max_val

    def __new__(
        cls,
        val: int | None = None,
        *,
        id: int = 0,
        length_aa: int | None = None,
        length_bp: int | None = None,
        strand: Strand | int = Strand.FORWARD,
        is_partial: bool = False,
        is_frameshifted: bool = False,
        is_split: bool = False,
        is_pseudo: bool = False,
    ) -> Self:
        is_raw = id == 0 and length_aa is None and length_bp is None and strand == Strand.FORWARD
        if val is not None and is_raw and not (is_partial or is_frameshifted or is_split or is_pseudo):
            return super().__new__(cls, int(val) & 0xFFFFFFFF)
        step = cls.LENGTH_STEP_AA if length_aa is not None else cls.LENGTH_STEP_BP
        raw_l = length_aa if length_aa is not None else length_bp
        len_bins = 0 if raw_l is None else min(max((int(raw_l) + step // 2) // step, 0), cls.MAX_LENGTH_BINS)
        packed = (
            cls.STRAND.pack(0 if int(strand) < 0 else 1)
            | cls.IS_PARTIAL.pack(int(bool(is_partial)))
            | cls.IS_FRAMESHIFTED.pack(int(bool(is_frameshifted)))
            | cls.IS_SPLIT.pack(int(bool(is_split)))
            | cls.IS_PSEUDO.pack(int(bool(is_pseudo)))
            | cls.LENGTH.pack(len_bins)
            | cls.ID.pack(min(max(int(id), 0), cls.MAX_ID))
        )
        return super().__new__(cls, packed)

    @property
    def strand(self) -> Strand:
        return Strand.FORWARD if GeneNode.STRAND.extract(self) != 0 else Strand.REVERSE

    @property
    def is_partial(self) -> bool:
        return bool(GeneNode.IS_PARTIAL.extract(self))

    @property
    def is_frameshifted(self) -> bool:
        return bool(GeneNode.IS_FRAMESHIFTED.extract(self))

    @property
    def is_split(self) -> bool:
        return bool(GeneNode.IS_SPLIT.extract(self))

    @property
    def is_pseudo(self) -> bool:
        return bool(GeneNode.IS_PSEUDO.extract(self))

    @property
    def length_aa(self) -> int:
        return int(self.LENGTH) * self.LENGTH_STEP_AA

    def __repr__(self) -> str:
        s_ch = "+" if self.strand == Strand.FORWARD else "-"
        vals = (self.is_partial, self.is_frameshifted, self.is_split, self.is_pseudo)
        fl = "".join(f"|{k}" for k, v in zip(("partial", "fs", "split", "pseudo"), vals, strict=True) if v)
        return f"{self.__class__.__name__}(id={int(self.ID)}, len_aa={self.length_aa}, strand={s_ch}{fl})"


class Genome[B: Genomes = Any](Graph[B]):
    r"""Zero-copy CSR-backed cursor view of a single bidirected gene/feature synteny graph in [`Genomes`][baclib.seq.genome.Genomes]."""

    __slots__ = ()
    _batch: B
    _node_cls: ClassVar[type[Any]] = GeneNode
    _edge_cls: ClassVar[type[Edge]] = GeneEdge
    _type_mask: ClassVar[int] = int(GeneNode.ID.mask)

    @property
    def contig_indices(self) -> Types.UInt32Array:
        return self._node_slice(self._batch.contig_indices)

    @property
    def features(self) -> Features:
        if len(self._batch.features) == 0:
            return Features.empty()
        n_s, n_e = self._node_span()
        return self._batch.features[n_s:n_e]


@dataclass(slots=True, frozen=True)
class Genomes[T: Genome = Genome](Graphs[T]):
    r"""CSR-native Structure-of-Arrays (SoA) batch of bidirected gene/feature synteny graphs."""

    _node_fields: ClassVar[tuple[str, ...]] = ("contig_indices",)
    _shared_fields: ClassVar[tuple[str, ...]] = ("features",)
    _view_type: ClassVar[type[Any] | None] = Genome
    _type_mask: ClassVar[int] = int(GeneNode.ID.mask)

    contig_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    features: Features = field(default_factory=Features.empty)

    def __post_init__(self) -> None:
        if (nv := len(self.node_types)) > 0 and len(self.contig_indices) == 0:
            object.__setattr__(self, "contig_indices", np.zeros(nv, dtype=np.uint32))
        self._freeze_arrays()

    @property
    def active_features(self) -> Features:
        if len(self.features) == 0 or len(self.node_offsets) <= 1:
            return Features.empty()
        s, e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return self.features if (s == 0 and e == len(self.features)) else self.features[s:e]

    def _empty_preserving_shared(self) -> Self:
        return self.empty()

    def _container_eq(self, other: object) -> bool:
        if type(self) is not type(other) or not isinstance(other, Genomes) or len(self) != len(other):
            return False
        if not (
            np.array_equal(self.node_lengths, other.node_lengths)
            and np.array_equal(self.nnz_lengths, other.nnz_lengths)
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
            and np.array_equal(self.contig_indices[n_s1:n_e1], other.contig_indices[n_s2:n_e2])
            and self.active_features == other.active_features
        )

    @staticmethod
    def _placeholder_features(n: int) -> Features:
        if n <= 0:
            return Features.empty()
        z, keys = np.zeros(n, dtype=np.int32), np.full(n, int(FeatureKey.CDS), dtype=np.uint8)
        return Features(keys, Intervals(z, z.copy(), np.ones(n, dtype=np.int8)), Qualifiers.empty(), z.copy(), z.copy())

    @classmethod
    def concat(cls, batches: Iterable[Self], *, _copy_single: bool = False) -> Self:
        bl = [b for b in batches if len(b) > 0]
        if not bl:
            return cls.empty()
        if len(bl) == 1 and not _copy_single:
            return bl[0]
        nt, no, ip, tg, et = cls._concat_soa_base(bl)
        spans = [(b, int(b.node_offsets[0]), int(b.node_offsets[-1])) for b in bl]
        non_empty = [(b, s, e) for b, s, e in spans if e > s]
        c_idx = np.concatenate([b.contig_indices[s:e] for b, s, e in non_empty]) if non_empty else Types.EMPTY_U32
        feats = (
            Features.concat(
                [b.features[s:e] if len(b.features) > 0 else cls._placeholder_features(e - s) for b, s, e in non_empty]
            )
            if any(len(b.features) > 0 for b, _, _ in non_empty)
            else Features.empty()
        )
        return cls(nt, no, ip, tg, et, c_idx, feats)

    def _subgraph_nested_fields(
        self, new_node_offsets: Types.UInt32Array, kept_global_nodes: Types.Int64Array
    ) -> dict[str, Any]:
        del new_node_offsets
        if len(self.features) == 0 or len(kept_global_nodes) == 0:
            return {"features": Features.empty()}
        return {"features": self.features[kept_global_nodes.astype(np.int32)]}

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        norm = self.concat([self], _copy_single=True) if int(self.node_offsets[0]) > 0 else self
        cols = Graphs._to_arrow_columns(cast(Any, norm), prefix=prefix)
        if len(af := norm.active_features) > 0 and len(af) == norm.total_nodes:
            n_offs, n_lens = norm.node_offsets[:-1].astype(np.int32), np.diff(norm.node_offsets).astype(np.int32)
            for k, v in af._to_arrow_columns().items():
                cols[f"{prefix}features.{k}"] = Arrow.Column(n_offs, n_lens, v, binary=False)
        return cols

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        base = Graphs._from_arrow_columns(cols, prefix=prefix)
        fp = f"{prefix}features."
        f_cols = {
            k[len(fp) :]: (v.values if isinstance(v, Arrow.Column) else v) for k, v in cols.items() if k.startswith(fp)
        }
        feats = Features._from_arrow_columns(f_cols) if f_cols else Features.empty()
        c_raw = cols.get(f"{prefix}contig_indices")
        c_idx = (
            Arrow.coerce_column(c_raw.values if isinstance(c_raw, Arrow.Column) else c_raw, np.dtype(np.uint32))
            if c_raw is not None
            else np.zeros(len(base.node_types), dtype=np.uint32)
        )
        return cls(
            base.node_types, base.node_offsets, base.edge_indptr, base.edge_targets, base.edge_types, c_idx, feats
        )

    @property
    def ids(self) -> Types.UInt32Array:
        return GeneNode.ID.extract_array(self.active_node_types)

    @property
    def is_split(self) -> Types.BoolArray:
        return GeneNode.IS_SPLIT.extract_array(self.active_node_types).astype(np.bool_)

    @property
    def edge_orientations(self) -> Types.UInt8Array:
        et = self.active_edge_types
        s, t = GeneEdge.SRC_3P.extract_array(et), GeneEdge.TGT_3P.extract_array(et)
        return ((np.uint32(1) - (s ^ t)) * (np.uint32(2) - s)).astype(np.uint8)

    @property
    def is_sense_edges(self) -> Types.BoolArray:
        et = self.active_edge_types
        return (GeneEdge.SRC_3P.extract_array(et) != np.uint32(0)) & (GeneEdge.TGT_3P.extract_array(et) == np.uint32(0))

    @property
    def is_cross_contig_edges(self) -> Types.BoolArray:
        return GeneEdge.IS_CROSS_CONTIG.extract_array(self.active_edge_types) != np.uint32(0)

    @property
    def edge_frame_deltas(self) -> Types.UInt8Array:
        return GeneEdge.FRAME_DELTA.extract_array(self.active_edge_types).astype(np.uint8)

    @property
    def edge_gaps(self) -> Types.Int32Array:
        et = self.active_edge_types
        dist = GeneEdge.DISTANCE.extract_array(et).astype(np.int32)
        return np.where(GeneEdge.IS_OVERLAP.extract_array(et) != np.uint32(0), -dist, dist)

    @classmethod
    def _coerce_id_array(cls, ids: Any, n_nodes: int, *, assign_singletons: bool = True) -> Types.UInt32Array:
        if (cluster_ids := getattr(ids, "cluster_ids", None)) is not None:
            c_arr = np.ascontiguousarray(cluster_ids, dtype=np.int64).ravel()
            if len(c_arr) != n_nodes:
                raise ValueError(f"Clusters length ({len(c_arr)}) must match total_nodes ({n_nodes}).")
            return NativeSeq.genomes_resolve_cluster_ids(c_arr, bool(assign_singletons))
        arr = np.ascontiguousarray(
            np.asarray(list(ids) if not isinstance(ids, np.ndarray) else ids, dtype=np.int64).ravel()
        )
        if len(arr) != n_nodes:
            raise ValueError(f"ids length ({len(arr)}) must match total_nodes ({n_nodes}).")
        return np.clip(arr, 0, GeneNode.MAX_ID).astype(np.uint32)

    @staticmethod
    def _norm_flag(flag: Sequence[bool] | np.ndarray[Any, Any] | None, n: int) -> Types.BoolArray:
        arr = np.zeros(n, dtype=np.bool_) if flag is None else np.ascontiguousarray(flag, dtype=np.bool_).ravel()
        if len(arr) != n:
            raise ValueError(f"Boolean flag array length ({len(arr)}) must match intervals ({n}).")
        return arr

    def _with_active_node_types(self, new_nt: Types.UInt32Array) -> Self:
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
        n_offs, ip = self.node_offsets - np.uint32(n_s), self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)
        tg, et = self.edge_targets[e_s:e_e] - np.uint32(n_s), self.edge_types[e_s:e_e]
        return type(self)(new_nt, n_offs, ip, tg, et, self.contig_indices[n_s:n_e].copy(), self.active_features)

    def with_ids(self, ids: Iterable[int] | np.ndarray[Any, Any] | Any, *, assign_singletons: bool = True) -> Self:
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        id_arr = self._coerce_id_array(ids, n_e - n_s, assign_singletons=assign_singletons)
        if n_e <= n_s:
            return self
        new_nt = (self.node_types[n_s:n_e] & np.uint32(~GeneNode.ID.mask & 0xFFFFFFFF)) | GeneNode.ID.pack_array(id_arr)
        return self._with_active_node_types(new_nt)

    def with_split_nodes(self, nodes: Types.BoolArray | Sequence[bool] | Sequence[int] | np.ndarray[Any, Any]) -> Self:
        r"""Return a copy marking specified active vertices (`mask` or indices) with `GeneNode.IS_SPLIT = 1`."""
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        if (nv := n_e - n_s) <= 0:
            return self
        arr = np.asarray(nodes)
        new_nt = self.node_types[n_s:n_e].copy()
        if arr.dtype == np.bool_:
            new_nt[self._norm_flag(arr, nv)] |= np.uint32(GeneNode.IS_SPLIT.mask)
        else:
            idx = np.asarray(arr, dtype=np.int64).ravel()
            if len(idx) > 0:
                if int(np.min(idx)) < 0 or int(np.max(idx)) >= nv:
                    raise IndexError(f"Node index out of bounds for batch with total_nodes={nv}.")
                new_nt[idx] |= np.uint32(GeneNode.IS_SPLIT.mask)
        return self._with_active_node_types(new_nt)

    def sense_edges(self) -> Self:
        r"""Retain only $5' \to 3'$ codirectional transcriptional CSR arcs (`SRC_3P=1, TGT_3P=0`)."""
        return self if (len(self) == 0 or self.total_nodes == 0) else self.filter_edges(self.is_sense_edges)

    def intra_contig_edges(self) -> Self:
        r"""Retain only intra-contig synteny CSR arcs (`IS_CROSS_CONTIG=0`)."""
        return self if (len(self) == 0 or self.total_nodes == 0) else self.filter_edges(~self.is_cross_contig_edges)

    @classmethod
    def _build_projected_batch(
        cls,
        intervals: Intervals,
        contig_indices: Types.UInt32Array,
        asm_contig_offsets: Types.UInt32Array,
        *,
        features: Features | None = None,
        ids: Any | None = None,
        is_partial: Any = None,
        is_frameshifted: Any = None,
        is_split: Any = None,
        is_pseudo: Any = None,
        **proj_kwargs: Any,
    ) -> Self:
        if (n_asm := max(len(asm_contig_offsets) - 1, 0)) == 0:
            return cls.empty()
        if (n := len(intervals)) == 0:
            e = Types.EMPTY_U32
            return cls(e, np.zeros(n_asm + 1, dtype=np.uint32), Types.ZERO_INDPTR_U32.copy(), e, e)
        if len(contig_indices) != n:
            raise ValueError(f"contig_indices length ({len(contig_indices)}) must match intervals ({n}).")
        starts = np.ascontiguousarray(intervals.starts, dtype=np.int64)
        ends = np.ascontiguousarray(intervals.ends, dtype=np.int64)
        strands = np.ascontiguousarray(intervals.strands, dtype=np.int8)
        id_arr = np.zeros(n, dtype=np.uint32) if ids is None else cls._coerce_id_array(ids, n, assign_singletons=True)
        flags = (
            cls._norm_flag(is_partial, n),
            cls._norm_flag(is_frameshifted, n),
            cls._norm_flag(is_split, n),
            cls._norm_flag(is_pseudo, n),
        )
        order, g_offs, nt, ip, tg, et = NativeSeq.genomes_build_projected(
            starts, ends, strands, id_arr, *flags, contig_indices, asm_contig_offsets, **proj_kwargs
        )
        sorted_cidx = contig_indices[order] if len(order) > 0 else Types.EMPTY_U32
        sorted_feats = (
            features[order.astype(np.int32)] if (features is not None and len(order) > 0) else Features.empty()
        )
        return cls(nt, g_offs, ip, tg, et, sorted_cidx, sorted_feats)

    @staticmethod
    def _resolve_offsets_to_contigs(
        n: int, c_idx_in: Any, c_offs_in: Any, g_offs_in: Any, c_lens_in: Any
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, int]:
        g_offs = (
            np.array([0, n], dtype=np.uint32)
            if g_offs_in is None
            else np.ascontiguousarray(g_offs_in, dtype=np.uint32).ravel()
        )
        if len(g_offs) < 2 or int(g_offs[0]) != 0 or int(g_offs[-1]) != n:
            raise ValueError(f"genome_offsets must start at 0 and end at {n}, got {g_offs}.")
        ng = len(g_offs) - 1
        if c_idx_in is not None:
            c_idx = np.ascontiguousarray(c_idx_in, dtype=np.uint32).ravel()
            if len(c_idx) != n:
                raise ValueError(f"contig_indices length ({len(c_idx)}) must match intervals ({n}).")
            nc = len(c_lens_in) if c_lens_in is not None else (max(int(np.max(c_idx)) + 1, ng) if n > 0 else ng)
            return c_idx, (np.arange(nc + 1, dtype=np.uint32) if ng == nc else np.array([0, nc], dtype=np.uint32)), nc

        c_offs = (
            g_offs.astype(np.int64) if c_offs_in is None else np.ascontiguousarray(c_offs_in, dtype=np.int64).ravel()
        )
        if len(c_offs) < 2 or int(c_offs[0]) != 0 or int(c_offs[-1]) != n:
            raise ValueError(f"contig_offsets must start at 0 and end at {n}, got {c_offs}.")
        nc = len(c_offs) - 1
        c_idx = RaggedBatch.expand_offsets_u32(c_offs[:-1].astype(np.int32), np.diff(c_offs).astype(np.int32))
        if ng == 1:
            return c_idx, np.array([0, nc], dtype=np.uint32), nc
        if ng == nc and np.array_equal(c_offs, g_offs.astype(np.int64)):
            return c_idx, np.arange(nc + 1, dtype=np.uint32), nc
        a_offs = np.searchsorted(c_offs, g_offs.astype(np.int64), side="left").astype(np.uint32)
        a_offs[-1] = np.uint32(nc)
        return c_idx, a_offs, nc

    @classmethod
    def _from_linear_inputs(
        cls,
        intervals: Intervals,
        features: Features | None,
        *,
        contig_indices: Any = None,
        contig_offsets: Any = None,
        genome_offsets: Any = None,
        circular: Any = False,
        contig_lengths: Any = None,
        **kwargs: Any,
    ) -> Self:
        if (n := len(intervals)) == 0 and genome_offsets is None:
            return cls.empty()
        c_idx, asm_offs, nc = cls._resolve_offsets_to_contigs(
            n, contig_indices, contig_offsets, genome_offsets, contig_lengths
        )
        circ = (
            np.full(nc, bool(circular), dtype=np.bool_)
            if isinstance(circular, (bool, np.bool_))
            else np.ascontiguousarray(circular, dtype=np.bool_).ravel()
        )
        if len(circ) != nc:
            raise ValueError(f"circular length ({len(circ)}) must match number of contigs ({nc}).")
        c_lens = None if contig_lengths is None else np.ascontiguousarray(contig_lengths, dtype=np.int64).ravel()
        return cls._build_projected_batch(
            intervals, c_idx, asm_offs, features=features, contig_lengths=c_lens, circular=circ, **kwargs
        )

    @staticmethod
    def _is_pseudo_mask(features: Features) -> Types.BoolArray:
        n = len(features)
        s, e = features.active_bounds if n > 0 else (0, 0)
        if n == 0 or len(features.qualifiers) == 0 or s >= e:
            return np.zeros(n, dtype=np.bool_)
        q_keys = features.qualifiers.keys[s:e]
        hits = (q_keys == b"pseudo") | (q_keys == b"pseudogene")
        if not np.any(hits):
            return np.zeros(n, dtype=np.bool_)
        out = np.zeros(n, dtype=np.bool_)
        out[RaggedBatch.expand_offsets_u32(features.offsets, features.lengths)[hits]] = True
        return out

    @staticmethod
    def _is_truthy_qual(quals: Qualifiers, q_idx: Types.Int32Array) -> Types.BoolArray:
        m = len(q_idx)
        if m == 0:
            return Types.EMPTY_BOOL
        vals = quals.values
        if len(vals) == 0:
            return np.ones(m, dtype=np.bool_)
        offs, lens = quals.offsets[q_idx], quals.lengths[q_idx]
        truthy = np.ones(m, dtype=np.bool_)
        l1 = np.flatnonzero(lens == 1)
        if len(l1) > 0:
            truthy[l1] = vals[offs[l1]] != ord("0")
        l5 = np.flatnonzero(lens == 5)
        if len(l5) > 0:
            chars = vals[offs[l5][:, None] + np.arange(5, dtype=np.int32)] | np.uint8(0x20)
            truthy[l5] = ~np.all(chars == np.frombuffer(b"false", dtype=np.uint8), axis=1)
        return truthy

    @classmethod
    def _infer_feature_flags(
        cls, features: Features
    ) -> tuple[Types.BoolArray, Types.BoolArray, Types.BoolArray, Types.BoolArray]:
        n = len(features)
        z = np.zeros(n, dtype=np.bool_)
        part, fs, sp, ps = z.copy(), z.copy(), z, cls._is_pseudo_mask(features)
        s, e = features.active_bounds if n > 0 else (0, 0)
        if n == 0 or len(features.qualifiers) == 0 or s >= e:
            return part, fs, sp, ps
        quals, q_keys = features.qualifiers, features.qualifiers.keys[s:e]
        feat_idx = RaggedBatch.expand_offsets_u32(features.offsets, features.lengths)
        for q_m, dst in (
            (q_keys == b"partial", part),
            ((q_keys == b"ribosomal_slippage") | (q_keys == b"frameshift"), fs),
            (q_keys == b"split", sp),
        ):
            rel = np.flatnonzero(q_m).astype(np.int32)
            if len(rel) > 0:
                keep = cls._is_truthy_qual(quals, np.int32(s) + rel)
                dst[feat_idx[rel[keep]]] = True

        note_rel = np.flatnonzero((q_keys == b"note") | (q_keys == b"Note")).astype(np.int32)
        if len(note_rel) > 0:
            note_rel = note_rel[quals.lengths[np.int32(s) + note_rel] >= 10]
        if len(note_rel) > 0:
            n_q = np.int32(s) + note_rel
            n_lens = quals.lengths[n_q]
            n_offs = RaggedBatch.lengths_to_offsets(n_lens)
            tot = int(n_offs[-1] + n_lens[-1])
            note_buf = Native.ragged_gather(quals.values, quals.offsets, n_offs, n_lens, n_q, tot) | np.uint8(0x20)
            note_owner = RaggedBatch.expand_offsets_u32(n_offs, n_lens)
            same_note = note_owner[:-9] == note_owner[9:]
            wins = np.lib.stride_tricks.sliding_window_view(note_buf, 10)
            fs_hits = same_note & np.all(wins == np.frombuffer(b"frameshift", dtype=np.uint8), axis=1)
            if np.any(fs_hits):
                fs[feat_idx[note_rel[note_owner[:-9][fs_hits]]]] = True
            inc_hits = same_note & np.all(wins == np.frombuffer(b"incomplete", dtype=np.uint8), axis=1)
            if np.any(inc_hits):
                part[feat_idx[note_rel[note_owner[:-9][inc_hits]]]] = True
        return part, fs, sp, ps

    @classmethod
    def from_features(
        cls,
        features: Features,
        *,
        key: FeatureKey | int | None = FeatureKey.CDS,
        is_partial: Any = None,
        is_frameshifted: Any = None,
        is_split: Any = None,
        is_pseudo: Any = None,
        **kwargs: Any,
    ) -> Self:
        r"""Construct a [`Genomes`][baclib.seq.genome.Genomes] batch with attached node-aligned `features`."""
        feats = features.filter_by_key(key) if key is not None else features
        if is_partial is None or is_frameshifted is None or is_split is None or is_pseudo is None:
            ip, ifs, isp, ips = cls._infer_feature_flags(feats)
            is_partial, is_frameshifted = (
                (ip if is_partial is None else is_partial),
                (ifs if is_frameshifted is None else is_frameshifted),
            )
            is_split, is_pseudo = (isp if is_split is None else is_split), (ips if is_pseudo is None else is_pseudo)
        return cls._from_linear_inputs(
            feats.intervals,
            feats,
            is_partial=is_partial,
            is_frameshifted=is_frameshifted,
            is_split=is_split,
            is_pseudo=is_pseudo,
            **kwargs,
        )


# Annotated Sequence Containers ----------------------------------------------------------------------------------------
class AnnotatedSeq(View["AnnotatedSeqs"]):
    r"""Immutable zero-copy scalar cursor pairing a [`Seq`][baclib.seq.models.Seq], topology flag, and [`Features`][baclib.seq.models.Features]."""

    __slots__ = ()
    _batch: AnnotatedSeqs
    seq: Column[Seq] = Column("seqs")
    is_circular: Column[bool] = Column("circular", bool)

    def __init__(
        self, seq: Seq, features: Features | Sequence[Feature] | None = None, *, is_circular: bool = False
    ) -> None:
        feats = (
            Features.empty()
            if features is None
            else (features if isinstance(features, Features) else Features.from_list(features))
        )
        self._bind_batch(
            AnnotatedSeqs(
                seq.to_batch(),
                np.array([bool(is_circular)], dtype=np.bool_),
                feats,
                np.zeros(1, dtype=np.int32),
                np.array([len(feats)], dtype=np.int32),
            ),
            0,
        )

    @property
    def features(self) -> Features:
        off = int(self._batch.offsets[self._index])
        return self._batch.features[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        return int(self._batch.seqs.lengths[self._index])


@dataclass(frozen=True, slots=True)
class AnnotatedSeqs(RaggedBatch[AnnotatedSeq]):
    r"""Ragged Structure-of-Arrays (SoA) batch pairing [`Seqs`][baclib.seq.models.Seqs], `circular` flags, and [`Features`][baclib.seq.models.Features]."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("features",)
    ID_QUALIFIER_PRIORITY: ClassVar[tuple[bytes, ...]] = (b"locus_tag", b"gene", b"ID", b"protein_id")
    PROT_ID_PRIORITY: ClassVar[tuple[bytes, ...]] = (b"protein_id", b"locus_tag", b"gene", b"ID")

    seqs: Seqs
    circular: Types.BoolArray
    features: Features
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @classmethod
    def _from_unpacked(cls, unpacked: tuple[Any, ...]) -> Self:
        r"""Construct an `AnnotatedSeqs` batch from a `NativeIO` 23-tuple unpacked annotation buffer."""
        (
            _,
            n_seqs,
            max_seq_id,
            seq_ids,
            seq_u8,
            seq_offsets,
            seq_lengths,
            circular,
            rec_feat_offsets,
            rec_feat_lengths,
            *_,
        ) = unpacked
        if n_seqs == 0:
            return cls.empty()
        seqs = Seqs(
            ids=seq_ids.view(f"|S{max_seq_id}"),
            seqs=seq_u8,
            offsets=seq_offsets,
            lengths=seq_lengths,
        )
        feats = Features._from_unpacked(unpacked)
        return cls(
            seqs=seqs,
            circular=circular,
            features=feats,
            offsets=rec_feat_offsets,
            lengths=rec_feat_lengths,
        )

    @classmethod
    def from_parts(
        cls,
        seqs: Seqs,
        features_list: Sequence[Features] | None = None,
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
    ) -> Self:
        if (n := len(seqs)) == 0:
            return cls.empty()
        circ_arr = (
            np.full(n, bool(circular), dtype=np.bool_)
            if isinstance(circular, (bool, np.bool_))
            else np.ascontiguousarray(circular, dtype=np.bool_).ravel()
        )
        if len(circ_arr) != n:
            raise ValueError(f"circular length ({len(circ_arr)}) must match len(seqs) ({n}).")
        if features_list is None:
            z = np.zeros(n, dtype=np.int32)
            return cls(seqs, circ_arr, Features.empty(), z, z.copy())
        if len(features_list) != n:
            raise ValueError(f"features_list length ({len(features_list)}) must match len(seqs) ({n}).")
        lens = np.fromiter((len(f) for f in features_list), dtype=np.int32, count=n)
        return cls(seqs, circ_arr, Features.concat(features_list), cls.lengths_to_offsets(lens), lens)

    def _select_features(
        self, key: FeatureKey | int | None, include_pseudo: bool
    ) -> tuple[Features, Types.UInt32Array, Types.BoolArray, Types.Int64Array]:
        n_recs = len(self)
        s, e = self.active_bounds
        if n_recs == 0 or s >= e:
            return Features.empty(), Types.EMPTY_U32, Types.EMPTY_BOOL, np.zeros(n_recs + 1, dtype=np.int64)
        active_feats = self.features if (s == 0 and e == len(self.features)) else self.features[s:e]
        rec_idx = self.expand_offsets_u32(self.offsets, self.lengths)
        pseudo_all = Genomes._is_pseudo_mask(active_feats)
        mask = np.ones(len(active_feats), dtype=np.bool_)
        if key is not None:
            mask &= active_feats.keys == np.uint8(int(FeatureKey(int(key))))
        if not include_pseudo:
            mask &= ~pseudo_all
        if not np.all(mask):
            active_feats, rec_idx, pseudo_all = active_feats[mask], rec_idx[mask], pseudo_all[mask]
        c_offs = np.zeros(n_recs + 1, dtype=np.int64)
        np.cumsum(np.bincount(rec_idx, minlength=n_recs), out=c_offs[1:])
        return active_feats, rec_idx, pseudo_all, c_offs

    @staticmethod
    def _first_qualifier_indices(feats: Features, priority: tuple[bytes, ...]) -> Types.Int32Array:
        m = len(feats)
        chosen = np.full(m, -1, dtype=np.int32)
        s, e = feats.active_bounds if m > 0 else (0, 0)
        if m == 0 or s >= e or len(feats.qualifiers) == 0:
            return chosen
        quals = feats.qualifiers
        q_keys, non_empty = quals.keys[s:e], quals.lengths[s:e] > 0
        f_idx = RaggedBatch.expand_offsets_u32(feats.offsets, feats.lengths)
        for tag in priority:
            hits = np.flatnonzero((q_keys == tag) & non_empty)
            if len(hits) > 0:
                u_f, first_pos = np.unique(f_idx[hits], return_index=True)
                unset = chosen[u_f] < 0
                if np.any(unset):
                    chosen[u_f[unset]] = s + hits[first_pos[unset]]
        return chosen

    @staticmethod
    def _parse_uint_qualifiers(quals: Qualifiers, q_idx: Types.Int32Array) -> Types.Int32Array:
        r"""Vectorized ASCII non-negative integer parser over `quals` at `q_idx` (`-1` when malformed)."""
        k = len(q_idx)
        if k == 0 or len(quals.values) == 0:
            return np.full(k, -1, dtype=np.int32)
        lens = quals.lengths[q_idx]
        max_l = min(max(int(np.max(lens)), 1), 8)
        mat = Native.arrow_pack_fixed_bytes(quals.offsets[q_idx], np.minimum(lens, max_l), quals.values, max_l)
        ws = (mat == 0) | (mat == 32) | (mat == 9) | (mat == 13) | (mat == 10)
        is_dig = (mat >= ord("0")) & (mat <= ord("9"))
        runs = np.sum(np.diff(is_dig.astype(np.int8), axis=1, prepend=0, append=0) != 0, axis=1)
        valid = (lens <= max_l) & np.all(is_dig | ws, axis=1) & (runs == 2)
        rem = np.cumsum(is_dig[:, ::-1], axis=1)[:, ::-1] - 1
        pow10 = np.power(10, np.maximum(rem, 0), dtype=np.int32)
        vals = np.sum(np.where(is_dig, (mat.astype(np.int32) - ord("0")) * pow10, 0), axis=1, dtype=np.int32)
        return np.where(valid, vals, np.int32(-1))

    def _resolve_feature_ids(
        self, feats: Features, rec_idx: Types.UInt32Array, priority: tuple[bytes, ...]
    ) -> Types.BytesArray:
        if (m := len(feats)) == 0:
            return Types.EMPTY_BYTES
        chosen_q = self._first_qualifier_indices(feats, priority)
        has_q = chosen_q >= 0
        quals = feats.qualifiers
        if np.all(has_q):
            return Arrow.pack_bytes(quals.offsets[chosen_q], quals.lengths[chosen_q], quals.values)
        miss = np.flatnonzero(~has_q)
        n_miss = len(miss)
        suf = Native.format_prefixed_ids(b"_", m, pad_width=4, start=1)[miss]
        if len(self.seqs.ids) > 0:
            pref = self.seqs.ids[rec_idx[miss]]
            empty_p = pref == b""
            if np.any(empty_p):
                pref = pref.astype(f"|S{max(pref.dtype.itemsize, 3)}", copy=True)
                pref[empty_p] = b"seq"
        else:
            pref = np.full(n_miss, b"seq", dtype="|S3")
        _, p_lens, _ = Native.arrow_unpack_fixed_bytes(pref)
        wp, ws = pref.dtype.itemsize, suf.dtype.itemsize
        out_mat = np.zeros((n_miss, wp + ws), dtype=np.uint8)
        out_mat[:, :wp] = pref.view(np.uint8).reshape(n_miss, wp)
        rows = np.arange(n_miss)[:, None]
        cols = p_lens[:, None] + np.arange(ws)[None, :]
        out_mat[rows, cols] = suf.view(np.uint8).reshape(n_miss, ws)
        fb = out_mat.view(f"|S{wp + ws}").reshape(n_miss)
        if not np.any(has_q):
            return fb
        found = Arrow.pack_bytes(quals.offsets[chosen_q[has_q]], quals.lengths[chosen_q[has_q]], quals.values)
        out = np.empty(m, dtype=f"|S{max(found.dtype.itemsize, fb.dtype.itemsize)}")
        out[has_q], out[~has_q] = found, fb
        return out

    @staticmethod
    def _translate_readthrough_seqs(nt_seqs: Seqs, code: GeneticCode) -> Seqs:
        full_aa = nt_seqs.translate(code=code, to_stop=False)
        if len(full_aa) == 0 or len(full_aa.seqs) == 0:
            return full_aa
        stop_b = np.uint8(GeneticCode.STOP_BYTE)
        buf, offs, lens = full_aa.seqs.copy(), full_aa.offsets, full_aa.lengths
        non_empty = lens > 0
        last_pos = offs[non_empty] + lens[non_empty] - 1
        term_stops = last_pos[buf[last_pos] == stop_b]
        buf[buf == stop_b] = np.uint8(ord("X"))
        if len(term_stops) == 0:
            return Seqs(ids=full_aa.ids, seqs=buf, offsets=offs, lengths=lens)
        keep = np.ones(len(buf), dtype=np.bool_)
        keep[term_stops] = False
        new_buf, new_offs, new_lens = Native.ragged_compress(buf, offs, lens, keep, compact_mask=False)
        return Seqs(ids=full_aa.ids, seqs=new_buf, offsets=new_offs, lengths=new_lens)

    def translate(
        self,
        *,
        include_pseudo: bool = True,
        conceptual_pseudo: bool = True,
        code: GeneticCode | None = None,
    ) -> Seqs:
        r"""Extract or translate `CDS` protein sequences across annotated records (honoring `codon_start` and `transl_table`)."""
        feats, rec_idx, pseudo_mask, _ = self._select_features(FeatureKey.CDS, include_pseudo)
        if (m := len(feats)) == 0:
            return Seqs.empty()
        ids = self._resolve_feature_ids(feats, rec_idx, self.PROT_ID_PRIORITY)
        _, fs_mask, _, _ = Genomes._infer_feature_flags(feats)
        quals = feats.qualifiers
        tr_q = self._first_qualifier_indices(feats, (b"translation",))
        has_tr = tr_q >= 0
        fb_mask = ~has_tr & (~pseudo_mask | bool(conceptual_pseudo))

        blocks: list[tuple[Types.Int32Array, Seqs]] = []
        if np.any(has_tr):
            tr_f = np.flatnonzero(has_tr).astype(np.int32)
            q_sel = tr_q[tr_f]
            tr_lens = quals.lengths[q_sel].astype(np.int32, copy=False)
            tr_offs = RaggedBatch.lengths_to_offsets(tr_lens)
            tr_tot = int(tr_offs[-1] + tr_lens[-1]) if len(tr_lens) > 0 else 0
            tr_buf = Native.ragged_gather(quals.values, quals.offsets, tr_offs, tr_lens, q_sel, tr_tot)
            blocks.append((tr_f, Seqs(ids=ids[tr_f], seqs=tr_buf, offsets=tr_offs, lengths=tr_lens)))

        if np.any(~has_tr & ~fb_mask):
            emp_f = np.flatnonzero(~has_tr & ~fb_mask).astype(np.int32)
            z = np.zeros(len(emp_f), dtype=np.int32)
            blocks.append((emp_f, Seqs(ids=ids[emp_f], seqs=Types.EMPTY_U8, offsets=z, lengths=z)))

        if np.any(fb_mask):
            fb_arr = np.flatnonzero(fb_mask).astype(np.int32)
            ivs = feats.intervals
            starts_fb, ends_fb, strands_fb = ivs.starts[fb_arr].copy(), ivs.ends[fb_arr].copy(), ivs.strands[fb_arr]
            cs_q = self._first_qualifier_indices(feats, (b"codon_start",))[fb_arr]
            cs_locs = np.flatnonzero(cs_q >= 0)
            if len(cs_locs) > 0:
                parsed_cs = self._parse_uint_qualifiers(quals, cs_q[cs_locs])
                valid_sh = (parsed_cs >= 2) & (parsed_cs <= 3)
                if np.any(valid_sh):
                    sh_locs = cs_locs[valid_sh]
                    sh = parsed_cs[valid_sh] - np.int32(1)
                    rev = strands_fb[sh_locs] < 0
                    ends_fb[sh_locs] = np.where(
                        rev, np.maximum(starts_fb[sh_locs], ends_fb[sh_locs] - sh), ends_fb[sh_locs]
                    )
                    starts_fb[sh_locs] = np.where(
                        rev, starts_fb[sh_locs], np.minimum(ends_fb[sh_locs], starts_fb[sh_locs] + sh)
                    )

            rec_fb = rec_idx[fb_arr].astype(np.int32)
            nt_seqs = self.seqs.extract(
                rec_fb, starts_fb, ends_fb, strands_fb, new_ids=ids[fb_arr], alphabet=Alphabet.DNA
            )
            rep_mask = pseudo_mask[fb_arr] | fs_mask[fb_arr]

            if code is not None:
                tbl_ids = np.full(len(fb_arr), code.table_id, dtype=np.int32)
            else:
                tbl_ids = np.full(len(fb_arr), 11, dtype=np.int32)
                tt_q = self._first_qualifier_indices(feats, (b"transl_table",))[fb_arr]
                tt_locs = np.flatnonzero(tt_q >= 0)
                if len(tt_locs) > 0:
                    parsed_tt = self._parse_uint_qualifiers(quals, tt_q[tt_locs])
                    ok_tt = (parsed_tt == 1) | (parsed_tt == 4) | (parsed_tt == 11)
                    tbl_ids[tt_locs[ok_tt]] = parsed_tt[ok_tt]

            for tbl in np.unique(tbl_ids):
                t_code = code if code is not None else GeneticCode.from_table(int(tbl))
                t_mask = tbl_ids == tbl
                if len(rep_idx := np.flatnonzero(t_mask & rep_mask).astype(np.int32)) > 0:
                    blocks.append((fb_arr[rep_idx], self._translate_readthrough_seqs(nt_seqs[rep_idx], t_code)))
                if len(clean_idx := np.flatnonzero(t_mask & ~rep_mask).astype(np.int32)) > 0:
                    blocks.append((fb_arr[clean_idx], nt_seqs[clean_idx].translate(code=t_code, to_stop=True)))

        if len(blocks) == 1 and len(blocks[0][0]) == m and np.array_equal(blocks[0][0], np.arange(m, dtype=np.int32)):
            b_seq = blocks[0][1]
            return Seqs(ids=ids, seqs=b_seq.seqs, offsets=b_seq.offsets, lengths=b_seq.lengths)
        order = np.concatenate([b[0] for b in blocks])
        merged = Seqs.concat([b[1] for b in blocks])[np.argsort(order).astype(np.int32)]
        return Seqs(ids=ids, seqs=merged.seqs, offsets=merged.offsets, lengths=merged.lengths)

    def to_genomes(
        self,
        *,
        key: FeatureKey | int | None = FeatureKey.CDS,
        include_pseudo: bool = True,
        per_record: bool = True,
        ids: Any | None = None,
        genome_offsets: Sequence[int] | np.ndarray[Any, Any] | None = None,
        expand_twins: bool = True,
    ) -> Genomes:
        r"""Compile annotated records into a CSR [`Genomes`][baclib.seq.genome.Genomes] synteny graph batch."""
        if len(self) == 0:
            return Genomes.empty()
        feats, rec_idx, _, c_offs = self._select_features(key, include_pseudo)
        total_v = len(feats)
        g_offs = (
            np.ascontiguousarray(genome_offsets, dtype=np.uint32).ravel()
            if genome_offsets is not None
            else (c_offs.astype(np.uint32) if per_record else np.array([0, total_v], dtype=np.uint32))
        )
        if total_v == 0:
            e = Types.EMPTY_U32
            return Genomes(e, g_offs, Types.ZERO_INDPTR_U32.copy(), e, e)
        return Genomes.from_features(
            feats,
            key=None,
            ids=ids,
            contig_indices=rec_idx if (genome_offsets is None and not per_record) else None,
            contig_offsets=c_offs,
            genome_offsets=g_offs,
            circular=self.circular,
            contig_lengths=self.seqs.lengths,
            expand_twins=expand_twins,
        )
