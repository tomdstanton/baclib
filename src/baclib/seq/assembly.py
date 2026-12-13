r"""CSR-native bidirected compacted contig assembly graphs (`ContigNode`, `ContigEdge`, `ContigPaths`, `Assembly`, `Assemblies`)."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self, cast

import numpy as np

from baclib.arrow import Arrow
from baclib.bitfield import BitField
from baclib.graph.models import Edge, Graph, Graphs, Node
from baclib.math.sparse import CSRMatrix
from baclib.native.loader import Native
from baclib.seq.align.cigar import Cigars
from baclib.seq.genome import AnnotatedSeqs, Genomes
from baclib.seq.models import FeatureKey, Features, Seqs
from baclib.seq.orf import Orfs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


class ContigNode(Node, total_bits=32):
    r"""32-bit bit-packed contig vertex (`COVERAGE`, `IS_TIP`, `IS_BRANCH`, `IS_CYCLE`, `IS_PLACEHOLDER`)."""

    __slots__ = ()
    COVERAGE = BitField(shift=0, width=20)
    IS_TIP = BitField(shift=20, width=1)
    IS_BRANCH = BitField(shift=21, width=1)
    IS_CYCLE = BitField(shift=22, width=1)
    IS_PLACEHOLDER = BitField(shift=23, width=1)

    def __new__(
        cls,
        coverage: int | None = None,
        *,
        is_tip: bool = False,
        is_branch: bool = False,
        is_cycle: bool = False,
        is_placeholder: bool = False,
    ) -> Self:
        if (
            coverage is not None
            and not (is_tip or is_branch or is_cycle or is_placeholder)
            and int(coverage) > cls.COVERAGE.max_val
        ):
            return super().__new__(cls, int(coverage) & 0xFFFFFFFF)
        cov = min(max(1 if coverage is None else int(coverage), 0), cls.COVERAGE.max_val)
        word = (
            cls.COVERAGE.encode(cov)
            | cls.IS_TIP.encode(int(bool(is_tip)))
            | cls.IS_BRANCH.encode(int(bool(is_branch)))
            | cls.IS_CYCLE.encode(int(bool(is_cycle)))
            | cls.IS_PLACEHOLDER.encode(int(bool(is_placeholder)))
        )
        return super().__new__(cls, word)

    @property
    def is_branch(self) -> bool:
        return bool(ContigNode.IS_BRANCH.extract(self))


class ContigEdge(Edge, total_bits=64):
    r"""64-bit bit-packed bidirected contig link (`DIRECTED`, `SRC_REV`, `TGT_REV`, `WEIGHT`, `SOURCE`, `TARGET`)."""

    __slots__ = ()
    SRC_REV = BitField(shift=1, width=1)
    TGT_REV = BitField(shift=2, width=1)
    WEIGHT = BitField(shift=3, width=29)

    def __new__(
        cls,
        source: int = 0,
        target: int | None = None,
        edge_type: int | None = None,
        *,
        directed: bool = True,
        src_rev: bool = False,
        tgt_rev: bool = False,
        weight: int = 1,
    ) -> Self:
        if target is None and edge_type is None:
            return super().__new__(cls, int(source))
        src, tgt = int(source), (0 if target is None else int(target))
        if src < 0 or tgt < 0:
            raise ValueError(f"{cls.__name__} endpoints must be non-negative, got ({src}, {tgt}).")
        if edge_type is not None:
            payload = int(edge_type) & cls._type_mask
        else:
            w = min(max(int(weight), 1), cls.WEIGHT.max_val)
            payload = (
                cls.DIRECTED.encode(int(bool(directed)))
                | cls.SRC_REV.encode(int(bool(src_rev)))
                | cls.TGT_REV.encode(int(bool(tgt_rev)))
                | cls.WEIGHT.encode(w)
            )
        return super().__new__(cls, payload | cls.SOURCE.pack(src) | cls.TARGET.pack(tgt))

    @property
    def src_rev(self) -> bool:
        return bool(ContigEdge.SRC_REV.extract(self))

    @property
    def tgt_rev(self) -> bool:
        return bool(ContigEdge.TGT_REV.extract(self))


class ContigPath(View["ContigPaths"]):
    r"""Lean zero-copy cursor over a single oriented GFA `P` scaffold path or `W` haplotype walk."""

    __slots__ = ()
    _batch: ContigPaths
    id: Column[bytes] = Column("ids", bytes)

    def __init__(
        self, id: bytes, nodes: Types.Int32Array | Sequence[int], strands: Types.Int8Array | Sequence[int]
    ) -> None:
        n_arr, s_arr = (
            np.ascontiguousarray(nodes, dtype=np.int32).ravel(),
            np.ascontiguousarray(strands, dtype=np.int8).ravel(),
        )
        if len(n_arr) != len(s_arr):
            raise ValueError(f"ContigPath nodes ({len(n_arr)}) and strands ({len(s_arr)}) must have equal length.")
        raw_id = bytes(id)
        ids_a = np.array([raw_id], dtype=f"|S{max(len(raw_id), 1)}")
        self._bind_batch(
            ContigPaths(ids_a, n_arr, s_arr, np.zeros(1, dtype=np.int32), np.array([len(n_arr)], dtype=np.int32)), 0
        )

    @property
    def nodes(self) -> Types.Int32Array:
        off = int(self._batch.offsets[self._index])
        return self._batch.nodes[off : off + int(self._batch.lengths[self._index])]

    @property
    def strands(self) -> Types.Int8Array:
        off = int(self._batch.offsets[self._index])
        return self._batch.strands[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        return int(self._batch.lengths[self._index])


@dataclass(frozen=True, slots=True)
class ContigPaths(RaggedBatch[ContigPath]):
    r"""Ragged Structure-of-Arrays (SoA) batch of oriented GFA `P` paths and `W` walks over contigs."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("nodes", "strands")
    ids: Types.BytesArray
    nodes: Types.Int32Array
    strands: Types.Int8Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array


class Assembly(Graph["Assemblies"]):
    r"""Lean zero-copy CSR cursor view of a single compacted contig assembly graph."""

    __slots__ = ()
    _batch: Assemblies
    _node_cls: ClassVar[type[Any]] = ContigNode
    _edge_cls: ClassVar[type[Edge]] = ContigEdge

    def _node_slice(self, arr: Any) -> Any:
        n_s, n_e = self._node_span()
        return arr[n_s:n_e]

    @property
    def contigs(self) -> Seqs[Any]:
        return self._node_slice(self._batch.contigs)

    @property
    def contig_lengths(self) -> Types.Int32Array:
        return self._node_slice(self._batch.contig_lengths)

    @property
    def kmer_counts(self) -> Types.UInt32Array:
        return self._node_slice(self._batch.kmer_counts)

    @property
    def depths(self) -> Types.Float32Array:
        return self._node_slice(self._batch.depths)

    @property
    def color_ids(self) -> Types.UInt32Array:
        return self._node_slice(self._batch.color_ids)

    @property
    def edge_cigars(self) -> Cigars:
        n_s, n_e = self._node_span()
        b = self._batch
        return b.edge_cigars[int(b.edge_indptr[n_s]) : int(b.edge_indptr[n_e])]

    @property
    def paths(self) -> ContigPaths:
        b = self._batch
        return b.paths[int(b.path_offsets[self._index]) : int(b.path_offsets[self._index + 1])]


@dataclass(slots=True, frozen=True)
class Assemblies(Graphs[Assembly]):
    r"""CSR-native Structure-of-Arrays (SoA) batch of compacted contig assembly graphs."""

    EMPTY_COLOR_CSR: ClassVar[CSRMatrix] = CSRMatrix.empty(0, 0)

    _node_fields: ClassVar[tuple[str, ...]] = ("contig_lengths", "kmer_counts", "depths", "color_ids")
    _record_fields: ClassVar[tuple[str, ...]] = ()
    _shared_fields: ClassVar[tuple[str, ...]] = ("color_meta", "cs_indptr", "cs_indices")
    _view_type: ClassVar[type[Any] | None] = Assembly

    contigs: Seqs[Any] = field(default_factory=Seqs.empty)
    contig_lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    kmer_counts: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    depths: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    color_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    edge_cigars: Cigars = field(default_factory=Cigars.empty)
    paths: ContigPaths = field(default_factory=ContigPaths.empty)
    path_offsets: Types.UInt32Array = field(default_factory=lambda: Types.ZERO_INDPTR_U32.copy())
    color_meta: Types.Int32Array = field(default_factory=lambda: np.zeros(2, dtype=np.int32))
    cs_indptr: Types.Int32Array = field(default_factory=lambda: Types.ZERO_INDPTR_I32.copy())
    cs_indices: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    _color_sets_cache: CSRMatrix | None = field(default=None, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        nv, ne, ng = len(self.node_types), len(self.edge_targets), max(len(self.node_offsets) - 1, 0)
        if nv > 0:
            if len(self.contigs) == 0:
                ids = Native.format_prefixed_ids(b"", nv, pad_width=0, start=1)
                z = np.zeros(nv, dtype=np.int32)
                object.__setattr__(self, "contigs", Seqs(ids, Types.EMPTY_U8, z, z.copy()))
            if len(self.contig_lengths) == 0:
                object.__setattr__(self, "contig_lengths", self.contigs.lengths.copy())
            if len(self.kmer_counts) == 0:
                object.__setattr__(self, "kmer_counts", np.zeros(nv, dtype=np.uint32))
            if len(self.depths) == 0:
                object.__setattr__(self, "depths", np.ones(nv, dtype=np.float32))
            if len(self.color_ids) == 0:
                object.__setattr__(self, "color_ids", np.zeros(nv, dtype=np.uint32))
        if ne > 0 and len(self.edge_cigars) == 0:
            object.__setattr__(self, "edge_cigars", Cigars.from_exact_matches(np.full(ne, -1, dtype=np.int32)))
        if len(self.path_offsets) != ng + 1:
            object.__setattr__(self, "path_offsets", np.zeros(ng + 1, dtype=np.uint32))
        self._freeze_arrays()

    @property
    def active_contigs(self) -> Seqs[Any]:
        if len(self.node_offsets) <= 1:
            return Seqs.empty()
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        return self.contigs if (n_s == 0 and n_e == len(self.contigs)) else self.contigs[n_s:n_e]

    @property
    def gc_contents(self) -> Types.Float32Array:
        r"""Per-contig fractional `G + C` content (`float32`) across active contigs."""
        return self.active_contigs.gc_contents()

    @property
    def is_circular_nodes(self) -> Types.BoolArray:
        return ContigNode.IS_CYCLE.extract_array(self.node_types) != np.uint32(0)

    @property
    def color_sets(self) -> CSRMatrix:
        if (cached := self._color_sets_cache) is not None:
            return cached
        nr, nc = int(self.color_meta[0]), int(self.color_meta[1])
        ones = np.ones(len(self.cs_indices), dtype=np.float64)
        cs = CSRMatrix(nr, nc, self.cs_indptr, self.cs_indices, ones) if (nr > 0 and nc > 0) else self.EMPTY_COLOR_CSR
        object.__setattr__(self, "_color_sets_cache", cs)
        return cs

    @property
    def is_colored(self) -> bool:
        return int(self.color_meta[0]) > 0 and int(self.color_meta[1]) > 0

    @property
    def num_colors(self) -> int:
        return int(self.color_meta[1])

    @classmethod
    def _make(cls, base: Any, nodes: Any, extras: Any, colors: Any, cache: CSRMatrix | None = None) -> Self:
        inst = cls(*base, *nodes, *extras, *colors)
        if cache is not None:
            object.__setattr__(inst, "_color_sets_cache", cache)
        return inst

    @staticmethod
    def _encode_node_types(
        n_v: int,
        ip: Types.UInt32Array,
        tg: Types.UInt32Array,
        et: Types.UInt32Array,
        depths: Types.Float32Array,
        seq_lengths: Types.Int32Array,
        ctg_lengths: Types.Int32Array,
    ) -> Types.UInt32Array:
        if n_v == 0:
            return Types.EMPTY_U32
        cov = np.clip(np.rint(depths), 0.0, float(ContigNode.COVERAGE.max_val)).astype(np.uint32)
        is_ph = ((seq_lengths == 0) & (ctg_lengths > 0)).astype(np.uint32)
        out_deg = np.zeros(2 * n_v, dtype=np.uint32)
        in_deg = np.zeros(2 * n_v, dtype=np.uint32)
        is_cyc = np.zeros(n_v, dtype=np.uint32)
        if len(tg) > 0:
            srcs = np.repeat(np.arange(n_v, dtype=np.uint32), np.diff(ip).astype(np.intp))
            sr = ContigEdge.SRC_REV.extract_array(et)
            tr = ContigEdge.TGT_REV.extract_array(et)
            np.add.at(out_deg, 2 * srcs + sr, 1)
            np.add.at(in_deg, 2 * tg + tr, 1)
            self_loops = (srcs == tg) & (sr == tr)
            if np.any(self_loops):
                is_cyc[srcs[self_loops]] = 1
        d_f_out, d_r_out = out_deg[0::2], out_deg[1::2]
        d_f_in, d_r_in = in_deg[0::2], in_deg[1::2]
        is_tip = (((d_f_out == 0) ^ (d_f_in == 0)) & (is_cyc == 0)).astype(np.uint32)
        is_br = ((d_f_out > 1) | (d_f_in > 1) | (d_r_out > 1) | (d_r_in > 1)).astype(np.uint32)
        return (
            ContigNode.COVERAGE.pack_array(cov)
            | ContigNode.IS_TIP.pack_array(is_tip)
            | ContigNode.IS_BRANCH.pack_array(is_br)
            | ContigNode.IS_CYCLE.pack_array(is_cyc)
            | ContigNode.IS_PLACEHOLDER.pack_array(is_ph)
        )

    @classmethod
    def from_parts(
        cls,
        contigs: Seqs[Any],
        *,
        contig_lengths: Types.Int32Array | None = None,
        kmer_counts: Types.UInt32Array | None = None,
        depths: Types.Float32Array | None = None,
        sources: Types.Int32Array | None = None,
        targets: Types.Int32Array | None = None,
        src_revs: Types.UInt8Array | None = None,
        tgt_revs: Types.UInt8Array | None = None,
        weights: Types.UInt32Array | None = None,
        cigars: Cigars | None = None,
        paths: ContigPaths | None = None,
        color_ids: Types.UInt32Array | None = None,
        color_sets: CSRMatrix | None = None,
        node_offsets: Types.UInt32Array | Sequence[int] | None = None,
        expand_twins: bool = True,
    ) -> Self:
        n_v = len(contigs)
        eff_paths = ContigPaths.empty() if paths is None else paths
        cs = cls.EMPTY_COLOR_CSR if color_sets is None else color_sets
        eff_no = (
            np.array([0, n_v], dtype=np.uint32)
            if node_offsets is None
            else np.ascontiguousarray(node_offsets, dtype=np.uint32).ravel()
        )
        n_g = max(len(eff_no) - 1, 0)
        p_offs = np.zeros(n_g + 1, dtype=np.uint32)
        if n_g > 0:
            p_offs[-1] = np.uint32(len(eff_paths))
        c_meta = np.array([cs.n_rows, cs.n_cols], dtype=np.int32)
        if n_v == 0:
            e = Types.EMPTY_U32
            return cls._make(
                (e, eff_no if n_g > 0 else np.zeros(2, dtype=np.uint32), Types.ZERO_INDPTR_U32.copy(), e, e),
                (Seqs.empty(), Types.EMPTY_I32, e, Types.EMPTY_F32, e),
                (Cigars.empty(), eff_paths, p_offs if n_g > 0 else np.zeros(2, dtype=np.uint32)),
                (c_meta, cs.indptr, cs.indices),
                cs,
            )

        ctg_lens = (
            contigs.lengths.copy()
            if contig_lengths is None
            else np.maximum(np.ascontiguousarray(contig_lengths, dtype=np.int32).ravel(), contigs.lengths)
        )
        kc = (
            np.zeros(n_v, dtype=np.uint32)
            if kmer_counts is None
            else np.ascontiguousarray(kmer_counts, dtype=np.uint32)
        )
        dp = np.ones(n_v, dtype=np.float32) if depths is None else np.ascontiguousarray(depths, dtype=np.float32)
        cids = np.zeros(n_v, dtype=np.uint32) if color_ids is None else np.ascontiguousarray(color_ids, dtype=np.uint32)

        m = 0 if sources is None else len(sources)
        if m == 0 or sources is None or targets is None:
            ip, tg, et, out_cig = np.zeros(n_v + 1, dtype=np.uint32), Types.EMPTY_U32, Types.EMPTY_U32, Cigars.empty()
        else:
            u_a, v_a = (
                np.ascontiguousarray(sources, dtype=np.uint32).ravel(),
                np.ascontiguousarray(targets, dtype=np.uint32).ravel(),
            )
            sr_a = np.zeros(m, dtype=np.uint8) if src_revs is None else np.ascontiguousarray(src_revs, dtype=np.uint8)
            tr_a = np.zeros(m, dtype=np.uint8) if tgt_revs is None else np.ascontiguousarray(tgt_revs, dtype=np.uint8)
            w_a = (
                np.ones(m, dtype=np.uint32)
                if weights is None
                else np.maximum(np.ascontiguousarray(weights, dtype=np.uint32), 1)
            )
            in_cig = Cigars.from_exact_matches(np.full(m, -1, dtype=np.int32)) if cigars is None else cigars
            if expand_twins and np.any(ns := ~((u_a == v_a) & (sr_a != tr_a))):
                u_orig = u_a
                u_a, v_a = np.concatenate((u_orig, v_a[ns])), np.concatenate((v_a, u_orig[ns]))
                sr_a, tr_a = np.concatenate((sr_a, 1 - tr_a[ns])), np.concatenate((tr_a, 1 - sr_a[ns]))
                w_a, in_cig = (
                    np.concatenate((w_a, w_a[ns])),
                    Cigars.concat([in_cig, in_cig[ns].reverse(swap_indels=True)]),
                )
            keys = (
                (u_a.astype(np.uint64) << np.uint64(34))
                | (v_a.astype(np.uint64) << np.uint64(2))
                | ((sr_a.astype(np.uint64) & np.uint64(1)) << np.uint64(1))
                | (tr_a.astype(np.uint64) & np.uint64(1))
            )
            order = np.argsort(keys, kind="stable")
            s_keys = keys[order]
            first = np.ones(len(s_keys), dtype=np.bool_)
            first[1:] = s_keys[1:] != s_keys[:-1]
            kept = order[first]
            ku, tg, ksr, ktr = u_a[kept], v_a[kept], sr_a[kept], tr_a[kept]
            kw = np.minimum(w_a[kept], np.uint32(ContigEdge.WEIGHT.max_val))
            ip = np.cumulative_sum(np.bincount(ku, minlength=n_v), dtype=np.uint32, include_initial=True)
            et = (
                np.uint32(ContigEdge.DIRECTED.encode(1))
                | (ksr.astype(np.uint32) << np.uint32(ContigEdge.SRC_REV.shift))
                | (ktr.astype(np.uint32) << np.uint32(ContigEdge.TGT_REV.shift))
                | (kw << np.uint32(ContigEdge.WEIGHT.shift))
            )
            out_cig = in_cig[kept]

        nt = cls._encode_node_types(n_v, ip, tg, et, dp, contigs.lengths, ctg_lens)
        return cls._make(
            (nt, eff_no, ip, tg, et),
            (contigs, ctg_lens, kc, dp, cids),
            (out_cig, eff_paths, p_offs),
            (c_meta, cs.indptr, cs.indices),
            cs,
        )

    @classmethod
    def from_seqs(
        cls,
        contigs: Seqs[Any],
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
        depths: Types.Float32Array | Sequence[float] | None = None,
        per_record: bool = False,
        expand_twins: bool = True,
    ) -> Self:
        r"""Wrap unlinked (or circular) [`Seqs`][baclib.seq.models.Seqs] into an [`Assemblies`][baclib.seq.assembly.Assemblies] batch."""
        n = len(contigs)
        if n == 0:
            return cls.empty()
        plain = Seqs(ids=contigs.ids, seqs=contigs.seqs, offsets=contigs.offsets, lengths=contigs.lengths)
        if isinstance(circular, (bool, np.bool_)):
            circ_arr = np.full(n, bool(circular), dtype=np.bool_)
        else:
            circ_arr = np.ascontiguousarray(circular, dtype=np.bool_).ravel()
            if len(circ_arr) != n:
                raise ValueError(f"circular length ({len(circ_arr)}) must match len(contigs) ({n}).")

        circ_idx = np.flatnonzero(circ_arr).astype(np.int32)
        cigs = Cigars.from_exact_matches(np.zeros(len(circ_idx), dtype=np.int32)) if len(circ_idx) > 0 else None
        dp = None if depths is None else np.ascontiguousarray(depths, dtype=np.float32).ravel()
        no = np.arange(n + 1, dtype=np.uint32) if per_record else np.array([0, n], dtype=np.uint32)
        return cls.from_parts(
            plain,
            depths=dp,
            sources=circ_idx if len(circ_idx) > 0 else None,
            targets=circ_idx if len(circ_idx) > 0 else None,
            cigars=cigs,
            node_offsets=no,
            expand_twins=expand_twins,
        )

    @classmethod
    def from_annotated(
        cls,
        annotated: AnnotatedSeqs,
        *,
        per_record: bool = False,
        expand_twins: bool = True,
    ) -> Self:
        r"""Construct an [`Assemblies`][baclib.seq.assembly.Assemblies] batch from [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs] (preserving `circular` topology)."""
        if len(annotated) == 0:
            return cls.empty()
        return cls.from_seqs(
            annotated.seqs,
            circular=annotated.circular,
            per_record=per_record,
            expand_twins=expand_twins,
        )

    def filter_edges(self, keep_mask: Types.BoolArray | Sequence[bool]) -> Self:
        r"""Filter stored CSR contig links, slicing `edge_cigars` and refreshing `ContigNode` degree/tip/branch bits."""
        if len(self) == 0:
            return self.empty()
        mask = np.ascontiguousarray(keep_mask, dtype=np.bool_)
        if mask.ndim != 1 or len(mask) != self.total_nnz:
            raise ValueError(f"keep_mask length ({len(mask)}) must match total_nnz ({self.total_nnz}).")
        n_s, n_e = int(self.node_offsets[0]), int(self.node_offsets[-1])
        e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
        old_ptr = (self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)).astype(np.int64)
        new_ip = np.cumulative_sum(mask, dtype=np.uint32, include_initial=True)[old_ptr]
        new_no = self.node_offsets - np.uint32(n_s)
        new_tg = self.edge_targets[e_s:e_e][mask] - np.uint32(n_s)
        new_et = self.edge_types[e_s:e_e][mask]
        new_cigs = self.edge_cigars[e_s:e_e][mask] if e_e > e_s else Cigars.empty()
        ctgs = self.active_contigs
        cl = self.contig_lengths[n_s:n_e]
        kc = self.kmer_counts[n_s:n_e]
        dp = self.depths[n_s:n_e]
        cids = self.color_ids[n_s:n_e]
        new_nt = self._encode_node_types(n_e - n_s, new_ip, new_tg, new_et, dp, ctgs.lengths, cl)
        p_s, p_e = int(self.path_offsets[0]), int(self.path_offsets[-1])
        pths = self.paths if (p_s == 0 and p_e == len(self.paths)) else self.paths[p_s:p_e]
        p_offs = self.path_offsets - np.uint32(p_s)
        return self._make(
            (new_nt, new_no, new_ip, new_tg, new_et),
            (ctgs, cl, kc, dp, cids),
            (new_cigs, pths, p_offs),
            (self.color_meta, self.cs_indptr, self.cs_indices),
            self._color_sets_cache,
        )

    def to_genomes(
        self,
        features: Features | Orfs | AnnotatedSeqs,
        contig_indices: Sequence[int] | np.ndarray[Any, Any] | None = None,
        *,
        key: FeatureKey | int | None = None,
        include_pseudo: bool = True,
        ids: Any | None = None,
        is_partial: Sequence[bool] | np.ndarray[Any, Any] | None = None,
        is_frameshifted: Sequence[bool] | np.ndarray[Any, Any] | None = None,
        is_split: Sequence[bool] | np.ndarray[Any, Any] | None = None,
        is_pseudo: Sequence[bool] | np.ndarray[Any, Any] | None = None,
        max_bridge_bp: int = 10_000,
        max_bridge_hops: int = 8,
        max_cross_gap: int | None = None,
        expand_twins: bool = True,
    ) -> Genomes:
        r"""Project this compacted contig assembly graph onto a positional [`Genomes`][baclib.seq.genome.Genomes] feature graph."""
        if len(self) == 0:
            return Genomes.empty()
        s0, s1 = int(self.node_offsets[0]), int(self.node_offsets[-1])
        n_contigs = s1 - s0
        asm_c_offs = self.node_offsets - np.uint32(s0)

        if isinstance(features, Orfs):
            raw_feats = features.to_features()
            eff_cidx = (
                features.contig_indices
                if contig_indices is None
                else np.ascontiguousarray(contig_indices, dtype=np.uint32).ravel()
            )
            eff_part: Sequence[bool] | np.ndarray[Any, Any] | None = (
                features.is_partial if is_partial is None else is_partial
            )
        elif isinstance(features, AnnotatedSeqs):
            raw_feats, ann_cidx, _, _ = features._select_features(key, include_pseudo)
            key = None
            eff_cidx = (
                ann_cidx if contig_indices is None else np.ascontiguousarray(contig_indices, dtype=np.uint32).ravel()
            )
            eff_part = is_partial
        else:
            if contig_indices is None:
                if n_contigs == 1:
                    eff_cidx = np.zeros(len(features), dtype=np.uint32)
                else:
                    raise ValueError(
                        "contig_indices is required when projecting Features onto a multi-contig Assemblies batch."
                    )
            else:
                eff_cidx = np.ascontiguousarray(contig_indices, dtype=np.uint32).ravel()
            raw_feats = features
            eff_part = is_partial

        if len(eff_cidx) != len(raw_feats):
            raise ValueError(f"contig_indices length ({len(eff_cidx)}) must match features length ({len(raw_feats)}).")

        if key is not None or not include_pseudo:
            pseudo_all = Genomes._is_pseudo_mask(raw_feats)
            mask = np.ones(len(raw_feats), dtype=np.bool_)
            if key is not None:
                mask &= raw_feats.keys == np.uint8(int(FeatureKey(int(key))))
            if not include_pseudo:
                mask &= ~pseudo_all
            if not np.all(mask):
                raw_feats = raw_feats[mask]
                eff_cidx = eff_cidx[mask]
                if eff_part is not None:
                    eff_part = np.ascontiguousarray(eff_part, dtype=np.bool_).ravel()[mask]
                if is_frameshifted is not None:
                    is_frameshifted = np.ascontiguousarray(is_frameshifted, dtype=np.bool_).ravel()[mask]
                if is_split is not None:
                    is_split = np.ascontiguousarray(is_split, dtype=np.bool_).ravel()[mask]
                if is_pseudo is not None:
                    is_pseudo = np.ascontiguousarray(is_pseudo, dtype=np.bool_).ravel()[mask]

        if len(raw_feats) > 0 and (int(np.min(eff_cidx)) < 0 or int(np.max(eff_cidx)) >= n_contigs):
            raise IndexError(f"contig_indices out of bounds for Assemblies batch with {n_contigs} total contigs.")

        inf_part, inf_fs, inf_sp, inf_ps = Genomes._infer_feature_flags(raw_feats)
        use_part = inf_part if eff_part is None else eff_part
        use_fs = inf_fs if is_frameshifted is None else is_frameshifted
        use_sp = inf_sp if is_split is None else is_split
        use_ps = inf_ps if is_pseudo is None else is_pseudo

        e0, e1 = int(self.edge_indptr[s0]), int(self.edge_indptr[s1])
        c_ip = self.edge_indptr[s0 : s1 + 1] - np.uint32(e0)
        c_tg = self.edge_targets[e0:e1] - np.uint32(s0)
        c_et = self.edge_types[e0:e1]
        c_ov = self.edge_cigars[e0:e1].query_lengths if e1 > e0 else np.empty(0, dtype=np.int32)
        c_lens = self.contig_lengths[s0:s1].astype(np.int64)
        circ = self.is_circular_nodes[s0:s1]

        return Genomes._build_projected_batch(
            raw_feats.intervals,
            eff_cidx,
            asm_c_offs,
            features=raw_feats,
            ids=ids,
            contig_lengths=c_lens,
            circular=circ,
            c_edge_indptr=c_ip,
            c_edge_targets=c_tg,
            c_edge_types=c_et,
            c_edge_overlaps=c_ov,
            is_partial=use_part,
            is_frameshifted=use_fs,
            is_split=use_sp,
            is_pseudo=use_ps,
            max_bridge_bp=max_bridge_bp,
            max_bridge_hops=max_bridge_hops,
            max_cross_gap=max_cross_gap,
            expand_twins=expand_twins,
        )

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        n_g = len(self)
        if n_g == 0:
            return self.empty()
        if isinstance(item, slice) and item.step in (None, 1):
            g_s, g_e, _ = item.indices(n_g)
            if g_s >= g_e:
                return self.empty()
            if g_s == 0 and g_e == n_g:
                return self
            n_s, n_e = int(self.node_offsets[g_s]), int(self.node_offsets[g_e])
            e_s, e_e = int(self.edge_indptr[n_s]), int(self.edge_indptr[n_e])
            p_s, p_e = int(self.path_offsets[g_s]), int(self.path_offsets[g_e])
            new_no = self.node_offsets[g_s : g_e + 1] - np.uint32(n_s)
            new_ip = self.edge_indptr[n_s : n_e + 1] - np.uint32(e_s)
            new_tg = self.edge_targets[e_s:e_e] - np.uint32(n_s)
            ctgs = self.contigs[n_s:n_e] if n_e > n_s else Seqs.empty()
            cigs = self.edge_cigars[e_s:e_e] if e_e > e_s else Cigars.empty()
            pths = self.paths[p_s:p_e] if p_e > p_s else ContigPaths.empty()
            p_offs = self.path_offsets[g_s : g_e + 1] - np.uint32(p_s)
            return self._make(
                (self.node_types[n_s:n_e], new_no, new_ip, new_tg, self.edge_types[e_s:e_e]),
                (
                    ctgs,
                    self.contig_lengths[n_s:n_e],
                    self.kmer_counts[n_s:n_e],
                    self.depths[n_s:n_e],
                    self.color_ids[n_s:n_e],
                ),
                (cigs, pths, p_offs),
                (self.color_meta, self.cs_indptr, self.cs_indices),
                self._color_sets_cache,
            )

        indices = self._normalize_indices(item)
        if len(indices) == 0:
            return self.empty()

        base: Graphs[Any] = Graphs._get_slice(cast(Any, self), indices)
        old_n_offs = self.node_offsets[:-1].astype(np.int32)
        sel_n_lens = (self.node_offsets[indices + 1] - self.node_offsets[indices]).astype(np.int32)
        new_n_offs = RaggedBatch.lengths_to_offsets(sel_n_lens)
        tot_n = int(new_n_offs[-1] + sel_n_lens[-1])
        n_idx = Native.ragged_expand_indices(old_n_offs, new_n_offs, sel_n_lens, indices, tot_n)

        g_e_ptr = self.edge_indptr[self.node_offsets]
        old_e_offs = g_e_ptr[:-1].astype(np.int32)
        sel_e_lens = (g_e_ptr[indices + 1] - g_e_ptr[indices]).astype(np.int32)
        new_e_offs = RaggedBatch.lengths_to_offsets(sel_e_lens)
        tot_e = int(new_e_offs[-1] + sel_e_lens[-1])
        e_idx = Native.ragged_expand_indices(old_e_offs, new_e_offs, sel_e_lens, indices, tot_e)

        old_p_offs = self.path_offsets[:-1].astype(np.int32)
        sel_p_lens = (self.path_offsets[indices + 1] - self.path_offsets[indices]).astype(np.int32)
        new_p_offs = RaggedBatch.lengths_to_offsets(sel_p_lens)
        tot_p = int(new_p_offs[-1] + sel_p_lens[-1])
        p_idx = Native.ragged_expand_indices(old_p_offs, new_p_offs, sel_p_lens, indices, tot_p)
        p_cnts = np.cumulative_sum(sel_p_lens, dtype=np.uint32, include_initial=True)

        ctgs = self.contigs[n_idx] if tot_n > 0 else Seqs.empty()
        cigs = self.edge_cigars[e_idx] if tot_e > 0 else Cigars.empty()
        pths = self.paths[p_idx] if tot_p > 0 else ContigPaths.empty()
        return self._make(
            (base.node_types, base.node_offsets, base.edge_indptr, base.edge_targets, base.edge_types),
            (
                ctgs,
                self.contig_lengths[n_idx],
                self.kmer_counts[n_idx],
                self.depths[n_idx],
                self.color_ids[n_idx],
            ),
            (cigs, pths, p_cnts),
            (self.color_meta, self.cs_indptr, self.cs_indices),
            self._color_sets_cache,
        )

    @classmethod
    def concat(cls, batches: Iterable[Self], *, _copy_single: bool = False) -> Self:
        bs = [b for b in batches if len(b) > 0]
        if not bs:
            return cls.empty()
        if len(bs) == 1 and not _copy_single:
            return bs[0]
        nt, no, ip, tg, et = cls._concat_soa_base(bs)
        ctgs = Seqs.concat([b.contigs[int(b.node_offsets[0]) : int(b.node_offsets[-1])] for b in bs])
        cl = np.concatenate([b.contig_lengths[int(b.node_offsets[0]) : int(b.node_offsets[-1])] for b in bs])
        kc = np.concatenate([b.kmer_counts[int(b.node_offsets[0]) : int(b.node_offsets[-1])] for b in bs])
        dp = np.concatenate([b.depths[int(b.node_offsets[0]) : int(b.node_offsets[-1])] for b in bs])
        cids = np.concatenate([b.color_ids[int(b.node_offsets[0]) : int(b.node_offsets[-1])] for b in bs])
        cigs = Cigars.concat(
            [
                b.edge_cigars[int(b.edge_indptr[int(b.node_offsets[0])]) : int(b.edge_indptr[int(b.node_offsets[-1])])]
                for b in bs
            ]
        )
        pths = ContigPaths.concat([b.paths[int(b.path_offsets[0]) : int(b.path_offsets[-1])] for b in bs])
        p_lens = np.concatenate([np.diff(b.path_offsets) for b in bs])
        p_offs = np.cumulative_sum(p_lens, dtype=np.uint32, include_initial=True)
        b0 = bs[0]
        return cls._make(
            (nt, no, ip, tg, et),
            (ctgs, cl, kc, dp, cids),
            (cigs, pths, p_offs),
            (b0.color_meta, b0.cs_indptr, b0.cs_indices),
            b0._color_sets_cache,
        )

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        norm = self.concat([self], _copy_single=True) if int(self.node_offsets[0]) > 0 else self
        cols = Graphs._to_arrow_columns(cast(Any, norm), prefix=prefix)
        n_offs = norm.node_offsets[:-1].astype(np.int32)
        n_lens = np.diff(norm.node_offsets).astype(np.int32)
        for k, v in norm.contigs._to_arrow_columns().items():
            cols[f"{prefix}contigs.{k}"] = Arrow.Column(n_offs, n_lens, v, binary=False)
        for fn in ("contig_lengths", "kmer_counts", "depths", "color_ids"):
            cols[f"{prefix}{fn}"] = Arrow.Column(n_offs, n_lens, getattr(norm, fn), binary=False)
        e_offs = norm.edge_indptr[norm.node_offsets[:-1]].astype(np.int32)
        e_lens = np.diff(norm.edge_indptr[norm.node_offsets]).astype(np.int32)
        for k, v in norm.edge_cigars._to_arrow_columns().items():
            cols[f"{prefix}edge_cigars.{k}"] = Arrow.Column(e_offs, e_lens, v, binary=False)
        p_offs = norm.path_offsets[:-1].astype(np.int32)
        p_lens = np.diff(norm.path_offsets).astype(np.int32)
        for k, v in norm.paths._to_arrow_columns().items():
            cols[f"{prefix}paths.{k}"] = Arrow.Column(p_offs, p_lens, v, binary=False)
        return cols

    @staticmethod
    def _unwrap_arrow_col(cols: Mapping[str, Any], key: str, dt: Any) -> Any:
        raw = cols[key]
        return Arrow.coerce_column(raw.values if isinstance(raw, Arrow.Column) else raw, dt)

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        base = Graphs._from_arrow_columns(cols, prefix=prefix)
        ctg_cols = {
            k[len(f"{prefix}contigs.") :]: (v.values if isinstance(v, Arrow.Column) else v)
            for k, v in cols.items()
            if k.startswith(f"{prefix}contigs.")
        }
        cig_cols = {
            k[len(f"{prefix}edge_cigars.") :]: (v.values if isinstance(v, Arrow.Column) else v)
            for k, v in cols.items()
            if k.startswith(f"{prefix}edge_cigars.")
        }
        pth_cols: dict[str, Any] = {}
        p_offs = np.zeros(len(base) + 1, dtype=np.uint32)
        for k, v in cols.items():
            if k.startswith(f"{prefix}paths."):
                if isinstance(v, Arrow.Column):
                    p_offs = np.zeros(len(v.lengths) + 1, dtype=np.uint32)
                    p_offs[1:] = np.cumsum(v.lengths, dtype=np.uint32)
                    pth_cols[k[len(f"{prefix}paths.") :]] = v.values
                else:
                    pth_cols[k[len(f"{prefix}paths.") :]] = v
        ctgs = Seqs._from_arrow_columns(ctg_cols) if ctg_cols else Seqs.empty()
        cigs = Cigars._from_arrow_columns(cig_cols) if cig_cols else Cigars.empty()
        pths = ContigPaths._from_arrow_columns(pth_cols) if pth_cols else ContigPaths.empty()

        return cls._make(
            (base.node_types, base.node_offsets, base.edge_indptr, base.edge_targets, base.edge_types),
            (
                ctgs,
                cls._unwrap_arrow_col(cols, f"{prefix}contig_lengths", np.int32),
                cls._unwrap_arrow_col(cols, f"{prefix}kmer_counts", np.uint32),
                cls._unwrap_arrow_col(cols, f"{prefix}depths", np.float32),
                cls._unwrap_arrow_col(cols, f"{prefix}color_ids", np.uint32),
            ),
            (cigs, pths, p_offs),
            (np.zeros(2, dtype=np.int32), Types.ZERO_INDPTR_I32.copy(), Types.EMPTY_I32),
        )
