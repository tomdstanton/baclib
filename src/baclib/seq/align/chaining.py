r"""Collinear anchor chaining (`minimap2`-style concave-gap Rust DP) and `Intervals`-backed ragged SoA containers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from baclib.interval import Interval, Intervals
from baclib.native.align import NativeAlign
from baclib.seq.align.anchors import Anchors
from baclib.seq.models import Seqs
from baclib.struct import Column, RaggedBatch, Struct, View
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class Chain(View["Chains"]):
    r"""Immutable scalar cursor of a single collinear anchor chain between a query and target sequence."""

    __slots__ = ()
    _batch: Chains
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    score: Column[int] = Column("scores", int)
    sub_score: Column[int] = Column("sub_scores", int)
    mapq: Column[int] = Column("mapq", int)
    query_interval: Column[Interval] = Column("query_intervals")
    target_interval: Column[Interval] = Column("target_intervals")
    is_primary: Column[bool] = Column("is_primary", bool)

    def __init__(
        self,
        query_index: int,
        target_index: int,
        score: int,
        query_interval: Interval,
        target_interval: Interval,
        is_primary: bool,
        q_pos: Types.Int32Array | Sequence[int],
        t_pos: Types.Int32Array | Sequence[int],
        spans: Types.UInt16Array | Sequence[int],
        *,
        sub_score: int = 0,
        mapq: int | None = None,
    ) -> None:
        qp_arr = np.ascontiguousarray(q_pos, dtype=np.int32).ravel()
        tp_arr = np.ascontiguousarray(t_pos, dtype=np.int32).ravel()
        sp_arr = np.ascontiguousarray(spans, dtype=np.uint16).ravel()
        eff_mq = (60 if is_primary else 0) if mapq is None else max(0, min(int(mapq), 255))
        self._bind_row(
            query_indices=query_index,
            target_indices=target_index,
            scores=score,
            sub_scores=sub_score,
            mapq=eff_mq,
            query_intervals=query_interval.to_batch(),
            target_intervals=target_interval.to_batch(),
            is_primary=is_primary,
            offsets=0,
            lengths=len(qp_arr),
            anchor_q_pos=qp_arr,
            anchor_t_pos=tp_arr,
            anchor_spans=sp_arr,
        )

    @property
    def q_pos(self) -> Types.Int32Array:
        r"""Zero-copy 1D array view of anchor query start coordinates (in $5' \to 3'$ oriented query space)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.anchor_q_pos[off : off + int(self._batch.lengths[self._index])]

    @property
    def t_pos(self) -> Types.Int32Array:
        r"""Zero-copy 1D array view of anchor target start coordinates."""
        off = int(self._batch.offsets[self._index])
        return self._batch.anchor_t_pos[off : off + int(self._batch.lengths[self._index])]

    @property
    def spans(self) -> Types.UInt16Array:
        r"""Zero-copy 1D array view of anchor match spans (`k`)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.anchor_spans[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the number of anchors in this chain."""
        return int(self._batch.lengths[self._index])


@dataclass(frozen=True, slots=True)
class Chains(RaggedBatch[Chain]):
    r"""Ragged Structure-of-Arrays (SoA) batch container for collinear anchor chains."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("anchor_q_pos", "anchor_t_pos", "anchor_spans")

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    scores: Types.Int32Array
    sub_scores: Types.Int32Array
    mapq: Types.UInt8Array
    query_intervals: Intervals
    target_intervals: Intervals
    is_primary: Types.BoolArray
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    anchor_q_pos: Types.Int32Array
    anchor_t_pos: Types.Int32Array
    anchor_spans: Types.UInt16Array

    @property
    def strands(self) -> Types.Int8Array:
        r"""1D `int8` array of query strand orientations (`+1`, `-1`, or `0`) per chain."""
        return self.query_intervals.strands

    def primary(self) -> Chains:
        r"""Return only primary chains (`self[self.is_primary]`)."""
        return self[self.is_primary]

    def top_chains(self) -> Chains:
        r"""Select the single highest-scoring chain for each unique query sequence."""
        if len(self) == 0:
            return self
        return self[Anchors._select_top_per_query(self.query_indices, self.scores)]

    def to_anchors(self) -> Anchors:
        r"""Convert chains into pair-level consensus [`Anchors`][baclib.seq.align.anchors.Anchors]."""
        if len(self) == 0:
            return Anchors.empty()
        has_a = (self.lengths > 0) & (len(self.anchor_q_pos) > 0)
        safe_off = np.clip(self.offsets, 0, max(len(self.anchor_q_pos) - 1, 0))
        q_oriented = np.where(has_a, self.anchor_q_pos[safe_off], self.query_intervals.starts).astype(np.int32)
        t_starts = self.target_intervals.starts
        spans = np.minimum(np.iinfo(np.uint16).max, np.maximum(1, self.query_intervals.lengths)).astype(np.uint16)
        return Anchors(
            query_indices=self.query_indices,
            target_indices=self.target_indices,
            scores=np.maximum(0, self.scores).astype(np.uint32),
            offsets=(q_oriented - t_starts).astype(np.int32),
            q_pos=q_oriented,
            t_pos=t_starts,
            spans=spans,
            strands=self.query_intervals.strands,
        )

    def extract_sequences(self, queries: Seqs, targets: Seqs) -> tuple[Seqs, Seqs]:
        r"""Extract parallel batches of query and target sequences mapped by this `Chains` batch."""
        return queries[self.query_indices], targets[self.target_indices]


@dataclass(frozen=True, slots=True)
class Chainer(Struct):
    r"""Collinear anchor chaining engine (`minimap2`-style concave-gap Rust DP)."""

    max_dist_x: int = 5000
    max_dist_y: int = 5000
    max_band: int = 500
    min_cnt: int = 2
    min_score: int = 20
    gap_scale: float = 1.0
    max_skip: int = 25
    mask_level: float = 0.5

    def __call__(
        self,
        anchors: Anchors,
        *,
        queries: Seqs[Any] | Types.Int32Array | Sequence[int] | None = None,
        primary_only: bool = False,
    ) -> Chains:
        r"""Chain unaggregated [`Anchors`][baclib.seq.align.anchors.Anchors] into collinear [`Chains`][baclib.seq.align.chaining.Chains]."""
        if len(anchors) == 0:
            return Chains.empty()

        if queries is None:
            q_lens_arg = Types.EMPTY_I32
        elif isinstance(queries, Seqs):
            q_lens_arg = np.ascontiguousarray(queries.lengths, dtype=np.int32)
        else:
            q_lens_arg = np.ascontiguousarray(queries, dtype=np.int32).ravel()

        (
            q_idx,
            t_idx,
            scores,
            sub_scores,
            mapq,
            q_starts,
            q_ends,
            q_strands,
            t_starts,
            t_ends,
            t_strands,
            is_primary,
            offsets,
            lengths,
            anchor_q_pos,
            anchor_t_pos,
            anchor_spans,
        ) = NativeAlign.chain_anchors(
            anchors,
            q_lens_arg,
            int(self.max_dist_x),
            int(self.max_dist_y),
            int(self.max_band),
            int(self.min_cnt),
            int(self.min_score),
            float(self.gap_scale),
            int(self.max_skip),
            float(self.mask_level),
        )
        if len(q_idx) == 0:
            return Chains.empty()

        chains = Chains(
            query_indices=q_idx,
            target_indices=t_idx,
            scores=scores,
            sub_scores=sub_scores,
            mapq=mapq,
            query_intervals=Intervals(q_starts, q_ends, q_strands),
            target_intervals=Intervals(t_starts, t_ends, t_strands),
            is_primary=is_primary,
            offsets=offsets,
            lengths=lengths,
            anchor_q_pos=anchor_q_pos,
            anchor_t_pos=anchor_t_pos,
            anchor_spans=anchor_spans,
        )
        return chains.primary() if primary_only else chains
