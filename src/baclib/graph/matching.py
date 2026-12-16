r"""Sparse Attributed Graph Matching (`SparseFAQ`) and relational matching containers (`GraphMatching`, `GraphMatchings`)."""

from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.graph import NativeGraph
from baclib.graph.models import Graphs
from baclib.math.sparse import CSRMatrix
from baclib.struct import Column, RaggedBatch, Struct, View
from baclib.types import Types


class GraphMatching(View["GraphMatchings"]):
    r"""Immutable zero-copy cursor for a single attributed graph-pair matching."""

    __slots__ = ()
    _batch: GraphMatchings
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    score: Column[float] = Column("scores", float)
    edge_score: Column[float] = Column("edge_scores", float)
    node_score: Column[float] = Column("node_scores", float)
    iterations: Column[int] = Column("iterations", int)

    def __init__(
        self,
        query_nodes: Types.Int32Array | Sequence[int] = (),
        target_nodes: Types.Int32Array | Sequence[int] = (),
        *,
        score: float = 0.0,
        edge_score: float = 0.0,
        node_score: float = 0.0,
        iterations: int = 0,
        query_index: int = 0,
        target_index: int = 0,
    ) -> None:
        qn = np.ascontiguousarray(query_nodes, dtype=np.int32).ravel()
        tn = np.ascontiguousarray(target_nodes, dtype=np.int32).ravel()
        if len(qn) != len(tn):
            raise ValueError(f"query_nodes ({len(qn)}) and target_nodes ({len(tn)}) must have equal length.")
        self._bind_batch(
            GraphMatchings(
                query_indices=np.array([int(query_index)], dtype=np.uint32),
                target_indices=np.array([int(target_index)], dtype=np.uint32),
                scores=np.array([float(score)], dtype=np.float64),
                edge_scores=np.array([float(edge_score)], dtype=np.float64),
                node_scores=np.array([float(node_score)], dtype=np.float64),
                iterations=np.array([int(iterations)], dtype=np.int32),
                query_nodes=qn,
                target_nodes=tn,
                offsets=np.zeros(1, dtype=np.int32),
                lengths=np.array([len(qn)], dtype=np.int32),
            ),
            0,
        )

    @property
    def query_nodes(self) -> Types.Int32Array:
        r"""Zero-copy local query vertex indices matched to `target_nodes`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.query_nodes[off : off + int(self._batch.lengths[self._index])]

    @property
    def target_nodes(self) -> Types.Int32Array:
        r"""Zero-copy local target vertex indices matched to `query_nodes`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.target_nodes[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        return int(self._batch.lengths[self._index])


class GraphMatchings(RaggedBatch[GraphMatching]):
    r"""First-class ragged Structure-of-Arrays (SoA) batch of pairwise graph matchings."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("query_nodes", "target_nodes")

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    scores: Types.Float64Array
    edge_scores: Types.Float64Array
    node_scores: Types.Float64Array
    iterations: Types.Int32Array
    query_nodes: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    target_nodes: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)

    def to_csr(
        self,
        n_queries: int,
        n_targets: int | None = None,
        *,
        symmetric: bool = False,
        metric: Literal["score", "edge_score", "node_score"] = "score",
    ) -> CSRMatrix:
        r"""Convert pairwise matching scores into a `(n_queries, n_targets)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix]."""
        nq = max(0, int(n_queries))
        nt = nq if n_targets is None else max(0, int(n_targets))
        if symmetric and nq != nt:
            raise ValueError(f"symmetric=True requires square output dimensions, got ({nq}, {nt}).")
        match metric:
            case "score":
                vals = self.scores
            case "edge_score":
                vals = self.edge_scores
            case "node_score":
                vals = self.node_scores
            case _:
                raise ValueError(f"metric must be 'score', 'edge_score', or 'node_score'; got {metric!r}.")
        if len(self) == 0 or nq == 0 or nt == 0:
            return CSRMatrix.empty(nq, nt)
        rows = self.query_indices.astype(np.int32, copy=False)
        cols = self.target_indices.astype(np.int32, copy=False)
        if symmetric:
            off_diag = rows != cols
            if bool(np.any(off_diag)):
                rows = np.concatenate((rows, cols[off_diag]))
                cols = np.concatenate((cols, self.query_indices.astype(np.int32, copy=False)[off_diag]))
                vals = np.concatenate((vals, vals[off_diag]))
        return CSRMatrix.from_coo(nq, nt, rows, cols, vals, dup_op="max")


class SparseFAQ(Struct, kw_only=True):
    r"""Frank-Wolfe Sparse Attributed Graph Matching engine (`SparseFAQ`) for `CSRMatrix` channels and batched `Graphs`."""

    max_iter: int = 30
    tol: float = 1e-6
    max_cardinality: bool = False
    min_gain: float = 0.0
    node_weight: float = 1.0
    edge_weight: float = 1.0
    use_edge_weights: bool = True
    ignore_zero_labels: bool = True

    def __post_init__(self) -> None:
        if int(self.max_iter) < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        if float(self.tol) <= 0.0:
            raise ValueError(f"tol must be > 0.0, got {self.tol}.")
        if float(self.min_gain) < 0.0:
            raise ValueError(f"min_gain must be >= 0.0, got {self.min_gain}.")
        if float(self.node_weight) < 0.0:
            raise ValueError(f"node_weight must be >= 0.0, got {self.node_weight}.")
        if float(self.edge_weight) < 0.0:
            raise ValueError(f"edge_weight must be >= 0.0, got {self.edge_weight}.")
        object.__setattr__(self, "max_iter", int(self.max_iter))
        object.__setattr__(self, "tol", float(self.tol))
        object.__setattr__(self, "max_cardinality", bool(self.max_cardinality))
        object.__setattr__(self, "min_gain", float(self.min_gain))
        object.__setattr__(self, "node_weight", float(self.node_weight))
        object.__setattr__(self, "edge_weight", float(self.edge_weight))
        object.__setattr__(self, "use_edge_weights", bool(self.use_edge_weights))
        object.__setattr__(self, "ignore_zero_labels", bool(self.ignore_zero_labels))
        super().__post_init__()

    @staticmethod
    def _coerce_channels(mats: CSRMatrix | Sequence[CSRMatrix], name: str) -> list[CSRMatrix]:
        if isinstance(mats, CSRMatrix):
            out = [mats]
        else:
            out = list(mats)
        if not out:
            raise ValueError(f"{name} must contain at least one CSRMatrix channel.")
        n = out[0].n_rows
        for m in out:
            if not isinstance(m, CSRMatrix):
                raise TypeError(f"{name} channels must be CSRMatrix instances, got {type(m).__name__}.")
            if m.n_rows != m.n_cols or m.n_rows != n:
                raise ValueError(f"All {name} channels must be square ({n}, {n}), got {m.shape}.")
        return out

    @staticmethod
    def _coerce_candidates(
        candidates: CSRMatrix | tuple[ArrayLike, ArrayLike] | None,
        n_q: int,
        n_t: int,
        self_compare: bool,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        if candidates is None:
            if self_compare:
                qi, ti = np.triu_indices(n_q, k=1)
                return np.ascontiguousarray(qi, dtype=np.uint32), np.ascontiguousarray(ti, dtype=np.uint32)
            qi = np.repeat(np.arange(n_q, dtype=np.uint32), n_t)
            ti = np.tile(np.arange(n_t, dtype=np.uint32), n_q)
            return qi, ti
        if isinstance(candidates, CSRMatrix):
            if candidates.shape != (n_q, n_t):
                raise ValueError(f"candidates CSRMatrix shape {candidates.shape} must match ({n_q}, {n_t}).")
            if candidates.nnz == 0:
                return Types.EMPTY_U32, Types.EMPTY_U32
            counts = np.diff(candidates.indptr)
            qi = np.repeat(np.arange(n_q, dtype=np.uint32), counts)
            ti = np.ascontiguousarray(candidates.indices, dtype=np.uint32)
            return qi, ti
        raw_q, raw_t = candidates
        qi = np.ascontiguousarray(raw_q, dtype=np.int64).ravel()
        ti = np.ascontiguousarray(raw_t, dtype=np.int64).ravel()
        if len(qi) != len(ti):
            raise ValueError(f"candidates query_indices ({len(qi)}) and target_indices ({len(ti)}) must match.")
        if len(qi) > 0:
            if int(qi.min()) < 0 or int(qi.max()) >= n_q:
                raise IndexError(f"Candidate query index out of bounds for batch of length {n_q}.")
            if int(ti.min()) < 0 or int(ti.max()) >= n_t:
                raise IndexError(f"Candidate target index out of bounds for batch of length {n_t}.")
        return qi.astype(np.uint32, copy=False), ti.astype(np.uint32, copy=False)

    @staticmethod
    def _coerce_node_weights(
        weights: Types.Float64Array | ArrayLike | None,
        expected_len: int,
        name: str,
    ) -> Types.Float64Array | None:
        if weights is None:
            return None
        arr = np.ascontiguousarray(weights, dtype=np.float64).ravel()
        if len(arr) != expected_len:
            raise ValueError(f"{name} length ({len(arr)}) must match total active nodes ({expected_len}).")
        if len(arr) > 0 and not bool(np.all(np.isfinite(arr) & (arr >= 0.0))):
            raise ValueError(f"{name} must contain finite non-negative float64 values.")
        return arr

    @staticmethod
    def _coerce_global_seeds(
        seeds: CSRMatrix | tuple[ArrayLike, ArrayLike] | None,
        q_node_offsets: Types.UInt32Array,
        t_node_offsets: Types.UInt32Array,
    ) -> CSRMatrix | None:
        if seeds is None:
            return None
        n_q_nodes = int(q_node_offsets[-1] - q_node_offsets[0]) if len(q_node_offsets) > 1 else 0
        n_t_nodes = int(t_node_offsets[-1] - t_node_offsets[0]) if len(t_node_offsets) > 1 else 0
        if isinstance(seeds, CSRMatrix):
            if seeds.shape != (n_q_nodes, n_t_nodes):
                raise ValueError(f"seeds CSRMatrix shape {seeds.shape} must match ({n_q_nodes}, {n_t_nodes}).")
            if seeds.nnz == 0:
                return None
            counts = np.diff(seeds.indptr)
            sq = np.repeat(np.arange(n_q_nodes, dtype=np.int64), counts)
            st = np.ascontiguousarray(seeds.indices, dtype=np.int64)
        else:
            raw_q, raw_t = seeds
            sq = np.ascontiguousarray(raw_q, dtype=np.int64).ravel()
            st = np.ascontiguousarray(raw_t, dtype=np.int64).ravel()
            if len(sq) != len(st):
                raise ValueError(f"seeds row ({len(sq)}) and col ({len(st)}) lengths must match.")
            if len(sq) == 0:
                return None
            if int(sq.min()) < 0 or int(sq.max()) >= n_q_nodes or int(st.min()) < 0 or int(st.max()) >= n_t_nodes:
                raise IndexError(f"seeds indices out of bounds for node counts ({n_q_nodes}, {n_t_nodes}).")
        q_rel_hi = (q_node_offsets[1:] - q_node_offsets[0]).astype(np.int64)
        t_rel_hi = (t_node_offsets[1:] - t_node_offsets[0]).astype(np.int64)
        qg = np.searchsorted(q_rel_hi, sq, side="right").astype(np.uint64)
        tg = np.searchsorted(t_rel_hi, st, side="right").astype(np.uint64)
        row_keys = (sq.astype(np.uint64) << np.uint64(32)) | tg
        col_keys = (qg << np.uint64(32)) | st.astype(np.uint64)
        if len(np.unique(row_keys)) != len(sq) or len(np.unique(col_keys)) != len(st):
            raise ValueError("seeds must define a 1-to-1 partial injection within each graph pair.")
        return CSRMatrix.from_coo(
            n_q_nodes,
            n_t_nodes,
            sq.astype(np.int32, copy=False),
            st.astype(np.int32, copy=False),
            np.ones(len(sq), dtype=np.float64),
            dup_op="max",
        )

    def match_csr(
        self,
        a: CSRMatrix | Sequence[CSRMatrix],
        b: CSRMatrix | Sequence[CSRMatrix],
        similarity: CSRMatrix | None = None,
        *,
        channel_weights: Types.Float64Array | Sequence[float] | None = None,
        seeds: tuple[ArrayLike, ArrayLike] | None = None,
        score_only: bool = False,
    ) -> GraphMatchings:
        r"""Match single- or multi-channel `CSRMatrix` graphs `(a, b)` into a [`GraphMatchings`][baclib.graph.matching.GraphMatchings] batch."""
        a_ch = self._coerce_channels(a, "a")
        b_ch = self._coerce_channels(b, "b")
        if len(a_ch) != len(b_ch):
            raise ValueError(f"a ({len(a_ch)}) and b ({len(b_ch)}) must have matching channel counts.")
        n1, n2 = a_ch[0].n_rows, b_ch[0].n_rows
        if similarity is not None and similarity.shape != (n1, n2):
            raise ValueError(f"similarity shape {similarity.shape} must match ({n1}, {n2}).")
        if channel_weights is None:
            cw = np.full(len(a_ch), self.edge_weight, dtype=np.float64)
        else:
            cw = np.ascontiguousarray(channel_weights, dtype=np.float64).ravel()
            if len(cw) != len(a_ch):
                raise ValueError(f"channel_weights length ({len(cw)}) must match channels ({len(a_ch)}).")
            cw = cw * self.edge_weight

        sr: Types.Int32Array | None = None
        sc: Types.Int32Array | None = None
        if seeds is not None:
            raw_r = np.ascontiguousarray(seeds[0], dtype=np.int64).ravel()
            raw_c = np.ascontiguousarray(seeds[1], dtype=np.int64).ravel()
            if len(raw_r) != len(raw_c):
                raise ValueError(f"seeds row ({len(raw_r)}) and col ({len(raw_c)}) lengths must match.")
            if len(raw_r) > 0:
                if int(raw_r.min()) < 0 or int(raw_r.max()) >= n1 or int(raw_c.min()) < 0 or int(raw_c.max()) >= n2:
                    raise IndexError(f"seeds indices out of bounds for shapes ({n1}, {n2}).")
                if len(np.unique(raw_r)) != len(raw_r) or len(np.unique(raw_c)) != len(raw_c):
                    raise ValueError("seeds must define a 1-to-1 partial injection (duplicate row or col detected).")
            sr = raw_r.astype(np.int32, copy=False)
            sc = raw_c.astype(np.int32, copy=False)

        if n1 == 0 or n2 == 0:
            return GraphMatchings.empty()

        return NativeGraph.faq_match_csr(
            a_ch,
            b_ch,
            cw,
            similarity,
            sr,
            sc,
            max_iter=self.max_iter,
            tol=self.tol,
            max_cardinality=self.max_cardinality,
            min_gain=self.min_gain,
            node_weight=self.node_weight,
            score_only=bool(score_only),
            out_cls=GraphMatchings,
        )

    def match_pairs(
        self,
        queries: Graphs[Any],
        targets: Graphs[Any] | None = None,
        candidates: CSRMatrix | tuple[ArrayLike, ArrayLike] | None = None,
        *,
        query_labels: Types.UInt32Array | Sequence[int] | None = None,
        target_labels: Types.UInt32Array | Sequence[int] | None = None,
        similarity: CSRMatrix | None = None,
        label_similarity: CSRMatrix | None = None,
        seeds: CSRMatrix | tuple[ArrayLike, ArrayLike] | None = None,
        query_node_weights: Types.Float64Array | ArrayLike | None = None,
        target_node_weights: Types.Float64Array | ArrayLike | None = None,
        node_mask: int | None = None,
        edge_mask: int | None = None,
        score_only: bool = False,
    ) -> GraphMatchings:
        r"""Run parallel Rayon-batched `SparseFAQ` matching over candidate graph pairs in `(queries, targets)`.

        Supports occurrence-level continuous `similarity` (`(queries.total_nodes, targets.total_nodes)`),
        vocabulary-level `label_similarity` (`(V_q, V_t)` indexed by integer node labels), pinned global
        `seeds`, and per-node `query_node_weights` / `target_node_weights`. When using `0`-based vocabulary
        indices with `label_similarity` (where label `0` is a valid vocabulary entry rather than an unlabeled
        sentinel), instantiate `SparseFAQ(..., ignore_zero_labels=False)`.
        """
        self_compare = targets is None
        eff_targets = queries if self_compare else targets
        n_q, n_t = len(queries), len(eff_targets)
        n_q_nodes, n_t_nodes = queries.total_nodes, eff_targets.total_nodes

        if similarity is not None and label_similarity is not None:
            raise ValueError("Cannot specify both 'similarity' and 'label_similarity' simultaneously.")
        if similarity is not None and similarity.shape != (n_q_nodes, n_t_nodes):
            raise ValueError(f"similarity shape {similarity.shape} must match ({n_q_nodes}, {n_t_nodes}).")

        ql: Types.UInt32Array | None = None
        if query_labels is not None:
            ql = np.ascontiguousarray(query_labels, dtype=np.uint32).ravel()
            if len(ql) != n_q_nodes:
                raise ValueError(f"query_labels length ({len(ql)}) must match queries.total_nodes ({n_q_nodes}).")
        tl: Types.UInt32Array | None = None
        if target_labels is not None:
            tl = np.ascontiguousarray(target_labels, dtype=np.uint32).ravel()
            if len(tl) != n_t_nodes:
                raise ValueError(f"target_labels length ({len(tl)}) must match targets.total_nodes ({n_t_nodes}).")
        elif self_compare and ql is not None:
            tl = ql

        n_mask = int(queries._resolve_node_mask(node_mask))
        if label_similarity is not None and ql is None and tl is None and n_mask == 0:
            raise ValueError(
                "label_similarity requires active node labels via query_labels/target_labels or a non-zero node_mask."
            )

        q_nw = self._coerce_node_weights(query_node_weights, n_q_nodes, "query_node_weights")
        if target_node_weights is not None:
            t_nw = self._coerce_node_weights(target_node_weights, n_t_nodes, "target_node_weights")
        elif self_compare and q_nw is not None:
            t_nw = q_nw
        else:
            t_nw = None

        seeds_csr = self._coerce_global_seeds(seeds, queries.node_offsets, eff_targets.node_offsets)

        if n_q == 0 or n_t == 0:
            return GraphMatchings.empty()

        pq, pt = self._coerce_candidates(candidates, n_q, n_t, self_compare)
        if len(pq) == 0:
            return GraphMatchings.empty()

        e_mask = int(queries._resolve_edge_mask(edge_mask))
        q_wsh, q_wmx = queries._edge_weight_spec(use_weights=self.use_edge_weights)
        t_wsh, t_wmx = eff_targets._edge_weight_spec(use_weights=self.use_edge_weights)

        return NativeGraph.graphs_faq_match_pairs(
            queries.node_offsets,
            queries.node_types,
            queries.edge_indptr,
            queries.edge_targets,
            queries.edge_types,
            ql,
            eff_targets.node_offsets,
            eff_targets.node_types,
            eff_targets.edge_indptr,
            eff_targets.edge_targets,
            eff_targets.edge_types,
            tl,
            pq,
            pt,
            similarity=similarity,
            label_similarity=label_similarity,
            seeds=seeds_csr,
            q_node_weights=q_nw,
            t_node_weights=t_nw,
            q_weight_shift=q_wsh,
            q_weight_max=q_wmx,
            t_weight_shift=t_wsh,
            t_weight_max=t_wmx,
            node_mask=n_mask,
            edge_mask=e_mask,
            ignore_zero_labels=self.ignore_zero_labels,
            max_iter=self.max_iter,
            tol=self.tol,
            max_cardinality=self.max_cardinality,
            min_gain=self.min_gain,
            node_weight=self.node_weight,
            edge_weight=self.edge_weight,
            score_only=bool(score_only),
            out_cls=GraphMatchings,
        )

    def __call__(
        self,
        queries: Graphs[Any],
        targets: Graphs[Any] | None = None,
        candidates: CSRMatrix | tuple[ArrayLike, ArrayLike] | None = None,
        *,
        query_labels: Types.UInt32Array | Sequence[int] | None = None,
        target_labels: Types.UInt32Array | Sequence[int] | None = None,
        similarity: CSRMatrix | None = None,
        label_similarity: CSRMatrix | None = None,
        seeds: CSRMatrix | tuple[ArrayLike, ArrayLike] | None = None,
        query_node_weights: Types.Float64Array | ArrayLike | None = None,
        target_node_weights: Types.Float64Array | ArrayLike | None = None,
        node_mask: int | None = None,
        edge_mask: int | None = None,
        score_only: bool = False,
    ) -> GraphMatchings:
        return self.match_pairs(
            queries,
            targets,
            candidates,
            query_labels=query_labels,
            target_labels=target_labels,
            similarity=similarity,
            label_similarity=label_similarity,
            seeds=seeds,
            query_node_weights=query_node_weights,
            target_node_weights=target_node_weights,
            node_mask=node_mask,
            edge_mask=edge_mask,
            score_only=score_only,
        )
