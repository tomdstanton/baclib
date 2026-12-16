r"""Sparse Compressed Sparse Row matrices (`CSRMatrix`) and GraphBLAS-style Rust-backed algebraic semirings (`Semiring`)."""

from collections.abc import Mapping, Sequence
from enum import IntEnum
from typing import Any, ClassVar, Literal, Never, final, overload

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.sparse import NativeSparse
from baclib.arrow import Arrow
from baclib.struct import Struct
from baclib.types import Types


# 0. Sparse Similarity Metric Enum -------------------------------------------------------------------------------------
class SimilarityMetric(IntEnum):
    r"""Normalized pairwise similarity metrics for [`CSRMatrix.normalize_similarity`][baclib.math.sparse.CSRMatrix.normalize_similarity]."""

    COSINE = 0
    JACCARD = 1
    DICE = 2
    MIN_CONTAINMENT = 3
    MAX_CONTAINMENT = 4
    ASYMMETRIC_CONTAINMENT = 5

    @classmethod
    def resolve(cls, metric: SimilarityMetric | str) -> SimilarityMetric:
        r"""Normalize a `SimilarityMetric` enum or metric name string into a `SimilarityMetric`."""
        if isinstance(metric, cls):
            return metric
        if isinstance(metric, str):
            match metric.strip().lower():
                case "cosine":
                    return cls.COSINE
                case "jaccard":
                    return cls.JACCARD
                case "dice":
                    return cls.DICE
                case "min_containment" | "containment":
                    return cls.MIN_CONTAINMENT
                case "max_containment":
                    return cls.MAX_CONTAINMENT
                case "asymmetric_containment":
                    return cls.ASYMMETRIC_CONTAINMENT
                case _:
                    raise ValueError(f"Unsupported similarity metric: {metric!r}.")
        raise ValueError(f"Unsupported similarity metric: {metric!r}.")


# 1. Canonical Compressed Sparse Row Matrix ----------------------------------------------------------------------------
class CSRMatrix(Struct):
    r"""Immutable $M \times N$ CSR matrix with sorted unique `int32` column indices and `float64` values."""

    n_rows: int
    n_cols: int
    indptr: Types.Int32Array
    indices: Types.Int32Array
    values: Types.Float64Array

    def __post_init__(self) -> None:
        nr, nc = int(self.n_rows), int(self.n_cols)
        if nr < 0 or nc < 0:
            raise ValueError(f"CSRMatrix dimensions must be non-negative, got ({nr}, {nc}).")
        if len(self.indptr) != nr + 1:
            raise ValueError(f"CSRMatrix.indptr must have shape ({nr + 1},), got {self.indptr.shape}.")
        nnz = int(self.indptr[nr])
        if len(self.indices) != nnz or len(self.values) != nnz:
            raise ValueError(
                f"CSRMatrix indices/values lengths ({len(self.indices)}, {len(self.values)}) must match indptr[-1] ({nnz})."
            )
        object.__setattr__(self, "n_rows", nr)
        object.__setattr__(self, "n_cols", nc)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_rows, self.n_cols)

    @property
    def nnz(self) -> int:
        return len(self.values)

    @property
    def T(self) -> CSRMatrix:
        return self.transpose()

    def __repr__(self) -> str:
        return f"CSRMatrix(shape=({self.n_rows}, {self.n_cols}), nnz={self.nnz})"

    def __add__(self, other: CSRMatrix) -> CSRMatrix:
        if not isinstance(other, CSRMatrix):
            return NotImplemented
        if self.shape != other.shape:
            raise ValueError(f"CSRMatrix addition shape mismatch: {self.shape} vs {other.shape}.")
        if self.nnz == 0:
            return other
        if other.nnz == 0:
            return self
        return NativeSparse.csr_ewise_add(self, other, 1.0, 1.0)

    def __sub__(self, other: CSRMatrix) -> CSRMatrix:
        if not isinstance(other, CSRMatrix):
            return NotImplemented
        if self.shape != other.shape:
            raise ValueError(f"CSRMatrix subtraction shape mismatch: {self.shape} vs {other.shape}.")
        if other.nnz == 0:
            return self
        return NativeSparse.csr_ewise_add(self, other, 1.0, -1.0)

    def __mul__(self, other: CSRMatrix | float | np.number[Any]) -> CSRMatrix:
        if isinstance(other, CSRMatrix):
            if self.shape != other.shape:
                raise ValueError(f"CSRMatrix Hadamard product shape mismatch: {self.shape} vs {other.shape}.")
            if self.nnz == 0 or other.nnz == 0:
                return CSRMatrix.empty(self.n_rows, self.n_cols)
            return NativeSparse.csr_ewise_mul(self, other)
        if isinstance(other, (int, float, np.number)):
            s = float(other)
            if s == 0.0 or self.nnz == 0:
                return CSRMatrix.empty(self.n_rows, self.n_cols)
            if s == 1.0:
                return self
            return NativeSparse.csr_ewise_add(self, CSRMatrix.empty(self.n_rows, self.n_cols), s, 0.0)
        return NotImplemented

    def __rmul__(self, other: float | np.number[Any]) -> CSRMatrix:
        if isinstance(other, (int, float, np.number)):
            return self.__mul__(other)
        return NotImplemented

    @overload
    def __matmul__(self, other: CSRMatrix) -> CSRMatrix: ...

    @overload
    def __matmul__(self, other: Types.Float64Array) -> Types.Float64Array: ...

    def __matmul__(self, other: CSRMatrix | ArrayLike) -> CSRMatrix | Types.Float64Array:
        if isinstance(other, CSRMatrix):
            return PlusTimes.spgemm(self, other)
        arr = np.ascontiguousarray(other, dtype=np.float64)
        if arr.ndim == 1:
            return PlusTimes.spmv(self, arr)
        if arr.ndim == 2:
            return PlusTimes.spmm(self, arr)
        raise ValueError(f"CSRMatrix @ ndarray requires 1D or 2D operand, got shape {arr.shape}.")

    def has_entry(self, row: int, col: int) -> bool:
        if not (0 <= row < self.n_rows and 0 <= col < self.n_cols):
            return False
        return NativeSparse.csr_has_entry(self, int(row), int(col))

    @classmethod
    def empty(cls, n_rows: int = 0, n_cols: int = 0) -> CSRMatrix:
        nr, nc = max(0, int(n_rows)), max(0, int(n_cols))
        ip = Types.ZERO_INDPTR_I32 if nr == 0 else np.zeros(nr + 1, dtype=np.int32)
        return cls(nr, nc, ip, Types.EMPTY_I32, Types.EMPTY_F64)

    @classmethod
    def eye(cls, n: int, value: float = 1.0) -> CSRMatrix:
        m = max(0, int(n))
        return cls(
            m,
            m,
            np.arange(m + 1, dtype=np.int32),
            np.arange(m, dtype=np.int32),
            np.full(m, float(value), dtype=np.float64),
        )

    @classmethod
    def from_coo(
        cls,
        n_rows: int,
        n_cols: int,
        rows: Types.Int32Array | ArrayLike,
        cols: Types.Int32Array | ArrayLike,
        values: Types.Float64Array | ArrayLike | None = None,
        *,
        dup_op: Literal["sum", "max"] = "sum",
        drop_diagonal: bool = False,
    ) -> CSRMatrix:
        if dup_op not in ("sum", "max"):
            raise ValueError(f"dup_op must be 'sum' or 'max', got {dup_op!r}.")
        r_arr, c_arr = np.ascontiguousarray(rows, dtype=np.int32), np.ascontiguousarray(cols, dtype=np.int32)
        if len(r_arr) != len(c_arr):
            raise ValueError(f"rows ({len(r_arr)}) and cols ({len(c_arr)}) must have matching lengths.")
        v_arr = (
            np.ones(len(r_arr), dtype=np.float64) if values is None else np.ascontiguousarray(values, dtype=np.float64)
        )
        if len(v_arr) != len(r_arr):
            raise ValueError(f"values length ({len(v_arr)}) must match rows length ({len(r_arr)}).")
        nr, nc = max(0, int(n_rows)), max(0, int(n_cols))
        return NativeSparse.csr_from_coo(nr, nc, r_arr, c_arr, v_arr, dup_op == "sum", drop_diagonal, cls)

    @classmethod
    def from_dense(cls, mat: Types.Float64Array[int, int] | ArrayLike, *, tol: float = 0.0) -> CSRMatrix:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"from_dense expects a 2D array, got shape {arr.shape}.")
        n_rows, n_cols = arr.shape
        mask = np.abs(arr) > tol if tol > 0.0 else arr != 0.0
        rows, cols = np.nonzero(mask)
        indptr = np.zeros(n_rows + 1, dtype=np.int32)
        np.cumsum(np.sum(mask, axis=1, dtype=np.int32), out=indptr[1:])
        return cls(
            n_rows,
            n_cols,
            indptr,
            np.ascontiguousarray(cols, dtype=np.int32),
            np.ascontiguousarray(arr[rows, cols], dtype=np.float64),
        )

    def to_dense(self, fill_value: float = 0.0) -> Types.Float64Array[int, int]:
        out = np.full((self.n_rows, self.n_cols), float(fill_value), dtype=np.float64)
        if self.nnz > 0:
            out[np.repeat(np.arange(self.n_rows, dtype=np.int32), np.diff(self.indptr)), self.indices] = self.values
        return out

    def transpose(self) -> CSRMatrix:
        return NativeSparse.csr_transpose(self)

    def row_sums(self) -> Types.Float64Array:
        return NativeSparse.csr_row_sums(self)

    def row_maxs(self) -> Types.Float64Array:
        return NativeSparse.csr_row_maxs(self)

    def diagonal(self) -> Types.Float64Array:
        return NativeSparse.csr_diagonal(self)

    def with_diagonal(self, diag: Types.Float64Array | ArrayLike) -> CSRMatrix:
        return NativeSparse.csr_with_diagonal(self, np.ascontiguousarray(diag, dtype=np.float64))

    def normalize_rows(self) -> CSRMatrix:
        return NativeSparse.csr_normalize_rows(self)

    def scale(
        self,
        *,
        row_scales: Types.Float64Array | ArrayLike | None = None,
        col_scales: Types.Float64Array | ArrayLike | None = None,
    ) -> CSRMatrix:
        r"""Apply 1-pass diagonal scaling $D_r A D_c$ (`row_scales` on rows, `col_scales` on columns)."""
        rs: Types.Float64Array | None = None
        cs: Types.Float64Array | None = None
        if row_scales is not None:
            rs = np.ascontiguousarray(row_scales, dtype=np.float64).ravel()
            if len(rs) != self.n_rows:
                raise ValueError(f"row_scales length ({len(rs)}) must match n_rows ({self.n_rows}).")
        if col_scales is not None:
            cs = np.ascontiguousarray(col_scales, dtype=np.float64).ravel()
            if len(cs) != self.n_cols:
                raise ValueError(f"col_scales length ({len(cs)}) must match n_cols ({self.n_cols}).")
        if rs is None and cs is None:
            return self
        if self.nnz == 0:
            return CSRMatrix.empty(self.n_rows, self.n_cols)
        return NativeSparse.csr_scale(self, rs, cs)

    def normalize_similarity(
        self,
        row_norms: Types.Float64Array | ArrayLike | None = None,
        col_norms: Types.Float64Array | ArrayLike | None = None,
        *,
        metric: SimilarityMetric | str = SimilarityMetric.COSINE,
        threshold: float = 0.0,
        max_keep: int = 0,
        drop_diagonal: bool = False,
    ) -> CSRMatrix:
        r"""Normalize raw overlap entries into pairwise similarities with fused row-level pruning."""
        m_id = int(SimilarityMetric.resolve(metric))
        if row_norms is None:
            if self.n_rows != self.n_cols:
                raise ValueError(f"row_norms must be provided for non-square CSRMatrix of shape {self.shape}.")
            rn = self.diagonal()
        else:
            rn = np.ascontiguousarray(row_norms, dtype=np.float64).ravel()
            if len(rn) != self.n_rows:
                raise ValueError(f"row_norms length ({len(rn)}) must match n_rows ({self.n_rows}).")
        if col_norms is None:
            if self.n_rows != self.n_cols:
                raise ValueError(f"col_norms must be provided for non-square CSRMatrix of shape {self.shape}.")
            cn = rn
        else:
            cn = np.ascontiguousarray(col_norms, dtype=np.float64).ravel()
            if len(cn) != self.n_cols:
                raise ValueError(f"col_norms length ({len(cn)}) must match n_cols ({self.n_cols}).")
        if self.nnz == 0:
            return CSRMatrix.empty(self.n_rows, self.n_cols)
        return NativeSparse.csr_normalize_similarity(
            self, rn, cn, m_id, float(threshold), max(0, int(max_keep)), bool(drop_diagonal)
        )

    def row_pair_overlaps(
        self,
        rows_a: Types.Int32Array | ArrayLike,
        rows_b: Types.Int32Array | ArrayLike,
        *,
        weighted: bool = False,
    ) -> Types.Float64Array:
        r"""Compute parallel two-pointer sorted-row intersections or inner products across `(rows_a, rows_b)`."""
        ra = np.ascontiguousarray(rows_a, dtype=np.int32).ravel()
        rb = np.ascontiguousarray(rows_b, dtype=np.int32).ravel()
        if len(ra) != len(rb):
            raise ValueError(f"rows_a ({len(ra)}) and rows_b ({len(rb)}) must have matching lengths.")
        return NativeSparse.csr_row_pair_overlaps(self, ra, rb, bool(weighted))

    def prune(self, threshold: float = 0.0, max_keep: int = 0, drop_diagonal: bool = False) -> CSRMatrix:
        return NativeSparse.csr_prune(self, float(threshold), int(max_keep), bool(drop_diagonal))

    def coarsen(self, row_labels: Types.Int32Array, n_groups: int) -> CSRMatrix:
        r"""Coarsen a square `(N, N)` `CSRMatrix` under `row_labels` (`P.T @ self @ P`) in 1-pass $O(N + G + \text{nnz})$."""
        if self.n_rows != self.n_cols:
            raise ValueError(f"CSRMatrix.coarsen requires a square matrix, got shape {self.shape}.")
        ng = max(0, int(n_groups))
        if self.n_rows == 0 or ng == 0 or len(self.values) == 0:
            return CSRMatrix.empty(ng, ng)
        if len(row_labels) != self.n_rows:
            raise ValueError(f"coarsen row_labels length ({len(row_labels)}) must match self.n_rows ({self.n_rows}).")
        return NativeSparse.csr_coarsen_f64(self, ng, row_labels)

    def connected_components(self, min_weight: float = 0.0) -> tuple[Types.Int32Array, int]:
        return NativeSparse.csr_connected_components(self, float(min_weight))

    def em_deconvolve(
        self,
        counts: Types.Float64Array | ArrayLike,
        *,
        col_weights: Types.Float64Array | ArrayLike | None = None,
        prior: float = 1.0,
        max_iter: int = 200,
        tol: float = 1e-7,
        min_weight: float = 0.0,
    ) -> tuple[Types.Float64Array, Types.Float64Array, int]:
        r"""Estimate mixture proportions $\hat{\pi} \in \Delta^{N-1}$ from observed row `counts` via SQUAREM sparse EM.

        Solves $\max_{\pi \in \Delta^{N-1}} \sum_{r=0}^{M-1} y_r \ln (A \operatorname{diag}(w) \pi)_r + \sum_c (\alpha - 1)\ln \pi_c$,
        returning `(proportions, assigned_counts, iters_used)`.
        """
        y_arr = np.ascontiguousarray(counts, dtype=np.float64).ravel()
        if len(y_arr) != self.n_rows:
            raise ValueError(f"em_deconvolve counts length ({len(y_arr)}) must match self.n_rows ({self.n_rows}).")
        w_arr: Types.Float64Array | None = None
        if col_weights is not None:
            w_arr = np.ascontiguousarray(col_weights, dtype=np.float64).ravel()
            if len(w_arr) != self.n_cols:
                raise ValueError(
                    f"em_deconvolve col_weights length ({len(w_arr)}) must match self.n_cols ({self.n_cols})."
                )
        return NativeSparse.csr_em_deconvolve(
            self,
            y_arr,
            w_arr,
            float(prior),
            max(1, int(max_iter)),
            float(tol),
            float(min_weight),
        )

    def max_weight_matching(self, *, max_cardinality: bool = False) -> tuple[Types.Int32Array, Types.Int32Array, float]:
        r"""Compute exact 1-to-1 maximum-weight bipartite matching via Dijkstra with Johnson dual potentials.

        Args:
            max_cardinality (bool): When `False` (default), matches only positive-weight edges ($w_{r, c} > 0$)
                maximizing $\sum w_{r, c}$. When `True`, maximizes matching cardinality first across all finite
                edges and total weight second.

        Returns:
            tuple[Types.Int32Array, Types.Int32Array, float]: `(row_indices, col_indices, total_weight)` sorted
            ascending by `row_indices`.
        """
        return NativeSparse.csr_max_weight_matching(self, bool(max_cardinality))

    @classmethod
    def bmat(cls, blocks: Sequence[Sequence[CSRMatrix | None]]) -> CSRMatrix:
        r"""Assemble a 2D grid of `CSRMatrix | None` blocks into a single sorted `CSRMatrix` in 1 pass."""
        if not blocks:
            return cls.empty(0, 0)
        br = len(blocks)
        bc = len(blocks[0])
        if bc == 0:
            return cls.empty(0, 0)
        for r, row in enumerate(blocks):
            if len(row) != bc:
                raise ValueError(f"CSRMatrix.bmat requires rectangular block grid; row {r} has {len(row)} != {bc}.")
        row_heights: list[int | None] = [None] * br
        col_widths: list[int | None] = [None] * bc
        for r in range(br):
            for c in range(bc):
                blk = blocks[r][c]
                if blk is None:
                    continue
                if row_heights[r] is None:
                    row_heights[r] = blk.n_rows
                elif row_heights[r] != blk.n_rows:
                    raise ValueError(
                        f"CSRMatrix.bmat row {r} height mismatch: expected {row_heights[r]}, got {blk.n_rows}."
                    )
                if col_widths[c] is None:
                    col_widths[c] = blk.n_cols
                elif col_widths[c] != blk.n_cols:
                    raise ValueError(
                        f"CSRMatrix.bmat col {c} width mismatch: expected {col_widths[c]}, got {blk.n_cols}."
                    )
        if any(h is None for h in row_heights):
            bad_r = next(r for r, h in enumerate(row_heights) if h is None)
            raise ValueError(f"CSRMatrix.bmat block row {bad_r} cannot be entirely None.")
        if any(w is None for w in col_widths):
            bad_c = next(c for c, w in enumerate(col_widths) if w is None)
            raise ValueError(f"CSRMatrix.bmat block col {bad_c} cannot be entirely None.")
        rh = [int(h) for h in row_heights if h is not None]
        cw = [int(w) for w in col_widths if w is not None]
        flat = [
            blk if (blk := blocks[r][c]) is not None else cls.empty(rh[r], cw[c]) for r in range(br) for c in range(bc)
        ]
        return NativeSparse.csr_bmat(br, bc, flat, cls)

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        return {
            f"{prefix}shape": np.array([self.n_rows, self.n_cols], dtype=np.int32),
            f"{prefix}indptr": self.indptr,
            f"{prefix}indices": self.indices,
            f"{prefix}values": self.values,
        }

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> CSRMatrix:
        sh_k, ip_k, idx_k, val_k = f"{prefix}shape", f"{prefix}indptr", f"{prefix}indices", f"{prefix}values"
        if sh_k not in cols:
            return cls.empty()
        sh = Arrow.coerce_column(cols[sh_k], np.dtype(np.int32))
        if len(sh) < 2:
            return cls.empty()
        nr, nc = int(sh[0]), int(sh[1])
        ip = Arrow.coerce_column(cols[ip_k], np.dtype(np.int32)) if ip_k in cols else np.zeros(nr + 1, dtype=np.int32)
        if len(ip) == 0:
            return cls.empty(nr, nc)
        idx = Arrow.coerce_column(cols[idx_k], np.dtype(np.int32)) if idx_k in cols else Types.EMPTY_I32
        val = Arrow.coerce_column(cols[val_k], np.dtype(np.float64)) if val_k in cols else Types.EMPTY_F64
        return cls(nr, nc, ip, idx, val)


# 2. Monomorphized Rust GraphBLAS Semiring Namespaces ------------------------------------------------------------------
class Semiring:
    r"""Abstract GraphBLAS algebraic semiring $(\oplus, \otimes, 0_\oplus, 1_\otimes)$ backed by parallel Rust kernels."""

    ZERO: ClassVar[float] = 0.0
    ONE: ClassVar[float] = 1.0
    _SEMIRING_ID: ClassVar[int] = -1

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError(f"{cls.__name__} is a static namespace class and cannot be instantiated.")

    @classmethod
    def _op_id(cls) -> int:
        op_id = int(cls._SEMIRING_ID)
        if op_id < 0:
            raise TypeError(f"{cls.__name__} is abstract; invoke a concrete Semiring subclass.")
        return op_id

    @staticmethod
    def _prepare_mask(mask: Types.BoolArray | None, n: int, label: str) -> tuple[Types.BoolArray, bool]:
        if mask is None:
            return Types.EMPTY_BOOL, False
        m_arr = np.ascontiguousarray(mask, dtype=np.bool_)
        if len(m_arr) != n:
            raise ValueError(f"{label} mask length ({len(m_arr)}) must match {n}.")
        return m_arr, True

    @classmethod
    def spmv(
        cls,
        a: CSRMatrix,
        x: Types.Float64Array | ArrayLike,
        *,
        mask: Types.BoolArray | None = None,
        complement_mask: bool = False,
        init: Types.Float64Array | None = None,
    ) -> Types.Float64Array:
        x_arr = np.ascontiguousarray(x, dtype=np.float64)
        if x_arr.ndim != 1 or len(x_arr) != a.n_cols:
            raise ValueError(f"spmv vector length ({len(x_arr)}) must match a.n_cols ({a.n_cols}).")
        m_arr, use_mask = cls._prepare_mask(mask, a.n_rows, "spmv")
        out = (
            np.full(a.n_rows, cls.ZERO, dtype=np.float64)
            if init is None
            else np.array(init, dtype=np.float64, copy=True)
        )
        if len(out) != a.n_rows:
            raise ValueError(f"spmv init length ({len(out)}) must match a.n_rows ({a.n_rows}).")
        return NativeSparse.semiring_spmv(
            cls._op_id(),
            a,
            x_arr,
            m_arr,
            use_mask,
            bool(complement_mask),
            out,
        )

    @classmethod
    def spmm(cls, a: CSRMatrix, b: Types.Float64Array[int, int]) -> Types.Float64Array[int, int]:
        b_arr = np.ascontiguousarray(b, dtype=np.float64)
        if b_arr.ndim != 2 or a.n_cols != b_arr.shape[0]:
            raise ValueError("spmm dimension mismatch: b must be 2D with a.n_cols == b.shape[0].")
        return NativeSparse.semiring_spmm(cls._op_id(), cls.ZERO, a, b_arr)

    @classmethod
    def spgemm(
        cls,
        a: CSRMatrix,
        b: CSRMatrix,
        *,
        mask: CSRMatrix | None = None,
        complement_mask: bool = False,
        threshold: float = 0.0,
        max_keep: int = 0,
        drop_diagonal: bool = False,
    ) -> CSRMatrix:
        r"""Compute sparse matrix-matrix product $A \otimes B$ with optional fused structural masking and row pruning."""
        if a.n_cols != b.n_rows:
            raise ValueError("spgemm dimension mismatch: a.n_cols != b.n_rows.")
        if mask is not None and mask.shape != (a.n_rows, b.n_cols):
            raise ValueError(f"spgemm mask shape {mask.shape} must match output shape ({a.n_rows}, {b.n_cols}).")
        if (
            a.n_rows == 0
            or b.n_cols == 0
            or len(a.values) == 0
            or len(b.values) == 0
            or (mask is not None and not complement_mask and mask.nnz == 0)
        ):
            return CSRMatrix.empty(a.n_rows, b.n_cols)
        return NativeSparse.semiring_spgemm(
            cls._op_id(),
            a,
            b,
            mask,
            bool(complement_mask),
            float(threshold),
            max(0, int(max_keep)),
            bool(drop_diagonal),
        )


# 3. Built-In Algebraic Semirings --------------------------------------------------------------------------------------
@final
class PlusTimes(Semiring):
    r"""Standard arithmetic semiring $(\mathbb{R}, +, \times, 0, 1)$."""

    _SEMIRING_ID: ClassVar[int] = 0


@final
class MinPlus(Semiring):
    r"""Tropical min-plus shortest-path semiring $(\mathbb{R} \cup \{+\infty\}, \min, +, +\infty, 0)$."""

    ZERO: ClassVar[float] = np.inf
    ONE: ClassVar[float] = 0.0
    _SEMIRING_ID: ClassVar[int] = 1


@final
class MaxPlus(Semiring):
    r"""Tropical max-plus longest/Viterbi-path semiring $(\mathbb{R} \cup \{-\infty\}, \max, +, -\infty, 0)$."""

    ZERO: ClassVar[float] = -np.inf
    ONE: ClassVar[float] = 0.0
    _SEMIRING_ID: ClassVar[int] = 2

    @classmethod
    def dag_longest_path(
        cls, dag: CSRMatrix, node_weights: Types.Float64Array | ArrayLike, source: int, sink: int
    ) -> tuple[Types.Int32Array, float]:
        r"""Compute the topological `MaxPlus` longest path from `source` to `sink` in `dag`."""
        return NativeSparse.maxplus_dag_longest_path(
            dag,
            np.ascontiguousarray(node_weights, dtype=np.float64),
            int(source),
            int(sink),
        )


@final
class MaxMin(Semiring):
    r"""Bottleneck / widest-path capacity semiring $(\mathbb{R} \cup \{\pm\infty\}, \max, \min, -\infty, +\infty)$."""

    ZERO: ClassVar[float] = -np.inf
    ONE: ClassVar[float] = np.inf
    _SEMIRING_ID: ClassVar[int] = 4
