r"""Sparse Compressed Sparse Row matrices (`CSRMatrix`) and GraphBLAS-style Rust-backed algebraic semirings (`Semiring`)."""

from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Never, final, overload

import numpy as np
from numpy.typing import ArrayLike

from baclib.native.sparse import NativeSparse
from baclib.struct import Struct
from baclib.types import Types


# 1. Canonical Compressed Sparse Row Matrix ----------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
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
        ptr = np.ascontiguousarray(self.indptr, dtype=np.int32)
        idx = np.ascontiguousarray(self.indices, dtype=np.int32)
        val = np.ascontiguousarray(self.values, dtype=np.float64)
        if ptr.ndim != 1 or len(ptr) != nr + 1:
            raise ValueError(f"CSRMatrix.indptr must have shape ({nr + 1},), got {ptr.shape}.")
        nnz = int(ptr[nr]) if nr >= 0 else 0
        if idx.ndim != 1 or val.ndim != 1 or len(idx) != nnz or len(val) != nnz:
            raise ValueError(
                f"CSRMatrix indices/values lengths ({len(idx)}, {len(val)}) must match indptr[-1] ({nnz})."
            )
        for arr, name in ((ptr, "indptr"), (idx, "indices"), (val, "values")):
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)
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
        return NativeSparse.csr_has_entry(self.n_rows, self.indptr, self.indices, int(row), int(col))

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
        ip, ix, vl = NativeSparse.csr_from_coo(nr, nc, r_arr, c_arr, v_arr, dup_op == "sum", drop_diagonal)
        return cls(nr, nc, ip, ix, vl)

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
        ip, ix, vl = NativeSparse.csr_transpose(self.n_rows, self.n_cols, self.indptr, self.indices, self.values)
        return CSRMatrix(self.n_cols, self.n_rows, ip, ix, vl)

    def row_sums(self) -> Types.Float64Array:
        return NativeSparse.csr_row_sums(self.n_rows, self.indptr, self.values)

    def row_maxs(self) -> Types.Float64Array:
        return NativeSparse.csr_row_maxs(self.n_rows, self.indptr, self.values)

    def diagonal(self) -> Types.Float64Array:
        return NativeSparse.csr_diagonal(self.n_rows, self.n_cols, self.indptr, self.indices, self.values)

    def with_diagonal(self, diag: Types.Float64Array | ArrayLike) -> CSRMatrix:
        ip, ix, vl = NativeSparse.csr_with_diagonal(
            self.n_rows,
            self.n_cols,
            self.indptr,
            self.indices,
            self.values,
            np.ascontiguousarray(diag, dtype=np.float64),
        )
        return CSRMatrix(self.n_rows, self.n_cols, ip, ix, vl)

    def normalize_rows(self) -> CSRMatrix:
        vals = NativeSparse.csr_normalize_rows(self.n_rows, self.indptr, self.values)
        return CSRMatrix(self.n_rows, self.n_cols, self.indptr, self.indices, vals)

    def prune(self, threshold: float = 0.0, max_keep: int = 0, drop_diagonal: bool = False) -> CSRMatrix:
        ip, ix, vl = NativeSparse.csr_prune(
            self.n_rows,
            self.n_cols,
            self.indptr,
            self.indices,
            self.values,
            float(threshold),
            int(max_keep),
            bool(drop_diagonal),
        )
        return CSRMatrix(self.n_rows, self.n_cols, ip, ix, vl)

    def coarsen(self, row_labels: Types.Int32Array, n_groups: int) -> CSRMatrix:
        r"""Coarsen a square `(N, N)` `CSRMatrix` under `row_labels` (`P.T @ self @ P`) in 1-pass $O(N + G + \text{nnz})$."""
        if self.n_rows != self.n_cols:
            raise ValueError(f"CSRMatrix.coarsen requires a square matrix, got shape {self.shape}.")
        ng = max(0, int(n_groups))
        if self.n_rows == 0 or ng == 0 or len(self.values) == 0:
            return CSRMatrix.empty(ng, ng)
        if len(row_labels) != self.n_rows:
            raise ValueError(f"coarsen row_labels length ({len(row_labels)}) must match self.n_rows ({self.n_rows}).")
        ip, ix, vl = NativeSparse.csr_coarsen_f64(self.n_rows, ng, self.indptr, self.indices, self.values, row_labels)
        return CSRMatrix(ng, ng, ip, ix, vl)

    def connected_components(self, min_weight: float = 0.0) -> tuple[Types.Int32Array, int]:
        return NativeSparse.csr_connected_components(
            self.n_rows, self.indptr, self.indices, self.values, float(min_weight)
        )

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
            self.n_rows,
            self.n_cols,
            self.indptr,
            self.indices,
            self.values,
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
        return NativeSparse.csr_max_weight_matching(
            self.n_rows, self.n_cols, self.indptr, self.indices, self.values, bool(max_cardinality)
        )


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
            a.n_rows,
            a.n_cols,
            a.indptr,
            a.indices,
            a.values,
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
        return NativeSparse.semiring_spmm(
            cls._op_id(),
            cls.ZERO,
            a.n_rows,
            a.n_cols,
            a.indptr,
            a.indices,
            a.values,
            b_arr,
        )

    @classmethod
    def spgemm(cls, a: CSRMatrix, b: CSRMatrix) -> CSRMatrix:
        if a.n_cols != b.n_rows:
            raise ValueError("spgemm dimension mismatch: a.n_cols != b.n_rows.")
        if a.n_rows == 0 or b.n_cols == 0 or len(a.values) == 0 or len(b.values) == 0:
            return CSRMatrix.empty(a.n_rows, b.n_cols)
        ip, ix, vl = NativeSparse.semiring_spgemm(
            cls._op_id(),
            a.n_rows,
            b.n_cols,
            a.indptr,
            a.indices,
            a.values,
            b.n_rows,
            b.indptr,
            b.indices,
            b.values,
        )
        return CSRMatrix(a.n_rows, b.n_cols, ip, ix, vl)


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
            dag.n_rows,
            dag.indptr,
            dag.indices,
            dag.values,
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
