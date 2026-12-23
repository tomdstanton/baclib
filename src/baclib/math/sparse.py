r"""Compressed Sparse Row matrices (`CSRMatrix`) and GraphBLAS-style algebraic semirings (`Semiring`).

This module provides `baclib`'s core sparse linear-algebra substrate, an immutable,
zero-copy [`CSRMatrix`][baclib.math.sparse.CSRMatrix] storing sorted unique `int32`
column indices and `float64` values, paired with parallel Rust-backed GraphBLAS
[`Semiring`][baclib.math.sparse.Semiring] namespaces
([`PlusTimes`][baclib.math.sparse.PlusTimes], [`MinPlus`][baclib.math.sparse.MinPlus],
[`MaxPlus`][baclib.math.sparse.MaxPlus], [`MaxMin`][baclib.math.sparse.MaxMin]).

In bacterial genomics, sparse matrices naturally unify structural graphs and tabular
presence/abundance profiles:

- **Gene-presence/absence & k-mer inverted indices**: Computing $A A^\top$ via parallel
  Gustavson SpGEMM (`A @ A.T`) followed by
  [`CSRMatrix.normalize_similarity`][baclib.math.sparse.CSRMatrix.normalize_similarity]
  turns binary genome-by-ortholog or genome-by-k-mer matrices into pruned cosine,
  Jaccard, Dice, or containment similarity graphs in one pass.
- **Graph clustering & coarsening**: [`CSRMatrix.coarsen`][baclib.math.sparse.CSRMatrix.coarsen],
  [`CSRMatrix.connected_components`][baclib.math.sparse.CSRMatrix.connected_components],
  and [`CSRMatrix.normalize_rows`][baclib.math.sparse.CSRMatrix.normalize_rows] supply
  fast multi-level aggregation, component labeling, and Markov transition operators.
- **Strain deconvolution & bipartite assignment**:
  [`CSRMatrix.em_deconvolve`][baclib.math.sparse.CSRMatrix.em_deconvolve] estimates
  mixture proportions from observed k-mer or marker counts via SQUAREM-accelerated sparse
  EM, while [`CSRMatrix.max_weight_matching`][baclib.math.sparse.CSRMatrix.max_weight_matching]
  solves exact 1-to-1 gene/node assignment via Dijkstra with Johnson dual potentials.
- **Shortest, longest, and bottleneck paths**: Switching the semiring
  $(\oplus, \otimes, 0_\oplus, 1_\otimes)$ generalizes matrix multiplication
  $(A \otimes B)_{ij} = \bigoplus_{k} (A_{ik} \otimes B_{kj})$ from linear algebra to
  tropical shortest paths (`MinPlus`), DAG longest/Viterbi chaining (`MaxPlus`), and
  widest-capacity paths (`MaxMin`).

Examples:
    ```python
    import numpy as np
    from baclib.math.sparse import CSRMatrix

    # Binary genome-by-gene presence matrix (3 genomes x 4 loci: dnaA, recA, cirA, wzy)
    presence = CSRMatrix.from_dense(
        [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ]
    )
    overlaps = presence @ presence.T
    jaccard = overlaps.normalize_similarity(metric="jaccard", drop_diagonal=True)
    assert jaccard.shape == (3, 3)
    assert np.isclose(jaccard.to_dense()[0, 1], 0.5)
    ```
"""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal, Never, Self, final, overload

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.sparse import NativeSparse
from baclib.arrow import Arrow
from baclib.struct import Struct
from baclib.types import Types


# 1. Deconvolution Result & Canonical Compressed Sparse Row Matrix -----------------------------------------------------
class DeconvolutionResult(Struct):
    r"""Immutable mixture deconvolution output from [`CSRMatrix.em_deconvolve`][baclib.math.sparse.CSRMatrix.em_deconvolve].

    Bundles estimated simplex mixture weights $\hat{\pi}$, posterior expected assigned counts,
    database-unique and active-support exclusive observation counts, evaluated mixture
    log-likelihood, active component count, and SQUAREM iteration count.

    Attributes:
        proportions: 1D `float64` estimated simplex proportions $\hat{\pi} \in \Delta^{N-1}$
            of length `n_cols` (`0.0` on inactive or pruned columns).
        assigned_counts: 1D `float64` posterior expected observation counts assigned to each
            column (length `n_cols`).
        unique_counts: 1D `float64` sum of observed row counts uniquely compatible with each
            column across the entire design matrix (`row_nnz == 1`).
        exclusive_counts: 1D `float64` sum of observed row counts compatible solely with each
            column among the surviving active support (`proportions > 0`).
        log_likelihood: Final evaluated unpenalized mixture log-likelihood
            $\sum_r y_r \ln((A \operatorname{diag}(w) \hat{\pi})_r)$.
        n_active: Number of surviving columns with strictly positive mixture proportion.
        iters: Total EM/SQUAREM steps executed (including backward pruning refits).
    """

    proportions: Types.Float64Array
    assigned_counts: Types.Float64Array
    unique_counts: Types.Float64Array
    exclusive_counts: Types.Float64Array
    log_likelihood: float
    n_active: int
    iters: int


class CSRMatrix(Struct):
    r"""Immutable $M \times N$ Compressed Sparse Row (CSR) matrix backed by parallel Rust kernels.

    Stores non-zero entries of row $i \in [0, M-1]$ in the contiguous slice
    `indices[indptr[i]:indptr[i+1]]` (strictly sorted unique `int32` column indices) and
    `values[indptr[i]:indptr[i+1]]` (`float64` weights). Because all array fields are
    read-only, C-contiguous NumPy buffers managed by [`Struct`][baclib.struct.Struct],
    matrices transfer zero-copy into `baclib-core` FFI kernels.

    Supports standard operators (`+`, `-`, `*` for Hadamard product or scalar scaling, and
    `@` for SpGEMM / SpMV / SpMM) as well as graph and statistical transformations
    commonly used on bacterial pangenome presence matrices, k-mer overlap indices, and
    weighted similarity graphs.

    Attributes:
        n_rows: Number of matrix rows $M \ge 0$.
        n_cols: Number of matrix columns $N \ge 0$.
        indptr: `int32` row-pointer array of length $M + 1$ with `indptr[0] == 0` and
            `indptr[M] == nnz`.
        indices: `int32` column-index array of length `nnz`, sorted ascending within each
            row.
        values: `float64` non-zero value array of length `nnz`, aligned with `indices`.

    Examples:
        ```python
        import numpy as np
        from baclib.math.sparse import CSRMatrix

        a = CSRMatrix.from_coo(3, 3, [0, 0, 1, 2], [0, 2, 1, 0], [2.0, 1.0, 3.0, 4.0])
        x = np.array([1.0, 2.0, 3.0])
        assert np.allclose(a @ x, [5.0, 6.0, 4.0])
        assert a.has_entry(0, 2) and not a.has_entry(1, 0)
        ```
    """

    type SimilarityMetric = Literal[
        "cosine",
        "jaccard",
        "dice",
        "min_containment",
        "max_containment",
        "asymmetric_containment",
    ]
    type DupOp = Literal["sum", "max"]

    _SIMILARITY_OPCODES: ClassVar[dict[str, int]] = {
        "cosine": 0,
        "jaccard": 1,
        "dice": 2,
        "max_containment": 3,
        "min_containment": 4,
        "asymmetric_containment": 5,
    }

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
        """Matrix dimensions `(n_rows, n_cols)`."""
        return (self.n_rows, self.n_cols)

    @property
    def nnz(self) -> int:
        """Number of explicitly stored entries in `values`."""
        return len(self.values)

    @property
    def T(self) -> CSRMatrix:
        r"""Transpose $A^\top$ computed via [`transpose`][baclib.math.sparse.CSRMatrix.transpose]."""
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
        r"""Multiply `self` by a sparse `CSRMatrix` (SpGEMM) or dense 1D/2D array (SpMV/SpMM).

        Dispatches over the standard arithmetic [`PlusTimes`][baclib.math.sparse.PlusTimes]
        semiring $(\mathbb{R}, +, \times, 0, 1)$ to parallel Rust kernels:

        - `CSRMatrix @ CSRMatrix`: two-pass row-parallel Gustavson SpGEMM computing
          $C = A B$ in $O(\sum_{i, k} |A_{i,:}| \cdot |B_{k,:}|)$ symbolic/numeric
          work with sorted output columns.
        - `CSRMatrix @ 1D ndarray`: parallel sparse matrix-vector product $y = A x$ in
          $O(\text{nnz}(A))$ time.
        - `CSRMatrix @ 2D ndarray`: parallel sparse-dense matrix product $Y = A B$ in
          $O(\text{nnz}(A) \cdot K)$ time for $K$ columns in `other`.

        Args:
            other: Right-hand `CSRMatrix` with `other.n_rows == self.n_cols`, or a 1D/2D
                dense array-like with leading dimension `self.n_cols`.

        Returns:
            A [`CSRMatrix`][baclib.math.sparse.CSRMatrix] when `other` is a `CSRMatrix`,
            or a dense `float64` NumPy array for 1D/2D array-like operands.

        Raises:
            ValueError: If inner dimensions do not match or a dense `other` is not 1D/2D.

        References:
            Gustavson, F. G. (1978). Two fast algorithms for sparse matrices:
            multiplication and permuted transposition. *ACM Transactions on Mathematical
            Software*, 4(3), 250–269.

        Examples:
            ```python
            import numpy as np
            from baclib.math.sparse import CSRMatrix

            a = CSRMatrix.from_dense([[1.0, 2.0], [0.0, 3.0]])
            b = CSRMatrix.from_dense([[4.0, 0.0], [5.0, 6.0]])
            c = a @ b
            assert np.allclose(c.to_dense(), [[14.0, 12.0], [15.0, 18.0]])
            assert np.allclose(a @ np.array([1.0, 10.0]), [21.0, 30.0])
            ```
        """
        if isinstance(other, CSRMatrix):
            return PlusTimes.spgemm(self, other)
        arr = np.ascontiguousarray(other, dtype=np.float64)
        if arr.ndim == 1:
            return PlusTimes.spmv(self, arr)
        if arr.ndim == 2:
            return PlusTimes.spmm(self, arr)
        raise ValueError(f"CSRMatrix @ ndarray requires 1D or 2D operand, got shape {arr.shape}.")

    def has_entry(self, row: int, col: int) -> bool:
        r"""Check whether structural entry `(row, col)` exists via binary search in $O(\log \deg(\text{row}))$.

        Args:
            row: Zero-based row index.
            col: Zero-based column index.

        Returns:
            `True` if `(row, col)` is explicitly stored in the CSR structure, else `False`
            (including for out-of-bounds coordinates).
        """
        if not (0 <= row < self.n_rows and 0 <= col < self.n_cols):
            return False
        return NativeSparse.csr_has_entry(self, int(row), int(col))

    @classmethod
    def empty(cls, n_rows: int = 0, n_cols: int = 0) -> CSRMatrix:
        r"""Construct an all-zero `(n_rows, n_cols)` `CSRMatrix` with `nnz == 0`.

        Args:
            n_rows: Number of rows (clamped at `0`).
            n_cols: Number of columns (clamped at `0`).

        Returns:
            Empty [`CSRMatrix`][baclib.math.sparse.CSRMatrix] of shape `(n_rows, n_cols)`.
        """
        nr, nc = max(0, int(n_rows)), max(0, int(n_cols))
        ip = Types.ZERO_INDPTR_I32 if nr == 0 else np.zeros(nr + 1, dtype=np.int32)
        return cls(nr, nc, ip, Types.EMPTY_I32, Types.EMPTY_F64)

    @classmethod
    def eye(cls, n: int, value: float = 1.0) -> CSRMatrix:
        r"""Construct a scaled $n \times n$ diagonal identity matrix `value * I`.

        Args:
            n: Matrix side length (clamped at `0`).
            value: Constant diagonal entry value.

        Returns:
            Square diagonal [`CSRMatrix`][baclib.math.sparse.CSRMatrix] with `n` entries.
        """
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
        dup_op: DupOp = "sum",
        drop_diagonal: bool = False,
    ) -> CSRMatrix:
        r"""Build a canonical sorted `CSRMatrix` from Coordinate (COO) triplets in $O(\text{nnz} \log \text{nnz})$.

        Sorts triplets into row-major order and coalesces duplicate `(row, col)` entries
        using either summation (`"sum"`) or maximum (`"max"`). Useful for ingesting
        edge lists, BLAST/MMseqs hit tables, or gene-by-genome occurrence lists.

        Args:
            n_rows: Number of output rows.
            n_cols: Number of output columns.
            rows: 1D row indices for each triplet.
            cols: 1D column indices matching `rows`.
            values: Optional 1D `float64` weights matching `rows`; defaults to all `1.0`.
            dup_op: Reduction applied to duplicate `(row, col)` entries: `"sum"` or `"max"`.
            drop_diagonal: When `True`, discard all entries with `row == col`.

        Returns:
            Sorted, deduplicated [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Raises:
            ValueError: If `dup_op` is invalid or `rows`, `cols`, and `values` differ in
                length.

        Examples:
            ```python
            import numpy as np
            from baclib.math.sparse import CSRMatrix

            m = CSRMatrix.from_coo(2, 2, [0, 0, 1], [1, 1, 0], [2.0, 3.0, 5.0], dup_op="sum")
            assert np.allclose(m.to_dense(), [[0.0, 5.0], [5.0, 0.0]])
            ```
        """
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
        r"""Convert a 2D dense array into a `CSRMatrix`, dropping entries with $|x| \le \text{tol}$.

        Args:
            mat: 2D array-like convertible to `float64`.
            tol: Non-negative magnitude threshold; entries with `abs(x) <= tol` (or exact
                zeros when `tol == 0.0`) are omitted.

        Returns:
            Compressed [`CSRMatrix`][baclib.math.sparse.CSRMatrix] retaining significant entries.

        Raises:
            ValueError: If `mat` is not 2-dimensional.
        """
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
        r"""Materialize the sparse matrix as a dense `(n_rows, n_cols)` `float64` NumPy array.

        Args:
            fill_value: Background value assigned to structurally absent entries (e.g.,
                `0.0` for adjacency/counts or `np.inf` for tropical distance matrices).

        Returns:
            2D `float64` NumPy array of shape `(n_rows, n_cols)`.
        """
        out = np.full((self.n_rows, self.n_cols), float(fill_value), dtype=np.float64)
        if self.nnz > 0:
            out[np.repeat(np.arange(self.n_rows, dtype=np.int32), np.diff(self.indptr)), self.indices] = self.values
        return out

    def transpose(self) -> CSRMatrix:
        r"""Compute the exact CSR transpose $A^\top$ in $O(M + N + \text{nnz})$ counting-sort time.

        Returns:
            Transposed `(n_cols, n_rows)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] with
            strictly ascending column indices per row.
        """
        return NativeSparse.csr_transpose(self)

    def row_sums(self) -> Types.Float64Array:
        r"""Compute per-row sums $d_i = \sum_{j} A_{ij}$ in $O(M + \text{nnz})$ time.

        Returns:
            1D `float64` array of length `n_rows` containing weighted out-degrees / row sums.
        """
        return NativeSparse.csr_row_sums(self)

    def row_maxs(self) -> Types.Float64Array:
        r"""Compute per-row maximum stored values $\max_j A_{ij}$ (or `0.0` for empty rows).

        Returns:
            1D `float64` array of length `n_rows`.
        """
        return NativeSparse.csr_row_maxs(self)

    def diagonal(self) -> Types.Float64Array:
        r"""Extract the main diagonal entries $A_{ii}$ for $i \in [0, \min(M, N) - 1]$.

        Returns:
            1D `float64` array of length `min(n_rows, n_cols)` (`0.0` where absent).
        """
        return NativeSparse.csr_diagonal(self)

    def with_diagonal(self, diag: Types.Float64Array | ArrayLike) -> CSRMatrix:
        r"""Return a copy of `self` with its main diagonal replaced by `diag`.

        Useful for adding self-loops prior to Markov diffusion or forming shifted
        graph Laplacians $L = D - A$.

        Args:
            diag: 1D `float64` array-like of new diagonal entries of length
                `min(n_rows, n_cols)`.

        Returns:
            New [`CSRMatrix`][baclib.math.sparse.CSRMatrix] with updated diagonal entries.
        """
        return NativeSparse.csr_with_diagonal(self, np.ascontiguousarray(diag, dtype=np.float64))

    def normalize_rows(self) -> CSRMatrix:
        r"""Row-normalize `self` into a row-stochastic transition matrix $D^{-1} A$.

        Divides each stored entry $A_{ij}$ by its row sum $\sum_k A_{ik}$ (leaving rows
        with zero sum unchanged at `0.0`). Runs in $O(M + \text{nnz})$ time.

        Returns:
            Row-normalized [`CSRMatrix`][baclib.math.sparse.CSRMatrix] with the same
            sparsity pattern as `self`.
        """
        return NativeSparse.csr_normalize_rows(self)

    def scale(
        self,
        *,
        row_scales: Types.Float64Array | ArrayLike | None = None,
        col_scales: Types.Float64Array | ArrayLike | None = None,
    ) -> CSRMatrix:
        r"""Apply single-pass two-sided diagonal scaling $D_r A D_c$ in $O(\text{nnz})$ time.

        Computes $(D_r A D_c)_{ij} = r_i A_{ij} c_j$, useful for symmetric normalized
        adjacency/Laplacian operators $D^{-1/2} A D^{-1/2}$ or TF-IDF weighting of
        accessory gene matrices.

        Args:
            row_scales: Optional 1D array-like of length `n_rows` scaling each row.
            col_scales: Optional 1D array-like of length `n_cols` scaling each column.

        Returns:
            Scaled [`CSRMatrix`][baclib.math.sparse.CSRMatrix] (`self` if both scales are
            `None`).

        Raises:
            ValueError: If `row_scales` or `col_scales` lengths do not match `n_rows` or
                `n_cols`.
        """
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
        metric: CSRMatrix.SimilarityMetric = "cosine",
        threshold: float = 0.0,
        max_keep: int = 0,
        drop_diagonal: bool = False,
    ) -> CSRMatrix:
        r"""Normalize raw overlap entries into pairwise similarities with fused row pruning.

        Designed to follow sparse Gram/cross-overlap products ($S = X Y^\top$) over
        k-mer sets, gene-presence tables, or domain profiles. Evaluates the requested
        `CSRMatrix.SimilarityMetric` on
        each stored entry $s_{ij}$ using nonnegative row norm $r_i$ and column norm $c_j$,
        then optionally filters by `threshold`, keeps the top `max_keep` entries per row,
        and drops the diagonal in a single parallel pass:

        - `"cosine"`: $s_{ij} / \sqrt{r_i c_j}$
        - `"jaccard"`: $s_{ij} / (r_i + c_j - s_{ij})$
        - `"dice"`: $2 s_{ij} / (r_i + c_j)$
        - `"min_containment"`: $s_{ij} / \max(r_i, c_j) = \min(s_{ij} / r_i, s_{ij} / c_j)$
        - `"max_containment"`: $s_{ij} / \min(r_i, c_j) = \max(s_{ij} / r_i, s_{ij} / c_j)$
          (Szymkiewicz–Simpson overlap coefficient)
        - `"asymmetric_containment"`: $s_{ij} / r_i$ (fraction of query $i$ contained in
          target $j$)

        Args:
            row_norms: Per-row norms $r_i$ (e.g., set cardinalities or squared $L_2$
                norms). Defaults to `self.diagonal()` for square matrices.
            col_norms: Per-column norms $c_j$. Defaults to `row_norms` for square
                matrices.
            metric: Similarity formula from
                `CSRMatrix.SimilarityMetric`
                (default `"cosine"`).
            threshold: Minimum similarity required to retain an entry.
            max_keep: Maximum entries retained per row (`0` disables top-$k$ truncation).
            drop_diagonal: When `True`, remove self-entries `i == j`.

        Returns:
            Normalized and optionally pruned [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Raises:
            ValueError: If `metric` is unsupported, norms are omitted for a rectangular
                matrix, or norm lengths do not match `shape`.

        Examples:
            ```python
            import numpy as np
            from baclib.math.sparse import CSRMatrix

            x = CSRMatrix.from_dense([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
            sim = (x @ x.T).normalize_similarity(metric="jaccard", drop_diagonal=True)
            assert np.isclose(sim.to_dense()[0, 1], 2.0 / 3.0)
            ```
        """
        if not isinstance(metric, str) or (m_id := self._SIMILARITY_OPCODES.get(metric)) is None:
            raise ValueError(
                f"Unsupported similarity metric: {metric!r}. Expected one of {tuple(self._SIMILARITY_OPCODES)}."
            )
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
        r"""Compute sparse row intersections or inner products for explicit `(rows_a, rows_b)` pairs.

        Performs parallel two-pointer merge scans over sorted CSR rows without forming
        the full Gram matrix, ideal for scoring candidate genome or plasmid pairs filtered
        by an LSH or MinHash index. For each pair $(r_a, r_b)$, returns either the shared
        column count $|S_{r_a} \cap S_{r_b}|$ (`weighted=False`) or the dot product
        $\sum_k A_{r_a, k} A_{r_b, k}$ (`weighted=True`) in
        $O(\deg(r_a) + \deg(r_b))$ time per pair.

        Args:
            rows_a: 1D array-like of first row indices.
            rows_b: 1D array-like of second row indices (same length as `rows_a`).
            weighted: When `True`, sum products of matching values; when `False`, count
                shared column indices.

        Returns:
            1D `float64` array of overlap scores aligned with `(rows_a, rows_b)`.

        Raises:
            ValueError: If `rows_a` and `rows_b` have different lengths.
        """
        ra = np.ascontiguousarray(rows_a, dtype=np.int32).ravel()
        rb = np.ascontiguousarray(rows_b, dtype=np.int32).ravel()
        if len(ra) != len(rb):
            raise ValueError(f"rows_a ({len(ra)}) and rows_b ({len(rb)}) must have matching lengths.")
        return NativeSparse.csr_row_pair_overlaps(self, ra, rb, bool(weighted))

    def prune(self, threshold: float = 0.0, max_keep: int = 0, drop_diagonal: bool = False) -> CSRMatrix:
        r"""Prune small entries, optional diagonal elements, and keep at most top-`max_keep` entries per row.

        Useful for sparsifying dense k-NN similarity graphs or Markov transition
        matrices before community detection.

        Args:
            threshold: Minimum magnitude required to retain an entry.
            max_keep: Maximum number of largest-magnitude entries kept per row (`0` keeps
                all entries passing `threshold`).
            drop_diagonal: When `True`, discard all diagonal entries `row == col`.

        Returns:
            Pruned [`CSRMatrix`][baclib.math.sparse.CSRMatrix] with sorted column indices.
        """
        return NativeSparse.csr_prune(self, float(threshold), int(max_keep), bool(drop_diagonal))

    def coarsen(self, row_labels: Types.Int32Array, n_groups: int) -> CSRMatrix:
        r"""Aggregate a square `(N, N)` matrix into a `(n_groups, n_groups)` quotient matrix $P^\top A P$.

        Sums weights across all entries $(u, v)$ sharing super-node labels
        $(\text{row\_labels}[u], \text{row\_labels}[v])$ in a single pass of
        $O(N + G + \text{nnz})$ time, where $G = \text{n\_groups}$. Used in multi-level
        graph coarsening and collapsing gene-level graphs into operon or cluster networks.

        Args:
            row_labels: 1D `int32` group assignment array of length `n_rows` with values
                in `[0, n_groups - 1]`.
            n_groups: Number of super-nodes $G$ in the coarsened square matrix.

        Returns:
            Coarsened `(n_groups, n_groups)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Raises:
            ValueError: If `self` is not square or `len(row_labels) != self.n_rows`.
        """
        if self.n_rows != self.n_cols:
            raise ValueError(f"CSRMatrix.coarsen requires a square matrix, got shape {self.shape}.")
        ng = max(0, int(n_groups))
        if self.n_rows == 0 or ng == 0 or len(self.values) == 0:
            return CSRMatrix.empty(ng, ng)
        if len(row_labels) != self.n_rows:
            raise ValueError(f"coarsen row_labels length ({len(row_labels)}) must match self.n_rows ({self.n_rows}).")
        return NativeSparse.csr_coarsen_f64(self, ng, row_labels)

    def connected_components(self, min_weight: float = 0.0) -> tuple[Types.Int32Array, int]:
        r"""Compute weakly connected components of a square adjacency matrix in $O(N + \text{nnz})$ time.

        Treats any edge $(u, v)$ with weight strictly above `min_weight` (or $\ge$ when
        `min_weight == 0.0` and positive) as undirected connectivity and labels components
        contiguously from `0`.

        Args:
            min_weight: Minimum edge weight threshold for connectivity.

        Returns:
            Tuple `(labels, n_components)` where `labels` is a 1D `int32` array of length
            `n_rows` and `n_components` is the count of distinct connected components.
        """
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
        min_llr: float = 0.0,
        bic_prune: bool = False,
    ) -> DeconvolutionResult:
        r"""Estimate simplex mixture proportions $\hat{\pi} \in \Delta^{N-1}$ from row `counts` via SQUAREM sparse EM.

        Designed for metagenomic and mixed-strain abundance deconvolution where rows
        correspond to observed equivalence classes, k-mers, or markers with counts $y_r$ and
        columns correspond to reference loci, genomes, or plasmids with design entries $A_{rc}$.
        Maximizes the Dirichlet-penalized Poisson/multinomial mixture log-likelihood:

        $$\max_{\pi \in \Delta^{N-1}} \sum_{r=0}^{M-1} y_r \ln\!\bigl((A \operatorname{diag}(w) \pi)_r\bigr) + \sum_{c=0}^{N-1} (\alpha - 1) \ln \pi_c$$

        using SQUAREM (Varadhan & Roland, 2008) fixed-point acceleration over sparse CSR
        E- and M-steps ($O(\text{nnz})$ work per iteration), optionally followed by greedy
        backward likelihood-ratio (`min_llr`) or $\Delta\text{BIC}$ (`bic_prune=True`)
        elimination of non-essential mosaic components lacking exclusive row support.

        Args:
            counts: Observed non-negative row count vector $y$ of length `n_rows`.
            col_weights: Optional positive column normalization weights $w$ of length
                `n_cols` (e.g., effective locus or genome lengths).
            prior: Symmetric Dirichlet concentration parameter $\alpha > 0$ (`1.0`
                corresponds to unregularized MLE).
            max_iter: Maximum number of EM/SQUAREM iterations per fit.
            tol: $L_1$ convergence tolerance on $\pi$ between successive iterations.
            min_weight: Post-convergence sparsity floor zeroing negligible non-essential
                components before re-normalization.
            min_llr: Minimum log-likelihood drop $\Delta \ell = \ell_{\text{cur}} - \ell_{-c}$
                required to retain a non-essential active component during greedy backward
                pruning (`0.0` disables manual LLR pruning).
            bic_prune: When `True`, enforce a $\Delta\text{BIC}$ penalty floor
                $\max(\text{min\_llr},\; \tfrac{1}{2} \ln \sum_r y_r)$ per active component
                to eliminate redundant mosaic components whose observations are fully
                explained by fewer loci.

        Returns:
            Immutable [`DeconvolutionResult`][baclib.math.sparse.DeconvolutionResult] carrying
            `proportions`, `assigned_counts`, `unique_counts`, `exclusive_counts`,
            `log_likelihood`, `n_active`, and `iters`.

        Raises:
            ValueError: If `counts` length does not match `n_rows`, `col_weights` length
                does not match `n_cols`, or `min_llr < 0.0`.

        References:
            Varadhan, R., & Roland, C. (2008). Simple and globally convergent methods for
            accelerating the convergence of any EM algorithm. *Scandinavian Journal of
            Statistics*, 35(2), 335–353.

        Examples:
            ```python
            import numpy as np
            from baclib.math.sparse import CSRMatrix

            # Two reference loci sharing one core marker and one unique marker each
            design = CSRMatrix.from_dense([[0.5, 0.0], [0.5, 0.5], [0.0, 0.5]])
            counts = np.array([30.0, 50.0, 20.0])
            res = design.em_deconvolve(counts)
            assert np.allclose(res.proportions, [0.6, 0.4], atol=1e-3)
            assert np.isclose(res.assigned_counts.sum(), counts.sum(), atol=1e-3)
            assert res.unique_counts.tolist() == [30.0, 20.0]
            assert res.n_active == 2
            ```
        """
        y_arr = np.ascontiguousarray(counts, dtype=np.float64).ravel()
        if len(y_arr) != self.n_rows:
            raise ValueError(f"em_deconvolve counts length ({len(y_arr)}) must match self.n_rows ({self.n_rows}).")
        if min_llr < 0.0:
            raise ValueError(f"em_deconvolve min_llr must be >= 0.0, got {min_llr}.")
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
            float(min_llr),
            bool(bic_prune),
            DeconvolutionResult,
        )

    def max_weight_matching(self, *, max_cardinality: bool = False) -> tuple[Types.Int32Array, Types.Int32Array, float]:
        r"""Solve exact 1-to-1 maximum-weight bipartite matching via Dijkstra with Johnson dual potentials.

        Finds an injective pairing $M \subseteq \{0, \dots, n_{\text{rows}}-1\} \times
        \{0, \dots, n_{\text{cols}}-1\}$ maximizing $\sum_{(r, c) \in M} A_{rc}$, used
        internally by [`SparseFAQ`][baclib.graph.matching.SparseFAQ] for Linear Assignment
        Projections (LAP) and directly for 1-to-1 ortholog or locus pairing across two
        genomes. Runs in $O(\min(M, N) \cdot (\text{nnz} + (M + N) \log(M + N)))$ time.

        Args:
            max_cardinality: When `False` (default), matches only positive-weight edges
                ($A_{rc} > 0$) maximizing total weight. When `True`, maximizes matching
                cardinality first across all finite stored edges and total weight second.

        Returns:
            Tuple `(row_indices, col_indices, total_weight)` with `int32` matched index
            arrays sorted ascending by `row_indices` and `float` objective sum.

        Examples:
            ```python
            import numpy as np
            from baclib.math.sparse import CSRMatrix

            scores = CSRMatrix.from_dense([[10.0, 1.0], [2.0, 9.0]])
            rows, cols, total = scores.max_weight_matching()
            assert np.array_equal(rows, [0, 1]) and np.array_equal(cols, [0, 1])
            assert np.isclose(total, 19.0)
            ```
        """
        return NativeSparse.csr_max_weight_matching(self, bool(max_cardinality))

    @classmethod
    def bmat(cls, blocks: Sequence[Sequence[CSRMatrix | None]]) -> CSRMatrix:
        r"""Assemble a 2D rectangular grid of `CSRMatrix | None` blocks into one sorted `CSRMatrix`.

        Constructs block-diagonal or coupled multi-genome adjacency matrices (e.g.,
        combining chromosome and plasmid graphs or forming bipartite block matrices) in a
        single $O(M + \text{nnz})$ pass. `None` entries act as zero blocks whose shape is
        inferred from non-`None` neighbors in the same block row and column.

        Args:
            blocks: Rectangular sequence of block rows containing `CSRMatrix` instances
                or `None`. Every block row and block column must contain at least one
                non-`None` block.

        Returns:
            Assembled [`CSRMatrix`][baclib.math.sparse.CSRMatrix] with sorted column
            indices.

        Raises:
            ValueError: If `blocks` is ragged, any block row/column has mismatched inner
                dimensions, or any block row/column is entirely `None`.
        """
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
    r"""Abstract GraphBLAS algebraic semiring $(\oplus, \otimes, 0_\oplus, 1_\otimes)$ backed by parallel Rust kernels.

    Subclasses replace ordinary addition and multiplication with domain-specific binary
    operators so sparse matrix operations ([`spmv`][baclib.math.sparse.Semiring.spmv],
    [`spmm`][baclib.math.sparse.Semiring.spmm], [`spgemm`][baclib.math.sparse.Semiring.spgemm])
    express shortest paths, dynamic-programming chains, and capacity propagation over
    [`CSRMatrix`][baclib.math.sparse.CSRMatrix] graphs. `Semiring` namespaces cannot be
    instantiated.

    Attributes:
        ZERO: Additive identity $0_\oplus$ (also the annihilator for $\otimes$).
        ONE: Multiplicative identity $1_\otimes$.

    References:
        Kepner, J., et al. (2016). Mathematical foundations of the GraphBLAS. *IEEE High
        Performance Extreme Computing Conference (HPEC)*, 1–9.
    """

    ZERO: ClassVar[float] = 0.0
    ONE: ClassVar[float] = 1.0
    _SEMIRING_ID: ClassVar[int] = -1

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        """Disallow instantiation of static `Semiring` namespaces."""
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
        r"""Compute semiring sparse matrix-vector product $y_i = y_{i,\text{init}} \oplus \bigoplus_j (A_{ij} \otimes x_j)$.

        Runs in $O(\text{nnz}(A))$ time in parallel, with optional structural row masking
        to skip already-settled vertices during Bellman–Ford or frontier BFS iterations.

        Args:
            a: Sparse matrix of shape `(M, N)`.
            x: Dense 1D vector of length `N`.
            mask: Optional 1D boolean array of length `M` selecting active output rows.
            complement_mask: When `True`, invert `mask` (update rows where `mask` is
                `False`).
            init: Optional initial accumulator vector of length `M` (defaults to
                `cls.ZERO`).

        Returns:
            1D `float64` result vector of length `M`.

        Raises:
            ValueError: If `x`, `mask`, or `init` dimensions do not match `a`.
        """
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
        r"""Compute semiring sparse-dense matrix product $Y_{ij} = \bigoplus_k (A_{ik} \otimes B_{kj})$.

        Runs in $O(\text{nnz}(A) \cdot K)$ time across rows in parallel for an
        `(N, K)` dense matrix `b`, useful for multi-source shortest-path relaxation or
        GNN message passing over graph batches.

        Args:
            a: Sparse matrix of shape `(M, N)`.
            b: Dense 2D `float64` matrix of shape `(N, K)`.

        Returns:
            Dense 2D `float64` matrix of shape `(M, K)`.

        Raises:
            ValueError: If `b` is not 2D or `a.n_cols != b.shape[0]`.
        """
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
        r"""Compute semiring sparse matrix-matrix product $C_{ij} = \bigoplus_k (A_{ik} \otimes B_{kj})$.

        Executes parallel Gustavson SpGEMM with optional fused structural masking (e.g.,
        restricting output to candidate edges or excluding already-visited edges) and
        in-flight row pruning to bound intermediate fill-in.

        Args:
            a: Left sparse operand of shape `(M, K)`.
            b: Right sparse operand of shape `(K, N)`.
            mask: Optional `(M, N)` structural mask restricting written positions.
            complement_mask: When `True`, write only entries absent from `mask`.
            threshold: Minimum value threshold for keeping computed entries.
            max_keep: Maximum entries kept per output row (`0` keeps all).
            drop_diagonal: When `True`, omit diagonal entries `i == j`.

        Returns:
            Sparse product [`CSRMatrix`][baclib.math.sparse.CSRMatrix] of shape `(M, N)`.

        Raises:
            ValueError: If `a.n_cols != b.n_rows` or `mask.shape != (a.n_rows, b.n_cols)`.
        """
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
    r"""Standard arithmetic semiring $(\mathbb{R}, +, \times, 0, 1)$ for linear algebra and overlap counting."""

    _SEMIRING_ID: ClassVar[int] = 0


@final
class MinPlus(Semiring):
    r"""Tropical min-plus semiring $(\mathbb{R} \cup \{+\infty\}, \min, +, +\infty, 0)$ for shortest paths."""

    ZERO: ClassVar[float] = np.inf
    ONE: ClassVar[float] = 0.0
    _SEMIRING_ID: ClassVar[int] = 1


@final
class MaxPlus(Semiring):
    r"""Tropical max-plus semiring $(\mathbb{R} \cup \{-\infty\}, \max, +, -\infty, 0)$ for longest and Viterbi paths."""

    ZERO: ClassVar[float] = -np.inf
    ONE: ClassVar[float] = 0.0
    _SEMIRING_ID: ClassVar[int] = 2

    @classmethod
    def dag_longest_path(
        cls, dag: CSRMatrix, node_weights: Types.Float64Array | ArrayLike, source: int, sink: int
    ) -> tuple[Types.Int32Array, float]:
        r"""Compute the maximum-weight directed path from `source` to `sink` in a DAG.

        Evaluates topological dynamic programming over vertex weights $w_v$ and edge
        weights $A_{uv}$, maximizing $\sum_{v \in P} w_v + \sum_{(u, v) \in P} A_{uv}$
        in $O(V + E)$ time, used for gene-calling ORF chaining, synteny block chaining,
        and critical-path scoring in assembly DAGs.

        Args:
            dag: Square `(V, V)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] representing
                a directed acyclic graph with edge weights in `values`.
            node_weights: 1D `float64` vertex score vector of length `V`.
            source: Starting vertex index in `[0, V - 1]`.
            sink: Terminal vertex index in `[0, V - 1]`.

        Returns:
            Tuple `(path, best_score)` containing the `int32` vertex sequence from
            `source` to `sink` (empty if unreachable) and the total `float` path score
            (`-inf` if unreachable or out of bounds).

        Examples:
            ```python
            import numpy as np
            from baclib.math.sparse import CSRMatrix, MaxPlus

            dag = CSRMatrix.from_coo(4, 4, [0, 0, 1, 2], [1, 2, 3, 3], [2.0, 5.0, 3.0, 1.0])
            path, score = MaxPlus.dag_longest_path(dag, [1.0, 4.0, 1.0, 2.0], source=0, sink=3)
            assert np.array_equal(path, [0, 1, 3])
            assert np.isclose(score, 12.0)
            ```
        """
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


# 3. Pairwise Relational Hit Mixin -------------------------------------------------------------------------------------
class PairHitsBase:
    r"""Zero-slot (`__slots__ = ()`) mixin for `(query_indices, target_indices, scores)` relational hit batches.

    Equips [`Batch`][baclib.struct.Batch] and [`RaggedBatch`][baclib.struct.RaggedBatch] containers
    (such as [`GraphMatchings`][baclib.graph.matching.GraphMatchings],
    [`ExactMatches`][baclib.suffix.ExactMatches], and all
    [`PairMatchBase`][baclib.seq.align.base.PairMatchBase] sequence alignment batches) with
    automatic streaming index shifting (`_input_index_fields = ("query_indices", "target_indices")`),
    $O(n \log n)$ per-query best-hit selection (`top_hits`), and sparse similarity matrix export
    (`to_csr`).
    """

    __slots__ = ()
    _input_index_fields: ClassVar[tuple[str, ...]] = ("query_indices", "target_indices")

    @property
    def query_indices(self) -> Types.UInt32Array:
        r"""1D `uint32` 0-based query record index per hit."""
        raise NotImplementedError

    @property
    def target_indices(self) -> Types.UInt32Array:
        r"""1D `uint32` 0-based target record index per hit."""
        raise NotImplementedError

    @property
    def scores(self) -> np.ndarray[Any, Any]:
        r"""1D numeric score array per hit (`int32`, `uint32`, `float32`, or `float64`)."""
        raise NotImplementedError

    def __len__(self) -> int:
        r"""Number of hit records in this batch."""
        raise NotImplementedError

    def __getitem__(self, item: Any) -> Any:
        r"""Index or slice hit records from this batch."""
        raise NotImplementedError

    @staticmethod
    def _select_top_per_query(
        query_indices: Types.UInt32Array,
        scores: np.ndarray[Any, Any],
    ) -> Types.Int64Array:
        r"""Return sorted row indices selecting the highest-scoring record per unique `query_index`."""
        if scores.dtype == np.uint32:
            neg_scores: np.ndarray[Any, Any] = ~scores
        elif scores.dtype.kind == "f":
            neg_scores = -scores.astype(np.float64, copy=False)
        else:
            neg_scores = -scores.astype(np.int64, copy=False)
        order = np.lexsort((neg_scores, query_indices))
        sorted_q = query_indices[order]
        unique_mask = np.empty(len(sorted_q), dtype=np.bool_)
        unique_mask[0] = True
        unique_mask[1:] = sorted_q[1:] != sorted_q[:-1]
        best_idx = order[unique_mask].astype(np.int64, copy=False)
        best_idx.sort()
        return best_idx

    def top_hits(self, min_score: float | None = None) -> Self:
        r"""Select the single highest-scoring record per unique `query_index` in $O(n \log n)$ time.

        Args:
            min_score: Optional minimum `score` threshold applied after selecting each query's
                winning hit (`None` retains all winning hits regardless of score).

        Returns:
            Filtered sub-batch containing at most one winning record per unique query index,
            preserving original batch order.
        """
        if len(self) == 0:
            return self
        best: Self = self[self._select_top_per_query(self.query_indices, self.scores)]
        if min_score is not None:
            return best[best.scores >= min_score]
        return best

    def to_csr(
        self,
        n_queries: int | None = None,
        n_targets: int | None = None,
        *,
        values: np.ndarray[Any, Any] | Sequence[float] | None = None,
        symmetric: bool = False,
        dup_op: CSRMatrix.DupOp = "max",
    ) -> CSRMatrix:
        r"""Assemble pairwise hit scores into a `(n_queries, n_targets)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Converts relational query-to-target hits into a sorted sparse similarity or adjacency
        matrix suitable for graph clustering (`LeidenClusterer`, `MarkovClusterer`,
        `GreedyCoverClusterer`) or sparse matrix algebra.

        Args:
            n_queries: Optional row count (inferred as `max(query_indices) + 1` when `None`).
            n_targets: Optional column count (defaults to `n_queries` when `n_queries` is given
                or `symmetric=True`, otherwise `max(target_indices) + 1`).
            values: Optional 1D numeric edge weights aligned with `self` (defaults to `self.scores`).
            symmetric: When `True`, mirror off-diagonal `(i, j)` entries to `(j, i)` (requires a
                square output shape).
            dup_op: Duplicate `(query_index, target_index)` coalescing rule (`"max"` or `"sum"`).

        Returns:
            Sorted `(n_queries, n_targets)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Raises:
            ValueError: If `symmetric=True` with non-square explicit dimensions.
        """
        n = len(self)
        nq = (int(self.query_indices.max()) + 1 if n > 0 else 0) if n_queries is None else max(0, int(n_queries))
        if n_targets is None:
            nt = nq if (n_queries is not None or symmetric) else (int(self.target_indices.max()) + 1 if n > 0 else 0)
        else:
            nt = max(0, int(n_targets))
        if symmetric:
            if n_queries is None and n_targets is None:
                nq = nt = max(nq, nt)
            elif nq != nt:
                raise ValueError(f"symmetric=True requires square output dimensions, got ({nq}, {nt}).")
        if n == 0 or nq == 0 or nt == 0:
            return CSRMatrix.empty(nq, nt)
        vals = np.ascontiguousarray(self.scores if values is None else values, dtype=np.float64).ravel()
        rows = self.query_indices.astype(np.int32, copy=False)
        cols = self.target_indices.astype(np.int32, copy=False)
        if symmetric:
            off_diag = rows != cols
            if bool(np.any(off_diag)):
                rows = np.concatenate((rows, cols[off_diag]))
                cols = np.concatenate((cols, self.query_indices.astype(np.int32, copy=False)[off_diag]))
                vals = np.concatenate((vals, vals[off_diag]))
        return CSRMatrix.from_coo(nq, nt, rows, cols, vals, dup_op=dup_op)
