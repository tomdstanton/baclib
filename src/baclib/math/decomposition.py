r"""Sparse exposure-normalized mixture deconvolution (`Deconvolver` and `DeconvolutionResult`).

Provides fixed-reference mixture deconvolution over non-negative sparse compatibility or
alignment-likelihood design matrices ([`CSRMatrix`][baclib.math.sparse.CSRMatrix]), decomposing
active rows and columns into bipartite connected components in $O(\text{nnz})$ time and solving
each independent block under positive exposure weights $w_k > 0$ (such as effective locus
lengths $\ell_k$ or indexed seed counts):

- **[`Deconvolver`][baclib.math.decomposition.Deconvolver]**: Immutable `.bacz`-serializable
  solver specification supporting SQUAREM-accelerated exposure-normalized Poisson/Multinomial
  [EM](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) (`solver="em"`)
  with optional block-local `min_weight` and greedy backward `min_llr` /
  [BIC](https://en.wikipedia.org/wiki/Bayesian_information_criterion) pruning, and
  SQUAREM-accelerated sparse Dirichlet
  [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) (`solver="vb"`).
- **[`DeconvolutionResult`][baclib.math.decomposition.DeconvolutionResult]**: Immutable
  deconvolution output carrying molar `proportions`, exposure-normalized `rates`, posterior
  Dirichlet `concentrations`, `assigned_counts`, `unique_counts`, `exclusive_counts`,
  `log_likelihood`, `n_active`, and `iters`.

Examples:
    Deconvolve unequal-length loci sharing multi-mapped reads (KL1 25 kb, O1 10 kb, wbbY 1 kb):

    ```python
    import numpy as np
    from baclib.math.decomposition import Deconvolver
    from baclib.math.sparse import CSRMatrix

    design = CSRMatrix.from_dense(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    counts = np.array([2400.0, 900.0, 200.0, 100.0])
    lengths = np.array([25_000.0, 10_000.0, 1_000.0])
    res = Deconvolver(solver="em")(design, counts, exposures=lengths)
    assert np.allclose(res.rates, [0.10, 0.10, 0.10], atol=1e-4)
    ```
"""

import math
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.math import NativeMath
from baclib.math.sparse import CSRMatrix
from baclib.struct import Struct
from baclib.types import Types


# 1. Single-Sample Deconvolution Output --------------------------------------------------------------------------------
class DeconvolutionResult(Struct):
    r"""Immutable mixture deconvolution output returned by [`Deconvolver`][baclib.math.decomposition.Deconvolver].

    Bundles global molar proportions $\hat{\pi}$, exposure-normalized intensities $\hat{\lambda}$,
    posterior [Dirichlet](https://en.wikipedia.org/wiki/Dirichlet_distribution) concentration
    parameters $\gamma = \alpha + \hat{n}$, posterior expected assigned counts $\hat{n}$,
    design-wide unique and active-support exclusive observation counts, final log-likelihood
    (or variational [ELBO](https://en.wikipedia.org/wiki/Evidence_lower_bound)), active
    component count, and solver iteration count.

    Attributes:
        proportions: Global molar simplex proportions
            $\hat{\pi}_k = \hat{\lambda}_k / \sum_j \hat{\lambda}_j$ of length `n_components`
            (0.0 on inactive or pruned columns).
        rates: Exposure-normalized intensities $\hat{\lambda}_k = \hat{n}_k / w_k$
            (observations per unit exposure, such as reads per bp sequencing depth when
            `exposures` holds effective locus lengths; equals `assigned_counts` under unit
            exposures).
        concentrations: Posterior Dirichlet concentration vector $\gamma_k = \alpha + \hat{n}_k$
            of length `n_components`.
        assigned_counts: Posterior expected observation counts $\hat{n}_k$ assigned to each
            component (summing to the total explained observation weight).
        unique_counts: Sum of observed feature counts uniquely compatible with each component
            across the full design matrix (`row_nnz == 1`).
        exclusive_counts: Sum of observed feature counts compatible solely with each component
            among the surviving active support (`rates > 0`).
        log_likelihood: Unpenalized mixture log-likelihood (for `solver="em"`) or single-sample
            variational ELBO (for `solver="vb"`).
        n_active: Number of surviving components with strictly positive `rates`.
        iters: Total solver iterations executed (including any backward pruning refits).
    """

    proportions: Types.Float64Array
    rates: Types.Float64Array
    concentrations: Types.Float64Array
    assigned_counts: Types.Float64Array
    unique_counts: Types.Float64Array
    exclusive_counts: Types.Float64Array
    log_likelihood: float
    n_active: int
    iters: int


# 2. Configured Sparse Mixture Deconvolver -----------------------------------------------------------------------------
class Deconvolver(Struct):
    r"""Immutable, `.bacz`-serializable sparse mixture deconvolution engine.

    Solves $y_f \sim \text{Poisson}((A \lambda)_f)$ over an `(n_features, n_components)`
    non-negative [`CSRMatrix`][baclib.math.sparse.CSRMatrix] design matrix $A$ and positive
    exposure vector $w \in \mathbb{R}_{>0}^K$ via bipartite connected-component decomposition
    and [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) SQUAREM
    updates in [Rust](https://www.rust-lang.org/):

    - `solver="em"`: SQUAREM-accelerated exposure-normalized Poisson/Multinomial
      [EM](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) with
      optional block-local `min_weight` and greedy backward `min_llr` or
      [BIC](https://en.wikipedia.org/wiki/Bayesian_information_criterion)
      ($\tfrac{1}{2} \ln Y_b$) pruning of non-essential components.
    - `solver="vb"`: SQUAREM-accelerated sparse Dirichlet
      [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods)
      valid for arbitrary `prior > 0` (including sparse `prior < 1`).

    Attributes:
        solver: Inference solver (`"em"` or `"vb"`).
        prior: Symmetric Dirichlet concentration parameter $\alpha > 0$.
        max_iter: Maximum EM/Variational Bayes iterations per fit (at least 1).
        tol: Relative convergence tolerance on simplex proportions or assigned counts.
        min_weight: Post-convergence block-local floor zeroing negligible non-essential components.
        min_llr: Minimum log-likelihood (or ELBO) drop required to retain a non-essential component.
        bic_prune: When `True`, enforce a block-local $\Delta\text{BIC}$ penalty floor
            $\max(\text{min\_llr},\; \tfrac{1}{2} \ln Y_b)$ per active component.
    """

    type Solver = Literal["em", "vb"]
    _SOLVER_OPCODES: ClassVar[dict[str, int]] = {"em": 0, "vb": 1}

    solver: Solver = "em"
    prior: float = 1.0
    max_iter: int = 200
    tol: float = 1e-7
    min_weight: float = 0.0
    min_llr: float = 0.0
    bic_prune: bool = False

    def __post_init__(self) -> None:
        self._resolve_solver(self.solver)
        if not math.isfinite(self.prior) or self.prior <= 0.0:
            raise ValueError(f"Deconvolver.prior must be finite and > 0, got {self.prior}.")
        if self.max_iter < 1:
            raise ValueError(f"Deconvolver.max_iter must be >= 1, got {self.max_iter}.")
        if not math.isfinite(self.tol) or self.tol < 0.0:
            raise ValueError(f"Deconvolver.tol must be finite and >= 0, got {self.tol}.")
        if not math.isfinite(self.min_weight) or self.min_weight < 0.0:
            raise ValueError(f"Deconvolver.min_weight must be finite and >= 0, got {self.min_weight}.")
        if not math.isfinite(self.min_llr) or self.min_llr < 0.0:
            raise ValueError(f"Deconvolver.min_llr must be finite and >= 0, got {self.min_llr}.")

    @classmethod
    def _resolve_solver(cls, solver: str) -> int:
        if not isinstance(solver, str) or (code := cls._SOLVER_OPCODES.get(solver)) is None:
            raise ValueError(
                f"Unsupported deconvolution solver: {solver!r}. Expected one of {tuple(cls._SOLVER_OPCODES)}."
            )
        return code

    @staticmethod
    def _coerce_design(design: CSRMatrix | ArrayLike) -> CSRMatrix:
        if isinstance(design, CSRMatrix):
            csr = design
        else:
            arr = np.asarray(design, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim != 2:
                raise ValueError(f"design must be a 1D or 2D array or CSRMatrix, got {arr.ndim}D.")
            csr = CSRMatrix.from_dense(arr)
        if len(csr.values) > 0 and not np.all(np.isfinite(csr.values) & (csr.values >= 0.0)):
            raise ValueError("design must contain finite non-negative entries.")
        return csr

    def __call__(
        self,
        design: CSRMatrix | ArrayLike,
        counts: Types.Float64Array | ArrayLike,
        *,
        exposures: Types.Float64Array | ArrayLike | None = None,
    ) -> DeconvolutionResult:
        r"""Estimate component intensities and simplex proportions for `counts` against `design`.

        Args:
            design: Non-negative `(n_features, n_components)`
                [`CSRMatrix`][baclib.math.sparse.CSRMatrix] or 2D array where entry $A_{fk}$
                measures compatibility or alignment likelihood between feature $f$ and component $k$.
            counts: Non-negative observed feature count vector $y$ of length `n_features`.
            exposures: Optional positive component exposures $w_k > 0$ of length `n_components`
                (such as effective target lengths; unit exposures when `None`).

        Returns:
            Immutable [`DeconvolutionResult`][baclib.math.decomposition.DeconvolutionResult].

        Raises:
            ValueError: If `design` has negative or non-finite entries, `counts` length differs
                from `design.n_rows`, or `exposures` has invalid length or non-positive values.
        """
        design_csr = self._coerce_design(design)
        n_features, n_components = int(design_csr.n_rows), int(design_csr.n_cols)
        y_arr = np.ascontiguousarray(counts, dtype=np.float64).ravel()
        if len(y_arr) != n_features:
            raise ValueError(f"deconvolve counts length ({len(y_arr)}) must match design.n_rows ({n_features}).")
        exp_arr: Types.Float64Array | None = None
        if exposures is not None:
            exp_arr = np.ascontiguousarray(exposures, dtype=np.float64).ravel()
            if len(exp_arr) != n_components:
                raise ValueError(f"exposures length ({len(exp_arr)}) must match design.n_cols ({n_components}).")
            if n_components > 0 and not np.all(np.isfinite(exp_arr) & (exp_arr > 0.0)):
                raise ValueError("exposures must contain finite strictly positive values.")
        return NativeMath.sparse_deconvolve_1d(
            design_csr,
            y_arr,
            exp_arr if n_components > 0 else None,
            self.prior,
            self._resolve_solver(self.solver),
            self.max_iter,
            self.tol,
            self.min_weight,
            self.min_llr,
            self.bic_prune,
            DeconvolutionResult,
        )
