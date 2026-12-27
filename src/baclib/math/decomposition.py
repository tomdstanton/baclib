r"""Bayesian count-matrix factorization (`LatentDirichletAllocation`) and sparse mixture deconvolution (`DirichletModel`).

Provides probabilistic decomposition over non-negative sparse count matrices
([`CSRMatrix`][baclib.math.sparse.CSRMatrix]), following
[scikit-learn](https://scikit-learn.org/)'s
[Latent Dirichlet allocation](https://en.wikipedia.org/wiki/Latent_Dirichlet_allocation)
(Blei, Ng, & Jordan, 2003; Hoffman, Bach, & Blei, 2010) on immutable
[`Struct`][baclib.struct.Struct] models:

- **[`LatentDirichletAllocation`][baclib.math.decomposition.LatentDirichletAllocation]**:
  Immutable hyperparameter specification fitting batch or online (mini-batch/streaming)
  [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) topic
  models on `(n_samples, n_features)` count matrices (such as pangenome gene-presence
  tables, k-mer counts, or codon usage profiles), returning a `.bacz`-serializable
  [`DirichletModel`][baclib.math.decomposition.DirichletModel].
- **[`DirichletModel`][baclib.math.decomposition.DirichletModel]**: Immutable learned or
  fixed-reference model unifying:
  - **Multi-sample Variational Bayes and reference inference** (`model(X)`): maps
    `(n_samples, n_features)` cohorts to `(n_samples, n_components)` posterior
    proportions, Dirichlet concentrations $\gamma_{sk}$, or exposure-normalized rates
    $\hat{\lambda}_{sk}$ across [Rayon](https://github.com/rayon-rs/rayon) threads with
    [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) inner loops.
  - **Exposure-normalized fixed-reference deconvolution** (`DirichletModel.from_reference`
    and `model.deconvolve`): solves $y_f \sim \text{Poisson}((A \lambda)_f)$ with positive
    component exposures $w_k > 0$ (such as effective locus lengths $\ell_k$), bipartite
    connected-component block decomposition, SQUAREM-accelerated
    [Expectation-maximization](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm)
    (EM) with [BIC](https://en.wikipedia.org/wiki/Bayesian_information_criterion) pruning
    (`solver="em"`), and sparse Dirichlet Variational Bayes (`solver="vb"`).
- **[`DeconvolutionResult`][baclib.math.decomposition.DeconvolutionResult]**: Immutable
  single-sample deconvolution output carrying `proportions`, exposure-normalized `rates`,
  posterior Dirichlet `concentrations`, `assigned_counts`, `unique_counts`,
  `exclusive_counts`, `log_likelihood`, `n_active`, and `iters`.

Examples:
    Fit an unsupervised Latent Dirichlet allocation model and run exposure-normalized
    fixed-reference deconvolution over unequal-length loci (KL1 25 kb, O1 10 kb, wbbY 1 kb):

    ```python
    import numpy as np
    from baclib.math.decomposition import DirichletModel, LatentDirichletAllocation
    from baclib.math.sparse import CSRMatrix

    # 1. Fixed-reference deconvolution with unequal locus lengths and shared rmlA reads
    design = CSRMatrix.from_dense(
        [
            [1.0, 0.0, 0.0],  # unique KL1 (24 kb)
            [0.0, 1.0, 0.0],  # unique O1 (9 kb)
            [1.0, 1.0, 0.0],  # shared rmlA (1 kb in KL1 and O1)
            [0.0, 0.0, 1.0],  # unique wbbY (1 kb)
        ]
    )
    counts = np.array([2400.0, 900.0, 200.0, 100.0])
    lengths = np.array([25_000.0, 10_000.0, 1_000.0])
    ref_model = DirichletModel.from_reference(design, exposures=lengths)
    res = ref_model.deconvolve(counts)
    assert np.allclose(res.rates, [0.10, 0.10, 0.10], atol=1e-4)

    # 2. Unsupervised topic modeling across a sample-by-feature count matrix
    corpus = CSRMatrix.from_dense(
        [
            [20.0, 18.0, 0.0, 0.0],
            [19.0, 22.0, 1.0, 0.0],
            [0.0, 1.0, 21.0, 19.0],
            [0.0, 0.0, 18.0, 20.0],
        ]
    )
    lda = LatentDirichletAllocation(n_components=2, max_iter=30, seed=7)
    model = lda.fit(corpus)
    assert model(corpus).shape == (4, 2)
    assert model.perplexity(corpus) > 0.0
    ```
"""

import math
from collections.abc import Iterable
from dataclasses import field
from typing import ClassVar, Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.math import NativeMath
from baclib.math.sparse import CSRMatrix
from baclib.struct import Struct
from baclib.types import Types


# 1. Single-Sample Deconvolution Output --------------------------------------------------------------------------------
class DeconvolutionResult(Struct):
    r"""Immutable single-sample mixture deconvolution output from [`DirichletModel.deconvolve`][baclib.math.decomposition.DirichletModel.deconvolve].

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


# 2. Immutable Fitted / Fixed-Reference Dirichlet Model ----------------------------------------------------------------
class DirichletModel(Struct):
    r"""Immutable, `.bacz`-serializable [Dirichlet](https://en.wikipedia.org/wiki/Dirichlet_distribution)-multinomial topic and reference-deconvolution model.

    Stores component-by-feature profiles in `components` (`(n_components, n_features)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix])
    together with strictly positive component `exposures` $w \in \mathbb{R}_{>0}^K$ and Dirichlet
    priors `doc_topic_prior` ($\alpha > 0$) and `topic_word_prior` ($\eta \ge 0$):

    - **Fitted [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods)
      [LDA](https://en.wikipedia.org/wiki/Latent_Dirichlet_allocation) (`topic_word_prior > 0`)**:
      Produced by [`LatentDirichletAllocation.fit`][baclib.math.decomposition.LatentDirichletAllocation.fit],
      [`partial_fit`][baclib.math.decomposition.LatentDirichletAllocation.partial_fit], or
      [`fit_stream`][baclib.math.decomposition.LatentDirichletAllocation.fit_stream]. Each row of
      `components` holds the variational topic-feature Dirichlet parameter $\Lambda_{kf} = \eta + s_{kf}$.
    - **Fixed-reference deconvolution (`topic_word_prior == 0`)**: Built via
      [`DirichletModel.from_reference`][baclib.math.decomposition.DirichletModel.from_reference] from
      an `(n_features, n_components)` compatibility or alignment-likelihood matrix $A$ and optional
      exposure vector $w$ (such as effective target lengths), preserving structural zeros so
      E-steps run in $O(\text{nnz}(A))$ time.

    Attributes:
        components: `(n_components, n_features)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] storing
            variational topic pseudo-counts $\Lambda$ (LDA mode) or $A^\top$ (reference mode).
        exposures: Positive component exposures $w_k > 0$ of length `n_components` (all 1.0 when
            omitted).
        doc_topic_prior: Symmetric Dirichlet sample-component concentration $\alpha > 0$.
        topic_word_prior: Symmetric Dirichlet component-feature concentration $\eta \ge 0$ (0.0
            marks a fixed-reference model).
        bound: Training variational [ELBO](https://en.wikipedia.org/wiki/Evidence_lower_bound)
            (0.0 for fixed-reference models).
        n_iter: Number of outer Variational Bayes epochs executed during `fit`.
        n_batch_iter: Cumulative online mini-batch updates executed (tracks Robbins-Monro decay
            $\rho_u = (\tau_0 + u)^{-\kappa}$ across `partial_fit` calls).
    """

    type Solver = Literal["em", "vb"]
    _SOLVER_OPCODES: ClassVar[dict[str, int]] = {"em": 0, "vb": 1}

    components: CSRMatrix
    exposures: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    doc_topic_prior: float = 1.0
    topic_word_prior: float = 0.0
    bound: float = 0.0
    n_iter: int = 0
    n_batch_iter: int = 0
    _design_cache: CSRMatrix | None = field(default=None, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        comp_vals = self.components.values
        if len(comp_vals) > 0 and not np.all(np.isfinite(comp_vals) & (comp_vals >= 0.0)):
            raise ValueError("DirichletModel.components must contain finite non-negative values.")
        k = int(self.components.n_rows)
        if len(self.exposures) == 0 and k > 0:
            object.__setattr__(self, "exposures", np.ones(k, dtype=np.float64))
        elif len(self.exposures) != k:
            raise ValueError(f"DirichletModel.exposures length ({len(self.exposures)}) must match n_components ({k}).")
        if k > 0 and not np.all(np.isfinite(self.exposures) & (self.exposures > 0.0)):
            raise ValueError("DirichletModel.exposures must contain finite strictly positive values.")
        if not math.isfinite(self.doc_topic_prior) or self.doc_topic_prior <= 0.0:
            raise ValueError(f"DirichletModel.doc_topic_prior must be finite and > 0, got {self.doc_topic_prior}.")
        if not math.isfinite(self.topic_word_prior) or self.topic_word_prior < 0.0:
            raise ValueError(f"DirichletModel.topic_word_prior must be finite and >= 0, got {self.topic_word_prior}.")

    @classmethod
    def _resolve_solver(cls, solver: str) -> int:
        if not isinstance(solver, str) or (code := cls._SOLVER_OPCODES.get(solver)) is None:
            raise ValueError(
                f"Unsupported deconvolution solver: {solver!r}. Expected one of {tuple(cls._SOLVER_OPCODES)}."
            )
        return code

    @staticmethod
    def _coerce_matrix_csr(x: CSRMatrix | ArrayLike, *, expected_cols: int | None = None, name: str = "x") -> CSRMatrix:
        if isinstance(x, CSRMatrix):
            csr = x
        else:
            arr = np.asarray(x, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim != 2:
                raise ValueError(f"{name} must be a 1D or 2D array or CSRMatrix, got {arr.ndim}D.")
            csr = CSRMatrix.from_dense(arr)
        if len(csr.values) > 0 and not np.all(np.isfinite(csr.values) & (csr.values >= 0.0)):
            raise ValueError(f"{name} must contain finite non-negative entries.")
        if expected_cols is not None and csr.n_cols != expected_cols:
            raise ValueError(f"{name} feature count ({csr.n_cols}) must match model.n_features ({expected_cols}).")
        return csr

    @property
    def n_components(self) -> int:
        r"""Number of latent topics or reference components $K$."""
        return int(self.components.n_rows)

    @property
    def n_features(self) -> int:
        r"""Number of observed features $F$."""
        return int(self.components.n_cols)

    @property
    def is_reference(self) -> bool:
        r"""Whether this model represents a fixed-reference sparse design (`topic_word_prior == 0.0`)."""
        return self.topic_word_prior == 0.0

    def _design_csr(self) -> CSRMatrix:
        if (cached := self._design_cache) is not None:
            return cached
        design = self.components.T
        object.__setattr__(self, "_design_cache", design)
        return design

    @classmethod
    def from_reference(
        cls,
        design: CSRMatrix | ArrayLike,
        *,
        exposures: Types.Float64Array | ArrayLike | None = None,
        doc_topic_prior: float = 1.0,
    ) -> Self:
        r"""Construct a fixed-reference `DirichletModel` from an `(n_features, n_components)` design matrix.

        Args:
            design: Non-negative `(n_features, n_components)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix]
                or 2D array where entry $A_{fk}$ measures compatibility or alignment likelihood between
                feature $f$ and reference component $k$.
            exposures: Optional positive component exposures $w_k > 0$ of length `n_components`
                (such as effective target sequence lengths $\ell_k$; unit exposures when `None`).
            doc_topic_prior: Symmetric Dirichlet concentration $\alpha > 0$ (1.0 for unregularized
                [EM](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) MLE;
                values below 1.0 such as 0.01 for sparse
                [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods)
                pruning).

        Returns:
            Immutable fixed-reference [`DirichletModel`][baclib.math.decomposition.DirichletModel]
            with `components = design.T` and cached transpose for zero-copy deconvolution.

        Raises:
            ValueError: If `design` has negative or non-finite values, `exposures` has invalid
                length or non-positive values, or `doc_topic_prior <= 0`.
        """
        design_csr = cls._coerce_matrix_csr(design, name="design")
        n_comp = int(design_csr.n_cols)
        if exposures is None:
            exp_arr = np.ones(n_comp, dtype=np.float64) if n_comp > 0 else Types.EMPTY_F64
        else:
            exp_arr = np.ascontiguousarray(exposures, dtype=np.float64).ravel()
        model = cls(
            components=design_csr.T,
            exposures=exp_arr,
            doc_topic_prior=float(doc_topic_prior),
            topic_word_prior=0.0,
        )
        object.__setattr__(model, "_design_cache", design_csr)
        return model

    def topic_distributions(self) -> Types.Float64Array[int, int]:
        r"""Return row-normalized `(n_components, n_features)` feature probability distributions $\bar{\beta}$."""
        dense = self.components.to_dense()
        if dense.size == 0:
            return dense
        row_sums = dense.sum(axis=1, keepdims=True)
        return np.divide(dense, row_sums, out=np.zeros_like(dense), where=row_sums > 0.0)

    def __call__(
        self,
        x: CSRMatrix | ArrayLike,
        *,
        normalize: bool = True,
        solver: DirichletModel.Solver = "vb",
        max_iter: int = 100,
        tol: float = 1e-3,
    ) -> Types.Float64Array[int, int]:
        r"""Infer `(n_samples, n_components)` abundances across one or many samples in parallel.

        For fitted [LDA](https://en.wikipedia.org/wiki/Latent_Dirichlet_allocation) models
        (`topic_word_prior > 0`), runs [Rayon](https://github.com/rayon-rs/rayon)-parallel
        [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods)
        document inference returning normalized topic proportions (`normalize=True`) or
        unnormalized posterior Dirichlet parameters $\gamma_{sk}$ (`normalize=False`).

        For fixed-reference models (`topic_word_prior == 0`), runs parallel sparse reference
        deconvolution over `(n_samples, n_features)` against the reference design matrix and
        `exposures`, returning exposure-normalized proportions (`normalize=True`) or raw
        per-unit-exposure rates $\hat{\lambda}_{sk}$ (`normalize=False`).

        Args:
            x: `(n_samples, n_features)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] or 1D/2D array
                of non-negative feature counts.
            normalize: If `True`, row-normalize outputs to simplex proportions; if `False`, return
                Dirichlet concentrations $\gamma_{sk}$ (LDA mode) or exposure-normalized rates
                $\hat{\lambda}_{sk}$ (reference mode).
            solver: Deconvolution solver used in fixed-reference mode (ignored in fitted LDA mode,
                which always runs Variational Bayes).
            max_iter: Maximum per-sample inference iterations.
            tol: Per-sample convergence tolerance.

        Returns:
            2D array of shape `(n_samples, n_components)`.
        """
        x_csr = self._coerce_matrix_csr(x, expected_cols=self.n_features, name="x")
        if not self.is_reference:
            comp_2d = self.components.to_dense()
            out, _ = NativeMath.lda_transform(
                x_csr,
                comp_2d,
                self.doc_topic_prior,
                self.topic_word_prior,
                max_iter,
                tol,
                normalize,
                False,
                max(1, int(x_csr.n_rows)),
            )
            return out
        solver_id = self._resolve_solver(solver)
        return NativeMath.sparse_deconvolve_batch(
            x_csr,
            self._design_csr(),
            self.exposures if self.n_components > 0 else None,
            self.doc_topic_prior,
            solver_id,
            max_iter,
            tol,
            normalize,
        )

    def deconvolve(
        self,
        counts: Types.Float64Array | ArrayLike,
        *,
        solver: DirichletModel.Solver = "em",
        max_iter: int = 200,
        tol: float = 1e-7,
        min_weight: float = 0.0,
        min_llr: float = 0.0,
        bic_prune: bool = False,
    ) -> DeconvolutionResult:
        r"""Estimate single-sample component intensities and simplex proportions from 1D feature `counts`.

        Decomposes active rows and columns of the `(n_features, n_components)` design matrix $A$ into
        bipartite connected components $\{(\mathcal{R}_b, \mathcal{C}_b)\}$ in $O(\text{nnz})$ time
        and solves each independent block under exposure weights $w = \text{self.exposures}$:

        - `solver="em"`: SQUAREM-accelerated exposure-normalized Poisson/Multinomial
          [EM](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) with
          optional block-local `min_weight` and greedy backward `min_llr` or
          [BIC](https://en.wikipedia.org/wiki/Bayesian_information_criterion)
          ($\frac{1}{2} \ln Y_b$) pruning of non-essential components.
        - `solver="vb"`: SQUAREM-accelerated sparse Dirichlet
          [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods)
          (using digamma $\Psi$) valid for arbitrary $\alpha > 0$ (including sparse $\alpha < 1$),
          collapsing unsupported mosaic components while returning posterior Dirichlet
          `concentrations`.

        Args:
            counts: Non-negative observed feature count vector $y$ of length `n_features`.
            solver: Inference solver to run on each connected block.
            max_iter: Maximum EM/Variational Bayes iterations per fit.
            tol: Convergence tolerance on simplex proportions or relative assigned counts.
            min_weight: Post-convergence block-local floor zeroing negligible non-essential components.
            min_llr: Minimum log-likelihood (or
                [ELBO](https://en.wikipedia.org/wiki/Evidence_lower_bound)) drop required to
                retain a non-essential component.
            bic_prune: When `True`, enforce a block-local $\Delta\text{BIC}$ penalty floor
                $\max(\text{min\_llr},\; \tfrac{1}{2} \ln Y_b)$ per active component.

        Returns:
            Immutable [`DeconvolutionResult`][baclib.math.decomposition.DeconvolutionResult].

        Raises:
            ValueError: If `counts` length differs from `n_features`, `min_llr < 0.0`, or `solver`
                is unsupported.
        """
        y_arr = np.ascontiguousarray(counts, dtype=np.float64).ravel()
        if len(y_arr) != self.n_features:
            raise ValueError(
                f"deconvolve counts length ({len(y_arr)}) must match model.n_features ({self.n_features})."
            )
        if min_llr < 0.0:
            raise ValueError(f"deconvolve min_llr must be >= 0.0, got {min_llr}.")
        solver_id = self._resolve_solver(solver)
        return NativeMath.sparse_deconvolve_1d(
            self._design_csr(),
            y_arr,
            self.exposures if self.n_components > 0 else None,
            self.doc_topic_prior,
            solver_id,
            max_iter,
            tol,
            min_weight,
            min_llr,
            bic_prune,
            DeconvolutionResult,
        )

    def elbo(
        self,
        x: CSRMatrix | ArrayLike,
        *,
        total_samples: int | None = None,
        max_iter: int = 100,
        tol: float = 1e-3,
    ) -> float:
        r"""Evaluate the variational [Evidence lower bound](https://en.wikipedia.org/wiki/Evidence_lower_bound) (ELBO) on sample count matrix `x`.

        Args:
            x: `(n_samples, n_features)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] or 1D/2D array.
            total_samples: Optional corpus scale $D$ scaling the topic-prior KL term in LDA mode
                (uses `x.n_rows` when `None`).
            max_iter: Maximum per-sample variational E-step iterations.
            tol: Per-sample convergence tolerance.

        Returns:
            Scalar variational ELBO.
        """
        x_csr = self._coerce_matrix_csr(x, expected_cols=self.n_features, name="x")
        if x_csr.n_rows == 0 or self.n_components == 0 or self.n_features == 0:
            return 0.0
        if not self.is_reference:
            comp_2d = self.components.to_dense()
            eff_total = int(x_csr.n_rows) if total_samples is None else max(int(total_samples), int(x_csr.n_rows))
            _, bound = NativeMath.lda_transform(
                x_csr,
                comp_2d,
                self.doc_topic_prior,
                self.topic_word_prior,
                max_iter,
                tol,
                False,
                True,
                eff_total,
            )
            return bound
        total_bound = 0.0
        row_buf = np.zeros(self.n_features, dtype=np.float64)
        indptr, indices, values = x_csr.indptr, x_csr.indices, x_csr.values
        for row_idx in range(x_csr.n_rows):
            s, e = int(indptr[row_idx]), int(indptr[row_idx + 1])
            cols = indices[s:e]
            row_buf[cols] = values[s:e]
            total_bound += self.deconvolve(row_buf, solver="vb", max_iter=max_iter, tol=tol).log_likelihood
            row_buf[cols] = 0.0
        return total_bound

    def perplexity(
        self,
        x: CSRMatrix | ArrayLike,
        *,
        total_samples: int | None = None,
        max_iter: int = 100,
        tol: float = 1e-3,
    ) -> float:
        r"""Evaluate held-out or training perplexity $\exp(-\text{ELBO}(x) / \sum_{s,f} x_{sf})$.

        Lower perplexity indicates a tighter generative fit to the observed feature counts.

        Args:
            x: `(n_samples, n_features)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] or 1D/2D array.
            total_samples: Optional corpus scale $D$ forwarded to [`elbo`][baclib.math.decomposition.DirichletModel.elbo].
            max_iter: Maximum per-sample variational E-step iterations.
            tol: Per-sample convergence tolerance.

        Returns:
            Scalar perplexity (0.0 when total observed count is zero).
        """
        x_csr = self._coerce_matrix_csr(x, expected_cols=self.n_features, name="x")
        total_cnt = float(x_csr.values.sum()) if len(x_csr.values) > 0 else 0.0
        if total_cnt <= 0.0:
            return 0.0
        bound = self.elbo(x_csr, total_samples=total_samples, max_iter=max_iter, tol=tol)
        return math.exp(-bound / total_cnt)


# 3. Unsupervised & Streaming Latent Dirichlet Allocation Engine -------------------------------------------------------
class LatentDirichletAllocation(Struct, kw_only=True):
    r"""Immutable [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) [Latent Dirichlet allocation](https://en.wikipedia.org/wiki/Latent_Dirichlet_allocation) estimator (Hoffman, Bach, & Blei, 2010).

    Models each sample $s \in [0, S)$ as a Dirichlet mixture $\theta_s \sim \text{Dir}(\alpha)$ over
    $K$ latent component-feature distributions $\beta_k \sim \text{Dir}(\eta)$, maximizing the
    variational [ELBO](https://en.wikipedia.org/wiki/Evidence_lower_bound) in parallel across
    [Rayon](https://github.com/rayon-rs/rayon) threads with
    [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) inner loops.

    Unlike mutable [scikit-learn](https://scikit-learn.org/) estimators,
    `LatentDirichletAllocation` is an immutable `Struct`:
    [`fit`][baclib.math.decomposition.LatentDirichletAllocation.fit],
    [`partial_fit`][baclib.math.decomposition.LatentDirichletAllocation.partial_fit], and
    [`fit_stream`][baclib.math.decomposition.LatentDirichletAllocation.fit_stream] return new
    `.bacz`-serializable [`DirichletModel`][baclib.math.decomposition.DirichletModel] snapshots.

    Attributes:
        n_components: Number of latent topics/components $K \ge 1$.
        doc_topic_prior: Symmetric Dirichlet sample-component prior $\alpha > 0$
            ($1 / K$ when `None`).
        topic_word_prior: Symmetric Dirichlet component-feature prior $\eta > 0$
            ($1 / K$ when `None`).
        learning_method: Full-corpus batch updates (`"batch"`) or shuffled mini-batch updates
            with Robbins-Monro step decay $\rho_u = (\tau_0 + u)^{-\kappa}$ (`"online"`).
        learning_decay: Online step decay exponent $\kappa \in (0.5, 1.0]$.
        learning_offset: Online step offset $\tau_0 > 0$ downweighting early mini-batches.
        max_iter: Maximum outer epochs in `fit`.
        max_doc_update_iter: Maximum inner variational iterations per sample.
        batch_size: Mini-batch sample count for `learning_method="online"`.
        mean_change_tol: Inner per-sample $\gamma$ convergence tolerance.
        perp_tol: Early-stopping perplexity delta threshold when `evaluate_every > 0`.
        evaluate_every: Epoch cadence for ELBO/perplexity evaluation during `fit` (0 evaluates
            once at completion).
        total_samples: Corpus size scale $D$ used by `partial_fit` and `fit_stream`.
        seed: Deterministic 64-bit SplitMix64/xorshift64* PRNG seed.

    References:
        - Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet Allocation.
          *Journal of Machine Learning Research*, 3, 993-1022.
        - Hoffman, M. D., Bach, F. R., & Blei, D. M. (2010). Online learning for Latent Dirichlet
          Allocation. *Advances in Neural Information Processing Systems*, 23.
    """

    type LearningMethod = Literal["batch", "online"]
    _METHOD_OPCODES: ClassVar[dict[str, int]] = {"batch": 0, "online": 1}

    n_components: int = 10
    doc_topic_prior: float | None = None
    topic_word_prior: float | None = None
    learning_method: LatentDirichletAllocation.LearningMethod = "batch"
    learning_decay: float = 0.7
    learning_offset: float = 10.0
    max_iter: int = 10
    max_doc_update_iter: int = 100
    batch_size: int = 128
    mean_change_tol: float = 1e-3
    perp_tol: float = 1e-1
    evaluate_every: int = 0
    total_samples: int = 1_000_000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_components < 1:
            raise ValueError(f"LatentDirichletAllocation.n_components must be >= 1, got {self.n_components}.")
        if self.learning_method not in self._METHOD_OPCODES:
            raise ValueError(
                f"Unsupported learning_method: {self.learning_method!r}. Expected one of {tuple(self._METHOD_OPCODES)}."
            )
        if not (0.5 < self.learning_decay <= 1.0):
            raise ValueError(f"learning_decay must lie in (0.5, 1.0], got {self.learning_decay}.")
        if not math.isfinite(self.learning_offset) or self.learning_offset <= 0.0:
            raise ValueError(f"learning_offset must be finite and > 0.0, got {self.learning_offset}.")
        if self.max_iter < 1 or self.max_doc_update_iter < 1 or self.batch_size < 1 or self.total_samples < 1:
            raise ValueError("max_iter, max_doc_update_iter, batch_size, and total_samples must all be >= 1.")
        if self.doc_topic_prior is not None and (
            not math.isfinite(self.doc_topic_prior) or self.doc_topic_prior <= 0.0
        ):
            raise ValueError(f"doc_topic_prior must be finite and > 0.0, got {self.doc_topic_prior}.")
        if self.topic_word_prior is not None and (
            not math.isfinite(self.topic_word_prior) or self.topic_word_prior <= 0.0
        ):
            raise ValueError(f"topic_word_prior must be finite and > 0.0, got {self.topic_word_prior}.")

    @property
    def effective_doc_topic_prior(self) -> float:
        r"""Resolved $\alpha$ concentration (`doc_topic_prior` or `1.0 / n_components`)."""
        return (1.0 / float(self.n_components)) if self.doc_topic_prior is None else float(self.doc_topic_prior)

    @property
    def effective_topic_word_prior(self) -> float:
        r"""Resolved $\eta$ concentration (`topic_word_prior` or `1.0 / n_components`)."""
        return (1.0 / float(self.n_components)) if self.topic_word_prior is None else float(self.topic_word_prior)

    def fit(self, x: CSRMatrix | ArrayLike) -> DirichletModel:
        """Fit a [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) [LDA](https://en.wikipedia.org/wiki/Latent_Dirichlet_allocation) [`DirichletModel`][baclib.math.decomposition.DirichletModel] on count matrix `x`.

        Args:
            x: `(n_samples, n_features)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] or 2D non-negative
                count array.

        Returns:
            Immutable fitted [`DirichletModel`][baclib.math.decomposition.DirichletModel].
        """
        x_csr = DirichletModel._coerce_matrix_csr(x, name="x")
        alpha = self.effective_doc_topic_prior
        eta = self.effective_topic_word_prior
        comp_2d, n_iter, n_batch_iter, bound = NativeMath.lda_fit(
            x_csr,
            self.n_components,
            alpha,
            eta,
            self._METHOD_OPCODES[self.learning_method],
            self.learning_decay,
            self.learning_offset,
            self.max_iter,
            self.max_doc_update_iter,
            self.batch_size,
            self.mean_change_tol,
            self.perp_tol,
            self.evaluate_every,
            self.seed,
        )
        return DirichletModel(
            components=CSRMatrix.from_dense(comp_2d),
            exposures=np.ones(self.n_components, dtype=np.float64),
            doc_topic_prior=alpha,
            topic_word_prior=eta,
            bound=bound,
            n_iter=n_iter,
            n_batch_iter=n_batch_iter,
        )

    def partial_fit(
        self,
        x: CSRMatrix | ArrayLike,
        model: DirichletModel | None = None,
    ) -> DirichletModel:
        r"""Advance an online [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) [`DirichletModel`][baclib.math.decomposition.DirichletModel] by one mini-batch.

        Initializes a new $\text{Gamma}(100, 0.01)$ topic matrix from `self.seed` when
        `model is None`, or applies Robbins-Monro step $\rho_u = (\tau_0 + u)^{-\kappa}$ to
        `model.components` at `u = model.n_batch_iter` without mutating `model`.

        Args:
            x: `(batch_samples, n_features)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] or 2D array.
            model: Optional prior [`DirichletModel`][baclib.math.decomposition.DirichletModel] from
                an earlier `partial_fit` call.

        Returns:
            New immutable [`DirichletModel`][baclib.math.decomposition.DirichletModel] with updated
            `components`, `bound`, `n_iter`, and incremented `n_batch_iter`.
        """
        expected_cols = None if model is None else model.n_features
        x_csr = DirichletModel._coerce_matrix_csr(x, expected_cols=expected_cols, name="x")
        alpha = self.effective_doc_topic_prior
        eta = self.effective_topic_word_prior
        if model is not None:
            if model.n_components != self.n_components:
                raise ValueError(
                    f"partial_fit model.n_components ({model.n_components}) must match self.n_components ({self.n_components})."
                )
            init_comp: Types.Float64Array[int, int] | None = model.components.to_dense()
            step_idx = model.n_batch_iter
            prev_iter = model.n_iter
        else:
            init_comp = None
            step_idx = 0
            prev_iter = 0
        updated_2d, next_batch_iter, bound = NativeMath.lda_partial_fit(
            x_csr,
            init_comp,
            self.n_components,
            alpha,
            eta,
            self.learning_decay,
            self.learning_offset,
            self.max_doc_update_iter,
            self.mean_change_tol,
            self.total_samples,
            step_idx,
            self.seed,
        )
        return DirichletModel(
            components=CSRMatrix.from_dense(updated_2d),
            exposures=np.ones(self.n_components, dtype=np.float64),
            doc_topic_prior=alpha,
            topic_word_prior=eta,
            bound=bound,
            n_iter=prev_iter + (1 if x_csr.n_rows > 0 else 0),
            n_batch_iter=next_batch_iter,
        )

    def fit_stream(
        self,
        batches: Iterable[CSRMatrix | ArrayLike],
        *,
        model: DirichletModel | None = None,
    ) -> DirichletModel:
        """Stream online [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) updates across an iterable of sample chunks.

        Args:
            batches: Iterable yielding `(batch_samples, n_features)` count matrices.
            model: Optional starting [`DirichletModel`][baclib.math.decomposition.DirichletModel].

        Returns:
            Final updated [`DirichletModel`][baclib.math.decomposition.DirichletModel].

        Raises:
            ValueError: If `batches` is empty and `model is None`.
        """
        cur = model
        for chunk in batches:
            cur = self.partial_fit(chunk, cur)
        if cur is None:
            raise ValueError("fit_stream received an empty iterable with model=None.")
        return cur

    def fit_transform(
        self,
        x: CSRMatrix | ArrayLike,
        *,
        normalize: bool = True,
    ) -> tuple[DirichletModel, Types.Float64Array[int, int]]:
        r"""Fit a [`DirichletModel`][baclib.math.decomposition.DirichletModel] on `x` and return `(model, model(x))`.

        Args:
            x: `(n_samples, n_features)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix] or 2D count array.
            normalize: Forwarded to [`DirichletModel.__call__`][baclib.math.decomposition.DirichletModel.__call__].

        Returns:
            Two-tuple `(fitted_model, sample_topic_matrix)` of shape `(n_samples, n_components)`.
        """
        x_csr = DirichletModel._coerce_matrix_csr(x, name="x")
        model = self.fit(x_csr)
        transformed = model(x_csr, normalize=normalize, max_iter=self.max_doc_update_iter, tol=self.mean_change_tol)
        return model, transformed
