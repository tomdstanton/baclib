r"""Stateless Rust-backed hypothesis testing, FDR control, and rank concordance (`Metrics`).

Provides vectorized statistical primitives executed in parallel across
[Rayon](https://github.com/rayon-rs/rayon) worker threads in
[Rust](https://www.rust-lang.org/). All entrypoints live on the static
[`Metrics`][baclib.math.functions.Metrics] namespace and accept broadcastable
[NumPy](https://numpy.org/) arrays or Python sequences:

- **Pangenome GWAS and accessory-gene enrichment**:
  [`Metrics.fisher_exact_2x2`][baclib.math.functions.Metrics.fisher_exact_2x2] evaluates
  two-sided $2 \times 2$ [Fisher's exact test](https://en.wikipedia.org/wiki/Fisher%27s_exact_test)
  across ortholog groups (such as wzy or cirA presence across isolate phenotypes).
- **Variant and allele-frequency calling**:
  [`Metrics.binomial_llr`][baclib.math.functions.Metrics.binomial_llr] scores
  alternate-allele support against sequencing error rates on nat and
  [Phred quality score](https://en.wikipedia.org/wiki/Phred_quality_score) scales.
- **Quantitative locus comparisons**:
  [`Metrics.welch_zscore`][baclib.math.functions.Metrics.welch_zscore] computes
  [Welch's t-test](https://en.wikipedia.org/wiki/Welch%27s_t-test) statistics from
  sufficient moments (read depth, expression, or GC content) without materializing raw
  per-sample observations.
- **Multiple-testing correction**:
  [`Metrics.false_discovery_control`][baclib.math.functions.Metrics.false_discovery_control]
  computes [Benjamini-Hochberg](https://en.wikipedia.org/wiki/False_discovery_rate#Benjamini%E2%80%93Hochberg_procedure)
  (`"bh"`) and Benjamini-Yekutieli (`"by"`)
  [False discovery rate](https://en.wikipedia.org/wiki/False_discovery_rate) (FDR) adjusted
  $q$-values in $O(m \log m)$ time per hypothesis row.
- **Rank concordance**:
  [`Metrics.spearman_rho`][baclib.math.functions.Metrics.spearman_rho] and
  [`Metrics.kendall_tau`][baclib.math.functions.Metrics.kendall_tau] compute tie-adjusted
  [Spearman's rank correlation](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient)
  ($\rho$) and [Kendall rank correlation](https://en.wikipedia.org/wiki/Kendall_rank_correlation_coefficient)
  ($\tau_b$) in $O(N \log N)$ time.

Examples:
    ```python
    import numpy as np
    from baclib.math.functions import Metrics

    # Screen three accessory loci (e.g., wzy, cirA, recA) via 2x2 Fisher exact tests
    pvals, phred = Metrics.fisher_exact_2x2(
        a=[42, 18, 25],
        b=[3, 27, 20],
        c=[4, 22, 24],
        d=[41, 23, 21],
    )
    qvals = Metrics.false_discovery_control(pvals, method="bh")
    assert qvals[0] < 1e-10
    assert phred[0] > 100.0
    assert qvals[2] > 0.5
    ```
"""

from typing import Any, Literal, Never, final

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.math import NativeMath
from baclib.types import Types


@final
class Metrics:
    """Stateless [Rust](https://www.rust-lang.org/)-backed namespace for exact hypothesis tests, [FDR](https://en.wikipedia.org/wiki/False_discovery_rate) control, and rank correlation.

    All methods coerce inputs to contiguous [NumPy](https://numpy.org/) arrays, apply standard
    NumPy broadcasting where supported, and dispatch directly to parallel Rust kernels.
    `Metrics` cannot be instantiated.

    Examples:
        ```python
        import numpy as np
        from baclib.math.functions import Metrics

        llr, qual = Metrics.binomial_llr(k=[15, 0], n=[100, 100], error_rate=0.01)
        assert llr[0] > 20.0 and qual[0] > 80.0
        assert llr[1] == 0.0 and qual[1] == 0.0

        rho = Metrics.spearman_rho([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0])
        tau = Metrics.kendall_tau([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0])
        assert np.isclose(rho, 1.0) and np.isclose(tau, 1.0)
        ```
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        """Disallow instantiation of the static `Metrics` namespace."""
        raise TypeError("Metrics is a static namespace class and cannot be instantiated.")

    @staticmethod
    def binomial_llr(
        k: Types.Float64Array | ArrayLike,
        n: Types.Float64Array | ArrayLike,
        error_rate: Types.Float64Array | ArrayLike,
    ) -> tuple[Types.Float64Array, Types.Float64Array]:
        r"""Compute one-sided Binomial log-likelihood ratios and [Phred quality scores](https://en.wikipedia.org/wiki/Phred_quality_score).

        Tests whether observed alternate support $k$ out of total depth $n$ exceeds a baseline
        sequencing error rate $\varepsilon \in (0, 1)$ (clipped to $[10^{-15}, 1 - 10^{-15}]$
        with $k' = \min(k, n)$). Returns 0.0 whenever $n \le 0$, $k \le 0$, or $k' / n \le e$,
        and scales Phred quality by $Q = \frac{10}{\ln 10}\,\operatorname{LLR}$. Runs in
        $O(M)$ time across $M$ broadcast elements in parallel.

        Args:
            k: Observed success or alternate-allele counts.
            n: Total trial or read-depth counts.
            error_rate: Null per-observation error probability $\varepsilon \in (0, 1)$.

        Returns:
            Tuple `(llr_nats, phred_qual)` matching the common broadcast shape of
            `(k, n, error_rate)`.

        Examples:
            ```python
            import numpy as np
            from baclib.math.functions import Metrics

            llr, qual = Metrics.binomial_llr(k=[0, 1, 25], n=50, error_rate=0.01)
            assert llr[0] == 0.0
            assert llr[2] > llr[1] > 0.0
            assert np.allclose(qual, llr * (10.0 / np.log(10.0)))
            ```
        """
        kb, nb, eb = np.broadcast_arrays(
            np.asarray(k, dtype=np.float64),
            np.asarray(n, dtype=np.float64),
            np.asarray(error_rate, dtype=np.float64),
        )
        shape = kb.shape
        llr, qual = NativeMath.binomial_llr_batch(
            np.ascontiguousarray(kb.ravel()),
            np.ascontiguousarray(nb.ravel()),
            np.ascontiguousarray(eb.ravel()),
        )
        return llr.reshape(shape), qual.reshape(shape)

    @staticmethod
    def fisher_exact_2x2(
        a: Types.UInt32Array | ArrayLike,
        b: Types.UInt32Array | ArrayLike,
        c: Types.UInt32Array | ArrayLike,
        d: Types.UInt32Array | ArrayLike,
    ) -> tuple[Types.Float64Array, Types.Float64Array]:
        r"""Compute exact two-sided $2 \times 2$ [Fisher's exact test](https://en.wikipedia.org/wiki/Fisher%27s_exact_test) $p$-values and [Phred scores](https://en.wikipedia.org/wiki/Phred_quality_score).

        Evaluates contingency-table association (such as testing accessory loci like wzy or
        K02847 across two isolate groups, or strand-bias filtering) by summing all
        hypergeometric table probabilities no larger than the observed table probability,
        expanding outward from the mode in $O(\min(r_1, r_2, c_1, N - c_1))$ time per table
        in parallel via [Rayon](https://github.com/rayon-rs/rayon). Computes Phred scores as
        $Q = -10 \log_{10}(\operatorname{clip}(p, 10^{-300}, 1))$.

        Args:
            a: Top-left cell counts (row 1, column 1).
            b: Top-right cell counts (row 1, column 2).
            c: Bottom-left cell counts (row 2, column 1).
            d: Bottom-right cell counts (row 2, column 2).

        Returns:
            Tuple `(p_values, phred_scores)` matching the broadcast shape of `(a, b, c, d)`,
            with $p \in [10^{-300}, 1]$ and $Q \ge 0$.

        References:
            - Fisher, R. A. (1922). On the interpretation of $\chi^2$ from contingency
              tables, and the calculation of P. *Journal of the Royal Statistical Society*,
              85(1), 87-94.

        Examples:
            ```python
            import numpy as np
            from baclib.math.functions import Metrics

            p, q = Metrics.fisher_exact_2x2([10, 5], [0, 5], [0, 5], [10, 5])
            assert p[0] < 1e-4 and q[0] > 40.0
            assert np.isclose(p[1], 1.0) and np.isclose(q[1], 0.0)
            ```
        """
        ab, bb, cb, db = np.broadcast_arrays(
            np.asarray(a, dtype=np.uint32),
            np.asarray(b, dtype=np.uint32),
            np.asarray(c, dtype=np.uint32),
            np.asarray(d, dtype=np.uint32),
        )
        shape = ab.shape
        pv, ph = NativeMath.fisher_exact_2x2_batch(
            np.ascontiguousarray(ab.ravel()),
            np.ascontiguousarray(bb.ravel()),
            np.ascontiguousarray(cb.ravel()),
            np.ascontiguousarray(db.ravel()),
        )
        return pv.reshape(shape), ph.reshape(shape)

    @staticmethod
    def welch_zscore(
        sum_a: Types.Float64Array | ArrayLike,
        sq_a: Types.Float64Array | ArrayLike,
        n_a: Types.Float64Array | ArrayLike,
        sum_b: Types.Float64Array | ArrayLike,
        sq_b: Types.Float64Array | ArrayLike,
        n_b: Types.Float64Array | ArrayLike,
    ) -> Types.Float64Array:
        r"""Compute signed two-sample [Welch's t-test](https://en.wikipedia.org/wiki/Welch%27s_t-test) $Z$-statistics from sufficient moments.

        Tests mean differences between two unequal-variance cohorts using streaming sufficient
        statistics $(\sum x_i, \sum x_i^2, n)$ per group (borrowing the other group's unbiased
        variance when $n_g = 1$ and adding a $10^{-4}$ variance floor inside the denominator
        square root). Returns 0.0 whenever $n_a < 1$, $n_b < 1$, or $n_a + n_b < 3$. Runs in
        $O(M)$ time across $M$ broadcast comparisons in parallel.

        Args:
            sum_a: Sum of observations $\sum x_i$ for group A.
            sq_a: Sum of squared observations $\sum x_i^2$ for group A.
            n_a: Sample size $n_a$ for group A.
            sum_b: Sum of observations $\sum y_j$ for group B.
            sq_b: Sum of squared observations $\sum y_j^2$ for group B.
            n_b: Sample size $n_b$ for group B.

        Returns:
            Signed Welch $Z$-statistics matching the common broadcast shape of all six inputs.

        References:
            - Welch, B. L. (1947). The generalization of "Student's" problem when several
              different population variances are involved. *Biometrika*, 34(1-2), 28-35.

        Examples:
            ```python
            import numpy as np
            from baclib.math.functions import Metrics

            a = np.array([10.0, 11.0, 12.0, 13.0])
            b = np.array([2.0, 3.0, 4.0, 5.0])
            z = Metrics.welch_zscore(a.sum(), (a**2).sum(), len(a), b.sum(), (b**2).sum(), len(b))
            assert float(z) > 8.0
            ```
        """
        sa, qa, na, sb, qb, nb = np.broadcast_arrays(
            np.asarray(sum_a, dtype=np.float64),
            np.asarray(sq_a, dtype=np.float64),
            np.asarray(n_a, dtype=np.float64),
            np.asarray(sum_b, dtype=np.float64),
            np.asarray(sq_b, dtype=np.float64),
            np.asarray(n_b, dtype=np.float64),
        )
        shape = sa.shape
        z = NativeMath.welch_zscore_batch(
            np.ascontiguousarray(sa.ravel()),
            np.ascontiguousarray(qa.ravel()),
            np.ascontiguousarray(na.ravel()),
            np.ascontiguousarray(sb.ravel()),
            np.ascontiguousarray(qb.ravel()),
            np.ascontiguousarray(nb.ravel()),
        )
        return z.reshape(shape)

    @staticmethod
    def false_discovery_control(
        ps: Types.Float64Array | ArrayLike,
        method: Literal["bh", "by"] = "bh",
        *,
        axis: int | None = -1,
    ) -> Types.Float64Array:
        r"""Adjust $p$-values along `axis` to control the [False discovery rate](https://en.wikipedia.org/wiki/False_discovery_rate) (FDR).

        Converts raw $p$-values into monotone adjusted $q$-values via the
        [Benjamini-Hochberg procedure](https://en.wikipedia.org/wiki/False_discovery_rate#Benjamini%E2%80%93Hochberg_procedure)
        (`"bh"`, valid under independence or positive regression dependence) or
        Benjamini-Yekutieli (`"by"`, scaling by the harmonic number $\sum_{k=1}^{m} 1/k$
        for arbitrary dependence such as bacterial linkage disequilibrium). Runs in
        $O(R\,m \log m)$ time across $R$ slices in parallel in [Rust](https://www.rust-lang.org/).

        Args:
            ps: Finite $p$-values in $[0, 1]$ of arbitrary dimensionality.
            method: Step-up FDR adjustment procedure.
            axis: Axis along which adjustment is applied independently, or `None` to
                adjust all flattened elements jointly.

        Returns:
            FDR-adjusted $q$-values in $[0, 1]$ with the same shape as `ps` (or flattened
            1D when `axis=None` and `ps.ndim > 0`).

        Raises:
            ValueError: If `method` is unsupported, or if `ps` contains NaN or values
                outside $[0, 1]$.

        References:
            - Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a
              practical and powerful approach to multiple testing. *Journal of the Royal
              Statistical Society: Series B*, 57(1), 289-300.
            - Benjamini, Y., & Yekutieli, D. (2001). The control of the false discovery rate
              in multiple testing under dependency. *Annals of Statistics*, 29(4),
              1165-1188.

        Examples:
            ```python
            import numpy as np
            from baclib.math.functions import Metrics

            ps = np.array([0.001, 0.02, 0.04, 0.80])
            q_bh = Metrics.false_discovery_control(ps, method="bh")
            q_by = Metrics.false_discovery_control(ps, method="by")
            assert np.allclose(q_bh, [0.004, 0.04, 0.05333333, 0.8], atol=1e-6)
            assert np.all(q_by >= q_bh)
            ```
        """
        if method not in ("bh", "by"):
            raise ValueError(f"method must be 'bh' or 'by', got {method!r}.")
        arr = np.asarray(ps, dtype=np.float64)
        if np.any(np.isnan(arr) | (arr < 0.0) | (arr > 1.0)):
            raise ValueError("p-values must be finite numbers in [0.0, 1.0].")
        if arr.ndim == 0:
            return arr.copy()
        method_id = 1 if method == "by" else 0
        if axis is None:
            return NativeMath.fdr_adjust_batch(np.ascontiguousarray(arr).reshape(1, arr.size), method=method_id).ravel()
        moved = np.moveaxis(arr, int(axis), -1)
        m = moved.shape[-1]
        n_rows = int(np.prod(moved.shape[:-1], dtype=np.intp))
        adj_2d = NativeMath.fdr_adjust_batch(np.ascontiguousarray(moved).reshape(n_rows, m), method=method_id)
        return np.ascontiguousarray(np.moveaxis(adj_2d.reshape(moved.shape), -1, int(axis)))

    @staticmethod
    def spearman_rho(a: Types.Float64Array | ArrayLike, b: Types.Float64Array | ArrayLike) -> float:
        r"""Compute tie-adjusted [Spearman's rank correlation coefficient](https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient) $\rho \in [-1, 1]$ between two 1D arrays.

        Assigns average midranks (grouping values within $10^{-15}$ as ties) and computes
        the Pearson correlation of the ranked vectors in $O(N \log N)$ time where
        $N = \min(|a|, |b|)$. Returns NaN when $N < 2$, either input contains NaN, or
        either vector has zero variance.

        Args:
            a: First 1D numeric sequence.
            b: Second 1D numeric sequence.

        Returns:
            Tie-adjusted Spearman rank correlation coefficient $\rho \in [-1, 1]$, or NaN
            if undefined.

        References:
            - Spearman, C. (1904). The proof and measurement of association between two
              things. *American Journal of Psychology*, 15(1), 72-101.

        Examples:
            ```python
            import numpy as np
            from baclib.math.functions import Metrics

            rho = Metrics.spearman_rho([1.0, 2.0, 2.0, 5.0], [10.0, 20.0, 30.0, 40.0])
            assert np.isclose(rho, 0.948683298, atol=1e-6)
            ```
        """
        return NativeMath.spearman_rho_1d(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))

    @staticmethod
    def kendall_tau(a: Types.Float64Array | ArrayLike, b: Types.Float64Array | ArrayLike) -> float:
        r"""Compute tie-adjusted [Kendall rank correlation coefficient](https://en.wikipedia.org/wiki/Kendall_rank_correlation_coefficient) $\tau_b \in [-1, 1]$ in $O(N \log N)$ time.

        Evaluates pairwise ordinal concordance via Knight's merge-sort inversion-counting
        algorithm in $O(N \log N)$ time and $O(N)$ space where $N = \min(|a|, |b|)$.
        Returns NaN when $N < 2$, either input contains NaN, or all pairs are tied in
        either vector.

        Args:
            a: First 1D numeric sequence.
            b: Second 1D numeric sequence.

        Returns:
            Tie-adjusted Kendall rank correlation coefficient $\tau_b \in [-1, 1]$, or NaN
            if undefined.

        References:
            - Kendall, M. G. (1945). The treatment of ties in ranking problems.
              *Biometrika*, 33(3), 239-251.
            - Knight, W. R. (1966). A computer method for calculating Kendall's tau with
              ungrouped data. *Journal of the American Statistical Association*, 61(314),
              436-439.

        Examples:
            ```python
            import numpy as np
            from baclib.math.functions import Metrics

            tau = Metrics.kendall_tau([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])
            assert np.isclose(tau, -1.0)
            ```
        """
        return NativeMath.kendall_tau_b_1d(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
