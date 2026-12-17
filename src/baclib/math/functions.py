r"""Stateless Rust-backed hypothesis testing, FDR control, and rank concordance (`Metrics`).

This module provides vectorized, zero-dependency statistical primitives executed in
parallel across Rayon worker threads in `baclib-core`. All entrypoints live on the
non-instantiable [`Metrics`][baclib.math.functions.Metrics] namespace and accept
arbitrary broadcastable NumPy arrays or Python sequences.

In bacterial genomics, these kernels power high-throughput association and quality-control
workflows without pulling in heavy scientific stacks:

- **Pangenome GWAS & accessory-gene enrichment**: [`Metrics.fisher_exact_2x2`][baclib.math.functions.Metrics.fisher_exact_2x2]
  evaluates exact two-sided $2 \times 2$ hypergeometric tests across tens of thousands of
  ortholog groups (e.g., testing `wzy` or `cirA` presence across isolate phenotypes).
- **Variant & allele-frequency calling**: [`Metrics.binomial_llr`][baclib.math.functions.Metrics.binomial_llr]
  scores alternate-allele support against sequencing error rates on both nat and Phred scales.
- **Quantitative locus comparisons**: [`Metrics.welch_zscore`][baclib.math.functions.Metrics.welch_zscore]
  compares continuous summary moments (such as read depth, expression, or GC content)
  between two cohorts without materializing raw per-sample observations.
- **Multiple-testing correction**: [`Metrics.false_discovery_control`][baclib.math.functions.Metrics.false_discovery_control]
  computes Benjamini–Hochberg (`"bh"`) and Benjamini–Yekutieli (`"by"`) adjusted
  $q$-values in $O(m \log m)$ time per hypothesis row.
- **Rank concordance**: [`Metrics.spearman_rho`][baclib.math.functions.Metrics.spearman_rho]
  and [`Metrics.kendall_tau`][baclib.math.functions.Metrics.kendall_tau] evaluate
  tie-adjusted monotonic association ($\rho$ and $\tau_b$) in $O(N \log N)$ time.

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
    r"""Stateless Rust-backed namespace for exact hypothesis tests, FDR control, and rank correlation.

    All methods are `@staticmethod`s that coerce inputs to contiguous `float64` or
    `uint32` NumPy arrays, apply standard NumPy broadcasting where supported, and
    dispatch directly to parallel `baclib-core` kernels. `Metrics` cannot be instantiated.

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
        r"""Compute one-sided Binomial log-likelihood ratios and Phred quality scores.

        Tests whether observed alternate support $k$ out of total depth $n$ significantly
        exceeds a baseline sequencing error rate $\varepsilon$. Used in bacterial variant
        calling and heteroplasmy/mixed-strain detection to separate genuine minor alleles
        from base-calling noise.

        With $e = \operatorname{clip}(\varepsilon, 10^{-15}, 1 - 10^{-15})$,
        $k' = \min(k, n)$, and empirical frequency $\hat{p} = k' / n$:

        $$\operatorname{LLR}(k, n; \varepsilon) = \begin{cases} 0 & \text{if } n \le 0,\; k \le 0,\; \text{or } \hat{p} \le e, \\ k' \ln\!\left(\dfrac{\hat{p}}{e}\right) + (n - k') \ln\!\left(\dfrac{1 - \hat{p}}{1 - e}\right) & \text{otherwise.} \end{cases}$$

        The Phred-scaled quality score is $Q = \frac{10}{\ln 10}\,\operatorname{LLR}$.
        Runs in $O(M)$ time across $M$ broadcast elements in parallel.

        Args:
            k: Observed success or alternate-allele counts (broadcastable to `float64`).
            n: Total trial or read-depth counts (broadcastable to `float64`).
            error_rate: Null per-observation error probability $\varepsilon \in (0, 1)$
                (broadcastable to `float64`).

        Returns:
            Tuple `(llr_nats, phred_qual)` of `float64` arrays matching the common
            broadcast shape of `(k, n, error_rate)`.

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
        r"""Compute exact two-sided $2 \times 2$ Fisher hypergeometric $p$-values and Phred scores.

        Evaluates exact contingency-table association for pangenome GWAS, gene-presence
        enrichment (e.g., testing an accessory locus such as `wzy` or `K02847` across two
        isolate groups), and strand-bias filtering.

        Given fixed row sums $r_1 = a + b$, $r_2 = c + d$, column sum $c_1 = a + c$, and
        total $N = r_1 + r_2$, sums all hypergeometric table probabilities no larger than
        the observed table probability:

        $$p = \sum_{\substack{x \in [x_{\min}, x_{\max}] \\ P(X = x) \le P(X = a)}} \frac{\binom{r_1}{x}\binom{r_2}{c_1 - x}}{\binom{N}{c_1}}, \qquad Q = -10 \log_{10}(\operatorname{clip}(p, 10^{-300}, 1)).$$

        The kernel expands outward from the hypergeometric mode using an exact log-ratio
        recurrence in $O(\min(r_1, r_2, c_1, N - c_1))$ time per table, parallelized across
        broadcast entries via Rayon.

        Args:
            a: Top-left cell counts (row 1, col 1; broadcastable to `uint32`).
            b: Top-right cell counts (row 1, col 2; broadcastable to `uint32`).
            c: Bottom-left cell counts (row 2, col 1; broadcastable to `uint32`).
            d: Bottom-right cell counts (row 2, col 2; broadcastable to `uint32`).

        Returns:
            Tuple `(p_values, phred_scores)` of `float64` arrays matching the broadcast
            shape of `(a, b, c, d)`, with $p \in [10^{-300}, 1]$ and $Q \ge 0$.

        References:
            Fisher, R. A. (1922). On the interpretation of $\chi^2$ from contingency
            tables, and the calculation of P. *Journal of the Royal Statistical Society*,
            85(1), 87–94.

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
        r"""Compute signed two-sample Welch $Z$-statistics from sufficient moments.

        Tests mean differences between two unequal-variance cohorts using only streaming
        sufficient statistics $(\sum x_i, \sum x_i^2, n)$ per group, useful for comparing
        read coverage, base quality, or continuous traits across pangenome clusters
        without storing raw sample vectors.

        With sample means $\hat{\mu}_g = \text{sum}_g / n_g$ and unbiased variances
        $s_g^2 = \max(0,\, \text{sq}_g - n_g \hat{\mu}_g^2) / (n_g - 1)$ (borrowing the
        other group's variance when $n_g = 1$):

        $$Z = \frac{\hat{\mu}_a - \hat{\mu}_b}{\sqrt{\dfrac{s_a^2}{n_a} + \dfrac{s_b^2}{n_b} + 10^{-4}}}.$$

        Returns `0.0` whenever $n_a < 1$, $n_b < 1$, or $n_a + n_b < 3$. Runs in $O(M)$
        time across $M$ broadcast comparisons in parallel.

        Args:
            sum_a: Sum of observations $\sum x_i$ for group A.
            sq_a: Sum of squared observations $\sum x_i^2$ for group A.
            n_a: Sample size $n_a$ for group A.
            sum_b: Sum of observations $\sum y_j$ for group B.
            sq_b: Sum of squared observations $\sum y_j^2$ for group B.
            n_b: Sample size $n_b$ for group B.

        Returns:
            `float64` array of signed Welch $Z$-statistics matching the common broadcast
            shape of all six inputs.

        References:
            Welch, B. L. (1947). The generalization of "Student's" problem when several
            different population variances are involved. *Biometrika*, 34(1–2), 28–35.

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
        r"""Adjust $p$-values along `axis` to control the False Discovery Rate (FDR).

        Converts raw hypothesis-test $p$-values into monotone adjusted $q$-values for
        genome-wide screens across accessory genes, k-mers, or regulatory motifs. Supports
        Benjamini–Hochberg (`"bh"`, valid under independence or positive regression
        dependence) and Benjamini–Yekutieli (`"by"`, valid under arbitrary dependence such
        as strong bacterial linkage disequilibrium).

        For $m$ sorted $p$-values $p_{(1)} \le \dots \le p_{(m)}$ along `axis`:

        $$q_{(i)} = \min_{j \ge i} \min\!\left(1,\; \frac{m \, c(m)}{j}\, p_{(j)}\right), \qquad c(m) = \begin{cases} 1 & \text{if method} = \text{``bh''}, \\ \sum_{k=1}^{m} \dfrac{1}{k} & \text{if method} = \text{``by''.} \end{cases}$$

        Runs in $O(R \, m \log m)$ time across $R$ independent slices parallelized in Rust.

        Args:
            ps: Finite $p$-values in $[0, 1]$ of arbitrary dimensionality.
            method: Step-up FDR procedure: `"bh"` (Benjamini–Hochberg) or `"by"`
                (Benjamini–Yekutieli).
            axis: Axis along which adjustment is applied independently, or `None` to
                adjust all flattened elements jointly.

        Returns:
            `float64` array of FDR-adjusted $q$-values in $[0, 1]$ with the same shape as
            `ps` (or flattened 1D when `axis=None` and `ps.ndim > 0`).

        Raises:
            ValueError: If `method` is not `"bh"` or `"by"`, or if `ps` contains `NaN` or
                values outside $[0, 1]$.

        References:
            Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a
            practical and powerful approach to multiple testing. *Journal of the Royal
            Statistical Society: Series B*, 57(1), 289–300.

            Benjamini, Y., & Yekutieli, D. (2001). The control of the false discovery rate
            in multiple testing under dependency. *Annals of Statistics*, 29(4),
            1165–1188.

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
        r"""Compute tie-adjusted Spearman rank correlation $\rho \in [-1, 1]$ between two 1D arrays.

        Measures monotonic agreement between two paired numeric series, for example,
        comparing k-mer sketch distances against core-genome patristic distances or
        ranking locus effect sizes across pipelines.

        Assigns exact average midranks $r_a, r_b$ (grouping values within $10^{-15}$ as
        ties) and computes the Pearson correlation of the ranked vectors:

        $$\rho = \frac{\sum_{i=1}^{N} (r_{a,i} - \bar{r})(r_{b,i} - \bar{r})}{\sqrt{\sum_{i=1}^{N}(r_{a,i} - \bar{r})^2 \sum_{i=1}^{N}(r_{b,i} - \bar{r})^2}}, \qquad \bar{r} = \frac{N + 1}{2}.$$

        Runs in $O(N \log N)$ time where $N = \min(|a|, |b|)$. Returns `nan` when $N < 2$,
        either input contains `NaN`, or either vector has zero variance.

        Args:
            a: First 1D numeric sequence.
            b: Second 1D numeric sequence.

        Returns:
            Tie-adjusted Spearman rank correlation coefficient $\rho \in [-1, 1]$, or
            `nan` if undefined.

        References:
            Spearman, C. (1904). The proof and measurement of association between two
            things. *American Journal of Psychology*, 15(1), 72–101.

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
        r"""Compute tie-adjusted Kendall rank correlation $\tau_b \in [-1, 1]$ in $O(N \log N)$ time.

        Quantifies pairwise ordinal concordance between two paired numeric vectors using
        Knight's merge-sort inversion-counting algorithm, making exact rank correlation
        practical on large genomic vectors where quadratic $O(N^2)$ enumeration is
        prohibitive.

        Let $n_0 = \binom{N}{2}$ be the total number of index pairs, $n_1$ the number of
        pairs tied in $a$, $n_2$ the number of pairs tied in $b$, $n_3$ the number of
        joint ties, and $s$ the number of inversions in $b$ after lexicographically
        sorting by $(a, b)$:

        $$\tau_b = \frac{n_c - n_d}{\sqrt{(n_0 - n_1)(n_0 - n_2)}} = \frac{n_0 + n_3 - n_1 - n_2 - 2s}{\sqrt{(n_0 - n_1)(n_0 - n_2)}}.$$

        Runs in $O(N \log N)$ time and $O(N)$ space where $N = \min(|a|, |b|)$. Returns
        `nan` when $N < 2$, either input contains `NaN`, or all pairs are tied in either
        vector.

        Args:
            a: First 1D numeric sequence.
            b: Second 1D numeric sequence.

        Returns:
            Tie-adjusted Kendall rank correlation coefficient $\tau_b \in [-1, 1]$, or
            `nan` if undefined.

        References:
            Kendall, M. G. (1945). The treatment of ties in ranking problems.
            *Biometrika*, 33(3), 239–251.

            Knight, W. R. (1966). A computer method for calculating Kendall's tau with
            ungrouped data. *Journal of the American Statistical Association*, 61(314),
            436–439.

        Examples:
            ```python
            import numpy as np
            from baclib.math.functions import Metrics

            tau = Metrics.kendall_tau([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0])
            assert np.isclose(tau, -1.0)
            ```
        """
        return NativeMath.kendall_tau_b_1d(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
