r"""Stateless mathematical kernel namespace (`Metrics`) backed by `baclib-core`."""

from typing import Any, Literal, Never, final

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.math import NativeMath
from baclib.types import Types


@final
class Metrics:
    r"""Stateless Rust-backed exact hypothesis tests (`Fisher`, `Welch`, `binomial_llr`), FDR, and rank concordance."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("Metrics is a static namespace class and cannot be instantiated.")

    @staticmethod
    def binomial_llr(
        k: Types.Float64Array | ArrayLike,
        n: Types.Float64Array | ArrayLike,
        error_rate: Types.Float64Array | ArrayLike,
    ) -> tuple[Types.Float64Array, Types.Float64Array]:
        r"""Compute continuous allele-frequency Binomial Log-Likelihood Ratio `(llr_nats, phred_qual)` against `error_rate`."""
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
        r"""Compute exact two-sided $2 \times 2$ Fisher hypergeometric `(p_values, phred_scores)` in parallel."""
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
        r"""Compute signed two-sample Welch $Z$-statistics from sufficient moments `(sum, sum_sq, n)`."""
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
        r"""Adjust $p$-values in `[0, 1]` along `axis` to control False Discovery Rate via `"bh"` or `"by"`."""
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
        r"""Compute tie-adjusted Spearman rank correlation $\rho \in [-1, 1]$ between 1D arrays `a` and `b`."""
        return NativeMath.spearman_rho_1d(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))

    @staticmethod
    def kendall_tau(a: Types.Float64Array | ArrayLike, b: Types.Float64Array | ArrayLike) -> float:
        r"""Compute tie-adjusted Kendall rank correlation $\tau_b \in [-1, 1]$ in $O(N \log N)$ via Knight's merge-sort."""
        return NativeMath.kendall_tau_b_1d(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
