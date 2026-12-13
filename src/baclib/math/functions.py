r"""Stateless mathematical kernel namespaces (`PRNG`, `Metrics`) backed by `baclib_simd`."""

from typing import Any, ClassVar, Literal, Never, final

import numpy as np
from numpy.typing import ArrayLike

from baclib.hashing import HasherBase, SplitMix64
from baclib.native.math import NativeMath
from baclib.types import Types


@final
class PRNG:
    r"""Stateless `xorshift64*` pseudo-random seed sanitization and array shuffling namespace."""

    DEFAULT_SEED: ClassVar[np.uint64] = SplitMix64.GOLDEN_GAMMA

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("PRNG is a static namespace class and cannot be instantiated.")

    @staticmethod
    def seed_u64(seed: int) -> np.uint64:
        r"""Sanitize a signed Python `seed` integer into a non-zero `np.uint64` PRNG state."""
        val = int(seed) & HasherBase.MASK64
        return np.uint64(val) if val != 0 else PRNG.DEFAULT_SEED

    @staticmethod
    def shuffle_i32(arr: Types.Int32Array, state: np.uint64) -> np.uint64:
        r"""In-place Fisher-Yates shuffle of a 1D `int32` array `arr` using `xorshift64*`, returning `new_state`."""
        return NativeMath.prng_shuffle_i32(arr, state)


@final
class Metrics:
    r"""Stateless Rust-backed pairwise distances, exact hypothesis tests (`Fisher`, `Welch`, `binomial_llr`), FDR, and rank concordance."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("Metrics is a static namespace class and cannot be instantiated.")

    @staticmethod
    def compact_labels(labels: Types.Int32Array) -> tuple[Types.Int32Array, int]:
        r"""Remap arbitrary non-negative integer labels in `labels` to contiguous `[0 .. k - 1]` in $O(N)$ time."""
        return NativeMath.compact_labels(labels)

    @staticmethod
    def normalize_symmetric_gram(k_mat: Types.Float64Array[int, int]) -> Types.Float64Array[int, int]:
        r"""Cosine-normalize a symmetric positive semi-definite Gram matrix $K_{ij} / \sqrt{K_{ii} K_{jj}}$."""
        return NativeMath.normalize_symmetric_gram(k_mat)

    @staticmethod
    def normalize_cross_gram(
        k_xy: Types.Float64Array[int, int],
        diag_x: Types.Float64Array,
        diag_y: Types.Float64Array,
    ) -> Types.Float64Array[int, int]:
        r"""Cosine-normalize a rectangular cross-Gram matrix $K_{ij} / \sqrt{K_{xx,i} K_{yy,j}}$."""
        return NativeMath.normalize_cross_gram(k_xy, diag_x, diag_y)

    @staticmethod
    def gram_to_hilbert_distance(
        k_xy: Types.Float64Array[int, int],
        diag_x: Types.Float64Array,
        diag_y: Types.Float64Array,
    ) -> Types.Float64Array[int, int]:
        r"""Convert a Gram matrix and self-kernel diagonals into RKHS metric distance $\sqrt{\max(0, K_{xx} + K_{yy} - 2K_{xy})}$."""
        return NativeMath.gram_to_hilbert_distance(k_xy, diag_x, diag_y)

    @staticmethod
    def l1_distance_symmetric(x: Types.Float64Array[int, int]) -> Types.Float64Array[int, int]:
        r"""Compute all-pairs $L_1$ distance matrix over `(n, d)` feature rows in parallel."""
        return NativeMath.l1_distance_symmetric(x)

    @staticmethod
    def l1_distance_cross(
        x: Types.Float64Array[int, int],
        y: Types.Float64Array[int, int],
    ) -> Types.Float64Array[int, int]:
        r"""Compute cross-batch $L_1$ distance matrix `(len(x), len(y))` in parallel."""
        return NativeMath.l1_distance_cross(x, y)

    @staticmethod
    def sorted_multiset_dot(a: Types.UInt64Array, b: Types.UInt64Array) -> float:
        r"""Compute exact histogram inner product $\langle \phi(A), \phi(B) \rangle$ over sorted 64-bit feature arrays in $O(|a| + |b|)$."""
        return NativeMath.sorted_multiset_dot(a, b)

    @staticmethod
    def exact_rank_1d(x: Types.Float64Array) -> Types.Float64Array:
        r"""Compute exact tie-averaged 1-based ascending ranks $r(\mathbf{x}) \in [1, N]$ in $O(N \log N)$ time."""
        return NativeMath.exact_rank_1d(x)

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
