r"""Typed zero-copy Rust `SIMD` wrappers (`NativeMath`) for `baclib.math.functions` (`PRNG`, `Metrics`)."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.native.loader import Native
from baclib.types import Types


@final
class NativeMath:
    r"""Static namespace wrapping `baclib_simd` PRNG and Metrics kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeMath is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, u64, f64 = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.c_uint64,
            ctypes.c_double,
        )
        return (
            ("bl_prng_shuffle_i32", [vp, sz, u64], u64),
            ("bl_compact_labels", [vp, sz, vp], sz),
            ("bl_normalize_symmetric_gram", [vp, sz, vp], None),
            ("bl_normalize_cross_gram", [vp, sz, sz, vp, vp, vp], None),
            ("bl_gram_to_hilbert_distance", [vp, sz, sz, vp, vp, vp], None),
            ("bl_l1_distance_symmetric", [vp, sz, sz, vp], None),
            ("bl_l1_distance_cross", [vp, sz, vp, sz, sz, vp], None),
            ("bl_sorted_multiset_dot", [vp, sz, vp, sz], f64),
            ("bl_exact_rank_1d", [vp, sz, vp], None),
            ("bl_binomial_llr_batch", [vp, vp, vp, sz, vp, vp], None),
            ("bl_fisher_exact_2x2_batch", [vp, vp, vp, vp, sz, vp, vp], None),
            ("bl_welch_zscore_batch", [vp, vp, vp, vp, vp, vp, sz, vp], None),
            ("bl_fdr_adjust_1d", [vp, sz, u8, vp], None),
            ("bl_fdr_adjust_batch", [vp, sz, sz, u8, vp], None),
            ("bl_spearman_rho_1d", [vp, vp, sz], f64),
            ("bl_kendall_tau_b_1d", [vp, vp, sz], f64),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @classmethod
    def prng_shuffle_i32(cls, arr: Types.Int32Array, state: np.uint64) -> np.uint64:
        return np.uint64(cls._lib().bl_prng_shuffle_i32(Native.ptr(arr), len(arr), int(state)))

    @classmethod
    def compact_labels(cls, labels: Types.Int32Array) -> tuple[Types.Int32Array, int]:
        arr = np.ascontiguousarray(labels, dtype=np.int32)
        n = len(arr)
        if n == 0:
            return Types.EMPTY_I32, 0
        out = np.empty(n, dtype=np.int32)
        k = int(cls._lib().bl_compact_labels(Native.ptr(arr), n, Native.ptr(out)))
        return out, k

    @classmethod
    def normalize_symmetric_gram(cls, k_mat: Types.Float64Array[int, int]) -> Types.Float64Array[int, int]:
        kc = np.ascontiguousarray(k_mat, dtype=np.float64)
        n = kc.shape[0]
        out = np.zeros((n, n), dtype=np.float64)
        if n > 0:
            cls._lib().bl_normalize_symmetric_gram(Native.ptr(kc), n, Native.ptr(out))
        return out

    @classmethod
    def normalize_cross_gram(
        cls, k_xy: Types.Float64Array[int, int], diag_x: Types.Float64Array, diag_y: Types.Float64Array
    ) -> Types.Float64Array[int, int]:
        kc = np.ascontiguousarray(k_xy, dtype=np.float64)
        dx = np.ascontiguousarray(diag_x, dtype=np.float64)
        dy = np.ascontiguousarray(diag_y, dtype=np.float64)
        nx, ny = kc.shape
        out = np.zeros((nx, ny), dtype=np.float64)
        if nx > 0 and ny > 0:
            cls._lib().bl_normalize_cross_gram(Native.ptr(kc), nx, ny, Native.ptr(dx), Native.ptr(dy), Native.ptr(out))
        return out

    @classmethod
    def gram_to_hilbert_distance(
        cls, k_xy: Types.Float64Array[int, int], diag_x: Types.Float64Array, diag_y: Types.Float64Array
    ) -> Types.Float64Array[int, int]:
        kc = np.ascontiguousarray(k_xy, dtype=np.float64)
        dx = np.ascontiguousarray(diag_x, dtype=np.float64)
        dy = np.ascontiguousarray(diag_y, dtype=np.float64)
        nx, ny = kc.shape
        out = np.zeros((nx, ny), dtype=np.float64)
        if nx > 0 and ny > 0:
            cls._lib().bl_gram_to_hilbert_distance(
                Native.ptr(kc), nx, ny, Native.ptr(dx), Native.ptr(dy), Native.ptr(out)
            )
        return out

    @classmethod
    def l1_distance_symmetric(cls, x: Types.Float64Array[int, int]) -> Types.Float64Array[int, int]:
        xc = np.ascontiguousarray(x, dtype=np.float64)
        n, d = xc.shape
        out = np.zeros((n, n), dtype=np.float64)
        if n > 1 and d > 0:
            cls._lib().bl_l1_distance_symmetric(Native.ptr(xc), n, d, Native.ptr(out))
        return out

    @classmethod
    def l1_distance_cross(
        cls, x: Types.Float64Array[int, int], y: Types.Float64Array[int, int]
    ) -> Types.Float64Array[int, int]:
        xc = np.ascontiguousarray(x, dtype=np.float64)
        yc = np.ascontiguousarray(y, dtype=np.float64)
        nx, d = xc.shape
        ny = yc.shape[0]
        out = np.zeros((nx, ny), dtype=np.float64)
        if nx > 0 and ny > 0 and d > 0:
            cls._lib().bl_l1_distance_cross(Native.ptr(xc), nx, Native.ptr(yc), ny, d, Native.ptr(out))
        return out

    @classmethod
    def sorted_multiset_dot(cls, a: Types.UInt64Array, b: Types.UInt64Array) -> float:
        ac = np.ascontiguousarray(a, dtype=np.uint64)
        bc = np.ascontiguousarray(b, dtype=np.uint64)
        return float(cls._lib().bl_sorted_multiset_dot(Native.ptr(ac), len(ac), Native.ptr(bc), len(bc)))

    @classmethod
    def exact_rank_1d(cls, x: Types.Float64Array) -> Types.Float64Array:
        xc = np.ascontiguousarray(x, dtype=np.float64)
        out = np.empty(len(xc), dtype=np.float64)
        if len(xc) > 0:
            cls._lib().bl_exact_rank_1d(Native.ptr(xc), len(xc), Native.ptr(out))
        return out

    @classmethod
    def binomial_llr_batch(
        cls,
        k: Types.Float64Array,
        n: Types.Float64Array,
        error_rate: Types.Float64Array,
    ) -> tuple[Types.Float64Array, Types.Float64Array]:
        kc = np.ascontiguousarray(k, dtype=np.float64).ravel()
        nc = np.ascontiguousarray(n, dtype=np.float64).ravel()
        ec = np.ascontiguousarray(error_rate, dtype=np.float64).ravel()
        m = len(kc)
        if len(nc) != m or len(ec) != m:
            raise ValueError(f"binomial_llr lengths ({m}, {len(nc)}, {len(ec)}) must match.")
        llr = np.zeros(m, dtype=np.float64)
        qual = np.zeros(m, dtype=np.float64)
        if m > 0:
            cls._lib().bl_binomial_llr_batch(
                Native.ptr(kc), Native.ptr(nc), Native.ptr(ec), m, Native.ptr(llr), Native.ptr(qual)
            )
        return llr, qual

    @classmethod
    def fisher_exact_2x2_batch(
        cls,
        a: Types.UInt32Array,
        b: Types.UInt32Array,
        c: Types.UInt32Array,
        d: Types.UInt32Array,
    ) -> tuple[Types.Float64Array, Types.Float64Array]:
        ac = np.ascontiguousarray(a, dtype=np.uint32).ravel()
        bc = np.ascontiguousarray(b, dtype=np.uint32).ravel()
        cc = np.ascontiguousarray(c, dtype=np.uint32).ravel()
        dc = np.ascontiguousarray(d, dtype=np.uint32).ravel()
        m = len(ac)
        if len(bc) != m or len(cc) != m or len(dc) != m:
            raise ValueError(f"fisher_exact_2x2 lengths ({m}, {len(bc)}, {len(cc)}, {len(dc)}) must match.")
        pval = np.ones(m, dtype=np.float64)
        phred = np.zeros(m, dtype=np.float64)
        if m > 0:
            cls._lib().bl_fisher_exact_2x2_batch(
                Native.ptr(ac),
                Native.ptr(bc),
                Native.ptr(cc),
                Native.ptr(dc),
                m,
                Native.ptr(pval),
                Native.ptr(phred),
            )
        return pval, phred

    @classmethod
    def welch_zscore_batch(
        cls,
        sum_a: Types.Float64Array,
        sq_a: Types.Float64Array,
        n_a: Types.Float64Array,
        sum_b: Types.Float64Array,
        sq_b: Types.Float64Array,
        n_b: Types.Float64Array,
    ) -> Types.Float64Array:
        sa = np.ascontiguousarray(sum_a, dtype=np.float64).ravel()
        qa = np.ascontiguousarray(sq_a, dtype=np.float64).ravel()
        na = np.ascontiguousarray(n_a, dtype=np.float64).ravel()
        sb = np.ascontiguousarray(sum_b, dtype=np.float64).ravel()
        qb = np.ascontiguousarray(sq_b, dtype=np.float64).ravel()
        nb = np.ascontiguousarray(n_b, dtype=np.float64).ravel()
        m = len(sa)
        if any(len(arr) != m for arr in (qa, na, sb, qb, nb)):
            raise ValueError("welch_zscore moment arrays must all have identical 1D length.")
        out = np.zeros(m, dtype=np.float64)
        if m > 0:
            cls._lib().bl_welch_zscore_batch(
                Native.ptr(sa),
                Native.ptr(qa),
                Native.ptr(na),
                Native.ptr(sb),
                Native.ptr(qb),
                Native.ptr(nb),
                m,
                Native.ptr(out),
            )
        return out

    @classmethod
    def fdr_adjust_1d(cls, ps: Types.Float64Array, by_correction: bool = False) -> Types.Float64Array:
        pc = np.ascontiguousarray(ps, dtype=np.float64).ravel()
        n = len(pc)
        out = np.empty(n, dtype=np.float64)
        if n > 0:
            cls._lib().bl_fdr_adjust_1d(Native.ptr(pc), n, int(by_correction), Native.ptr(out))
        return out

    @classmethod
    def fdr_adjust_batch(
        cls,
        arr_2d: Types.Float64Array[int, int],
        method: int = 0,
    ) -> Types.Float64Array[int, int]:
        ac = np.ascontiguousarray(arr_2d, dtype=np.float64)
        n_rows, m = ac.shape
        out = np.empty((n_rows, m), dtype=np.float64)
        if n_rows > 0 and m > 0:
            cls._lib().bl_fdr_adjust_batch(Native.ptr(ac), n_rows, m, int(method) & 0xFF, Native.ptr(out))
        return out

    @classmethod
    def spearman_rho_1d(cls, a: Types.Float64Array, b: Types.Float64Array) -> float:
        ac = np.ascontiguousarray(a, dtype=np.float64).ravel()
        bc = np.ascontiguousarray(b, dtype=np.float64).ravel()
        if len(ac) != len(bc):
            raise ValueError(f"spearman_rho lengths ({len(ac)}, {len(bc)}) must match.")
        return float(cls._lib().bl_spearman_rho_1d(Native.ptr(ac), Native.ptr(bc), len(ac)))

    @classmethod
    def kendall_tau_b_1d(cls, a: Types.Float64Array, b: Types.Float64Array) -> float:
        ac = np.ascontiguousarray(a, dtype=np.float64).ravel()
        bc = np.ascontiguousarray(b, dtype=np.float64).ravel()
        if len(ac) != len(bc):
            raise ValueError(f"kendall_tau lengths ({len(ac)}, {len(bc)}) must match.")
        return float(cls._lib().bl_kendall_tau_b_1d(Native.ptr(ac), Native.ptr(bc), len(ac)))
