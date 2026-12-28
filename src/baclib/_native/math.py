r"""Typed zero-copy Rust `SIMD` wrappers (`NativeMath`) for `baclib.math.resampling` and `baclib.math.decomposition`."""

import ctypes
from typing import Any, final

import numpy as np

from baclib._native.loader import BlBuf, BlCsrView, Native, _NativeNamespace
from baclib.types import Types


class BlDeconvolveStats(ctypes.Structure):
    r"""C-ABI scalar summary returned by `bl_sparse_deconvolve_1d`."""

    _fields_ = (
        ("iters", ctypes.c_size_t),
        ("n_active", ctypes.c_size_t),
        ("log_likelihood", ctypes.c_double),
    )


@final
class NativeMath(_NativeNamespace):
    r"""Static namespace wrapping `baclib-core` resampling and sparse Bayesian mixture deconvolution kernels."""

    @classmethod
    def _specs(cls) -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, u64, f64 = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.c_double,
        )
        p_buf = ctypes.POINTER(BlBuf)
        return (
            ("bl_resample_indices", [sz, sz, u8, u64, vp], None),
            ("bl_resample_ragged", [vp, vp, sz, f64, i32, u8, u64, p_buf, p_buf], None),
            (
                "bl_sparse_deconvolve_1d",
                [BlCsrView, vp, vp, f64, u8, sz, f64, f64, f64, u8, vp, vp, vp, vp, vp, vp],
                BlDeconvolveStats,
            ),
        )

    # Mixture Deconvolution --------------------------------------------------------------------------------------------
    @classmethod
    def sparse_deconvolve_1d(
        cls,
        design_csr: Any,
        counts: Types.Float64Array,
        exposures: Types.Float64Array | None,
        prior: float,
        solver: int,
        max_iter: int,
        tol: float,
        min_weight: float,
        min_llr: float,
        bic_prune: bool,
        out_cls: type[Any],
    ) -> Any:
        n_cols = int(design_csr.n_cols)
        out_pi = np.zeros(n_cols, dtype=np.float64)
        out_rates = np.zeros(n_cols, dtype=np.float64)
        out_conc = np.full(n_cols, max(0.0, float(prior)), dtype=np.float64)
        out_cnt = np.zeros(n_cols, dtype=np.float64)
        out_uniq = np.zeros(n_cols, dtype=np.float64)
        out_excl = np.zeros(n_cols, dtype=np.float64)
        if design_csr.n_rows == 0 or n_cols == 0:
            return out_cls(
                proportions=out_pi,
                rates=out_rates,
                concentrations=out_conc,
                assigned_counts=out_cnt,
                unique_counts=out_uniq,
                exclusive_counts=out_excl,
                log_likelihood=0.0,
                n_active=0,
                iters=0,
            )
        yc = np.ascontiguousarray(counts, dtype=np.float64)
        ec = np.ascontiguousarray(exposures, dtype=np.float64) if exposures is not None else None
        st = cls._lib().bl_sparse_deconvolve_1d(
            Native.csr_view(design_csr),
            Native.ptr(yc),
            Native.ptr(ec) if ec is not None else 0,
            float(prior),
            int(solver) & 0xFF,
            max(1, int(max_iter)),
            float(tol),
            float(min_weight),
            float(min_llr),
            int(bool(bic_prune)),
            Native.ptr(out_pi),
            Native.ptr(out_rates),
            Native.ptr(out_conc),
            Native.ptr(out_cnt),
            Native.ptr(out_uniq),
            Native.ptr(out_excl),
        )
        return out_cls(
            proportions=out_pi,
            rates=out_rates,
            concentrations=out_conc,
            assigned_counts=out_cnt,
            unique_counts=out_uniq,
            exclusive_counts=out_excl,
            log_likelihood=float(st.log_likelihood),
            n_active=int(st.n_active),
            iters=int(st.iters),
        )

    # Resampling Kernels -----------------------------------------------------------------------------------------------
    @classmethod
    def resample_indices(
        cls,
        n_items: int,
        sample_len: int,
        with_replacement: bool,
        seed: int,
    ) -> Types.Int64Array:
        n = max(0, int(n_items))
        k = max(0, int(sample_len)) if with_replacement else min(n, max(0, int(sample_len)))
        if n == 0 or k == 0:
            return Types.EMPTY_I64
        out = np.empty(k, dtype=np.int64)
        cls._lib().bl_resample_indices(
            n,
            k,
            int(bool(with_replacement)),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            Native.ptr(out),
        )
        return out

    @classmethod
    def resample_ragged(
        cls,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        fraction: float,
        drop_count: int,
        mode: int,
        seed: int,
    ) -> tuple[Types.Int64Array, Types.Int32Array]:
        o_c = np.ascontiguousarray(offsets, dtype=np.int32).ravel()
        l_c = np.ascontiguousarray(lengths, dtype=np.int32).ravel()
        n = len(o_c)
        if n == 0:
            return Types.EMPTY_I64, Types.EMPTY_I32
        out_g, out_l = BlBuf(), BlBuf()
        cls._lib().bl_resample_ragged(
            Native.ptr(o_c),
            Native.ptr(l_c),
            n,
            float(fraction),
            int(drop_count),
            int(mode) & 0xFF,
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            ctypes.byref(out_g),
            ctypes.byref(out_l),
        )
        return Native.take_array(out_g, np.int64), Native.take_array(out_l, np.int32)
