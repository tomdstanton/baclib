r"""Typed zero-copy Rust `SIMD` wrappers (`NativeMath`) for `baclib.math.functions` and `baclib.math.decomposition`."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, BlCsrView, Native
from baclib.types import Types


class BlDeconvolveStats(ctypes.Structure):
    r"""C-ABI scalar summary returned by `bl_sparse_deconvolve_1d`."""

    _fields_ = (
        ("iters", ctypes.c_size_t),
        ("n_active", ctypes.c_size_t),
        ("log_likelihood", ctypes.c_double),
    )


class BlLdaFitStats(ctypes.Structure):
    r"""C-ABI scalar summary returned by `bl_lda_fit` and `bl_lda_partial_fit`."""

    _fields_ = (
        ("n_iter", ctypes.c_size_t),
        ("n_batch_iter", ctypes.c_size_t),
        ("bound", ctypes.c_double),
    )


@final
class NativeMath:
    r"""Static namespace wrapping `baclib-core` statistical `Metrics` and Bayesian decomposition kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeMath is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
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
            ("bl_binomial_llr_batch", [vp, vp, vp, sz, vp, vp], None),
            ("bl_fisher_exact_2x2_batch", [vp, vp, vp, vp, sz, vp, vp], None),
            ("bl_welch_zscore_batch", [vp, vp, vp, vp, vp, vp, sz, vp], None),
            ("bl_fdr_adjust_batch", [vp, sz, sz, u8, vp], None),
            ("bl_spearman_rho_1d", [vp, vp, sz], f64),
            ("bl_kendall_tau_b_1d", [vp, vp, sz], f64),
            ("bl_resample_indices", [sz, sz, u8, u64, vp], None),
            ("bl_resample_ragged", [vp, vp, sz, f64, i32, u8, u64, p_buf, p_buf], None),
            (
                "bl_lda_fit",
                [BlCsrView, sz, f64, f64, u8, f64, f64, sz, sz, sz, f64, f64, sz, u64, vp],
                BlLdaFitStats,
            ),
            (
                "bl_lda_partial_fit",
                [BlCsrView, sz, f64, f64, f64, f64, sz, f64, sz, sz, u8, u64, vp],
                BlLdaFitStats,
            ),
            (
                "bl_lda_transform",
                [BlCsrView, vp, sz, f64, f64, sz, f64, u8, u8, sz, vp],
                f64,
            ),
            (
                "bl_sparse_deconvolve_1d",
                [BlCsrView, vp, vp, f64, u8, sz, f64, f64, f64, u8, vp, vp, vp, vp, vp, vp],
                BlDeconvolveStats,
            ),
            (
                "bl_sparse_deconvolve_batch",
                [BlCsrView, BlCsrView, vp, f64, u8, sz, f64, u8, vp],
                None,
            ),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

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

    # Decomposition & Mixture Deconvolution ----------------------------------------------------------------------------
    @classmethod
    def lda_fit(
        cls,
        x_csr: Any,
        n_components: int,
        doc_topic_prior: float,
        topic_word_prior: float,
        learning_method: int,
        learning_decay: float,
        learning_offset: float,
        max_iter: int,
        max_doc_iter: int,
        batch_size: int,
        mean_change_tol: float,
        perp_tol: float,
        evaluate_every: int,
        seed: int,
    ) -> tuple[Types.Float64Array[int, int], int, int, float]:
        k = max(0, int(n_components))
        n_features = int(x_csr.n_cols)
        out = np.zeros((k, n_features), dtype=np.float64)
        if x_csr.n_rows == 0 or n_features == 0 or k == 0:
            return out, 0, 0, 0.0
        st = cls._lib().bl_lda_fit(
            Native.csr_view(x_csr),
            k,
            float(doc_topic_prior),
            float(topic_word_prior),
            int(learning_method) & 0xFF,
            float(learning_decay),
            float(learning_offset),
            max(1, int(max_iter)),
            max(1, int(max_doc_iter)),
            max(1, int(batch_size)),
            float(mean_change_tol),
            float(perp_tol),
            max(0, int(evaluate_every)),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            Native.ptr(out),
        )
        return out, int(st.n_iter), int(st.n_batch_iter), float(st.bound)

    @classmethod
    def lda_partial_fit(
        cls,
        x_csr: Any,
        components: Types.Float64Array[int, int] | None,
        n_components: int,
        doc_topic_prior: float,
        topic_word_prior: float,
        learning_decay: float,
        learning_offset: float,
        max_doc_iter: int,
        mean_change_tol: float,
        total_samples: int,
        n_batch_iter: int,
        seed: int,
    ) -> tuple[Types.Float64Array[int, int], int, float]:
        k = max(0, int(n_components))
        n_features = int(x_csr.n_cols)
        if components is None:
            buf = np.zeros((k, n_features), dtype=np.float64)
            init_flag = 1
        else:
            buf = np.array(components, dtype=np.float64, order="C", copy=True)
            init_flag = 0
        if n_features == 0 or k == 0:
            return buf, int(n_batch_iter), 0.0
        st = cls._lib().bl_lda_partial_fit(
            Native.csr_view(x_csr),
            k,
            float(doc_topic_prior),
            float(topic_word_prior),
            float(learning_decay),
            float(learning_offset),
            max(1, int(max_doc_iter)),
            float(mean_change_tol),
            max(1, int(total_samples)),
            max(0, int(n_batch_iter)),
            init_flag,
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            Native.ptr(buf),
        )
        return buf, int(st.n_batch_iter), float(st.bound)

    @classmethod
    def lda_transform(
        cls,
        x_csr: Any,
        components_2d: Types.Float64Array[int, int],
        doc_topic_prior: float,
        topic_word_prior: float,
        max_doc_iter: int,
        mean_change_tol: float,
        normalize: bool,
        compute_bound: bool,
        total_samples: int,
    ) -> tuple[Types.Float64Array[int, int], float]:
        comp_c = np.ascontiguousarray(components_2d, dtype=np.float64)
        k = int(comp_c.shape[0])
        out = np.zeros((int(x_csr.n_rows), k), dtype=np.float64)
        if x_csr.n_rows == 0 or x_csr.n_cols == 0 or k == 0:
            return out, 0.0
        bound = float(
            cls._lib().bl_lda_transform(
                Native.csr_view(x_csr),
                Native.ptr(comp_c),
                k,
                float(doc_topic_prior),
                float(topic_word_prior),
                max(1, int(max_doc_iter)),
                float(mean_change_tol),
                int(bool(normalize)),
                int(bool(compute_bound)),
                max(1, int(total_samples)),
                Native.ptr(out),
            )
        )
        return out, bound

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

    @classmethod
    def sparse_deconvolve_batch(
        cls,
        samples_csr: Any,
        design_csr: Any,
        exposures: Types.Float64Array | None,
        prior: float,
        solver: int,
        max_iter: int,
        tol: float,
        normalize: bool,
    ) -> Types.Float64Array[int, int]:
        n_samples = int(samples_csr.n_rows)
        n_cols = int(design_csr.n_cols)
        out = np.zeros((n_samples, n_cols), dtype=np.float64)
        if n_samples == 0 or samples_csr.n_cols == 0 or n_cols == 0:
            return out
        ec = np.ascontiguousarray(exposures, dtype=np.float64) if exposures is not None else None
        cls._lib().bl_sparse_deconvolve_batch(
            Native.csr_view(samples_csr),
            Native.csr_view(design_csr),
            Native.ptr(ec) if ec is not None else 0,
            float(prior),
            int(solver) & 0xFF,
            max(1, int(max_iter)),
            float(tol),
            int(bool(normalize)),
            Native.ptr(out),
        )
        return out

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
