r"""Typed zero-copy Rust `SIMD` wrappers (`NativeSparse`) for `CSRMatrix` and GraphBLAS `Semiring` algebra."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, BlCsrResult, BlCsrView, Native
from baclib.types import Types


class BlDeconvolveStats(ctypes.Structure):
    r"""C-ABI scalar summary returned by `bl_csr_em_deconvolve`."""

    _fields_ = (
        ("iters", ctypes.c_size_t),
        ("n_active", ctypes.c_size_t),
        ("log_likelihood", ctypes.c_double),
    )


@final
class NativeSparse:
    r"""Static namespace wrapping `baclib-core` CSR structural transforms and monomorphized `Semiring` kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeSparse is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, f64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_int32, ctypes.c_double
        p_csr = ctypes.POINTER(BlCsrResult)
        p_buf = ctypes.POINTER(BlBuf)
        return (
            ("bl_csr_has_entry", [BlCsrView, sz, i32], u8),
            ("bl_csr_from_coo", [sz, sz, vp, vp, vp, sz, u8, u8, p_csr], None),
            ("bl_csr_transpose", [BlCsrView, p_csr], None),
            ("bl_csr_row_sums", [BlCsrView, vp], None),
            ("bl_csr_row_maxs", [BlCsrView, vp], None),
            ("bl_csr_diagonal", [BlCsrView, vp], None),
            ("bl_csr_with_diagonal", [BlCsrView, vp, sz, p_csr], None),
            ("bl_csr_normalize_rows", [BlCsrView, vp], None),
            ("bl_csr_scale", [BlCsrView, u8, vp, u8, vp, p_csr], None),
            ("bl_csr_normalize_similarity", [BlCsrView, vp, vp, i32, f64, sz, u8, p_csr], None),
            ("bl_csr_row_pair_overlaps", [BlCsrView, vp, vp, sz, u8, vp], None),
            ("bl_csr_ewise_add", [BlCsrView, BlCsrView, f64, f64, p_csr], None),
            ("bl_csr_ewise_mul", [BlCsrView, BlCsrView, p_csr], None),
            ("bl_csr_prune", [BlCsrView, f64, sz, u8, p_csr], None),
            ("bl_csr_coarsen_f64", [BlCsrView, sz, vp, p_csr], None),
            ("bl_csr_connected_components", [BlCsrView, f64, vp], sz),
            ("bl_maxplus_dag_longest_path", [BlCsrView, vp, sz, i32, i32, p_buf, vp], None),
            ("bl_semiring_spmv", [i32, BlCsrView, vp, vp, u8, u8, vp], None),
            ("bl_semiring_spmm", [i32, BlCsrView, sz, vp, vp], None),
            ("bl_semiring_spgemm", [i32, BlCsrView, BlCsrView, u8, BlCsrView, u8, f64, sz, u8, p_csr], None),
            (
                "bl_csr_em_deconvolve",
                [BlCsrView, vp, vp, f64, sz, f64, f64, f64, u8, vp, vp, vp, vp],
                BlDeconvolveStats,
            ),
            ("bl_csr_max_weight_matching", [BlCsrView, u8, p_buf, p_buf], f64),
            ("bl_csr_bmat", [sz, sz, vp, p_csr], None),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @staticmethod
    def _take_csr_struct(res: BlCsrResult, out_cls: type[Any]) -> Any:
        return Native.take_struct(res, out_cls, n_rows=int(res.n_rows), n_cols=int(res.n_cols))

    # CSRMatrix Operations ---------------------------------------------------------------------------------------------
    @classmethod
    def csr_has_entry(cls, csr: Any, row: int, col: int) -> bool:
        return bool(cls._lib().bl_csr_has_entry(Native.csr_view(csr), int(row), int(col)))

    @classmethod
    def csr_from_coo(
        cls,
        n_rows: int,
        n_cols: int,
        rows: Types.Int32Array,
        cols: Types.Int32Array,
        values: Types.Float64Array,
        sum_duplicates: bool,
        drop_diagonal: bool,
        out_cls: type[Any],
    ) -> Any:
        res = BlCsrResult()
        cls._lib().bl_csr_from_coo(
            max(0, int(n_rows)),
            max(0, int(n_cols)),
            Native.ptr(rows),
            Native.ptr(cols),
            Native.ptr(values),
            len(rows),
            int(sum_duplicates),
            int(drop_diagonal),
            ctypes.byref(res),
        )
        return cls._take_csr_struct(res, out_cls)

    @classmethod
    def csr_transpose(cls, csr: Any) -> Any:
        res = BlCsrResult()
        cls._lib().bl_csr_transpose(Native.csr_view(csr), ctypes.byref(res))
        return cls._take_csr_struct(res, type(csr))

    @classmethod
    def csr_coarsen_f64(cls, csr: Any, n_groups: int, row_labels: Types.Int32Array) -> Any:
        labels_c = np.ascontiguousarray(row_labels, dtype=np.int32)
        res = BlCsrResult()
        cls._lib().bl_csr_coarsen_f64(
            Native.csr_view(csr),
            int(n_groups),
            Native.ptr(labels_c),
            ctypes.byref(res),
        )
        return cls._take_csr_struct(res, type(csr))

    @classmethod
    def csr_row_sums(cls, csr: Any) -> Types.Float64Array:
        if csr.n_rows <= 0:
            return Types.EMPTY_F64
        out = np.zeros(csr.n_rows, dtype=np.float64)
        cls._lib().bl_csr_row_sums(Native.csr_view(csr), Native.ptr(out))
        return out

    @classmethod
    def csr_row_maxs(cls, csr: Any) -> Types.Float64Array:
        if csr.n_rows <= 0:
            return Types.EMPTY_F64
        out = np.zeros(csr.n_rows, dtype=np.float64)
        cls._lib().bl_csr_row_maxs(Native.csr_view(csr), Native.ptr(out))
        return out

    @classmethod
    def csr_diagonal(cls, csr: Any) -> Types.Float64Array:
        d = min(csr.n_rows, csr.n_cols)
        if d <= 0:
            return Types.EMPTY_F64
        out = np.zeros(d, dtype=np.float64)
        cls._lib().bl_csr_diagonal(Native.csr_view(csr), Native.ptr(out))
        return out

    @classmethod
    def csr_with_diagonal(cls, csr: Any, diag: Types.Float64Array) -> Any:
        dc = np.ascontiguousarray(diag, dtype=np.float64)
        res = BlCsrResult()
        cls._lib().bl_csr_with_diagonal(Native.csr_view(csr), Native.ptr(dc), len(dc), ctypes.byref(res))
        return cls._take_csr_struct(res, type(csr))

    @classmethod
    def csr_normalize_rows(cls, csr: Any) -> Any:
        if len(csr.values) == 0:
            vals = Types.EMPTY_F64
        else:
            vals = np.zeros(len(csr.values), dtype=np.float64)
            if csr.n_rows > 0:
                cls._lib().bl_csr_normalize_rows(Native.csr_view(csr), Native.ptr(vals))
            vals.flags.writeable = False
        return type(csr)._from_native(
            n_rows=csr.n_rows,
            n_cols=csr.n_cols,
            indptr=csr.indptr,
            indices=csr.indices,
            values=vals,
        )

    @classmethod
    def csr_scale(
        cls,
        csr: Any,
        row_scales: Types.Float64Array | None,
        col_scales: Types.Float64Array | None,
    ) -> Any:
        has_r = row_scales is not None
        has_c = col_scales is not None
        rs_c = np.ascontiguousarray(row_scales, dtype=np.float64) if has_r else Types.EMPTY_F64
        cs_c = np.ascontiguousarray(col_scales, dtype=np.float64) if has_c else Types.EMPTY_F64
        res = BlCsrResult()
        cls._lib().bl_csr_scale(
            Native.csr_view(csr),
            int(has_r),
            Native.ptr(rs_c) if has_r else 0,
            int(has_c),
            Native.ptr(cs_c) if has_c else 0,
            ctypes.byref(res),
        )
        return cls._take_csr_struct(res, type(csr))

    @classmethod
    def csr_normalize_similarity(
        cls,
        csr: Any,
        row_norms: Types.Float64Array,
        col_norms: Types.Float64Array,
        metric_id: int,
        threshold: float,
        max_keep: int,
        drop_diagonal: bool,
    ) -> Any:
        rn_c = np.ascontiguousarray(row_norms, dtype=np.float64)
        cn_c = np.ascontiguousarray(col_norms, dtype=np.float64)
        res = BlCsrResult()
        cls._lib().bl_csr_normalize_similarity(
            Native.csr_view(csr),
            Native.ptr(rn_c),
            Native.ptr(cn_c),
            int(metric_id),
            float(threshold),
            max(0, int(max_keep)),
            int(drop_diagonal),
            ctypes.byref(res),
        )
        return cls._take_csr_struct(res, type(csr))

    @classmethod
    def csr_row_pair_overlaps(
        cls,
        csr: Any,
        rows_a: Types.Int32Array,
        rows_b: Types.Int32Array,
        weighted: bool,
    ) -> Types.Float64Array:
        n = len(rows_a)
        if n == 0:
            return Types.EMPTY_F64
        ra_c = np.ascontiguousarray(rows_a, dtype=np.int32)
        rb_c = np.ascontiguousarray(rows_b, dtype=np.int32)
        out = np.zeros(n, dtype=np.float64)
        cls._lib().bl_csr_row_pair_overlaps(
            Native.csr_view(csr),
            Native.ptr(ra_c),
            Native.ptr(rb_c),
            n,
            int(weighted),
            Native.ptr(out),
        )
        return out

    @classmethod
    def csr_ewise_add(cls, a: Any, b: Any, alpha: float, beta: float) -> Any:
        res = BlCsrResult()
        cls._lib().bl_csr_ewise_add(
            Native.csr_view(a),
            Native.csr_view(b),
            float(alpha),
            float(beta),
            ctypes.byref(res),
        )
        return cls._take_csr_struct(res, type(a))

    @classmethod
    def csr_ewise_mul(cls, a: Any, b: Any) -> Any:
        res = BlCsrResult()
        cls._lib().bl_csr_ewise_mul(Native.csr_view(a), Native.csr_view(b), ctypes.byref(res))
        return cls._take_csr_struct(res, type(a))

    @classmethod
    def csr_prune(cls, csr: Any, threshold: float, max_keep: int, drop_diagonal: bool) -> Any:
        res = BlCsrResult()
        cls._lib().bl_csr_prune(
            Native.csr_view(csr),
            float(threshold),
            max(0, int(max_keep)),
            int(drop_diagonal),
            ctypes.byref(res),
        )
        return cls._take_csr_struct(res, type(csr))

    @classmethod
    def csr_connected_components(cls, csr: Any, min_weight: float) -> tuple[Types.Int32Array, int]:
        if csr.n_rows <= 0:
            return Types.EMPTY_I32, 0
        labels = np.empty(csr.n_rows, dtype=np.int32)
        n_cc = int(cls._lib().bl_csr_connected_components(Native.csr_view(csr), float(min_weight), Native.ptr(labels)))
        return labels, n_cc

    @classmethod
    def maxplus_dag_longest_path(
        cls,
        dag: Any,
        node_weights: Types.Float64Array,
        source: int,
        sink: int,
    ) -> tuple[Types.Int32Array, float]:
        nw = np.ascontiguousarray(node_weights, dtype=np.float64)
        path_buf = BlBuf()
        best = ctypes.c_double(-np.inf)
        cls._lib().bl_maxplus_dag_longest_path(
            Native.csr_view(dag),
            Native.ptr(nw),
            len(nw),
            int(source),
            int(sink),
            ctypes.byref(path_buf),
            ctypes.byref(best),
        )
        return Native.take_array(path_buf, np.int32), float(best.value)

    # Semiring Operations ----------------------------------------------------------------------------------------------
    @classmethod
    def semiring_spmv(
        cls,
        op_id: int,
        a: Any,
        x: Types.Float64Array,
        mask: Types.BoolArray,
        use_mask: bool,
        complement_mask: bool,
        out: Types.Float64Array,
    ) -> Types.Float64Array:
        if a.n_rows > 0:
            cls._lib().bl_semiring_spmv(
                int(op_id),
                Native.csr_view(a),
                Native.ptr(x),
                Native.ptr(mask),
                int(use_mask),
                int(complement_mask),
                Native.ptr(out),
            )
        return out

    @classmethod
    def semiring_spmm(
        cls,
        op_id: int,
        zero: float,
        a: Any,
        b: Types.Float64Array[int, int],
    ) -> Types.Float64Array[int, int]:
        bc = np.ascontiguousarray(b, dtype=np.float64)
        d = bc.shape[1]
        out = np.full((a.n_rows, d), float(zero), dtype=np.float64)
        if a.n_rows > 0 and d > 0 and len(a.values) > 0:
            cls._lib().bl_semiring_spmm(int(op_id), Native.csr_view(a), d, Native.ptr(bc), Native.ptr(out))
        return out

    @classmethod
    def semiring_spgemm(
        cls,
        op_id: int,
        a: Any,
        b: Any,
        mask: Any | None = None,
        complement_mask: bool = False,
        threshold: float = 0.0,
        max_keep: int = 0,
        drop_diagonal: bool = False,
    ) -> Any:
        res = BlCsrResult()
        cls._lib().bl_semiring_spgemm(
            int(op_id),
            Native.csr_view(a),
            Native.csr_view(b),
            int(mask is not None),
            Native.csr_view(mask),
            int(complement_mask),
            float(threshold),
            max(0, int(max_keep)),
            int(drop_diagonal),
            ctypes.byref(res),
        )
        return cls._take_csr_struct(res, type(a))

    @classmethod
    def csr_em_deconvolve(
        cls,
        csr: Any,
        counts: Types.Float64Array,
        col_weights: Types.Float64Array | None,
        prior: float,
        max_iter: int,
        tol: float,
        min_weight: float,
        min_llr: float,
        bic_prune: bool,
        out_cls: type[Any],
    ) -> Any:
        out_pi = np.zeros(csr.n_cols, dtype=np.float64)
        out_cnt = np.zeros(csr.n_cols, dtype=np.float64)
        out_uniq = np.zeros(csr.n_cols, dtype=np.float64)
        out_excl = np.zeros(csr.n_cols, dtype=np.float64)
        if csr.n_rows == 0 or csr.n_cols == 0:
            return out_cls(
                proportions=out_pi,
                assigned_counts=out_cnt,
                unique_counts=out_uniq,
                exclusive_counts=out_excl,
                log_likelihood=0.0,
                n_active=0,
                iters=0,
            )
        yc = np.ascontiguousarray(counts, dtype=np.float64)
        wc = np.ascontiguousarray(col_weights, dtype=np.float64) if col_weights is not None else None
        wc_ptr = Native.ptr(wc) if wc is not None else 0
        st = cls._lib().bl_csr_em_deconvolve(
            Native.csr_view(csr),
            Native.ptr(yc),
            wc_ptr,
            float(prior),
            max(1, int(max_iter)),
            float(tol),
            float(min_weight),
            float(min_llr),
            int(bool(bic_prune)),
            Native.ptr(out_pi),
            Native.ptr(out_cnt),
            Native.ptr(out_uniq),
            Native.ptr(out_excl),
        )
        return out_cls(
            proportions=out_pi,
            assigned_counts=out_cnt,
            unique_counts=out_uniq,
            exclusive_counts=out_excl,
            log_likelihood=float(st.log_likelihood),
            n_active=int(st.n_active),
            iters=int(st.iters),
        )

    @classmethod
    def csr_max_weight_matching(
        cls,
        csr: Any,
        max_cardinality: bool,
    ) -> tuple[Types.Int32Array, Types.Int32Array, float]:
        if csr.n_rows <= 0 or csr.n_cols <= 0 or len(csr.values) == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, 0.0
        out_r, out_c = BlBuf(), BlBuf()
        total_w = float(
            cls._lib().bl_csr_max_weight_matching(
                Native.csr_view(csr),
                int(max_cardinality),
                ctypes.byref(out_r),
                ctypes.byref(out_c),
            )
        )
        return Native.take_array(out_r, np.int32), Native.take_array(out_c, np.int32), total_w

    @classmethod
    def csr_bmat(
        cls,
        block_rows: int,
        block_cols: int,
        flat_blocks: list[Any],
        out_cls: type[Any],
    ) -> Any:
        n_blocks = int(block_rows) * int(block_cols)
        views = (BlCsrView * n_blocks)(*(Native.csr_view(b) for b in flat_blocks))
        res = BlCsrResult()
        cls._lib().bl_csr_bmat(int(block_rows), int(block_cols), ctypes.byref(views), ctypes.byref(res))
        return cls._take_csr_struct(res, out_cls)
