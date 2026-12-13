r"""Typed zero-copy Rust `SIMD` wrappers (`NativeSparse`) for `CSRMatrix` and GraphBLAS `Semiring` algebra."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.native.loader import BlBuf, BlCsrResult, Native
from baclib.types import Types


@final
class NativeSparse:
    r"""Static namespace wrapping `baclib_simd` CSR structural transforms and monomorphized `Semiring` kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeSparse is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, f64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_int32, ctypes.c_double
        p_csr = ctypes.POINTER(BlCsrResult)
        p_buf = ctypes.POINTER(BlBuf)
        return (
            ("bl_csr_has_entry", [sz, vp, vp, sz, sz, i32], u8),
            ("bl_csr_from_coo", [sz, sz, vp, vp, vp, sz, u8, u8, p_csr], None),
            ("bl_csr_transpose", [sz, sz, vp, vp, vp, p_csr], None),
            ("bl_csr_row_sums", [sz, vp, vp, vp], None),
            ("bl_csr_row_maxs", [sz, vp, vp, vp], None),
            ("bl_csr_diagonal", [sz, sz, vp, vp, vp, vp], None),
            ("bl_csr_with_diagonal", [sz, sz, vp, vp, vp, vp, sz, p_csr], None),
            ("bl_csr_normalize_rows", [sz, vp, vp, vp], None),
            ("bl_csr_prune", [sz, sz, vp, vp, vp, f64, sz, u8, p_csr], None),
            ("bl_csr_coarsen_f64", [sz, sz, vp, vp, vp, vp, p_csr], None),
            ("bl_csr_connected_components", [sz, vp, vp, vp, f64, vp], sz),
            ("bl_maxplus_dag_longest_path", [sz, vp, vp, vp, vp, sz, i32, i32, p_buf, vp], None),
            ("bl_semiring_spmv", [i32, sz, sz, vp, vp, vp, vp, vp, u8, u8, vp], None),
            ("bl_semiring_spmm", [i32, sz, sz, sz, vp, vp, vp, vp, vp], None),
            ("bl_semiring_spgemm", [i32, sz, sz, vp, vp, vp, sz, vp, vp, vp, p_csr], None),
            ("bl_csr_em_deconvolve", [sz, sz, vp, vp, vp, vp, vp, u8, f64, sz, f64, f64, vp, vp], sz),
            ("bl_csr_max_weight_matching", [sz, sz, vp, vp, vp, u8, p_buf, p_buf], f64),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    # CSRMatrix Operations ---------------------------------------------------------------------------------------------
    @classmethod
    def csr_has_entry(
        cls, n_rows: int, indptr: Types.Int32Array, indices: Types.Int32Array, row: int, col: int
    ) -> bool:
        return bool(
            cls._lib().bl_csr_has_entry(
                n_rows, Native.ptr(indptr), Native.ptr(indices), len(indices), int(row), int(col)
            )
        )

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
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array]:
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
        return Native.take_csr(res)

    @classmethod
    def csr_transpose(
        cls,
        n_rows: int,
        n_cols: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        res = BlCsrResult()
        cls._lib().bl_csr_transpose(
            n_rows, n_cols, Native.ptr(indptr), Native.ptr(indices), Native.ptr(values), ctypes.byref(res)
        )
        return Native.take_csr(res)

    @classmethod
    def csr_coarsen_f64(
        cls,
        n_rows: int,
        n_groups: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
        row_labels: Types.Int32Array,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        labels_c = np.ascontiguousarray(row_labels, dtype=np.int32)
        res = BlCsrResult()
        cls._lib().bl_csr_coarsen_f64(
            int(n_rows),
            int(n_groups),
            Native.ptr(indptr),
            Native.ptr(indices),
            Native.ptr(values),
            Native.ptr(labels_c),
            ctypes.byref(res),
        )
        return Native.take_csr(res)

    @classmethod
    def csr_row_sums(cls, n_rows: int, indptr: Types.Int32Array, values: Types.Float64Array) -> Types.Float64Array:
        if n_rows <= 0:
            return Types.EMPTY_F64
        out = np.zeros(n_rows, dtype=np.float64)
        cls._lib().bl_csr_row_sums(n_rows, Native.ptr(indptr), Native.ptr(values), Native.ptr(out))
        return out

    @classmethod
    def csr_row_maxs(cls, n_rows: int, indptr: Types.Int32Array, values: Types.Float64Array) -> Types.Float64Array:
        if n_rows <= 0:
            return Types.EMPTY_F64
        out = np.zeros(n_rows, dtype=np.float64)
        cls._lib().bl_csr_row_maxs(n_rows, Native.ptr(indptr), Native.ptr(values), Native.ptr(out))
        return out

    @classmethod
    def csr_diagonal(
        cls, n_rows: int, n_cols: int, indptr: Types.Int32Array, indices: Types.Int32Array, values: Types.Float64Array
    ) -> Types.Float64Array:
        d = min(n_rows, n_cols)
        if d <= 0:
            return Types.EMPTY_F64
        out = np.zeros(d, dtype=np.float64)
        cls._lib().bl_csr_diagonal(
            n_rows, n_cols, Native.ptr(indptr), Native.ptr(indices), Native.ptr(values), Native.ptr(out)
        )
        return out

    @classmethod
    def csr_with_diagonal(
        cls,
        n_rows: int,
        n_cols: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
        diag: Types.Float64Array,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        dc = np.ascontiguousarray(diag, dtype=np.float64)
        res = BlCsrResult()
        cls._lib().bl_csr_with_diagonal(
            n_rows,
            n_cols,
            Native.ptr(indptr),
            Native.ptr(indices),
            Native.ptr(values),
            Native.ptr(dc),
            len(dc),
            ctypes.byref(res),
        )
        return Native.take_csr(res)

    @classmethod
    def csr_normalize_rows(
        cls, n_rows: int, indptr: Types.Int32Array, values: Types.Float64Array
    ) -> Types.Float64Array:
        if len(values) == 0:
            return Types.EMPTY_F64
        out = np.zeros(len(values), dtype=np.float64)
        if n_rows > 0:
            cls._lib().bl_csr_normalize_rows(n_rows, Native.ptr(indptr), Native.ptr(values), Native.ptr(out))
        return out

    @classmethod
    def csr_prune(
        cls,
        n_rows: int,
        n_cols: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
        threshold: float,
        max_keep: int,
        drop_diagonal: bool,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        res = BlCsrResult()
        cls._lib().bl_csr_prune(
            n_rows,
            n_cols,
            Native.ptr(indptr),
            Native.ptr(indices),
            Native.ptr(values),
            float(threshold),
            max(0, int(max_keep)),
            int(drop_diagonal),
            ctypes.byref(res),
        )
        return Native.take_csr(res)

    @classmethod
    def csr_connected_components(
        cls,
        n_rows: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
        min_weight: float,
    ) -> tuple[Types.Int32Array, int]:
        if n_rows <= 0:
            return Types.EMPTY_I32, 0
        labels = np.empty(n_rows, dtype=np.int32)
        n_cc = int(
            cls._lib().bl_csr_connected_components(
                n_rows,
                Native.ptr(indptr),
                Native.ptr(indices),
                Native.ptr(values),
                float(min_weight),
                Native.ptr(labels),
            )
        )
        return labels, n_cc

    @classmethod
    def maxplus_dag_longest_path(
        cls,
        n_rows: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
        node_weights: Types.Float64Array,
        source: int,
        sink: int,
    ) -> tuple[Types.Int32Array, float]:
        nw = np.ascontiguousarray(node_weights, dtype=np.float64)
        path_buf = BlBuf()
        best = ctypes.c_double(-np.inf)
        cls._lib().bl_maxplus_dag_longest_path(
            n_rows,
            Native.ptr(indptr),
            Native.ptr(indices),
            Native.ptr(values),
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
        n_rows: int,
        n_cols: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
        x: Types.Float64Array,
        mask: Types.BoolArray,
        use_mask: bool,
        complement_mask: bool,
        out: Types.Float64Array,
    ) -> Types.Float64Array:
        if n_rows > 0:
            cls._lib().bl_semiring_spmv(
                int(op_id),
                n_rows,
                n_cols,
                Native.ptr(indptr),
                Native.ptr(indices),
                Native.ptr(values),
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
        n_rows: int,
        n_cols: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
        b: Types.Float64Array[int, int],
    ) -> Types.Float64Array[int, int]:
        bc = np.ascontiguousarray(b, dtype=np.float64)
        d = bc.shape[1]
        out = np.full((n_rows, d), float(zero), dtype=np.float64)
        if n_rows > 0 and d > 0 and len(values) > 0:
            cls._lib().bl_semiring_spmm(
                int(op_id),
                n_rows,
                n_cols,
                d,
                Native.ptr(indptr),
                Native.ptr(indices),
                Native.ptr(values),
                Native.ptr(bc),
                Native.ptr(out),
            )
        return out

    @classmethod
    def semiring_spgemm(
        cls,
        op_id: int,
        a_rows: int,
        b_cols: int,
        a_ip: Types.Int32Array,
        a_ix: Types.Int32Array,
        a_vl: Types.Float64Array,
        b_rows: int,
        b_ip: Types.Int32Array,
        b_ix: Types.Int32Array,
        b_vl: Types.Float64Array,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        res = BlCsrResult()
        cls._lib().bl_semiring_spgemm(
            int(op_id),
            a_rows,
            b_cols,
            Native.ptr(a_ip),
            Native.ptr(a_ix),
            Native.ptr(a_vl),
            b_rows,
            Native.ptr(b_ip),
            Native.ptr(b_ix),
            Native.ptr(b_vl),
            ctypes.byref(res),
        )
        return Native.take_csr(res)

    @classmethod
    def csr_em_deconvolve(
        cls,
        n_rows: int,
        n_cols: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
        counts: Types.Float64Array,
        col_weights: Types.Float64Array | None,
        prior: float,
        max_iter: int,
        tol: float,
        min_weight: float,
    ) -> tuple[Types.Float64Array, Types.Float64Array, int]:
        yc = np.ascontiguousarray(counts, dtype=np.float64)
        has_w = col_weights is not None
        wc = np.ascontiguousarray(col_weights, dtype=np.float64) if has_w else Types.EMPTY_F64
        out_pi = np.zeros(n_cols, dtype=np.float64)
        out_cnt = np.zeros(n_cols, dtype=np.float64)
        if n_rows == 0 or n_cols == 0:
            return out_pi, out_cnt, 0
        iters = int(
            cls._lib().bl_csr_em_deconvolve(
                int(n_rows),
                int(n_cols),
                Native.ptr(indptr),
                Native.ptr(indices),
                Native.ptr(values),
                Native.ptr(yc),
                Native.ptr(wc) if has_w else 0,
                int(has_w),
                float(prior),
                max(1, int(max_iter)),
                float(tol),
                float(min_weight),
                Native.ptr(out_pi),
                Native.ptr(out_cnt),
            )
        )
        return out_pi, out_cnt, iters

    @classmethod
    def csr_max_weight_matching(
        cls,
        n_rows: int,
        n_cols: int,
        indptr: Types.Int32Array,
        indices: Types.Int32Array,
        values: Types.Float64Array,
        max_cardinality: bool,
    ) -> tuple[Types.Int32Array, Types.Int32Array, float]:
        if n_rows <= 0 or n_cols <= 0 or len(values) == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, 0.0
        out_r, out_c = BlBuf(), BlBuf()
        total_w = float(
            cls._lib().bl_csr_max_weight_matching(
                int(n_rows),
                int(n_cols),
                Native.ptr(indptr),
                Native.ptr(indices),
                Native.ptr(values),
                int(max_cardinality),
                ctypes.byref(out_r),
                ctypes.byref(out_c),
            )
        )
        return Native.take_array(out_r, np.int32), Native.take_array(out_c, np.int32), total_w
