r"""Typed zero-copy Rust `SIMD` wrappers (`NativeSparse`) for `CSRMatrix` and GraphBLAS `Semiring` algebra."""

import ctypes
from typing import Any, final

import numpy as np

from baclib._native.loader import BlCsrResult, BlCsrView, Native, _NativeNamespace
from baclib.types import Types


@final
class NativeSparse(_NativeNamespace):
    r"""Static namespace wrapping `baclib-core` CSR structural transforms and monomorphized `Semiring` kernels."""

    @classmethod
    def _specs(cls) -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, f64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_int32, ctypes.c_double
        p_csr = ctypes.POINTER(BlCsrResult)
        return (
            ("bl_csr_from_coo", [sz, sz, vp, vp, vp, sz, u8, u8, p_csr], None),
            ("bl_csr_transpose", [BlCsrView, p_csr], None),
            ("bl_csr_row_sums", [BlCsrView, vp], None),
            ("bl_csr_diagonal", [BlCsrView, vp], None),
            ("bl_csr_with_diagonal", [BlCsrView, vp, sz, p_csr], None),
            ("bl_csr_scale", [BlCsrView, u8, vp, u8, vp, p_csr], None),
            ("bl_csr_normalize_similarity", [BlCsrView, vp, vp, i32, f64, sz, u8, p_csr], None),
            ("bl_csr_ewise_add", [BlCsrView, BlCsrView, f64, f64, p_csr], None),
            ("bl_csr_ewise_mul", [BlCsrView, BlCsrView, p_csr], None),
            ("bl_csr_prune", [BlCsrView, f64, sz, u8, p_csr], None),
            ("bl_csr_connected_components", [BlCsrView, f64, vp], sz),
            ("bl_csr_strongly_connected_components", [BlCsrView, f64, vp], sz),
            ("bl_csr_shortest_paths", [BlCsrView, vp, sz, f64, u8, sz, u8, vp, vp, vp], i32),
            ("bl_semiring_spmv", [i32, BlCsrView, vp, vp, u8, u8, vp], None),
            ("bl_semiring_spmm", [i32, BlCsrView, sz, vp, vp], None),
            ("bl_semiring_spgemm", [i32, BlCsrView, BlCsrView, u8, BlCsrView, u8, f64, sz, u8, p_csr], None),
            ("bl_csr_bmat", [sz, sz, vp, p_csr], None),
        )

    @staticmethod
    def _take_csr_struct(res: BlCsrResult, out_cls: type[Any]) -> Any:
        return Native.take_struct(res, out_cls, n_rows=int(res.n_rows), n_cols=int(res.n_cols))

    # CSRMatrix Operations ---------------------------------------------------------------------------------------------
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
    def csr_row_sums(cls, csr: Any) -> Types.Float64Array:
        if csr.n_rows <= 0:
            return Types.EMPTY_F64
        out = np.zeros(csr.n_rows, dtype=np.float64)
        cls._lib().bl_csr_row_sums(Native.csr_view(csr), Native.ptr(out))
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
    def csr_strongly_connected_components(cls, csr: Any, min_weight: float) -> tuple[Types.Int32Array, int]:
        if csr.n_rows <= 0:
            return Types.EMPTY_I32, 0
        labels = np.empty(csr.n_rows, dtype=np.int32)
        n_scc = int(
            cls._lib().bl_csr_strongly_connected_components(Native.csr_view(csr), float(min_weight), Native.ptr(labels))
        )
        return labels, n_scc

    @classmethod
    def csr_shortest_paths(
        cls,
        csr: Any,
        sources: Types.Int32Array,
        max_cost: float,
        max_hops: int | None,
        unweighted: bool,
    ) -> tuple[Types.Float64Array, Types.Int32Array, Types.Int32Array]:
        n = csr.n_rows
        if n <= 0:
            return Types.EMPTY_F64, Types.EMPTY_I32, Types.EMPTY_I32
        src_c = np.ascontiguousarray(sources, dtype=np.int32).ravel()
        dist = np.empty(n, dtype=np.float64)
        pred = np.empty(n, dtype=np.int32)
        roots = np.empty(n, dtype=np.int32)
        status = int(
            cls._lib().bl_csr_shortest_paths(
                Native.csr_view(csr),
                Native.ptr(src_c),
                len(src_c),
                float(max_cost),
                int(max_hops is not None),
                0 if max_hops is None else max(0, int(max_hops)),
                int(bool(unweighted)),
                Native.ptr(dist),
                Native.ptr(pred),
                Native.ptr(roots),
            )
        )
        if status == 1:
            raise ValueError("CSRMatrix.shortest_paths requires non-negative finite edge weights for Dijkstra.")
        return dist, pred, roots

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
