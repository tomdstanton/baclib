r"""Typed zero-copy Rust `SIMD` wrappers (`NativePhylo`) for `PhyloTrees`, `UPGMA`, `NeighborJoining`, and `RobinsonFoulds`."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, Native
from baclib.types import Types


class BlPhyloTreeResult(ctypes.Structure):
    r"""C-ABI output struct for `PhyloTrees` construction, subtree induction, rerooting, and NJ/UPGMA inference."""

    _fields_ = (
        ("n_nodes", ctypes.c_size_t),
        ("node_types", BlBuf),
        ("edge_indptr", BlBuf),
        ("edge_targets", BlBuf),
        ("edge_types", BlBuf),
    )


@final
class NativePhylo:
    r"""Static namespace wrapping `baclib-core` Euler-RMQ LCA, phylogenetic rerooting, NJ/UPGMA, and Zobrist RF kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativePhylo is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, f64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_int32, ctypes.c_double
        p_buf = ctypes.POINTER(BlBuf)
        p_tr = ctypes.POINTER(BlPhyloTreeResult)
        return (
            ("bl_phylo_build_csr_from_parents", [vp, vp, vp, vp, vp, sz, p_tr], None),
            ("bl_phylo_euler_tour", [sz, sz, vp, sz, vp, vp, sz, vp, vp, vp, vp, vp], None),
            ("bl_phylo_mrca", [sz, sz, vp, sz, vp, vp, sz, vp, sz], i32),
            ("bl_phylo_patristic_matrix", [sz, sz, vp, sz, vp, vp, sz, vp, sz, vp], None),
            ("bl_phylo_induce_subtree", [sz, sz, vp, sz, vp, sz, vp, vp, sz, vp, sz, p_tr], None),
            ("bl_phylo_reroot_outgroup", [sz, sz, vp, sz, vp, sz, vp, vp, sz, sz, p_tr], None),
            ("bl_phylo_reroot_midpoint", [sz, sz, vp, sz, vp, sz, vp, vp, sz, p_tr], None),
            ("bl_phylo_collapse_to_rank", [vp, sz, vp, sz, vp, sz, vp, vp, sz, u8, p_buf, p_tr], None),
            ("bl_phylo_upgma", [vp, sz, vp, sz, vp, sz, vp, vp, sz, f64, p_buf, p_tr], i32),
            ("bl_phylo_neighbor_joining", [vp, sz, vp, sz, vp, sz, vp, vp, sz, f64, u8, p_buf, p_tr], i32),
            (
                "bl_phylo_robinson_foulds",
                [vp, sz, vp, sz, vp, sz, vp, vp, sz, vp, sz, vp, sz, vp, sz, vp, vp, sz, u8, u8, u8, vp],
                None,
            ),
            (
                "bl_phylo_annotate_supports",
                [vp, sz, vp, sz, vp, sz, vp, vp, sz, vp, sz, vp, sz, vp, sz, vp, vp, sz, u8, p_buf],
                None,
            ),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @staticmethod
    def _take_tree(
        res: BlPhyloTreeResult,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        return (
            Native.take_array(res.node_types, np.uint32),
            Native.take_array(res.edge_indptr, np.uint32),
            Native.take_array(res.edge_targets, np.uint32),
            Native.take_array(res.edge_types, np.uint32),
        )

    @classmethod
    def build_csr_from_parents(
        cls,
        parents: Types.Int32Array,
        taxon_ids: Types.UInt32Array,
        ranks: Types.UInt8Array,
        supports: Types.UInt8Array,
        bl_f16: Types.UInt16Array,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        n = len(parents)
        if n == 0:
            return Types.EMPTY_U32, Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32
        p_c = np.ascontiguousarray(parents, dtype=np.int32)
        t_c = np.ascontiguousarray(taxon_ids, dtype=np.uint32)
        r_c = np.ascontiguousarray(ranks, dtype=np.uint8)
        s_c = np.ascontiguousarray(supports, dtype=np.uint8)
        b_c = np.ascontiguousarray(bl_f16, dtype=np.uint16)
        res = BlPhyloTreeResult()
        cls._lib().bl_phylo_build_csr_from_parents(
            Native.ptr(p_c), Native.ptr(t_c), Native.ptr(r_c), Native.ptr(s_c), Native.ptr(b_c), n, ctypes.byref(res)
        )
        return cls._take_tree(res)

    @classmethod
    def euler_tour(
        cls,
        n_s: int,
        n_e: int,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt16Array, Types.Int32Array, Types.Float64Array]:
        n = max(n_e - n_s, 0)
        if n == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_U16, Types.EMPTY_I32, Types.EMPTY_F64
        tin = np.full(n, -1, dtype=np.int32)
        tout = np.full(n, -1, dtype=np.int32)
        depths = np.zeros(n, dtype=np.uint16)
        parents = np.full(n, -1, dtype=np.int32)
        root_dists = np.zeros(n, dtype=np.float64)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        cls._lib().bl_phylo_euler_tour(
            n_s,
            n_e,
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            Native.ptr(tin),
            Native.ptr(tout),
            Native.ptr(depths),
            Native.ptr(parents),
            Native.ptr(root_dists),
        )
        return tin, tout, depths, parents, root_dists

    @classmethod
    def mrca(
        cls,
        n_s: int,
        n_e: int,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        queries: Types.Int32Array,
    ) -> int:
        if n_e <= n_s or len(queries) == 0:
            return -1
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        q_c = np.ascontiguousarray(queries, dtype=np.int32)
        return int(
            cls._lib().bl_phylo_mrca(
                n_s,
                n_e,
                Native.ptr(ip_c),
                len(ip_c),
                Native.ptr(tg_c),
                Native.ptr(et_c),
                len(tg_c),
                Native.ptr(q_c),
                len(q_c),
            )
        )

    @classmethod
    def patristic_matrix(
        cls,
        n_s: int,
        n_e: int,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        indices: Types.Int32Array,
    ) -> Types.Float64Array[int, int]:
        k = len(indices)
        out = np.zeros((k, k), dtype=np.float64)
        if k == 0 or n_e <= n_s:
            return out
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        idx_c = np.ascontiguousarray(indices, dtype=np.int32)
        cls._lib().bl_phylo_patristic_matrix(
            n_s,
            n_e,
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            Native.ptr(idx_c),
            k,
            Native.ptr(out),
        )
        return out

    @classmethod
    def induce_subtree(
        cls,
        n_s: int,
        n_e: int,
        node_types: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        queries: Types.Int32Array,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        nt_c = np.ascontiguousarray(node_types, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        q_c = np.ascontiguousarray(queries, dtype=np.int32)
        res = BlPhyloTreeResult()
        cls._lib().bl_phylo_induce_subtree(
            n_s,
            n_e,
            Native.ptr(nt_c),
            len(nt_c),
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            Native.ptr(q_c),
            len(q_c),
            ctypes.byref(res),
        )
        return cls._take_tree(res)

    @classmethod
    def reroot_outgroup(
        cls,
        n_s: int,
        n_e: int,
        node_types: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        outgroup_loc: int,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        nt_c = np.ascontiguousarray(node_types, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        res = BlPhyloTreeResult()
        cls._lib().bl_phylo_reroot_outgroup(
            n_s,
            n_e,
            Native.ptr(nt_c),
            len(nt_c),
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            int(outgroup_loc),
            ctypes.byref(res),
        )
        return cls._take_tree(res)

    @classmethod
    def reroot_midpoint(
        cls,
        n_s: int,
        n_e: int,
        node_types: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        nt_c = np.ascontiguousarray(node_types, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        res = BlPhyloTreeResult()
        cls._lib().bl_phylo_reroot_midpoint(
            n_s,
            n_e,
            Native.ptr(nt_c),
            len(nt_c),
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            ctypes.byref(res),
        )
        return cls._take_tree(res)

    @classmethod
    def collapse_to_rank(
        cls,
        node_offsets: Types.UInt32Array,
        node_types: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        target_rank: int,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        n_graphs = max(len(node_offsets) - 1, 0)
        if n_graphs == 0:
            return (
                Types.ZERO_INDPTR_U32,
                Types.EMPTY_U32,
                Types.ZERO_INDPTR_U32,
                Types.EMPTY_U32,
                Types.EMPTY_U32,
            )
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        nt_c = np.ascontiguousarray(node_types, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        out_no = BlBuf()
        res = BlPhyloTreeResult()
        cls._lib().bl_phylo_collapse_to_rank(
            Native.ptr(no_c),
            n_graphs,
            Native.ptr(nt_c),
            len(nt_c),
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            max(0, min(int(target_rank), 255)),
            ctypes.byref(out_no),
            ctypes.byref(res),
        )
        nt_o, ip_o, tg_o, et_o = cls._take_tree(res)
        return Native.take_array(out_no, np.uint32), nt_o, ip_o, tg_o, et_o

    @classmethod
    def upgma(
        cls,
        node_offsets: Types.UInt32Array,
        node_types: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        distances: Types.Float64Array,
        *,
        missing_distance: float | None = None,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        n_mats = len(node_offsets) - 1
        if n_mats <= 0:
            return Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        nt_c = np.ascontiguousarray(node_types, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        d_c = np.ascontiguousarray(distances, dtype=np.float64)
        miss = float("nan") if missing_distance is None else float(missing_distance)
        out_no = BlBuf()
        res = BlPhyloTreeResult()
        status = int(
            cls._lib().bl_phylo_upgma(
                Native.ptr(no_c),
                n_mats,
                Native.ptr(nt_c),
                len(nt_c),
                Native.ptr(ip_c),
                len(ip_c),
                Native.ptr(tg_c),
                Native.ptr(d_c),
                len(tg_c),
                miss,
                ctypes.byref(out_no),
                ctypes.byref(res),
            )
        )
        no_o = Native.take_array(out_no, np.uint32)
        nt_o, ip_o, tg_o, et_o = cls._take_tree(res)
        if status < 0:
            raise ValueError(
                "Sparse DistanceMatrices has omitted pairwise distances; pass missing_distance=... to impute missing pairs."
            )
        return no_o, nt_o, ip_o, tg_o, et_o

    @classmethod
    def neighbor_joining(
        cls,
        node_offsets: Types.UInt32Array,
        node_types: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        distances: Types.Float64Array,
        *,
        root_midpoint: bool,
        missing_distance: float | None = None,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        n_mats = len(node_offsets) - 1
        if n_mats <= 0:
            return Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.ZERO_INDPTR_U32, Types.EMPTY_U32, Types.EMPTY_U32
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        nt_c = np.ascontiguousarray(node_types, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        d_c = np.ascontiguousarray(distances, dtype=np.float64)
        miss = float("nan") if missing_distance is None else float(missing_distance)
        out_no = BlBuf()
        res = BlPhyloTreeResult()
        status = int(
            cls._lib().bl_phylo_neighbor_joining(
                Native.ptr(no_c),
                n_mats,
                Native.ptr(nt_c),
                len(nt_c),
                Native.ptr(ip_c),
                len(ip_c),
                Native.ptr(tg_c),
                Native.ptr(d_c),
                len(tg_c),
                miss,
                int(root_midpoint),
                ctypes.byref(out_no),
                ctypes.byref(res),
            )
        )
        no_o = Native.take_array(out_no, np.uint32)
        nt_o, ip_o, tg_o, et_o = cls._take_tree(res)
        if status < 0:
            raise ValueError(
                "Sparse DistanceMatrices has omitted pairwise distances; pass missing_distance=... to impute missing pairs."
            )
        return no_o, nt_o, ip_o, tg_o, et_o

    @classmethod
    def robinson_foulds(
        cls,
        x_nt: Types.UInt32Array,
        x_no: Types.UInt32Array,
        x_ip: Types.UInt32Array,
        x_tg: Types.UInt32Array,
        x_et: Types.UInt32Array,
        y_nt: Types.UInt32Array | None,
        y_no: Types.UInt32Array | None,
        y_ip: Types.UInt32Array | None,
        y_tg: Types.UInt32Array | None,
        y_et: Types.UInt32Array | None,
        *,
        normalize: bool,
        unrooted: bool,
    ) -> Types.Float64Array[int, int]:
        nx = len(x_no) - 1
        is_sym = y_no is None
        ny = nx if is_sym else (len(y_no) - 1)
        out = np.zeros((max(nx, 0), max(ny, 0)), dtype=np.float64)
        if nx <= 0 or ny <= 0:
            return out
        xnt_c, xno_c, xip_c = (
            np.ascontiguousarray(x_nt, dtype=np.uint32),
            np.ascontiguousarray(x_no, dtype=np.uint32),
            np.ascontiguousarray(x_ip, dtype=np.uint32),
        )
        xtg_c, xet_c = np.ascontiguousarray(x_tg, dtype=np.uint32), np.ascontiguousarray(x_et, dtype=np.uint32)
        if is_sym:
            cls._lib().bl_phylo_robinson_foulds(
                Native.ptr(xnt_c),
                len(xnt_c),
                Native.ptr(xno_c),
                nx,
                Native.ptr(xip_c),
                len(xip_c),
                Native.ptr(xtg_c),
                Native.ptr(xet_c),
                len(xtg_c),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                int(normalize),
                int(unrooted),
                Native.ptr(out),
            )
            return out

        assert y_nt is not None and y_no is not None and y_ip is not None and y_tg is not None and y_et is not None
        ynt_c, yno_c, yip_c = (
            np.ascontiguousarray(y_nt, dtype=np.uint32),
            np.ascontiguousarray(y_no, dtype=np.uint32),
            np.ascontiguousarray(y_ip, dtype=np.uint32),
        )
        ytg_c, yet_c = np.ascontiguousarray(y_tg, dtype=np.uint32), np.ascontiguousarray(y_et, dtype=np.uint32)
        cls._lib().bl_phylo_robinson_foulds(
            Native.ptr(xnt_c),
            len(xnt_c),
            Native.ptr(xno_c),
            nx,
            Native.ptr(xip_c),
            len(xip_c),
            Native.ptr(xtg_c),
            Native.ptr(xet_c),
            len(xtg_c),
            Native.ptr(ynt_c),
            len(ynt_c),
            Native.ptr(yno_c),
            ny,
            Native.ptr(yip_c),
            len(yip_c),
            Native.ptr(ytg_c),
            Native.ptr(yet_c),
            len(ytg_c),
            0,
            int(normalize),
            int(unrooted),
            Native.ptr(out),
        )
        return out

    @classmethod
    def annotate_supports(
        cls,
        x_nt: Types.UInt32Array,
        x_no: Types.UInt32Array,
        x_ip: Types.UInt32Array,
        x_tg: Types.UInt32Array,
        x_et: Types.UInt32Array,
        y_nt: Types.UInt32Array,
        y_no: Types.UInt32Array,
        y_ip: Types.UInt32Array,
        y_tg: Types.UInt32Array,
        y_et: Types.UInt32Array,
        *,
        unrooted: bool,
    ) -> Types.UInt32Array:
        nx = max(len(x_no) - 1, 0)
        ny = max(len(y_no) - 1, 0)
        xnt_c = np.ascontiguousarray(x_nt, dtype=np.uint32)
        if nx == 0 or ny == 0 or len(xnt_c) == 0:
            return xnt_c
        xno_c, xip_c = np.ascontiguousarray(x_no, dtype=np.uint32), np.ascontiguousarray(x_ip, dtype=np.uint32)
        xtg_c, xet_c = np.ascontiguousarray(x_tg, dtype=np.uint32), np.ascontiguousarray(x_et, dtype=np.uint32)
        ynt_c, yno_c = np.ascontiguousarray(y_nt, dtype=np.uint32), np.ascontiguousarray(y_no, dtype=np.uint32)
        yip_c = np.ascontiguousarray(y_ip, dtype=np.uint32)
        ytg_c, yet_c = np.ascontiguousarray(y_tg, dtype=np.uint32), np.ascontiguousarray(y_et, dtype=np.uint32)
        out_nt = BlBuf()
        cls._lib().bl_phylo_annotate_supports(
            Native.ptr(xnt_c),
            len(xnt_c),
            Native.ptr(xno_c),
            nx,
            Native.ptr(xip_c),
            len(xip_c),
            Native.ptr(xtg_c),
            Native.ptr(xet_c),
            len(xtg_c),
            Native.ptr(ynt_c),
            len(ynt_c),
            Native.ptr(yno_c),
            ny,
            Native.ptr(yip_c),
            len(yip_c),
            Native.ptr(ytg_c),
            Native.ptr(yet_c),
            len(ytg_c),
            int(bool(unrooted)),
            ctypes.byref(out_nt),
        )
        return Native.take_array(out_nt, np.uint32)
