r"""Typed zero-copy Rust wrappers (`NativeGraph`) for `baclib.graph` CSR primitives, clustering, and `Pathways`."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.native.loader import BlBuf, BlCsrResult, BlGreedyClustersResult, Native
from baclib.types import Types


@final
class NativeGraph:
    r"""Static namespace wrapping `baclib_simd` CSR graph primitives, `LeidenClusterer`, `MarkovClusterer`, `GreedyCoverClusterer`, and `Pathways`."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeGraph is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8
        u32, i32, u64, f64 = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_double
        p_csr = ctypes.POINTER(BlCsrResult)
        p_buf = ctypes.POINTER(BlBuf)
        p_cl = ctypes.POINTER(BlGreedyClustersResult)
        return (
            ("bl_graphs_greedy_cover", [sz, vp, sz, vp, sz, vp, vp, u8, u8, p_cl], None),
            ("bl_graphs_slice_csr", [sz, sz, vp, sz, vp, vp, sz, u8, u8, u8, i32, u32, p_csr, p_buf], None),
            ("bl_graphs_logical_edge_lengths", [vp, sz, vp, sz, vp, vp, sz, vp], None),
            (
                "bl_graphs_batch_modularity",
                [vp, sz, vp, sz, vp, vp, sz, vp, sz, f64, i32, i32, u32, vp],
                None,
            ),
            (
                "bl_graphs_cluster_leiden",
                [vp, sz, vp, sz, vp, vp, sz, i32, u32, f64, i32, sz, sz, f64, f64, u64, p_cl],
                None,
            ),
            (
                "bl_graphs_cluster_mcl",
                [vp, sz, vp, sz, vp, vp, sz, i32, u32, f64, f64, sz, f64, sz, f64, p_cl],
                None,
            ),
            ("bl_dnf_evaluate", [sz, vp, vp, sz, vp, sz, vp, sz, vp], None),
            ("bl_pathways_remap_mols", [vp, sz, vp, sz, vp], None),
            ("bl_pathways_remap_rxns", [vp, sz, vp, sz, vp], None),
            ("bl_pathways_completeness", [vp, sz, vp, sz, vp, sz, vp, sz, u32, u8, vp], None),
            (
                "bl_pathways_scope",
                [vp, sz, vp, sz, vp, vp, sz, vp, vp, sz, u8, u32, u8, vp],
                None,
            ),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    # CSR & Graph Primitives -------------------------------------------------------------------------------------------
    @classmethod
    def slice_csr(
        cls,
        n_s: int,
        n_e: int,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        *,
        symmetrize: bool,
        sum_duplicates: bool,
        drop_self_loops: bool,
        weight_shift: int,
        weight_max: int,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array, Types.Float64Array]:
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        res_csr = BlCsrResult()
        res_loops = BlBuf()
        cls._lib().bl_graphs_slice_csr(
            n_s,
            n_e,
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            int(symmetrize),
            int(sum_duplicates),
            int(drop_self_loops),
            int(weight_shift),
            int(weight_max) & 0xFFFFFFFF,
            ctypes.byref(res_csr),
            ctypes.byref(res_loops),
        )
        ip_o, ix_o, vl_o = Native.take_csr(res_csr)
        return ip_o, ix_o, vl_o, Native.take_array(res_loops, np.float64)

    @classmethod
    def logical_edge_lengths(
        cls,
        node_offsets: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
    ) -> Types.UInt32Array:
        n_graphs = len(node_offsets) - 1
        if n_graphs <= 0:
            return Types.EMPTY_U32
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        out = np.zeros(n_graphs, dtype=np.uint32)
        cls._lib().bl_graphs_logical_edge_lengths(
            Native.ptr(no_c),
            n_graphs,
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            Native.ptr(out),
        )
        return out

    # Graph Clustering & Modularity ------------------------------------------------------------------------------------
    @classmethod
    def graphs_greedy_cover(
        cls,
        node_offsets: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        *,
        priorities: Any | None = None,
        symmetrize: bool = True,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32).ravel()
        n_graphs = max(len(no_c) - 1, 0)
        if n_graphs == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32).ravel()
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32).ravel()
        has_pri = priorities is not None
        pri_c = np.ascontiguousarray(priorities, dtype=np.int64).ravel() if has_pri else Types.EMPTY_I64
        res = BlGreedyClustersResult()
        cls._lib().bl_graphs_greedy_cover(
            n_graphs,
            Native.ptr(no_c),
            len(ip_c),
            Native.ptr(ip_c),
            len(tg_c),
            Native.ptr(tg_c),
            Native.ptr(pri_c),
            int(has_pri),
            int(bool(symmetrize)),
            ctypes.byref(res),
        )
        return Native.take_clusters(res)

    @classmethod
    def batch_modularity(
        cls,
        node_offsets: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        cluster_ids: Types.Int32Array,
        resolution: float,
        objective_id: int,
        weight_shift: int,
        weight_max: int,
    ) -> Types.Float64Array:
        n_graphs = len(node_offsets) - 1
        if n_graphs <= 0:
            return Types.EMPTY_F64
        scores = np.zeros(n_graphs, dtype=np.float64)
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        cid_c = np.ascontiguousarray(cluster_ids, dtype=np.int32)
        cls._lib().bl_graphs_batch_modularity(
            Native.ptr(no_c),
            n_graphs,
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            Native.ptr(cid_c),
            len(cid_c),
            float(resolution),
            int(objective_id),
            int(weight_shift),
            int(weight_max) & 0xFFFFFFFF,
            Native.ptr(scores),
        )
        return scores

    @classmethod
    def cluster_leiden(
        cls,
        node_offsets: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        weight_shift: int,
        weight_max: int,
        resolution: float,
        objective_id: int,
        max_levels: int,
        n_iterations: int,
        theta: float,
        tol: float,
        seed: int,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        res = BlGreedyClustersResult()
        cls._lib().bl_graphs_cluster_leiden(
            Native.ptr(no_c),
            len(no_c) - 1,
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            int(weight_shift),
            int(weight_max) & 0xFFFFFFFF,
            float(resolution),
            int(objective_id),
            int(max_levels),
            int(n_iterations),
            float(theta),
            float(tol),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            ctypes.byref(res),
        )
        return Native.take_clusters(res)

    @classmethod
    def cluster_mcl(
        cls,
        node_offsets: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        weight_shift: int,
        weight_max: int,
        inflation: float,
        loop_weight: float,
        max_neighbors: int,
        prune_threshold: float,
        max_iter: int,
        tol: float,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        res = BlGreedyClustersResult()
        cls._lib().bl_graphs_cluster_mcl(
            Native.ptr(no_c),
            len(no_c) - 1,
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            int(weight_shift),
            int(weight_max) & 0xFFFFFFFF,
            float(inflation),
            float(loop_weight),
            int(max_neighbors),
            float(prune_threshold),
            int(max_iter),
            float(tol),
            ctypes.byref(res),
        )
        return Native.take_clusters(res)

    # Biosynthetic & Metabolic Pathways (`Pathways` & `ReactionCatalog`) -----------------------------------------------
    @classmethod
    def dnf_evaluate(
        cls,
        n_rxns: int,
        reaction_complex_indptr: Types.UInt32Array,
        complex_subunit_indptr: Types.UInt32Array,
        subunit_ids: Types.UInt32Array,
        cat_present: Types.BoolArray,
    ) -> Types.BoolArray:
        if n_rxns <= 0:
            return Types.EMPTY_BOOL
        out = np.zeros(n_rxns, dtype=np.bool_)
        rc_ip = np.ascontiguousarray(reaction_complex_indptr, dtype=np.uint32)
        cs_ip = np.ascontiguousarray(complex_subunit_indptr, dtype=np.uint32)
        sub_c = np.ascontiguousarray(subunit_ids, dtype=np.uint32)
        cat_c = np.ascontiguousarray(cat_present, dtype=np.uint8)
        cls._lib().bl_dnf_evaluate(
            int(n_rxns),
            Native.ptr(rc_ip),
            Native.ptr(cs_ip),
            max(len(cs_ip) - 1, 0),
            Native.ptr(sub_c),
            len(sub_c),
            Native.ptr(cat_c),
            len(cat_c),
            Native.ptr(out),
        )
        return out

    @classmethod
    def pathways_remap_mols(
        cls,
        node_types: Types.UInt32Array,
        mol_remap: Types.UInt32Array,
    ) -> Types.UInt32Array:
        n = len(node_types)
        if n == 0:
            return Types.EMPTY_U32
        out = np.empty(n, dtype=np.uint32)
        nt_c = np.ascontiguousarray(node_types, dtype=np.uint32)
        rm_c = np.ascontiguousarray(mol_remap, dtype=np.uint32)
        cls._lib().bl_pathways_remap_mols(Native.ptr(nt_c), n, Native.ptr(rm_c), len(rm_c), Native.ptr(out))
        return out

    @classmethod
    def pathways_remap_rxns(
        cls,
        edge_types: Types.UInt32Array,
        rxn_remap: Types.UInt32Array,
    ) -> Types.UInt32Array:
        m = len(edge_types)
        if m == 0:
            return Types.EMPTY_U32
        out = np.empty(m, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        rm_c = np.ascontiguousarray(rxn_remap, dtype=np.uint32)
        cls._lib().bl_pathways_remap_rxns(Native.ptr(et_c), m, Native.ptr(rm_c), len(rm_c), Native.ptr(out))
        return out

    @classmethod
    def pathways_completeness(
        cls,
        node_offsets: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        active_rxns: Types.BoolArray,
        role_mask: int,
        main_only: bool,
    ) -> Types.Float32Array:
        n_graphs = max(len(node_offsets) - 1, 0)
        if n_graphs == 0:
            return Types.EMPTY_F32
        out = np.zeros(n_graphs, dtype=np.float32)
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        act_c = np.ascontiguousarray(active_rxns, dtype=np.uint8)
        cls._lib().bl_pathways_completeness(
            Native.ptr(no_c),
            n_graphs,
            Native.ptr(ip_c),
            len(ip_c),
            Native.ptr(et_c),
            len(et_c),
            Native.ptr(act_c),
            len(act_c),
            int(role_mask) & 0xFFFFFFFF,
            int(bool(main_only)),
            Native.ptr(out),
        )
        return out

    @classmethod
    def pathways_scope(
        cls,
        node_offsets: Types.UInt32Array,
        edge_indptr: Types.UInt32Array,
        edge_targets: Types.UInt32Array,
        edge_types: Types.UInt32Array,
        init_reach: Types.BoolArray,
        active_rxns: Types.BoolArray,
        enforce_catalysts: bool,
        role_mask: int,
        ignore_cofactors: bool,
    ) -> Types.BoolArray:
        n_total_nodes = len(init_reach)
        if n_total_nodes == 0:
            return Types.EMPTY_BOOL
        out = np.zeros(n_total_nodes, dtype=np.bool_)
        no_c = np.ascontiguousarray(node_offsets, dtype=np.uint32)
        ip_c = np.ascontiguousarray(edge_indptr, dtype=np.uint32)
        tg_c = np.ascontiguousarray(edge_targets, dtype=np.uint32)
        et_c = np.ascontiguousarray(edge_types, dtype=np.uint32)
        ir_c = np.ascontiguousarray(init_reach, dtype=np.uint8)
        act_c = np.ascontiguousarray(active_rxns, dtype=np.uint8)
        cls._lib().bl_pathways_scope(
            Native.ptr(no_c),
            max(len(no_c) - 1, 0),
            Native.ptr(ip_c),
            n_total_nodes,
            Native.ptr(tg_c),
            Native.ptr(et_c),
            len(tg_c),
            Native.ptr(ir_c),
            Native.ptr(act_c),
            len(act_c),
            int(bool(enforce_catalysts)),
            int(role_mask) & 0xFFFFFFFF,
            int(bool(ignore_cofactors)),
            Native.ptr(out),
        )
        return out
