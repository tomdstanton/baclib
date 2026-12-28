r"""Typed zero-copy Rust wrappers (`NativeGraph`) for `baclib.graph` CSR primitives, clustering, matching, walks, and `Pathways`."""

import ctypes
from typing import Any, final

import numpy as np

from baclib._native.loader import (
    BlBuf,
    BlCsrResult,
    BlCsrView,
    BlGraphsView,
    BlGreedyClustersResult,
    Native,
    _NativeNamespace,
)
from baclib.types import Types


class BlGraphMatchingsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_graphs_faq_match_pairs`."""

    _fields_ = (
        ("scores", BlBuf),
        ("edge_scores", BlBuf),
        ("node_scores", BlBuf),
        ("iterations", BlBuf),
        ("query_nodes", BlBuf),
        ("target_nodes", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlWalkCfg(ctypes.Structure):
    r"""C-ABI configuration struct for `bl_graphs_walk`."""

    _fields_ = (
        ("algo", ctypes.c_uint8),
        ("bidir_mode", ctypes.c_uint8),
        ("cover_nodes", ctypes.c_uint8),
        ("close_tips", ctypes.c_uint8),
        ("deduplicate_twins", ctypes.c_uint8),
        ("use_weights", ctypes.c_uint8),
        ("has_node_weights", ctypes.c_uint8),
        ("weight_shift", ctypes.c_int32),
        ("weight_max", ctypes.c_uint32),
        ("break_cost", ctypes.c_int64),
        ("max_hops", ctypes.c_size_t),
    )


class BlWalksResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_graphs_walk`."""

    _fields_ = (
        ("nodes", BlBuf),
        ("strands", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
        ("graph_indices", BlBuf),
        ("is_circular", BlBuf),
    )


@final
class NativeGraph(_NativeNamespace):
    r"""Static namespace wrapping `baclib-core` CSR graph primitives, clustering, matching, walks, and `Pathways`."""

    @classmethod
    def _specs(cls) -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8
        u32, i32, u64, f64 = ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_double
        p_csr = ctypes.POINTER(BlCsrResult)
        p_cl = ctypes.POINTER(BlGreedyClustersResult)
        p_gm = ctypes.POINTER(BlGraphMatchingsResult)
        p_wc = ctypes.POINTER(BlWalkCfg)
        p_wr = ctypes.POINTER(BlWalksResult)
        return (
            ("bl_graphs_greedy_cover", [BlGraphsView, vp, u8, u8, p_cl], None),
            ("bl_graphs_walk", [BlGraphsView, vp, sz, p_wc, p_wr], None),
            ("bl_graphs_slice_csr", [BlGraphsView, u8, u8, u8, i32, u32, p_csr], None),
            ("bl_graphs_logical_edge_lengths", [BlGraphsView, vp], None),
            ("bl_graphs_batch_modularity", [BlGraphsView, vp, sz, f64, i32, i32, u32, vp], None),
            ("bl_graphs_cluster_leiden", [BlGraphsView, i32, u32, f64, i32, sz, sz, f64, f64, u64, p_cl], None),
            ("bl_graphs_cluster_mcl", [BlGraphsView, i32, u32, f64, f64, sz, f64, sz, f64, p_cl], None),
            (
                "bl_graphs_faq_match_pairs",
                [
                    BlGraphsView,
                    vp,
                    sz,
                    BlGraphsView,
                    vp,
                    sz,
                    vp,
                    vp,
                    sz,
                    u8,
                    BlCsrView,
                    u8,
                    BlCsrView,
                    u8,
                    BlCsrView,
                    vp,
                    sz,
                    vp,
                    sz,
                    i32,
                    u32,
                    i32,
                    u32,
                    u32,
                    u32,
                    u8,
                    sz,
                    f64,
                    u8,
                    f64,
                    f64,
                    f64,
                    u8,
                    p_gm,
                ],
                None,
            ),
            ("bl_dnf_evaluate", [sz, vp, vp, sz, vp, sz, vp, sz, vp], None),
            ("bl_pathways_remap_mols", [vp, sz, vp, sz, vp], None),
            ("bl_pathways_remap_rxns", [vp, sz, vp, sz, vp], None),
            ("bl_pathways_completeness", [BlGraphsView, vp, sz, u32, u8, vp], None),
            ("bl_pathways_scope", [BlGraphsView, vp, vp, sz, u8, u32, u8, vp], None),
        )

    # CSR & Graph Primitives -------------------------------------------------------------------------------------------
    @classmethod
    def slice_csr(
        cls,
        graphs: Any,
        *,
        symmetrize: bool,
        sum_duplicates: bool,
        drop_self_loops: bool,
        weight_shift: int,
        weight_max: int,
        out_cls: type[Any],
    ) -> Any:
        res_csr = BlCsrResult()
        cls._lib().bl_graphs_slice_csr(
            Native.graphs_view(graphs),
            int(symmetrize),
            int(sum_duplicates),
            int(drop_self_loops),
            int(weight_shift),
            int(weight_max) & 0xFFFFFFFF,
            ctypes.byref(res_csr),
        )
        return Native.take_struct(res_csr, out_cls, n_rows=int(res_csr.n_rows), n_cols=int(res_csr.n_cols))

    @classmethod
    def logical_edge_lengths(cls, graphs: Any) -> Types.UInt32Array:
        n_graphs = len(graphs)
        if n_graphs <= 0:
            return Types.EMPTY_U32
        out = np.zeros(n_graphs, dtype=np.uint32)
        cls._lib().bl_graphs_logical_edge_lengths(Native.graphs_view(graphs), Native.ptr(out))
        return out

    # Graph Clustering & Modularity ------------------------------------------------------------------------------------
    @classmethod
    def graphs_greedy_cover(
        cls,
        graphs: Any,
        *,
        priorities: Any | None = None,
        symmetrize: bool = True,
        out_cls: type[Any],
    ) -> Any:
        if len(graphs) == 0:
            return out_cls.empty()
        has_pri = priorities is not None
        pri_c = np.ascontiguousarray(priorities, dtype=np.int64).ravel() if has_pri else Types.EMPTY_I64
        res = BlGreedyClustersResult()
        cls._lib().bl_graphs_greedy_cover(
            Native.graphs_view(graphs),
            Native.ptr(pri_c) if has_pri else 0,
            int(has_pri),
            int(bool(symmetrize)),
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def batch_modularity(
        cls,
        graphs: Any,
        cluster_ids: Types.Int32Array,
        resolution: float,
        objective_id: int,
        weight_shift: int,
        weight_max: int,
    ) -> Types.Float64Array:
        n_graphs = len(graphs)
        if n_graphs <= 0:
            return Types.EMPTY_F64
        scores = np.zeros(n_graphs, dtype=np.float64)
        cid_c = np.ascontiguousarray(cluster_ids, dtype=np.int32)
        cls._lib().bl_graphs_batch_modularity(
            Native.graphs_view(graphs),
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
        graphs: Any,
        weight_shift: int,
        weight_max: int,
        resolution: float,
        objective_id: int,
        max_levels: int,
        n_iterations: int,
        theta: float,
        tol: float,
        seed: int,
        *,
        out_cls: type[Any],
    ) -> Any:
        if len(graphs) == 0:
            return out_cls.empty()
        res = BlGreedyClustersResult()
        cls._lib().bl_graphs_cluster_leiden(
            Native.graphs_view(graphs),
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
        return Native.take_struct(res, out_cls)

    @classmethod
    def cluster_mcl(
        cls,
        graphs: Any,
        weight_shift: int,
        weight_max: int,
        inflation: float,
        loop_weight: float,
        max_neighbors: int,
        prune_threshold: float,
        max_iter: int,
        tol: float,
        *,
        out_cls: type[Any],
    ) -> Any:
        if len(graphs) == 0:
            return out_cls.empty()
        res = BlGreedyClustersResult()
        cls._lib().bl_graphs_cluster_mcl(
            Native.graphs_view(graphs),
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
        return Native.take_struct(res, out_cls)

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
        cat_c = np.ascontiguousarray(cat_present, dtype=np.uint8)
        cls._lib().bl_dnf_evaluate(
            int(n_rxns),
            Native.ptr(reaction_complex_indptr),
            Native.ptr(complex_subunit_indptr),
            max(len(complex_subunit_indptr) - 1, 0),
            Native.ptr(subunit_ids),
            len(subunit_ids),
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
        graphs: Any,
        active_rxns: Types.BoolArray,
        role_mask: int,
        main_only: bool,
    ) -> Types.Float32Array:
        n_graphs = len(graphs)
        if n_graphs == 0:
            return Types.EMPTY_F32
        out = np.zeros(n_graphs, dtype=np.float32)
        act_c = np.ascontiguousarray(active_rxns, dtype=np.uint8)
        cls._lib().bl_pathways_completeness(
            Native.graphs_view(graphs),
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
        graphs: Any,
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
        ir_c = np.ascontiguousarray(init_reach, dtype=np.uint8)
        act_c = np.ascontiguousarray(active_rxns, dtype=np.uint8)
        cls._lib().bl_pathways_scope(
            Native.graphs_view(graphs),
            Native.ptr(ir_c),
            Native.ptr(act_c),
            len(act_c),
            int(bool(enforce_catalysts)),
            int(role_mask) & 0xFFFFFFFF,
            int(bool(ignore_cofactors)),
            Native.ptr(out),
        )
        return out

    # Sparse Attributed Graph Matching (`SparseFAQ`) -------------------------------------------------------------------
    @classmethod
    def graphs_faq_match_pairs(
        cls,
        queries: Any,
        q_labels: Types.UInt32Array | None,
        targets: Any,
        t_labels: Types.UInt32Array | None,
        pair_q: Types.UInt32Array,
        pair_t: Types.UInt32Array,
        *,
        similarity: Any | None,
        label_similarity: Any | None,
        seeds: Any | None,
        q_node_weights: Types.Float64Array | None,
        t_node_weights: Types.Float64Array | None,
        q_weight_shift: int,
        q_weight_max: int,
        t_weight_shift: int,
        t_weight_max: int,
        node_mask: int,
        edge_mask: int,
        ignore_zero_labels: bool,
        max_iter: int,
        tol: float,
        max_cardinality: bool,
        min_gain: float,
        node_weight: float,
        edge_weight: float,
        score_only: bool,
        out_cls: type[Any],
    ) -> Any:
        pq_c = np.ascontiguousarray(pair_q, dtype=np.uint32)
        pt_c = np.ascontiguousarray(pair_t, dtype=np.uint32)
        has_ql = q_labels is not None and len(q_labels) > 0
        has_tl = t_labels is not None and len(t_labels) > 0
        ql_c = np.ascontiguousarray(q_labels, dtype=np.uint32) if has_ql else Types.EMPTY_U32
        tl_c = np.ascontiguousarray(t_labels, dtype=np.uint32) if has_tl else Types.EMPTY_U32
        has_qnw = q_node_weights is not None and len(q_node_weights) > 0
        has_tnw = t_node_weights is not None and len(t_node_weights) > 0
        qnw_c = np.ascontiguousarray(q_node_weights, dtype=np.float64) if has_qnw else Types.EMPTY_F64
        tnw_c = np.ascontiguousarray(t_node_weights, dtype=np.float64) if has_tnw else Types.EMPTY_F64
        res = BlGraphMatchingsResult()
        cls._lib().bl_graphs_faq_match_pairs(
            Native.graphs_view(queries),
            Native.ptr(ql_c) if has_ql else 0,
            len(ql_c) if has_ql else 0,
            Native.graphs_view(targets),
            Native.ptr(tl_c) if has_tl else 0,
            len(tl_c) if has_tl else 0,
            Native.ptr(pq_c),
            Native.ptr(pt_c),
            len(pq_c),
            int(similarity is not None),
            Native.csr_view(similarity),
            int(label_similarity is not None),
            Native.csr_view(label_similarity),
            int(seeds is not None),
            Native.csr_view(seeds),
            Native.ptr(qnw_c) if has_qnw else 0,
            len(qnw_c) if has_qnw else 0,
            Native.ptr(tnw_c) if has_tnw else 0,
            len(tnw_c) if has_tnw else 0,
            int(q_weight_shift),
            int(q_weight_max),
            int(t_weight_shift),
            int(t_weight_max),
            int(node_mask) & 0xFFFFFFFF,
            int(edge_mask) & 0xFFFFFFFF,
            int(ignore_zero_labels),
            max(1, int(max_iter)),
            float(tol),
            int(max_cardinality),
            float(min_gain),
            float(node_weight),
            float(edge_weight),
            int(score_only),
            ctypes.byref(res),
        )
        pq_out = pq_c.copy() if pq_c.flags.writeable else pq_c
        pt_out = pt_c.copy() if pt_c.flags.writeable else pt_c
        pq_out.flags.writeable = False
        pt_out.flags.writeable = False
        return Native.take_struct(res, out_cls, query_indices=pq_out, target_indices=pt_out)

    # Graph Walk Covers ------------------------------------------------------------------------------------------------
    @classmethod
    def graphs_walk(
        cls,
        graphs: Any,
        *,
        algo: int,
        bidir_mode: int,
        cover_nodes: bool,
        close_tips: bool,
        deduplicate_twins: bool,
        weighted: bool,
        weight_shift: int,
        weight_max: int,
        break_cost: int = 0,
        max_hops: int = 0,
        node_weights: Types.Int32Array | Types.Int64Array | None = None,
        out_cls: type[Any],
    ) -> Any:
        if len(graphs) == 0:
            return out_cls.empty()
        has_nw = node_weights is not None
        nw_c = np.ascontiguousarray(node_weights, dtype=np.int64).ravel() if has_nw else Types.EMPTY_I64
        cfg = BlWalkCfg(
            algo=int(algo),
            bidir_mode=int(bidir_mode),
            cover_nodes=int(bool(cover_nodes)),
            close_tips=int(bool(close_tips)),
            deduplicate_twins=int(bool(deduplicate_twins)),
            use_weights=int(bool(weighted)),
            has_node_weights=int(has_nw),
            weight_shift=int(weight_shift),
            weight_max=int(weight_max) & 0xFFFFFFFF,
            break_cost=int(break_cost),
            max_hops=max(0, int(max_hops)),
        )
        res = BlWalksResult()
        cls._lib().bl_graphs_walk(
            Native.graphs_view(graphs),
            Native.ptr(nw_c) if has_nw else 0,
            len(nw_c) if has_nw else 0,
            ctypes.byref(cfg),
            ctypes.byref(res),
        )
        ids = Native.format_prefixed_ids(b"w", int(res.offsets.len), pad_width=0, start=0)
        if len(ids) > 0:
            ids.flags.writeable = False
        return Native.take_struct(res, out_cls, ids=ids)
