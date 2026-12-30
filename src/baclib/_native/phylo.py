r"""Typed zero-copy Rust `SIMD` wrappers (`NativePhylo`) for `PhyloTrees`, `UPGMA`, `NeighborJoining`, and `RobinsonFoulds`."""

import ctypes
from typing import Any, final

import numpy as np

from baclib._native.loader import BlBuf, BlGraphsView, Native, _NativeNamespace
from baclib.types import Types


class BlPhyloTreesResult(ctypes.Structure):
    r"""C-ABI output struct matching `PhyloTrees` (`node_offsets`, `node_types`, `edge_indptr`, `edge_targets`, `edge_types`, `branch_lengths`)."""

    _fields_ = (
        ("node_offsets", BlBuf),
        ("node_types", BlBuf),
        ("edge_indptr", BlBuf),
        ("edge_targets", BlBuf),
        ("edge_types", BlBuf),
        ("branch_lengths", BlBuf),
    )


class BlDistMatricesResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_phylo_patristic_matrices`."""

    _fields_ = (
        ("node_offsets", BlBuf),
        ("node_types", BlBuf),
        ("edge_indptr", BlBuf),
        ("edge_targets", BlBuf),
        ("edge_types", BlBuf),
        ("distances", BlBuf),
        ("selected_nodes", BlBuf),
    )


@final
class NativePhylo(_NativeNamespace):
    r"""Static namespace wrapping `baclib-core` Euler-RMQ LCA, phylogenetic rerooting, NJ/UPGMA, and Zobrist RF kernels."""

    @classmethod
    def _specs(cls) -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, f64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_int32, ctypes.c_double
        p_buf = ctypes.POINTER(BlBuf)
        p_tr = ctypes.POINTER(BlPhyloTreesResult)
        p_dm = ctypes.POINTER(BlDistMatricesResult)
        return (
            ("bl_phylo_build_csr_from_parents", [vp, vp, vp, vp, vp, sz, p_tr], None),
            ("bl_phylo_euler_tour", [BlGraphsView, vp, sz, vp, vp, vp, vp, vp], None),
            ("bl_phylo_mrca", [BlGraphsView, sz, vp, sz], i32),
            ("bl_phylo_patristic_matrices", [BlGraphsView, vp, vp, sz, u8, p_dm], None),
            ("bl_phylo_induce_subtree", [BlGraphsView, vp, sz, vp, sz, p_tr], None),
            ("bl_phylo_reroot_outgroup", [BlGraphsView, vp, vp, p_tr], None),
            ("bl_phylo_reroot_midpoint", [BlGraphsView, vp, p_tr], None),
            ("bl_phylo_collapse_to_rank", [BlGraphsView, vp, u8, p_tr], None),
            ("bl_phylo_upgma", [BlGraphsView, vp, f64, p_tr], i32),
            ("bl_phylo_neighbor_joining", [BlGraphsView, vp, f64, u8, p_tr], i32),
            ("bl_phylo_robinson_foulds", [BlGraphsView, u8, u8, vp], None),
            ("bl_phylo_annotate_supports", [BlGraphsView, BlGraphsView, u8, p_buf], None),
        )

    @classmethod
    def build_csr_from_parents(
        cls,
        parents: Types.Int32Array,
        taxon_ids: Types.UInt32Array,
        ranks: Types.UInt8Array,
        supports: Types.UInt8Array,
        branch_lengths: Types.Float64Array,
        *,
        out_cls: type[Any],
    ) -> Any:
        n = len(parents)
        p_c = np.ascontiguousarray(parents, dtype=np.int32)
        t_c = np.ascontiguousarray(taxon_ids, dtype=np.uint32)
        r_c = np.ascontiguousarray(ranks, dtype=np.uint8)
        s_c = np.ascontiguousarray(supports, dtype=np.uint8)
        b_c = np.ascontiguousarray(branch_lengths, dtype=np.float64)
        res = BlPhyloTreesResult()
        cls._lib().bl_phylo_build_csr_from_parents(
            Native.ptr(p_c), Native.ptr(t_c), Native.ptr(r_c), Native.ptr(s_c), Native.ptr(b_c), n, ctypes.byref(res)
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def euler_tour(
        cls,
        trees: Any,
        tree_idx: int,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt16Array, Types.Int32Array, Types.Float64Array]:
        n = int(trees.node_offsets[tree_idx + 1] - trees.node_offsets[tree_idx])
        if n <= 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_U16, Types.EMPTY_I32, Types.EMPTY_F64
        tin = np.full(n, -1, dtype=np.int32)
        tout = np.full(n, -1, dtype=np.int32)
        depths = np.zeros(n, dtype=np.uint16)
        parents = np.full(n, -1, dtype=np.int32)
        root_dists = np.zeros(n, dtype=np.float64)
        cls._lib().bl_phylo_euler_tour(
            Native.graphs_view(trees),
            Native.ptr(trees.branch_lengths),
            int(tree_idx),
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
        trees: Any,
        tree_idx: int,
        queries: Types.Int32Array,
    ) -> int:
        if len(queries) == 0 or int(trees.node_offsets[tree_idx + 1] - trees.node_offsets[tree_idx]) <= 0:
            return -1
        q_c = np.ascontiguousarray(queries, dtype=np.int32)
        return int(cls._lib().bl_phylo_mrca(Native.graphs_view(trees), int(tree_idx), Native.ptr(q_c), len(q_c)))

    @classmethod
    def patristic_matrices(
        cls,
        trees: Any,
        nodes: Types.Int32Array | None,
        *,
        tips_only: bool,
        out_cls: type[Any],
    ) -> Any:
        if len(trees) == 0:
            return out_cls.empty()
        has_nodes = nodes is not None and len(nodes) > 0
        idx_c = np.ascontiguousarray(nodes, dtype=np.int32).ravel() if has_nodes else Types.EMPTY_I32
        res = BlDistMatricesResult()
        cls._lib().bl_phylo_patristic_matrices(
            Native.graphs_view(trees),
            Native.ptr(trees.branch_lengths),
            Native.ptr(idx_c) if has_nodes else 0,
            len(idx_c) if has_nodes else 0,
            int(bool(tips_only)),
            ctypes.byref(res),
        )
        if res.selected_nodes.ptr:
            Native.lib().bl_free_buf(ctypes.byref(res.selected_nodes))
            res.selected_nodes.ptr = 0
        return Native.take_struct(res, out_cls)

    @classmethod
    def induce_subtree(
        cls,
        trees: Any,
        tree_idx: int,
        queries: Types.Int32Array,
        *,
        out_cls: type[Any],
    ) -> Any:
        q_c = np.ascontiguousarray(queries, dtype=np.int32)
        res = BlPhyloTreesResult()
        cls._lib().bl_phylo_induce_subtree(
            Native.graphs_view(trees),
            Native.ptr(trees.branch_lengths),
            int(tree_idx),
            Native.ptr(q_c),
            len(q_c),
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def reroot_outgroup(
        cls,
        trees: Any,
        outgroups: Types.Int32Array,
        *,
        out_cls: type[Any],
    ) -> Any:
        if len(trees) == 0:
            return out_cls.empty()
        og_c = np.ascontiguousarray(outgroups, dtype=np.int32).ravel()
        res = BlPhyloTreesResult()
        cls._lib().bl_phylo_reroot_outgroup(
            Native.graphs_view(trees), Native.ptr(trees.branch_lengths), Native.ptr(og_c), ctypes.byref(res)
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def reroot_midpoint(cls, trees: Any, *, out_cls: type[Any]) -> Any:
        if len(trees) == 0:
            return out_cls.empty()
        res = BlPhyloTreesResult()
        cls._lib().bl_phylo_reroot_midpoint(
            Native.graphs_view(trees), Native.ptr(trees.branch_lengths), ctypes.byref(res)
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def collapse_to_rank(cls, trees: Any, target_rank: int, *, out_cls: type[Any]) -> Any:
        if len(trees) == 0:
            return out_cls.empty()
        res = BlPhyloTreesResult()
        cls._lib().bl_phylo_collapse_to_rank(
            Native.graphs_view(trees),
            Native.ptr(trees.branch_lengths),
            max(0, min(int(target_rank), 255)),
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def upgma(
        cls,
        distances: Any,
        *,
        missing_distance: float | None = None,
        out_cls: type[Any],
    ) -> Any:
        if len(distances) == 0:
            return out_cls.empty()
        miss = float("nan") if missing_distance is None else float(missing_distance)
        res = BlPhyloTreesResult()
        status = int(
            cls._lib().bl_phylo_upgma(
                Native.graphs_view(distances),
                Native.ptr(distances.distances),
                miss,
                ctypes.byref(res),
            )
        )
        if status < 0:
            Native._free_struct_bufs(res)
            raise ValueError(
                "Sparse DistanceMatrices has omitted pairwise distances; pass missing_distance=... to impute missing pairs."
            )
        return Native.take_struct(res, out_cls)

    @classmethod
    def neighbor_joining(
        cls,
        distances: Any,
        *,
        root_midpoint: bool,
        missing_distance: float | None = None,
        out_cls: type[Any],
    ) -> Any:
        if len(distances) == 0:
            return out_cls.empty()
        miss = float("nan") if missing_distance is None else float(missing_distance)
        res = BlPhyloTreesResult()
        status = int(
            cls._lib().bl_phylo_neighbor_joining(
                Native.graphs_view(distances),
                Native.ptr(distances.distances),
                miss,
                int(root_midpoint),
                ctypes.byref(res),
            )
        )
        if status < 0:
            Native._free_struct_bufs(res)
            raise ValueError(
                "Sparse DistanceMatrices has omitted pairwise distances; pass missing_distance=... to impute missing pairs."
            )
        return Native.take_struct(res, out_cls)

    @classmethod
    def robinson_foulds(
        cls,
        trees: Any,
        *,
        normalize: bool,
        unrooted: bool,
    ) -> Types.Float64Array[int, int]:
        n = len(trees)
        out = np.zeros((n, n), dtype=np.float64)
        if n <= 1:
            return out
        cls._lib().bl_phylo_robinson_foulds(
            Native.graphs_view(trees),
            int(bool(normalize)),
            int(bool(unrooted)),
            Native.ptr(out),
        )
        return out

    @classmethod
    def annotate_supports(
        cls,
        trees: Any,
        replicates: Any,
        *,
        unrooted: bool,
    ) -> Types.UInt32Array:
        if len(trees) == 0 or len(replicates) == 0 or len(trees.node_types) == 0:
            return trees.node_types
        out_nt = BlBuf()
        cls._lib().bl_phylo_annotate_supports(
            Native.graphs_view(trees),
            Native.graphs_view(replicates),
            int(bool(unrooted)),
            ctypes.byref(out_nt),
        )
        return Native.take_array(out_nt, np.uint32)
