r"""Typed zero-copy Rust wrappers (`NativeAssembly`) for compacted de Bruijn graph construction and walk spelling."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlAllelesResult, BlBuf, BlRaggedView, BlSeqsView, Native
from baclib.types import Types


class BlAssembleCfg(ctypes.Structure):
    r"""C-ABI configuration struct for `bl_assemble_cdbg`."""

    _fields_ = (
        ("k", ctypes.c_size_t),
        ("min_count", ctypes.c_uint32),
        ("min_base_qual", ctypes.c_uint8),
        ("canonical", ctypes.c_uint8),
        ("has_colors", ctypes.c_uint8),
        ("num_colors", ctypes.c_int32),
        ("max_tip_len", ctypes.c_size_t),
        ("max_bubble_len", ctypes.c_size_t),
        ("min_depth", ctypes.c_float),
    )


class BlMdbgCfg(ctypes.Structure):
    r"""C-ABI configuration struct for `bl_assemble_mdbg`."""

    _fields_ = (
        ("k", ctypes.c_size_t),
        ("seed_k", ctypes.c_size_t),
        ("seed_param", ctypes.c_size_t),
        ("seeder_kind", ctypes.c_uint8),
        ("hasher_kind", ctypes.c_uint8),
        ("homopolymer_compress", ctypes.c_uint8),
        ("canonical", ctypes.c_uint8),
        ("min_count", ctypes.c_uint32),
        ("min_base_qual", ctypes.c_uint8),
        ("has_colors", ctypes.c_uint8),
        ("num_colors", ctypes.c_int32),
        ("max_tip_len", ctypes.c_size_t),
        ("max_bubble_len", ctypes.c_size_t),
        ("min_depth", ctypes.c_float),
    )


class BlAssembleResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_assemble_cdbg` and `bl_assemble_mdbg`."""

    _fields_ = (
        ("n_unitigs", ctypes.c_size_t),
        ("seqs", BlBuf),
        ("seq_offsets", BlBuf),
        ("seq_lengths", BlBuf),
        ("kmer_counts", BlBuf),
        ("depths", BlBuf),
        ("color_ids", BlBuf),
        ("sources", BlBuf),
        ("targets", BlBuf),
        ("src_revs", BlBuf),
        ("tgt_revs", BlBuf),
        ("link_overlaps", BlBuf),
        ("cs_colors", BlBuf),
        ("cs_offsets", BlBuf),
        ("cs_lengths", BlBuf),
    )


class BlSpellWalksView(ctypes.Structure):
    r"""C-ABI input view struct for `bl_assembly_spell_walks`."""

    _fields_ = (
        ("node_offsets", ctypes.c_void_p),
        ("n_graphs", ctypes.c_size_t),
        ("contigs", BlSeqsView),
        ("edge_indptr", ctypes.c_void_p),
        ("ip_len", ctypes.c_size_t),
        ("edge_targets", ctypes.c_void_p),
        ("edge_types", ctypes.c_void_p),
        ("n_edges", ctypes.c_size_t),
        ("edge_cigars", BlRaggedView),
        ("walk_nodes", BlRaggedView),
        ("walk_strands", ctypes.c_void_p),
        ("walk_graph_indices", ctypes.c_void_p),
        ("walk_is_circular", ctypes.c_void_p),
        ("comp_lut", ctypes.c_void_p),
    )


@final
class NativeAssembly:
    r"""Static namespace wrapping `baclib-core` compacted de Bruijn assembly and walk-spelling kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeAssembly is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        return (
            (
                "bl_assemble_cdbg",
                [BlSeqsView, vp, sz, vp, sz, vp, ctypes.POINTER(BlAssembleCfg), ctypes.POINTER(BlAssembleResult)],
                None,
            ),
            (
                "bl_assemble_mdbg",
                [
                    BlSeqsView,
                    vp,
                    sz,
                    vp,
                    sz,
                    *[vp] * 5,
                    ctypes.POINTER(BlMdbgCfg),
                    ctypes.POINTER(BlAssembleResult),
                ],
                None,
            ),
            (
                "bl_assembly_spell_walks",
                [ctypes.POINTER(BlSpellWalksView), ctypes.POINTER(BlAllelesResult)],
                None,
            ),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @staticmethod
    def _unpack_result(
        res: BlAssembleResult,
    ) -> tuple[
        int,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.Float32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        t = Native.take_array
        return (
            int(res.n_unitigs),
            t(res.seqs, np.uint8),
            t(res.seq_offsets, np.int32),
            t(res.seq_lengths, np.int32),
            t(res.kmer_counts, np.uint32),
            t(res.depths, np.float32),
            t(res.color_ids, np.uint32),
            t(res.sources, np.int32),
            t(res.targets, np.int32),
            t(res.src_revs, np.uint8),
            t(res.tgt_revs, np.uint8),
            t(res.link_overlaps, np.int32),
            t(res.cs_colors, np.int32),
            t(res.cs_offsets, np.int32),
            t(res.cs_lengths, np.int32),
        )

    @classmethod
    def assemble_cdbg(
        cls,
        seqs: Any,
        *,
        comp_lut: Types.UInt8Array,
        k: int,
        min_count: int,
        min_base_qual: int,
        canonical: bool,
        max_tip_len: int,
        max_bubble_len: int = 0,
        min_depth: float = 0.0,
        quals: Types.UInt8Array | None = None,
        seq_colors: Types.Int32Array | None = None,
        num_colors: int = 0,
    ) -> tuple[
        int,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.Float32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        has_q = quals is not None and len(quals) > 0
        q_c = np.ascontiguousarray(quals, dtype=np.uint8).ravel() if has_q else Types.EMPTY_U8
        has_c = seq_colors is not None and len(seq_colors) > 0
        sc_c = np.ascontiguousarray(seq_colors, dtype=np.int32).ravel() if has_c else Types.EMPTY_I32
        cfg = BlAssembleCfg(
            k=int(k),
            min_count=max(1, int(min_count)),
            min_base_qual=max(0, min(93, int(min_base_qual))),
            canonical=int(bool(canonical)),
            has_colors=int(has_c),
            num_colors=int(num_colors),
            max_tip_len=max(0, int(max_tip_len)),
            max_bubble_len=max(0, int(max_bubble_len)),
            min_depth=float(min_depth),
        )
        res = BlAssembleResult()
        cls._lib().bl_assemble_cdbg(
            Native.seqs_view(seqs),
            Native.ptr(q_c) if has_q else 0,
            len(q_c) if has_q else 0,
            Native.ptr(sc_c) if has_c else 0,
            len(sc_c) if has_c else 0,
            Native.ptr(comp_lut),
            ctypes.byref(cfg),
            ctypes.byref(res),
        )
        return cls._unpack_result(res)

    @classmethod
    def assemble_mdbg(
        cls,
        seqs: Any,
        *,
        alphabet: Any,
        seq_hasher: Any,
        hasher_kind: int,
        seeder_kind: int,
        k: int,
        seed_k: int,
        seed_param: int,
        homopolymer_compress: bool,
        min_count: int,
        min_base_qual: int,
        canonical: bool,
        max_tip_len: int,
        max_bubble_len: int = 0,
        min_depth: float = 0.0,
        quals: Types.UInt8Array | None = None,
        seq_colors: Types.Int32Array | None = None,
        num_colors: int = 0,
    ) -> tuple[
        int,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.Float32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        has_q = quals is not None and len(quals) > 0
        q_c = np.ascontiguousarray(quals, dtype=np.uint8).ravel() if has_q else Types.EMPTY_U8
        has_c = seq_colors is not None and len(seq_colors) > 0
        sc_c = np.ascontiguousarray(seq_colors, dtype=np.int32).ravel() if has_c else Types.EMPTY_I32
        cfg = BlMdbgCfg(
            k=int(k),
            seed_k=int(seed_k),
            seed_param=int(seed_param),
            seeder_kind=int(seeder_kind),
            hasher_kind=int(hasher_kind),
            homopolymer_compress=int(bool(homopolymer_compress)),
            canonical=int(bool(canonical)),
            min_count=max(1, int(min_count)),
            min_base_qual=max(0, min(93, int(min_base_qual))),
            has_colors=int(has_c),
            num_colors=int(num_colors),
            max_tip_len=max(0, int(max_tip_len)),
            max_bubble_len=max(0, int(max_bubble_len)),
            min_depth=float(min_depth),
        )
        res = BlAssembleResult()
        cls._lib().bl_assemble_mdbg(
            Native.seqs_view(seqs),
            Native.ptr(q_c) if has_q else 0,
            len(q_c) if has_q else 0,
            Native.ptr(sc_c) if has_c else 0,
            len(sc_c) if has_c else 0,
            Native.ptr(alphabet.kmer_lut),
            Native.ptr(alphabet.comp_kmer_lut),
            Native.ptr(alphabet.complement_lut),
            Native.ptr(seq_hasher.seed_lut) if hasher_kind == 0 else 0,
            Native.ptr(seq_hasher.comp_seed_lut) if (hasher_kind == 0 and canonical) else 0,
            ctypes.byref(cfg),
            ctypes.byref(res),
        )
        return cls._unpack_result(res)

    @classmethod
    def spell_walks(
        cls,
        assemblies: Any,
        walks: Any,
        comp_lut: Types.UInt8Array,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        n_walks = len(walks)
        n_graphs = len(assemblies)
        if n_walks == 0 or n_graphs == 0:
            return Types.EMPTY_U8, Types.EMPTY_I32, Types.EMPTY_I32
        view = BlSpellWalksView(
            node_offsets=Native.ptr(assemblies.node_offsets),
            n_graphs=n_graphs,
            contigs=Native.seqs_view(assemblies.contigs),
            edge_indptr=Native.ptr(assemblies.edge_indptr),
            ip_len=len(assemblies.edge_indptr),
            edge_targets=Native.ptr(assemblies.edge_targets),
            edge_types=Native.ptr(assemblies.edge_types),
            n_edges=len(assemblies.edge_targets),
            edge_cigars=Native.ragged_view(assemblies.edge_cigars),
            walk_nodes=Native.ragged_view(walks),
            walk_strands=Native.ptr(walks.strands),
            walk_graph_indices=Native.ptr(walks.graph_indices),
            walk_is_circular=Native.ptr(walks.is_circular),
            comp_lut=Native.ptr(comp_lut),
        )
        res = BlAllelesResult()
        cls._lib().bl_assembly_spell_walks(ctypes.byref(view), ctypes.byref(res))
        return (
            Native.take_array(res.values, np.uint8),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
        )
