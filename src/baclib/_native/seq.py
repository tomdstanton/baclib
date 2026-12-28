r"""Typed zero-copy Rust `SIMD` wrappers (`NativeSeq`) for sequences, k-mer seeders/sketchers, clustering, and `Genomes`."""

import ctypes
from typing import Any, ClassVar, final

import numpy as np

from baclib._native.loader import (
    BlBuf,
    BlGreedyClustersResult,
    BlPairsResult,
    BlRaggedView,
    BlSeqsView,
    Native,
    _NativeNamespace,
)
from baclib.types import Types


class BlSeedsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_extract_*` and `bl_profile_extract_seeds`."""

    _fields_ = (
        ("n_seqs", ctypes.c_size_t),
        ("total_seeds", ctypes.c_size_t),
        ("hashes", BlBuf),
        ("positions", BlBuf),
        ("strands", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlSketchesResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_sketch_fracminhash` and `bl_sketch_minhash`."""

    _fields_ = (
        ("n_sketches", ctypes.c_size_t),
        ("total_hashes", ctypes.c_size_t),
        ("hashes", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlSeqsDedupResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_seqs_deduplicate`."""

    _fields_ = (
        ("seqs", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
        ("new_first_indices", BlBuf),
        ("inverse_ids", BlBuf),
        ("counts", BlBuf),
    )


class BlCandCsrResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_cluster_candidate_csr`."""

    _fields_ = (
        ("n_nodes", ctypes.c_size_t),
        ("nnz", ctypes.c_size_t),
        ("indptr", BlBuf),
        ("targets", BlBuf),
        ("offsets", BlBuf),
        ("strands", BlBuf),
    )


class BlGenomesBuildResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_genomes_build_projected`."""

    _fields_ = (
        ("n_nodes", ctypes.c_size_t),
        ("total_edges", ctypes.c_size_t),
        ("order", BlBuf),
        ("genome_offsets", BlBuf),
        ("node_types", BlBuf),
        ("edge_indptr", BlBuf),
        ("edge_targets", BlBuf),
        ("edge_types", BlBuf),
    )


class BlClusterAlnView(ctypes.Structure):
    r"""C-ABI alignment pair batch and filter thresholds shared by `bl_cluster_filter_alignments` and `bl_cluster_alignment_matrix_pairs`."""

    _fields_ = (
        ("n_pairs", ctypes.c_size_t),
        ("u_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("scores_ptr", ctypes.c_void_p),
        ("matches_ptr", ctypes.c_void_p),
        ("mismatches_ptr", ctypes.c_void_p),
        ("gaps_ptr", ctypes.c_void_p),
        ("q_starts_ptr", ctypes.c_void_p),
        ("q_ends_ptr", ctypes.c_void_p),
        ("t_starts_ptr", ctypes.c_void_p),
        ("t_ends_ptr", ctypes.c_void_p),
        ("n_q", ctypes.c_size_t),
        ("q_lengths_ptr", ctypes.c_void_p),
        ("q_self_scores_ptr", ctypes.c_void_p),
        ("n_t", ctypes.c_size_t),
        ("t_lengths_ptr", ctypes.c_void_p),
        ("t_self_scores_ptr", ctypes.c_void_p),
        ("lambda_", ctypes.c_double),
        ("ln_k", ctypes.c_double),
        ("min_identity", ctypes.c_double),
        ("min_coverage", ctypes.c_double),
        ("min_bitscore", ctypes.c_double),
        ("metric_id", ctypes.c_int32),
        ("cov_mode", ctypes.c_int32),
        ("min_score", ctypes.c_int32),
    )


@final
class NativeSeq(_NativeNamespace):
    r"""Static namespace wrapping `baclib-core` sequence, k-mer, sketch, clustering, and `Genomes` entry points."""

    HASHER_SEQ: ClassVar[int] = 0
    HASHER_SPLITMIX64: ClassVar[int] = 1
    HASHER_WANG64: ClassVar[int] = 2
    HASHER_FNV1A64: ClassVar[int] = 3

    @classmethod
    def resolve_hasher_kind(cls, use_seq_hasher: bool, int_hasher_cls: type[Any]) -> int:
        if use_seq_hasher:
            return cls.HASHER_SEQ
        mro_names = {c.__name__ for c in int_hasher_cls.__mro__}
        if "Wang64" in mro_names:
            return cls.HASHER_WANG64
        if "FNV1a64" in mro_names:
            return cls.HASHER_FNV1A64
        return cls.HASHER_SPLITMIX64

    @classmethod
    def _specs(cls) -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, i32, u32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_int32, ctypes.c_uint32
        i64, u64, f64 = ctypes.c_int64, ctypes.c_uint64, ctypes.c_double
        p_buf, p_seeds, p_sk = ctypes.POINTER(BlBuf), ctypes.POINTER(BlSeedsResult), ctypes.POINTER(BlSketchesResult)
        p_pairs, p_cand = ctypes.POINTER(BlPairsResult), ctypes.POINTER(BlCandCsrResult)
        p_gc, p_ca = ctypes.POINTER(BlGreedyClustersResult), ctypes.POINTER(BlClusterAlnView)
        p_dedup, p_gb = ctypes.POINTER(BlSeqsDedupResult), ctypes.POINTER(BlGenomesBuildResult)
        sk_args = [BlSeqsView, vp, sz, vp, sz, sz, u64, u32, u8, u64, *[u8] * 4, *[vp] * 4, p_sk]
        mh_args = [BlSeqsView, vp, sz, vp, sz, sz, sz, u32, u8, u64, *[u8] * 4, *[vp] * 4, p_sk]
        gc_args = [BlSeqsView, u8, u8, vp, sz, *[vp] * 5, *[i32] * 6, u8, f64, f64, i32, f64, f64, i32, i32, f64, p_gc]
        gb_args = [sz, *[vp] * 9, sz, vp, sz, *[vp] * 3, sz, *[vp] * 3, i64, u32, i64, u8, p_gb]
        sm_args = [sz, *[vp] * 3, sz, vp, vp, sz, vp, vp, i32, i32, f64, f64, i32, u8, p_pairs]
        return (
            ("bl_seqs_extract", [BlSeqsView, *[vp] * 4, sz, vp, p_buf, p_buf, p_buf], None),
            ("bl_seqs_gc_contents", [BlSeqsView, vp], None),
            ("bl_seqs_translate", [BlSeqsView, vp, u8, vp, vp, u8, u8, p_buf, p_buf, p_buf], None),
            ("bl_seqs_canonicalize_circular", [BlSeqsView, vp, vp, sz, vp, vp], None),
            ("bl_seqs_deduplicate", [BlSeqsView, u8, BlSeqsView, u8, p_dedup], None),
            ("bl_seqs_self_scores", [BlSeqsView, vp, vp], None),
            ("bl_extract_minimizers", [BlSeqsView, sz, sz, *[u8] * 4, *[vp] * 4, p_seeds], None),
            ("bl_extract_syncmers", [BlSeqsView, sz, sz, *[u8] * 4, *[vp] * 4, p_seeds], None),
            ("bl_extract_randstrobes", [BlSeqsView, *[sz] * 4, *[u8] * 3, vp, vp, p_seeds], None),
            ("bl_sketch_fracminhash", sk_args, None),
            ("bl_sketch_minhash", mh_args, None),
            ("bl_u64_sets_metrics_matrix", [BlRaggedView, BlRaggedView, sz, i32, vp], None),
            ("bl_u64_sets_filter_pairs", [BlRaggedView, BlRaggedView, sz, i32, f64, sz, u8, p_pairs], None),
            ("bl_cluster_filter_sketch_edges", [sz, vp, vp, vp, sz, vp, f64, i32, f64, u8, p_pairs], None),
            (
                "bl_cluster_filter_seed_anchors",
                [sz, vp, vp, vp, sz, vp, vp, i32, i32, f64, f64, i32, f64, p_pairs],
                None,
            ),
            ("bl_cluster_upper_triangle_pairs", [sz, vp, f64, i32, p_pairs], None),
            ("bl_cluster_cross_pairs", [sz, vp, sz, vp, f64, i32, p_pairs], None),
            ("bl_cluster_sketch_matrix_pairs", [sz, vp, vp, vp, sz, vp, sz, vp, f64, i32, u8, p_pairs], None),
            ("bl_cluster_seed_matrix_pairs", sm_args, None),
            ("bl_cluster_filter_alignments", [p_ca, f64, p_pairs], None),
            ("bl_cluster_alignment_matrix_pairs", [p_ca, u8, p_pairs], None),
            ("bl_cluster_candidate_csr", [sz, sz, vp, vp, vp, vp, vp, p_cand], None),
            ("bl_align_greedy_cluster", gc_args, None),
            ("bl_genomes_resolve_cluster_ids", [vp, sz, u8, vp], None),
            ("bl_genomes_build_projected", gb_args, None),
        )

    # Seqs, Reads & GeneticCode Byte Primitives ------------------------------------------------------------------------
    @classmethod
    def seqs_extract(
        cls,
        seqs_batch: Any,
        indices: Types.Int32Array,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        strands: Types.Int8Array,
        complement_lut: Types.UInt8Array | None = None,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        idx_c = np.ascontiguousarray(indices, dtype=np.int32).ravel()
        st_c = np.ascontiguousarray(starts, dtype=np.int32).ravel()
        en_c = np.ascontiguousarray(ends, dtype=np.int32).ravel()
        sd_c = np.ascontiguousarray(strands, dtype=np.int8).ravel()
        lut = Types.IDENT_U8 if complement_lut is None else complement_lut
        out_seqs, out_offs, out_lens = BlBuf(), BlBuf(), BlBuf()
        cls._lib().bl_seqs_extract(
            Native.seqs_view(seqs_batch),
            Native.ptr(idx_c),
            Native.ptr(st_c),
            Native.ptr(en_c),
            Native.ptr(sd_c),
            len(idx_c),
            Native.ptr(lut),
            ctypes.byref(out_seqs),
            ctypes.byref(out_offs),
            ctypes.byref(out_lens),
        )
        t = Native.take_array
        return t(out_seqs, np.uint8), t(out_offs, np.int32), t(out_lens, np.int32)

    @classmethod
    def seqs_canonicalize_circular(
        cls,
        seqs_batch: Any,
        comp_lut: Types.UInt8Array,
        kmer_lut: Types.UInt8Array,
        k: int,
        out_offsets: Types.Int32Array,
    ) -> Types.UInt8Array:
        n = len(seqs_batch.offsets)
        if n == 0:
            return Types.EMPTY_U8
        tot = int(out_offsets[-1]) + int(seqs_batch.lengths[-1])
        if tot <= 0:
            return Types.EMPTY_U8
        out_seqs = np.empty(tot, dtype=np.uint8)
        cls._lib().bl_seqs_canonicalize_circular(
            Native.seqs_view(seqs_batch),
            Native.ptr(comp_lut),
            Native.ptr(kmer_lut),
            max(1, int(k)),
            Native.ptr(out_offsets),
            Native.ptr(out_seqs),
        )
        return out_seqs

    @classmethod
    def seqs_gc_contents(cls, seqs_batch: Any) -> Types.Float32Array:
        n = len(seqs_batch.offsets)
        if n == 0:
            return Types.EMPTY_F32
        out = np.empty(n, dtype=np.float32)
        cls._lib().bl_seqs_gc_contents(Native.seqs_view(seqs_batch), Native.ptr(out))
        return out

    @classmethod
    def seqs_translate(
        cls,
        seqs: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        frames: Types.Int8Array | None,
        char_map: Types.UInt8Array,
        codon_map: Types.UInt8Array,
        stop_byte: int,
        to_stop: bool,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        s_c = np.ascontiguousarray(seqs, dtype=np.uint8)
        o_c = np.ascontiguousarray(offsets, dtype=np.int32)
        l_c = np.ascontiguousarray(lengths, dtype=np.int32)
        has_fr = frames is not None
        fr_c = np.ascontiguousarray(frames, dtype=np.int8) if has_fr else Types.EMPTY_I8
        view = BlSeqsView(Native.ptr(s_c), len(s_c), Native.ptr(o_c), Native.ptr(l_c), len(o_c))
        out_seqs, out_offs, out_lens = BlBuf(), BlBuf(), BlBuf()
        cls._lib().bl_seqs_translate(
            view,
            Native.ptr(fr_c),
            int(has_fr),
            Native.ptr(char_map),
            Native.ptr(codon_map),
            int(stop_byte),
            int(bool(to_stop)),
            ctypes.byref(out_seqs),
            ctypes.byref(out_offs),
            ctypes.byref(out_lens),
        )
        t = Native.take_array
        return t(out_seqs, np.uint8), t(out_offs, np.int32), t(out_lens, np.int32)

    # Seeders & Sketchers ----------------------------------------------------------------------------------------------
    @classmethod
    def _extract_seeds_common(
        cls,
        fn: Any,
        seqs_batch: Any,
        k: int,
        param: int,
        canonical: bool,
        hasher_kind: int,
        alphabet: Any,
        seq_hasher: Any,
        out_cls: type[Any],
    ) -> Any:
        res = BlSeedsResult()
        fn(
            Native.seqs_view(seqs_batch),
            int(k),
            int(param),
            int(bool(canonical)),
            int(hasher_kind),
            len(alphabet.symbols),
            int(alphabet.bits_per_char),
            Native.ptr(alphabet.kmer_lut),
            Native.ptr(alphabet.comp_kmer_lut),
            Native.ptr(seq_hasher.seed_lut) if hasher_kind == cls.HASHER_SEQ else 0,
            Native.ptr(seq_hasher.comp_seed_lut) if (hasher_kind == cls.HASHER_SEQ and canonical) else 0,
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls, _is_canonical=bool(canonical))

    @classmethod
    def extract_minimizers(
        cls,
        seqs_batch: Any,
        k: int,
        w: int,
        canonical: bool,
        hasher_kind: int,
        alphabet: Any,
        seq_hasher: Any,
        out_cls: type[Any],
    ) -> Any:
        args = (seqs_batch, k, w, canonical, hasher_kind, alphabet, seq_hasher, out_cls)
        return cls._extract_seeds_common(cls._lib().bl_extract_minimizers, *args)

    @classmethod
    def extract_syncmers(
        cls,
        seqs_batch: Any,
        k: int,
        s: int,
        canonical: bool,
        hasher_kind: int,
        alphabet: Any,
        seq_hasher: Any,
        out_cls: type[Any],
    ) -> Any:
        args = (seqs_batch, k, s, canonical, hasher_kind, alphabet, seq_hasher, out_cls)
        return cls._extract_seeds_common(cls._lib().bl_extract_syncmers, *args)

    @classmethod
    def extract_randstrobes(
        cls,
        seqs_batch: Any,
        k: int,
        s: int,
        w_min: int,
        w_max: int,
        hasher_kind: int,
        alphabet: Any,
        seq_hasher: Any,
        out_cls: type[Any],
    ) -> Any:
        res = BlSeedsResult()
        cls._lib().bl_extract_randstrobes(
            Native.seqs_view(seqs_batch),
            int(k),
            int(s),
            int(w_min),
            int(w_max),
            int(hasher_kind),
            len(alphabet.symbols),
            int(alphabet.bits_per_char),
            Native.ptr(alphabet.kmer_lut),
            Native.ptr(seq_hasher.seed_lut) if hasher_kind == cls.HASHER_SEQ else 0,
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def _sketch_common(
        cls,
        fn: Any,
        seqs_batch: Any,
        k: int,
        param: int,
        canonical: bool,
        hasher_kind: int,
        alphabet: Any,
        seq_hasher: Any,
        out_cls: type[Any],
        quals: Types.UInt8Array | None,
        group_ids: Types.Int32Array | None,
        n_groups: int,
        min_count: int,
        min_base_qual: int,
        hash_seed: int,
    ) -> Any:
        q_c = (
            np.ascontiguousarray(quals, dtype=np.uint8).ravel()
            if (quals is not None and len(quals) > 0 and min_base_qual > 0)
            else None
        )
        g_c = np.ascontiguousarray(group_ids, dtype=np.int32).ravel() if group_ids is not None else None
        res = BlSketchesResult()
        fn(
            Native.seqs_view(seqs_batch),
            Native.ptr(q_c) if q_c is not None else 0,
            len(q_c) if q_c is not None else 0,
            Native.ptr(g_c) if g_c is not None else 0,
            int(n_groups),
            int(k),
            int(param),
            max(0, int(min_count)),
            max(0, min(93, int(min_base_qual))),
            int(hash_seed) & 0xFFFFFFFFFFFFFFFF,
            int(bool(canonical)),
            int(hasher_kind),
            len(alphabet.symbols),
            int(alphabet.bits_per_char),
            Native.ptr(alphabet.kmer_lut),
            Native.ptr(alphabet.comp_kmer_lut),
            Native.ptr(seq_hasher.seed_lut) if hasher_kind == cls.HASHER_SEQ else 0,
            Native.ptr(seq_hasher.comp_seed_lut) if (hasher_kind == cls.HASHER_SEQ and canonical) else 0,
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def sketch_fracminhash(
        cls,
        seqs_batch: Any,
        k: int,
        scaled: int,
        canonical: bool,
        hasher_kind: int,
        alphabet: Any,
        seq_hasher: Any,
        out_cls: type[Any],
        *,
        quals: Types.UInt8Array | None = None,
        group_ids: Types.Int32Array | None = None,
        n_groups: int = 0,
        min_count: int = 1,
        min_base_qual: int = 0,
        hash_seed: int = 0,
    ) -> Any:
        a = (seqs_batch, k, scaled, canonical, hasher_kind, alphabet, seq_hasher, out_cls)
        b = (quals, group_ids, n_groups, min_count, min_base_qual, hash_seed)
        return cls._sketch_common(cls._lib().bl_sketch_fracminhash, *a, *b)

    @classmethod
    def sketch_minhash(
        cls,
        seqs_batch: Any,
        k: int,
        num_hashes: int,
        canonical: bool,
        hasher_kind: int,
        alphabet: Any,
        seq_hasher: Any,
        out_cls: type[Any],
        *,
        quals: Types.UInt8Array | None = None,
        group_ids: Types.Int32Array | None = None,
        n_groups: int = 0,
        min_count: int = 1,
        min_base_qual: int = 0,
        hash_seed: int = 0,
    ) -> Any:
        a = (seqs_batch, k, num_hashes, canonical, hasher_kind, alphabet, seq_hasher, out_cls)
        b = (quals, group_ids, n_groups, min_count, min_base_qual, hash_seed)
        return cls._sketch_common(cls._lib().bl_sketch_minhash, *a, *b)

    @classmethod
    def sketch_metrics_matrix(
        cls,
        q_sketches: Any,
        t_sketches: Any,
        k: int,
        metric_id: int,
    ) -> Types.Float64Array[int, int]:
        nq, nt = len(q_sketches.offsets), len(t_sketches.offsets)
        out = np.zeros((nq, nt), dtype=np.float64)
        if nq > 0 and nt > 0:
            cls._lib().bl_u64_sets_metrics_matrix(
                Native.ragged_view(q_sketches),
                Native.ragged_view(t_sketches),
                int(k),
                int(metric_id),
                Native.ptr(out),
            )
        return out

    @classmethod
    def sketch_filter_pairs(
        cls,
        q_sketches: Any,
        t_sketches: Any,
        k: int,
        metric_id: int,
        min_similarity: float,
        min_shared: int,
        upper_triangle: bool,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.Float64Array]:
        res = BlPairsResult()
        cls._lib().bl_u64_sets_filter_pairs(
            Native.ragged_view(q_sketches),
            Native.ragged_view(t_sketches),
            int(k),
            int(metric_id),
            float(min_similarity),
            int(min_shared),
            int(bool(upper_triangle)),
            ctypes.byref(res),
        )
        return Native.take_pairs(res, np.uint32, np.float64)

    # 1-Pass Parallel Sequence Clustering (`seq/cluster.rs`) -----------------------------------------------------------
    @classmethod
    def cluster_filter_sketch_edges(
        cls,
        u_indices: Types.UInt32Array,
        v_indices: Types.UInt32Array,
        sims: Types.Float64Array,
        seq_lengths: Types.Int32Array,
        min_coverage: float,
        cov_mode: int,
        weight_scale: float,
        pack_weights: bool,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        res = BlPairsResult()
        p = Native.ptr
        cls._lib().bl_cluster_filter_sketch_edges(
            len(u_indices),
            p(u_indices),
            p(v_indices),
            p(sims),
            len(seq_lengths),
            p(seq_lengths),
            float(min_coverage),
            int(cov_mode),
            float(weight_scale),
            int(bool(pack_weights)),
            ctypes.byref(res),
        )
        return Native.take_pairs(res, np.uint32, np.uint32)

    @classmethod
    def cluster_filter_seed_anchors(
        cls,
        q_indices: Types.UInt32Array,
        t_indices: Types.UInt32Array,
        anchor_scores: Types.UInt32Array,
        seed_counts: Types.Int32Array,
        seq_lengths: Types.Int32Array,
        metric_id: int,
        min_shared_seeds: int,
        min_similarity: float,
        min_coverage: float,
        cov_mode: int,
        weight_scale: float,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        res = BlPairsResult()
        p = Native.ptr
        cls._lib().bl_cluster_filter_seed_anchors(
            len(q_indices),
            p(q_indices),
            p(t_indices),
            p(anchor_scores),
            len(seq_lengths),
            p(seed_counts),
            p(seq_lengths),
            int(metric_id),
            int(min_shared_seeds),
            float(min_similarity),
            float(min_coverage),
            int(cov_mode),
            float(weight_scale),
            ctypes.byref(res),
        )
        return Native.take_pairs(res, np.uint32, np.uint32)

    @classmethod
    def cluster_upper_triangle_pairs(
        cls, seq_lengths: Types.Int32Array, min_coverage: float, cov_mode: int
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        res = BlPairsResult()
        cls._lib().bl_cluster_upper_triangle_pairs(
            len(seq_lengths), Native.ptr(seq_lengths), float(min_coverage), int(cov_mode), ctypes.byref(res)
        )
        u, v, _ = Native.take_pairs(res, np.uint32, np.float64)
        return u, v

    @classmethod
    def cluster_cross_pairs(
        cls,
        q_lengths: Types.Int32Array,
        t_lengths: Types.Int32Array,
        min_coverage: float,
        cov_mode: int,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        res = BlPairsResult()
        cls._lib().bl_cluster_cross_pairs(
            len(q_lengths),
            Native.ptr(q_lengths),
            len(t_lengths),
            Native.ptr(t_lengths),
            float(min_coverage),
            int(cov_mode),
            ctypes.byref(res),
        )
        u, v, _ = Native.take_pairs(res, np.uint32, np.float64)
        return u, v

    @classmethod
    def cluster_sketch_matrix_pairs(
        cls,
        u_indices: Types.UInt32Array,
        v_indices: Types.UInt32Array,
        sims: Types.Float64Array,
        q_lengths: Types.Int32Array,
        t_lengths: Types.Int32Array,
        min_coverage: float,
        cov_mode: int,
        is_self: bool,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        res = BlPairsResult()
        p = Native.ptr
        cls._lib().bl_cluster_sketch_matrix_pairs(
            len(u_indices),
            p(u_indices),
            p(v_indices),
            p(sims),
            len(q_lengths),
            p(q_lengths),
            len(t_lengths),
            p(t_lengths),
            float(min_coverage),
            int(cov_mode),
            int(bool(is_self)),
            ctypes.byref(res),
        )
        return Native.take_pairs(res, np.int32, np.float64)

    @classmethod
    def cluster_seed_matrix_pairs(
        cls,
        q_indices: Types.UInt32Array,
        t_indices: Types.UInt32Array,
        anchor_scores: Types.UInt32Array,
        q_seed_counts: Types.Int32Array,
        q_lengths: Types.Int32Array,
        t_seed_counts: Types.Int32Array,
        t_lengths: Types.Int32Array,
        metric_id: int,
        min_shared_seeds: int,
        min_similarity: float,
        min_coverage: float,
        cov_mode: int,
        is_self: bool,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        res = BlPairsResult()
        p = Native.ptr
        cls._lib().bl_cluster_seed_matrix_pairs(
            len(q_indices),
            p(q_indices),
            p(t_indices),
            p(anchor_scores),
            len(q_lengths),
            p(q_seed_counts),
            p(q_lengths),
            len(t_lengths),
            p(t_seed_counts),
            p(t_lengths),
            int(metric_id),
            int(min_shared_seeds),
            float(min_similarity),
            float(min_coverage),
            int(cov_mode),
            int(bool(is_self)),
            ctypes.byref(res),
        )
        return Native.take_pairs(res, np.int32, np.float64)

    @staticmethod
    def _make_cluster_aln_view(
        alns: Any,
        q_lengths: Types.Int32Array,
        q_self_scores: Types.Int32Array | None,
        t_lengths: Types.Int32Array,
        t_self_scores: Types.Int32Array | None,
        lambda_: float,
        ln_k: float,
        metric_id: int,
        min_identity: float,
        min_coverage: float,
        cov_mode: int,
        min_score: int,
        min_bitscore: float,
    ) -> BlClusterAlnView:
        p = Native.ptr
        qi, ti = alns.query_intervals, alns.target_intervals
        return BlClusterAlnView(
            n_pairs=len(alns),
            u_ptr=p(alns.query_indices),
            v_ptr=p(alns.target_indices),
            scores_ptr=p(alns.scores),
            matches_ptr=p(alns.matches),
            mismatches_ptr=p(alns.mismatches),
            gaps_ptr=p(alns.gaps),
            q_starts_ptr=p(qi.starts),
            q_ends_ptr=p(qi.ends),
            t_starts_ptr=p(ti.starts),
            t_ends_ptr=p(ti.ends),
            n_q=len(q_lengths),
            q_lengths_ptr=p(q_lengths),
            q_self_scores_ptr=p(q_self_scores) if q_self_scores is not None else 0,
            n_t=len(t_lengths),
            t_lengths_ptr=p(t_lengths),
            t_self_scores_ptr=p(t_self_scores) if t_self_scores is not None else 0,
            lambda_=float(lambda_),
            ln_k=float(ln_k),
            min_identity=float(min_identity),
            min_coverage=float(min_coverage),
            min_bitscore=float(min_bitscore),
            metric_id=int(metric_id),
            cov_mode=int(cov_mode),
            min_score=int(min_score),
        )

    @classmethod
    def cluster_filter_alignments(
        cls,
        alns: Any,
        seq_lengths: Types.Int32Array,
        self_scores: Types.Int32Array | None,
        lambda_: float,
        ln_k: float,
        metric_id: int,
        min_identity: float,
        min_coverage: float,
        cov_mode: int,
        min_score: int,
        min_bitscore: float,
        weight_scale: float,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.UInt32Array]:
        thr = (lambda_, ln_k, metric_id, min_identity, min_coverage, cov_mode, min_score, min_bitscore)
        view = cls._make_cluster_aln_view(alns, seq_lengths, self_scores, seq_lengths, self_scores, *thr)
        res = BlPairsResult()
        cls._lib().bl_cluster_filter_alignments(ctypes.byref(view), float(weight_scale), ctypes.byref(res))
        return Native.take_pairs(res, np.uint32, np.uint32)

    @classmethod
    def cluster_alignment_matrix_pairs(
        cls,
        alns: Any,
        q_lengths: Types.Int32Array,
        q_self_scores: Types.Int32Array | None,
        t_lengths: Types.Int32Array,
        t_self_scores: Types.Int32Array | None,
        lambda_: float,
        ln_k: float,
        metric_id: int,
        min_identity: float,
        min_coverage: float,
        cov_mode: int,
        min_score: int,
        min_bitscore: float,
        is_self: bool,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Float64Array]:
        thr = (lambda_, ln_k, metric_id, min_identity, min_coverage, cov_mode, min_score, min_bitscore)
        view = cls._make_cluster_aln_view(alns, q_lengths, q_self_scores, t_lengths, t_self_scores, *thr)
        res = BlPairsResult()
        cls._lib().bl_cluster_alignment_matrix_pairs(ctypes.byref(view), int(bool(is_self)), ctypes.byref(res))
        return Native.take_pairs(res, np.int32, np.float64)

    @classmethod
    def cluster_candidate_csr(
        cls,
        n_nodes: int,
        u_indices: Types.UInt32Array,
        v_indices: Types.UInt32Array,
        diag_offsets: Types.Int32Array,
        strands: Types.Int8Array | None = None,
        seq_lengths: Types.Int32Array | None = None,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.Int32Array, Types.Int8Array]:
        res = BlCandCsrResult()
        p = Native.ptr
        st_arr = np.ascontiguousarray(strands, dtype=np.int8) if strands is not None and len(strands) > 0 else None
        sl_arr = (
            np.ascontiguousarray(seq_lengths, dtype=np.int32)
            if seq_lengths is not None and len(seq_lengths) > 0
            else None
        )
        cls._lib().bl_cluster_candidate_csr(
            int(n_nodes),
            len(u_indices),
            p(u_indices),
            p(v_indices),
            p(diag_offsets),
            p(st_arr) if st_arr is not None else 0,
            p(sl_arr) if sl_arr is not None else 0,
            ctypes.byref(res),
        )
        t = Native.take_array
        return t(res.indptr, np.uint32), t(res.targets, np.uint32), t(res.offsets, np.int32), t(res.strands, np.int8)

    @classmethod
    def align_greedy_cluster(
        cls,
        seqs: Any,
        *,
        has_prefilter: bool,
        use_seeded_guide: bool,
        cand_indptr: Types.UInt32Array,
        cand_targets: Types.UInt32Array,
        cand_offsets: Types.Int32Array,
        cand_strands: Types.Int8Array | None = None,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
        gap_open: int,
        gap_extend: int,
        k: int,
        block_size: int,
        z_drop: int,
        mode_id: int,
        both_strands: bool,
        lambda_: float,
        ln_k: float,
        metric_id: int,
        min_identity: float,
        min_coverage: float,
        cov_mode: int,
        min_score: int,
        min_bitscore: float,
        out_cls: type[Any],
    ) -> Any:
        res = BlGreedyClustersResult()
        p = Native.ptr
        cs_arr = (
            np.ascontiguousarray(cand_strands, dtype=np.int8)
            if cand_strands is not None and len(cand_strands) > 0
            else None
        )
        cls._lib().bl_align_greedy_cluster(
            Native.seqs_view(seqs),
            int(bool(has_prefilter)),
            int(bool(use_seeded_guide)),
            p(cand_indptr),
            len(cand_targets),
            p(cand_targets),
            p(cand_offsets),
            p(cs_arr) if cs_arr is not None else 0,
            p(lut),
            p(comp_lut),
            int(gap_open),
            int(gap_extend),
            int(k),
            int(block_size),
            int(z_drop),
            int(mode_id),
            int(bool(both_strands)),
            float(lambda_),
            float(ln_k),
            int(metric_id),
            float(min_identity),
            float(min_coverage),
            int(cov_mode),
            int(min_score),
            float(min_bitscore),
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def seqs_deduplicate(
        cls,
        seqs: Any,
        base: Any | None,
        uppercase: bool,
    ) -> tuple[
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
    ]:
        res = BlSeqsDedupResult()
        cls._lib().bl_seqs_deduplicate(
            Native.seqs_view(seqs),
            int(base is not None),
            Native.seqs_view(base) if base is not None else Native.empty_seqs_view(),
            int(bool(uppercase)),
            ctypes.byref(res),
        )
        return (
            Native.take_array(res.seqs, np.uint8),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
            Native.take_array(res.new_first_indices, np.uint32),
            Native.take_array(res.inverse_ids, np.uint32),
            Native.take_array(res.counts, np.uint32),
        )

    @classmethod
    def seqs_self_scores(cls, seqs: Any, lut: Types.Int8Array[int, int]) -> Types.Int32Array:
        if (n := len(seqs)) == 0:
            return Types.EMPTY_I32
        out = np.zeros(n, dtype=np.int32)
        cls._lib().bl_seqs_self_scores(Native.seqs_view(seqs), Native.ptr(lut), Native.ptr(out))
        return out

    # Genomes Synteny CSR Builders -------------------------------------------------------------------------------------
    @classmethod
    def genomes_resolve_cluster_ids(
        cls,
        cluster_ids: Types.Int64Array,
        assign_singletons: bool,
    ) -> Types.UInt32Array:
        c_arr = np.ascontiguousarray(cluster_ids, dtype=np.int64).ravel()
        n = len(c_arr)
        if n == 0:
            return Types.EMPTY_U32
        out = np.zeros(n, dtype=np.uint32)
        cls._lib().bl_genomes_resolve_cluster_ids(Native.ptr(c_arr), n, int(bool(assign_singletons)), Native.ptr(out))
        return out

    @classmethod
    def genomes_build_projected(
        cls,
        starts: Types.Int64Array,
        ends: Types.Int64Array,
        strands: Types.Int8Array,
        ids: Types.UInt32Array,
        is_partial: Types.BoolArray,
        is_frameshifted: Types.BoolArray,
        is_split: Types.BoolArray,
        is_pseudo: Types.BoolArray,
        contig_indices: Types.UInt32Array,
        asm_contig_offsets: Types.UInt32Array,
        contig_lengths: Types.Int64Array | None = None,
        circular: Types.BoolArray | None = None,
        c_edge_indptr: Types.UInt32Array | None = None,
        c_edge_targets: Types.UInt32Array | None = None,
        c_edge_types: Types.UInt32Array | None = None,
        c_edge_overlaps: Types.Int32Array | None = None,
        *,
        max_bridge_bp: int = 10_000,
        max_bridge_hops: int = 8,
        max_cross_gap: int | None = None,
        expand_twins: bool = True,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
        Types.UInt32Array,
    ]:
        n = len(starts)
        n_asm = max(len(asm_contig_offsets) - 1, 0)
        n_contigs = int(asm_contig_offsets[-1]) if n_asm > 0 else 0
        if n == 0 or n_asm == 0 or n_contigs == 0:
            e = Types.EMPTY_U32
            g_offs = Types.ZERO_INDPTR_U32 if n_asm == 0 else np.zeros(n_asm + 1, dtype=np.uint32)
            return e, g_offs, e, Types.ZERO_INDPTR_U32, e, e

        as_c, p, t = np.ascontiguousarray, Native.ptr, Native.take_array
        p_u8, f_u8, s_u8, ps_u8 = (as_c(x, dtype=np.uint8) for x in (is_partial, is_frameshifted, is_split, is_pseudo))
        c_idx, a_offs = as_c(contig_indices, dtype=np.uint32), as_c(asm_contig_offsets, dtype=np.uint32)
        c_lens_arr = as_c(contig_lengths, dtype=np.int64) if contig_lengths is not None else None
        circ_arr = as_c(circular, dtype=np.uint8) if circular is not None else None
        cip_arr = as_c(c_edge_indptr, dtype=np.uint32) if c_edge_indptr is not None else None
        ctg_arr = as_c(c_edge_targets, dtype=np.uint32) if c_edge_targets is not None else None
        cet_arr = as_c(c_edge_types, dtype=np.uint32) if c_edge_types is not None else None
        cov_arr = as_c(c_edge_overlaps, dtype=np.int32) if c_edge_overlaps is not None else None
        n_ce = len(ctg_arr) if ctg_arr is not None else 0
        res = BlGenomesBuildResult()
        cls._lib().bl_genomes_build_projected(
            n,
            p(starts),
            p(ends),
            p(strands),
            p(ids),
            p(p_u8),
            p(f_u8),
            p(s_u8),
            p(ps_u8),
            p(c_idx),
            n_asm,
            p(a_offs),
            n_contigs,
            p(c_lens_arr) if c_lens_arr is not None and len(c_lens_arr) == n_contigs else 0,
            p(circ_arr) if circ_arr is not None and len(circ_arr) == n_contigs else 0,
            p(cip_arr) if cip_arr is not None and len(cip_arr) == n_contigs + 1 else 0,
            n_ce,
            p(ctg_arr) if ctg_arr is not None and n_ce > 0 else 0,
            p(cet_arr) if cet_arr is not None and n_ce > 0 else 0,
            p(cov_arr) if cov_arr is not None and n_ce > 0 else 0,
            int(max_bridge_bp),
            max(0, int(max_bridge_hops)),
            -1 if max_cross_gap is None else int(max_cross_gap),
            int(bool(expand_twins)),
            ctypes.byref(res),
        )
        u32 = np.uint32
        return (
            t(res.order, u32),
            t(res.genome_offsets, u32),
            t(res.node_types, u32),
            t(res.edge_indptr, u32),
            t(res.edge_targets, u32),
            t(res.edge_types, u32),
        )
