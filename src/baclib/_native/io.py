r"""Typed zero-copy Rust `SIMD` wrappers (`NativeIO`) for `FASTQ`, `FASTA`, `GenBank`, `GFF3`, `GFA`, and motif I/O."""

import ctypes
from collections.abc import Buffer, Sequence
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, BlSeqsView, Native
from baclib.types import Types


class BlFastqParseResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_fastq_read_*`."""

    _fields_ = (
        ("ok", ctypes.c_uint8),
        ("n_records", ctypes.c_size_t),
        ("max_id", ctypes.c_size_t),
        ("ids", BlBuf),
        ("seqs", BlBuf),
        ("quals", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlFastqReadCfg(ctypes.Structure):
    r"""C-ABI configuration struct for `bl_fastq_read_*` with optional dense or seeded Bloom sieving."""

    _keepalive: tuple[Any, ...]
    _fields_ = (
        ("flags", ctypes.c_uint8),
        ("seeder_kind", ctypes.c_uint8),
        ("hasher_kind", ctypes.c_uint8),
        ("n_syms", ctypes.c_uint8),
        ("bits_per_char", ctypes.c_uint8),
        ("phred_offset", ctypes.c_int32),
        ("max_records", ctypes.c_size_t),
        ("max_bases", ctypes.c_size_t),
        ("k", ctypes.c_size_t),
        ("w_or_s", ctypes.c_size_t),
        ("w_min", ctypes.c_size_t),
        ("w_max", ctypes.c_size_t),
        ("n_blocks", ctypes.c_size_t),
        ("num_hashes", ctypes.c_size_t),
        ("min_hits", ctypes.c_size_t),
        ("lut_ptr", ctypes.c_void_p),
        ("comp_lut_ptr", ctypes.c_void_p),
        ("seed_lut_ptr", ctypes.c_void_p),
        ("comp_seed_lut_ptr", ctypes.c_void_p),
        ("bloom_words_ptr", ctypes.c_void_p),
    )


class BlFastaParseResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_fasta_parse`."""

    _fields_ = (
        ("n_records", ctypes.c_size_t),
        ("max_id", ctypes.c_size_t),
        ("ids", BlBuf),
        ("seqs", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlAnnotatedParseResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_genbank_parse`, `bl_gff_parse_features`, and `bl_gff_parse_annotated`."""

    _fields_ = (
        ("status", ctypes.c_uint8),
        ("n_seqs", ctypes.c_size_t),
        ("max_seq_id", ctypes.c_size_t),
        ("seq_ids", BlBuf),
        ("seqs", BlBuf),
        ("seq_offsets", BlBuf),
        ("seq_lengths", BlBuf),
        ("circular", BlBuf),
        ("rec_feat_offsets", BlBuf),
        ("rec_feat_lengths", BlBuf),
        ("n_features", ctypes.c_size_t),
        ("feat_keys", BlBuf),
        ("starts", BlBuf),
        ("ends", BlBuf),
        ("strands", BlBuf),
        ("feat_qual_offsets", BlBuf),
        ("feat_qual_lengths", BlBuf),
        ("n_quals", ctypes.c_size_t),
        ("max_qual_key", ctypes.c_size_t),
        ("qual_keys", BlBuf),
        ("qual_values", BlBuf),
        ("qual_val_offsets", BlBuf),
        ("qual_val_lengths", BlBuf),
    )


class BlGfaParseResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_gfa_parse_block`."""

    _fields_ = (
        ("status", ctypes.c_uint8),
        ("n_segments", ctypes.c_size_t),
        ("max_sid", ctypes.c_size_t),
        ("seg_ids", BlBuf),
        ("seqs", BlBuf),
        ("seq_offsets", BlBuf),
        ("seq_lengths", BlBuf),
        ("seg_lengths", BlBuf),
        ("kmer_counts", BlBuf),
        ("depths", BlBuf),
        ("n_links", ctypes.c_size_t),
        ("sources", BlBuf),
        ("targets", BlBuf),
        ("src_revs", BlBuf),
        ("tgt_revs", BlBuf),
        ("weights", BlBuf),
        ("cigar_ops", BlBuf),
        ("cigar_offsets", BlBuf),
        ("cigar_lengths", BlBuf),
        ("n_paths", ctypes.c_size_t),
        ("max_pid", ctypes.c_size_t),
        ("path_ids", BlBuf),
        ("path_nodes", BlBuf),
        ("path_strands", BlBuf),
        ("path_offsets", BlBuf),
        ("path_lengths", BlBuf),
        ("has_colors", ctypes.c_uint8),
        ("n_color_classes", ctypes.c_size_t),
        ("num_colors", ctypes.c_size_t),
        ("color_ids", BlBuf),
        ("cs_offsets", BlBuf),
        ("cs_lengths", BlBuf),
        ("cs_indices", BlBuf),
    )


class BlMotifsParseResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_meme_parse` and `bl_transfac_parse`."""

    _fields_ = (
        ("status", ctypes.c_uint8),
        ("n_motifs", ctypes.c_size_t),
        ("k_alpha", ctypes.c_size_t),
        ("max_id", ctypes.c_size_t),
        ("ids", BlBuf),
        ("probs", BlBuf),
        ("log_odds", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
        ("symbols", BlBuf),
        ("background", BlBuf),
    )


class BlTsvCol(ctypes.Structure):
    r"""C-ABI descriptor for one columnar TSV field passed to `bl_tsv_format_batch`."""

    _fields_ = (
        ("kind", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("precision", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("stride", ctypes.c_uint32),
        ("data_ptr", ctypes.c_void_p),
        ("data_len", ctypes.c_size_t),
        ("offs_ptr", ctypes.c_void_p),
        ("lens_ptr", ctypes.c_void_p),
    )


@final
class NativeIO:
    r"""Static namespace wrapping `baclib-core` sequence & graph I/O codecs."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None
    FASTQ_FALLBACK: ClassVar[int] = 0
    FASTQ_OK: ClassVar[int] = 1
    FASTQ_ERR_MATE: ClassVar[int] = 2
    FASTQ_ERR_OVERFLOW: ClassVar[int] = 3
    FQ_TRUNC_ID: ClassVar[int] = 1
    FQ_UPPER: ClassVar[int] = 2
    FQ_INTERLEAVED: ClassVar[int] = 4
    FQ_VALIDATE_MATES: ClassVar[int] = 8
    FQ_REQUIRE_BOTH: ClassVar[int] = 16
    FQ_CANONICAL: ClassVar[int] = 32
    SIEVE_DENSE: ClassVar[int] = 0
    SIEVE_MINIMIZER: ClassVar[int] = 1
    SIEVE_SYNCMER: ClassVar[int] = 2
    SIEVE_RANDSTROBE: ClassVar[int] = 3

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeIO is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, f32 = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.c_float,
        )
        p_ann = ctypes.POINTER(BlAnnotatedParseResult)
        p_fq = ctypes.POINTER(BlFastqParseResult)
        p_rcfg = ctypes.POINTER(BlFastqReadCfg)
        p_mot = ctypes.POINTER(BlMotifsParseResult)
        p_sz = ctypes.POINTER(sz)
        return (
            ("bl_fastq_read_chunk", [vp, sz, u8, p_rcfg, p_sz, p_fq], None),
            ("bl_fastq_read_file", [vp, sz, p_rcfg, p_fq], None),
            ("bl_fastq_read_paired_chunk", [vp, sz, u8, vp, sz, u8, p_rcfg, p_sz, p_sz, p_fq], None),
            ("bl_fastq_read_paired_files", [vp, sz, vp, sz, p_rcfg, p_fq], None),
            ("bl_fastq_format_batch", [vp, sz, sz, vp, sz, vp, sz, vp, vp, u8, sz, u8, u8, u8], BlBuf),
            ("bl_fasta_parse", [vp, sz, u8, u8, sz, ctypes.POINTER(BlFastaParseResult)], None),
            ("bl_fasta_format_batch", [vp, sz, sz, vp, sz, vp, vp, u8, sz], BlBuf),
            ("bl_genbank_parse", [vp, sz, u8, sz, p_ann], None),
            ("bl_gff_parse_features", [vp, sz, sz, p_ann], None),
            ("bl_gff_parse_annotated", [vp, sz, u8, vp, sz, BlSeqsView, u8, p_ann], None),
            (
                "bl_gff_format_features",
                [vp, sz, vp, sz, u8, vp, sz, u8, vp, sz, sz, *[vp] * 6, sz, vp, sz, vp, sz, vp, vp],
                BlBuf,
            ),
            (
                "bl_gff_format_annotated",
                [
                    vp,
                    sz,
                    u8,
                    u8,
                    u8,
                    sz,
                    vp,
                    sz,
                    BlSeqsView,
                    vp,
                    vp,
                    vp,
                    sz,
                    *[vp] * 6,
                    sz,
                    vp,
                    sz,
                    vp,
                    sz,
                    vp,
                    vp,
                ],
                BlBuf,
            ),
            ("bl_gfa_parse_block", [vp, sz, u8, ctypes.POINTER(BlGfaParseResult)], None),
            (
                "bl_gfa_format_graph",
                [
                    vp,
                    sz,
                    u8,
                    u8,
                    sz,
                    vp,
                    sz,
                    BlSeqsView,
                    vp,
                    vp,
                    vp,
                    u8,
                    vp,
                    vp,
                    sz,
                    vp,
                    sz,
                    vp,
                    sz,
                    *[vp] * 3,
                    sz,
                    vp,
                    vp,
                    sz,
                    vp,
                    sz,
                    vp,
                    sz,
                    vp,
                    vp,
                    vp,
                ],
                BlBuf,
            ),
            ("bl_meme_parse", [vp, sz, f32, sz, p_mot], None),
            ("bl_meme_format", [vp, sz, sz, vp, sz, vp, vp, vp, sz, vp, u8], BlBuf),
            ("bl_transfac_parse", [vp, sz, f32, sz, p_mot], None),
            ("bl_transfac_format", [vp, sz, sz, vp, sz, vp, vp, vp, sz, f32], BlBuf),
            ("bl_tsv_format_batch", [ctypes.POINTER(BlTsvCol), sz, sz, vp, sz, vp, sz], BlBuf),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    # FASTQ & FASTA ----------------------------------------------------------------------------------------------------
    @staticmethod
    def _unpack_fastq_result(
        res: BlFastqParseResult,
    ) -> tuple[int, int, int, Types.UInt8Array, Types.UInt8Array, Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        t = Native.take_array
        ids = t(res.ids, np.uint8)
        seqs = t(res.seqs, np.uint8)
        quals = t(res.quals, np.uint8)
        offs = t(res.offsets, np.int32)
        lens = t(res.lengths, np.int32)
        status, n_recs = int(res.ok), int(res.n_records)
        if status != NativeIO.FASTQ_OK or n_recs == 0:
            e_u8, e_i32 = Types.EMPTY_U8, Types.EMPTY_I32
            return status, n_recs, int(res.max_id), e_u8, e_u8, e_u8, e_i32, e_i32
        return status, n_recs, int(res.max_id), ids, seqs, quals, offs, lens

    @staticmethod
    def make_read_cfg(
        flags: int,
        phred_offset: int,
        max_records: int = 0,
        max_bases: int = 0,
        *,
        seeder_kind: int = 0,
        hasher_kind: int = 0,
        n_syms: int = 0,
        bits_per_char: int = 0,
        k: int = 0,
        w_or_s: int = 0,
        w_min: int = 0,
        w_max: int = 0,
        lut: Types.UInt8Array | None = None,
        comp_lut: Types.UInt8Array | None = None,
        seed_lut: Types.UInt64Array | None = None,
        comp_seed_lut: Types.UInt64Array | None = None,
        bloom_words: Types.UInt64Array | None = None,
        n_blocks: int = 0,
        num_hashes: int = 0,
        min_hits: int = 0,
    ) -> BlFastqReadCfg:
        use_bloom = bloom_words is not None and min_hits > 0
        canon = bool(flags & NativeIO.FQ_CANONICAL)
        cfg = BlFastqReadCfg(
            flags=int(flags),
            seeder_kind=int(seeder_kind) if use_bloom else 0,
            hasher_kind=int(hasher_kind) if use_bloom else 0,
            n_syms=int(n_syms) if use_bloom else 0,
            bits_per_char=int(bits_per_char) if use_bloom else 0,
            phred_offset=int(phred_offset),
            max_records=max(0, int(max_records)),
            max_bases=max(0, int(max_bases)),
            k=int(k) if use_bloom else 0,
            w_or_s=int(w_or_s) if use_bloom else 0,
            w_min=int(w_min) if use_bloom else 0,
            w_max=int(w_max) if use_bloom else 0,
            n_blocks=int(n_blocks) if use_bloom else 0,
            num_hashes=int(num_hashes) if use_bloom else 0,
            min_hits=int(min_hits) if use_bloom else 0,
            lut_ptr=Native.ptr(lut) if use_bloom and lut is not None else 0,
            comp_lut_ptr=Native.ptr(comp_lut) if use_bloom and canon and comp_lut is not None else 0,
            seed_lut_ptr=Native.ptr(seed_lut) if use_bloom and seed_lut is not None else 0,
            comp_seed_lut_ptr=Native.ptr(comp_seed_lut) if use_bloom and canon and comp_seed_lut is not None else 0,
            bloom_words_ptr=Native.ptr(bloom_words) if use_bloom and bloom_words is not None else 0,
        )
        cfg._keepalive = (lut, comp_lut, seed_lut, comp_seed_lut, bloom_words)
        return cfg

    @classmethod
    def fastq_read_chunk(
        cls, u8_buf: Types.UInt8Array, eof: bool, cfg: BlFastqReadCfg
    ) -> tuple[
        tuple[int, int, int, Types.UInt8Array, Types.UInt8Array, Types.UInt8Array, Types.Int32Array, Types.Int32Array],
        int,
    ]:
        res, consumed = BlFastqParseResult(), ctypes.c_size_t(0)
        cls._lib().bl_fastq_read_chunk(
            Native.ptr(u8_buf),
            len(u8_buf),
            int(bool(eof)),
            ctypes.byref(cfg),
            ctypes.byref(consumed),
            ctypes.byref(res),
        )
        return cls._unpack_fastq_result(res), int(consumed.value)

    @classmethod
    def fastq_read_file(
        cls, path_bytes: bytes, cfg: BlFastqReadCfg
    ) -> tuple[int, int, int, Types.UInt8Array, Types.UInt8Array, Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        pb = np.frombuffer(path_bytes, dtype=np.uint8)
        res = BlFastqParseResult()
        cls._lib().bl_fastq_read_file(Native.ptr(pb), len(pb), ctypes.byref(cfg), ctypes.byref(res))
        return cls._unpack_fastq_result(res)

    @classmethod
    def fastq_read_paired_chunk(
        cls,
        u8_buf1: Types.UInt8Array,
        eof1: bool,
        u8_buf2: Types.UInt8Array,
        eof2: bool,
        cfg: BlFastqReadCfg,
    ) -> tuple[
        tuple[int, int, int, Types.UInt8Array, Types.UInt8Array, Types.UInt8Array, Types.Int32Array, Types.Int32Array],
        int,
        int,
    ]:
        res, c1, c2 = BlFastqParseResult(), ctypes.c_size_t(0), ctypes.c_size_t(0)
        cls._lib().bl_fastq_read_paired_chunk(
            Native.ptr(u8_buf1),
            len(u8_buf1),
            int(bool(eof1)),
            Native.ptr(u8_buf2),
            len(u8_buf2),
            int(bool(eof2)),
            ctypes.byref(cfg),
            ctypes.byref(c1),
            ctypes.byref(c2),
            ctypes.byref(res),
        )
        return cls._unpack_fastq_result(res), int(c1.value), int(c2.value)

    @classmethod
    def fastq_read_paired_files(
        cls, path1_bytes: bytes, path2_bytes: bytes, cfg: BlFastqReadCfg
    ) -> tuple[int, int, int, Types.UInt8Array, Types.UInt8Array, Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        pb1, pb2 = np.frombuffer(path1_bytes, dtype=np.uint8), np.frombuffer(path2_bytes, dtype=np.uint8)
        res = BlFastqParseResult()
        cls._lib().bl_fastq_read_paired_files(
            Native.ptr(pb1), len(pb1), Native.ptr(pb2), len(pb2), ctypes.byref(cfg), ctypes.byref(res)
        )
        return cls._unpack_fastq_result(res)

    @classmethod
    def fastq_format_batch(
        cls,
        ids_u8: Types.UInt8Array,
        n_recs: int,
        id_stride: int,
        seqs: Types.UInt8Array,
        quals: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        use_indices: bool,
        base_index: int,
        phred_offset: int,
        is_reads: bool,
        default_qual_ascii: int,
        *,
        as_buffer: bool = False,
    ) -> Buffer | bytes:
        buf = cls._lib().bl_fastq_format_batch(
            Native.ptr(ids_u8),
            int(n_recs),
            int(id_stride),
            Native.ptr(seqs),
            len(seqs),
            Native.ptr(quals),
            len(quals),
            Native.ptr(offsets),
            Native.ptr(lengths),
            int(bool(use_indices)),
            int(base_index),
            int(phred_offset),
            int(bool(is_reads)),
            int(default_qual_ascii),
        )
        return Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)

    @classmethod
    def fasta_parse(
        cls,
        u8_buf: Types.UInt8Array,
        truncate_id: bool,
        uppercase: bool,
        max_records: int,
    ) -> tuple[int, int, Types.UInt8Array, Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        res = BlFastaParseResult()
        cls._lib().bl_fasta_parse(
            Native.ptr(u8_buf),
            len(u8_buf),
            int(bool(truncate_id)),
            int(bool(uppercase)),
            int(max_records),
            ctypes.byref(res),
        )
        t = Native.take_array
        ids = t(res.ids, np.uint8)
        seqs = t(res.seqs, np.uint8)
        offs = t(res.offsets, np.int32)
        lens = t(res.lengths, np.int32)
        n_recs = int(res.n_records)
        if n_recs == 0:
            e_u8, e_i32 = Types.EMPTY_U8, Types.EMPTY_I32
            return 0, 1, e_u8, e_u8, e_i32, e_i32
        return n_recs, int(res.max_id), ids, seqs, offs, lens

    @classmethod
    def fasta_format_batch(
        cls,
        ids_u8: Types.UInt8Array,
        n_recs: int,
        id_stride: int,
        seqs: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        use_indices: bool,
        base_index: int,
        *,
        as_buffer: bool = False,
    ) -> Buffer | bytes:
        buf = cls._lib().bl_fasta_format_batch(
            Native.ptr(ids_u8),
            int(n_recs),
            int(id_stride),
            Native.ptr(seqs),
            len(seqs),
            Native.ptr(offsets),
            Native.ptr(lengths),
            int(bool(use_indices)),
            int(base_index),
        )
        return Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)

    # GenBank & GFF3 ---------------------------------------------------------------------------------------------------
    @staticmethod
    def _unpack_annotated_result(
        res: BlAnnotatedParseResult,
    ) -> tuple[
        int,
        int,
        int,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.BoolArray,
        Types.Int32Array,
        Types.Int32Array,
        int,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.Int32Array,
        Types.Int32Array,
        int,
        int,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        t = Native.take_array
        return (
            int(res.status),
            int(res.n_seqs),
            max(int(res.max_seq_id), 1),
            t(res.seq_ids, np.uint8),
            t(res.seqs, np.uint8),
            t(res.seq_offsets, np.int32),
            t(res.seq_lengths, np.int32),
            t(res.circular, np.bool_),
            t(res.rec_feat_offsets, np.int32),
            t(res.rec_feat_lengths, np.int32),
            int(res.n_features),
            t(res.feat_keys, np.uint8),
            t(res.starts, np.int32),
            t(res.ends, np.int32),
            t(res.strands, np.int8),
            t(res.feat_qual_offsets, np.int32),
            t(res.feat_qual_lengths, np.int32),
            int(res.n_quals),
            max(int(res.max_qual_key), 1),
            t(res.qual_keys, np.uint8),
            t(res.qual_values, np.uint8),
            t(res.qual_val_offsets, np.int32),
            t(res.qual_val_lengths, np.int32),
        )

    @classmethod
    def genbank_parse(cls, u8_buf: Types.UInt8Array, uppercase: bool, max_records: int) -> tuple[Any, ...]:
        res = BlAnnotatedParseResult()
        cls._lib().bl_genbank_parse(
            Native.ptr(u8_buf), len(u8_buf), int(bool(uppercase)), int(max_records), ctypes.byref(res)
        )
        return cls._unpack_annotated_result(res)

    @classmethod
    def gff_parse_features(cls, u8_buf: Types.UInt8Array, max_records: int) -> tuple[Any, ...]:
        res = BlAnnotatedParseResult()
        cls._lib().bl_gff_parse_features(Native.ptr(u8_buf), len(u8_buf), int(max_records), ctypes.byref(res))
        return cls._unpack_annotated_result(res)

    @classmethod
    def gff_parse_annotated(
        cls,
        u8_buf: Types.UInt8Array,
        ext_seqs: Any | None,
        uppercase: bool,
    ) -> tuple[Any, ...]:
        res = BlAnnotatedParseResult()
        if ext_seqs is not None and len(ext_seqs) > 0:
            n_ext = len(ext_seqs.ids)
            stride = max(int(ext_seqs.ids.dtype.itemsize), 1)
            ids_u8 = np.ascontiguousarray(ext_seqs.ids).view(np.uint8).reshape(n_ext, stride)
            view = Native.seqs_view(ext_seqs)
            has_ext = 1
        else:
            stride = 0
            ids_u8 = Types.EMPTY_U8
            view = Native.empty_seqs_view()
            has_ext = 0 if ext_seqs is None else 1
        cls._lib().bl_gff_parse_annotated(
            Native.ptr(u8_buf),
            len(u8_buf),
            has_ext,
            Native.ptr(ids_u8),
            stride,
            view,
            int(bool(uppercase)),
            ctypes.byref(res),
        )
        return cls._unpack_annotated_result(res)

    @classmethod
    def gff_format_features(
        cls,
        seqid: bytes,
        source: bytes,
        score_override: bytes | None,
        phase_override: bytes | None,
        features: Any,
        *,
        as_buffer: bool = False,
    ) -> Buffer | bytes:
        n_f = len(features)
        if n_f == 0:
            return b""
        seq_arr = np.frombuffer(seqid, dtype=np.uint8)
        src_arr = np.frombuffer(source, dtype=np.uint8)
        sc_arr = np.frombuffer(score_override, dtype=np.uint8) if score_override is not None else Types.EMPTY_U8
        ph_arr = np.frombuffer(phase_override, dtype=np.uint8) if phase_override is not None else Types.EMPTY_U8
        quals = features.qualifiers
        n_q = len(quals.keys)
        qk_stride = max(int(quals.keys.dtype.itemsize), 1) if n_q > 0 else 0
        qk_u8 = np.ascontiguousarray(quals.keys).view(np.uint8) if n_q > 0 else Types.EMPTY_U8
        ivs = features.intervals
        buf = cls._lib().bl_gff_format_features(
            Native.ptr(seq_arr),
            len(seq_arr),
            Native.ptr(src_arr),
            len(src_arr),
            int(score_override is not None),
            Native.ptr(sc_arr),
            len(sc_arr),
            int(phase_override is not None),
            Native.ptr(ph_arr),
            len(ph_arr),
            n_f,
            Native.ptr(features.keys),
            Native.ptr(ivs.starts),
            Native.ptr(ivs.ends),
            Native.ptr(ivs.strands),
            Native.ptr(features.offsets),
            Native.ptr(features.lengths),
            n_q,
            Native.ptr(qk_u8),
            qk_stride,
            Native.ptr(quals.values),
            len(quals.values),
            Native.ptr(quals.offsets),
            Native.ptr(quals.lengths),
        )
        return Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)

    @classmethod
    def gff_format_annotated(
        cls,
        ann: Any,
        source: bytes,
        include_header: bool,
        include_fasta: bool,
        emit_region_features: bool,
        *,
        as_buffer: bool = False,
    ) -> Buffer | bytes:
        n_s = len(ann)
        src_arr = np.frombuffer(source, dtype=np.uint8)
        sid_stride = max(int(ann.seqs.ids.dtype.itemsize), 1) if n_s > 0 else 0
        sids_u8 = np.ascontiguousarray(ann.seqs.ids).view(np.uint8) if n_s > 0 else Types.EMPTY_U8
        circ_u8 = np.ascontiguousarray(ann.circular, dtype=np.uint8)
        feats = ann.features
        n_f = len(feats)
        quals = feats.qualifiers
        n_q = len(quals.keys)
        qk_stride = max(int(quals.keys.dtype.itemsize), 1) if n_q > 0 else 0
        qk_u8 = np.ascontiguousarray(quals.keys).view(np.uint8) if n_q > 0 else Types.EMPTY_U8
        ivs = feats.intervals
        buf = cls._lib().bl_gff_format_annotated(
            Native.ptr(src_arr),
            len(src_arr),
            int(bool(include_header)),
            int(bool(include_fasta)),
            int(bool(emit_region_features)),
            n_s,
            Native.ptr(sids_u8),
            sid_stride,
            Native.seqs_view(ann.seqs),
            Native.ptr(circ_u8),
            Native.ptr(ann.offsets),
            Native.ptr(ann.lengths),
            n_f,
            Native.ptr(feats.keys),
            Native.ptr(ivs.starts),
            Native.ptr(ivs.ends),
            Native.ptr(ivs.strands),
            Native.ptr(feats.offsets),
            Native.ptr(feats.lengths),
            n_q,
            Native.ptr(qk_u8),
            qk_stride,
            Native.ptr(quals.values),
            len(quals.values),
            Native.ptr(quals.offsets),
            Native.ptr(quals.lengths),
        )
        return Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)

    # GFA v1.0 / v1.1 --------------------------------------------------------------------------------------------------
    @classmethod
    def gfa_parse_block(cls, u8_buf: Types.UInt8Array, uppercase: bool) -> tuple[Any, ...]:
        res = BlGfaParseResult()
        cls._lib().bl_gfa_parse_block(Native.ptr(u8_buf), len(u8_buf), int(bool(uppercase)), ctypes.byref(res))
        t = Native.take_array
        return (
            int(res.status),
            int(res.n_segments),
            max(int(res.max_sid), 1),
            t(res.seg_ids, np.uint8),
            t(res.seqs, np.uint8),
            t(res.seq_offsets, np.int32),
            t(res.seq_lengths, np.int32),
            t(res.seg_lengths, np.int32),
            t(res.kmer_counts, np.uint32),
            t(res.depths, np.float32),
            int(res.n_links),
            t(res.sources, np.int32),
            t(res.targets, np.int32),
            t(res.src_revs, np.uint8),
            t(res.tgt_revs, np.uint8),
            t(res.weights, np.uint32),
            t(res.cigar_ops, np.uint32),
            t(res.cigar_offsets, np.int32),
            t(res.cigar_lengths, np.int32),
            int(res.n_paths),
            max(int(res.max_pid), 1),
            t(res.path_ids, np.uint8),
            t(res.path_nodes, np.int32),
            t(res.path_strands, np.int8),
            t(res.path_offsets, np.int32),
            t(res.path_lengths, np.int32),
            bool(res.has_colors),
            int(res.n_color_classes),
            int(res.num_colors),
            t(res.color_ids, np.uint32),
            t(res.cs_offsets, np.int32),
            t(res.cs_lengths, np.int32),
            t(res.cs_indices, np.int32),
        )

    @classmethod
    def gfa_format_graph(
        cls,
        g: Any,
        version: bytes,
        deduplicate_twins: bool,
        write_walks: bool,
        *,
        as_buffer: bool = False,
    ) -> Buffer | bytes:
        ver_arr = np.frombuffer(version, dtype=np.uint8)
        n_v = int(g.num_nodes)
        if n_v == 0:
            buf = cls._lib().bl_gfa_format_graph(
                Native.ptr(ver_arr),
                len(ver_arr),
                int(bool(deduplicate_twins)),
                int(bool(write_walks)),
                0,
                0,
                0,
                Native.empty_seqs_view(),
                *([0] * 25),
            )
            return Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)

        segs = g.contigs
        sid_stride = max(int(segs.ids.dtype.itemsize), 1)
        sids_u8 = np.ascontiguousarray(segs.ids).view(np.uint8)
        seg_lens = np.ascontiguousarray(g.contig_lengths, dtype=np.int32)
        kcs = np.ascontiguousarray(g.kmer_counts, dtype=np.uint32)
        dps = np.ascontiguousarray(g.depths, dtype=np.float32)

        colored = bool(g._batch.is_colored)
        if colored:
            cids = np.ascontiguousarray(g.color_ids, dtype=np.uint32)
            cs = g._batch.color_sets
            cs_ip = np.ascontiguousarray(cs.indptr, dtype=np.int32)
            cs_idx = np.ascontiguousarray(cs.active_colors, dtype=np.int32)
        else:
            cids = Types.EMPTY_U32
            cs_ip = Types.EMPTY_I32
            cs_idx = Types.EMPTY_I32

        ip = np.ascontiguousarray(g.edge_indptr, dtype=np.uint32)
        tg = np.ascontiguousarray(g.edge_targets, dtype=np.uint32)
        et = np.ascontiguousarray(g.edge_types, dtype=np.uint32)
        cigs = g.edge_cigars
        c_ops = np.ascontiguousarray(cigs.ops, dtype=np.uint32)
        c_offs = np.ascontiguousarray(cigs.offsets, dtype=np.int32)
        c_lens = np.ascontiguousarray(cigs.lengths, dtype=np.int32)

        paths = g.paths
        n_p = len(paths)
        if n_p > 0:
            pid_stride = max(int(paths.ids.dtype.itemsize), 1)
            pids_u8 = np.ascontiguousarray(paths.ids).view(np.uint8)
            p_nodes = np.ascontiguousarray(paths.nodes, dtype=np.int32)
            p_strands = np.ascontiguousarray(paths.strands, dtype=np.int8)
            p_offs = np.ascontiguousarray(paths.offsets, dtype=np.int32)
            p_lens = np.ascontiguousarray(paths.lengths, dtype=np.int32)
        else:
            pid_stride = 0
            pids_u8 = Types.EMPTY_U8
            p_nodes = Types.EMPTY_I32
            p_strands = Types.EMPTY_I8
            p_offs = Types.EMPTY_I32
            p_lens = Types.EMPTY_I32

        buf = cls._lib().bl_gfa_format_graph(
            Native.ptr(ver_arr),
            len(ver_arr),
            int(bool(deduplicate_twins)),
            int(bool(write_walks)),
            n_v,
            Native.ptr(sids_u8),
            sid_stride,
            Native.seqs_view(segs),
            Native.ptr(seg_lens),
            Native.ptr(kcs),
            Native.ptr(dps),
            int(colored),
            Native.ptr(cids),
            Native.ptr(cs_ip),
            len(cs_ip),
            Native.ptr(cs_idx),
            len(cs_idx),
            Native.ptr(ip),
            len(tg),
            Native.ptr(tg),
            Native.ptr(et),
            Native.ptr(c_ops),
            len(c_ops),
            Native.ptr(c_offs),
            Native.ptr(c_lens),
            n_p,
            Native.ptr(pids_u8),
            pid_stride,
            Native.ptr(p_nodes),
            len(p_nodes),
            Native.ptr(p_strands),
            Native.ptr(p_offs),
            Native.ptr(p_lens),
        )
        return Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)

    # MEME & TRANSFAC Motif Codecs -------------------------------------------------------------------------------------
    @staticmethod
    def _unpack_motifs_result(res: BlMotifsParseResult) -> tuple[Any, ...]:
        t = Native.take_array
        k = max(int(res.k_alpha), 1)
        n_m = int(res.n_motifs)
        ids = t(res.ids, np.uint8)
        p_flat = t(res.probs, np.float32)
        lo_flat = t(res.log_odds, np.float32)
        offs = t(res.offsets, np.int32)
        lens = t(res.lengths, np.int32)
        syms = t(res.symbols, np.uint8)
        bg = t(res.background, np.float32)
        if n_m == 0:
            z2 = Types.EMPTY_F32.reshape(0, k)
            return (
                int(res.status),
                0,
                k,
                1,
                Types.EMPTY_U8,
                z2,
                z2,
                Types.EMPTY_I32,
                Types.EMPTY_I32,
                syms,
                bg,
            )
        tot_len = len(p_flat) // k
        return (
            int(res.status),
            n_m,
            k,
            max(int(res.max_id), 1),
            ids,
            p_flat.reshape(tot_len, k),
            lo_flat.reshape(tot_len, k),
            offs,
            lens,
            syms,
            bg,
        )

    @classmethod
    def meme_parse(cls, u8_buf: Types.UInt8Array, pseudocount: float, max_motifs: int) -> tuple[Any, ...]:
        res = BlMotifsParseResult()
        cls._lib().bl_meme_parse(
            Native.ptr(u8_buf), len(u8_buf), float(pseudocount), max(0, int(max_motifs)), ctypes.byref(res)
        )
        return cls._unpack_motifs_result(res)

    @classmethod
    def transfac_parse(cls, u8_buf: Types.UInt8Array, pseudocount: float, max_motifs: int) -> tuple[Any, ...]:
        res = BlMotifsParseResult()
        cls._lib().bl_transfac_parse(
            Native.ptr(u8_buf), len(u8_buf), float(pseudocount), max(0, int(max_motifs)), ctypes.byref(res)
        )
        return cls._unpack_motifs_result(res)

    @classmethod
    def meme_format(cls, motifs: Any, *, both_strands: bool = True, as_buffer: bool = False) -> Buffer | bytes:
        n_m = len(motifs.ids)
        stride = max(int(motifs.ids.dtype.itemsize), 1) if n_m > 0 else 0
        ids_u8 = np.ascontiguousarray(motifs.ids).view(np.uint8) if n_m > 0 else Types.EMPTY_U8
        buf = cls._lib().bl_meme_format(
            Native.ptr(ids_u8),
            n_m,
            stride,
            Native.ptr(motifs.probs),
            len(motifs.probs),
            Native.ptr(motifs.offsets),
            Native.ptr(motifs.lengths),
            Native.ptr(motifs.symbols),
            len(motifs.symbols),
            Native.ptr(motifs.background),
            int(bool(both_strands)),
        )
        return Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)

    @classmethod
    def transfac_format(cls, motifs: Any, *, scale: float = 100.0, as_buffer: bool = False) -> Buffer | bytes:
        n_m = len(motifs.ids)
        stride = max(int(motifs.ids.dtype.itemsize), 1) if n_m > 0 else 0
        ids_u8 = np.ascontiguousarray(motifs.ids).view(np.uint8) if n_m > 0 else Types.EMPTY_U8
        buf = cls._lib().bl_transfac_format(
            Native.ptr(ids_u8),
            n_m,
            stride,
            Native.ptr(motifs.probs),
            len(motifs.probs),
            Native.ptr(motifs.offsets),
            Native.ptr(motifs.lengths),
            Native.ptr(motifs.symbols),
            len(motifs.symbols),
            float(scale),
        )
        return Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)

    # Columnar Delimited Text (`TSV` / `BED` / `VCF` / `PAF`) ----------------------------------------------------------
    TSV_KIND_BOOL: ClassVar[int] = 0
    TSV_KIND_I8: ClassVar[int] = 1
    TSV_KIND_I16: ClassVar[int] = 2
    TSV_KIND_I32: ClassVar[int] = 3
    TSV_KIND_I64: ClassVar[int] = 4
    TSV_KIND_U8: ClassVar[int] = 5
    TSV_KIND_U16: ClassVar[int] = 6
    TSV_KIND_U32: ClassVar[int] = 7
    TSV_KIND_U64: ClassVar[int] = 8
    TSV_KIND_F32: ClassVar[int] = 9
    TSV_KIND_F64: ClassVar[int] = 10
    TSV_KIND_FIXED_BYTES: ClassVar[int] = 11
    TSV_KIND_RAGGED_BYTES: ClassVar[int] = 12
    TSV_KIND_CONST_BYTES: ClassVar[int] = 13

    TSV_FLAG_OMIT_IF_EMPTY: ClassVar[int] = 1 << 0

    @classmethod
    def tsv_format_batch(
        cls,
        col_specs: Sequence[tuple[int, int, int, int, Any, Any, Any]],
        n_rows: int,
        sep: bytes,
        na_rep: bytes,
        *,
        as_buffer: bool = False,
    ) -> Buffer | bytes:
        n_cols = len(col_specs)
        if n_rows <= 0 or n_cols == 0:
            return b""
        sep_arr = np.frombuffer(sep, dtype=np.uint8)
        na_arr = np.frombuffer(na_rep, dtype=np.uint8)
        c_cols = (BlTsvCol * n_cols)()
        keepalive: list[Any] = [sep_arr, na_arr]
        for idx, (kind, flags, prec, stride, data_arr, offs_arr, lens_arr) in enumerate(col_specs):
            if data_arr is not None:
                data_c = np.ascontiguousarray(data_arr)
                keepalive.append(data_c)
                d_ptr = Native.ptr(data_c) if data_c.size > 0 else 0
                d_len = int(data_c.nbytes)
            else:
                d_ptr = 0
                d_len = 0
            if offs_arr is not None:
                offs_c = np.ascontiguousarray(offs_arr, dtype=np.int32)
                keepalive.append(offs_c)
                o_ptr = Native.ptr(offs_c) if offs_c.size > 0 else 0
            else:
                o_ptr = 0
            if lens_arr is not None:
                lens_c = np.ascontiguousarray(lens_arr, dtype=np.int32)
                keepalive.append(lens_c)
                l_ptr = Native.ptr(lens_c) if lens_c.size > 0 else 0
            else:
                l_ptr = 0
            c_cols[idx] = BlTsvCol(
                kind=int(kind),
                flags=int(flags),
                precision=int(prec),
                _pad=0,
                stride=int(stride),
                data_ptr=d_ptr,
                data_len=d_len,
                offs_ptr=o_ptr,
                lens_ptr=l_ptr,
            )
        buf = cls._lib().bl_tsv_format_batch(
            c_cols,
            n_cols,
            int(n_rows),
            Native.ptr(sep_arr),
            len(sep_arr),
            Native.ptr(na_arr),
            len(na_arr),
        )
        del keepalive
        return Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)
