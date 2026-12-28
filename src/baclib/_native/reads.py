r"""Typed zero-copy Rust `SIMD` wrappers (`NativeReads`) for `Reads` quality extraction, QC stats, and trimming."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlBuf, BlSeqsView, Native
from baclib.types import Types


class BlErrorModelView(ctypes.Structure):
    r"""C-ABI borrowed `ErrorModel` view shared by read simulation and variant-calling kernels."""

    _fields_ = (
        ("sub_rate", ctypes.c_double),
        ("ins_rate", ctypes.c_double),
        ("del_rate", ctypes.c_double),
        ("indel_extend", ctypes.c_double),
        ("sub_spectrum_ptr", ctypes.c_void_p),
        ("homopolymer_scale_ptr", ctypes.c_void_p),
        ("pos_qual_mean_ptr", ctypes.c_void_p),
        ("pos_qual_std_ptr", ctypes.c_void_p),
        ("phred_err_lut_ptr", ctypes.c_void_p),
        ("n_syms", ctypes.c_size_t),
        ("is_neutral", ctypes.c_uint8),
        ("regime_trans_ptr", ctypes.c_void_p),
        ("regime_params_ptr", ctypes.c_void_p),
        ("n_regimes", ctypes.c_size_t),
    )


class BlReadSimCfg(ctypes.Structure):
    r"""C-ABI configuration struct for `bl_reads_simulate`."""

    _fields_ = (
        ("seed", ctypes.c_uint64),
        ("length_mean", ctypes.c_double),
        ("length_std", ctypes.c_double),
        ("insert_mean", ctypes.c_double),
        ("insert_std", ctypes.c_double),
        ("min_length", ctypes.c_size_t),
        ("max_length", ctypes.c_size_t),
        ("chemistry", ctypes.c_uint8),
        ("orientation", ctypes.c_uint8),
        ("is_long", ctypes.c_uint8),
        ("run_id", ctypes.c_uint8),
        ("chimera_rate", ctypes.c_double),
        ("junk_rate", ctypes.c_double),
        ("adapter_5p_ptr", ctypes.c_void_p),
        ("adapter_5p_len", ctypes.c_size_t),
        ("adapter_3p_ptr", ctypes.c_void_p),
        ("adapter_3p_len", ctypes.c_size_t),
        ("tpl_cdf_ptr", ctypes.c_void_p),
        ("length_dist", ctypes.c_uint8),
        ("want_truth", ctypes.c_uint8),
    )


class BlReadSimResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_reads_simulate`."""

    _fields_ = (
        ("n_reads", ctypes.c_size_t),
        ("id_stride", ctypes.c_size_t),
        ("ids", BlBuf),
        ("seqs", BlBuf),
        ("quals", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
        ("infos", BlBuf),
        ("n_alns", ctypes.c_size_t),
        ("truth_rows", BlBuf),
        ("cigar_ops", BlBuf),
        ("cigar_lengths", BlBuf),
    )


class BlReadsTrimCfg(ctypes.Structure):
    r"""C-ABI configuration struct for `bl_reads_trim`."""

    _fields_ = (
        ("trim_qual", ctypes.c_double),
        ("min_mean_qual", ctypes.c_double),
        ("max_ee", ctypes.c_double),
        ("crop_front", ctypes.c_size_t),
        ("crop_tail", ctypes.c_size_t),
        ("max_crop_length", ctypes.c_size_t),
        ("window_size", ctypes.c_size_t),
        ("poly_g_min_len", ctypes.c_size_t),
        ("min_length", ctypes.c_size_t),
        ("max_length", ctypes.c_size_t),
        ("max_n_count", ctypes.c_int64),
        ("mode", ctypes.c_uint8),
        ("cut_front", ctypes.c_uint8),
        ("cut_tail", ctypes.c_uint8),
        ("trim_n", ctypes.c_uint8),
        ("keep_orphans", ctypes.c_uint8),
    )


class BlReadsTrimResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_reads_trim`."""

    _fields_ = (
        ("status", ctypes.c_uint8),
        ("n_kept", ctypes.c_size_t),
        ("kept_indices", BlBuf),
        ("seqs", BlBuf),
        ("quals", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


@final
class NativeReads:
    r"""Static namespace wrapping `baclib-core` quality-scored read extraction, QC, and trimming kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeReads is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        return (
            ("bl_reads_extract_quals", [vp, sz, vp, vp, sz, *[vp] * 4, sz, vp, vp], BlBuf),
            ("bl_reads_qc_stats", [vp, sz, vp, vp, sz, vp, vp, vp], None),
            (
                "bl_reads_trim",
                [
                    BlSeqsView,
                    vp,
                    sz,
                    vp,
                    sz,
                    vp,
                    ctypes.POINTER(BlReadsTrimCfg),
                    ctypes.POINTER(BlReadsTrimResult),
                ],
                None,
            ),
            (
                "bl_reads_simulate",
                [
                    BlSeqsView,
                    vp,
                    sz,
                    vp,
                    vp,
                    vp,
                    vp,
                    vp,
                    sz,
                    ctypes.POINTER(BlErrorModelView),
                    ctypes.POINTER(BlReadSimCfg),
                    ctypes.POINTER(BlReadSimResult),
                ],
                None,
            ),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @classmethod
    def reads_extract_quals(
        cls,
        quals: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        indices: Types.Int32Array,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        strands: Types.Int8Array,
        out_offsets: Types.Int32Array,
        out_lengths: Types.Int32Array,
    ) -> Types.UInt8Array:
        idx_c = np.ascontiguousarray(indices, dtype=np.int32).ravel()
        st_c = np.ascontiguousarray(starts, dtype=np.int32).ravel()
        en_c = np.ascontiguousarray(ends, dtype=np.int32).ravel()
        sd_c = np.ascontiguousarray(strands, dtype=np.int8).ravel()
        buf = cls._lib().bl_reads_extract_quals(
            Native.ptr(quals),
            len(quals),
            Native.ptr(offsets),
            Native.ptr(lengths),
            len(offsets),
            Native.ptr(idx_c),
            Native.ptr(st_c),
            Native.ptr(en_c),
            Native.ptr(sd_c),
            len(idx_c),
            Native.ptr(out_offsets),
            Native.ptr(out_lengths),
        )
        return Native.take_array(buf, np.uint8)

    @classmethod
    def reads_qc_stats(
        cls,
        quals: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        err_lut: Types.Float64Array,
        *,
        want_means: bool = True,
        want_ees: bool = True,
    ) -> tuple[Types.Float32Array, Types.Float32Array]:
        n = len(offsets)
        means = np.zeros(n, dtype=np.float32) if (want_means and n > 0) else Types.EMPTY_F32
        ees = np.zeros(n, dtype=np.float32) if (want_ees and n > 0) else Types.EMPTY_F32
        if n > 0:
            cls._lib().bl_reads_qc_stats(
                Native.ptr(quals),
                len(quals),
                Native.ptr(offsets),
                Native.ptr(lengths),
                n,
                Native.ptr(err_lut),
                Native.ptr(means) if want_means else 0,
                Native.ptr(ees) if want_ees else 0,
            )
        return means, ees

    @classmethod
    def reads_trim(
        cls,
        reads: Any,
        err_lut: Types.Float64Array,
        *,
        mode_code: int,
        trim_qual: float,
        window_size: int,
        cut_front: bool,
        cut_tail: bool,
        crop_front: int,
        crop_tail: int,
        max_crop_length: int,
        trim_n: bool,
        poly_g_min_len: int,
        min_length: int,
        max_length: int,
        min_mean_qual: float,
        max_ee: float,
        max_n_count: int,
        keep_orphans: bool,
    ) -> tuple[
        int,
        int,
        Types.Int32Array,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        cfg = BlReadsTrimCfg(
            trim_qual=float(trim_qual),
            min_mean_qual=float(min_mean_qual),
            max_ee=float(max_ee),
            crop_front=max(0, int(crop_front)),
            crop_tail=max(0, int(crop_tail)),
            max_crop_length=max(0, int(max_crop_length)),
            window_size=max(1, int(window_size)),
            poly_g_min_len=max(0, int(poly_g_min_len)),
            min_length=max(1, int(min_length)),
            max_length=max(0, int(max_length)),
            max_n_count=int(max_n_count),
            mode=int(mode_code),
            cut_front=int(bool(cut_front)),
            cut_tail=int(bool(cut_tail)),
            trim_n=int(bool(trim_n)),
            keep_orphans=int(bool(keep_orphans)),
        )
        res = BlReadsTrimResult()
        cls._lib().bl_reads_trim(
            Native.seqs_view(reads),
            Native.ptr(reads.quals),
            len(reads.quals),
            Native.ptr(reads.infos),
            len(reads.infos),
            Native.ptr(err_lut),
            ctypes.byref(cfg),
            ctypes.byref(res),
        )
        t = Native.take_array
        return (
            int(res.status),
            int(res.n_kept),
            t(res.kept_indices, np.int32),
            t(res.seqs, np.uint8),
            t(res.quals, np.uint8),
            t(res.offsets, np.int32),
            t(res.lengths, np.int32),
        )

    @staticmethod
    def _pack_error_model(model: Any) -> tuple[BlErrorModelView, tuple[Any, ...]]:
        sub_c = np.ascontiguousarray(model.sub_spectrum, dtype=np.float32)
        hp_c = np.ascontiguousarray(model.homopolymer_scale, dtype=np.float32)
        qm_c = np.ascontiguousarray(model.pos_qual_mean, dtype=np.float32)
        qs_c = np.ascontiguousarray(model.pos_qual_std, dtype=np.float32)
        lut_c = np.ascontiguousarray(model.phred_err_lut, dtype=np.float64)
        rt_c = np.ascontiguousarray(model.regime_transitions, dtype=np.float32)
        rp_c = np.ascontiguousarray(model.regime_params, dtype=np.float32)
        view = BlErrorModelView(
            sub_rate=float(model.sub_rate),
            ins_rate=float(model.ins_rate),
            del_rate=float(model.del_rate),
            indel_extend=float(model.indel_extend),
            sub_spectrum_ptr=Native.ptr(sub_c) if sub_c.size > 0 else 0,
            homopolymer_scale_ptr=Native.ptr(hp_c) if hp_c.size > 0 else 0,
            pos_qual_mean_ptr=Native.ptr(qm_c) if qm_c.size > 0 else 0,
            pos_qual_std_ptr=Native.ptr(qs_c) if qs_c.size > 0 else 0,
            phred_err_lut_ptr=Native.ptr(lut_c) if lut_c.size > 0 else 0,
            n_syms=len(model.alphabet.symbols),
            is_neutral=int(bool(model.is_neutral)),
            regime_trans_ptr=Native.ptr(rt_c) if rt_c.size > 0 else 0,
            regime_params_ptr=Native.ptr(rp_c) if rp_c.size > 0 else 0,
            n_regimes=int(rt_c.shape[0]) if rt_c.ndim == 2 else 1,
        )
        return view, (sub_c, hp_c, qm_c, qs_c, lut_c, rt_c, rp_c)

    @classmethod
    def reads_simulate(
        cls,
        templates: Any,
        circular_u8: Types.UInt8Array,
        frag_offsets: Types.UInt64Array,
        model: Any,
        *,
        seed: int,
        length_mean: float,
        length_std: float,
        insert_mean: float,
        insert_std: float,
        min_length: int,
        max_length: int,
        chemistry: int,
        orientation: int,
        is_long: bool,
        run_id: int = 0,
        chimera_rate: float = 0.0,
        junk_rate: float = 0.0,
        adapter_5p: bytes = b"",
        adapter_3p: bytes = b"",
        tpl_cdf: Types.Float64Array | None = None,
        length_dist: int = 0,
        want_truth: bool = False,
    ) -> tuple[
        Types.BytesArray,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        tuple[Types.Int32Array[int, int], Types.UInt32Array, Types.Int32Array] | None,
    ]:
        em_view, _em_keep = cls._pack_error_model(model)
        alph = model.alphabet
        circ_c = np.ascontiguousarray(circular_u8, dtype=np.uint8)
        offs_c = np.ascontiguousarray(frag_offsets, dtype=np.uint64)
        ids_c = np.ascontiguousarray(templates.ids)
        id_stride = int(ids_c.dtype.itemsize) if ids_c.size > 0 else 0
        ids_u8 = ids_c.view(np.uint8) if id_stride > 0 else Types.EMPTY_U8
        has_comp = alph.supports_canonical and len(alph.complement_lut) >= 256
        comp_lut = alph.complement_lut if has_comp else Types.EMPTY_U8
        ad5_c = np.frombuffer(adapter_5p, dtype=np.uint8) if adapter_5p else Types.EMPTY_U8
        ad3_c = np.frombuffer(adapter_3p, dtype=np.uint8) if adapter_3p else Types.EMPTY_U8
        cdf_c = np.ascontiguousarray(tpl_cdf, dtype=np.float64) if tpl_cdf is not None else Types.EMPTY_F64

        cfg = BlReadSimCfg(
            seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
            length_mean=float(length_mean),
            length_std=float(length_std),
            insert_mean=float(insert_mean),
            insert_std=float(insert_std),
            min_length=max(1, int(min_length)),
            max_length=max(1, int(max_length)),
            chemistry=int(chemistry) & 0xF,
            orientation=int(orientation) & 0x3,
            is_long=int(bool(is_long)),
            run_id=int(run_id) & 0x7F,
            chimera_rate=float(chimera_rate),
            junk_rate=float(junk_rate),
            adapter_5p_ptr=Native.ptr(ad5_c) if len(ad5_c) > 0 else 0,
            adapter_5p_len=len(ad5_c),
            adapter_3p_ptr=Native.ptr(ad3_c) if len(ad3_c) > 0 else 0,
            adapter_3p_len=len(ad3_c),
            tpl_cdf_ptr=Native.ptr(cdf_c) if len(cdf_c) > 0 else 0,
            length_dist=int(length_dist) & 0xFF,
            want_truth=int(bool(want_truth)),
        )
        res = BlReadSimResult()
        cls._lib().bl_reads_simulate(
            Native.seqs_view(templates),
            Native.ptr(ids_u8) if id_stride > 0 else 0,
            id_stride,
            Native.ptr(circ_c) if len(circ_c) > 0 else 0,
            Native.ptr(offs_c),
            Native.ptr(alph.symbols),
            Native.ptr(alph.kmer_lut),
            Native.ptr(comp_lut) if has_comp else 0,
            len(comp_lut) if has_comp else 0,
            ctypes.byref(em_view),
            ctypes.byref(cfg),
            ctypes.byref(res),
        )
        t = Native.take_array
        n_reads = int(res.n_reads)
        out_stride = int(res.id_stride)
        raw_ids = t(res.ids, np.uint8)
        if n_reads > 0 and out_stride > 0:
            out_ids = raw_ids.view(f"|S{out_stride}")
            out_ids.flags.writeable = False
        else:
            out_ids = Types.EMPTY_BYTES
        truth = (
            (
                t(res.truth_rows, np.int32).reshape(-1, 10),
                t(res.cigar_ops, np.uint32),
                t(res.cigar_lengths, np.int32),
            )
            if want_truth
            else None
        )
        return (
            out_ids,
            t(res.seqs, np.uint8),
            t(res.quals, np.uint8),
            t(res.offsets, np.int32),
            t(res.lengths, np.int32),
            t(res.infos, np.uint32),
            truth,
        )
