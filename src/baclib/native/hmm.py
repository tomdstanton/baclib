r"""Typed zero-copy Rust/C FFI wrappers (`NativeHmm`) for vendored HMMER 3.4 Plan7 Profile-HMMs."""

import ctypes
import weakref
from collections.abc import Buffer
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.native.loader import BlBuf, BlSeqsView, Native
from baclib.types import Types


class BlHmmProfilesResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_hmm_parse_p7hmm` and `bl_hmm_from_seqs`."""

    _fields_ = (
        ("ok", ctypes.c_uint8),
        ("n_models", ctypes.c_size_t),
        ("total_len", ctypes.c_size_t),
        *(
            (k, BlBuf)
            for k in (
                "ids_buf ids_offs ids_lens acc_buf acc_offs acc_lens "
                "match_emissions insert_emissions transitions "
                "entry_insert_emissions entry_transitions compo stats offsets lengths"
            ).split()
        ),
    )


class BlHmmHitsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_hmm_align` (vendored HMMER 3.4 SIMD MSV/Vit/Fwd + `p7_domaindef`)."""

    _fields_ = (
        ("n_hits", ctypes.c_size_t),
        *(
            (k, BlBuf)
            for k in (
                "query_indices target_indices bit_scores null2_bits seq_bit_scores "
                "pvalues evalues seq_evalues c_evalues mean_posteriors "
                "scores matches mismatches gaps "
                "q_starts q_ends t_starts t_ends env_starts env_ends "
                "cigar_ops cigar_offsets cigar_lengths"
            ).split()
        ),
    )


@final
class HmmerBankHandle:
    r"""RAII owner for an immutable C `hmmer_bank_t` striped SIMD `P7_OPROFILE` array."""

    __slots__ = ("ptr", "_finalizer", "__weakref__")

    def __init__(self, ptr: int) -> None:
        self.ptr: int = int(ptr)
        self._finalizer = weakref.finalize(self, NativeHmm.hmm_bank_free, self.ptr) if self.ptr else None


@final
class NativeHmm:
    r"""Static namespace wrapping `baclib_simd` vendored HMMER 3.4 Plan7 Profile-HMM entry points."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeHmm is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, u32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_uint32
        f32, f64 = ctypes.c_float, ctypes.c_double
        p_buf = ctypes.POINTER(BlBuf)
        p_hp, p_hh = ctypes.POINTER(BlHmmProfilesResult), ctypes.POINTER(BlHmmHitsResult)
        cal_args = [sz, sz, *[vp] * 7, u32, vp, vp]
        fmt_args = [sz, sz, vp, sz, vp, sz, *[vp] * 9, u32, p_buf]
        bank_args = [sz, sz, *[vp] * 9, u32]
        align_args = [
            vp,
            sz,
            sz,
            *[vp] * 9,
            BlSeqsView,
            u8,
            sz,
            *[vp] * 4,
            sz,
            f64,
            f64,
            f32,
            f32,
            f64,
            f64,
            f64,
            u8,
            u8,
            u8,
            u8,
            u32,
            p_hh,
        ]
        return (
            ("bl_hmm_parse_p7hmm", [vp, sz, p_hp], None),
            ("bl_hmm_from_seqs", [BlSeqsView, vp, sz, vp, vp, p_hp], None),
            ("bl_hmm_calibrate", cal_args, u8),
            ("bl_hmm_format_p7hmm", fmt_args, u8),
            ("bl_hmm_bank_build", bank_args, vp),
            ("bl_hmm_bank_free", [vp], None),
            ("bl_hmm_align", align_args, None),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @staticmethod
    def _unpack_bytes_column(buf: Types.UInt8Array, offs: Types.Int32Array, lens: Types.Int32Array) -> Types.BytesArray:
        if len(offs) == 0:
            return Types.EMPTY_BYTES
        max_l = max(1, int(np.max(lens)))
        return Native.arrow_pack_fixed_bytes(offs, lens, buf, max_l).view(f"|S{max_l}").ravel()

    @classmethod
    def _unpack_hmm_profiles(cls, res: BlHmmProfilesResult) -> tuple[bool, tuple[Any, ...]]:
        ok = bool(res.ok)
        n = int(res.n_models)
        tot = int(res.total_len)
        t = Native.take_array
        ids_b, ids_o, ids_l = t(res.ids_buf, np.uint8), t(res.ids_offs, np.int32), t(res.ids_lens, np.int32)
        acc_b, acc_o, acc_l = t(res.acc_buf, np.uint8), t(res.acc_offs, np.int32), t(res.acc_lens, np.int32)
        me = t(res.match_emissions, np.float32).reshape(tot, 20)
        ie = t(res.insert_emissions, np.float32).reshape(tot, 20)
        tr = t(res.transitions, np.float32).reshape(tot, 7)
        eie = t(res.entry_insert_emissions, np.float32).reshape(n, 20)
        et = t(res.entry_transitions, np.float32).reshape(n, 7)
        cp = t(res.compo, np.float32).reshape(n, 20)
        st = t(res.stats, np.float32).reshape(n, 12)
        offs = t(res.offsets, np.int32)
        lens = t(res.lengths, np.int32)
        return (
            ok,
            (
                cls._unpack_bytes_column(ids_b, ids_o, ids_l),
                cls._unpack_bytes_column(acc_b, acc_o, acc_l),
                me,
                tr,
                et,
                st,
                offs,
                lens,
                ie,
                eie,
                cp,
            ),
        )

    @classmethod
    def hmm_parse_p7hmm(cls, data: bytes | bytearray | memoryview | Types.UInt8Array) -> tuple[bool, tuple[Any, ...]]:
        arr = (
            np.frombuffer(data, dtype=np.uint8)
            if not isinstance(data, np.ndarray)
            else np.ascontiguousarray(data, dtype=np.uint8)
        )
        res = BlHmmProfilesResult()
        cls._lib().bl_hmm_parse_p7hmm(Native.ptr(arr), len(arr), ctypes.byref(res))
        return cls._unpack_hmm_profiles(res)

    @classmethod
    def hmm_from_seqs(cls, seqs: Any) -> tuple[bool, tuple[Any, ...]]:
        offs, lens, joined = Native.arrow_unpack_fixed_bytes(seqs.ids)
        res = BlHmmProfilesResult()
        cls._lib().bl_hmm_from_seqs(
            Native.seqs_view(seqs),
            Native.ptr(joined),
            len(joined),
            Native.ptr(offs),
            Native.ptr(lens),
            ctypes.byref(res),
        )
        return cls._unpack_hmm_profiles(res)

    @classmethod
    def hmm_calibrate(
        cls,
        hmms: Any,
        inout_compo: Types.Float32Array[int, int],
        inout_stats: Types.Float32Array[int, int],
        *,
        seed: int = 42,
    ) -> bool:
        p = Native.ptr
        rc = cls._lib().bl_hmm_calibrate(
            len(hmms.offsets),
            len(hmms.match_emissions),
            p(hmms.offsets),
            p(hmms.lengths),
            p(hmms.match_emissions),
            p(hmms.insert_emissions),
            p(hmms.transitions),
            p(hmms.entry_insert_emissions),
            p(hmms.entry_transitions),
            int(seed) & 0xFFFF_FFFF,
            p(inout_compo),
            p(inout_stats),
        )
        return bool(rc)

    @classmethod
    def hmm_format_p7hmm(
        cls,
        hmms: Any,
        *,
        seed: int = 42,
        as_buffer: bool = False,
    ) -> Buffer | bytes:
        n = len(hmms.offsets)
        if n == 0:
            return b""
        ids_c = np.ascontiguousarray(hmms.ids)
        acc_c = np.ascontiguousarray(hmms.accessions)
        id_stride = int(ids_c.dtype.itemsize)
        acc_stride = int(acc_c.dtype.itemsize)
        ids_u8 = ids_c.view(np.uint8) if id_stride > 0 else Types.EMPTY_U8
        acc_u8 = acc_c.view(np.uint8) if acc_stride > 0 else Types.EMPTY_U8
        p = Native.ptr
        buf = BlBuf()
        ok = bool(
            cls._lib().bl_hmm_format_p7hmm(
                n,
                len(hmms.match_emissions),
                p(ids_u8),
                id_stride,
                p(acc_u8),
                acc_stride,
                p(hmms.offsets),
                p(hmms.lengths),
                p(hmms.match_emissions),
                p(hmms.insert_emissions),
                p(hmms.transitions),
                p(hmms.entry_insert_emissions),
                p(hmms.entry_transitions),
                p(hmms.compo),
                p(hmms.stats),
                int(seed) & 0xFFFF_FFFF,
                ctypes.byref(buf),
            )
        )
        out = Native.take_buffer(buf) if as_buffer else Native.take_bytes(buf)
        if not ok:
            raise RuntimeError("NativeHmm.hmm_format_p7hmm failed to calibrate or serialize HMMER3 profiles.")
        return out

    @classmethod
    def hmm_bank_build(cls, hmms: Any, *, seed: int = 42) -> HmmerBankHandle:
        p = Native.ptr
        raw_ptr = cls._lib().bl_hmm_bank_build(
            len(hmms.offsets),
            len(hmms.match_emissions),
            p(hmms.offsets),
            p(hmms.lengths),
            p(hmms.match_emissions),
            p(hmms.insert_emissions),
            p(hmms.transitions),
            p(hmms.entry_insert_emissions),
            p(hmms.entry_transitions),
            p(hmms.compo),
            p(hmms.stats),
            int(seed) & 0xFFFF_FFFF,
        )
        return HmmerBankHandle(0 if raw_ptr is None else int(raw_ptr))

    @classmethod
    def hmm_bank_free(cls, ptr: int) -> None:
        if ptr:
            cls._lib().bl_hmm_bank_free(ctypes.c_void_p(int(ptr)))

    @classmethod
    def hmm_align(
        cls,
        hmms: Any,
        targets: Any,
        *,
        bank_ptr: int = 0,
        mode: int,
        n_pairs: int,
        pair_q_idx: Types.UInt32Array | None = None,
        pair_t_idx: Types.UInt32Array | None = None,
        model_min_seq_bits: Types.Float32Array | None = None,
        model_min_dom_bits: Types.Float32Array | None = None,
        db_num_targets: int,
        max_seq_evalue: float,
        max_dom_evalue: float,
        min_seq_bit_score: float,
        min_dom_bit_score: float,
        f1: float,
        f2: float,
        f3: float,
        use_bias_filter: bool,
        use_null2: bool,
        multi_domain: bool,
        emit_cigar: bool,
        seed: int,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Float32Array,
        Types.Float32Array,
        Types.Float64Array,
        Types.Float64Array,
        Types.Float32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Float32Array,
        Types.Float64Array,
        Types.Float64Array,
    ]:
        res = BlHmmHitsResult()
        p = Native.ptr
        cls._lib().bl_hmm_align(
            int(bank_ptr),
            len(hmms.offsets),
            len(hmms.match_emissions),
            p(hmms.offsets),
            p(hmms.lengths),
            p(hmms.match_emissions),
            p(hmms.insert_emissions),
            p(hmms.transitions),
            p(hmms.entry_insert_emissions),
            p(hmms.entry_transitions),
            p(hmms.compo),
            p(hmms.stats),
            Native.seqs_view(targets),
            int(mode),
            int(n_pairs),
            0 if pair_q_idx is None else p(pair_q_idx),
            0 if pair_t_idx is None else p(pair_t_idx),
            0 if model_min_seq_bits is None else p(model_min_seq_bits),
            0 if model_min_dom_bits is None else p(model_min_dom_bits),
            max(1, int(db_num_targets)),
            float(max_seq_evalue),
            float(max_dom_evalue),
            float(min_seq_bit_score),
            float(min_dom_bit_score),
            float(f1),
            float(f2),
            float(f3),
            int(bool(use_bias_filter)),
            int(bool(use_null2)),
            int(bool(multi_domain)),
            int(bool(emit_cigar)),
            int(seed) & 0xFFFF_FFFF,
            ctypes.byref(res),
        )
        t = Native.take_array
        return (
            t(res.query_indices, np.uint32),
            t(res.target_indices, np.uint32),
            t(res.bit_scores, np.float32),
            t(res.null2_bits, np.float32),
            t(res.pvalues, np.float64),
            t(res.evalues, np.float64),
            t(res.mean_posteriors, np.float32),
            t(res.scores, np.int32),
            t(res.matches, np.int32),
            t(res.mismatches, np.int32),
            t(res.gaps, np.int32),
            t(res.q_starts, np.int32),
            t(res.q_ends, np.int32),
            t(res.t_starts, np.int32),
            t(res.t_ends, np.int32),
            t(res.cigar_ops, np.uint32),
            t(res.cigar_offsets, np.int32),
            t(res.cigar_lengths, np.int32),
            t(res.env_starts, np.int32),
            t(res.env_ends, np.int32),
            t(res.seq_bit_scores, np.float32),
            t(res.seq_evalues, np.float64),
            t(res.c_evalues, np.float64),
        )
