r"""Typed zero-copy Rust `SIMD` wrappers (`NativeCodons`) for lossless codon-delta encoding, decoding, and $d_N / d_S$."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import BlAllelesResult, BlBuf, BlRaggedView, BlSeqsView, Native
from baclib.types import Types


class BlCodonDeltasEncodeResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_codon_deltas_encode`."""

    _fields_ = (
        ("appended_kf_indices", BlBuf),
        ("keyframe_ids", BlBuf),
        ("seq_lengths", BlBuf),
        ("n_subs", BlBuf),
        ("flags", BlBuf),
        ("payload", BlBuf),
        ("offsets", BlBuf),
        ("lengths", BlBuf),
    )


class BlCodonDivergenceResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_codon_deltas_divergence`."""

    _fields_ = (
        ("aligned_codons", BlBuf),
        ("nt_diffs", BlBuf),
        ("indel_bp", BlBuf),
        ("syn_diffs", BlBuf),
        ("nonsyn_diffs", BlBuf),
        ("syn_sites", BlBuf),
        ("nonsyn_sites", BlBuf),
        ("dn", BlBuf),
        ("ds", BlBuf),
    )


@final
class NativeCodons:
    r"""Static namespace wrapping `baclib-core` codon-delta codec and Nei-Gojobori divergence kernels."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeCodons is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, f64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_double
        return (
            (
                "bl_codon_deltas_encode",
                [
                    BlSeqsView,
                    sz,
                    vp,
                    BlSeqsView,
                    u8,
                    vp,
                    vp,
                    vp,
                    vp,
                    f64,
                    ctypes.POINTER(BlCodonDeltasEncodeResult),
                ],
                None,
            ),
            (
                "bl_codon_deltas_decode",
                [BlSeqsView, vp, vp, vp, vp, BlRaggedView, u8, vp, sz, ctypes.POINTER(BlAllelesResult)],
                None,
            ),
            (
                "bl_codon_deltas_divergence",
                [
                    BlSeqsView,
                    vp,
                    vp,
                    vp,
                    BlRaggedView,
                    sz,
                    vp,
                    vp,
                    vp,
                    vp,
                    vp,
                    f64,
                    u8,
                    ctypes.POINTER(BlCodonDivergenceResult),
                ],
                None,
            ),
            (
                "bl_codon_deltas_estimate_kappa",
                [BlSeqsView, vp, vp, vp, BlRaggedView, vp, f64],
                f64,
            ),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @classmethod
    def encode(
        cls,
        old_keyframes: Any,
        n_old_alleles: int,
        old_keyframe_ids: Types.UInt32Array | None,
        new_seqs: Any,
        hints: Types.Int32Array | None,
        kmer_lut: Types.UInt8Array,
        codon_map: Types.UInt8Array,
        blosum_lut: Types.Int8Array[int, int],
        min_aa_identity: float,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.UInt32Array,
        Types.UInt8Array,
        Types.UInt8Array,
        Types.Int32Array,
        Types.Int32Array,
    ]:
        res = BlCodonDeltasEncodeResult()
        cls._lib().bl_codon_deltas_encode(
            Native.seqs_view(old_keyframes) if len(old_keyframes) > 0 else Native.empty_seqs_view(),
            int(n_old_alleles),
            Native.ptr(old_keyframe_ids) if (old_keyframe_ids is not None and n_old_alleles > 0) else 0,
            Native.seqs_view(new_seqs),
            int(hints is not None),
            Native.ptr(hints) if hints is not None else 0,
            Native.ptr(kmer_lut),
            Native.ptr(codon_map),
            Native.ptr(blosum_lut),
            float(min_aa_identity),
            ctypes.byref(res),
        )
        return (
            Native.take_array(res.appended_kf_indices, np.uint32),
            Native.take_array(res.keyframe_ids, np.uint32),
            Native.take_array(res.seq_lengths, np.int32),
            Native.take_array(res.n_subs, np.uint32),
            Native.take_array(res.flags, np.uint8),
            Native.take_array(res.payload, np.uint8),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
        )

    @classmethod
    def decode(
        cls,
        deltas: Any,
        indices: Types.UInt32Array | None,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        res = BlAllelesResult()
        n_out = len(deltas) if indices is None else len(indices)
        cls._lib().bl_codon_deltas_decode(
            Native.seqs_view(deltas.keyframes) if len(deltas.keyframes) > 0 else Native.empty_seqs_view(),
            Native.ptr(deltas.keyframe_ids),
            Native.ptr(deltas.seq_lengths),
            Native.ptr(deltas.n_subs),
            Native.ptr(deltas.flags),
            Native.ragged_view(deltas, deltas.payload),
            int(indices is not None),
            Native.ptr(indices) if indices is not None else 0,
            int(n_out),
            ctypes.byref(res),
        )
        return (
            Native.take_array(res.values, np.uint8),
            Native.take_array(res.offsets, np.int32),
            Native.take_array(res.lengths, np.int32),
        )

    @classmethod
    def divergence(
        cls,
        deltas: Any,
        q_indices: Types.UInt32Array,
        t_indices: Types.UInt32Array,
        kmer_lut: Types.UInt8Array,
        codon_map: Types.UInt8Array,
        blosum_lut: Types.Int8Array[int, int],
        kappa: float,
        jukes_cantor: bool,
        out_cls: type[Any],
    ) -> Any:
        res = BlCodonDivergenceResult()
        cls._lib().bl_codon_deltas_divergence(
            Native.seqs_view(deltas.keyframes) if len(deltas.keyframes) > 0 else Native.empty_seqs_view(),
            Native.ptr(deltas.keyframe_ids),
            Native.ptr(deltas.n_subs),
            Native.ptr(deltas.flags),
            Native.ragged_view(deltas, deltas.payload),
            len(q_indices),
            Native.ptr(q_indices),
            Native.ptr(t_indices),
            Native.ptr(kmer_lut),
            Native.ptr(codon_map),
            Native.ptr(blosum_lut),
            float(kappa),
            int(bool(jukes_cantor)),
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls, query_indices=q_indices, target_indices=t_indices)

    @classmethod
    def estimate_kappa(
        cls,
        deltas: Any,
        codon_map: Types.UInt8Array,
        default_kappa: float,
    ) -> float:
        return float(
            cls._lib().bl_codon_deltas_estimate_kappa(
                Native.seqs_view(deltas.keyframes) if len(deltas.keyframes) > 0 else Native.empty_seqs_view(),
                Native.ptr(deltas.keyframe_ids),
                Native.ptr(deltas.n_subs),
                Native.ptr(deltas.flags),
                Native.ragged_view(deltas, deltas.payload),
                Native.ptr(codon_map),
                float(default_kappa),
            )
        )
