r"""Typed zero-copy Rust `SIMD` wrappers (`NativeMapper`) for pre-indexed read mapping and structural completeness kernels."""

import ctypes
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import (
    BlBuf,
    BlCigarsResult,
    BlIntervalsResult,
    BlRaggedView,
    BlSeqsView,
    Native,
)
from baclib.types import Types


class BlReadMapCfg(ctypes.Structure):
    r"""C-ABI configuration struct for `bl_map_reads`."""

    _fields_ = (
        ("k", ctypes.c_int32),
        ("max_occ", ctypes.c_size_t),
        ("is_canonical", ctypes.c_uint8),
        ("both_strands", ctypes.c_uint8),
        ("run_align", ctypes.c_uint8),
        ("emit_cigar", ctypes.c_uint8),
        ("mate_rescue", ctypes.c_uint8),
        ("split_reads", ctypes.c_uint8),
        ("rescue_min_mapq", ctypes.c_uint8),
        ("gap_open", ctypes.c_int32),
        ("gap_extend", ctypes.c_int32),
        ("block_size", ctypes.c_int32),
        ("z_drop", ctypes.c_int32),
        ("max_dist_x", ctypes.c_int32),
        ("max_dist_y", ctypes.c_int32),
        ("max_band", ctypes.c_int32),
        ("min_cnt", ctypes.c_size_t),
        ("min_chain_score", ctypes.c_int32),
        ("min_aln_score", ctypes.c_int32),
        ("max_skip", ctypes.c_size_t),
        ("max_secondary", ctypes.c_size_t),
        ("min_insert", ctypes.c_int32),
        ("max_insert", ctypes.c_int32),
        ("gap_scale", ctypes.c_double),
        ("mask_level", ctypes.c_double),
        ("secondary_ratio", ctypes.c_double),
        ("softmax_temp", ctypes.c_double),
    )


class BlReadMappingsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_map_reads`."""

    _fields_ = (
        ("n_mappings", ctypes.c_size_t),
        *(
            (k, BlBuf)
            for k in (
                "query_indices target_indices scores matches mismatches gaps mapq "
                "infos pair_ids template_lengths clip_lefts clip_rights weights"
            ).split()
        ),
        ("query_intervals", BlIntervalsResult),
        ("target_intervals", BlIntervalsResult),
        ("cigars", BlCigarsResult),
    )


class BlBreakpointsResult(ctypes.Structure):
    r"""C-ABI output struct for `bl_read_mappings_breakpoints`."""

    _fields_ = (
        ("n_breakpoints", ctypes.c_size_t),
        *(
            (k, BlBuf)
            for k in (
                "target_indices positions left_clip_counts right_clip_counts "
                "split_counts local_depths weighted_supports clip_fractions"
            ).split()
        ),
    )


@final
class NativeMapper:
    r"""Static namespace wrapping `baclib-core` fused read-mapping and structural analysis entry points."""

    _bound_lib: ClassVar[ctypes.CDLL | None] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("NativeMapper is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _specs() -> tuple[tuple[str, list[Any], Any], ...]:
        vp, sz, u8, u16 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_uint16
        i32, u32 = ctypes.c_int32, ctypes.c_uint32
        p_mcfg = ctypes.POINTER(BlReadMapCfg)
        p_mres = ctypes.POINTER(BlReadMappingsResult)
        p_bp = ctypes.POINTER(BlBreakpointsResult)
        map_args = [
            BlSeqsView,
            vp,
            BlRaggedView,
            vp,
            vp,
            BlRaggedView,
            vp,
            BlSeqsView,
            *[vp] * 4,
            sz,
            p_mcfg,
            vp,
            vp,
            p_mres,
        ]
        return (
            ("bl_map_reads", map_args, None),
            ("bl_read_mappings_junctions", [sz, *[vp] * 8, sz, *[vp] * 5, i32, u8, *[vp] * 4], None),
            ("bl_read_mappings_breakpoints", [sz, vp, sz, *[vp] * 10, u16, u32, i32, u8, p_bp], None),
        )

    @classmethod
    def _lib(cls) -> ctypes.CDLL:
        lib = Native.lib()
        return lib if cls._bound_lib is lib else Native.bind_lazy(cls, cls._specs)

    @classmethod
    def map_reads(
        cls,
        queries: Any,
        read_infos: Types.UInt32Array | None,
        q_seeds: Any,
        rc_seeds: Any | None,
        targets: Any,
        t_hashes: Types.UInt64Array,
        t_seq_indices: Types.UInt32Array,
        t_positions: Types.UInt32Array,
        t_strands: Types.Int8Array,
        lut: Types.Int8Array[int, int],
        comp_lut: Types.UInt8Array,
        out_cls: type[Any],
        *,
        k: int,
        max_occ: int,
        is_canonical: bool,
        both_strands: bool,
        run_align: bool,
        emit_cigar: bool,
        mate_rescue: bool,
        split_reads: bool,
        rescue_min_mapq: int,
        gap_open: int,
        gap_extend: int,
        block_size: int,
        z_drop: int,
        max_dist_x: int,
        max_dist_y: int,
        max_band: int,
        min_cnt: int,
        min_chain_score: int,
        min_aln_score: int,
        max_skip: int,
        max_secondary: int,
        min_insert: int,
        max_insert: int,
        gap_scale: float,
        mask_level: float,
        secondary_ratio: float,
        softmax_temp: float,
    ) -> Any:
        min_ins = max(0, int(min_insert))
        cfg = BlReadMapCfg(
            k=int(k),
            max_occ=max(0, int(max_occ)),
            is_canonical=int(bool(is_canonical)),
            both_strands=int(bool(both_strands)),
            run_align=int(bool(run_align)),
            emit_cigar=int(bool(emit_cigar)),
            mate_rescue=int(bool(mate_rescue)),
            split_reads=int(bool(split_reads)),
            rescue_min_mapq=max(0, min(int(rescue_min_mapq), 255)),
            gap_open=max(0, int(gap_open)),
            gap_extend=max(1, int(gap_extend)),
            block_size=max(32, int(block_size)),
            z_drop=max(0, int(z_drop)),
            max_dist_x=int(max_dist_x),
            max_dist_y=int(max_dist_y),
            max_band=int(max_band),
            min_cnt=max(1, int(min_cnt)),
            min_chain_score=max(1, int(min_chain_score)),
            min_aln_score=max(1, int(min_aln_score)),
            max_skip=max(1, int(max_skip)),
            max_secondary=max(0, int(max_secondary)),
            min_insert=min_ins,
            max_insert=max(min_ins, int(max_insert)),
            gap_scale=float(gap_scale),
            mask_level=float(mask_level),
            secondary_ratio=float(secondary_ratio),
            softmax_temp=max(1e-3, float(softmax_temp)),
        )
        res = BlReadMappingsResult()
        p = Native.ptr
        has_rc = rc_seeds is not None and len(rc_seeds) == len(queries) and len(rc_seeds.hashes) > 0
        cls._lib().bl_map_reads(
            Native.seqs_view(queries),
            0 if read_infos is None or len(read_infos) == 0 else p(read_infos),
            Native.ragged_view(q_seeds),
            p(q_seeds.positions),
            p(q_seeds.strands),
            Native.ragged_view(rc_seeds if has_rc else None),
            p(rc_seeds.positions) if has_rc else 0,
            Native.seqs_view(targets),
            p(t_hashes),
            p(t_seq_indices),
            p(t_positions),
            p(t_strands),
            len(t_hashes),
            ctypes.byref(cfg),
            p(lut),
            p(comp_lut),
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)

    @classmethod
    def read_mappings_junctions(
        cls,
        mappings: Any,
        j_targets: Types.UInt32Array,
        left_intervals: Any,
        right_intervals: Any,
        min_anchor_bp: int,
        min_mapq: int,
        out_cls: type[Any],
    ) -> Any:
        n_j = len(left_intervals)
        sp_r = np.zeros(n_j, dtype=np.uint32)
        sp_p = np.zeros(n_j, dtype=np.uint32)
        tmpl = np.zeros(n_j, dtype=np.uint32)
        ws = np.zeros(n_j, dtype=np.float32)
        if n_j > 0:
            p = Native.ptr
            cls._lib().bl_read_mappings_junctions(
                len(mappings),
                p(mappings.query_indices),
                p(mappings.target_indices),
                p(mappings.target_intervals.starts),
                p(mappings.target_intervals.ends),
                p(mappings.pair_ids),
                p(mappings.infos),
                p(mappings.mapq),
                p(mappings.weights),
                n_j,
                p(j_targets),
                p(left_intervals.starts),
                p(left_intervals.ends),
                p(right_intervals.starts),
                p(right_intervals.ends),
                int(min_anchor_bp),
                int(min_mapq),
                p(sp_r),
                p(sp_p),
                p(tmpl),
                p(ws),
            )
        return out_cls(
            target_indices=j_targets,
            left_intervals=left_intervals,
            right_intervals=right_intervals,
            spanning_reads=sp_r,
            spanning_pairs=sp_p,
            template_counts=tmpl,
            weighted_supports=ws,
        )

    @classmethod
    def read_mappings_breakpoints(
        cls,
        target_lengths: Types.Int32Array,
        mappings: Any,
        min_clip_len: int,
        min_support: int,
        merge_window: int,
        min_mapq: int,
        out_cls: type[Any],
    ) -> Any:
        res = BlBreakpointsResult()
        p = Native.ptr
        cls._lib().bl_read_mappings_breakpoints(
            len(target_lengths),
            p(target_lengths),
            len(mappings),
            p(mappings.query_indices),
            p(mappings.target_indices),
            p(mappings.target_intervals.starts),
            p(mappings.target_intervals.ends),
            p(mappings.pair_ids),
            p(mappings.infos),
            p(mappings.mapq),
            p(mappings.clip_lefts),
            p(mappings.clip_rights),
            p(mappings.weights),
            max(1, min(int(min_clip_len), 65_535)),
            max(1, int(min_support)),
            max(0, int(merge_window)),
            int(min_mapq),
            ctypes.byref(res),
        )
        return Native.take_struct(res, out_cls)
