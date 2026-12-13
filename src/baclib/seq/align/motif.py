r"""Rust SIMD ungapped PWM `MotifScanner` and FIMO-grade `MotifHit` / `MotifHits` SoA containers.

Implements zero-transpose 4x4 dinucleotide `SimdLut16` / `SimdLut32` superblock filtering,
`TFM-PVALUE` exact tail probabilities, Benjamini-Hochberg `qvalues`, exact weighted interval
scheduling (`select_non_overlapping`), and `Features` projection (`to_features`).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np

from baclib.interval import Interval, Intervals
from baclib.native.align import NativeAlign
from baclib.native.loader import Native
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.seq.motifs import Motif, Motifs
from baclib.struct import Batch, Column, RaggedBatch, Struct, View
from baclib.types import Types


# Containers -----------------------------------------------------------------------------------------------------------
class MotifHit(View["MotifHits"]):
    r"""Immutable zero-copy cursor over a single ungapped motif match on a sequence."""

    __slots__ = ()
    _batch: MotifHits
    seq_index: Column[int] = Column("seq_indices", int)
    motif_index: Column[int] = Column("motif_indices", int)
    interval: Column[Interval] = Column("intervals")
    score: Column[float] = Column("scores", float)
    pvalue: Column[float] = Column("pvalues", float)
    qvalue: Column[float] = Column("qvalues", float)

    def __init__(
        self,
        seq_index: int,
        motif_index: int,
        interval: Interval,
        score: float,
        pvalue: float = 1.0,
        qvalue: float = 1.0,
    ) -> None:
        self._bind_row(
            seq_indices=seq_index,
            motif_indices=motif_index,
            intervals=interval.to_batch(),
            scores=score,
            pvalues=pvalue,
            qvalues=qvalue,
        )


@dataclass(frozen=True, slots=True)
class MotifHits(Batch[MotifHit]):
    r"""Relational Structure-of-Arrays (SoA) batch of ungapped motif matches (`FIMO`-grade statistics)."""

    seq_indices: Types.UInt32Array
    motif_indices: Types.UInt32Array
    intervals: Intervals
    scores: Types.Float32Array
    pvalues: Types.Float32Array
    qvalues: Types.Float32Array

    def __post_init__(self) -> None:
        object.__setattr__(self, "seq_indices", np.ascontiguousarray(self.seq_indices, dtype=np.uint32).ravel())
        object.__setattr__(self, "motif_indices", np.ascontiguousarray(self.motif_indices, dtype=np.uint32).ravel())
        object.__setattr__(self, "scores", np.ascontiguousarray(self.scores, dtype=np.float32).ravel())
        object.__setattr__(self, "pvalues", np.ascontiguousarray(self.pvalues, dtype=np.float32).ravel())
        object.__setattr__(self, "qvalues", np.ascontiguousarray(self.qvalues, dtype=np.float32).ravel())
        self._freeze_arrays()

    def select_non_overlapping(
        self,
        *,
        max_overlap: int = 0,
        strand_aware: bool = False,
    ) -> Self:
        r"""Select an exact maximum-score subset of hits per sequence overlapping by at most `max_overlap` bp."""
        if len(self) <= 1:
            return self
        # Shift scores above 0 so legitimate negative-threshold log-odds hits still participate in max-weight DP
        min_sc = float(np.min(self.scores))
        weights = self.scores.astype(np.float64) + (abs(min_sc) + 1.0 if min_sc <= 0.0 else 0.0)
        kept = self.intervals.select_non_overlapping(
            weights,
            max_overlap=int(max_overlap),
            seq_ids=self.seq_indices,
            strand_aware=bool(strand_aware),
        )
        return self._get_slice(kept)

    def to_features(
        self,
        motifs: Motifs[Any] | None = None,
        *,
        key: FeatureKey | int = FeatureKey.REGULATORY,
    ) -> Features:
        r"""Convert `MotifHits` into a [`Features`][baclib.seq.models.Features] batch (4 qualifiers per hit)."""
        n = len(self)
        if n == 0:
            return Features.empty()
        if motifs is not None and len(motifs) > 0:
            names = motifs.ids[self.motif_indices]
            empty_m = np.flatnonzero(names == b"")
            if len(empty_m) > 0:
                m_sub = self.motif_indices[empty_m]
                min_m, max_m = int(np.min(m_sub)), int(np.max(m_sub))
                fb_pool = Native.format_prefixed_ids(b"motif_", max_m - min_m + 1, pad_width=1, start=min_m)
                fb = fb_pool[m_sub - np.uint32(min_m)]
                w_n = max(names.dtype.itemsize, fb.dtype.itemsize)
                names = names.astype(f"|S{w_n}", copy=True)
                names[empty_m] = fb
        else:
            min_m, max_m = int(np.min(self.motif_indices)), int(np.max(self.motif_indices))
            fb_pool = Native.format_prefixed_ids(b"motif_", max_m - min_m + 1, pad_width=1, start=min_m)
            names = fb_pool[self.motif_indices - np.uint32(min_m)]

        nm_offs, nm_lens, nm_buf = Native.arrow_unpack_fixed_bytes(names)
        sc_buf, sc_offs, sc_lens = Native.format_f32_fixed(self.scores, decimals=4)
        pv_buf, pv_offs, pv_lens = Native.format_f32_fixed(self.pvalues, decimals=6)
        qv_buf, qv_offs, qv_lens = Native.format_f32_fixed(self.qvalues, decimals=6)

        raw_buf = np.concatenate((nm_buf, sc_buf, pv_buf, qv_buf))
        b1 = len(nm_buf)
        b2 = b1 + len(sc_buf)
        b3 = b2 + len(pv_buf)

        tot_q = 4 * n
        src_offs = np.empty(tot_q, dtype=np.int32)
        src_offs[0::4] = nm_offs
        src_offs[1::4] = sc_offs + b1
        src_offs[2::4] = pv_offs + b2
        src_offs[3::4] = qv_offs + b3

        q_lens = np.empty(tot_q, dtype=np.int32)
        q_lens[0::4] = nm_lens
        q_lens[1::4] = sc_lens
        q_lens[2::4] = pv_lens
        q_lens[3::4] = qv_lens

        q_offs = Qualifiers.lengths_to_offsets(q_lens)
        tot_bytes = int(q_offs[-1] + q_lens[-1])
        q_vals = Native.ragged_gather(raw_buf, src_offs, q_offs, q_lens, np.arange(tot_q, dtype=np.int32), tot_bytes)
        q_keys = np.tile(np.array([b"Name", b"score", b"pvalue", b"qvalue"], dtype="|S6"), n)

        quals = Qualifiers(keys=q_keys, values=q_vals, offsets=q_offs, lengths=q_lens)
        f_lens = np.full(n, 4, dtype=np.int32)
        f_offs = np.arange(0, tot_q, 4, dtype=np.int32)
        return Features(
            keys=np.full(n, int(FeatureKey(int(key))), dtype=np.uint8),
            intervals=self.intervals,
            qualifiers=quals,
            offsets=f_offs,
            lengths=f_lens,
        )


# Engine ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MotifScanner(Struct):
    r"""Rust SIMD ungapped position-weight motif scanner (`SimdLut16` `4x4` dinucleotide + `TFM-PVALUE` + FIMO `qvalues`)."""

    pvalue: float | None = 1e-4
    min_score: float | None = None
    both_strands: bool = True
    qvalue_by_motif: bool = True

    def __post_init__(self) -> None:
        if self.pvalue is None and self.min_score is None:
            raise ValueError("At least one of 'pvalue' or 'min_score' must be specified on MotifScanner.")
        if self.pvalue is not None and not (0.0 < float(self.pvalue) <= 1.0):
            raise ValueError(f"pvalue must lie in (0, 1], got {self.pvalue}.")

    @staticmethod
    def _bh_qvalues_1d(pvals: Types.Float64Array, n_tests: float) -> Types.Float32Array:
        k = len(pvals)
        if k == 0:
            return Types.EMPTY_F32
        eff_n = max(float(n_tests), float(k), 1.0)
        order = np.argsort(pvals, kind="stable")
        p_sorted = np.clip(pvals[order], 0.0, 1.0)
        ranks = np.arange(1, k + 1, dtype=np.float64)
        q_sorted = np.minimum(1.0, p_sorted * (eff_n / ranks))
        q_mono = np.minimum.accumulate(q_sorted[::-1])[::-1]
        out = np.empty(k, dtype=np.float32)
        out[order] = q_mono.astype(np.float32)
        return out

    @classmethod
    def _compute_fimo_qvalues(
        cls,
        pvalues: Types.Float32Array,
        motif_indices: Types.UInt32Array,
        window_counts: Types.UInt64Array,
        n_motifs: int,
        *,
        by_motif: bool,
    ) -> Types.Float32Array:
        n_hits = len(pvalues)
        if n_hits == 0:
            return Types.EMPTY_F32
        p64 = pvalues.astype(np.float64)
        if not by_motif or n_motifs <= 1:
            tot_w = float(np.sum(window_counts, dtype=np.uint64)) if len(window_counts) > 0 else float(n_hits)
            return cls._bh_qvalues_1d(p64, tot_w)
        indptr, order = RaggedBatch.bucket_by_u32(motif_indices, n_motifs)
        out = np.empty(n_hits, dtype=np.float32)
        for m in range(n_motifs):
            s, e = int(indptr[m]), int(indptr[m + 1])
            if e <= s:
                continue
            grp_idx = order[s:e]
            w_m = float(window_counts[m]) if m < len(window_counts) else float(e - s)
            out[grp_idx] = cls._bh_qvalues_1d(p64[grp_idx], w_m)
        return out

    def scan(
        self,
        seqs: Seq[Any] | Seqs[Any],
        motifs: Motif[Any] | Motifs[Any],
        *,
        pvalue: float | Sequence[float] | Types.Float32Array | None = None,
        min_score: float | Sequence[float] | Types.Float32Array | None = None,
        both_strands: bool | None = None,
    ) -> MotifHits:
        r"""Scan `seqs` against `motifs` in one L1-tiled SIMD pass, returning [`MotifHits`][baclib.seq.align.motif.MotifHits]."""
        seqs_b = seqs.to_batch() if isinstance(seqs, Seq) else seqs
        motifs_b = motifs.to_batch() if isinstance(motifs, Motif) else motifs
        n_m = len(motifs_b)
        if len(seqs_b) == 0 or len(seqs_b.seqs) == 0 or n_m == 0 or motifs_b.total_elements == 0:
            return MotifHits.empty()

        eff_pv = self.pvalue if pvalue is None else pvalue
        eff_ms = self.min_score if min_score is None else min_score
        if eff_pv is None and eff_ms is None:
            raise ValueError("At least one of 'pvalue' or 'min_score' must be provided.")

        th_pv: Types.Float32Array | None = motifs_b.score_thresholds(eff_pv) if eff_pv is not None else None
        if eff_ms is not None:
            if isinstance(eff_ms, (int, float, np.floating, np.integer)):
                ms_arr = np.full(n_m, float(eff_ms), dtype=np.float32)
            else:
                ms_arr = np.ascontiguousarray(eff_ms, dtype=np.float32).ravel()
                if len(ms_arr) != n_m:
                    raise ValueError(f"min_score length ({len(ms_arr)}) must match len(motifs) ({n_m}).")
            thresholds = (
                ms_arr if (th_pv is None or min_score is not None and pvalue is None) else np.maximum(th_pv, ms_arr)
            )
        else:
            assert th_pv is not None
            thresholds = th_pv

        req_both = self.both_strands if both_strands is None else bool(both_strands)
        alph = motifs_b.alphabet
        eff_both = req_both and alph.supports_canonical
        comp_lut = alph.complement_lut if eff_both else None

        seq_idx, mot_idx, starts, ends, strands, scores, pvals, win_cnts = NativeAlign.motif_scan(
            seqs_b, motifs_b, thresholds, comp_lut, eff_both
        )
        qvals = self._compute_fimo_qvalues(pvals, mot_idx, win_cnts, n_m, by_motif=bool(self.qvalue_by_motif))
        return MotifHits(
            seq_indices=seq_idx,
            motif_indices=mot_idx,
            intervals=Intervals(starts=starts, ends=ends, strands=strands),
            scores=scores,
            pvalues=pvals,
            qvalues=qvals,
        )

    def __call__(
        self,
        seqs: Seq[Any] | Seqs[Any],
        motifs: Motif[Any] | Motifs[Any],
        *,
        pvalue: float | Sequence[float] | Types.Float32Array | None = None,
        min_score: float | Sequence[float] | Types.Float32Array | None = None,
        both_strands: bool | None = None,
    ) -> MotifHits:
        r"""Alias for [`scan`][baclib.seq.align.motif.MotifScanner.scan]."""
        return self.scan(seqs, motifs, pvalue=pvalue, min_score=min_score, both_strands=both_strands)
