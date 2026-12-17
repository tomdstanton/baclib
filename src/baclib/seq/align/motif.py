r"""Rust SIMD ungapped PWM `MotifScanner` and `FIMO`-grade `MotifHit` / `MotifHits` SoA containers.

This module implements high-throughput ungapped Position Weight Matrix (PWM) motif scanning
([`MotifScanner`][baclib.seq.align.motif.MotifScanner]) and its Structure-of-Arrays (SoA) hit
containers ([`MotifHit`][baclib.seq.align.motif.MotifHit],
[`MotifHits`][baclib.seq.align.motif.MotifHits]). The Rust kernel executes zero-transpose,
in-place 4x4 dinucleotide `SimdLut16` (`NEON vqtbl1q_u8` / `AVX2 _mm256_shuffle_epi8`) and
general-alphabet `SimdLut32` superblock filtering with information-content-sorted early exit and
L1-tiled multi-motif Rayon parallelism.

In microbial genomics, ungapped PWM scanning identifies cis-regulatory elements across bacterial
chromosomes and plasmids (such as `NC_000913.3`) on both strands, including $\sigma^{70}$ `-35`/`-10`
promoters, Fur/LexA/CRP transcription factor binding sites, and riboswitch or terminator motifs, 
converting statistically calibrated hits directly into [`Features`][baclib.seq.models.Features]
annotations.

Mathematical model:
    For a motif of width $W$ with position probabilities $P_{j, a}$ and background frequencies
    $q_a$, the log-odds score of window $x_{i:i+W}$ is:

    $$
    S(x_{i:i+W}) = \sum_{j=0}^{W-1} \log_2 \frac{P_{j, x_{i+j}}}{q_{x_{i+j}}}
    $$

    Exact background tail probabilities are evaluated via `TFM-PVALUE` iterative granularity
    refinement (Touzet & Varré, 2007):

    $$
    p(s) = \Pr_{X \sim q^{\otimes W}}\!\bigl(S(X) \ge s\bigr)
    $$

    Multiple-testing correction (`qvalues`) applies the Benjamini-Hochberg step-up procedure
    (`FIMO`-style) across the exact count $M_{\mathrm{win}}$ of evaluated windows (per motif when
    `qvalue_by_motif=True` or pooled globally):

    $$
    q_{(r)} = \min_{k \ge r} \min\!\left(1,\; \frac{M_{\mathrm{win}}}{k}\, p_{(k)}\right)
    $$

References:
    - Touzet, H., & Varré, J.-S. (2007). Efficient and accurate P-value computation for Position
      Weight Matrices. *Algorithms for Molecular Biology*, 2, 15.
    - Grant, C. E., Bailey, T. L., & Noble, W. S. (2011). FIMO: scanning for occurrences of a
      given motif. *Bioinformatics*, 27(7), 1017-1018.
    - Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and
      powerful approach to multiple testing. *JRSS-B*, 57(1), 289-300.

Examples:
    Scan a bacterial contig on both strands for a regulatory motif, deduplicate overlapping hits,
    and export them as genomic `Features`:

    ```python
    import numpy as np
    from baclib.interval import Strand
    from baclib.seq.align.motif import MotifScanner
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.models import Seqs
    from baclib.seq.motifs import Motifs

    site = b"TTGACATATATA"
    site_rc = Seqs.from_parts([b"s"], [site]).reverse_complement()[0].seq.tobytes()
    probs = np.full((len(site), 4), 0.01, dtype=np.float32)
    for idx, base in enumerate(site):
        probs[idx, int(Alphabet.DNA.kmer_lut[base])] = 0.97
    motifs = Motifs.from_probs([b"sigma70_demo"], [probs], alphabet=Alphabet.DNA)

    flank = b"CGCGCGCGCGCGCGCGCGCGCGCG"
    seqs = Seqs.from_parts([b"NC_000913_reg"], [flank + site + flank + site_rc + flank])
    hits = MotifScanner(pvalue=1e-4, both_strands=True)(seqs, motifs).select_non_overlapping()
    assert len(hits) == 2
    assert set(int(st) for st in hits.intervals.strands) == {int(Strand.FORWARD), int(Strand.REVERSE)}
    assert len(hits.to_features(motifs)) == 2
    ```
"""

from collections.abc import Sequence
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.align import NativeAlign
from baclib._native.loader import Native
from baclib.interval import Interval, Intervals
from baclib.pipeline import Tool
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.seq.motifs import Motif, Motifs
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


# Containers -----------------------------------------------------------------------------------------------------------
class MotifHit(View["MotifHits"]):
    r"""Immutable zero-copy cursor over a single ungapped motif match on a sequence.

    Backed by a parent [`MotifHits`][baclib.seq.align.motif.MotifHits] batch, exposing scalar
    `seq_index`, `motif_index`, stranded `interval`, log-odds `score`, exact tail `pvalue`, and
    Benjamini-Hochberg `qvalue`.
    """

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


class MotifHits(Batch[MotifHit]):
    r"""Relational Structure-of-Arrays (SoA) batch of ungapped motif matches with `FIMO`-grade statistics.

    Stores matched sequence and motif indices, stranded genomic [`Intervals`][baclib.interval.Intervals],
    log-odds PWM scores, exact `TFM-PVALUE` tail probabilities, and Benjamini-Hochberg false
    discovery rate `qvalues` in parallel contiguous arrays.

    Attributes:
        seq_indices: 1D `uint32` index of the matched sequence in the scanned `Seqs` batch.
        motif_indices: 1D `uint32` index of the matched motif in the scanned `Motifs` batch.
        intervals: Stranded 0-based [`Intervals`][baclib.interval.Intervals] of each motif match
            (`Strand.FORWARD` / `Strand.REVERSE` / `Strand.UNSTRANDED`).
        scores: 1D `float32` ungapped log-odds PWM match scores (in bits).
        pvalues: 1D `float32` exact background tail probabilities $\Pr(S \ge s)$.
        qvalues: 1D `float32` Benjamini-Hochberg FDR-adjusted $q$-values across evaluated sequence
            windows.

    Examples:
        Resolve overlapping motif hits on a single sequence by maximum log-odds score:

        ```python
        from baclib.interval import Interval, Strand
        from baclib.seq.align.motif import MotifHit, MotifHits

        hits = MotifHits.from_list([
            MotifHit(0, 0, Interval(10, 22, Strand.FORWARD), score=14.2, pvalue=1e-5, qvalue=1e-3),
            MotifHit(0, 1, Interval(14, 26, Strand.FORWARD), score=18.5, pvalue=1e-6, qvalue=1e-4),
        ])
        best = hits.select_non_overlapping()
        assert len(best) == 1 and int(best[0].motif_index) == 1
        ```
    """

    _input_index_fields: ClassVar[tuple[str, ...]] = ("seq_indices", "motif_indices")

    seq_indices: Types.UInt32Array
    motif_indices: Types.UInt32Array
    intervals: Intervals
    scores: Types.Float32Array
    pvalues: Types.Float32Array
    qvalues: Types.Float32Array

    def select_non_overlapping(
        self,
        *,
        max_overlap: int = 0,
        strand_aware: bool = False,
    ) -> Self:
        r"""Select an exact maximum-score subset of hits per sequence overlapping by at most `max_overlap` bp.

        Solves weighted interval scheduling independently per `seq_index` in $O(n \log n)$ time.
        If any hit carries a non-positive log-odds score (valid under permissive `min_score`
        thresholds), shifts all weights strictly positive by `abs(min_score) + 1.0` before DP so
        every candidate remains eligible.

        Args:
            max_overlap: Maximum tolerated coordinate overlap in base pairs/residues between two
                retained hits.
            strand_aware: If `True`, resolve overlaps independently on `+` and `-` strands; if
                `False`, enforce non-overlap across both strands jointly.

        Returns:
            Filtered [`MotifHits`][baclib.seq.align.motif.MotifHits] batch maximizing total score.

        Examples:
            Compare strand-agnostic vs. strand-aware overlap resolution for a palindromic site:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.align.motif import MotifHit, MotifHits

            hits = MotifHits.from_list([
                MotifHit(0, 0, Interval(20, 32, Strand.FORWARD), score=15.0, pvalue=1e-5, qvalue=1e-3),
                MotifHit(0, 0, Interval(20, 32, Strand.REVERSE), score=14.0, pvalue=2e-5, qvalue=2e-3),
            ])
            assert len(hits.select_non_overlapping(strand_aware=False)) == 1
            assert len(hits.select_non_overlapping(strand_aware=True)) == 2
            ```
        """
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
        r"""Convert `MotifHits` into a [`Features`][baclib.seq.models.Features] annotation batch.

        Vectorizes all hit metadata in Rust without per-hit Python loops, attaching four
        [`Qualifiers`][baclib.seq.models.Qualifiers] per feature: `Name` (from `motifs.ids` or
        fallback `b"motif_<idx>"`), `score` (4 decimals), `pvalue` (6 decimals), and `qvalue`
        (6 decimals). Ready for direct export via GFF3 or GenBank writers.

        Args:
            motifs: Optional source [`Motifs`][baclib.seq.motifs.Motifs] batch supplying motif
                names via `motifs.ids` (falls back to `b"motif_{i}"` for missing or empty IDs).
            key: [`FeatureKey`][baclib.seq.models.FeatureKey] assigned to every emitted feature
                (defaults to `FeatureKey.REGULATORY`).

        Returns:
            [`Features`][baclib.seq.models.Features] batch of length `len(self)` carrying four
            qualifiers per hit.

        Examples:
            Convert motif hits into `REGULATORY` features with formatted qualifiers:

            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.align.motif import MotifHit, MotifHits
            from baclib.seq.models import FeatureKey

            hits = MotifHit(0, 0, Interval(5, 17, Strand.FORWARD), score=12.5, pvalue=1e-4, qvalue=5e-3).to_batch()
            feats = hits.to_features(key=FeatureKey.REGULATORY)
            assert len(feats) == 1
            assert int(feats.keys[0]) == int(FeatureKey.REGULATORY)
            ```
        """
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
class MotifScanner(Tool[tuple[Seqs, Motifs], MotifHits]):
    r"""Rust SIMD ungapped position-weight motif scanner (`SimdLut16` / `SimdLut32` + `TFM-PVALUE` + `FIMO` `qvalues`).

    Precompiles all forward (and, for complement-capable alphabets, reverse-complement) motif
    orientations into quantized SIMD lookup tables sorted by column information content so
    superblock early-exit skips non-matching genome windows in nanoseconds. Amortized runtime is
    $O(N_{\mathrm{bp}} \cdot N_{\mathrm{motifs}} \cdot W_{\mathrm{eff}} / W_{\mathrm{SIMD}})$
    across Rayon threads.

    Attributes:
        pvalue: Default exact `TFM-PVALUE` significance threshold in `(0, 1]` inverted into
            per-motif score cutoffs (set to `None` to threshold solely via `min_score`).
        min_score: Optional default raw log-odds score floor in bits. When both `pvalue` and
            `min_score` are configured on the scanner, each motif uses
            $\max(s_{\text{pvalue}}, s_{\text{min}})$.
        both_strands: Default flag scanning both `+` and `-` strands on complement-capable
            alphabets (`Alphabet.DNA`, `Alphabet.RNA`). Ignored automatically on amino-acid motifs.
        qvalue_by_motif: If `True` (matching `FIMO`), compute Benjamini-Hochberg `qvalues`
            independently per motif using that motif's evaluated window count; if `False`, pool
            all motifs into a single global FDR family.

    References:
        - Touzet, H., & Varré, J.-S. (2007). Efficient and accurate P-value computation for Position
          Weight Matrices. *Algorithms for Molecular Biology*, 2, 15.
        - Grant, C. E., Bailey, T. L., & Noble, W. S. (2011). FIMO: scanning for occurrences of a
          given motif. *Bioinformatics*, 27(7), 1017-1018.

    Examples:
        Scan a DNA sequence with a score threshold override and inspect exact $p$-values:

        ```python
        import numpy as np
        from baclib.seq.align.motif import MotifScanner
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.models import Seqs
        from baclib.seq.motifs import Motifs

        consensus = b"AATGATAAT"
        probs = np.full((len(consensus), 4), 0.01, dtype=np.float32)
        for i, b in enumerate(consensus):
            probs[i, int(Alphabet.DNA.kmer_lut[b])] = 0.97
        motifs = Motifs.from_probs([b"fur_box"], [probs], alphabet=Alphabet.DNA)
        seqs = Seqs.from_parts([b"contig"], [b"GGGGGGGG" + consensus + b"CCCCCCCC"])

        hits = MotifScanner(pvalue=1e-3, both_strands=False)(seqs, motifs)
        assert len(hits) == 1
        assert int(hits[0].interval.start) == 8 and float(hits[0].pvalue) <= 1e-3
        ```
    """

    streamable: ClassVar[bool] = False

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

    def __call__(
        self,
        seqs: Seq[Any] | Seqs[Any],
        motifs: Motif[Any] | Motifs[Any],
        *,
        pvalue: float | Sequence[float] | Types.Float32Array | None = None,
        min_score: float | Sequence[float] | Types.Float32Array | None = None,
        both_strands: bool | None = None,
    ) -> MotifHits:
        r"""Scan `seqs` against `motifs` in one L1-tiled SIMD pass, returning [`MotifHits`][baclib.seq.align.motif.MotifHits].

        Accepts either single cursor views (`Seq`, `Motif`) or full batches (`Seqs`, `Motifs`).
        Per-call `pvalue` and `min_score` overrides accept either a scalar or a per-motif sequence
        of length `len(motifs)`. Passing only `min_score` on a call overrides the scanner's
        default `pvalue` threshold; passing both takes the elementwise maximum threshold.

        Args:
            seqs: Single [`Seq`][baclib.seq.models.Seq] or [`Seqs`][baclib.seq.models.Seqs] batch
                to scan.
            motifs: Single [`Motif`][baclib.seq.motifs.Motif] or
                [`Motifs`][baclib.seq.motifs.Motifs] batch defining log-odds PWMs and backgrounds.
            pvalue: Optional scalar or per-motif sequence of `TFM-PVALUE` thresholds in `(0, 1]`.
            min_score: Optional scalar or per-motif sequence of minimum log-odds score thresholds.
            both_strands: Optional override for `self.both_strands` (only active on complement-
                capable alphabets).

        Returns:
            [`MotifHits`][baclib.seq.align.motif.MotifHits] batch with exact `scores`, `pvalues`,
            and Benjamini-Hochberg `qvalues`.

        Raises:
            ValueError: If neither `pvalue` nor `min_score` is set (on either the scanner or the
                call), or if a per-motif `min_score` sequence length does not match `len(motifs)`.

        Examples:
            Scan with an explicit `min_score` threshold on a single `Seq` cursor:

            ```python
            import numpy as np
            from baclib.seq.align.motif import MotifScanner
            from baclib.seq.alphabet import Alphabet
            from baclib.seq.models import Seqs
            from baclib.seq.motifs import Motifs

            site = b"CGTACGTA"
            probs = np.full((len(site), 4), 0.01, dtype=np.float32)
            for i, b in enumerate(site):
                probs[i, int(Alphabet.DNA.kmer_lut[b])] = 0.97
            motifs = Motifs.from_probs([b"pal"], [probs], alphabet=Alphabet.DNA)
            seq = Seqs.from_parts([b"s0"], [b"AAAA" + site + b"TTTT"])[0]
            hits = MotifScanner(pvalue=1e-3)(seq, motifs, min_score=10.0)
            assert len(hits) >= 1 and float(hits[0].score) >= 10.0
            ```
        """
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

        hits, win_cnts = NativeAlign.motif_scan(seqs_b, motifs_b, thresholds, comp_lut, eff_both, MotifHits)
        if len(hits) == 0:
            return hits
        qvals = self._compute_fimo_qvalues(
            hits.pvalues, hits.motif_indices, win_cnts, n_m, by_motif=bool(self.qvalue_by_motif)
        )
        return hits.replace(qvalues=qvals)
