r"""[Position weight matrix (PWM)](https://en.wikipedia.org/wiki/Position_weight_matrix) sequence motifs and gapped alignment profiles in Ragged Structure-of-Arrays layout.

Regulatory motifs in bacterial genomes (such as transcription factor binding sites, sigma-70
-35/-10 promoter boxes, and restriction-modification recognition sites) and homologous protein
family profiles ([MMseqs2](https://github.com/soedinglab/MMseqs2) /
[PSI-BLAST](https://blast.ncbi.nlm.nih.gov/) / [HH-suite](https://github.com/soedinglab/hh-suite)
style) are collections of variable-length $L_m \times K$ matrices. Packing them into contiguous
ragged arrays ([`Motifs`][baclib.seq.motifs.Motifs], [`Profiles`][baclib.seq.motifs.Profiles]) lets
[Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
scanners tile multiple motifs and short-circuit low-scoring windows using information-content
ordering.

Core representations:
    - **Position Probability Matrix (PPM) and log-odds PSSM**: Smooths column counts with a
      Dirichlet prior scaled by background frequencies $f_a$ and stores natural-log-odds scores
      $\ln(p_{i,a} / f_a)$ in nats.
    - **Information content and sequence logos**: Column information content is the
      [Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)
      $D_{\mathrm{KL}}(p_i \parallel f)$ in bits (Schneider & Stephens, 1990), with
      [sequence logo](https://en.wikipedia.org/wiki/Sequence_logo) heights $p_{i,a} \cdot I_i$.
    - **Exact null-distribution thresholds and p-values (TFM-PVALUE)**: Iterative
      granularity-refinement [dynamic programming](https://en.wikipedia.org/wiki/Dynamic_programming)
      (Touzet & Varré, 2007) computes exact upper-tail probabilities and inverse score cutoffs.
    - **Gapped sequence profiles (`Profiles`)**: Extend `Motifs` with Henikoff position-based MSA
      sequence weights (Henikoff & Henikoff, 1994), substitution-matrix conditional pseudocounts
      scaled by effective sequence diversity $N_{\mathrm{eff}}$, composition bias correction,
      position-specific `gap_open_del` and `gap_open_ins` penalties, and Karlin-Altschul
      extreme-value parameters $(\lambda, K)$ (Altschul et al., 1997).

References:
    - Schneider, T. D., & Stephens, R. M. (1990). Sequence logos: a new way to display consensus
      sequences. *Nucleic Acids Research*, 18(20), 6097-6100.
    - Henikoff, S., & Henikoff, J. G. (1994). Position-based sequence weights. *Journal of Molecular
      Biology*, 243(4), 574-578.
    - Altschul, S. F., Madden, T. L., Schäffer, A. A., Zhang, J., Zhang, Z., Miller, W., & Lipman,
      D. J. (1997). Gapped BLAST and PSI-BLAST: a new generation of protein database search programs.
      *Nucleic Acids Research*, 25(17), 3389-3402.
    - Touzet, H., & Varré, J.-S. (2007). Efficient and accurate P-value computation for Position
      Weight Matrices. *Algorithms for Molecular Biology*, 2, 15.

Examples:
    Construct a bacterial sigma-70 -10 Pribnow box DNA motif from aligned sites, inspect
    consensus, information content, reverse complement, and exact TFM-PVALUE thresholds:

    ```python
    import numpy as np
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.models import Seqs
    from baclib.seq.motifs import Motifs

    sites = Seqs.from_parts(
        [b"p1", b"p2", b"p3", b"p4"],
        [b"TATAAT", b"TATAAT", b"TAGAAT", b"TATGAT"],
    )
    motifs = Motifs.from_seqs(sites, id=b"sigma70_minus10", alphabet=Alphabet.DNA, pseudocount=0.25)
    assert bytes(motifs.consensus()[0].seq) == b"TATAAT"
    assert bytes(motifs.reverse_complement().consensus()[0].seq) == b"ATTATA"
    assert float(motifs.information_content[0]) > float(motifs.information_content[2])
    thresh = motifs.score_thresholds(pvalue=0.05)
    pvals = motifs.pvalues(thresh)
    assert float(pvals[0]) <= 0.05 + 1e-4
    ```
"""

from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.align import NativeAlign
from baclib.hashing import KeyedBase
from baclib.seq.align.base import AlignedBase
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


# Ungapped Motifs ------------------------------------------------------------------------------------------------------
class Motif[B: Motifs[Any] = Any](View[B]):
    r"""Zero-copy cursor over a single $L \times K$ motif in a [`Motifs`][baclib.seq.motifs.Motifs] batch.

    Exposes the motif identifier (`id`) and zero-copy $L \times K$ views of its position-probability
    matrix (`probs`) and natural-log-odds PSSM (`log_odds`).
    """

    __slots__ = ()
    _batch: B
    id: Column[bytes] = Column("ids", bytes)

    def __init__(
        self,
        id: bytes,
        probs: Types.Float32Array[int, int] | Sequence[Sequence[float]],
        *,
        log_odds: Types.Float32Array[int, int] | None = None,
        alphabet: Alphabet = Alphabet.DNA,
        background: Types.Float32Array | Sequence[float] | None = None,
    ) -> None:
        ids_arr, p_arr, lo_arr, bg_arr = Motifs._prepare_single(id, probs, log_odds, alphabet, background)
        self._bind_batch(
            Motifs(
                ids=ids_arr,
                probs=p_arr,
                log_odds=lo_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(p_arr)], dtype=np.int32),
                symbols=alphabet.symbols.copy(),
                background=bg_arr,
            ),
            0,
        )

    @property
    def probs(self) -> Types.Float32Array[int, int]:
        r"""Zero-copy $L \times K$ position-probability matrix view."""
        off = int(self._batch.offsets[self._index])
        return self._batch.probs[off : off + int(self._batch.lengths[self._index])]

    @property
    def log_odds(self) -> Types.Float32Array[int, int]:
        r"""Zero-copy $L \times K$ log-odds matrix $\ln(p_{i,a} / f_a)$ in nats."""
        off = int(self._batch.offsets[self._index])
        return self._batch.log_odds[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the width of this motif in sequence columns."""
        return int(self._batch.lengths[self._index])


class Motifs[T: Motif[Any] = Motif](RaggedBatch[T], KeyedBase):
    r"""Ragged Structure-of-Arrays (SoA) batch of ungapped [position weight matrix](https://en.wikipedia.org/wiki/Position_weight_matrix) motifs.

    Concatenates $M$ variable-length motifs over a shared $K$-symbol alphabet into contiguous
    $L_{\mathrm{tot}} \times K$ `probs` and natural-log-odds `log_odds` (in nats) matrices
    indexed by `offsets` and `lengths`. Supports
    [Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)
    information content in bits, [sequence logo](https://en.wikipedia.org/wiki/Sequence_logo)
    heights, exact parallel TFM-PVALUE thresholds and tail probabilities, Watson-Crick reverse
    complementation, and reduced-alphabet projection (such as `Alphabet.MMSEQS` or
    `Alphabet.MURPHY`).

    Attributes:
        ids: Fixed-width byte-string motif identifiers.
        probs: Concatenated $L_{\mathrm{tot}} \times K$ position-probability matrices.
        log_odds: Concatenated $L_{\mathrm{tot}} \times K$ natural-log-odds matrices in nats.
        offsets: Column start offsets into `probs` and `log_odds` per motif.
        lengths: Motif widths (number of columns) per motif.
        symbols: Shared uppercase primary alphabet symbol bytes of length $K$.
        background: Shared length-$K$ normalized background symbol frequencies $f_a$.

    Examples:
        Build a bacterial palindrome-like RM motif from raw base counts and compute exact P-values:

        ```python
        import numpy as np
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.motifs import Motifs

        # EcoRI GAATTC count matrix (rows = positions, cols = A, C, G, T)
        counts = np.array([
            [0, 0, 20, 0],
            [20, 0, 0, 0],
            [20, 0, 0, 0],
            [0, 0, 0, 20],
            [0, 0, 0, 20],
            [0, 20, 0, 0],
        ], dtype=np.float64)
        m = Motifs.from_counts([b"EcoRI"], [counts], alphabet=Alphabet.DNA, pseudocount=0.5)
        assert bytes(m.consensus()[0].seq) == b"GAATTC"
        assert bytes(m.reverse_complement().consensus()[0].seq) == b"GAATTC"
        max_score = float(m[0].log_odds.max(axis=1).sum())
        assert float(m.pvalues(max_score)[0]) < 1e-3
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("probs", "log_odds")
    _shared_fields: ClassVar[tuple[str, ...]] = ("symbols", "background")

    ids: Types.BytesArray
    probs: Types.Float32Array[int, int]
    log_odds: Types.Float32Array[int, int]
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    symbols: Types.UInt8Array = field(default_factory=lambda: Alphabet.AMINO.symbols.copy())
    background: Types.Float32Array = field(default_factory=lambda: np.full(20, 0.05, dtype=np.float32))

    @staticmethod
    def _default_alphabet_for_width(k: int) -> Alphabet:
        for cand in (Alphabet.DNA, Alphabet.AMINO, Alphabet.MMSEQS, Alphabet.MURPHY, Alphabet.DAYHOFF):
            if len(cand) == k:
                return cand
        return Alphabet(symbols=np.arange(max(k, 2), dtype=np.uint8))

    @classmethod
    def resolve_alphabet_symbols(cls, symbols: Types.UInt8Array) -> Alphabet:
        r"""Resolve a 1D primary symbol array to a predefined [`Alphabet`][baclib.seq.alphabet.Alphabet] singleton or a custom `Alphabet`."""
        for cand in (Alphabet.DNA, Alphabet.RNA, Alphabet.AMINO, Alphabet.MMSEQS, Alphabet.MURPHY, Alphabet.DAYHOFF):
            if np.array_equal(symbols, cand.symbols):
                return cand
        return Alphabet(symbols=symbols.copy())

    @classmethod
    def _prepare_single(
        cls,
        id: bytes,
        probs: Types.Float32Array[int, int] | Sequence[Sequence[float]],
        log_odds: Types.Float32Array[int, int] | None,
        alphabet: Alphabet,
        background: Types.Float32Array | Sequence[float] | None,
    ) -> tuple[Types.BytesArray, Types.Float32Array[int, int], Types.Float32Array[int, int], Types.Float32Array]:
        p_arr = np.ascontiguousarray(probs, dtype=np.float32)
        if p_arr.ndim != 2 or p_arr.shape[1] != len(alphabet):
            raise ValueError(f"probs shape {p_arr.shape} must be (L, {len(alphabet)}) for {alphabet}.")
        bg_arr = cls._resolve_background(len(alphabet), background)
        lo_arr = (
            cls._compute_log_odds(p_arr, bg_arr)
            if log_odds is None
            else np.ascontiguousarray(log_odds, dtype=np.float32)
        )
        raw_id = bytes(id)
        ids_arr = np.array([raw_id], dtype=f"|S{max(len(raw_id), 1)}")
        return ids_arr, p_arr, lo_arr, bg_arr

    @staticmethod
    def _resolve_background(k: int, background: Types.Float32Array | Sequence[float] | None) -> Types.Float32Array:
        if background is None:
            return np.full(k, 1.0 / float(max(k, 1)), dtype=np.float32)
        bg = np.ascontiguousarray(background, dtype=np.float64).ravel()
        if len(bg) != k:
            raise ValueError(f"background length ({len(bg)}) must match alphabet size ({k}).")
        bg = np.maximum(bg, 1e-9)
        bg /= float(np.sum(bg))
        return bg.astype(np.float32)

    @staticmethod
    def _compute_log_odds(
        probs: Types.Float32Array[int, int],
        background: Types.Float32Array,
    ) -> Types.Float32Array[int, int]:
        if len(probs) == 0:
            return np.empty_like(probs, dtype=np.float32)
        p64 = np.maximum(probs.astype(np.float64), 1e-9)
        bg64 = np.maximum(background.astype(np.float64), 1e-9)[None, :]
        return np.log(p64 / bg64).astype(np.float32)

    def __post_init__(self) -> None:
        r"""Normalize empty shapes, infer default `symbols`/`background`, and validate $L_{\mathrm{tot}} \times K$ alignment.

        Raises:
            ValueError: If `probs`/`log_odds` widths or `background` length disagree with `len(symbols)`.
        """
        syms = self.symbols
        if len(syms) == 0:
            k_inferred = int(self.probs.shape[1]) if self.probs.shape[1] > 0 else 20
            syms = self._default_alphabet_for_width(k_inferred).symbols
            object.__setattr__(self, "symbols", syms)
        k = len(syms)
        p_arr = self.probs
        if p_arr.size == 0 and p_arr.shape != (0, k):
            p_arr = np.empty((0, k), dtype=np.float32)
            object.__setattr__(self, "probs", p_arr)
        lo_arr = self.log_odds
        if lo_arr.size == 0 and lo_arr.shape != (0, k):
            lo_arr = np.empty((0, k), dtype=np.float32)
            object.__setattr__(self, "log_odds", lo_arr)
        if p_arr.shape[1] != k or lo_arr.shape != p_arr.shape:
            raise ValueError(f"probs {p_arr.shape} and log_odds {lo_arr.shape} must both have shape (L_tot, {k}).")
        bg = self.background
        if len(bg) == 0:
            object.__setattr__(self, "background", np.full(k, 1.0 / float(k), dtype=np.float32))
        elif len(bg) != k:
            raise ValueError(f"background length ({len(bg)}) must match symbols length ({k}).")

    @property
    def alphabet(self) -> Alphabet:
        r"""Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] matching `self.symbols`."""
        return self.resolve_alphabet_symbols(self.symbols)

    @property
    def n_symbols(self) -> int:
        r"""Number of alphabet symbols $K$."""
        return len(self.symbols)

    @property
    def information_content(self) -> Types.Float32Array:
        r"""Active per-column [Kullback-Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence) $I_i = \sum_a p_{i,a} \log_2(p_{i,a} / f_a)$ in bits."""
        s, e = self.active_bounds
        if s >= e:
            return np.empty(0, dtype=np.float32)
        p = np.maximum(self.probs[s:e].astype(np.float64), 1e-12)
        bg = np.maximum(self.background.astype(np.float64), 1e-12)[None, :]
        ic = np.sum(p * np.log2(p / bg), axis=1)
        return np.maximum(ic, 0.0).astype(np.float32)

    @property
    def logo_heights(self) -> Types.Float32Array[int, int]:
        r"""Active [sequence logo](https://en.wikipedia.org/wiki/Sequence_logo) residue heights $p_{i,a} \cdot D_{\mathrm{KL}}(p_i \parallel f)$ in bits."""
        s, e = self.active_bounds
        if s >= e:
            return np.empty((0, len(self.symbols)), dtype=np.float32)
        return (self.probs[s:e] * self.information_content[:, None]).astype(np.float32)

    def consensus(self) -> Seqs:
        r"""Materialize maximum-probability consensus sequences as a [`Seqs`][baclib.seq.models.Seqs] batch.

        Selects $\arg\max_a p_{i,a}$ at each column across all motifs in $O(L_{\mathrm{act}} K)$ time.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 with `self.ids`.
        """
        n = len(self)
        if n == 0:
            return Seqs.empty()
        s, e = self.active_bounds
        norm_offs = self.lengths_to_offsets(self.lengths)
        if s >= e:
            return Seqs(ids=self.ids, seqs=np.empty(0, dtype=np.uint8), offsets=norm_offs, lengths=self.lengths)
        best_idx = np.argmax(self.probs[s:e], axis=1)
        cons_bytes = np.ascontiguousarray(self.symbols[best_idx], dtype=np.uint8)
        return Seqs(ids=self.ids, seqs=cons_bytes, offsets=norm_offs, lengths=self.lengths)

    def reverse_complement(self) -> Self:
        r"""Return a reverse-complemented motif or profile batch for complement-capable alphabets (DNA, RNA).

        Reverses the column order of every motif and permutes columns along the symbol axis
        according to Watson-Crick complementation (A/T or A/U and C/G), updating `probs`,
        `log_odds`, `background`, and any subclass per-column ragged fields (such as
        `gap_open_del` and `gap_open_ins`).

        Returns:
            New batch of the same concrete class containing reverse-complemented motifs or profiles.

        Raises:
            ValueError: If `self.alphabet` does not define a nucleotide complement table.
        """
        alph = self.alphabet
        if not alph.supports_canonical:
            raise ValueError(f"reverse_complement requires a complement-capable alphabet, got {alph}.")
        comp_bytes = alph.complement_lut[self.symbols]
        perm = alph.kmer_lut[comp_bytes].astype(np.intp)
        inv_perm = np.argsort(perm)
        rc_bg = np.ascontiguousarray(self.background[inv_perm], dtype=np.float32)

        n = len(self)
        s, e = self.active_bounds
        norm_offs = self.lengths_to_offsets(self.lengths)
        if n == 0 or s >= e:
            return self.replace(
                probs=np.empty((0, len(self.symbols)), dtype=np.float32),
                log_odds=np.empty((0, len(self.symbols)), dtype=np.float32),
                offsets=norm_offs,
                background=rc_bg,
            )

        rec_i = self.expand_offsets_u32(self.offsets, self.lengths)
        local_k = np.arange(e - s, dtype=np.intp) - norm_offs[rec_i].astype(np.intp)
        rev_idx = (self.offsets[rec_i] + self.lengths[rec_i] - 1).astype(np.intp) - local_k

        rc_probs = np.ascontiguousarray(self.probs[rev_idx][:, inv_perm], dtype=np.float32)
        rc_lo = np.ascontiguousarray(self.log_odds[rev_idx][:, inv_perm], dtype=np.float32)
        updates: dict[str, Any] = {
            "probs": rc_probs,
            "log_odds": rc_lo,
            "offsets": norm_offs,
            "background": rc_bg,
        }
        for rf in self._ragged_array_fields:
            if rf not in ("probs", "log_odds"):
                arr = getattr(self, rf)
                if len(arr) >= e:
                    updates[rf] = np.ascontiguousarray(arr[rev_idx])
        return self.replace(**updates)

    def score_thresholds(
        self,
        pvalue: float | Sequence[float] | Types.Float32Array = 1e-4,
    ) -> Types.Float32Array:
        r"""Compute exact TFM-PVALUE log-odds score thresholds for target $p$-values in parallel.

        Uses iterative granularity-refinement dynamic programming over the i.i.d. background score
        distribution $H_0$ (Touzet & Varré, 2007) to find the smallest log-odds cutoff (in nats)
        per motif whose upper-tail probability does not exceed `pvalue`.

        Args:
            pvalue: Scalar target $p$-value in (0, 1] applied to every motif, or a sequence of
                length `len(self)` giving per-motif $p$-values.

        Returns:
            Exact log-odds score cutoffs in nats of length `len(self)`.

        Raises:
            ValueError: If a sequence `pvalue` length mismatches `len(self)` or any value lies
                outside (0, 1].

        References:
            - Touzet, H., & Varré, J.-S. (2007). Efficient and accurate P-value computation for
              Position Weight Matrices. *Algorithms for Molecular Biology*, 2, 15.
        """
        n = len(self)
        if n == 0:
            return np.empty(0, dtype=np.float32)
        if isinstance(pvalue, (int, float, np.floating, np.integer)):
            pv_arr = np.full(n, float(pvalue), dtype=np.float32)
        else:
            pv_arr = np.ascontiguousarray(pvalue, dtype=np.float32).ravel()
            if len(pv_arr) != n:
                raise ValueError(f"pvalue length ({len(pv_arr)}) must match len(self) ({n}).")
        if np.any((pv_arr <= 0.0) | (pv_arr > 1.0) | np.isnan(pv_arr)):
            raise ValueError("All p-value thresholds must lie in (0, 1].")
        return NativeAlign.motifs_score_thresholds(self, pv_arr)

    def pvalues(
        self,
        scores: float | Sequence[float] | Types.Float32Array,
        motif_indices: int | Sequence[int] | Types.UInt32Array | None = None,
    ) -> Types.Float32Array:
        r"""Evaluate exact TFM-PVALUE upper-tail probabilities $\Pr(S \ge s \mid H_0)$ for `scores`.

        Computes exact null-model tail probabilities in parallel across
        [Rayon](https://github.com/rayon-rs/rayon) workers via iterative granularity-refinement
        dynamic programming (Touzet & Varré, 2007).

        Args:
            scores: Scalar log-odds score (in nats) or sequence of candidate match scores.
            motif_indices: 0-based motif indices into `self` matching each entry in `scores`. May
                be omitted when `len(self) == 1` or `len(scores) == len(self)`.

        Returns:
            Exact upper-tail $p$-values aligned with `scores`.

        Raises:
            ValueError: If `motif_indices` is omitted when `len(scores) != len(self)` and
                `len(self) > 1`, or if `len(motif_indices) != len(scores)`.
            IndexError: If any motif index is out of bounds.
        """
        n_m = len(self)
        sc_arr = (
            np.array([float(scores)], dtype=np.float32)
            if isinstance(scores, (int, float, np.floating, np.integer))
            else np.ascontiguousarray(scores, dtype=np.float32).ravel()
        )
        n_q = len(sc_arr)
        if n_q == 0 or n_m == 0:
            return np.ones(n_q, dtype=np.float32)
        if motif_indices is None:
            if n_m == 1:
                mi_arr = np.zeros(n_q, dtype=np.uint32)
            elif n_q == n_m:
                mi_arr = np.arange(n_m, dtype=np.uint32)
            else:
                raise ValueError(
                    f"motif_indices is required when len(scores) ({n_q}) != len(motifs) ({n_m}) and len(motifs) > 1."
                )
        elif isinstance(motif_indices, (int, np.integer)):
            mi_arr = np.full(n_q, int(motif_indices), dtype=np.uint32)
        else:
            mi_arr = np.ascontiguousarray(motif_indices, dtype=np.uint32).ravel()
            if len(mi_arr) != n_q:
                raise ValueError(f"motif_indices length ({len(mi_arr)}) must match len(scores) ({n_q}).")
        if np.any(mi_arr >= np.uint32(n_m)):
            raise IndexError(f"motif_indices out of bounds for len(motifs)={n_m}.")
        return NativeAlign.motifs_pvalues(self, sc_arr, mi_arr)

    def project_alphabet(self, target_alphabet: Alphabet) -> Self:
        r"""Project probabilities, background, and log-odds onto `target_alphabet` (such as `Alphabet.MMSEQS`).

        Sums symbol probabilities and background frequencies across each equivalence class of
        `target_alphabet`, renormalizes each column to sum to 1.0, and recomputes natural
        log-odds $W'_{i,c} = \ln(p'_{i,c} / f'_c)$.

        Args:
            target_alphabet: Reduced or target [`Alphabet`][baclib.seq.alphabet.Alphabet] onto which
                `self.symbols` are aggregated via `target_alphabet.kmer_lut`.

        Returns:
            New batch of the same concrete class parameterized over `target_alphabet.symbols`
            (or `self` unchanged if `symbols` already match).

        Raises:
            ValueError: If none of `self.symbols` map into `target_alphabet`.
        """
        if np.array_equal(self.symbols, target_alphabet.symbols):
            return self
        k_tgt = len(target_alphabet)
        tgt_bins = target_alphabet.kmer_lut[self.symbols]
        valid = tgt_bins < k_tgt
        if not np.any(valid):
            raise ValueError(f"No symbols in {self.symbols.tobytes()!r} map into target_alphabet {target_alphabet}.")

        ind = np.zeros((int(np.count_nonzero(valid)), k_tgt), dtype=np.float64)
        ind[np.arange(len(ind)), tgt_bins[valid]] = 1.0
        proj_bg = self.background[valid].astype(np.float64) @ ind
        proj_bg = np.maximum(proj_bg, 1e-9)
        proj_bg /= float(np.sum(proj_bg))
        bg_f32 = proj_bg.astype(np.float32)

        s, e = self.active_bounds
        norm_offs = self.lengths_to_offsets(self.lengths)
        if len(self) == 0 or s >= e:
            empty_2d = np.empty((0, k_tgt), dtype=np.float32)
            updates_empty: dict[str, Any] = {
                "probs": empty_2d,
                "log_odds": empty_2d.copy(),
                "offsets": norm_offs,
                "symbols": target_alphabet.symbols.copy(),
                "background": bg_f32,
            }
            for rf in self._ragged_array_fields:
                if rf not in ("probs", "log_odds"):
                    updates_empty[rf] = np.empty(0, dtype=self._field_dtypes[rf])
            return self.replace(**updates_empty)

        act_p = self.probs[s:e].astype(np.float64)
        proj_p = np.maximum(act_p[:, valid] @ ind, 1e-9)
        proj_p /= np.sum(proj_p, axis=1, keepdims=True)
        p_f32 = np.ascontiguousarray(proj_p, dtype=np.float32)
        lo_f32 = self._compute_log_odds(p_f32, bg_f32)

        updates: dict[str, Any] = {
            "probs": p_f32,
            "log_odds": lo_f32,
            "offsets": norm_offs,
            "symbols": target_alphabet.symbols.copy(),
            "background": bg_f32,
        }
        for rf in self._ragged_array_fields:
            if rf not in ("probs", "log_odds"):
                updates[rf] = np.ascontiguousarray(getattr(self, rf)[s:e])
        return self.replace(**updates)

    @classmethod
    def empty(cls, alphabet: Alphabet = Alphabet.AMINO) -> Self:
        r"""Construct an empty 0-record `Motifs` batch parameterized by `alphabet`.

        Args:
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] defining the column
                width $K$ and uniform default background.

        Returns:
            Empty `Motifs` container with $0 \times K$ `probs` and `log_odds` matrices.
        """
        k = len(alphabet)
        z2 = np.empty((0, k), dtype=np.float32)
        zi = np.empty(0, dtype=np.int32)
        return cls(
            ids=np.empty(0, dtype="|S1"),
            probs=z2,
            log_odds=z2.copy(),
            offsets=zi,
            lengths=zi.copy(),
            symbols=alphabet.symbols.copy(),
            background=cls._resolve_background(k, None),
        )

    @classmethod
    def from_probs(
        cls,
        ids: Sequence[bytes] | Types.BytesArray,
        probs: Types.Float32Array[int, int] | Sequence[np.ndarray[Any, Any]],
        offsets: Types.Int32Array | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        alphabet: Alphabet = Alphabet.DNA,
        background: Types.Float32Array | Sequence[float] | None = None,
    ) -> Self:
        r"""Construct `Motifs` from probability matrices and compute natural log-odds.

        Clamps probabilities below 1e-9, normalizes each column row to sum to 1.0, and evaluates
        natural log-odds $W_{i,a} = \ln(p_{i,a} / f_a)$ in nats.

        Args:
            ids: Motif byte identifiers aligned 1-to-1 with the motifs.
            probs: Stacked $L_{\mathrm{tot}} \times K$ matrix (paired with `lengths` and optional
                `offsets`) or sequence of per-motif $L_m \times K$ matrices.
            offsets: Start offsets when `probs` is a pre-stacked 2D array.
            lengths: Motif widths when `probs` is a pre-stacked 2D array.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] of size $K$.
            background: Length-$K$ background distribution $f_a$ (normalized automatically; `None`
                uses uniform $1 / K$).

        Returns:
            Packed [`Motifs`][baclib.seq.motifs.Motifs] container.

        Raises:
            ValueError: If any input matrix does not have shape `(L, len(alphabet))`, if a stacked
                2D `probs` array with multiple `ids` omits both `lengths` and `offsets`, if
                `offsets` is invalid, if `len(ids)` mismatches the number of motifs, or if
                `len(background)` mismatches `len(alphabet)`.
        """
        k = len(alphabet)
        bg = cls._resolve_background(k, background)
        if isinstance(probs, np.ndarray) and probs.ndim == 2:
            p_raw = np.ascontiguousarray(probs, dtype=np.float64)
            if p_raw.shape[1] != k:
                raise ValueError(f"probs shape {p_raw.shape} must have {k} columns matching {alphabet}.")
            n_ids = len(ids)
            if lengths is None:
                if n_ids == 0:
                    lens = Types.EMPTY_I32
                    offs = Types.EMPTY_I32
                elif n_ids == 1:
                    lens = np.array([len(p_raw)], dtype=np.int32)
                    offs = (
                        np.array([0], dtype=np.int32)
                        if offsets is None
                        else np.ascontiguousarray(offsets, dtype=np.int32).ravel()
                    )
                elif offsets is not None:
                    offs = np.ascontiguousarray(offsets, dtype=np.int32).ravel()
                    if len(offs) != n_ids:
                        raise ValueError(f"offsets length ({len(offs)}) must match ids length ({n_ids}).")
                    lens = np.empty(n_ids, dtype=np.int32)
                    lens[:-1] = offs[1:] - offs[:-1]
                    lens[-1] = np.int32(len(p_raw)) - offs[-1]
                    if bool(np.any(lens < 0)):
                        raise ValueError("offsets must be non-decreasing and within len(probs).")
                else:
                    raise ValueError(
                        f"lengths or offsets is required when passing a stacked 2D probs array with {n_ids} ids."
                    )
            else:
                lens = np.ascontiguousarray(lengths, dtype=np.int32).ravel()
                offs = (
                    cls.lengths_to_offsets(lens)
                    if offsets is None
                    else np.ascontiguousarray(offsets, dtype=np.int32).ravel()
                )
        else:
            mats: list[np.ndarray[Any, Any]] = []
            for m_in in probs:
                m = np.asarray(m_in, dtype=np.float64)
                if m.ndim != 2 or m.shape[1] != k:
                    raise ValueError(f"Each motif matrix must have shape (L, {k}) for {alphabet}, got {m.shape}.")
                mats.append(m)
            if not mats:
                if len(ids) != 0:
                    raise ValueError(f"ids length ({len(ids)}) must match motif count (0).")
                return cls.empty(alphabet=alphabet)
            lens = np.array([len(m) for m in mats], dtype=np.int32)
            offs = cls.lengths_to_offsets(lens)
            p_raw = np.vstack(mats) if sum(len(m) for m in mats) > 0 else np.empty((0, k), dtype=np.float64)

        ids_arr = ids if isinstance(ids, np.ndarray) and ids.dtype.kind in ("S", "a") else np.array(ids, dtype="S")
        if len(ids_arr) != len(lens):
            raise ValueError(f"ids length ({len(ids_arr)}) must match motif count ({len(lens)}).")
        if len(p_raw) > 0:
            p_clamped = np.maximum(p_raw, 1e-9)
            p_norm = (p_clamped / np.sum(p_clamped, axis=1, keepdims=True)).astype(np.float32)
        else:
            p_norm = np.empty((0, k), dtype=np.float32)
        return cls(
            ids=ids_arr,
            probs=p_norm,
            log_odds=cls._compute_log_odds(p_norm, bg),
            offsets=offs,
            lengths=lens,
            symbols=alphabet.symbols.copy(),
            background=bg,
        )

    @classmethod
    def from_counts(
        cls,
        ids: Sequence[bytes] | Types.BytesArray,
        counts: np.ndarray[Any, Any] | Sequence[np.ndarray[Any, Any]],
        offsets: Types.Int32Array | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        alphabet: Alphabet = Alphabet.DNA,
        background: Types.Float32Array | Sequence[float] | None = None,
        pseudocount: float = 1.0,
    ) -> Self:
        r"""Construct `Motifs` from raw residue count matrices with Dirichlet prior `pseudocount * background`.

        Smooths non-negative counts with the Dirichlet prior before computing natural log-odds
        $W_{i,a} = \ln(p_{i,a} / f_a)$.

        Args:
            ids: Motif byte identifiers.
            counts: Stacked $L_{\mathrm{tot}} \times K$ count matrix or sequence of $L_m \times K$
                count matrices.
            offsets: Start offsets when `counts` is a stacked 2D array.
            lengths: Motif widths when `counts` is a stacked 2D array.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] of size $K$.
            background: Length-$K$ background distribution $f_a$ (`None` uses uniform $1 / K$).
            pseudocount: Positive Dirichlet prior mass distributed proportionally to `background`.

        Returns:
            Packed [`Motifs`][baclib.seq.motifs.Motifs] container with Dirichlet-smoothed `probs`
            and `log_odds`.

        Raises:
            ValueError: If any count matrix does not have shape `(L, len(alphabet))`, if `len(ids)`
                mismatches the number of motifs, or if `len(background)` mismatches `len(alphabet)`.
        """
        k = len(alphabet)
        bg = cls._resolve_background(k, background)
        prior = max(float(pseudocount), 1e-9) * bg.astype(np.float64)[None, :]
        if isinstance(counts, np.ndarray) and counts.ndim == 2:
            if counts.shape[1] != k:
                raise ValueError(f"counts shape {counts.shape} must have {k} columns matching {alphabet}.")
            smoothed = np.maximum(counts.astype(np.float64), 0.0) + prior
            return cls.from_probs(ids, smoothed, offsets=offsets, lengths=lengths, alphabet=alphabet, background=bg)
        mats: list[np.ndarray[Any, Any]] = []
        for m_in in counts:
            m = np.asarray(m_in, dtype=np.float64)
            if m.ndim != 2 or m.shape[1] != k:
                raise ValueError(f"Each count matrix must have shape (L, {k}) for {alphabet}, got {m.shape}.")
            mats.append(np.maximum(m, 0.0) + prior)
        return cls.from_probs(ids, mats, alphabet=alphabet, background=bg)

    @classmethod
    def from_seqs(
        cls,
        seqs: Seqs[Any],
        *,
        id: bytes = b"motif",
        alphabet: Alphabet = Alphabet.DNA,
        background: Types.Float32Array | Sequence[float] | None = None,
        pseudocount: float = 0.5,
    ) -> Self:
        r"""Build a single ungapped `Motifs` batch from equal-length aligned site instances in `seqs`.

        Tallies column-wise symbol occurrences in $O(N L)$ via vectorized
        [NumPy](https://numpy.org/) `np.bincount` (ignoring wildcard and out-of-alphabet bytes) and
        delegates to [`from_counts`][baclib.seq.motifs.Motifs.from_counts].

        Args:
            seqs: [`Seqs`][baclib.seq.models.Seqs] batch of equal-length aligned binding sites.
            id: Byte identifier assigned to the constructed motif.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet].
            background: Length-$K$ background distribution (`None` uses uniform $1 / K$).
            pseudocount: Positive Dirichlet prior weight.

        Returns:
            Single-record [`Motifs`][baclib.seq.motifs.Motifs] batch (or `cls.empty(alphabet)` if
            `seqs` is empty).

        Raises:
            ValueError: If input sequences in `seqs` do not all share the same length.
        """
        n = len(seqs)
        if n == 0:
            return cls.empty(alphabet=alphabet)
        width = int(seqs.lengths[0])
        if not np.all(seqs.lengths == width):
            raise ValueError(
                "Motifs.from_seqs requires equal-length site sequences; use Profiles.from_seqs for variable lengths."
            )
        k = len(alphabet)
        s, e = seqs.active_bounds
        if width == 0 or s >= e:
            counts = np.zeros((width, k), dtype=np.float64)
        else:
            codes = alphabet.kmer_lut[seqs.seqs[s:e]].astype(np.intp, copy=False)
            valid = codes < k
            if np.any(valid):
                cols = np.broadcast_to(np.arange(width, dtype=np.intp), (n, width)).ravel()[valid]
                counts = np.bincount(cols * k + codes[valid], minlength=width * k).reshape(width, k).astype(np.float64)
            else:
                counts = np.zeros((width, k), dtype=np.float64)
        return cls.from_counts(
            [bytes(id)],
            counts,
            lengths=np.array([width], dtype=np.int32),
            alphabet=alphabet,
            background=background,
            pseudocount=pseudocount,
        )


# Gapped Sequence Profiles ---------------------------------------------------------------------------------------------
class Profile(Motif["Profiles"]):
    r"""Zero-copy cursor over a single gapped $L \times K$ profile in a [`Profiles`][baclib.seq.motifs.Profiles] batch.

    Extends [`Motif`][baclib.seq.motifs.Motif] with effective sequence diversity (`neff`) and
    zero-copy per-column deletion and insertion gap-open penalty slices (`gap_open_del`,
    `gap_open_ins`).
    """

    __slots__ = ()
    _batch: Profiles
    neff: Column[float] = Column("neff", float)

    def __init__(
        self,
        id: bytes,
        probs: Types.Float32Array[int, int] | Sequence[Sequence[float]],
        *,
        log_odds: Types.Float32Array[int, int] | None = None,
        gap_open_del: Types.Int8Array | Sequence[int] | None = None,
        gap_open_ins: Types.Int8Array | Sequence[int] | None = None,
        neff: float = 1.0,
        alphabet: Alphabet = Alphabet.AMINO,
        background: Types.Float32Array | Sequence[float] | None = None,
        karlin_stats: Types.Float32Array | Sequence[float] | None = None,
        default_gap_open: int = 11,
    ) -> None:
        ids_arr, p_arr, lo_arr, bg_arr = Motifs._prepare_single(id, probs, log_odds, alphabet, background)
        ln = len(p_arr)
        g_def = max(1, min(int(default_gap_open), 127))
        gd = (
            np.full(ln, g_def, dtype=np.int8)
            if gap_open_del is None
            else np.ascontiguousarray(gap_open_del, dtype=np.int8)
        )
        gi = (
            np.full(ln, g_def, dtype=np.int8)
            if gap_open_ins is None
            else np.ascontiguousarray(gap_open_ins, dtype=np.int8)
        )
        ks = (
            SubstitutionMatrix.BLOSUM62.karlin_stats.copy()
            if karlin_stats is None
            else np.ascontiguousarray(karlin_stats, dtype=np.float32)
        )
        self._bind_batch(
            Profiles(
                ids=ids_arr,
                probs=p_arr,
                log_odds=lo_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([ln], dtype=np.int32),
                symbols=alphabet.symbols.copy(),
                background=bg_arr,
                gap_open_del=gd,
                gap_open_ins=gi,
                neff=np.array([float(neff)], dtype=np.float32),
                karlin_stats=ks,
            ),
            0,
        )

    @property
    def gap_open_del(self) -> Types.Int8Array:
        r"""Zero-copy per-column profile-deletion gap-open penalties."""
        off = int(self._batch.offsets[self._index])
        return self._batch.gap_open_del[off : off + int(self._batch.lengths[self._index])]

    @property
    def gap_open_ins(self) -> Types.Int8Array:
        r"""Zero-copy per-column target-insertion gap-open penalties."""
        off = int(self._batch.offsets[self._index])
        return self._batch.gap_open_ins[off : off + int(self._batch.lengths[self._index])]


class Profiles(Motifs[Profile]):
    r"""Ragged Structure-of-Arrays (SoA) batch of gapped sequence profiles ([MMseqs2](https://github.com/soedinglab/MMseqs2) / [PSI-BLAST](https://blast.ncbi.nlm.nih.gov/) / [HH-suite](https://github.com/soedinglab/hh-suite) style).

    Subclasses [`Motifs`][baclib.seq.motifs.Motifs] with position-specific gap-open penalties
    (`gap_open_del`, `gap_open_ins`), per-profile effective sequence counts (`neff`), and shared
    Karlin-Altschul extreme-value statistics (`karlin_stats`) for remote protein homology search
    and iterative profile-sequence alignment.

    During construction from MSAs or pairwise alignments, columns are regularized using Henikoff
    position-based sequence weights, Shannon-perplexity effective sequence counts $N_{\mathrm{eff}}$,
    substitution-matrix conditional pseudocount mixing, and optional composition bias correction.

    Attributes:
        gap_open_del: Concatenated per-column profile-deletion gap-open penalties.
        gap_open_ins: Concatenated per-column target-insertion gap-open penalties.
        neff: Average column effective sequence diversity $N_{\mathrm{eff}}$ per profile.
        karlin_stats: Shared 3-element array `[score_scale, lambda_, karlin_k]` defining integer DP
            quantization $1 / \lambda$ and Karlin-Altschul $E$-value scaling.

    References:
        - Henikoff, S., & Henikoff, J. G. (1994). Position-based sequence weights. *Journal of
          Molecular Biology*, 243(4), 574-578.
        - Altschul, S. F., Madden, T. L., Schäffer, A. A., Zhang, J., Zhang, Z., Miller, W., &
          Lipman, D. J. (1997). Gapped BLAST and PSI-BLAST: a new generation of protein database
          search programs. *Nucleic Acids Research*, 25(17), 3389-3402.
        - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence searching
          for the analysis of massive data sets. *Nature Biotechnology*, 35(11), 1026-1028.

    Examples:
        Build a regularized protein profile from a small gapped bacterial RecA-like MSA:

        ```python
        from baclib.seq.models import Seqs
        from baclib.seq.motifs import Profiles

        msa = Seqs.from_parts(
            [b"recA_1", b"recA_2", b"recA_3"],
            [b"MAIDENKQK", b"MAID-NKQK", b"MAVEENKQK"],
        )
        profs = Profiles.from_msa(msa, ids=[b"recA_fam"])
        assert len(profs) == 1 and len(profs[0]) == 9
        assert float(profs.neff[0]) >= 1.0
        assert bytes(profs.consensus()[0].seq).startswith(b"MAI")
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("probs", "log_odds", "gap_open_del", "gap_open_ins")
    _shared_fields: ClassVar[tuple[str, ...]] = ("symbols", "background", "karlin_stats")
    _view_type: ClassVar[type[Any] | None] = Profile

    gap_open_del: Types.Int8Array = field(default_factory=lambda: Types.EMPTY_I8)
    gap_open_ins: Types.Int8Array = field(default_factory=lambda: Types.EMPTY_I8)
    neff: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    karlin_stats: Types.Float32Array = field(default_factory=lambda: SubstitutionMatrix.BLOSUM62.karlin_stats.copy())

    def __post_init__(self) -> None:
        r"""Validate `karlin_stats`, `neff`, and gap-penalty alignment before delegating to `Motifs.__post_init__`.

        Raises:
            ValueError: If `karlin_stats` is non-empty and its length is not 3, if `neff` is
                non-empty and its length differs from `len(offsets)`, or if `gap_open_del` or
                `gap_open_ins` is non-empty and its length differs from `len(probs)`.
        """
        if len(self.karlin_stats) == 0:
            object.__setattr__(self, "karlin_stats", SubstitutionMatrix.BLOSUM62.karlin_stats)
        elif len(self.karlin_stats) != 3:
            raise ValueError(
                f"karlin_stats must have length 3 ([score_scale, lambda_, k]), got {len(self.karlin_stats)}."
            )
        if len(self.neff) == 0 and len(self.offsets) > 0:
            object.__setattr__(self, "neff", np.ones(len(self.offsets), dtype=np.float32))
        elif len(self.neff) != 0 and len(self.neff) != len(self.offsets):
            raise ValueError(
                f"Profiles.neff length ({len(self.neff)}) must match offsets length ({len(self.offsets)})."
            )
        super().__post_init__()
        n_cols = len(self.probs)
        if len(self.gap_open_del) != 0 and len(self.gap_open_del) != n_cols:
            raise ValueError(
                f"Profiles.gap_open_del length ({len(self.gap_open_del)}) must match probs length ({n_cols})."
            )
        if len(self.gap_open_ins) != 0 and len(self.gap_open_ins) != n_cols:
            raise ValueError(
                f"Profiles.gap_open_ins length ({len(self.gap_open_ins)}) must match probs length ({n_cols})."
            )

    @property
    def score_scale(self) -> float:
        r"""Quantization scale $1 / \lambda$ mapping nats to integer DP alignment units."""
        return float(self.karlin_stats[0])

    @property
    def lambda_(self) -> float:
        r"""Karlin-Altschul ungapped scale parameter $\lambda$."""
        return float(self.karlin_stats[1])

    @property
    def karlin_k(self) -> float:
        r"""Karlin-Altschul extreme-value normalization constant $K$."""
        return float(self.karlin_stats[2])

    def consensus(self) -> Seqs:
        r"""Materialize maximum-log-odds consensus sequences as a [`Seqs`][baclib.seq.models.Seqs] batch.

        Selects $\arg\max_a W_{i,a}$ (highest background-normalized enrichment) at every profile
        column in $O(L_{\mathrm{act}} K)$ time.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 with `self.ids`.
        """
        if len(self) == 0:
            return Seqs.empty()
        s, e = self.active_bounds
        norm_offs = self.lengths_to_offsets(self.lengths)
        if s >= e:
            return Seqs(ids=self.ids, seqs=Types.EMPTY_U8, offsets=norm_offs, lengths=self.lengths)
        cons_bytes = np.ascontiguousarray(self.symbols[np.argmax(self.log_odds[s:e], axis=1)], dtype=np.uint8)
        return Seqs(ids=self.ids, seqs=cons_bytes, offsets=norm_offs, lengths=self.lengths)

    @classmethod
    def empty(
        cls,
        alphabet: Alphabet = Alphabet.AMINO,
        *,
        matrix: SubstitutionMatrix | None = None,
    ) -> Self:
        r"""Construct an empty 0-record `Profiles` batch parameterized by `alphabet` and `matrix`.

        Args:
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] defining the column
                width $K$.
            matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] supplying
                `background` and `karlin_stats` (`None` uses `SubstitutionMatrix.DNA` for DNA and
                `SubstitutionMatrix.BLOSUM62` otherwise).

        Returns:
            Empty [`Profiles`][baclib.seq.motifs.Profiles] container.
        """
        eff_mat = (
            matrix
            if matrix is not None
            else (SubstitutionMatrix.DNA if alphabet is Alphabet.DNA else SubstitutionMatrix.BLOSUM62)
        )
        k = len(alphabet)
        bg = eff_mat.background.copy() if len(eff_mat.alphabet) == k else cls._resolve_background(k, None)
        z2 = np.empty((0, k), dtype=np.float32)
        return cls(
            ids=Types.EMPTY_BYTES,
            probs=z2,
            log_odds=z2.copy(),
            offsets=Types.EMPTY_I32,
            lengths=Types.EMPTY_I32,
            symbols=alphabet.symbols.copy(),
            background=bg,
            gap_open_del=Types.EMPTY_I8,
            gap_open_ins=Types.EMPTY_I8,
            neff=Types.EMPTY_F32,
            karlin_stats=eff_mat.karlin_stats.copy(),
        )

    @classmethod
    def from_motifs(
        cls,
        motifs: Motifs[Any],
        *,
        gap_open: int = 11,
        neff: float = 1.0,
        matrix: SubstitutionMatrix | None = None,
    ) -> Self:
        r"""Promote an ungapped `Motifs` batch into `Profiles` with uniform gap-open penalties.

        Args:
            motifs: Source [`Motifs`][baclib.seq.motifs.Motifs] batch (returned unchanged if
                already an instance of `cls`).
            gap_open: Uniform gap-open penalty clamped to [1, 127] assigned to every column for
                both deletions and insertions.
            neff: Uniform effective sequence count assigned to each promoted profile.
            matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] supplying
                `karlin_stats` (`None` uses `SubstitutionMatrix.DNA` for 4-symbol motifs and
                `SubstitutionMatrix.BLOSUM62` otherwise).

        Returns:
            Promoted [`Profiles`][baclib.seq.motifs.Profiles] batch.
        """
        if isinstance(motifs, cls):
            return motifs
        s, e = motifs.active_bounds
        norm_offs = cls.lengths_to_offsets(motifs.lengths)
        g_val = max(1, min(int(gap_open), 127))
        act_len = e - s
        eff_mat = (
            matrix
            if matrix is not None
            else (SubstitutionMatrix.DNA if len(motifs.symbols) == 4 else SubstitutionMatrix.BLOSUM62)
        )
        return cls(
            ids=motifs.ids,
            probs=np.ascontiguousarray(motifs.probs[s:e]),
            log_odds=np.ascontiguousarray(motifs.log_odds[s:e]),
            offsets=norm_offs,
            lengths=motifs.lengths,
            symbols=motifs.symbols.copy(),
            background=motifs.background.copy(),
            gap_open_del=np.full(act_len, g_val, dtype=np.int8),
            gap_open_ins=np.full(act_len, g_val, dtype=np.int8),
            neff=np.full(len(motifs), float(neff), dtype=np.float32),
            karlin_stats=eff_mat.karlin_stats.copy(),
        )

    @classmethod
    def from_seqs(  # ty: ignore[incompatible-method-override]
        cls,
        seqs: Seqs[Any],
        *,
        matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62,
        gap_open: int = 11,
        pseudocount_beta: float = 10.0,
        comp_bias: bool = False,
    ) -> Self:
        r"""Build one regularized single-sequence profile per record in `seqs` via `matrix` target probabilities.

        Converts each sequence into a position-specific profile in parallel using conditional
        substitution probabilities derived from `matrix`, useful for bootstrapping iterative
        [PSI-BLAST](https://blast.ncbi.nlm.nih.gov/) or
        [MMseqs2](https://github.com/soedinglab/MMseqs2) searches from unaligned proteins.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch of unaligned sequences.
            matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] supplying
                background frequencies, conditional pseudocounts, and Karlin-Altschul statistics.
            gap_open: Base gap-open penalty in [1, 127].
            pseudocount_beta: Non-negative pseudocount strength controlling smoothing toward
                `matrix` conditional probabilities.
            comp_bias: If `True`, subtract per-column mean composition bias from `log_odds`.

        Returns:
            [`Profiles`][baclib.seq.motifs.Profiles] batch aligned 1-to-1 with `seqs.ids`.
        """
        n = len(seqs)
        alph = matrix.alphabet
        if n == 0:
            return cls.empty(alphabet=alph, matrix=matrix)
        bg, cond = matrix.background_and_conditional()
        indptr = np.arange(n + 1, dtype=np.int32)
        probs, log_odds, gd, gi, neff, offs, lens = NativeAlign.profile_from_msas(
            seqs,
            indptr,
            matrix,
            bg,
            cond,
            base_gap_open=gap_open,
            pseudocount_beta=pseudocount_beta,
            min_col_occupancy=0.0,
            use_henikoff=False,
            comp_bias=comp_bias,
        )
        return cls(
            ids=seqs.ids,
            probs=probs,
            log_odds=log_odds,
            offsets=offs,
            lengths=lens,
            symbols=alph.symbols.copy(),
            background=bg.copy(),
            gap_open_del=gd,
            gap_open_ins=gi,
            neff=neff,
            karlin_stats=matrix.karlin_stats.copy(),
        )

    @classmethod
    def from_msa(
        cls,
        msa: Seqs[Any] | Sequence[Seqs[Any]],
        *,
        ids: Sequence[bytes] | Types.BytesArray | None = None,
        matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62,
        gap_open: int = 11,
        pseudocount_beta: float = 10.0,
        min_col_occupancy: float = 0.5,
        use_henikoff: bool = True,
        comp_bias: bool = True,
    ) -> Self:
        r"""Build gapped `Profiles` from one or more aligned MSAs in parallel via [Rust](https://www.rust-lang.org/).

        Filters out sparse insertion columns with non-gap occupancy below `min_col_occupancy`,
        computes Henikoff sequence weights (when `use_henikoff=True`), blends observed weighted
        frequencies with `matrix` conditional pseudocounts controlled by `pseudocount_beta` and
        per-column $N_{\mathrm{eff}}$, modulates position-specific gap-open penalties at gapped
        columns, and optionally applies composition bias correction.

        Args:
            msa: Single gapped MSA [`Seqs`][baclib.seq.models.Seqs] batch or sequence of MSA
                batches processed in parallel across [Rayon](https://github.com/rayon-rs/rayon)
                workers.
            ids: Byte identifiers for each constructed profile (`None` uses the first sequence ID
                of each MSA, or `b"msa_0"`, ... if an MSA is empty).
            matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] defining the
                alphabet, conditional pseudocounts, and Karlin-Altschul statistics.
            gap_open: Base gap-open penalty in [1, 127] modulated per column by local gap density.
            pseudocount_beta: Non-negative conditional pseudocount weight.
            min_col_occupancy: Minimum fraction of non-gap residues in [0.0, 1.0] required to keep
                an MSA column as a match state.
            use_henikoff: If `True`, apply Henikoff position-based sequence weights to down-weight
                redundant sequences in the MSA.
            comp_bias: If `True`, apply composition bias adjustment to `log_odds`.

        Returns:
            Compiled [`Profiles`][baclib.seq.motifs.Profiles] batch with one profile per input MSA.

        Raises:
            ValueError: If `ids` is provided and its length does not match the number of input MSAs.
        """
        alph = matrix.alphabet
        msas = [msa] if isinstance(msa, Seqs) else list(msa)
        if not msas:
            return cls.empty(alphabet=alph, matrix=matrix)

        counts_per_msa = np.array([len(m) for m in msas], dtype=np.int32)
        indptr = np.empty(len(msas) + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(counts_per_msa, dtype=np.int32, out=indptr[1:])
        flat_seqs = msas[0] if len(msas) == 1 else Seqs.concat(msas)

        if ids is None:
            ids_arr = np.array(
                [bytes(m.ids[0]) if len(m) > 0 else f"msa_{i}".encode() for i, m in enumerate(msas)],
                dtype="S",
            )
        else:
            ids_arr = ids if isinstance(ids, np.ndarray) and ids.dtype.kind in ("S", "a") else np.array(ids, dtype="S")
            if len(ids_arr) != len(msas):
                raise ValueError(f"ids length ({len(ids_arr)}) must match number of MSAs ({len(msas)}).")

        bg, cond = matrix.background_and_conditional()
        probs, log_odds, gd, gi, neff, offs, lens = NativeAlign.profile_from_msas(
            flat_seqs,
            indptr,
            matrix,
            bg,
            cond,
            base_gap_open=gap_open,
            pseudocount_beta=pseudocount_beta,
            min_col_occupancy=min_col_occupancy,
            use_henikoff=use_henikoff,
            comp_bias=comp_bias,
        )
        return cls(
            ids=ids_arr,
            probs=probs,
            log_odds=log_odds,
            offsets=offs,
            lengths=lens,
            symbols=alph.symbols.copy(),
            background=bg.copy(),
            gap_open_del=gd,
            gap_open_ins=gi,
            neff=neff,
            karlin_stats=matrix.karlin_stats.copy(),
        )

    @classmethod
    def from_alignments(
        cls,
        queries: Seqs[Any],
        targets: Seqs[Any],
        alignments: AlignedBase,
        *,
        matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62,
        gap_open: int = 11,
        pseudocount_beta: float = 10.0,
        comp_bias: bool = True,
    ) -> Self:
        r"""Reconstruct query-anchored `Profiles` directly from pairwise CIGAR `alignments`.

        Stacks all target hits aligned to each query in `queries`
        ([PSI-BLAST](https://blast.ncbi.nlm.nih.gov/) /
        [MMseqs2](https://github.com/soedinglab/MMseqs2) jump-start profile construction) in
        parallel without materializing an intermediate text MSA, deriving column counts,
        position-specific gap-open penalties, $N_{\mathrm{eff}}$, and regularized log-odds matrices
        directly from `alignments.cigars`.

        Args:
            queries: Anchor query [`Seqs`][baclib.seq.models.Seqs] batch (one output profile per
                query).
            targets: Database target [`Seqs`][baclib.seq.models.Seqs] batch referenced by
                `alignments`.
            alignments: [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch
                carrying populated `cigars`.
            matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] supplying
                background frequencies, conditional pseudocounts, and Karlin-Altschul statistics.
            gap_open: Base gap-open penalty in [1, 127].
            pseudocount_beta: Non-negative conditional pseudocount weight.
            comp_bias: If `True`, apply composition bias adjustment to `log_odds`.

        Returns:
            Query-anchored [`Profiles`][baclib.seq.motifs.Profiles] batch aligned 1-to-1 with
            `queries.ids`.
        """
        alph = matrix.alphabet
        if len(queries) == 0:
            return cls.empty(alphabet=alph, matrix=matrix)
        bg, cond = matrix.background_and_conditional()
        probs, log_odds, gd, gi, neff, offs, lens = NativeAlign.profile_from_alignments(
            queries,
            targets,
            alignments,
            matrix,
            bg,
            cond,
            base_gap_open=gap_open,
            pseudocount_beta=pseudocount_beta,
            comp_bias=comp_bias,
        )
        return cls(
            ids=queries.ids,
            probs=probs,
            log_odds=log_odds,
            offsets=offs,
            lengths=lens,
            symbols=alph.symbols.copy(),
            background=bg.copy(),
            gap_open_del=gd,
            gap_open_ins=gi,
            neff=neff,
            karlin_stats=matrix.karlin_stats.copy(),
        )
