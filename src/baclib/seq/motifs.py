r"""Position-weight sequence motifs (`Motif`, `Motifs`) and gapped sequence profiles (`Profile`, `Profiles`).

Provides Ragged Structure-of-Arrays (SoA) containers for ungapped position-weight /
position-probability matrices (`Motifs`) and position-specific gapped alignment profiles
(`Profiles`, subclassing `Motifs` with per-column `gap_open_del` / `gap_open_ins`,
effective sequence counts `neff`, and Karlin-Altschul `karlin_stats`).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

import numpy as np

from baclib.native.align import NativeAlign
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


# Ungapped Motifs ------------------------------------------------------------------------------------------------------
class Motif[B: Motifs[Any] = Any](View[B]):
    r"""Immutable zero-copy cursor over a single position-weight motif `(L, K)`."""

    __slots__ = ()
    _batch: B
    id: Column[bytes] = Column("ids", bytes)

    @staticmethod
    def _prepare_single(
        id: bytes,
        probs: Types.Float32Array[int, int] | Sequence[Sequence[float]],
        log_odds: Types.Float32Array[int, int] | None,
        alphabet: Alphabet,
        background: Types.Float32Array | Sequence[float] | None,
    ) -> tuple[Types.BytesArray, Types.Float32Array[int, int], Types.Float32Array[int, int], Types.Float32Array]:
        p_arr = np.ascontiguousarray(probs, dtype=np.float32)
        if p_arr.ndim != 2 or p_arr.shape[1] != len(alphabet):
            raise ValueError(f"probs shape {p_arr.shape} must be (L, {len(alphabet)}) for {alphabet}.")
        bg_arr = Motifs._resolve_background(len(alphabet), background)
        lo_arr = (
            Motifs._compute_log_odds(p_arr, bg_arr)
            if log_odds is None
            else np.ascontiguousarray(log_odds, dtype=np.float32)
        )
        raw_id = bytes(id)
        ids_arr = np.array([raw_id], dtype=f"|S{max(len(raw_id), 1)}")
        return ids_arr, p_arr, lo_arr, bg_arr

    def __init__(
        self,
        id: bytes,
        probs: Types.Float32Array[int, int] | Sequence[Sequence[float]],
        *,
        log_odds: Types.Float32Array[int, int] | None = None,
        alphabet: Alphabet = Alphabet.DNA,
        background: Types.Float32Array | Sequence[float] | None = None,
    ) -> None:
        ids_arr, p_arr, lo_arr, bg_arr = self._prepare_single(id, probs, log_odds, alphabet, background)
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
        r"""Zero-copy `(L, K)` `float32` position-probability matrix view."""
        off = int(self._batch.offsets[self._index])
        return self._batch.probs[off : off + int(self._batch.lengths[self._index])]

    @property
    def log_odds(self) -> Types.Float32Array[int, int]:
        r"""Zero-copy `(L, K)` `float32` log-odds matrix $\ln(p_{i,a} / f_a)$ in nats."""
        off = int(self._batch.offsets[self._index])
        return self._batch.log_odds[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Length of the motif in columns."""
        return int(self._batch.lengths[self._index])


@dataclass(frozen=True, slots=True)
class Motifs[T: Motif[Any] = Motif](RaggedBatch[T]):
    r"""Ragged Structure-of-Arrays (SoA) batch of ungapped position-weight motifs (`PWM` / `PPM`)."""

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
        return Alphabet(symbols=np.arange(max(k, 1), dtype=np.uint8))

    @classmethod
    def _resolve_alphabet_symbols(cls, symbols: Types.UInt8Array) -> Alphabet:
        for cand in (Alphabet.DNA, Alphabet.RNA, Alphabet.AMINO, Alphabet.MMSEQS, Alphabet.MURPHY, Alphabet.DAYHOFF):
            if np.array_equal(symbols, cand.symbols):
                return cand
        return Alphabet(symbols=symbols.copy())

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
        syms = np.ascontiguousarray(self.symbols, dtype=np.uint8).ravel()
        p_arr = np.ascontiguousarray(self.probs, dtype=np.float32)
        lo_arr = np.ascontiguousarray(self.log_odds, dtype=np.float32)
        if len(syms) == 0:
            k_inferred = int(p_arr.shape[1]) if p_arr.ndim == 2 and p_arr.shape[1] > 0 else 20
            syms = self._default_alphabet_for_width(k_inferred).symbols.copy()
        k = len(syms)
        if p_arr.size == 0:
            p_arr = np.empty((0, k), dtype=np.float32)
        if lo_arr.size == 0:
            lo_arr = np.empty((0, k), dtype=np.float32)
        if p_arr.ndim != 2 or p_arr.shape[1] != k or lo_arr.shape != p_arr.shape:
            raise ValueError(f"probs {p_arr.shape} and log_odds {lo_arr.shape} must both have shape (L_tot, {k}).")
        bg = (
            np.full(k, 1.0 / float(k), dtype=np.float32)
            if len(self.background) == 0
            else np.ascontiguousarray(self.background, dtype=np.float32).ravel()
        )
        if len(bg) != k:
            raise ValueError(f"background length ({len(bg)}) must match symbols length ({k}).")
        object.__setattr__(self, "symbols", syms)
        object.__setattr__(self, "background", bg)
        object.__setattr__(self, "probs", p_arr)
        object.__setattr__(self, "log_odds", lo_arr)
        self._freeze_arrays()

    @property
    def alphabet(self) -> Alphabet:
        r"""Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] matching `self.symbols`."""
        return self._resolve_alphabet_symbols(self.symbols)

    @property
    def n_symbols(self) -> int:
        r"""Number of alphabet symbols $K$."""
        return len(self.symbols)

    @property
    def information_content(self) -> Types.Float32Array:
        r"""Active per-column Kullback-Leibler divergence $D_{\mathrm{KL}}(p_i \parallel f)$ in bits, shape `(L_act,)`."""
        s, e = self.active_bounds
        if s >= e:
            return np.empty(0, dtype=np.float32)
        p = np.maximum(self.probs[s:e].astype(np.float64), 1e-12)
        bg = np.maximum(self.background.astype(np.float64), 1e-12)[None, :]
        ic = np.sum(p * np.log2(p / bg), axis=1)
        return np.maximum(ic, 0.0).astype(np.float32)

    @property
    def logo_heights(self) -> Types.Float32Array[int, int]:
        r"""Sequence-logo residue heights $p_{i,a} \cdot D_{\mathrm{KL}}(p_i \parallel f)$ in bits, shape `(L_act, K)`."""
        s, e = self.active_bounds
        if s >= e:
            return np.empty((0, len(self.symbols)), dtype=np.float32)
        return (self.probs[s:e] * self.information_content[:, None]).astype(np.float32)

    def consensus(self) -> Seqs:
        r"""Materialize maximum-probability consensus sequences as a [`Seqs`][baclib.seq.models.Seqs] batch."""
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
        r"""Return a reverse-complemented motif/profile batch for complement-capable alphabets (`DNA`, `RNA`)."""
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
        r"""Compute exact `TFM-PVALUE` log-odds score thresholds for `pvalue` across each motif in parallel."""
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
        r"""Evaluate exact `TFM-PVALUE` tail probabilities $\Pr(S \ge s \mid H_0)$ for `scores`."""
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
        r"""Project probabilities, background, and log-odds onto reduced/target `target_alphabet` (e.g. `Alphabet.MMSEQS`)."""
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
        r"""Construct an empty 0-record `Motifs` container parameterized by `alphabet`."""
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
        r"""Construct `Motifs` from normalized/unnormalized probability matrices `(L_tot, K)` or a list of `(L_m, K)` arrays."""
        k = len(alphabet)
        bg = cls._resolve_background(k, background)
        if isinstance(probs, np.ndarray) and probs.ndim == 2:
            p_raw = np.ascontiguousarray(probs, dtype=np.float64)
            if lengths is None:
                lens = np.array([len(p_raw)], dtype=np.int32) if len(ids) == 1 else np.zeros(len(ids), dtype=np.int32)
            else:
                lens = np.ascontiguousarray(lengths, dtype=np.int32).ravel()
            offs = cls.lengths_to_offsets(lens) if offsets is None else np.ascontiguousarray(offsets, dtype=np.int32)
        else:
            mats = [np.asarray(m, dtype=np.float64).reshape(-1, k) for m in probs]
            if not mats:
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
        r"""Construct `Motifs` from raw residue count matrices with Dirichlet prior `pseudocount * background`."""
        k = len(alphabet)
        bg = cls._resolve_background(k, background)
        prior = max(float(pseudocount), 1e-9) * bg.astype(np.float64)[None, :]
        if isinstance(counts, np.ndarray) and counts.ndim == 2:
            smoothed: np.ndarray[Any, Any] | list[np.ndarray[Any, Any]] = (
                np.maximum(counts.astype(np.float64), 0.0) + prior
            )
            return cls.from_probs(ids, smoothed, offsets=offsets, lengths=lengths, alphabet=alphabet, background=bg)
        mats = [np.maximum(np.asarray(m, dtype=np.float64).reshape(-1, k), 0.0) + prior for m in counts]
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
        r"""Build a single ungapped `Motifs` batch from equal-length aligned site instances in `seqs`."""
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
    r"""Immutable zero-copy cursor over a single gapped sequence profile `(L, K)`."""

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
        ids_arr, p_arr, lo_arr, bg_arr = self._prepare_single(id, probs, log_odds, alphabet, background)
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
        r"""Zero-copy `(L,)` `int8` per-column profile-deletion gap-open penalties."""
        off = int(self._batch.offsets[self._index])
        return self._batch.gap_open_del[off : off + int(self._batch.lengths[self._index])]

    @property
    def gap_open_ins(self) -> Types.Int8Array:
        r"""Zero-copy `(L,)` `int8` per-column target-insertion gap-open penalties."""
        off = int(self._batch.offsets[self._index])
        return self._batch.gap_open_ins[off : off + int(self._batch.lengths[self._index])]


@dataclass(frozen=True, slots=True)
class Profiles(Motifs[Profile]):
    r"""Ragged Structure-of-Arrays (SoA) batch of gapped sequence profiles (`MMseqs2` / `PSI-BLAST` / `HHsuite`-style)."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("probs", "log_odds", "gap_open_del", "gap_open_ins")
    _shared_fields: ClassVar[tuple[str, ...]] = ("symbols", "background", "karlin_stats")
    _view_type: ClassVar[type[Any] | None] = Profile

    gap_open_del: Types.Int8Array = field(default_factory=lambda: Types.EMPTY_I8)
    gap_open_ins: Types.Int8Array = field(default_factory=lambda: Types.EMPTY_I8)
    neff: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    karlin_stats: Types.Float32Array = field(default_factory=lambda: SubstitutionMatrix.BLOSUM62.karlin_stats.copy())

    def __post_init__(self) -> None:
        ks = (
            SubstitutionMatrix.BLOSUM62.karlin_stats.copy()
            if len(self.karlin_stats) == 0
            else np.ascontiguousarray(self.karlin_stats, dtype=np.float32).ravel()
        )
        if len(ks) != 3:
            raise ValueError(f"karlin_stats must have length 3 ([score_scale, lambda_, k]), got {len(ks)}.")
        object.__setattr__(self, "karlin_stats", ks)
        if len(self.neff) == 0 and len(self.offsets) > 0:
            object.__setattr__(self, "neff", np.ones(len(self.offsets), dtype=np.float32))
        super().__post_init__()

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
        r"""Materialize maximum-log-odds consensus sequences as a [`Seqs`][baclib.seq.models.Seqs] batch."""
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
        r"""Construct an empty 0-record `Profiles` container."""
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
        r"""Promote an ungapped `Motifs` batch into `Profiles` with uniform gap-open penalties."""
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
        r"""Build 1 regularized sequence profile per sequence in `seqs` using `matrix` target probabilities."""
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
        r"""Build `Profiles` from one gapped MSA (`Seqs`) or a batch of gapped MSAs (`Sequence[Seqs]`) in parallel."""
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
        alignments: Any,
        *,
        matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62,
        gap_open: int = 11,
        pseudocount_beta: float = 10.0,
        comp_bias: bool = True,
    ) -> Self:
        r"""Reconstruct query-anchored `Profiles` from pairwise `alignments` (`PairwiseAlignments` with `Cigars`)."""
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
