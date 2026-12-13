r"""Biological sequence substitution matrices and Rust SIMD-accelerated ungapped and CIGAR scoring engines."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib.interval import Intervals, Strand
from baclib.native.align import NativeAlign
from baclib.seq.align.cigar import Cigars
from baclib.seq.alphabet import Alphabet, GeneticCode, ResidueScale
from baclib.seq.models import Seqs
from baclib.struct import Struct
from baclib.types import Types


@dataclass(frozen=True, slots=True, eq=False)
class SubstitutionMatrix(Struct):
    r"""Immutable biological substitution matrix with a precomputed $256 \times 256$ `int8` ASCII lookup table."""

    alphabet: Alphabet
    scores: Types.Int8Array[int, int]
    unknown_score: int = -1
    stop_score: int = -4
    default_score: int = -128
    lambda_: float = 0.267
    k: float = 0.041
    ln_k: float = field(init=False, default=float(np.log(0.041)))
    lut: Types.Int8Array[int, int] = field(init=False, repr=False)
    background: Types.Float32Array = field(init=False, repr=False)
    conditional: Types.Float32Array[int, int] = field(init=False, repr=False)
    karlin_stats: Types.Float32Array = field(init=False, repr=False)

    LN_2: ClassVar[float] = math.log(2.0)

    BLOSUM62: ClassVar[SubstitutionMatrix]
    DNA: ClassVar[SubstitutionMatrix]

    def __post_init__(self) -> None:
        r"""Populate and lock the $256 \times 256$ ASCII lookup table directly from `self.alphabet`."""
        n_syms = len(self.alphabet)
        if self.scores.shape != (n_syms, n_syms):
            raise ValueError(
                f"SubstitutionMatrix.scores shape {self.scores.shape} must match alphabet size ({n_syms}, {n_syms})."
            )
        lut = np.full((256, 256), self.default_score, dtype=np.int8)
        bins = self.alphabet.kmer_lut
        valid = np.flatnonzero(bins < n_syms)
        cls_idx = bins[valid]
        lut[np.ix_(valid, valid)] = self.scores[np.ix_(cls_idx, cls_idx)]

        wc = np.uint8(self.alphabet.wildcard_byte)
        wc_low = wc | np.uint8(0x20)
        all_valid = np.unique_values(np.append(valid, [wc, wc_low]))
        for w in (wc, wc_low):
            lut[w, all_valid] = self.unknown_score
            lut[all_valid, w] = self.unknown_score

        if not self.alphabet.supports_canonical:
            star = int(GeneticCode.STOP_BYTE)
            lut[star, all_valid] = self.stop_score
            lut[all_valid, star] = self.stop_score
            lut[star, star] = 1

        lut.flags.writeable = False
        self.scores.flags.writeable = False

        bg64, joint64 = self._implied_bg_and_joint()
        row_sums = np.maximum(np.sum(joint64, axis=1, keepdims=True), 1e-15)
        bg = np.ascontiguousarray(bg64, dtype=np.float32)
        cond = np.ascontiguousarray(joint64 / row_sums, dtype=np.float32)
        lam = max(float(self.lambda_), 1e-6)
        ks = np.array([1.0 / lam, lam, float(self.k)], dtype=np.float32)
        bg.flags.writeable = False
        cond.flags.writeable = False
        ks.flags.writeable = False

        object.__setattr__(self, "ln_k", math.log(self.k))
        object.__setattr__(self, "lut", lut)
        object.__setattr__(self, "background", bg)
        object.__setattr__(self, "conditional", cond)
        object.__setattr__(self, "karlin_stats", ks)

    @staticmethod
    def validate_pairs(
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None,
        n_queries: int,
        n_targets: int,
        *,
        expected_len: int | None = None,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        r"""Normalize and bounds-check `(query_indices, target_indices)` into equal-length contiguous `uint32` arrays."""
        return Cigars.validate_pairs(
            query_indices,
            target_indices,
            n_queries,
            n_targets,
            expected_len=expected_len,
        )

    @classmethod
    def from_match_mismatch(
        cls,
        alphabet: Alphabet = Alphabet.DNA,
        match: int = 2,
        mismatch: int = -3,
        *,
        unknown_score: int = -1,
        default_score: int = -128,
        lambda_: float = 0.625,
        k: float = 0.41,
    ) -> Self:
        r"""Construct a `SubstitutionMatrix` from uniform match and mismatch scores over `alphabet`."""
        n = len(alphabet.symbols)
        mat = np.full((n, n), mismatch, dtype=np.int8)
        np.fill_diagonal(mat, match)
        return cls(
            alphabet=alphabet,
            scores=mat,
            unknown_score=unknown_score,
            default_score=default_score,
            lambda_=lambda_,
            k=k,
        )

    @overload
    def bitscore(self, scores: float) -> float: ...

    @overload
    def bitscore(
        self, scores: np.ndarray[tuple[int], np.dtype[Any]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float32]]: ...

    def bitscore(
        self, scores: float | np.ndarray[tuple[int], np.dtype[Any]]
    ) -> float | np.ndarray[tuple[int], np.dtype[np.float32]]:
        r"""Compute Karlin-Altschul bitscore(s) $B = (\lambda S - \ln K) / \ln 2$."""
        if isinstance(scores, np.ndarray):
            raw = (self.lambda_ * scores.astype(np.float64) - self.ln_k) / self.LN_2
            return np.where(scores > 0, np.maximum(0.0, raw), 0.0).astype(np.float32)
        if scores <= 0:
            return 0.0
        return max(0.0, (self.lambda_ * float(scores) - self.ln_k) / self.LN_2)

    @overload
    def evalue(self, scores: float, query_lengths: float, db_total_length: int) -> float: ...

    @overload
    def evalue(
        self,
        scores: np.ndarray[Any, Any],
        query_lengths: np.ndarray[Any, Any] | float,
        db_total_length: int,
    ) -> Types.Float64Array: ...

    def evalue(
        self,
        scores: float | np.ndarray[Any, Any],
        query_lengths: float | np.ndarray[Any, Any],
        db_total_length: int,
    ) -> float | Types.Float64Array:
        r"""Compute Karlin-Altschul $E$-value(s) $E = m_{\text{eff}} \cdot N_{\text{eff}} \cdot K e^{-\lambda S}$."""
        n_tot = max(1.0, float(db_total_length))
        if isinstance(scores, np.ndarray) or isinstance(query_lengths, np.ndarray):
            sb, qb = np.broadcast_arrays(
                np.asarray(scores, dtype=np.float64), np.asarray(query_lengths, dtype=np.float64)
            )
            space = np.maximum(1.0, qb) * n_tot
            log_e = np.log(space) + self.ln_k - self.lambda_ * sb
            return np.exp(np.clip(log_e, -700.0, 700.0))
        space_s = max(1.0, float(query_lengths)) * n_tot
        log_es = math.log(space_s) + self.ln_k - self.lambda_ * float(scores)
        return math.exp(min(max(log_es, -700.0), 700.0))

    def _implied_bg_and_joint(self) -> tuple[Types.Float64Array, Types.Float64Array[int, int]]:
        r"""Recover implied residue background $p_a$ and homologous joint matrix $q_{ab} = p_a p_b \exp(\lambda S_{ab})$."""
        n = len(self.alphabet)
        m_mat = np.exp(self.lambda_ * self.scores.astype(np.float64))
        try:
            raw_bg = np.linalg.solve(m_mat, np.ones(n, dtype=np.float64))
        except np.linalg.LinAlgError:
            raw_bg = np.ones(n, dtype=np.float64)
        if np.any(raw_bg <= 1e-6) or not np.all(np.isfinite(raw_bg)):
            bg = np.full(n, 1.0 / float(n), dtype=np.float64)
        else:
            bg = raw_bg / float(np.sum(raw_bg))
        joint = np.outer(bg, bg) * m_mat
        joint /= max(float(np.sum(joint)), 1e-30)
        return bg, joint

    @staticmethod
    def _solve_karlin_lambda(
        scores: Types.Int8Array[int, int],
        probs: Types.Float64Array,
        default_lambda: float,
    ) -> float:
        r"""Solve $\sum_{I,J} P_I P_J \exp(\lambda' S'_{IJ}) = 1$ for positive ungapped Karlin-Altschul $\lambda'$."""
        w = np.outer(probs, probs)
        s_f = scores.astype(np.float64)
        active = w > 1e-24
        if not bool(np.any(active)):
            return default_lambda
        mean_s = float(np.sum(w * s_f))
        max_s = float(np.max(s_f[active]))
        if mean_s >= -1e-9 or max_s <= 0.0:
            return default_lambda

        hi = max(default_lambda, 1e-3)
        for _ in range(32):
            if float(np.sum(w * np.exp(np.clip(hi * s_f, -500.0, 500.0)))) > 1.0:
                break
            hi *= 2.0
        else:
            return default_lambda

        lo = hi * 0.5
        for _ in range(48):
            if float(np.sum(w * np.exp(np.clip(lo * s_f, -500.0, 500.0)))) < 1.0:
                break
            lo *= 0.5
        else:
            return default_lambda

        for _ in range(48):
            mid = 0.5 * (lo + hi)
            val = float(np.sum(w * np.exp(np.clip(mid * s_f, -500.0, 500.0))))
            if val < 1.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def background_and_conditional(self) -> tuple[Types.Float32Array, Types.Float32Array[int, int]]:
        r"""Return cached implied background `bg` `(K,)` and conditional `Q[b, a] = P(a | b)` `(K, K)` in $O(1)$."""
        return self.background, self.conditional

    def for_alphabet(self, alphabet: Alphabet) -> SubstitutionMatrix:
        r"""Return `self` if `alphabet == self.alphabet`, otherwise project onto `alphabet`."""
        if alphabet == self.alphabet:
            return self
        if alphabet in (Alphabet.DNA, Alphabet.RNA) and self is SubstitutionMatrix.BLOSUM62:
            return (
                SubstitutionMatrix.DNA
                if alphabet == Alphabet.DNA
                else SubstitutionMatrix.DNA.project_alphabet(alphabet)
            )
        return self.project_alphabet(alphabet)

    def project_alphabet(self, target_alphabet: Alphabet) -> SubstitutionMatrix:
        r"""Project this substitution matrix onto `target_alphabet` via Yu-Altschul joint log-odds marginalization.

        Marginalizes the parent matrix's implied background $p_a$ and homologous joint distribution
        $q_{ab} = p_a p_b \exp(\lambda S_{ab})$ over the equivalence classes of `target_alphabet`
        ($P_I = \sum_{a \in I} p_a$, $Q_{IJ} = \sum_{a \in I, b \in J} q_{ab}$), yielding rounded log-odds
        $S'_{IJ} = \operatorname{round}(\lambda^{-1} \ln(Q_{IJ} / (P_I P_J)))$ and a re-calibrated
        ungapped Karlin-Altschul $\lambda'$. Because `SubstitutionMatrix.lut` expands `target_alphabet.aliases`,
        the projected matrix scores both raw parent-alphabet `Seqs` and pre-collapsed reduced `Seqs` identically.
        """
        if target_alphabet is self.alphabet or (
            np.array_equal(target_alphabet.symbols, self.alphabet.symbols)
            and np.array_equal(target_alphabet.aliases, self.alphabet.aliases)
        ):
            return self

        k_tgt = len(target_alphabet)
        bins = target_alphabet.kmer_lut[self.alphabet.symbols]
        mapped = bins < k_tgt
        if not bool(np.any(mapped)):
            raise ValueError(
                f"No symbols in {self.alphabet.symbols.tobytes()!r} map into target_alphabet {target_alphabet}."
            )

        bg, joint = self._implied_bg_and_joint()
        p_sub = bg[mapped]
        p_sub /= max(float(np.sum(p_sub)), 1e-30)
        q_sub = joint[np.ix_(mapped, mapped)]
        q_sub /= max(float(np.sum(q_sub)), 1e-30)

        ind = np.eye(k_tgt, dtype=np.float64)[bins[mapped].astype(np.intp)]
        p_cls = p_sub @ ind
        q_cls = ind.T @ q_sub @ ind

        s_mat = np.full((k_tgt, k_tgt), self.unknown_score, dtype=np.int8)
        act = p_cls > 1e-12
        if bool(np.any(act)):
            act_idx = np.flatnonzero(act)
            denom = np.outer(p_cls[act_idx], p_cls[act_idx])
            q_act = np.maximum(q_cls[np.ix_(act_idx, act_idx)], 1e-30)
            raw_s = np.log(q_act / np.maximum(denom, 1e-30)) / self.lambda_
            s_act = np.clip(np.rint(raw_s), -127.0, 127.0).astype(np.int8)
            s_mat[np.ix_(act_idx, act_idx)] = s_act
            if not bool(np.all(act)):
                unmapped_diag = max(1, int(np.rint(float(np.mean(np.diag(s_act))))))
                for idx in np.flatnonzero(~act):
                    s_mat[idx, idx] = np.int8(min(127, unmapped_diag))

        if bool(np.all(act)):
            p_eval = p_cls / max(float(np.sum(p_cls)), 1e-30)
        else:
            p_eval = np.where(act, p_cls, 1e-6)
            p_eval /= float(np.sum(p_eval))
        lam_prime = self._solve_karlin_lambda(s_mat, p_eval, self.lambda_)
        return SubstitutionMatrix(
            alphabet=target_alphabet,
            scores=s_mat,
            unknown_score=self.unknown_score,
            stop_score=self.stop_score,
            default_score=self.default_score,
            lambda_=lam_prime,
            k=self.k,
        )

    def score_diagonals(
        self,
        queries: Seqs,
        targets: Seqs,
        query_indices: np.ndarray[tuple[int], np.dtype[Any]],
        target_indices: np.ndarray[tuple[int], np.dtype[Any]],
        diagonals: np.ndarray[tuple[int], np.dtype[Any]],
        *,
        window: int = 0,
        min_span: int = 12,
    ) -> tuple[Types.Int32Array, Types.Int32Array]:
        r"""Score and optionally refine local ungapped diagonals `[d - window, d + window]` for sequence pairs."""
        n = len(query_indices)
        if n == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32
        q_idx = np.ascontiguousarray(query_indices, dtype=np.uint32).ravel()
        t_idx = np.ascontiguousarray(target_indices, dtype=np.uint32).ravel()
        diags = np.ascontiguousarray(diagonals, dtype=np.int32).ravel()
        return NativeAlign.score_diagonals(queries, targets, q_idx, t_idx, diags, int(window), int(min_span), self.lut)

    def _resolve_cigar_inputs(
        self,
        queries: Seqs,
        targets: Seqs,
        cigars: Cigars,
        query_intervals: Intervals | None,
        target_intervals: Intervals | None,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None,
    ) -> tuple[
        Types.UInt32Array,
        Types.UInt32Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.Int8Array,
        Types.Int32Array,
        Types.Int32Array,
        Types.UInt8Array,
    ]:
        n = len(cigars)
        q_idx, t_idx = self.validate_pairs(query_indices, target_indices, len(queries), len(targets), expected_len=n)

        def_st = int(Strand.FORWARD if self.alphabet.supports_canonical else Strand.UNSTRANDED)
        if query_intervals is None:
            q_starts = np.zeros(n, dtype=np.int32)
            q_ends = np.ascontiguousarray(queries.lengths[q_idx], dtype=np.int32)
            q_strands = np.full(n, def_st, dtype=np.int8)
        else:
            if len(query_intervals) != n:
                raise ValueError(f"query_intervals length ({len(query_intervals)}) must match cigars length ({n}).")
            q_starts, q_ends, q_strands = query_intervals.starts, query_intervals.ends, query_intervals.strands

        if target_intervals is None:
            t_starts = np.zeros(n, dtype=np.int32)
            t_ends = np.ascontiguousarray(targets.lengths[t_idx], dtype=np.int32)
        else:
            if len(target_intervals) != n:
                raise ValueError(f"target_intervals length ({len(target_intervals)}) must match cigars length ({n}).")
            t_starts, t_ends = target_intervals.starts, target_intervals.ends

        if np.any(q_strands < 0) and not self.alphabet.supports_canonical:
            raise ValueError(
                f"Reverse-strand CIGAR evaluation requires a complement-capable alphabet, got {self.alphabet}."
            )
        comp_lut = self.alphabet.complement_lut if self.alphabet.supports_canonical else Alphabet.DNA.complement_lut
        return q_idx, t_idx, q_starts, q_ends, q_strands, t_starts, t_ends, comp_lut

    def score_cigars(
        self,
        queries: Seqs,
        targets: Seqs,
        cigars: Cigars,
        *,
        query_intervals: Intervals | None = None,
        target_intervals: Intervals | None = None,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        gap_open: int = 11,
        gap_extend: int = 1,
        gap_open2: int | None = None,
        gap_extend2: int | None = None,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.Int32Array, Types.Int32Array]:
        r"""Score a [`Cigars`][baclib.seq.align.cigar.Cigars] batch against `(queries, targets)`."""
        n = len(cigars)
        if n == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32
        q_idx, t_idx, qs, qe, qst, ts, te, comp_lut = self._resolve_cigar_inputs(
            queries, targets, cigars, query_intervals, target_intervals, query_indices, target_indices
        )
        go2 = 0 if gap_open2 is None else int(gap_open2)
        ge2 = 0 if gap_extend2 is None else int(gap_extend2)
        return NativeAlign.score_cigars(
            queries,
            targets,
            cigars,
            q_idx,
            t_idx,
            qs,
            qe,
            qst,
            ts,
            te,
            self.lut,
            comp_lut,
            int(gap_open),
            int(gap_extend),
            go2,
            ge2,
        )

    def refine_cigars(
        self,
        queries: Seqs,
        targets: Seqs,
        cigars: Cigars,
        *,
        query_intervals: Intervals | None = None,
        target_intervals: Intervals | None = None,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
    ) -> Cigars:
        r"""Expand collapsed `M` operations into lossless coalesced `=` / `X` operations against `(queries, targets)`."""
        n = len(cigars)
        if n == 0:
            return cigars
        q_idx, t_idx, qs, qe, qst, ts, te, comp_lut = self._resolve_cigar_inputs(
            queries, targets, cigars, query_intervals, target_intervals, query_indices, target_indices
        )
        ops, offs, lens = NativeAlign.refine_cigars(
            queries, targets, cigars, q_idx, t_idx, qs, qe, qst, ts, te, self.lut, comp_lut
        )
        return Cigars(ops=ops, offsets=offs, lengths=lens)

    def to_scales(self, k: int = 8, *, varimax: bool = True) -> tuple[ResidueScale, ...]:
        r"""Derive up to `k` correlation-normalized (and optionally varimax-rotated) [`ResidueScale`][baclib.seq.alphabet.ResidueScale] axes."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        n = len(self.alphabet)
        s_mat = self.scores.astype(np.float64)
        diag = np.sqrt(np.maximum(np.diag(s_mat), 1e-12))
        corr = s_mat / np.outer(diag, diag)
        corr = 0.5 * (corr + corr.T)
        evals, evecs = np.linalg.eigh(corr)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        pos_k = min(int(k), n, int(np.sum(evals > 1e-8)))
        if pos_k == 0:
            return ()
        loadings = evecs[:, :pos_k] * np.sqrt(evals[:pos_k])[None, :]

        if varimax and pos_k > 1:
            rot = np.eye(pos_k, dtype=np.float64)
            inv_n = 1.0 / float(n)
            for _ in range(100):
                proj = loadings @ rot
                u_m, _, vt_m = np.linalg.svd(
                    loadings.T @ (proj**3 - inv_n * proj @ np.diag(np.sum(proj**2, axis=0))),
                    full_matrices=False,
                )
                rot_next = u_m @ vt_m
                if float(np.max(np.abs(rot_next - rot))) < 1e-10:
                    rot = rot_next
                    break
                rot = rot_next
            col_sq = np.sum((loadings @ rot) ** 2, axis=0)
            loadings = (loadings @ rot)[:, np.argsort(-col_sq)]

        scales: list[ResidueScale] = []
        for j in range(pos_k):
            col = loadings[:, j].copy()
            pivot = int(np.argmax(np.abs(col)))
            if col[pivot] < 0.0:
                col = -col
            scales.append(ResidueScale(alphabet=self.alphabet, values=col, unknown_value=0.0))
        return tuple(scales)


# Predefined SubstitutionMatrix Singletons (ordered by Alphabet.AMINO.symbols: ACDEFGHIKLMNPQRSTVWY) -------------------
SubstitutionMatrix.BLOSUM62 = SubstitutionMatrix(
    alphabet=Alphabet.AMINO,
    scores=np.array(
        [
            [4, 0, -2, -1, -2, 0, -2, -1, -1, -1, -1, -2, -1, -1, -1, 1, 0, 0, -3, -2],
            [0, 9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],
            [-2, -3, 6, 2, -3, -1, -1, -3, -1, -4, -3, 1, -1, 0, -2, 0, -1, -3, -4, -3],
            [-1, -4, 2, 5, -3, -2, 0, -3, 1, -3, -2, 0, -1, 2, 0, 0, -1, -2, -3, -2],
            [-2, -2, -3, -3, 6, -3, -1, 0, -3, 0, 0, -3, -4, -3, -3, -2, -2, -1, 1, 3],
            [0, -3, -1, -2, -3, 6, -2, -4, -2, -4, -3, 0, -2, -2, -2, 0, -2, -3, -2, -3],
            [-2, -3, -1, 0, -1, -2, 8, -3, -1, -3, -2, 1, -2, 0, 0, -1, -2, -3, -2, 2],
            [-1, -1, -3, -3, 0, -4, -3, 4, -3, 2, 1, -3, -3, -3, -3, -2, -1, 3, -3, -1],
            [-1, -3, -1, 1, -3, -2, -1, -3, 5, -2, -1, 0, -1, 1, 2, 0, -1, -2, -3, -2],
            [-1, -1, -4, -3, 0, -4, -3, 2, -2, 4, 2, -3, -3, -2, -2, -2, -1, 1, -2, -1],
            [-1, -1, -3, -2, 0, -3, -2, 1, -1, 2, 5, -2, -2, 0, -1, -1, -1, 1, -1, -1],
            [-2, -3, 1, 0, -3, 0, 1, -3, 0, -3, -2, 6, -2, 0, 0, 1, 0, -3, -4, -2],
            [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2, 7, -1, -2, -1, -1, -2, -4, -3],
            [-1, -3, 0, 2, -3, -2, 0, -3, 1, -2, 0, 0, -1, 5, 1, 0, -1, -2, -2, -1],
            [-1, -3, -2, 0, -3, -2, 0, -3, 2, -2, -1, 0, -2, 1, 5, -1, -1, -3, -3, -2],
            [1, -1, 0, 0, -2, 0, -1, -2, 0, -2, -1, 1, -1, 0, -1, 4, 1, -2, -3, -2],
            [0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1, 0, -1, -1, -1, 1, 5, 0, -2, -2],
            [0, -1, -3, -2, -1, -3, -3, 3, -2, 1, 1, -3, -2, -2, -3, -2, 0, 4, -3, -1],
            [-3, -2, -4, -3, 1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11, 2],
            [-2, -2, -3, -2, 3, -3, 2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1, 2, 7],
        ],
        dtype=np.int8,
    ),
    unknown_score=-1,
    stop_score=-4,
    default_score=-128,
    lambda_=0.267,
    k=0.041,
)

SubstitutionMatrix.DNA = SubstitutionMatrix.from_match_mismatch(
    alphabet=Alphabet.DNA,
    match=2,
    mismatch=-3,
    unknown_score=-1,
    default_score=-128,
    lambda_=0.625,
    k=0.41,
)
