r"""Biological sequence substitution matrices and Rust SIMD-accelerated ungapped and CIGAR scoring engines.

This module provides [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix], an immutable
Structure-of-Arrays (SoA) scoring primitive backed by a cache-resident $256 \times 256$ `int8` ASCII
lookup table (`lut`). Storing case-insensitive ASCII pairs directly in a 64 KiB table eliminates
per-residue alphabet translation branches inside Rust SIMD scoring loops, ungapped diagonal
prefiltering, and parallel CIGAR evaluation.

In microbial genomics, substitution matrices quantify evolutionary conservation across divergent
protein families (e.g., scoring `recA` or `dnaA` orthologs with `BLOSUM62`), score nucleotide
variants across bacterial replicons such as `NC_000913.3`, and project log-odds models onto reduced
alphabets (such as `Alphabet.MMSEQS`) for sensitive k-mer prefiltering.

Mathematical model:
    Each entry of a log-odds substitution matrix encodes the ratio between homologous residue pair
    frequencies $p_{ab}$ and independent background frequencies $q_a q_b$:

    $$
    S_{ab} = \operatorname{round}\!\left(\frac{1}{\lambda} \ln \frac{p_{ab}}{q_a q_b}\right)
    $$

    Under the Karlin-Altschul extreme-value theory for local alignments, a raw alignment score $S$
    transforms into a scale-free bitscore $B$ and an expect value $E$ over query length $m$ and
    database length $N$:

    $$
    B = \max\!\left(0,\; \frac{\lambda S - \ln K}{\ln 2}\right), \qquad E = m N K e^{-\lambda S}
    $$

    Gapped CIGAR evaluation supports both single-affine penalties $g(\ell) = o + e \cdot \ell$ and
    dual-affine (piecewise-linear concave) penalties
    $g_2(\ell) = \min(o_1 + e_1 \ell,\; o_2 + e_2 \ell)$ to avoid over-penalizing large
    mobile-element or IS-element insertions.

Examples:
    Score a conserved protein fragment with `BLOSUM62`, convert raw scores to Karlin-Altschul
    statistics, and project the matrix onto a reduced seeding alphabet:

    ```python
    from baclib.seq.align.score import SubstitutionMatrix
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.models import Seqs

    rec_a = Seqs.from_parts([b"recA_frag"], [b"AIDENKQKALAAALGQIEKQFGKGSIMRLGEDRSMDVETISTGSLSLDIALGAGGLPMGR"])
    self_sc = SubstitutionMatrix.BLOSUM62.self_scores(rec_a)
    bits = SubstitutionMatrix.BLOSUM62.bitscore(self_sc)
    e_val = SubstitutionMatrix.BLOSUM62.evalue(float(self_sc[0]), float(len(rec_a[0])), 100_000)
    assert int(self_sc[0]) > 250
    assert float(bits[0]) > 95.0
    assert e_val < 1e-20

    reduced = SubstitutionMatrix.BLOSUM62.project_alphabet(Alphabet.MMSEQS)
    assert reduced.alphabet == Alphabet.MMSEQS
    assert reduced.scores.shape == (len(Alphabet.MMSEQS), len(Alphabet.MMSEQS))
    ```
"""

import math
from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib._native.align import NativeAlign
from baclib._native.seq import NativeSeq
from baclib.interval import Intervals, Strand
from baclib.seq.align.cigar import Cigars
from baclib.seq.alphabet import Alphabet, GeneticCode, ResidueScale
from baclib.seq.models import Seqs
from baclib.struct import Struct
from baclib.types import Types


class SubstitutionMatrix(Struct, eq=False):
    r"""Immutable biological substitution matrix with a precomputed $256 \times 256$ `int8` ASCII lookup table.

    Constructing a `SubstitutionMatrix` expands the $K \times K$ canonical `scores` matrix into a
    case-insensitive, read-only $(256, 256)$ `int8` ASCII lookup table (`lut`) honoring alphabet
    aliases, wildcard bytes (`X`/`N`), and stop codons (`*` on non-canonical alphabets). It also
    recovers the matrix's implied residue background distribution $p_a$ and homologous joint
    distribution $q_{ab} = p_a p_b e^{\lambda S_{ab}}$ by solving
    $\sum_{b} p_b e^{\lambda S_{ab}} = 1$, caching both alongside the Karlin-Altschul statistical
    parameters.

    Built-in singletons include `SubstitutionMatrix.BLOSUM62` (protein alignments over
    `Alphabet.AMINO`) and `SubstitutionMatrix.DNA` ($+2/-3$ nucleotide alignments over
    `Alphabet.DNA`).

    Attributes:
        alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] defining symbol order,
            aliases, wildcard bytes, and complementation semantics.
        scores: Square `(K, K)` `int8` substitution score matrix indexed by `alphabet.symbols`.
        unknown_score: Score assigned to pairs involving the alphabet wildcard byte (`X` or `N`).
        stop_score: Score assigned to pairs involving a stop byte (`*`) and a valid residue on
            non-canonical alphabets (`*` vs `*` scores `+1`).
        default_score: Sentinel `int8` score filling unmapped ASCII byte pairs in `lut`.
        lambda_: Karlin-Altschul scale parameter $\lambda$ in nats per raw score unit.
        k: Karlin-Altschul search-space scaling constant $K$.
        ln_k: Cached natural logarithm $\ln K$ computed during initialization.
        lut: Read-only `(256, 256)` `int8` ASCII lookup table passed directly to Rust SIMD kernels.
        background: Cached implied 1D `(K,)` `float32` equilibrium residue frequencies $p_a$.
        conditional: Cached `(K, K)` `float32` row-normalized transition probabilities
            $Q_{b,a} = P(a \mid b) = q_{ba} / \sum_{a'} q_{ba'}$.
        karlin_stats: Packed 3-element `float32` vector `[1 / lambda_, lambda_, k]` for C-ABI FFI.
        LN_2: Natural logarithm of 2 ($\ln 2 \approx 0.693147$), used for nat-to-bit conversion.
        BLOSUM62: Predefined Henikoff & Henikoff BLOSUM62 protein matrix (`lambda_=0.267`,
            `k=0.041`).
        DNA: Predefined nucleotide matrix (`match=2`, `mismatch=-3`, `lambda_=0.625`, `k=0.41`).

    References:
        - Henikoff, S., & Henikoff, J. G. (1992). Amino acid substitution matrices from protein
          blocks. *PNAS*, 89(22), 10915-10919.
        - Karlin, S., & Altschul, S. F. (1990). Methods for assessing the statistical significance
          of molecular sequence features by using general scoring schemes. *PNAS*, 87(6),
          2264-2268.
        - Yu, Y.-K., & Altschul, S. F. (2005). The construction of amino acid substitution matrices
          for the comparison of proteins with non-standard compositions. *Bioinformatics*, 21(7),
          902-911.

    Examples:
        Construct a custom DNA transition/match scoring matrix and inspect its cached statistics:

        ```python
        from baclib.seq.align.score import SubstitutionMatrix
        from baclib.seq.alphabet import Alphabet

        mat = SubstitutionMatrix.from_match_mismatch(Alphabet.DNA, match=1, mismatch=-2)
        bg, cond = mat.background_and_conditional()
        assert mat.lut.shape == (256, 256)
        assert int(mat.lut[ord("A"), ord("a")]) == 1
        assert int(mat.lut[ord("A"), ord("G")]) == -2
        assert abs(float(bg.sum()) - 1.0) < 1e-5
        assert cond.shape == (4, 4)
        ```
    """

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

        bg64, joint64 = self._implied_bg_and_joint()
        row_sums = np.maximum(np.sum(joint64, axis=1, keepdims=True), 1e-15)
        bg = bg64.astype(np.float32)
        cond = (joint64 / row_sums).astype(np.float32)
        lam = max(float(self.lambda_), 1e-6)
        ks = np.array([1.0 / lam, lam, float(self.k)], dtype=np.float32)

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
        r"""Normalize and bounds-check `(query_indices, target_indices)` into contiguous `uint32` arrays.

        Delegates to [`Cigars.validate_pairs`][baclib.seq.align.cigar.Cigars.validate_pairs] so
        all alignment engines share identical pair-broadcasting and out-of-bounds validation rules.

        Args:
            query_indices: Optional 1D query index sequence. When omitted, defaults to
                `0..n-1` matching `expected_len`, `len(target_indices)`, or `n_queries`.
            target_indices: Optional 1D target index sequence. When omitted, defaults to
                `0..n-1` matching `expected_len`, `len(query_indices)`, or `n_targets`.
            n_queries: Total number of available query records.
            n_targets: Total number of available target records.
            expected_len: Optional required pair count (e.g., `len(cigars)`).

        Returns:
            Pair of equal-length, C-contiguous 1D `uint32` arrays `(q_indices, t_indices)`.

        Raises:
            ValueError: If array lengths are mismatched or any index exceeds `[0, n_queries)` or
                `[0, n_targets)`.
        """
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
        r"""Construct a uniform match/mismatch `SubstitutionMatrix` over `alphabet`.

        Builds a $K \times K$ symmetric matrix with `match` on the main diagonal and `mismatch` on
        all off-diagonal entries, suitable for nucleotide alignment of bacterial chromosomes,
        plasmids, and amplicons.

        Args:
            alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet] (defaults to
                `Alphabet.DNA`).
            match: Positive `int8` reward for identical canonical symbols.
            mismatch: Negative `int8` penalty for differing canonical symbols.
            unknown_score: Score assigned when either symbol is the alphabet wildcard byte.
            default_score: Fallback `int8` score for unmapped ASCII bytes in `lut`.
            lambda_: Karlin-Altschul $\lambda$ scale parameter in nats.
            k: Karlin-Altschul $K$ search-space parameter.

        Returns:
            Immutable `SubstitutionMatrix` configured with the uniform match/mismatch score table.

        Examples:
            Build a strict nucleotide matrix for high-identity plasmid read mapping:

            ```python
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.alphabet import Alphabet

            strict_dna = SubstitutionMatrix.from_match_mismatch(Alphabet.DNA, match=2, mismatch=-4)
            assert int(strict_dna.lut[ord("G"), ord("G")]) == 2
            assert int(strict_dna.lut[ord("G"), ord("T")]) == -4
            ```
        """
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
        r"""Convert raw alignment score(s) to Karlin-Altschul bitscores.

        Evaluates the normalized, database-size-independent bitscore:

        $$
        B(S) = \begin{cases}
            \max\!\left(0,\; \dfrac{\lambda S - \ln K}{\ln 2}\right) & \text{if } S > 0, \\
            0 & \text{if } S \le 0.
        \end{cases}
        $$

        Runs in $O(1)$ for scalars and $O(N)$ vectorized over 1D arrays.

        Args:
            scores: Raw alignment score scalar or 1D NumPy numeric array.

        Returns:
            Scalar `float` bitscore when `scores` is scalar, or a 1D `float32` array of bitscores.

        Examples:
            Compare raw `BLOSUM62` scores against normalized bitscores:

            ```python
            import numpy as np
            from baclib.seq.align.score import SubstitutionMatrix

            bits = SubstitutionMatrix.BLOSUM62.bitscore(np.array([0, 50, 200], dtype=np.int32))
            assert float(bits[0]) == 0.0
            assert 20.0 < float(bits[1]) < float(bits[2])
            ```
        """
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
        r"""Compute Karlin-Altschul expect values ($E$-values) for local alignment scores.

        Estimates the expected number of chance local alignments achieving score $\ge S$ in a
        search space of size $m \cdot N$:

        $$
        E(S) = \max(1, m) \cdot \max(1, N) \cdot K e^{-\lambda S}
        $$

        Log-space exponents are clamped to $[-700, 700]$ to prevent IEEE-754 overflow or underflow
        when evaluating extreme hits in large microbial proteome databases. Runs in $O(1)$ for
        scalars and $O(n)$ for NumPy arrays.

        Args:
            scores: Raw alignment score scalar or NumPy array.
            query_lengths: Query length(s) $m$ in residues or base pairs, broadcastable against
                `scores`.
            db_total_length: Total target database length $N$ in residues or base pairs.

        Returns:
            Scalar `float` $E$-value when both `scores` and `query_lengths` are scalar, or a
            `float64` NumPy array of broadcast $E$-values.

        Examples:
            Verify exponential $E$-value decay across increasing `BLOSUM62` scores:

            ```python
            import numpy as np
            from baclib.seq.align.score import SubstitutionMatrix

            evs = SubstitutionMatrix.BLOSUM62.evalue(np.array([40, 120], dtype=np.int32), 300, 1_000_000)
            assert evs[1] < 1e-6 < evs[0]
            ```
        """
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
        r"""Return cached implied background and homologous conditional probability matrices in $O(1)$.

        Returns the equilibrium residue background vector $p_a$ and row-normalized conditional
        transition matrix $Q_{b,a} = P(a \mid b) = q_{ba} / \sum_{a'} q_{ba'}$ precomputed during
        initialization from the implied joint matrix $q_{ab} = p_a p_b e^{\lambda S_{ab}}$. Used by
        profile builders for substitution-matrix pseudocount mixing.

        Returns:
            Two-tuple `(background, conditional)` containing a read-only `(K,)` `float32`
            background frequency array and a read-only `(K, K)` `float32` conditional probability
            matrix.
        """
        return self.background, self.conditional

    def for_alphabet(self, alphabet: Alphabet) -> SubstitutionMatrix:
        r"""Return a `SubstitutionMatrix` compatible with `alphabet`.

        Returns `self` in $O(1)$ when `alphabet == self.alphabet`. If `self` is the default
        `SubstitutionMatrix.BLOSUM62` and `alphabet` is `Alphabet.DNA` or `Alphabet.RNA`, switches
        automatically to `SubstitutionMatrix.DNA` (projected onto RNA if needed); otherwise
        delegates to [`project_alphabet`][baclib.seq.align.score.SubstitutionMatrix.project_alphabet].

        Args:
            alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet] to match or project onto.

        Returns:
            `SubstitutionMatrix` whose `alphabet` matches `alphabet`.
        """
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
        r"""Project this substitution matrix onto `target_alphabet` via Yu-Altschul joint marginalization.

        Marginalizes the parent matrix's implied background $p_a$ and homologous joint distribution
        $q_{ab} = p_a p_b \exp(\lambda S_{ab})$ over the equivalence classes of `target_alphabet`:

        $$
        P_I = \sum_{a \in I} p_a, \qquad Q_{IJ} = \sum_{a \in I, b \in J} q_{ab}, \qquad
        S'_{IJ} = \operatorname{round}\!\left(\frac{1}{\lambda} \ln \frac{Q_{IJ}}{P_I P_J}\right)
        $$

        Then re-calibrates the ungapped Karlin-Altschul scale $\lambda'$ by bisection on
        $\sum_{I,J} P_I P_J e^{\lambda' S'_{IJ}} = 1$. Because `SubstitutionMatrix.lut` expands
        `target_alphabet.aliases`, the projected matrix scores both raw parent-alphabet `Seqs` and
        pre-collapsed reduced `Seqs` (such as `Alphabet.MMSEQS` 13-letter amino classes)
        identically. Runs in $O(K^3 + K'^2)$ time.

        Args:
            target_alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet] defining the reduced
                or subset equivalence classes.

        Returns:
            New `SubstitutionMatrix` over `target_alphabet` with marginalized `int8` scores and
            re-calibrated `lambda_`.

        Raises:
            ValueError: If no symbols of `self.alphabet` map into `target_alphabet`.

        References:
            - Yu, Y.-K., & Altschul, S. F. (2005). The construction of amino acid substitution
              matrices for the comparison of proteins with non-standard compositions.
              *Bioinformatics*, 21(7), 902-911.

        Examples:
            Project `BLOSUM62` onto the 13-class `MMSEQS` reduced amino-acid alphabet:

            ```python
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.alphabet import Alphabet

            proj = SubstitutionMatrix.BLOSUM62.project_alphabet(Alphabet.MMSEQS)
            assert proj.alphabet == Alphabet.MMSEQS
            assert proj.lambda_ > 0.0
            assert int(proj.lut[ord("I"), ord("V")]) == int(proj.lut[ord("I"), ord("I")])
            ```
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

    def self_scores(self, seqs: Seqs) -> Types.Int32Array:
        r"""Compute exact ungapped self-alignment scores across a `Seqs` batch.

        Evaluates $S(u, u) = \sum_{i=0}^{L-1} M[u_i, u_i]$ in parallel via Rust SIMD over `self.lut`,
        used for self-normalized score ratios (such as bitscore ratio / sequence similarity graphs)
        in $O\!\left(\sum_j L_j\right)$ time.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch to score against itself.

        Returns:
            1D `int32` array of length `len(seqs)` containing each sequence's self-alignment score.

        Examples:
            Compute self-scores for two bacterial gene fragments:

            ```python
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts([b"dnaA_1", b"dnaA_2"], [b"ATGCCC", b"ATGCCCGGG"])
            sc = SubstitutionMatrix.DNA.self_scores(seqs)
            assert sc.tolist() == [12, 18]
            ```
        """
        return NativeSeq.seqs_self_scores(seqs, self.lut)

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
        r"""Score and optionally refine local ungapped diagonals for candidate sequence pairs.

        For each pair `(query_indices[i], target_indices[i])` with initial diagonal offset
        $d_i = q - t$, computes the maximum-scoring ungapped local segment (Kadane scan over
        `self.lut`) on diagonal $d_i$. When `window > 0`, scans neighboring diagonals
        $[d_i - w, d_i + w]$ and returns the highest-scoring diagonal offset, correcting seed
        offsets shifted by small indels prior to banded alignment. Runs in parallel in
        $O\!\left(\sum_i (2w + 1) \cdot \min(L_{q_i}, L_{t_i})\right)$ time.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            query_indices: 1D array of query sequence indices.
            target_indices: 1D array of target sequence indices (same length as `query_indices`).
            diagonals: 1D array of initial diagonal offsets $d = q - t$.
            window: Half-width $w \ge 0$ of neighboring diagonals to test around each initial
                diagonal (`0` evaluates only the exact supplied diagonal).
            min_span: Minimum overlap length in residues/bp required along a diagonal before
                evaluating its ungapped score (clamped to $\min(L_q, L_t)$).

        Returns:
            Two-tuple `(best_scores, best_diagonals)` of 1D `int32` arrays aligned with the input
            pairs.

        Examples:
            Refine an off-by-1 diagonal offset back onto the true ungapped match diagonal:

            ```python
            import numpy as np
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            q = Seqs.from_parts([b"q"], [b"ATGCTAGCTAGCTAGCTAGC"])
            t = Seqs.from_parts([b"t"], [b"GGGATGCTAGCTAGCTAGCTAGC"])
            sc, diag = SubstitutionMatrix.DNA.score_diagonals(
                q, t, np.array([0], dtype=np.uint32), np.array([0], dtype=np.uint32),
                np.array([-2], dtype=np.int32), window=3,
            )
            assert int(diag[0]) == -3
            assert int(sc[0]) == 40
            ```
        """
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
        Intervals,
        Intervals,
        Types.UInt8Array,
    ]:
        n = len(cigars)
        q_idx, t_idx = self.validate_pairs(query_indices, target_indices, len(queries), len(targets), expected_len=n)

        def_st = int(Strand.FORWARD if self.alphabet.supports_canonical else Strand.UNSTRANDED)
        if query_intervals is None:
            q_ivs = Intervals(
                np.zeros(n, dtype=np.int32),
                np.ascontiguousarray(queries.lengths[q_idx], dtype=np.int32),
                np.full(n, def_st, dtype=np.int8),
            )
        else:
            if len(query_intervals) != n:
                raise ValueError(f"query_intervals length ({len(query_intervals)}) must match cigars length ({n}).")
            q_ivs = query_intervals

        if target_intervals is None:
            t_ivs = Intervals(
                np.zeros(n, dtype=np.int32),
                np.ascontiguousarray(targets.lengths[t_idx], dtype=np.int32),
                np.full(n, def_st, dtype=np.int8),
            )
        else:
            if len(target_intervals) != n:
                raise ValueError(f"target_intervals length ({len(target_intervals)}) must match cigars length ({n}).")
            t_ivs = target_intervals

        if np.any(q_ivs.strands < 0) and not self.alphabet.supports_canonical:
            raise ValueError(
                f"Reverse-strand CIGAR evaluation requires a complement-capable alphabet, got {self.alphabet}."
            )
        comp_lut = self.alphabet.complement_lut if self.alphabet.supports_canonical else Alphabet.DNA.complement_lut
        return q_idx, t_idx, q_ivs, t_ivs, comp_lut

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
        r"""Score a [`Cigars`][baclib.seq.align.cigar.Cigars] batch against `(queries, targets)` in parallel.

        Walks each packed CIGAR against its corresponding query/target slice (reverse-complementing
        the query slice automatically whenever `query_intervals.strands[i] < 0`), summing residue
        substitution scores via `self.lut` and subtracting affine indel penalties:

        $$
        g(\ell) = \begin{cases}
            o + e \cdot \ell & \text{if } o_2, e_2 \text{ are omitted,} \\
            \min(o + e \cdot \ell,\; o_2 + e_2 \cdot \ell) & \text{if } o_2, e_2 \text{ are set.}
        \end{cases}
        $$

        Dual-affine penalties ($o_2 > o,\; e_2 < e$) enable piecewise-linear concave scoring of
        large bacterial structural indels such as IS-element insertions alongside small frameshift
        indels. Runs in parallel in $O\!\left(\sum_i L_i\right)$ time.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            cigars: [`Cigars`][baclib.seq.align.cigar.Cigars] batch to evaluate.
            query_intervals: Optional aligned query intervals (defaults to full query spans on
                `Strand.FORWARD` / `Strand.UNSTRANDED`). Negative strands reverse-complement the
                query slice before scoring.
            target_intervals: Optional aligned target intervals (defaults to full target spans).
            query_indices: Optional query sequence indices for each CIGAR (defaults to `0..n-1`).
            target_indices: Optional target sequence indices for each CIGAR (defaults to `0..n-1`).
            gap_open: Primary affine gap opening penalty $o$.
            gap_extend: Primary affine gap extension penalty $e$ per residue/base.
            gap_open2: Optional secondary gap opening penalty $o_2$ for dual-affine scoring.
            gap_extend2: Optional secondary gap extension penalty $e_2$ for dual-affine scoring.

        Returns:
            Four-tuple `(scores, matches, mismatches, gaps)` of 1D `int32` arrays aligned with
            `cigars`.

        Raises:
            ValueError: If interval or index lengths disagree with `len(cigars)`, indices are out
                of bounds, or a reverse-strand interval is supplied with a non-complementable
                alphabet.

        Examples:
            Re-score an alignment CIGAR containing one SNP and a 2 bp deletion:

            ```python
            from baclib.seq.align.cigar import Cigars
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            q = Seqs.from_parts([b"q"], [b"ACGTATGTT"])
            t = Seqs.from_parts([b"t"], [b"ACGTCCACGTT"])
            cigs = Cigars.parse([b"4M2D5M"])
            sc, m, mm, g = SubstitutionMatrix.DNA.score_cigars(q, t, cigs, gap_open=4, gap_extend=2)
            assert int(m[0]) == 8 and int(mm[0]) == 1 and int(g[0]) == 2
            assert int(sc[0]) == 8 * 2 + 1 * (-3) - (4 + 2 * 2)
            ```
        """
        n = len(cigars)
        if n == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32, Types.EMPTY_I32
        q_idx, t_idx, q_ivs, t_ivs, comp_lut = self._resolve_cigar_inputs(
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
            q_ivs,
            t_ivs,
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
        r"""Expand collapsed `M` operations into lossless coalesced `=` / `X` operations.

        Replaces generic alignment-match (`M`) runs with exact match (`=`) and mismatch (`X`) runs
        using a SIMD longest-common-prefix kernel over `self.lut`, coalescing adjacent identical
        operations. Runs in parallel in $O\!\left(\sum_i L_i\right)$ time.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            cigars: Input [`Cigars`][baclib.seq.align.cigar.Cigars] batch containing `M` runs.
            query_intervals: Optional aligned query intervals (defaults to full query spans).
            target_intervals: Optional aligned target intervals (defaults to full target spans).
            query_indices: Optional query sequence indices (defaults to `0..n-1`).
            target_indices: Optional target sequence indices (defaults to `0..n-1`).

        Returns:
            New [`Cigars`][baclib.seq.align.cigar.Cigars] batch with every `M` operation resolved
            into exact `=` and `X` steps.

        Raises:
            ValueError: If interval or index lengths disagree with `len(cigars)`, indices are out
                of bounds, or a reverse-strand interval is used with a non-complementable alphabet.

        Examples:
            Convert a classic `8M` CIGAR into an extended `=`/`X` CIGAR exposing a point mutation:

            ```python
            from baclib.seq.align.cigar import Cigars
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            q = Seqs.from_parts([b"q"], [b"ATGCTAGC"])
            t = Seqs.from_parts([b"t"], [b"ATGTTAGC"])
            refined = SubstitutionMatrix.DNA.refine_cigars(q, t, Cigars.parse([b"8M"]))
            assert refined.to_bytes_list() == [b"3=1X4="]
            ```
        """
        n = len(cigars)
        if n == 0:
            return cigars
        q_idx, t_idx, q_ivs, t_ivs, comp_lut = self._resolve_cigar_inputs(
            queries, targets, cigars, query_intervals, target_intervals, query_indices, target_indices
        )
        return NativeAlign.refine_cigars(queries, targets, cigars, q_idx, t_idx, q_ivs, t_ivs, self.lut, comp_lut)

    def to_scales(self, k: int = 8, *, varimax: bool = True) -> tuple[ResidueScale, ...]:
        r"""Derive up to `k` orthogonal physicochemical [`ResidueScale`][baclib.seq.alphabet.ResidueScale] axes.

        Normalizes `self.scores` into a symmetric correlation matrix
        $R_{ab} = S_{ab} / \sqrt{S_{aa} S_{bb}}$, extracts the top $k$ positive eigendirections
        $L = U_{:,:k} \Lambda_{:k}^{1/2}$, and optionally applies orthogonal Kaiser varimax rotation
        so each axis aligns cleanly with interpretable amino-acid properties (e.g., hydrophobicity,
        charge, aromaticity) for signal processing and ML featurization of microbial proteins.
        Each scale's sign is oriented so its largest-magnitude loading is positive. Runs in
        $O(K^3)$ time.

        Args:
            k: Maximum number of positive-eigenvalue axes to return (clamped to the number of
                eigenvalues $> 10^{-8}$).
            varimax: If `True`, apply Kaiser varimax orthogonal rotation to produce sparse,
                interpretable loadings sorted by descending explained variance.

        Returns:
            Tuple of at most `k` [`ResidueScale`][baclib.seq.alphabet.ResidueScale] objects ordered
            by descending variance contribution.

        Raises:
            ValueError: If `k < 1`.

        References:
            - Atchley, W. R., Zhao, J., Fernandes, A. D., & Drüke, T. (2005). Solving the protein
              sequence metric problem. *PNAS*, 102(18), 6395-6400.

        Examples:
            Extract 5 varimax-rotated physicochemical axes from `BLOSUM62`:

            ```python
            from baclib.seq.align.score import SubstitutionMatrix

            scales = SubstitutionMatrix.BLOSUM62.to_scales(k=5, varimax=True)
            assert len(scales) == 5
            assert all(len(s) == 20 for s in scales)
            ```
        """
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
