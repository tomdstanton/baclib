r"""Reversible continuous-time [Markov](https://en.wikipedia.org/wiki/Continuous-time_Markov_chain) residue substitution models (`ResidueModel`).

Parameterizes time-reversible substitution processes over any [`Alphabet`][baclib.seq.alphabet.Alphabet]
($K \ge 2$), providing predefined DNA singletons (`JC69`, `K80`, `HKY85`, `GTR`), empirical
frequency fitting from [`Seqs`][baclib.seq.models.Seqs], empirical protein bridging from
[`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] (such as
[BLOSUM62](https://en.wikipedia.org/wiki/BLOSUM)), and exact spectral matrix exponentials
$P(t) = \exp(Q t)$ via [NumPy](https://numpy.org/) `np.linalg.eigh`.

Examples:
    Evaluate `JC69` and `HKY85` transition probabilities, fit empirical frequencies from `Seqs`,
    and derive a 20-state CTMC from BLOSUM62:

    ```python
    import numpy as np
    from baclib.phylo.likelihood import ResidueModel
    from baclib.seq.align.score import SubstitutionMatrix
    from baclib.seq.models import Seqs

    p_jc = ResidueModel.JC69.transition_matrix(0.3)
    assert np.isclose(p_jc[0, 0], 0.25 + 0.75 * np.exp(-0.4), atol=1e-12)

    msa = Seqs.from_parts([b"NC_000913.3_dnaA", b"NC_000913.3_recA"], [b"CCGGCCGGAT", b"GGCCGGCCAT"])
    hky = ResidueModel.HKY85.with_frequencies(msa, pseudocount=0.0)
    assert np.allclose(hky.frequencies, [0.1, 0.4, 0.4, 0.1])
    assert np.allclose(hky.transition_matrix(50.0)[0], hky.frequencies, atol=1e-6)

    blosum = ResidueModel.from_substitution_matrix(SubstitutionMatrix.BLOSUM62)
    assert len(blosum) == 20 and np.isclose(-np.dot(blosum.frequencies, np.diag(blosum.rate_matrix)), 1.0)
    ```
"""

import math
from dataclasses import field
from typing import Any, ClassVar, Self, overload

import numpy as np
from numpy.typing import ArrayLike

from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import Struct
from baclib.types import Types


class ResidueModel(Struct):
    r"""Immutable, `.bacz`-serializable reversible CTMC substitution model over an [`Alphabet`][baclib.seq.alphabet.Alphabet].

    Stores normalized equilibrium frequencies $\pi$ and unit-flux symmetric exchangeabilities $S$
    ($Q_{ij} = S_{ij}\pi_j$ for $i \ne j$, $-\sum_i \pi_i Q_{ii} = 1$), caching the exact
    real-symmetric eigendecomposition $Q = V \mathrm{diag}(\lambda) V^{-1}$ in `__post_init__`.

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] of size $K \ge 2$.
        frequencies: Normalized equilibrium probabilities $\pi \in (0, 1)^K$ (uniform when omitted).
        exchangeabilities: Unit-flux symmetric non-negative $(K, K)$ exchangeabilities $S$ (zero diagonal).
        rate_matrix: Cached $(K, K)$ unit-flux generator $Q$.
        eigenvalues: Cached non-positive eigenvalues $\lambda_0 \le \dots \le \lambda_{K-1} = 0$.
        eigenvectors: Cached $(K, K)$ right eigenvector matrix $V = \Pi^{-1/2} U$.
        inv_eigenvectors: Cached $(K, K)$ left eigenvector matrix $V^{-1} = U^{\top} \Pi^{1/2}$.
        JC69: Predefined DNA [JC69](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#JC69_model_(Jukes_and_Cantor_1969)) singleton.
        K80: Predefined DNA [K80](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#K80_model_(Kimura_1980)) singleton ($\kappa = 2.0$).
        HKY85: Predefined DNA [HKY85](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#HKY85_model_(Hasegawa,_Kishino_and_Yano_1985)) singleton ($\kappa = 2.0$, uniform $\pi$).
        GTR: Predefined DNA [GTR](https://en.wikipedia.org/wiki/Models_of_DNA_evolution#GTR_model_(Tavar%C3%A9_1986)) singleton (`rates=(1, 2, 1, 1, 2, 1)`, uniform $\pi$).
    """

    alphabet: Alphabet = Alphabet.DNA
    frequencies: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    exchangeabilities: Types.Float64Array[int, int] = field(default_factory=lambda: np.empty((0, 0), dtype=np.float64))
    rate_matrix: Types.Float64Array[int, int] = field(init=False, repr=False)
    eigenvalues: Types.Float64Array = field(init=False, repr=False)
    eigenvectors: Types.Float64Array[int, int] = field(init=False, repr=False)
    inv_eigenvectors: Types.Float64Array[int, int] = field(init=False, repr=False)

    JC69: ClassVar[ResidueModel]
    K80: ClassVar[ResidueModel]
    HKY85: ClassVar[ResidueModel]
    GTR: ClassVar[ResidueModel]

    @staticmethod
    def _resolve_frequencies(
        alphabet: Alphabet,
        frequencies: Seqs[Any] | ArrayLike | None,
        *,
        pseudocount: float = 1.0,
    ) -> Types.Float64Array:
        if frequencies is None:
            return Types.EMPTY_F64
        if isinstance(frequencies, Seqs):
            pc = float(pseudocount)
            if not (math.isfinite(pc) and pc >= 0.0):
                raise ValueError(f"pseudocount must be finite and >= 0.0, got {pseudocount}.")
            k = len(alphabet)
            s, e = frequencies.active_bounds
            counts = np.bincount(alphabet.kmer_lut[frequencies.seqs[s:e]], minlength=k + 1)[:k].astype(np.float64) + pc
            if bool(np.any(counts <= 0.0)):
                raise ValueError(
                    "Empirical residue frequencies must be strictly positive; pass a positive pseudocount."
                )
            return counts
        return np.asarray(frequencies, dtype=np.float64)

    @staticmethod
    def _ti_tv_exchangeabilities(alphabet: Alphabet, kappa: float) -> Types.Float64Array[int, int]:
        kap = float(kappa)
        if not (math.isfinite(kap) and kap > 0.0):
            raise ValueError(f"kappa must be finite and > 0.0, got {kappa}.")
        syms = alphabet.symbols.tolist()
        purines = [i for i, b in enumerate(syms) if b in (ord("A"), ord("G"))]
        pyrimidines = [i for i, b in enumerate(syms) if b in (ord("C"), ord("T"), ord("U"))]
        if len(syms) != 4 or len(purines) != 2 or len(pyrimidines) != 2:
            raise ValueError(f"Transition/transversion models require a 4-base nucleotide alphabet, got {alphabet}.")
        exch = np.ones((4, 4), dtype=np.float64)
        np.fill_diagonal(exch, 0.0)
        exch[purines[0], purines[1]] = exch[purines[1], purines[0]] = kap
        exch[pyrimidines[0], pyrimidines[1]] = exch[pyrimidines[1], pyrimidines[0]] = kap
        return exch

    def __post_init__(self) -> None:
        r"""Validate inputs, normalize expected substitution flux to 1.0, and cache spectral arrays."""
        k = len(self.alphabet)
        if self.frequencies.size == 0:
            pi = np.full(k, 1.0 / float(k), dtype=np.float64)
        else:
            if self.frequencies.shape != (k,) or not bool(
                np.all(np.isfinite(self.frequencies)) and np.all(self.frequencies > 0.0)
            ):
                raise ValueError(f"ResidueModel.frequencies must be finite, strictly positive, and shape ({k},).")
            pi = self.frequencies / float(self.frequencies.sum())

        if self.exchangeabilities.size == 0:
            exch = np.ones((k, k), dtype=np.float64)
            np.fill_diagonal(exch, 0.0)
        else:
            if (
                self.exchangeabilities.shape != (k, k)
                or not bool(np.all(np.isfinite(self.exchangeabilities)) and np.all(self.exchangeabilities >= 0.0))
                or not bool(np.all(np.diag(self.exchangeabilities) == 0.0))
                or not bool(np.allclose(self.exchangeabilities, self.exchangeabilities.T, rtol=1e-10, atol=1e-12))
            ):
                raise ValueError(
                    f"ResidueModel.exchangeabilities must be finite, non-negative, zero-diagonal, symmetric ({k}, {k})."
                )
            exch = 0.5 * (self.exchangeabilities + self.exchangeabilities.T)
            np.fill_diagonal(exch, 0.0)

        q_raw = exch * pi[None, :]
        row_out = q_raw.sum(axis=1)
        flux = float(np.dot(pi, row_out))
        if not (math.isfinite(flux) and flux > 0.0):
            raise ValueError("ResidueModel.exchangeabilities must have positive total substitution flux.")

        exch_norm = exch / flux
        q_mat = q_raw / flux
        np.fill_diagonal(q_mat, -row_out / flux)

        sqrt_pi = np.sqrt(pi)
        sym_b = (sqrt_pi[:, None] * exch_norm) * sqrt_pi[None, :]
        np.fill_diagonal(sym_b, np.diag(q_mat))
        evals, u_mat = np.linalg.eigh(0.5 * (sym_b + sym_b.T))
        evals = np.minimum(evals, 0.0)
        evals[-1] = 0.0

        object.__setattr__(self, "frequencies", Types.locked(pi))
        object.__setattr__(self, "exchangeabilities", Types.locked(exch_norm))
        object.__setattr__(self, "rate_matrix", Types.locked(q_mat))
        object.__setattr__(self, "eigenvalues", Types.locked(evals))
        object.__setattr__(self, "eigenvectors", Types.locked((1.0 / sqrt_pi)[:, None] * u_mat))
        object.__setattr__(self, "inv_eigenvectors", Types.locked(u_mat.T * sqrt_pi[None, :]))

    def __len__(self) -> int:
        r"""Return the number of canonical residue states $K$."""
        return len(self.alphabet)

    def with_frequencies(self, frequencies: Seqs[Any] | ArrayLike, *, pseudocount: float = 1.0) -> Self:
        r"""Return a new `ResidueModel` with updated equilibrium `frequencies` (array or empirical `Seqs`)."""
        return type(self)(
            alphabet=self.alphabet,
            frequencies=self._resolve_frequencies(self.alphabet, frequencies, pseudocount=pseudocount),
            exchangeabilities=self.exchangeabilities,
        )

    @overload
    def transition_matrix(self, t: float) -> Types.Float64Array[int, int]: ...

    @overload
    def transition_matrix(self, t: ArrayLike) -> Types.Float64Array: ...

    def transition_matrix(self, t: float | ArrayLike) -> Types.Float64Array:
        r"""Evaluate $P(t) = \exp(Q t) = V \mathrm{diag}(e^{\lambda t}) V^{-1}$ for scalar or 1D branch lengths `t`."""
        t_arr = np.asarray(t, dtype=np.float64)
        if t_arr.ndim > 1:
            raise ValueError(f"Branch lengths t must be a scalar or 1D array, got shape {t_arr.shape}.")
        if not bool(np.all(np.isfinite(t_arr))) or bool(np.any(t_arr < 0.0)):
            raise ValueError(f"Branch lengths t must be finite and >= 0.0, got {t!r}.")
        t_1d = np.atleast_1d(t_arr)
        if len(t_1d) == 0:
            return np.empty((0, len(self.alphabet), len(self.alphabet)), dtype=np.float64)
        exp_d = np.exp(t_1d[:, None] * self.eigenvalues[None, :])
        p = np.einsum("ik,ek,kj->eij", self.eigenvectors, exp_d, self.inv_eigenvectors)
        np.maximum(p, 0.0, out=p)
        p /= p.sum(axis=2, keepdims=True)
        return p[0] if t_arr.ndim == 0 else p

    @classmethod
    def jc69(cls, alphabet: Alphabet = Alphabet.DNA) -> Self:
        r"""Construct a uniform equal-rate JC69 / Poisson model over any `alphabet`."""
        return cls(alphabet=alphabet)

    @classmethod
    def k80(cls, kappa: float = 2.0, *, alphabet: Alphabet = Alphabet.DNA) -> Self:
        r"""Construct a Kimura 2-parameter (K80) nucleotide model with uniform base frequencies."""
        return cls.hky85(kappa, None, alphabet=alphabet)

    @classmethod
    def hky85(
        cls,
        kappa: float = 2.0,
        frequencies: Seqs[Any] | ArrayLike | None = None,
        *,
        pseudocount: float = 1.0,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> Self:
        r"""Construct an HKY85 nucleotide model (`kappa=1.0` yields F81) with array or empirical `Seqs` frequencies."""
        return cls(
            alphabet=alphabet,
            frequencies=cls._resolve_frequencies(alphabet, frequencies, pseudocount=pseudocount),
            exchangeabilities=cls._ti_tv_exchangeabilities(alphabet, kappa),
        )

    @classmethod
    def gtr(
        cls,
        rates: ArrayLike = (1.0, 2.0, 1.0, 1.0, 2.0, 1.0),
        frequencies: Seqs[Any] | ArrayLike | None = None,
        *,
        pseudocount: float = 1.0,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> Self:
        r"""Construct a GTR model from $K(K - 1)/2$ upper-triangular rates (`(AC, AG, AT, CG, CT, GT)` for DNA) or a $(K, K)$ matrix."""
        k = len(alphabet)
        r_arr = np.asarray(rates, dtype=np.float64)
        n_pairs = k * (k - 1) // 2
        if r_arr.ndim == 1 and len(r_arr) == n_pairs:
            exch = np.zeros((k, k), dtype=np.float64)
            iu, ju = np.triu_indices(k, k=1)
            exch[iu, ju] = exch[ju, iu] = r_arr
        elif r_arr.ndim == 2 and r_arr.shape == (k, k):
            exch = r_arr
        else:
            raise ValueError(
                f"GTR rates must have length K*(K-1)/2 = {n_pairs} or shape ({k}, {k}), got {r_arr.shape}."
            )
        return cls(
            alphabet=alphabet,
            frequencies=cls._resolve_frequencies(alphabet, frequencies, pseudocount=pseudocount),
            exchangeabilities=exch,
        )

    @classmethod
    def from_substitution_matrix(cls, matrix: SubstitutionMatrix) -> Self:
        r"""Derive a reversible CTMC `ResidueModel` from a [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix]."""
        bg = np.maximum(matrix.background.astype(np.float64), 1e-12)
        exch = np.exp(float(matrix.lambda_) * matrix.scores.astype(np.float64))
        exch = 0.5 * (exch + exch.T)
        np.fill_diagonal(exch, 0.0)
        return cls(alphabet=matrix.alphabet, frequencies=bg, exchangeabilities=exch)


ResidueModel.JC69 = ResidueModel.jc69(Alphabet.DNA)
ResidueModel.K80 = ResidueModel.k80(2.0, alphabet=Alphabet.DNA)
ResidueModel.HKY85 = ResidueModel.hky85(2.0, alphabet=Alphabet.DNA)
ResidueModel.GTR = ResidueModel.gtr((1.0, 2.0, 1.0, 1.0, 2.0, 1.0), alphabet=Alphabet.DNA)
