r"""Sequencing error-profile models (`ErrorModel`), platform singletons, analytical scoring derivations, and empirical alignment calibration.

Models platform-specific base substitution spectra, insertion/deletion rates, homopolymer
run-length indel inflation, 5'-to-3' positional [Phred](https://en.wikipedia.org/wiki/Phred_quality_score)
quality profiles, and empirically recalibrated Phred-to-error lookup tables in a compact,
immutable, `.bacz`-serializable [`Struct`][baclib.struct.Struct] layered directly on
[`Alphabet`][baclib.seq.alphabet.Alphabet].

Predefined `ClassVar` singletons pair 1-to-1 with every
[`ReadChemistry`][baclib.seq.reads.models.ReadChemistry] variant via
[`ErrorModel.for_chemistry`][baclib.seq.reads.error.ErrorModel.for_chemistry], powering:

- Synthetic short-read, paired-end, and long-read generation in
  [`ReadSimulator`][baclib.seq.reads.simulate.ReadSimulator].
- Per-read chemistry- and homopolymer-aware likelihoods in
  [`Variants.from_alignments`][baclib.seq.variants.Variants.from_alignments] and
  [`Polisher`][baclib.seq.variants.Polisher] (including hybrid Illumina + ONT samples).
- Analytical derivation of matched log-odds
  [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] tables, affine gap penalties,
  and seed-recall thresholds (`kmer_survival`, `min_seed_hits`).
- Empirical run QC and Phred recalibration from mapped alignments via
  [`ErrorModel.from_alignments`][baclib.seq.reads.error.ErrorModel.from_alignments] with
  polymorphic-site masking and Bayesian prior smoothing.

Examples:
    Inspect platform error singletons, derive matched log-odds alignment scoring, and compute
    expected k-mer survival across Illumina vs. ONT chemistries:

    ```python
    from baclib.seq.reads.error import ErrorModel
    from baclib.seq.reads.models import ReadChemistry

    ill = ErrorModel.for_chemistry(ReadChemistry.ILLUMINA)
    ont = ErrorModel.for_chemistry(ReadChemistry.ONT)
    assert ill is ErrorModel.ILLUMINA and ont is ErrorModel.ONT
    assert ill.kmer_survival(21) > ont.kmer_survival(21)
    assert ill.gap_penalties()[0] > ont.gap_penalties()[0]
    mat = ont.substitution_matrix(scale=1.0, divergence=0.02)
    assert mat.alphabet is ont.alphabet and int(mat.scores[0, 0]) > 0
    ```
"""

import math
from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib._native.reads import NativeReads
from baclib._native.variants import NativeVariants
from baclib.seq.align.base import AlignedBase
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder, RandstrobeSeeder, SeederBase, SyncmerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.models import ReadChemistry, Reads
from baclib.struct import Struct
from baclib.types import Types


class ErrorModel(Struct):
    r"""Immutable, `.bacz`-serializable sequencing error profile over an [`Alphabet`][baclib.seq.alphabet.Alphabet].

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] (defaults to `Alphabet.DNA`;
            also supports `Alphabet.RNA` for direct-RNA sequencing).
        chemistry: Associated [`ReadChemistry`][baclib.seq.reads.models.ReadChemistry] tag.
        sub_rate: Baseline per-base substitution probability.
        ins_rate: Baseline per-base insertion initiation probability.
        del_rate: Baseline per-base deletion initiation probability.
        indel_extend: Geometric per-base extension probability for multi-base indels in [0.0, 1.0).
        sub_spectrum: Read-only $(K, K)$ conditional substitution matrix
            $P(\mathrm{alt}=b \mid \mathrm{ref}=a, \mathrm{sub})$ in sequencing-strand orientation
            (zero diagonal, each row sums to 1.0).
        homopolymer_scale: Read-only 32-element multiplier curve indexed by reference homopolymer
            run length $h \in [0, 31]$ (`homopolymer_scale[0] = homopolymer_scale[1] = 1.0`).
        pos_qual_mean: Read-only 32-bin mean [Phred](https://en.wikipedia.org/wiki/Phred_quality_score)
            quality profile across normalized 5'-to-3' read position.
        pos_qual_std: Read-only 32-bin Phred standard deviation profile across normalized 5'-to-3'
            read position.
        phred_err_lut: Read-only 256-entry Phred-to-error-probability table mapping numeric Phred
            scores 0 to 255 to $\epsilon(Q) \in (0, 1]$.
        is_neutral: When `True` (set on `ErrorModel.PHRED`), preserves pure symmetric Phred
            $10^{-Q/10}$ likelihoods in variant calling without indel/homopolymer rescaling.
    """

    HP_BINS: ClassVar[int] = 32
    POS_BINS: ClassVar[int] = 32
    MAX_REGIMES: ClassVar[int] = 4

    PHRED: ClassVar[ErrorModel]
    ILLUMINA: ClassVar[ErrorModel]
    BGI: ClassVar[ErrorModel]
    ELEMENT: ClassVar[ErrorModel]
    ION_TORRENT: ClassVar[ErrorModel]
    ONT: ClassVar[ErrorModel]
    ONT_DUPLEX: ClassVar[ErrorModel]
    PACBIO_CLR: ClassVar[ErrorModel]
    PACBIO_HIFI: ClassVar[ErrorModel]
    SANGER: ClassVar[ErrorModel]
    _BY_CHEMISTRY: ClassVar[tuple[ErrorModel, ...]]
    # (attr, chem, sub, ins, del, ext, ti_tv, hp_onset, hp_alpha, hp_pow, q5, qm, q3, qstd, neutral)
    _CHEM_SPECS: ClassVar[tuple[tuple[Any, ...], ...]] = (
        ("PHRED", ReadChemistry.UNKNOWN, 0.001, 0.0, 0.0, 0.25, 1.0, 4, 0.0, 1.5, 30.0, 30.0, 30.0, 0.0, True),
        ("ILLUMINA", ReadChemistry.ILLUMINA, 0.0015, 2e-5, 3e-5, 0.20, 1.6, 5, 0.05, 1.3, 35.0, 36.0, 28.0, 2.5, False),
        ("BGI", ReadChemistry.BGI, 0.0012, 2e-5, 3e-5, 0.20, 1.5, 5, 0.05, 1.3, 35.0, 36.0, 30.0, 2.2, False),
        ("ELEMENT", ReadChemistry.ELEMENT, 0.0002, 1e-5, 1e-5, 0.18, 1.5, 6, 0.02, 1.2, 41.0, 42.0, 38.0, 1.8, False),
        (
            "ION_TORRENT",
            ReadChemistry.ION_TORRENT,
            0.001,
            0.004,
            0.005,
            0.25,
            1.5,
            3,
            0.90,
            1.7,
            28.0,
            27.0,
            21.0,
            3.5,
            False,
        ),
        ("ONT", ReadChemistry.ONT, 0.004, 0.003, 0.004, 0.28, 2.2, 4, 0.60, 1.6, 18.0, 20.0, 18.0, 3.5, False),
        (
            "ONT_DUPLEX",
            ReadChemistry.ONT_DUPLEX,
            0.0004,
            0.0003,
            0.0004,
            0.22,
            2.0,
            5,
            0.25,
            1.5,
            29.0,
            31.0,
            29.0,
            2.5,
            False,
        ),
        (
            "PACBIO_CLR",
            ReadChemistry.PACBIO_CLR,
            0.015,
            0.050,
            0.035,
            0.35,
            1.4,
            3,
            0.40,
            1.3,
            11.0,
            11.0,
            10.0,
            2.5,
            False,
        ),
        (
            "PACBIO_HIFI",
            ReadChemistry.PACBIO_HIFI,
            0.0002,
            0.0002,
            0.0003,
            0.20,
            1.6,
            6,
            0.35,
            1.6,
            32.0,
            34.0,
            32.0,
            3.0,
            False,
        ),
        ("SANGER", ReadChemistry.SANGER, 0.0005, 5e-5, 5e-5, 0.18, 1.8, 5, 0.05, 1.3, 24.0, 38.0, 24.0, 2.5, False),
    )

    alphabet: Alphabet = Alphabet.DNA
    chemistry: ReadChemistry = ReadChemistry.UNKNOWN
    sub_rate: float = 0.001
    ins_rate: float = 0.0
    del_rate: float = 0.0
    indel_extend: float = 0.25
    sub_spectrum: Types.Float32Array[int, int] = field(default_factory=lambda: np.empty((0, 0), dtype=np.float32))
    homopolymer_scale: Types.Float32Array = field(default_factory=lambda: np.ones(32, dtype=np.float32))
    pos_qual_mean: Types.Float32Array = field(default_factory=lambda: np.full(32, 30.0, dtype=np.float32))
    pos_qual_std: Types.Float32Array = field(default_factory=lambda: np.zeros(32, dtype=np.float32))
    phred_err_lut: Types.Float64Array = field(default_factory=lambda: Reads.PHRED_ERR_LUT)
    is_neutral: bool = False
    regime_transitions: Types.Float32Array[int, int] = field(default_factory=lambda: np.ones((1, 1), dtype=np.float32))
    regime_params: Types.Float32Array[int, int] = field(
        default_factory=lambda: np.array([[0.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    )

    @property
    def n_regimes(self) -> int:
        r"""Number of discrete Markov channel regimes $S \in [1, 4]$."""
        return int(self.regime_transitions.shape[0])

    @staticmethod
    def _uniform_spectrum(n_syms: int, *, ti_tv: float = 1.0, is_nuc4: bool = False) -> Types.Float32Array[int, int]:
        mat = np.ones((n_syms, n_syms), dtype=np.float64)
        np.fill_diagonal(mat, 0.0)
        if is_nuc4 and n_syms == 4 and ti_tv != 1.0:
            mat[(0, 2, 1, 3), (2, 0, 3, 1)] = float(ti_tv)
        row_sums = mat.sum(axis=1, keepdims=True)
        mat /= np.where(row_sums > 0.0, row_sums, 1.0)
        return Types.locked(mat.astype(np.float32))

    @staticmethod
    def _norm_ppf(p: float) -> float:
        target = min(max(float(p), 1e-12), 1.0 - 1e-12)
        lo, hi = -8.0, 8.0
        inv_sqrt2 = 0.7071067811865475
        for _ in range(54):
            mid = 0.5 * (lo + hi)
            if 0.5 * math.erfc(-mid * inv_sqrt2) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def __post_init__(self) -> None:
        k = len(self.alphabet)
        for name, val in (("sub_rate", self.sub_rate), ("ins_rate", self.ins_rate), ("del_rate", self.del_rate)):
            if not (math.isfinite(float(val)) and 0.0 <= float(val) <= 1.0):
                raise ValueError(f"ErrorModel.{name} must be finite and in [0.0, 1.0], got {val}.")
        if not (math.isfinite(float(self.indel_extend)) and 0.0 <= float(self.indel_extend) < 1.0):
            raise ValueError(f"ErrorModel.indel_extend must be finite and in [0.0, 1.0), got {self.indel_extend}.")

        if self.sub_spectrum.size == 0:
            object.__setattr__(self, "sub_spectrum", self._uniform_spectrum(k))
        elif self.sub_spectrum.shape != (k, k):
            raise ValueError(
                f"ErrorModel.sub_spectrum shape {self.sub_spectrum.shape} must match alphabet size ({k}, {k})."
            )
        elif (
            not bool(np.all(np.isfinite(self.sub_spectrum)))
            or bool(np.any(self.sub_spectrum < 0.0))
            or bool(np.any(np.diag(self.sub_spectrum) != 0.0))
            or not bool(np.allclose(self.sub_spectrum.sum(axis=1), 1.0, atol=1e-3))
        ):
            raise ValueError("ErrorModel.sub_spectrum must be finite, non-negative, zero-diagonal, and row-normalized.")

        if self.homopolymer_scale.shape != (self.HP_BINS,) or not bool(
            np.all(np.isfinite(self.homopolymer_scale)) and np.all(self.homopolymer_scale > 0.0)
        ):
            raise ValueError(f"ErrorModel.homopolymer_scale must be finite positive shape ({self.HP_BINS},).")
        if (
            self.pos_qual_mean.shape != (self.POS_BINS,)
            or self.pos_qual_std.shape != (self.POS_BINS,)
            or not bool(np.all(np.isfinite(self.pos_qual_mean)) and np.all(self.pos_qual_mean >= 0.0))
            or not bool(np.all(np.isfinite(self.pos_qual_std)) and np.all(self.pos_qual_std >= 0.0))
        ):
            raise ValueError(f"ErrorModel positional quality arrays must be finite non-negative ({self.POS_BINS},).")
        if self.phred_err_lut.shape != (256,) or not bool(
            np.all(np.isfinite(self.phred_err_lut))
            and np.all(self.phred_err_lut > 0.0)
            and np.all(self.phred_err_lut <= 1.0)
        ):
            raise ValueError("ErrorModel.phred_err_lut must have shape (256,) with finite entries in (0.0, 1.0].")
        s = int(self.regime_transitions.shape[0]) if self.regime_transitions.ndim == 2 else 0
        if (
            not (1 <= s <= self.MAX_REGIMES)
            or self.regime_transitions.shape != (s, s)
            or not bool(np.all(np.isfinite(self.regime_transitions)))
            or bool(np.any(self.regime_transitions < 0.0))
            or not bool(np.allclose(self.regime_transitions.sum(axis=1), 1.0, atol=1e-3))
        ):
            raise ValueError(
                f"ErrorModel.regime_transitions must be row-stochastic shape (S, S) with 1 <= S <= {self.MAX_REGIMES}."
            )
        if (
            self.regime_params.shape != (s, 4)
            or not bool(np.all(np.isfinite(self.regime_params)))
            or bool(np.any(self.regime_params[:, 1:] <= 0.0))
        ):
            raise ValueError(f"ErrorModel.regime_params must have finite shape ({s}, 4) with positive error scales.")

    @classmethod
    def from_rates(
        cls,
        *,
        alphabet: Alphabet = Alphabet.DNA,
        chemistry: ReadChemistry = ReadChemistry.UNKNOWN,
        sub_rate: float = 0.001,
        ins_rate: float = 1e-4,
        del_rate: float = 1e-4,
        indel_extend: float = 0.25,
        ti_tv: float = 2.0,
        hp_onset: int = 4,
        hp_alpha: float = 0.0,
        hp_power: float = 1.5,
        qual_5p: float = 35.0,
        qual_mid: float = 36.0,
        qual_3p: float = 28.0,
        qual_std: float = 2.5,
        phred_err_lut: Types.Float64Array | None = None,
        is_neutral: bool = False,
        regime_transitions: Types.Float32Array[int, int] | None = None,
        regime_params: Types.Float32Array[int, int] | None = None,
    ) -> Self:
        r"""Construct a parametric `ErrorModel` from scalar rates, homopolymer power-law, and 5'-to-3' Phred endpoints."""
        if not (math.isfinite(ti_tv) and ti_tv > 0.0):
            raise ValueError(f"ti_tv must be finite and > 0.0, got {ti_tv}.")
        if (
            hp_onset < 2
            or not (math.isfinite(hp_alpha) and hp_alpha >= 0.0)
            or not (math.isfinite(hp_power) and hp_power > 0.0)
        ):
            raise ValueError("Invalid homopolymer parameters (require hp_onset >= 2, hp_alpha >= 0, hp_power > 0).")

        spectrum = cls._uniform_spectrum(
            len(alphabet), ti_tv=float(ti_tv), is_nuc4=alphabet in (Alphabet.DNA, Alphabet.RNA)
        )
        h = np.arange(cls.HP_BINS, dtype=np.float64)
        hp = np.where(
            h >= int(hp_onset),
            1.0 + float(hp_alpha) * np.maximum(0.0, h - int(hp_onset) + 1.0) ** float(hp_power),
            1.0,
        ).astype(np.float32)

        x = np.linspace(0.0, 1.0, cls.POS_BINS)
        pos_mean = np.where(
            x < 0.15,
            qual_5p + (qual_mid - qual_5p) * (x / 0.15),
            np.where(x <= 0.65, qual_mid, qual_mid + (qual_3p - qual_mid) * ((x - 0.65) / 0.35) ** 2),
        ).astype(np.float32)

        return cls(
            alphabet=alphabet,
            chemistry=ReadChemistry(chemistry),
            sub_rate=float(sub_rate),
            ins_rate=float(ins_rate),
            del_rate=float(del_rate),
            indel_extend=float(indel_extend),
            sub_spectrum=spectrum,
            homopolymer_scale=hp,
            pos_qual_mean=pos_mean,
            pos_qual_std=np.full(cls.POS_BINS, np.float32(qual_std), dtype=np.float32),
            phred_err_lut=Reads.PHRED_ERR_LUT if phred_err_lut is None else phred_err_lut,
            is_neutral=bool(is_neutral),
            regime_transitions=np.ones((1, 1), dtype=np.float32) if regime_transitions is None else regime_transitions,
            regime_params=(
                np.array([[0.0, 1.0, 1.0, 1.0]], dtype=np.float32) if regime_params is None else regime_params
            ),
        )

    @staticmethod
    def _default_regimes(s: int) -> tuple[Types.Float32Array[int, int], Types.Float32Array[int, int]]:
        if s == 2:
            tr = np.array([[0.9988, 0.0012], [0.04, 0.96]], dtype=np.float32)
            pa = np.array([[0.25, 1.0, 1.0, 1.0], [-8.5, 1.0, 1.2, 1.2]], dtype=np.float32)
            return tr, pa
        if s == 3:
            tr = np.array(
                [[0.9980, 0.0018, 0.0002], [0.04, 0.959, 0.001], [0.08, 0.0, 0.92]],
                dtype=np.float32,
            )
            pa = np.array(
                [[0.35, 1.0, 1.0, 1.0], [-7.0, 1.0, 1.3, 1.3], [-13.0, 1.2, 6.0, 6.0]],
                dtype=np.float32,
            )
            return tr, pa
        if s == 4:
            tr = np.full((4, 4), 0.01, dtype=np.float32)
            np.fill_diagonal(tr, 0.97)
            pa = np.array(
                [
                    [0.5, 1.0, 1.0, 1.0],
                    [-5.0, 1.0, 1.2, 1.2],
                    [-10.0, 1.1, 2.5, 2.5],
                    [-15.0, 1.2, 6.0, 6.0],
                ],
                dtype=np.float32,
            )
            return tr, pa
        return np.ones((1, 1), dtype=np.float32), np.array([[0.0, 1.0, 1.0, 1.0]], dtype=np.float32)

    @classmethod
    def _init_singletons(cls) -> None:
        ordered: list[ErrorModel] = []
        long_regimes = {
            ReadChemistry.ONT: 3,
            ReadChemistry.PACBIO_CLR: 3,
            ReadChemistry.ONT_DUPLEX: 2,
            ReadChemistry.PACBIO_HIFI: 2,
        }
        for attr, chem, sub, ins, dele, ext, titv, hpo, hpa, hpp, q5, qm, q3, qs, neut in cls._CHEM_SPECS:
            tr, pa = cls._default_regimes(long_regimes.get(chem, 1))
            em = cls.from_rates(
                chemistry=chem,
                sub_rate=sub,
                ins_rate=ins,
                del_rate=dele,
                indel_extend=ext,
                ti_tv=titv,
                hp_onset=hpo,
                hp_alpha=hpa,
                hp_power=hpp,
                qual_5p=q5,
                qual_mid=qm,
                qual_3p=q3,
                qual_std=qs,
                is_neutral=neut,
                regime_transitions=tr,
                regime_params=pa,
            )
            setattr(cls, attr, em)
            ordered.append(em)
        cls._BY_CHEMISTRY = tuple(ordered)

    @classmethod
    def for_chemistry(cls, chemistry: ReadChemistry | int) -> ErrorModel:
        r"""Return the canonical singleton `ErrorModel` paired with `chemistry`."""
        return cls._BY_CHEMISTRY[int(ReadChemistry(chemistry))]

    @property
    def total_error_rate(self) -> float:
        r"""Combined per-base substitution, insertion, and deletion rate `sub_rate + ins_rate + del_rate`."""
        return float(self.sub_rate + self.ins_rate + self.del_rate)

    def expected_errors(self, reads: Reads) -> Types.Float32Array:
        r"""Compute per-read expected error counts $E_i = \sum_j \epsilon(Q_{i,j})$ using `self.phred_err_lut`."""
        return NativeReads.reads_qc_stats(
            reads.quals, reads.offsets, reads.lengths, self.phred_err_lut, want_means=False, want_ees=True
        )[1]

    def substitution_matrix(self, *, scale: float = 1.0, divergence: float = 0.0) -> SubstitutionMatrix:
        r"""Derive a log-odds [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] over `self.alphabet`.

        Combines sequencing substitution rate `self.sub_rate` with optional biological sequence
        `divergence` in [0.0, 0.75) into $S_{ab} = \operatorname{round}(\text{scale} \cdot \log_2(K P(b \mid a)))$.
        """
        sc, div = float(scale), float(divergence)
        if not (math.isfinite(sc) and sc > 0.0) or not (math.isfinite(div) and 0.0 <= div < 0.75):
            raise ValueError(
                f"Expected scale > 0 and divergence in [0.0, 0.75), got scale={scale}, divergence={divergence}."
            )
        k = len(self.alphabet)
        eff_sub = min(max(1.0 - (1.0 - self.sub_rate) * (1.0 - div), 1e-6), 0.75)
        probs = np.maximum(eff_sub * self.sub_spectrum.astype(np.float64), 1e-9)
        np.fill_diagonal(probs, max(1.0 - eff_sub, 1e-6))
        scores = np.clip(np.rint(sc * np.log2(float(k) * probs)), -127, 127).astype(np.int8)
        return SubstitutionMatrix(alphabet=self.alphabet, scores=scores, lambda_=math.log(2.0) / sc, k=0.41)

    def gap_penalties(self, *, scale: float = 1.0) -> tuple[int, int]:
        r"""Derive matched integer affine `(gap_open, gap_extend)` penalties on log-odds `scale` ($o + e \cdot \ell$)."""
        sc = float(scale)
        if not (math.isfinite(sc) and sc > 0.0):
            raise ValueError(f"scale must be finite and > 0.0, got {scale}.")
        r_ind = max(self.ins_rate + self.del_rate, 1e-9)
        ext = min(max(self.indel_extend, 1e-6), 0.999)
        gap_extend = max(1, round(-sc * math.log2(ext)))
        pen_1bp = max(gap_extend, round(-sc * math.log2(max(r_ind * (1.0 - ext), 1e-12))))
        return int(max(0, pen_1bp - gap_extend)), int(gap_extend)

    def kmer_survival(self, k: int) -> float:
        r"""Probability $(1 - \epsilon_{\mathrm{tot}})^k$ that a length-`k` seed escapes all sequencing errors."""
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        return float((1.0 - min(max(self.total_error_rate, 0.0), 1.0)) ** int(k))

    def min_seed_hits(self, read_length: int, seeder: SeederBase | int, *, recall: float = 0.99) -> int:
        r"""Compute a conservative `min_hits` threshold achieving target `recall` for Bloom or seed sieving."""
        rlen, rec = int(read_length), float(recall)
        if rlen < 1 or not (math.isfinite(rec) and 0.0 < rec < 1.0):
            raise ValueError(f"Expected read_length >= 1 and recall in (0, 1), got {read_length}, {recall}.")
        if isinstance(seeder, int):
            if seeder < 1:
                raise ValueError(f"k must be >= 1, got {seeder}.")
            k_eff, span_len, density = seeder, seeder, 1.0
        elif isinstance(seeder, MinimizerSeeder):
            k_eff, span_len, density = int(seeder.k), int(seeder.k) + int(seeder.w) - 1, 2.0 / (float(seeder.w) + 1.0)
        elif isinstance(seeder, SyncmerSeeder):
            k_eff, span_len, density = (
                int(seeder.k),
                int(seeder.k),
                1.0 / max(1.0, float(int(seeder.k) - int(seeder.s) + 1)),
            )
        elif isinstance(seeder, RandstrobeSeeder):
            k_eff = 2 * int(seeder.k)
            span_len = int(seeder.k) + int(seeder.w_max)
            density = 1.0 / max(1.0, float(int(seeder.k) - int(seeder.s) + 1))
        elif isinstance(seeder, SeederBase):
            k_eff, span_len, density = int(seeder.k), int(seeder.k), 1.0
        else:
            raise TypeError(f"seeder must be a SeederBase or int k, got {type(seeder).__name__}.")

        n_windows = max(0, rlen - span_len + 1)
        p_surv = self.kmer_survival(k_eff)
        mu = float(n_windows) * density * p_surv
        if n_windows == 0 or mu <= 1.0:
            return 1
        std = math.sqrt(max(max(1.0, float(k_eff) * density) * mu * max(1.0 - p_surv, 1e-9), 0.0))
        return max(1, int(math.floor(mu - self._norm_ppf(rec) * std)))

    @classmethod
    def from_alignments(
        cls,
        queries: Seqs[Any],
        targets: Seqs[Any],
        alignments: AlignedBase,
        *,
        base_model: ErrorModel | Literal["auto"] = "auto",
        alphabet: Alphabet = Alphabet.DNA,
        pair_ids: Types.Int32Array | Sequence[int] | None = None,
        weights: Types.Float32Array | Types.Float64Array | Sequence[float] | None = None,
        min_mapq: int = 20,
        min_baseq: int = 0,
        min_fident: float = 0.85,
        edge_trim: int = 0,
        default_qual: int = 30,
        mask_variants: bool = True,
        max_site_af: float = 0.25,
        min_site_depth: int = 5,
        prior_weight: float = 100.0,
        n_regimes: int | Literal["auto"] = "auto",
    ) -> Self:
        r"""Fit an empirical `ErrorModel` from CIGAR alignments with polymorphic-site masking and Bayesian prior smoothing."""
        pw = float(prior_weight)
        if not (0.0 <= float(min_fident) <= 1.0) or not (0.0 <= float(max_site_af) <= 1.0) or int(min_site_depth) < 1:
            raise ValueError("Invalid min_fident, max_site_af, or min_site_depth bounds.")
        if not math.isfinite(pw) or pw < 0.0:
            raise ValueError(f"prior_weight must be finite and >= 0.0, got {prior_weight}.")

        if isinstance(base_model, ErrorModel):
            prior_m, eff_alph = base_model, base_model.alphabet
        elif base_model == "auto":
            eff_alph = alphabet
            dom_chem = ReadChemistry.UNKNOWN
            if isinstance(queries, Reads) and len(queries) > 0:
                known = queries.chemistries[queries.chemistries > 0]
                if len(known) > 0:
                    dom_chem = ReadChemistry(int(np.argmax(np.bincount(known))))
                elif bool(np.any(queries.is_long_mask)):
                    dom_chem = ReadChemistry.ONT
            base_single = cls.for_chemistry(dom_chem)
            prior_m = (
                base_single
                if eff_alph == base_single.alphabet
                else cls.from_rates(
                    alphabet=eff_alph,
                    chemistry=dom_chem,
                    sub_rate=base_single.sub_rate,
                    ins_rate=base_single.ins_rate,
                    del_rate=base_single.del_rate,
                    indel_extend=base_single.indel_extend,
                    regime_transitions=base_single.regime_transitions,
                    regime_params=base_single.regime_params,
                )
            )
        else:
            raise TypeError(f"base_model must be an ErrorModel or 'auto', got {type(base_model).__name__}.")

        s_req = prior_m.n_regimes if n_regimes == "auto" else int(n_regimes)
        if not (1 <= s_req <= cls.MAX_REGIMES):
            raise ValueError(f"n_regimes must be 'auto' or in [1, {cls.MAX_REGIMES}], got {n_regimes!r}.")
        if prior_m.n_regimes == s_req:
            prior_tr, prior_pa = prior_m.regime_transitions, prior_m.regime_params
        else:
            prior_tr, prior_pa = cls._default_regimes(s_req)

        if len(targets) == 0 or len(alignments) == 0 or not alignments.has_cigars:
            return cls(
                alphabet=prior_m.alphabet,
                chemistry=prior_m.chemistry,
                sub_rate=prior_m.sub_rate,
                ins_rate=prior_m.ins_rate,
                del_rate=prior_m.del_rate,
                indel_extend=prior_m.indel_extend,
                sub_spectrum=prior_m.sub_spectrum,
                homopolymer_scale=prior_m.homopolymer_scale,
                pos_qual_mean=prior_m.pos_qual_mean,
                pos_qual_std=prior_m.pos_qual_std,
                phred_err_lut=prior_m.phred_err_lut,
                is_neutral=False,
                regime_transitions=prior_tr,
                regime_params=prior_pa,
            )

        (
            n_aligned,
            n_ins_ev,
            n_ins_bp,
            n_del_ev,
            n_del_bp,
            sub_counts,
            hp_exp,
            hp_ind,
            pos_cnt,
            pos_sum,
            pos_sq,
            phred_obs,
            phred_err,
            reg_ok,
            reg_tr_raw,
            reg_pa_raw,
        ) = NativeVariants.error_model_fit(
            queries,
            queries.quals if isinstance(queries, Reads) else None,
            targets,
            alignments,
            getattr(alignments, "pair_ids", None) if pair_ids is None else pair_ids,
            getattr(alignments, "mapq", None),
            getattr(alignments, "weights", None) if weights is None else weights,
            eff_alph,
            min_mapq=int(min_mapq),
            min_baseq=int(min_baseq),
            min_fident=float(min_fident),
            edge_trim=int(edge_trim),
            default_qual=int(default_qual),
            mask_variants=bool(mask_variants),
            max_site_af=float(max_site_af),
            min_site_depth=int(min_site_depth),
            n_regimes=s_req,
        )

        denom = max(float(n_aligned) + pw, 1e-12)
        obs_sub = sub_counts.copy()
        np.fill_diagonal(obs_sub, 0.0)
        fit_sub = float(np.clip((float(obs_sub.sum()) + pw * prior_m.sub_rate) / denom, 0.0, 0.75))
        fit_ins = float(np.clip((float(n_ins_ev) + pw * prior_m.ins_rate) / denom, 0.0, 0.5))
        fit_del = float(np.clip((float(n_del_ev) + pw * prior_m.del_rate) / denom, 0.0, 0.5))

        pw_ind = min(pw, 20.0)
        prior_bp = pw_ind / max(1.0 - prior_m.indel_extend, 1e-6)
        tot_ev, tot_bp = float(n_ins_ev + n_del_ev), float(n_ins_bp + n_del_bp)
        fit_ext = float(np.clip(((tot_bp - tot_ev) + (prior_bp - pw_ind)) / max(tot_bp + prior_bp, 1e-12), 0.0, 0.95))

        pw_row = max(pw * max(prior_m.sub_rate, 1e-4), 1.0)
        fit_spec = obs_sub + pw_row * prior_m.sub_spectrum.astype(np.float64)
        np.fill_diagonal(fit_spec, 0.0)
        row_sums = fit_spec.sum(axis=1, keepdims=True)
        fit_spec = np.where(row_sums > 0.0, fit_spec / np.where(row_sums > 0.0, row_sums, 1.0), prior_m.sub_spectrum)

        prior_ind_rate = max(prior_m.ins_rate + prior_m.del_rate, 1e-6)
        prior_rh = prior_ind_rate * prior_m.homopolymer_scale.astype(np.float64)
        rh = (hp_ind + pw * prior_rh) / np.maximum(hp_exp + pw, 1e-12)
        fit_hp = np.clip(rh / max(float(rh[1]), 1e-9), 0.1, 100.0).astype(np.float32)
        fit_hp[:2] = 1.0

        pw_q = min(pw, 20.0)
        pm = prior_m.pos_qual_mean.astype(np.float64)
        ps = prior_m.pos_qual_std.astype(np.float64)
        cnt_q = np.maximum(pos_cnt + pw_q, 1e-12)
        mean_q = (pos_sum + pw_q * pm) / cnt_q
        var_q = np.maximum(0.0, (pos_sq + pw_q * (pm * pm + ps * ps)) / cnt_q - mean_q * mean_q)
        fit_q_mean = np.clip(mean_q, 1.0, 93.0).astype(np.float32)
        fit_q_std = np.sqrt(var_q).astype(np.float32)

        n_q = len(phred_obs)
        fit_lut = prior_m.phred_err_lut.copy()
        p0 = prior_m.phred_err_lut[:n_q]
        fit_lut[:n_q] = np.clip((phred_err + pw * p0) / np.maximum(phred_obs + pw, 1e-12), 1e-12, 1.0)
        fit_lut[n_q:] = fit_lut[n_q - 1]

        if s_req > 1 and reg_ok:
            n_q_obs = float(pos_cnt.sum())
            w_obs = n_q_obs / max(n_q_obs + min(pw, 50.0) * 50.0, 1e-12)
            fit_tr = w_obs * reg_tr_raw[:s_req, :s_req] + (1.0 - w_obs) * prior_tr.astype(np.float64)
            fit_tr = np.maximum(fit_tr, 0.0)
            fit_tr /= np.maximum(fit_tr.sum(axis=1, keepdims=True), 1e-12)
            fit_pa = w_obs * reg_pa_raw[:s_req, :4] + (1.0 - w_obs) * prior_pa.astype(np.float64)
            fit_pa[:, 1:] = np.clip(fit_pa[:, 1:], 0.1, 20.0)
            out_tr, out_pa = fit_tr.astype(np.float32), fit_pa.astype(np.float32)
        else:
            out_tr, out_pa = prior_tr, prior_pa

        return cls(
            alphabet=eff_alph,
            chemistry=prior_m.chemistry,
            sub_rate=fit_sub,
            ins_rate=fit_ins,
            del_rate=fit_del,
            indel_extend=fit_ext,
            sub_spectrum=fit_spec.astype(np.float32),
            homopolymer_scale=fit_hp,
            pos_qual_mean=fit_q_mean,
            pos_qual_std=fit_q_std,
            phred_err_lut=fit_lut,
            is_neutral=False,
            regime_transitions=out_tr,
            regime_params=out_pa,
        )


ErrorModel._init_singletons()
