r"""Plan-7 Profile-HMM SoA containers (`HmmProfile`, `HmmProfiles`, `HmmHits`, `Domains`) and `HmmAligner` backed by vendored HMMER 3.4.

This module wraps vendored, Easel-free HMMER 3.4 striped SIMD kernels inside zero-copy
Structure-of-Arrays (SoA) containers: [`HmmProfile`][baclib.seq.align.hmm.HmmProfile] /
[`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] for Plan-7 profile libraries,
[`HmmHit`][baclib.seq.align.hmm.HmmHit] / [`HmmHits`][baclib.seq.align.hmm.HmmHits] for
per-domain search hits with envelope coordinates and null-2 corrections,
[`Domain`][baclib.seq.align.hmm.Domain] / [`Domains`][baclib.seq.align.hmm.Domains] for resolved
N-to-C protein domain architectures, and [`HmmAligner`][baclib.seq.align.hmm.HmmAligner] for
high-throughput Rayon-parallel multi-domain annotation.

In microbial genomics, Profile-HMMs are the gold standard for annotating bacterial proteomes
against Pfam, TIGRFAM, and NCBIFAM libraries, detecting remote catalytic domains (such as `PF00005`
ABC transporter ATPases or `K02847` transferases), resolving multi-domain modular architectures
(such as NRPS/PKS synthetases and two-component sensors), and enforcing curated gathering (`GA`),
trusted (`TC`), and noise (`NC`) bit-score cutoffs.

Plan-7 probabilistic model and HMMER3 statistics:
    A Plan-7 Profile-HMM of length $M$ models match ($M_k$), insert ($I_k$), and delete ($D_k$)
    states at each consensus column $k \in \{1, \dots, M\}$ with 7 transitions per column
    `[MM, IM, MI, DM, II, MD, DD]` (forbidding $I \to D$ and $D \to I$ transitions) surrounded by
    local/multihit flanking states ($N, B, E, J, C$). Candidate pairs traverse the HMMER3 SIMD
    acceleration cascade:

    1. **MSV** (Multi-Segment Ungapped Viterbi, striped `uint8` SIMD, threshold `f1`)
    2. **Bias composition filter** (`use_bias_filter`, discounting low-complexity bias)
    3. **Viterbi** (striped `int16` SIMD gapped DP, threshold `f2`)
    4. **Forward / Backward** (striped `float32` log-space DP, threshold `f3`) + **null-2** bias
       correction + stochastic domain envelope definition and maximum expected accuracy (MEA)
       alignment.

    The bias-corrected Forward log-odds bit score relative to the i.i.d. background model
    $\mathcal{N}_1$ (`AMINO_BG`) is:

    $$
    S_{\mathrm{bits}} = \frac{\ln P(x \mid \mathcal{H}) - \ln P(x \mid \mathcal{N}_1)}{\ln 2} - \Delta_{\mathrm{null2}}
    $$

    Whereas MSV and Viterbi scores follow Gumbel extreme-value tails ($\mu, \lambda$), Forward
    scores obey an exponential right tail $P(S \ge s) = \exp\!\bigl(-\lambda_{\mathrm{fwd}}(s - \tau_{\mathrm{fwd}})\bigr)$
    with universal slope $\lambda_{\mathrm{fwd}} \approx \ln 2$. Given effective database size $Z$
    (`db_size` or `len(targets)`) and the per-profile count $\mathrm{domZ}$ of sequences passing
    domain reporting, the sequence, independent domain, and conditional domain expect values are:

    $$
    E_{\mathrm{seq}} = Z \cdot P_{\mathrm{seq}}, \qquad
    E_{\mathrm{dom}} = Z \cdot P_{\mathrm{dom}}, \qquad
    c\text{-}E = \mathrm{domZ} \cdot P_{\mathrm{dom}}
    $$

References:
    - Eddy, S. R. (1998). Profile hidden Markov models. *Bioinformatics*, 14(9), 755-763.
    - Eddy, S. R. (2008). A probabilistic model of local sequence alignment that simplifies
      statistical significance estimation. *PLoS Computational Biology*, 4(5), e1000069.
    - Eddy, S. R. (2011). Accelerated Profile HMM Searches. *PLoS Computational Biology*, 7(10),
      e1002195.

Examples:
    Build a calibrated `BLOSUM62` Plan-7 Profile-HMM from a seed protein, search a small target
    proteome, and resolve N-to-C domain architectures:

    ```python
    from baclib.seq.align.hmm import HmmAligner, HmmProfiles
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.models import Seqs

    dom = b"MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
    flank = Seqs.random(Alphabet.AMINO, n_seqs=1, length=35, rng=11)[0].seq.tobytes()
    targets = Seqs.concat([
        Seqs.from_parts([b"exact", b"flanked"], [dom, flank + dom + flank]),
        Seqs.random(Alphabet.AMINO, n_seqs=4, length=140, rng=23),
    ])

    hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"PF_demo"], [dom]))
    hits = HmmAligner(max_evalue=1e-4, emit_cigar=True).search(hmms, targets)
    assert set(hits.target_indices.tolist()) == {0, 1}
    assert float(hits[0].c_evalue) <= float(hits[0].evalue)
    domains = hits.to_domains(len(targets))
    assert len(domains[0]) == 1 and len(domains[1]) == 1
    ```
"""

import math
from collections.abc import Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib._native.hmm import HmmerBankHandle, NativeHmm
from baclib.interval import Interval, Intervals
from baclib.pipeline import Tool
from baclib.seq.align.anchors import Anchors
from baclib.seq.align.cigar import Cigar, Cigars
from baclib.seq.align.pairwise import PairwiseAlignments
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs, Profiles
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


class HmmCutoff(IntEnum):
    r"""Standard HMMER3 bit-score threshold tiers stored in `HmmProfiles.stats`.

    Selects no profile-specific bit-score floor (`NONE = 0`), Pfam gathering threshold (`GA = 1`,
    columns `2:4`), trusted cutoff (`TC = 2`, columns `4:6`), or noise cutoff (`NC = 3`, columns
    `6:8`).
    """

    NONE = 0
    GA = 1
    TC = 2
    NC = 3

    @classmethod
    def resolve(cls, value: HmmCutoff | str) -> HmmCutoff:
        r"""Normalize an `HmmCutoff` or case-insensitive cutoff string into an `HmmCutoff`.

        Args:
            value: `HmmCutoff` member or string (`'none'`, `''`, `'ga'`/`'gathering'`,
                `'tc'`/`'trusted'`, or `'nc'`/`'noise'`).

        Returns:
            Resolved `HmmCutoff` enum member.

        Raises:
            ValueError: If `value` is not a recognized cutoff tier.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            match value.strip().lower():
                case "none" | "":
                    return cls.NONE
                case "ga" | "gathering":
                    return cls.GA
                case "tc" | "trusted":
                    return cls.TC
                case "nc" | "noise":
                    return cls.NC
        raise ValueError(f"Unsupported HMM cutoff tier {value!r}; expected 'none', 'ga', 'tc', or 'nc'.")


# 1. Plan7 Profile-HMM Containers (`HmmProfile`, `HmmProfiles`) --------------------------------------------------------
class HmmProfile(View["HmmProfiles"]):
    r"""Immutable zero-copy cursor over a single Plan-7 Profile-HMM of length $M$.

    Backed by a parent [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch, exposing scalar
    identifiers (`id`, `accession`), entry/composition vectors (`entry_insert_emissions`,
    `entry_transitions`, `compo`, `stats`), and zero-copy `(M, 20)` / `(M, 7)` emission and
    transition matrix views.
    """

    __slots__ = ()
    _batch: HmmProfiles
    _view_fields: ClassVar[tuple[str, ...]] = (
        "id",
        "accession",
        "match_emissions",
        "insert_emissions",
        "transitions",
        "entry_insert_emissions",
        "entry_transitions",
        "compo",
        "stats",
    )
    id: Column[bytes] = Column("ids", bytes)
    accession: Column[bytes] = Column("accessions", bytes)
    entry_insert_emissions: Column[Types.Float32Array] = Column("entry_insert_emissions")
    entry_transitions: Column[Types.Float32Array] = Column("entry_transitions")
    compo: Column[Types.Float32Array] = Column("compo")
    stats: Column[Types.Float32Array] = Column("stats")

    def __init__(
        self,
        id: bytes,
        match_emissions: Types.Float32Array[int, int] | Sequence[Sequence[float]],
        transitions: Types.Float32Array[int, int] | Sequence[Sequence[float]] | None = None,
        *,
        accession: bytes = b"",
        insert_emissions: Types.Float32Array[int, int] | Sequence[Sequence[float]] | None = None,
        entry_insert_emissions: Types.Float32Array | Sequence[float] | None = None,
        entry_transitions: Types.Float32Array | Sequence[float] | None = None,
        compo: Types.Float32Array | Sequence[float] | None = None,
        fwd_lambda: float = 0.6931472,
        fwd_tau: float = -3.5,
        msv_mu: float = np.nan,
        msv_lambda: float = np.nan,
        vit_mu: float = np.nan,
        vit_lambda: float = np.nan,
        gathering: tuple[float, float] | None = None,
        trusted: tuple[float, float] | None = None,
        noise: tuple[float, float] | None = None,
    ) -> None:
        me = np.ascontiguousarray(match_emissions, dtype=np.float32)
        if me.ndim != 2 or me.shape[1] != 20:
            raise ValueError(f"match_emissions must have shape (M, 20), got {me.shape}.")
        m = len(me)
        ie = (
            np.tile(HmmProfiles.AMINO_BG, (m, 1))
            if insert_emissions is None
            else np.ascontiguousarray(insert_emissions, dtype=np.float32)
        )
        if ie.shape != (m, 20):
            raise ValueError(f"insert_emissions must have shape ({m}, 20), got {ie.shape}.")
        tr = (
            np.tile(HmmProfiles.DEFAULT_COL_TRANS, (m, 1))
            if transitions is None
            else np.ascontiguousarray(transitions, dtype=np.float32)
        )
        if tr.shape != (m, 7):
            raise ValueError(f"transitions must have shape ({m}, 7), got {tr.shape}.")
        if m > 0 and transitions is None:
            tr[-1] = HmmProfiles.DEFAULT_END_TRANS
        eie = (
            HmmProfiles.AMINO_BG.reshape(1, 20).copy()
            if entry_insert_emissions is None
            else np.ascontiguousarray(entry_insert_emissions, dtype=np.float32).reshape(1, 20)
        )
        et = (
            HmmProfiles.DEFAULT_ENTRY_TRANS.reshape(1, 7).copy()
            if entry_transitions is None
            else np.ascontiguousarray(entry_transitions, dtype=np.float32).reshape(1, 7)
        )
        cp = (
            np.full((1, 20), np.nan, dtype=np.float32)
            if compo is None
            else np.ascontiguousarray(compo, dtype=np.float32).reshape(1, 20)
        )
        ga_s, ga_d = (np.nan, np.nan) if gathering is None else (float(gathering[0]), float(gathering[1]))
        tc_s, tc_d = (np.nan, np.nan) if trusted is None else (float(trusted[0]), float(trusted[1]))
        nc_s, nc_d = (np.nan, np.nan) if noise is None else (float(noise[0]), float(noise[1]))
        vals = (fwd_lambda, fwd_tau, ga_s, ga_d, tc_s, tc_d, nc_s, nc_d, msv_mu, msv_lambda, vit_mu, vit_lambda)
        st = np.array([[float(v) for v in vals]], dtype=np.float32)
        raw_id, raw_acc = bytes(id), bytes(accession)
        ids_a = np.array([raw_id], dtype=f"|S{max(len(raw_id), 1)}")
        acc_a = np.array([raw_acc], dtype=f"|S{max(len(raw_acc), 1)}")
        o0, l0 = np.array([0], dtype=np.int32), np.array([m], dtype=np.int32)
        self._bind_batch(HmmProfiles(ids_a, acc_a, me, tr, et, st, o0, l0, ie, eie, cp), 0)

    @property
    def match_emissions(self) -> Types.Float32Array[int, int]:
        r"""Zero-copy `(M, 20)` match-state amino acid emission probability matrix."""
        off = int(self._batch.offsets[self._index])
        return self._batch.match_emissions[off : off + int(self._batch.lengths[self._index])]

    @property
    def insert_emissions(self) -> Types.Float32Array[int, int]:
        r"""Zero-copy `(M, 20)` insert-state amino acid emission probability matrix."""
        off = int(self._batch.offsets[self._index])
        return self._batch.insert_emissions[off : off + int(self._batch.lengths[self._index])]

    @property
    def transitions(self) -> Types.Float32Array[int, int]:
        r"""Zero-copy `(M, 7)` Plan7 state transition probabilities `[MM, IM, MI, DM, II, MD, DD]`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.transitions[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Consensus model length $M$ (number of match states)."""
        return int(self._batch.lengths[self._index])


class HmmProfiles(RaggedBatch[HmmProfile]):
    r"""Ragged Structure-of-Arrays (SoA) batch of Plan-7 Profile-HMMs (HMMER 3.4 compatible).

    Packs match emissions (`(L, 20)`), insert emissions (`(L, 20)`), and 7-way Plan-7 state
    transitions (`(L, 7)` ordered as `[MM, IM, MI, DM, II, MD, DD]`) across all models into
    contiguous `float32` tapes indexed by `offsets` and `lengths`. Lazily compiles and caches a
    native striped SIMD `HmmerBankHandle` on first alignment so repeated searches against the same
    profile bank incur zero model-conversion overhead.

    Each row of `stats` stores 12 `float32` HMMER3 statistical and threshold columns:
    `[0: fwd_lambda, 1: fwd_tau, 2: ga_seq, 3: ga_dom, 4: tc_seq, 5: tc_dom, 6: nc_seq, 7: nc_dom,
    8: msv_mu, 9: msv_lambda, 10: vit_mu, 11: vit_lambda]`. Legacy 8-column `stats` inputs are
    automatically padded with `NaN` in columns `8..11` and calibrated on demand.

    Attributes:
        AMINO_BG: Default HMMER3 20-amino-acid background distribution $\mathcal{N}_1$ ordered by
            `Alphabet.AMINO.symbols` (`ACDEFGHIKLMNPQRSTVWY`).
        DEFAULT_ENTRY_TRANS: Default 7-element Plan-7 entry-node ($M_0 / I_0$) transition vector
            `[MM, IM, MI, DM, II, MD, DD]`.
        DEFAULT_COL_TRANS: Default 7-element internal column transition vector.
        DEFAULT_END_TRANS: Default 7-element terminal column ($M_M$) transition vector.
        ids: 1D fixed-width `bytes` array of model `NAME` identifiers.
        accessions: 1D fixed-width `bytes` array of model `ACC` accessions (e.g., `b"PF00005.31"`).
        match_emissions: Flat `(total_M, 20)` `float32` match-state emission probabilities.
        transitions: Flat `(total_M, 7)` `float32` Plan-7 column transition probabilities
            `[MM, IM, MI, DM, II, MD, DD]`.
        entry_transitions: `(N, 7)` `float32` node-0 entry transition probabilities per model.
        stats: `(N, 12)` `float32` calibration (`MSV`, `VITERBI`, `FORWARD`) and cutoff
            (`GA`, `TC`, `NC`) parameters per model.
        offsets: 1D `int32` starting row offset of each model inside `match_emissions`,
            `insert_emissions`, and `transitions`.
        lengths: 1D `int32` consensus model length $M$ per profile.
        insert_emissions: Flat `(total_M, 20)` `float32` insert-state emission probabilities.
        entry_insert_emissions: `(N, 20)` `float32` node-0 insert emission probabilities per model.
        compo: `(N, 20)` `float32` average match-state emission composition (`COMPO`) used by the
            HMMER3 bias filter (`NaN` until calibrated).

    Examples:
        Build a calibrated `HmmProfiles` batch from a protein sequence and extract its consensus:

        ```python
        from baclib.seq.align.hmm import HmmProfiles
        from baclib.seq.models import Seqs

        seed = Seqs.from_parts([b"recA_core"], [b"AIDENKQKALAAALGQIEKQFGKGSIMRLGEDRSMDVETISTGSLSLDIALGAGGLPMGR"])
        hmms = HmmProfiles.from_seqs(seed)
        assert len(hmms) == 1
        assert hmms.stats.shape == (1, 12)
        assert len(hmms.consensus()[0]) == len(seed[0])
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("match_emissions", "insert_emissions", "transitions")

    AMINO_BG: ClassVar[Types.Float32Array] = Types._locked(
        np.fromstring(
            "0.0787945 0.0151600 0.0535222 0.0668298 0.0397062 0.0695071 0.0229198 0.0590092 0.0594422 0.0963728 "
            "0.0237718 0.0414386 0.0482904 0.0395639 0.0540978 0.0683364 0.0540687 0.0673417 0.0114135 0.0304133",
            dtype=np.float32,
            sep=" ",
        )
    )
    DEFAULT_ENTRY_TRANS: ClassVar[Types.Float32Array] = Types._locked(
        np.array([0.96, 0.60, 0.02, 1.0, 0.40, 0.02, 0.0], dtype=np.float32)
    )
    DEFAULT_COL_TRANS: ClassVar[Types.Float32Array] = Types._locked(
        np.array([0.96, 0.60, 0.02, 0.60, 0.40, 0.02, 0.40], dtype=np.float32)
    )
    DEFAULT_END_TRANS: ClassVar[Types.Float32Array] = Types._locked(
        np.array([0.98, 0.60, 0.02, 1.0, 0.40, 0.0, 0.0], dtype=np.float32)
    )

    ids: Types.BytesArray
    accessions: Types.BytesArray
    match_emissions: Types.Float32Array[int, int]
    transitions: Types.Float32Array[int, int]
    entry_transitions: Types.Float32Array[int, int]
    stats: Types.Float32Array[int, int]
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    insert_emissions: Types.Float32Array[int, int] = field(default_factory=lambda: np.empty((0, 20), dtype=np.float32))
    entry_insert_emissions: Types.Float32Array[int, int] = field(
        default_factory=lambda: np.empty((0, 20), dtype=np.float32)
    )
    compo: Types.Float32Array[int, int] = field(default_factory=lambda: np.empty((0, 20), dtype=np.float32))
    _bank_cache: list[HmmerBankHandle] = field(default_factory=list, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        n = len(self.offsets)
        me = self.match_emissions
        tr = self.transitions
        if me.size == 0 and me.shape != (0, 20):
            me = np.empty((0, 20), dtype=np.float32)
            object.__setattr__(self, "match_emissions", me)
        if tr.size == 0 and tr.shape != (0, 7):
            tr = np.empty((0, 7), dtype=np.float32)
            object.__setattr__(self, "transitions", tr)
        tot = len(me)
        if me.shape[1] != 20 or tr.shape != (tot, 7):
            raise ValueError(f"Expected match_emissions (L, 20) and transitions (L, 7), got {me.shape} and {tr.shape}.")

        ie = self.insert_emissions
        if ie.size == 0 and (tot > 0 or ie.shape != (0, 20)):
            ie = np.empty((0, 20), dtype=np.float32) if tot == 0 else np.tile(self.AMINO_BG, (tot, 1))
            object.__setattr__(self, "insert_emissions", ie)
        if ie.shape != (tot, 20):
            raise ValueError(f"Expected insert_emissions ({tot}, 20), got {ie.shape}.")

        et = self.entry_transitions
        if et.size == 0 and n == 0:
            if et.shape != (0, 7):
                object.__setattr__(self, "entry_transitions", np.empty((0, 7), dtype=np.float32))
        elif et.shape != (n, 7):
            object.__setattr__(self, "entry_transitions", et.reshape(n, 7))

        eie = self.entry_insert_emissions
        if eie.size == 0:
            if n > 0 or eie.shape != (0, 20):
                object.__setattr__(
                    self,
                    "entry_insert_emissions",
                    np.empty((0, 20), dtype=np.float32) if n == 0 else np.tile(self.AMINO_BG, (n, 1)),
                )
        elif eie.shape != (n, 20):
            object.__setattr__(self, "entry_insert_emissions", eie.reshape(n, 20))

        cp = self.compo
        if cp.size == 0:
            if n > 0 or cp.shape != (0, 20):
                object.__setattr__(
                    self,
                    "compo",
                    np.empty((0, 20), dtype=np.float32) if n == 0 else np.full((n, 20), np.nan, dtype=np.float32),
                )
        elif cp.shape != (n, 20):
            object.__setattr__(self, "compo", cp.reshape(n, 20))

        st_raw = self.stats
        if st_raw.size == 0 and n == 0:
            if st_raw.shape != (0, 12):
                object.__setattr__(self, "stats", np.empty((0, 12), dtype=np.float32))
        elif st_raw.shape == (n, 8) or (n > 0 and st_raw.size == n * 8 and st_raw.size != n * 12):
            st = np.full((n, 12), np.nan, dtype=np.float32)
            st[:, :8] = st_raw.reshape(n, 8)
            object.__setattr__(self, "stats", st)
        elif st_raw.shape != (n, 12):
            object.__setattr__(self, "stats", st_raw.reshape(n, 12))

        if len(self.accessions) == 0 and n > 0:
            object.__setattr__(self, "accessions", np.zeros(n, dtype="|S1"))

    @classmethod
    def empty(cls) -> Self:
        r"""Construct an empty `HmmProfiles` batch with valid 20-column and 12-column shapes.

        Returns:
            Zero-length [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch.
        """
        zi, zb = np.empty(0, dtype=np.int32), np.empty(0, dtype="|S1")
        e20, e7 = np.empty((0, 20), dtype=np.float32), np.empty((0, 7), dtype=np.float32)
        return cls(
            zb,
            zb.copy(),
            e20,
            e7,
            e7.copy(),
            np.empty((0, 12), dtype=np.float32),
            zi,
            zi.copy(),
            e20.copy(),
            e20.copy(),
            e20.copy(),
        )

    def _needs_calibration(self) -> bool:
        if len(self) == 0:
            return False
        st = self.stats
        return bool(
            np.any(~np.isfinite(self.compo[:, 0]))
            or np.any(self.compo[:, 0] < 0.0)
            or np.any(~np.isfinite(st[:, [0, 1, 8, 9, 10, 11]]))
            or np.any(st[:, [0, 9, 11]] <= 0.0)
        )

    def calibrated(self, *, seed: int = 42) -> Self:
        r"""Return an `HmmProfiles` batch with missing `COMPO` and E-value parameters calibrated.

        Runs vendored HMMER 3.4 Monte-Carlo simulation on any model missing finite `compo` or
        `MSV`/`VITERBI`/`FORWARD` extreme-value tail parameters in `stats`, returning `self`
        unchanged in $O(N)$ if all models are already calibrated.

        Args:
            seed: Deterministic PRNG seed passed to HMMER 3.4 calibration simulations.

        Returns:
            Calibrated [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch with finite `compo`
            and `stats` calibration columns (`[0, 1, 8, 9, 10, 11]`).

        Raises:
            RuntimeError: If native HMMER 3.4 profile calibration fails.
        """
        if not self._needs_calibration():
            return self
        cp = self.compo.copy()
        st = self.stats.copy()
        if not NativeHmm.hmm_calibrate(self, cp, st, seed=seed):
            raise RuntimeError("HMMER 3.4 profile calibration failed.")
        return self.replace(compo=cp, stats=st)

    def _get_bank(self, *, seed: int = 42) -> HmmerBankHandle:
        if self._bank_cache:
            return self._bank_cache[0]
        handle = NativeHmm.hmm_bank_build(self, seed=seed)
        if len(self) > 0 and not handle.ptr:
            raise RuntimeError("Failed to build striped SIMD HMMER 3.4 profile bank.")
        self._bank_cache.append(handle)
        return handle

    @classmethod
    def from_p7hmm(cls, data: bytes | bytearray | memoryview | str) -> Self:
        r"""Parse one or more HMMER3 ASCII `.hmm` models into an [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch.

        Losslessly parses `NAME`, `ACC`, `COMPO`, `GA`/`TC`/`NC` cutoffs, `STATS LOCAL` (`MSV`,
        `VITERBI`, `FORWARD`), match/insert emissions, and Plan-7 transitions from concatenated
        HMMER3 text buffers (such as Pfam-A libraries). Runs in parallel in $O(\text{bytes})$ time.

        Args:
            data: Raw HMMER3 ASCII `.hmm` bytes buffer or string containing one or more `//`-
                delimited protein models (`ALPH amino`).

        Returns:
            Parsed [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch.

        Raises:
            ValueError: If the buffer is syntactically invalid, truncated, or contains non-amino
                (DNA/RNA) models.

        Examples:
            Round-trip an `HmmProfiles` batch through HMMER3 ASCII `.hmm` serialization:

            ```python
            from baclib.io.hmm import HmmWriter
            from baclib.seq.align.hmm import HmmProfiles
            from baclib.seq.models import Seqs

            hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"PF_test"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEP"]))
            parsed = HmmProfiles.from_p7hmm(HmmWriter.to_bytes(hmms))
            assert len(parsed) == 1 and parsed[0].id == b"PF_test"
            ```
        """
        raw = data.encode("ascii") if isinstance(data, str) else data
        ok, fields = NativeHmm.hmm_parse_p7hmm(raw)
        if not ok:
            raise ValueError("Invalid, truncated, or non-amino HMMER3 .hmm data.")
        return cls(*fields)

    @classmethod
    def from_seqs(cls, seqs: Seqs[Any]) -> Self:
        r"""Construct calibrated single-sequence `BLOSUM62` Plan-7 Profile-HMMs for protein `seqs`.

        Mirrors `phmmer` single-sequence model construction inside vendored HMMER 3.4, populating
        match/insert emissions, Plan-7 transitions, `compo`, and full `MSV`/`VITERBI`/`FORWARD`
        statistical calibrations in parallel.

        Args:
            seqs: Protein [`Seqs`][baclib.seq.models.Seqs] batch over `Alphabet.AMINO`.

        Returns:
            Calibrated [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch with one model per
            input sequence.

        Raises:
            ValueError: If native HMMER 3.4 single-sequence model construction fails.

        Examples:
            Build calibrated single-sequence Profile-HMMs for two bacterial proteins:

            ```python
            import numpy as np
            from baclib.seq.align.hmm import HmmProfiles
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts([b"dnaA", b"recA"], [b"MKVLWAALLVTFLAGCQAKV", b"AIDENKQKALAAALGQIEKQ"])
            hmms = HmmProfiles.from_seqs(seqs)
            assert len(hmms) == 2
            assert bool(np.all(np.isfinite(hmms.compo)))
            ```
        """
        if len(seqs) == 0:
            return cls.empty()
        ok, fields = NativeHmm.hmm_from_seqs(seqs)
        if not ok:
            raise ValueError("Failed to construct BLOSUM62 Plan7 HMM profiles from sequences.")
        return cls(*fields)

    @classmethod
    def from_profiles(
        cls,
        profiles: Motifs[Any],
        *,
        p_open_ins: float = 0.02,
        p_extend_ins: float = 0.40,
        p_open_del: float = 0.01,
        p_extend_del: float = 0.40,
        fwd_lambda: float = math.log(2.0),
        fwd_tau: float = -3.5,
    ) -> Self:
        r"""Convert `Alphabet.AMINO` [`Motifs`][baclib.seq.motifs.Motifs] or [`Profiles`][baclib.seq.motifs.Profiles] into Plan-7 `HmmProfiles`.

        Copies column probabilities into `match_emissions`. When `profiles` is a `Profiles` batch
        carrying position-specific gap-open costs (`gap_open_ins`, `gap_open_del`), converts them
        into per-column transition probabilities $p_{M \to I} = \exp(-\lambda\, g_{\text{ins}})$
        and $p_{M \to D} = \exp(-\lambda\, g_{\text{del}})$ clamped to $[10^{-4}, 0.45]$;
        otherwise applies uniform transition probabilities. Call
        [`calibrated`][baclib.seq.align.hmm.HmmProfiles.calibrated] (or pass directly to
        [`HmmAligner`][baclib.seq.align.hmm.HmmAligner]) to compute `MSV`/`VITERBI`/`COMPO`
        statistics.

        Args:
            profiles: Amino-acid [`Motifs`][baclib.seq.motifs.Motifs] or
                [`Profiles`][baclib.seq.motifs.Profiles] batch (must match `Alphabet.AMINO`).
            p_open_ins: Uniform match-to-insert probability $P(M_k \to I_k)$ when `profiles` lacks
                per-column gap-open penalties.
            p_extend_ins: Insert-to-insert extension probability $P(I_k \to I_k)$.
            p_open_del: Uniform match-to-delete probability $P(M_k \to D_{k+1})$ when `profiles`
                lacks per-column gap-open penalties.
            p_extend_del: Delete-to-delete extension probability $P(D_k \to D_{k+1})$.
            fwd_lambda: Initial Forward exponential tail slope $\lambda_{\mathrm{fwd}}$.
            fwd_tau: Initial Forward exponential tail location $\tau_{\mathrm{fwd}}$.

        Returns:
            Uncalibrated Plan-7 [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch.

        Raises:
            ValueError: If `profiles.symbols` does not equal `Alphabet.AMINO.symbols`.
        """
        n = len(profiles)
        if n == 0:
            return cls.empty()
        if not np.array_equal(profiles.symbols, Alphabet.AMINO.symbols):
            raise ValueError("HmmProfiles.from_profiles requires Alphabet.AMINO (20 canonical amino acids).")
        s, e = profiles.active_bounds
        norm_offs = cls.lengths_to_offsets(profiles.lengths)
        tot = e - s
        me = np.ascontiguousarray(profiles.probs[s:e], dtype=np.float32)

        tr = np.empty((tot, 7), dtype=np.float32)
        if isinstance(profiles, Profiles) and len(profiles.gap_open_del) >= e and len(profiles.gap_open_ins) >= e:
            lam = max(profiles.lambda_, 1e-3)
            p_mi = np.clip(np.exp(-profiles.gap_open_ins[s:e].astype(np.float64) * lam), 1e-4, 0.45).astype(np.float32)
            p_md = np.clip(np.exp(-profiles.gap_open_del[s:e].astype(np.float64) * lam), 1e-4, 0.45).astype(np.float32)
        else:
            p_mi = np.full(tot, float(p_open_ins), dtype=np.float32)
            p_md = np.full(tot, float(p_open_del), dtype=np.float32)
        p_mm = np.maximum(1.0 - p_mi - p_md, 1e-4)
        tr[:, 0] = p_mm
        tr[:, 1] = np.float32(1.0 - p_extend_ins)
        tr[:, 2] = p_mi
        tr[:, 3] = np.float32(1.0 - p_extend_del)
        tr[:, 4] = np.float32(p_extend_ins)
        tr[:, 5] = p_md
        tr[:, 6] = np.float32(p_extend_del)
        lengths = profiles.lengths
        nz = lengths > 0
        if bool(np.any(nz)):
            tr[norm_offs[nz] + lengths[nz] - 1] = cls.DEFAULT_END_TRANS

        et = np.tile(cls.DEFAULT_ENTRY_TRANS, (n, 1))
        st = np.full((n, 12), np.nan, dtype=np.float32)
        st[:, 0] = np.float32(fwd_lambda)
        st[:, 1] = np.float32(fwd_tau)
        return cls(
            ids=profiles.ids.copy(),
            accessions=np.zeros(n, dtype="|S1"),
            match_emissions=me,
            transitions=tr,
            entry_transitions=et,
            stats=st,
            offsets=norm_offs,
            lengths=profiles.lengths.copy(),
        )

    def to_profiles(self, *, gap_open: int = 11) -> Profiles:
        r"""Project match-state emissions into a [`Profiles`][baclib.seq.motifs.Profiles] batch for fast k-mer seeding.

        Converts each model's `(M, 20)` `match_emissions` against `AMINO_BG` into a `Profiles`
        batch suitable for [`ProfileSeeder`][baclib.seq.kmers.seeds.ProfileSeeder] prefiltering or
        [`ProfileAligner`][baclib.seq.align.profile.ProfileAligner].

        Args:
            gap_open: Default affine gap opening cost stored on the resulting `Profiles`.

        Returns:
            Amino-acid [`Profiles`][baclib.seq.motifs.Profiles] batch with one profile per HMM.
        """
        if len(self) == 0:
            return Profiles.empty(alphabet=Alphabet.AMINO)
        s, e = self.active_bounds
        norm_offs = self.lengths_to_offsets(self.lengths)
        motifs = Motifs.from_probs(
            self.ids,
            self.match_emissions[s:e],
            offsets=norm_offs,
            lengths=self.lengths,
            alphabet=Alphabet.AMINO,
            background=self.AMINO_BG,
        )
        return Profiles.from_motifs(motifs, gap_open=gap_open, matrix=SubstitutionMatrix.BLOSUM62)

    def consensus(self) -> Seqs:
        r"""Materialize maximum-emission consensus protein sequences as a [`Seqs`][baclib.seq.models.Seqs] batch.

        Selects $\arg\max_a P(a \mid M_k)$ at every consensus column $k$.

        Returns:
            Protein [`Seqs`][baclib.seq.models.Seqs] batch sharing `self.ids` and `self.lengths`.
        """
        if len(self) == 0:
            return Seqs.empty()
        s, e = self.active_bounds
        norm_offs = self.lengths_to_offsets(self.lengths)
        if s >= e:
            return Seqs(ids=self.ids, seqs=Types.EMPTY_U8, offsets=norm_offs, lengths=self.lengths)
        best = np.argmax(self.match_emissions[s:e], axis=1)
        return Seqs(
            ids=self.ids,
            seqs=np.ascontiguousarray(Alphabet.AMINO.symbols[best], dtype=np.uint8),
            offsets=norm_offs,
            lengths=self.lengths,
        )


# 2. Plan7 Domain Hit Containers (`HmmHit`, `HmmHits`) -----------------------------------------------------------------
class HmmHit(View["HmmHits"]):
    r"""Immutable zero-copy cursor over a single HMMER 3.4 Plan-7 Profile-HMM domain hit.

    Backed by a parent [`HmmHits`][baclib.seq.align.hmm.HmmHits] batch, exposing domain and
    whole-sequence bit scores (`bit_score`, `seq_bit_score`, `null2_bits`), significance statistics
    (`pvalue`, `evalue`, `seq_evalue`, `c_evalue`, `mean_posterior`), aligned and envelope
    intervals (`query_interval`, `target_interval`, `envelope_interval`), and optional
    [`Cigar`][baclib.seq.align.cigar.Cigar].
    """

    __slots__ = ()
    _batch: HmmHits
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    bit_score: Column[float] = Column("bit_scores", float)
    null2_bits: Column[float] = Column("null2_bits", float)
    seq_bit_score: Column[float] = Column("seq_bit_scores", float)
    pvalue: Column[float] = Column("pvalues", float)
    evalue: Column[float] = Column("evalues", float)
    seq_evalue: Column[float] = Column("seq_evalues", float)
    c_evalue: Column[float] = Column("c_evalues", float)
    mean_posterior: Column[float] = Column("mean_posteriors", float)
    query_interval: Column[Interval] = Column("query_intervals")
    target_interval: Column[Interval] = Column("target_intervals")
    envelope_interval: Column[Interval] = Column("envelope_intervals")
    cigar: Column[Cigar] = Column("cigars")

    def __init__(
        self,
        query_index: int,
        target_index: int,
        bit_score: float,
        pvalue: float,
        evalue: float,
        query_interval: Interval,
        target_interval: Interval,
        *,
        envelope_interval: Interval | None = None,
        null2_bits: float = 0.0,
        seq_bit_score: float | None = None,
        seq_evalue: float | None = None,
        c_evalue: float | None = None,
        mean_posterior: float = 1.0,
        cigar: Cigar | None = None,
    ) -> None:
        env_iv = target_interval if envelope_interval is None else envelope_interval
        self._bind_row(
            query_indices=query_index,
            target_indices=target_index,
            bit_scores=bit_score,
            null2_bits=null2_bits,
            pvalues=pvalue,
            evalues=evalue,
            mean_posteriors=mean_posterior,
            scores=round(bit_score * 2.0),
            matches=0,
            mismatches=0,
            gaps=0,
            query_intervals=query_interval.to_batch(),
            target_intervals=target_interval.to_batch(),
            cigars=Cigars.unannotated(1) if cigar is None else cigar.to_batch(),
            envelope_intervals=env_iv.to_batch(),
            seq_bit_scores=bit_score if seq_bit_score is None else seq_bit_score,
            seq_evalues=evalue if seq_evalue is None else seq_evalue,
            c_evalues=evalue if c_evalue is None else c_evalue,
        )


class HmmHits(Batch[HmmHit]):
    r"""Relational Structure-of-Arrays (SoA) batch of HMMER 3.4 Plan-7 Profile-HMM domain hits.

    Stores one row per resolved protein domain occurrence alongside whole-sequence statistics,
    null-2 composition bias corrections, posterior-probability domain envelopes, and optional
    BAM-packed [`Cigars`][baclib.seq.align.cigar.Cigars]. Distinguishes independent domain
    $E$-values (`evalues` $= Z \cdot p$) from conditional domain $E$-values
    (`c_evalues` $= \mathrm{domZ} \cdot p$), mirroring HMMER3 `--domtblout` output.

    Attributes:
        query_indices: 1D `uint32` index of the matching profile in `HmmProfiles`.
        target_indices: 1D `uint32` index of the hit target protein in `Seqs`.
        bit_scores: 1D `float32` null-2-corrected per-domain Forward bit score.
        null2_bits: 1D `float32` compositional bias correction $\Delta_{\mathrm{null2}}$ subtracted
            from the raw Forward score (positive values discount biased composition).
        pvalues: 1D `float64` per-domain Forward tail $P$-value.
        evalues: 1D `float64` independent domain $E$-value ($i\text{-}E = Z \cdot p$).
        mean_posteriors: 1D `float32` mean residue posterior alignment accuracy in `[0.0, 1.0]`.
        scores: 1D `int32` integer half-bit score ($\operatorname{round}(2 \cdot \text{bit\_scores})$)
            for compatibility with [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments].
        matches: 1D `int32` count of matched consensus columns in the MEA alignment.
        mismatches: 1D `int32` count of mismatched consensus columns in the MEA alignment.
        gaps: 1D `int32` total inserted and deleted columns in the MEA alignment.
        query_intervals: Aligned 0-based consensus model [`Intervals`][baclib.interval.Intervals].
        target_intervals: Aligned 0-based target residue [`Intervals`][baclib.interval.Intervals]
            (`ali_from..ali_to`).
        cigars: Optional [`Cigars`][baclib.seq.align.cigar.Cigars] batch of MEA domain alignments
            (unannotated `*` when `emit_cigar=False`).
        envelope_intervals: 0-based target posterior-probability envelope
            [`Intervals`][baclib.interval.Intervals] (`env_from..env_to`, enclosing
            `target_intervals`).
        seq_bit_scores: 1D `float32` whole-sequence Forward bit score summed over all domains of
            the `(query_index, target_index)` pair.
        seq_evalues: 1D `float64` whole-sequence $E$-value ($Z \cdot P_{\mathrm{seq}}$).
        c_evalues: 1D `float64` conditional domain $E$-value ($\mathrm{domZ} \cdot p$), measuring
            significance conditioned on the sequence already passing inclusion.

    Examples:
        Filter domain hits by curated gathering cutoffs and resolve non-overlapping architectures:

        ```python
        import numpy as np
        from baclib.interval import Interval
        from baclib.seq.align.hmm import HmmCutoff, HmmHit, HmmHits, HmmProfiles
        from baclib.seq.models import Seqs

        hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"PF00005"], [b"MKVLWAALLVTFLAGCQAKV"]))
        st = hmms.stats.copy()
        st[0, 2:4] = [25.0, 20.0]  # GA sequence=25.0, domain=20.0
        hmms = hmms.replace(stats=st)

        hits = HmmHits.from_list([
            HmmHit(0, 0, 22.0, 1e-6, 1e-5, Interval(0, 20), Interval(10, 30), seq_bit_score=24.0),
            HmmHit(0, 1, 22.0, 1e-6, 1e-5, Interval(0, 20), Interval(10, 30), seq_bit_score=30.0),
        ])
        kept = hits.filter_cutoffs(hmms, HmmCutoff.GA)
        assert kept.target_indices.tolist() == [1]
        ```
    """

    _input_index_fields: ClassVar[tuple[str, ...]] = ("query_indices", "target_indices")

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    bit_scores: Types.Float32Array
    null2_bits: Types.Float32Array
    pvalues: Types.Float64Array
    evalues: Types.Float64Array
    mean_posteriors: Types.Float32Array
    scores: Types.Int32Array
    matches: Types.Int32Array
    mismatches: Types.Int32Array
    gaps: Types.Int32Array
    query_intervals: Intervals
    target_intervals: Intervals
    cigars: Cigars = field(default_factory=Cigars.empty)
    envelope_intervals: Intervals = field(default_factory=Intervals.empty)
    seq_bit_scores: Types.Float32Array = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    seq_evalues: Types.Float64Array = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    c_evalues: Types.Float64Array = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    def __post_init__(self) -> None:
        n = len(self.bit_scores)
        if n > 0:
            if len(self.cigars) == 0:
                object.__setattr__(self, "cigars", Cigars.unannotated(n))
            if len(self.envelope_intervals) == 0:
                object.__setattr__(self, "envelope_intervals", self.target_intervals)
            if len(self.seq_bit_scores) == 0:
                object.__setattr__(self, "seq_bit_scores", self.bit_scores.copy())
            if len(self.seq_evalues) == 0:
                object.__setattr__(self, "seq_evalues", self.evalues.copy())
            if len(self.c_evalues) == 0:
                object.__setattr__(self, "c_evalues", self.evalues.copy())

    def to_alignments(self) -> PairwiseAlignments:
        r"""Convert `self` into [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments].

        Maps `scores = round(2 * bit_scores)` (half-bit integer scale), preserves edit counts,
        aligned `query_intervals` / `target_intervals`, and `cigars`, and sets `mapq = 255`.

        Returns:
            [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch aligned
            row-for-row with `self`.
        """
        n = len(self)
        if n == 0:
            return PairwiseAlignments.empty()
        return PairwiseAlignments(
            query_indices=self.query_indices,
            target_indices=self.target_indices,
            scores=self.scores,
            matches=self.matches,
            mismatches=self.mismatches,
            gaps=self.gaps,
            mapq=np.full(n, 255, dtype=np.uint8),
            query_intervals=self.query_intervals,
            target_intervals=self.target_intervals,
            cigars=self.cigars,
        )

    @staticmethod
    def _resolve_cutoff_col(
        hmms: HmmProfiles, query_indices: Types.UInt32Array, col: int, fallback_bits: float | None
    ) -> Types.Float32Array:
        thresh = hmms.stats[query_indices, col].copy()
        nan_mask = np.isnan(thresh)
        if np.any(nan_mask):
            thresh[nan_mask] = np.float32(-np.inf if fallback_bits is None else fallback_bits)
        return thresh

    def filter_cutoffs(
        self,
        hmms: HmmProfiles,
        cutoff: HmmCutoff | Literal["none", "ga", "tc", "nc"] = HmmCutoff.GA,
        *,
        domain: bool | None = None,
        fallback_bits: float | None = None,
    ) -> HmmHits:
        r"""Filter hits against per-profile HMMER3 `GA`, `TC`, or `NC` bit-score cutoffs in `hmms.stats`.

        Matches standard Pfam/HMMER3 `--cut_ga` / `--cut_tc` / `--cut_nc` semantics: by default
        (`domain=None`), a hit is retained only when BOTH `seq_bit_score >= cutoff_seq` and
        `bit_score >= cutoff_dom`.

        Args:
            hmms: Source [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch providing per-
                profile cutoff thresholds in `hmms.stats`.
            cutoff: Cutoff tier (`HmmCutoff.GA`, `TC`, `NC`, `NONE`, or corresponding string).
            domain: Threshold mode: `None` (default) enforces both sequence and domain cutoffs;
                `True` enforces only the per-domain cutoff; `False` enforces only the whole-
                sequence cutoff.
            fallback_bits: Optional bit-score floor applied to models whose requested cutoff column
                is `NaN` (defaults to `-inf`, i.e., no bit-score filter on unannotated models).

        Returns:
            Filtered [`HmmHits`][baclib.seq.align.hmm.HmmHits] batch satisfying the requested
            cutoffs.

        Examples:
            Compare combined sequence+domain vs. domain-only `GA` filtering:

            ```python
            from baclib.interval import Interval
            from baclib.seq.align.hmm import HmmCutoff, HmmHit, HmmHits, HmmProfiles
            from baclib.seq.models import Seqs

            hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"PF_demo"], [b"MKVLWAALLVTFLAGCQAKV"]))
            st = hmms.stats.copy()
            st[0, 2:4] = [28.0, 20.0]
            hmms = hmms.replace(stats=st)
            hit = HmmHit(0, 0, 22.0, 1e-6, 1e-5, Interval(0, 20), Interval(0, 20), seq_bit_score=25.0).to_batch()
            assert len(hit.filter_cutoffs(hmms, HmmCutoff.GA)) == 0
            assert len(hit.filter_cutoffs(hmms, HmmCutoff.GA, domain=True)) == 1
            ```
        """
        mode = HmmCutoff.resolve(cutoff)
        if mode == HmmCutoff.NONE or len(self) == 0:
            return self
        base_col = 2 * int(mode)
        if domain is None:
            t_seq = self._resolve_cutoff_col(hmms, self.query_indices, base_col, fallback_bits)
            t_dom = self._resolve_cutoff_col(hmms, self.query_indices, base_col + 1, fallback_bits)
            keep = (self.seq_bit_scores >= t_seq) & (self.bit_scores >= t_dom)
        elif domain:
            t_dom = self._resolve_cutoff_col(hmms, self.query_indices, base_col + 1, fallback_bits)
            keep = self.bit_scores >= t_dom
        else:
            t_seq = self._resolve_cutoff_col(hmms, self.query_indices, base_col, fallback_bits)
            keep = self.seq_bit_scores >= t_seq
        return self if bool(np.all(keep)) else self[keep]

    def select_non_overlapping(self, *, max_overlap: int = 18, use_envelopes: bool = False) -> HmmHits:
        r"""Select an exact maximum-bit-score non-overlapping domain subset per target protein.

        Solves weighted interval scheduling independently per `target_index` in $O(n \log n)$ time,
        maximizing total `bit_scores` while permitting adjacent domains to overlap by at most
        `max_overlap` residues (default 18 aa, matching common clan/boundary overlap tolerances).

        Args:
            max_overlap: Maximum permitted overlap in amino acids between retained domains on the
                same target sequence.
            use_envelopes: If `True`, resolve overlaps using `envelope_intervals` instead of
                `target_intervals`.

        Returns:
            Filtered [`HmmHits`][baclib.seq.align.hmm.HmmHits] batch containing the optimal
            non-overlapping domain set for every target.
        """
        if len(self) <= 1:
            return self
        ivals = self.envelope_intervals if use_envelopes else self.target_intervals
        keep = ivals.select_non_overlapping(
            self.bit_scores,
            max_overlap=int(max_overlap),
            seq_ids=self.target_indices,
        )
        return self[keep]

    def to_domains(self, n_targets: int, *, max_overlap: int = 18, use_envelopes: bool = False) -> Domains:
        r"""Resolve overlaps per target and pack N-to-C ordered architectures into [`Domains`][baclib.seq.align.hmm.Domains].

        Calls [`select_non_overlapping`][baclib.seq.align.hmm.HmmHits.select_non_overlapping],
        sorts surviving domains in N-to-C (`t_start`, `t_end`, `-bit_score`) order for every target
        in `0..n_targets-1`, and packs them into a ragged `Domains` container (targets with zero
        hits receive zero-length slices).

        Args:
            n_targets: Total number of target proteins in the annotated proteome (`>= 0`). Hits
                with `target_index >= n_targets` are ignored.
            max_overlap: Maximum permitted amino-acid overlap between adjacent domains.
            use_envelopes: If `True`, use `envelope_intervals` rather than `target_intervals` for
                overlap resolution and output `t_starts`/`t_ends`.

        Returns:
            [`Domains`][baclib.seq.align.hmm.Domains] batch of length `n_targets`.

        Raises:
            ValueError: If `n_targets < 0`.

        Examples:
            Pack resolved domain hits for a 2-protein proteome into an N-to-C `Domains` batch:

            ```python
            from baclib.interval import Interval
            from baclib.seq.align.hmm import HmmHit, HmmHits

            hits = HmmHits.from_list([
                HmmHit(1, 0, 50.0, 1e-12, 1e-10, Interval(0, 40), Interval(80, 120)),
                HmmHit(0, 0, 65.0, 1e-15, 1e-13, Interval(0, 50), Interval(5, 55)),
            ])
            doms = hits.to_domains(n_targets=2)
            assert len(doms) == 2
            assert doms[0].query_indices.tolist() == [0, 1]
            assert len(doms[1]) == 0
            ```
        """
        nt = int(n_targets)
        if nt < 0:
            raise ValueError(f"n_targets must be >= 0, got {nt}.")
        if nt == 0:
            return Domains.empty()
        valid = self if len(self) == 0 else self[self.target_indices < np.uint32(nt)]
        if len(valid) == 0:
            zi, z0 = np.empty(0, dtype=np.int32), np.zeros(nt, dtype=np.int32)
            return Domains(
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float64),
                zi,
                zi.copy(),
                zi.copy(),
                zi.copy(),
                z0,
                z0.copy(),
            )
        non_ov = valid.select_non_overlapping(max_overlap=max_overlap, use_envelopes=use_envelopes)
        ov_ivals = non_ov.envelope_intervals if use_envelopes else non_ov.target_intervals
        order = np.lexsort((-non_ov.bit_scores, ov_ivals.ends, ov_ivals.starts, non_ov.target_indices))
        s = non_ov[order]
        s_ivals = s.envelope_intervals if use_envelopes else s.target_intervals
        lengths = np.bincount(s.target_indices.astype(np.int64), minlength=nt)[:nt].astype(np.int32)
        offsets = Domains.lengths_to_offsets(lengths)
        return Domains(
            query_indices=s.query_indices.copy(),
            bit_scores=s.bit_scores.copy(),
            evalues=s.evalues.copy(),
            q_starts=s.query_intervals.starts.copy(),
            q_ends=s.query_intervals.ends.copy(),
            t_starts=s_ivals.starts.copy(),
            t_ends=s_ivals.ends.copy(),
            offsets=offsets,
            lengths=lengths,
        )


class Domain(View["Domains"]):
    r"""Immutable zero-copy cursor over a single target protein's N-to-C ordered domain architecture.

    Backed by a parent [`Domains`][baclib.seq.align.hmm.Domains] batch, exposing zero-copy 1D
    views of each domain's profile index, bit score, $E$-value, and model/target coordinate spans.
    """

    __slots__ = ()
    _batch: Domains

    def __init__(
        self,
        query_indices: Types.UInt32Array | Sequence[int],
        bit_scores: Types.Float32Array | Sequence[float],
        evalues: Types.Float64Array | Sequence[float],
        q_starts: Types.Int32Array | Sequence[int],
        q_ends: Types.Int32Array | Sequence[int],
        t_starts: Types.Int32Array | Sequence[int],
        t_ends: Types.Int32Array | Sequence[int],
    ) -> None:
        qi = np.ascontiguousarray(query_indices, dtype=np.uint32).ravel()
        bs = np.ascontiguousarray(bit_scores, dtype=np.float32).ravel()
        ev = np.ascontiguousarray(evalues, dtype=np.float64).ravel()
        qs, qe = (
            np.ascontiguousarray(q_starts, dtype=np.int32).ravel(),
            np.ascontiguousarray(q_ends, dtype=np.int32).ravel(),
        )
        ts, te = (
            np.ascontiguousarray(t_starts, dtype=np.int32).ravel(),
            np.ascontiguousarray(t_ends, dtype=np.int32).ravel(),
        )
        self._bind_batch(
            Domains(qi, bs, ev, qs, qe, ts, te, np.array([0], dtype=np.int32), np.array([len(qi)], dtype=np.int32)), 0
        )

    @property
    def query_indices(self) -> Types.UInt32Array:
        r"""Zero-copy 1D `uint32` array of profile indices in N-to-C order."""
        off = int(self._batch.offsets[self._index])
        return self._batch.query_indices[off : off + int(self._batch.lengths[self._index])]

    @property
    def bit_scores(self) -> Types.Float32Array:
        r"""Zero-copy 1D `float32` array of domain bit scores in N-to-C order."""
        off = int(self._batch.offsets[self._index])
        return self._batch.bit_scores[off : off + int(self._batch.lengths[self._index])]

    @property
    def evalues(self) -> Types.Float64Array:
        r"""Zero-copy 1D `float64` array of independent domain $E$-values in N-to-C order."""
        off = int(self._batch.offsets[self._index])
        return self._batch.evalues[off : off + int(self._batch.lengths[self._index])]

    @property
    def q_starts(self) -> Types.Int32Array:
        r"""Zero-copy 1D `int32` array of 0-based profile start coordinates."""
        off = int(self._batch.offsets[self._index])
        return self._batch.q_starts[off : off + int(self._batch.lengths[self._index])]

    @property
    def q_ends(self) -> Types.Int32Array:
        r"""Zero-copy 1D `int32` array of 0-based exclusive profile end coordinates."""
        off = int(self._batch.offsets[self._index])
        return self._batch.q_ends[off : off + int(self._batch.lengths[self._index])]

    @property
    def t_starts(self) -> Types.Int32Array:
        r"""Zero-copy 1D `int32` array of 0-based target start coordinates."""
        off = int(self._batch.offsets[self._index])
        return self._batch.t_starts[off : off + int(self._batch.lengths[self._index])]

    @property
    def t_ends(self) -> Types.Int32Array:
        r"""Zero-copy 1D `int32` array of 0-based exclusive target end coordinates."""
        off = int(self._batch.offsets[self._index])
        return self._batch.t_ends[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Number of non-overlapping domains assigned to this target protein."""
        return int(self._batch.lengths[self._index])


class Domains(RaggedBatch[Domain]):
    r"""Ragged Structure-of-Arrays (SoA) batch of N-to-C non-overlapping protein domain architectures.

    Stores one variable-length sequence of resolved domains per target protein in contiguous flat
    arrays indexed by `offsets` and `lengths`, enabling fast vectorized architecture comparison
    and operon/gene-neighborhood profiling across microbial proteomes.

    Attributes:
        query_indices: Flat 1D `uint32` profile indices across all target proteins.
        bit_scores: Flat 1D `float32` per-domain Forward bit scores.
        evalues: Flat 1D `float64` per-domain independent $E$-values.
        q_starts: Flat 1D `int32` 0-based inclusive profile alignment start coordinates.
        q_ends: Flat 1D `int32` 0-based exclusive profile alignment end coordinates.
        t_starts: Flat 1D `int32` 0-based inclusive target domain start coordinates.
        t_ends: Flat 1D `int32` 0-based exclusive target domain end coordinates.
        offsets: 1D `int32` starting element offset for each target protein.
        lengths: 1D `int32` domain count per target protein (`0` for unannotated proteins).

    Examples:
        Construct a `Domains` batch from a single `Domain` cursor and inspect its slice:

        ```python
        from baclib.seq.align.hmm import Domain

        arch = Domain([0, 2], [45.0, 62.5], [1e-11, 1e-16], [0, 0], [50, 80], [10, 90], [60, 170])
        batch = arch.to_batch()
        assert len(batch) == 1 and len(batch[0]) == 2
        assert batch[0].query_indices.tolist() == [0, 2]
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = (
        "query_indices",
        "bit_scores",
        "evalues",
        "q_starts",
        "q_ends",
        "t_starts",
        "t_ends",
    )

    query_indices: Types.UInt32Array
    bit_scores: Types.Float32Array
    evalues: Types.Float64Array
    q_starts: Types.Int32Array
    q_ends: Types.Int32Array
    t_starts: Types.Int32Array
    t_ends: Types.Int32Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array


# 3. Vendored HMMER 3.4 SIMD Plan7 Search & Multi-Domain Alignment Engine (`HmmAligner`) -------------------------------
class HmmAligner(Tool[tuple[HmmProfiles, Seqs], HmmHits]):
    r"""SIMD Plan-7 Profile-HMM homology search and multi-domain aligner powered by vendored HMMER 3.4.

    Executes the full HMMER 3.4 striped SIMD pipeline (`MSV -> Bias -> Viterbi -> Forward/Backward
    -> Null-2 -> Stochastic Domain Envelope & MEA Alignment`) across Rayon threads with cached
    profile banks (`HmmProfiles._get_bank`). Binding a target proteome via `.bind_targets(seqs)`
    or a profile bank via `.bind_queries(hmms)` routes through `_call_bound` to
    [`search`][baclib.seq.align.hmm.HmmAligner.search].

    Time complexity is $O(N_{\mathrm{models}} \cdot N_{\mathrm{targets}} \cdot M \cdot L / W_{\text{SIMD}})$
    in the striped `uint8` MSV filter pass, with only the fraction $f_1 \cdot f_2 \cdot f_3$ of
    candidates reaching full `float32` Forward/Backward DP and stochastic traceback.

    Attributes:
        max_evalue: Default maximum whole-sequence $E$-value ($Z \cdot P_{\mathrm{seq}}$) for
            reporting hits.
        dom_evalue: Optional default maximum independent per-domain $E$-value ($Z \cdot P_{\mathrm{dom}}$);
            defaults to `max_evalue` when `None`.
        min_bit_score: Minimum null-2-corrected bit score floor applied to both sequence and domain
            hits.
        cutoff: Default HMMER3 bit-score cutoff tier ([`HmmCutoff`][baclib.seq.align.hmm.HmmCutoff])
            applied during [`search`][baclib.seq.align.hmm.HmmAligner.search] (`NONE`, `GA`, `TC`,
            or `NC`).
        db_size: Effective database size $Z$ used for sequence and independent domain $E$-value
            scaling (`E = Z * P`). When `None`, defaults to `len(targets)`.
        f1: MSV striped SIMD prefilter $P$-value threshold (HMMER3 `--F1`, default `0.02`).
        f2: Viterbi striped SIMD prefilter $P$-value threshold (HMMER3 `--F2`, default `1e-3`).
        f3: Forward log-space DP $P$-value threshold (HMMER3 `--F3`, default `1e-5`).
        use_bias_filter: If `True`, apply the HMMER3 `COMPO` biased-composition filter between MSV
            and Viterbi.
        use_null2: If `True`, compute and subtract the null-2 local compositional bias correction
            $\Delta_{\mathrm{null2}}$ from sequence and domain bit scores.
        emit_cigar: Default flag controlling whether BAM-packed MEA domain alignment CIGARs are
            emitted in `HmmHits.cigars`.
        seed: Deterministic PRNG seed controlling stochastic traceback and on-the-fly profile
            calibration.

    References:
        - Eddy, S. R. (2011). Accelerated Profile HMM Searches. *PLoS Computational Biology*,
          7(10), e1002195.

    Examples:
        Run an `HmmAligner` search with `emit_cigar=True` and inspect sequence vs. conditional
        domain statistics:

        ```python
        from baclib.seq.align.hmm import HmmAligner, HmmProfiles
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.models import Seqs

        dom = b"MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
        hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"PF_demo"], [dom]))
        targets = Seqs.concat([Seqs.from_parts([b"t0"], [dom]), Seqs.random(Alphabet.AMINO, 3, 140, rng=5)])
        hits = HmmAligner(max_evalue=1e-4, emit_cigar=True).search(hmms, targets)
        assert len(hits) == 1
        assert float(hits[0].bit_score) > 100.0
        assert len(hits[0].cigar) > 0
        ```
    """

    streamable: ClassVar[bool] = False

    max_evalue: float = 1e-3
    dom_evalue: float | None = None
    min_bit_score: float = 0.0
    cutoff: HmmCutoff = HmmCutoff.NONE
    db_size: int | None = None
    f1: float = 0.02
    f2: float = 1e-3
    f3: float = 1e-5
    use_bias_filter: bool = True
    use_null2: bool = True
    emit_cigar: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if self.db_size is not None and int(self.db_size) < 1:
            raise ValueError(f"db_size must be >= 1 when specified, got {self.db_size}.")
        object.__setattr__(self, "cutoff", HmmCutoff.resolve(self.cutoff))

    def _run_align(
        self,
        hmms: HmmProfiles,
        targets: Seqs[Any],
        *,
        mode: int,
        n_pairs: int,
        pair_q_idx: Types.UInt32Array | None = None,
        pair_t_idx: Types.UInt32Array | None = None,
        m_seq: Types.Float32Array | None = None,
        m_dom: Types.Float32Array | None = None,
        db_size: int | None = None,
        max_evalue: float | None = None,
        dom_evalue: float | None = None,
        min_bit_score: float | None = None,
        multi_domain: bool = True,
        emit_cigar: bool | None = None,
    ) -> HmmHits:
        eff_seq_ev = self.max_evalue if max_evalue is None else float(max_evalue)
        base_dom_ev = eff_seq_ev if self.dom_evalue is None else float(self.dom_evalue)
        eff_dom_ev = base_dom_ev if dom_evalue is None else float(dom_evalue)
        eff_bs = self.min_bit_score if min_bit_score is None else float(min_bit_score)
        eff_cig = self.emit_cigar if emit_cigar is None else bool(emit_cigar)
        eff_db = self.db_size if db_size is None else db_size
        eff_z = len(targets) if eff_db is None else max(1, int(eff_db))
        bank = hmms._get_bank(seed=self.seed)
        return NativeHmm.hmm_align(
            hmms,
            targets,
            bank_ptr=bank.ptr,
            mode=mode,
            n_pairs=n_pairs,
            pair_q_idx=pair_q_idx,
            pair_t_idx=pair_t_idx,
            model_min_seq_bits=m_seq,
            model_min_dom_bits=m_dom,
            db_num_targets=eff_z,
            max_seq_evalue=eff_seq_ev,
            max_dom_evalue=eff_dom_ev,
            min_seq_bit_score=eff_bs,
            min_dom_bit_score=eff_bs,
            f1=self.f1,
            f2=self.f2,
            f3=self.f3,
            use_bias_filter=self.use_bias_filter,
            use_null2=self.use_null2,
            multi_domain=multi_domain,
            emit_cigar=eff_cig,
            seed=self.seed,
            out_cls=HmmHits,
        )

    def __call__(
        self,
        queries: HmmProfiles,
        targets: Seqs[Any],
        guide: Anchors | None = None,
        *,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        db_size: int | None = None,
        max_evalue: float | None = None,
        dom_evalue: float | None = None,
        min_bit_score: float | None = None,
        model_min_bits: Types.Float32Array | None = None,
        model_min_seq_bits: Types.Float32Array | None = None,
        multi_domain: bool = True,
        emit_cigar: bool | None = None,
    ) -> HmmHits:
        r"""Align `queries` (`HmmProfiles`) against protein `targets` (`Seqs`) over selected pairs.

        Evaluates either 1-to-1 pairs (when `guide` and index arrays are omitted), explicit
        `(query_indices, target_indices)` pairs (deduplicated internally), or pre-filtered
        [`Anchors`][baclib.seq.align.anchors.Anchors] pairs through the vendored HMMER 3.4 SIMD
        Plan-7 pipeline. For full all-vs-all database searches, use
        [`search`][baclib.seq.align.hmm.HmmAligner.search].

        Args:
            queries: Query [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch.
            targets: Target protein [`Seqs`][baclib.seq.models.Seqs] batch.
            guide: Optional [`Anchors`][baclib.seq.align.anchors.Anchors] batch supplying
                candidate `(query_index, target_index)` pairs.
            query_indices: Optional 1D profile indices (only when `guide is None`).
            target_indices: Optional 1D target sequence indices (only when `guide is None`).
            db_size: Optional effective database size $Z$ override for $E$-value scaling (defaults
                to `self.db_size` or `len(targets)`).
            max_evalue: Optional whole-sequence $E$-value cutoff override.
            dom_evalue: Optional independent domain $E$-value cutoff override.
            min_bit_score: Optional scalar minimum bit-score floor override.
            model_min_bits: Optional per-model `(len(queries),)` `float32` domain bit-score floors.
            model_min_seq_bits: Optional per-model `(len(queries),)` `float32` sequence bit-score
                floors.
            multi_domain: If `True`, extract all non-overlapping domains per pair via HMMER3
                stochastic domain definition; if `False`, retain only the single top domain.
            emit_cigar: Optional override for `self.emit_cigar`.

        Returns:
            [`HmmHits`][baclib.seq.align.hmm.HmmHits] batch of passing domain hits.

        Examples:
            Evaluate specific `(profile, target)` candidate pairs with a fixed database size $Z$:

            ```python
            from baclib.seq.align.hmm import HmmAligner, HmmProfiles
            from baclib.seq.models import Seqs

            dom = b"MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
            hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"PF_demo"], [dom]))
            targets = Seqs.from_parts([b"t0", b"t1"], [dom, dom])
            hits = HmmAligner(max_evalue=1e-4)(
                hmms, targets, query_indices=[0, 0], target_indices=[0, 1], db_size=1000
            )
            assert len(hits) == 2
            ```
        """
        if len(queries) == 0 or len(targets) == 0:
            return HmmHits.empty()
        m_dom = None if model_min_bits is None else np.ascontiguousarray(model_min_bits, dtype=np.float32).ravel()
        m_seq = (
            None if model_min_seq_bits is None else np.ascontiguousarray(model_min_seq_bits, dtype=np.float32).ravel()
        )
        if isinstance(guide, Anchors):
            if len(guide) == 0:
                return HmmHits.empty()
            return self._run_align(
                queries,
                targets,
                mode=2,
                n_pairs=len(guide),
                pair_q_idx=guide.query_indices,
                pair_t_idx=guide.target_indices,
                m_seq=m_seq,
                m_dom=m_dom,
                db_size=db_size,
                max_evalue=max_evalue,
                dom_evalue=dom_evalue,
                min_bit_score=min_bit_score,
                multi_domain=multi_domain,
                emit_cigar=emit_cigar,
            )

        has_idx = query_indices is not None or target_indices is not None
        q_arr, t_arr = SubstitutionMatrix.validate_pairs(query_indices, target_indices, len(queries), len(targets))
        n_pairs = len(q_arr)
        if n_pairs == 0:
            return HmmHits.empty()

        return self._run_align(
            queries,
            targets,
            mode=2 if has_idx else 1,
            n_pairs=n_pairs,
            pair_q_idx=q_arr if has_idx else None,
            pair_t_idx=t_arr if has_idx else None,
            m_seq=m_seq,
            m_dom=m_dom,
            db_size=db_size,
            max_evalue=max_evalue,
            dom_evalue=dom_evalue,
            min_bit_score=min_bit_score,
            multi_domain=multi_domain,
            emit_cigar=emit_cigar,
        )

    def _call_bound(self, queries: HmmProfiles, targets: Seqs[Any]) -> HmmHits:
        return self.search(queries, targets)

    def search(
        self,
        queries: HmmProfiles | Seqs[Any] | Motifs[Any],
        targets: Seqs[Any],
        *,
        multi_domain: bool = True,
        cutoff: HmmCutoff | Literal["none", "ga", "tc", "nc"] | None = None,
        domain_cutoff: bool | None = None,
        fallback_bits: float | None = None,
        db_size: int | None = None,
        max_evalue: float | None = None,
        dom_evalue: float | None = None,
        min_bit_score: float | None = None,
        emit_cigar: bool | None = None,
    ) -> HmmHits:
        r"""Search `queries` against protein `targets` via the full SIMD HMMER 3.4 pipeline.

        Accepts pre-built [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles], raw protein
        [`Seqs`][baclib.seq.models.Seqs] (`phmmer`-style `BLOSUM62` conversion), or amino-acid
        [`Motifs`][baclib.seq.motifs.Motifs]/[`Profiles`][baclib.seq.motifs.Profiles]. Runs the
        full all-vs-all `MSV -> Bias -> Viterbi -> Forward/Backward -> Domaindef` cascade in
        parallel across Rayon threads, computes independent ($Z \cdot p$) and conditional
        ($\mathrm{domZ} \cdot p$) domain $E$-values, and optionally applies curated per-model
        `GA`/`TC`/`NC` bit-score cutoffs.

        Args:
            queries: Query [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles], protein
                [`Seqs`][baclib.seq.models.Seqs], or amino-acid
                [`Motifs`][baclib.seq.motifs.Motifs].
            targets: Target protein database [`Seqs`][baclib.seq.models.Seqs].
            multi_domain: If `True`, report all resolved domains per `(query, target)` pair; if
                `False`, retain only the highest-scoring domain.
            cutoff: Optional override for `self.cutoff` (`'none'`, `'ga'`, `'tc'`, `'nc'`, or
                [`HmmCutoff`][baclib.seq.align.hmm.HmmCutoff]).
            domain_cutoff: Controls how `cutoff` is enforced (`None` requires both sequence and
                domain cutoffs; `True` domain-only; `False` sequence-only).
            fallback_bits: Optional bit-score floor for profiles whose selected cutoff tier is
                `NaN`.
            db_size: Optional effective database size $Z$ override (defaults to `self.db_size` or
                `len(targets)`).
            max_evalue: Optional whole-sequence $E$-value threshold override (when `cutoff != NONE`
                and both `max_evalue` and `dom_evalue` are omitted, $E$-value filtering is disabled
                on models carrying valid cutoffs, matching `hmmsearch --cut_ga`).
            dom_evalue: Optional independent domain $E$-value threshold override.
            min_bit_score: Optional scalar minimum bit-score floor override.
            emit_cigar: Optional override for `self.emit_cigar`.

        Returns:
            [`HmmHits`][baclib.seq.align.hmm.HmmHits] batch sorted by
            `(query_index, evalue, -bit_score)`.

        Examples:
            Search a raw protein sequence directly (`phmmer`-style) against a small proteome:

            ```python
            from baclib.seq.align.hmm import HmmAligner
            from baclib.seq.alphabet import Alphabet
            from baclib.seq.models import Seqs

            seed = b"MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"
            q = Seqs.from_parts([b"q0"], [seed])
            db = Seqs.concat([Seqs.from_parts([b"hit"], [seed]), Seqs.random(Alphabet.AMINO, 3, 140, rng=17)])
            hits = HmmAligner(max_evalue=1e-5).search(q, db)
            assert hits.target_indices.tolist() == [0]
            ```
        """
        if len(queries) == 0 or len(targets) == 0:
            return HmmHits.empty()
        hmms = (
            queries
            if isinstance(queries, HmmProfiles)
            else (HmmProfiles.from_seqs(queries) if isinstance(queries, Seqs) else HmmProfiles.from_profiles(queries))
        )
        cut_mode = self.cutoff if cutoff is None else HmmCutoff.resolve(cutoff)
        m_seq_floors: Types.Float32Array | None = None
        m_dom_floors: Types.Float32Array | None = None
        eff_max_ev, eff_dom_ev = max_evalue, dom_evalue
        has_nan_cut = False
        if cut_mode != HmmCutoff.NONE:
            base_col = 2 * int(cut_mode)
            if domain_cutoff is None or not domain_cutoff:
                m_seq_floors = hmms.stats[:, base_col].copy()
                if fallback_bits is not None:
                    m_seq_floors[np.isnan(m_seq_floors)] = np.float32(fallback_bits)
                has_nan_cut = has_nan_cut or bool(np.any(np.isnan(m_seq_floors)))
            if domain_cutoff is None or domain_cutoff:
                m_dom_floors = hmms.stats[:, base_col + 1].copy()
                if fallback_bits is not None:
                    m_dom_floors[np.isnan(m_dom_floors)] = np.float32(fallback_bits)
                has_nan_cut = has_nan_cut or bool(np.any(np.isnan(m_dom_floors)))
            if max_evalue is None and dom_evalue is None:
                eff_max_ev, eff_dom_ev = math.inf, math.inf

        hits = self._run_align(
            hmms,
            targets,
            mode=0,
            n_pairs=0,
            m_seq=m_seq_floors,
            m_dom=m_dom_floors,
            db_size=db_size,
            max_evalue=eff_max_ev,
            dom_evalue=eff_dom_ev,
            min_bit_score=min_bit_score,
            multi_domain=multi_domain,
            emit_cigar=emit_cigar,
        )
        if cut_mode != HmmCutoff.NONE and len(hits) > 0:
            hits = hits.filter_cutoffs(hmms, cut_mode, domain=domain_cutoff, fallback_bits=fallback_bits)
            if has_nan_cut and max_evalue is None and len(hits) > 0:
                nan_m = np.isnan(hmms.stats[hits.query_indices, 2 * int(cut_mode) + 1])
                if bool(np.any(nan_m)):
                    hits = hits[~nan_m | (hits.evalues <= self.max_evalue)]
        if len(hits) <= 1:
            return hits
        return hits[np.lexsort((-hits.bit_scores, hits.evalues, hits.query_indices))]
