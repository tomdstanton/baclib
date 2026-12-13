r"""Plan7 Profile-HMM SoA containers (`HmmProfile`, `HmmProfiles`, `HmmHits`, `Domains`) and `HmmAligner` backed by vendored HMMER 3.4."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib.arrow import Arrow
from baclib.interval import Interval, Intervals, Strand
from baclib.native.hmm import HmmerBankHandle, NativeHmm
from baclib.seq.align.anchors import Anchors
from baclib.seq.align.cigar import Cigar, Cigars
from baclib.seq.align.pairwise import PairwiseAlignments
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs, Profiles
from baclib.struct import Batch, Column, RaggedBatch, Struct, View
from baclib.types import Types


class HmmCutoff(IntEnum):
    r"""Standard HMMER3 bit-score threshold tiers stored in `HmmProfiles.stats`."""

    NONE = 0
    GA = 1
    TC = 2
    NC = 3

    @classmethod
    def resolve(cls, value: HmmCutoff | str) -> HmmCutoff:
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
    r"""Immutable zero-copy cursor over a single Plan7 Profile-HMM of length $M$."""

    __slots__ = ()
    _batch: HmmProfiles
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
        return int(self._batch.lengths[self._index])


@dataclass(frozen=True, slots=True)
class HmmProfiles(RaggedBatch[HmmProfile]):
    r"""Ragged Structure-of-Arrays (SoA) batch of Plan7 Profile-HMMs (HMMER 3.4 compatible)."""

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
        me = np.ascontiguousarray(self.match_emissions, dtype=np.float32)
        tr = np.ascontiguousarray(self.transitions, dtype=np.float32)
        if me.size == 0:
            me = np.empty((0, 20), dtype=np.float32)
        if tr.size == 0:
            tr = np.empty((0, 7), dtype=np.float32)
        tot = len(me)
        if me.ndim != 2 or me.shape[1] != 20 or tr.ndim != 2 or tr.shape != (tot, 7):
            raise ValueError(f"Expected match_emissions (L, 20) and transitions (L, 7), got {me.shape} and {tr.shape}.")

        if self.insert_emissions.size == 0:
            ie = np.empty((0, 20), dtype=np.float32) if tot == 0 else np.tile(self.AMINO_BG, (tot, 1))
        else:
            ie = np.ascontiguousarray(self.insert_emissions, dtype=np.float32)
        if ie.ndim != 2 or ie.shape != (tot, 20):
            raise ValueError(f"Expected insert_emissions ({tot}, 20), got {ie.shape}.")

        et = (
            np.empty((0, 7), dtype=np.float32)
            if self.entry_transitions.size == 0 and n == 0
            else np.ascontiguousarray(self.entry_transitions, dtype=np.float32).reshape(n, 7)
        )
        if self.entry_insert_emissions.size == 0:
            eie = np.empty((0, 20), dtype=np.float32) if n == 0 else np.tile(self.AMINO_BG, (n, 1))
        else:
            eie = np.ascontiguousarray(self.entry_insert_emissions, dtype=np.float32).reshape(n, 20)

        if self.compo.size == 0:
            cp = np.empty((0, 20), dtype=np.float32) if n == 0 else np.full((n, 20), np.nan, dtype=np.float32)
        else:
            cp = np.ascontiguousarray(self.compo, dtype=np.float32).reshape(n, 20)

        if self.stats.size == 0 and n == 0:
            st = np.empty((0, 12), dtype=np.float32)
        else:
            st_raw = np.ascontiguousarray(self.stats, dtype=np.float32)
            if st_raw.shape == (n, 8) or (n > 0 and st_raw.size == n * 8 and st_raw.size != n * 12):
                st = np.full((n, 12), np.nan, dtype=np.float32)
                st[:, :8] = st_raw.reshape(n, 8)
            else:
                st = st_raw.reshape(n, 12)

        acc = np.zeros(n, dtype="|S1") if len(self.accessions) == 0 and n > 0 else self.accessions
        object.__setattr__(self, "accessions", acc)
        object.__setattr__(self, "match_emissions", me)
        object.__setattr__(self, "insert_emissions", ie)
        object.__setattr__(self, "transitions", tr)
        object.__setattr__(self, "entry_insert_emissions", eie)
        object.__setattr__(self, "entry_transitions", et)
        object.__setattr__(self, "compo", cp)
        object.__setattr__(self, "stats", st)
        self._freeze_arrays()

    @classmethod
    def empty(cls) -> Self:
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

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        ie_k = f"{prefix}insert_emissions"
        eie_k = f"{prefix}entry_insert_emissions"
        cp_k = f"{prefix}compo"
        if ie_k in cols and eie_k in cols and cp_k in cols:
            return super()._from_arrow_columns(cols, prefix=prefix)
        patched = dict(cols)
        n_rec = len(cols[f"{prefix}ids"]) if f"{prefix}ids" in cols else 0
        if ie_k not in patched and f"{prefix}match_emissions" in patched:
            me_col = patched[f"{prefix}match_emissions"]
            if isinstance(me_col, Arrow.Column):
                tot = len(me_col.values)
                ie_vals = np.empty((0, 20), dtype=np.float32) if tot == 0 else np.tile(cls.AMINO_BG, (tot, 1))
                patched[ie_k] = Arrow.Column(me_col.offsets, me_col.lengths, ie_vals, binary=False)
            else:
                tot = len(me_col)
                patched[ie_k] = np.empty((0, 20), dtype=np.float32) if tot == 0 else np.tile(cls.AMINO_BG, (tot, 1))
        if eie_k not in patched:
            patched[eie_k] = np.empty((0, 20), dtype=np.float32) if n_rec == 0 else np.tile(cls.AMINO_BG, (n_rec, 1))
        if cp_k not in patched:
            patched[cp_k] = (
                np.empty((0, 20), dtype=np.float32) if n_rec == 0 else np.full((n_rec, 20), np.nan, dtype=np.float32)
            )
        return super()._from_arrow_columns(patched, prefix=prefix)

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
        r"""Return an `HmmProfiles` batch with any missing `COMPO` or `MSV`/`VITERBI`/`FORWARD` E-value stats calibrated via HMMER 3.4."""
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
        r"""Parse one or more HMMER3 ASCII `.hmm` models into an [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch."""
        raw = data.encode("ascii") if isinstance(data, str) else data
        ok, fields = NativeHmm.hmm_parse_p7hmm(raw)
        if not ok:
            raise ValueError("Invalid, truncated, or non-amino HMMER3 .hmm data.")
        return cls(*fields)

    @classmethod
    def from_seqs(cls, seqs: Seqs[Any]) -> Self:
        r"""Construct calibrated single-sequence `BLOSUM62` Plan7 Profile-HMMs for protein `seqs`."""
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
        r"""Convert `Alphabet.AMINO` [`Motifs`][baclib.seq.motifs.Motifs] or [`Profiles`][baclib.seq.motifs.Profiles] into Plan7 `HmmProfiles`."""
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
        r"""Project match-state emissions into a [`Profiles`][baclib.seq.motifs.Profiles] batch for fast k-mer seeding (`ProfileSeeder`)."""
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
        r"""Materialize maximum-emission consensus protein sequences as a [`Seqs`][baclib.seq.models.Seqs] batch."""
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
    r"""Immutable zero-copy cursor over a single HMMER 3.4 Plan7 Profile-HMM domain hit."""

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


@dataclass(frozen=True, slots=True)
class HmmHits(Batch[HmmHit]):
    r"""First-class SoA batch of HMMER 3.4 Plan7 Profile-HMM domain hits with envelopes, sequence/domain scores, $E$-values, and `Cigars`."""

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
        self._freeze_arrays()

    @classmethod
    def _from_native(cls, unpacked: tuple[Any, ...]) -> Self:
        (
            q_idx,
            t_idx,
            bit_scores,
            null2_bits,
            pvalues,
            evalues,
            mean_post,
            scores,
            matches,
            mismatches,
            gaps,
            q_starts,
            q_ends,
            t_starts,
            t_ends,
            cigar_ops,
            cigar_offsets,
            cigar_lengths,
            env_starts,
            env_ends,
            seq_bit_scores,
            seq_evalues,
            c_evalues,
        ) = unpacked
        n = len(bit_scores)
        if n == 0:
            return cls.empty()
        unstranded = np.full(n, int(Strand.UNSTRANDED), dtype=np.int8)
        return cls(
            query_indices=q_idx,
            target_indices=t_idx,
            bit_scores=bit_scores,
            null2_bits=null2_bits,
            pvalues=pvalues,
            evalues=evalues,
            mean_posteriors=mean_post,
            scores=scores,
            matches=matches,
            mismatches=mismatches,
            gaps=gaps,
            query_intervals=Intervals(q_starts, q_ends, unstranded),
            target_intervals=Intervals(t_starts, t_ends, unstranded.copy()),
            cigars=Cigars(cigar_ops, cigar_offsets, cigar_lengths),
            envelope_intervals=Intervals(env_starts, env_ends, unstranded.copy()),
            seq_bit_scores=seq_bit_scores,
            seq_evalues=seq_evalues,
            c_evalues=c_evalues,
        )

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        env_p, tgt_p = f"{prefix}envelope_intervals.", f"{prefix}target_intervals."
        sbs_k, sev_k, cev_k = f"{prefix}seq_bit_scores", f"{prefix}seq_evalues", f"{prefix}c_evalues"
        has_env = any(k.startswith(env_p) for k in cols)
        if has_env and sbs_k in cols and sev_k in cols and cev_k in cols:
            return super()._from_arrow_columns(cols, prefix=prefix)
        patched = dict(cols)
        if not has_env:
            patched.update({f"{env_p}{k[len(tgt_p) :]}": v for k, v in cols.items() if k.startswith(tgt_p)})
        for dst_k, src_k in ((sbs_k, f"{prefix}bit_scores"), (sev_k, f"{prefix}evalues"), (cev_k, f"{prefix}evalues")):
            if dst_k not in patched and src_k in patched:
                patched[dst_k] = patched[src_k]
        return super()._from_arrow_columns(patched, prefix=prefix)

    def to_alignments(self) -> PairwiseAlignments:
        r"""Convert `self` into [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] (`scores = round(2 * bit_scores)`)."""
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
        r"""Filter hits against per-profile HMMER3 `GA`, `TC`, or `NC` sequence + domain bit-score cutoffs in `hmms.stats`."""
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
        r"""Select an exact maximum-bit-score non-overlapping domain subset per `target_index` (`<= max_overlap` aa)."""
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
        r"""Resolve overlaps per target and pack N-to-C ordered domain architectures into a `Domains` batch."""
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
    r"""Immutable zero-copy cursor over a single target sequence's N-to-C ordered domain architecture."""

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
        off = int(self._batch.offsets[self._index])
        return self._batch.query_indices[off : off + int(self._batch.lengths[self._index])]

    @property
    def bit_scores(self) -> Types.Float32Array:
        off = int(self._batch.offsets[self._index])
        return self._batch.bit_scores[off : off + int(self._batch.lengths[self._index])]

    @property
    def evalues(self) -> Types.Float64Array:
        off = int(self._batch.offsets[self._index])
        return self._batch.evalues[off : off + int(self._batch.lengths[self._index])]

    @property
    def q_starts(self) -> Types.Int32Array:
        off = int(self._batch.offsets[self._index])
        return self._batch.q_starts[off : off + int(self._batch.lengths[self._index])]

    @property
    def q_ends(self) -> Types.Int32Array:
        off = int(self._batch.offsets[self._index])
        return self._batch.q_ends[off : off + int(self._batch.lengths[self._index])]

    @property
    def t_starts(self) -> Types.Int32Array:
        off = int(self._batch.offsets[self._index])
        return self._batch.t_starts[off : off + int(self._batch.lengths[self._index])]

    @property
    def t_ends(self) -> Types.Int32Array:
        off = int(self._batch.offsets[self._index])
        return self._batch.t_ends[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        return int(self._batch.lengths[self._index])


@dataclass(frozen=True, slots=True)
class Domains(RaggedBatch[Domain]):
    r"""Ragged Structure-of-Arrays (SoA) batch of N-to-C non-overlapping protein domain architectures."""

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
@dataclass(frozen=True, slots=True)
class HmmAligner(Struct):
    r"""SIMD Plan7 Profile-HMM homology search and stochastic multi-domain aligner powered by vendored HMMER 3.4."""

    max_evalue: float = 1e-3
    dom_evalue: float | None = None
    min_bit_score: float = 0.0
    f1: float = 0.02
    f2: float = 1e-3
    f3: float = 1e-5
    use_bias_filter: bool = True
    use_null2: bool = True
    emit_cigar: bool = False
    seed: int = 42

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
        eff_z = len(targets) if db_size is None else max(1, int(db_size))
        bank = hmms._get_bank(seed=self.seed)
        unpacked = NativeHmm.hmm_align(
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
        )
        return HmmHits._from_native(unpacked)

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
        r"""Align `queries` (`HmmProfiles`) against protein `targets` (`Seqs`) over 1-to-1, pair-list, or `Anchors` pairs."""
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

    def search(
        self,
        queries: HmmProfiles | Seqs[Any] | Motifs[Any],
        targets: Seqs[Any],
        *,
        multi_domain: bool = True,
        cutoff: HmmCutoff | Literal["none", "ga", "tc", "nc"] = HmmCutoff.NONE,
        domain_cutoff: bool | None = None,
        fallback_bits: float | None = None,
        db_size: int | None = None,
        max_evalue: float | None = None,
        dom_evalue: float | None = None,
        min_bit_score: float | None = None,
        emit_cigar: bool | None = None,
    ) -> HmmHits:
        r"""Search `queries` against protein `targets` via the full SIMD HMMER 3.4 `MSV -> Bias -> Vit -> Fwd -> Domaindef` pipeline."""
        if len(queries) == 0 or len(targets) == 0:
            return HmmHits.empty()
        hmms = (
            queries
            if isinstance(queries, HmmProfiles)
            else (HmmProfiles.from_seqs(queries) if isinstance(queries, Seqs) else HmmProfiles.from_profiles(queries))
        )
        cut_mode = HmmCutoff.resolve(cutoff)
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
