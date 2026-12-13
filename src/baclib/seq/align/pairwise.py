r"""Pairwise sequence alignment SIMD engines (`block-aligner` & `WFA2`) and relational SoA containers."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal, Self, overload

import numpy as np

from baclib.interval import Interval, Intervals, Strand
from baclib.native.align import NativeAlign
from baclib.native.loader import Native
from baclib.seq.align.anchors import Anchors
from baclib.seq.align.chaining import Chains
from baclib.seq.align.cigar import Cigar, Cigars
from baclib.seq.align.pileup import Pileups
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, Struct, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class AlignMode(IntEnum):
    r"""Execution modes for [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner] and [`ProfileAligner`][baclib.seq.align.profile.ProfileAligner]."""

    BANDED = 0
    BLOCK = 1
    WFA = 2

    @classmethod
    def resolve(cls, mode: AlignMode | str, *, allow_wfa: bool = True) -> AlignMode:
        r"""Normalize an `AlignMode` or mode string (`'banded'`, `'block'`, `'wfa'`) into an `AlignMode`."""
        if isinstance(mode, cls):
            resolved = mode
        elif isinstance(mode, str):
            match mode.strip().lower():
                case "banded":
                    resolved = cls.BANDED
                case "block":
                    resolved = cls.BLOCK
                case "wfa":
                    resolved = cls.WFA
                case _:
                    raise ValueError(
                        f"Unsupported alignment mode: {mode!r}. Expected 'block', 'banded', 'wfa', or AlignMode."
                    )
        else:
            raise ValueError(f"Unsupported alignment mode: {mode!r}. Expected 'block', 'banded', 'wfa', or AlignMode.")
        if not allow_wfa and resolved == cls.WFA:
            raise ValueError("ProfileAligner supports 'block' or 'banded' mode, got 'wfa'.")
        return resolved


# Containers -----------------------------------------------------------------------------------------------------------
class PairwiseAlignment(View["PairwiseAlignments"]):
    r"""Immutable zero-copy cursor for a single relational pairwise sequence alignment."""

    __slots__ = ()
    _batch: PairwiseAlignments
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    score: Column[int] = Column("scores", int)
    matches: Column[int] = Column("matches", int)
    mismatches: Column[int] = Column("mismatches", int)
    gaps: Column[int] = Column("gaps", int)
    mapq: Column[int] = Column("mapq", int)
    query_interval: Column[Interval] = Column("query_intervals")
    target_interval: Column[Interval] = Column("target_intervals")
    cigar: Column[Cigar] = Column("cigars")

    def __init__(
        self,
        score: int,
        matches: int,
        mismatches: int,
        gaps: int,
        query_interval: Interval,
        target_interval: Interval,
        cigar: Cigar | None = None,
        *,
        query_index: int = 0,
        target_index: int = 0,
        mapq: int = 255,
    ) -> None:
        self._bind_row(
            query_indices=query_index,
            target_indices=target_index,
            scores=score,
            matches=matches,
            mismatches=mismatches,
            gaps=gaps,
            mapq=max(0, min(int(mapq), 255)),
            query_intervals=query_interval.to_batch(),
            target_intervals=target_interval.to_batch(),
            cigars=Cigars.unannotated(1) if cigar is None else cigar.to_batch(),
        )


@dataclass(frozen=True, slots=True)
class PairwiseAlignments(Batch[PairwiseAlignment]):
    r"""First-class relational Structure-of-Arrays (SoA) batch for pairwise alignments with `Intervals`, `Cigars`, and `mapq`."""

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    scores: Types.Int32Array
    matches: Types.Int32Array
    mismatches: Types.Int32Array
    gaps: Types.Int32Array
    mapq: Types.UInt8Array
    query_intervals: Intervals
    target_intervals: Intervals
    cigars: Cigars = field(default_factory=Cigars.empty)

    def __post_init__(self) -> None:
        n = len(self.scores)
        if n > 0 and len(self.cigars) == 0:
            object.__setattr__(self, "cigars", Cigars.unannotated(n))
        self._freeze_arrays()

    @classmethod
    def _from_native(cls, unpacked: tuple[Any, ...]) -> Self:
        (
            q_idx,
            t_idx,
            scores,
            matches,
            mismatches,
            gaps,
            mapq,
            q_starts,
            q_ends,
            q_strands,
            t_starts,
            t_ends,
            t_strands,
            cigar_ops,
            cigar_offsets,
            cigar_lengths,
        ) = unpacked
        if len(scores) == 0:
            return cls.empty()
        return cls(
            query_indices=q_idx,
            target_indices=t_idx,
            scores=scores,
            matches=matches,
            mismatches=mismatches,
            gaps=gaps,
            mapq=mapq,
            query_intervals=Intervals(q_starts, q_ends, q_strands),
            target_intervals=Intervals(t_starts, t_ends, t_strands),
            cigars=Cigars(ops=cigar_ops, offsets=cigar_offsets, lengths=cigar_lengths),
        )

    @property
    def has_cigars(self) -> bool:
        r"""`True` when at least one record in `self.cigars` stores non-empty CIGAR operations."""
        return self.cigars.total_elements > 0

    @property
    def pidents(self) -> Types.Float32Array:
        r"""Calculate percent identity for all alignments in the batch in a vectorized manner."""
        total = self.matches + self.mismatches + self.gaps
        return np.divide(self.matches * 100.0, total, out=np.zeros(len(self), dtype=np.float32), where=total > 0)

    def bitscores(self, matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62) -> Types.Float32Array:
        r"""Calculate Karlin-Altschul bitscores for all alignments in the batch using `matrix`."""
        return matrix.bitscore(self.scores)

    def zscores(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62,
        gap_open: int = 11,
        gap_extend: int = 1,
        both_strands: bool = False,
        n_shuffles: int = 64,
        seed: int = 42,
    ) -> Types.Float32Array:
        r"""Compute composition-matched target-shuffled `Z-scores` $(S - \mu_{\text{shuf}}) / \sigma_{\text{shuf}}$."""
        if len(self) == 0:
            return Types.EMPTY_F32
        if n_shuffles < 2:
            raise ValueError(f"n_shuffles must be >= 2, got {n_shuffles}.")
        alph = matrix.alphabet
        if both_strands and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")
        comp_lut = alph.complement_lut if alph.supports_canonical else Alphabet.DNA.complement_lut
        return NativeAlign.align_zscores(
            queries,
            targets,
            self.query_indices,
            self.target_indices,
            self.scores,
            matrix.lut,
            comp_lut,
            int(gap_open),
            int(gap_extend),
            bool(both_strands),
            int(n_shuffles),
            int(seed),
        )

    def left_normalize(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> Self:
        r"""Return a copy of `self` with all non-empty CIGARs left-normalized in $O(L)$."""
        if len(self) == 0 or not self.has_cigars:
            return self
        return self.replace(
            cigars=self.cigars.left_normalize(
                queries,
                targets,
                query_intervals=self.query_intervals,
                target_intervals=self.target_intervals,
                query_indices=self.query_indices,
                target_indices=self.target_indices,
                alphabet=alphabet,
            )
        )

    def pileup(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        pair_ids: Types.Int32Array | Sequence[int] | None = None,
        alphabet: Alphabet = Alphabet.DNA,
        min_mapq: int = 0,
        min_baseq: int = 13,
        min_pident: float = 0.0,
        edge_trim: int = 0,
        default_qual: int = 30,
    ) -> Pileups:
        r"""Accumulate base-resolution [`Pileups`][baclib.seq.align.pileup.Pileups] across `targets` from `self`."""
        return Pileups.from_alignments(
            queries,
            targets,
            self.cigars,
            self.query_intervals,
            self.target_intervals,
            query_indices=self.query_indices,
            target_indices=self.target_indices,
            pair_ids=pair_ids,
            mapq=self.mapq,
            alphabet=alphabet,
            min_mapq=min_mapq,
            min_baseq=min_baseq,
            min_pident=min_pident,
            edge_trim=edge_trim,
            default_qual=default_qual,
        )


# Engine ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PairwiseAligner(Struct):
    r"""High-performance batched pairwise sequence aligner powered by Farrar striped SIMD, `block-aligner`, and `WFA2`."""

    matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62
    gap_open: int = 11
    gap_extend: int = 1
    k: int = 20
    mode: AlignMode | Literal["block", "banded", "wfa"] = "block"
    block_size: int = 32
    z_drop: int = 100
    emit_cigar: bool = False
    both_strands: bool = False
    alphabet: Alphabet | None = None

    @property
    def effective_matrix(self) -> SubstitutionMatrix:
        r"""Return `self.matrix`, projected onto `self.alphabet` when an explicit target alphabet is configured."""
        return self.matrix if self.alphabet is None else self.matrix.for_alphabet(self.alphabet)

    def bitscores(self, alignments: PairwiseAlignments) -> Types.Float32Array:
        r"""Compute Karlin-Altschul bitscores $(\lambda S - \ln K) / \ln 2$ for `alignments`."""
        if len(alignments) == 0:
            return Types.EMPTY_F32
        return self.effective_matrix.bitscore(alignments.scores)

    def evalues(
        self,
        alignments: PairwiseAlignments,
        queries: Seqs[Any],
        targets: Seqs[Any],
    ) -> Types.Float64Array:
        r"""Compute Karlin-Altschul $E$-values for `alignments` given `queries` and `targets` lengths."""
        if len(alignments) == 0:
            return Types.EMPTY_F64
        q_lens = queries.lengths[alignments.query_indices]
        db_tot = max(1, int(np.sum(targets.lengths)))
        return self.effective_matrix.evalue(alignments.scores, q_lens, db_tot)

    def zscores(
        self,
        alignments: PairwiseAlignments,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        both_strands: bool | None = None,
        n_shuffles: int = 64,
        seed: int = 42,
    ) -> Types.Float32Array:
        r"""Compute composition-matched `SplitMix64` target-shuffled `Z-scores` for `alignments`."""
        eff_both = self.both_strands if both_strands is None else bool(both_strands)
        return alignments.zscores(
            queries,
            targets,
            matrix=self.effective_matrix,
            gap_open=self.gap_open,
            gap_extend=self.gap_extend,
            both_strands=eff_both,
            n_shuffles=n_shuffles,
            seed=seed,
        )

    def __call__(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        guide: Anchors | Chains | None = None,
        *,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        emit_cigar: bool | None = None,
        both_strands: bool | None = None,
        split_on_zdrop: bool = True,
    ) -> PairwiseAlignments:
        r"""Perform batched pairwise alignment of query and target sequences."""
        eff_cigar = self.emit_cigar if emit_cigar is None else bool(emit_cigar)
        eff_both = self.both_strands if both_strands is None else bool(both_strands)
        eff_mat = self.effective_matrix
        alph = eff_mat.alphabet
        if eff_both and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")
        if isinstance(guide, Chains):
            return self.align_chains(queries, targets, guide, emit_cigar=eff_cigar, split_on_zdrop=split_on_zdrop)

        mode_id = int(AlignMode.resolve(self.mode))
        def_st = int(Strand.FORWARD if alph.supports_canonical else Strand.UNSTRANDED)
        comp_lut = alph.complement_lut if alph.supports_canonical else Alphabet.DNA.complement_lut

        match guide:
            case Anchors():
                n_pairs = len(guide)
                if n_pairs == 0 or len(queries) == 0 or len(targets) == 0:
                    return PairwiseAlignments.empty()
                if np.any(guide.strands < 0) and not alph.supports_canonical:
                    raise ValueError(f"Reverse-strand Anchors require a complement-capable alphabet, got {alph}.")
                unpacked = NativeAlign.align_batched(
                    queries,
                    targets,
                    n_pairs,
                    True,
                    True,
                    Native.ptr(guide.query_indices),
                    Native.ptr(guide.target_indices),
                    Native.ptr(guide.offsets),
                    Native.ptr(guide.strands),
                    eff_mat.lut,
                    comp_lut,
                    int(self.gap_open),
                    int(self.gap_extend),
                    int(self.k),
                    int(self.block_size),
                    int(self.z_drop),
                    mode_id,
                    eff_cigar,
                    False,
                    def_st,
                )
                return PairwiseAlignments._from_native(unpacked)
            case None:
                has_idx = query_indices is not None or target_indices is not None
                q_arr, t_arr = SubstitutionMatrix.validate_pairs(
                    query_indices, target_indices, len(queries), len(targets)
                )
                n_pairs = len(q_arr)
                if n_pairs == 0:
                    return PairwiseAlignments.empty()
                q_ptr = Native.ptr(q_arr) if has_idx else 0
                t_ptr = Native.ptr(t_arr) if has_idx else 0

                unpacked = NativeAlign.align_batched(
                    queries,
                    targets,
                    n_pairs,
                    has_idx,
                    False,
                    q_ptr,
                    t_ptr,
                    0,
                    0,
                    eff_mat.lut,
                    comp_lut,
                    int(self.gap_open),
                    int(self.gap_extend),
                    int(self.k),
                    int(self.block_size),
                    int(self.z_drop),
                    mode_id,
                    eff_cigar,
                    eff_both,
                    def_st,
                )
                return PairwiseAlignments._from_native(unpacked)

    @overload
    def scores(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        all_pairs: Literal[True],
        both_strands: bool | None = None,
    ) -> Types.Int32Array[int, int]: ...

    @overload
    def scores(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        all_pairs: Literal[False] = False,
        both_strands: bool | None = None,
    ) -> Types.Int32Array: ...

    def scores(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        all_pairs: bool = False,
        both_strands: bool | None = None,
    ) -> Types.Int32Array:
        r"""Compute exact local Smith-Waterman-Gotoh scores without traceback via Farrar striped SIMD.

        When `all_pairs=True`, returns a 2D `(len(queries), len(targets))` `int32` score matrix without
        materializing $N_q \times N_t$ index grids in Python. Otherwise scores explicit `(query_indices,
        target_indices)` pairs (or `1-to-1` pairs when indices are omitted) and returns a 1D `int32` array.
        """
        eff_both = self.both_strands if both_strands is None else bool(both_strands)
        eff_mat = self.effective_matrix
        alph = eff_mat.alphabet
        if eff_both and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")
        comp_lut = alph.complement_lut if alph.supports_canonical else Alphabet.DNA.complement_lut

        if all_pairs:
            if query_indices is not None or target_indices is not None:
                raise ValueError("query_indices and target_indices cannot be combined with all_pairs=True.")
            n_q, n_t = len(queries), len(targets)
            out_2d = np.zeros((n_q, n_t), dtype=np.int32)
            if n_q == 0 or n_t == 0:
                return out_2d
            NativeAlign.align_scores(
                queries,
                targets,
                True,
                n_q * n_t,
                False,
                0,
                0,
                eff_mat.lut,
                comp_lut,
                int(self.gap_open),
                int(self.gap_extend),
                eff_both,
                out_2d.ravel(),
            )
            return out_2d

        has_idx = query_indices is not None or target_indices is not None
        q_arr, t_arr = SubstitutionMatrix.validate_pairs(query_indices, target_indices, len(queries), len(targets))
        n_pairs = len(q_arr)
        out_1d = np.zeros(n_pairs, dtype=np.int32)
        if n_pairs == 0:
            return out_1d
        q_ptr = Native.ptr(q_arr) if has_idx else 0
        t_ptr = Native.ptr(t_arr) if has_idx else 0

        NativeAlign.align_scores(
            queries,
            targets,
            False,
            n_pairs,
            has_idx,
            q_ptr,
            t_ptr,
            eff_mat.lut,
            comp_lut,
            int(self.gap_open),
            int(self.gap_extend),
            eff_both,
            out_1d,
        )
        return out_1d

    def search(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        min_score: int = 1,
        min_bitscore: float | None = None,
        max_evalue: float | None = None,
        max_hits: int | None = None,
        min_zscore: float | None = None,
        n_shuffles: int = 64,
        seed: int = 42,
        exclude_self: bool = False,
        emit_cigar: bool | None = None,
        both_strands: bool | None = None,
    ) -> PairwiseAlignments:
        r"""Screen `queries x targets` via two-pass Farrar striped SIMD Smith-Waterman + SIMD traceback on survivors."""
        if max_hits is not None and max_hits < 1:
            raise ValueError(f"max_hits must be >= 1 when specified, got {max_hits}.")
        if min_zscore is not None and n_shuffles < 2:
            raise ValueError(f"n_shuffles must be >= 2 when min_zscore is enabled, got {n_shuffles}.")
        n_q, n_t = len(queries), len(targets)
        if n_q == 0 or n_t == 0:
            return PairwiseAlignments.empty()

        eff_cigar = self.emit_cigar if emit_cigar is None else bool(emit_cigar)
        eff_both = self.both_strands if both_strands is None else bool(both_strands)
        eff_mat = self.effective_matrix
        alph = eff_mat.alphabet
        if eff_both and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")

        base_floor = max(1, int(min_score))
        lam = max(float(eff_mat.lambda_), 1e-12)
        if min_bitscore is not None:
            b_req = (float(min_bitscore) * eff_mat.LN_2 + eff_mat.ln_k) / lam
            s_bit = max(1, int(math.floor(b_req)))
            while s_bit > 1 and eff_mat.bitscore(float(s_bit - 1)) >= float(min_bitscore):
                s_bit -= 1
            while eff_mat.bitscore(float(s_bit)) < float(min_bitscore):
                s_bit += 1
            base_floor = max(base_floor, s_bit)

        q_floors = np.full(n_q, base_floor, dtype=np.int32)
        if max_evalue is not None:
            if max_evalue < 0.0:
                return PairwiseAlignments.empty()
            db_tot = max(1, int(np.sum(targets.lengths)))
            space = np.maximum(1.0, queries.lengths.astype(np.float64)) * float(db_tot)
            log_ev = math.log(max(float(max_evalue), 1e-300))
            raw_s = (np.log(space) + eff_mat.ln_k - log_ev) / lam
            s_ev = np.clip(np.floor(raw_s), 1.0, 2.0e9).astype(np.int32)
            too_low = eff_mat.evalue(s_ev, queries.lengths, db_tot) > float(max_evalue)
            s_ev = np.where(too_low, s_ev + 1, s_ev).astype(np.int32)
            q_floors = np.maximum(q_floors, s_ev)

        def_st = int(Strand.FORWARD if alph.supports_canonical else Strand.UNSTRANDED)
        comp_lut = alph.complement_lut if alph.supports_canonical else Alphabet.DNA.complement_lut
        unpacked = NativeAlign.align_search(
            queries,
            targets,
            q_floors,
            0 if max_hits is None else int(max_hits),
            min_zscore is not None,
            0.0 if min_zscore is None else float(min_zscore),
            int(n_shuffles),
            int(seed),
            bool(exclude_self),
            eff_mat.lut,
            comp_lut,
            int(self.gap_open),
            int(self.gap_extend),
            int(self.k),
            int(self.block_size),
            int(self.z_drop),
            eff_cigar,
            eff_both,
            def_st,
        )
        return PairwiseAlignments._from_native(unpacked)

    def align_chains(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        chains: Chains,
        *,
        emit_cigar: bool | None = None,
        split_on_zdrop: bool = True,
    ) -> PairwiseAlignments:
        r"""Perform piecewise anchor-guided base alignment (with optional mid-chain `Z-drop` splitting) for `chains`."""
        n_chains = len(chains)
        if n_chains == 0 or len(queries) == 0 or len(targets) == 0:
            return PairwiseAlignments.empty()
        eff_cigar = self.emit_cigar if emit_cigar is None else bool(emit_cigar)
        eff_mat = self.effective_matrix
        alph = eff_mat.alphabet
        if np.any(chains.query_intervals.strands < 0) and not alph.supports_canonical:
            raise ValueError(f"Reverse-strand Chains require a complement-capable alphabet, got {alph}.")
        is_st = alph.supports_canonical
        comp_lut = alph.complement_lut if is_st else Alphabet.DNA.complement_lut

        unpacked = NativeAlign.align_chains(
            queries,
            targets,
            chains,
            eff_mat.lut,
            comp_lut,
            int(self.gap_open),
            int(self.gap_extend),
            int(self.k),
            int(self.block_size),
            int(self.z_drop),
            eff_cigar,
            bool(split_on_zdrop),
            is_st,
        )
        return PairwiseAlignments._from_native(unpacked)
