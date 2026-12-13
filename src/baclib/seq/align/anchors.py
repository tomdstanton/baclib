r"""Alignment anchor Structure-of-Arrays (SoA) batch containers (`Anchor`, `Anchors`) and Rust SIMD `AnchorFinder` engine."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib.interval import Strand
from baclib.native.align import NativeAlign
from baclib.native.loader import Native
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder, Seeds
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, Struct, View
from baclib.suffix import ExactMatches
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class AnchorMode(IntEnum):
    r"""Seed-to-anchor aggregation modes for [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder]."""

    TOP = 0
    AGGREGATE = 1
    ALL = 2

    @classmethod
    def resolve(cls, mode: AnchorMode | str) -> AnchorMode:
        r"""Normalize an `AnchorMode` or literal mode name into an `AnchorMode`."""
        if isinstance(mode, cls):
            return mode
        if isinstance(mode, str):
            match mode.strip().lower():
                case "top":
                    return cls.TOP
                case "aggregate":
                    return cls.AGGREGATE
                case "all":
                    return cls.ALL
        raise ValueError(f"Unsupported AnchorFinder mode: {mode!r}. Expected 'aggregate', 'top', 'all', or AnchorMode.")


# Containers -----------------------------------------------------------------------------------------------------------
class Anchor(View):
    r"""Alignment anchor cursor representing a matched region between a query and target sequence."""

    __slots__ = ()
    _batch: Anchors
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    score: Column[int] = Column("scores", int)
    offset: Column[int] = Column("offsets", int)
    q_pos: Column[int] = Column("q_pos", int)
    t_pos: Column[int] = Column("t_pos", int)
    span: Column[int] = Column("spans", int)
    strand: Column[Strand] = Column("strands", Strand)

    def __init__(
        self,
        query_index: int,
        target_index: int,
        score: int,
        offset: int,
        q_pos: int | None = None,
        t_pos: int | None = None,
        span: int = 1,
        strand: Strand | int = Strand.FORWARD,
    ) -> None:
        off_i = int(offset)
        self._bind_row(
            query_index=query_index,
            target_index=target_index,
            score=score,
            offset=off_i,
            q_pos=max(0, off_i) if q_pos is None else int(q_pos),
            t_pos=max(0, -off_i) if t_pos is None else int(t_pos),
            span=span,
            strand=int(strand),
        )


@dataclass(frozen=True, slots=True)
class Anchors(Batch[Anchor]):
    r"""Pure Structure-of-Arrays (SoA) batch container for alignment anchors."""

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    scores: Types.UInt32Array
    offsets: Types.Int32Array
    q_pos: Types.Int32Array = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    t_pos: Types.Int32Array = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    spans: Types.UInt16Array = field(default_factory=lambda: np.empty(0, dtype=np.uint16))
    strands: Types.Int8Array = field(default_factory=lambda: np.empty(0, dtype=np.int8))

    def __post_init__(self) -> None:
        r"""Populate default anchor coordinates and strands if constructed with 4- or 7-argument signature."""
        n = len(self.query_indices)
        if n > 0 and len(self.q_pos) == 0:
            object.__setattr__(self, "q_pos", np.maximum(0, self.offsets).astype(np.int32))
            object.__setattr__(self, "t_pos", np.maximum(0, -self.offsets).astype(np.int32))
        if n > 0 and len(self.spans) == 0:
            object.__setattr__(self, "spans", np.ones(n, dtype=np.uint16))
        if n > 0 and len(self.strands) == 0:
            object.__setattr__(self, "strands", np.ones(n, dtype=np.int8))
        self._freeze_arrays()

    @staticmethod
    def _select_top_per_query(
        query_indices: Types.UInt32Array,
        scores: np.ndarray[Any, Any],
    ) -> Types.Int64Array:
        r"""Return sorted batch indices selecting the highest-scoring entry per unique `query_index`."""
        neg_scores = ~scores if scores.dtype == np.uint32 else -scores.astype(np.int64, copy=False)
        order = np.lexsort((neg_scores, query_indices))
        sorted_q = query_indices[order]
        unique_mask = np.empty(len(sorted_q), dtype=np.bool_)
        unique_mask[0] = True
        unique_mask[1:] = sorted_q[1:] != sorted_q[:-1]
        best_idx = order[unique_mask].astype(np.int64, copy=False)
        best_idx.sort()
        return best_idx

    def top_hits(self, min_score: int = 1) -> Anchors:
        r"""Reduce the batch to only the highest-scoring anchor for each query."""
        if len(self) == 0:
            return self
        best_batch = self[self._select_top_per_query(self.query_indices, self.scores)]
        if min_score > 0:
            return best_batch.filter(best_batch.scores >= min_score)
        return best_batch

    def extract_sequences(self, queries: Seqs, targets: Seqs) -> tuple[Seqs, Seqs]:
        r"""Extract parallel batches of query and target sequences mapped by this anchor batch."""
        return queries[self.query_indices], targets[self.target_indices]

    @classmethod
    def from_matches(
        cls,
        matches: ExactMatches,
        *,
        queries: Seqs[Any] | Types.Int32Array | Sequence[int] | None = None,
        max_span: int = 65_535,
    ) -> Self:
        r"""Convert [`ExactMatches`][baclib.suffix.ExactMatches] into collinear-chaining [`Anchors`][baclib.seq.align.anchors.Anchors], tiling spans `> max_span`."""
        if len(matches) == 0:
            return cls.empty()
        cap = max(1, min(int(max_span), 65_535))
        if queries is None:
            q_lens = None
        elif isinstance(queries, Seqs):
            q_lens = np.ascontiguousarray(queries.lengths, dtype=np.int32)
        else:
            q_lens = np.ascontiguousarray(queries, dtype=np.int32).ravel()

        has_rev = bool(np.any(matches.strands < 0))
        if has_rev and q_lens is None:
            raise ValueError(
                "Reverse-strand ExactMatches require `queries` (`Seqs` or lengths) to orient Anchor.q_pos."
            )

        lens = np.maximum(1, matches.lengths)
        q_oriented = matches.q_starts.copy()
        if has_rev and q_lens is not None:
            rev = matches.strands < 0
            q_oriented[rev] = q_lens[matches.query_indices[rev]] - (matches.q_starts[rev] + lens[rev])
        if int(np.max(lens)) <= cap:
            return cls(
                query_indices=matches.query_indices.copy(),
                target_indices=matches.target_indices.copy(),
                scores=lens.astype(np.uint32),
                offsets=(q_oriented - matches.t_starts).astype(np.int32),
                q_pos=q_oriented,
                t_pos=matches.t_starts.copy(),
                spans=lens.astype(np.uint16),
                strands=matches.strands.copy(),
            )

        n_tiles = (lens + (cap - 1)) // cap
        reps = n_tiles.astype(np.intp)
        tot = int(np.sum(reps))
        cum = np.cumsum(reps)
        tile_k = (np.arange(tot, dtype=np.int64) - np.repeat(cum - reps, reps)).astype(np.int32)
        step_off = tile_k * np.int32(cap)
        sp_out = np.minimum(np.int32(cap), np.repeat(lens, reps) - step_off).astype(np.uint16)
        qp_out = np.repeat(q_oriented, reps) + step_off
        tp_out = np.repeat(matches.t_starts, reps) + step_off
        return cls(
            query_indices=np.repeat(matches.query_indices, reps),
            target_indices=np.repeat(matches.target_indices, reps),
            scores=sp_out.astype(np.uint32),
            offsets=(qp_out - tp_out).astype(np.int32),
            q_pos=qp_out,
            t_pos=tp_out,
            spans=sp_out,
            strands=np.repeat(matches.strands, reps),
        )


# Engine ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AnchorFinder(Struct):
    r"""Seed-to-anchor matching, ungapped diagonal prefiltering, and diagonal refinement engine."""

    MODAL_DIAG_TOL: ClassVar[int] = 16

    k: int = 10
    min_score: int = 1
    min_ungapped_score: int = 0
    min_coverage: float = 0.0
    upper_triangle: bool = False
    mode: AnchorMode | Literal["aggregate", "top", "all"] = "aggregate"
    matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62
    window: int = 0
    max_occurrences: int = 0
    min_self_shift: int = 0
    use_bloom_filter: bool = False
    both_strands: bool = False

    def __post_init__(self) -> None:
        AnchorMode.resolve(self.mode)

    def _run_search(
        self,
        query_seeds: Seeds,
        t_seeds: Seeds,
        q_seqs_eff: Seqs[Any] | None,
        t_seqs_eff: Seqs[Any] | None,
        mode_enum: AnchorMode,
        strand_val: int,
        is_self: bool,
        use_diag_votes: bool,
        canonical_both: bool,
        already_oriented: bool,
    ) -> Anchors:
        if len(query_seeds) == 0 or query_seeds.total_elements == 0 or t_seeds.total_elements == 0:
            return Anchors.empty()
        has_seqs = q_seqs_eff is not None and t_seqs_eff is not None
        t_hashes, t_seq_indices, t_positions, t_strands = t_seeds.sorted_soa()

        n_queries = len(query_seeds.offsets)
        q_base = int(query_seeds.offsets[0]) if n_queries > 0 else 0
        q_total = query_seeds.total_elements
        q_slice = query_seeds.hashes[q_base : q_base + q_total]
        q_pos_slice = query_seeds.positions[q_base : q_base + q_total]
        q_st_slice = query_seeds.strands[q_base : q_base + q_total] if canonical_both else Types.EMPTY_I8
        q_seq_lens = (
            np.ascontiguousarray(q_seqs_eff.lengths, dtype=np.int32)
            if (canonical_both and q_seqs_eff is not None)
            else Types.EMPTY_I32
        )

        if not is_self and (self.use_bloom_filter or t_seeds._bloom_cache is not None):
            hit_idx = np.flatnonzero(t_seeds.bloom_filter().contains(q_slice))
            if len(hit_idx) == 0 and not (
                mode_enum == AnchorMode.TOP and self.min_score <= 0 and self.min_ungapped_score <= 0
            ):
                return Anchors.empty()
            match_starts = np.zeros(len(q_slice), dtype=np.uint32)
            match_ends = np.zeros(len(q_slice), dtype=np.uint32)
            if len(hit_idx) > 0:
                sub_s, sub_e = Native.find_sorted_ranges_u64(q_slice[hit_idx], t_hashes)
                match_starts[hit_idx], match_ends[hit_idx] = sub_s, sub_e
        else:
            match_starts, match_ends = Native.find_sorted_ranges_u64(q_slice, t_hashes)

        alph = self.matrix.alphabet
        comp_lut = alph.complement_lut if (canonical_both and alph.supports_canonical) else Types.EMPTY_U8
        q_idx, t_idx, scores, offsets, q_pos, t_pos, spans, strands = NativeAlign.search_seeds(
            n_queries,
            query_seeds.offsets,
            query_seeds.lengths,
            q_base,
            q_pos_slice,
            q_st_slice,
            q_seq_lens,
            match_starts,
            match_ends,
            t_seq_indices,
            t_positions,
            t_strands if canonical_both else Types.EMPTY_I8,
            int(mode_enum),
            max(1, min(65535, int(self.k))),
            int(self.min_score),
            int(self.min_ungapped_score),
            float(self.min_coverage),
            bool(self.upper_triangle),
            max(0, int(self.max_occurrences)),
            max(0, int(self.min_self_shift)) if is_self else 0,
            has_seqs,
            q_seqs_eff,
            t_seqs_eff,
            self.matrix.lut,
            comp_lut,
            int(strand_val),
            canonical_both,
            use_diag_votes,
        )
        if len(q_idx) == 0:
            return Anchors.empty()

        anchors = Anchors(
            query_indices=q_idx,
            target_indices=t_idx,
            scores=scores,
            offsets=offsets,
            q_pos=q_pos,
            t_pos=t_pos,
            spans=spans,
            strands=strands,
        )
        if len(anchors) > 0 and self.window > 0 and has_seqs and mode_enum != AnchorMode.ALL:
            assert q_seqs_eff is not None and t_seqs_eff is not None
            return self.refine(anchors, q_seqs_eff, t_seqs_eff, _already_oriented=already_oriented)
        return anchors

    def __call__(
        self,
        query_seeds: Seeds,
        target_seeds: Seeds | None = None,
        *,
        queries: Seqs[Any] | None = None,
        targets: Seqs[Any] | None = None,
        rc_query_seeds: Seeds | None = None,
    ) -> Anchors:
        r"""Match `query_seeds` against `target_seeds` to extract [`Anchors`][baclib.seq.align.anchors.Anchors]."""
        t_seeds = query_seeds if target_seeds is None else target_seeds
        eff_finder = self
        alph = eff_finder.matrix.alphabet
        search_rc = eff_finder.both_strands or rc_query_seeds is not None
        if search_rc and not alph.supports_canonical:
            if eff_finder.min_ungapped_score <= 0 and eff_finder.matrix is SubstitutionMatrix.BLOSUM62:
                eff_finder = eff_finder.replace(matrix=SubstitutionMatrix.DNA)
                alph = Alphabet.DNA
            else:
                raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")

        mode_enum = AnchorMode.resolve(eff_finder.mode)
        q_seqs_eff = queries if queries is not None else (targets if target_seeds is None else None)
        t_seqs_eff = targets if targets is not None else (queries if target_seeds is None else None)
        is_self = (
            target_seeds is None or target_seeds is query_seeds or (q_seqs_eff is not None and q_seqs_eff is t_seqs_eff)
        )
        fwd_strand = int(Strand.FORWARD if alph.supports_canonical else Strand.UNSTRANDED)

        if not search_rc:
            return eff_finder._run_search(
                query_seeds, t_seeds, q_seqs_eff, t_seqs_eff, mode_enum, fwd_strand, is_self, False, False, True
            )

        if rc_query_seeds is None and q_seqs_eff is None:
            raise ValueError("both_strands=True requires `queries` or `rc_query_seeds` to search `-` strand.")

        # Single-pass canonical strand resolution directly inside `bl_search_seeds`!
        if rc_query_seeds is None and query_seeds._is_canonical and t_seeds._is_canonical:
            return eff_finder._run_search(
                query_seeds, t_seeds, q_seqs_eff, t_seqs_eff, mode_enum, fwd_strand, is_self, True, True, False
            )

        fwd_anchors = eff_finder._run_search(
            query_seeds, t_seeds, q_seqs_eff, t_seqs_eff, mode_enum, fwd_strand, is_self, True, False, True
        )
        rc_q_seqs = q_seqs_eff.reverse_complement(alph) if q_seqs_eff is not None else None
        if rc_query_seeds is not None:
            rc_seeds_eff = rc_query_seeds
        else:
            assert rc_q_seqs is not None
            rc_seeds_eff = MinimizerSeeder(alphabet=alph, k=eff_finder.k, w=1, canonical=t_seeds._is_canonical)(
                rc_q_seqs
            )

        rc_anchors = eff_finder._run_search(
            rc_seeds_eff, t_seeds, rc_q_seqs, t_seqs_eff, mode_enum, int(Strand.REVERSE), is_self, True, False, True
        )
        if len(rc_anchors) == 0:
            return fwd_anchors
        if len(fwd_anchors) == 0:
            return rc_anchors
        merged = Anchors.concat((fwd_anchors, rc_anchors))
        if mode_enum == AnchorMode.TOP:
            return merged.top_hits(min_score=max(eff_finder.min_score, 0))
        order = np.lexsort((merged.q_pos, merged.t_pos, -merged.strands, merged.target_indices, merged.query_indices))
        return merged[order]

    def refine(
        self,
        anchors: Anchors,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        window: int | None = None,
        matrix: SubstitutionMatrix | None = None,
        _already_oriented: bool = False,
    ) -> Anchors:
        r"""Refine anchor diagonal `offsets` by scanning `[offset - window, offset + window]` with `matrix`."""
        eff_win = (self.window if self.window > 0 else self.MODAL_DIAG_TOL) if window is None else int(window)
        if len(anchors) == 0 or eff_win <= 0:
            return anchors
        eff_mat = self.matrix if matrix is None else matrix
        if _already_oriented or not np.any(anchors.strands < 0):
            _, refined_offsets = eff_mat.score_diagonals(
                queries,
                targets,
                anchors.query_indices,
                anchors.target_indices,
                anchors.offsets,
                window=eff_win,
            )
        else:
            refined_offsets = anchors.offsets.copy()
            fwd_m = anchors.strands >= 0
            if np.any(fwd_m):
                _, refined_offsets[fwd_m] = eff_mat.score_diagonals(
                    queries,
                    targets,
                    anchors.query_indices[fwd_m],
                    anchors.target_indices[fwd_m],
                    anchors.offsets[fwd_m],
                    window=eff_win,
                )
            rev_m = ~fwd_m
            if np.any(rev_m):
                rc_queries = queries.reverse_complement(eff_mat.alphabet)
                _, refined_offsets[rev_m] = eff_mat.score_diagonals(
                    rc_queries,
                    targets,
                    anchors.query_indices[rev_m],
                    anchors.target_indices[rev_m],
                    anchors.offsets[rev_m],
                    window=eff_win,
                )
        return Anchors(
            anchors.query_indices,
            anchors.target_indices,
            anchors.scores,
            refined_offsets,
            anchors.q_pos,
            anchors.t_pos,
            anchors.spans,
            anchors.strands,
        )
