r"""Position-specific `ProfileAligner` (`Profiles` / `Motifs` x `Seqs` via `block-aligner` `AAProfile`) and iterative `search`."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from baclib.hashing import SplitMix64
from baclib.interval import Strand
from baclib.native.align import NativeAlign
from baclib.seq.align.anchors import AnchorFinder, AnchorMode, Anchors
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pairwise import AlignMode, PairwiseAlignments
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder, ProfileSeeder
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs, Profiles
from baclib.struct import Struct
from baclib.types import Types


@dataclass(frozen=True, slots=True)
class ProfileAligner(Struct):
    r"""Position-specific `block-aligner` SIMD PSSM aligner and iterative `MMseqs2`-style profile search engine."""

    matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62
    gap_open: int = 11
    gap_extend: int = 1
    k: int = 20
    mode: AlignMode | Literal["block", "banded"] = "block"
    block_size: int = 32
    z_drop: int = 100
    emit_cigar: bool = False
    both_strands: bool = False

    def __post_init__(self) -> None:
        if self.gap_open < 0 or self.gap_extend < 1:
            raise ValueError(f"Expected gap_open >= 0 and gap_extend >= 1, got ({self.gap_open}, {self.gap_extend}).")
        if self.k < 1 or self.block_size < 1:
            raise ValueError("k and block_size must be >= 1.")
        AlignMode.resolve(self.mode, allow_wfa=False)

    def _score_scale(self, queries: Motifs[Any], eff_mat: SubstitutionMatrix) -> float:
        if isinstance(queries, Profiles):
            return queries.score_scale
        return 1.0 / max(float(eff_mat.lambda_), 1e-6)

    def bitscores(self, alignments: PairwiseAlignments, queries: Motifs[Any] | None = None) -> Types.Float32Array:
        r"""Compute Karlin-Altschul bitscores $(\lambda S - \ln K) / \ln 2$ for `alignments`."""
        if len(alignments) == 0:
            return Types.EMPTY_F32
        if isinstance(queries, Profiles):
            lam = queries.lambda_
            ln_k = float(np.log(max(queries.karlin_k, 1e-12)))
            return ((alignments.scores.astype(np.float64) * lam - ln_k) / SubstitutionMatrix.LN_2).astype(np.float32)
        eff_mat = self.matrix.for_alphabet(queries.alphabet) if queries is not None else self.matrix
        return eff_mat.bitscore(alignments.scores)

    def evalues(
        self,
        alignments: PairwiseAlignments,
        queries: Motifs[Any] | Seqs[Any],
        targets: Seqs[Any],
    ) -> Types.Float64Array:
        r"""Compute Karlin-Altschul $E$-values for `alignments` given `queries` and `targets` lengths."""
        if len(alignments) == 0:
            return Types.EMPTY_F64
        q_lens = queries.lengths[alignments.query_indices]
        db_tot = max(1, int(np.sum(targets.lengths)))
        if isinstance(queries, Profiles):
            lam = queries.lambda_
            ln_k = float(np.log(max(queries.karlin_k, 1e-12)))
            space = np.maximum(1.0, q_lens.astype(np.float64)) * float(db_tot)
            log_e = np.log(space) + ln_k - lam * alignments.scores.astype(np.float64)
            return np.exp(np.clip(log_e, -700.0, 700.0))
        alph = queries.alphabet if isinstance(queries, Motifs) else self.matrix.alphabet
        return self.matrix.for_alphabet(alph).evalue(alignments.scores, q_lens, db_tot)

    def __call__(
        self,
        queries: Motifs[Any],
        targets: Seqs[Any],
        guide: Anchors | None = None,
        *,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        emit_cigar: bool | None = None,
        both_strands: bool | None = None,
    ) -> PairwiseAlignments:
        r"""Align `queries` (`Motifs` or `Profiles`) against `targets` (`Seqs`) via `block-aligner` SIMD `AAProfile`."""
        eff_cigar = self.emit_cigar if emit_cigar is None else bool(emit_cigar)
        eff_both = self.both_strands if both_strands is None else bool(both_strands)
        alph = queries.alphabet
        if eff_both and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")

        eff_mat = self.matrix.for_alphabet(alph)
        scale = self._score_scale(queries, eff_mat)
        mode_id = int(AlignMode.resolve(self.mode, allow_wfa=False))
        def_st = int(Strand.FORWARD if alph.supports_canonical else Strand.UNSTRANDED)
        comp_lut = alph.complement_lut if alph.supports_canonical else None

        match guide:
            case Anchors():
                n_pairs = len(guide)
                if n_pairs == 0 or len(queries) == 0 or len(targets) == 0:
                    return PairwiseAlignments.empty()
                if np.any(guide.strands < 0) and not alph.supports_canonical:
                    raise ValueError(f"Reverse-strand Anchors require a complement-capable alphabet, got {alph}.")
                unpacked = NativeAlign.profile_align_batched(
                    self,
                    queries,
                    targets,
                    comp_lut=comp_lut,
                    score_scale=scale,
                    unknown_score=eff_mat.unknown_score,
                    n_pairs=n_pairs,
                    has_indices=True,
                    is_seeded=True,
                    pair_q_idx=guide.query_indices,
                    pair_t_idx=guide.target_indices,
                    diag_offsets=guide.offsets,
                    anchor_strands=guide.strands,
                    mode_id=mode_id,
                    emit_cigar=eff_cigar,
                    both_strands=False,
                    default_strand=def_st,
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

                unpacked = NativeAlign.profile_align_batched(
                    self,
                    queries,
                    targets,
                    comp_lut=comp_lut,
                    score_scale=scale,
                    unknown_score=eff_mat.unknown_score,
                    n_pairs=n_pairs,
                    has_indices=has_idx,
                    is_seeded=False,
                    pair_q_idx=q_arr if has_idx else None,
                    pair_t_idx=t_arr if has_idx else None,
                    diag_offsets=None,
                    anchor_strands=None,
                    mode_id=mode_id,
                    emit_cigar=eff_cigar,
                    both_strands=eff_both,
                    default_strand=def_st,
                )
                return PairwiseAlignments._from_native(unpacked)

    def search(
        self,
        queries: Seqs[Any] | Motifs[Any],
        targets: Seqs[Any],
        *,
        num_iterations: int = 1,
        max_evalue: float = 1e-3,
        seed_alphabet: Alphabet | None = None,
        seed_k: int | None = None,
        min_seed_score: float | None = None,
        max_kmer_per_pos: int = 32,
        pseudocount_beta: float = 10.0,
        comp_bias: bool = True,
        emit_cigar: bool | None = None,
    ) -> PairwiseAlignments:
        r"""Run `MMseqs2`-style seeded profile search with up to `num_iterations` profile-enrichment passes."""
        if num_iterations < 1:
            raise ValueError(f"num_iterations must be >= 1, got {num_iterations}.")
        if len(queries) == 0 or len(targets) == 0:
            return PairwiseAlignments.empty()

        eff_cigar = self.emit_cigar if emit_cigar is None else bool(emit_cigar)
        if isinstance(queries, Seqs):
            eff_mat = self.matrix
            alph = eff_mat.alphabet
            seed_query_seqs = queries
            cur_profiles = Profiles.from_seqs(
                queries,
                matrix=eff_mat,
                gap_open=self.gap_open,
                pseudocount_beta=pseudocount_beta,
                comp_bias=comp_bias,
            )
        else:
            alph = queries.alphabet
            eff_mat = self.matrix.for_alphabet(alph)
            cur_profiles = (
                queries
                if isinstance(queries, Profiles)
                else Profiles.from_motifs(queries, gap_open=self.gap_open, matrix=eff_mat)
            )
            seed_query_seqs = cur_profiles.consensus()

        eff_both = self.both_strands
        if eff_both and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")

        s_alph = seed_alphabet if seed_alphabet is not None else (Alphabet.MMSEQS if alph is Alphabet.AMINO else alph)
        s_k = (
            int(seed_k)
            if seed_k is not None
            else (7 if s_alph is Alphabet.MMSEQS else (9 if alph is Alphabet.DNA else 6))
        )
        s_min = float(min_seed_score) if min_seed_score is not None else (5.5 if s_alph is Alphabet.MMSEQS else 6.5)

        p_seeder = ProfileSeeder(
            alphabet=None if s_alph is alph else s_alph,
            hasher=SplitMix64,
            k=s_k,
            min_score=s_min,
            max_kmer_per_pos=max_kmer_per_pos,
            canonical=False,
        )
        t_seeds = MinimizerSeeder(
            alphabet=s_alph,
            hasher=SplitMix64,
            k=s_k,
            w=1,
            canonical=False,
            sort_by_hash=True,
        )(targets)

        finder = AnchorFinder(
            k=s_k,
            min_score=1,
            min_ungapped_score=0,
            window=0,
            mode=AnchorMode.AGGREGATE,
            matrix=eff_mat,
            both_strands=eff_both,
        )

        hits = PairwiseAlignments.empty()
        for it in range(num_iterations):
            is_last = it + 1 == num_iterations
            need_cig = eff_cigar or not is_last
            q_seeds = p_seeder(cur_profiles)
            rc_q_seeds = p_seeder(cur_profiles.reverse_complement()) if eff_both else None
            anchors = finder(q_seeds, t_seeds, rc_query_seeds=rc_q_seeds)
            if len(anchors) == 0:
                hits = PairwiseAlignments.empty()
                break
            alns = self(cur_profiles, targets, guide=anchors, emit_cigar=need_cig)
            evs = self.evalues(alns, cur_profiles, targets)
            keep = (alns.scores > 0) & (evs <= float(max_evalue))
            hits = alns.filter(keep)
            if is_last or len(hits) == 0:
                break
            cur_profiles = Profiles.from_alignments(
                seed_query_seqs,
                targets,
                hits,
                matrix=eff_mat,
                gap_open=self.gap_open,
                pseudocount_beta=pseudocount_beta,
                comp_bias=comp_bias,
            )

        if len(hits) == 0:
            return hits
        if not eff_cigar and hits.has_cigars:
            hits = hits.replace(cigars=Cigars.unannotated(len(hits)))
        evs_final = self.evalues(hits, cur_profiles, targets)
        order = np.lexsort((-hits.scores, evs_final, hits.query_indices))
        return hits[order]
