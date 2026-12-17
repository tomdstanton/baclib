r"""Pairwise sequence alignment SIMD engines (`block-aligner`, `WFA2`, Farrar SW) and relational SoA containers.

This module implements [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner] alongside its
relational Structure-of-Arrays (SoA) result containers
([`PairwiseAlignment`][baclib.seq.align.pairwise.PairwiseAlignment],
[`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments]). Three specialized Rust SIMD
kernels share a unified API:

- **`BLOCK` / `BANDED` (`block-aligner`)**: Adaptive-band or fixed-band affine-gap SIMD dynamic
  programming (Liu & Steinegger, 2023) supporting local, anchor-guided, and piecewise chain-guided
  extension with Z-drop termination.
- **`WFA` (Wavefront Alignment)**: Gap-affine wavefront algorithm (Marco-Sola et al., 2021) whose
  $O(s^2)$ runtime scales with alignment penalty $s$ rather than sequence length, ideal for high-
  identity bacterial reads, plasmids, and strain-level contig comparisons.
- **Farrar striped SIMD Smith-Waterman-Gotoh**: Exact score-only all-pairs matrices
  ([`scores`][baclib.seq.align.pairwise.PairwiseAligner.scores]), two-pass database screening
  ([`search`][baclib.seq.align.pairwise.PairwiseAligner.search]), and composition-matched
  target-shuffled Z-scores ([`zscores`][baclib.seq.align.pairwise.PairwiseAlignments.zscores]).

In microbial genomics, these kernels cover exact variant-preserving read alignment to reference
replicons (`NC_000913.3`), piecewise long-contig alignment across IS-element rearrangements via
`align_chains`, protein ortholog comparison (`dnaA`, `recA`, `wzy`), and direct accumulation into
base-resolution [`Pileups`][baclib.seq.align.pileup.Pileups].

Mathematical formulation:
    Local affine-gap Smith-Waterman-Gotoh DP (Smith & Waterman, 1981; Gotoh, 1982) computes:

    $$
    H_{i,j} = \max\!\bigl\{0,\; H_{i-1,j-1} + S(q_i, t_j),\; E_{i,j},\; F_{i,j}\bigr\}
    $$

    $$
    E_{i,j} = \max\!\bigl\{H_{i,j-1} - o - e,\; E_{i,j-1} - e\bigr\}, \qquad
    F_{i,j} = \max\!\bigl\{H_{i-1,j} - o - e,\; F_{i-1,j} - e\bigr\}
    $$

    During anchor- or chain-guided extension, the Z-drop heuristic (Li, 2018) halts (and optionally
    splits a chain) whenever the score drops below the best prefix score $S_{\max}$ beyond a linear
    gap allowance:

    $$
    S_{\max} - S_{i,j} > Z + e \cdot \bigl|(i - i_{\max}) - (j - j_{\max})\bigr|
    $$

References:
    - Smith, T. F., & Waterman, M. S. (1981). Identification of common molecular subsequences.
      *Journal of Molecular Biology*, 147(1), 195-197.
    - Gotoh, O. (1982). An improved algorithm for matching biological sequences. *Journal of
      Molecular Biology*, 162(3), 705-708.
    - Farrar, M. (2007). Striped Smith-Waterman speeds database searches six times over other SIMD
      implementations. *Bioinformatics*, 23(2), 156-161.
    - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences. *Bioinformatics*,
      34(18), 3094-3100.
    - Marco-Sola, S., Moure, J. C., Moreto, M., & Espinosa, A. (2021). Fast gap-affine pairwise
      alignment using the wavefront algorithm. *Bioinformatics*, 37(4), 456-463.
    - Liu, D., & Steinegger, M. (2023). Block Aligner: an adaptive SIMD-accelerated aligner for
      sequences and position-specific scoring matrices. *Bioinformatics*, 39(8), btad487.

Examples:
    Align forward and reverse-complement DNA reads with one SNP and one deletion across `block` and
    `wfa` modes, inspecting identity and CIGAR output:

    ```python
    from baclib.interval import Strand
    from baclib.seq.align.pairwise import PairwiseAligner
    from baclib.seq.align.score import SubstitutionMatrix
    from baclib.seq.models import Seqs

    ref = b"ACGTACGTACGTACGTACGTGGGGCCCCAAAATTTTACGTACGTACGT"
    read_fwd = b"ACGTACGTATGTACGTACGTGGGCCCCAAAATTTTACGTACGTACGT"
    read_rev = Seqs.from_parts([b"r"], [read_fwd]).reverse_complement()[0].seq.tobytes()

    queries = Seqs.from_parts([b"fwd", b"rev"], [read_fwd, read_rev])
    targets = Seqs.from_parts([b"t0", b"t1"], [ref, ref])

    for mode in ("block", "wfa"):
        aligner = PairwiseAligner(
            matrix=SubstitutionMatrix.DNA,
            gap_open=4,
            gap_extend=2,
            mode=mode,
            emit_cigar=True,
            both_strands=True,
        )
        alns = aligner(queries, targets)
        assert len(alns) == 2
        assert alns[0].query_interval.strand == Strand.FORWARD
        assert alns[1].query_interval.strand == Strand.REVERSE
        assert alns[0].score == alns[1].score
        assert alns[0].mismatches == 1 and alns[0].gaps == 1
        assert alns.has_cigars
    ```
"""

import math
from collections.abc import Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Literal, Self, overload

import numpy as np

from baclib._native.align import NativeAlign
from baclib.interval import Interval, Intervals, Strand
from baclib.pipeline import Tool
from baclib.seq.align.anchors import Anchors
from baclib.seq.align.chaining import Chains
from baclib.seq.align.cigar import Cigar, Cigars
from baclib.seq.align.pileup import Pileups
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class AlignMode(IntEnum):
    r"""Execution kernel modes for [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner] and [`ProfileAligner`][baclib.seq.align.profile.ProfileAligner].

    Selects fixed-width banded SIMD DP (`BANDED = 0`), adaptive SIMD block-aligner DP
    (`BLOCK = 1`), or gap-affine wavefront alignment (`WFA = 2`, sequence-vs-sequence only).
    """

    BANDED = 0
    BLOCK = 1
    WFA = 2

    @classmethod
    def resolve(cls, mode: AlignMode | str, *, allow_wfa: bool = True) -> AlignMode:
        r"""Normalize an `AlignMode` or case-insensitive mode name into an `AlignMode`.

        Args:
            mode: `AlignMode` member or mode string (`'banded'`, `'block'`, or `'wfa'`).
            allow_wfa: Whether `AlignMode.WFA` is permitted (set to `False` by
                [`ProfileAligner`][baclib.seq.align.profile.ProfileAligner]).

        Returns:
            Resolved `AlignMode` enum member.

        Raises:
            ValueError: If `mode` is unrecognized or `mode='wfa'` when `allow_wfa=False`.
        """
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
    r"""Immutable zero-copy cursor for a single relational pairwise sequence alignment.

    Backed by a parent [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch,
    exposing scalar alignment statistics (`query_index`, `target_index`, `score`, `matches`,
    `mismatches`, `gaps`, `mapq`), aligned `query_interval` / `target_interval`, and optional
    [`Cigar`][baclib.seq.align.cigar.Cigar].
    """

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


class PairwiseAlignments(Batch[PairwiseAlignment]):
    r"""Relational Structure-of-Arrays (SoA) batch of pairwise sequence alignments.

    Stores alignment scores, exact edit counts (`matches`, `mismatches`, `gaps`), mapping quality
    (`mapq`), aligned [`Intervals`][baclib.interval.Intervals] on query and target, and optional
    BAM-packed [`Cigars`][baclib.seq.align.cigar.Cigars] in contiguous arrays. Supports direct
    Karlin-Altschul scoring, shuffled Z-scores, $5'$ CIGAR left-normalization, and accumulation
    into base-resolution [`Pileups`][baclib.seq.align.pileup.Pileups].

    Attributes:
        query_indices: 1D `uint32` query sequence index per alignment.
        target_indices: 1D `uint32` target sequence index per alignment.
        scores: 1D `int32` affine-gap alignment score per record.
        matches: 1D `int32` exact matching residue/base count per record.
        mismatches: 1D `int32` aligned mismatch count per record.
        gaps: 1D `int32` total inserted and deleted column count per record.
        mapq: 1D `uint8` Phred-scaled mapping quality (`255` when unavailable).
        query_intervals: Aligned [`Intervals`][baclib.interval.Intervals] on query sequences
            (carrying `Strand.FORWARD`, `Strand.REVERSE`, or `Strand.UNSTRANDED`).
        target_intervals: Aligned [`Intervals`][baclib.interval.Intervals] on target sequences.
        cigars: Optional [`Cigars`][baclib.seq.align.cigar.Cigars] batch (auto-populated with
            unannotated `*` records when omitted).

    Examples:
        Compute percent identity and Karlin-Altschul bitscores for a protein alignment batch:

        ```python
        from baclib.seq.align.pairwise import PairwiseAligner
        from baclib.seq.align.score import SubstitutionMatrix
        from baclib.seq.models import Seqs

        q = Seqs.from_parts([b"recA_a"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQS"])
        t = Seqs.from_parts([b"recA_b"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPDLRQQTEWQS"])
        alns = PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62, emit_cigar=True)(q, t)
        assert float(alns.pidents[0]) == 97.5
        assert float(alns.bitscores(SubstitutionMatrix.BLOSUM62)[0]) > 75.0
        ```
    """

    _input_index_fields: ClassVar[tuple[str, ...]] = ("query_indices", "target_indices")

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

    @property
    def has_cigars(self) -> bool:
        r"""Whether at least one record in `self.cigars` stores non-empty CIGAR operations."""
        return self.cigars.total_elements > 0

    @property
    def pidents(self) -> Types.Float32Array:
        r"""Vectorized BLAST-style percent identity $100 \cdot n_{=} / (n_{=} + n_{\mathrm{X}} + n_{\mathrm{gaps}})$ as `float32`."""
        total = self.matches + self.mismatches + self.gaps
        return np.divide(self.matches * 100.0, total, out=np.zeros(len(self), dtype=np.float32), where=total > 0)

    def bitscores(self, matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62) -> Types.Float32Array:
        r"""Compute Karlin-Altschul bitscores $(\lambda S - \ln K) / \ln 2$ for all alignments.

        Args:
            matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] supplying
                $\lambda$ and $K$.

        Returns:
            1D `float32` array of bitscores aligned with `self`.
        """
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
        r"""Compute composition-matched target-shuffled Z-scores for all alignments.

        For each aligned pair $(q_i, t_i)$ with observed score $S_i$, draws `n_shuffles`
        deterministic `SplitMix64` Fisher-Yates permutations of $t_i$, scores each permutation via
        Farrar striped SIMD Smith-Waterman-Gotoh, and computes:

        $$
        Z_i = \frac{S_i - \mu_{\text{shuf}, i}}{\sigma_{\text{shuf}, i}}
        $$

        Eliminates compositional bias false positives in low-complexity or extreme-GC microbial
        proteins and DNA regions. Runs in parallel in
        $O\!\left(N_{\text{aln}} \cdot N_{\text{shuf}} \cdot L_q L_t / W_{\text{SIMD}}\right)$
        time.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] used for
                scoring shuffled targets.
            gap_open: Affine gap opening penalty $o$.
            gap_extend: Affine gap extension penalty $e$.
            both_strands: If `True`, score shuffled targets on both strands (complement-capable
                alphabets only).
            n_shuffles: Number of target permutations per alignment (`>= 2`).
            seed: Deterministic RNG seed for reproducible permutations.

        Returns:
            1D `float32` array of composition-matched Z-scores aligned with `self`.

        Raises:
            ValueError: If `n_shuffles < 2` or `both_strands=True` on a non-complementable
                alphabet.

        Examples:
            Confirm a homologous protein alignment yields a high shuffled Z-score:

            ```python
            from baclib.seq.align.pairwise import PairwiseAligner
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            seq = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQ"
            q = Seqs.from_parts([b"q"], [seq])
            t = Seqs.from_parts([b"t"], [seq])
            alns = PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62)(q, t)
            zs = alns.zscores(q, t, matrix=SubstitutionMatrix.BLOSUM62, n_shuffles=16, seed=7)
            assert float(zs[0]) > 5.0
            ```
        """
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
        r"""Return a copy of `self` with all non-empty CIGARs left-normalized in $O(L)$.

        Delegates to [`Cigars.left_normalize`][baclib.seq.align.cigar.Cigars.left_normalize] using
        this batch's `query_intervals`, `target_intervals`, `query_indices`, and `target_indices`.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] providing complement
                mapping for reverse-strand alignments.

        Returns:
            New [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch with
            canonically $5'$ left-aligned CIGARs (or `self` unchanged if empty / without CIGARs).
        """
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
        r"""Accumulate base-resolution [`Pileups`][baclib.seq.align.pileup.Pileups] across `targets` from `self`.

        Convenience wrapper forwarding this batch's `cigars`, intervals, pair indices, and `mapq`
        to [`Pileups.from_alignments`][baclib.seq.align.pileup.Pileups.from_alignments]. Requires
        `self.has_cigars == True` to populate non-zero base counts.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.models.Reads]
                batch.
            targets: Reference target [`Seqs`][baclib.seq.models.Seqs] batch.
            pair_ids: Optional 1D `int32` fragment identifiers for paired-end overlap
                deduplication.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] defining pileup column
                symbols.
            min_mapq: Minimum alignment `mapq` required to contribute to the pileup.
            min_baseq: Minimum Phred base quality required to count a base observation.
            min_pident: Minimum alignment identity fraction in `[0.0, 1.0]` required per alignment.
            edge_trim: Number of bases to mask at both ends of each aligned query read.
            default_qual: Default Phred quality assigned when `queries` has no quality scores.

        Returns:
            [`Pileups`][baclib.seq.align.pileup.Pileups] batch covering every target sequence in
            `targets`.

        Examples:
            Build a base pileup directly from CIGAR-annotated pairwise DNA alignments:

            ```python
            from baclib.seq.align.pairwise import PairwiseAligner
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            ref = Seqs.from_parts([b"ref"], [b"ACGTACGTACGTACGT"])
            reads = Seqs.from_parts([b"r1", b"r2"], [b"ACGTACGTACGTACGT", b"ACGTATGTACGTACGT"])
            alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, emit_cigar=True)(
                reads, ref, query_indices=[0, 1], target_indices=[0, 0]
            )
            pile = alns.pileup(reads, ref)
            assert len(pile) == 1
            assert int(pile.depths[5]) == 2
            ```
        """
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
class PairwiseAligner(Tool[tuple[Seqs, Seqs], PairwiseAlignments]):
    r"""High-performance batched pairwise sequence aligner backed by Farrar SIMD, `block-aligner`, and `WFA2`.

    Supports four complementary workflows through a single immutable `Tool` configuration:

    1. **Direct pair or guided alignment (`__call__`)**: 1-to-1, explicit `(query_indices,
       target_indices)`, [`Anchors`][baclib.seq.align.anchors.Anchors]-guided banded/block
       extension, or piecewise [`Chains`][baclib.seq.align.chaining.Chains] alignment.
    2. **Score-only matrix (`scores`)**: Exact Farrar striped SIMD Smith-Waterman-Gotoh scores in
       $O(L_q L_t / W_{\text{SIMD}})$ without traceback allocation.
    3. **All-vs-all database screening (`search` / `.bind_targets()`)**: Two-pass Farrar SIMD score
       filter followed by traceback/CIGAR generation and optional shuffled Z-score filtering on
       survivors. Binding targets via `.bind_targets(db)` routes through `_call_bound` to `search`.
    4. **Chain-guided base alignment (`align_chains`)**: Piecewise extension across
       [`Chains`][baclib.seq.align.chaining.Chains] anchors with optional mid-chain Z-drop
       splitting.

    Attributes:
        matrix: Base [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] (defaults to
            `SubstitutionMatrix.BLOSUM62`).
        gap_open: Affine gap opening penalty $o \ge 0$ (total penalty for length $\ell$ is
            $o + e \cdot \ell$).
        gap_extend: Affine gap extension penalty $e \ge 1$ per residue/base.
        k: Band half-width parameter for `BANDED` mode and anchor-guided diagonal corridors.
        mode: Alignment kernel mode (`'block'`, `'banded'`, `'wfa'`, or
            [`AlignMode`][baclib.seq.align.pairwise.AlignMode]).
        block_size: Initial SIMD block dimension for `block-aligner` adaptive-band DP (`BLOCK`
            mode); automatically grows up to 16,384 when needed.
        z_drop: Z-drop threshold $Z$ halting extension when score drops by more than
            $Z + e \cdot |\Delta i - \Delta j|$ from the peak.
        emit_cigar: Default flag controlling whether packed `=`/`X`/`I`/`D` CIGAR strings are
            reconstructed via traceback.
        both_strands: Default flag enabling forward and reverse-complement alignment for
            complement-capable alphabets (selecting the higher-scoring strand).
        alphabet: Optional target [`Alphabet`][baclib.seq.alphabet.Alphabet] onto which `matrix` is
            projected via [`effective_matrix`][baclib.seq.align.pairwise.PairwiseAligner.effective_matrix].

    References:
        - Smith, T. F., & Waterman, M. S. (1981). Identification of common molecular subsequences.
          *Journal of Molecular Biology*, 147(1), 195-197.
        - Gotoh, O. (1982). An improved algorithm for matching biological sequences. *Journal of
          Molecular Biology*, 162(3), 705-708.
        - Farrar, M. (2007). Striped Smith-Waterman speeds database searches six times over other
          SIMD implementations. *Bioinformatics*, 23(2), 156-161.
        - Marco-Sola, S., Moure, J. C., Moreto, M., & Espinosa, A. (2021). Fast gap-affine pairwise
          alignment using the wavefront algorithm. *Bioinformatics*, 37(4), 456-463.
        - Liu, D., & Steinegger, M. (2023). Block Aligner: an adaptive SIMD-accelerated aligner for
          sequences and position-specific scoring matrices. *Bioinformatics*, 39(8), btad487.

    Examples:
        Run an all-pairs SIMD protein database screen with an $E$-value cutoff:

        ```python
        from baclib.seq.align.pairwise import PairwiseAligner
        from baclib.seq.align.score import SubstitutionMatrix
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.models import Seqs

        p0 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQ"
        db = Seqs.concat([Seqs.from_parts([b"hit0"], [p0]), Seqs.random(Alphabet.AMINO, n_seqs=4, length=64, rng=3)])
        q = Seqs.from_parts([b"q0"], [p0])
        hits = PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62, emit_cigar=True).search(q, db, max_evalue=1e-5)
        assert hits.target_indices.tolist() == [0]
        assert float(hits.pidents[0]) == 100.0
        ```
    """

    streamable: ClassVar[bool] = False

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
        r"""Active [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix], projected onto `self.alphabet` if set."""
        return self.matrix if self.alphabet is None else self.matrix.for_alphabet(self.alphabet)

    def bitscores(self, alignments: PairwiseAlignments) -> Types.Float32Array:
        r"""Compute Karlin-Altschul bitscores $(\lambda S - \ln K) / \ln 2$ using `effective_matrix`.

        Args:
            alignments: [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch
                produced with this aligner's scoring scheme.

        Returns:
            1D `float32` array of bitscores aligned with `alignments`.
        """
        if len(alignments) == 0:
            return Types.EMPTY_F32
        return self.effective_matrix.bitscore(alignments.scores)

    def evalues(
        self,
        alignments: PairwiseAlignments,
        queries: Seqs[Any],
        targets: Seqs[Any],
    ) -> Types.Float64Array:
        r"""Compute Karlin-Altschul $E$-values $E = m N K e^{-\lambda S}$ for `alignments`.

        Args:
            alignments: [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch.
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch providing per-query lengths $m$.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch providing database length
                $N = \sum_j L_{t_j}$.

        Returns:
            1D `float64` array of $E$-values aligned with `alignments`.
        """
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
        r"""Compute composition-matched target-shuffled Z-scores using this aligner's scoring parameters.

        Delegates to [`PairwiseAlignments.zscores`][baclib.seq.align.pairwise.PairwiseAlignments.zscores]
        with `self.effective_matrix`, `self.gap_open`, and `self.gap_extend`.

        Args:
            alignments: [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch.
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            both_strands: Optional override for `self.both_strands`.
            n_shuffles: Number of deterministic target permutations per alignment (`>= 2`).
            seed: Deterministic RNG seed for `SplitMix64` shuffling.

        Returns:
            1D `float32` array of shuffled Z-scores aligned with `alignments`.
        """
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
        r"""Perform batched SIMD pairwise alignment of `queries` against `targets`.

        Dispatches across three alignment paths depending on `guide`:

        - `guide is None`: aligns explicit `(query_indices, target_indices)` pairs (or 1-to-1 pairs
          when indices are omitted) using `self.mode` (`BLOCK`, `BANDED`, or `WFA`).
        - `isinstance(guide, Anchors)`: aligns each anchor's `(query_index, target_index)` pair
          centered on its diagonal `offset` and pre-resolved `strand`.
        - `isinstance(guide, Chains)`: delegates to
          [`align_chains`][baclib.seq.align.pairwise.PairwiseAligner.align_chains] for piecewise
          anchor-to-anchor base alignment.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            guide: Optional [`Anchors`][baclib.seq.align.anchors.Anchors] or
                [`Chains`][baclib.seq.align.chaining.Chains] batch restricting pair selection and
                alignment diagonals.
            query_indices: Optional 1D query indices (only when `guide is None`).
            target_indices: Optional 1D target indices (only when `guide is None`).
            emit_cigar: Optional override for `self.emit_cigar`.
            both_strands: Optional override for `self.both_strands` (ignored when `guide` already
                encodes per-record strands).
            split_on_zdrop: Passed to `align_chains` when `guide` is a `Chains` batch; splits a
                chain into multiple alignments if an inter-anchor extension hits `z_drop`.

        Returns:
            [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch of aligned
            pairs.

        Raises:
            ValueError: If `both_strands=True` or negative-strand `guide` entries are used with a
                non-complementable alphabet, or if `(query_indices, target_indices)` fail bounds or
                length validation.

        Examples:
            Align explicit `(query_indices, target_indices)` pairs in `wfa` mode:

            ```python
            from baclib.seq.align.pairwise import PairwiseAligner
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            q = Seqs.from_parts([b"q0"], [b"ATGCTAGCTAGCGATCGATC"])
            t = Seqs.from_parts([b"t0", b"t1"], [b"ATGCTAGCTAGCGATCGATC", b"ATGCTAGCAAGCGATCGATC"])
            alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, mode="wfa")(
                q, t, query_indices=[0, 0], target_indices=[0, 1]
            )
            assert alns.matches.tolist() == [20, 19]
            assert alns.mismatches.tolist() == [0, 1]
            ```
        """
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
                return NativeAlign.align_batched(
                    queries,
                    targets,
                    n_pairs,
                    True,
                    True,
                    guide.query_indices,
                    guide.target_indices,
                    guide.offsets,
                    guide.strands,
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
                    PairwiseAlignments,
                )
            case None:
                has_idx = query_indices is not None or target_indices is not None
                q_arr, t_arr = SubstitutionMatrix.validate_pairs(
                    query_indices, target_indices, len(queries), len(targets)
                )
                n_pairs = len(q_arr)
                if n_pairs == 0:
                    return PairwiseAlignments.empty()

                return NativeAlign.align_batched(
                    queries,
                    targets,
                    n_pairs,
                    has_idx,
                    False,
                    q_arr if has_idx else None,
                    t_arr if has_idx else None,
                    None,
                    None,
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
                    PairwiseAlignments,
                )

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

        Executes exact affine-gap local DP in $O(L_q L_t / W_{\text{SIMD}})$ per pair without
        storing traceback matrices. When `all_pairs=True`, fills a 2D
        `(len(queries), len(targets))` `int32` score matrix directly inside Rust without
        materializing $N_q \times N_t$ index arrays in Python; otherwise scores explicit
        `(query_indices, target_indices)` pairs (or 1-to-1 pairs when indices are omitted).

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            query_indices: Optional 1D query indices (mutually exclusive with `all_pairs=True`).
            target_indices: Optional 1D target indices (mutually exclusive with `all_pairs=True`).
            all_pairs: If `True`, compute the full Cartesian `(len(queries), len(targets))` score
                matrix.
            both_strands: Optional override for `self.both_strands` (takes the maximum score across
                `+` and `-` strands).

        Returns:
            2D `(len(queries), len(targets))` `int32` array when `all_pairs=True`, or 1D `int32`
            array of pair scores otherwise.

        Raises:
            ValueError: If `both_strands=True` on a non-complementable alphabet, if `all_pairs=True`
                is combined with explicit indices, or if explicit indices are invalid.

        Examples:
            Compute an all-pairs `BLOSUM62` local score matrix across three protein sequences:

            ```python
            from baclib.seq.align.pairwise import PairwiseAligner
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts([b"a", b"b", b"c"], [b"MKVLWAALL", b"MKVLWVALL", b"DDDDDDDDD"])
            mat = PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62).scores(seqs, seqs, all_pairs=True)
            assert mat.shape == (3, 3)
            assert int(mat[0, 0]) > int(mat[0, 1]) > int(mat[0, 2])
            ```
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
                None,
                None,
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

        NativeAlign.align_scores(
            queries,
            targets,
            False,
            n_pairs,
            has_idx,
            q_arr if has_idx else None,
            t_arr if has_idx else None,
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
        r"""Screen `queries x targets` via two-pass Farrar striped SIMD Smith-Waterman and traceback.

        Pass 1 computes exact score-only Farrar striped SIMD Smith-Waterman-Gotoh scores against
        per-query integer score floors derived from the strictest of `min_score`, `min_bitscore`,
        and `max_evalue` (inverted analytically from $E = m N K e^{-\lambda S}$). Pass 2 runs
        optional shuffled Z-score filtering and SIMD traceback/CIGAR reconstruction strictly on
        surviving pairs, keeping memory proportional to hit count rather than $N_q \times N_t$.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target database [`Seqs`][baclib.seq.models.Seqs] batch.
            min_score: Minimum raw alignment score (`>= 1`).
            min_bitscore: Optional minimum Karlin-Altschul bitscore threshold.
            max_evalue: Optional maximum Karlin-Altschul $E$-value threshold (computed against total
                database length $\sum_j L_{t_j}$).
            max_hits: Optional cap on the highest-scoring targets retained per query (`>= 1`).
            min_zscore: Optional minimum target-shuffled Z-score threshold evaluated on Pass 1
                survivors.
            n_shuffles: Number of target permutations per candidate when `min_zscore` is set
                (`>= 2`).
            seed: Deterministic RNG seed for shuffled Z-scores.
            exclude_self: If `True`, skip diagonal pairs where `query_index == target_index`.
            emit_cigar: Optional override for `self.emit_cigar`.
            both_strands: Optional override for `self.both_strands`.

        Returns:
            [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch of surviving
            hits ordered per query by descending score.

        Raises:
            ValueError: If `max_hits < 1`, `n_shuffles < 2` with `min_zscore` enabled, or
                `both_strands=True` on a non-complementable alphabet.

        Examples:
            Bind a target database with `.bind_targets()` (which delegates to `search`) and query
            for top homologs:

            ```python
            from baclib.seq.align.pairwise import PairwiseAligner
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            db = Seqs.from_parts([b"g1", b"g2"], [b"ATGCTAGCTAGCGATCGATCG", b"GGGGGGGGGGGGGGGGGGGGG"])
            q = Seqs.from_parts([b"q1"], [b"ATGCTAGCTAGCGATCGATCG"])
            bound = PairwiseAligner(matrix=SubstitutionMatrix.DNA).bind_targets(db)
            hits = bound(q)
            assert len(hits) >= 1 and int(hits.target_indices[0]) == 0
            ```
        """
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
        return NativeAlign.align_search(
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
            PairwiseAlignments,
        )

    def _call_bound(self, queries: Seqs[Any], targets: Seqs[Any]) -> PairwiseAlignments:
        return self.search(queries, targets)

    def align_chains(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        chains: Chains,
        *,
        emit_cigar: bool | None = None,
        split_on_zdrop: bool = True,
    ) -> PairwiseAlignments:
        r"""Perform piecewise anchor-guided base alignment across collinear `chains`.

        Connects consecutive anchor seeds within each chain using banded/block affine-gap SIMD
        alignment and extends outward from both chain termini using Z-drop termination. When
        `split_on_zdrop=True`, any inter-anchor gap that triggers `self.z_drop` (such as a large
        translocation or unaligned mobile island) cleanly splits the chain into separate collinear
        alignments rather than forcing a low-identity bridge.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            chains: Input [`Chains`][baclib.seq.align.chaining.Chains] batch produced by
                [`Chainer`][baclib.seq.align.chaining.Chainer].
            emit_cigar: Optional override for `self.emit_cigar`.
            split_on_zdrop: If `True`, split a chain whenever an inter-anchor extension hits
                `self.z_drop`.

        Returns:
            [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch carrying
            base-level coordinates, scores, `mapq` inherited from `chains`, and optional CIGARs.

        Raises:
            ValueError: If `chains` contains reverse-strand intervals while `effective_matrix` uses
                a non-complementable alphabet.

        Examples:
            Chain seed hits across a mutated bacterial contig and reconstruct a base-level CIGAR:

            ```python
            from baclib.seq.align.anchors import AnchorFinder
            from baclib.seq.align.chaining import Chainer
            from baclib.seq.align.pairwise import PairwiseAligner
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.kmers.seeds import MinimizerSeeder
            from baclib.seq.models import Seqs

            t = Seqs.from_parts([b"t"], [b"ACGTACGTACGTGGGGCCCCAAAATTTTACGTACGTACGTACGT"])
            q = Seqs.from_parts([b"q"], [b"ACGTACGTACGTGGGCCCCAAAATTTTACGTACGTACGTACGT"])
            seeder = MinimizerSeeder(k=7, w=2)
            anchors = AnchorFinder(k=7, mode="all", matrix=SubstitutionMatrix.DNA)(seeder(q), seeder(t))
            chains = Chainer(min_cnt=2, min_score=10)(anchors, queries=q, primary_only=True)
            alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, emit_cigar=True).align_chains(
                q, t, chains
            )
            assert len(alns) == 1 and alns[0].gaps == 1 and alns.has_cigars
            ```
        """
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

        return NativeAlign.align_chains(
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
            PairwiseAlignments,
        )
