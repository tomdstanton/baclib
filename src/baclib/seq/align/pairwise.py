r"""Pairwise sequence alignment SIMD engines (`PairwiseAligner`, `PairwiseSearcher`) and alignment containers.

Provides [`PairwiseAligner`][baclib.seq.align.pairwise.PairwiseAligner] for direct, anchor-guided,
and chain-guided alignment and [`PairwiseSearcher`][baclib.seq.align.pairwise.PairwiseSearcher] for
all-vs-all database screening, alongside their result containers
([`PairwiseAlignment`][baclib.seq.align.pairwise.PairwiseAlignment],
[`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments]). Three
[Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
kernels back these engines:

- **Adaptive or fixed-band DP ([block-aligner](https://github.com/Daniel-Liu-c0deb0t/block-aligner))**:
  Affine-gap local, anchor-guided, and piecewise chain-guided extension (Liu & Steinegger, 2023)
  with [Minimap2](https://github.com/lh3/minimap2)-style Z-drop termination (Li, 2018).
- **[Wavefront alignment (WFA2)](https://github.com/smarco/WFA2-lib)**: Gap-affine wavefront
  algorithm (Marco-Sola et al., 2021) scaling in $O(s^2)$ with alignment penalty $s$ rather than
  sequence length, suited to high-identity reads, plasmids, and strain-level contigs.
- **Farrar striped SIMD [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm)**:
  Exact affine-gap local DP (Smith & Waterman, 1981; Gotoh, 1982; Farrar, 2007) for two-pass
  database screening ([`PairwiseSearcher`][baclib.seq.align.pairwise.PairwiseSearcher]) and
  composition-matched target-shuffled Z-scores
  ([`zscores`][baclib.seq.align.pairwise.PairwiseAlignments.zscores]).

Together these kernels support read alignment to reference replicons (such as NC_000913.3),
piecewise contig alignment via `Chains`, protein ortholog comparison (dnaA, recA, wzy), and
base-resolution [`Pileups`][baclib.seq.align.pileup.Pileups] accumulation.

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
    Align forward and reverse-complement DNA reads with one SNP and one deletion across
    `mode="block"` and `mode="wfa"`, inspecting identity and
    [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) output:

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
from typing import Any, ClassVar, Literal

import numpy as np

from baclib._native.align import NativeAlign
from baclib.interval import Interval, Intervals, Strand
from baclib.pipeline import Tool
from baclib.seq.align.anchors import Anchors
from baclib.seq.align.base import AlignedBase
from baclib.seq.align.chaining import Chains
from baclib.seq.align.cigar import Cigar, Cigars
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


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
        query_index: int,
        target_index: int,
        score: int,
        matches: int,
        mismatches: int,
        gaps: int,
        query_interval: Interval,
        target_interval: Interval,
        cigar: Cigar | None = None,
        *,
        mapq: int = 255,
    ) -> None:
        self._bind_row(
            query_indices=query_index,
            target_indices=target_index,
            scores=score,
            matches=matches,
            mismatches=mismatches,
            gaps=gaps,
            query_intervals=query_interval.to_batch(),
            target_intervals=target_interval.to_batch(),
            mapq=max(0, min(int(mapq), 255)),
            cigars=Cigars.unannotated(1) if cigar is None else cigar.to_batch(),
        )


class PairwiseAlignments(Batch[PairwiseAlignment], AlignedBase):
    r"""Batch of pairwise sequence alignments.

    Stores alignment scores, exact edit counts (`matches`, `mismatches`, `gaps`), aligned
    [`Intervals`][baclib.interval.Intervals] on query and target,
    [Phred-scaled](https://en.wikipedia.org/wiki/Phred_quality_score) mapping quality (`mapq`), and
    BAM-packed [`Cigars`][baclib.seq.align.cigar.Cigars] in contiguous arrays. Supports
    Karlin-Altschul scoring, shuffled Z-scores, and [`Pileups`][baclib.seq.align.pileup.Pileups]
    accumulation.

    Attributes:
        query_indices: Query sequence index per alignment.
        target_indices: Target sequence index per alignment.
        scores: Affine-gap alignment score per record.
        matches: Exact matching residue or base count per record.
        mismatches: Aligned mismatch count per record.
        gaps: Total inserted and deleted column count per record.
        query_intervals: Aligned [`Intervals`][baclib.interval.Intervals] on query sequences.
        target_intervals: Aligned [`Intervals`][baclib.interval.Intervals] on target sequences.
        mapq: Phred-scaled mapping quality (defaults to 255 when omitted).
        cigars: [`Cigars`][baclib.seq.align.cigar.Cigars] batch (populated with unannotated *
            records when omitted).

    Examples:
        Compute fractional identity and Karlin-Altschul bitscores for a protein alignment batch:

        ```python
        from baclib.seq.align.pairwise import PairwiseAligner
        from baclib.seq.align.score import SubstitutionMatrix
        from baclib.seq.models import Seqs

        q = Seqs.from_parts([b"recA_a"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQS"])
        t = Seqs.from_parts([b"recA_b"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPDLRQQTEWQS"])
        alns = PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62, emit_cigar=True)(q, t)
        assert abs(float(alns.fidents[0]) - 0.975) < 1e-6
        assert float(alns.bitscores(SubstitutionMatrix.BLOSUM62)[0]) > 75.0
        ```
    """

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    scores: Types.Int32Array
    matches: Types.Int32Array
    mismatches: Types.Int32Array
    gaps: Types.Int32Array
    query_intervals: Intervals
    target_intervals: Intervals
    mapq: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    cigars: Cigars = field(default_factory=Cigars.empty)

    def __post_init__(self) -> None:
        n = len(self.scores)
        if n > 0:
            if len(self.mapq) == 0:
                object.__setattr__(self, "mapq", np.full(n, 255, dtype=np.uint8))
            if len(self.cigars) == 0:
                object.__setattr__(self, "cigars", Cigars.unannotated(n))

    def bitscores(self, matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62) -> Types.Float32Array:
        r"""Compute Karlin-Altschul bitscores $(\lambda S - \ln K) / \ln 2$ for all alignments.

        Args:
            matrix: [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] supplying
                $\lambda$ and $K$.

        Returns:
            Bitscores aligned with `self`.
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
        deterministic SplitMix64 Fisher-Yates permutations of $t_i$, scores each permutation via
        Farrar striped [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
        [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) DP, and
        computes $Z_i = (S_i - \mu_{\mathrm{shuf}, i}) / \sigma_{\mathrm{shuf}, i}$. This discounts
        compositional bias false positives in low-complexity or extreme-GC regions. Runs in
        parallel in $O\!\left(N_{\mathrm{aln}} \cdot N_{\mathrm{shuf}} \cdot L_q L_t / W_{\mathrm{SIMD}}\right)$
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
            n_shuffles: Number of target permutations per alignment (at least 2).
            seed: Deterministic RNG seed for reproducible permutations.

        Returns:
            Composition-matched Z-scores aligned with `self`.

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


# Engines --------------------------------------------------------------------------------------------------------------
class PairwiseAligner(Tool[tuple[Seqs, Seqs], PairwiseAlignments]):
    r"""Batched pairwise sequence aligner backed by [block-aligner](https://github.com/Daniel-Liu-c0deb0t/block-aligner) and [WFA2](https://github.com/smarco/WFA2-lib).

    Aligns 1-to-1 pairs, explicit `(query_indices, target_indices)` pairs,
    [`Anchors`][baclib.seq.align.anchors.Anchors]-guided diagonal corridors, or piecewise
    [`Chains`][baclib.seq.align.chaining.Chains] backbones via `__call__`. For all-vs-all database
    screening with bitscore, $E$-value, or Z-score filtering, use
    [`PairwiseSearcher`][baclib.seq.align.pairwise.PairwiseSearcher].

    Attributes:
        matrix: Base [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix].
        gap_open: Affine gap opening penalty $o \ge 0$ (total penalty for length $\ell$ is
            $o + e \cdot \ell$).
        gap_extend: Affine gap extension penalty $e \ge 1$ per residue or base.
        k: Band half-width for fixed-width banded mode and anchor-guided diagonal corridors.
        mode: Alignment kernel selecting adaptive-band block-aligner DP, fixed-width banded DP, or
            WFA2 gap-affine wavefront alignment.
        block_size: Initial SIMD block dimension for adaptive-band block-aligner DP; grows up to
            16,384 when needed.
        z_drop: Z-drop threshold $Z$ halting extension when score drops by more than
            $Z + e \cdot |\Delta i - \Delta j|$ from the peak.
        emit_cigar: Reconstruct packed extended CIGAR operations via traceback.
        both_strands: Align both forward and reverse-complement strands on complement-capable
            alphabets, selecting the higher-scoring strand.
        split_on_zdrop: Split a guided [`Chains`][baclib.seq.align.chaining.Chains] backbone into
            separate alignments whenever an inter-anchor extension hits `z_drop`.
        alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet] onto which `matrix` is
            projected via [`effective_matrix`][baclib.seq.align.pairwise.PairwiseAligner.effective_matrix].

    References:
        - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences. *Bioinformatics*,
          34(18), 3094-3100.
        - Marco-Sola, S., Moure, J. C., Moreto, M., & Espinosa, A. (2021). Fast gap-affine pairwise
          alignment using the wavefront algorithm. *Bioinformatics*, 37(4), 456-463.
        - Liu, D., & Steinegger, M. (2023). Block Aligner: an adaptive SIMD-accelerated aligner for
          sequences and position-specific scoring matrices. *Bioinformatics*, 39(8), btad487.
    """

    type Mode = Literal["block", "banded", "wfa"]
    _MODE_OPCODES: ClassVar[dict[str, int]] = {"banded": 0, "block": 1, "wfa": 2}

    matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62
    gap_open: int = 11
    gap_extend: int = 1
    k: int = 20
    mode: Mode = "block"
    block_size: int = 32
    z_drop: int = 100
    emit_cigar: bool = False
    both_strands: bool = False
    split_on_zdrop: bool = True
    alphabet: Alphabet | None = None

    @classmethod
    def _resolve_mode(cls, mode: str) -> int:
        if not isinstance(mode, str) or (mode_id := cls._MODE_OPCODES.get(mode)) is None:
            raise ValueError(f"Unsupported alignment mode: {mode!r}. Expected one of {tuple(cls._MODE_OPCODES)}.")
        return mode_id

    def __post_init__(self) -> None:
        if self.gap_open < 0 or self.gap_extend < 1:
            raise ValueError(f"Expected gap_open >= 0 and gap_extend >= 1, got ({self.gap_open}, {self.gap_extend}).")
        if self.k < 1 or self.block_size < 1:
            raise ValueError("k and block_size must be >= 1.")
        self._resolve_mode(self.mode)

    @property
    def effective_matrix(self) -> SubstitutionMatrix:
        r"""Active [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix], projected onto `self.alphabet` if set."""
        return self.matrix if self.alphabet is None else self.matrix.for_alphabet(self.alphabet)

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
        split_on_zdrop: bool | None = None,
    ) -> PairwiseAlignments:
        r"""Perform batched [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) pairwise alignment of `queries` against `targets`.

        Dispatches across three alignment paths depending on `guide`:

        - `guide is None`: aligns explicit `(query_indices, target_indices)` pairs (or 1-to-1 pairs
          when indices are omitted) using `self.mode`.
        - `isinstance(guide, Anchors)`: aligns each anchor's `(query_index, target_index)` pair
          centered on its diagonal `offset` and pre-resolved `strand`.
        - `isinstance(guide, Chains)`: performs piecewise anchor-to-anchor base alignment across
          collinear chains with optional mid-chain Z-drop splitting, inheriting `mapq` from `guide`.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            guide: [`Anchors`][baclib.seq.align.anchors.Anchors] or
                [`Chains`][baclib.seq.align.chaining.Chains] batch restricting pair selection and
                alignment diagonals.
            query_indices: Query indices (used when `guide is None`).
            target_indices: Target indices (used when `guide is None`).
            emit_cigar: Override for `self.emit_cigar`.
            both_strands: Override for `self.both_strands` (ignored when `guide` already encodes
                per-record strands).
            split_on_zdrop: Override for `self.split_on_zdrop` when `guide` is a `Chains` batch.

        Returns:
            [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch of aligned
            pairs.

        Raises:
            ValueError: If `both_strands=True` or negative-strand `guide` entries are used with a
                non-complementable alphabet, or if `(query_indices, target_indices)` fail bounds or
                length validation.

        Examples:
            Align explicit `(query_indices, target_indices)` pairs with `mode="wfa"`:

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
        eff_split = self.split_on_zdrop if split_on_zdrop is None else bool(split_on_zdrop)
        eff_mat = self.effective_matrix
        alph = eff_mat.alphabet
        if eff_both and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")
        is_st = alph.supports_canonical
        comp_lut = alph.complement_lut if is_st else Alphabet.DNA.complement_lut

        match guide:
            case Chains():
                if len(guide) == 0 or len(queries) == 0 or len(targets) == 0:
                    return PairwiseAlignments.empty()
                if np.any(guide.query_intervals.strands < 0) and not is_st:
                    raise ValueError(f"Reverse-strand Chains require a complement-capable alphabet, got {alph}.")
                return NativeAlign.align_chains(
                    queries,
                    targets,
                    guide,
                    eff_mat.lut,
                    comp_lut,
                    int(self.gap_open),
                    int(self.gap_extend),
                    int(self.k),
                    int(self.block_size),
                    int(self.z_drop),
                    eff_cigar,
                    eff_split,
                    is_st,
                    PairwiseAlignments,
                )
            case Anchors():
                n_pairs = len(guide)
                if n_pairs == 0 or len(queries) == 0 or len(targets) == 0:
                    return PairwiseAlignments.empty()
                if np.any(guide.strands < 0) and not is_st:
                    raise ValueError(f"Reverse-strand Anchors require a complement-capable alphabet, got {alph}.")
                mode_id = self._resolve_mode(self.mode)
                def_st = int(Strand.FORWARD if is_st else Strand.UNSTRANDED)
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
                q_arr, t_arr = Cigars.validate_pairs(query_indices, target_indices, len(queries), len(targets))
                n_pairs = len(q_arr)
                if n_pairs == 0:
                    return PairwiseAlignments.empty()
                mode_id = self._resolve_mode(self.mode)
                def_st = int(Strand.FORWARD if is_st else Strand.UNSTRANDED)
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


class PairwiseSearcher(Tool[tuple[Seqs, Seqs], PairwiseAlignments]):
    r"""Two-pass all-vs-all Farrar striped [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) database search engine.

    Pass 1 computes exact score-only Farrar striped SIMD Smith-Waterman scores against per-query
    integer score floors derived from the strictest of `min_score`, `min_bitscore`, and
    `max_evalue` (inverted analytically from $E = m N K e^{-\lambda S}$). Pass 2 runs optional
    target-shuffled Z-score filtering and SIMD traceback/[CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)
    reconstruction strictly on surviving pairs, keeping memory proportional to hit count rather
    than $N_q \times N_t$. Bind a target database via `.bind_targets(db)` for streaming search.

    Attributes:
        matrix: Base [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix].
        gap_open: Affine gap opening penalty ($o \ge 0$).
        gap_extend: Affine gap extension penalty ($e \ge 1$) per residue or base.
        k: Band half-width for traceback refinement.
        block_size: Initial SIMD block dimension for traceback alignment.
        z_drop: Z-drop termination threshold for traceback alignment.
        min_score: Minimum raw alignment score (at least 1).
        min_bitscore: Minimum Karlin-Altschul bitscore threshold.
        max_evalue: Maximum Karlin-Altschul $E$-value threshold evaluated against total database
            length $\sum_j L_{t_j}$.
        max_hits: Cap on the highest-scoring targets retained per query (at least 1).
        min_zscore: Minimum target-shuffled Z-score threshold evaluated on Pass 1 survivors.
        n_shuffles: Number of target permutations per candidate when `min_zscore` is set (at least
            2).
        seed: Deterministic RNG seed for shuffled Z-scores.
        exclude_self: If `True`, skip diagonal pairs where `query_index == target_index`.
        emit_cigar: Reconstruct packed extended CIGAR operations via traceback.
        both_strands: Search both forward and reverse-complement strands on complement-capable
            alphabets.
        alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet] onto which `matrix` is
            projected via `effective_matrix`.

    References:
        - Smith, T. F., & Waterman, M. S. (1981). Identification of common molecular subsequences.
          *Journal of Molecular Biology*, 147(1), 195-197.
        - Gotoh, O. (1982). An improved algorithm for matching biological sequences. *Journal of
          Molecular Biology*, 162(3), 705-708.
        - Farrar, M. (2007). Striped Smith-Waterman speeds database searches six times over other SIMD
          implementations. *Bioinformatics*, 23(2), 156-161.

    Examples:
        Run an all-pairs SIMD protein database screen with an $E$-value cutoff:

        ```python
        from baclib.seq.align.pairwise import PairwiseSearcher
        from baclib.seq.align.score import SubstitutionMatrix
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.models import Seqs

        p0 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQ"
        db = Seqs.concat([Seqs.from_parts([b"hit0"], [p0]), Seqs.random(Alphabet.AMINO, n_seqs=4, length=64, seed=3)])
        q = Seqs.from_parts([b"q0"], [p0])
        hits = PairwiseSearcher(matrix=SubstitutionMatrix.BLOSUM62, max_evalue=1e-5, emit_cigar=True)(q, db)
        assert hits.target_indices.tolist() == [0]
        assert float(hits.fidents[0]) == 1.0
        ```
    """

    matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62
    gap_open: int = 11
    gap_extend: int = 1
    k: int = 20
    block_size: int = 32
    z_drop: int = 100
    min_score: int = 1
    min_bitscore: float | None = None
    max_evalue: float | None = None
    max_hits: int | None = None
    min_zscore: float | None = None
    n_shuffles: int = 64
    seed: int = 42
    exclude_self: bool = False
    emit_cigar: bool = False
    both_strands: bool = False
    alphabet: Alphabet | None = None

    def __post_init__(self) -> None:
        if self.gap_open < 0 or self.gap_extend < 1:
            raise ValueError(f"Expected gap_open >= 0 and gap_extend >= 1, got ({self.gap_open}, {self.gap_extend}).")
        if self.k < 1 or self.block_size < 1:
            raise ValueError("k and block_size must be >= 1.")
        if self.max_hits is not None and self.max_hits < 1:
            raise ValueError(f"max_hits must be >= 1 when specified, got {self.max_hits}.")
        if self.min_zscore is not None and self.n_shuffles < 2:
            raise ValueError(f"n_shuffles must be >= 2 when min_zscore is enabled, got {self.n_shuffles}.")

    @property
    def effective_matrix(self) -> SubstitutionMatrix:
        r"""Active [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix], projected onto `self.alphabet` if set."""
        return self.matrix if self.alphabet is None else self.matrix.for_alphabet(self.alphabet)

    def __call__(self, queries: Seqs[Any], targets: Seqs[Any], /) -> PairwiseAlignments:
        r"""Screen `queries` against `targets` via two-pass Farrar striped [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) and traceback.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target database [`Seqs`][baclib.seq.models.Seqs] batch.

        Returns:
            [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch of surviving
            hits ordered per query by descending score.

        Raises:
            ValueError: If `both_strands=True` on a non-complementable alphabet.

        Examples:
            Bind a target database with `.bind_targets()` and query for top homologs:

            ```python
            from baclib.seq.align.pairwise import PairwiseSearcher
            from baclib.seq.align.score import SubstitutionMatrix
            from baclib.seq.models import Seqs

            db = Seqs.from_parts([b"g1", b"g2"], [b"ATGCTAGCTAGCGATCGATCG", b"GGGGGGGGGGGGGGGGGGGGG"])
            q = Seqs.from_parts([b"q1"], [b"ATGCTAGCTAGCGATCGATCG"])
            bound = PairwiseSearcher(matrix=SubstitutionMatrix.DNA).bind_targets(db)
            hits = bound(q)
            assert len(hits) >= 1 and int(hits.target_indices[0]) == 0
            ```
        """
        n_q, n_t = len(queries), len(targets)
        if n_q == 0 or n_t == 0:
            return PairwiseAlignments.empty()

        eff_mat = self.effective_matrix
        alph = eff_mat.alphabet
        if self.both_strands and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")

        base_floor = max(1, int(self.min_score))
        lam = max(float(eff_mat.lambda_), 1e-12)
        if self.min_bitscore is not None:
            b_req = (float(self.min_bitscore) * eff_mat.LN_2 + eff_mat.ln_k) / lam
            s_bit = max(1, int(math.floor(b_req)))
            while s_bit > 1 and eff_mat.bitscore(float(s_bit - 1)) >= float(self.min_bitscore):
                s_bit -= 1
            while eff_mat.bitscore(float(s_bit)) < float(self.min_bitscore):
                s_bit += 1
            base_floor = max(base_floor, s_bit)

        q_floors = np.full(n_q, base_floor, dtype=np.int32)
        if self.max_evalue is not None:
            if self.max_evalue < 0.0:
                return PairwiseAlignments.empty()
            db_tot = max(1, int(np.sum(targets.lengths)))
            space = np.maximum(1.0, queries.lengths.astype(np.float64)) * float(db_tot)
            log_ev = math.log(max(float(self.max_evalue), 1e-300))
            raw_s = (np.log(space) + eff_mat.ln_k - log_ev) / lam
            s_ev = np.clip(np.floor(raw_s), 1.0, 2.0e9).astype(np.int32)
            too_low = eff_mat.evalue(s_ev, queries.lengths, db_tot) > float(self.max_evalue)
            s_ev = np.where(too_low, s_ev + 1, s_ev).astype(np.int32)
            q_floors = np.maximum(q_floors, s_ev)

        def_st = int(Strand.FORWARD if alph.supports_canonical else Strand.UNSTRANDED)
        comp_lut = alph.complement_lut if alph.supports_canonical else Alphabet.DNA.complement_lut
        return NativeAlign.align_search(
            queries,
            targets,
            q_floors,
            0 if self.max_hits is None else int(self.max_hits),
            self.min_zscore is not None,
            0.0 if self.min_zscore is None else float(self.min_zscore),
            int(self.n_shuffles),
            int(self.seed),
            bool(self.exclude_self),
            eff_mat.lut,
            comp_lut,
            int(self.gap_open),
            int(self.gap_extend),
            int(self.k),
            int(self.block_size),
            int(self.z_drop),
            bool(self.emit_cigar),
            bool(self.both_strands),
            def_st,
            PairwiseAlignments,
        )
