r"""Position-specific `ProfileAligner` (`Profiles` / `Motifs` x `Seqs` via `block-aligner` `AAProfile`) and iterative `search`.

This module provides [`ProfileAligner`][baclib.seq.align.profile.ProfileAligner], a SIMD
position-specific scoring matrix (PSSM) alignment engine that aligns
[`Profiles`][baclib.seq.motifs.Profiles] or [`Motifs`][baclib.seq.motifs.Motifs] against target
[`Seqs`][baclib.seq.models.Seqs] using `block-aligner`'s vectorized `AAProfile` kernel, and
implements an `MMseqs2`-style iterative profile-enrichment search loop
([`ProfileAligner.search`][baclib.seq.align.profile.ProfileAligner.search]).

In microbial genomics, position-specific profiles dramatically improve sensitivity in the sequence
"twilight zone" ($< 25\%$ pairwise identity), uncovering distant orthologs of conserved bacterial
families, such as ABC transporter ATPases (`PF00005`), glycosyltransferases (`wzy`-associated
loci), and outer-membrane receptors (`cirA`), by weighting each alignment column according to its
family-specific evolutionary conservation rather than a single static substitution matrix.

Mathematical model:
    A profile of length $L_p$ replaces the static residue substitution score $S(q_i, t_j)$ with a
    column-specific integer log-odds entry $P_{i, a}$ derived from the profile probability
    $p_{i, a}$ and background $q_a$:

    $$
    P_{i, a} = \operatorname{round}\!\left(\frac{1}{\lambda_P} \ln \frac{p_{i, a}}{q_a}\right)
    $$

    Local affine-gap alignment computes the Smith-Waterman-Gotoh recurrence over $P_{i, t_j}$:

    $$
    H_{i,j} = \max\!\bigl\{0,\; H_{i-1,j-1} + P_{i, t_j},\; E_{i,j},\; F_{i,j}\bigr\}
    $$

    Raw scores $S$ map to Karlin-Altschul bitscores and expect values using the profile's
    calibrated $(\lambda_P, K_P)$ parameters:

    $$
    B = \frac{\lambda_P S - \ln K_P}{\ln 2}, \qquad E = \max(1, L_p) \cdot N \cdot K_P e^{-\lambda_P S}
    $$

    During iterative `search`, hits surviving $E \le E_{\max}$ are realigned and merged via
    [`Profiles.from_alignments`][baclib.seq.motifs.Profiles.from_alignments] using substitution-
    matrix pseudocounts ($\beta = \text{pseudocount\_beta}$) and compositional bias correction
    (`comp_bias`) to refine the PSSM for the next round.

References:
    - Altschul, S. F., Madden, T. L., Schäffer, A. A., et al. (1997). Gapped BLAST and PSI-BLAST:
      a new generation of protein database search programs. *Nucleic Acids Research*, 25(17),
      3389-3402.
    - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence searching for
      the analysis of massive data sets. *Nature Biotechnology*, 35(11), 1026-1028.
    - Liu, D., & Steinegger, M. (2023). Block Aligner: an adaptive SIMD-accelerated aligner for
      sequences and position-specific scoring matrices. *Bioinformatics*, 39(8), btad487.

Examples:
    Build a protein `Profiles` batch and run a 2-iteration `ProfileAligner.search` against a small
    database containing diverged homologs and random decoys:

    ```python
    from baclib.seq.align.profile import ProfileAligner
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.models import Seqs

    p0 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"
    p1 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPDLRQQTEWQSGQRWELALGRFWEFLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"
    decoys = Seqs.random(Alphabet.AMINO, n_seqs=5, length=90, rng=19)
    db = Seqs.concat([Seqs.from_parts([b"hom_0", b"hom_1"], [p0, p1]), decoys])
    query = Seqs.from_parts([b"q0"], [p0])

    hits = ProfileAligner(emit_cigar=True).search(query, db, num_iterations=2, max_evalue=1e-5)
    assert {0, 1}.issubset(set(hits.target_indices.tolist()))
    ```
"""

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import numpy as np

from baclib._native.align import NativeAlign
from baclib.hashing import SplitMix64
from baclib.interval import Strand
from baclib.pipeline import Tool
from baclib.seq.align.anchors import AnchorFinder, Anchors
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pairwise import PairwiseAlignments
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.seeds import MinimizerSeeder, ProfileSeeder
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs, Profiles
from baclib.types import Types


class ProfileAligner(Tool[tuple[Motifs, Seqs], PairwiseAlignments]):
    r"""Position-specific `block-aligner` SIMD PSSM aligner and iterative `MMseqs2`-style profile search engine.

    Aligns position-specific [`Motifs`][baclib.seq.motifs.Motifs] or
    [`Profiles`][baclib.seq.motifs.Profiles] batches against target
    [`Seqs`][baclib.seq.models.Seqs] in parallel using `block-aligner`'s SIMD `AAProfile` kernel
    ($O(L_p \cdot B / W_{\text{SIMD}})$ per pair). Binding target databases via `.bind_targets(db)`
    routes through `_call_bound` to [`search`][baclib.seq.align.profile.ProfileAligner.search].

    Attributes:
        matrix: Fallback [`SubstitutionMatrix`][baclib.seq.align.score.SubstitutionMatrix] supplying
            unknown-residue scores, pseudocount conditionals, and Karlin-Altschul statistics when
            aligning plain `Motifs` or seeding `Seqs` queries (defaults to `BLOSUM62`).
        gap_open: Affine gap opening penalty $o \ge 0$.
        gap_extend: Affine gap extension penalty $e \ge 1$ per residue/base.
        k: Band half-width parameter for `BANDED` mode and anchor-guided diagonal corridors
            (`>= 1`).
        mode: SIMD DP execution mode (`"block"` adaptive SIMD block-aligner DP or `"banded"`
            fixed-width banded SIMD DP; `ProfileAligner.Mode`).
        block_size: Initial adaptive SIMD block size for `'block'` mode (`>= 1`).
        z_drop: Z-drop termination threshold for guided extension.
        emit_cigar: Default flag controlling whether packed CIGAR operations are reconstructed.
        both_strands: Default flag enabling forward and reverse-complement search on
            complement-capable alphabets (DNA/RNA).

    References:
        - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence searching
          for the analysis of massive data sets. *Nature Biotechnology*, 35(11), 1026-1028.
        - Liu, D., & Steinegger, M. (2023). Block Aligner: an adaptive SIMD-accelerated aligner for
          sequences and position-specific scoring matrices. *Bioinformatics*, 39(8), btad487.

    Examples:
        Align a one-hot protein profile directly against two target sequences and verify score
        ordering:

        ```python
        import numpy as np
        from baclib.seq.align.profile import ProfileAligner
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.models import Seqs
        from baclib.seq.motifs import Motifs, Profiles

        p0 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQS"
        p1 = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPDLRQQTEWQS"
        one_hot = np.eye(20, dtype=np.float32)[Alphabet.AMINO.kmer_lut[np.frombuffer(p0, dtype=np.uint8)]]
        prof = Profiles.from_motifs(Motifs.from_probs([b"prof0"], [one_hot], alphabet=Alphabet.AMINO))
        targets = Seqs.from_parts([b"t0", b"t1"], [p0, p1])

        alns = ProfileAligner(emit_cigar=True)(prof, targets, query_indices=[0, 0], target_indices=[0, 1])
        assert len(alns) == 2
        assert int(alns.scores[0]) > int(alns.scores[1]) > 100
        ```
    """

    type Mode = Literal["block", "banded"]
    _MODE_OPCODES: ClassVar[dict[str, int]] = {"banded": 0, "block": 1}

    streamable: ClassVar[bool] = False

    matrix: SubstitutionMatrix = SubstitutionMatrix.BLOSUM62
    gap_open: int = 11
    gap_extend: int = 1
    k: int = 20
    mode: Mode = "block"
    block_size: int = 32
    z_drop: int = 100
    emit_cigar: bool = False
    both_strands: bool = False

    @classmethod
    def _resolve_mode(cls, mode: str) -> int:
        if not isinstance(mode, str) or (mode_id := cls._MODE_OPCODES.get(mode)) is None:
            raise ValueError(f"Unsupported ProfileAligner mode: {mode!r}. Expected one of {tuple(cls._MODE_OPCODES)}.")
        return mode_id

    def __post_init__(self) -> None:
        if self.gap_open < 0 or self.gap_extend < 1:
            raise ValueError(f"Expected gap_open >= 0 and gap_extend >= 1, got ({self.gap_open}, {self.gap_extend}).")
        if self.k < 1 or self.block_size < 1:
            raise ValueError("k and block_size must be >= 1.")
        self._resolve_mode(self.mode)

    def _score_scale(self, queries: Motifs[Any], eff_mat: SubstitutionMatrix) -> float:
        if isinstance(queries, Profiles):
            return queries.score_scale
        return 1.0 / max(float(eff_mat.lambda_), 1e-6)

    def bitscores(self, alignments: PairwiseAlignments, queries: Motifs[Any] | None = None) -> Types.Float32Array:
        r"""Compute Karlin-Altschul bitscores $(\lambda S - \ln K) / \ln 2$ for profile alignments.

        Uses the calibrated `(queries.lambda_, queries.karlin_k)` parameters when `queries` is a
        [`Profiles`][baclib.seq.motifs.Profiles] batch, falling back to `self.matrix` (projected
        onto `queries.alphabet` when provided) otherwise.

        Args:
            alignments: [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch
                produced by this aligner.
            queries: Optional query [`Motifs`][baclib.seq.motifs.Motifs] or
                [`Profiles`][baclib.seq.motifs.Profiles] batch providing profile-specific
                Karlin-Altschul constants.

        Returns:
            1D `float32` array of bitscores aligned with `alignments`.
        """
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
        r"""Compute Karlin-Altschul expect values ($E$-values) for profile alignments.

        Evaluates $E = \max(1, L_q) \cdot N_{\mathrm{db}} \cdot K e^{-\lambda S}$ using
        profile-calibrated $(\lambda, K)$ when `queries` is a
        [`Profiles`][baclib.seq.motifs.Profiles] batch, or `self.matrix` otherwise.

        Args:
            alignments: [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch.
            queries: Query [`Motifs`][baclib.seq.motifs.Motifs],
                [`Profiles`][baclib.seq.motifs.Profiles], or [`Seqs`][baclib.seq.models.Seqs]
                providing query lengths and (for `Profiles`) calibrated $(\lambda, K)$.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch providing total database length
                $N_{\mathrm{db}} = \sum_j L_{t_j}$.

        Returns:
            1D `float64` array of $E$-values aligned with `alignments`.
        """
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
        r"""Align `queries` (`Motifs` or `Profiles`) against `targets` (`Seqs`) via SIMD `AAProfile`.

        Executes parallel `block-aligner` PSSM alignment over either anchor-guided diagonal
        corridors (`guide=Anchors`), explicit `(query_indices, target_indices)` pairs, or 1-to-1
        pairs when indices are omitted.

        Args:
            queries: Query [`Motifs`][baclib.seq.motifs.Motifs] or
                [`Profiles`][baclib.seq.motifs.Profiles] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            guide: Optional [`Anchors`][baclib.seq.align.anchors.Anchors] batch providing candidate
                pairs, diagonal `offsets`, and pre-resolved `strands`.
            query_indices: Optional 1D query profile indices (only when `guide is None`).
            target_indices: Optional 1D target sequence indices (only when `guide is None`).
            emit_cigar: Optional override for `self.emit_cigar`.
            both_strands: Optional override for `self.both_strands` (ignored when `guide` is
                provided).

        Returns:
            [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch of profile-
            to-sequence alignments.

        Raises:
            ValueError: If `both_strands=True` or reverse-strand `guide` entries are passed with a
                non-complementable alphabet, or if `(query_indices, target_indices)` are invalid.

        Examples:
            Align a sequence-derived protein profile to a homologous target and compute its
            $E$-value:

            ```python
            from baclib.seq.align.profile import ProfileAligner
            from baclib.seq.models import Seqs
            from baclib.seq.motifs import Profiles

            q = Seqs.from_parts([b"q"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQS"])
            t = Seqs.from_parts([b"t"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPDLRQQTEWQS"])
            prof = Profiles.from_seqs(q)
            aligner = ProfileAligner(emit_cigar=True)
            alns = aligner(prof, t)
            evs = aligner.evalues(alns, prof, t)
            assert len(alns) == 1 and float(evs[0]) < 1e-10
            ```
        """
        eff_cigar = self.emit_cigar if emit_cigar is None else bool(emit_cigar)
        eff_both = self.both_strands if both_strands is None else bool(both_strands)
        alph = queries.alphabet
        if eff_both and not alph.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alph}.")

        eff_mat = self.matrix.for_alphabet(alph)
        scale = self._score_scale(queries, eff_mat)
        mode_id = self._resolve_mode(self.mode)
        def_st = int(Strand.FORWARD if alph.supports_canonical else Strand.UNSTRANDED)
        comp_lut = alph.complement_lut if alph.supports_canonical else None

        match guide:
            case Anchors():
                n_pairs = len(guide)
                if n_pairs == 0 or len(queries) == 0 or len(targets) == 0:
                    return PairwiseAlignments.empty()
                if np.any(guide.strands < 0) and not alph.supports_canonical:
                    raise ValueError(f"Reverse-strand Anchors require a complement-capable alphabet, got {alph}.")
                return NativeAlign.profile_align_batched(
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
                    out_cls=PairwiseAlignments,
                )
            case None:
                has_idx = query_indices is not None or target_indices is not None
                q_arr, t_arr = SubstitutionMatrix.validate_pairs(
                    query_indices, target_indices, len(queries), len(targets)
                )
                n_pairs = len(q_arr)
                if n_pairs == 0:
                    return PairwiseAlignments.empty()

                return NativeAlign.profile_align_batched(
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
                    out_cls=PairwiseAlignments,
                )

    def _call_bound(self, queries: Motifs[Any], targets: Seqs[Any]) -> PairwiseAlignments:
        return self.search(queries, targets)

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
        r"""Run `MMseqs2`-style seeded profile search with up to `num_iterations` enrichment passes.

        In each iteration, generates high-scoring neighborhood k-mer seeds from the active
        [`Profiles`][baclib.seq.motifs.Profiles] via
        [`ProfileSeeder`][baclib.seq.kmers.seeds.ProfileSeeder] (defaulting to the 13-class
        `Alphabet.MMSEQS` reduced amino alphabet for proteins), joins them against indexed target
        k-mers via [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder], aligns anchored pairs
        with SIMD `AAProfile`, and filters hits with `score > 0` and $E \le \text{max\_evalue}$.
        Between iterations, surviving alignments update the PSSM via
        [`Profiles.from_alignments`][baclib.seq.motifs.Profiles.from_alignments] using
        substitution-matrix pseudocounts (`pseudocount_beta`) and compositional bias correction
        (`comp_bias`).

        Args:
            queries: Seed [`Seqs`][baclib.seq.models.Seqs], [`Motifs`][baclib.seq.motifs.Motifs],
                or [`Profiles`][baclib.seq.motifs.Profiles] batch.
            targets: Target sequence database [`Seqs`][baclib.seq.models.Seqs].
            num_iterations: Number of search-and-enrichment passes (`>= 1`; `1` runs a single
                profile search without profile updates).
            max_evalue: Maximum Karlin-Altschul $E$-value required to retain a hit and incorporate
                it into subsequent profile iterations.
            seed_alphabet: Optional reduced [`Alphabet`][baclib.seq.alphabet.Alphabet] for k-mer
                seeding (defaults to `Alphabet.MMSEQS` for amino queries, or the query alphabet
                otherwise).
            seed_k: Optional seed k-mer length (defaults to `7` for `MMSEQS`, `9` for `DNA`, `6`
                otherwise).
            min_seed_score: Optional minimum k-mer neighborhood score threshold for
                [`ProfileSeeder`][baclib.seq.kmers.seeds.ProfileSeeder].
            max_kmer_per_pos: Maximum number of high-scoring neighbor k-mers emitted per profile
                column during seeding.
            pseudocount_beta: Pseudocount weight $\beta$ applied during profile construction and
                iterative enrichment.
            comp_bias: If `True`, apply compositional bias correction to profile column scores.
            emit_cigar: Optional override for `self.emit_cigar` on the final returned alignments.

        Returns:
            [`PairwiseAlignments`][baclib.seq.align.pairwise.PairwiseAlignments] batch of surviving
            hits ordered by `(query_index, evalue, -score)`.

        Raises:
            ValueError: If `num_iterations < 1` or `self.both_strands=True` on a non-complementable
                alphabet.

        Examples:
            Perform a 2-round iterative protein profile search to recover a diverged homolog:

            ```python
            from baclib.seq.align.profile import ProfileAligner
            from baclib.seq.alphabet import Alphabet
            from baclib.seq.models import Seqs

            q_seq = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"
            hom = b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPDLRQQTEWQSGQRWELALGRFWEFLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"
            db = Seqs.concat([Seqs.from_parts([b"h0", b"h1"], [q_seq, hom]), Seqs.random(Alphabet.AMINO, 4, 90, rng=7)])
            hits = ProfileAligner().search(Seqs.from_parts([b"q"], [q_seq]), db, num_iterations=2, max_evalue=1e-4)
            assert 0 in hits.target_indices.tolist() and 1 in hits.target_indices.tolist()
            ```
        """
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
            mode="aggregate",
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
