r"""Tests for Farrar striped SIMD `SubstitutionMatrix.score_pairs`, `PairwiseSearcher`, `PairwiseAlignments.zscores`, and reduced-alphabet projection."""

import numpy as np
import pytest

from baclib.interval import Strand
from baclib.seq.align.pairwise import PairwiseAligner, PairwiseSearcher
from baclib.seq.align.profile import ProfileAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs


def test_blosum62_projects_onto_dayhoff_murphy_mmseqs_and_custom() -> None:
    b62 = SubstitutionMatrix.BLOSUM62
    assert b62.project_alphabet(Alphabet.AMINO) is b62
    raw_q = Seqs.from_parts([b"q0"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRW"])
    raw_t = Seqs.from_parts([b"t0"], [b"MRIIFSSMMISFMAGCRTRIDRSMDSDQDQDMKRRSDYRTGRKYDMSMGKYFEFMRY"])

    for red_alph in (Alphabet.DAYHOFF, Alphabet.MURPHY, Alphabet.MMSEQS):
        proj = b62.project_alphabet(red_alph)
        assert proj.alphabet is red_alph and proj.scores.shape == (len(red_alph), len(red_alph))
        assert np.array_equal(proj.scores, proj.scores.T) and 0.05 < proj.lambda_ < 1.5

        # Karlin-Altschul identity on implied background: sum P_I P_J exp(lambda' S'_{IJ}) ~ 1.
        bg, _ = proj.background_and_conditional()
        ka_sum = float(np.sum(np.outer(bg, bg) * np.exp(proj.lambda_ * proj.scores.astype(np.float64))))
        assert ka_sum == pytest.approx(1.0, rel=1e-2)

        # Conserved rare/singleton classes (e.g. C) retain higher self-score than abundant [LVIM] class.
        assert int(proj.lut[ord("C"), ord("C")]) > int(proj.lut[ord("L"), ord("V")])
        assert int(proj.lut[ord("V"), ord("I")]) == int(proj.lut[ord("L"), ord("L")])

        # Raw 20-AA `Seqs` and `seqs.project_alphabet(red_alph)` score identically zero-copy.
        sc_raw = proj.score_pairs(raw_q, raw_t)
        assert np.array_equal(
            sc_raw, proj.score_pairs(raw_q.project_alphabet(red_alph), raw_t.project_alphabet(red_alph))
        )
        assert np.array_equal(sc_raw, PairwiseAligner(alphabet=red_alph).effective_matrix.score_pairs(raw_q, raw_t))
        assert int(sc_raw[0]) > 40

    # Custom 3-class reduced alphabet & ProfileAligner reduced-motif integration
    custom = Alphabet(
        symbols=np.frombuffer(b"CLD", dtype=np.uint8),
        aliases=np.frombuffer(b"UCFILMVWYAGPSTDEHKNQRBZOJL", dtype=np.uint8).reshape(-1, 2),
    )
    assert b62.project_alphabet(custom).scores.shape == (3, 3)

    mot = Motifs.from_seqs(
        Seqs.from_parts([b"m0", b"m1"], [b"ACDEFGHIKLMN", b"ACNEFGHIKLMD"]), alphabet=Alphabet.AMINO
    ).project_alphabet(Alphabet.MURPHY)
    p_aln = ProfileAligner()(mot, Seqs.from_parts([b"hit"], [b"GGGGACDEFGHIKLMNTTTT"]))
    assert len(p_aln) == 1 and p_aln[0].score > 10

    with pytest.raises(ValueError, match="No symbols"):
        b62.project_alphabet(Alphabet(symbols=np.frombuffer(b"12", dtype=np.uint8)))


def test_scores_all_pairs_indexed_overflow_and_both_strands_parity() -> None:
    # Include a >80-aa near-identical target to exceed u8 saturation (>255) alongside random targets
    big_core = Seqs.random(Alphabet.AMINO, n_seqs=1, length=95, seed=123)[0].seq.tobytes()
    q_ext = Seqs.concat(
        [Seqs.random(Alphabet.AMINO, n_seqs=6, length=75, seed=124), Seqs.from_parts([b"q_big"], [big_core])]
    )
    t_big = Seqs.from_parts([b"t_big"], [b"AAAA" + big_core[:45] + b"GG" + big_core[45:] + b"TTTT"])
    t_ext = Seqs.concat([Seqs.random(Alphabet.AMINO, n_seqs=9, length=80, seed=125), t_big])

    b62 = SubstitutionMatrix.BLOSUM62
    aligner = PairwiseAligner(matrix=b62, gap_open=11, gap_extend=1)
    mat_2d = b62.score_pairs(q_ext, t_ext, gap_open=11, gap_extend=1, all_pairs=True)
    assert mat_2d.shape == (len(q_ext), len(t_ext)) and int(mat_2d[-1, -1]) > 350

    q_grid = np.repeat(np.arange(len(q_ext), dtype=np.uint32), len(t_ext))
    t_grid = np.tile(np.arange(len(t_ext), dtype=np.uint32), len(q_ext))
    assert np.array_equal(
        mat_2d.ravel(),
        b62.score_pairs(q_ext, t_ext, gap_open=11, gap_extend=1, query_indices=q_grid, target_indices=t_grid),
    )
    assert np.array_equal(mat_2d.ravel(), aligner(q_ext, t_ext, query_indices=q_grid, target_indices=t_grid).scores)

    # 1-to-1 and both_strands=True DNA exact parity
    dna_ref = Seqs.random(Alphabet.DNA, n_seqs=4, length=110, seed=126)
    dna_q = Seqs.concat([dna_ref[:2], dna_ref[2:].reverse_complement()])
    dna_aln = PairwiseAligner(matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=1, both_strands=True)
    sc_1to1 = SubstitutionMatrix.DNA.score_pairs(dna_q, dna_ref, gap_open=4, gap_extend=1, both_strands=True)
    assert np.array_equal(sc_1to1, dna_aln(dna_q, dna_ref).scores) and np.all(sc_1to1 >= 210)


def test_two_pass_search_filters_and_exclude_self() -> None:
    core_a = b"MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRV"
    mut_a = bytearray(core_a)
    for pos in (8, 19, 33, 51, 72):
        mut_a[pos] = ord("A")
    decoys = Seqs.random(Alphabet.AMINO, n_seqs=24, length=110, seed=7)
    queries = Seqs.from_parts([b"q_globin", b"q_orphan"], [core_a, decoys[0].seq.tobytes()])
    targets = Seqs.concat(
        [Seqs.from_parts([b"t_exact", b"t_paralog"], [core_a, b"MKKK" + bytes(mut_a) + b"ASDF"]), decoys[1:]]
    )

    b62 = SubstitutionMatrix.BLOSUM62
    hits = PairwiseSearcher(
        matrix=b62, gap_open=11, gap_extend=1, min_bitscore=60.0, max_evalue=1e-8, max_hits=2, emit_cigar=True
    )(queries, targets)
    assert len(hits) == 2 and list(hits.query_indices) == [0, 0] and list(hits.target_indices) == [0, 1]
    assert hits.scores[0] > hits.scores[1] and hits.mapq[0] > 0 and hits.mapq[1] == 0
    assert np.all(hits.bitscores(b62) >= 60.0)
    db_tot = int(np.sum(targets.lengths))
    assert np.all(b62.evalue(hits.scores, queries.lengths[hits.query_indices], db_tot) <= 1e-8)
    assert hits.has_cigars and np.array_equal(hits.cigars.matches, hits.matches)
    assert np.array_equal(hits.cigars.mismatches, hits.mismatches) and np.array_equal(hits.cigars.gaps, hits.gaps)

    # `exclude_self=True` omits diagonal self hits in all-vs-all intra-batch search
    self_db = Seqs.from_parts([b"s0", b"s1", b"s2"], [core_a, bytes(mut_a), decoys[2].seq.tobytes()])
    non_self = PairwiseSearcher(
        matrix=b62, gap_open=11, gap_extend=1, min_bitscore=50.0, exclude_self=True, emit_cigar=False
    )(self_db, self_db)
    assert np.all(non_self.query_indices != non_self.target_indices)
    assert set(zip(non_self.query_indices.tolist(), non_self.target_indices.tolist(), strict=True)) == {(0, 1), (1, 0)}

    # Reverse-complement DNA search
    d_t = Seqs.random(Alphabet.DNA, n_seqs=8, length=120, seed=91)
    d_hits = PairwiseSearcher(
        matrix=SubstitutionMatrix.DNA,
        gap_open=4,
        gap_extend=1,
        both_strands=True,
        min_score=180,
        max_hits=1,
        emit_cigar=True,
    )(d_t[3:4].reverse_complement(), d_t)
    assert len(d_hits) == 1 and int(d_hits[0].target_index) == 3 and d_hits[0].query_interval.strand == Strand.REVERSE


def test_shuffled_zscores_separate_twilight_homolog_from_hydrophobic_bias() -> None:
    rng = np.random.default_rng(2026)
    tm_pool = np.frombuffer(b"LVIFMAAGST", dtype=np.uint8)
    tm1, tm2 = bytes(rng.choice(tm_pool, size=110)), bytes(rng.choice(tm_pool, size=110))
    # Conserved catalytic loop shared between query and distant TM paralog (~22% overall identity)
    q_prot = tm1[:55] + b"WGHPYCDEVKLRSTNGHPFWY" + tm1[55:]
    t_homolog = tm2[:50] + b"WGHPYCNQIKLRSTDGHPFWY" + tm2[50:]
    # Composition-matched shuffled decoy of `t_homolog` (identical residue frequencies, broken order)
    t_decoy = rng.permutation(np.frombuffer(t_homolog, dtype=np.uint8)).tobytes()

    queries = Seqs.from_parts([b"tm_query"], [q_prot])
    targets = Seqs.from_parts([b"tm_homolog", b"tm_decoy"], [t_homolog, t_decoy])
    alns = PairwiseSearcher(matrix=SubstitutionMatrix.BLOSUM62, gap_open=11, gap_extend=1, min_score=20)(
        queries, targets
    )
    assert len(alns) == 2
    zs_a = alns.zscores(
        queries, targets, matrix=SubstitutionMatrix.BLOSUM62, gap_open=11, gap_extend=1, n_shuffles=96, seed=42
    )

    hom_idx = int(np.flatnonzero(alns.target_indices == 0)[0])
    dec_idx = int(np.flatnonzero(alns.target_indices == 1)[0])
    assert float(zs_a[hom_idx]) > 4.0 and float(zs_a[dec_idx]) < 2.5

    # Integrated `min_zscore` filter in `PairwiseSearcher` drops the composition-matched decoy
    filtered = PairwiseSearcher(
        matrix=SubstitutionMatrix.BLOSUM62,
        gap_open=11,
        gap_extend=1,
        min_score=20,
        min_zscore=3.5,
        n_shuffles=96,
        seed=42,
    )(queries, targets)
    assert list(filtered.target_indices) == [0]
