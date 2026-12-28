r"""Sequence manipulation, alphabet sniffing, genetic codes, `OrfFinder`, CSR `Genomes`, and `MotifScanner` tests."""

from pathlib import Path

import numpy as np
import pytest

from baclib.interval import Interval, Strand
from baclib.seq.align.motif import MotifScanner
from baclib.seq.alphabet import Alphabet, AlphabetSniffer, GeneticCode, ResidueScale
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.assembly import Assemblies
from baclib.seq.genome import IntergenicOrientation
from baclib.seq.models import Feature, FeatureKey, Features, Qualifier, Qualifiers, Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.orf import OrfFinder, Orfs, Translator


def test_seqs_extract_revcomp_circular_translate_and_sniffer() -> None:
    seqs = Seqs.from_parts([b"c1", b"c2"], [b"ATGAAAGGGCCCTTTAAA", b"GCGCGCATATAT"])
    rc = seqs.reverse_complement()
    assert rc[0].seq.tobytes() == b"TTTAAAGGGCCCTTTCAT"

    sub = seqs.extract(
        np.array([0, 1], dtype=np.int32),
        np.array([0, 6], dtype=np.int32),
        np.array([9, 12], dtype=np.int32),
        np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )
    assert sub[0].seq.tobytes() == b"ATGAAAGGG"
    assert sub[1].seq.tobytes() == b"ATATAT"

    rot_a = Seqs.from_parts([b"r"], [b"ATGACCTGAGTCAGT"])
    rot_b = Seqs.from_parts([b"r"], [b"GACCTGAGTCAGTAT"]).reverse_complement()
    assert rot_a.canonicalize_circular(k=5)[0].seq.tobytes() == rot_b.canonicalize_circular(k=5)[0].seq.tobytes()

    cds_s = Seqs.from_parts([b"cds"], [b"ATGAAAGGGCCCTAA"])
    prot = cds_s.translate(GeneticCode.BACTERIAL, to_stop=True)
    assert prot[0].seq.tobytes() == b"MKGP" and cds_s.translate(None, to_stop=True) == prot
    for scale in (
        ResidueScale.KYTE_DOOLITTLE,
        ResidueScale.CHARGE,
        ResidueScale.AROMATICITY,
        ResidueScale.LENGTH,
        ResidueScale.WIDTH,
    ):
        mapped = scale(prot[0].seq)
        assert len(mapped) == 4 and len(scale) == 20
        assert np.array_equal(mapped, scale(b"MKGP"))
        assert np.array_equal(mapped, scale(prot[0]))

    # GeneticCode start_mask_64 must retain all configured alternative starts + Table 4 (`MYCOPLASMA`)
    lut = Alphabet.DNA.kmer_lut
    for start_cod in (b"ATG", b"TTG", b"CTG"):
        idx64 = (int(lut[start_cod[0]]) << 4) | (int(lut[start_cod[1]]) << 2) | int(lut[start_cod[2]])
        assert int(GeneticCode.STANDARD.start_mask_64[idx64]) == 1
    for start_cod in (b"ATG", b"GTG", b"TTG", b"CTG", b"ATT", b"ATC", b"ATA"):
        idx64 = (int(lut[start_cod[0]]) << 4) | (int(lut[start_cod[1]]) << 2) | int(lut[start_cod[2]])
        assert int(GeneticCode.BACTERIAL.start_mask_64[idx64]) == 1
    assert GeneticCode.from_table(4) == GeneticCode.MYCOPLASMA
    t4_prot = Seqs.from_parts([b"m"], [b"ATGTGATAA"]).translate(GeneticCode.MYCOPLASMA, to_stop=True)
    assert t4_prot[0].seq.tobytes() == b"MW"
    rna_sm, rna_st = GeneticCode.BACTERIAL.codon_masks_64(Alphabet.RNA)
    assert int(rna_sm.sum()) == 7 and int(rna_st.sum()) == 3

    quals = Qualifiers.from_list(
        [Qualifier(b"ID", b"g1"), Qualifier(b"db_xref", b"K02847"), Qualifier(b"db_xref", b"PF00593")]
    )
    assert (b"ID" in quals) and (b"missing" not in quals)
    assert quals.get(b"ID") == b"g1" and quals.get(b"missing", b".") == b"."
    assert quals.get_all(b"db_xref") == [b"K02847", b"PF00593"]
    assert isinstance(quals[0].value, np.ndarray) and bytes(quals[0].value) == b"g1"

    sniffer = AlphabetSniffer.DEFAULT
    assert sniffer(b"atgcgtacgtNNNacgt") is Alphabet.DNA
    assert sniffer(b"augcguacguNNNacgu") is Alphabet.RNA
    assert sniffer(b"ATGCRYSWKMBDHVN" + b"ATGC" * 20) is Alphabet.DNA
    assert sniffer(b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELR") is Alphabet.AMINO
    assert sniffer(b"DKMRSVWYACGT") is Alphabet.AMINO
    assert AlphabetSniffer(default=Alphabet.RNA)(b"NNNN---***") is Alphabet.RNA
    mixed = Seqs.from_parts(
        [b"dna", b"rna", b"prot"],
        [b"ATGCGTACGTAGCTAGCTAG", b"AUGCGUACGUAGCUAGCUAG", b"MKVLWAALLVTFLAGCQAKV"],
    )
    assert mixed[:1].infer_alphabet() is Alphabet.DNA
    assert mixed[1:2].infer_alphabet() is Alphabet.RNA
    assert mixed[[2]].infer_alphabet() is Alphabet.AMINO
    assert Seqs.empty().infer_alphabet() is Alphabet.DNA


def test_orf_finder_6frame_and_arrow_roundtrip() -> None:
    fwd_cds = b"ATG" + b"GCT" * 35 + b"TAA"
    rev_cds_sense = b"GTG" + b"CTG" * 32 + b"TAG"
    rev_cds_rc = Seqs.from_parts([b"rc"], [rev_cds_sense]).reverse_complement()[0].seq.tobytes()
    contig = b"AAAA" + fwd_cds + b"CCCCCCCCCC" + rev_cds_rc + b"TTTT"
    seqs = Seqs.from_parts([b"AB307_contig"], [contig])

    finder = OrfFinder(min_length=90, require_start=True, longest_per_stop=True, include_partial=False)
    orfs = finder(seqs)
    assert len(orfs) >= 2 and orfs.seqs.ids[0] == b"orf_00001"
    strands = set(orfs.intervals.strands.tolist())
    assert Strand.FORWARD in strands and Strand.REVERSE in strands
    assert finder.replace(prefix=b"AB307")(seqs).seqs.ids[0] == b"AB307_00001"

    prots = orfs.translate(to_stop=True)
    assert any(p.seq.tobytes() == b"M" + b"A" * 35 for p in prots)

    feats = orfs.to_features()
    assert len(feats) == len(orfs) and feats[0].qualifiers.get(b"ID") == b"orf_00001"
    fb_feats = Orfs(intervals=orfs.intervals).to_features(prefix=b"AB307")
    assert fb_feats[0].qualifiers.get(b"ID") == b"AB307_00001"
    orfs_rt = Orfs.from_arrow(orfs)
    assert len(orfs_rt) == len(orfs)
    np.testing.assert_array_equal(orfs_rt.intervals.starts, orfs.intervals.starts)

    # OrfFinder accepts AnnotatedSeqs and Assemblies, inheriting circularity when circular=None
    circ_body = b"GCTGCTGCTGCTGCTGCT" + b"TAA" + b"CCCCCC" + b"ATGGCTGCT"
    p_seq = Seqs.from_parts([b"p01"], [circ_body])
    p_ann = AnnotatedSeqs.from_parts(p_seq, circular=[True])
    p_asm = Assemblies.from_seqs(p_seq, circular=True)
    c_finder = OrfFinder(min_length=24, include_partial=False, prefix=b"P")
    o_ann, o_asm = c_finder(p_ann), c_finder(p_asm)
    assert len(o_ann) == 1 and int(o_ann.intervals.ends[0]) > len(circ_body)
    assert o_ann.seqs.ids.tolist() == [b"P_00001"] and o_asm == o_ann
    assert len(c_finder(p_ann, circular=False)) == 0
    assert bytes(Translator(to_stop=True, init_met=True)(o_ann)[0].seq) == b"MAAAAAAAA"


def test_annotated_seqs_qualifier_values_and_genomes_synteny_graph() -> None:
    cds1 = b"ATG" + b"AAA" * 10 + b"TAA"
    cds2 = b"ATG" + b"GGT" * 12 + b"TGA"
    cds3_rc = Seqs.from_parts([b"x"], [b"ATG" + b"CCC" * 8 + b"TAG"]).reverse_complement()[0].seq.tobytes()
    seq = cds1 + b"ACGTAC" + cds2 + b"TTTTTTTTTT" + cds3_rc
    l1 = len(cds1)
    s2 = l1 + 6
    e2 = s2 + len(cds2)
    s3 = e2 + 10
    e3 = s3 + len(cds3_rc)

    feats = Features.from_list(
        [
            Feature(FeatureKey.CDS, Interval(0, l1, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"g1"})),
            Feature(FeatureKey.CDS, Interval(s2, e2, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"g2"})),
            Feature(FeatureKey.CDS, Interval(s3, e3, Strand.REVERSE), Qualifiers.from_mapping({b"ID": b"g3"})),
        ]
    )
    ann = AnnotatedSeqs.from_parts(Seqs.from_parts([b"c1"], [seq]), [feats])
    prots = ann.translate()
    assert len(prots) == 3
    assert prots[0].seq.tobytes().startswith(b"M")
    assert prots[2].seq.tobytes() == b"M" + b"P" * 8

    genomes = ann.to_genomes()
    assert len(genomes) == 1
    assert genomes.total_nodes == 3
    assert int(genomes.edge_lengths[0]) == 2
    assert genomes[0].nnz == 4
    assert len(genomes[0].features) == 3
    tr = Translator(to_stop=True, init_met=True)
    assert tr(ann) == prots and tr(genomes) == genomes.translate()

    dir_genomes = ann.to_genomes(expand_twins=False)
    assert dir_genomes[0].nnz == 2
    assert dir_genomes.edge_orientations.tolist() == [
        int(IntergenicOrientation.CODIRECTIONAL),
        int(IntergenicOrientation.CONVERGENT),
    ]

    q_feats = Features.from_list(
        [
            Feature(
                FeatureKey.CDS,
                Interval(0, 300, Strand.FORWARD),
                Qualifiers.from_mapping({b"gene": b"wzy", b"locus_tag": b"KL1_01"}),
            ),
            Feature(
                FeatureKey.CDS,
                Interval(300, 600, Strand.FORWARD),
                Qualifiers.from_mapping({b"locus_tag": b"KL1_02", b"gene": b""}),
            ),
            Feature(FeatureKey.CDS, Interval(600, 900, Strand.REVERSE), Qualifiers.empty()),
        ]
    )
    vals = q_feats.qualifier_values((b"gene", b"locus_tag"), default=b"NA")
    assert vals.tolist() == [b"wzy", b"KL1_02", b"NA"]
    assert not vals.flags.writeable
    assert q_feats.qualifier_values(b"gene").tolist() == [b"wzy", b"", b""]
    assert q_feats.qualifier_values(b"missing", default=b"-").tolist() == [b"-", b"-", b"-"]
    assert Features.empty().qualifier_values(b"gene").tolist() == []


def test_motif_information_content_consensus_and_revcomp() -> None:
    cons = b"GATAATAA"
    probs = np.full((len(cons), 4), 0.02, dtype=np.float32)
    for i, b in enumerate(cons):
        probs[i, int(Alphabet.DNA.kmer_lut[b])] = 0.94

    motifs = Motifs.from_probs([b"M_GATA"], [probs], alphabet=Alphabet.DNA)
    assert motifs.consensus()[0].seq.tobytes() == cons
    assert np.all(motifs.information_content > 1.2)

    rc = motifs.reverse_complement()
    assert rc.consensus()[0].seq.tobytes() == b"TTATTATC"


def test_simd_motif_scanner_forward_reverse_qvalues_and_features() -> None:
    site = b"TTGACATATATA"
    site_rc = Seqs.from_parts([b"s"], [site]).reverse_complement()[0].seq.tobytes()
    probs = np.full((len(site), 4), 0.01, dtype=np.float32)
    for i, b in enumerate(site):
        probs[i, int(Alphabet.DNA.kmer_lut[b])] = 0.97
    motifs = Motifs.from_probs([b"M_PROM"], [probs], alphabet=Alphabet.DNA)

    bg_left = b"CGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCG"
    bg_mid = b"GCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGC"
    bg_right = b"CGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCG"
    seqs = Seqs.from_parts([b"contig_1"], [bg_left + site + bg_mid + site_rc + bg_right])

    hits = MotifScanner(max_pvalue=1e-4, both_strands=True)(motifs, seqs)
    assert len(hits) >= 2

    non_ov = hits.select_non_overlapping()
    starts = set(non_ov.intervals.starts.tolist())
    strands = {int(s): int(st) for s, st in zip(non_ov.intervals.starts, non_ov.intervals.strands, strict=True)}
    p_fwd = len(bg_left)
    p_rev = len(bg_left) + len(site) + len(bg_mid)
    assert p_fwd in starts and p_rev in starts
    assert strands[p_fwd] == int(Strand.FORWARD) and strands[p_rev] == int(Strand.REVERSE)
    assert np.all((non_ov.pvalues > 0.0) & (non_ov.pvalues <= 1e-4))
    assert np.all((non_ov.qvalues >= non_ov.pvalues - 1e-7) & (non_ov.qvalues <= 1.0))
    assert len(non_ov.to_features(motifs)) == len(non_ov)


def test_motif_scanner_dense_and_sparse_pvalue_consistency() -> None:
    seqs = Seqs.random(Alphabet.DNA, n_seqs=1, length=4_000, seed=77)
    rng = np.random.default_rng(77)
    probs = rng.dirichlet([0.5, 0.5, 0.5, 0.5], size=(16,)).astype(np.float32)
    motifs = Motifs.from_probs(
        [b"M0", b"M1"],
        probs,
        offsets=np.array([0, 8], dtype=np.int32),
        lengths=np.array([8, 8], dtype=np.int32),
        alphabet=Alphabet.DNA,
    )

    sparse_hits = MotifScanner(max_pvalue=1e-3, both_strands=True)(motifs, seqs)
    assert 0 < len(sparse_hits) <= 64
    assert np.all((sparse_hits.pvalues > 0.0) & (sparse_hits.pvalues <= 1e-3 + 1e-5))
    sparse_ref = motifs.pvalues(sparse_hits.scores, motif_indices=sparse_hits.motif_indices)
    assert np.allclose(sparse_hits.pvalues, sparse_ref, atol=1e-6, rtol=1e-5)

    dense_hits = MotifScanner(max_pvalue=0.25, both_strands=True)(motifs, seqs)
    assert len(dense_hits) > 64
    dense_ref = motifs.pvalues(dense_hits.scores, motif_indices=dense_hits.motif_indices)
    assert np.allclose(dense_hits.pvalues, dense_ref, atol=5e-3, rtol=5e-2)


def test_annotated_alt_starts_rev_partial_translate_orfs_code_and_motif_shape(tmp_path: Path) -> None:
    # AnnotatedSeqs.translate() patches bacterial GTG/TTG -> M at initiator, and reverse-strand 3'-partial Genomes.translate()
    rev_3p_sense = b"GTGGCTGCTGAA"  # 5'-complete GTG start, 3'-partial (no stop)
    rev_3p_rc = Seqs.from_parts([b"r"], [rev_3p_sense]).reverse_complement()[0].seq.tobytes()
    rev_5p_sense = b"GTGGCTGCTTAA"  # 5'-partial (has stop at 3' end, truncated at contig right edge)
    rev_5p_rc = Seqs.from_parts([b"r2"], [rev_5p_sense]).reverse_complement()[0].seq.tobytes()
    contig = rev_3p_rc + b"CCCC" + b"GTGGCTGCTTAA" + b"CCCC" + b"TTGGCTGCTTAA" + b"CCCC" + rev_5p_rc
    s_gtg = len(rev_3p_rc) + 4
    s_ttg = s_gtg + 16
    s_r5p = s_ttg + 16
    feats = Features.from_list(
        [
            Feature(
                FeatureKey.CDS,
                Interval(0, len(rev_3p_rc), Strand.REVERSE),
                Qualifiers.from_mapping({b"ID": b"rev3p", b"partial": b"true"}),
            ),
            Feature(
                FeatureKey.CDS, Interval(s_gtg, s_gtg + 12, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"gtg"})
            ),
            Feature(
                FeatureKey.CDS, Interval(s_ttg, s_ttg + 12, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"ttg"})
            ),
            Feature(
                FeatureKey.CDS,
                Interval(s_r5p, s_r5p + len(rev_5p_rc), Strand.REVERSE),
                Qualifiers.from_mapping({b"ID": b"rev5p", b"partial": b"true"}),
            ),
        ]
    )
    ann = AnnotatedSeqs.from_parts(Seqs.from_parts([b"c_alt"], [contig]), [feats])
    assert [bytes(p.seq) for p in ann.translate()] == [b"MAAE", b"MAA", b"MAA", b"VAA"]
    assert [bytes(p.seq) for p in ann.translate(init_met=False)] == [b"VAAE", b"VAA", b"LAA", b"VAA"]
    assert [bytes(p.seq) for p in ann.to_genomes().translate()] == [b"MAAE", b"MAA", b"MAA", b"VAA"]

    # Orfs with non-default GeneticCode preserves _genetic_code across .replace(...) and .bacz round-trip
    orfs_t4 = OrfFinder(min_length=9, genetic_code=GeneticCode.MYCOPLASMA, include_partial=False, both_strands=False)(
        Seqs.from_parts([b"m4"], [b"ATGTGAGCTTAA"])
    )
    assert len(orfs_t4) == 1 and orfs_t4.genetic_code is GeneticCode.MYCOPLASMA
    assert bytes(orfs_t4.translate()[0].seq) == b"MWA"
    orfs_rep = orfs_t4.replace(contig_indices=np.zeros(len(orfs_t4), dtype=np.uint32))
    assert orfs_rep.genetic_code is GeneticCode.MYCOPLASMA and orfs_rep == orfs_t4
    bacz_p = tmp_path / "orfs_t4.bacz"
    orfs_t4.save(bacz_p)
    orfs_rt = Orfs.load(bacz_p)
    assert orfs_rt == orfs_t4 and orfs_rt.genetic_code == GeneticCode.MYCOPLASMA
    assert bytes(orfs_rt.translate()[0].seq) == b"MWA"
    assert Orfs.from_arrow(orfs_t4).genetic_code is GeneticCode.MYCOPLASMA

    # Motifs.from_probs rejects transposed (K, L) matrices (both 2D stacked and sequence inputs)
    transposed = np.full((4, 8), 0.25, dtype=np.float32)
    with pytest.raises(ValueError, match="4 columns"):
        Motifs.from_probs([b"M_T"], transposed, alphabet=Alphabet.DNA)
    with pytest.raises(ValueError, match=r"\(L, 4\)"):
        Motifs.from_probs([b"M_T"], [transposed], alphabet=Alphabet.DNA)
    with pytest.raises(ValueError, match="4 columns"):
        Motifs.from_counts([b"M_T"], transposed, alphabet=Alphabet.DNA)
