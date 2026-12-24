r"""Sequence manipulation, genetic code translation, exact 6-frame `OrfFinder`, and CSR `Genomes` tests."""

import numpy as np

from baclib.interval import Interval, Strand
from baclib.seq.alphabet import Alphabet, GeneticCode, ResidueScale
from baclib.seq.genome import AnnotatedSeq, AnnotatedSeqs, IntergenicOrientation
from baclib.seq.models import Feature, FeatureKey, Features, Qualifier, Qualifiers, Seqs
from baclib.seq.orf import OrfFinder, Orfs
from baclib.seq.reads import Reads, ReadTrimmer


class TestSeqsReadsAndTranslation:
    def test_seqs_extract_revcomp_circular_and_translate(self) -> None:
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

        prot = Seqs.from_parts([b"cds"], [b"ATGAAAGGGCCCTAA"]).translate(GeneticCode.BACTERIAL, to_stop=True)
        assert prot[0].seq.tobytes() == b"MKGP"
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
            assert not hasattr(scale, "map_bytes")
        assert not hasattr(GeneticCode, "translate")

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

    def test_reads_quality_filtering(self) -> None:
        reads = Reads.from_parts(
            [b"r1", b"r2"],
            [b"ACGTACGTACGT", b"ACGTACGTACGT"],
            [b"##########II", b"IIIIIIIIIIII"],
            phred_offset=33,
        )
        ees = reads.expected_errors
        assert ees[0] > ees[1]
        filtered = ReadTrimmer(mode="none", min_mean_qual=25.0)(reads)
        assert len(filtered) == 1 and filtered[0].id == b"r2"


class TestOrfFinderAndGenomes:
    def test_orf_finder_6frame_and_arrow_roundtrip(self) -> None:
        fwd_cds = b"ATG" + b"GCT" * 35 + b"TAA"
        rev_cds_sense = b"GTG" + b"CTG" * 32 + b"TAG"
        rev_cds_rc = Seqs.from_parts([b"rc"], [rev_cds_sense]).reverse_complement()[0].seq.tobytes()
        contig = b"AAAA" + fwd_cds + b"CCCCCCCCCC" + rev_cds_rc + b"TTTT"
        seqs = Seqs.from_parts([b"AB307_contig"], [contig])

        finder = OrfFinder(min_length=90, require_start=True, longest_per_stop=True, include_partial=False)
        orfs = finder(seqs)
        assert len(orfs) >= 2
        strands = set(orfs.intervals.strands.tolist())
        assert Strand.FORWARD in strands and Strand.REVERSE in strands

        prots = orfs.translate(to_stop=True)
        assert any(p.seq.tobytes() == b"M" + b"A" * 35 for p in prots)

        feats = orfs.to_features(prefix=b"AB307")
        assert len(feats) == len(orfs)
        orfs_rt = Orfs.from_arrow(orfs)
        assert len(orfs_rt) == len(orfs)
        np.testing.assert_array_equal(orfs_rt.intervals.starts, orfs.intervals.starts)

    def test_annotated_seqs_and_genomes_synteny_graph(self) -> None:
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
        ann = AnnotatedSeqs.concat([AnnotatedSeq(Seqs.from_parts([b"c1"], [seq])[0], feats).to_batch()])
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

        dir_genomes = ann.to_genomes(expand_twins=False)
        assert dir_genomes[0].nnz == 2
        assert dir_genomes.edge_orientations.tolist() == [
            int(IntergenicOrientation.CODIRECTIONAL),
            int(IntergenicOrientation.CONVERGENT),
        ]
