r"""Uncalibrated `Pileups`, left-normalized `Indels`, `Variants.from_alignments`, and `bcftools csq` tests."""

import numpy as np

from baclib.interval import Interval, Intervals, Strand
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.pileup import Pileups
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.genome import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Reads, Seqs
from baclib.seq.variants import ConsequenceKind, Variant, Variants


class TestPileupsAndVariants:
    def test_pileup_depths_consensus_and_variant_extraction(self) -> None:
        ref = b"ACGTACGTACGTACGTACGTAAAACCCCGGGGTTTTACGTACGTACGT"
        alt_read = ref[:10] + b"T" + ref[11:20] + b"AAA" + ref[24:]
        alt_rc = Seqs.from_parts([b"r"], [alt_read]).reverse_complement()[0].seq.tobytes()

        targets = Seqs.from_parts([b"ref_0"], [ref])
        q_str = b"I" * len(alt_read)
        reads = Reads.from_parts(
            [b"r1", b"r2", b"r3", b"r4"],
            [alt_read, alt_read, alt_rc, alt_read],
            [q_str, q_str, q_str, q_str],
            phred_offset=33,
        )
        aligner = PairwiseAligner(
            matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, mode="wfa", emit_cigar=True, both_strands=True
        )
        alns = aligner(reads, targets, query_indices=[0, 1, 2, 3], target_indices=[0, 0, 0, 0])

        pileups = Pileups.from_alignments(
            reads,
            targets,
            alns.cigars,
            alns.query_intervals,
            alns.target_intervals,
            query_indices=alns.query_indices,
            target_indices=alns.target_indices,
        )
        assert len(pileups) == 1
        assert len(pileups.indels) == 1
        assert pileups.indels[0].pos == 20
        assert bool(pileups.indels.is_deletion[0]) and int(pileups.indels.counts[0]) == 4

        mean_d, breadth, min_d = pileups.interval_stats(
            Intervals(np.array([0], dtype=np.int32), np.array([15], dtype=np.int32), np.array([1], dtype=np.int8))
        )
        assert mean_d[0] >= 3.5 and breadth[0] == 1.0 and min_d[0] == 4

        cons, _ = pileups.consensus(targets, min_depth=2)
        assert cons[0].seq[10] == ord("T")

        variants = Variants.from_alignments(reads, targets, alns, min_alt_count=2, assign_haplotypes=True)
        assert len(variants) == 2
        assert Variants.from_arrow(variants) == variants
        assert variants.is_snp.tolist() == [True, False]
        assert variants.is_indel.tolist() == [False, True]
        snp = variants[0]
        indel = variants[1]
        assert snp.pos == 10 and bytes(snp.ref_allele.values) == b"G" and bytes(snp.alt_allele.values) == b"T"
        assert indel.pos == 20 and bytes(indel.ref_allele.values) == b"A" and len(indel.alt_allele) == 0

    def test_compound_csq_synonymous_missense_and_frameshift(self) -> None:
        cds = b"ATGGCTGCTAAAGCTTAA"
        contig = b"GGGG" + cds + b"CCCC"
        feat = Feature(
            FeatureKey.CDS, Interval(4, 4 + len(cds), Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"K02847"})
        )
        ann = AnnotatedSeqs.concat(
            [AnnotatedSeq(Seqs.from_parts([b"c0"], [contig])[0], Features.from_list([feat])).to_batch()]
        )

        v_syn = Variants.from_list([Variant(0, 9, b"T", b"C")])
        csq_syn = v_syn.csq(ann)
        assert len(csq_syn) == 1 and bool(csq_syn.is_synonymous[0]) and not bool(csq_syn.is_lof[0])

        v_mis = Variants.from_list([Variant(0, 11, b"C", b"A")])
        csq_mis, mut_p = v_mis.mutated_proteins(ann)
        assert bool(csq_mis.is_missense[0])
        assert mut_p[0].seq.tobytes() == b"MADKA"

        v_fs = Variants.from_list([Variant(0, 13, b"A", b"")])
        csq_fs = v_fs.csq(ann)
        assert bool(csq_fs.is_frameshift[0]) and bool(csq_fs.is_lof[0])
        assert bool(csq_fs[0].kind & ConsequenceKind.FRAMESHIFT)
