r"""Round-trip, compression, and `BioIO` auto-sniffing tests across all 12 `baclib.io` genomics formats."""

from compression import gzip, zstd
from pathlib import Path

import numpy as np

from baclib.hashing import BloomFilter
from baclib.interval import Interval, Intervals, Strand
from baclib.io.auto import BioFormat, BioIO
from baclib.io.bed import BedReader, BedWriter
from baclib.io.fasta import FastaWriter
from baclib.io.fastq import FastqReader, FastqWriter
from baclib.io.genbank import GenBankReader
from baclib.io.gfa import GfaReader, GfaWriter
from baclib.io.gff import GffReader, GffWriter
from baclib.io.hmm import HmmReader, HmmWriter
from baclib.io.motif import MemeReader, MemeWriter, TransfacReader, TransfacWriter
from baclib.io.newick import NewickReader, NewickWriter
from baclib.io.paf import PafWriter
from baclib.io.vcf import VcfWriter
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import HmmProfiles
from baclib.seq.align.pairwise import PairwiseAlignment
from baclib.seq.alphabet import Alphabet
from baclib.seq.genome import AnnotatedSeq
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.reads import Reads
from baclib.seq.variants import Variant, Variants


class TestSequenceAndAnnotationIO:
    def test_fasta_fastq_sieve_genbank_gff_gfa_roundtrips(self, tmp_path: Path) -> None:
        seqs = Seqs.from_parts([b"AB307_1", b"AB307_2"], [b"ATGCGTACGTAGCTAGCTAG", b"GCTAGCTAGCTAGCTA"])
        fa_bytes = FastaWriter.to_bytes(seqs)
        assert BioIO.sniff(fa_bytes) == BioFormat.FASTA
        assert BioIO.read_seqs(gzip.compress(fa_bytes))[0].seq.tobytes() == b"ATGCGTACGTAGCTAGCTAG"

        reads = Reads.from_parts(
            [b"r1", b"r2"],
            [b"ATGCGTACGTAGCTAGCTAG", b"TTTTTTTTTTTTTTTTTTTT"],
            [b"IIIIIIIIIIIIIIIIIIII", b"####################"],
            phred_offset=33,
        )
        fq_gz = tmp_path / "reads.fastq.gz"
        FastqWriter.to_file(fq_gz, reads)
        assert BioIO.sniff(fq_gz) == BioFormat.FASTQ
        assert len(BioIO.read_seqs(fq_gz)) == 2

        seeds = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=7, w=1, canonical=True)(seqs[:1])
        bf = BloomFilter.from_hashes(seeds.hashes, fpr=0.001)
        with FastqReader.from_file(fq_gz, bloom=bf, hasher=NtHash2.DNA, k=7, canonical=True, min_hits=1) as reader:
            kept = Reads.concat(list(reader.iter_batches(batch_size=1)))
        assert len(kept) == 1 and kept[0].id == b"r1"

        gb_raw = (
            b"LOCUS       AB307_1                   20 bp    DNA     circular BCT 01-JAN-2026\n"
            b"FEATURES             Location/Qualifiers\n"
            b"     CDS             1..18\n"
            b'                     /locus_tag="K02847_1"\n'
            b"ORIGIN\n"
            b"        1 atgcgtacgt agctagctag\n"
            b"//\n"
        )
        assert BioIO.sniff(gb_raw) == BioFormat.GENBANK
        gb_ann = GenBankReader.parse_bytes(gb_raw)
        assert len(gb_ann) == 1 and len(gb_ann.features) == 1

        feat = Feature(
            FeatureKey.CDS, Interval(0, 18, Strand.FORWARD), Qualifiers.from_mapping({b"locus_tag": b"K02847_1"})
        )
        ann = AnnotatedSeq(seqs[0], Features.from_list([feat]), is_circular=True).to_batch()
        gff_bytes = GffWriter.to_annotated_bytes(ann, include_fasta=True)
        assert BioIO.sniff(gff_bytes) == BioFormat.GFF
        ann_rt = GffReader.parse_bytes(gff_bytes)
        assert len(ann_rt) == 1 and len(ann_rt.features) == 1

        gfa_raw = b"H\tVN:Z:1.0\nS\ts1\tACGTACGT\nS\ts2\tTCGATCGA\nL\ts1\t+\ts2\t+\t0M\nP\tp1\ts1+,s2+\t*\n"
        assert BioIO.sniff(gfa_raw) == BioFormat.GFA
        sg = GfaReader.parse_bytes(gfa_raw)
        assert sg.total_nodes == 2
        gfa_rt = GfaWriter.to_bytes(sg)
        assert GfaReader.parse_bytes(gfa_rt).total_nodes == 2


class TestMotifHmmAndNewickIO:
    def test_meme_transfac_and_hmmer3_roundtrips(self) -> None:
        probs = np.array(
            [[0.85, 0.05, 0.05, 0.05], [0.05, 0.85, 0.05, 0.05], [0.05, 0.05, 0.85, 0.05]], dtype=np.float32
        )
        motifs = Motifs.from_probs([b"M001"], [probs], alphabet=Alphabet.DNA)
        meme_b = MemeWriter.to_bytes(motifs)
        tf_b = TransfacWriter.to_bytes(motifs)
        assert BioIO.sniff(meme_b) == BioFormat.MEME
        assert BioIO.sniff(tf_b) == BioFormat.TRANSFAC
        assert len(MemeReader.parse_bytes(meme_b)) == 1
        assert len(TransfacReader.parse_bytes(tf_b)) == 1

        prot = Seqs.from_parts(
            [b"K02847"],
            [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"],
        )
        hmms = HmmProfiles.from_seqs(prot)
        hmm_b = HmmWriter.to_bytes(hmms)
        assert BioIO.sniff(hmm_b) == BioFormat.HMM
        hmms_rt = BioIO.read_hmms(zstd.compress(hmm_b))
        assert len(hmms_rt) == 1 and hmms_rt[0].id == b"K02847" and len(hmms_rt[0]) == len(prot[0])
        np.testing.assert_allclose(hmms_rt[0].match_emissions, hmms[0].match_emissions, atol=1e-4)
        assert len(list(HmmReader.from_bytes(hmm_b + hmm_b))) == 2

    def test_newick_roundtrip_quotes_comments_and_support(self) -> None:
        nwk = b"((Z2491:0.12,'AB307-0294':0.18)[&&NHX:S=cladeA]95:0.25,(B5055:0.05,K12:0.07)0.88:0.15);\n"
        assert BioIO.sniff(nwk) == BioFormat.NEWICK
        trees, taxa = NewickReader.parse_with_taxa(nwk)
        assert len(trees) == 1
        assert [bytes(t) for t in taxa.tolist()] == [b"Z2491", b"AB307-0294", b"B5055", b"K12"]
        sup = set(trees.supports.tolist())
        assert 95 in sup and 88 in sup

        out_nwk = NewickWriter.to_bytes(trees, taxa=taxa)
        trees2, taxa2 = NewickReader.parse_with_taxa(out_nwk, taxa=taxa)
        assert len(trees2) == 1 and len(taxa2) == 4
        np.testing.assert_allclose(
            trees2.patristic_distances(tips_only=True),
            trees.patristic_distances(tips_only=True),
            atol=1e-2,
        )


class TestPafBedAndVcfIO:
    def test_paf_bed_and_vcf_roundtrips(self) -> None:
        queries = Seqs.from_parts([b"read_1"], [b"ACGTACGTACGTACGT"])
        targets = Seqs.from_parts([b"contig_1"], [b"AAAAACGTACGTACGTACGTGGGG"])
        aln = PairwiseAlignment(
            score=30,
            matches=15,
            mismatches=1,
            gaps=0,
            query_interval=Interval(0, 16, Strand.FORWARD),
            target_interval=Interval(4, 20, Strand.FORWARD),
            cigar=Cigars.parse([b"10=1X5="])[0],
            query_index=0,
            target_index=0,
            mapq=60,
        ).to_batch()
        paf_b = PafWriter.to_bytes(aln, queries=queries, targets=targets)
        assert BioIO.sniff(paf_b) == BioFormat.PAF
        aln_rt = BioIO.read_alignments(paf_b, queries=queries, targets=targets)
        assert len(aln_rt) == 1 and aln_rt[0].score == 30
        assert aln_rt[0].matches == 15 and aln_rt[0].mismatches == 1
        assert aln_rt.cigars.to_bytes_list() == [b"10=1X5="]

        bed_feats = Features.from_list(
            [
                Feature(
                    FeatureKey.CDS,
                    Interval(10, 100, Strand.FORWARD),
                    Qualifiers.from_mapping({b"ID": b"g1", b"score": b"50"}),
                ),
                Feature(
                    FeatureKey.GENE,
                    Interval(200, 350, Strand.REVERSE),
                    Qualifiers.from_mapping({b"ID": b"g2", b"score": b"80"}),
                ),
            ]
        )
        bed_b = BedWriter.to_bytes(bed_feats, seqid=b"contig_1")
        assert BioIO.sniff(bed_b) == BioFormat.BED
        feats_rt = BioIO.read_features(bed_b)
        assert len(feats_rt) == 2
        np.testing.assert_array_equal(feats_rt.intervals.starts, np.array([10, 200], dtype=np.int32))
        iv_b = BedWriter.intervals_to_bytes(
            Intervals(np.array([0], dtype=np.int32), np.array([42], dtype=np.int32), np.array([0], dtype=np.int8))
        )
        assert BedReader.parse_intervals(iv_b)[0].end == 42

        vars_in = Variants.from_list(
            [
                Variant(0, 5, b"C", b"T", qual=90.0, frequency=1.0, depth=30, alt_depth=30),
                Variant(0, 10, b"GT", b"", qual=85.0, frequency=0.5, depth=20, alt_depth=10),
                Variant(0, 14, b"", b"AA", qual=80.0, frequency=0.75, depth=20, alt_depth=15, haplotype_id=1),
            ]
        )
        vcf_b = VcfWriter.to_bytes(vars_in, seqs=targets)
        assert BioIO.sniff(vcf_b) == BioFormat.VCF
        vars_rt = BioIO.read_variants(vcf_b, seqs=targets)
        assert len(vars_rt) == 3
        np.testing.assert_array_equal(vars_rt.positions, vars_in.positions)
        assert [bytes(v.ref_allele.values) for v in vars_rt] == [b"C", b"GT", b""]
        assert [bytes(v.alt_allele.values) for v in vars_rt] == [b"T", b"", b"AA"]
        assert vars_rt[2].haplotype_id == 1
