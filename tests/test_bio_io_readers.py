r"""Tests for `BioIO.read` target coercions, kwargs forwarding, interior `// text` handling, GenBank header metadata, and PAF streaming."""

import numpy as np
import pytest

from baclib.interval import Interval, Strand
from baclib.io.auto import BioIO
from baclib.io.base import BaseReader
from baclib.io.genbank import GenBankReader
from baclib.io.hmm import HmmReader, HmmWriter
from baclib.io.motif import TransfacReader
from baclib.io.paf import PafReader
from baclib.phylo.models import PhyloTrees
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import HmmProfiles
from baclib.seq.align.pairwise import PairwiseAlignment, PairwiseAlignments
from baclib.seq.annotated import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.assembly import Assemblies
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.reads.models import Reads
from baclib.seq.variants import Variants


class TestBioIOTargetReadAndKwargs:
    def test_all_target_coercions_and_kwargs_forwarding(self) -> None:
        for deleted in (
            "read_seqs",
            "read_reads",
            "read_annotated",
            "read_features",
            "read_assemblies",
            "read_motifs",
            "read_alignments",
            "read_variants",
            "read_hmms",
            "read_trees",
        ):
            assert not hasattr(BioIO, deleted)

        dna_mixed = b">ctg1 extra description\nacgtACGT\n>ctg2 second\nttggCCAA\n"
        seqs_raw = BioIO.read(dna_mixed, Seqs, uppercase=False, truncate_id=False)
        assert seqs_raw.ids.tolist() == [b"ctg1 extra description", b"ctg2 second"]
        assert seqs_raw[0].seq.tobytes() == b"acgtACGT"

        promoted_reads = BioIO.read(dna_mixed, Reads, default_qual=35, run_name=b"runA", limit=1)
        assert isinstance(promoted_reads, Reads) and len(promoted_reads) == 1
        assert promoted_reads.run_names.tolist() == [b"runA"]
        assert np.all(promoted_reads[0].qual == 35)
        with pytest.raises(TypeError, match="FASTQ-only"):
            BioIO.read(dna_mixed, Reads, phred_offset=33)

        fq_raw = b"@r1\nACGT\n+\nIIII\n@r2\nTGCA\n+\nHHHH\n"
        fq_reads = BioIO.read(fq_raw, Reads, phred_offset=33, limit=1)
        assert len(fq_reads) == 1 and fq_reads[0].id == b"r1"
        r1_fq = b"@p1/1\nACGT\n+\nIIII\n@p2/1\nTGCA\n+\nHHHH\n"
        r2_fq = b"@p1/2\nCGTA\n+\nIIII\n@p2/2\nGCAT\n+\nHHHH\n"
        paired = BioIO.read(r1_fq, Reads, r2=r2_fq)
        assert paired.n_pairs == 2 and paired.r1.ids.tolist() == [b"p1", b"p2"]
        assert Reads.concat(list(BioIO.iter_batches(r1_fq, Reads, r2=r2_fq, batch_size=2))) == paired

        dna = Seqs.from_parts([b"ctg1"], [b"ATGCGTACGTAGCTAGCTAG"])
        feat = Feature(
            FeatureKey.CDS,
            Interval(0, 18, Strand.FORWARD),
            Qualifiers.from_mapping({b"locus_tag": b"K02847_1"}),
        )
        ann = AnnotatedSeq(dna[0], Features.from_list([feat]), is_circular=True).to_batch()
        gff_no_fa = BioIO.to_bytes(ann, fmt="gff", include_fasta=False)
        ann_paired = BioIO.read(gff_no_fa, AnnotatedSeqs, seqs=dna)
        assert isinstance(ann_paired, AnnotatedSeqs)
        assert ann_paired.seqs[0].seq.tobytes() == b"ATGCGTACGTAGCTAGCTAG" and len(ann_paired.features) == 1

        bed_raw = b"ctg1\t0\t10\tf1\t0\t+\nctg1\t20\t35\tf2\t0\t-\n"
        feats_lim = BioIO.read(bed_raw, Features, limit=1)
        assert len(feats_lim) == 1 and feats_lim.intervals.ends.tolist() == [10]

        tf_raw = b"ID  M1\nP0  A  C  G  T\n01  10  0  0  0\n//\n"
        m_plain = BioIO.read(tf_raw, Motifs, pseudocount=0.0)
        m_smooth = BioIO.read(tf_raw, Motifs, pseudocount=1.0)
        assert isinstance(m_plain, Motifs) and float(m_plain[0].probs[0, 0]) == 1.0
        assert float(m_smooth[0].probs[0, 0]) < 1.0

        queries = Seqs.from_parts([b"q0", b"q1"], [b"ACGTACGTACGT", b"TTTTGGGGCCCC"])
        targets = Seqs.from_parts([b"t0", b"t1"], [b"AAAAACGTACGTACGTGGGG", b"CCCCTTTTGGGGCCCCAAAA"])
        aln = PairwiseAlignment(
            score=24,
            matches=12,
            mismatches=0,
            gaps=0,
            query_interval=Interval(0, 12, Strand.FORWARD),
            target_interval=Interval(4, 16, Strand.FORWARD),
            cigar=Cigars.parse([b"12="])[0],
            query_index=1,
            target_index=1,
            mapq=60,
        ).to_batch()
        paf_b = BioIO.to_bytes(aln, queries=queries, targets=targets)
        alns_rt = BioIO.read(paf_b, PairwiseAlignments, queries=queries, targets=targets)
        assert isinstance(alns_rt, PairwiseAlignments)
        assert alns_rt.query_indices.tolist() == [1] and alns_rt.target_indices.tolist() == [1]

        vcf_raw = (
            b"##fileformat=VCFv4.3\n"
            b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            b"t1\t5\t.\tT\tC\t90\tPASS\tDP=20;AF=1.0;AO=20\n"
            b"t1\t8\t.\tG\tA\t12\tLowQual\tDP=5;AF=0.4;AO=2\n"
        )
        v_all = BioIO.read(vcf_raw, Variants, seqs=targets, pass_only=False)
        v_pass = BioIO.read(vcf_raw, Variants, seqs=targets, pass_only=True)
        assert isinstance(v_pass, Variants) and len(v_all) == 2 and len(v_pass) == 1
        assert v_pass.seq_indices.tolist() == [1]

        prot = Seqs.from_parts(
            [b"H1", b"H2"],
            [
                b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQ",
                b"GQRWELALGRFWDYLRWVQMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQS",
            ],
        )
        hmm_b = BioIO.to_bytes(HmmProfiles.from_seqs(prot))
        hmms_lim = BioIO.read(hmm_b, HmmProfiles, limit=1)
        assert isinstance(hmms_lim, HmmProfiles) and len(hmms_lim) == 1 and hmms_lim[0].id == b"H1"

        asm_multi = BioIO.read(dna_mixed, Assemblies, per_record=True, expand_twins=False)
        assert isinstance(asm_multi, Assemblies) and len(asm_multi) == 2 and asm_multi.total_nodes == 2

        nwk = b"((Z2491:0.1,B5055:0.2):0.3,K12:0.4);\n"
        trees = BioIO.read(nwk, PhyloTrees, taxa=[b"K12", b"B5055", b"Z2491"])
        leaf_ids = sorted(int(t) for t in trees.taxon_ids[trees.is_leaf].tolist())
        assert len(trees) == 1 and leaf_ids == [1, 2, 3]


class TestSlashTerminatorsGenBankMetaAndPafStreaming:
    def test_interior_slash_text_in_hmm_transfac_and_genbank(self) -> None:
        rec_end, next_pos = BaseReader._find_slash_terminator(b"row1\n// not terminator\nrow2\n//\nrest")
        assert rec_end == len(b"row1\n// not terminator\nrow2\n//\n") and next_pos == rec_end

        prot = Seqs.from_parts([b"K02847"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQ"])
        hmm_raw = HmmWriter.to_bytes(HmmProfiles.from_seqs(prot))
        hmm_with_note = hmm_raw.replace(b"\nNAME ", b"\n// interior note\nNAME ", 1)
        assert len(HmmReader.parse_bytes(hmm_with_note + hmm_with_note, limit=1)) == 1
        with HmmReader.from_bytes(hmm_with_note + hmm_with_note, chunk_size=64) as rdr:
            assert [r.id for r in rdr] == [b"K02847", b"K02847"]

        tf_rec = b"XX\n// interior note\nID  Fur_box\nP0  A  C  G  T\n01  80  10  5  5\n02  5  10  80  5\n//\n"
        with TransfacReader.from_bytes(tf_rec + tf_rec, chunk_size=24) as rdr:
            tf_loaded = list(rdr)
        assert [m.id for m in tf_loaded] == [b"Fur_box", b"Fur_box"]

        gb_with_note = (
            b"LOCUS       AB307_1                  12 bp    DNA     linear   BCT 01-JAN-2026\n"
            b"COMMENT     Header note\n"
            b"// interior note line\n"
            b"            continued comment\n"
            b"FEATURES             Location/Qualifiers\n"
            b"     CDS             1..12\n"
            b'                     /locus_tag="b0001"\n'
            b"ORIGIN\n"
            b"        1 atggctgcttaa\n"
            b"//\n"
        )
        assert len(GenBankReader.parse_bytes(gb_with_note)) == 1
        with GenBankReader.from_bytes(gb_with_note + gb_with_note, chunk_size=40) as rdr:
            gb_recs = list(rdr)
        assert len(gb_recs) == 2 and all(r.seq.seq.tobytes() == b"ATGGCTGCTTAA" for r in gb_recs)

    def test_genbank_pubmed_and_biosample_parsing_after_pubmed(self) -> None:
        gb_dblink = (
            b"LOCUS       NC_000913                12 bp    DNA     circular BCT 01-JAN-2026\n"
            b"VERSION     NC_000913.3\n"
            b"REFERENCE   1  (bases 1 to 12)\n"
            b"   PUBMED   12345678\n"
            b"DBLINK      BioSample: SAMN00112233\n"
            b"FEATURES             Location/Qualifiers\n"
            b"     source          1..12\n"
            b'                     /mol_type="genomic DNA"\n'
            b"ORIGIN\n"
            b"        1 atggctgcttaa\n"
            b"//\n"
        )
        gb_comment = (
            b"LOCUS       AB307_2                  12 bp    DNA     linear   BCT 01-JAN-2026\n"
            b"REFERENCE   1  (bases 1 to 12)\n"
            b"   PUBMED   87654321\n"
            b"COMMENT     Genome sequencing metadata\n"
            b"            BioSample: SAMN99887766\n"
            b"FEATURES             Location/Qualifiers\n"
            b"     source          1..12\n"
            b'                     /mol_type="genomic DNA"\n'
            b"ORIGIN\n"
            b"        1 atggctgcttaa\n"
            b"//\n"
        )
        batch = GenBankReader.parse_bytes(gb_dblink + gb_comment)
        assert len(batch) == 2
        src0 = batch[0].features[0]
        src1 = batch[1].features[0]
        assert src0.key == FeatureKey.SOURCE and src1.key == FeatureKey.SOURCE
        assert src0.qualifiers[b"pubmed"].value.tobytes() == b"12345678"
        assert src0.qualifiers[b"biosample"].value.tobytes() == b"SAMN00112233"
        assert src1.qualifiers[b"pubmed"].value.tobytes() == b"87654321"
        assert src1.qualifiers[b"biosample"].value.tobytes() == b"SAMN99887766"

    def test_genbank_relaxed_slash_whitespace_and_missing_terminator_boundaries(self) -> None:
        def _rec(locus: bytes, seq: bytes, gene: bytes, term: bytes) -> bytes:
            return (
                b"LOCUS       "
                + locus
                + f"                 {len(seq)} bp    DNA     linear   BCT 01-JAN-2026\n".encode()
                + b"FEATURES             Location/Qualifiers\n"
                + f"     CDS             1..{len(seq)}\n".encode()
                + b'                     /gene="'
                + gene
                + b'"\n'
                + b"ORIGIN\n        1 "
                + seq
                + b"\n"
                + term
            )

        payload = (
            _rec(b"OL2", b"aagtcatga", b"wzy", b"//\t\n")
            + _rec(b"OL3", b"atgcgtacgtag", b"wzx", b"  //\n")
            + _rec(b"OL4", b"aagtcatga", b"galF", b"")
            + _rec(b"OL5", b"atggctgctgcttaa", b"ugd", b"\t//  \r\n")
        )
        batch = GenBankReader.parse_bytes(payload)
        assert len(batch) == 4
        assert batch.seqs.ids.tolist() == [b"OL2", b"OL3", b"OL4", b"OL5"]
        assert batch.seqs.lengths.tolist() == [9, 12, 9, 15]
        assert [batch[i].seq.seq.tobytes() for i in range(4)] == [
            b"AAGTCATGA",
            b"ATGCGTACGTAG",
            b"AAGTCATGA",
            b"ATGGCTGCTGCTTAA",
        ]
        assert [len(batch[i].features) for i in range(4)] == [1, 1, 1, 1]
        assert [batch[i].features[0].qualifiers[b"gene"].value.tobytes() for i in range(4)] == [
            b"wzy",
            b"wzx",
            b"galF",
            b"ugd",
        ]
        assert [int(batch[i].features[0].interval.end) for i in range(4)] == [9, 12, 9, 15]

        limited = GenBankReader.parse_bytes(payload, limit=3)
        assert limited.seqs.ids.tolist() == [b"OL2", b"OL3", b"OL4"]

        with GenBankReader.from_bytes(payload, chunk_size=37) as rdr:
            streamed = AnnotatedSeqs.concat([r.to_batch() for r in rdr])
        assert streamed == batch
        iter_batch = AnnotatedSeqs.concat(list(BioIO.iter_batches(payload, AnnotatedSeqs, batch_size=2, chunk_size=37)))
        assert iter_batch == batch

    def test_paf_reader_single_side_multi_chunk_id_stability(self) -> None:
        queries = Seqs.from_parts([b"qA", b"qB"], [b"A" * 50, b"C" * 50])
        targets = Seqs.from_parts([b"tA", b"tB"], [b"A" * 100, b"C" * 100])
        paf_lines = [
            b"qA\t50\t0\t50\t+\ttA\t100\t0\t50\t50\t50\t60\n",
            b"qB\t50\t0\t50\t+\ttB\t100\t10\t60\t50\t50\t60\n",
            b"qA\t50\t0\t50\t-\ttB\t100\t20\t70\t48\t50\t55\n",
            b"qB\t50\t0\t50\t+\ttA\t100\t30\t80\t49\t50\t58\n",
        ]
        paf_raw = b"".join(paf_lines)

        exp_q_only = PafReader.parse_bytes(paf_raw, queries=queries)
        with PafReader.from_bytes(paf_raw, queries=queries, chunk_size=48) as rdr:
            stream_q_only = PairwiseAlignments.from_list(list(rdr))
        assert stream_q_only == exp_q_only
        assert stream_q_only.target_indices.tolist() == [0, 1, 1, 0]

        exp_t_only = PafReader.parse_bytes(paf_raw, targets=targets)
        with PafReader.from_bytes(paf_raw, targets=targets, chunk_size=48) as rdr:
            stream_t_only = PairwiseAlignments.from_list(list(rdr))
        assert stream_t_only == exp_t_only
        assert stream_t_only.query_indices.tolist() == [0, 1, 0, 1]
