r"""Tests for `BioIO` (`open`, `open_stream`, `sniff`, `read`, `write`, `to_bytes`), 13-format round-trips, and stateful streaming readers."""

from compression import gzip, zstd
from io import BytesIO, RawIOBase
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from baclib.interval import Interval, Intervals, Strand
from baclib.io.auto import BioFormat, BioIO
from baclib.io.bacz import BaczReader
from baclib.io.bed import BedReader, BedWriter
from baclib.io.fasta import FastaReader, FastaWriter
from baclib.io.genbank import GenBankReader
from baclib.io.gff import GffReader, GffWriter
from baclib.io.hmm import HmmReader
from baclib.io.motif import MemeWriter
from baclib.io.newick import NewickReader, NewickWriter
from baclib.io.zstd import SeekableZstdFile
from baclib.phylo.models import PhyloTrees
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import HmmProfiles
from baclib.seq.align.pairwise import PairwiseAlignment, PairwiseAlignments
from baclib.seq.alphabet import Alphabet
from baclib.seq.annotated import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.assembly import Assemblies
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.reads.models import Reads
from baclib.seq.variants import Variant, Variants


class _NonSeekablePipe(RawIOBase):
    """Non-seekable binary stream simulating an OS pipe or network socket."""

    def __init__(self, payload: bytes) -> None:
        self._buf = BytesIO(payload)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def readinto(self, b: Any) -> int:
        mv = memoryview(b).cast("B")
        chunk = self._buf.read(len(mv))
        mv[: len(chunk)] = chunk
        return len(chunk)


class _DummyStdStream:
    def __init__(self, payload: bytes = b"") -> None:
        self.buffer = BytesIO(payload)


class TestBioFormatAndSniffing:
    def test_strenum_resolution_empty_fallback_and_zstd_stream(self, tmp_path: Path) -> None:
        assert BioFormat.FASTA == "fasta" and BioFormat.resolve("FASTA") is BioFormat.FASTA
        assert BioFormat.resolve(".fna.gz") is BioFormat.FASTA and BioFormat.resolve("gff3") is BioFormat.GFF
        assert BioFormat.from_path("AB307-0294.gbff.zst") is BioFormat.GENBANK and BioFormat.from_path("-") is None
        assert BioIO.strip_compression("AB307-0294.gbff.zst") == ("AB307-0294.gbff", "zst")
        assert BioFormat.FASTA.reader_cls is FastaReader and BioFormat.FASTA.writer_cls is FastaWriter
        assert BioFormat.GENBANK.writer_cls is None

        empty_fa = tmp_path / "empty.faa"
        empty_fa.write_bytes(b"")
        assert BioIO.sniff(empty_fa) is BioFormat.FASTA and len(BioIO.read(empty_fa)) == 0

        empty_gff_gz = tmp_path / "empty.gff3.gz"
        empty_gff_gz.write_bytes(gzip.compress(b""))
        assert BioIO.sniff(empty_gff_gz) is BioFormat.GFF
        ann = BioIO.read(empty_gff_gz)
        assert isinstance(ann, AnnotatedSeqs) and len(ann) == 0

        fna_zst = tmp_path / "contigs.fna.zst"
        seqs = Seqs.from_parts([b"s1"], [b"ACGT" * 20])
        BioIO.write(fna_zst, seqs)
        fna_plain = tmp_path / "contigs.fna"
        n_written = FastaWriter.to_file(fna_plain, seqs)
        assert n_written == fna_plain.stat().st_size and n_written > 0
        with BioIO.open_stream(fna_zst) as st:
            assert isinstance(st._raw, SeekableZstdFile) and st._raw.is_seekable_zstd
        assert BioIO.read(fna_zst, Seqs) == seqs

    def test_non_seekable_pipe_and_stdio_preservation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seqs = Seqs.from_parts([b"s1", b"s2"], [b"ATGCGTACGT" * 1000, b"GCTAGCTAGC" * 1000])
        gz_payload = BioIO.to_bytes(seqs, compression="gz")

        with pytest.raises(TypeError):
            BioIO.sniff(_NonSeekablePipe(gz_payload))

        with BioIO.open(_NonSeekablePipe(gz_payload)) as rdr:
            assert rdr.format is BioFormat.FASTA and BioIO.sniff(rdr) is BioFormat.FASTA
            loaded = BioIO.read(rdr, Seqs)
            assert not rdr.closed
        assert len(loaded) == 2 and loaded[1].seq.tobytes() == b"GCTAGCTAGC" * 1000

        fake_in, fake_out = _DummyStdStream(gz_payload), _DummyStdStream()
        monkeypatch.setattr("sys.stdin", fake_in)
        monkeypatch.setattr("sys.stdout", fake_out)
        with BioIO.open("-") as st_in:
            assert st_in.format is BioFormat.FASTA
            from_stdin = st_in.load()
        assert not fake_in.buffer.closed and len(from_stdin) == 2

        BioIO.write("-", from_stdin)
        assert not fake_out.buffer.closed and BioIO.read(fake_out.buffer.getvalue(), Seqs) == from_stdin


class TestPolymorphicBioIOReadWrite:
    def test_annotation_gff_bed_and_genbank_roundtrips(self, tmp_path: Path) -> None:
        dna = Seqs.from_parts([b"ctg1"], [b"ATGCGTACGTAGCTAGCTAG"])
        feat = Feature(
            FeatureKey.CDS, Interval(0, 18, Strand.FORWARD), Qualifiers.from_mapping({b"locus_tag": b"K02847_1"})
        )
        ann = AnnotatedSeq(dna[0], Features.from_list([feat]), is_circular=True).to_batch()

        gff_path = tmp_path / "record.gff3.zst"
        BioIO.write(gff_path, ann)
        assert BioIO.sniff(gff_path) is BioFormat.GFF
        ann_rt = BioIO.read(gff_path, AnnotatedSeqs)
        assert len(ann_rt) == 1 and bool(ann_rt.circular[0])
        assert ann_rt.seqs[0].seq.tobytes() == b"ATGCGTACGTAGCTAGCTAG"
        assert len(BioIO.read(gff_path, Features)) == 1 and BioIO.read(gff_path, Seqs)[0].id == b"ctg1"

        gff_no_fa = BioIO.to_bytes(ann, fmt="gff", include_fasta=False)
        ann_unseq = BioIO.read(gff_no_fa, AnnotatedSeqs)
        assert ann_unseq.seqs[0].id == b"ctg1" and int(ann_unseq.seqs.lengths[0]) == 0
        assert len(GffReader.parse_features(gff_no_fa)) == 1
        assert not GffWriter.to_bytes(ann, header=False, include_fasta=False).startswith(b"##gff-version")

        ann2 = AnnotatedSeq(
            Seqs.from_parts([b"ctg2"], [b"GCTAGCTAGCTAGCTAGCTA"])[0], Features.from_list([feat])
        ).to_batch()
        with GffWriter.from_bytes() as gw:
            gw.write(ann)
            gw.write(ann2)
            assert b"##FASTA" not in gw.getvalue()
        gff_multi = gw.getvalue()
        assert gff_multi.count(b"##gff-version 3\n") == 1 and gff_multi.count(b"##FASTA\n") == 1
        assert GffReader.parse_bytes(gff_multi) == AnnotatedSeqs.concat([ann, ann2])

        bed_path = tmp_path / "feats.bed.gz"
        BioIO.write(bed_path, ann.features, seqid=b"ctg1")
        assert BioIO.sniff(bed_path) is BioFormat.BED
        assert len(BioIO.read(bed_path, Features)) == 1
        assert BedReader.parse_intervals(BedWriter.to_bytes(Intervals.unstranded([0], [42]), bed6=False))[0].end == 42

        gb_raw = (
            b"LOCUS       AB307_1                   20 bp    DNA     circular BCT 01-JAN-2026\n"
            b"FEATURES             Location/Qualifiers\n"
            b"     CDS             1..18\n"
            b'                     /locus_tag="K02847_1"\n'
            b"ORIGIN\n        1 atgcgtacgt agctagctag\n//\n"
        )
        assert BioIO.sniff(gb_raw) is BioFormat.GENBANK
        gb_ann = BioIO.read(gb_raw, AnnotatedSeqs)
        assert len(gb_ann) == 1 and len(gb_ann.features) == 1
        with pytest.raises(NotImplementedError):
            BioIO.write(tmp_path / "readonly.gbk", ann)

    def test_all_remaining_formats_sniff_and_roundtrip(self, tmp_path: Path) -> None:
        dna = Seqs.from_parts([b"c1", b"c2"], [b"ATGCGTACGTAGCTAG", b"GCTAGCTAGCTAGCTA"])
        fa_b = BioIO.to_bytes(dna)
        assert BioIO.sniff(fa_b) is BioFormat.FASTA
        assert BioIO.read(gzip.compress(fa_b), Seqs)[0].seq.tobytes() == b"ATGCGTACGTAGCTAG"
        assert isinstance(BioIO.read(fa_b, Reads), Reads)
        assert isinstance(BioIO.read(fa_b, AnnotatedSeqs), AnnotatedSeqs)

        reads = Reads.from_parts([b"r1"], [b"ATGCGTACGT"], [b"IIIIIIIIII"], phred_offset=33)
        fq_b = BioIO.to_bytes(reads)
        assert BioIO.sniff(fq_b) is BioFormat.FASTQ
        assert isinstance(BioIO.read(fq_b, Reads), Reads) and len(BioIO.read(fq_b, Seqs)) == 1

        gfa_raw = b"H\tVN:Z:1.0\nS\ts1\tACGTACGT\nS\ts2\tTCGATCGA\nL\ts1\t+\ts2\t+\t0M\nP\tp1\ts1+,s2+\t*\n"
        assert BioIO.sniff(gfa_raw) is BioFormat.GFA
        sg = BioIO.read(gfa_raw, Assemblies)
        assert sg.total_nodes == 2 and BioIO.read(BioIO.to_bytes(sg), Assemblies).total_nodes == 2

        probs = np.array([[0.8, 0.1, 0.05, 0.05], [0.1, 0.7, 0.1, 0.1]], dtype=np.float32)
        motifs = Motifs.from_probs([b"M1"], [probs], alphabet=Alphabet.DNA)
        meme_b, tf_b = BioIO.to_bytes(motifs), BioIO.to_bytes(motifs, fmt="transfac")
        assert BioIO.sniff(meme_b) is BioFormat.MEME and len(BioIO.read(meme_b, Motifs)) == 1
        assert BioIO.sniff(tf_b) is BioFormat.TRANSFAC and len(BioIO.read(tf_b, Motifs)) == 1
        with MemeWriter.from_bytes() as mw:
            mw.write(motifs)
            mw.write(Motifs.from_probs([b"M2"], [probs], alphabet=Alphabet.DNA))
        meme_multi = mw.getvalue()
        assert meme_multi.count(b"MEME version 5") == 1 and len(BioIO.read(meme_multi, Motifs)) == 2

        prot = Seqs.from_parts(
            [b"K02847"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"]
        )
        hmms = HmmProfiles.from_seqs(prot)
        hmm_b = BioIO.to_bytes(hmms)
        assert BioIO.sniff(hmm_b) is BioFormat.HMM
        hmms_rt = BioIO.read(zstd.compress(hmm_b), HmmProfiles)
        assert len(hmms_rt) == 1 and hmms_rt[0].id == b"K02847" and len(hmms_rt[0]) == len(prot[0])
        np.testing.assert_allclose(hmms_rt[0].match_emissions, hmms[0].match_emissions, atol=1e-4)
        assert len(list(HmmReader.from_bytes(hmm_b + hmm_b))) == 2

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
        paf_b = BioIO.to_bytes(aln, queries=queries, targets=targets)
        assert BioIO.sniff(paf_b) is BioFormat.PAF
        aln_rt = BioIO.read(paf_b, PairwiseAlignments, queries=queries, targets=targets)
        assert len(aln_rt) == 1 and aln_rt[0].score == 30 and aln_rt.cigars.to_bytes_list() == [b"10=1X5="]

        vars_in = Variants.from_list(
            [
                Variant(0, 5, b"C", b"T", qual=90.0, frequency=1.0, depth=30, alt_depth=30),
                Variant(0, 10, b"GT", b"", qual=85.0, frequency=0.5, depth=20, alt_depth=10),
                Variant(0, 14, b"", b"AA", qual=80.0, frequency=0.75, depth=20, alt_depth=15, haplotype_id=1),
            ]
        )
        vcf_b = BioIO.to_bytes(vars_in, seqs=targets)
        assert BioIO.sniff(vcf_b) is BioFormat.VCF
        vars_rt = BioIO.read(vcf_b, Variants, seqs=targets)
        assert len(vars_rt) == 3 and vars_rt[2].haplotype_id == 1
        assert [bytes(v.ref_allele.values) for v in vars_rt] == [b"C", b"GT", b""]
        assert [bytes(v.alt_allele.values) for v in vars_rt] == [b"T", b"", b"AA"]

        nwk = b"((Z2491:0.12,'AB307-0294':0.18)[&&NHX:S=cladeA]95:0.25,(B5055:0.05,K12:0.07)0.88:0.15);\n"
        assert BioIO.sniff(nwk) is BioFormat.NEWICK
        trees, taxa = NewickReader.parse_with_taxa(nwk)
        assert [bytes(t) for t in taxa.tolist()] == [b"Z2491", b"AB307-0294", b"B5055", b"K12"]
        assert {95, 88}.issubset(set(trees.supports.tolist()))
        trees2, taxa2 = NewickReader.parse_with_taxa(NewickWriter.to_bytes(trees, taxa=taxa), taxa=taxa)
        assert len(trees2) == 1 and len(taxa2) == 4
        np.testing.assert_allclose(
            trees2.patristic_distances(tips_only=True).to_dense(),
            trees.patristic_distances(tips_only=True).to_dense(),
            atol=1e-10,
        )
        nwk_path = tmp_path / "out.nwk"
        BioIO.write(nwk_path, trees)
        assert len(BioIO.read(nwk_path, PhyloTrees)) == 1

        bacz_b = BioIO.to_bytes(dna, fmt="bacz")
        assert BioIO.sniff(bacz_b) is BioFormat.BACZ and BioIO.read(bacz_b, Seqs) == dna


def _drain(load_fn: Any, limit: int) -> list[Any]:
    parts: list[Any] = []
    while len(chunk := load_fn(limit=limit)) > 0:
        parts.append(chunk)
    return parts


def test_stateful_non_fastq_streaming_load_limit_and_bom(tmp_path: Path) -> None:
    seqs = Seqs.from_parts([f"s{i:02d}".encode() for i in range(11)], [b"ACGT" * (5 + i) for i in range(11)])
    fa_raw = b"\xef\xbb\xbf   " + BioIO.to_bytes(seqs, fmt="fasta")
    fa_path = tmp_path / "bom_spaces.fna"
    fa_path.write_bytes(fa_raw)

    assert FastaReader.parse_bytes(fa_raw) == seqs
    with pytest.raises(TypeError):
        cast(Any, FastaReader)(BytesIO(fa_raw), False)
    with pytest.raises(TypeError):
        cast(Any, BaczReader)(BytesIO(b""), 1024)
    with FastaReader.from_file(fa_path, chunk_size=64) as rdr:
        assert Seqs.concat(_drain(rdr.load, 3)) == seqs
    with FastaReader.from_bytes(fa_raw, chunk_size=64) as rdr:
        assert Seqs.concat(rdr.iter_batches(batch_size=4)) == seqs
    assert Seqs.concat(BioIO.iter_batches(fa_raw, Seqs, batch_size=3)) == seqs

    gff_raw = b"##gff-version 3\n" + b"".join(
        f"c1\tsrc\tCDS\t{1 + i * 100}\t{90 + i * 100}\t.\t+\t0\tID=g{i}\n".encode() for i in range(8)
    )
    with GffReader.from_bytes(gff_raw, chunk_size=64) as rdr:
        assert Features.concat(_drain(rdr.load_features, 3)) == GffReader.parse_features(gff_raw)
    assert Features.concat(BioIO.iter_batches(gff_raw, Features, batch_size=3)) == GffReader.parse_features(gff_raw)

    bed_raw = b"".join(f"c1\t{i * 50}\t{i * 50 + 40}\tfeat_{i}\t0\t+\n".encode() for i in range(7))
    with BedReader.from_bytes(bed_raw, chunk_size=48) as rdr:
        assert Features.concat(_drain(rdr.load, 3)) == BedReader.parse_bytes(bed_raw)

    gbk_rec = (
        b"LOCUS       seq_%d                 12 bp    DNA     linear   BCT 01-JAN-2026\n"
        b"FEATURES             Location/Qualifiers\n"
        b"     CDS             1..12\n"
        b'                     /locus_tag="g_%d"\n'
        b"ORIGIN\n        1 atggctgcttaa\n//\n"
    )
    gbk_raw = b"".join(gbk_rec % (i, i) for i in range(5))
    with GenBankReader.from_bytes(gbk_raw, chunk_size=96) as rdr:
        assert sum(len(x) for x in _drain(rdr.load, 2)) == 5

    nwk_raw = b"".join(f"(A{i}:0.1,B{i}:0.2);\n".encode() for i in range(5))
    with NewickReader.from_bytes(nwk_raw) as rdr:
        assert PhyloTrees.concat(_drain(rdr.load, 2)) == NewickReader.parse_bytes(nwk_raw)
