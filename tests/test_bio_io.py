r"""Tests for redesigned `BioIO` (`open`, `read`, `write`, `to_bytes`), `BioFormat(StrEnum)`, `GffReader`/`GffWriter`, and `AlphabetSniffer`."""

from compression import gzip
from io import BytesIO, RawIOBase
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.interval import Interval, Strand
from baclib.io.auto import BioFormat, BioIO
from baclib.io.fasta import FastaReader, FastaWriter
from baclib.io.gff import GffReader
from baclib.phylo.models import PhyloTrees
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.hmm import HmmProfiles
from baclib.seq.align.pairwise import PairwiseAlignment, PairwiseAlignments
from baclib.seq.alphabet import Alphabet, AlphabetSniffer
from baclib.seq.assembly import Assemblies
from baclib.seq.genome import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.reads import Reads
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
    def test_strenum_resolution_and_empty_file_fallback(self, tmp_path: Path) -> None:
        assert BioFormat.FASTA == "fasta"
        assert BioFormat.resolve("FASTA") is BioFormat.FASTA
        assert BioFormat.resolve(".fna.gz") is BioFormat.FASTA
        assert BioFormat.resolve("gff3") is BioFormat.GFF
        assert BioFormat.from_path("AB307-0294.gbff.zst") is BioFormat.GENBANK
        assert BioFormat.from_path("-") is None
        assert BioFormat.FASTA.reader_cls is FastaReader
        assert BioFormat.FASTA.writer_cls is FastaWriter
        assert BioFormat.GENBANK.writer_cls is None

        empty_fa = tmp_path / "empty.faa"
        empty_fa.write_bytes(b"")
        assert BioIO.sniff(empty_fa) is BioFormat.FASTA
        assert len(BioIO.read(empty_fa)) == 0

        empty_gff_gz = tmp_path / "empty.gff3.gz"
        empty_gff_gz.write_bytes(gzip.compress(b""))
        assert BioIO.sniff(empty_gff_gz) is BioFormat.GFF
        ann = BioIO.read(empty_gff_gz)
        assert isinstance(ann, AnnotatedSeqs) and len(ann) == 0

    def test_non_seekable_pipe_and_stdio_preservation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seqs = Seqs.from_parts([b"s1", b"s2"], [b"ATGCGTACGT" * 1000, b"GCTAGCTAGC" * 1000])
        gz_payload = BioIO.to_bytes(seqs, compression="gz")

        with pytest.raises(TypeError):
            BioIO.sniff(_NonSeekablePipe(gz_payload))

        pipe = _NonSeekablePipe(gz_payload)
        with BioIO.open(pipe) as rdr:
            assert rdr.format is BioFormat.FASTA
            assert BioIO.sniff(rdr) is BioFormat.FASTA
            loaded = BioIO.read_seqs(rdr)
            assert not rdr.closed
        assert len(loaded) == 2 and loaded[1].seq.tobytes() == b"GCTAGCTAGC" * 1000

        fake_in = _DummyStdStream(gz_payload)
        fake_out = _DummyStdStream()
        monkeypatch.setattr("sys.stdin", fake_in)
        monkeypatch.setattr("sys.stdout", fake_out)

        with BioIO.open("-") as st_in:
            assert st_in.format is BioFormat.FASTA
            from_stdin = st_in.load()
        assert not fake_in.buffer.closed
        assert len(from_stdin) == 2

        BioIO.write("-", from_stdin)
        assert not fake_out.buffer.closed
        assert BioIO.read(fake_out.buffer.getvalue()) == from_stdin


class TestPolymorphicBioIOReadWrite:
    def test_polymorphic_read_coercion_and_gff_symmetry(self, tmp_path: Path) -> None:
        dna = Seqs.from_parts([b"ctg1"], [b"ATGCGTACGTAGCTAGCTAG"])
        feat = Feature(
            FeatureKey.CDS, Interval(0, 18, Strand.FORWARD), Qualifiers.from_mapping({b"locus_tag": b"K02847_1"})
        )
        ann = AnnotatedSeq(dna[0], Features.from_list([feat]), is_circular=True).to_batch()

        # GFF with ##FASTA round-trip via BioIO.write / BioIO.read
        gff_path = tmp_path / "record.gff3.zst"
        BioIO.write(gff_path, ann)
        ann_rt = BioIO.read(gff_path)
        assert isinstance(ann_rt, AnnotatedSeqs)
        assert len(ann_rt) == 1 and bool(ann_rt.circular[0])
        assert ann_rt.seqs[0].seq.tobytes() == b"ATGCGTACGTAGCTAGCTAG"
        assert len(BioIO.read(gff_path, Features)) == 1
        assert BioIO.read(gff_path, Seqs)[0].id == b"ctg1"

        # GFF without ##FASTA still returns AnnotatedSeqs preserving contig IDs
        gff_no_fa = BioIO.to_bytes(ann, fmt="gff", include_fasta=False)
        ann_unseq = BioIO.read(gff_no_fa)
        assert isinstance(ann_unseq, AnnotatedSeqs)
        assert ann_unseq.seqs[0].id == b"ctg1" and int(ann_unseq.seqs.lengths[0]) == 0
        assert len(GffReader.parse_features(gff_no_fa)) == 1

        # Flat Features written directly via BioIO.write -> GFF or BED
        bed_path = tmp_path / "feats.bed.gz"
        BioIO.write(bed_path, ann.features, seqid=b"ctg1")
        bed_feats = BioIO.read(bed_path)
        assert isinstance(bed_feats, Features) and len(bed_feats) == 1

        with pytest.raises(NotImplementedError):
            BioIO.write(tmp_path / "readonly.gbk", ann)

    def test_all_remaining_formats_polymorphic_roundtrip(self, tmp_path: Path) -> None:
        dna = Seqs.from_parts([b"c1", b"c2"], [b"ATGCGTACGTAGCTAG", b"GCTAGCTAGCTAGCTA"])
        reads = Reads.from_parts([b"r1"], [b"ATGCGTACGT"], [b"IIIIIIIIII"])
        assert isinstance(BioIO.read(BioIO.to_bytes(reads)), Reads)
        assert isinstance(BioIO.read(BioIO.to_bytes(dna), Reads), Reads)
        assert isinstance(BioIO.read(BioIO.to_bytes(dna), AnnotatedSeqs), AnnotatedSeqs)

        asm = Assemblies.from_seqs(dna)
        assert isinstance(BioIO.read(BioIO.to_bytes(asm)), Assemblies)

        probs = np.array([[0.8, 0.1, 0.05, 0.05], [0.1, 0.7, 0.1, 0.1]], dtype=np.float32)
        motifs = Motifs.from_probs([b"M1"], [probs], alphabet=Alphabet.DNA)
        assert isinstance(BioIO.read(BioIO.to_bytes(motifs)), Motifs)
        assert isinstance(BioIO.read(BioIO.to_bytes(motifs, fmt="transfac")), Motifs)

        prot = Seqs.from_parts([b"K02847"], [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQ"])
        hmms = HmmProfiles.from_seqs(prot)
        assert isinstance(BioIO.read(BioIO.to_bytes(hmms, compression="gz")), HmmProfiles)

        aln = PairwiseAlignment(
            score=20,
            matches=10,
            mismatches=0,
            gaps=0,
            query_interval=Interval(0, 10, Strand.FORWARD),
            target_interval=Interval(0, 10, Strand.FORWARD),
            cigar=Cigars.parse([b"10="])[0],
        ).to_batch()
        paf_b = BioIO.to_bytes(aln, queries=dna[:1], targets=dna[1:])
        assert isinstance(BioIO.read(paf_b, PairwiseAlignments, queries=dna[:1], targets=dna[1:]), PairwiseAlignments)

        var = Variants.from_list([Variant(0, 2, b"G", b"A", qual=90.0)])
        vcf_b = BioIO.to_bytes(var, seqs=dna[:1])
        assert isinstance(BioIO.read(vcf_b, Variants, seqs=dna[:1]), Variants)

        trees = BioIO.read(b"((A:0.1,B:0.2):0.3,C:0.4);\n")
        assert isinstance(trees, PhyloTrees)
        nwk_path = tmp_path / "out.nwk"
        BioIO.write(nwk_path, trees)
        assert len(BioIO.read(nwk_path, PhyloTrees)) == 1


class TestAlphabetSniffer:
    def test_dna_rna_amino_and_sliced_seqs_inference(self) -> None:
        sniffer = AlphabetSniffer.DEFAULT
        assert sniffer(b"atgcgtacgtNNNacgt") is Alphabet.DNA
        assert sniffer(b"augcguacguNNNacgu") is Alphabet.RNA
        assert sniffer(b"ATGCRYSWKMBDHVN" + b"ATGC" * 20) is Alphabet.DNA
        assert sniffer(b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELR") is Alphabet.AMINO
        # Short peptide with zero EFILPQZJO letters still exceeds 20% class-5 threshold
        assert sniffer(b"DKMRSVWYACGT") is Alphabet.AMINO
        assert AlphabetSniffer(default=Alphabet.RNA)(b"NNNN---***") is Alphabet.RNA
        assert not hasattr(AlphabetSniffer, "sniff")

        mixed = Seqs.from_parts(
            [b"dna", b"rna", b"prot"],
            [b"ATGCGTACGTAGCTAGCTAG", b"AUGCGUACGUAGCUAGCUAG", b"MKVLWAALLVTFLAGCQAKV"],
        )
        assert mixed[:1].infer_alphabet() is Alphabet.DNA
        assert mixed[1:2].infer_alphabet() is Alphabet.RNA
        assert mixed[[2]].infer_alphabet() is Alphabet.AMINO
        assert Seqs.empty().infer_alphabet() is Alphabet.DNA
