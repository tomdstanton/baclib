"""Tests for Rust-accelerated TsvWriter, BioIO TSV dispatch, and Bed/Vcf/PafWriter subclasses."""

import gzip
import io
import sys
from enum import IntFlag
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from baclib.interval import Interval, Intervals, Strand
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczWriter
from baclib.io.base import BaseWriter, BioFormat
from baclib.io.bed import BedReader, BedWriter
from baclib.io.gff import GffReader, GffWriter
from baclib.io.motif import MemeReader, MemeWriter
from baclib.io.paf import PafReader, PafWriter
from baclib.io.tsv import TsvWriter
from baclib.io.vcf import VcfReader, VcfWriter
from baclib.io.zstd import SeekableZstd
from baclib.math.clustering import Clusters
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.pairwise import PairwiseAlignment
from baclib.seq.alphabet import Alphabet
from baclib.seq.annotated import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.gene import Genes
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.variants import Variant, Variants


class _DemoFlag(IntFlag):
    CORE = 1
    PLASMID = 2
    MOBILE = 4
    HIGH_BIT = 512


class _ExpandedProjectionWriter(TsvWriter[Interval, Intervals]):
    """Custom subclass exercising preamble, multi-row expansion, and zero-row filtering."""

    COLUMNS: ClassVar[tuple[str, ...]] = ("locus", "pos", "label", "flag", "score", "note")

    def __init__(self, handle: Any, *, repeat: int = 2, **kwargs: Any) -> None:
        self._repeat = int(repeat)
        super().__init__(handle, **kwargs)

    def _preamble(self) -> bytes:
        return b"#demo-version=1\n" if self.header else b""

    def _extract_columns(self, batch: Intervals, names: tuple[str, ...]) -> dict[str, Any]:
        if self._repeat <= 0:
            return {n: np.empty(0, dtype=np.int32) for n in names}
        starts = np.repeat(batch.starts, self._repeat)
        n = len(starts)
        out: dict[str, Any] = {}
        for col in names:
            if col == "locus":
                out[col] = self.const_column(b"NC_000913.3", n)
            elif col == "pos":
                out[col] = starts
            elif col == "label":
                out[col] = [b"a\tb\nc\rd\x00e" if i % 2 == 0 else None for i in range(n)]
            elif col == "flag":
                out[col] = self.format_flags(
                    np.array(
                        [0, int(_DemoFlag.CORE | _DemoFlag.PLASMID), int(_DemoFlag.HIGH_BIT)] * n, dtype=np.uint32
                    )[:n],
                    _DemoFlag,
                )
            elif col == "score":
                vals = np.full(n, 1.25, dtype=np.float64)
                if n > 1:
                    vals[1] = np.nan
                if n > 2:
                    vals[2] = np.inf
                out[col] = vals
            elif col == "note":
                out[col] = self.optional_trailing([b"ok" if i == 0 else b"" for i in range(n)])
        return out


class TestTsvWriterCore:
    def test_auto_discovery_nested_alleles_cigars_and_ragged(self) -> None:
        ivs = Intervals(np.array([10, 100], np.int32), np.array([90, 220], np.int32), np.array([1, -1], np.int8))
        genes = Genes(
            intervals=ivs,
            seqs=Seqs.from_parts([b"g1", b"g2"], [b"ATGAAA", b"ATGCCC"]),
            contig_indices=np.array([0, 1], np.uint32),
            is_partial=np.array([False, True], np.bool_),
            partial_5p=np.array([False, True], np.bool_),
            partial_3p=np.array([False, False], np.bool_),
            scores=np.array([42.5, 19.25], np.float32),
            translation_tables=np.array([11, 4], np.uint8),
        )
        raw = TsvWriter.to_bytes(genes, float_precision=2)
        lines = raw.decode().splitlines()
        assert lines[0] == (
            "intervals_starts\tintervals_ends\tintervals_strands\tcontig_indices\t"
            "is_partial\tpartial_5p\tpartial_3p\tscores\ttranslation_tables"
        )
        assert lines[1] == "10\t90\t1\t0\tfalse\tfalse\tfalse\t42.50\t11"
        assert lines[2] == "100\t220\t-1\t1\ttrue\ttrue\tfalse\t19.25\t4"

        # RaggedBatch skips raw ragged tape & offsets (Seqs -> ids, lengths).
        seqs_raw = TsvWriter.to_bytes(Seqs.from_parts([b"c1", b"c2"], [b"ACGT", b"GG"]))
        assert seqs_raw == b"ids\tlengths\nc1\t4\nc2\t2\n"

        # 1-to-1 Alleles & Cigars serialize directly as text columns.
        var_batch = Variants.from_list([Variant(0, 5, b"G", b"A", qual=70.0, frequency=0.5, depth=20, alt_depth=10)])
        var_tsv = TsvWriter.to_bytes(var_batch, columns=["positions", "refs", "alts", "qualities"], float_precision=1)
        assert var_tsv == b"positions\trefs\talts\tqualities\n5\tG\tA\t70.0\n"

        aln = PairwiseAlignment(
            query_index=0,
            target_index=0,
            score=20,
            matches=10,
            mismatches=0,
            gaps=0,
            query_interval=Interval(0, 10, Strand.FORWARD),
            target_interval=Interval(2, 12, Strand.FORWARD),
            cigar=Cigars.parse([b"10="])[0],
        ).to_batch()
        aln_tsv = TsvWriter.to_bytes(aln, columns=["scores", "cigars", "query_intervals_starts"])
        assert aln_tsv == b"scores\tcigars\tquery_intervals_starts\n20\t10=\t0\n"

    def test_columns_validation_csv_sanitization_and_flags(self) -> None:
        ivs = Intervals(np.array([5, 25], np.int32), np.array([15, 45], np.int32), np.array([1, -1], np.int8))
        csv_bytes = TsvWriter.to_bytes(ivs, columns=["ends", "starts"], sep=",", header=False)
        assert csv_bytes == b"15,5\n45,25\n"

        with pytest.raises(ValueError, match="Unknown column"):
            TsvWriter.to_bytes(ivs, columns=["starts", "nonexistent"])

        with pytest.raises(ValueError, match="sep must be a non-empty"):
            TsvWriter.to_bytes(ivs, sep=b"")

        with pytest.raises(ValueError, match="float_precision"):
            TsvWriter.to_bytes(ivs, float_precision=20)

        # Subclass expansion (n_rows != len(batch)), sanitization, NaN/inf -> NA, high-bit IntFlag, omit_if_empty.
        expanded = _ExpandedProjectionWriter.to_bytes(ivs, repeat=2, float_precision=2)
        lines = expanded.decode().splitlines()
        assert lines[0] == "#demo-version=1"
        assert lines[1] == "locus\tpos\tlabel\tflag\tscore\tnote"
        assert len(lines) == 6
        assert lines[2] == "NC_000913.3\t5\ta b c d e\tNONE\t1.25\tok"
        assert lines[3] == "NC_000913.3\t5\tNA\tCORE|PLASMID\tNA"
        assert lines[4] == "NC_000913.3\t25\ta b c d e\tHIGH_BIT\tNA"
        assert lines[5] == "NC_000913.3\t25\tNA\tNONE\t1.25"

        # Zero-row extraction & empty input batch still emit preamble + header.
        assert _ExpandedProjectionWriter.to_bytes(ivs, repeat=0) == (
            b"#demo-version=1\nlocus\tpos\tlabel\tflag\tscore\tnote\n"
        )
        assert _ExpandedProjectionWriter.to_bytes(Intervals.empty()) == (
            b"#demo-version=1\nlocus\tpos\tlabel\tflag\tscore\tnote\n"
        )

        # Custom subclass must never overwrite BioFormat.TSV in the central registry.
        class _LocalCustomTsv(TsvWriter[Interval, Intervals]):
            COLUMNS: ClassVar[tuple[str, ...]] = ("starts",)

        assert issubclass(_LocalCustomTsv, TsvWriter)
        assert BaseWriter._WRITER_REGISTRY[BioFormat.TSV] is TsvWriter and BioFormat.TSV.writer_cls is TsvWriter
        assert BioFormat.BED.writer_cls is BedWriter
        assert BioFormat.VCF.writer_cls is VcfWriter
        assert BioFormat.PAF.writer_cls is PafWriter
        assert BioFormat.BED.extensions == ("bed",)
        assert BioFormat.VCF.extensions == ("vcf",)
        assert BioFormat.PAF.extensions == ("paf",)

    def test_from_store_compression_stdout_and_bioio_dispatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ivs1 = Intervals(np.array([0, 10], np.int32), np.array([5, 20], np.int32), np.array([1, -1], np.int8))
        ivs2 = Intervals(np.array([30], np.int32), np.array([45], np.int32), np.array([0], np.int8))

        store_path = tmp_path / "loci.bacz"
        with BaczWriter(store_path, Intervals) as bw:
            bw.write(ivs1)
            bw.write(ivs2)

        tsv_gz = tmp_path / "loci.tsv.gz"
        n_gz = TsvWriter.from_store(store_path, tsv_gz)
        assert n_gz > 0
        assert gzip.decompress(tsv_gz.read_bytes()) == b"starts\tends\tstrands\n0\t5\t1\n10\t20\t-1\n30\t45\t0\n"

        tsv_zst = tmp_path / "loci.tsv.zst"
        TsvWriter.to_file(tsv_zst, ivs1)
        assert SeekableZstd.decompress(tsv_zst.read_bytes()) == b"starts\tends\tstrands\n0\t5\t1\n10\t20\t-1\n"

        # Empty 0-row store still emits TSV header via from_store.
        empty_store = tmp_path / "empty.bacz"
        with BaczWriter(empty_store, Intervals):
            pass
        empty_out = tmp_path / "empty.tsv"
        TsvWriter.from_store(empty_store, empty_out)
        assert empty_out.read_bytes() == b"starts\tends\tstrands\n"

        # "-" stdout writes directly to sys.stdout.buffer without closing it.
        raw_stdout = io.BytesIO()
        fake_stdout = io.TextIOWrapper(raw_stdout, encoding="utf-8", write_through=True)
        monkeypatch.setattr(sys, "stdout", fake_stdout)
        TsvWriter.to_file("-", ivs2)
        assert not fake_stdout.closed
        assert raw_stdout.getvalue() == b"starts\tends\tstrands\n30\t45\t0\n"

        # BioIO auto-fallback to TSV on arbitrary Batch types, and read rejection for TSV.
        clusters = Clusters.from_labels(np.array([0, 0, 1], dtype=np.int32))
        cl_bytes = BioIO.to_bytes(clusters)
        assert cl_bytes == b"representatives\tlengths\n0\t2\n2\t1\n"

        bio_out = tmp_path / "out.tsv"
        BioIO.write(bio_out, ivs2)
        assert bio_out.read_bytes() == b"starts\tends\tstrands\n30\t45\t0\n"

        with pytest.raises(NotImplementedError, match="write-only"):
            BioIO.read(bio_out)


class TestTabularWriterSubclasses:
    def test_bed_writer_intervals_features_and_subsetting(self) -> None:
        ivs = Intervals(np.array([0, 100], np.int32), np.array([50, 250], np.int32), np.array([1, -1], np.int8))
        assert (
            BedWriter.to_bytes(ivs, seqid=b"NC_000913.3", bed6=False) == b"NC_000913.3\t0\t50\nNC_000913.3\t100\t250\n"
        )
        assert BedWriter.to_bytes(ivs[1], seqid=b"ctg1", bed6=True) == b"ctg1\t100\t250\t.\t0\t-\n"
        assert BedWriter.to_bytes(ivs, seqid=b"ctg1") == b"ctg1\t0\t50\t.\t0\t+\nctg1\t100\t250\t.\t0\t-\n"

        feats = Features.from_list(
            [
                Feature(
                    FeatureKey.CDS,
                    Interval(10, 90, Strand.FORWARD),
                    Qualifiers.from_mapping({b"chrom": b"chr1", b"ID": b"dnaA", b"score": b"95"}),
                ),
                Feature(FeatureKey.GENE, Interval(200, 350, Strand.REVERSE)),
            ]
        )
        raw_bed6 = BedWriter.to_bytes(feats, seqid=b"fallback")
        parsed, chroms = BedReader.parse_with_chroms(raw_bed6)
        assert chroms.tolist() == [b"chr1", b"fallback"]
        np.testing.assert_array_equal(parsed.intervals.starts, np.array([10, 200], dtype=np.int32))
        np.testing.assert_array_equal(parsed.intervals.strands, np.array([1, -1], dtype=np.int8))

        custom_bed = BedWriter.to_bytes(
            feats, seqid=b"fallback", header=True, columns=["chrom", "start", "end", "name"]
        )
        assert custom_bed == b"chrom\tstart\tend\tname\nchr1\t10\t90\tdnaA\nfallback\t200\t350\tgene\n"

    def test_vcf_writer_snps_indels_and_from_store(self, tmp_path: Path) -> None:
        ref = Seqs.from_parts([b"NC_000913.3"], [b"AAAAACGTACGTACGTACGTGGGG"])
        calls = Variants.from_list(
            [
                Variant(0, 5, b"C", b"T", qual=90.0, frequency=1.0, depth=30, alt_depth=30),
                Variant(0, 10, b"GT", b"", qual=85.0, frequency=0.5, depth=20, alt_depth=10),
                Variant(0, 14, b"", b"AA", qual=80.0, frequency=0.75, depth=20, alt_depth=15, haplotype_id=2),
            ]
        )
        vcf_bytes = VcfWriter.to_bytes(calls, seqs=ref)
        assert b"##contig=<ID=NC_000913.3,length=24>\n" in vcf_bytes
        assert b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n" in vcf_bytes
        parsed, chroms = VcfReader.parse_with_chroms(vcf_bytes, seqs=ref)
        assert chroms.tolist() == [b"NC_000913.3"]
        np.testing.assert_array_equal(parsed.positions, np.array([5, 10, 14], dtype=np.int32))
        assert [bytes(v.ref_allele.values) for v in parsed] == [b"C", b"GT", b""]
        assert [bytes(v.alt_allele.values) for v in parsed] == [b"T", b"", b"AA"]

        # SNP-only fast path & from_store streaming.
        snps = Variants.from_list([Variant(0, 9, b"G", b"A", qual=80.0, frequency=1.0, depth=25, alt_depth=25)])
        store_path = tmp_path / "vars.bacz"
        with BaczWriter(store_path, Variants) as bw:
            bw.write(snps)
        vcf_out = tmp_path / "vars.vcf"
        VcfWriter.from_store(store_path, vcf_out, contig_ids=[b"NC_000913.3"])
        assert b"NC_000913.3\t10\t.\tG\tA\t80.00\tPASS\tDP=25;AF=1;AO=25\n" in vcf_out.read_bytes()
        assert VcfWriter.to_bytes(snps, contig_ids=[b"c1"], header=False) == (
            b"c1\t10\t.\tG\tA\t80.00\tPASS\tDP=25;AF=1;AO=25\n"
        )

    def test_gff_and_meme_from_store_multi_rg_single_header(self, tmp_path: Path) -> None:
        feat = Feature(FeatureKey.CDS, Interval(0, 9, Strand.FORWARD), Qualifiers.from_mapping({b"ID": b"f1"}))
        ann = AnnotatedSeqs.concat(
            [
                AnnotatedSeq(Seqs.from_parts([b"c1"], [b"ATGCGTACG"])[0], Features.from_list([feat])).to_batch(),
                AnnotatedSeq(Seqs.from_parts([b"c2"], [b"GCTAGCTAG"])[0], Features.from_list([feat])).to_batch(),
            ]
        )
        ann_store = tmp_path / "ann.bacz"
        ann.save(ann_store, row_group_size=1, frame_size=1024)
        gff_out = tmp_path / "multi.gff3"
        assert GffWriter.from_store(ann_store, gff_out) == gff_out.stat().st_size
        gff_raw = gff_out.read_bytes()
        assert gff_raw.count(b"##gff-version 3\n") == 1 and gff_raw.count(b"##FASTA\n") == 1
        assert gff_raw.index(b"##FASTA\n") > gff_raw.rindex(b"\tCDS\t") and GffReader.parse_bytes(gff_raw) == ann

        probs = np.array([[0.8, 0.1, 0.05, 0.05], [0.1, 0.7, 0.1, 0.1]], dtype=np.float32)
        motifs = Motifs.from_probs([b"M1", b"M2"], [probs, probs], alphabet=Alphabet.DNA)
        m_store = tmp_path / "motifs.bacz"
        motifs.save(m_store, row_group_size=1, frame_size=1024)
        meme_out = tmp_path / "multi.meme"
        assert MemeWriter.from_store(m_store, meme_out) == meme_out.stat().st_size
        meme_raw = meme_out.read_bytes()
        assert meme_raw.count(b"MEME version 5") == 1 and MemeReader.parse_bytes(meme_raw).ids.tolist() == [
            b"M1",
            b"M2",
        ]

    def test_paf_writer_with_and_without_cigar_roundtrip(self) -> None:
        queries = Seqs.from_parts([b"read_1", b"read_2"], [b"ACGTACGTACGTACGT", b"TTTTTTTTTT"])
        targets = Seqs.from_parts([b"NC_000913.3"], [b"AAAAACGTACGTACGTACGTGGGG"])
        with_cig = PairwiseAlignment(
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
        paf_bytes = PafWriter.to_bytes(with_cig, queries=queries, targets=targets)
        assert paf_bytes == b"read_1\t16\t0\t16\t+\tNC_000913.3\t24\t4\t20\t15\t16\t60\tNM:i:1\tAS:i:30\tcg:Z:10=1X5=\n"
        parsed, q_ids, _, t_ids, _ = PafReader.parse_with_names(paf_bytes)
        assert q_ids.tolist() == [b"read_1"] and t_ids.tolist() == [b"NC_000913.3"]
        assert parsed.cigars.to_bytes_list() == [b"10=1X5="]

        no_cig = PairwiseAlignment(
            score=18,
            matches=10,
            mismatches=0,
            gaps=0,
            query_interval=Interval(0, 10, Strand.REVERSE),
            target_interval=Interval(0, 10, Strand.FORWARD),
            query_index=1,
            target_index=0,
            mapq=40,
        ).to_batch()
        paf_no_cig = PafWriter.to_bytes(no_cig, queries=queries, targets=targets)
        assert paf_no_cig == b"read_2\t10\t0\t10\t-\tNC_000913.3\t24\t0\t10\t10\t10\t40\tNM:i:0\tAS:i:18\n"
        paf_core = PafWriter.to_bytes(no_cig, queries=queries, targets=targets, emit_tags=False)
        assert paf_core == b"read_2\t10\t0\t10\t-\tNC_000913.3\t24\t0\t10\t10\t10\t40\n"
