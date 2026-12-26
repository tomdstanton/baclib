r"""Tests for streamable `.bacz` v2 (`BioFormat.BACZ`), atomic writes, `BioIO.read_reads`, `KeyedBase.upsert`/`drop`, `Features.qualifier_values`, and `Reads.select_templates`."""

import os
from io import BytesIO, RawIOBase
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baclib.hashing import BloomFilter, KeyedBase, UInt64Index
from baclib.interval import Interval, Intervals, Strand
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczReader, BaczWriter
from baclib.io.base import BioFormat
from baclib.io.store import BatchStore
from baclib.seq.alphabet import Alphabet
from baclib.seq.genome import AnnotatedSeq, Genomes
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.reads import PairOrientation, ReadChemistry, Reads
from baclib.struct import Batch, Column, View
from baclib.types import Types


class _TeePipeWriter(RawIOBase):
    """Binary writer forwarding bytes to an OS pipe while mirroring them into a bytearray."""

    def __init__(self, pipe_fp: Any, sink: bytearray) -> None:
        self._fp = pipe_fp
        self._sink = sink

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        raw = bytes(memoryview(data).cast("B"))
        self._sink.extend(raw)
        return int(self._fp.write(raw))

    def flush(self) -> None:
        if not self._fp.closed:
            self._fp.flush()


class _DummyStdStream:
    def __init__(self, payload: bytes = b"") -> None:
        self.buffer = BytesIO(payload)


class _LocusRow(View["_LocusTable"]):
    __slots__ = ()
    _batch: _LocusTable
    name: Column[bytes] = Column("names", bytes)
    score: Column[int] = Column("scores", int)


class _LocusTable(Batch[_LocusRow], KeyedBase):
    _key_field = "names"
    names: Types.BytesArray
    scores: Types.Int32Array


def test_bacz_live_pipe_streaming_and_random_access() -> None:
    seqs = Seqs.from_parts(
        [b"KL1_wzy", b"KL1_wzx", b"KL2_galF", b"OCL1_ugd"],
        [b"ATGTCACTTTCG", b"ATGGCTATCGAC", b"ATGAACAAACCA", b"ATGTCGAATTCT"],
    )
    r_fd, w_fd = os.pipe()
    captured = bytearray()
    with os.fdopen(r_fd, "rb", buffering=0) as r_fp, os.fdopen(w_fd, "wb", buffering=0) as w_fp:
        tee = _TeePipeWriter(w_fp, captured)
        writer = BaczWriter(tee, Seqs, row_group_size=2, frame_size=1024, compress=True)
        writer.write(seqs[:2])
        assert writer.n_row_groups == 1 and not writer.closed

        with BioIO.open(r_fp) as rdr:
            assert isinstance(rdr, BaczReader) and rdr.format is BioFormat.BACZ
            it = rdr.iter_batches(batch_size=4096)
            rg0 = next(it)
            assert rg0 == seqs[:2]
            assert not writer.closed

            writer.write(seqs[2:])
            writer.close()
            w_fp.close()

            rg1 = next(it)
            assert rg1 == seqs[2:]
            assert next(it, None) is None

    with BatchStore.from_bytes(bytes(captured), Seqs) as store:
        assert store.n_row_groups == 2 and len(store) == 4
        assert store.read_column("lengths").tolist() == [12, 12, 12, 12]
        assert store[b"KL2_galF"].seq.tobytes() == b"ATGAACAAACCA"
        assert store[1:3] == seqs[1:3]


def test_bacz_bioio_stdio_coercions_generators_and_struct_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert BioFormat.BACZ == "bacz"
    assert BioFormat.resolve("bacz") is BioFormat.BACZ
    assert BioFormat.from_path("cohort.bacz") is BioFormat.BACZ
    assert BioFormat.BACZ.reader_cls is BaczReader
    assert BioFormat.BACZ.writer_cls is BaczWriter

    seqs = Seqs.from_parts([b"c1", b"c2", b"c3"], [b"ATGCGTAC", b"GCTAGCTA", b"TTAACCGG"])
    bacz_path = tmp_path / "streamed.bacz"
    n_bytes = BioIO.write(bacz_path, (seqs[i : i + 1] for i in range(len(seqs))), row_group_size=2)
    assert n_bytes == bacz_path.stat().st_size and n_bytes > 0
    assert BioIO.sniff(bacz_path) is BioFormat.BACZ
    assert BioIO.read(bacz_path) == seqs
    assert BioIO.read(bacz_path, Seqs, limit=2) == seqs[:2]
    assert [len(c) for c in BioIO.iter_batches(bacz_path, Seqs, batch_size=2)] == [2, 1]

    # Arbitrary Batch subclasses (e.g. Intervals) round-trip through BioIO .bacz
    ivs = Intervals(
        starts=np.array([10, 50], dtype=np.int32),
        ends=np.array([40, 120], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )
    iv_bytes = BioIO.to_bytes(ivs, fmt="bacz")
    assert BioIO.sniff(iv_bytes) is BioFormat.BACZ
    assert BioIO.read(iv_bytes, Intervals) == ivs
    assert list(BioIO.iter_batches(iv_bytes, Intervals, batch_size=1)) == [ivs[:1], ivs[1:]]

    # Cross-format coercion on .bacz AnnotatedSeqs
    feat = Feature(FeatureKey.CDS, Interval(0, 8, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"wzy"}))
    ann = AnnotatedSeq(seqs[0], Features.from_list([feat]), is_circular=True).to_batch()
    ann_bacz = BioIO.to_bytes(ann, fmt="bacz")
    assert BioIO.read(ann_bacz, Seqs) == seqs[:1]
    assert len(BioIO.read(ann_bacz, Features)) == 1

    # stdio round-trip via "-"
    fake_in = _DummyStdStream(BioIO.to_bytes(seqs, fmt="bacz"))
    fake_out = _DummyStdStream()
    monkeypatch.setattr("sys.stdin", fake_in)
    monkeypatch.setattr("sys.stdout", fake_out)
    with BioIO.open("-") as st_in:
        assert st_in.format is BioFormat.BACZ
        from_in = st_in.load()
    assert from_in == seqs and not fake_in.buffer.closed
    BioIO.write("-", from_in, fmt="bacz")
    assert not fake_out.buffer.closed
    assert BioIO.read(fake_out.buffer.getvalue(), Seqs) == seqs

    # Scalar MODE_STRUCT snapshots are rejected cleanly by BioIO / BaczReader / BatchStore
    scalar_idx = UInt64Index.build(np.array([11, 22, 33], dtype=np.uint64))
    scalar_blob = scalar_idx.to_bytes()
    assert UInt64Index.from_bytes(scalar_blob) == scalar_idx
    with pytest.raises(TypeError, match="scalar Struct"):
        BioIO.read(scalar_blob)
    with pytest.raises(TypeError, match="scalar Struct"):
        list(BioIO.iter_batches(scalar_blob))
    with pytest.raises(TypeError, match="scalar Struct"):
        BatchStore.from_bytes(scalar_blob)
    with pytest.raises(TypeError, match="scalar Struct"):
        BioIO.write(tmp_path / "bad.bacz", scalar_idx)


def test_bacz_atomic_writes_and_error_cleanup(tmp_path: Path) -> None:
    p = tmp_path / "cohort.bacz"
    orig = Seqs.from_parts([b"KL1"], [b"ATGCGTACGT"])
    other = Seqs.from_parts([b"KL2", b"KL3"], [b"GGGGCCCCAA", b"TTTTAAAACC"])
    orig.save(p)
    assert Seqs.load(p) == orig

    with pytest.raises(RuntimeError, match="boom"):
        with BaczWriter(p, Seqs, row_group_size=1) as w:
            w.write(other[:1])
            raise RuntimeError("boom")

    assert Seqs.load(p) == orig
    assert [f.name for f in tmp_path.iterdir() if f.name.endswith(".tmp")] == []


def test_bioio_read_reads_paired_bloom_and_kwarg_guards(tmp_path: Path) -> None:
    r1_seq_hit = b"ATGCGTACGTAGCTAGCTAGCTA"
    r2_seq_hit = b"CGATCGATCGATCGATCGATCGA"
    r1_seq_miss = b"AAAAAAAAAAAAAAAAAAAAAAA"
    r2_seq_miss = b"TTTTTTTTTTTTTTTTTTTTTTT"
    r1_p = tmp_path / "sample_R1.fastq"
    r2_p = tmp_path / "sample_R2.fastq"
    r1_p.write_bytes(
        b"@p1/1\n" + r1_seq_hit + b"\n+\n" + b"I" * len(r1_seq_hit) + b"\n"
        b"@p2/1\n" + r1_seq_miss + b"\n+\n" + b"I" * len(r1_seq_miss) + b"\n"
    )
    r2_p.write_bytes(
        b"@p1/2\n" + r2_seq_hit + b"\n+\n" + b"I" * len(r2_seq_hit) + b"\n"
        b"@p2/2\n" + r2_seq_miss + b"\n+\n" + b"I" * len(r2_seq_miss) + b"\n"
    )

    k = 15
    ref = Seqs.from_parts([b"KL1"], [r1_seq_hit])
    hashes = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=k, w=1, canonical=True)(ref).hashes
    bf = BloomFilter.from_hashes(hashes, fpr=0.001)

    paired = BioIO.read_reads(
        r1_p, r2_p, chemistry=ReadChemistry.ILLUMINA, run_name=b"lane1", bloom=bf, k=k, pair_mode="any"
    )
    assert len(paired) == 2 and paired.n_pairs == 1
    assert paired.run_names.tolist() == [b"lane1"]
    assert int(paired.chemistries[0]) == int(ReadChemistry.ILLUMINA)
    assert paired[0].seq.tobytes() == r1_seq_hit and paired[1].seq.tobytes() == r2_seq_hit

    single_hit = BioIO.read(r1_p, Reads, bloom=bf, k=k)
    assert len(single_hit) == 1 and single_hit[0].seq.tobytes() == r1_seq_hit
    streamed = list(BioIO.iter_batches(r1_p, Reads, bloom=bf, k=k, batch_size=1))
    assert len(streamed) == 1 and streamed[0] == single_hit

    # .bacz and FASTA promotion + FASTQ-only kwarg guards
    bacz_reads = BioIO.to_bytes(paired, fmt="bacz")
    assert BioIO.read_reads(bacz_reads) == paired
    fa_bytes = b">c1\nATGTCACTTTCG\n"
    promoted = BioIO.read_reads(fa_bytes, default_qual=30, chemistry=ReadChemistry.ONT)
    assert len(promoted) == 1 and int(promoted[0].qual[0]) == 30 and bool(promoted.is_long_mask[0])

    with pytest.raises(TypeError, match="FASTQ-only"):
        BioIO.read_reads(fa_bytes, bloom=bf)
    with pytest.raises(TypeError, match="FASTQ-only"):
        BioIO.read_reads(bacz_reads, bloom=bf)
    with pytest.raises(TypeError, match="FASTQ-only"):
        list(BioIO.iter_batches(fa_bytes, Reads, bloom=bf))


def test_keyed_base_drop_and_upsert_across_containers() -> None:
    # 1. Flat Batch
    tbl = _LocusTable(
        names=np.array([b"KL1", b"KL2", b"KL3"], dtype="S3"),
        scores=np.array([10, 20, 30], dtype=np.int32),
    )
    assert tbl.drop(b"KL2").names.tolist() == [b"KL1", b"KL3"]
    assert tbl.drop([b"KL1", b"KL9"], missing_ok=True).names.tolist() == [b"KL2", b"KL3"]
    with pytest.raises(KeyError):
        tbl.drop(b"KL9")
    inc_tbl = _LocusTable(
        names=np.array([b"KL2", b"KL4", b"KL2"], dtype="S3"),
        scores=np.array([21, 40, 22], dtype=np.int32),
    )
    merged_tbl = tbl.upsert(inc_tbl)
    assert merged_tbl.names.tolist() == [b"KL1", b"KL2", b"KL3", b"KL4"]
    assert merged_tbl.scores.tolist() == [10, 22, 30, 40]
    row_kl1 = _LocusTable(np.array([b"KL1"], dtype="S3"), np.array([99], dtype=np.int32))[0]
    assert merged_tbl.upsert(row_kl1).scores.tolist() == [99, 22, 30, 40]

    # 2. RaggedBatch (Seqs)
    s1 = Seqs.from_parts([b"wzy", b"wzx"], [b"AAAA", b"CCCC"])
    s_up = s1.upsert(Seqs.from_parts([b"wzx", b"galF"], [b"GGGGGG", b"TTTT"]))
    assert s_up.ids.tolist() == [b"wzy", b"wzx", b"galF"]
    assert [s_up[i].seq.tobytes() for i in range(3)] == [b"AAAA", b"GGGGGG", b"TTTT"]
    assert s_up.drop([b"wzy", b"galF"]).ids.tolist() == [b"wzx"]

    # 3. Graphs (Genomes, _key_field="names")
    f1 = Features.from_list([Feature(FeatureKey.CDS, Interval(0, 9, Strand.FORWARD), Qualifiers.empty())])
    g1 = Genomes.from_features(f1, seqs=Seqs.from_parts([b"g1"], [b"ATGAAATAA"]), contig_lengths=[9]).replace(
        names=np.array([b"KL1"], dtype="S3")
    )
    g2 = Genomes.from_features(f1, seqs=Seqs.from_parts([b"g2"], [b"ATGCCCTAA"]), contig_lengths=[9]).replace(
        names=np.array([b"KL2"], dtype="S3")
    )
    g1_new = Genomes.from_features(f1, seqs=Seqs.from_parts([b"g1n"], [b"ATGGGGTAA"]), contig_lengths=[9]).replace(
        names=np.array([b"KL1"], dtype="S3")
    )
    g3 = Genomes.from_features(f1, seqs=Seqs.from_parts([b"g3"], [b"ATGTTTTAA"]), contig_lengths=[9]).replace(
        names=np.array([b"KL3"], dtype="S3")
    )
    cohort = Genomes.concat((g1, g2)).upsert(Genomes.concat((g1_new, g3)))
    assert cohort.names.tolist() == [b"KL1", b"KL2", b"KL3"]
    assert cohort[b"KL1"].seqs[0].seq.tobytes() == b"ATGGGGTAA"
    assert cohort.drop(b"KL2").names.tolist() == [b"KL1", b"KL3"]


def test_features_qualifier_values_and_reads_select_templates() -> None:
    f1 = Feature(
        FeatureKey.CDS,
        Interval(0, 300, Strand.FORWARD),
        Qualifiers.from_mapping({b"gene": b"wzy", b"locus_tag": b"KL1_01"}),
    )
    f2 = Feature(
        FeatureKey.CDS,
        Interval(300, 600, Strand.FORWARD),
        Qualifiers.from_mapping({b"locus_tag": b"KL1_02", b"gene": b""}),
    )
    f3 = Feature(FeatureKey.CDS, Interval(600, 900, Strand.REVERSE), Qualifiers.empty())
    feats = Features.from_list([f1, f2, f3])

    vals = feats.qualifier_values((b"gene", b"locus_tag"), default=b"NA")
    assert vals.tolist() == [b"wzy", b"KL1_02", b"NA"]
    assert not vals.flags.writeable
    assert feats.qualifier_values(b"gene").tolist() == [b"wzy", b"", b""]
    assert feats.qualifier_values(b"missing", default=b"-").tolist() == [b"-", b"-", b"-"]
    assert Features.empty().qualifier_values(b"gene").tolist() == []

    # Mixed paired (2 intact pairs) + unpaired long read
    r1 = Reads.from_parts([b"t1/1", b"t2/1"], [b"ACGTACGT", b"TGCATGCA"], [b"IIIIIIII", b"IIIIIIII"])
    r2 = Reads.from_parts([b"t1/2", b"t2/2"], [b"GGGGCCCC", b"AAAATTTT"], [b"IIIIIIII", b"IIIIIIII"])
    paired = Reads.from_paired(r1, r2, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA)
    long_r = Reads.from_parts([b"ont1"], [b"ACGT" * 5], [b"I" * 20], chemistry=ReadChemistry.ONT)
    mixed = Reads.concat((paired, long_r))
    assert len(mixed) == 5 and mixed.n_pairs == 2 and mixed.n_templates == 3

    # R1-only hit (idx 0) recruits idx 1; R2-only hit (idx 3) recruits idx 2; duplicate unsorted hits deduplicate
    sel_a = mixed.select_templates(np.array([3, 0, 3], dtype=np.uint32))
    assert len(sel_a) == 4 and sel_a.n_pairs == 2
    assert sel_a.ids.tolist() == [b"t1", b"t1", b"t2", b"t2"]

    sel_b = mixed.select_templates([1, 4])
    assert len(sel_b) == 3 and sel_b.n_pairs == 1 and sel_b.ids.tolist() == [b"t1", b"t1", b"ont1"]

    mask = np.array([False, False, False, True, False], dtype=np.bool_)
    sel_m = mixed.select_templates(mask)
    assert len(sel_m) == 2 and sel_m.n_pairs == 1 and sel_m.ids.tolist() == [b"t2", b"t2"]
    assert len(mixed.select_templates([])) == 0
    with pytest.raises(ValueError, match="length"):
        mixed.select_templates(np.array([True, False], dtype=np.bool_))
    with pytest.raises(IndexError):
        mixed.select_templates([99])
