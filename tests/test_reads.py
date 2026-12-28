"""Tests for `ReadInfo`, `Read`, `Reads` metadata, pairing, suffix stripping, `FastqWriter`, and `BioIO` reads."""

import gzip
from compression import zstd
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from baclib.hashing import BloomFilter
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczWriter
from baclib.io.base import PeekableReader
from baclib.io.fastq import FastqReader, FastqWriter
from baclib.io.store import BatchStore
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers import seeds as ks
from baclib.seq.models import Features, Seqs
from baclib.seq.reads.models import PairOrientation, Read, ReadChemistry, ReadInfo, ReadMate, Reads
from baclib.seq.reads.qc import ReadTrimmer

_DNA = Alphabet.DNA


def _reads(ids: list[bytes], seqs: list[bytes], quals: list[bytes] | None = None, **kw: Any) -> Reads:
    return Reads.from_parts(ids, seqs, quals or [b"I" * len(s) for s in seqs], phred_offset=33, **kw)


def _fq(*recs: tuple[bytes, bytes, bytes]) -> bytes:
    return b"".join(b"@" + h + b"\n" + s + b"\n+\n" + q + b"\n" for h, s, q in recs)


def test_reads_metadata_rc_select_templates_and_bacz_store(tmp_path: Path) -> None:
    ill, ont_c, i8 = ReadChemistry.ILLUMINA, ReadChemistry.ONT, b"IIIIIIII"
    w = ReadInfo.encode_base(mate=ReadMate.R1, orientation=PairOrientation.FR, chemistry=ill, run_id=3, pair_tag=7)
    assert ReadInfo.MATE.extract(w) == int(ReadMate.R1) and ReadInfo.PAIR_TAG.extract(w) == 7
    assert ReadInfo.RUN_ID.extract(w) == 3 and ReadInfo.IS_LONG.extract(w) == 0

    single = Read(b"ont_0", b"ATGCGTAC", i8, chemistry=ont_c, run_name=b"ont_r10")
    assert single.info.mate is ReadMate.UNPAIRED and single.info.chemistry is ont_c and single.info.is_long
    assert single.info.orientation is PairOrientation.NONE and single.info.run_id == 0 and single.info.pair_tag == 0
    assert not single.is_paired and single.run_name == b"ont_r10"
    r1 = _reads([b"f0/1", b"f1/1", b"f2/1"], [b"ATGCGCTA", b"GCTAGCTA", b"TTTTCCCC"], [b"ABCDEFGH", i8, i8])
    r2 = _reads([b"f0/2", b"f1/2", b"f2/2"], [b"TAGCGCAT", b"TAGCTAGC", b"GGGGAAAA"], [i8, b"########", i8])
    assert float(r2.mean_quals()[0]) == 40.0 and float(r2.expected_errors()[1]) > float(r2.expected_errors()[0])
    pe = Reads.from_paired(r1, r2, orientation=PairOrientation.FR, chemistry=ill, run_name=b"lane1")
    assert len(pe) == 6 and pe.n_pairs == 3 and pe.n_templates == 3 and pe[0].is_paired and not pe[0].info.is_long
    assert pe[0].info.mate is ReadMate.R1 and pe[1].info.mate is ReadMate.R2
    assert pe[0].info.orientation is PairOrientation.FR and pe[0].info.pair_tag == pe[1].info.pair_tag == 1
    assert pe.ids.tolist() == [b"f0", b"f0", b"f1", b"f1", b"f2", b"f2"]
    assert pe.r1.ids.tolist() == [b"f0", b"f1", b"f2"] and pe.r2.ids.tolist() == [b"f0", b"f1", b"f2"]
    pe_rc, orphans = pe.reverse_complement(), pe[[0, 5]]
    assert pe_rc[0].seq.tobytes() == b"TAGCGCAT" and np.array_equal(pe_rc[0].qual, pe[0].qual[::-1])
    assert np.array_equal(pe_rc.infos, pe.infos) and len(Reads.empty().reverse_complement()) == 0
    assert len(orphans) == 2 and orphans.n_pairs == 0 and orphans.n_templates == 2
    assert orphans[0].info.mate is ReadMate.R1 and orphans[1].info.mate is ReadMate.R2
    assert not orphans[0].is_paired and orphans[0].info.pair_tag == 0
    kept_orph = ReadTrimmer(mode="none", min_mean_qual=30.0, keep_orphans=True)(pe)
    kept_strict = ReadTrimmer(mode="none", min_mean_qual=30.0, keep_orphans=False)(pe)
    assert len(kept_orph) == 5 and kept_orph.n_pairs == 2 and kept_orph.unpaired.ids.tolist() == [b"f1"]
    assert len(kept_strict) == 4 and kept_strict.n_pairs == 2 and kept_strict.unpaired.ids.tolist() == []
    sample = pe + _reads([b"long0"], [b"ACGT" * 10], chemistry=ont_c, run_name=b"ont_r10")
    assert sample.run_names.tolist() == [b"lane1", b"ont_r10"] and sample.run_ids.tolist() == [0] * 6 + [1]
    assert sample[6].info.run_id == 1 and sample[6].run_name == b"ont_r10"
    assert sample.is_long_mask.tolist() == [False] * 6 + [True] and sample.n_pairs == 3 and sample.n_templates == 4
    sel_a = sample.select_templates(np.array([3, 0, 3], dtype=np.uint32))
    sel_b = sample.select_templates([1, 6])
    sel_m = sample.select_templates(np.array([False, False, False, True, False, False, False], dtype=np.bool_))
    assert sel_a.n_pairs == 2 and sel_a.ids.tolist() == [b"f0", b"f0", b"f1", b"f1"]
    assert sel_b.n_pairs == 1 and sel_b.ids.tolist() == [b"f0", b"f0", b"long0"]
    assert sel_m.n_pairs == 1 and sel_m.ids.tolist() == [b"f1", b"f1"] and len(sample.select_templates([])) == 0
    for err, arg in ((ValueError, np.array([True, False], dtype=np.bool_)), (IndexError, [99])):
        with pytest.raises(err):
            sample.select_templates(arg)
    store_path = tmp_path / "hybrid_reads.bacz"
    with BaczWriter(store_path, Reads, row_group_size=3, compress=True) as writer:
        writer.write(sample)
    with BatchStore.open(store_path, Reads) as store:
        reloaded = store[:]
    assert reloaded == sample and reloaded.n_pairs == 3 and reloaded.run_names.tolist() == [b"lane1", b"ont_r10"]


def test_reads_from_seqs_metadata_preservation_and_dot_mate_suffixes() -> None:
    r1 = _reads([b"SRR10.1", b"SRR11.1"], [b"ATGCGCTA", b"GCTAGCTA"], [b"ABCDEFGH", b"IIIIIIII"])
    r2 = _reads([b"SRR10.2", b"SRR11.2"], [b"TAGCGCAT", b"TAGCTAGC"], [b"HHHHHHHH", b"GGGGGGGG"])
    assert Reads.strip_mate_suffix(b"r0/1") == b"r0" and Reads.strip_mate_suffix(b"r0/2") == b"r0"
    assert Reads.strip_mate_suffix(b"SRR10.1") == b"SRR10" and Reads.strip_mate_suffix(b"SRR10.2") == b"SRR10"
    assert Reads.strip_mate_suffix(b".1") == b".1" and Reads.strip_mate_suffix(b"SRR10.3") == b"SRR10.3"

    pe = Reads.from_paired(r1, r2, orientation=PairOrientation.RF, chemistry=ReadChemistry.ILLUMINA, run_name=b"laneA")
    assert pe.ids.tolist() == [b"SRR10", b"SRR10", b"SRR11", b"SRR11"] and pe.n_pairs == 2
    assert pe[0].info.orientation is PairOrientation.RF and pe[0].info.chemistry is ReadChemistry.ILLUMINA
    assert pe[0].info.pair_tag == 1 and pe[2].info.pair_tag == 2

    # Reads.from_seqs(reads) preserves qualities, pairing, and run metadata, patching only explicit overrides.
    assert Reads.from_seqs(pe) is pe
    re_chem = Reads.from_seqs(pe, chemistry=ReadChemistry.PACBIO_HIFI)
    assert np.array_equal(re_chem.quals, pe.quals) and re_chem.n_pairs == 2 and re_chem.run_names.tolist() == [b"laneA"]
    assert re_chem[0].info.chemistry is ReadChemistry.PACBIO_HIFI and re_chem[0].info.is_long
    assert re_chem[0].info.orientation is PairOrientation.RF and re_chem[0].info.pair_tag == 1
    re_run = Reads.from_seqs(pe, run_name=b"laneB")
    assert re_run.run_names.tolist() == [b"laneB"] and re_run.n_pairs == 2 and np.array_equal(re_run.quals, pe.quals)
    assert re_run[0].info.chemistry is ReadChemistry.ILLUMINA and not re_run[0].info.is_long

    with pytest.raises(ValueError, match="mate ID mismatch"):
        Reads.from_paired(_reads([b"SRR10.1"], [b"ACGT"]), _reads([b"SRR99.2"], [b"TGCA"]))
    with pytest.raises(ValueError, match="equal length"):
        Reads.from_paired(r1, r2[:1])


def test_interleaved_auto_writer_and_bioio_reads(tmp_path: Path) -> None:
    s1, s2, s3, s4, q = b"ATGCGTACGTAGCTAG", b"GCTAGCTACGTACGCA", b"TTGGCCAATTGGCCAA", b"CCAATTGGCCAATTGG", b"I" * 16
    sra = _fq((b"SRR1.1 1", s1, q), (b"SRR1.1 2", s2, q), (b"SRR1.2 1", s3, q), (b"SRR1.2 2", s4, q))
    want_ids = [b"SRR1.1", b"SRR1.1", b"SRR1.2", b"SRR1.2"]

    with FastqReader.from_bytes(sra) as rdr:
        assert rdr.is_paired is True and rdr.load().ids.tolist() == want_ids
    with FastqReader.from_bytes(sra, interleaved=False) as rdr_se:
        assert rdr_se.is_paired is False and rdr_se.load().n_pairs == 0

    for ext, payload in ((".fq", sra), (".fq.gz", gzip.compress(sra)), (".fq.zst", zstd.compress(sra))):
        p = tmp_path / f"sra{ext}"
        p.write_bytes(payload)
        with FastqReader.from_file(p) as rdr:
            assert rdr.is_paired is True and rdr.load().n_pairs == 2
        with FastqReader.from_file(p) as rdr:
            chunks = list(rdr.iter_batches(batch_size=2))
        assert [len(c) for c in chunks] == [2, 2] and Reads.concat(chunks).n_pairs == 2
        assert BioIO.read(p, Reads).n_pairs == 2

    with PeekableReader(BytesIO(sra)) as pr:
        streamed = Reads.concat(BioIO.iter_batches(pr, Reads, batch_size=2))
    assert streamed.n_pairs == 2 and streamed.ids.tolist() == want_ids

    bare_odd = _fq((b"b0", s1, q), (b"b0", s2, q), (b"b1", s3, q), (b"b1", s4, q), (b"b2", s1, q))
    for raw, exp_pairs in (
        (_fq(*[(f"SRR9.{i} {i}".encode(), s1, q) for i in range(1, 5)]), 0),
        (_fq(*[(f"SRR9.{i} {i}".encode(), s1, q) for i in range(1, 3)]), 0),
        (_fq((b"SRR9.1.1", s1, q), (b"SRR9.1.2", s2, q), (b"SRR9.2.1", s3, q), (b"SRR9.2.2", s4, q)), 2),
        (_fq((b"i:1 1:N:0:A", s1, q), (b"i:1 2:N:0:A", s2, q), (b"i:2 1:N:0:A", s3, q), (b"i:2 2:N:0:A", s4, q)), 2),
        (_fq((b"i:1 1:N:0:A", s1, q), (b"i:1 1:N:0:A", s2, q)), 0),
        (_fq(*[(b"sim", s1, q)] * 4), 0),
        (_fq((b"rA/1", s1, q), (b"rA/2", s2, q)), 1),
        (_fq((b"r1", s1, b"@" * 16), (b"r2", s2, b"@" * 16)), 0),
        (bare_odd, 0),
    ):
        assert FastqReader.parse_bytes(raw).n_pairs == exp_pairs
    assert len(FastqReader.parse_bytes(bare_odd)) == 5

    mixed = FastqReader.parse_bytes(sra) + _reads([b"u0"], [s1], [q])
    o1, o2, ou = tmp_path / "o1.fq", tmp_path / "o2.fq", tmp_path / "ou.fq"
    FastqWriter.to_paired_files(mixed, o1, o2, unpaired_dest=ou)
    assert len(FastqReader.from_file(o1).load()) == 2 and len(FastqReader.from_file(o2).load()) == 2
    assert FastqReader.from_file(ou).load().ids.tolist() == [b"u0"]

    p1, p2 = tmp_path / "pair_R1.fq.gz", tmp_path / "pair_R2.fq.gz"
    p1.write_bytes(gzip.compress(_fq((b"p0/1", s1, q), (b"p1/1", s3, q))))
    p2.write_bytes(gzip.compress(_fq((b"p0/2", s2, q), (b"p1/2", s4, q))))
    sd11 = ks.MinimizerSeeder(alphabet=_DNA, hasher=NtHash2, k=11, w=1, canonical=True)
    bf = BloomFilter.from_hashes(sd11(Seqs.from_parts([b"t"], [s1])).hashes, fpr=1e-3)
    ill = ReadChemistry.ILLUMINA
    paired = BioIO.read(p1, Reads, r2=p2, chemistry=ill, run_name=b"lane1", bloom=bf, k=11, pair_mode="any")
    assert len(paired) == 2 and paired.n_pairs == 1 and paired.run_names.tolist() == [b"lane1"]
    assert int(paired.chemistries[0]) == int(ill) and paired[0].seq.tobytes() == s1
    assert len(BioIO.read(p1, Reads, bloom=bf, k=11)) == 1 and BioIO.read(p1, r2=p2).n_pairs == 2
    assert Reads.concat(BioIO.iter_batches(p1, r2=p2, batch_size=2)).n_pairs == 2
    pe_chunks = list(BioIO.iter_batches(p1, Reads, r2=p2, batch_size=2, bloom=bf, k=11))
    assert len(pe_chunks) == 1 and pe_chunks[0].r1.ids.tolist() == [b"p0"]
    with BioIO.open_reader(p1, r2=p2) as rdr_pe:
        assert isinstance(rdr_pe, FastqReader) and rdr_pe.is_paired is True and rdr_pe.load().n_pairs == 2

    bacz_reads, fa_bytes = BioIO.to_bytes(paired, fmt="bacz"), b">c1\nATGTCACTTTCG\n"
    promoted = BioIO.read(fa_bytes, Reads, default_qual=30, chemistry=ReadChemistry.ONT)
    assert BioIO.read(bacz_reads, Reads) == paired and len(promoted) == 1 and int(promoted[0].qual[0]) == 30
    assert bool(promoted.is_long_mask[0])
    bad_p = (_fq((b"p0/1", s1, q)), _fq((b"w/2", s2, q)))
    for err, pat, fn in (
        (ValueError, "interleaved", lambda: FastqReader.from_bytes(sra, interleaved=cast(Any, "bad"))),
        (ValueError, "mate mismatch", lambda: FastqReader.from_paired(*bad_p).load()),
        (TypeError, "FASTQ-only", lambda: BioIO.read(fa_bytes, Reads, bloom=bf)),
        (TypeError, "FASTQ-only", lambda: BioIO.read(bacz_reads, Reads, bloom=bf)),
        (TypeError, "FASTQ-only", lambda: list(BioIO.iter_batches(fa_bytes, Reads, bloom=bf))),
        (ValueError, "BioFormat.FASTQ", lambda: list(BioIO.iter_batches(p1, Reads, r2=p2, fmt="fasta"))),
        (ValueError, "expected Reads or Seqs", lambda: list(BioIO.iter_batches(p1, Features, r2=p2))),
        (ValueError, "interleaved=True", lambda: list(BioIO.iter_batches(p1, Reads, r2=p2, interleaved=True))),
    ):
        with pytest.raises(err, match=pat):
            fn()
