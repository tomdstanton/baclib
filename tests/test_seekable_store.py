"""Tests for Seekable Zstandard (`SeekableZstdFile`), streaming `.npy(.zst)`, and single-file Parquet-style `BatchStore`."""

import io
from compression import zstd
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from baclib.hashing import BloomFilter, KeyedBase
from baclib.interval import Interval, Intervals, Strand
from baclib.io.array import NpyReader, NpyWriter
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczWriter
from baclib.io.fastq import FastqReader
from baclib.io.store import BatchStore
from baclib.io.zstd import SeekableZstd, SeekableZstdFile
from baclib.seq.align.hmm import HmmProfiles
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.gene import Genes
from baclib.seq.genome import AnnotatedSeqs
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers, Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.reads import Reads
from baclib.struct import Batch, Column, Struct, View
from baclib.types import Types


class _DemoEntry(View["_DemoCatalog"]):
    __slots__ = ()
    _batch: _DemoCatalog
    name: Column[bytes] = Column("names")
    weight: Column[float] = Column("weights", float)


class _DemoCatalog(Batch[_DemoEntry], KeyedBase):
    _key_field: ClassVar[str] = "names"
    _key_strip_whitespace: ClassVar[bool] = True
    _key_skip_empty: ClassVar[bool] = True

    names: Types.BytesArray
    weights: Types.Float32Array

    @classmethod
    def sample(cls) -> _DemoCatalog:
        return cls(
            names=np.array([b"PF00001", b"PF00593", b"NF007792"], dtype="|S12"),
            weights=np.array([1.25, 4.5, 9.75], dtype=np.float32),
        )


def test_seekable_zstd_file_random_seek_and_stdlib_interop(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    lines = [f">rec_{i:04d}\n".encode() + rng.choice(list(b"ACGT"), size=97).tobytes() + b"\n" for i in range(220)]
    payload = b"".join(lines)
    zst_path = tmp_path / "multi.fna.zst"

    with SeekableZstdFile(zst_path, "wb", level=3, frame_size=2048) as wf:
        wf.write(payload[:5000])
        wf.flush_frame()
        wf.write(payload[5000:])

    assert zstd.decompress(zst_path.read_bytes()) == payload

    with SeekableZstdFile(zst_path, "rb") as rf:
        assert rf.is_seekable_zstd
        assert rf.n_frames >= 10
        assert rf.uncompressed_size == len(payload)
        assert rf.peek(16).startswith(b">rec_0000\n")
        assert rf.readline() == lines[0].split(b"\n", 1)[0] + b"\n"

        for pos, length in ((0, 128), (2040, 250), (4990, 50), (15_123, 4096), (len(payload) - 73, 200)):
            assert rf.seek(pos, io.SEEK_SET) == pos
            assert rf.read(length) == payload[pos : pos + length]

        rf.seek(-120, io.SEEK_END)
        assert rf.tell() == len(payload) - 120
        buf = bytearray(60)
        assert rf.readinto(buf) == 60
        assert bytes(buf) == payload[len(payload) - 120 : len(payload) - 60]
        rf.seek(-30, io.SEEK_CUR)
        assert rf.read() == payload[len(payload) - 90 :]

        offs = [12_000, 10, 2045, 10]
        lens = [700, 45, 90, 45]
        gathered = rf.read_ranges(offs, lens)
        expected = b"".join(payload[o : o + ln] for o, ln in zip(offs, lens, strict=True))
        assert gathered.tobytes() == expected

    legacy_raw = zstd.compress(payload)
    legacy_path = tmp_path / "legacy.zst"
    legacy_path.write_bytes(legacy_raw)
    with SeekableZstdFile(legacy_path, "rb") as lf:
        assert not lf.is_seekable_zstd
        assert lf.read() == payload
    with SeekableZstdFile(io.BytesIO(legacy_raw), "rb") as bf:
        assert bf.read(256) == payload[:256]

    mem_buf = io.BytesIO()
    with SeekableZstdFile(mem_buf, "wb", frame_size=2048) as mf:
        mf.write(payload)
    mem_buf.seek(0)
    with SeekableZstdFile(mem_buf, "rb") as mrf:
        assert mrf.is_seekable_zstd
        mrf.seek(7777)
        assert mrf.read(333) == payload[7777 : 7777 + 333]
    assert SeekableZstd.decompress(SeekableZstd.compress(payload, frame_size=2048)) == payload


def test_bioio_zstd_and_fastq_sieve_parity(tmp_path: Path) -> None:
    seqs = Seqs.from_parts([b"s1", b"s2", b"s3"], [b"ACGT" * 20, b"TTAA" * 25, b"GGCC" * 18])
    fna_zst = tmp_path / "contigs.fna.zst"
    BioIO.write(fna_zst, seqs)
    assert zstd.decompress(fna_zst.read_bytes()).startswith(b">s1\n")
    assert BioIO.read_seqs(fna_zst) == seqs
    assert seqs.to_bytes(compress=True)[:4] == b"\x28\xb5\x2f\xfd"
    assert Seqs.from_bytes(seqs.to_bytes(compress=True)) == seqs

    target_kmer = b"ACGTTGCATGCAAGTCGATCGATCGATCGAT"
    reads = Reads.from_parts(
        [b"r_hit1", b"r_miss", b"r_hit2"],
        [b"TTTT" + target_kmer + b"AAAA", b"CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC", target_kmer + b"GGGGGG"],
        [b"I" * 39, b"I" * 39, b"H" * 37],
        phred_offset=33,
    )
    fq_plain = tmp_path / "reads.fastq"
    fq_gz = tmp_path / "reads.fastq.gz"
    fq_zst = tmp_path / "reads.fastq.zst"
    for p in (fq_plain, fq_gz, fq_zst):
        BioIO.write(p, reads)

    seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=31, w=1, canonical=True)
    seeds = seeder(Seqs.from_parts([b"t"], [target_kmer]))
    bloom = BloomFilter.from_hashes(seeds.hashes, fpr=1e-3)

    with FastqReader.from_file(fq_plain, bloom=bloom, k=31) as r_p:
        kept_plain = r_p.load()
    with FastqReader.from_file(fq_gz, bloom=bloom, k=31) as r_g:
        kept_gz = r_g.load()
    with FastqReader.from_file(fq_zst, bloom=bloom, k=31) as r_z:
        kept_zst = r_z.load()
    assert kept_plain == kept_gz
    assert kept_plain == kept_zst
    assert list(kept_zst.ids) == [b"r_hit1", b"r_hit2"]


def test_npy_writer_reader_streaming_and_np_load_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    chunks = [rng.standard_normal((n, 20)).astype(np.float32) for n in (37, 0, 115, 64, 19)]
    expected = np.concatenate([c for c in chunks if len(c) > 0], axis=0)

    for out_path, comp in ((tmp_path / "emb.npy.zst", True), (tmp_path / "emb.npy", False)):
        with NpyWriter(out_path, compress=comp, frame_size=2048) as nw:
            for c in chunks:
                nw.write(c)
        raw_bytes = zstd.decompress(out_path.read_bytes()) if comp else out_path.read_bytes()
        np.testing.assert_array_equal(np.load(io.BytesIO(raw_bytes), allow_pickle=False), expected)

        with NpyReader.open(out_path) as nr:
            assert isinstance(nr, Struct)
            assert nr.is_compressed is comp
            assert nr.shape == expected.shape
            assert nr.dtype == np.float32
            assert len(nr) == len(expected)
            np.testing.assert_array_equal(nr[0], expected[0])
            np.testing.assert_array_equal(nr[-1], expected[-1])
            np.testing.assert_array_equal(nr[15:180], expected[15:180])
            np.testing.assert_array_equal(nr[10:210:3], expected[10:210:3])
            fancy = [199, 2, 199, 0, -1, 77]
            np.testing.assert_array_equal(nr[fancy], expected[fancy])
            mask = (np.arange(len(expected)) % 5) == 0
            np.testing.assert_array_equal(nr[mask], expected[mask])
            np.testing.assert_array_equal(np.concatenate(list(nr.iter_chunks(50)), axis=0), expected)
            np.testing.assert_array_equal(nr.to_numpy(), expected)
            with pytest.raises(IndexError):
                _ = nr[len(expected)]

    empty_path = tmp_path / "empty.npy.zst"
    with NpyWriter(empty_path, dtype=np.int64, inner_shape=(3,)) as ew:
        assert ew.n_rows == 0
    with NpyReader(empty_path) as er:
        assert er.shape == (0, 3)


def test_single_file_batch_store_multi_row_group_seqs(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    chunks: list[Seqs] = []
    for c_idx in range(4):
        ids = [f"s{c_idx}_{j:02d}".encode() for j in range(15)]
        seqs = [bases[rng.integers(0, 4, size=int(rng.integers(25, 180)))].tobytes() for _ in range(15)]
        batch = Seqs.from_parts(ids, seqs)
        chunks.append(batch[3:12] if c_idx == 2 else batch)

    long_id = b"contig_with_outlier_90_byte_identifier_" + (b"X" * 51)
    chunks.append(Seqs.from_parts([b"short", long_id, b"empty_seq"], [b"ACGTACGT", b"TGCA" * 60, b""]))
    expected = Seqs.concat(chunks)

    store_path = tmp_path / "seqs.bacz"
    with BaczWriter(store_path, Seqs, row_group_size=12, frame_size=1024) as bw:
        for ch in chunks:
            bw.write(ch)
        bw.write(Seqs.empty())

    assert store_path.is_file()
    assert zstd.decompress(store_path.read_bytes())[:8] == b"BACZ\x02\x00\x00\x00"
    assert Seqs.load(store_path) == expected
    assert Struct.load(store_path) == expected

    with BatchStore.open(store_path, Seqs) as store:
        assert isinstance(store, Struct)
        assert store.n_row_groups >= 4
        assert len(store) == len(expected)
        np.testing.assert_array_equal(store.read_column("lengths"), expected.lengths)
        np.testing.assert_array_equal(store.read_column("offsets"), expected.offsets.astype(np.int64))
        assert store[0] == expected[0]
        assert store[19] == expected[19]
        assert store[-1] == expected[-1]
        assert store[5:38] == expected[5:38]
        assert store[2:45:4] == expected[2:45:4]
        fancy = [len(expected) - 2, 3, len(expected) - 2, 0, -1, 27]
        assert store[fancy] == expected[fancy]
        mask = expected.lengths > 80
        assert store[mask] == expected[mask]
        assert long_id in store and b"missing" not in store
        assert store[long_id] == expected[long_id]
        assert store[[b"s0_00", long_id, b"empty_seq"]] == expected[[b"s0_00", long_id, b"empty_seq"]]
        assert Seqs.concat(store.iter_batches()) == expected
        assert Seqs.concat(store.iter_batches(11)) == expected
        assert store.to_batch() == expected

    saved_path = tmp_path / "from_struct_save.bacz"
    expected.save(saved_path)
    with BatchStore.open(saved_path, Seqs) as s2:
        assert s2[10:25] == expected[10:25]
    with BatchStore.from_bytes(expected.to_bytes(), Seqs) as s_mem:
        assert s_mem[long_id] == expected[long_id]


def test_batch_store_nested_ragged_shared_and_records(tmp_path: Path) -> None:
    ivs = Intervals(
        starts=np.array([0, 50, 120, 300], dtype=np.int32),
        ends=np.array([40, 90, 200, 450], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE, Strand.FORWARD, Strand.UNSTRANDED], dtype=np.int8),
    )
    with BatchStore.from_batch(tmp_path / "ivs.bacz", ivs, compress=False) as iv_store:
        assert (tmp_path / "ivs.bacz").is_file()
        assert not iv_store.is_compressed
        assert iv_store[[3, 1, 0]] == ivs[[3, 1, 0]]

    genes = Genes(
        intervals=ivs[:2],
        seqs=Seqs.from_parts([b"g1", b"g2"], [b"ATGTGATAA", b"ATGAAATAG"]),
        scores=np.array([14.5, 22.0], dtype=np.float32),
        translation_tables=np.array([4, 4], dtype=np.uint8),
    ).with_genetic_code(GeneticCode.MYCOPLASMA)
    with BatchStore.from_batch(tmp_path / "genes.bacz", genes) as g_store:
        assert g_store.to_batch().genetic_code is GeneticCode.MYCOPLASMA
        assert g_store[b"g2"] == genes[1]
        assert g_store[[1, 0]].translate() == genes[[1, 0]].translate()

    motifs = Motifs.from_probs(
        np.array([b"m1", b"m2"], dtype="|S4"),
        np.full((7, 4), 0.25, dtype=np.float32),
        offsets=np.array([0, 3], dtype=np.int32),
        lengths=np.array([3, 4], dtype=np.int32),
        alphabet=Alphabet.DNA,
    )
    with BatchStore.from_batch(tmp_path / "motifs.bacz", motifs) as m_store:
        assert m_store[[1, 0]] == motifs[[1, 0]]

    hmms = HmmProfiles.from_seqs(Seqs.from_parts([b"h1", b"h2", b"h3"], [b"ACDEFGHIK", b"MNPQRST", b"VWYA"]))
    with BatchStore.from_batch(tmp_path / "hmms.bacz", hmms, row_group_size=2, frame_size=1024) as h_store:
        assert h_store.n_row_groups == 2
        assert h_store[[2, 0, 2]] == hmms[[2, 0, 2]]
        assert h_store[b"h2"] == hmms[1]
    with BaczWriter(tmp_path / "empty_hmms.bacz", HmmProfiles) as ehw:
        assert ehw.n_rows == 0
    with BatchStore.open(tmp_path / "empty_hmms.bacz", HmmProfiles) as eh_store:
        assert eh_store.to_batch() == HmmProfiles.empty()

    f1 = Features.from_list(
        [
            Feature(
                FeatureKey.CDS,
                Interval(0, 9, Strand.FORWARD),
                Qualifiers.from_mapping({b"ID": b"c1", b"gene": b"dnaA"}),
            ),
            Feature(FeatureKey.GENE, Interval(12, 21, Strand.REVERSE), Qualifiers.from_mapping({b"ID": b"c2"})),
        ]
    )
    f2 = Features.from_list(
        [Feature(FeatureKey.TRNA, Interval(3, 15, Strand.FORWARD), Qualifiers.from_mapping({b"note": b"tRNA-Ala"}))]
    )
    ann = AnnotatedSeqs.from_parts(
        Seqs.from_parts([b"chr1", b"plasmid", b"unannot"], [b"ACGT" * 10, b"TGCA" * 8, b"GGGGCCCC"]),
        [f1, f2, Features.empty()],
        circular=[True, True, False],
    )
    with BatchStore.from_batch(tmp_path / "annot.bacz", ann, row_group_size=2, frame_size=1024) as a_store:
        assert a_store[0] == ann[0]
        assert a_store[b"plasmid"] == ann[1]
        assert a_store[1:3] == ann[1:3]
        assert a_store[[2, 0, 1, 0]] == ann[[2, 0, 1, 0]]

    cat = _DemoCatalog.sample()
    assert b"PF00593" in cat and b"MISSING" not in cat
    assert cat.index(b"NF007792") == 2 and cat[b"PF00593"].weight == 4.5
    with BatchStore.from_batch(tmp_path / "cat.bacz", cat) as c_store:
        assert b"PF00593" in c_store
        assert c_store[b"PF00593"] == cat[b"PF00593"]
        assert c_store[2] == cat[2]
        assert c_store[[b"NF007792", b"PF00001"]] == cat[[b"NF007792", b"PF00001"]]

    # 0-row batches with custom `_shared_fields` must retain shared metadata across `.to_bytes()` and `BaczWriter`.
    empty_aa = Motifs.empty(alphabet=Alphabet.AMINO)
    assert Motifs.from_bytes(empty_aa.to_bytes()) == empty_aa
    empty_aa_path = tmp_path / "empty_aa_motifs.bacz"
    with BaczWriter(empty_aa_path, Motifs) as writer:
        assert writer.write(empty_aa) == 0
    with BatchStore.open(empty_aa_path, Motifs) as empty_aa_store:
        assert empty_aa_store.to_batch() == empty_aa
