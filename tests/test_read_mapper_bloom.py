"""Regression tests for `MapIndex` round-trips, seeded/dense `BloomFilter` sieving, and direct construction."""

from pathlib import Path

import numpy as np
import pytest

from baclib.hashing import SplitMix64
from baclib.io.fastq import FastqReader, FastqWriter
from baclib.seq.align.chaining import Chainer
from baclib.seq.align.mapper import MapIndex, MapIndexer, ReadMapper
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import ColoredSeeds, MinimizerSeeder, RandstrobeSeeder, SeederBase, SyncmerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.models import Reads


def test_map_index_randstrobe_dna_and_seeded_nthash2_roundtrip(tmp_path: Path) -> None:
    refs = Seqs.random(Alphabet.DNA, n_seqs=2, length=900, rng=np.random.default_rng(811))
    r0, r1 = refs[0].seq.tobytes(), refs[1].seq.tobytes()
    rc_q = Seqs.from_parts([b"rc"], [r1[200:360]]).reverse_complement()[0].seq.tobytes()
    queries = Seqs.from_parts([b"q_fwd", b"q_rev"], [r0[150:310], rc_q])

    # RandstrobeSeeder DNA round-trip preserves Alphabet.DNA and NtHash2.DNA across .bacz save/load
    strobe_sd = RandstrobeSeeder(alphabet=Alphabet.DNA, k=15, s=11, w_min=2, w_max=7, hasher=NtHash2.DNA)
    idx_strobe = MapIndexer(seeder=strobe_sd)(refs)
    assert idx_strobe.seeder.alphabet == Alphabet.DNA
    p_strobe = tmp_path / "strobe.idx.bacz"
    idx_strobe.save(p_strobe)
    rt_strobe = MapIndex.load(p_strobe)
    assert rt_strobe == idx_strobe
    assert isinstance(rt_strobe.seeder, RandstrobeSeeder)
    assert rt_strobe.seeder.alphabet == Alphabet.DNA and rt_strobe.seeder.hasher is NtHash2.DNA

    # NtHash2(seed=7) and high-bit 64-bit seed round-trip through MapIndex save/load
    for seed_val in (7, (1 << 63) | 42):
        sd = MinimizerSeeder(alphabet=Alphabet.DNA, k=15, w=5, canonical=True, hasher=NtHash2(seed=seed_val))
        idx = MapIndexer(seeder=sd)(refs)
        out_p = tmp_path / f"seeded_{seed_val}.idx.bacz"
        idx.save(out_p)
        reloaded = MapIndex.load(out_p)
        assert reloaded == idx
        assert isinstance(reloaded.seeder, MinimizerSeeder)
        assert isinstance(reloaded.seeder.hasher, NtHash2)
        assert reloaded.seeder.hasher.seed == seed_val
        assert np.array_equal(reloaded.seeder.hasher.seed_lut, NtHash2(seed=seed_val).seed_lut)
        maps = ReadMapper(chainer=Chainer(min_cnt=2, min_score=15), min_aln_score=40)(queries, reloaded).primary()
        assert len(maps) == 2 and maps.target_indices.tolist() == [0, 1]


@pytest.mark.parametrize(
    ("tag", "seeder"),
    [
        ("minimizer_nthash", MinimizerSeeder(alphabet=Alphabet.DNA, k=15, w=5, canonical=True, hasher=NtHash2.DNA)),
        ("syncmer_noncanon", SyncmerSeeder(alphabet=Alphabet.DNA, k=15, s=5, canonical=False, hasher=NtHash2.DNA)),
        ("randstrobe_dna", RandstrobeSeeder(alphabet=Alphabet.DNA, k=15, s=11, w_min=2, w_max=6, hasher=NtHash2.DNA)),
        ("minimizer_splitmix", MinimizerSeeder(alphabet=Alphabet.DNA, k=15, w=5, canonical=True, hasher=SplitMix64)),
    ],
)
def test_map_index_bloom_filter_seeded_and_dense_full_recall(tmp_path: Path, tag: str, seeder: SeederBase) -> None:
    rng = np.random.default_rng(822)
    refs = Seqs.random(Alphabet.DNA, n_seqs=2, length=1000, rng=rng)
    fwd_reads = [refs[0].seq.tobytes()[100 + i * 120 : 280 + i * 120] for i in range(4)]
    rev_reads = [
        Seqs.from_parts([b"r"], [refs[1].seq.tobytes()[100 + i * 120 : 280 + i * 120]])
        .reverse_complement()[0]
        .seq.tobytes()
        for i in range(4)
    ]
    decoys = [d.seq.tobytes() for d in Seqs.random(Alphabet.DNA, n_seqs=4, length=180, rng=rng)]
    expected_hits = [f"fwd_{i}".encode() for i in range(4)] + [f"rev_{i}".encode() for i in range(4)]
    all_ids = expected_hits + [f"dec_{i}".encode() for i in range(4)]
    batch = Reads.from_seqs(Seqs.from_parts(all_ids, fwd_reads + rev_reads + decoys), default_qual=40)

    fq_path = tmp_path / f"{tag}.fq"
    FastqWriter.to_file(fq_path, batch)
    idx = MapIndexer(seeder=seeder)(refs)

    # Default seeder-matched Bloom filter achieves 100% recall on both forward and reverse-complement reads
    bf_seeded = idx.bloom_filter(fpr=1e-4)
    with FastqReader.from_file(fq_path, bloom=bf_seeded, seeder=idx.seeder, min_hits=2) as rdr:
        got_seeded = rdr.load().ids.tolist()
    assert got_seeded == expected_hits

    # Dense canonical NtHash2 Bloom filter (dense=True) matches dense FastqReader(..., k=idx.k) probing
    bf_dense = idx.bloom_filter(fpr=1e-4, dense=True)
    with FastqReader.from_file(fq_path, bloom=bf_dense, k=idx.k, min_hits=2) as rdr_dense:
        got_dense = rdr_dense.load().ids.tolist()
    assert got_dense == expected_hits


def test_map_index_direct_construction_backfills_sorted_hashes() -> None:
    refs = Seqs.random(Alphabet.DNA, n_seqs=2, length=400, rng=np.random.default_rng(833))
    c_seeds = ColoredSeeds.from_seeds(MinimizerSeeder(alphabet=Alphabet.DNA, k=15, w=5, canonical=True)(refs))
    direct = MapIndex(targets=refs, seeds=c_seeds)
    n_tot = c_seeds.total_elements
    assert n_tot > 0 and len(direct.config) == 10 and len(direct.color_ids) == 2
    assert len(direct.sorted_hashes) == n_tot and len(direct.sorted_target_indices) == n_tot
    assert len(direct.sorted_positions) == n_tot and len(direct.sorted_strands) == n_tot
    assert bool(np.all(direct.sorted_hashes[:-1] <= direct.sorted_hashes[1:]))
