r"""SIMD minimizers, syncmers, randstrobes, seeded hashers, and abundance/quality sketching tests."""

from typing import Any

import numpy as np
import pytest

from baclib.hashing import SplitMix64
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import AAHash, NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder, ProfileSeeder, RandstrobeSeeder, SyncmerSeeder
from baclib.seq.kmers.sketches import FracMinHashSketcher, MinHashSketcher, SketchDistancer
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.reads.models import Reads


def _make_quartet_cohort() -> tuple[Seqs, Reads]:
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    rng = np.random.default_rng(7)

    def mutate(buf: bytes, rate: float) -> bytes:
        arr = np.frombuffer(buf, dtype=np.uint8).copy()
        idx = np.flatnonzero(rng.random(len(arr)) < rate)
        arr[idx] = bases[(np.searchsorted(bases, arr[idx]) + rng.integers(1, 4, size=len(idx))) & 3]
        return arr.tobytes()

    a1 = Seqs.random(Alphabet.DNA, n_seqs=1, length=6000, seed=101)[0].seq.tobytes()
    b1 = Seqs.random(Alphabet.DNA, n_seqs=1, length=6000, seed=202)[0].seq.tobytes()
    names = [b"A1", b"A2", b"B1", b"B2"]
    seqs = [a1, mutate(a1, 0.015), b1, mutate(b1, 0.015)]
    runs: list[Reads] = []
    for name, genome in zip(names, seqs, strict=True):
        g = np.frombuffer(genome, dtype=np.uint8)
        starts = rng.integers(0, len(g) - 150, size=600)
        frags = g[starts[:, None] + np.arange(150)]
        err = rng.random(frags.shape) < 0.02
        frags[err] = bases[(np.searchsorted(bases, frags[err]) + rng.integers(1, 4, size=int(err.sum()))) & 3]
        quals = np.where(err & (rng.random(frags.shape) < 0.5), 5, 35).astype(np.uint8)
        runs.append(
            Reads.from_parts(
                [f"{name.decode()}_r{i}".encode() for i in range(600)],
                [row.tobytes() for row in frags],
                [row.tobytes() for row in quals],
                run_name=name,
            )
        )
    return Seqs.from_parts(names, seqs), Reads.concat(runs)


def test_simd_minimizers_canonical_strand_invariance() -> None:
    dna = Seqs.random(Alphabet.DNA, n_seqs=4, length=5000, seed=7)
    dna_rc = dna.reverse_complement()

    for k, w in ((15, 5), (15, 10), (15, 11), (13, 15)):
        seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=k, w=w, canonical=True)
        s_fwd, s_rev = seeder(dna), seeder(dna_rc)
        assert s_fwd.total_elements > 0
        for i in range(len(dna)):
            p_fwd, p_rev = s_fwd[i].positions, s_rev[i].positions
            assert np.all(np.diff(p_fwd) > 0) and np.all(np.diff(p_rev) > 0)
            np.testing.assert_array_equal(s_fwd[i].hashes, s_rev[i].hashes[::-1])
            np.testing.assert_array_equal((len(dna[i]) - k) - p_fwd, p_rev[::-1])

    fwd_only = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=17, w=8, canonical=False)(dna)
    assert np.all(fwd_only.strands == 1)
    assert all(bool(np.all(np.diff(fwd_only[i].positions) > 0)) for i in range(len(dna)))


def test_syncmers_canonical_rc_symmetry_and_randstrobes() -> None:
    dna = Seqs.random(Alphabet.DNA, n_seqs=4, length=5000, seed=19)
    sync = SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, s=5)(dna)
    assert sync.total_elements > 0
    assert all(bool(np.all(np.diff(sync[i].positions) > 0)) for i in range(len(dna)))
    assert SyncmerSeeder(alphabet=Alphabet.DNA, hasher=SplitMix64, k=15, s=5)(dna).total_elements > 0
    assert (
        RandstrobeSeeder(alphabet=Alphabet.DNA, hasher=SplitMix64, k=15, s=11, w_min=2, w_max=8)(dna).total_elements > 0
    )

    seqs = Seqs.from_parts(
        [b"s1", b"s2"],
        [
            b"ACGTACGTAAAACCCCGGGGTTTT" + bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=600, seed=11)[0].seq),
            bytes(Seqs.random(Alphabet.DNA, n_seqs=1, length=450, seed=29)[0].seq),
        ],
    )
    rc_seqs = seqs.reverse_complement()
    for hasher in (NtHash2.DNA, SplitMix64):
        seeder = SyncmerSeeder(alphabet=Alphabet.DNA, hasher=hasher, k=15, s=5, canonical=True)
        fwd, rev = seeder(seqs), seeder(rc_seqs)
        for i in range(len(seqs)):
            L = len(seqs[i])
            assert np.array_equal(fwd[i].hashes, rev[i].hashes[::-1])
            assert np.array_equal((L - 15) - fwd[i].positions, rev[i].positions[::-1])
            assert np.array_equal(fwd[i].strands, -rev[i].strands[::-1])
            assert int(np.max(np.diff(fwd[i].positions))) <= 15 - 5


def test_protein_aahash_and_large_k_fallback() -> None:
    prots = Seqs.random(Alphabet.AMINO, n_seqs=5, length=250, seed=23)
    assert MinimizerSeeder(alphabet=Alphabet.AMINO, hasher=AAHash, k=7, w=5, canonical=False)(prots).total_elements > 0
    dna = Seqs.random(Alphabet.DNA, n_seqs=2, length=300, seed=31)
    assert MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=41, w=7, canonical=True)(dna).total_elements > 0


def test_minhash_and_fracminhash_similarity_metrics() -> None:
    base = Seqs.random(Alphabet.DNA, n_seqs=1, length=4000, seed=101)[0].seq.tobytes()
    mut = bytearray(base)
    for pos in range(50, 3950, 100):
        mut[pos] = ord("A") if mut[pos] != ord("A") else ord("C")
    other = Seqs.random(Alphabet.DNA, n_seqs=1, length=4000, seed=202)[0].seq.tobytes()
    seqs = Seqs.from_parts([b"s0", b"s1", b"s2"], [base, bytes(mut), other])

    jac = MinHashSketcher(k=15, num_hashes=256)(seqs).jaccard()
    assert np.isclose(jac[0, 0], 1.0) and jac[0, 1] > 0.45 and jac[0, 2] < 0.05
    assert len(MinHashSketcher(k=15, num_hashes=256, group_by="batch")(seqs)) == 1

    fmh = FracMinHashSketcher(k=15, scaled=5)(seqs)
    assert fmh.ani(k=15)[0, 1] > 0.96 and fmh.mash_distance(k=15)[0, 1] < 0.04

    u, v, sims = fmh.filter_pairs(min_shared=5, metric="jaccard", min_similarity=0.2, upper_triangle=True)
    assert list(zip(u.tolist(), v.tolist(), strict=True)) == [(0, 1)] and float(sims[0]) > 0.2

    # Directional-value containment ordering: min_containment <= max_containment on unequal-length sketches
    sub = FracMinHashSketcher(k=15, scaled=5)(Seqs.from_parts([b"full", b"half"], [base, base[:2000]]))
    _, _, c_min = sub.filter_pairs(min_shared=1, metric="min_containment", min_similarity=0.0, upper_triangle=True)
    _, _, c_max = sub.filter_pairs(min_shared=1, metric="max_containment", min_similarity=0.0, upper_triangle=True)
    assert float(c_min[0]) < 0.7 and float(c_max[0]) > 0.95
    for bad in ("JACCARD", "containment", "mash_distance", 1):
        bad_metric: Any = bad
        with pytest.raises(ValueError):
            sub.filter_pairs(metric=bad_metric)


def test_seeded_rolling_hashers_and_sketchers() -> None:
    h7, h9 = NtHash2(seed=7), NtHash2(seed=9)
    assert not np.array_equal(h7.seed_lut, NtHash2.DNA.seed_lut)
    assert not np.array_equal(h7.seed_lut, h9.seed_lut)
    assert h7.comp_seed_lut[ord("A")] == h7.seed_lut[ord("T")] and h7.seed_lut[ord("N")] == 0

    aa2 = AAHash(level=2, seed=13)
    assert aa2.seed_lut[ord("D")] == aa2.seed_lut[ord("E")] != 0
    assert aa2.seed_lut[ord("K")] == aa2.seed_lut[ord("R")] != 0
    assert aa2.seed_lut[ord("D")] != AAHash.LEVEL2.seed_lut[ord("D")] and aa2.seed_lut[ord("X")] == 0

    seqs = Seqs.random(Alphabet.DNA, n_seqs=2, length=2000, seed=3)
    for hasher in (SplitMix64, NtHash2, NtHash2.DNA):
        s0 = MinHashSketcher(hasher=hasher, k=15, num_hashes=100, seed=0)(seqs)
        s1 = MinHashSketcher(hasher=hasher, k=15, num_hashes=100, seed=11)(seqs)
        s2 = MinHashSketcher(hasher=hasher, k=15, num_hashes=100, seed=29)(seqs)
        assert s1 == MinHashSketcher(hasher=hasher, k=15, num_hashes=100, seed=11)(seqs)
        assert not np.array_equal(s0[0].hashes, s1[0].hashes) and not np.array_equal(s1[0].hashes, s2[0].hashes)

    f0 = FracMinHashSketcher(k=15, scaled=10, seed=0)(seqs)
    f1 = FracMinHashSketcher(k=15, scaled=10, seed=17)(seqs)
    assert not np.array_equal(f0.hashes, f1.hashes)


def test_abundance_valley_quality_and_grouped_reads() -> None:
    refs, cohort = _make_quartet_cohort()
    assert len(cohort.run_names) == 4

    raw_sk = MinHashSketcher(k=15, num_hashes=400, min_count=1, group_by="run")(cohort)
    fixed_sk = MinHashSketcher(k=15, num_hashes=400, min_count=4, group_by="run")(cohort)
    auto_sk = MinHashSketcher(k=15, num_hashes=400, min_count="auto", group_by="run")(cohort)
    qual_sk = FracMinHashSketcher(k=15, scaled=10, min_count="auto", min_base_qual=20, group_by="run")(cohort)

    d_raw, d_fixed = raw_sk.mash_distance(k=15), fixed_sk.mash_distance(k=15)
    d_auto, d_qual = auto_sk.mash_distance(k=15), qual_sk.mash_distance(k=15)
    assert len(auto_sk) == 4 and len(qual_sk) == 4
    assert d_raw[0, 1] > d_auto[0, 1] + 0.01
    assert d_fixed[0, 1] < 0.03 and d_auto[0, 1] < 0.03 and d_qual[0, 1] < 0.03
    assert d_auto[2, 3] < 0.03 and d_auto[0, 2] > 0.15

    # Direct Phred quality mask drops low-Q bases
    q_reads = Reads.from_parts([b"r0"], [b"ACGTACGTACGTACGTACGT"], [bytes([35] * 10 + [5] + [35] * 9)])
    assert len(MinHashSketcher(k=11, num_hashes=20, min_base_qual=0)(q_reads)[0]) > 0
    assert len(MinHashSketcher(k=11, num_hashes=20, min_base_qual=20)(q_reads)[0]) == 0

    # 1x assembly with a 7-copy repeat operon must fall back safely to min_count=1
    repeat = Seqs.random(Alphabet.DNA, n_seqs=1, length=200, seed=9)[0].seq.tobytes()
    asm = Seqs.from_parts([b"asm"], [refs[0].seq.tobytes() + (repeat * 7)])
    assert MinHashSketcher(k=15, num_hashes=200, min_count="auto")(asm) == MinHashSketcher(
        k=15, num_hashes=200, min_count=1
    )(asm)

    # Streamability and validation guards
    assert MinHashSketcher(group_by="record").is_streamable
    assert not MinHashSketcher(group_by="run").is_streamable and not MinHashSketcher(group_by="batch").is_streamable
    with pytest.raises(TypeError, match="Reads"):
        MinHashSketcher(group_by="run")(refs)
    with pytest.raises(ValueError, match="min_count"):
        MinHashSketcher(min_count=0)
    with pytest.raises(ValueError, match="min_base_qual"):
        MinHashSketcher(min_base_qual=94)


def test_seeded_and_rna_seeders_rc_edge_cases_sketch_distancer_and_profile_seeder() -> None:
    dna = Seqs.random(Alphabet.DNA, n_seqs=2, length=600, seed=41)
    dna_rc = dna.reverse_complement()
    rna = Seqs.from_parts(dna.ids, [bytes(s.seq).replace(b"T", b"U") for s in dna])
    rna_rc = rna.reverse_complement(Alphabet.RNA)

    # Non-default NtHash2(seed=13) and SeederBase.seed=13 bypass default DNA SIMD shortcut
    min_def = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2.DNA, k=15, w=5, canonical=True)(dna)
    min_s13_sd = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2(seed=13), k=15, w=5, canonical=True)
    min_s13, min_s13_rc = min_s13_sd(dna), min_s13_sd(dna_rc)
    assert MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, w=5, canonical=True, seed=13)(dna) == min_s13
    assert min_s13.total_elements > 0 and not np.array_equal(min_s13.hashes, min_def.hashes)
    assert not np.array_equal(min_s13[0].positions, min_def[0].positions)
    np.testing.assert_array_equal(min_s13[0].hashes, min_s13_rc[0].hashes[::-1])
    np.testing.assert_array_equal((len(dna[0]) - 15) - min_s13[0].positions, min_s13_rc[0].positions[::-1])

    sync_def = SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2.DNA, k=15, s=5, canonical=False)(dna)
    sync_s13 = SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2(seed=13), k=15, s=5, canonical=False)(dna)
    assert sync_s13.total_elements > 0 and not np.array_equal(sync_s13.hashes, sync_def.hashes)
    assert not np.array_equal(sync_s13[0].positions, sync_def[0].positions)
    assert int(np.max(np.diff(sync_s13[0].positions))) <= 10

    # NtHash2.RNA matches DNA hashes/positions on ACGU and preserves canonical RC symmetry
    min_rna_sd = MinimizerSeeder(alphabet=Alphabet.RNA, hasher=NtHash2.RNA, k=15, w=5, canonical=True)
    min_rna, min_rna_rc = min_rna_sd(rna), min_rna_sd(rna_rc)
    assert np.array_equal(min_rna.hashes, min_def.hashes) and np.array_equal(min_rna.positions, min_def.positions)
    np.testing.assert_array_equal(min_rna[0].hashes, min_rna_rc[0].hashes[::-1])
    sync_rna = SyncmerSeeder(alphabet=Alphabet.RNA, hasher=NtHash2.RNA, k=15, s=5, canonical=False)(rna)
    sync_rna_s13 = SyncmerSeeder(
        alphabet=Alphabet.RNA, hasher=NtHash2(alphabet=Alphabet.RNA, seed=13), k=15, s=5, canonical=False
    )(rna)
    assert np.array_equal(sync_rna.hashes, sync_def.hashes)
    assert not np.array_equal(sync_rna_s13.hashes, sync_rna.hashes)

    # Canonical MinimizerSeeder RC symmetry across 'N'-flanked short spans (k <= span < k+w-1) and homopolymer ties
    frag15 = dna[0].seq.tobytes()[:15]
    frag40 = dna[0].seq.tobytes()[50:90]
    edge_seqs = Seqs.from_parts(
        [b"n_short", b"hp_a", b"hp_mix"],
        [
            b"NNN" + frag15 + b"NN" + b"A" * 14 + b"NNN",
            b"A" * 30,
            b"NNN" + b"A" * 24 + b"NN" + frag40 + b"N" + b"T" * 14 + b"NNN",
        ],
    )
    edge_rc = edge_seqs.reverse_complement()
    for seeder in (
        MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2.DNA, k=11, w=9, canonical=True),
        MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2.DNA, k=11, w=10, canonical=True),
        MinimizerSeeder(alphabet=Alphabet.DNA, hasher=SplitMix64, k=11, w=9, canonical=True),
    ):
        ef, er = seeder(edge_seqs), seeder(edge_rc)
        for i in range(len(edge_seqs)):
            L = len(edge_seqs[i])
            assert len(ef[i]) > 0
            np.testing.assert_array_equal(ef[i].hashes, er[i].hashes[::-1])
            np.testing.assert_array_equal((L - 11) - ef[i].positions, er[i].positions[::-1])
            np.testing.assert_array_equal(ef[i].strands, -er[i].strands[::-1])

    # MinHashSketcher(hasher=NtHash2.DNA, seed=...) RC symmetry and combined hasher+sketcher seed determinism
    ms_dna = MinHashSketcher(hasher=NtHash2.DNA, k=15, num_hashes=100, seed=11)
    assert ms_dna(dna) == ms_dna(dna_rc)
    ms_comb = MinHashSketcher(hasher=NtHash2(seed=5), k=15, num_hashes=100, seed=11)(dna)
    assert ms_comb == MinHashSketcher(hasher=NtHash2(seed=5), k=15, num_hashes=100, seed=11)(dna)
    assert not np.array_equal(ms_comb[0].hashes, ms_dna(dna)[0].hashes)

    # SketchDistancer(metric="asymmetric_containment", max_distance=...) matches unfiltered results
    base = Seqs.random(Alphabet.DNA, n_seqs=1, length=4000, seed=901)[0].seq.tobytes()
    other = Seqs.random(Alphabet.DNA, n_seqs=1, length=4000, seed=902)[0].seq.tobytes()
    asym_sk = FracMinHashSketcher(k=15, scaled=5)(
        Seqs.from_parts([b"full", b"half", b"three_q", b"other"], [base, base[:2000], base[:3000], other])
    )
    d_unfilt = SketchDistancer(metric="asymmetric_containment", k=15)(asym_sk).to_dense(0)
    cap = 0.35
    d_filt = SketchDistancer(metric="asymmetric_containment", k=15, max_distance=cap)(asym_sk)
    d_filt_dense = d_filt.to_dense(0)
    assert d_filt[0].n_nodes == 4 and d_filt[0].nnz > 0
    for i in range(4):
        for j in range(4):
            if i == j:
                assert d_filt_dense[i, j] == 0.0
            elif d_unfilt[i, j] > cap:
                assert np.isnan(d_filt_dense[i, j])
            else:
                assert d_filt_dense[i, j] == pytest.approx(d_unfilt[i, j], abs=1e-6)

    # ProfileSeeder(canonical=True)(...).is_canonical is True (non-empty and empty)
    sites = Seqs.from_parts([b"b1", b"b2", b"b3"], [b"TTATCCACA", b"TTATCCACA", b"TTATACACA"])
    motifs = Motifs.from_seqs(sites, id=b"dnaA_box", alphabet=Alphabet.DNA)
    p_canon = ProfileSeeder(k=7, min_score=5.0, canonical=True)(motifs)
    p_fwd = ProfileSeeder(k=7, min_score=5.0, canonical=False)(motifs)
    assert p_canon.is_canonical is True and p_canon.total_elements > 0 and p_fwd.is_canonical is False
    assert ProfileSeeder(k=7, canonical=True)(Motifs.empty(Alphabet.DNA)).is_canonical is True
