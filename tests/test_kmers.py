r"""SIMD minimizers, syncmers, randstrobes, protein `AAHash` seeds, and MinHash/FracMinHash sketch tests."""

from typing import Any

import numpy as np
import pytest

from baclib.hashing import SplitMix64
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import AAHash, NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder, RandstrobeSeeder, SyncmerSeeder
from baclib.seq.kmers.sketches import FracMinHashSketcher, MinHashSketcher
from baclib.seq.models import Seqs


class TestSeeders:
    def test_simd_minimizers_canonical_strand_invariance(self) -> None:
        dna = Seqs.random(Alphabet.DNA, n_seqs=4, length=5000, rng=7)
        dna_rc = dna.reverse_complement()

        for k, w in ((15, 5), (15, 10), (15, 11), (13, 15)):
            seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=k, w=w, canonical=True)
            s_fwd = seeder(dna)
            s_rev = seeder(dna_rc)
            assert s_fwd.total_elements > 0
            for i in range(len(dna)):
                p_fwd = s_fwd[i].positions
                p_rev = s_rev[i].positions
                assert np.all(np.diff(p_fwd) > 0)
                assert np.all(np.diff(p_rev) > 0)
                np.testing.assert_array_equal(s_fwd[i].hashes, s_rev[i].hashes[::-1])
                np.testing.assert_array_equal((len(dna[i]) - k) - p_fwd, p_rev[::-1])

        fwd_only = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=17, w=8, canonical=False)(dna)
        assert np.all(fwd_only.strands == 1)
        for i in range(len(dna)):
            assert np.all(np.diff(fwd_only[i].positions) > 0)

    def test_syncmers_and_randstrobes(self) -> None:
        dna = Seqs.random(Alphabet.DNA, n_seqs=4, length=5000, rng=19)
        sync = SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, s=5)(dna)
        assert sync.total_elements > 0
        for i in range(len(dna)):
            assert np.all(np.diff(sync[i].positions) > 0)

        sync_int = SyncmerSeeder(alphabet=Alphabet.DNA, hasher=SplitMix64, k=15, s=5)(dna)
        assert sync_int.total_elements > 0

        strobes = RandstrobeSeeder(alphabet=Alphabet.DNA, hasher=SplitMix64, k=15, s=11, w_min=2, w_max=8)(dna)
        assert strobes.total_elements > 0

    def test_protein_aahash_and_large_k_fallback(self) -> None:
        prots = Seqs.random(Alphabet.AMINO, n_seqs=5, length=250, rng=23)
        aa_seeds = MinimizerSeeder(alphabet=Alphabet.AMINO, hasher=AAHash, k=7, w=5, canonical=False)(prots)
        assert aa_seeds.total_elements > 0

        dna = Seqs.random(Alphabet.DNA, n_seqs=2, length=300, rng=31)
        large_k = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=41, w=7, canonical=True)(dna)
        assert large_k.total_elements > 0


class TestSketchers:
    def test_minhash_and_fracminhash_similarity_metrics(self) -> None:
        base = Seqs.random(Alphabet.DNA, n_seqs=1, length=4000, rng=101)[0].seq.tobytes()
        mut = bytearray(base)
        for pos in range(50, 3950, 100):
            mut[pos] = ord("A") if mut[pos] != ord("A") else ord("C")
        other = Seqs.random(Alphabet.DNA, n_seqs=1, length=4000, rng=202)[0].seq.tobytes()
        seqs = Seqs.from_parts([b"s0", b"s1", b"s2"], [base, bytes(mut), other])

        mh = MinHashSketcher(k=15, num_hashes=256)(seqs)
        jac = mh.jaccard()
        assert np.isclose(jac[0, 0], 1.0)
        assert jac[0, 1] > 0.45
        assert jac[0, 2] < 0.05

        fmh = FracMinHashSketcher(k=15, scaled=5)(seqs)
        ani = fmh.ani(k=15)
        assert ani[0, 1] > 0.96
        assert fmh.mash_distance(k=15)[0, 1] < 0.04

        u, v, sims = fmh.filter_pairs(min_shared=5, metric="jaccard", min_containment=0.2, upper_triangle=True)
        assert list(zip(u.tolist(), v.tolist(), strict=True)) == [(0, 1)]
        assert float(sims[0]) > 0.2

        # Directional-value containment ordering: min_containment <= max_containment on unequal-length sketches
        sub = FracMinHashSketcher(k=15, scaled=5)(Seqs.from_parts([b"full", b"half"], [base, base[:2000]]))
        _, _, c_min = sub.filter_pairs(min_shared=1, metric="min_containment", min_containment=0.0, upper_triangle=True)
        _, _, c_max = sub.filter_pairs(min_shared=1, metric="max_containment", min_containment=0.0, upper_triangle=True)
        assert float(c_min[0]) < 0.7 and float(c_max[0]) > 0.95
        for bad in ("JACCARD", "containment", 1):
            bad_metric: Any = bad
            with pytest.raises(ValueError):
                sub.filter_pairs(metric=bad_metric)
