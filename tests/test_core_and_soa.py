r"""Core `Struct` C-ABI bridge, `View`, `BitPacked`, hashing, `BloomFilter`, `Intervals`, `CSRMatrix`, and `Metrics` tests."""

from dataclasses import FrozenInstanceError, field

import numpy as np
import pytest

from baclib.bitfield import BitField, BitPacked
from baclib.hashing import BloomFilter, BytesIndex, CountingBloomFilter, FNV1a64, SplitMix64, Wang64
from baclib.interval import Interval, Intervals, Strand
from baclib.math.clustering import Clusters
from baclib.math.functions import Metrics
from baclib.math.sparse import CSRMatrix, MaxMin, MaxPlus, MinPlus
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import Seqs
from baclib.seq.orf import Orfs
from baclib.struct import Struct, View
from baclib.types import Types


class PackedWord(BitPacked, total_bits=32):
    __slots__ = ()
    FLAG = BitField(shift=0, width=1)
    KIND = BitField(shift=1, width=7)
    PAYLOAD = BitField(shift=8, width=24)


class SampleKernelStruct(Struct):
    weights: Types.Float64Array
    tags: Types.BytesArray
    scale: float = 1.0
    derived: Types.Int32Array = field(init=False)

    def __post_init__(self) -> None:
        if len(self.weights) != len(self.tags):
            raise ValueError("weights and tags lengths must match.")
        object.__setattr__(self, "derived", np.arange(len(self.weights), dtype=np.int64)[::-1])


class IdentityOnlyStruct(Struct, eq=False, kw_only=True):
    values: Types.Int32Array


class CustomInitStruct(Struct, init=False):
    coords: Types.Int32Array

    def __init__(self, n: int) -> None:
        object.__setattr__(self, "coords", np.arange(n, dtype=np.int32))
        self._finalize_arrays()


class TestStructAndCAbiBridge:
    def test_struct_c_abi_normalization_zero_copy_and_view_decoupling(self) -> None:
        strided = np.arange(8, dtype=">f8")[::2]
        assert not strided.flags.c_contiguous
        s = SampleKernelStruct(weights=strided, tags=np.array([b"a", b"b", b"c", b"d"]))
        assert s.weights.flags.c_contiguous and s.weights.dtype == np.dtype(np.float64)
        assert not s.weights.flags.writeable and s.tags.flags.c_contiguous and not s.tags.flags.writeable
        assert s.derived.dtype == np.dtype(np.int32) and s.derived.flags.c_contiguous and not s.derived.flags.writeable
        np.testing.assert_array_equal(s.derived, np.array([3, 2, 1, 0], dtype=np.int32))

        with pytest.raises(FrozenInstanceError):
            s.scale = 2.0  # ty: ignore[invalid-assignment]
        with pytest.raises(ValueError):
            s.weights[0] = 99.0

        exact_i32 = np.array([10, 20, 30], dtype=np.int32)
        iv = Intervals(exact_i32, np.array([15, 25, 35], dtype=np.int32), np.zeros(3, dtype=np.int8))
        assert np.shares_memory(iv.starts, exact_i32) and not iv.starts.flags.writeable
        assert isinstance(iv[0], View) and not isinstance(iv[0], Struct) and isinstance(iv, Struct)

        a = IdentityOnlyStruct(values=np.array([1, 2], dtype=np.int32))
        assert a != IdentityOnlyStruct(values=np.array([1, 2], dtype=np.int32)) and a == a
        c = CustomInitStruct(4)
        assert not c.coords.flags.writeable and c.coords.tolist() == [0, 1, 2, 3]
        native_iv = Intervals._from_native(starts=Types.EMPTY_I32, ends=Types.EMPTY_I32, strands=Types.EMPTY_I8)
        assert len(native_iv) == 0 and native_iv == Intervals.empty()

    def test_struct_replace_preserves_metadata(self) -> None:
        orfs = Orfs(
            intervals=Intervals.unstranded([0, 30], [21, 51]),
            seqs=Seqs.from_parts([b"o1", b"o2"], [b"ATGTGATAA", b"ATGAAATAG"]),
            contig_indices=np.array([0, 0], dtype=np.uint32),
        ).with_genetic_code(GeneticCode.MYCOPLASMA)
        replaced_orfs = orfs.replace(contig_indices=np.array([1, 2], dtype=np.uint32))
        assert replaced_orfs.genetic_code is GeneticCode.MYCOPLASMA
        assert replaced_orfs.contig_indices.tolist() == [1, 2]

        dna = Seqs.random(Alphabet.DNA, n_seqs=2, length=200, rng=19)
        can_seeds = MinimizerSeeder(k=13, w=6, canonical=True)(dna)
        assert can_seeds.is_canonical is True
        replaced_seeds = can_seeds.replace(positions=can_seeds.positions)
        assert replaced_seeds.is_canonical is True


class TestBitPackedAndHashing:
    def test_bitfield_scalar_and_extract_array(self) -> None:
        w = PackedWord.FLAG.pack(1) | PackedWord.KIND.pack(42) | PackedWord.PAYLOAD.pack(123456)
        pw = PackedWord(w)
        assert int(pw.FLAG) == 1 and int(pw.KIND) == 42 and int(pw.PAYLOAD) == 123456

        arr = np.array([w, PackedWord.KIND.pack(7) | PackedWord.PAYLOAD.pack(99)], dtype=np.uint32)
        np.testing.assert_array_equal(PackedWord.FLAG.extract_array(arr), np.array([1, 0], dtype=np.uint32))
        np.testing.assert_array_equal(PackedWord.KIND.extract_array(arr), np.array([42, 7], dtype=np.uint32))
        np.testing.assert_array_equal(PackedWord.PAYLOAD.extract_array(arr), np.array([123456, 99], dtype=np.uint32))

    def test_hashers_bloom_unions_and_bytes_index(self) -> None:
        assert SplitMix64.seed_u64(0) != 0 and SplitMix64.seed_u64(42) == SplitMix64.seed_u64(42)
        keys = np.array([1, 2, 3, 42, 999999], dtype=np.uint64)
        for hasher in (SplitMix64, Wang64, FNV1a64):
            vec = hasher.hash(keys)
            assert vec.dtype == np.uint64 and len(np.unique(vec)) == len(keys)
            assert int(vec[3]) == hasher.hash(42)
        assert not callable(SplitMix64())

        h1 = np.array([1, 2, 3, 42], dtype=np.uint64)
        h2 = np.array([100, 200, 999999], dtype=np.uint64)
        all_h = np.concatenate([h1, h2])
        bf1 = BloomFilter.from_hashes(h1, fpr=0.001, expected_items=64)
        bf2 = BloomFilter.from_hashes(h2, fpr=0.001, expected_items=64)
        assert np.all(bf1(h1)) and bf1(42) is True and (42 in bf1)
        assert BloomFilter.from_bytes(bf1.to_bytes()) == bf1

        bf_or = bf1 | bf2
        bf_u = BloomFilter.union([bf1, bf2])
        assert bf_or == bf_u == BloomFilter.from_hash_arrays([h1, h2], fpr=0.001, expected_items=64)
        assert np.all(bf_or(all_h)) and BloomFilter.union([bf1]) == bf1

        bf_small = BloomFilter.from_hashes(h1, fpr=0.05, expected_items=8)
        with pytest.raises(ValueError, match="mismatched shape"):
            _ = bf1 | bf_small
        with pytest.raises(ValueError, match="shape mismatch"):
            BloomFilter.union([bf1, bf_small])
        with pytest.raises(ValueError, match="at least one"):
            BloomFilter.union([])

        cbf = CountingBloomFilter.from_hashes(np.repeat(all_h, 3), expected_items=64)
        assert np.all(cbf(all_h) >= 3) and cbf(int(all_h[0])) >= 3
        assert CountingBloomFilter.from_bytes(cbf.to_bytes()) == cbf

        idx = BytesIndex.build(np.array([b"K02847", b"K00975", b"K01710"], dtype="S"))
        assert idx.get(b"K00975") == 1 and idx.get(b"MISSING") == -1


class TestIntervalsSparseAndMetrics:
    def test_intervals_overlaps_merge_scheduling_and_arrow_roundtrip(self) -> None:
        a = Intervals(
            starts=np.array([0, 50, 100, 140], dtype=np.int32),
            ends=np.array([60, 110, 150, 200], dtype=np.int32),
            strands=np.array([1, 1, -1, 1], dtype=np.int8),
        )
        b = Intervals(
            starts=np.array([55, 190], dtype=np.int32),
            ends=np.array([70, 220], dtype=np.int32),
            strands=np.array([1, -1], dtype=np.int8),
        )
        ia, ib = a.overlaps(b)
        assert set(zip(ia.tolist(), ib.tolist(), strict=True)) == {(0, 0), (1, 0), (3, 1)}
        merged = a.merge()
        assert len(merged) == 1 and merged[0] == Interval(0, 200, Strand.UNSTRANDED)
        np.testing.assert_array_equal(a.select_non_overlapping([10.0, 5.0, 20.0, 25.0]), [0, 3])

        s1 = Seqs.from_parts([b"contig_1", b"contig_2"], [b"ACGTACGT", b"TTTTGGGGCCCC"])
        reloaded = Seqs.from_arrow(Seqs.concat([s1, Seqs.from_parts([b"contig_3"], [b"ATATATAT"])])[1:])
        assert len(reloaded) == 2 and reloaded[0].id == b"contig_2" and reloaded[1].seq.tobytes() == b"ATATATAT"

    def test_csr_ops_validation_and_semiring_spmv_init(self) -> None:
        dense = np.array([[2.0, 0.0, 4.0], [0.0, 3.0, 1.0], [5.0, 0.0, 0.0]], dtype=np.float64)
        m = CSRMatrix.from_dense(dense)
        np.testing.assert_allclose(m.to_dense(), dense)
        np.testing.assert_allclose(m.transpose().to_dense(), dense.T)
        np.testing.assert_allclose(m.T.to_dense(), dense.T)
        np.testing.assert_allclose(m.row_sums(), np.array([6.0, 4.0, 5.0]))
        np.testing.assert_allclose(m.diagonal(), np.array([2.0, 3.0, 0.0]))
        np.testing.assert_allclose(m.with_diagonal([9.0, 8.0, 7.0]).diagonal(), np.array([9.0, 8.0, 7.0]))
        np.testing.assert_allclose(m.normalize_rows().row_sums(), np.ones(3))
        np.testing.assert_allclose(CSRMatrix.eye(3, value=2.5).diagonal(), np.full(3, 2.5))

        with pytest.raises(ValueError, match=r"indptr\[0\]"):
            CSRMatrix(
                n_rows=1,
                n_cols=2,
                indptr=np.array([1, 2], dtype=np.int32),
                indices=np.array([0, 1], dtype=np.int32),
                values=np.array([1.0, 2.0], dtype=np.float64),
            )

        a = CSRMatrix.from_coo(3, 3, [0, 0, 1, 2], [1, 2, 2, 0], [2.0, 9.0, 3.0, 4.0])
        np.testing.assert_allclose(a @ np.array([1.0, 5.0, 2.0]), np.array([28.0, 6.0, 4.0]))

        sp = MinPlus.spgemm(a, a)
        assert sp.has_entry(0, 2) and sp.to_dense(fill_value=np.inf)[0, 2] == 5.0

        x = np.array([10.0, 4.0, 7.0], dtype=np.float64)
        np.testing.assert_allclose(MinPlus.spmv(a, x), np.array([6.0, 10.0, 14.0]))
        np.testing.assert_allclose(MinPlus.spmv(a, x, init=np.array([3.0, 15.0, 14.0])), np.array([3.0, 10.0, 14.0]))

        assert MaxMin._SEMIRING_ID == 3
        np.testing.assert_allclose(MaxMin.spmv(a, x), np.array([7.0, 3.0, 4.0]))
        np.testing.assert_allclose(MaxMin.spmv(a, x, init=np.array([2.0, 5.0, 1.0])), np.array([7.0, 5.0, 4.0]))

        dag = CSRMatrix.from_coo(4, 4, [0, 0, 1, 2], [1, 2, 3, 3], [1.0, 4.0, 6.0, 2.0])
        path, score = MaxPlus.dag_longest_path(dag, np.zeros(4, dtype=np.float64), 0, 3)
        assert np.isclose(score, 7.0) and path.tolist() == [0, 1, 3]

    def test_clusters_and_all_six_metrics_kernels(self) -> None:
        cl = Clusters.from_labels(np.array([10, 20, 10, 30, 20], dtype=np.int32))
        assert len(cl) == 3 and cl.n_nodes == 5

        llr, qual = Metrics.binomial_llr([18.0, 1.0], [20.0, 20.0], [0.01, 0.01])
        assert llr[0] > llr[1] and qual[0] > qual[1]

        pv, phred = Metrics.fisher_exact_2x2([20, 10], [2, 10], [2, 10], [20, 10])
        assert pv[0] < 1e-4 and phred[0] > 40.0 and pv[1] > 0.5

        wz = Metrics.welch_zscore([10.0], [1.0], [30.0], [2.0], [1.0], [30.0])
        assert wz[0] > 7.5

        p2d = np.array([[0.001, 0.02, 0.5], [0.2, 0.01, 0.04]], dtype=np.float64)
        adj2d = Metrics.false_discovery_control(p2d, axis=1)
        assert adj2d.shape == (2, 3)
        np.testing.assert_allclose(adj2d[0], Metrics.false_discovery_control(p2d[0], method="bh"))
        assert np.all(Metrics.false_discovery_control(p2d[0], method="by") >= adj2d[0])

        assert np.isclose(Metrics.spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        assert np.isclose(Metrics.kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
