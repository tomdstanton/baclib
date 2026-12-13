r"""Core Structure-of-Arrays (`Batch`, `RaggedBatch`, `Arrow`, `BitPacked`, `Intervals`, `CSRMatrix`, `Metrics`) tests."""

import numpy as np

from baclib.bitfield import BitField, BitPacked
from baclib.hashing import BloomFilter, BytesIndex, CountingBloomFilter, FNV1a64, SplitMix64, Wang64
from baclib.interval import Interval, Intervals, Strand
from baclib.math.clustering import Clusters
from baclib.math.functions import PRNG, Metrics
from baclib.math.sparse import CSRMatrix, MaxMin, MaxPlus, MinPlus
from baclib.seq.models import Seqs


class PackedWord(BitPacked, total_bits=32):
    __slots__ = ()
    FLAG = BitField(shift=0, width=1)
    KIND = BitField(shift=1, width=7)
    PAYLOAD = BitField(shift=8, width=24)


class TestBitPackedAndHashing:
    def test_bitfield_scalar_and_vector_ops(self) -> None:
        w = PackedWord.FLAG.pack(1) | PackedWord.KIND.pack(42) | PackedWord.PAYLOAD.pack(123456)
        pw = PackedWord(w)
        assert int(pw.FLAG) == 1
        assert int(pw.KIND) == 42
        assert int(pw.PAYLOAD) == 123456

        arr = np.array([w, PackedWord.KIND.pack(7) | PackedWord.PAYLOAD.pack(99)], dtype=np.uint32)
        np.testing.assert_array_equal(PackedWord.KIND.extract_array(arr), np.array([42, 7], dtype=np.uint32))
        np.testing.assert_array_equal(PackedWord.PAYLOAD.extract_array(arr), np.array([123456, 99], dtype=np.uint32))

    def test_hashers_bloom_and_bytes_index(self) -> None:
        keys = np.array([1, 2, 3, 42, 999999], dtype=np.uint64)
        for hasher in (SplitMix64, Wang64, FNV1a64):
            vec = hasher.hash(keys)
            assert vec.dtype == np.uint64
            assert len(np.unique(vec)) == len(keys)
            assert int(vec[3]) == hasher.hash(42)

        bf = BloomFilter.from_hashes(keys, fpr=0.001)
        assert np.all(bf.contains(keys)) and (42 in bf)
        assert BloomFilter.from_bytes(bf.to_bytes()) == bf
        cbf = CountingBloomFilter.from_hashes(np.repeat(keys, 3), expected_items=64)
        assert np.all(cbf.counts(keys) >= 3)
        assert CountingBloomFilter.from_bytes(cbf.to_bytes()) == cbf

        idx = BytesIndex.build(np.array([b"K02847", b"K00975", b"K01710"], dtype="S"))
        assert idx.get(b"K00975") == 1
        assert idx.get(b"MISSING") == -1


class TestIntervalsAndArrow:
    def test_intervals_overlaps_merge_and_scheduling(self) -> None:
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
        assert len(merged) == 1
        assert merged[0] == Interval(0, 200, Strand.UNSTRANDED) or (merged[0].start == 0 and merged[0].end == 200)

        kept = a.select_non_overlapping(np.array([10.0, 5.0, 20.0, 25.0], dtype=np.float64))
        np.testing.assert_array_equal(kept, np.array([0, 3], dtype=np.int32))

    def test_soa_slicing_concat_and_arrow_stream_roundtrip(self) -> None:
        s1 = Seqs.from_parts([b"contig_1", b"contig_2"], [b"ACGTACGT", b"TTTTGGGGCCCC"])
        s2 = Seqs.from_parts([b"contig_3"], [b"ATATATAT"])
        cat = Seqs.concat([s1, s2])
        assert len(cat) == 3
        assert cat[1].seq.tobytes() == b"TTTTGGGGCCCC"

        sliced = cat[1:]
        reloaded = Seqs.from_arrow(sliced)
        assert len(reloaded) == 2
        assert reloaded[0].id == b"contig_2"
        assert reloaded[1].seq.tobytes() == b"ATATATAT"


class TestSparseSemiringsAndMetrics:
    def test_csr_semirings_and_dag_longest_path(self) -> None:
        a = CSRMatrix.from_coo(3, 3, [0, 0, 1, 2], [1, 2, 2, 0], [2.0, 9.0, 3.0, 4.0])
        x = np.array([1.0, 5.0, 2.0], dtype=np.float64)
        np.testing.assert_allclose(a @ x, np.array([28.0, 6.0, 4.0]))

        sp = MinPlus.spgemm(a, a)
        assert sp.has_entry(0, 2)
        dense_sp = sp.to_dense(fill_value=np.inf)
        assert dense_sp[0, 2] == 5.0

        cap = MaxMin.spmv(a, np.array([10.0, 4.0, 7.0]))
        np.testing.assert_allclose(cap, np.array([7.0, 3.0, 4.0]))

        dag = CSRMatrix.from_coo(4, 4, [0, 0, 1, 2], [1, 2, 3, 3], [1.0, 4.0, 6.0, 2.0])
        path, score = MaxPlus.dag_longest_path(dag, np.zeros(4, dtype=np.float64), 0, 3)
        assert np.isclose(score, 7.0)
        np.testing.assert_array_equal(path, np.array([0, 1, 3], dtype=np.int32))

    def test_csr_matrix_general_primitives(self) -> None:
        dense = np.array([[2.0, 0.0, 4.0], [0.0, 3.0, 1.0], [5.0, 0.0, 0.0]], dtype=np.float64)
        m = CSRMatrix.from_dense(dense)
        np.testing.assert_allclose(m.to_dense(), dense)
        np.testing.assert_allclose(m.transpose().to_dense(), dense.T)
        np.testing.assert_allclose(m.T.to_dense(), dense.T)
        np.testing.assert_allclose(m.row_sums(), np.array([6.0, 4.0, 5.0]))
        np.testing.assert_allclose(m.row_maxs(), np.array([4.0, 3.0, 5.0]))
        np.testing.assert_allclose(m.diagonal(), np.array([2.0, 3.0, 0.0]))
        np.testing.assert_allclose(m.with_diagonal([9.0, 8.0, 7.0]).diagonal(), np.array([9.0, 8.0, 7.0]))
        np.testing.assert_allclose(m.normalize_rows().row_sums(), np.ones(3))
        np.testing.assert_allclose(CSRMatrix.eye(3, value=2.5).diagonal(), np.full(3, 2.5))
        coarse = m.coarsen(np.array([0, 0, 1], dtype=np.int32), n_groups=2)
        assert coarse.shape == (2, 2) and np.isclose(coarse.to_dense()[0, 1], 5.0)

    def test_prng_clusters_and_metrics(self) -> None:
        st = PRNG.seed_u64(12345)
        arr1 = np.arange(16, dtype=np.int32)
        arr2 = np.arange(16, dtype=np.int32)
        PRNG.shuffle_i32(arr1, st)
        PRNG.shuffle_i32(arr2, st)
        np.testing.assert_array_equal(arr1, arr2)

        cl = Clusters.from_labels(np.array([10, 20, 10, 30, 20], dtype=np.int32))
        assert len(cl) == 3
        assert cl.n_nodes == 5

        comp, k = Metrics.compact_labels(np.array([100, -5, 100, 999], dtype=np.int32))
        assert k == 3 and comp[0] == comp[2]

        gram = np.array([[4.0, 2.0], [2.0, 9.0]], dtype=np.float64)
        norm_g = Metrics.normalize_symmetric_gram(gram)
        np.testing.assert_allclose(np.diag(norm_g), [1.0, 1.0])
        cross_g = Metrics.normalize_cross_gram(gram, np.array([4.0, 9.0]), np.array([4.0, 9.0]))
        np.testing.assert_allclose(cross_g, norm_g)
        hilb = Metrics.gram_to_hilbert_distance(gram, np.array([4.0, 9.0]), np.array([4.0, 9.0]))
        np.testing.assert_allclose(np.diag(hilb), [0.0, 0.0], atol=1e-12)

        pts = np.array([[0.0, 1.0], [2.0, 4.0]], dtype=np.float64)
        np.testing.assert_allclose(Metrics.l1_distance_symmetric(pts), [[0.0, 5.0], [5.0, 0.0]])
        np.testing.assert_allclose(Metrics.l1_distance_cross(pts[:1], pts[1:]), [[5.0]])
        assert (
            Metrics.sorted_multiset_dot(np.array([1, 1, 3], dtype=np.uint64), np.array([1, 3, 3], dtype=np.uint64))
            == 4.0
        )
        np.testing.assert_allclose(
            Metrics.exact_rank_1d(np.array([30.0, 10.0, 10.0], dtype=np.float64)), [3.0, 1.5, 1.5]
        )

        llr, _ = Metrics.binomial_llr([18.0, 1.0], [20.0, 20.0], [0.01, 0.01])
        assert llr[0] > llr[1]
        wz = Metrics.welch_zscore([10.0], [1.0], [30.0], [2.0], [1.0], [30.0])
        assert wz[0] > 7.5

        pv, _ = Metrics.fisher_exact_2x2([20, 10], [2, 10], [2, 10], [20, 10])
        assert pv[0] < 1e-4 and pv[1] > 0.5
        p2d = np.array([[0.001, 0.02, 0.5], [0.2, 0.01, 0.04]], dtype=np.float64)
        adj2d = Metrics.false_discovery_control(p2d, axis=1)
        assert adj2d.shape == (2, 3)
        np.testing.assert_allclose(adj2d[0], Metrics.false_discovery_control(p2d[0]))
        assert np.isclose(Metrics.spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        assert np.isclose(Metrics.kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
