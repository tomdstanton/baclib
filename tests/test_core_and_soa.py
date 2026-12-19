r"""Core `Struct` C-ABI bridge, `View`, `Batch`, `RaggedBatch`, `Arrow`, `BitPacked`, `Intervals`, `CSRMatrix`, and `Metrics` tests."""

from dataclasses import FrozenInstanceError, field

import numpy as np
import pytest

from baclib.bitfield import BitField, BitPacked
from baclib.hashing import BloomFilter, BytesIndex, CountingBloomFilter, FNV1a64, SplitMix64, Wang64
from baclib.interval import Interval, Intervals, Strand
from baclib.math.clustering import Clusters
from baclib.math.functions import Metrics
from baclib.math.sparse import CSRMatrix, MaxMin, MaxPlus, MinPlus
from baclib.seq.models import Seqs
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
        # Strided non-contiguous & big-endian inputs are normalized to C-contiguous native-endian & locked read-only
        base = np.arange(8, dtype=">f8")
        strided = base[::2]
        assert not strided.flags.c_contiguous
        s = SampleKernelStruct(weights=strided, tags=np.array([b"a", b"b", b"c", b"d"]))
        assert s.weights.flags.c_contiguous
        assert s.weights.dtype == np.dtype(np.float64)
        assert not s.weights.flags.writeable
        assert s.tags.flags.c_contiguous and not s.tags.flags.writeable
        assert s.derived.dtype == np.dtype(np.int32)
        assert s.derived.flags.c_contiguous and not s.derived.flags.writeable
        np.testing.assert_array_equal(s.derived, np.array([3, 2, 1, 0], dtype=np.int32))

        with pytest.raises(FrozenInstanceError):
            s.scale = 2.0  # ty: ignore[invalid-assignment]
        with pytest.raises(ValueError):
            s.weights[0] = 99.0

        # Already C-contiguous native-endian arrays are adopted zero-copy without reallocation
        exact_i32 = np.array([10, 20, 30], dtype=np.int32)
        ptr_before = exact_i32.__array_interface__["data"][0]
        iv = Intervals(
            starts=exact_i32, ends=np.array([15, 25, 35], dtype=np.int32), strands=np.zeros(3, dtype=np.int8)
        )
        assert iv.starts.__array_interface__["data"][0] == ptr_before
        assert not iv.starts.flags.writeable

        # `View` is a standalone sibling cursor, NOT a `Struct`
        cursor = iv[0]
        assert isinstance(cursor, View)
        assert not isinstance(cursor, Struct)
        assert isinstance(iv, Struct)

    def test_struct_class_keywords_and_from_native(self) -> None:
        a = IdentityOnlyStruct(values=np.array([1, 2], dtype=np.int32))
        b = IdentityOnlyStruct(values=np.array([1, 2], dtype=np.int32))
        assert a != b and a == a

        c = CustomInitStruct(4)
        assert not c.coords.flags.writeable
        np.testing.assert_array_equal(c.coords, np.array([0, 1, 2, 3], dtype=np.int32))

        native_iv = Intervals._from_native(
            starts=Types.EMPTY_I32,
            ends=Types.EMPTY_I32,
            strands=Types.EMPTY_I8,
        )
        assert len(native_iv) == 0 and native_iv == Intervals.empty()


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
        assert SplitMix64.seed_u64(0) != 0 and SplitMix64.seed_u64(42) == SplitMix64.seed_u64(42)
        keys = np.array([1, 2, 3, 42, 999999], dtype=np.uint64)
        for hasher in (SplitMix64, Wang64, FNV1a64):
            vec = hasher.hash(keys)
            assert vec.dtype == np.uint64
            assert len(np.unique(vec)) == len(keys)
            assert int(vec[3]) == hasher.hash(42)

        assert not callable(SplitMix64())
        bf = BloomFilter.from_hashes(keys, fpr=0.001)
        assert np.all(bf(keys)) and bf(int(keys[3])) is True and (42 in bf) and not hasattr(bf, "contains")
        assert BloomFilter.from_bytes(bf.to_bytes()) == bf
        cbf = CountingBloomFilter.from_hashes(np.repeat(keys, 3), expected_items=64)
        assert np.all(cbf(keys) >= 3) and cbf(int(keys[0])) >= 3 and not hasattr(cbf, "counts")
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
        assert merged[0] == Interval(0, 200, Strand.UNSTRANDED)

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

    def test_clusters_and_statistical_metrics(self) -> None:
        cl = Clusters.from_labels(np.array([10, 20, 10, 30, 20], dtype=np.int32))
        assert len(cl) == 3 and cl.n_nodes == 5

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
