r"""Tests for fused masked/pruned `Semiring.spgemm`, `CSRMatrix` algebra, `bmat`, and similarity normalization."""

from typing import Any

import numpy as np
import pytest

from baclib.math.sparse import CSRMatrix, MaxMin, MaxPlus, MinPlus, PlusTimes, Semiring


def _dense_semiring_mm(a: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    if mode == "min_plus":
        return np.min(a[:, :, None] + b[None, :, :], axis=1)
    pair = a[:, :, None] + b[None, :, :] if mode == "max_plus" else np.minimum(a[:, :, None], b[None, :, :])
    return np.max(pair, axis=1)


class TestMaskedPrunedSpGEMM:
    def test_plustimes_masked_dot_and_gustavson_regimes(self) -> None:
        rng = np.random.default_rng(7)
        a_d, b_d = rng.uniform(0.5, 2.0, size=(12, 20)), rng.uniform(0.5, 2.0, size=(20, 12))
        a, b = CSRMatrix.from_dense(a_d), CSRMatrix.from_dense(b_d)
        full = a @ b

        m_sparse_d = np.zeros((12, 12), dtype=np.float64)
        for i in range(12):
            m_sparse_d[i, (i + 1) % 12] = m_sparse_d[i, (i + 3) % 12] = 1.0
        mask_sparse = CSRMatrix.from_dense(m_sparse_d)

        res_sparse = PlusTimes.spgemm(a, b, mask=mask_sparse)
        np.testing.assert_allclose(res_sparse.to_dense(), full.to_dense() * (m_sparse_d != 0.0), rtol=1e-12, atol=1e-12)

        m_dense_d = (rng.random((12, 12)) < 0.85).astype(np.float64)
        res_dense = PlusTimes.spgemm(a, b, mask=CSRMatrix.from_dense(m_dense_d))
        np.testing.assert_allclose(res_dense.to_dense(), full.to_dense() * (m_dense_d != 0.0), rtol=1e-12, atol=1e-12)

        res_comp = PlusTimes.spgemm(a, b, mask=mask_sparse, complement_mask=True)
        np.testing.assert_allclose(res_comp.to_dense(), full.to_dense() * (m_sparse_d == 0.0), rtol=1e-12, atol=1e-12)

    def test_plustimes_fused_pruning_matches_prune(self) -> None:
        rng = np.random.default_rng(19)
        a_d = rng.uniform(0.0, 3.0, size=(80, 30)) * (rng.random((80, 30)) < 0.35)
        b_d = rng.uniform(0.0, 3.0, size=(30, 80)) * (rng.random((30, 80)) < 0.35)
        a, b = CSRMatrix.from_dense(a_d), CSRMatrix.from_dense(b_d)

        fused = PlusTimes.spgemm(a, b, threshold=1.5, max_keep=5, drop_diagonal=True)
        assert fused == (a @ b).prune(threshold=1.5, max_keep=5, drop_diagonal=True)
        assert np.all(fused.diagonal() == 0.0) and int(np.max(np.diff(fused.indptr))) <= 5

    @pytest.mark.parametrize(("semiring", "mode"), [(MinPlus, "min_plus"), (MaxPlus, "max_plus"), (MaxMin, "max_min")])
    def test_tropical_semirings_masked_and_zero_weight_preserved(self, semiring: type[Semiring], mode: str) -> None:
        a = CSRMatrix.from_coo(3, 3, [0, 0, 1, 2], [0, 1, 2, 1], [0.0, 2.0, 1.0, 3.0])
        b = CSRMatrix.from_coo(3, 3, [0, 1, 2, 1], [0, 2, 0, 1], [0.0, 4.0, 2.0, 1.0])
        mask = CSRMatrix.from_coo(3, 3, [0, 0, 1, 2], [0, 2, 0, 1], [1.0, 1.0, 1.0, 1.0])

        full_ref = _dense_semiring_mm(a.to_dense(fill_value=semiring.ZERO), b.to_dense(fill_value=semiring.ZERO), mode)
        masked = semiring.spgemm(a, b, mask=mask)
        m_bool = mask.to_dense() != 0.0
        np.testing.assert_allclose(masked.to_dense(fill_value=semiring.ZERO), np.where(m_bool, full_ref, semiring.ZERO))
        if mode in ("min_plus", "max_plus"):
            row0_cols = masked.indices[masked.indptr[0] : masked.indptr[1]]
            assert 0 in row0_cols and masked.values[masked.indptr[0]] == 0.0

        comp = semiring.spgemm(a, b, mask=mask, complement_mask=True, drop_diagonal=True)
        exp_comp = np.where(~m_bool, full_ref, semiring.ZERO)
        np.fill_diagonal(exp_comp, semiring.ZERO)
        np.testing.assert_allclose(comp.to_dense(fill_value=semiring.ZERO), exp_comp)

    def test_tropical_spmv_init_accumulates_without_mutating_init(self) -> None:
        # Row 0: (1, 2.0), (2, 9.0); Row 1: (2, 3.0); Row 2: empty
        a = CSRMatrix.from_coo(3, 3, [0, 0, 1], [1, 2, 2], [2.0, 9.0, 3.0])
        x = np.array([10.0, 4.0, 7.0], dtype=np.float64)

        # MinPlus: raw A (+) x = [min(6, 16), 10, inf] = [6, 10, inf]
        y0_min = np.array([5.0, 12.0, 8.5], dtype=np.float64)
        y0_min_orig = y0_min.copy()
        res_min = MinPlus.spmv(a, x, init=y0_min)
        np.testing.assert_allclose(res_min, np.array([5.0, 10.0, 8.5]))
        np.testing.assert_array_equal(y0_min, y0_min_orig)

        # MaxMin: raw A (max-min) x = [max(min(2,4), min(9,7)), min(3,7), -inf] = [7, 3, -inf]
        y0_mm = np.array([4.0, 6.0, 1.5], dtype=np.float64)
        y0_mm_orig = y0_mm.copy()
        res_mm = MaxMin.spmv(a, x, init=y0_mm)
        np.testing.assert_allclose(res_mm, np.array([7.0, 6.0, 1.5]))
        np.testing.assert_array_equal(y0_mm, y0_mm_orig)

        assert MaxMin._SEMIRING_ID == 3

    def test_csr_matrix_indptr_zero_validation(self) -> None:
        with pytest.raises(ValueError, match=r"indptr\[0\]"):
            CSRMatrix(
                n_rows=2,
                n_cols=2,
                indptr=np.array([1, 1, 1], dtype=np.int32),
                indices=np.array([0], dtype=np.int32),
                values=np.array([1.0], dtype=np.float64),
            )
        with pytest.raises(ValueError, match="must match indptr"):
            CSRMatrix(
                n_rows=2,
                n_cols=2,
                indptr=np.array([0, 1, 2], dtype=np.int32),
                indices=np.array([0], dtype=np.int32),
                values=np.array([1.0], dtype=np.float64),
            )


class TestCSRAlgebraAndSimilarity:
    def test_elementwise_bmat_scale_and_shortest_paths(self) -> None:
        a = CSRMatrix.from_coo(3, 4, [0, 0, 1, 2], [0, 2, 1, 3], [2.0, -3.0, 4.0, 5.0])
        b = CSRMatrix.from_coo(3, 4, [0, 0, 1, 2], [1, 2, 1, 3], [1.0, 3.0, -4.0, 2.0])

        ab = a + b
        np.testing.assert_allclose(ab.to_dense(), a.to_dense() + b.to_dense())
        assert ab.nnz == 3 and 2 not in ab.indices[ab.indptr[0] : ab.indptr[1]]
        assert 1 not in ab.indices[ab.indptr[1] : ab.indptr[2]]
        assert (a - a).nnz == 0 and (a - a).shape == a.shape
        np.testing.assert_allclose((a - b).to_dense(), a.to_dense() - b.to_dense())
        had = a * b
        np.testing.assert_allclose(had.to_dense(), a.to_dense() * b.to_dense())
        assert had.nnz == 3
        np.testing.assert_allclose((2.5 * a).to_dense(), 2.5 * a.to_dense())
        np.testing.assert_allclose((a * -2.0).to_dense(), -2.0 * a.to_dense())
        assert (a * 2.0) == (2.0 * a) and (1.0 * a) == a and (0.0 * a).nnz == 0

        s_mat = CSRMatrix.from_coo(3, 4, [0, 0, 1, 1, 2], [0, 2, 0, 2, 3], [2.0, 3.0, 5.0, 7.0, 11.0])
        scaled = s_mat.scale(row_scales=[2.0, 0.0, 3.0], col_scales=[0.5, 1.0, 10.0, 2.0])
        np.testing.assert_allclose(
            scaled.to_dense(), np.diag([2.0, 0.0, 3.0]) @ s_mat.to_dense() @ np.diag([0.5, 1.0, 10.0, 2.0])
        )
        assert scaled.nnz == 3

        # CSRMatrix.bmat with None zero blocks and shape validation
        ba, bb = CSRMatrix.eye(2, 2.0), CSRMatrix.from_dense([[0.0, 3.0], [4.0, 0.0]])
        blk = CSRMatrix.bmat([[ba, None], [None, bb]])
        assert np.allclose(
            blk.to_dense(), np.block([[ba.to_dense(), np.zeros((2, 2))], [np.zeros((2, 2)), bb.to_dense()]])
        )
        with pytest.raises(ValueError):
            CSRMatrix.bmat([[ba, CSRMatrix.eye(3)]])
        with pytest.raises(ValueError):
            CSRMatrix.bmat([[None, None]])

        sp_mat = CSRMatrix.from_coo(4, 4, [0, 0, 1, 2], [1, 2, 2, 3], [1.0, 5.0, 2.0, 1.0])
        assert sp_mat.shortest_paths(0, weighted=True)[0].tolist() == [0.0, 1.0, 3.0, 4.0]
        assert sp_mat.shortest_paths(0, weighted=False)[0].tolist() == [0.0, 1.0, 1.0, 2.0]

    @pytest.mark.parametrize(
        "metric", ["cosine", "jaccard", "dice", "min_containment", "max_containment", "asymmetric_containment"]
    )
    def test_normalize_similarity_all_metrics(self, metric: CSRMatrix.SimilarityMetric) -> None:
        p = CSRMatrix.from_dense([[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [0, 1, 1, 1, 1, 0], [0, 0, 0, 0, 1, 1]])
        sw = p.scale(col_scales=np.sqrt(np.array([2.0, 1.0, 3.0, 1.0, 2.0, 4.0])))
        gram = sw @ sw.T
        normed = gram.normalize_similarity(metric=metric, drop_diagonal=True)

        g_d = gram.to_dense()
        ri, cj = np.diag(g_d)[:, None], np.diag(g_d)[None, :]
        denom = {
            "cosine": np.sqrt(ri * cj),
            "jaccard": ri + cj - g_d,
            "dice": 0.5 * (ri + cj),
            "min_containment": np.maximum(ri, cj),
            "max_containment": np.minimum(ri, cj),
            "asymmetric_containment": ri,
        }[metric]
        active = (g_d != 0.0) & ~np.eye(4, dtype=bool)
        expected = np.divide(g_d, denom, out=np.zeros_like(g_d), where=active & (denom != 0.0))
        np.testing.assert_allclose(normed.to_dense(), expected, rtol=1e-12, atol=1e-12)

        pruned = gram.normalize_similarity(metric=metric, threshold=0.3, max_keep=1, drop_diagonal=True)
        assert pruned == normed.prune(threshold=0.3, max_keep=1, drop_diagonal=True)

        for bad in ("COSINE", "containment", 0):
            bad_metric: Any = bad
            with pytest.raises(ValueError):
                gram.normalize_similarity(metric=bad_metric)
