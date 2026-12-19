r"""Tests for fused masked/pruned `Semiring.spgemm`, `CSRMatrix` similarity normalization, scaling, row overlaps, and elementwise operators."""

from typing import Any

import numpy as np
import pytest

from baclib.math.sparse import CSRMatrix, MaxMin, MaxPlus, MinPlus, PlusTimes, Semiring


def _dense_semiring_mm(a: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    m, k = a.shape
    _, n = b.shape
    zero = 0.0 if mode == "plus_times" else (np.inf if mode == "min_plus" else -np.inf)
    out = np.full((m, n), zero, dtype=np.float64)
    for i in range(m):
        for j in range(n):
            acc = zero
            hit = False
            for t in range(k):
                va, vb = a[i, t], b[t, j]
                if va == zero or vb == zero:
                    continue
                if mode == "plus_times":
                    prod = va * vb
                    acc = (acc + prod) if hit else prod
                elif mode == "min_plus":
                    prod = va + vb
                    acc = min(acc, prod) if hit else prod
                elif mode == "max_plus":
                    prod = va + vb
                    acc = max(acc, prod) if hit else prod
                else:
                    prod = min(va, vb)
                    acc = max(acc, prod) if hit else prod
                hit = True
            out[i, j] = acc
    return out


class TestMaskedPrunedSpGEMM:
    def test_plustimes_masked_dot_and_gustavson_regimes(self) -> None:
        rng = np.random.default_rng(7)
        # Dense product with sparse mask triggers sparse-mask dot-product path.
        a_d = rng.uniform(0.5, 2.0, size=(12, 20))
        b_d = rng.uniform(0.5, 2.0, size=(20, 12))
        a = CSRMatrix.from_dense(a_d)
        b = CSRMatrix.from_dense(b_d)
        full = a @ b

        m_sparse_d = np.zeros((12, 12), dtype=np.float64)
        for i in range(12):
            m_sparse_d[i, (i + 1) % 12] = 1.0
            m_sparse_d[i, (i + 3) % 12] = 1.0
        mask_sparse = CSRMatrix.from_dense(m_sparse_d)

        res_sparse = PlusTimes.spgemm(a, b, mask=mask_sparse)
        expected_sparse = full.to_dense() * (m_sparse_d != 0.0)
        np.testing.assert_allclose(res_sparse.to_dense(), expected_sparse, rtol=1e-12, atol=1e-12)

        # Dense mask triggers masked-Gustavson path.
        m_dense_d = (rng.random((12, 12)) < 0.85).astype(np.float64)
        mask_dense = CSRMatrix.from_dense(m_dense_d)
        res_dense = PlusTimes.spgemm(a, b, mask=mask_dense)
        np.testing.assert_allclose(res_dense.to_dense(), full.to_dense() * (m_dense_d != 0.0), rtol=1e-12, atol=1e-12)

        # Complement mask keeps entries outside mask.
        res_comp = PlusTimes.spgemm(a, b, mask=mask_sparse, complement_mask=True)
        np.testing.assert_allclose(res_comp.to_dense(), full.to_dense() * (m_sparse_d == 0.0), rtol=1e-12, atol=1e-12)

    def test_plustimes_fused_pruning_matches_prune(self) -> None:
        rng = np.random.default_rng(19)
        a_d = rng.uniform(0.0, 3.0, size=(80, 30)) * (rng.random((80, 30)) < 0.35)
        b_d = rng.uniform(0.0, 3.0, size=(30, 80)) * (rng.random((30, 80)) < 0.35)
        a, b = CSRMatrix.from_dense(a_d), CSRMatrix.from_dense(b_d)

        fused = PlusTimes.spgemm(a, b, threshold=1.5, max_keep=5, drop_diagonal=True)
        ref = (a @ b).prune(threshold=1.5, max_keep=5, drop_diagonal=True)
        assert fused == ref
        assert np.all(fused.diagonal() == 0.0)
        assert int(np.max(np.diff(fused.indptr))) <= 5

    @pytest.mark.parametrize(
        ("semiring", "mode"),
        [
            (MinPlus, "min_plus"),
            (MaxPlus, "max_plus"),
            (MaxMin, "max_min"),
        ],
    )
    def test_tropical_semirings_masked_and_zero_weight_preserved(self, semiring: type[Semiring], mode: str) -> None:
        # Include exact 0.0 path length on MinPlus / MaxPlus so zero values are NOT pruned when threshold=0.0.
        a = CSRMatrix.from_coo(3, 3, [0, 0, 1, 2], [0, 1, 2, 1], [0.0, 2.0, 1.0, 3.0])
        b = CSRMatrix.from_coo(3, 3, [0, 1, 2, 1], [0, 2, 0, 1], [0.0, 4.0, 2.0, 1.0])
        mask = CSRMatrix.from_coo(3, 3, [0, 0, 1, 2], [0, 2, 0, 1], [1.0, 1.0, 1.0, 1.0])

        a_d = a.to_dense(fill_value=semiring.ZERO)
        b_d = b.to_dense(fill_value=semiring.ZERO)
        full_ref = _dense_semiring_mm(a_d, b_d, mode)

        masked = semiring.spgemm(a, b, mask=mask)
        m_bool = mask.to_dense() != 0.0
        exp_masked = np.where(m_bool, full_ref, semiring.ZERO)
        np.testing.assert_allclose(masked.to_dense(fill_value=semiring.ZERO), exp_masked)
        if mode in ("min_plus", "max_plus"):
            assert masked.has_entry(0, 0)

        comp = semiring.spgemm(a, b, mask=mask, complement_mask=True, drop_diagonal=True)
        exp_comp = np.where(~m_bool, full_ref, semiring.ZERO)
        np.fill_diagonal(exp_comp, semiring.ZERO)
        np.testing.assert_allclose(comp.to_dense(fill_value=semiring.ZERO), exp_comp)


class TestCSRAlgebraAndSimilarity:
    def test_elementwise_add_sub_hadamard_and_scalar(self) -> None:
        a = CSRMatrix.from_coo(3, 4, [0, 0, 1, 2], [0, 2, 1, 3], [2.0, -3.0, 4.0, 5.0])
        b = CSRMatrix.from_coo(3, 4, [0, 0, 1, 2], [1, 2, 1, 3], [1.0, 3.0, -4.0, 2.0])

        np.testing.assert_allclose((a + b).to_dense(), a.to_dense() + b.to_dense())
        assert not (a + b).has_entry(0, 2)
        assert not (a + b).has_entry(1, 1)

        diff = a - a
        assert diff.nnz == 0 and diff.shape == a.shape
        np.testing.assert_allclose((a - b).to_dense(), a.to_dense() - b.to_dense())

        had = a * b
        np.testing.assert_allclose(had.to_dense(), a.to_dense() * b.to_dense())
        assert had.nnz == 3

        np.testing.assert_allclose((2.5 * a).to_dense(), 2.5 * a.to_dense())
        np.testing.assert_allclose((a * -2.0).to_dense(), -2.0 * a.to_dense())
        assert (0.0 * a).nnz == 0

    def test_scale_and_row_pair_overlaps(self) -> None:
        a = CSRMatrix.from_coo(3, 4, [0, 0, 1, 1, 2], [0, 2, 0, 2, 3], [2.0, 3.0, 5.0, 7.0, 11.0])
        scaled = a.scale(row_scales=[2.0, 0.0, 3.0], col_scales=[0.5, 1.0, 10.0, 2.0])
        exp = np.diag([2.0, 0.0, 3.0]) @ a.to_dense() @ np.diag([0.5, 1.0, 10.0, 2.0])
        np.testing.assert_allclose(scaled.to_dense(), exp)
        assert scaled.nnz == 3

        ov_unw = a.row_pair_overlaps([0, 0, 1], [1, 2, 1], weighted=False)
        np.testing.assert_allclose(ov_unw, [2.0, 0.0, 2.0])
        ov_w = a.row_pair_overlaps([0, 0, 1], [1, 2, 1], weighted=True)
        np.testing.assert_allclose(ov_w, [2.0 * 5.0 + 3.0 * 7.0, 0.0, 25.0 + 49.0])

    @pytest.mark.parametrize(
        "metric",
        [
            "cosine",
            "jaccard",
            "dice",
            "min_containment",
            "max_containment",
            "asymmetric_containment",
        ],
    )
    def test_normalize_similarity_all_metrics(self, metric: CSRMatrix.SimilarityMetric) -> None:
        # Incidence matrix P (4 plasmids x 6 orthogroups), weighted Gram S = P @ W @ P.T
        p = CSRMatrix.from_dense(
            [
                [1, 1, 1, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [0, 1, 1, 1, 1, 0],
                [0, 0, 0, 0, 1, 1],
            ]
        )
        w = np.array([2.0, 1.0, 3.0, 1.0, 2.0, 4.0])
        gram = p.scale(col_scales=np.sqrt(w)) @ p.scale(col_scales=np.sqrt(w)).T
        normed = gram.normalize_similarity(metric=metric, drop_diagonal=True)

        g_d = gram.to_dense()
        diag = np.diag(g_d)
        expected = np.zeros_like(g_d)
        for i in range(4):
            for j in range(4):
                if i == j or g_d[i, j] == 0.0:
                    continue
                s, ri, cj = g_d[i, j], diag[i], diag[j]
                if metric == "cosine":
                    expected[i, j] = s / np.sqrt(ri * cj)
                elif metric == "jaccard":
                    expected[i, j] = s / (ri + cj - s)
                elif metric == "dice":
                    expected[i, j] = 2.0 * s / (ri + cj)
                elif metric == "min_containment":
                    expected[i, j] = s / max(ri, cj)
                elif metric == "max_containment":
                    expected[i, j] = s / min(ri, cj)
                else:
                    expected[i, j] = s / ri
        np.testing.assert_allclose(normed.to_dense(), expected, rtol=1e-12, atol=1e-12)

        pruned = gram.normalize_similarity(metric=metric, threshold=0.3, max_keep=1, drop_diagonal=True)
        assert pruned == normed.prune(threshold=0.3, max_keep=1, drop_diagonal=True)

        for bad in ("COSINE", "containment", 0):
            bad_metric: Any = bad
            with pytest.raises(ValueError):
                gram.normalize_similarity(metric=bad_metric)
