r"""Unit tests for `baclib.math.decomposition` (`Deconvolver`, `DeconvolutionResult`)."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from baclib.coloring import EquivalenceClasses
from baclib.math.decomposition import DeconvolutionResult, Deconvolver
from baclib.math.sparse import CSRMatrix


class TestDeconvolver:
    def test_em_exposures_shared_segment_and_equivalence_classes(self) -> None:
        # 6 targets: KL1 (25 kb), KL2 (20 kb), O1 (10 kb), wbbY (1 kb), OCL1 (15 kb, absent), decoy (5 kb).
        # KL1, KL2, O1, OCL1 share a 1 kb conserved rmlA segment -> 1000 * (0.07 + 0.03 + 0.10 + 0.0) = 200 reads.
        design = CSRMatrix.from_dense(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ]
        )
        counts = np.array([1680.0, 570.0, 900.0, 200.0, 30.0, 1000.0])
        lengths = np.array([25_000.0, 20_000.0, 10_000.0, 1_000.0, 15_000.0, 5_000.0])

        deconv = Deconvolver(solver="em", bic_prune=True)
        res = deconv(design, counts, exposures=lengths)
        assert isinstance(res, DeconvolutionResult)
        assert res.n_active == 5 and res.iters >= 1
        assert res.rates[4] == 0.0 and res.proportions[4] == 0.0
        assert np.allclose(res.rates, [0.07, 0.03, 0.10, 0.03, 0.0, 0.20], atol=1e-4)
        assert np.allclose(res.assigned_counts, [1750.0, 600.0, 1000.0, 30.0, 0.0, 1000.0], atol=1e-2)
        assert np.allclose(res.unique_counts, [1680.0, 570.0, 900.0, 30.0, 0.0, 1000.0])
        assert np.allclose(res.exclusive_counts, res.unique_counts)
        assert np.isclose(res.proportions.sum(), 1.0, atol=1e-9)

        # EquivalenceClasses.deconvolve delegates identically to Deconvolver
        ec = EquivalenceClasses.from_csr(design).replace(counts=counts)
        assert ec.deconvolve(deconv, exposures=lengths) == res

        # Group/scheme aggregation via a sparse target-to-scheme incidence matrix
        g_mat = CSRMatrix.from_coo(6, 4, [0, 1, 2, 3, 4], [0, 0, 1, 2, 3], np.ones(5))
        scheme_rates = g_mat.T @ res.rates
        assert np.allclose(scheme_rates, [0.10, 0.10, 0.03, 0.0], atol=1e-4)
        parent = g_mat @ scheme_rates
        within_scheme = np.divide(res.rates, parent, out=np.zeros_like(res.rates), where=parent > 0.0)
        assert np.allclose(within_scheme, [0.7, 0.3, 1.0, 1.0, 0.0, 0.0], atol=1e-4)

    def test_bipartite_bic_min_llr_min_weight_and_vb_solver(self) -> None:
        # Block 0 (cols 0, 1, 2): 100,000 counts on cols 0 & 1 plus phantom mosaic col 2.
        # Block 1 (cols 3, 4, 5): 200 counts where col 5 is a real minor sub-component (delta_ll ~ 9.1 > 0.5*ln(200)).
        design = CSRMatrix.from_dense(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ]
        )
        counts = np.array([24_980.0, 25_020.0, 25_020.0, 24_980.0, 35.0, 65.0, 65.0, 35.0])
        res_bic = Deconvolver(solver="em", bic_prune=True)(design, counts)
        assert res_bic.rates[2] == 0.0 and res_bic.rates[5] > 0.0 and res_bic.n_active == 5

        # Explicit min_weight prunes tiny non-essential mosaic col 2 on Block 0
        block0 = design.to_dense()[:4, :3]
        res_mw = Deconvolver(solver="em", min_weight=0.05)(block0, counts[:4])
        assert res_mw.n_active == 2 and res_mw.rates[2] == 0.0
        assert np.allclose(res_mw.proportions[:2], [0.5, 0.5], atol=1e-3)

        # Explicit min_llr threshold retains vs prunes Block 1 minor component
        block1 = design.to_dense()[4:, 3:]
        res_low_llr = Deconvolver(solver="em", min_llr=1.0)(block1, counts[4:])
        res_hi_llr = Deconvolver(solver="em", min_llr=20.0)(block1, counts[4:])
        assert res_low_llr.n_active == 3 and res_low_llr.rates[2] > 0.0
        assert res_hi_llr.n_active == 2 and res_hi_llr.rates[2] == 0.0

        # Sparse Variational Bayes (solver="vb", prior=0.01) collapses phantom mosaic without BIC refits
        res_vb = Deconvolver(solver="vb", prior=0.01)(block0, counts[:4])
        assert res_vb.proportions[2] < 0.02
        assert np.allclose(res_vb.proportions[:2], [0.5, 0.5], atol=0.02)
        assert np.allclose(res_vb.concentrations, 0.01 + res_vb.assigned_counts, atol=1e-6)
        assert res_vb.log_likelihood < 0.0

    def test_serialization_empty_and_validation(self, tmp_path: Path) -> None:
        design = CSRMatrix.from_dense([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        lengths = np.array([20_000.0, 10_000.0, 2_000.0])
        counts = np.array([1900.0, 200.0, 900.0, 200.0])

        cfg = Deconvolver(solver="em", prior=1.2, max_iter=150, tol=1e-6, min_weight=0.01, min_llr=1.5, bic_prune=True)
        rt_bytes = Deconvolver.from_bytes(cfg.to_bytes())
        assert rt_bytes == cfg and rt_bytes(design, counts, exposures=lengths) == cfg(design, counts, exposures=lengths)

        bacz_path = tmp_path / "deconvolver.bacz"
        cfg.save(bacz_path)
        assert Deconvolver.load(bacz_path) == cfg

        # Empty and zero-count edge cases
        res_empty_rows = Deconvolver()(CSRMatrix.empty(0, 3), [])
        assert res_empty_rows.n_active == 0 and np.all(res_empty_rows.rates == 0.0)
        res_empty_cols = Deconvolver()(CSRMatrix.empty(2, 0), [1.0, 2.0])
        assert res_empty_cols.n_active == 0 and len(res_empty_cols.rates) == 0
        res_zeros = Deconvolver()(design, np.zeros(4, dtype=np.float64), exposures=lengths)
        assert res_zeros.n_active == 0 and np.all(res_zeros.proportions == 0.0)
        res_1d = Deconvolver()(np.array([1.0, 1.0]), np.array([10.0]))
        assert np.allclose(res_1d.proportions, [0.5, 0.5], atol=1e-6)

        # Parameter and input validation
        with pytest.raises(ValueError, match="Unsupported deconvolution solver"):
            Deconvolver(solver=cast(Any, "invalid"))
        with pytest.raises(ValueError, match="prior"):
            Deconvolver(prior=0.0)
        with pytest.raises(ValueError, match="max_iter"):
            Deconvolver(max_iter=0)
        with pytest.raises(ValueError, match="tol"):
            Deconvolver(tol=-1e-6)
        with pytest.raises(ValueError, match="min_weight"):
            Deconvolver(min_weight=-0.1)
        with pytest.raises(ValueError, match="min_llr"):
            Deconvolver(min_llr=-1.0)
        with pytest.raises(ValueError, match="non-negative"):
            Deconvolver()(np.array([[-1.0, 1.0]]), np.array([5.0]))
        with pytest.raises(ValueError, match="1D or 2D"):
            Deconvolver()(np.ones((1, 1, 1)), np.array([5.0]))
        with pytest.raises(ValueError, match="counts length"):
            Deconvolver()(design, [1.0, 2.0])
        with pytest.raises(ValueError, match="exposures length"):
            Deconvolver()(design, counts, exposures=[1.0, 2.0])
        with pytest.raises(ValueError, match="strictly positive"):
            Deconvolver()(design, counts, exposures=[-1.0, 1.0, 1.0])
