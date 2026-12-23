r"""Unit tests for `baclib.math.decomposition` (`LatentDirichletAllocation`, `DirichletModel`, `DeconvolutionResult`)."""

from pathlib import Path

import numpy as np
import pytest

from baclib.coloring import ColorSets
from baclib.math.decomposition import DeconvolutionResult, DirichletModel, LatentDirichletAllocation
from baclib.math.sparse import CSRMatrix
from baclib.seq.align.mapper import MapIndexer
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs


def _best_topic_cosine(true_beta: np.ndarray, est_beta: np.ndarray) -> float:
    r"""Greedy max-cosine match across topic permutations."""
    k = true_beta.shape[0]
    t_norm = true_beta / np.maximum(np.linalg.norm(true_beta, axis=1, keepdims=True), 1e-12)
    e_norm = est_beta / np.maximum(np.linalg.norm(est_beta, axis=1, keepdims=True), 1e-12)
    sim = t_norm @ e_norm.T
    used: set[int] = set()
    scores: list[float] = []
    for i in range(k):
        best_j = max((j for j in range(k) if j not in used), key=lambda j: float(sim[i, j]))
        used.add(best_j)
        scores.append(float(sim[i, best_j]))
    return min(scores)


def _synthetic_pangenome_corpus(n_samples: int = 180, seed: int = 42) -> tuple[CSRMatrix, np.ndarray]:
    r"""Sample `(n_samples, 30)` count matrix from 3 disjoint-enriched accessory gene modules."""
    rng = np.random.default_rng(seed)
    n_features = 30
    true_beta = np.full((3, n_features), 0.002, dtype=np.float64)
    true_beta[0, 0:10] = 0.096
    true_beta[1, 10:20] = 0.096
    true_beta[2, 20:30] = 0.096
    true_beta /= true_beta.sum(axis=1, keepdims=True)
    theta = rng.dirichlet(np.array([0.2, 0.2, 0.2]), size=n_samples)
    probs = theta @ true_beta
    counts = np.vstack([rng.multinomial(250, probs[i]).astype(np.float64) for i in range(n_samples)])
    return CSRMatrix.from_dense(counts), true_beta


class TestLatentDirichletAllocation:
    def test_batch_and_online_lda_recover_topics_and_bacz_roundtrip(self, tmp_path: Path) -> None:
        corpus, true_beta = _synthetic_pangenome_corpus(n_samples=180, seed=42)
        lda_batch = LatentDirichletAllocation(
            n_components=3,
            doc_topic_prior=0.2,
            topic_word_prior=0.2,
            learning_method="batch",
            max_iter=35,
            evaluate_every=5,
            seed=11,
        )
        model_b, props_b = lda_batch.fit_transform(corpus)
        assert isinstance(model_b, DirichletModel)
        assert not model_b.is_reference
        assert model_b.n_components == 3 and model_b.n_features == 30
        assert props_b.shape == (180, 3)
        assert np.allclose(props_b.sum(axis=1), 1.0, atol=1e-6)
        assert _best_topic_cosine(true_beta, model_b.topic_distributions()) > 0.98

        unnorm = model_b(corpus, normalize=False)
        assert np.all(unnorm >= model_b.doc_topic_prior - 1e-9)
        assert np.allclose(unnorm / unnorm.sum(axis=1, keepdims=True), props_b, atol=1e-6)

        # ELBO improves and perplexity drops relative to an untrained 1-step model
        model_early = LatentDirichletAllocation(n_components=3, max_iter=1, seed=11).fit(corpus)
        assert model_b.elbo(corpus) > model_early.elbo(corpus)
        assert 0.0 < model_b.perplexity(corpus) < model_early.perplexity(corpus)

        # .bacz save/load round-trip preserves exact inference outputs
        bacz_path = tmp_path / "pangenome_lda.bacz"
        model_b.save(bacz_path)
        reloaded = DirichletModel.load(bacz_path)
        assert reloaded == model_b
        assert np.allclose(reloaded(corpus), props_b, atol=1e-12)

        # Online mini-batch VB and out-of-core fit_stream match batch topic recovery
        lda_online = LatentDirichletAllocation(
            n_components=3,
            doc_topic_prior=0.2,
            topic_word_prior=0.2,
            learning_method="online",
            batch_size=36,
            max_iter=25,
            seed=11,
        )
        model_o = lda_online.fit(corpus)
        assert model_o.n_batch_iter >= 5
        assert _best_topic_cosine(true_beta, model_o.topic_distributions()) > 0.98

        dense = corpus.to_dense()
        chunks = [CSRMatrix.from_dense(dense[i : i + 30]) for i in range(0, 180, 30)] * 4
        lda_stream = LatentDirichletAllocation(
            n_components=3,
            doc_topic_prior=0.2,
            topic_word_prior=0.2,
            learning_method="online",
            total_samples=180,
            seed=11,
        )
        model_s = lda_stream.fit_stream(chunks)
        assert model_s.n_batch_iter == len(chunks)
        assert _best_topic_cosine(true_beta, model_s.topic_distributions()) > 0.96

    def test_lda_validation_and_empty_edge_cases(self) -> None:
        with pytest.raises(ValueError, match="n_components"):
            LatentDirichletAllocation(n_components=0)
        with pytest.raises(ValueError, match="learning_decay"):
            LatentDirichletAllocation(learning_decay=0.5)
        with pytest.raises(ValueError, match="fit_stream"):
            LatentDirichletAllocation(n_components=2).fit_stream([])

        empty_m = LatentDirichletAllocation(n_components=2).fit(CSRMatrix.empty(0, 4))
        assert empty_m.n_components == 2 and empty_m.n_features == 4
        assert empty_m(CSRMatrix.empty(0, 4)).shape == (0, 2)
        assert empty_m.perplexity(CSRMatrix.empty(0, 4)) == 0.0


class TestExposureReferenceDeconvolution:
    def test_unequal_lengths_shared_rmlA_and_colored_scheme_aggregation(self) -> None:
        # 6 reference targets:
        # 0: KL1 (25 kb, scheme KL), 1: KL2 (20 kb, scheme KL), 2: O1 (10 kb, scheme OL),
        # 3: wbbY (1 kb, scheme wbbY), 4: OCL1 (15 kb, absent scheme OCL), 5: decoy (5 kb, uncolored)
        # Sample: 70% [KL1 + O1] + 30% [KL2 + O1 + wbbY] at total 0.10 reads/bp + decoy at 0.20 reads/bp.
        # KL1, KL2, O1, OCL1 share a 1 kb conserved rmlA segment:
        # expected rmlA counts = 1000 * (0.07 + 0.03 + 0.10 + 0.0) = 200 reads.
        design = CSRMatrix.from_dense(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # unique KL1 (24 kb * 0.07 = 1680)
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # unique KL2 (19 kb * 0.03 = 570)
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # unique O1  (9 kb  * 0.10 = 900)
                [1.0, 1.0, 1.0, 0.0, 1.0, 0.0],  # shared rmlA (1 kb: 70 + 30 + 100 = 200)
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # unique wbbY (1 kb * 0.03 = 30)
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # unique decoy (5 kb * 0.20 = 1000)
            ]
        )
        counts = np.array([1680.0, 570.0, 900.0, 200.0, 30.0, 1000.0])
        lengths = np.array([25_000.0, 20_000.0, 10_000.0, 1_000.0, 15_000.0, 5_000.0])

        ref_model = DirichletModel.from_reference(design, exposures=lengths)
        res = ref_model.deconvolve(counts, solver="em", bic_prune=True)
        assert isinstance(res, DeconvolutionResult)
        assert res.n_active == 5
        assert res.rates[4] == 0.0 and res.proportions[4] == 0.0
        assert np.allclose(res.rates, [0.07, 0.03, 0.10, 0.03, 0.0, 0.20], atol=1e-4)
        assert np.allclose(res.assigned_counts, [1750.0, 600.0, 1000.0, 30.0, 0.0, 1000.0], atol=1e-2)
        assert np.isclose(res.proportions.sum(), 1.0, atol=1e-9)

        # Group/scheme aggregation stays outside baclib.math via ColoredBase.color_matrix()
        seqs = Seqs.random(Alphabet.DNA, n_seqs=6, length=200, rng=19)
        cids, csets = ColorSets.intern_pairs(
            [0, 1, 2, 3, 4], [0, 0, 1, 2, 3], n_items=6, names=[b"KL", b"OL", b"wbbY", b"OCL"]
        )
        idx = MapIndexer()(seqs, color_ids=cids, color_sets=csets)
        g_mat = idx.color_matrix()
        scheme_rates = g_mat.T @ res.rates
        assert np.allclose(scheme_rates, [0.10, 0.10, 0.03, 0.0], atol=1e-4)
        parent = g_mat @ scheme_rates
        within_scheme = np.divide(res.rates, parent, out=np.zeros_like(res.rates), where=parent > 0.0)
        assert np.allclose(within_scheme, [0.7, 0.3, 1.0, 1.0, 0.0, 0.0], atol=1e-4)
        assert np.isclose(scheme_rates[2] / scheme_rates[1], 0.30, atol=1e-3)

    def test_bipartite_component_bic_decoupling_and_sparse_vb_solver(self) -> None:
        # Block 0 (cols 0, 1, 2): 100,000 counts on KL1 + KL2 plus phantom mosaic col 2.
        # Block 1 (cols 3, 4, 5): 200 counts where col 5 is a real minor sub-component
        # (non-essential by row support alone, but gives delta_ll ~ 4.3 > 0.5*ln(200)=2.65
        # and < 0.5*ln(100200)=5.76, proving block-local BIC prevents crushing Block 1).
        design = CSRMatrix.from_dense(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Block 0 unique col 0
                [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # Block 0 shared col 0 + mosaic col 2
                [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],  # Block 0 shared col 1 + mosaic col 2
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # Block 0 unique col 1
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # Block 1 unique col 3
                [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],  # Block 1 shared col 3 + col 5
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],  # Block 1 shared col 4 + col 5
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # Block 1 unique col 4
            ]
        )
        # In Block 0, pure 50/50 split with mild noise (+20 on shared rows); mosaic col 2 must prune.
        # In Block 1, rows 5 & 6 carry 130/200 reads vs 70/200 on unique rows 4 & 7 -> strong delta_ll ~ 9.1 > 2.65.
        counts = np.array([24_980.0, 25_020.0, 25_020.0, 24_980.0, 35.0, 65.0, 65.0, 35.0])
        model = DirichletModel.from_reference(design)
        res_em = model.deconvolve(counts, solver="em", bic_prune=True)
        assert res_em.rates[2] == 0.0
        assert res_em.rates[5] > 0.0
        assert res_em.n_active == 5

        # Sparse Variational Bayes (`solver="vb"`, alpha=0.01) collapses phantom mosaic without BIC refits
        vb_model = DirichletModel.from_reference(design.to_dense()[:4, :3], doc_topic_prior=0.01)
        res_vb = vb_model.deconvolve(counts[:4], solver="vb")
        assert res_vb.proportions[2] < 0.02
        assert np.allclose(res_vb.proportions[:2], [0.5, 0.5], atol=0.02)
        assert np.allclose(res_vb.concentrations, 0.01 + res_vb.assigned_counts, atol=1e-6)
        assert res_vb.log_likelihood < 0.0

    def test_parallel_batch_reference_transform_and_validation(self) -> None:
        design = CSRMatrix.from_dense(
            [
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        lengths = np.array([20_000.0, 10_000.0, 2_000.0])
        model = DirichletModel.from_reference(design, exposures=lengths, doc_topic_prior=1.0)
        cohort = CSRMatrix.from_dense(
            [
                [1900.0, 200.0, 900.0, 200.0],  # equal depth 0.10 across all 3
                [3800.0, 200.0, 0.0, 400.0],  # 0.20 on col 0 & col 2, 0 on col 1
                [0.0, 0.0, 0.0, 0.0],  # empty sample
            ]
        )
        batch_rates = model(cohort, normalize=False, solver="em", max_iter=200, tol=1e-7)
        batch_props = model(cohort, normalize=True, solver="em", max_iter=200, tol=1e-7)
        assert batch_rates.shape == (3, 3) and batch_props.shape == (3, 3)
        assert np.allclose(batch_rates[0], [0.10, 0.10, 0.10], atol=1e-4)
        assert np.allclose(batch_props[0], [1.0 / 3.0] * 3, atol=1e-4)
        assert np.allclose(batch_rates[1], [0.20, 0.0, 0.20], atol=1e-4)
        assert np.allclose(batch_props[1], [0.5, 0.0, 0.5], atol=1e-4)
        assert np.all(batch_rates[2] == 0.0) and np.all(batch_props[2] == 0.0)

        # Single-row comparison with deconvolve()
        r0 = model.deconvolve(cohort.to_dense()[0], solver="em")
        assert np.allclose(batch_rates[0], r0.rates, atol=1e-6)
        assert model.perplexity(cohort) > 0.0

        with pytest.raises(ValueError, match="exposures"):
            DirichletModel.from_reference(design, exposures=[-1.0, 1.0, 1.0])
        with pytest.raises(ValueError, match="counts length"):
            model.deconvolve([1.0, 2.0])
