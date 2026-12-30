r"""Tests for reversible continuous-time Markov substitution models (`ResidueModel`)."""

from pathlib import Path

import numpy as np
import pytest

from baclib.phylo.likelihood import ResidueModel
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs


@pytest.mark.parametrize(
    "model",
    [
        ResidueModel.JC69,
        ResidueModel.K80,
        ResidueModel.HKY85,
        ResidueModel.GTR,
        ResidueModel.hky85(kappa=3.5, frequencies=[0.15, 0.35, 0.35, 0.15]),
        ResidueModel.gtr([1.2, 4.5, 0.8, 1.5, 3.8, 1.0], frequencies=[0.30, 0.20, 0.22, 0.28]),
        ResidueModel.jc69(Alphabet.AMINO),
        ResidueModel.from_substitution_matrix(SubstitutionMatrix.BLOSUM62),
    ],
    ids=["JC69", "K80", "HKY85", "GTR", "HKY85_gc", "GTR_asym", "Poisson_AA", "BLOSUM62_CTMC"],
)
def test_residue_model_spectral_and_ctmc_invariants(model: ResidueModel) -> None:
    k, pi, q = len(model), model.frequencies, model.rate_matrix
    assert pi.shape == (k,) and np.isclose(float(pi.sum()), 1.0, atol=1e-12) and bool(np.all(pi > 0.0))
    assert np.allclose(q.sum(axis=1), 0.0, atol=1e-12) and np.isclose(-float(np.dot(pi, np.diag(q))), 1.0, atol=1e-12)
    off = ~np.eye(k, dtype=np.bool_)
    assert np.allclose(q[off], (model.exchangeabilities * pi[None, :])[off], atol=1e-12)
    assert np.allclose(pi[:, None] * q, (pi[:, None] * q).T, atol=1e-12)
    assert np.allclose(model.eigenvectors @ model.inv_eigenvectors, np.eye(k), atol=1e-11)
    assert np.allclose((model.eigenvectors * model.eigenvalues[None, :]) @ model.inv_eigenvectors, q, atol=1e-11)
    assert bool(np.all(model.eigenvalues <= 0.0)) and float(model.eigenvalues[-1]) == 0.0

    p0, p1, p2, p12 = (model.transition_matrix(t) for t in (0.0, 0.15, 0.35, 0.50))
    assert np.allclose(p0, np.eye(k), atol=1e-12) and np.allclose(p1.sum(axis=1), 1.0, atol=1e-12)
    assert bool(np.all(p1 >= 0.0)) and np.allclose(pi[:, None] * p1, (pi[:, None] * p1).T, atol=1e-12)
    assert np.allclose(p1 @ p2, p12, atol=1e-11)
    assert np.allclose(model.transition_matrix(80.0), np.broadcast_to(pi, (k, k)), atol=1e-5)

    p_batch = model.transition_matrix(np.array([0.0, 0.15, 0.50]))
    assert p_batch.shape == (3, k, k) and np.allclose(p_batch, np.stack([p0, p1, p12]), atol=1e-12)
    assert model.transition_matrix(np.empty(0, dtype=np.float64)).shape == (0, k, k)


def test_closed_form_jc69_k80_and_scale_invariance() -> None:
    t, kappa = 0.25, 3.0
    p_jc = ResidueModel.JC69.transition_matrix(t)
    exp_jc = np.full((4, 4), 0.25 - 0.25 * np.exp(-4.0 * t / 3.0))
    np.fill_diagonal(exp_jc, 0.25 + 0.75 * np.exp(-4.0 * t / 3.0))
    assert np.allclose(p_jc, exp_jc, atol=1e-12)

    p_k80 = ResidueModel.k80(kappa).transition_matrix(t)
    e1, e2 = np.exp(-4.0 * t / (kappa + 2.0)), np.exp(-2.0 * (kappa + 1.0) * t / (kappa + 2.0))
    assert np.isclose(p_k80[0, 0], 0.25 + 0.25 * e1 + 0.5 * e2, atol=1e-12)
    assert np.isclose(p_k80[0, 2], 0.25 + 0.25 * e1 - 0.5 * e2, atol=1e-12)
    assert np.isclose(p_k80[0, 1], 0.25 - 0.25 * e1, atol=1e-12)

    assert ResidueModel.gtr((2.0, 4.0, 2.0, 2.0, 4.0, 2.0)) == ResidueModel.K80
    mat = np.array([[0, 1, 2, 1], [1, 0, 1, 2], [2, 1, 0, 1], [1, 2, 1, 0]], dtype=np.float64)
    assert ResidueModel.gtr(mat) == ResidueModel.K80
    rna_hky = ResidueModel.hky85(kappa=2.5, frequencies=[0.2, 0.3, 0.3, 0.2], alphabet=Alphabet.RNA)
    assert rna_hky.alphabet is Alphabet.RNA and np.allclose(rna_hky.transition_matrix(0.2).sum(axis=1), 1.0)


def test_empirical_seqs_frequencies_bacz_and_validation(tmp_path: Path) -> None:
    seqs = Seqs.from_parts(
        [b"skip", b"NC_000913.3_dnaA", b"NC_000913.3_recA"], [b"A" * 10, b"AACCGGTTNN--", b"CCGGCCGG"]
    )
    sub = seqs[1:]
    m_emp = ResidueModel.hky85(kappa=3.0, frequencies=sub, pseudocount=0.0)
    assert np.allclose(m_emp.frequencies, [0.125, 0.375, 0.375, 0.125], atol=1e-12)
    assert np.allclose(ResidueModel.k80(3.0).with_frequencies(sub, pseudocount=0.0).rate_matrix, m_emp.rate_matrix)
    assert np.allclose(ResidueModel.HKY85.with_frequencies(sub, pseudocount=1.0).frequencies, [0.15, 0.35, 0.35, 0.15])

    out_path = tmp_path / "hky85.bacz"
    m_emp.save(out_path)
    for loaded in (ResidueModel.from_bytes(m_emp.to_bytes()), ResidueModel.load(out_path)):
        assert (
            np.array_equal(loaded.alphabet.symbols, m_emp.alphabet.symbols) and not loaded.rate_matrix.flags.writeable
        )
        assert np.allclose(loaded.transition_matrix(0.4), m_emp.transition_matrix(0.4), atol=1e-12)

    with pytest.raises(ValueError, match="4-base nucleotide alphabet"):
        ResidueModel.k80(2.0, alphabet=Alphabet.AMINO)
    with pytest.raises(ValueError, match=">= 0.0"):
        ResidueModel.JC69.transition_matrix(-0.1)
    with pytest.raises(ValueError, match="1D array"):
        ResidueModel.JC69.transition_matrix(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="symmetric"):
        ResidueModel(exchangeabilities=np.array([[0, 1, 1, 1], [2, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]], float))
    with pytest.raises(ValueError, match="length K"):
        ResidueModel.gtr([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="strictly positive"):
        ResidueModel.hky85(frequencies=Seqs.from_parts([b"a"], [b"AAAA"]), pseudocount=0.0)
