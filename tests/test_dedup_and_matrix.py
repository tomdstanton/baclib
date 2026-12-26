from dataclasses import field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from baclib.graph.models import Graph, Graphs
from baclib.io.bacz import BaczWriter
from baclib.io.store import BatchStore
from baclib.math.sparse import CSRMatrix
from baclib.seq.align.anchors import AnchorFinder
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.profile import ProfileAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.clustering import (
    AlignerClusterer,
    SeederClusterer,
    SketcherClusterer,
)
from baclib.seq.codons import CodonDeltas
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.kmers.sketches import FracMinHashSketcher, SketchDistancer
from baclib.seq.models import Seqs
from baclib.types import Types


class _PanView(Graph["_PanGraphs"]):
    __slots__ = ()


class _PanGraphs(Graphs[_PanView]):
    _node_fields: ClassVar[tuple[str, ...]] = ("protein_ids",)
    _shared_fields: ClassVar[tuple[str, ...]] = ("alleles", "proteins", "homology")
    _view_type: ClassVar[type[Any] | None] = _PanView

    protein_ids: Types.UInt32Array
    alleles: CodonDeltas = field(default_factory=CodonDeltas.empty)
    proteins: Seqs[Any] = field(default_factory=Seqs.empty)
    homology: CSRMatrix = field(default_factory=CSRMatrix.empty)


def test_seqs_deduplicate_exact_case_and_immutable_base() -> None:
    empty_u, empty_inv, empty_cnt = Seqs.empty().deduplicate()
    assert len(empty_u) == 0 and len(empty_inv) == 0 and len(empty_cnt) == 0

    raw = Seqs.from_parts(
        [b"s0", b"s1", b"s2", b"s3", b"s4", b"s5"],
        [b"ACGT", b"acgt", b"ACGT", b"TTTT", b"", b""],
    )
    uniq, inv, cnt = raw.deduplicate()
    assert len(uniq) == 4
    assert list(uniq.ids) == [b"s0", b"s1", b"s3", b"s4"]
    assert [bytes(uniq[i].seq) for i in range(len(uniq))] == [b"ACGT", b"acgt", b"TTTT", b""]
    assert np.array_equal(inv, np.array([0, 1, 0, 2, 3, 3], dtype=np.uint32))
    assert np.array_equal(cnt, np.array([2, 1, 1, 2], dtype=np.uint32))
    assert int(cnt.sum()) == len(raw)

    # Case-insensitive mode folds ASCII letters and merges `s0`, `s1`, `s2`.
    uniq_up, inv_up, cnt_up = raw.deduplicate(uppercase=True)
    assert len(uniq_up) == 3
    assert [bytes(uniq_up[i].seq) for i in range(len(uniq_up))] == [b"ACGT", b"TTTT", b""]
    assert np.array_equal(inv_up, np.array([0, 0, 0, 1, 2, 2], dtype=np.uint32))
    assert np.array_equal(cnt_up, np.array([3, 1, 2], dtype=np.uint32))

    # Append-only `base`: indices 0..len(base)-1 remain 100% immutable; counts strictly reflect `incoming`.
    incoming = Seqs.from_parts([b"n0", b"n1", b"n2", b"n3"], [b"TTTT", b"GGGG", b"ACGT", b"GGGG"])
    merged, m_inv, m_cnt = incoming.deduplicate(base=uniq)
    assert len(merged) == len(uniq) + 1
    assert merged[: len(uniq)] == uniq
    assert bytes(merged[len(uniq)].id) == b"n1"
    assert bytes(merged[len(uniq)].seq) == b"GGGG"
    assert np.array_equal(m_inv, np.array([2, 4, 0, 4], dtype=np.uint32))
    assert np.array_equal(m_cnt, np.array([1, 0, 1, 0, 2], dtype=np.uint32))
    assert int(m_cnt.sum()) == len(incoming)

    # Empty incoming with non-empty base returns base unchanged and zero counts.
    same, e_inv, e_cnt = Seqs.empty().deduplicate(base=uniq)
    assert same == uniq and len(e_inv) == 0 and np.array_equal(e_cnt, np.zeros(len(uniq), dtype=np.uint32))


def test_self_scores_and_aligner_build_matrix_incremental_bmat() -> None:
    prots = Seqs.from_parts(
        [b"p0", b"p1", b"p2", b"p3", b"p4", b"p5"],
        [
            b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ",
            b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRR",
            b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGAGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRA",
            b"MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGIL",
            b"MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGIV",
            b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        ],
    )
    self_sc = SubstitutionMatrix.BLOSUM62.self_scores(prots)
    assert len(self_sc) == len(prots)
    assert np.all(self_sc > 200)

    clust = AlignerClusterer(
        seeder=MinimizerSeeder(alphabet=Alphabet.MMSEQS, k=5, w=1, canonical=False),
        anchor_finder=AnchorFinder(k=5, min_score=1, matrix=SubstitutionMatrix.BLOSUM62),
        aligner=PairwiseAligner(matrix=SubstitutionMatrix.BLOSUM62, mode="block"),
        metric="normalized_score",
        min_identity=0.50,
        min_coverage=0.70,
        coverage_mode="bidirectional",
        max_neighbors=16,
    )
    h_full = clust.build_matrix(prots, include_diagonal=True)
    assert h_full.shape == (6, 6)
    assert np.allclose(h_full.diagonal(), np.ones(6))
    dense_full = h_full.to_dense()
    assert np.allclose(dense_full, dense_full.T)
    assert dense_full[0, 1] > 0.95 and dense_full[0, 2] > 0.90
    assert dense_full[3, 4] > 0.95 and dense_full[0, 3] == 0.0 and dense_full[0, 5] == 0.0

    # Incremental block construction matches full matrix without re-aligning base x base.
    base_p, new_p = prots[:4], prots[4:]
    h_base = clust.build_matrix(base_p, include_diagonal=True)
    h_new = clust.build_matrix(new_p, include_diagonal=True)
    h_cross = clust.build_matrix(new_p, base_p)
    assert h_cross.shape == (2, 4)
    h_inc = CSRMatrix.bmat([[h_base, h_cross.T], [h_cross, h_new]])
    assert h_inc.shape == h_full.shape
    assert np.allclose(h_inc.to_dense(), dense_full, atol=1e-6)

    # `max_neighbors=1` prunes off-diagonal entries BEFORE adding diagonal `1.0`.
    clust_k1 = clust.replace(max_neighbors=1)
    h_k1 = clust_k1.build_matrix(prots, include_diagonal=True)
    assert np.allclose(h_k1.diagonal(), np.ones(6))
    row_deg = np.diff(h_k1.indptr)
    assert np.all(row_deg <= 2) and row_deg[0] == 2

    # `NORMALIZED_SCORE` also works cleanly in `build_graph` and greedy `cluster`.
    g = clust.build_graph(prots)
    assert g.total_edges > 0
    cl_greedy = clust.replace(greedy=True)(prots)
    assert len(cl_greedy) == 3

    # Also test `"identity"`, `"score"`, `"bitscore"`, and `include_diagonal=False`.
    metrics: tuple[AlignerClusterer.Metric, ...] = ("identity", "score", "bitscore")
    for metric in metrics:
        m_no_diag = clust.replace(metric=metric).build_matrix(prots, include_diagonal=False)
        assert np.all(m_no_diag.diagonal() == 0.0)
        m_diag = clust.replace(metric=metric).build_matrix(prots, include_diagonal=True)
        assert np.all(m_diag.diagonal() > 0.0)


def test_seeder_sketcher_build_matrix_and_bmat_validation() -> None:
    dna = Seqs.from_parts(
        [b"d0", b"d1", b"d2", b"d3"],
        [
            b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT",
            b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGG",
            b"TTTTGGGGCCCCAAAATTTTGGGGCCCCAAAATTTTGGGGCCCCAAAATTTTGGGGCCCCAAAA",
            b"TTTTGGGGCCCCAAAATTTTGGGGCCCCAAAATTTTGGGGCCCCAAAATTTTGGGGCCCCAAAT",
        ],
    )
    sc = SeederClusterer(
        seeder=MinimizerSeeder(alphabet=Alphabet.DNA, k=9, w=1, canonical=False),
        metric="max_containment",
        min_shared_seeds=1,
        min_similarity=0.1,
        min_coverage=0.5,
    )
    sc_rt = SeederClusterer.from_bytes(sc.to_bytes())
    assert sc_rt == sc and type(sc_rt.metric) is str and type(sc_rt.coverage_mode) is str
    sm_self = sc.build_matrix(dna)
    sm_cross = sc.build_matrix(dna[2:], dna[:2])
    assert sm_self.shape == (4, 4) and np.allclose(sm_self.diagonal(), np.ones(4))
    assert sm_self.to_dense()[0, 1] > 0.5 and sm_self.to_dense()[2, 3] > 0.5
    assert sm_cross.shape == (2, 2) and sm_cross.nnz == 0

    skc = SketcherClusterer(
        sketcher=FracMinHashSketcher(alphabet=Alphabet.DNA, k=9, scaled=1, canonical=False),
        metric="jaccard",
        min_similarity=0.1,
        min_shared=1,
    )
    sd = SketchDistancer(metric="ani", k=9)
    sd_rt = SketchDistancer.from_bytes(sd.to_bytes())
    assert sd_rt == sd and type(sd_rt.metric) is str and sd_rt.metric == "ani"
    bad_mash: Any = "mash_distance"
    bad_wfa: Any = "wfa"
    with pytest.raises(ValueError):
        SketcherClusterer(metric=bad_mash)
    with pytest.raises(ValueError):
        ProfileAligner(mode=bad_wfa)
    km_self = skc.build_matrix(dna)
    km_cross = skc.build_matrix(dna[:2], dna[:2])
    assert km_self.shape == (4, 4) and np.allclose(km_self.diagonal(), np.ones(4))
    assert km_cross.shape == (2, 2) and km_cross.to_dense()[0, 0] == pytest.approx(1.0)

    # `CSRMatrix.bmat` with `None` zero blocks and shape validation.
    a = CSRMatrix.eye(2, 2.0)
    b = CSRMatrix.from_dense([[0.0, 3.0], [4.0, 0.0]])
    blk = CSRMatrix.bmat([[a, None], [None, b]])
    expected = np.block([[a.to_dense(), np.zeros((2, 2))], [np.zeros((2, 2)), b.to_dense()]])
    assert np.allclose(blk.to_dense(), expected)
    with pytest.raises(ValueError):
        CSRMatrix.bmat([[a, CSRMatrix.eye(3)]])
    with pytest.raises(ValueError):
        CSRMatrix.bmat([[None, None]])


def test_pan_graphs_shared_csr_and_codon_deltas_arrow_and_store(tmp_path: Path) -> None:
    cds = Seqs.from_parts(
        [b"a0", b"a1", b"a2"],
        [
            b"ATGAAAACTTTTGGTCGCGAAGTTGCTCTGAAATAA",
            b"ATGAAAACTTTCGGTCGCGAAGTTGCTCTGAAATAA",
            b"ATGGATGCTCGCTACAAACCGTTTGACGAAATTTGA",
        ],
    )
    alleles = CodonDeltas.from_seqs(cds, genetic_code=GeneticCode.BACTERIAL)
    prots = cds.translate(GeneticCode.BACTERIAL, to_stop=True)
    hom = CSRMatrix.from_dense([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    pan = _PanGraphs(
        node_types=np.array([1, 2, 3], dtype=np.uint32),
        node_offsets=np.array([0, 2, 3], dtype=np.uint32),
        edge_indptr=np.array([0, 1, 1, 1], dtype=np.uint32),
        edge_targets=np.array([1], dtype=np.uint32),
        edge_types=np.array([1], dtype=np.uint32),
        protein_ids=np.array([0, 1, 2], dtype=np.uint32),
        alleles=alleles,
        proteins=prots,
        homology=hom,
    )

    # Arrow C-stream round-trip for `Graphs` containing `CSRMatrix` & `CodonDeltas` in `_shared_fields`.
    rt_arrow = _PanGraphs.from_arrow(pan)
    assert rt_arrow == pan
    assert rt_arrow.homology == hom
    assert rt_arrow.alleles.to_seqs() == cds

    # Empty `_PanGraphs` Arrow round-trip must not fail on 0-row wrapped shared columns.
    empty_pan = _PanGraphs.empty()
    assert len(_PanGraphs.from_arrow(empty_pan)) == 0

    # `.bacz` single-file and multi-Row-Group `BaczWriter` / `BatchStore` round-trip.
    assert _PanGraphs.from_bytes(pan.to_bytes()) == pan
    store_path = tmp_path / "pan.bacz"
    with BaczWriter(store_path, _PanGraphs, row_group_size=1) as w:
        w.write(pan[:1])
        w.write(pan[1:])
    with BatchStore.open(store_path) as st:
        assert len(st) == 2
        loaded = st[:]
        assert loaded == pan
        assert loaded.homology == hom
        assert loaded.alleles.to_seqs() == cds
