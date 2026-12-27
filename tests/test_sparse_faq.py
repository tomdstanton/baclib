r"""Tests for Sparse Attributed Graph Matching (`SparseFAQ`, `GraphMatching`, `GraphMatchings`)."""

from pathlib import Path

import numpy as np
import pytest

from baclib.graph.clustering import LeidenClusterer
from baclib.graph.matching import GraphMatching, GraphMatchings, SparseFAQ
from baclib.graph.models import Graphs
from baclib.interval import Intervals
from baclib.io.store import BatchStore
from baclib.math.sparse import CSRMatrix
from baclib.seq.genome import Genomes
from baclib.seq.orf import Orfs


def _chain_graph(node_types: list[int], *, circular: bool = False) -> Graphs:
    n = len(node_types)
    src = list(range(n - 1)) + ([n - 1] if circular and n > 2 else [])
    dst = list(range(1, n)) + ([0] if circular and n > 2 else [])
    return Graphs.from_coo(n, src, dst, node_types=node_types, directed=False, expand_undirected=True)


def _ivs(strands: list[int]) -> Intervals:
    starts = np.arange(len(strands), dtype=np.int32) * 1000 + 100
    return Intervals(starts=starts, ends=starts + 800, strands=np.array(strands, dtype=np.int8))


@pytest.fixture
def sliced_chains() -> tuple[Graphs, CSRMatrix]:
    sub = Graphs.concat([_chain_graph([9, 9]), _chain_graph([1] * 4), _chain_graph([1] * 4)])[1:]
    return sub, CSRMatrix.from_coo(2, 2, [0], [1], [1.0])


class TestSparseFAQGraphs:
    def test_paralog_disambiguation_indels_and_min_gain(self) -> None:
        # Two copies of repeat label 10 flanked by distinct anchors (2-10-3 vs 4-10-5) + cargo cassette & outlier
        g_q = _chain_graph([1, 2, 10, 3, 4, 10, 5])
        g_t = _chain_graph([4, 10, 5, 91, 92, 93, 94, 95, 1, 2, 10, 3, 99])

        res = SparseFAQ(node_weight=1.0, edge_weight=2.0, min_gain=0.5).match_pairs(g_q, g_t)
        assert len(res) == 1
        m = res[0]
        assert isinstance(m, GraphMatching) and len(m) == 7
        mapping = dict(zip(m.query_nodes.tolist(), m.target_nodes.tolist(), strict=True))
        assert mapping == {0: 8, 1: 9, 2: 10, 3: 11, 4: 0, 5: 1, 6: 2}
        assert np.isclose(m.edge_score, 10.0) and np.isclose(m.node_score, 7.0) and np.isclose(m.score, 17.0)

        # Unconnected noise label 50 (node_weight=0.4 <= min_gain=0.5) is dropped
        m_noise = SparseFAQ(node_weight=0.4, edge_weight=1.0, min_gain=0.5).match_pairs(
            _chain_graph([1, 2, 3, 50]), _chain_graph([1, 2, 3, 77, 50])
        )[0]
        assert dict(zip(m_noise.query_nodes.tolist(), m_noise.target_nodes.tolist(), strict=True)) == {0: 0, 1: 1, 2: 2}

    def test_circular_genomes_rc_inversion_and_external_u32_labels(self) -> None:
        # 6-gene circular plasmid vs RC + rotated + 2-gene cargo-inserted derivative on sliced cohort[1:]
        g0 = Orfs(intervals=_ivs([1, 1])).to_genomes(ids=[1, 2], contig_lengths=[2000], circular=True)
        ga = Orfs(intervals=_ivs([1] * 6)).to_genomes(
            ids=[10, 20, 30, 40, 50, 60], contig_lengths=[6000], circular=True
        )
        gb = Orfs(intervals=_ivs([-1, -1, -1, 1, 1, -1, -1, -1])).to_genomes(
            ids=[50, 40, 30, 901, 902, 20, 10, 60], contig_lengths=[8000], circular=True
        )
        sub = Genomes.concat([g0, ga, gb])[1:]
        cand = CSRMatrix.from_coo(2, 2, [0], [1], [1.0])

        res = SparseFAQ(node_weight=1.0, edge_weight=2.0).match_pairs(sub, candidates=cand)
        m = res[0]
        assert len(res) == 1 and np.isclose(m.edge_score, 10.0)
        assert dict(zip(m.query_nodes.tolist(), m.target_nodes.tolist(), strict=True)) == {
            0: 6,
            1: 5,
            2: 2,
            3: 1,
            4: 0,
            5: 7,
        }

        # External 32-bit query_labels (> 131,071 GeneNode.MAX_ID)
        ext_labels = np.array(
            [
                200_001,
                200_002,
                200_003,
                200_004,
                200_005,
                200_006,
                200_005,
                200_004,
                200_003,
                999_001,
                999_002,
                200_002,
                200_001,
                200_006,
            ],
            dtype=np.uint32,
        )
        res_ext = SparseFAQ(node_weight=1.0, edge_weight=2.0).match_pairs(sub, candidates=cand, query_labels=ext_labels)
        assert np.isclose(res_ext.scores[0], res.scores[0])
        assert np.array_equal(res_ext[0].query_nodes, m.query_nodes) and np.array_equal(
            res_ext[0].target_nodes, m.target_nodes
        )

    def test_match_pairs_continuous_similarity_and_global_seeds(self, sliced_chains: tuple[Graphs, CSRMatrix]) -> None:
        sub, cand = sliced_chains
        assert int(sub.node_offsets[0]) == 2 and sub.total_nodes == 8

        sim = CSRMatrix.from_coo(
            8,
            8,
            np.repeat(np.arange(4, dtype=np.int32), 4),
            np.tile(np.arange(4, 8, dtype=np.int32), 4),
            np.full(16, 0.5),
        )
        q_w = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0], dtype=np.float64)
        res = SparseFAQ(node_weight=1.0, edge_weight=2.0, max_iter=30).match_pairs(
            sub, candidates=cand, similarity=sim, seeds=([0], [7]), query_node_weights=q_w
        )
        m = res[0]
        assert isinstance(res, GraphMatchings) and len(res) == 1
        assert dict(zip(m.query_nodes.tolist(), m.target_nodes.tolist(), strict=True)) == {0: 3, 1: 2, 2: 1, 3: 0}
        assert np.isclose(m.node_score, 3.5) and np.isclose(m.edge_score, 6.0)

    def test_match_pairs_label_similarity_zero_based_and_node_weights(
        self, sliced_chains: tuple[Graphs, CSRMatrix]
    ) -> None:
        sub, cand = sliced_chains
        labels = np.array([0, 1, 2, 3, 3, 2, 4, 0], dtype=np.uint32)
        h_mat = CSRMatrix.from_coo(
            5, 5, [0, 1, 1, 2, 3, 4, 4], [0, 1, 4, 2, 3, 1, 4], [1.0, 1.0, 0.7, 1.0, 1.0, 0.7, 1.0]
        )
        w_nodes = np.array([1.5, 2.0, 1.0, 1.0, 1.0, 1.0, 0.5, 2.0], dtype=np.float64)

        faq0 = SparseFAQ(node_weight=1.0, edge_weight=2.0, ignore_zero_labels=False)
        m = faq0(sub, candidates=cand, query_labels=labels, label_similarity=h_mat, query_node_weights=w_nodes)[0]
        assert dict(zip(m.query_nodes.tolist(), m.target_nodes.tolist(), strict=True)) == {0: 3, 1: 2, 2: 1, 3: 0}
        assert np.isclose(m.node_score, 5.7) and np.isclose(m.edge_score, 6.0)

        # ignore_zero_labels=True skips label 0 unless pinned by seed (0 -> 7)
        faq_ign = SparseFAQ(node_weight=1.0, edge_weight=2.0, ignore_zero_labels=True)
        assert (
            0 not in faq_ign(sub, candidates=cand, query_labels=labels, label_similarity=h_mat)[0].query_nodes.tolist()
        )
        res_pin = faq_ign(sub, candidates=cand, query_labels=labels, label_similarity=h_mat, seeds=([0], [7]))
        assert dict(zip(res_pin[0].query_nodes.tolist(), res_pin[0].target_nodes.tolist(), strict=True))[0] == 3
        assert np.isclose(
            faq0(sub, candidates=cand, query_labels=labels, query_node_weights=w_nodes)[0].node_score, 5.0
        )

        with pytest.raises(ValueError, match="simultaneously"):
            faq0(sub, candidates=cand, similarity=CSRMatrix.empty(8, 8), label_similarity=h_mat)
        with pytest.raises(ValueError, match="active node labels"):
            faq0(sub, candidates=cand, label_similarity=h_mat, node_mask=0)
        with pytest.raises(ValueError, match="finite non-negative"):
            faq0(sub, candidates=cand, query_labels=labels, query_node_weights=np.full(8, -1.0))


class TestSparseFAQCtrAndPersistence:
    def test_multi_channel_csr_and_pinned_seeds(self) -> None:
        perm = np.array([2, 4, 0, 3, 1], dtype=np.int32)
        p_mat = CSRMatrix.from_coo(5, 5, np.arange(5), perm, np.ones(5))
        a0 = CSRMatrix.from_coo(5, 5, [0, 1, 2, 3, 4], [1, 2, 3, 4, 0], np.ones(5))
        a1 = CSRMatrix.from_coo(5, 5, [0, 2], [2, 4], [2.0, 1.5])
        b0, b1 = p_mat.T @ a0 @ p_mat, p_mat.T @ a1 @ p_mat

        sim_cols = np.column_stack([perm, (perm + [1, 2, 1, 1, 2]) % 5]).ravel().astype(np.int32)
        sim = CSRMatrix.from_coo(5, 5, np.repeat(np.arange(5, dtype=np.int32), 2), sim_cols, np.full(10, 0.2))

        faq = SparseFAQ(node_weight=1.0, edge_weight=1.0, max_iter=30)
        res = faq.match_csr([a0, a1], [b0, b1], sim, channel_weights=[1.0, 2.0], seeds=([0], [int(perm[0])]))
        m = res[0]
        assert isinstance(res, GraphMatchings) and len(res) == 1
        assert np.array_equal(m.query_nodes, np.arange(5, dtype=np.int32)) and np.array_equal(m.target_nodes, perm)
        assert np.isclose(m.edge_score, 17.5) and np.isclose(m.node_score, 1.0) and np.isclose(m.score, 18.5)

        res_so = faq.match_csr(
            [a0, a1], [b0, b1], sim, channel_weights=[1.0, 2.0], seeds=([0], [int(perm[0])]), score_only=True
        )
        assert (
            isinstance(res_so, GraphMatchings)
            and len(res_so) == 1
            and np.isclose(res_so.scores[0], m.score)
            and len(res_so[0]) == 0
        )
        assert len(faq.match_csr(CSRMatrix.empty(0, 0), CSRMatrix.empty(0, 0))) == 0

    def test_unconstrained_dense_fallback(self) -> None:
        perm = np.array([3, 1, 4, 0, 2], dtype=np.int32)
        p_mat = CSRMatrix.from_coo(5, 5, np.arange(5), perm, np.ones(5))
        a = CSRMatrix.from_coo(5, 5, [0, 1, 2, 3, 0, 1], [1, 2, 3, 4, 2, 4], [1.0, 1.0, 1.0, 1.0, 2.0, 1.5])
        res = SparseFAQ(max_iter=40, max_cardinality=True).match_csr(
            a, p_mat.T @ a @ p_mat, similarity=None, seeds=([0], [int(perm[0])])
        )
        m = res[0]
        assert isinstance(res, GraphMatchings) and len(res) == 1
        assert np.array_equal(m.query_nodes, np.arange(5, dtype=np.int32)) and np.array_equal(m.target_nodes, perm)
        assert np.isclose(m.edge_score, 10.25)

        g1 = Graphs.from_coo(4, [0, 1, 2, 0], [1, 2, 3, 2], directed=False, expand_undirected=True)
        g2 = Graphs.from_coo(4, [3, 2, 1, 3], [2, 1, 0, 1], directed=False, expand_undirected=True)
        assert np.isclose(
            SparseFAQ(max_iter=30, max_cardinality=True).match_pairs(g1, g2, node_mask=0).edge_scores[0], 4.0
        )

    def test_end_to_end_pipeline_to_csr_leiden_bacz_and_arrow(self, tmp_path: Path) -> None:
        batch = Graphs.concat(
            [
                _chain_graph([1, 2, 3, 4, 5], circular=True),
                _chain_graph([3, 4, 5, 1, 2, 99], circular=True),
                _chain_graph([11, 12, 13, 14], circular=True),
                _chain_graph([12, 13, 14, 11], circular=True),
            ]
        )
        matchings = SparseFAQ(node_weight=1.0, edge_weight=2.0)(batch)
        assert len(matchings) == 6

        cids = LeidenClusterer(resolution=1.0)(
            Graphs.from_csr(matchings.to_csr(len(batch), symmetric=True))
        ).cluster_ids
        assert cids[0] == cids[1] and cids[2] == cids[3] and cids[0] != cids[2]

        so = SparseFAQ(node_weight=1.0, edge_weight=2.0).match_pairs(batch, score_only=True)
        np.testing.assert_allclose(so.scores, matchings.scores)
        assert len(so.query_nodes) == 0 and GraphMatchings.from_arrow(matchings) == matchings

        with BatchStore.from_batch(tmp_path / "matchings.bacz", matchings) as store:
            assert store.to_batch() == matchings and store[0] == matchings[0]
