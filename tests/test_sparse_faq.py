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


class TestSparseFAQGraphs:
    def test_paralog_disambiguation_and_indels(self) -> None:
        # Two copies of repeat label 10 flanked by distinct anchors (2-10-3 vs 4-10-5).
        # Target reverses order of blocks AND inserts a 5-gene non-homologous cargo cassette (91..95) + outlier 99.
        q_types = [1, 2, 10, 3, 4, 10, 5]
        t_types = [4, 10, 5, 91, 92, 93, 94, 95, 1, 2, 10, 3, 99]
        g_q = _chain_graph(q_types)
        g_t = _chain_graph(t_types)

        faq = SparseFAQ(node_weight=1.0, edge_weight=2.0, min_gain=0.5)
        res = faq.match_pairs(g_q, g_t)
        assert len(res) == 1
        m = res[0]
        assert isinstance(m, GraphMatching)
        mapping = dict(zip(m.query_nodes.tolist(), m.target_nodes.tolist(), strict=True))
        # Exact paralog disambiguation: query node 2 (between 2 and 3) -> target node 10; query node 5 (between 4 and 5) -> target node 1.
        assert mapping[2] == 10
        assert mapping[5] == 1
        assert mapping == {0: 8, 1: 9, 2: 10, 3: 11, 4: 0, 5: 1, 6: 2}
        # 5 conserved logical edges: (0-1, 1-2, 2-3, 4-5, 5-6); broken boundary (3-4) is split by insertion.
        assert np.isclose(m.edge_score, 5.0 * 2.0)
        assert np.isclose(m.node_score, 7.0)
        assert np.isclose(m.score, 17.0)
        assert len(m) == 7

    def test_min_gain_drops_unconnected_noise_matches(self) -> None:
        # Label 50 appears isolated at the end of q and isolated in t (0 conserved edges, node_weight=0.4 <= min_gain=0.5).
        g_q = _chain_graph([1, 2, 3, 50])
        g_t = _chain_graph([1, 2, 3, 77, 50])
        res = SparseFAQ(node_weight=0.4, edge_weight=1.0, min_gain=0.5).match_pairs(g_q, g_t)
        m = res[0]
        mapping = dict(zip(m.query_nodes.tolist(), m.target_nodes.tolist(), strict=True))
        assert mapping == {0: 0, 1: 1, 2: 2}
        assert 3 not in mapping

    def test_circular_genomes_rc_inversion_and_external_u32_labels(self) -> None:
        # 6-gene circular plasmid vs reverse-complemented + rotated + 2-gene inverted + 2-gene cargo-inserted derivative.
        L = 6000
        # Plasmid A: 6 codirectional genes on + strand at 0..6000, orthogroups [200001..200006] (> GeneNode.MAX_ID 131071)
        ivs_a = Intervals(
            starts=np.array([100, 1100, 2100, 3100, 4100, 5100], dtype=np.int32),
            ends=np.array([900, 1900, 2900, 3900, 4900, 5900], dtype=np.int32),
            strands=np.array([1, 1, 1, 1, 1, 1], dtype=np.int8),
        )
        # Plasmid B: entire plasmid reverse-complemented and rotated by 2 genes, plus 2 cargo genes inserted.
        # Original circular order (+): A0 -> A1 -> A2 -> A3 -> A4 -> A5 -> A0
        # Reverse-complemented rotated order (-): A4 -> A3 -> A2 -> [C1, C2] -> A1 -> A0 -> A5 -> A4
        L_b = 8000
        ivs_b = Intervals(
            starts=np.array([100, 1100, 2100, 3100, 4100, 5100, 6100, 7100], dtype=np.int32),
            ends=np.array([900, 1900, 2900, 3900, 4900, 5900, 6900, 7900], dtype=np.int32),
            strands=np.array([-1, -1, -1, 1, 1, -1, -1, -1], dtype=np.int8),
        )
        # Dummy genome 0 to verify sliced `genomes[1:]` indexing works cleanly too.
        ivs_0 = Intervals(
            starts=np.array([100, 1100], dtype=np.int32),
            ends=np.array([900, 1900], dtype=np.int32),
            strands=np.array([1, 1], dtype=np.int8),
        )
        g0 = Orfs(intervals=ivs_0).to_genomes(ids=[1, 2], contig_lengths=[2000], circular=True)
        ga = Orfs(intervals=ivs_a).to_genomes(ids=[10, 20, 30, 40, 50, 60], contig_lengths=[L], circular=True)
        gb = Orfs(intervals=ivs_b).to_genomes(
            ids=[50, 40, 30, 901, 902, 20, 10, 60], contig_lengths=[L_b], circular=True
        )
        cohort = Genomes.concat([g0, ga, gb])

        # 1) Using built-in GeneNode.ID + GeneEdge._match_mask (SRC_3P | TGT_3P) on sliced batch cohort[1:]:
        sub = cohort[1:]
        cand = CSRMatrix.from_coo(2, 2, [0], [1], [1.0])
        res = SparseFAQ(node_weight=1.0, edge_weight=2.0).match_pairs(sub, candidates=cand)
        assert len(res) == 1
        m = res[0]
        mapping = dict(zip(m.query_nodes.tolist(), m.target_nodes.tolist(), strict=True))
        # Exact strand-invariant alignment: A0->6, A1->5, A2->2, A3->1, A4->0, A5->7
        assert mapping == {0: 6, 1: 5, 2: 2, 3: 1, 4: 0, 5: 7}
        # 5 of 6 circular synteny edges survive (only A1->A2 junction is interrupted by cargo insertion).
        assert np.isclose(m.edge_score, 5.0 * 2.0)

        # 2) Using external 32-bit query_labels (> 131,071 GeneNode.MAX_ID) on sliced cohort[1:]:
        ext_labels = np.array(
            [200_001, 200_002, 200_003, 200_004, 200_005, 200_006]
            + [200_005, 200_004, 200_003, 999_001, 999_002, 200_002, 200_001, 200_006],
            dtype=np.uint32,
        )
        res_ext = SparseFAQ(node_weight=1.0, edge_weight=2.0).match_pairs(sub, candidates=cand, query_labels=ext_labels)
        assert np.isclose(res_ext.scores[0], res.scores[0])
        assert np.array_equal(res_ext[0].query_nodes, m.query_nodes)
        assert np.array_equal(res_ext[0].target_nodes, m.target_nodes)

    def test_match_pairs_continuous_similarity_and_global_seeds(self) -> None:
        # Sliced multi-graph batch (`node_offsets[0] > 0`) matched via continuous occurrence-level `similarity` + `seeds`.
        g0 = _chain_graph([1, 2])
        g_a = _chain_graph([1, 1, 1, 1])
        # Graph B is an isomorphic 4-node chain with reversed orientation (3-2-1-0).
        g_b = _chain_graph([1, 1, 1, 1])
        sub = Graphs.concat([g0, g_a, g_b])[1:]
        assert int(sub.node_offsets[0]) == 2 and sub.total_nodes == 8

        # Ambiguous symmetric similarity between g_a (active 0..4) and g_b (active 4..8); pin global seed (0 -> 7).
        s_rows = np.repeat(np.arange(4, dtype=np.int32), 4)
        s_cols = np.tile(np.arange(4, 8, dtype=np.int32), 4)
        sim = CSRMatrix.from_coo(8, 8, s_rows, s_cols, np.full(16, 0.5, dtype=np.float64))
        q_w = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0], dtype=np.float64)
        cand = CSRMatrix.from_coo(2, 2, [0], [1], [1.0])

        res = SparseFAQ(node_weight=1.0, edge_weight=2.0, max_iter=30).match_pairs(
            sub,
            candidates=cand,
            similarity=sim,
            seeds=([0], [7]),
            query_node_weights=q_w,
        )
        assert isinstance(res, GraphMatchings) and len(res) == 1
        m = res[0]
        assert dict(zip(m.query_nodes.tolist(), m.target_nodes.tolist(), strict=True)) == {0: 3, 1: 2, 2: 1, 3: 0}
        # Node score: (2*2 + 1*1 + 1*1 + 1*1) * 0.5 = 3.5; Edge score: 3 edges * 2.0 = 6.0.
        assert np.isclose(m.node_score, 3.5)
        assert np.isclose(m.edge_score, 6.0)

    def test_match_pairs_label_similarity_zero_based_and_node_weights(self) -> None:
        # Sliced batch (`node_offsets[0] > 0`) with 0-based vocab IDs: g_a=[0,1,2,3], g_b=[3,2,4,0], H[1,4]=0.7.
        g0 = _chain_graph([9, 9])
        g_a = _chain_graph([1, 1, 1, 1])
        g_b = _chain_graph([1, 1, 1, 1])
        sub = Graphs.concat([g0, g_a, g_b])[1:]
        labels = np.array([0, 1, 2, 3, 3, 2, 4, 0], dtype=np.uint32)
        h_mat = CSRMatrix.from_coo(
            5,
            5,
            [0, 1, 1, 2, 3, 4, 4],
            [0, 1, 4, 2, 3, 1, 4],
            [1.0, 1.0, 0.7, 1.0, 1.0, 0.7, 1.0],
        )
        w_nodes = np.array([1.5, 2.0, 1.0, 1.0, 1.0, 1.0, 0.5, 2.0], dtype=np.float64)
        cand = CSRMatrix.from_coo(2, 2, [0], [1], [1.0])

        faq0 = SparseFAQ(node_weight=1.0, edge_weight=2.0, ignore_zero_labels=False)
        res = faq0(sub, candidates=cand, query_labels=labels, label_similarity=h_mat, query_node_weights=w_nodes)
        m = res[0]
        assert dict(zip(m.query_nodes.tolist(), m.target_nodes.tolist(), strict=True)) == {0: 3, 1: 2, 2: 1, 3: 0}
        # Node score: 1.5*2.0*1.0 + 2.0*0.5*0.7 + 1.0*1.0*1.0 + 1.0*1.0*1.0 = 5.7.
        assert np.isclose(m.node_score, 5.7)
        assert np.isclose(m.edge_score, 6.0)

        # With ignore_zero_labels=True, label 0 is skipped unless pinned by a seed (0 -> 7).
        res_ign = SparseFAQ(node_weight=1.0, edge_weight=2.0, ignore_zero_labels=True)(
            sub, candidates=cand, query_labels=labels, label_similarity=h_mat
        )
        assert 0 not in res_ign[0].query_nodes.tolist()
        res_pin = SparseFAQ(node_weight=1.0, edge_weight=2.0, ignore_zero_labels=True)(
            sub, candidates=cand, query_labels=labels, label_similarity=h_mat, seeds=([0], [7])
        )
        assert dict(zip(res_pin[0].query_nodes.tolist(), res_pin[0].target_nodes.tolist(), strict=True))[0] == 3

        # Exact-label mode with node weights scales matched labels by wu * wv.
        res_ex = faq0(sub, candidates=cand, query_labels=labels, query_node_weights=w_nodes)
        assert np.isclose(res_ex[0].node_score, 1.5 * 2.0 + 1.0 + 1.0)

        # Validation guards: mutually exclusive similarity/label_similarity, inactive labels, and invalid node weights.
        with pytest.raises(ValueError, match="simultaneously"):
            faq0(sub, candidates=cand, similarity=CSRMatrix.empty(8, 8), label_similarity=h_mat)
        with pytest.raises(ValueError, match="active node labels"):
            faq0(sub, candidates=cand, label_similarity=h_mat, node_mask=0)
        with pytest.raises(ValueError, match="finite non-negative"):
            faq0(sub, candidates=cand, query_labels=labels, query_node_weights=np.full(8, -1.0))


class TestSparseFAQCtrAndPersistence:
    def test_multi_channel_csr_and_pinned_seeds(self) -> None:
        # 5-node graph with two edge channels (ch0: directed cycle, ch1: chord 0->2).
        perm = np.array([2, 4, 0, 3, 1], dtype=np.int32)
        p_mat = CSRMatrix.from_coo(5, 5, np.arange(5), perm, np.ones(5))
        a0 = CSRMatrix.from_coo(5, 5, [0, 1, 2, 3, 4], [1, 2, 3, 4, 0], np.ones(5))
        a1 = CSRMatrix.from_coo(5, 5, [0, 2], [2, 4], [2.0, 1.5])
        b0 = p_mat.T @ a0 @ p_mat
        b1 = p_mat.T @ a1 @ p_mat

        # Ambiguous sparse candidate similarity (2 candidates per node) + 1 hard-pinned seed (0 -> perm[0]).
        sim_rows = np.repeat(np.arange(5, dtype=np.int32), 2)
        sim_cols = np.array(
            [
                perm[0],
                (perm[0] + 1) % 5,
                perm[1],
                (perm[1] + 2) % 5,
                perm[2],
                (perm[2] + 1) % 5,
                perm[3],
                (perm[3] + 1) % 5,
                perm[4],
                (perm[4] + 2) % 5,
            ],
            dtype=np.int32,
        )
        sim = CSRMatrix.from_coo(5, 5, sim_rows, sim_cols, np.ones(10) * 0.2)

        faq = SparseFAQ(node_weight=1.0, edge_weight=1.0, max_iter=30)
        res = faq.match_csr([a0, a1], [b0, b1], sim, channel_weights=[1.0, 2.0], seeds=([0], [int(perm[0])]))
        assert isinstance(res, GraphMatchings) and len(res) == 1
        m = res[0]
        assert np.array_equal(m.query_nodes, np.arange(5, dtype=np.int32))
        assert np.array_equal(m.target_nodes, perm)
        # Expected edge_score = 5*1.0 + 2.0*(4.0 + 2.25) = 17.5, node_score = 5*0.2 = 1.0
        assert np.isclose(m.edge_score, 17.5)
        assert np.isclose(m.node_score, 1.0)
        assert np.isclose(m.score, 18.5)

        res_so = faq.match_csr(
            [a0, a1], [b0, b1], sim, channel_weights=[1.0, 2.0], seeds=([0], [int(perm[0])]), score_only=True
        )
        assert isinstance(res_so, GraphMatchings) and len(res_so) == 1
        assert np.isclose(res_so.scores[0], m.score)
        assert len(res_so[0]) == 0
        assert len(faq.match_csr(CSRMatrix.empty(0, 0), CSRMatrix.empty(0, 0))) == 0

    def test_unconstrained_dense_fallback(self) -> None:
        # Asymmetric 5-node path + hub chord with unique degree signature; no similarity matrix (similarity=None).
        perm = np.array([3, 1, 4, 0, 2], dtype=np.int32)
        p_mat = CSRMatrix.from_coo(5, 5, np.arange(5), perm, np.ones(5))
        a = CSRMatrix.from_coo(5, 5, [0, 1, 2, 3, 0, 1], [1, 2, 3, 4, 2, 4], [1.0, 1.0, 1.0, 1.0, 2.0, 1.5])
        b = p_mat.T @ a @ p_mat

        res = SparseFAQ(max_iter=40, max_cardinality=True).match_csr(a, b, similarity=None, seeds=([0], [int(perm[0])]))
        assert isinstance(res, GraphMatchings) and len(res) == 1
        m = res[0]
        assert np.array_equal(m.query_nodes, np.arange(5, dtype=np.int32))
        assert np.array_equal(m.target_nodes, perm)
        assert np.isclose(m.edge_score, 1.0 + 1.0 + 1.0 + 1.0 + 4.0 + 2.25)

        # Also test unconstrained dense fallback via Graphs (`node_mask=0`).
        g1 = Graphs.from_coo(4, [0, 1, 2, 0], [1, 2, 3, 2], directed=False, expand_undirected=True)
        g2 = Graphs.from_coo(4, [3, 2, 1, 3], [2, 1, 0, 1], directed=False, expand_undirected=True)
        gm = SparseFAQ(max_iter=30, max_cardinality=True).match_pairs(g1, g2, node_mask=0)
        assert np.isclose(gm.edge_scores[0], 4.0)

    def test_end_to_end_pipeline_to_csr_leiden_bacz_and_arrow(self, tmp_path: Path) -> None:
        # Two distinct plasmid-like families (2 members each), end-to-end: Graphs -> SparseFAQ -> to_csr -> Leiden + .bacz + Arrow.
        g_fam1_a = _chain_graph([1, 2, 3, 4, 5], circular=True)
        g_fam1_b = _chain_graph([3, 4, 5, 1, 2, 99], circular=True)
        g_fam2_a = _chain_graph([11, 12, 13, 14], circular=True)
        g_fam2_b = _chain_graph([12, 13, 14, 11], circular=True)
        batch = Graphs.concat([g_fam1_a, g_fam1_b, g_fam2_a, g_fam2_b])

        matchings = SparseFAQ(node_weight=1.0, edge_weight=2.0)(batch)
        assert len(matchings) == 6  # C(4, 2) upper-triangle self pairs

        sim_csr = matchings.to_csr(len(batch), symmetric=True)
        clusters = LeidenClusterer(resolution=1.0).cluster(Graphs.from_csr(sim_csr))
        cids = clusters.cluster_ids
        assert cids[0] == cids[1] and cids[2] == cids[3] and cids[0] != cids[2]

        # Score-only batch mode produces identical scores with zero node tape.
        so = SparseFAQ(node_weight=1.0, edge_weight=2.0).match_pairs(batch, score_only=True)
        np.testing.assert_allclose(so.scores, matchings.scores)
        assert len(so.query_nodes) == 0

        # Arrow round-trip and `.bacz` BatchStore round-trip.
        assert GraphMatchings.from_arrow(matchings) == matchings
        store_path = tmp_path / "matchings.bacz"
        with BatchStore.from_batch(store_path, matchings) as store:
            assert store.to_batch() == matchings
            assert store[0] == matchings[0]
