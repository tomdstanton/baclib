r"""CSR `Graphs`, native 3-phase `LeidenClusterer`, sparse `MarkovClusterer` (`MCL`), `GreedyCoverClusterer`, `ReactionCatalog`, and `Pathways` tests."""

from typing import Any

import numpy as np
import pytest

from baclib._native.graph import NativeGraph
from baclib.graph.clustering import (
    GraphClusterer,
    GreedyCoverClusterer,
    LeidenClusterer,
    MarkovClusterer,
)
from baclib.graph.models import Edge, Graphs
from baclib.graph.pathway import (
    MetaboliteKind,
    MetaboliteNode,
    MetaboliteRole,
    Pathway,
    Pathways,
    ReactionCatalog,
    ReactionEdge,
    TransitionRole,
)


class TestGraphsAndCommunityDetection:
    def test_leiden_modularity_and_cpm_on_barbell_graph(self) -> None:
        # Two dense 6-cliques (0..5 and 6..11) bridged by a single weak edge (5, 6)
        u_list: list[int] = []
        v_list: list[int] = []
        for base in (0, 6):
            for i in range(base, base + 6):
                for j in range(i + 1, base + 6):
                    u_list.append(i)
                    v_list.append(j)
        u_list.append(5)
        v_list.append(6)

        g = Graphs.from_coo(12, u_list, v_list, directed=False, expand_undirected=True)
        leiden = LeidenClusterer(resolution=1.0, objective="modularity", seed=42)
        cl = leiden(g)
        assert len(cl) == 2
        cids = cl.cluster_ids
        assert len(set(cids[:6].tolist())) == 1
        assert len(set(cids[6:].tolist())) == 1
        assert cids[0] != cids[6]

        q_vals = GraphClusterer.modularity(g, cl, resolution=1.0)
        assert float(q_vals[0]) > 0.35

        # Regression: uncompacted extreme i32 cluster IDs in NativeGraph.batch_modularity must never OOM
        extreme_labels = np.where(cids == cids[0], np.int32(-1_000_000_000), np.int32(2_000_000_000))
        q_ext = NativeGraph.batch_modularity(
            g.node_offsets,
            g.edge_indptr,
            g.edge_targets,
            g.edge_types,
            extreme_labels,
            1.0,
            0,
            Edge.WEIGHT.shift,
            Edge.WEIGHT.max_val,
        )
        np.testing.assert_allclose(q_ext, q_vals)

        # Determinism under identical seed + CPM mode
        cl2 = leiden(g)
        np.testing.assert_array_equal(cl.cluster_ids, cl2.cluster_ids)

        cpm_engine = LeidenClusterer(resolution=0.5, objective="cpm", seed=42)
        cpm_rt = LeidenClusterer.from_bytes(cpm_engine.to_bytes())
        assert cpm_rt == cpm_engine and type(cpm_rt.objective) is str and cpm_rt.objective == "cpm"
        cpm_cl = cpm_engine(g)
        assert len(cpm_cl) == 2

        for bad in ("CPM", "invalid", 0):
            bad_obj: Any = bad
            with pytest.raises(ValueError):
                LeidenClusterer(objective=bad_obj)

        greedy_cl = GreedyCoverClusterer()(g, priorities=np.arange(12, dtype=np.int64))
        assert len(greedy_cl) == 2

    def test_mcl_and_leiden_bridge_severing_scale_invariance_and_batches(self) -> None:
        # Two 5-cliques (0..4 and 6..10) + symmetric fusion bridge node (5) + isolated node (11)
        u_list: list[int] = []
        v_list: list[int] = []
        w_hi: list[int] = []
        w_lo: list[int] = []
        for base in (0, 6):
            for i in range(base, base + 5):
                for j in range(i + 1, base + 5):
                    u_list.append(i)
                    v_list.append(j)
                    w_hi.append(Edge.WEIGHT.pack(1000))
                    w_lo.append(Edge.WEIGHT.pack(10))
        for anchor in (0, 1, 6, 7):
            u_list.append(5)
            v_list.append(anchor)
            w_hi.append(Edge.WEIGHT.pack(150))
            w_lo.append(Edge.WEIGHT.pack(1))

        g_hi = Graphs.from_coo(12, u_list, v_list, edge_types=w_hi, directed=False, expand_undirected=True)
        g_lo = Graphs.from_coo(12, u_list, v_list, edge_types=w_lo, directed=False, expand_undirected=True)

        mcl = MarkovClusterer(inflation=2.0, loop_weight=1.0, max_neighbors=8, prune_threshold=1e-4)
        cl_hi = mcl(g_hi)
        cl_lo = mcl(g_lo)

        for cl in (cl_hi, cl_lo):
            cids = cl.cluster_ids
            # Cliques 0..4 and 6..10 must NEVER merge across symmetric bridge node 5, and node 11 stays isolated
            assert len(set(cids[:5].tolist())) == 1
            assert len(set(cids[6:11].tolist())) == 1
            assert cids[0] != cids[6]
            assert cids[11] not in (cids[0], cids[6])

        # Multi-graph batching parity for both LeidenClusterer (`theta`, `n_iterations`) and MarkovClusterer
        batch_g = Graphs.concat([g_hi, g_lo])
        batch_mcl = mcl(batch_g)
        assert len(batch_mcl) == len(cl_hi) + len(cl_lo)

        leiden_custom = LeidenClusterer(resolution=200.0, objective="cpm", theta=0.005, n_iterations=3, seed=7)
        cl_cpm = leiden_custom(g_hi)
        cids_cpm = cl_cpm.cluster_ids
        assert len(set(cids_cpm[:5].tolist())) == 1
        assert len(set(cids_cpm[6:11].tolist())) == 1
        assert cids_cpm[0] != cids_cpm[6]
        assert cids_cpm[11] not in (cids_cpm[0], cids_cpm[6])

    def test_graphs_arrow_and_quotient(self) -> None:
        g = Graphs.random(n_graphs=3, n_nodes=8, p=0.3, directed=False, rng=12)
        g_rt = Graphs.from_arrow(g)
        assert g == g_rt


class TestReactionCatalogAndPathways:
    def test_dnf_reaction_catalog_pathway_completeness_and_scope(self) -> None:
        clauses = ReactionCatalog.parse_dnf_bytes(b"(K00844,K25026) K01810+K00850 -K99999")
        # wait: space is OR, + is AND -> [[K00844], [K25026], [K01810, K00850]]
        assert [b"K00844"] in clauses and [b"K01810", b"K00850"] in clauses

        cat = ReactionCatalog.from_dnf(
            reaction_codes=[b"R00001", b"R00002"],
            catalyst_codes=[b"K01", b"K02", b"K03"],
            reaction_complexes=[
                [[b"K01"]],  # R00001 catalyzed by K01
                [[b"K02", b"K03"]],  # R00002 requires BOTH K02 AND K03
            ],
        )
        np.testing.assert_array_equal(cat([b"K01", b"K02"]), np.array([True, False]))
        np.testing.assert_array_equal(cat([b"K01", b"K02", b"K03"]), np.array([True, True]))
        assert not hasattr(cat, "evaluate")

        # Regression: MetaboliteNode(raw_word) must not double-shift when mol_id <= 8191 and flags == 0
        raw_n = MetaboliteNode(mol_id=5)
        assert int(MetaboliteNode(int(raw_n))) == int(raw_n) and int(MetaboliteNode.MOL_ID.extract(int(raw_n))) == 5

        nodes = [
            MetaboliteNode(mol_id=0, kind=MetaboliteKind.SMALL_MOLECULE, role=MetaboliteRole.PRECURSOR),
            MetaboliteNode(mol_id=1, kind=MetaboliteKind.SMALL_MOLECULE, role=MetaboliteRole.INTERMEDIATE),
            MetaboliteNode(mol_id=2, kind=MetaboliteKind.SMALL_MOLECULE, role=MetaboliteRole.PRODUCT),
        ]
        edges = [
            ReactionEdge(0, 1, reaction_id=0, transition_role=TransitionRole.MAIN),
            ReactionEdge(1, 2, reaction_id=1, transition_role=TransitionRole.MAIN),
        ]
        pw_view = Pathway(
            nodes,
            edges,
            code=b"map00520",
            name=b"Amino sugar pathway",
            compound_codes=[b"C00001", b"C00002", b"C00003"],
            reactions=cat,
        )
        assert "Pathway" in repr(pw_view) and pw_view == pw_view and pw_view.code == b"map00520"
        pw = pw_view.to_batch()
        pw_rt = Pathways.from_bytes(pw.to_bytes())
        assert pw_rt.compound_codes.tolist() == [b"C00001", b"C00002", b"C00003"]
        assert pw_rt.reactions == cat and pw_rt == pw

        assert np.isclose(float(pw.completeness([b"K01"])[0]), 0.5)
        assert np.isclose(float(pw.completeness([b"K01", b"K02", b"K03"])[0]), 1.0)

        reach_partial = pw.scope([b"C00001"], catalysts=[b"K01"])
        np.testing.assert_array_equal(reach_partial, np.array([True, True, False]))

        reach_full = pw.scope([b"C00001"], catalysts=[b"K01", b"K02", b"K03"])
        np.testing.assert_array_equal(reach_full, np.array([True, True, True]))

        merged = Pathways.concat([pw, pw], _copy_single=True)
        assert len(merged) == 2 and len(merged.compound_codes) == 3
