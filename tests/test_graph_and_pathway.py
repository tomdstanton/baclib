r"""CSR `Graphs`, native 3-phase `LeidenClusterer`, `MarkovClusterer`, `GreedyCoverClusterer`, `ReactionCatalog`, `Pathways`, and shared-field `Graphs` tests."""

from dataclasses import field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from baclib.graph.clustering import (
    GraphClusterer,
    GreedyCoverClusterer,
    LeidenClusterer,
    MarkovClusterer,
)
from baclib.graph.models import Edge, Graph, Graphs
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
from baclib.io.bacz import BaczWriter
from baclib.io.store import BatchStore
from baclib.math.sparse import CSRMatrix
from baclib.seq.alphabet import GeneticCode
from baclib.seq.codons import CodonDeltas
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
        assert Graphs.from_arrow(g) == g and g[0].n_nodes == 12
        leiden = LeidenClusterer(resolution=1.0, objective="modularity", weighted=True, seed=42)
        cl = leiden(g)
        cids = cl.cluster_ids
        assert (
            len(cl) == 2
            and cl.n_items == 12
            and len(set(cids[:6].tolist())) == 1
            and len(set(cids[6:].tolist())) == 1
            and cids[0] != cids[6]
        )

        q_vals = GraphClusterer.modularity(g, cl, resolution=1.0, weighted=True)
        assert float(q_vals[0]) > 0.35

        np.testing.assert_array_equal(cl.cluster_ids, leiden(g).cluster_ids)

        cpm_engine = LeidenClusterer(resolution=0.5, objective="cpm", seed=42)
        cpm_rt = LeidenClusterer.from_bytes(cpm_engine.to_bytes())
        assert cpm_rt == cpm_engine and type(cpm_rt.objective) is str and cpm_rt.objective == "cpm"
        assert len(cpm_engine(g)) == 2

        for bad in ("CPM", "invalid", 0):
            bad_obj: Any = bad
            with pytest.raises(ValueError):
                LeidenClusterer(objective=bad_obj)

        assert len(GreedyCoverClusterer()(g, priorities=np.arange(12, dtype=np.int64))) == 2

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

        mcl = MarkovClusterer(inflation=2.0, loop_weight=1.0, max_neighbors=8, prune_threshold=1e-4, weighted=True)
        cl_hi, cl_lo = mcl(g_hi), mcl(g_lo)
        for cl in (cl_hi, cl_lo):
            cids = cl.cluster_ids
            assert len(set(cids[:5].tolist())) == 1 and len(set(cids[6:11].tolist())) == 1
            assert cids[0] != cids[6] and cids[11] not in (cids[0], cids[6])

        assert len(mcl(Graphs.concat([g_hi, g_lo]))) == len(cl_hi) + len(cl_lo)
        assert g_hi.to_csr(weighted=True, drop_self_loops=True).values.max() == 1000.0
        assert g_hi.to_csr(weighted=False, drop_self_loops=True).values.max() == 1.0
        rand_g = Graphs.random(2, n_nodes=5, p=0.4, seed=7)
        assert len(rand_g) == 2 and rand_g[0].n_nodes == 5 and rand_g == Graphs.random(2, n_nodes=5, p=0.4, seed=7)

        cl_cpm = LeidenClusterer(resolution=200.0, objective="cpm", theta=0.005, n_iterations=3, seed=7)(g_hi)
        cids_cpm = cl_cpm.cluster_ids
        assert len(set(cids_cpm[:5].tolist())) == 1 and len(set(cids_cpm[6:11].tolist())) == 1
        assert cids_cpm[0] != cids_cpm[6] and cids_cpm[11] not in (cids_cpm[0], cids_cpm[6])

    def test_pan_graphs_shared_csr_and_codon_deltas_arrow_and_store(self, tmp_path: Path) -> None:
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

        rt_arrow = _PanGraphs.from_arrow(pan)
        assert rt_arrow == pan and rt_arrow.homology == hom and rt_arrow.alleles.to_seqs() == cds
        assert len(_PanGraphs.from_arrow(_PanGraphs.empty())) == 0
        assert _PanGraphs.from_bytes(pan.to_bytes()) == pan

        store_path = tmp_path / "pan.bacz"
        with BaczWriter(store_path, _PanGraphs, row_group_size=1) as w:
            w.write(pan[:1])
            w.write(pan[1:])
        with BatchStore.open(store_path) as st:
            assert len(st) == 2
            loaded = st[:]
            assert loaded == pan and loaded.homology == hom and loaded.alleles.to_seqs() == cds


class TestReactionCatalogAndPathways:
    def test_dnf_reaction_catalog_pathway_completeness_and_scope(self) -> None:
        clauses = ReactionCatalog.parse_dnf_bytes(b"(K00844,K25026) K01810+K00850 -K99999")
        assert [b"K00844"] in clauses and [b"K01810", b"K00850"] in clauses

        cat = ReactionCatalog.from_dnf(
            reaction_codes=[b"R00001", b"R00002"],
            catalyst_codes=[b"K01", b"K02", b"K03"],
            reaction_complexes=[[[b"K01"]], [[b"K02", b"K03"]]],
        )
        np.testing.assert_array_equal(cat([b"K01", b"K02"]), np.array([True, False]))
        np.testing.assert_array_equal(cat([b"K01", b"K02", b"K03"]), np.array([True, True]))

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
        assert (
            pw_rt.compound_codes.tolist() == [b"C00001", b"C00002", b"C00003"]
            and pw_rt.reactions == cat
            and pw_rt == pw
        )

        assert np.isclose(float(pw.completeness([b"K01"])[0]), 0.5)
        assert np.isclose(float(pw.completeness([b"K01", b"K02", b"K03"])[0]), 1.0)
        np.testing.assert_array_equal(pw.scope([b"C00001"], catalysts=[b"K01"]), np.array([True, True, False]))
        np.testing.assert_array_equal(
            pw.scope([b"C00001"], catalysts=[b"K01", b"K02", b"K03"]), np.array([True, True, True])
        )

        merged = Pathways.concat([pw, pw], _copy_single=True)
        assert len(merged) == 2 and len(merged.compound_codes) == 3
