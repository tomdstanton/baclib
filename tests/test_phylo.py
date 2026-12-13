r"""`PhyloTrees` Euler-RMQ LCA, rerooting, `kodama` `UPGMA`, `NeighborJoining`, and `RobinsonFouldsKernel` tests."""

import numpy as np

from baclib.phylo.inference import UPGMA, NeighborJoining, RobinsonFouldsKernel
from baclib.phylo.models import PhyloEdge, PhyloNode, PhyloTrees
from baclib.phylo.ranks import TaxonomicRank


class TestPhyloModelsAndInference:
    def test_phylo_node_edge_lca_subtree_and_collapse(self) -> None:
        node = PhyloNode(taxon_id=42, rank=TaxonomicRank.SPECIES, support=98, is_leaf=True)
        assert node.taxon_id == 42 and node.rank == TaxonomicRank.SPECIES and node.support == 98 and node.is_leaf

        edge = PhyloEdge(0, 1, branch_length=0.25, weight=3)
        assert np.isclose(edge.branch_length, 0.25, atol=1e-3) and edge.weight == 3

        # Root 0 -> (1 [GENUS] -> (3 [SPECIES], 4 [SPECIES]), 2 [GENUS] -> (5 [SPECIES]))
        parents = [-1, 0, 0, 1, 1, 2]
        tids = [1, 2, 3, 4, 5, 6]
        ranks = [
            int(TaxonomicRank.FAMILY),
            int(TaxonomicRank.GENUS),
            int(TaxonomicRank.GENUS),
            int(TaxonomicRank.SPECIES),
            int(TaxonomicRank.SPECIES),
            int(TaxonomicRank.SPECIES),
        ]
        bls = [0.0, 0.2, 0.3, 0.1, 0.1, 0.2]
        trees = PhyloTrees.from_parents(parents, taxon_ids=tids, ranks=ranks, branch_lengths=bls)

        assert trees.lca(3, 4) == 1
        assert trees.lca(3, 5) == 0
        assert trees.mrca([3, 4, 5]) == 0
        np.testing.assert_array_equal(trees.lineage(3), np.array([0, 1, 3], dtype=np.int32))

        ind = trees.induce([3, 4, 5])
        assert ind.total_nodes == 5

        collapsed = trees.collapse_to_rank(TaxonomicRank.GENUS)
        assert collapsed.total_nodes == 3

    def test_kodama_upgma_neighbor_joining_and_robinson_foulds(self) -> None:
        # Exact ultrametric 4-taxon distance matrix: ((1, 2):0.1, (3, 4):0.2) joined at height 0.5 -> d(1,2)=0.2, d(3,4)=0.4, d(1,3)=1.0
        u_dist = np.array(
            [
                [0.0, 0.2, 1.0, 1.0],
                [0.2, 0.0, 1.0, 1.0],
                [1.0, 1.0, 0.0, 0.4],
                [1.0, 1.0, 0.4, 0.0],
            ],
            dtype=np.float64,
        )
        t_upgma = UPGMA().infer(u_dist, taxon_ids=[1, 2, 3, 4])
        lf = np.flatnonzero(t_upgma.is_leaf)
        pat = t_upgma.patristic_distances(nodes=lf)
        order = np.argsort(t_upgma.taxon_ids[lf])
        pat_ord = pat[np.ix_(order, order)]
        np.testing.assert_allclose(pat_ord, u_dist, atol=2e-2)

        # Additive non-ultrametric 4-taxon quartet: (1:0.1, 2:0.4) --0.3-- (3:0.2, 4:0.5)
        a_dist = np.array(
            [
                [0.0, 0.5, 0.6, 0.9],
                [0.5, 0.0, 0.9, 1.2],
                [0.6, 0.9, 0.0, 0.7],
                [0.9, 1.2, 0.7, 0.0],
            ],
            dtype=np.float64,
        )
        t_nj = NeighborJoining(root_midpoint=True)(a_dist, taxon_ids=[1, 2, 3, 4])
        lf_nj = np.flatnonzero(t_nj.is_leaf)
        ord_nj = np.argsort(t_nj.taxon_ids[lf_nj])
        pat_nj = t_nj.patristic_distances(nodes=lf_nj)[np.ix_(ord_nj, ord_nj)]
        np.testing.assert_allclose(pat_nj, a_dist, atol=2e-2)

        # Unrooted Robinson-Foulds, outgroup rerooting, and midpoint rerooting
        rf = RobinsonFouldsKernel(unrooted=True, normalize=False)
        assert rf.pair_distance(t_upgma[0], t_nj[0]) == 0.0
        rerooted = t_nj.root_at_outgroup(int(lf_nj[0]))
        assert rf.pair_distance(t_nj[0], rerooted[0]) == 0.0
        mid_rooted = rerooted.root_at_midpoint()
        assert rf.pair_distance(t_nj[0], mid_rooted[0]) == 0.0

        t_swapped = UPGMA()(u_dist, taxon_ids=[1, 3, 2, 4])
        assert rf.pair_distance(t_upgma[0], t_swapped[0]) > 0.0
