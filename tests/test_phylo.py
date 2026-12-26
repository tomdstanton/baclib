r"""`PhyloTrees` Euler-RMQ LCA, rerooting, CSR `DistanceMatrices`, batched `UPGMA`/`NeighborJoining`, and `RobinsonFoulds` tests."""

from pathlib import Path

import numpy as np
import pytest

from baclib.io.bacz import BaczWriter
from baclib.io.store import BatchStore
from baclib.phylo.inference import UPGMA, NeighborJoining, RobinsonFoulds
from baclib.phylo.models import DistanceMatrices, PhyloEdge, PhyloNode, PhyloTrees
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

    def test_kodama_upgma_neighbor_joining_batched_and_robinson_foulds(self) -> None:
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
        dm_u = DistanceMatrices.from_dense(u_dist, taxon_ids=[1, 2, 3, 4])
        t_upgma = UPGMA()(dm_u)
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
        dm_a = DistanceMatrices.from_dense(a_dist, taxon_ids=[1, 2, 3, 4])
        t_nj = NeighborJoining(root_midpoint=True)(dm_a)
        lf_nj = np.flatnonzero(t_nj.is_leaf)
        ord_nj = np.argsort(t_nj.taxon_ids[lf_nj])
        pat_nj = t_nj.patristic_distances(nodes=lf_nj)[np.ix_(ord_nj, ord_nj)]
        np.testing.assert_allclose(pat_nj, a_dist, atol=2e-2)

        # Rayon-batched multi-matrix inference and lazy-sliced DistanceMatrices
        dm_both = DistanceMatrices.from_dense([u_dist, a_dist], taxon_ids=[[1, 2, 3, 4], [1, 2, 3, 4]])
        assert len(dm_both) == 2
        trees_u = UPGMA()(dm_both)
        assert len(trees_u) == 2 and trees_u[0:1] == t_upgma
        trees_nj = NeighborJoining(root_midpoint=True)(dm_both)
        assert len(trees_nj) == 2 and trees_nj[1:2] == t_nj
        assert NeighborJoining(root_midpoint=True)(dm_both[1:2]) == t_nj
        assert UPGMA()(DistanceMatrices.empty()) == PhyloTrees.empty()

        # Unrooted Robinson-Foulds Tool, outgroup rerooting, midpoint rerooting, and RF | UPGMA pipeline
        rf = RobinsonFoulds(unrooted=True, normalize=False)
        assert rf.pair_distance(t_upgma[0], t_nj[0]) == 0.0
        rerooted = t_nj.root_at_outgroup(int(lf_nj[0]))
        assert rf.pair_distance(t_nj[0], rerooted[0]) == 0.0
        mid_rooted = rerooted.root_at_midpoint()
        assert rf.pair_distance(t_nj[0], mid_rooted[0]) == 0.0

        t_swapped = UPGMA()(DistanceMatrices.from_dense(u_dist, taxon_ids=[1, 3, 2, 4]))
        assert rf.pair_distance(t_upgma[0], t_swapped[0]) > 0.0

        forest = PhyloTrees.concat([t_upgma, t_nj, t_swapped])
        rf_dms = rf(forest)
        assert isinstance(rf_dms, DistanceMatrices) and len(rf_dms) == 1
        rf_mat = rf_dms.to_dense(0)
        assert rf_mat.shape == (3, 3) and rf_mat[0, 1] == 0.0 and rf_mat[0, 2] > 0.0

        meta_tree = (rf | UPGMA())(forest)
        assert isinstance(meta_tree, PhyloTrees) and len(meta_tree) == 1

    def test_distance_matrices_csr_sparse_missing_and_bacz_store(self, tmp_path: Path) -> None:
        u_dist = np.array(
            [
                [0.0, 0.2, 1.0, 1.0],
                [0.2, 0.0, 1.0, 1.0],
                [1.0, 1.0, 0.0, 0.4],
                [1.0, 1.0, 0.4, 0.0],
            ],
            dtype=np.float64,
        )
        a_dist = np.array(
            [
                [0.0, 0.3, 0.8],
                [0.3, 0.0, 0.7],
                [0.8, 0.7, 0.0],
            ],
            dtype=np.float64,
        )
        dm_u = DistanceMatrices.from_dense(
            u_dist,
            taxon_ids=[10, 20, 30, 40],
            ranks=[int(TaxonomicRank.SPECIES)] * 4,
        )
        dm_a = DistanceMatrices.from_dense(a_dist, taxon_ids=[1, 2, 3])
        dm_cat = DistanceMatrices.concat([dm_u, dm_a])
        assert len(dm_cat) == 2
        np.testing.assert_allclose(dm_cat.to_dense(0), u_dist)
        np.testing.assert_allclose(dm_cat.to_dense(1), a_dist)
        np.testing.assert_array_equal(dm_cat[0].taxon_ids, np.array([10, 20, 30, 40], dtype=np.uint32))
        np.testing.assert_array_equal(dm_cat[0].ranks, np.full(4, int(TaxonomicRank.SPECIES), dtype=np.uint8))
        assert len(dm_cat[0].distances) == 6 and len(dm_cat[1].distances) == 3

        # Lossless float64 CSRMatrix interop
        csr_u = dm_u.to_csr()
        dm_u_rt = DistanceMatrices.from_csr(csr_u, taxon_ids=[10, 20, 30, 40], ranks=[int(TaxonomicRank.SPECIES)] * 4)
        assert dm_u_rt == dm_u

        # Sparse CSR distance matrix (max_distance drops pairs > 0.5)
        sparse = DistanceMatrices.from_dense(u_dist, taxon_ids=[1, 2, 3, 4], max_distance=0.5)
        assert sparse.total_nnz == 2
        dense_sparse = sparse.to_dense(0)
        assert (
            np.isnan(dense_sparse[0, 2]) and np.isclose(dense_sparse[0, 1], 0.2) and np.isclose(dense_sparse[2, 3], 0.4)
        )

        with pytest.raises(ValueError, match="missing_distance"):
            UPGMA()(sparse)
        with pytest.raises(ValueError, match="missing_distance"):
            NeighborJoining()(sparse)

        t_sparse_u = UPGMA(missing_distance=1.5)(sparse)
        t_sparse_nj = NeighborJoining(missing_distance=1.5)(sparse)
        assert len(t_sparse_u) == 1 and len(t_sparse_nj) == 1

        # .bacz BaczWriter / BatchStore random-access persistence
        bacz_path = tmp_path / "dists.bacz"
        with BaczWriter(bacz_path, DistanceMatrices, row_group_size=1) as writer:
            writer.write(dm_u)
            writer.write(dm_a)
        with BatchStore.open(bacz_path) as store:
            assert len(store) == 2
            assert store.to_batch() == dm_cat
            assert store[1:2] == dm_a
