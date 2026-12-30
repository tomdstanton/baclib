r"""`PhyloTrees` MRCA, rerooting, CSR `DistanceMatrices`, `UPGMA`/`NeighborJoining`, `RobinsonFoulds`, resampling, and Mashtree support tests."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from baclib.interval import Intervals, Strand
from baclib.io.bacz import BaczWriter
from baclib.io.newick import NewickReader, NewickWriter
from baclib.io.store import BatchStore
from baclib.math.resampling import Bootstrap, Jackknife
from baclib.phylo.inference import UPGMA, NeighborJoining, PhyloSupport, RobinsonFoulds, SupportAnnotator
from baclib.phylo.models import DistanceMatrices, PhyloNode, PhyloTrees
from baclib.phylo.ranks import TaxonomicRank
from baclib.pipeline import Pipeline
from baclib.seq.alphabet import Alphabet
from baclib.seq.kmers.sketches import ColoredSketches, MinHashSketcher, SketchDistancer
from baclib.seq.models import Seqs
from baclib.seq.reads.models import Reads

_U_DIST = np.array(
    [[0.0, 0.2, 1.0, 1.0], [0.2, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.4], [1.0, 1.0, 0.4, 0.0]], dtype=np.float64
)


def _mutate_mask(arr: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = arr.copy()
    if n := int(mask.sum()):
        bases = np.frombuffer(b"ACGT", dtype=np.uint8)
        out[mask] = bases[(np.searchsorted(bases, out[mask]) + rng.integers(1, 4, size=n)) & 3]
    return out


def _make_quartet_cohort() -> Reads:
    a1 = Seqs.random(Alphabet.DNA, n_seqs=1, length=6000, seed=101)[0].seq
    b1 = Seqs.random(Alphabet.DNA, n_seqs=1, length=6000, seed=202)[0].seq
    rng = np.random.default_rng(7)
    a2 = _mutate_mask(a1, rng.random(len(a1)) < 0.015, rng)
    b2 = _mutate_mask(b1, rng.random(len(b1)) < 0.015, rng)
    read_len, n_reads = 150, 600
    offs = np.arange(read_len, dtype=np.intp)
    batches: list[Reads] = []
    for name, genome in zip([b"A1", b"A2", b"B1", b"B2"], [a1, a2, b1, b2], strict=True):
        starts = rng.integers(0, len(genome) - read_len, size=n_reads)
        frags = genome[starts[:, None] + offs]
        err = rng.random(frags.shape) < 0.02
        mut = _mutate_mask(frags, err, rng)
        quals = np.where(err & (rng.random(frags.shape) < 0.5), np.uint8(5), np.uint8(35))
        batches.append(
            Reads.from_parts(
                [f"{name.decode()}_r{i}".encode("ascii") for i in range(n_reads)],
                [row.tobytes() for row in mut],
                [row.tobytes() for row in quals],
                run_name=name,
            )
        )
    return Reads.concat(batches)


def _rf_pair(rf: RobinsonFoulds, a: PhyloTrees, b: PhyloTrees) -> float:
    return float(rf(PhyloTrees.concat([a, b])).to_dense(0)[0, 1])


class TestPhyloModelsAndInference:
    def test_phylo_node_branch_lengths_mrca_subtree_and_collapse(self) -> None:
        node = PhyloNode(taxon_id=42, rank=TaxonomicRank.SPECIES, support=98, is_leaf=True)
        assert node.taxon_id == 42 and node.rank == TaxonomicRank.SPECIES and node.support == 98 and node.is_leaf

        # Exact float64 clonal branch lengths (2.5e-7) survive patristic distances and Newick round-trip
        clonal = PhyloTrees.from_parents([-1, 0, 0], taxon_ids=[0, 1, 2], branch_lengths=[0.0, 2.5e-7, 7.5e-7])
        np.testing.assert_allclose(clonal[0].branch_lengths, [2.5e-7, 7.5e-7], atol=1e-12)
        np.testing.assert_allclose(clonal.active_branch_lengths, [2.5e-7, 7.5e-7], atol=1e-12)
        np.testing.assert_allclose(clonal.patristic_distances(tips_only=True).to_dense(0)[0, 1], 1.0e-6, atol=1e-12)
        rt_clonal = NewickReader.parse_bytes(NewickWriter.to_bytes(clonal, taxa=[b"A", b"B"]), taxa=[b"A", b"B"])
        np.testing.assert_allclose(rt_clonal.patristic_distances(tips_only=True).to_dense(0)[0, 1], 1.0e-6, atol=1e-12)

        # Root 0 -> (1 [GENUS] -> (3 [SPECIES], 4 [SPECIES]), 2 [GENUS] -> (5 [SPECIES]))
        ranks = [
            int(TaxonomicRank.FAMILY),
            int(TaxonomicRank.GENUS),
            int(TaxonomicRank.GENUS),
            int(TaxonomicRank.SPECIES),
            int(TaxonomicRank.SPECIES),
            int(TaxonomicRank.SPECIES),
        ]
        trees = PhyloTrees.from_parents(
            [-1, 0, 0, 1, 1, 2],
            taxon_ids=[1, 2, 3, 4, 5, 6],
            ranks=ranks,
            branch_lengths=[0.0, 0.2, 0.3, 0.1, 0.1, 0.2],
        )
        assert trees.mrca([3, 4]) == 1 and trees.mrca([3, 5]) == 0 and trees.mrca([3, 4, 5]) == 0
        np.testing.assert_array_equal(trees.lineage(3), np.array([0, 1, 3], dtype=np.int32))
        assert trees.induce([3, 4, 5]).total_nodes == 5
        assert trees.collapse_to_rank(TaxonomicRank.GENUS).total_nodes == 3

    def test_kodama_upgma_neighbor_joining_batched_and_robinson_foulds(self) -> None:
        dm_u = DistanceMatrices.from_dense(_U_DIST, taxon_ids=[1, 2, 3, 4])
        t_upgma = UPGMA()(dm_u)
        pat_u = t_upgma.patristic_distances(tips_only=True)
        order = np.argsort(pat_u[0].taxon_ids)
        assert isinstance(pat_u, DistanceMatrices) and len(pat_u) == 1 and pat_u[0].n_nodes == 4
        np.testing.assert_allclose(pat_u.to_dense(0)[np.ix_(order, order)], _U_DIST, atol=1e-12)
        assert t_upgma.patristic_distances(tips_only=False)[0].n_nodes == t_upgma.total_nodes

        # Additive non-ultrametric 4-taxon quartet: (1:0.1, 2:0.4) --0.3-- (3:0.2, 4:0.5)
        a_dist = np.array(
            [[0.0, 0.5, 0.6, 0.9], [0.5, 0.0, 0.9, 1.2], [0.6, 0.9, 0.0, 0.7], [0.9, 1.2, 0.7, 0.0]], dtype=np.float64
        )
        t_nj = NeighborJoining(root_midpoint=True)(DistanceMatrices.from_dense(a_dist, taxon_ids=[1, 2, 3, 4]))
        pat_nj = t_nj.patristic_distances(tips_only=True)
        ord_nj = np.argsort(pat_nj[0].taxon_ids)
        np.testing.assert_allclose(pat_nj.to_dense(0)[np.ix_(ord_nj, ord_nj)], a_dist, atol=1e-12)

        dm_both = DistanceMatrices.from_dense([_U_DIST, a_dist], taxon_ids=[[1, 2, 3, 4], [1, 2, 3, 4]])
        assert len(dm_both) == 2 and len(UPGMA()(dm_both)) == 2 and UPGMA()(dm_both)[0:1] == t_upgma
        trees_nj = NeighborJoining(root_midpoint=True)(dm_both)
        assert (
            len(trees_nj) == 2 and trees_nj[1:2] == t_nj and NeighborJoining(root_midpoint=True)(dm_both[1:2]) == t_nj
        )
        pat_batch = trees_nj.patristic_distances(tips_only=True)
        assert len(pat_batch) == 2 and pat_batch[0].n_nodes == 4 and pat_batch[1].n_nodes == 4
        o0, o1 = np.argsort(pat_batch[0].taxon_ids), np.argsort(pat_batch[1].taxon_ids)
        np.testing.assert_allclose(pat_batch.to_dense(0)[np.ix_(o0, o0)], _U_DIST, atol=1e-12)
        np.testing.assert_allclose(pat_batch.to_dense(1)[np.ix_(o1, o1)], a_dist, atol=1e-12)
        assert UPGMA()(DistanceMatrices.empty()) == PhyloTrees.empty()

        rf = RobinsonFoulds(unrooted=True, normalize=False)
        assert _rf_pair(rf, t_upgma, t_nj) == 0.0
        lf_nj = np.flatnonzero(t_nj.is_leaf)
        rerooted = t_nj.root_at_outgroup(int(lf_nj[0]))
        assert _rf_pair(rf, t_nj, rerooted) == 0.0
        assert _rf_pair(rf, t_nj, rerooted.root_at_midpoint()) == 0.0

        batch_mid = trees_nj.root_at_midpoint()
        batch_og = trees_nj.root_at_outgroup(
            [int(np.flatnonzero(trees_nj[0:1].is_leaf)[0]), int(np.flatnonzero(trees_nj[1:2].is_leaf)[0])]
        )
        assert len(batch_mid) == 2 and len(batch_og) == 2
        assert _rf_pair(rf, trees_nj[0:1], batch_mid[0:1]) == 0.0 and _rf_pair(rf, trees_nj[1:2], batch_og[1:2]) == 0.0

        t_swapped = UPGMA()(DistanceMatrices.from_dense(_U_DIST, taxon_ids=[1, 3, 2, 4]))
        assert _rf_pair(rf, t_upgma, t_swapped) > 0.0
        assert _rf_pair(RobinsonFoulds(unrooted=True, normalize=True), t_upgma, t_swapped) == 1.0
        assert _rf_pair(RobinsonFoulds(unrooted=False, normalize=False), t_nj, rerooted) > 0.0
        norm_rooted = _rf_pair(RobinsonFoulds(unrooted=False, normalize=True), t_nj, rerooted)
        assert 0.0 < norm_rooted <= 1.0

        forest = PhyloTrees.concat([t_upgma, t_nj, t_swapped])
        rf_dms = rf(forest)
        rf_mat = rf_dms.to_dense(0)
        assert isinstance(rf_dms, DistanceMatrices) and len(rf_dms) == 1
        assert rf_mat.shape == (3, 3) and rf_mat[0, 1] == 0.0 and rf_mat[0, 2] > 0.0
        meta_tree = (rf | UPGMA())(forest)
        assert isinstance(meta_tree, PhyloTrees) and len(meta_tree) == 1

    def test_reroot_preserves_clade_support_values(self) -> None:
        u = PhyloNode.UNANNOTATED_SUPPORT
        tree = PhyloTrees.from_parents(
            [-1, 0, 0, 1, 1, 3, 3, 2, 2, 8, 8],
            taxon_ids=[0, 0, 0, 0, 3, 1, 2, 4, 0, 5, 6],
            supports=[u, 82, u, 91, u, u, u, u, 73, u, u],
            branch_lengths=[0.0, 0.2, 0.2, 1.0, 0.2, 0.5, 0.5, 0.2, 0.2, 0.3, 0.3],
        )
        rf_u = RobinsonFoulds(unrooted=True)
        for rerooted in (tree.root_at_outgroup(5), tree.root_at_midpoint()):
            assert _rf_pair(rf_u, tree, rerooted) == 0.0
            annotated = set(rerooted.supports[rerooted.supports < u].tolist())
            assert annotated == {73, 82, 91}
            assert bool(np.all(rerooted.supports[rerooted.is_leaf] == u))

    def test_distance_matrices_csr_sparse_missing_and_bacz_store(self, tmp_path: Path) -> None:
        a3_dist = np.array([[0.0, 0.3, 0.8], [0.3, 0.0, 0.7], [0.8, 0.7, 0.0]], dtype=np.float64)
        dm_u = DistanceMatrices.from_dense(_U_DIST, taxon_ids=[10, 20, 30, 40], ranks=[int(TaxonomicRank.SPECIES)] * 4)
        dm_a = DistanceMatrices.from_dense(a3_dist, taxon_ids=[1, 2, 3])
        dm_cat = DistanceMatrices.concat([dm_u, dm_a])
        assert len(dm_cat) == 2 and dm_cat[0].n_nodes == 4 and dm_cat[1].n_nodes == 3
        np.testing.assert_allclose(dm_cat.to_dense(0), _U_DIST)
        np.testing.assert_allclose(dm_cat.to_dense(1), a3_dist)
        np.testing.assert_array_equal(dm_cat[0].taxon_ids, np.array([10, 20, 30, 40], dtype=np.uint32))
        np.testing.assert_array_equal(dm_cat[0].ranks, np.full(4, int(TaxonomicRank.SPECIES), dtype=np.uint8))
        assert len(dm_cat[0].distances) == 6 and len(dm_cat[1].distances) == 3
        assert (
            DistanceMatrices.from_csr(dm_u.to_csr(), taxon_ids=[10, 20, 30, 40], ranks=[int(TaxonomicRank.SPECIES)] * 4)
            == dm_u
        )

        sparse = DistanceMatrices.from_dense(_U_DIST, taxon_ids=[1, 2, 3, 4], max_distance=0.5)
        dense_sparse = sparse.to_dense(0)
        assert (
            sparse.total_nnz == 2
            and np.isnan(dense_sparse[0, 2])
            and np.isclose(dense_sparse[0, 1], 0.2)
            and np.isclose(dense_sparse[2, 3], 0.4)
        )
        for tool in (UPGMA(), NeighborJoining()):
            with pytest.raises(ValueError, match="missing_distance"):
                tool(sparse)
        assert len(UPGMA(missing_distance=1.5)(sparse)) == 1 and len(NeighborJoining(missing_distance=1.5)(sparse)) == 1

        bacz_path = tmp_path / "dists.bacz"
        with BaczWriter(bacz_path, DistanceMatrices, row_group_size=1) as writer:
            writer.write(dm_u)
            writer.write(dm_a)
        with BatchStore.open(bacz_path) as store:
            assert len(store) == 2 and store.to_batch() == dm_cat and store[1:2] == dm_a


class TestResamplingAndMashtreeSupport:
    def test_bootstrap_and_jackknife_all_axes(self) -> None:
        iv = Intervals(
            starts=np.arange(0, 1000, 100, dtype=np.int32),
            ends=np.arange(50, 1050, 100, dtype=np.int32),
            strands=np.full(10, Strand.FORWARD, dtype=np.int8),
        )
        jk_rec = Jackknife(axis="records", drop=3, seed=5)(iv)
        assert len(jk_rec) == 7 and bool((jk_rec.starts[:-1] < jk_rec.starts[1:]).all())
        bt_rec = Bootstrap(axis="records", fraction=1.0, seed=5)(iv)
        assert len(bt_rec) == 10 and bt_rec == Bootstrap(axis="records", fraction=1.0, seed=5)(iv)

        seqs = Seqs.random(Alphabet.DNA, n_seqs=3, length=1500, seed=11)
        sk = MinHashSketcher(k=15, num_hashes=100)(seqs)
        csk = ColoredSketches.from_sketches(sk, names=seqs.ids)

        jk_sk = Jackknife(axis="elements", fraction=0.5, seed=13)(csk)
        assert isinstance(jk_sk, ColoredSketches) and jk_sk.lengths.tolist() == [50, 50, 50]
        assert all(
            bool((jk_sk[i].hashes[:-1] < jk_sk[i].hashes[1:]).all()) and len(jk_sk[i].color_ids) == 50 for i in range(3)
        )

        bt_sk = Bootstrap(axis="elements", fraction=1.0, seed=13)(sk)
        assert all(
            40 <= len(bt_sk[i]) <= 100 and bool((bt_sk[i].hashes[:-1] < bt_sk[i].hashes[1:]).all()) for i in range(3)
        )

        msa = Seqs.from_parts([b"s0", b"s1"], [b"AAAAACCCCC", b"AAAAAGGGGG"])
        bt_col = Bootstrap(axis="columns", seed=17)(msa)
        s0_b, s1_b = bt_col[0].seq, bt_col[1].seq
        assert bt_col.lengths.tolist() == [10, 10]
        assert bool(np.all(((s0_b == ord("A")) & (s1_b == ord("A"))) | ((s0_b == ord("C")) & (s1_b == ord("G")))))
        jk_col = Jackknife(axis="columns", fraction=0.5, seed=17)(msa)
        s0_j, s1_j = jk_col[0].seq, jk_col[1].seq
        assert jk_col.lengths.tolist() == [5, 5]
        assert bool(np.all(((s0_j == ord("A")) & (s1_j == ord("A"))) | ((s0_j == ord("C")) & (s1_j == ord("G")))))

        jk_pad = Jackknife(axis="columns", fraction=0.5, seed=17)(msa.pad())
        assert jk_pad.width == 5 and jk_pad.lengths.tolist() == [5, 5]

        unequal = Seqs.from_parts([b"a", b"b"], [b"ACGT", b"ACG"])
        for resampler in (Bootstrap(axis="columns"), Jackknife(axis="columns")):
            with pytest.raises(ValueError, match="equal length"):
                resampler(unequal)
        for resampler in (Bootstrap(axis="seeds"), Jackknife(axis="seeds")):
            with pytest.raises(ValueError, match="estimator"):
                resampler(seqs)
        with pytest.raises(ValueError, match="seed"):
            Bootstrap(estimator=SketchDistancer(), axis="seeds", n_replicates=2)
        with pytest.raises(ValueError, match="seed"):
            Jackknife(estimator=SketchDistancer(), axis="seeds", n_replicates=2)
        with pytest.raises(ValueError, match="drop"):
            Jackknife(axis="columns", drop=0)
        with pytest.raises(ValueError, match="fraction"):
            Jackknife(axis="columns", fraction=0.0)

    def test_mashtree_jackknife_bootstrap_support_and_partial_taxa(self, tmp_path: Path) -> None:
        cohort = _make_quartet_cohort()
        support_stage = PhyloSupport(
            estimator=SketchDistancer(k=15) | NeighborJoining(),
            resampler=Jackknife(axis="elements", fraction=0.5, n_replicates=20, seed=7),
        )
        assert support_stage.input_type is SketchDistancer.input_type and support_stage.output_type is PhyloTrees
        jk_pipe = (
            MinHashSketcher(k=15, num_hashes=400, min_count="auto", min_base_qual=20, group_by="run") | support_stage
        )
        assert jk_pipe.input_type is Seqs and jk_pipe.output_type is PhyloTrees
        jk_tree = jk_pipe(cohort)
        annotated_vals = jk_tree.supports[jk_tree.supports < PhyloNode.UNANNOTATED_SUPPORT]
        assert len(jk_tree) == 1 and len(annotated_vals) >= 1 and int(annotated_vals.max()) == 100
        assert bool(np.all(jk_tree.supports[jk_tree.is_leaf] == PhyloNode.UNANNOTATED_SUPPORT))

        nwk = NewickWriter.to_bytes(jk_tree, taxa=cohort.run_names)
        assert all(name in nwk for name in (b"A1", b"A2", b"B1", b"B2", b"100"))

        p_path = tmp_path / "mashtree.bacz"
        jk_pipe.save(p_path)
        restored = Pipeline.load(p_path)
        assert restored == jk_pipe and restored(cohort) == jk_tree

        boot_pipe = PhyloSupport(
            estimator=MinHashSketcher(k=15, num_hashes=400, min_count="auto", group_by="run")
            | SketchDistancer(k=15)
            | NeighborJoining(),
            resampler=Bootstrap(axis="seeds", n_replicates=10, seed=11),
        )
        boot_tree = boot_pipe(cohort)
        assert len(boot_tree) == 1 and _rf_pair(RobinsonFoulds(unrooted=True), jk_tree, boot_tree) == 0.0
        assert int(boot_tree.supports[boot_tree.supports < PhyloNode.UNANNOTATED_SUPPORT].max()) == 100

        with pytest.raises(TypeError, match="Tool instance"):
            PhyloSupport(estimator=cast(Any, "not_a_tool"), resampler=Jackknife(axis="elements"))
        with pytest.raises(TypeError, match="unary Batch input"):
            PhyloSupport(estimator=cast(Any, SupportAnnotator()), resampler=Jackknife(axis="elements"))
        with pytest.raises(TypeError, match="must output PhyloTrees"):
            PhyloSupport(estimator=cast(Any, SketchDistancer()), resampler=Jackknife(axis="elements"))
        with pytest.raises(TypeError, match="Resampler instance"):
            PhyloSupport(estimator=NeighborJoining(), resampler=cast(Any, "not_a_resampler"))
        with pytest.raises(TypeError, match="must output PhyloTrees"):
            PhyloSupport(estimator=NeighborJoining(), resampler=Bootstrap(estimator=SketchDistancer(), n_replicates=2))

        t_ref = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 2, 3, 4])
        t_reroot = t_ref.root_at_outgroup(3)
        t_alt = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 3, 2, 4])
        reps = PhyloTrees.concat([t_reroot, t_reroot, t_alt])
        assert SupportAnnotator(unrooted=True).bind_targets(reps)(t_ref).supports[1:3].tolist() == [67, 67]
        assert int(SupportAnnotator(unrooted=False)(t_ref, reps).supports[1:3].min()) < 67

        t5 = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2, 6, 6], taxon_ids=[0, 0, 0, 1, 2, 3, 0, 4, 5])
        gene_a = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 2, 3, 4])
        gene_b = PhyloTrees.from_parents([-1, 0, 0, 1, 1, 2, 2], taxon_ids=[0, 0, 0, 1, 3, 4, 5])
        partial = SupportAnnotator(unrooted=True)(t5, PhyloTrees.concat([gene_a, gene_b]))
        assert int(partial.supports[1]) == 100 and int(partial.supports[6]) == 100
