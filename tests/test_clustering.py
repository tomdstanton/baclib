"""Tests for `PartitionComparisons`, `Clusters.compare`, `Seqs.deduplicate`, and sequence clusterers."""

from typing import Any

import numpy as np
import pytest

from baclib.graph.clustering import MarkovClusterer
from baclib.math.clustering import Clusters, PartitionComparison, PartitionComparisons
from baclib.math.sparse import CSRMatrix
from baclib.seq.align.anchors import AnchorFinder
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.clustering import AlignerClusterer, SeederClusterer, SketcherClusterer
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.kmers.sketches import FracMinHashSketcher, SketchDistancer
from baclib.seq.models import Seqs


class TestPartitionComparisons:
    """Verify batched van Dongen split-join, BCubed, V-measure, ARI, and FMI calculations."""

    def test_empty_trivial_and_hand_calculated(self) -> None:
        empty = Clusters.compare_labels([], [])
        assert isinstance(empty, PartitionComparisons) and len(empty) == 1
        row = empty[0]
        assert isinstance(row, PartitionComparison) and row.n_items == 0 and row.split_join == 0
        assert row.ari == 1.0 and row.bcubed_f1 == 1.0

        one = Clusters.compare_labels([7], [3])[0]
        assert one.n_items == 1 and one.split_join == 0 and one.ari == 1.0 and one.fmi == 1.0

        batch = Clusters.compare_labels([[0, 0, 0], [0, 1, 2], [0, 1, 2]], [[5, 5, 5], [10, 20, 30], [0, 0, 0]])
        assert len(batch) == 3
        assert batch[0].split_join == 0 and batch[0].ari == 1.0 and batch[0].v_measure == 1.0
        assert batch[1].split_join == 0 and batch[1].ari == 1.0 and batch[1].fmi == 1.0
        assert batch[2].split_error == 0 and batch[2].join_error == 2 and batch[2].ari == 0.0 and batch[2].fmi == 0.0

        # True: {0, 1, 2}, {3, 4}; Pred: {0, 1}, {2, 3, 4} -> M = [[2, 1], [0, 2]]; split = 1, join = 1
        cmps = Clusters.compare_labels([0, 0, 0, 1, 1], [0, 0, 1, 1, 1])
        res = cmps[0]
        assert len(cmps) == 1 and res.n_items == 5 and res.n_true == 2 and res.n_pred == 2
        assert res.split_error == 1 and res.join_error == 1 and res.split_join == 2
        assert res.van_dongen_frac == pytest.approx(2 / 5) and res.normalized_split_join == pytest.approx(2 / 10)
        assert res.purity == pytest.approx(4 / 5) and res.inverse_purity == pytest.approx(4 / 5)
        assert res.bcubed_precision == pytest.approx(11 / 15) and res.bcubed_recall == pytest.approx(11 / 15)
        assert (
            res.bcubed_f1 == pytest.approx(11 / 15)
            and res.ari == pytest.approx(1 / 6)
            and res.fmi == pytest.approx(0.5)
        )

    def test_batched_broadcast_singletons_and_clusters_compare(self) -> None:
        truth = [0, 0, -1, -1]
        cmps = Clusters.compare_labels(truth, [[0, 0, 1, 2], [0, 0, 0, 0]], unassigned_as_singletons=True)
        assert len(cmps) == 2 and cmps[0].n_true == 3 and cmps[0].n_pred == 3
        assert cmps[0].split_join == 0 and cmps[0].ari == pytest.approx(1.0)
        assert cmps[1].split_error == 0 and cmps[1].join_error == 2

        no_expand = Clusters.compare_labels(truth, [0, 0, 1, 2], unassigned_as_singletons=False)[0]
        assert no_expand.n_true == 2 and no_expand.split_error == 1 and no_expand.join_error == 0
        assert len(cmps[1:]) == 1 and cmps[1:][0].join_error == 2

        restored = PartitionComparisons.from_bytes(cmps.to_bytes())
        assert len(restored) == 2 and restored.split_joins.tolist() == [0, 2]

        ref = Clusters.from_labels([0, 0, 1, 1, 2])
        assert ref.n_items == 5
        pred_exact = Clusters.from_labels([10, 10, 20, 20, 30])
        pred_merged = Clusters.from_labels([0, 0, 0, 0, 0])
        single = ref.compare(pred_exact)
        assert len(single) == 1 and single[0].split_join == 0 and single[0].bcubed_f1 == pytest.approx(1.0)
        assert ref.compare([pred_exact, pred_merged]).split_joins.tolist() == [0, 3]
        assert len(ref.compare([])) == 0

        short = Clusters.from_labels([0, 0, 1])
        with pytest.raises(ValueError, match="item counts differ"):
            ref.compare(short)
        padded = ref.compare(short, n_items=5)[0]
        assert padded.n_items == 5 and padded.split_error == 1 and padded.join_error == 0
        with pytest.raises(ValueError, match="equal length"):
            Clusters.compare_labels([0, 1], [0])


class TestDedupAndSequenceClusterers:
    def test_seqs_deduplicate_exact_case_and_immutable_base(self) -> None:
        empty_u, empty_inv, empty_cnt = Seqs.empty().deduplicate()
        assert len(empty_u) == 0 and len(empty_inv) == 0 and len(empty_cnt) == 0

        raw = Seqs.from_parts(
            [b"s0", b"s1", b"s2", b"s3", b"s4", b"s5"], [b"ACGT", b"acgt", b"ACGT", b"TTTT", b"", b""]
        )
        uniq, inv, cnt = raw.deduplicate()
        assert len(uniq) == 4 and list(uniq.ids) == [b"s0", b"s1", b"s3", b"s4"]
        assert [bytes(uniq[i].seq) for i in range(len(uniq))] == [b"ACGT", b"acgt", b"TTTT", b""]
        assert np.array_equal(inv, np.array([0, 1, 0, 2, 3, 3], dtype=np.uint32))
        assert np.array_equal(cnt, np.array([2, 1, 1, 2], dtype=np.uint32)) and int(cnt.sum()) == len(raw)

        uniq_up, inv_up, cnt_up = raw.deduplicate(uppercase=True)
        assert [bytes(uniq_up[i].seq) for i in range(len(uniq_up))] == [b"ACGT", b"TTTT", b""]
        assert np.array_equal(inv_up, np.array([0, 0, 0, 1, 2, 2], dtype=np.uint32))
        assert np.array_equal(cnt_up, np.array([3, 1, 2], dtype=np.uint32))

        incoming = Seqs.from_parts([b"n0", b"n1", b"n2", b"n3"], [b"TTTT", b"GGGG", b"ACGT", b"GGGG"])
        merged, m_inv, m_cnt = incoming.deduplicate(base=uniq)
        assert len(merged) == len(uniq) + 1 and merged[: len(uniq)] == uniq
        assert bytes(merged[len(uniq)].id) == b"n1" and bytes(merged[len(uniq)].seq) == b"GGGG"
        assert np.array_equal(m_inv, np.array([2, 4, 0, 4], dtype=np.uint32))
        assert np.array_equal(m_cnt, np.array([1, 0, 1, 0, 2], dtype=np.uint32)) and int(m_cnt.sum()) == len(incoming)

        same, e_inv, e_cnt = Seqs.empty().deduplicate(base=uniq)
        assert same == uniq and len(e_inv) == 0 and np.array_equal(e_cnt, np.zeros(len(uniq), dtype=np.uint32))

    def test_self_scores_and_aligner_build_matrix_incremental_bmat(self) -> None:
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
        assert len(self_sc) == len(prots) and np.all(self_sc > 200)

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
        dense_full = h_full.to_dense()
        assert (
            h_full.shape == (6, 6)
            and np.allclose(h_full.diagonal(), np.ones(6))
            and np.allclose(dense_full, dense_full.T)
        )
        assert dense_full[0, 1] > 0.95 and dense_full[0, 2] > 0.90
        assert dense_full[3, 4] > 0.95 and dense_full[0, 3] == 0.0 and dense_full[0, 5] == 0.0

        base_p, new_p = prots[:4], prots[4:]
        h_cross = clust.build_matrix(new_p, base_p)
        h_inc = CSRMatrix.bmat(
            [
                [clust.build_matrix(base_p, include_diagonal=True), h_cross.T],
                [h_cross, clust.build_matrix(new_p, include_diagonal=True)],
            ]
        )
        assert (
            h_cross.shape == (2, 4)
            and h_inc.shape == h_full.shape
            and np.allclose(h_inc.to_dense(), dense_full, atol=1e-6)
        )

        h_k1 = clust.replace(max_neighbors=1).build_matrix(prots, include_diagonal=True)
        row_deg = np.diff(h_k1.indptr)
        assert np.allclose(h_k1.diagonal(), np.ones(6)) and np.all(row_deg <= 2) and row_deg[0] == 2
        assert clust.build_graph(prots).total_edges > 0 and len(clust.replace(greedy=True)(prots)) == 3

        metrics: tuple[AlignerClusterer.Metric, ...] = ("identity", "score", "bitscore")
        for metric in metrics:
            assert np.all(clust.replace(metric=metric).build_matrix(prots, include_diagonal=False).diagonal() == 0.0)
            assert np.all(clust.replace(metric=metric).build_matrix(prots, include_diagonal=True).diagonal() > 0.0)

    def test_seeder_sketcher_build_matrix_and_leiden_greedy(self) -> None:
        dna = Seqs.from_parts(
            [b"d0", b"d1", b"d2", b"d3"],
            [
                b"ACGT" * 16,
                b"ACGT" * 15 + b"ACGG",
                b"TTTTGGGGCCCCAAAA" * 4,
                b"TTTTGGGGCCCCAAAA" * 3 + b"TTTTGGGGCCCCAAAT",
            ],
        )
        sc = SeederClusterer(
            seeder=MinimizerSeeder(alphabet=Alphabet.DNA, k=9, w=1, canonical=False),
            metric="max_containment",
            min_shared=1,
            min_similarity=0.1,
            min_coverage=0.5,
        )
        sc_rt = SeederClusterer.from_bytes(sc.to_bytes())
        assert sc_rt == sc and type(sc_rt.metric) is str and type(sc_rt.coverage_mode) is str
        sm_self, sm_cross = sc.build_matrix(dna), sc.build_matrix(dna[2:], dna[:2])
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
        with pytest.raises(ValueError):
            SketcherClusterer(metric=bad_mash)
        km_self, km_cross = skc.build_matrix(dna), skc.build_matrix(dna[:2], dna[:2])
        assert km_self.shape == (4, 4) and np.allclose(km_self.diagonal(), np.ones(4))
        assert km_cross.shape == (2, 2) and km_cross.to_dense()[0, 0] == pytest.approx(1.0)

        a = Seqs.random(Alphabet.DNA, n_seqs=1, length=400, seed=11)[0].seq.tobytes()
        b = Seqs.random(Alphabet.DNA, n_seqs=1, length=400, seed=22)[0].seq.tobytes()
        a_mut, b_mut = bytearray(a), bytearray(b)
        a_mut[100] = ord("C") if a_mut[100] != ord("C") else ord("G")
        b_mut[200] = ord("T") if b_mut[200] != ord("T") else ord("A")
        seqs = Seqs.from_parts([b"a1", b"a2", b"b1", b"b2"], [a, bytes(a_mut), b, bytes(b_mut)])
        for cl in (
            SeederClusterer(seeder=MinimizerSeeder(k=11, w=3), min_shared=3),
            SketcherClusterer(greedy=True, min_similarity=0.5),
            AlignerClusterer(min_identity=0.9, greedy=False),
            AlignerClusterer(min_identity=0.9, graph_clusterer=MarkovClusterer(inflation=2.0)),
        ):
            clusters = cl(seqs)
            assert len(clusters) == 2
            cids = clusters.cluster_ids
            assert cids[0] == cids[1] and cids[2] == cids[3] and cids[0] != cids[2]

    def test_dna_default_matrix_and_reverse_strand_seeder_and_aligner_clustering(self) -> None:
        a = Seqs.random(Alphabet.DNA, n_seqs=1, length=400, seed=31)[0].seq.tobytes()
        b = Seqs.random(Alphabet.DNA, n_seqs=1, length=400, seed=41)[0].seq.tobytes()
        a_mut = bytearray(a)
        a_mut[150] = ord("C") if a_mut[150] != ord("C") else ord("G")
        a_rc = Seqs.from_parts([b"a_rc"], [bytes(a_mut)]).reverse_complement()[0].seq.tobytes()
        b_rc = Seqs.from_parts([b"b_rc"], [b]).reverse_complement()[0].seq.tobytes()
        seqs = Seqs.from_parts([b"a_fwd", b"a_rev", b"b_fwd", b"b_rev"], [a, a_rc, b, b_rc])

        # SeederClusterer defaults to SubstitutionMatrix.DNA on DNA/RNA and handles reverse-strand pairs
        sc_ungapped = SeederClusterer(
            seeder=MinimizerSeeder(alphabet=Alphabet.DNA, k=11, w=3, canonical=True),
            metric="ungapped_score",
            min_shared=3,
            min_similarity=100.0,
        )
        mat_u = sc_ungapped.build_matrix(seqs, include_diagonal=True)
        np.testing.assert_allclose(mat_u.diagonal(), SubstitutionMatrix.DNA.self_scores(seqs).astype(np.float64))
        dense_u = mat_u.to_dense()
        assert dense_u[0, 1] > 500.0 and dense_u[2, 3] > 500.0 and dense_u[0, 2] == 0.0
        cl_u = sc_ungapped(seqs)
        assert len(cl_u) == 2 and cl_u.cluster_ids[0] == cl_u.cluster_ids[1]
        assert cl_u.cluster_ids[2] == cl_u.cluster_ids[3] and cl_u.cluster_ids[0] != cl_u.cluster_ids[2]

        # Non-canonical seeder with explicit both_strands=True AnchorFinder also clusters reverse strands
        sc_noncanon = SeederClusterer(
            seeder=MinimizerSeeder(alphabet=Alphabet.DNA, k=11, w=3, canonical=False),
            anchor_finder=AnchorFinder(k=11, min_score=3, matrix=SubstitutionMatrix.DNA, both_strands=True),
            min_shared=3,
            min_similarity=0.3,
        )
        cl_nc = sc_noncanon(seqs)
        assert len(cl_nc) == 2 and cl_nc.cluster_ids[0] == cl_nc.cluster_ids[1]
        assert cl_nc.cluster_ids[2] == cl_nc.cluster_ids[3] and cl_nc.cluster_ids[0] != cl_nc.cluster_ids[2]

        # AlignerClusterer seeded reverse-strand greedy clustering (canonical and non-canonical seeders)
        for canon in (True, False):
            ac = AlignerClusterer(
                seeder=MinimizerSeeder(alphabet=Alphabet.DNA, k=11, w=3, canonical=canon),
                aligner=PairwiseAligner(matrix=SubstitutionMatrix.DNA, both_strands=True),
                min_identity=0.9,
                min_coverage=0.8,
                greedy=True,
            )
            cl_g = ac(seqs)
            assert len(cl_g) == 2 and cl_g.cluster_ids[0] == cl_g.cluster_ids[1]
            assert cl_g.cluster_ids[2] == cl_g.cluster_ids[3] and cl_g.cluster_ids[0] != cl_g.cluster_ids[2]
