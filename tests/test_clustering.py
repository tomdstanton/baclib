"""Unit tests for baclib.math.clustering PartitionComparisons and Clusters.compare."""

import pytest

from baclib.math.clustering import Clusters, PartitionComparison, PartitionComparisons


class TestPartitionComparisons:
    """Verify batched van Dongen split-join, BCubed, V-measure, ARI, and FMI calculations."""

    def test_empty_and_trivial_partitions(self) -> None:
        empty = Clusters.compare_labels([], [])
        assert isinstance(empty, PartitionComparisons)
        assert len(empty) == 1
        row = empty[0]
        assert isinstance(row, PartitionComparison)
        assert row.n_items == 0
        assert row.split_join == 0
        assert row.ari == 1.0
        assert row.bcubed_f1 == 1.0

        one = Clusters.compare_labels([7], [3])[0]
        assert one.n_items == 1
        assert one.split_join == 0
        assert one.ari == 1.0
        assert one.fmi == 1.0

        batch = Clusters.compare_labels(
            [[0, 0, 0], [0, 1, 2], [0, 1, 2]],
            [[5, 5, 5], [10, 20, 30], [0, 0, 0]],
        )
        assert len(batch) == 3
        assert batch[0].split_join == 0
        assert batch[0].ari == 1.0
        assert batch[0].v_measure == 1.0
        assert batch[1].split_join == 0
        assert batch[1].ari == 1.0
        assert batch[1].fmi == 1.0
        assert batch[2].split_error == 0
        assert batch[2].join_error == 2
        assert batch[2].ari == 0.0
        assert batch[2].fmi == 0.0

    def test_hand_calculated_split_and_join(self) -> None:
        # True clusters: {0, 1, 2}, {3, 4}; Pred clusters: {0, 1}, {2, 3, 4}
        # Contingency M = [[2, 1], [0, 2]]; split = 1, join = 1
        cmps = Clusters.compare_labels([0, 0, 0, 1, 1], [0, 0, 1, 1, 1])
        assert len(cmps) == 1
        res = cmps[0]
        assert res.n_items == 5
        assert res.n_true == 2
        assert res.n_pred == 2
        assert res.split_error == 1
        assert res.join_error == 1
        assert res.split_join == 2
        assert res.van_dongen_frac == pytest.approx(2 / 5)
        assert res.normalized_split_join == pytest.approx(2 / 10)
        assert res.purity == pytest.approx(4 / 5)
        assert res.inverse_purity == pytest.approx(4 / 5)
        assert res.bcubed_precision == pytest.approx(11 / 15)
        assert res.bcubed_recall == pytest.approx(11 / 15)
        assert res.bcubed_f1 == pytest.approx(11 / 15)
        assert res.ari == pytest.approx(1 / 6)
        assert res.fmi == pytest.approx(0.5)

    def test_batched_broadcast_and_unassigned_singletons(self) -> None:
        truth = [0, 0, -1, -1]
        preds = [[0, 0, 1, 2], [0, 0, 0, 0]]
        cmps = Clusters.compare_labels(truth, preds, unassigned_as_singletons=True)
        assert len(cmps) == 2
        assert cmps[0].n_true == 3
        assert cmps[0].n_pred == 3
        assert cmps[0].split_join == 0
        assert cmps[0].ari == pytest.approx(1.0)
        assert cmps[1].split_error == 0
        assert cmps[1].join_error == 2

        no_expand = Clusters.compare_labels(truth, [0, 0, 1, 2], unassigned_as_singletons=False)[0]
        assert no_expand.n_true == 2
        assert no_expand.split_error == 1
        assert no_expand.join_error == 0

        sliced = cmps[1:]
        assert len(sliced) == 1
        assert sliced[0].join_error == 2

        restored = PartitionComparisons.from_bytes(cmps.to_bytes())
        assert len(restored) == 2
        assert restored.split_joins.tolist() == [0, 2]

    def test_clusters_compare_method_and_errors(self) -> None:
        ref = Clusters.from_labels([0, 0, 1, 1, 2])
        pred_exact = Clusters.from_labels([10, 10, 20, 20, 30])
        pred_merged = Clusters.from_labels([0, 0, 0, 0, 0])

        single = ref.compare(pred_exact)
        assert len(single) == 1
        assert single[0].split_join == 0
        assert single[0].bcubed_f1 == pytest.approx(1.0)

        multi = ref.compare([pred_exact, pred_merged])
        assert len(multi) == 2
        assert multi.split_joins.tolist() == [0, 3]

        assert len(ref.compare([])) == 0

        short = Clusters.from_labels([0, 0, 1])
        with pytest.raises(ValueError, match="item counts differ"):
            ref.compare(short)

        padded = ref.compare(short, n_items=5)[0]
        assert padded.n_items == 5
        assert padded.split_error == 1
        assert padded.join_error == 0

        with pytest.raises(ValueError, match="equal length"):
            Clusters.compare_labels([0, 1], [0])
