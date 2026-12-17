r"""Ragged Structure-of-Arrays partition containers and external clustering comparison metrics.

This module defines `baclib`'s canonical representation for flat partitions of sequences,
orthologs, genomes, or graph vertices, [`Clusters`][baclib.math.clustering.Clusters]
(with scalar cursor [`Cluster`][baclib.math.clustering.Cluster]), alongside vectorized
contingency-table partition evaluation in
[`PartitionComparisons`][baclib.math.clustering.PartitionComparisons]
(and cursor [`PartitionComparison`][baclib.math.clustering.PartitionComparison]).

In microbial genomics, comparing two partitions $T = \{T_1, \dots, T_{K_T}\}$ and
$P = \{P_1, \dots, P_{K_P}\}$ over $N$ items arises constantly when benchmarking
pangenome gene-family clustering (e.g., ortholog groups for `dnaA`, `recA`, `wzy`),
comparing Leiden/MCL graph communities against reference COG/KEGG families, or measuring
concordance between k-mer genome clusters and taxonomic species boundaries.

From the sparse contingency table $m_{ij} = |T_i \cap P_j|$ with marginals
$a_i = |T_i|$ and $b_j = |P_j|$, [`Clusters.compare_labels`][baclib.math.clustering.Clusters.compare_labels]
and [`Clusters.compare`][baclib.math.clustering.Clusters.compare] evaluate four
complementary families of external metrics in $O(N \log N)$ time without constructing a
dense $K_T \times K_P$ matrix:

- **Set-matching / split-join distances**: over-splitting error, over-joining error,
  van Dongen split-join distance $\text{SJ}(T, P)$, purity, and inverse purity.
- **Item-level precision/recall**: BCubed precision, recall, and $F_1$.
- **Information-theoretic agreement**: homogeneity $h = I(T; P) / H(T)$, completeness
  $c = I(T; P) / H(P)$, and V-measure $V = \frac{2 I(T; P)}{H(T) + H(P)}$ (identical to
  arithmetic-mean Normalized Mutual Information $\text{NMI}$, complementing Variation of
  Information $\text{VI}(T, P) = H(T \mid P) + H(P \mid T)$).
- **Pair-counting indices**: chance-corrected Adjusted Rand Index ($\text{ARI}$) and
  Fowlkes–Mallows Index ($\text{FMI}$).

Examples:
    ```python
    import numpy as np
    from baclib.math.clustering import Clusters

    truth = Clusters.from_labels([0, 0, 0, 1, 1, 2])
    pred = Clusters.from_labels([10, 10, 20, 20, 20, 30])
    cmp = truth.compare(pred)[0]
    assert cmp.n_items == 6 and cmp.n_true == 3 and cmp.n_pred == 3
    assert cmp.split_error == 1 and cmp.join_error == 1
    assert 0.0 < cmp.ari < 1.0 and 0.0 < cmp.v_measure < 1.0
    ```
"""

from collections.abc import Sequence
from dataclasses import field
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.loader import Native
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


class PartitionComparison(View["PartitionComparisons"]):
    r"""Zero-copy scalar cursor for one partition-pair row in [`PartitionComparisons`][baclib.math.clustering.PartitionComparisons].

    Exposes all 18 contingency-table evaluation metrics (counts, split-join errors,
    purity, BCubed, homogeneity/completeness/V-measure, ARI, and FMI) as zero-copy
    `Column` descriptors backed by the parent batch.
    """

    __slots__ = ()
    _batch: PartitionComparisons
    n_items: Column[int] = Column("n_items", int)
    n_true: Column[int] = Column("n_true", int)
    n_pred: Column[int] = Column("n_pred", int)
    split_error: Column[int] = Column("split_errors", int)
    join_error: Column[int] = Column("join_errors", int)
    split_join: Column[int] = Column("split_joins", int)
    van_dongen_frac: Column[float] = Column("van_dongen_fracs", float)
    normalized_split_join: Column[float] = Column("normalized_split_joins", float)
    purity: Column[float] = Column("purities", float)
    inverse_purity: Column[float] = Column("inverse_purities", float)
    bcubed_precision: Column[float] = Column("bcubed_precisions", float)
    bcubed_recall: Column[float] = Column("bcubed_recalls", float)
    bcubed_f1: Column[float] = Column("bcubed_f1s", float)
    homogeneity: Column[float] = Column("homogeneities", float)
    completeness: Column[float] = Column("completenesses", float)
    v_measure: Column[float] = Column("v_measures", float)
    ari: Column[float] = Column("aris", float)
    fmi: Column[float] = Column("fmis", float)


class PartitionComparisons(Batch[PartitionComparison]):
    r"""Structure-of-Arrays batch of external clustering validation metrics across partition pairs.

    Each row $k$ compares a reference partition $T = \{T_1, \dots, T_{K_T}\}$ against a
    predicted partition $P = \{P_1, \dots, P_{K_P}\}$ over $N$ items using the sparse
    contingency counts $m_{ij} = |T_i \cap P_j|$, row sums $a_i = |T_i|$, and column sums
    $b_j = |P_j|$.

    Key mathematical definitions:

    - **Split-join errors** (van Dongen, 2000):
      $\text{split} = N - \sum_i \max_j m_{ij}$,
      $\text{join} = N - \sum_j \max_i m_{ij}$,
      $\text{SJ} = \text{split} + \text{join}$,
      with $\text{purity} = 1 - \text{join}/N$ and $\text{inverse\_purity} = 1 - \text{split}/N$.
    - **BCubed** (Amigó et al., 2009):
      $P_{\text{B}^3} = \frac{1}{N} \sum_{i,j} \frac{m_{ij}^2}{b_j}$,
      $R_{\text{B}^3} = \frac{1}{N} \sum_{i,j} \frac{m_{ij}^2}{a_i}$, and
      $F_{1,\text{B}^3} = \frac{2 P_{\text{B}^3} R_{\text{B}^3}}{P_{\text{B}^3} + R_{\text{B}^3}}$.
    - **Information-theoretic V-measure / NMI** (Rosenberg & Hirschberg, 2007; Meilă, 2007):
      with Shannon entropies $H(T), H(P)$ and mutual information $I(T; P)$,
      $h = I(T; P) / H(T)$, $c = I(T; P) / H(P)$, and
      $V = \frac{2hc}{h + c} = \frac{2 I(T; P)}{H(T) + H(P)}$ (the harmonic mean equals
      arithmetic-mean $\text{NMI}$, complementing Variation of Information
      $\text{VI}(T, P) = H(T \mid P) + H(P \mid T) = H(T) + H(P) - 2 I(T; P)$).
    - **Adjusted Rand Index & Fowlkes–Mallows Index** (Hubert & Arabie, 1985; Fowlkes & Mallows, 1983):
      with $\text{TP} = \sum_{i,j} \binom{m_{ij}}{2}$, $A = \sum_i \binom{a_i}{2}$,
      $B = \sum_j \binom{b_j}{2}$, and $E = AB / \binom{N}{2}$:

      $$\text{ARI} = \frac{\text{TP} - E}{\frac{1}{2}(A + B) - E}, \qquad \text{FMI} = \frac{\text{TP}}{\sqrt{A \cdot B}}.$$

    Attributes:
        n_items: Number of compared items $N$ per pair.
        n_true: Number of distinct reference clusters $K_T$ per pair.
        n_pred: Number of distinct predicted clusters $K_P$ per pair.
        split_errors: Number of items misplaced by over-splitting reference clusters.
        join_errors: Number of items misplaced by over-joining distinct reference clusters.
        split_joins: van Dongen split-join distance $\text{split} + \text{join}$.
        van_dongen_fracs: Fractional split-join error $\text{SJ} / N \in [0, 2)$.
        normalized_split_joins: Normalized split-join distance $\text{SJ} / (2N) \in [0, 1)$.
        purities: Cluster purity $1 - \text{join} / N \in (0, 1]$.
        inverse_purities: Inverse purity (collocation) $1 - \text{split} / N \in (0, 1]$.
        bcubed_precisions: BCubed precision $P_{\text{B}^3} \in (0, 1]$.
        bcubed_recalls: BCubed recall $R_{\text{B}^3} \in (0, 1]$.
        bcubed_f1s: BCubed harmonic mean $F_{1,\text{B}^3} \in [0, 1]$.
        homogeneities: Conditional-entropy homogeneity $h \in [0, 1]$.
        completenesses: Conditional-entropy completeness $c \in [0, 1]$.
        v_measures: V-measure (arithmetic-mean $\text{NMI}$) $V \in [0, 1]$.
        aris: Chance-adjusted Rand Index $\text{ARI} \in [-1, 1]$.
        fmis: Fowlkes–Mallows Index $\text{FMI} \in [0, 1]$.

    References:
        Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of
        Classification*, 2(1), 193–218.

        Fowlkes, E. B., & Mallows, C. L. (1983). A method for comparing two hierarchical
        clusterings. *Journal of the American Statistical Association*, 78(383), 553–569.

        van Dongen, S. (2000). *Performance criteria for graph clustering and Markov
        cluster experiments* (Technical Report INS-R0012). CWI.

        Meilă, M. (2007). Comparing clusterings, an information based distance. *Journal
        of Multivariate Analysis*, 98(5), 873–895.

        Rosenberg, A., & Hirschberg, J. (2007). V-measure: A conditional entropy-based
        external cluster evaluation measure. *Proceedings of EMNLP-CoNLL*, 410–420.

        Amigó, E., Gonzalo, J., Artiles, J., & Verdejo, F. (2009). A comparison of
        extrinsic clustering evaluation metrics based on formal constraints. *Information
        Retrieval*, 12(4), 461–486.

    Examples:
        ```python
        import numpy as np
        from baclib.math.clustering import Clusters

        res = Clusters.compare_labels([0, 0, 1, 1], [[0, 0, 1, 1], [0, 1, 0, 1]])
        assert len(res) == 2
        assert np.isclose(res.aris[0], 1.0) and np.isclose(res.v_measures[0], 1.0)
        assert res.aris[1] < 0.0 and np.isclose(res.v_measures[1], 0.0)
        ```
    """

    n_items: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    n_true: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    n_pred: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    split_errors: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    join_errors: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    split_joins: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    van_dongen_fracs: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    normalized_split_joins: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    purities: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    inverse_purities: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    bcubed_precisions: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    bcubed_recalls: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    bcubed_f1s: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    homogeneities: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    completenesses: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    v_measures: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    aris: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    fmis: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)


class Cluster(View["Clusters"]):
    r"""Zero-copy scalar cursor for a single cluster or community in [`Clusters`][baclib.math.clustering.Clusters].

    Exposes the cluster's `representative` vertex/item index and a zero-copy `members`
    slice backed by the parent [`Clusters`][baclib.math.clustering.Clusters] batch.
    """

    __slots__ = ()
    _batch: Clusters

    representative: Column[int] = Column("representatives", int)

    def __init__(self, representative: int, members: Types.Int32Array | Sequence[int]) -> None:
        m_arr = np.ascontiguousarray(members, dtype=np.int32)
        self._bind_row(
            representatives=int(representative),
            members=m_arr,
            offsets=0,
            lengths=len(m_arr),
        )

    @property
    def members(self) -> Types.Int32Array:
        r"""Zero-copy 1D array view of item/vertex indices belonging to this cluster."""
        off = int(self._batch.offsets[self._index])
        return self._batch.members[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Number of items/vertices in this cluster."""
        return int(self._batch.lengths[self._index])


class Clusters(RaggedBatch[Cluster]):
    r"""Ragged Structure-of-Arrays (SoA) container for disjoint partitions of items or vertices.

    Stores $C$ clusters contiguously in flat `int32` buffers: cluster $c \in [0, C-1]$
    has designated `representatives[c]` and member indices
    `members[offsets[c] : offsets[c] + lengths[c]]`. Produced uniformly by sequence
    clusterers and graph community detectors
    ([`LeidenClusterer`][baclib.graph.clustering.LeidenClusterer],
    [`MarkovClusterer`][baclib.graph.clustering.MarkovClusterer],
    [`GreedyCoverClusterer`][baclib.graph.clustering.GreedyCoverClusterer]).

    In microbial genomics, `Clusters` represents ortholog/paralog gene families,
    dereplicated genome or plasmid clusters, and synteny-graph communities while enabling
    zero-copy conversion back to dense cluster-ID vectors via
    [`cluster_ids`][baclib.math.clustering.Clusters.cluster_ids] and batch validation via
    [`compare`][baclib.math.clustering.Clusters.compare].

    Attributes:
        representatives: `int32` representative item/vertex index per cluster (length $C$).
        members: Flat concatenated `int32` tape of member item/vertex indices across all
            clusters.
        offsets: `int32` starting index of each cluster inside `members` (length $C$).
        lengths: `int32` member count of each cluster (length $C$).

    Examples:
        ```python
        import numpy as np
        from baclib.math.clustering import Clusters

        c = Clusters.from_labels([2, 0, 2, 1, 0])
        assert len(c) == 3 and c.n_nodes == 5
        assert np.array_equal(c[0].members, [0, 2])
        assert np.array_equal(c.cluster_ids, [0, 1, 0, 2, 1])
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("members",)

    representatives: Types.Int32Array
    members: Types.Int32Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @property
    def n_nodes(self) -> int:
        r"""Total number of assigned items or vertices $N$ across active clusters."""
        return self.total_elements

    @property
    def cluster_ids(self) -> Types.Int32Array:
        r"""Dense 1D `int32` vector mapping each item index $u$ to its cluster ID $c \in [0, C-1]$ (or `-1` if unassigned)."""
        m_start, m_end = self.active_bounds
        if len(self.offsets) == 0 or m_end <= m_start:
            return Types.EMPTY_I32
        active_members = self.members[m_start:m_end]
        if (max_m := int(active_members.max())) < 0:
            return Types.EMPTY_I32
        out = np.full(max_m + 1, -1, dtype=np.int32)
        out[active_members] = np.repeat(np.arange(len(self.lengths), dtype=np.int32), self.lengths)
        return out

    @classmethod
    def from_labels(
        cls,
        labels: Types.Int32Array | Sequence[int],
        representatives: Types.Int32Array | Sequence[int] | None = None,
    ) -> Clusters:
        r"""Build a ragged [`Clusters`][baclib.math.clustering.Clusters] partition from a 1D integer label vector in $O(N)$ time.

        Compacts arbitrary integer cluster labels into contiguous cluster IDs `0 .. C-1`
        in first-appearance order via a native Rust counting pass and packs member indices
        into contiguous ragged arrays.

        Args:
            labels: 1D sequence or `int32` array of length $N$ giving each item's cluster
                label.
            representatives: Optional 1D sequence of per-cluster representative item
                indices (length $C$); defaults to the first member of each cluster.

        Returns:
            Ragged [`Clusters`][baclib.math.clustering.Clusters] partition covering all
            $N$ items.

        Examples:
            ```python
            import numpy as np
            from baclib.math.clustering import Clusters

            part = Clusters.from_labels([5, 5, 9, 9, 9])
            assert len(part) == 2
            assert np.array_equal(part.lengths, [2, 3])
            ```
        """
        lbl = np.ascontiguousarray(labels, dtype=np.int32)
        if len(lbl) == 0:
            return cls.empty()
        r_arr: Types.Int32Array | None = None
        if representatives is not None:
            r_arr = np.ascontiguousarray(representatives, dtype=np.int32)
        return Native.clusters_from_labels(lbl, cls, representatives=r_arr)

    @staticmethod
    def _expand_unassigned(labels: Types.Int64Array) -> Types.Int64Array:
        neg_mask = labels < 0
        n_neg = int(np.count_nonzero(neg_mask))
        if n_neg == 0:
            return labels
        out = labels.copy()
        base = max(0, int(labels.max())) + 1
        out[neg_mask] = base + np.arange(n_neg, dtype=np.int64)
        return out

    @classmethod
    def _compare_pair_arrays(
        cls,
        t_raw: Types.Int64Array,
        p_raw: Types.Int64Array,
        *,
        unassigned_as_singletons: bool,
    ) -> tuple[
        int,
        int,
        int,
        int,
        int,
        int,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    ]:
        n = len(t_raw)
        if n == 0:
            return (0, 0, 0, 0, 0, 0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

        if unassigned_as_singletons:
            t_raw = cls._expand_unassigned(t_raw)
            p_raw = cls._expand_unassigned(p_raw)

        _, t_comp, t_sizes = np.unique(t_raw, return_inverse=True, return_counts=True)
        _, p_comp, p_sizes = np.unique(p_raw, return_inverse=True, return_counts=True)
        k_t = len(t_sizes)
        k_p = len(p_sizes)

        pairs = (t_comp.astype(np.uint64) << np.uint64(32)) | p_comp.astype(np.uint64)
        uniq_pairs, mij = np.unique(pairs, return_counts=True)
        ti = (uniq_pairs >> np.uint64(32)).astype(np.intp)
        pj = (uniq_pairs & np.uint64(0xFFFFFFFF)).astype(np.intp)

        row_max = np.zeros(k_t, dtype=np.int64)
        col_max = np.zeros(k_p, dtype=np.int64)
        np.maximum.at(row_max, ti, mij)
        np.maximum.at(col_max, pj, mij)

        split_err = int(n - int(np.sum(row_max)))
        join_err = int(n - int(np.sum(col_max)))
        sj = split_err + join_err
        nf = float(n)

        m_f = mij.astype(np.float64)
        tf = t_sizes.astype(np.float64)
        pf = p_sizes.astype(np.float64)

        m_sq = m_f * m_f
        bc_p = float(np.sum(m_sq / pf[pj]) / nf)
        bc_r = float(np.sum(m_sq / tf[ti]) / nf)
        bc_f1 = 0.0 if (bc_p + bc_r) == 0.0 else (2.0 * bc_p * bc_r / (bc_p + bc_r))

        mi = max(0.0, float(np.sum((m_f / nf) * np.log((m_f * nf) / (tf[ti] * pf[pj])))))
        h_t = -float(np.sum((tf / nf) * np.log(tf / nf)))
        h_p = -float(np.sum((pf / nf) * np.log(pf / nf)))
        hom = 1.0 if h_t <= 0.0 else min(1.0, max(0.0, mi / h_t))
        comp = 1.0 if h_p <= 0.0 else min(1.0, max(0.0, mi / h_p))
        if h_t <= 0.0 and h_p <= 0.0:
            vm = 1.0
        elif (hom + comp) == 0.0:
            vm = 0.0
        else:
            vm = 2.0 * hom * comp / (hom + comp)

        tp = int(np.sum(mij * (mij - 1) // 2))
        tp_fn = int(np.sum(t_sizes * (t_sizes - 1) // 2))
        tp_fp = int(np.sum(p_sizes * (p_sizes - 1) // 2))
        tot_pairs = n * (n - 1) // 2
        if tot_pairs == 0:
            ari = 1.0
            fmi = 1.0
        else:
            exp = (tp_fn * tp_fp) / float(tot_pairs)
            denom = 0.5 * (tp_fn + tp_fp) - exp
            ari = (1.0 if tp == tp_fn == tp_fp else 0.0) if denom == 0.0 else float((tp - exp) / denom)
            if tp_fn == 0 and tp_fp == 0:
                fmi = 1.0
            elif tp_fn == 0 or tp_fp == 0:
                fmi = 0.0
            else:
                fmi = float(tp / np.sqrt(float(tp_fn) * float(tp_fp)))

        return (
            n,
            k_t,
            k_p,
            split_err,
            join_err,
            sj,
            sj / nf,
            sj / (2.0 * nf),
            1.0 - (join_err / nf),
            1.0 - (split_err / nf),
            bc_p,
            bc_r,
            bc_f1,
            hom,
            comp,
            vm,
            ari,
            fmi,
        )

    @classmethod
    def compare_labels(
        cls,
        true_labels: ArrayLike,
        pred_labels: ArrayLike,
        *,
        unassigned_as_singletons: bool = False,
    ) -> PartitionComparisons:
        r"""Compare one or more predicted integer label arrays against reference labels.

        Evaluates all 18 external clustering validation metrics in
        [`PartitionComparisons`][baclib.math.clustering.PartitionComparisons] (split-join
        errors, purity/inverse purity, BCubed precision/recall/$F_1$, homogeneity,
        completeness, V-measure/NMI, $\text{ARI}$, and $\text{FMI}$) via sparse 64-bit
        keyed contingency aggregation in $O(M N \log N)$ time. Accepts 1D `(N,)` arrays
        for a single pair or 2D `(M, N)` arrays for $M$ comparisons in one batch (a 1D
        array broadcasts automatically against a 2D array with matching $N$).

        Args:
            true_labels: Reference cluster labels with shape `(N,)` or `(M, N)`.
            pred_labels: Predicted cluster labels with shape `(N,)` or `(M, N)`.
            unassigned_as_singletons: When `True`, expand every negative label (`< 0`)
                into its own unique 1-item singleton cluster before scoring; when `False`,
                identical negative labels are grouped together like any other label.

        Returns:
            A [`PartitionComparisons`][baclib.math.clustering.PartitionComparisons] batch
            of length `M` (`1` for two 1D inputs).

        Raises:
            ValueError: If either input is not 1D/2D or their shapes cannot broadcast.

        Examples:
            ```python
            import numpy as np
            from baclib.math.clustering import Clusters

            true_l = [0, 0, 1, 1, 2, 2]
            pred_l = [
                [0, 0, 1, 1, 2, 2],
                [0, 0, 0, 1, 2, 2],
            ]
            cmp = Clusters.compare_labels(true_l, pred_l)
            assert len(cmp) == 2
            assert np.isclose(cmp.aris[0], 1.0)
            assert cmp.split_errors[1] == 1 and cmp.join_errors[1] == 1
            ```
        """
        t_arr = np.asarray(true_labels, dtype=np.int64)
        p_arr = np.asarray(pred_labels, dtype=np.int64)
        if t_arr.ndim not in (1, 2) or p_arr.ndim not in (1, 2):
            raise ValueError(f"true_labels (ndim={t_arr.ndim}) and pred_labels (ndim={p_arr.ndim}) must be 1D or 2D.")

        if t_arr.ndim == 1 and p_arr.ndim == 1:
            if len(t_arr) != len(p_arr):
                raise ValueError(f"true_labels ({len(t_arr)}) and pred_labels ({len(p_arr)}) must have equal length.")
            t_2d = t_arr.reshape(1, len(t_arr))
            p_2d = p_arr.reshape(1, len(p_arr))
        elif t_arr.ndim == 1 and p_arr.ndim == 2:
            if len(t_arr) != p_arr.shape[1]:
                raise ValueError(f"true_labels length ({len(t_arr)}) must match pred_labels width ({p_arr.shape[1]}).")
            t_2d = np.broadcast_to(t_arr.reshape(1, len(t_arr)), p_arr.shape)
            p_2d = p_arr
        elif t_arr.ndim == 2 and p_arr.ndim == 1:
            if t_arr.shape[1] != len(p_arr):
                raise ValueError(f"true_labels width ({t_arr.shape[1]}) must match pred_labels length ({len(p_arr)}).")
            t_2d = t_arr
            p_2d = np.broadcast_to(p_arr.reshape(1, len(p_arr)), t_arr.shape)
        else:
            if t_arr.shape != p_arr.shape:
                raise ValueError(f"true_labels shape {t_arr.shape} must match pred_labels shape {p_arr.shape}.")
            t_2d = t_arr
            p_2d = p_arr

        m = t_2d.shape[0]
        if m == 0:
            return PartitionComparisons.empty()

        n_items = np.empty(m, dtype=np.uint32)
        n_true = np.empty(m, dtype=np.uint32)
        n_pred = np.empty(m, dtype=np.uint32)
        split_errors = np.empty(m, dtype=np.uint32)
        join_errors = np.empty(m, dtype=np.uint32)
        split_joins = np.empty(m, dtype=np.uint32)
        van_dongen_fracs = np.empty(m, dtype=np.float64)
        normalized_split_joins = np.empty(m, dtype=np.float64)
        purities = np.empty(m, dtype=np.float64)
        inverse_purities = np.empty(m, dtype=np.float64)
        bcubed_precisions = np.empty(m, dtype=np.float64)
        bcubed_recalls = np.empty(m, dtype=np.float64)
        bcubed_f1s = np.empty(m, dtype=np.float64)
        homogeneities = np.empty(m, dtype=np.float64)
        completenesses = np.empty(m, dtype=np.float64)
        v_measures = np.empty(m, dtype=np.float64)
        aris = np.empty(m, dtype=np.float64)
        fmis = np.empty(m, dtype=np.float64)

        for i in range(m):
            row = cls._compare_pair_arrays(t_2d[i], p_2d[i], unassigned_as_singletons=unassigned_as_singletons)
            n_items[i] = row[0]
            n_true[i] = row[1]
            n_pred[i] = row[2]
            split_errors[i] = row[3]
            join_errors[i] = row[4]
            split_joins[i] = row[5]
            van_dongen_fracs[i] = row[6]
            normalized_split_joins[i] = row[7]
            purities[i] = row[8]
            inverse_purities[i] = row[9]
            bcubed_precisions[i] = row[10]
            bcubed_recalls[i] = row[11]
            bcubed_f1s[i] = row[12]
            homogeneities[i] = row[13]
            completenesses[i] = row[14]
            v_measures[i] = row[15]
            aris[i] = row[16]
            fmis[i] = row[17]

        return PartitionComparisons(
            n_items=n_items,
            n_true=n_true,
            n_pred=n_pred,
            split_errors=split_errors,
            join_errors=join_errors,
            split_joins=split_joins,
            van_dongen_fracs=van_dongen_fracs,
            normalized_split_joins=normalized_split_joins,
            purities=purities,
            inverse_purities=inverse_purities,
            bcubed_precisions=bcubed_precisions,
            bcubed_recalls=bcubed_recalls,
            bcubed_f1s=bcubed_f1s,
            homogeneities=homogeneities,
            completenesses=completenesses,
            v_measures=v_measures,
            aris=aris,
            fmis=fmis,
        )

    def compare(
        self,
        other: Clusters | Sequence[Clusters],
        *,
        n_items: int | None = None,
    ) -> PartitionComparisons:
        r"""Compare one or more predicted [`Clusters`][baclib.math.clustering.Clusters] partitions against `self`.

        Converts `self` and each partition in `other` into dense cluster-ID vectors over
        `n_items` items, treating any omitted/unassigned item indices (`-1`) as distinct
        singleton clusters, and delegates to
        [`compare_labels`][baclib.math.clustering.Clusters.compare_labels]. Ideal for
        comparing gene-family or graph-clustering runs across parameter sweeps (e.g.,
        Leiden resolution or MCL inflation grids).

        Args:
            other: A single predicted [`Clusters`][baclib.math.clustering.Clusters]
                partition or a sequence of predicted partitions.
            n_items: Optional total item count $N$ required when trailing items are
                absent from one or more partitions.

        Returns:
            A [`PartitionComparisons`][baclib.math.clustering.PartitionComparisons] batch
            with one row per partition in `other`.

        Raises:
            ValueError: If item counts differ across partitions without `n_items`, or if
                `n_items` is smaller than the largest item index present.

        Examples:
            ```python
            import numpy as np
            from baclib.math.clustering import Clusters

            ref = Clusters.from_labels([0, 0, 1, 1])
            cand_a = Clusters.from_labels([1, 1, 0, 0])
            cand_b = Clusters.from_labels([0, 0, 0, 0])
            res = ref.compare([cand_a, cand_b])
            assert np.isclose(res.aris[0], 1.0)
            assert np.isclose(res.aris[1], 0.0)
            ```
        """
        others: tuple[Clusters, ...] = (other,) if isinstance(other, Clusters) else tuple(other)
        if not others:
            return PartitionComparisons.empty()

        t_ids = self.cluster_ids
        p_list = [o.cluster_ids for o in others]
        max_len = max(len(t_ids), *(len(p) for p in p_list))

        if n_items is None:
            for p_ids in p_list:
                if len(p_ids) != len(t_ids):
                    raise ValueError(
                        f"Cluster item counts differ ({len(t_ids)} vs {len(p_ids)}); "
                        "pass n_items explicitly if trailing items are unassigned."
                    )
            target_n = len(t_ids)
        else:
            if n_items < max_len:
                raise ValueError(f"n_items ({n_items}) is smaller than the highest indexed item count ({max_len}).")
            target_n = int(n_items)

        t_buf = np.full(target_n, -1, dtype=np.int32)
        t_buf[: len(t_ids)] = t_ids
        p_mat = np.full((len(p_list), target_n), -1, dtype=np.int32)
        for i, p_ids in enumerate(p_list):
            p_mat[i, : len(p_ids)] = p_ids
        return self.compare_labels(t_buf, p_mat, unassigned_as_singletons=True)
