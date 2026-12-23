r"""Coordinate-free k-mer sequence sketching engines and pairwise genomic distance estimators.

Sub-linear sequence sketches compress megabase bacterial chromosomes, plasmids, or whole
metagenomic assemblies into compact sorted sets of 64-bit $k$-mer hashes, enabling rapid
all-versus-all species dereplication ($\text{ANI} \ge 95\%$), plasmid containment screening,
and alignment-free phylogenomics without constructing base-level alignments.

This module provides two complementary Rust-parallelized sketching tools built on
[`Tool`][baclib.pipeline.Tool] and [`RaggedBatch`][baclib.struct.RaggedBatch]:

- [`MinHashSketcher`][baclib.seq.kmers.sketches.MinHashSketcher]: Fixed-size bottom-$s$
  MinHash retaining the $s$ smallest unique $k$-mer hashes (`Mash`-style; Broder 1997;
  Ondov et al. 2016) with constant memory per replicon.
- [`FracMinHashSketcher`][baclib.seq.kmers.sketches.FracMinHashSketcher]: Scaled fractional
  MinHash retaining all unique hashes $h \le \lfloor (2^{64} - 1) / c \rfloor$
  (`sourmash`-style; Irber et al. 2022), giving unbiased containment estimates even between
  replicons of vastly different lengths (e.g., a $5\text{ kb}$ plasmid inside a $5\text{ Mb}$
  chromosome).
- [`SketchDistancer`][baclib.seq.kmers.sketches.SketchDistancer]: Converts
  [`Sketches`][baclib.seq.kmers.sketches.Sketches] directly into dense or sparse radius-capped
  CSR [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] for phylogenetic pipelines.

Mathematical Model:
    Given two sorted unique hash sets $Q$ and $T$ with intersection size $I = |Q \cap T|$ and
    union size $U = |Q| + |T| - I$, pairwise similarity and evolutionary mutation estimators are:

    $$\hat{J}(Q, T) = \frac{I}{U}, \qquad \hat{C}(Q, T) = \frac{I}{|Q|}$$

    Under a Poisson nucleotide substitution model with $k$-mer length $k$ (Ondov et al. 2016),
    the Mash distance $D_{\text{Mash}}$ and estimated Average Nucleotide Identity
    $\widehat{\text{ANI}}$ are:

    $$D_{\text{Mash}} = \operatorname{clip}\!\left(-\frac{1}{k}\ln\!\left(\frac{2\hat{J}}{1 + \hat{J}}\right),\, 0,\, 1\right), \qquad \widehat{\text{ANI}} = 1 - D_{\text{Mash}}$$

References:
    - Broder, A. Z. (1997). On the resemblance and containment of documents. *Proceedings of
      Compression and Complexity of Sequences*, 21–29.
    - Ondov, B. D., Treangen, T. J., Melsted, P., Mallonee, A. B., Bergman, N. H., Koren, S.,
      & Phillippy, A. M. (2016). Mash: fast genome and metagenome distance estimation using
      MinHash. *Genome Biology*, 17, 132.
    - Irber, L., Brooks, P. T., Reiter, T., Pierce-Ward, N. T., Hera, M. R., Koslicki, D., &
      Brown, C. T. (2022). Lightweight compositional analysis of metagenomes with FracMinHash
      and minimal metagenome covers. *bioRxiv* / *Nature Biotechnology*.

Examples:
    Estimate pairwise Mash distance and ANI across related and divergent bacterial sequences:

    ```python
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.kmers.sketches import FracMinHashSketcher, SketchDistancer
    from baclib.seq.models import Seqs

    base = Seqs.random(Alphabet.DNA, n_seqs=1, length=3000, rng=7)[0].seq.tobytes()
    mut = bytearray(base)
    for pos in range(50, 2950, 100):
        mut[pos] = ord("C") if mut[pos] != ord("C") else ord("G")
    distant = Seqs.random(Alphabet.DNA, n_seqs=1, length=3000, rng=99)[0].seq.tobytes()
    seqs = Seqs.from_parts([b"K12_ref", b"K12_var", b"Z2491_out"], [base, bytes(mut), distant])

    sketches = FracMinHashSketcher(k=15, scaled=5)(seqs)
    ani = sketches.ani(k=15)
    assert ani[0, 1] > 0.96
    assert ani[0, 2] < 0.80

    dm = SketchDistancer(k=15, max_distance=0.05)(sketches)
    assert len(dm) == 1
    assert dm[0].num_nodes == 3
    ```
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Literal, Self, overload

import numpy as np

from baclib._native.hash import NativeHash
from baclib._native.seq import NativeSeq
from baclib.coloring import ColoredBase, ColorSets, EquivalenceClasses
from baclib.hashing import HasherBase, SplitMix64
from baclib.phylo.models import DistanceMatrices
from baclib.pipeline import Tool
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2, SeqHasherBase
from baclib.seq.kmers.seeds import SeederBase
from baclib.seq.models import Seqs
from baclib.struct import RaggedBatch, View
from baclib.types import Types


# Sketch Containers ----------------------------------------------------------------------------------------------------
class Sketch[B: Sketches[Any] = Any](View[B]):
    r"""Zero-copy scalar cursor over one sorted, deduplicated 64-bit hash sketch in [`Sketches`][baclib.seq.kmers.sketches.Sketches]."""

    __slots__ = ()
    _batch: B

    def __init__(self, hashes: Types.UInt64Array) -> None:
        h_arr = np.asarray(hashes, dtype=np.uint64)
        self._bind_batch(
            Sketches(
                hashes=h_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(h_arr)], dtype=np.int32),
            ),
            0,
        )

    @property
    def hashes(self) -> Types.UInt64Array:
        r"""Zero-copy 1D sorted array view of unique 64-bit sketch hashes."""
        off = int(self._batch.offsets[self._index])
        return self._batch.hashes[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the number of unique hashes in this sketch."""
        return int(self._batch.lengths[self._index])


class Sketches[T: Sketch[Any] = Sketch[Any]](RaggedBatch[T]):
    r"""Ragged Structure-of-Arrays (SoA) batch of sorted, deduplicated 64-bit k-mer hash sketches.

    Stores strictly ascending unique `uint64` hash sets in a single contiguous buffer so
    Rust kernels compute pairwise intersections in $O(|Q| + |T|)$ linear merge passes and
    sparse thresholded neighbor discovery in $O(\text{hits})$ time via a parallel
    radix-sorted inverted index.

    Attributes:
        hashes: Flat 1D `uint64` array of strictly ascending unique hashes per sketch.
        offsets: 1D `int32` start offsets into `hashes` for each sketch.
        lengths: 1D `int32` hash counts per sketch.

    Examples:
        Sketch two sequences and inspect Jaccard similarity and asymmetric containment:

        ```python
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.sketches import FracMinHashSketcher
        from baclib.seq.models import Seqs

        chrom = Seqs.random(Alphabet.DNA, n_seqs=1, length=2000, rng=11)[0].seq.tobytes()
        sub = chrom[200:1000]
        sk = FracMinHashSketcher(k=15, scaled=4)(Seqs.from_parts([b"chr", b"locus"], [chrom, sub]))
        assert sk.containment()[1, 0] > 0.99
        assert sk.jaccard()[0, 1] < 0.60
        ```
    """

    type SimilarityMetric = Literal[
        "ani",
        "jaccard",
        "min_containment",
        "max_containment",
        "asymmetric_containment",
    ]
    type Metric = Sketches.SimilarityMetric | Literal["mash_distance"]
    _METRIC_OPCODES: ClassVar[dict[str, int]] = {
        "ani": 0,
        "jaccard": 1,
        "min_containment": 2,
        "max_containment": 3,
        "mash_distance": 4,
        "asymmetric_containment": 5,
    }

    _ragged_fields: ClassVar[tuple[str, ...]] = ("hashes",)
    _view_type: ClassVar[type[Any] | None] = Sketch

    hashes: Types.UInt64Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @classmethod
    def _resolve_metric(cls, metric: str, *, allow_distance: bool = True) -> int:
        if not isinstance(metric, str) or (metric_id := cls._METRIC_OPCODES.get(metric)) is None:
            allowed = (
                tuple(cls._METRIC_OPCODES)
                if allow_distance
                else tuple(k for k in cls._METRIC_OPCODES if k != "mash_distance")
            )
            raise ValueError(f"Unsupported sketch metric: {metric!r}. Expected one of {allowed}.")
        if not allow_distance and metric == "mash_distance":
            raise ValueError("Similarity metric required; use 'ani' instead of 'mash_distance'.")
        return metric_id

    def jaccard(self, other: Sketches | None = None) -> Types.Float64Array[int, int]:
        r"""Compute the $(N_q, N_t)$ pairwise Jaccard similarity matrix $\hat{J}(Q_i, T_j)$.

        Evaluates $\hat{J}(Q_i, T_j) = \frac{|Q_i \cap T_j|}{|Q_i| + |T_j| - |Q_i \cap T_j|}$
        in parallel across rows via linear sorted-set merge in $O(|Q_i| + |T_j|)$ per pair.

        Args:
            other: Optional target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch;
                when `None`, computes the symmetric all-pairs self-comparison matrix.

        Returns:
            A 2D `float64` array of shape `(len(self), len(other or self))` with values in
            `[0.0, 1.0]`.
        """
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, 1, 1)

    def containment(self, other: Sketches | None = None) -> Types.Float64Array[int, int]:
        r"""Compute the $(N_q, N_t)$ asymmetric query-in-target containment matrix $\hat{C}(Q_i, T_j)$.

        Evaluates $\hat{C}(Q_i, T_j) = \frac{|Q_i \cap T_j|}{|Q_i|}$, measuring the fraction
        of query $k$-mers present in target $T_j$. Ideal for detecting whether a small plasmid
        or contig is contained inside a larger chromosome or metagenome using FracMinHash.

        Args:
            other: Optional target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch;
                defaults to `self`.

        Returns:
            A 2D `float64` array of shape `(len(self), len(other or self))` with values in
            `[0.0, 1.0]` (`0.0` when $|Q_i| = 0$).
        """
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, 1, 5)

    def mash_distance(self, other: Sketches | None = None, k: int = 21) -> Types.Float64Array[int, int]:
        r"""Compute the $(N_q, N_t)$ pairwise Mash evolutionary distance matrix.

        Applies the Poisson $k$-mer survival transformation (Ondov et al. 2016):

        $$D_{\text{Mash}}(Q_i, T_j) = \operatorname{clip}\!\left(-\frac{1}{k}\ln\!\left(\frac{2\hat{J}}{1 + \hat{J}}\right),\, 0,\, 1\right)$$

        Disjoint or empty sketch pairs ($\hat{J} = 0$) saturate at `1.0`.

        Args:
            other: Optional target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch;
                defaults to `self`.
            k: $k$-mer length used to construct the sketches (must match the sketcher's `k`).

        Returns:
            A 2D `float64` distance matrix of shape `(len(self), len(other or self))` in
            `[0.0, 1.0]`.

        References:
            - Ondov, B. D., et al. (2016). Mash: fast genome and metagenome distance estimation
              using MinHash. *Genome Biology*, 17, 132.
        """
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, int(k), 4)

    def ani(self, other: Sketches | None = None, k: int = 21) -> Types.Float64Array[int, int]:
        r"""Compute the $(N_q, N_t)$ pairwise Average Nucleotide Identity ($\widehat{\text{ANI}}$) matrix.

        Computes $\widehat{\text{ANI}} = 1 - D_{\text{Mash}}$ where $D_{\text{Mash}}$ is the
        clipped Mash mutation distance. Bacterial conspecific genomes typically exhibit
        $\widehat{\text{ANI}} \ge 0.95$.

        Args:
            other: Optional target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch;
                defaults to `self`.
            k: $k$-mer length used to construct the sketches.

        Returns:
            A 2D `float64` similarity matrix of shape `(len(self), len(other or self))` in
            `[0.0, 1.0]`.
        """
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, int(k), 0)

    def filter_pairs(
        self,
        other: Sketches | None = None,
        min_containment: float = 0.1,
        min_shared: int = 1,
        *,
        metric: Sketches.Metric = "asymmetric_containment",
        k: int = 21,
        upper_triangle: bool = False,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.Float64Array]:
        r"""Discover sparse sketch pairs exceeding a similarity threshold via a radix-sorted inverted index.

        Avoids $O(N_q N_t)$ all-pairs scans by indexing target hashes in Rust and accumulating
        only pairs that share at least `min_shared` hashes, running in $O(\text{hits})$ time
        for sparse microbial collections.

        Let $I = |Q \cap T|$ denote the shared hash count between query sketch $Q$ and target
        sketch $T$, and $U = |Q| + |T| - I$ their union size. Supported
        `Sketches.Metric` values:

        - `"ani"`: Estimated Average Nucleotide Identity $1 - D_{\text{Mash}} \in [0, 1]$.
        - `"jaccard"`: Symmetric Jaccard index $\hat{J} = I / U \in [0, 1]$.
        - `"min_containment"`: Symmetric min-containment $I / \max(|Q|, |T|) = \min(\hat{C}(Q, T), \hat{C}(T, Q)) \in [0, 1]$.
        - `"max_containment"`: Overlap (Szymkiewicz–Simpson) coefficient $I / \min(|Q|, |T|) = \max(\hat{C}(Q, T), \hat{C}(T, Q)) \in [0, 1]$.
        - `"asymmetric_containment"`: Query-in-target containment $\hat{C}(Q, T) = I / |Q| \in [0, 1]$.
        - `"mash_distance"`: Clipped Poisson Mash distance
          $D_{\text{Mash}} = \operatorname{clip}\!\left(-\frac{1}{k}\ln\frac{2\hat{J}}{1+\hat{J}}, 0, 1\right)$.

        Args:
            other: Optional target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch;
                defaults to `self` (self-search).
            min_containment: Minimum threshold on the selected `metric` (note that for
                `"mash_distance"`, values above `min_containment` are retained; prefer `"ani"`
                or `"jaccard"` for similarity cutoffs).
            min_shared: Minimum number of shared hashes $|Q_i \cap T_j|$ required to emit a pair.
            metric: `Sketches.Metric` evaluated for
                thresholding and returned as the third array.
            k: $k$-mer length used when `metric` is `"ani"` or `"mash_distance"`.
            upper_triangle: If `True`, emit only strictly upper-triangular pairs `i < j`
                (intended for symmetric self-searches where `other is None`).

        Returns:
            A 3-tuple `(query_indices, target_indices, values)` of parallel 1D arrays
            (`uint32`, `uint32`, `float64`) for every pair passing both thresholds.

        Examples:
            Find closely related upper-triangle pairs without building a dense matrix:

            ```python
            from baclib.seq.alphabet import Alphabet
            from baclib.seq.kmers.sketches import FracMinHashSketcher
            from baclib.seq.models import Seqs

            s0 = Seqs.random(Alphabet.DNA, n_seqs=1, length=2500, rng=3)[0].seq.tobytes()
            s1 = s0[:1000] + b"A" + s0[1001:]
            s2 = Seqs.random(Alphabet.DNA, n_seqs=1, length=2500, rng=4)[0].seq.tobytes()
            sk = FracMinHashSketcher(k=15, scaled=5)(Seqs.from_parts([b"a", b"b", b"c"], [s0, s1, s2]))
            u, v, vals = sk.filter_pairs(
                min_containment=0.95,
                min_shared=5,
                metric="ani",
                k=15,
                upper_triangle=True,
            )
            assert u.tolist() == [0] and v.tolist() == [1]
            assert float(vals[0]) > 0.95
            ```
        """
        metric_id = self._resolve_metric(metric)
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0 or self.total_elements == 0 or target.total_elements == 0:
            return Types.EMPTY_U32, Types.EMPTY_U32, Types.EMPTY_F64
        return NativeSeq.sketch_filter_pairs(
            self,
            target,
            int(k),
            metric_id,
            float(min_containment),
            int(min_shared),
            bool(upper_triangle),
        )


# Sketcher Hierarchy ---------------------------------------------------------------------------------------------------
class SketcherBase(Tool[Seqs, Sketches], ABC):
    r"""Abstract base class for coordinate-free k-mer sequence sketchers.

    Subclasses ([`FracMinHashSketcher`][baclib.seq.kmers.sketches.FracMinHashSketcher] and
    [`MinHashSketcher`][baclib.seq.kmers.sketches.MinHashSketcher]) implement parallel Rust
    1-pass $k$-mer hashing in both per-sequence mode (one sketch per record in a single
    [`Seqs`][baclib.seq.models.Seqs] batch) and per-sample mode (one pooled sketch per
    assembly/metagenome batch).

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] defining valid symbols
            and reverse-complement mapping (defaults to `Alphabet.DNA`).
        hasher: Integer mixer class ([`HasherBase`][baclib.hashing.HasherBase], default
            `SplitMix64`) or rolling sequence hasher ([`SeqHasherBase`][baclib.seq.hashing.SeqHasherBase],
            e.g., `NtHash2`).
        k: $k$-mer length in symbols (defaults to `21`).
        canonical: Whether to hash the canonical (minimum of forward and reverse-complement)
            $k$-mer; when `None`, defaults to `alphabet.supports_canonical`.
    """

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 21
    canonical: bool | None = None

    def _resolve_params(
        self,
    ) -> tuple[int, bool, int, SeqHasherBase]:
        r"""Validate and resolve `(k, canonical, hasher_kind, seq_hasher)` against `self.alphabet`."""
        resolved_k, resolved_canonical, seq_hasher, int_hasher_cls = SeqHasherBase.validate_kmer_params(
            self.alphabet,
            self.hasher,
            self.k,
            self.canonical,
        )
        return (
            resolved_k,
            resolved_canonical,
            SeederBase.resolve_hasher_kind(seq_hasher is not None, int_hasher_cls),
            NtHash2.DNA if seq_hasher is None else seq_hasher,
        )

    @abstractmethod
    def _extract_per_seq(self, batch: Seqs) -> Sketches:
        r"""Extract 1 sorted, deduplicated hash sketch per sequence in `batch`."""
        ...

    @abstractmethod
    def _extract_sample(self, batch: Seqs) -> Types.UInt64Array:
        r"""Extract a single combined, sorted, deduplicated hash sketch across all sequences in `batch`."""
        ...

    @overload
    def __call__(self, seqs: Seqs, /) -> Sketches: ...

    @overload
    def __call__(self, *seqs: Seqs, as_samples: bool = False) -> Sketches: ...

    def __call__(self, *seqs: Seqs, as_samples: bool = False) -> Sketches:
        r"""Sketch one [`Seqs`][baclib.seq.models.Seqs] batch per sequence or pool batches into sample sketches.

        When called with a single batch and `as_samples=False`, produces one sketch per
        sequence record (`len(out) == len(seqs[0])`). When called with `as_samples=True` or
        with multiple `Seqs` arguments (e.g., separate multi-contig bacterial assemblies),
        pools all valid $k$-mers within each argument into one combined deduplicated sketch
        (`len(out) == len(seqs)`).

        Args:
            *seqs: Zero, one, or more [`Seqs`][baclib.seq.models.Seqs] batches to sketch.
            as_samples: If `True`, pool all sequences inside a single passed `Seqs` batch into
                a 1-record sample sketch instead of sketching each sequence individually.

        Returns:
            A [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch of sorted, deduplicated
            64-bit hash sets.
        """
        self._resolve_params()
        if len(seqs) == 0:
            return Sketches.empty()

        if len(seqs) == 1 and not as_samples:
            return Sketches.empty() if len(batch := seqs[0]) == 0 else self._extract_per_seq(batch)

        n_samples = len(seqs)
        sample_arrays: list[Types.UInt64Array] = []
        lengths = np.empty(n_samples, dtype=np.int32)
        for i, sample_batch in enumerate(seqs):
            h_arr = self._extract_sample(sample_batch) if len(sample_batch) > 0 else Types.EMPTY_U64
            sample_arrays.append(h_arr)
            lengths[i] = len(h_arr)

        offsets = RaggedBatch.lengths_to_offsets(lengths)
        total = int(offsets[n_samples - 1]) + int(lengths[n_samples - 1])
        out_hashes = np.concatenate(sample_arrays) if total > 0 else Types.EMPTY_U64
        return Sketches(hashes=out_hashes, offsets=offsets, lengths=lengths)


class FracMinHashSketcher(SketcherBase):
    r"""Scaled fractional MinHash (`sourmash`-style) sequence sketcher.

    Retains every unique 64-bit $k$-mer hash satisfying $h \le \lfloor (2^{64} - 1) / \text{scaled} \rfloor$,
    sampling approximately a $1 / \text{scaled}$ fraction of the $k$-mer universe in $O(L)$
    streaming time per sequence. Because the inclusion threshold is independent of genome size,
    FracMinHash sketches remain directly comparable across replicons of arbitrary size, making
    them the preferred choice for plasmid-in-chromosome containment, MAG dereplication, and
    multi-contig bacterial assembly comparisons.

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] (defaults to `Alphabet.DNA`).
        hasher: Integer or rolling sequence hasher (defaults to `SplitMix64`).
        k: $k$-mer length in symbols (defaults to `21`).
        scaled: Downsampling denominator $c \ge 1$ (defaults to `100`, retaining ~1% of unique
            $k$-mers). Larger values shrink sketches at the cost of higher variance on short
            sequences.
        canonical: Whether to canonicalize reverse complements (`None` enables canonicalization
            automatically for DNA/RNA alphabets).

    References:
        - Irber, L., et al. (2022). Lightweight compositional analysis of metagenomes with
          FracMinHash and minimal metagenome covers. *bioRxiv* / *Nature Biotechnology*.

    Examples:
        Compare two multi-contig assemblies by pooling each assembly into a sample sketch:

        ```python
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.sketches import FracMinHashSketcher
        from baclib.seq.models import Seqs

        asm_a = Seqs.random(Alphabet.DNA, n_seqs=2, length=1500, rng=1)
        asm_b = Seqs.from_parts([b"c0"], [asm_a[0].seq.tobytes()])
        sketcher = FracMinHashSketcher(k=15, scaled=10)
        pooled = sketcher(asm_a, asm_b)
        assert len(pooled) == 2
        assert pooled.containment()[1, 0] > 0.99
        ```
    """

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 21
    scaled: int = 100
    canonical: bool | None = None

    def __post_init__(self) -> None:
        if self.scaled < 1:
            raise ValueError(f"scaled must be >= 1; got {self.scaled}.")
        self._resolve_params()

    def _extract_per_seq(self, batch: Seqs) -> Sketches:
        rk, rcan, hk, seq_hasher = self._resolve_params()
        return NativeSeq.sketch_fracminhash(
            batch, rk, self.scaled, rcan, False, hk, self.alphabet, seq_hasher, Sketches
        )

    def _extract_sample(self, batch: Seqs) -> Types.UInt64Array:
        rk, rcan, hk, seq_hasher = self._resolve_params()
        return NativeSeq.sketch_fracminhash(batch, rk, self.scaled, rcan, True, hk, self.alphabet, seq_hasher)


class MinHashSketcher(SketcherBase):
    r"""Fixed-size bottom-$s$ MinHash (`Mash`-style) sequence sketcher.

    Streams all valid $k$-mers in $O(L)$ time and maintains a bounded scratch buffer sorted
    periodically to extract the `num_hashes` smallest unique 64-bit hashes per sequence or
    sample in $O(L + s \log s)$ time. Fixed sketch cardinality bounds memory and comparison
    cost regardless of genome length, making bottom-$s$ MinHash well suited to comparing
    similar-length bacterial chromosomes.

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] (defaults to `Alphabet.DNA`).
        hasher: Integer or rolling sequence hasher (defaults to `SplitMix64`).
        k: $k$-mer length in symbols (defaults to `21`).
        num_hashes: Maximum sketch cardinality $s \ge 1$ retained per sequence or sample
            (defaults to `1000`).
        canonical: Whether to canonicalize reverse complements (`None` enables canonicalization
            automatically for DNA/RNA alphabets).

    References:
        - Broder, A. Z. (1997). On the resemblance and containment of documents. *Proceedings
          of Compression and Complexity of Sequences*, 21–29.
        - Ondov, B. D., et al. (2016). Mash: fast genome and metagenome distance estimation
          using MinHash. *Genome Biology*, 17, 132.

    Examples:
        Build fixed-size bottom-128 MinHash sketches and verify bounded cardinality:

        ```python
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.sketches import MinHashSketcher
        from baclib.seq.models import Seqs

        seqs = Seqs.random(Alphabet.DNA, n_seqs=2, length=2000, rng=5)
        sk = MinHashSketcher(k=15, num_hashes=128)(seqs)
        assert len(sk) == 2
        assert len(sk[0]) == 128
        assert sk.mash_distance(k=15)[0, 0] == 0.0
        ```
    """

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 21
    num_hashes: int = 1000
    canonical: bool | None = None

    def __post_init__(self) -> None:
        if self.num_hashes < 1:
            raise ValueError(f"num_hashes must be >= 1; got {self.num_hashes}.")
        self._resolve_params()

    def _extract_per_seq(self, batch: Seqs) -> Sketches:
        rk, rcan, hk, seq_hasher = self._resolve_params()
        return NativeSeq.sketch_minhash(
            batch, rk, self.num_hashes, rcan, False, hk, self.alphabet, seq_hasher, Sketches
        )

    def _extract_sample(self, batch: Seqs) -> Types.UInt64Array:
        rk, rcan, hk, seq_hasher = self._resolve_params()
        return NativeSeq.sketch_minhash(batch, rk, self.num_hashes, rcan, True, hk, self.alphabet, seq_hasher)


class SketchDistancer(Tool[Sketches, DistanceMatrices]):
    r"""Pairwise sketch-to-CSR [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] engine for phylogenetic pipelines.

    Bridges k-mer sketching into phylogenetic tree inference (e.g.,
    `FracMinHashSketcher() | SketchDistancer() | NeighborJoining()`). When `max_distance` is
    `None`, emits a dense all-pairs distance matrix in $O(N^2 \bar{s})$ time. When
    `max_distance` is set, inverts the Mash distance threshold analytically via

    $$\hat{J}_{\min} = \frac{e^{-k D_{\max}}}{2 - e^{-k D_{\max}}}$$

    (or $1 - D_{\max}$ for similarity metrics) and queries
    [`Sketches.filter_pairs`][baclib.seq.kmers.sketches.Sketches.filter_pairs] to build a
    sparse radius-capped CSR distance matrix in $O(\text{hits})$ time.

    Attributes:
        streamable: Always `False` because pairwise distances require the complete sketch batch.
        metric: `Sketches.Metric` converted to a
            symmetric non-negative distance (`"mash_distance"` directly; `1 - sim` for similarity
            metrics; defaults to `"mash_distance"`).
        k: $k$-mer length matching the input sketches (defaults to `21`).
        max_distance: Optional maximum distance cap $D_{\max} \ge 0$; when provided, only pairs
            within `max_distance` sharing at least `min_shared` hashes are stored in sparse CSR
            form.
        min_shared: Minimum shared hash count required when `max_distance` is active (defaults
            to `1`).

    Examples:
        Compose a sketcher and distancer with `|` to build a dense distance matrix:

        ```python
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.sketches import FracMinHashSketcher, SketchDistancer
        from baclib.seq.models import Seqs

        seqs = Seqs.random(Alphabet.DNA, n_seqs=3, length=1500, rng=13)
        pipe = FracMinHashSketcher(k=15, scaled=10) | SketchDistancer(k=15)
        dm = pipe(seqs)
        assert len(dm) == 1
        assert dm[0].num_nodes == 3
        assert dm.to_dense(0).shape == (3, 3)
        ```
    """

    streamable: ClassVar[bool] = False

    metric: Sketches.Metric = "mash_distance"
    k: int = 21
    max_distance: float | None = None
    min_shared: int = 1

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1; got {self.k}.")
        if self.min_shared < 1:
            raise ValueError(f"min_shared must be >= 1; got {self.min_shared}.")
        if self.max_distance is not None and float(self.max_distance) < 0.0:
            raise ValueError(f"max_distance must be >= 0.0; got {self.max_distance}.")
        Sketches._resolve_metric(self.metric)

    def __call__(self, sketches: Sketches, /) -> DistanceMatrices:
        r"""Compute a 1-matrix dense or sparse CSR [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch from `sketches`.

        Args:
            sketches: Input [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch of $N$
                sequence or sample sketches.

        Returns:
            A [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch containing one
            symmetric $(N, N)$ distance matrix (or an empty batch when `len(sketches) == 0`).
        """
        n = len(sketches)
        if n == 0:
            return DistanceMatrices.empty()
        if self.max_distance is None:
            if self.metric == "mash_distance":
                d_mat = sketches.mash_distance(k=self.k)
            elif self.metric == "ani":
                d_mat = np.maximum(0.0, 1.0 - sketches.ani(k=self.k))
            elif self.metric == "jaccard":
                d_mat = np.maximum(0.0, 1.0 - sketches.jaccard())
            else:
                sims = NativeSeq.sketch_metrics_matrix(
                    sketches, sketches, int(self.k), Sketches._METRIC_OPCODES[self.metric]
                )
                d_mat = np.maximum(0.0, 1.0 - 0.5 * (sims + sims.T))
            np.fill_diagonal(d_mat, 0.0)
            return DistanceMatrices.from_dense(d_mat)

        cap = float(self.max_distance)
        if self.metric == "mash_distance":
            exp_val = math.exp(-float(self.k) * cap)
            min_j = exp_val / (2.0 - exp_val) if exp_val < 2.0 else 1.0
            u_idx, v_idx, j_vals = sketches.filter_pairs(
                min_containment=min_j,
                min_shared=self.min_shared,
                metric="jaccard",
                k=self.k,
                upper_triangle=True,
            )
            if len(u_idx) == 0:
                return DistanceMatrices.from_upper_coo(n, Types.EMPTY_U32, Types.EMPTY_U32, Types.EMPTY_F64)
            ratio = np.clip((2.0 * j_vals) / (1.0 + j_vals), 1e-300, 1.0)
            dists = np.maximum(0.0, (-1.0 / float(self.k)) * np.log(ratio))
            keep = dists <= cap + 1e-12
            return DistanceMatrices.from_upper_coo(n, u_idx[keep], v_idx[keep], dists[keep])

        filter_metric: Sketches.Metric = "max_containment" if self.metric == "asymmetric_containment" else self.metric
        min_sim = max(0.0, 1.0 - cap)
        u_idx, v_idx, sims = sketches.filter_pairs(
            min_containment=min_sim,
            min_shared=self.min_shared,
            metric=filter_metric,
            k=self.k,
            upper_triangle=True,
        )
        dists = np.maximum(0.0, 1.0 - sims)
        keep = dists <= cap + 1e-12
        return DistanceMatrices.from_upper_coo(n, u_idx[keep], v_idx[keep], dists[keep])


# Colored Sketches & Containment Indexing ------------------------------------------------------------------------------
class ColoredSketch(Sketch["ColoredSketches"]):
    r"""Zero-copy scalar cursor over one target's sorted sketch hashes and `color_ids` in [`ColoredSketches`][baclib.seq.kmers.sketches.ColoredSketches]."""

    __slots__ = ()
    _batch: ColoredSketches

    def __init__(
        self,
        hashes: Types.UInt64Array,
        color_ids: Types.UInt32Array | Sequence[int] | None = None,
        color_sets: ColorSets | None = None,
    ) -> None:
        h_arr = np.asarray(hashes, dtype=np.uint64)
        c_arr = np.zeros(len(h_arr), dtype=np.uint32) if color_ids is None else np.asarray(color_ids, dtype=np.uint32)
        self._bind_batch(
            ColoredSketches(
                hashes=h_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(h_arr)], dtype=np.int32),
                color_ids=c_arr,
                color_sets=ColorSets.empty() if color_sets is None else color_sets,
            ),
            0,
        )

    @property
    def color_ids(self) -> Types.UInt32Array:
        r"""Zero-copy 1D `uint32` view of per-hash row indices into `ColoredSketches.color_sets`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.color_ids[off : off + int(self._batch.lengths[self._index])]


class ColoredSketches(Sketches[ColoredSketch], ColoredBase):
    r"""Colored [`Sketches`][baclib.seq.kmers.sketches.Sketches] inverted index backed by deduplicated [`ColorSets`][baclib.coloring.ColorSets].

    Pre-indexes `FracMinHash` or `MinHash` target sketches once into a `.bacz`-savable colored
    index (`isinstance(cs, Sketches) == True`) with lazily cached `(unique_hashes, unique_color_ids)`
    for rapid containment screening via [`pseudoalign`][baclib.seq.kmers.sketches.ColoredSketches.pseudoalign].

    Attributes:
        color_ids: Flat 1D `uint32` array aligned 1-to-1 with `hashes`, indexing rows of `color_sets`.
        color_sets: Shared [`ColorSets`][baclib.coloring.ColorSets] mapping each color class to its
            sorted target sketch indices (`0 .. len(self) - 1`).
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("hashes", "color_ids")
    _view_type: ClassVar[type[Any] | None] = ColoredSketch

    color_ids: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    color_sets: ColorSets = field(default_factory=ColorSets.empty)
    _color_lookup_cache: tuple[Types.UInt64Array, Types.UInt32Array] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        if len(self.hashes) > 0 and len(self.color_ids) == 0:
            object.__setattr__(self, "color_ids", np.zeros(len(self.hashes), dtype=np.uint32))
        super().__post_init__()

    @classmethod
    def from_sketches(
        cls,
        sketches: Sketches,
        *,
        names: Sequence[bytes | str] | Types.BytesArray | None = None,
    ) -> Self:
        r"""Compile a [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch into a `ColoredSketches` index in $O(M)$ time.

        Args:
            sketches: Target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch where record
                index `i` defines target color `i`.
            names: Optional target identifiers stored on `color_sets.names`.

        Returns:
            A [`ColoredSketches`][baclib.seq.kmers.sketches.ColoredSketches] batch with eagerly
            populated `(unique_hashes, unique_color_ids)` lookup cache.
        """
        n_targets = len(sketches)
        arr_names, eff_nc = ColorSets._coerce_names(names, n_targets)
        if n_targets == 0:
            return cls(
                hashes=Types.EMPTY_U64,
                offsets=Types.EMPTY_I32,
                lengths=Types.EMPTY_I32,
                color_ids=Types.EMPTY_U32,
                color_sets=ColorSets(meta=np.array([eff_nc], dtype=np.int32), names=arr_names),
            )
        s, e = sketches.active_bounds
        h_act = sketches.hashes[s:e]
        offs_norm = (sketches.offsets - np.int32(s)).astype(np.int32, copy=False) if s != 0 else sketches.offsets
        nc, item_cids, uniq_h, uniq_c, cs_cols, cs_offs, cs_lens = NativeHash.color_u64_ragged(
            h_act, offs_norm, sketches.lengths
        )
        cs = ColorSets(
            colors=cs_cols,
            offsets=cs_offs,
            lengths=cs_lens,
            meta=np.array([max(nc, eff_nc)], dtype=np.int32),
            names=arr_names if len(arr_names) == max(nc, eff_nc) else Types.EMPTY_BYTES,
        )
        out = cls(
            hashes=h_act,
            offsets=offs_norm,
            lengths=sketches.lengths,
            color_ids=item_cids,
            color_sets=cs,
        )
        object.__setattr__(out, "_color_lookup_cache", (uniq_h, uniq_c))
        return out

    def color_lookup(self) -> tuple[Types.UInt64Array, Types.UInt32Array]:
        r"""Return (and lazily build) the sorted unique-hash `(unique_hashes, unique_color_ids)` lookup table."""
        if (cached := self._color_lookup_cache) is not None:
            return cached
        s, e = self.active_bounds
        if s >= e:
            pair = (Types.EMPTY_U64, Types.EMPTY_U32)
        else:
            pair = NativeHash.dedup_u64_u32(self.hashes[s:e], self.color_ids[s:e])
        object.__setattr__(self, "_color_lookup_cache", pair)
        return pair

    def pseudoalign(
        self,
        queries: Sketches,
        *,
        min_fraction: float = 0.0,
        min_hits: int = 1,
        max_targets_per_seed: int = 0,
    ) -> EquivalenceClasses:
        r"""Query `queries` against this colored sketch index to produce weighted [`EquivalenceClasses`][baclib.coloring.EquivalenceClasses].

        Args:
            queries: Query [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch.
            min_fraction: Quorum fraction in `[0.0, 1.0]` (`0.0` collects any target with at least
                one matching hash on queries passing `min_hits`).
            min_hits: Minimum matching sketch hashes required per query (defaults to `1`).
            max_targets_per_seed: Optional high-frequency hash cap (`0` disables capping).

        Returns:
            Weighted [`EquivalenceClasses`][baclib.coloring.EquivalenceClasses] across `queries`.
        """
        mf = float(min_fraction)
        if not (0.0 <= mf <= 1.0):
            raise ValueError(f"min_fraction must be in [0.0, 1.0], got {min_fraction}.")
        if min_hits < 1:
            raise ValueError(f"min_hits must be >= 1, got {min_hits}.")
        if max_targets_per_seed < 0:
            raise ValueError(f"max_targets_per_seed must be >= 0, got {max_targets_per_seed}.")
        n_q = len(queries)
        if n_q == 0 or len(self) == 0 or not self.is_colored:
            return EquivalenceClasses(
                meta=self.color_sets.meta,
                names=self.color_sets.names,
                query_meta=np.array([n_q, 0], dtype=np.uint64),
            )
        uniq_h, uniq_c = self.color_lookup()
        nc, _n_q, n_mapped, cols, offs, lens, cnts = NativeHash.pseudoalign_quorum(
            queries,
            uniq_h,
            uniq_c,
            self.color_sets,
            mf,
            int(min_hits),
            int(max_targets_per_seed),
            False,
        )
        return EquivalenceClasses(
            colors=cols,
            offsets=offs,
            lengths=lens,
            counts=cnts,
            meta=np.array([nc], dtype=np.int32),
            names=self.color_sets.names if len(self.color_sets.names) == nc else Types.EMPTY_BYTES,
            query_meta=np.array([n_q, n_mapped], dtype=np.uint64),
        )


class SketchColorer(Tool[Sketches, ColoredSketches]):
    r"""Pipeline [`Tool`][baclib.pipeline.Tool] compiling [`Sketches`][baclib.seq.kmers.sketches.Sketches] into [`ColoredSketches`][baclib.seq.kmers.sketches.ColoredSketches].

    Attributes:
        names: Optional fixed-width `BytesArray` naming target colors `0 .. len(sketches) - 1`.
    """

    streamable: ClassVar[bool] = False

    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)

    def __call__(self, sketches: Sketches, /) -> ColoredSketches:
        r"""Assign deduplicated target color classes to every hash in `sketches`.

        Args:
            sketches: Target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch.

        Returns:
            A [`ColoredSketches`][baclib.seq.kmers.sketches.ColoredSketches] batch with cached
            unique-hash lookup table.

        Examples:
            ```python
            from baclib.seq.alphabet import Alphabet
            from baclib.seq.kmers.sketches import FracMinHashSketcher, SketchColorer
            from baclib.seq.models import Seqs

            seqs = Seqs.random(Alphabet.DNA, n_seqs=2, length=1000, rng=4)
            colored = (FracMinHashSketcher(k=15, scaled=4) | SketchColorer(names=seqs.ids))(seqs)
            assert colored.is_colored and colored.num_colors == 2
            ```
        """
        return ColoredSketches.from_sketches(sketches, names=self.names if len(self.names) > 0 else None)
