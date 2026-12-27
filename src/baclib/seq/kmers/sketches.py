r"""Coordinate-free [k-mer](https://en.wikipedia.org/wiki/K-mer) sequence sketching engines and pairwise genomic distance estimators.

Sub-linear sequence sketches compress chromosomes, plasmids, or metagenomic assemblies into compact
sorted sets of 64-bit k-mer hashes for all-versus-all species dereplication (ANI >= 95%), plasmid
containment screening, and alignment-free phylogenomics without constructing base-level alignments.

This module provides [Rust](https://www.rust-lang.org/)-parallelized sketching and distance tools
built on [`Tool`][baclib.pipeline.Tool] and [`RaggedBatch`][baclib.struct.RaggedBatch]:

- [`MinHashSketcher`][baclib.seq.kmers.sketches.MinHashSketcher]: Fixed-size bottom-$s$
  [MinHash](https://en.wikipedia.org/wiki/MinHash) retaining the $s$ smallest unique k-mer hashes
  ([Mash](https://github.com/marbl/Mash)-style; Broder 1997; Ondov et al. 2016) with constant
  memory per replicon.
- [`FracMinHashSketcher`][baclib.seq.kmers.sketches.FracMinHashSketcher]: Scaled fractional
  MinHash retaining unique hashes below $(2^{64} - 1) / c$
  ([sourmash](https://sourmash.readthedocs.io/)-style; Irber et al. 2022) for unbiased containment
  estimates between replicons of very different sizes (such as a 5 kb plasmid inside a 5 Mb
  chromosome).
- [`SketchDistancer`][baclib.seq.kmers.sketches.SketchDistancer]: Converts
  [`Sketches`][baclib.seq.kmers.sketches.Sketches] into dense or sparse radius-capped
  [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
  [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] for phylogenetic pipelines.

Pairwise comparisons over sorted unique hash sets compute the
[Jaccard index](https://en.wikipedia.org/wiki/Jaccard_index), asymmetric query-in-target
containment, Poisson-model Mash distance clipped to [0, 1], and estimated
[Average Nucleotide Identity (ANI)](https://en.wikipedia.org/wiki/Average_nucleotide_identity)
($1 - D_{\mathrm{Mash}}$).

References:
    - Broder, A. Z. (1997). On the resemblance and containment of documents. *Proceedings of
      Compression and Complexity of Sequences*, 21-29.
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
from baclib.seq.reads.models import ReadInfo, Reads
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
        r"""Zero-copy sorted view of unique 64-bit sketch hashes."""
        off = int(self._batch.offsets[self._index])
        return self._batch.hashes[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the number of unique hashes in this sketch."""
        return int(self._batch.lengths[self._index])


class Sketches[T: Sketch[Any] = Sketch[Any]](RaggedBatch[T]):
    r"""Ragged Structure-of-Arrays (SoA) batch of sorted, deduplicated 64-bit [k-mer](https://en.wikipedia.org/wiki/K-mer) hash sketches.

    Stores strictly ascending unique 64-bit hash sets in one contiguous buffer so
    [Rust](https://www.rust-lang.org/) kernels compute pairwise intersections in $O(|Q| + |T|)$
    merge passes and sparse thresholded neighbor discovery via a parallel
    [radix-sorted](https://en.wikipedia.org/wiki/Radix_sort) inverted index.

    Attributes:
        hashes: Concatenated strictly ascending unique 64-bit hashes per sketch.
        offsets: Start offsets into `hashes` for each sketch.
        lengths: Hash counts per sketch.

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

    _requires_sorted_unique_elements: ClassVar[bool] = True
    _ragged_fields: ClassVar[tuple[str, ...]] = ("hashes",)
    _view_type: ClassVar[type[Any] | None] = Sketch

    hashes: Types.UInt64Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @classmethod
    def resolve_metric(cls, metric: str, *, allow_distance: bool = True) -> int:
        r"""Resolve a sketch similarity or distance metric name into its native integer opcode."""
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
        r"""Compute the pairwise [Jaccard index](https://en.wikipedia.org/wiki/Jaccard_index) matrix.

        Evaluates $|Q_i \cap T_j| / |Q_i \cup T_j|$ in parallel via sorted-set merges in
        $O(|Q_i| + |T_j|)$ per pair.

        Args:
            other: Target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch (`None` computes
                the symmetric all-pairs self-comparison matrix).

        Returns:
            Pairwise Jaccard similarity matrix of shape `(len(self), len(other or self))` in
            [0.0, 1.0].
        """
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, 1, 1)

    def containment(self, other: Sketches | None = None) -> Types.Float64Array[int, int]:
        r"""Compute the asymmetric query-in-target containment matrix $|Q_i \cap T_j| / |Q_i|$.

        Measures the fraction of query [k-mer](https://en.wikipedia.org/wiki/K-mer) hashes present in
        each target, useful for detecting plasmid or contig containment inside larger chromosomes
        with FracMinHash.

        Args:
            other: Target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch (`None` compares
                against `self`).

        Returns:
            Containment matrix of shape `(len(self), len(other or self))` in [0.0, 1.0] (0.0 when
            $|Q_i| = 0$).
        """
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, 1, 5)

    def mash_distance(self, other: Sketches | None = None, k: int = 21) -> Types.Float64Array[int, int]:
        r"""Compute the pairwise [Mash](https://github.com/marbl/Mash) evolutionary distance matrix.

        Applies the Poisson [k-mer](https://en.wikipedia.org/wiki/K-mer) survival transformation
        (Ondov et al. 2016) clipped to [0.0, 1.0]. Disjoint or empty sketch pairs saturate at 1.0.

        Args:
            other: Target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch (`None` compares
                against `self`).
            k: k-mer length matching the sketches.

        Returns:
            Pairwise Mash distance matrix of shape `(len(self), len(other or self))` in [0.0, 1.0].

        Raises:
            ValueError: If `k < 1`.

        References:
            - Ondov, B. D., et al. (2016). Mash: fast genome and metagenome distance estimation
              using MinHash. *Genome Biology*, 17, 132.
        """
        if int(k) < 1:
            raise ValueError(f"k must be >= 1; got {k}.")
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, int(k), 4)

    def ani(self, other: Sketches | None = None, k: int = 21) -> Types.Float64Array[int, int]:
        r"""Compute the pairwise [Average Nucleotide Identity (ANI)](https://en.wikipedia.org/wiki/Average_nucleotide_identity) matrix.

        Evaluates $1 - D_{\mathrm{Mash}}$ from the clipped [Mash](https://github.com/marbl/Mash)
        mutation distance. Conspecific bacterial genomes typically exhibit ANI >= 0.95.

        Args:
            other: Target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch (`None` compares
                against `self`).
            k: k-mer length matching the sketches.

        Returns:
            Pairwise ANI matrix of shape `(len(self), len(other or self))` in [0.0, 1.0].

        Raises:
            ValueError: If `k < 1`.
        """
        if int(k) < 1:
            raise ValueError(f"k must be >= 1; got {k}.")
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
        r"""Discover sparse sketch pairs exceeding a threshold via a [radix-sorted](https://en.wikipedia.org/wiki/Radix_sort) inverted index.

        Avoids $O(N_q N_t)$ all-pairs scans by indexing target hashes in
        [Rust](https://www.rust-lang.org/) and accumulating only pairs sharing at least
        `min_shared` hashes. Evaluates any similarity or [Mash](https://github.com/marbl/Mash)
        distance metric in `Sketches.Metric`.

        Args:
            other: Target [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch (`None` searches
                `self` against `self`).
            min_containment: Minimum threshold on the selected `metric` (for `"mash_distance"`,
                values above `min_containment` are retained; use `"ani"` or `"jaccard"` for
                similarity cutoffs).
            min_shared: Minimum number of shared hashes $|Q_i \cap T_j|$ required to emit a pair.
            metric: Metric from `Sketches.Metric` used for thresholding and output values.
            k: k-mer length used when `metric` is `"ani"` or `"mash_distance"`.
            upper_triangle: If `True`, emit only strictly upper-triangular pairs `i < j` (intended
                for symmetric self-searches where `other is None`).

        Returns:
            Three-tuple `(query_indices, target_indices, values)` of parallel arrays for every pair
            passing both thresholds.

        Raises:
            ValueError: If `k < 1` or `metric` is unsupported.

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
        if int(k) < 1:
            raise ValueError(f"k must be >= 1; got {k}.")
        metric_id = self.resolve_metric(metric)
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
class SketcherBase(Tool[Seqs[Any], Sketches], ABC):
    r"""Abstract base class for coordinate-free [k-mer](https://en.wikipedia.org/wiki/K-mer) sequence sketchers.

    Subclasses ([`FracMinHashSketcher`][baclib.seq.kmers.sketches.FracMinHashSketcher] and
    [`MinHashSketcher`][baclib.seq.kmers.sketches.MinHashSketcher]) run parallel
    [Rust](https://www.rust-lang.org/) k-mer hashing in per-record (`group_by="record"`),
    per-run (`group_by="run"` on multi-sample `Reads`), and pooled sample (`group_by="batch"` or
    `as_samples=True`) modes, with optional [Phred](https://en.wikipedia.org/wiki/Phred_quality_score)
    base-quality masking, exact or automatic-valley k-mer abundance filtering (`min_count="auto"`),
    and deterministic hash seeding (`seed`).

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] defining valid symbols and
            reverse-complement mapping.
        hasher: Integer mixer class ([`HasherBase`][baclib.hashing.HasherBase]) or rolling
            sequence hasher ([`SeqHasherBase`][baclib.seq.hashing.SeqHasherBase], such as
            `NtHash2`).
        k: k-mer length in symbols.
        canonical: Whether to hash canonical reverse-complement-invariant k-mers (`None` uses
            `alphabet.supports_canonical`).
        seed: 64-bit hash seed mixed into symbol or integer hashers for multi-seed resampling
            (0 preserves canonical unseeded hash tables).
        min_count: Minimum k-mer multiplicity required per sketch (1 disables counting; `"auto"`
            detects the first error-to-coverage histogram valley on raw reads and falls back to 1 on
            1x assemblies).
        min_base_qual: Minimum Phred quality score (0 to 93) when input is `Reads`; bases below
            this threshold break the rolling k-mer window.
        group_by: Sketch pooling granularity (`"record"`, `"run"`, or `"batch"`).
    """

    type GroupBy = Literal["record", "run", "batch"]
    type MinCount = Literal["auto"]
    _GROUP_BY_MODES: ClassVar[frozenset[str]] = frozenset({"record", "run", "batch"})

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 21
    canonical: bool | None = None
    seed: int = 0
    min_count: int | SketcherBase.MinCount = 1
    min_base_qual: int = 0
    group_by: SketcherBase.GroupBy = "record"
    _resolved_k: int = field(default=21, init=False, repr=False, compare=False, hash=False)
    _resolved_canonical: bool = field(default=True, init=False, repr=False, compare=False, hash=False)
    _hasher_kind: int = field(default=NativeSeq.HASHER_SPLITMIX64, init=False, repr=False, compare=False, hash=False)
    _seq_hasher: SeqHasherBase = field(
        default_factory=lambda: NtHash2.DNA, init=False, repr=False, compare=False, hash=False
    )

    @property
    def is_streamable(self) -> bool:
        r"""Whether chunked streaming is valid (`True` only in per-record `group_by="record"` mode)."""
        return self.group_by == "record" and super().is_streamable

    def _validate_sketcher_params(self) -> None:
        if isinstance(self.min_count, str):
            if self.min_count != "auto":
                raise ValueError(f"min_count must be an integer >= 1 or 'auto'; got {self.min_count!r}.")
        elif isinstance(self.min_count, bool) or int(self.min_count) < 1:
            raise ValueError(f"min_count must be an integer >= 1 or 'auto'; got {self.min_count!r}.")
        if isinstance(self.min_base_qual, bool) or not (0 <= int(self.min_base_qual) <= 93):
            raise ValueError(f"min_base_qual must be in [0, 93]; got {self.min_base_qual!r}.")
        if self.group_by not in self._GROUP_BY_MODES:
            raise ValueError(f"Unsupported group_by={self.group_by!r}; expected one of {sorted(self._GROUP_BY_MODES)}.")

    def _min_count_code(self) -> int:
        return 0 if self.min_count == "auto" else int(self.min_count)

    def resolve_params(
        self,
    ) -> tuple[int, bool, int, SeqHasherBase]:
        r"""Validate and resolve `(k, canonical, hasher_kind, seq_hasher)` against `self.alphabet`."""
        self._validate_sketcher_params()
        resolved_k, resolved_canonical, seq_hasher, int_hasher_cls = SeqHasherBase.validate_kmer_params(
            self.alphabet,
            self.hasher,
            self.k,
            self.canonical,
            seed=self.seed,
        )
        return (
            resolved_k,
            resolved_canonical,
            SeederBase.resolve_hasher_kind(seq_hasher is not None, int_hasher_cls),
            NtHash2.DNA if seq_hasher is None else seq_hasher,
        )

    def _cache_params(self) -> None:
        rk, rcan, hk, seq_hasher = self.resolve_params()
        object.__setattr__(self, "_resolved_k", rk)
        object.__setattr__(self, "_resolved_canonical", rcan)
        object.__setattr__(self, "_hasher_kind", hk)
        object.__setattr__(self, "_seq_hasher", seq_hasher)

    @abstractmethod
    def _sketch_native(
        self,
        batch: Seqs[Any],
        group_ids: Types.Int32Array | None,
        n_groups: int,
    ) -> Sketches:
        r"""Dispatch `batch` to the compiled Rust sketcher kernel under grouping `(group_ids, n_groups)`."""
        ...

    @overload
    def __call__(self, seqs: Seqs[Any], /) -> Sketches: ...

    @overload
    def __call__(self, *seqs: Seqs[Any], as_samples: bool = False) -> Sketches: ...

    def __call__(self, *seqs: Seqs[Any], as_samples: bool = False) -> Sketches:
        r"""Sketch one [`Seqs`][baclib.seq.models.Seqs] or [`Reads`][baclib.seq.reads.models.Reads] batch or pool batches into sample sketches.

        When called with a single batch and `as_samples=False`, respects `self.group_by`:
        `"record"` yields one sketch per sequence record, `"run"` yields one pooled sketch per
        `ReadInfo.RUN_ID` in a multi-sample `Reads` cohort, and `"batch"` yields one pooled sketch.
        When called with `as_samples=True` or multiple positional `Seqs` arguments, pools all valid
        k-mers within each argument into one combined deduplicated sketch (`len(out) == len(seqs)`).

        Args:
            *seqs: Zero, one, or more [`Seqs`][baclib.seq.models.Seqs] or
                [`Reads`][baclib.seq.reads.models.Reads] batches to sketch.
            as_samples: If `True`, pool all sequences inside a single passed batch into a 1-record
                sample sketch regardless of `group_by`.

        Returns:
            A [`Sketches`][baclib.seq.kmers.sketches.Sketches] batch of sorted, deduplicated
            64-bit hash sets.

        Raises:
            TypeError: If `group_by="run"` is invoked on a non-`Reads` batch.
        """
        if len(seqs) == 0:
            return Sketches.empty()

        if len(seqs) == 1 and not as_samples:
            batch = seqs[0]
            if len(batch) == 0:
                return Sketches.empty()
            if self.group_by == "record":
                return self._sketch_native(batch, None, 0)
            if self.group_by == "batch":
                return self._sketch_native(batch, None, 1)
            if not isinstance(batch, Reads):
                raise TypeError(f"group_by='run' requires a Reads input batch, got {type(batch).__name__}.")
            rids = ReadInfo.RUN_ID.extract_array(batch.infos).astype(np.int32, copy=False)
            n_groups = max(len(batch.run_names), int(rids.max()) + 1)
            return self._sketch_native(batch, rids, n_groups)

        empty_single = Sketches(
            hashes=Types.EMPTY_U64,
            offsets=np.zeros(1, dtype=np.int32),
            lengths=np.zeros(1, dtype=np.int32),
        )
        parts = [self._sketch_native(b, None, 1) if len(b) > 0 else empty_single for b in seqs]
        return Sketches.concat(parts)


class FracMinHashSketcher(SketcherBase):
    r"""Scaled fractional [MinHash](https://en.wikipedia.org/wiki/MinHash) ([sourmash](https://sourmash.readthedocs.io/)-style) sequence sketcher.

    Retains every unique 64-bit [k-mer](https://en.wikipedia.org/wiki/K-mer) hash satisfying
    $h \le \lfloor (2^{64} - 1) / c \rfloor$ where $c$ is `scaled`, sampling approximately a $1/c$
    fraction of the k-mer universe in $O(L)$ streaming time per sequence. Because the inclusion
    threshold is independent of genome size, FracMinHash sketches stay directly comparable across
    replicons of arbitrary length for plasmid-in-chromosome containment, MAG dereplication, and
    multi-contig assembly comparisons.

    Attributes:
        scaled: Downsampling denominator $c \ge 1$. Larger values shrink sketches at the cost of
            higher variance on short sequences.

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

    scaled: int = 100

    def __post_init__(self) -> None:
        if self.scaled < 1:
            raise ValueError(f"scaled must be >= 1; got {self.scaled}.")
        self._cache_params()

    def _sketch_native(
        self,
        batch: Seqs[Any],
        group_ids: Types.Int32Array | None,
        n_groups: int,
    ) -> Sketches:
        quals = batch.quals if (isinstance(batch, Reads) and int(self.min_base_qual) > 0) else None
        return NativeSeq.sketch_fracminhash(
            batch,
            self._resolved_k,
            self.scaled,
            self._resolved_canonical,
            self._hasher_kind,
            self.alphabet,
            self._seq_hasher,
            Sketches,
            quals=quals,
            group_ids=group_ids,
            n_groups=n_groups,
            min_count=self._min_count_code(),
            min_base_qual=int(self.min_base_qual),
            hash_seed=int(self.seed),
        )


class MinHashSketcher(SketcherBase):
    r"""Fixed-size bottom-$s$ [MinHash](https://en.wikipedia.org/wiki/MinHash) ([Mash](https://github.com/marbl/Mash)-style) sequence sketcher.

    Streams all valid [k-mers](https://en.wikipedia.org/wiki/K-mer) in $O(L)$ time and maintains a
    bounded scratch buffer to extract the `num_hashes` smallest unique 64-bit hashes per sequence
    or sample in $O(L + s \log s)$ time. Fixed cardinality bounds memory and comparison cost
    regardless of genome length.

    Attributes:
        num_hashes: Maximum sketch cardinality $s \ge 1$ retained per sequence or sample.

    References:
        - Broder, A. Z. (1997). On the resemblance and containment of documents. *Proceedings
          of Compression and Complexity of Sequences*, 21-29.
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

    num_hashes: int = 1000

    def __post_init__(self) -> None:
        if self.num_hashes < 1:
            raise ValueError(f"num_hashes must be >= 1; got {self.num_hashes}.")
        self._cache_params()

    def _sketch_native(
        self,
        batch: Seqs[Any],
        group_ids: Types.Int32Array | None,
        n_groups: int,
    ) -> Sketches:
        quals = batch.quals if (isinstance(batch, Reads) and int(self.min_base_qual) > 0) else None
        return NativeSeq.sketch_minhash(
            batch,
            self._resolved_k,
            self.num_hashes,
            self._resolved_canonical,
            self._hasher_kind,
            self.alphabet,
            self._seq_hasher,
            Sketches,
            quals=quals,
            group_ids=group_ids,
            n_groups=n_groups,
            min_count=self._min_count_code(),
            min_base_qual=int(self.min_base_qual),
            hash_seed=int(self.seed),
        )


class SketchDistancer(Tool[Sketches, DistanceMatrices]):
    r"""Pairwise sketch-to-[CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] engine for phylogenetic pipelines.

    Connects [k-mer](https://en.wikipedia.org/wiki/K-mer) sketching to tree inference (such as
    `FracMinHashSketcher() | SketchDistancer() | NeighborJoining()`). When `max_distance` is
    `None`, emits a dense all-pairs distance matrix in $O(N^2 \bar{s})$ time. When `max_distance`
    is set, analytically converts the [Mash](https://github.com/marbl/Mash) distance or similarity
    cap into a minimum Jaccard or similarity threshold and queries
    [`Sketches.filter_pairs`][baclib.seq.kmers.sketches.Sketches.filter_pairs] to build a sparse
    radius-capped CSR matrix.

    Attributes:
        streamable: Always `False` because pairwise distances require the complete sketch batch.
        metric: Metric from `Sketches.Metric` converted to a symmetric non-negative distance
            (`"mash_distance"` directly; $1 - s$ for similarity metrics).
        k: k-mer length matching the input sketches.
        max_distance: Maximum distance cap (non-negative); when set, only pairs within
            `max_distance` sharing at least `min_shared` hashes are stored in sparse CSR form.
        min_shared: Minimum shared hash count required when `max_distance` is active (at least 1).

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
        Sketches.resolve_metric(self.metric)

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
        if self.metric == "asymmetric_containment" and len(u_idx) > 0:
            lens = sketches.lengths.astype(np.float64)
            lu = lens[u_idx]
            lv = lens[v_idx]
            inter = sims * np.minimum(lu, lv)
            mean_c = 0.5 * inter * (1.0 / lu + 1.0 / lv)
            dists = np.maximum(0.0, 1.0 - mean_c)
        else:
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
        r"""Zero-copy view of per-hash row indices into `ColoredSketches.color_sets`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.color_ids[off : off + int(self._batch.lengths[self._index])]


class ColoredSketches(Sketches[ColoredSketch], ColoredBase):
    r"""Colored [`Sketches`][baclib.seq.kmers.sketches.Sketches] inverted index backed by deduplicated [`ColorSets`][baclib.coloring.ColorSets].

    Pre-indexes FracMinHash or [MinHash](https://en.wikipedia.org/wiki/MinHash) target sketches
    once into a `.bacz`-savable colored index (`isinstance(cs, Sketches) == True`) with lazily
    cached `(unique_hashes, unique_color_ids)` for containment screening via
    [`pseudoalign`][baclib.seq.kmers.sketches.ColoredSketches.pseudoalign].

    Attributes:
        color_ids: Per-hash row indices into `color_sets`, aligned 1-to-1 with `hashes`.
        color_sets: Shared [`ColorSets`][baclib.coloring.ColorSets] mapping each color class to its
            sorted target sketch indices (0 through `len(self) - 1`).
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
                index $i$ defines target color $i$.
            names: Target identifiers stored on `color_sets.names`.

        Returns:
            [`ColoredSketches`][baclib.seq.kmers.sketches.ColoredSketches] batch with eagerly
            populated `(unique_hashes, unique_color_ids)` lookup cache.
        """
        n_targets = len(sketches)
        arr_names, eff_nc = ColorSets.coerce_names(names, n_targets)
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
            min_fraction: Quorum fraction in [0.0, 1.0] (0.0 collects any target with at least one
                matching hash on queries passing `min_hits`).
            min_hits: Minimum matching sketch hashes required per query (at least 1).
            max_targets_per_seed: High-frequency hash cap (0 disables capping).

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
        names: Target color names aligned to indices 0 through `len(sketches) - 1`.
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
