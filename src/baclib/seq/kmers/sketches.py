r"""Sequence sketching engines (`FracMinHashSketcher`, `MinHashSketcher`), `SketchMetric`, and `Sketch` / `Sketches` containers.

Provides coordinate-free set sketches for fast Jaccard, containment, Mash distance, and
Average Nucleotide Identity (ANI) estimation built on
[`View`][baclib.struct.View], [`RaggedBatch`][baclib.struct.RaggedBatch], and
[`Struct`][baclib.struct.Struct].
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar, overload

import numpy as np

from baclib.hashing import HasherBase, SplitMix64
from baclib.native.loader import Native
from baclib.native.seq import NativeSeq
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2, SeqHasherBase
from baclib.seq.kmers.seeds import SeederBase
from baclib.seq.models import Seqs
from baclib.struct import RaggedBatch, Struct, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class SketchMetric(IntEnum):
    r"""Pairwise k-mer sketch similarity and distance metrics across [`Sketches`][baclib.seq.kmers.sketches.Sketches] and [`SketcherClusterer`][baclib.seq.clustering.SketcherClusterer]."""

    ANI = 0
    JACCARD = 1
    CONTAINMENT = 2
    MAX_CONTAINMENT = 3
    MASH_DISTANCE = 4
    ASYMMETRIC_CONTAINMENT = 5


# Sketch Containers ----------------------------------------------------------------------------------------------------
class Sketch(View["Sketches"]):
    r"""Scalar cursor of a single sequence's or sample's sorted, deduplicated 64-bit hash sketch."""

    __slots__ = ()
    _batch: Sketches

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


@dataclass(frozen=True, slots=True)
class Sketches(RaggedBatch[Sketch]):
    r"""Ragged Structure-of-Arrays (SoA) batch of sorted, deduplicated 64-bit hash sketches."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("hashes",)

    hashes: Types.UInt64Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    def inverted_index(self) -> tuple[Types.UInt64Array, Types.UInt32Array]:
        r"""Build a parallel radix-sorted `(hashes, sketch_indices)` inverted index across active sketches."""
        s, e = self.active_bounds
        if s >= e:
            return Types.EMPTY_U64, Types.EMPTY_U32
        seq_idx = self.expand_offsets_u32(self.offsets, self.lengths)
        sorted_h, sorted_s, _ = Native.radix_sort_u64(self.hashes[s:e], seq_idx, Types.EMPTY_U32)
        return sorted_h, sorted_s

    def intersection_counts(self, other: Sketches | None = None) -> Types.UInt32Array[int, int]:
        r"""Compute the $(N_q, N_t)$ matrix of shared hash counts using parallel two-pointer merge."""
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.uint32)
        return NativeSeq.sketch_intersection_counts(self, target)

    def jaccard(self, other: Sketches | None = None) -> Types.Float64Array[int, int]:
        r"""Compute the $(N_q, N_t)$ pairwise Jaccard similarity matrix."""
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, 1, int(SketchMetric.JACCARD))

    def containment(self, other: Sketches | None = None) -> Types.Float64Array[int, int]:
        r"""Compute the $(N_q, N_t)$ asymmetric containment matrix $|Q_i \cap T_j| / |Q_i|$."""
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, 1, int(SketchMetric.ASYMMETRIC_CONTAINMENT))

    def mash_distance(self, other: Sketches | None = None, k: int = 21) -> Types.Float64Array[int, int]:
        r"""Compute the $(N_q, N_t)$ pairwise Mash distance matrix $D = -\frac{1}{k}\ln\left(\frac{2J}{1+J}\right)$."""
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, int(k), int(SketchMetric.MASH_DISTANCE))

    def ani(self, other: Sketches | None = None, k: int = 21) -> Types.Float64Array[int, int]:
        r"""Compute the $(N_q, N_t)$ pairwise Average Nucleotide Identity ($\text{ANI} = 1 - D_{\text{Mash}}$) matrix."""
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0:
            return np.zeros((len(self), len(target)), dtype=np.float64)
        return NativeSeq.sketch_metrics_matrix(self, target, int(k), int(SketchMetric.ANI))

    def filter_pairs(
        self,
        other: Sketches | None = None,
        min_containment: float = 0.1,
        min_shared: int = 1,
        *,
        metric: SketchMetric | int = SketchMetric.ASYMMETRIC_CONTAINMENT,
        k: int = 21,
        upper_triangle: bool = False,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array, Types.Float64Array]:
        r"""Discover `(query_idx, target_idx, similarity)` pairs via parallel radix-sorted inverted index in $O(\text{hits})$."""
        target = self if other is None else other
        if len(self) == 0 or len(target) == 0 or self.total_elements == 0 or target.total_elements == 0:
            return Types.EMPTY_U32, Types.EMPTY_U32, Types.EMPTY_F64
        return NativeSeq.sketch_filter_pairs(
            self,
            target,
            int(k),
            int(SketchMetric(int(metric))),
            float(min_containment),
            int(min_shared),
            bool(upper_triangle),
        )


# Sketcher Hierarchy ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SketcherBase(Struct, ABC):
    r"""Abstract base class for coordinate-free sequence sketchers (`FracMinHashSketcher`, `MinHashSketcher`)."""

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
    def sketch(self, seqs: Seqs, /) -> Sketches: ...

    @overload
    def sketch(self, *seqs: Seqs, as_samples: bool = False) -> Sketches: ...

    def sketch(self, *seqs: Seqs, as_samples: bool = False) -> Sketches:
        r"""Sketch one [`Seqs`][baclib.seq.models.Seqs] batch (per-sequence) or multiple `Seqs` batches (per-sample)."""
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

    @overload
    def __call__(self, seqs: Seqs, /) -> Sketches: ...

    @overload
    def __call__(self, *seqs: Seqs, as_samples: bool = False) -> Sketches: ...

    def __call__(self, *seqs: Seqs, as_samples: bool = False) -> Sketches:
        r"""Sketch one [`Seqs`][baclib.seq.models.Seqs] batch (per-sequence) or multiple `Seqs` batches (per-sample)."""
        return self.sketch(*seqs, as_samples=as_samples)


@dataclass(frozen=True, slots=True)
class FracMinHashSketcher(SketcherBase):
    r"""Fractional MinHash (`Sourmash`-style) sequence sketcher."""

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
        h, offs, lens = NativeSeq.sketch_fracminhash(batch, rk, self.scaled, rcan, False, hk, self.alphabet, seq_hasher)
        return Sketches(h, offs, lens)

    def _extract_sample(self, batch: Seqs) -> Types.UInt64Array:
        rk, rcan, hk, seq_hasher = self._resolve_params()
        h, _, _ = NativeSeq.sketch_fracminhash(batch, rk, self.scaled, rcan, True, hk, self.alphabet, seq_hasher)
        return h


@dataclass(frozen=True, slots=True)
class MinHashSketcher(SketcherBase):
    r"""Fixed-size bottom-$s$ MinHash (`Mash`-style) sequence sketcher."""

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
        h, offs, lens = NativeSeq.sketch_minhash(batch, rk, self.num_hashes, rcan, False, hk, self.alphabet, seq_hasher)
        return Sketches(h, offs, lens)

    def _extract_sample(self, batch: Seqs) -> Types.UInt64Array:
        rk, rcan, hk, seq_hasher = self._resolve_params()
        h, _, _ = NativeSeq.sketch_minhash(batch, rk, self.num_hashes, rcan, True, hk, self.alphabet, seq_hasher)
        return h
