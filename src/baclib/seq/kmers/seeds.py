r"""Sequence seeding engines (`MinimizerSeeder`, `SyncmerSeeder`, `RandstrobeSeeder`, `ProfileSeeder`) and `Seed` / `Seeds` containers.

Provides strand-aware k-mer, minimizer, syncmer, and syncmer-linked randstrobe
seeding built on [`View`][baclib.struct.View], [`RaggedBatch`][baclib.struct.RaggedBatch],
and [`Struct`][baclib.struct.Struct].

Pipeline: `Seeds -> Anchors -> Chains -> PairwiseAlignments`.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

import numpy as np

from baclib.hashing import BloomFilter, FNV1a64, HasherBase, SplitMix64, Wang64
from baclib.native.align import NativeAlign
from baclib.native.loader import Native
from baclib.native.seq import NativeSeq
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2, SeqHasherBase
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs
from baclib.struct import RaggedBatch, Struct, View
from baclib.types import Types


# Seed Containers ------------------------------------------------------------------------------------------------------
class Seed(View["Seeds"]):
    r"""Scalar cursor of extracted positional seed hashes and strands for a single sequence."""

    __slots__ = ()
    _batch: Seeds

    def __init__(
        self,
        hashes: Types.UInt64Array,
        positions: Types.UInt32Array,
        strands: Types.Int8Array | Sequence[int] | None = None,
    ) -> None:
        h_arr = np.asarray(hashes, dtype=np.uint64)
        p_arr = np.asarray(positions, dtype=np.uint32)
        s_arr = np.ones(len(h_arr), dtype=np.int8) if strands is None else np.asarray(strands, dtype=np.int8)
        self._bind_batch(
            Seeds(
                hashes=h_arr,
                positions=p_arr,
                strands=s_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(h_arr)], dtype=np.int32),
            ),
            0,
        )

    @property
    def hashes(self) -> Types.UInt64Array:
        r"""Zero-copy 1D array view of 64-bit seed hashes extracted from this sequence."""
        off = int(self._batch.offsets[self._index])
        return self._batch.hashes[off : off + int(self._batch.lengths[self._index])]

    @property
    def positions(self) -> Types.UInt32Array:
        r"""Zero-copy 1D array view of 0-based start coordinates on this sequence."""
        off = int(self._batch.offsets[self._index])
        return self._batch.positions[off : off + int(self._batch.lengths[self._index])]

    @property
    def strands(self) -> Types.Int8Array:
        r"""Zero-copy 1D `int8` array view of canonical seed strand orientations (`+1`, `-1`, or `0` palindrome)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.strands[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the number of seed occurrences in this sequence."""
        return int(self._batch.lengths[self._index])


@dataclass(frozen=True, slots=True)
class Seeds(RaggedBatch[Seed]):
    r"""Ragged Structure-of-Arrays (SoA) container for per-sequence strand-aware positional seeds.

    Attributes:
        hashes (UInt64Array): Flat 1D array of 64-bit seed hashes concatenated in sequence order.
        positions (UInt32Array): Flat 1D array of 0-based start positions in sequences.
        strands (Int8Array): Flat 1D array of canonical strand signs (`+1`, `-1`, or `0` palindrome).
        offsets (Int32Array): 1D array of sequence start offsets into `hashes`, `positions`, and `strands`.
        lengths (Int32Array): 1D array of seed counts per sequence.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("hashes", "positions", "strands")

    hashes: Types.UInt64Array
    positions: Types.UInt32Array
    strands: Types.Int8Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    _sorted_cache: tuple[Types.UInt64Array, Types.UInt32Array, Types.UInt32Array, Types.Int8Array] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )
    _bloom_cache: BloomFilter | None = field(default=None, init=False, repr=False, compare=False, hash=False)
    _is_canonical: bool = field(default=False, init=False, repr=False, compare=False, hash=False)

    @property
    def is_sorted(self) -> bool:
        r"""Return `True` if the hash-sorted target lookup table has been built."""
        return self._sorted_cache is not None

    @property
    def seq_indices(self) -> Types.UInt32Array:
        r"""1D `uint32` array of source sequence indices corresponding to active `self.hashes`."""
        return self.expand_offsets_u32(self.offsets, self.lengths)

    def sorted_soa(self) -> tuple[Types.UInt64Array, Types.UInt32Array, Types.UInt32Array, Types.Int8Array]:
        r"""Lazily radix-sort and cache `(t_hashes, t_seq_indices, t_positions, t_strands)` for binary search."""
        if (cache := self._sorted_cache) is not None:
            return cache
        s, e = self.active_bounds
        if s >= e:
            cache = (Types.EMPTY_U64, Types.EMPTY_U32, Types.EMPTY_U32, Types.EMPTY_I8)
        else:
            seq_idx = self.expand_offsets_u32(self.offsets, self.lengths)
            cache = Native.radix_sort_u64_i8(self.hashes[s:e], seq_idx, self.positions[s:e], self.strands[s:e])
        object.__setattr__(self, "_sorted_cache", cache)
        return cache

    def to_sorted(self) -> Self:
        r"""Ensure the hash-sorted binary-search table is pre-computed and return `self`."""
        self.sorted_soa()
        return self

    def bloom_filter(self, *, fpr: float = 0.01) -> BloomFilter:
        r"""Lazily construct and cache a blocked `BloomFilter` over all active seed hashes in this batch."""
        if fpr == 0.01 and (cached := self._bloom_cache) is not None:
            return cached
        s, e = self.active_bounds
        bf = BloomFilter.from_hashes(self.hashes[s:e], fpr=fpr)
        if fpr == 0.01:
            object.__setattr__(self, "_bloom_cache", bf)
        return bf


# Seeder Hierarchy -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SeederBase(Struct, ABC):
    r"""Abstract base class for positional sequence seeders (`MinimizerSeeder`, `SyncmerSeeder`, `RandstrobeSeeder`)."""

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 10
    sort_by_hash: bool = False

    @staticmethod
    def resolve_hasher_kind(use_seq_hasher: bool, int_hasher_cls: type[HasherBase]) -> int:
        r"""Map `(use_seq_hasher, int_hasher_cls)` to the `NativeSeq.HASHER_*` dispatch code."""
        if use_seq_hasher:
            return NativeSeq.HASHER_SEQ
        if issubclass(int_hasher_cls, Wang64):
            return NativeSeq.HASHER_WANG64
        if issubclass(int_hasher_cls, FNV1a64):
            return NativeSeq.HASHER_FNV1A64
        return NativeSeq.HASHER_SPLITMIX64

    def _resolve_hasher(
        self,
        *,
        canonical: bool = False,
    ) -> tuple[int, SeqHasherBase]:
        r"""Validate `(alphabet, hasher, k, canonical)` and resolve `(hasher_kind, seq_hasher)`."""
        _, _, seq_hasher, int_hasher_cls = SeqHasherBase.validate_kmer_params(
            self.alphabet,
            self.hasher,
            self.k,
            canonical,
        )
        use_seq = seq_hasher is not None
        return (
            self.resolve_hasher_kind(use_seq, int_hasher_cls),
            NtHash2.DNA if seq_hasher is None else seq_hasher,
        )

    @property
    def _is_canonical(self) -> bool:
        return False

    @abstractmethod
    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        r"""Extract [`Seeds`][baclib.seq.kmers.seeds.Seeds] from a non-empty `batch`."""
        ...

    def extract(self, seqs: Seqs[Any], /) -> Seeds:
        r"""Extract positional [`Seeds`][baclib.seq.kmers.seeds.Seeds] from `seqs`."""
        if len(seqs) == 0:
            out = Seeds.empty()
            object.__setattr__(out, "_is_canonical", self._is_canonical)
            return out
        inst = self._extract_seeds(seqs)
        object.__setattr__(inst, "_is_canonical", self._is_canonical)
        return inst.to_sorted() if self.sort_by_hash else inst

    def __call__(self, seqs: Seqs[Any], /) -> Seeds:
        r"""Extract positional [`Seeds`][baclib.seq.kmers.seeds.Seeds] from `seqs`."""
        return self.extract(seqs)


@dataclass(frozen=True, slots=True)
class MinimizerSeeder(SeederBase):
    r"""Windowed $(w, k)$-minimizer seeder (`minimap2`-style)."""

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 15
    w: int = 10
    canonical: bool = False

    def __post_init__(self) -> None:
        if self.w < 1:
            raise ValueError(f"w must be >= 1; got {self.w}.")
        self._resolve_hasher(canonical=self.canonical)

    @property
    def _is_canonical(self) -> bool:
        return self.canonical

    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        hk, seq_hasher = self._resolve_hasher(canonical=self.canonical)
        h, p, st, offs, lens = NativeSeq.extract_minimizers(
            batch, self.k, self.w, self.canonical, hk, self.alphabet, seq_hasher
        )
        return Seeds(h, p, st, offs, lens)


@dataclass(frozen=True, slots=True)
class SyncmerSeeder(SeederBase):
    r"""Open syncmer $(k, s)$-seeder (Edgar, 2021)."""

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 15
    s: int = 5

    def __post_init__(self) -> None:
        self._resolve_hasher()
        if self.s < 1 or self.s >= self.k:
            raise ValueError(f"Sub-k-mer size s ({self.s}) must satisfy 1 <= s < k ({self.k}).")

    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        hk, seq_hasher = self._resolve_hasher()
        h, p, st, offs, lens = NativeSeq.extract_syncmers(batch, self.k, self.s, hk, self.alphabet, seq_hasher)
        return Seeds(h, p, st, offs, lens)


@dataclass(frozen=True, slots=True)
class RandstrobeSeeder(SeederBase):
    r"""Syncmer-linked order-2 randstrobe seeder (Sahlin, 2021 / `strobealign`)."""

    alphabet: Alphabet = Alphabet.MMSEQS
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 10
    s: int = 5
    w_min: int = 1
    w_max: int = 5

    def __post_init__(self) -> None:
        self._resolve_hasher()
        if self.s < 1 or self.s >= self.k:
            raise ValueError("Sub-k-mer size (s) must be strictly less than k-mer size (k).")
        if self.w_min < 1 or self.w_max < self.w_min:
            raise ValueError(f"Invalid strobe window [{self.w_min}, {self.w_max}].")

    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        hk, seq_hasher = self._resolve_hasher()
        h, p, st, offs, lens = NativeSeq.extract_randstrobes(
            batch, self.k, self.s, self.w_min, self.w_max, hk, self.alphabet, seq_hasher
        )
        return Seeds(h, p, st, offs, lens)


@dataclass(frozen=True, slots=True)
class ProfileSeeder(Struct):
    r"""Branch-and-bound k-mer neighborhood seeder over `Motifs` and `Profiles` (`MMseqs2`-style).

    Enumerates up to `max_kmer_per_pos` $k$-mers per column window whose total log-odds score
    (in bits, $\sum_{d=0}^{k-1} \log_2(p_{i+d, a_d} / f_{a_d})$) meets `min_score`, optionally
    projecting onto a reduced alphabet (such as `Alphabet.MMSEQS`) before seeding.
    """

    alphabet: Alphabet | None = None
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 7
    min_score: float = 5.5
    max_kmer_per_pos: int = 32
    canonical: bool = False
    sort_by_hash: bool = False

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1; got {self.k}.")
        if self.max_kmer_per_pos < 1:
            raise ValueError(f"max_kmer_per_pos must be >= 1; got {self.max_kmer_per_pos}.")
        if self.alphabet is not None:
            SeqHasherBase.validate_kmer_params(self.alphabet, self.hasher, self.k, self.canonical)

    def extract(self, motifs: Motifs[Any], /) -> Seeds:
        r"""Extract branch-and-bound neighborhood [`Seeds`][baclib.seq.kmers.seeds.Seeds] from `motifs`."""
        if len(motifs) == 0:
            out = Seeds.empty()
            object.__setattr__(out, "_is_canonical", self.canonical)
            return out

        proj = motifs if self.alphabet is None else motifs.project_alphabet(self.alphabet)
        alph = proj.alphabet if self.alphabet is None else self.alphabet
        _, is_canon, seq_hasher, int_hasher_cls = SeqHasherBase.validate_kmer_params(
            alph, self.hasher, self.k, self.canonical
        )
        hk = SeederBase.resolve_hasher_kind(seq_hasher is not None, int_hasher_cls)
        comp_sym_idx = np.ascontiguousarray(alph.comp_kmer_lut[alph.symbols], dtype=np.uint8) if is_canon else None
        sym_seeds = np.ascontiguousarray(seq_hasher.seed_lut[alph.symbols], dtype=np.uint64) if seq_hasher else None
        comp_sym_seeds = (
            np.ascontiguousarray(seq_hasher.comp_seed_lut[alph.symbols], dtype=np.uint64)
            if (seq_hasher is not None and is_canon)
            else None
        )
        h, p, st, offs, lens = NativeAlign.profile_extract_seeds(
            proj.log_odds,
            proj.offsets,
            proj.lengths,
            score_scale=float(1.0 / np.log(2.0)),
            k=self.k,
            min_score=self.min_score,
            max_kmer_per_pos=self.max_kmer_per_pos,
            hasher_kind=hk,
            canonical=is_canon,
            bits_per_char=alph.bits_per_char,
            comp_sym_idx=comp_sym_idx,
            sym_seeds=sym_seeds,
            comp_sym_seeds=comp_sym_seeds,
            sort_by_hash=self.sort_by_hash,
        )
        inst = Seeds(h, p, st, offs, lens)
        object.__setattr__(inst, "_is_canonical", is_canon)
        return inst.to_sorted() if self.sort_by_hash else inst

    def __call__(self, motifs: Motifs[Any], /) -> Seeds:
        r"""Extract branch-and-bound neighborhood [`Seeds`][baclib.seq.kmers.seeds.Seeds] from `motifs`."""
        return self.extract(motifs)
