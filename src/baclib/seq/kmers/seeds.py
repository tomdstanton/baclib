r"""Positional sequence seeding engines and strand-aware ragged seed containers.

Positional seeders reduce raw biological sequences or position-specific profiles into sparse,
coordinate-preserving 64-bit hash anchors for downstream alignment and clustering pipelines
(`Seeds` to `Anchors` to `Chains` to `PairwiseAlignments`). Choosing the seeding geometry controls
the trade-off between indexing speed and sensitivity across closely related assemblies, error-prone
long reads, and divergent protein families.

All extractors inherit from [`Tool`][baclib.pipeline.Tool], dispatch into parallel
[Rust](https://www.rust-lang.org/) kernels (including
[SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) fast paths for 4-letter DNA
`NtHash2` with $k \le 32$), and return ragged [`Seeds`][baclib.seq.kmers.seeds.Seeds] containers
with lazily cached radix-sorted lookup tables and blocked
[Bloom filters](https://en.wikipedia.org/wiki/Bloom_filter):

- [`MinimizerSeeder`][baclib.seq.kmers.seeds.MinimizerSeeder]: Windowed $(w, k)$-minimizers
  ([minimap2](https://github.com/lh3/minimap2) / [simd-minimizers](https://github.com/rust-seq/simd-minimizers)
  style) with expected random-sequence density $2 / (w + 1)$ and at least one seed every $w$
  consecutive [k-mers](https://en.wikipedia.org/wiki/K-mer) (Roberts et al. 2004; Groot Koerkamp
  & Pibiri 2024).
- [`SyncmerSeeder`][baclib.seq.kmers.seeds.SyncmerSeeder]: Closed $(k, s)$-syncmers selecting
  every k-mer whose minimum-hash $s$-mer sits at offset 0 or $k - s$, yielding expected density
  $2 / (k - s + 1)$ and bounded inter-seed spacing at most $k - s$ without flanking-window context
  sensitivity (Edgar 2021).
- [`RandstrobeSeeder`][baclib.seq.kmers.seeds.RandstrobeSeeder]: Order-2 syncmer-linked
  randstrobes pairing each anchor syncmer with a downstream partner minimizing their mixed hash
  for mutation- and indel-tolerant seeding (Sahlin 2021).
- [`ProfileSeeder`][baclib.seq.kmers.seeds.ProfileSeeder]: Branch-and-bound k-mer neighborhood
  enumeration over [`Motifs`][baclib.seq.motifs.Motifs] and
  [`Profiles`][baclib.seq.motifs.Profiles] ([MMseqs2](https://github.com/soedinglab/MMseqs2)-style;
  Steinegger & Söding 2017).

References:
    - Roberts, M., Hayes, W., Hunt, B. R., Mount, S. M., & Yorke, J. A. (2004). Reducing
      storage requirements for biological sequence comparison. *Bioinformatics*, 20(18),
      3363-3369.
    - Groot Koerkamp, R., & Pibiri, G. E. (2024). SimdMinimizers: computing random minimizers,
      fast. *bioRxiv* / *SEA*.
    - Edgar, R. (2021). Syncmers are more sensitive than minimizers for selecting conserved
      k-mers in biological sequences. *PeerJ*, 9, e10805.
    - Sahlin, K. (2021). Effective sequence similarity detection with strobemers. *Genome
      Research*, 31(11), 2080-2094.
    - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence
      searching for the analysis of massive data sets. *Nature Biotechnology*, 35(11),
      1026-1028.

Examples:
    Verify canonical strand invariance of SIMD DNA minimizers and query their Bloom filter:

    ```python
    import numpy as np

    from baclib.seq.alphabet import Alphabet
    from baclib.seq.hashing import NtHash2
    from baclib.seq.kmers.seeds import MinimizerSeeder
    from baclib.seq.models import Seqs

    dna = Seqs.random(Alphabet.DNA, n_seqs=2, length=400, rng=7)
    seeder = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, w=10, canonical=True)
    fwd = seeder(dna)
    rev = seeder(dna.reverse_complement())
    assert np.array_equal(np.sort(fwd[0].hashes), np.sort(rev[0].hashes))
    assert bool(fwd.bloom_filter()(fwd[0].hashes).all())
    ```
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import field
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib._native.align import NativeAlign
from baclib._native.hash import NativeHash
from baclib._native.loader import Native
from baclib._native.seq import NativeSeq
from baclib.arrow import Arrow
from baclib.coloring import ColoredBase, ColorSets, EquivalenceClasses
from baclib.hashing import BloomFilter, FNV1a64, HasherBase, SplitMix64, Wang64
from baclib.pipeline import Tool
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2, SeqHasherBase
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs
from baclib.seq.reads.models import ReadInfo, Reads
from baclib.struct import RaggedBatch, View
from baclib.types import Types


# Seed Containers ------------------------------------------------------------------------------------------------------
class Seed[B: Seeds[Any] = Any](View[B]):
    r"""Zero-copy scalar cursor over one sequence's positional seed hashes, coordinates, and strands in [`Seeds`][baclib.seq.kmers.seeds.Seeds]."""

    __slots__ = ()
    _batch: B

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
        r"""Zero-copy view of 64-bit seed hashes extracted from this sequence."""
        off = int(self._batch.offsets[self._index])
        return self._batch.hashes[off : off + int(self._batch.lengths[self._index])]

    @property
    def positions(self) -> Types.UInt32Array:
        r"""Zero-copy view of 0-based start coordinates on this sequence."""
        off = int(self._batch.offsets[self._index])
        return self._batch.positions[off : off + int(self._batch.lengths[self._index])]

    @property
    def strands(self) -> Types.Int8Array:
        r"""Zero-copy view of canonical seed strand orientations (+1, -1, or 0 for palindromes)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.strands[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the number of seed occurrences in this sequence."""
        return int(self._batch.lengths[self._index])


class Seeds[T: Seed[Any] = Seed[Any]](RaggedBatch[T]):
    r"""Ragged Structure-of-Arrays (SoA) container for per-sequence strand-aware positional seeds.

    Stores extracted 64-bit seed hashes with 0-based sequence start coordinates and canonical
    strand orientations (+1 forward, -1 reverse complement, 0 palindrome) in flat contiguous
    [NumPy](https://numpy.org/) arrays. Supports lazy $O(M)$ LSD
    [radix sort](https://en.wikipedia.org/wiki/Radix_sort)
    ([`sorted_soa`][baclib.seq.kmers.seeds.Seeds.sorted_soa]) for binary-search anchor matching and
    lazy cache-blocked [`BloomFilter`][baclib.hashing.BloomFilter] construction
    ([`bloom_filter`][baclib.seq.kmers.seeds.Seeds.bloom_filter]).

    Attributes:
        hashes: Concatenated 64-bit seed hashes in sequence order.
        positions: Concatenated 0-based start coordinates within each source sequence.
        strands: Concatenated canonical strand signs (+1, -1, or 0 for palindromes).
        offsets: Sequence start offsets into `hashes`, `positions`, and `strands`.
        lengths: Seed counts per sequence.

    Examples:
        Extract minimizers and build their hash-sorted lookup table:

        ```python
        import numpy as np

        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.seeds import MinimizerSeeder
        from baclib.seq.models import Seqs

        seqs = Seqs.random(Alphabet.DNA, n_seqs=2, length=300, rng=3)
        seeds = MinimizerSeeder(k=13, w=8)(seqs)
        t_hashes, t_seq_idx, t_pos, t_strands = seeds.sorted_soa()
        assert seeds.is_sorted is True
        assert len(t_hashes) == seeds.total_elements
        assert bool(np.all(t_hashes[:-1] <= t_hashes[1:]))
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("hashes", "positions", "strands")
    _view_type: ClassVar[type[Any] | None] = Seed
    _preserve_on_replace: ClassVar[tuple[str, ...]] = ("_is_canonical", "_read_infos")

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
    _read_infos: Types.UInt32Array = field(
        default_factory=lambda: Types.EMPTY_U32, init=False, repr=False, compare=False, hash=False
    )

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        out = super()._get_slice(item)
        object.__setattr__(out, "_is_canonical", self._is_canonical)
        if len(self._read_infos) == len(self) and len(out) > 0:
            if isinstance(item, slice) and item.step in (None, 1):
                start, stop, _ = item.indices(len(self))
                object.__setattr__(out, "_read_infos", self._read_infos[start:stop])
            else:
                indices = self._normalize_indices(item)
                object.__setattr__(out, "_read_infos", ReadInfo.clear_orphaned_pair_tags(self._read_infos, indices))
        return out

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        r"""Concatenate `Seeds` batches while preserving canonicality and zero-copy `_read_infos` metadata."""
        all_b = list(batches)
        non_empty = [b for b in all_b if len(b) > 0]
        out = super().concat(all_b)
        if non_empty:
            object.__setattr__(out, "_is_canonical", non_empty[0]._is_canonical)
            if any(len(b._read_infos) == len(b) for b in non_empty):
                parts = [
                    b._read_infos if len(b._read_infos) == len(b) else np.zeros(len(b), dtype=np.uint32)
                    for b in non_empty
                ]
                object.__setattr__(out, "_read_infos", np.concatenate(parts))
        return out

    @property
    def is_canonical(self) -> bool:
        r"""Whether seed hashes encode canonical reverse-complement-invariant k-mers."""
        return self._is_canonical

    @property
    def is_sorted(self) -> bool:
        r"""Whether the hash-sorted target lookup table has already been materialized and cached."""
        return self._sorted_cache is not None

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        cols = Arrow._ragged_to_columns(self, prefix=prefix)
        cols[f"{prefix}_is_canonical"] = Arrow.wrap_shared_column(
            len(self), np.array([int(self._is_canonical)], dtype=np.uint8)
        )
        return cols

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        out: Self = Arrow._ragged_from_columns(cls, cols, prefix=prefix)
        can_k = f"{prefix}_is_canonical"
        if can_k in cols:
            raw = cols[can_k]
            arr = Arrow.coerce_column(
                raw.values if isinstance(raw, Arrow.Column) and not raw.binary else raw,
                np.dtype(np.uint8),
            )
            if len(arr) > 0:
                object.__setattr__(out, "_is_canonical", bool(int(arr[0])))
        return out

    @property
    def seq_indices(self) -> Types.UInt32Array:
        r"""0-based source sequence index for each active seed entry."""
        return self.expand_offsets_u32(self.offsets, self.lengths)

    def sorted_soa(self) -> tuple[Types.UInt64Array, Types.UInt32Array, Types.UInt32Array, Types.Int8Array]:
        r"""Lazily radix-sort and cache active seeds by ascending 64-bit hash for binary search.

        Runs an $O(M)$ least-significant-digit [radix sort](https://en.wikipedia.org/wiki/Radix_sort)
        in [Rust](https://www.rust-lang.org/) over all active seeds ($M$ equals
        `self.total_elements`) and memoizes the 4-tuple for repeated
        [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder] queries.

        Returns:
            Four-tuple `(t_hashes, t_seq_indices, t_positions, t_strands)` sorted in
            non-decreasing order of `t_hashes`.
        """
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
        r"""Eagerly materialize the hash-sorted binary-search table and return `self`.

        Returns:
            This [`Seeds`][baclib.seq.kmers.seeds.Seeds] batch with `is_sorted == True`.
        """
        self.sorted_soa()
        return self

    def bloom_filter(self, *, fpr: float = 0.01) -> BloomFilter:
        r"""Construct (and cache for the default `fpr`) a blocked [`BloomFilter`][baclib.hashing.BloomFilter] over active hashes.

        Supports $O(1)$-per-query negative membership filtering before binary-searching target seed
        tables. Results at `fpr=0.01` are cached on the batch.

        Args:
            fpr: Target false-positive probability in (0.0, 1.0).

        Returns:
            Cache-blocked [`BloomFilter`][baclib.hashing.BloomFilter] populated with all active
            hashes in `self`.
        """
        if fpr == 0.01 and (cached := self._bloom_cache) is not None:
            return cached
        s, e = self.active_bounds
        bf = BloomFilter.from_hashes(self.hashes[s:e], fpr=fpr)
        if fpr == 0.01:
            object.__setattr__(self, "_bloom_cache", bf)
        return bf


class ColoredSeed(Seed["ColoredSeeds"]):
    r"""Zero-copy scalar cursor over one target's positional seeds and deduplicated `color_ids` in [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds]."""

    __slots__ = ()
    _batch: ColoredSeeds

    def __init__(
        self,
        hashes: Types.UInt64Array,
        positions: Types.UInt32Array,
        strands: Types.Int8Array | Sequence[int] | None = None,
        color_ids: Types.UInt32Array | Sequence[int] | None = None,
        color_sets: ColorSets | None = None,
    ) -> None:
        h_arr = np.asarray(hashes, dtype=np.uint64)
        p_arr = np.asarray(positions, dtype=np.uint32)
        s_arr = np.ones(len(h_arr), dtype=np.int8) if strands is None else np.asarray(strands, dtype=np.int8)
        c_arr = np.zeros(len(h_arr), dtype=np.uint32) if color_ids is None else np.asarray(color_ids, dtype=np.uint32)
        self._bind_batch(
            ColoredSeeds(
                hashes=h_arr,
                positions=p_arr,
                strands=s_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(h_arr)], dtype=np.int32),
                color_ids=c_arr,
                color_sets=ColorSets.empty() if color_sets is None else color_sets,
            ),
            0,
        )

    @property
    def color_ids(self) -> Types.UInt32Array:
        r"""Zero-copy view of per-seed row indices into `ColoredSeeds.color_sets`."""
        off = int(self._batch.offsets[self._index])
        return self._batch.color_ids[off : off + int(self._batch.lengths[self._index])]


class ColoredSeeds(Seeds[ColoredSeed], ColoredBase):
    r"""Colored positional [`Seeds`][baclib.seq.kmers.seeds.Seeds] index backed by deduplicated [`ColorSets`][baclib.coloring.ColorSets].

    Subclasses [`Seeds`][baclib.seq.kmers.seeds.Seeds] and [`ColoredBase`][baclib.coloring.ColoredBase],
    retaining full per-target `(hashes, positions, strands)` coordinates so one `.bacz`-persisted
    reference index serves both Stage 1 [`Pseudoaligner`][baclib.seq.kmers.seeds.Pseudoaligner]
    equivalence-class deconvolution and downstream [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder]
    base-level chaining. Lazily caches a sorted `(unique_hashes, unique_color_ids)` lookup table
    for pseudoalignment queries.

    Attributes:
        color_ids: Per-seed row indices into `color_sets`, aligned 1-to-1 with `hashes`.
        color_sets: Shared [`ColorSets`][baclib.coloring.ColorSets] mapping each color class to its
            sorted target sequence indices (0 through `len(self) - 1`).
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("hashes", "positions", "strands", "color_ids")
    _view_type: ClassVar[type[Any] | None] = ColoredSeed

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
    def from_seeds(
        cls,
        seeds: Seeds,
        *,
        names: Sequence[bytes | str] | Types.BytesArray | None = None,
    ) -> Self:
        r"""Compile a positional [`Seeds`][baclib.seq.kmers.seeds.Seeds] batch into a `ColoredSeeds` index in $O(M)$ time.

        Args:
            seeds: Target positional [`Seeds`][baclib.seq.kmers.seeds.Seeds] batch where record
                index $i$ defines target color $i$.
            names: Target identifiers (such as `target_seqs.ids`) stored on `color_sets.names`.

        Returns:
            [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds] batch with eagerly populated
            `(unique_hashes, unique_color_ids)` lookup cache.
        """
        n_targets = len(seeds)
        arr_names, eff_nc = ColorSets.coerce_names(names, n_targets)
        if n_targets == 0:
            out = cls(
                hashes=Types.EMPTY_U64,
                positions=Types.EMPTY_U32,
                strands=Types.EMPTY_I8,
                offsets=Types.EMPTY_I32,
                lengths=Types.EMPTY_I32,
                color_ids=Types.EMPTY_U32,
                color_sets=ColorSets(meta=np.array([eff_nc], dtype=np.int32), names=arr_names),
            )
            object.__setattr__(out, "_is_canonical", seeds.is_canonical)
            return out
        s, e = seeds.active_bounds
        h_act = seeds.hashes[s:e]
        p_act = seeds.positions[s:e]
        st_act = seeds.strands[s:e]
        offs_norm = (seeds.offsets - np.int32(s)).astype(np.int32, copy=False) if s != 0 else seeds.offsets
        nc, item_cids, uniq_h, uniq_c, cs_cols, cs_offs, cs_lens = NativeHash.color_u64_ragged(
            h_act, offs_norm, seeds.lengths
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
            positions=p_act,
            strands=st_act,
            offsets=offs_norm,
            lengths=seeds.lengths,
            color_ids=item_cids,
            color_sets=cs,
        )
        object.__setattr__(out, "_is_canonical", seeds.is_canonical)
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


# Seeder Hierarchy -----------------------------------------------------------------------------------------------------
class SeederBase(Tool[Seqs, Seeds], ABC):
    r"""Abstract base class for positional sequence seeding tools.

    Unifies alphabet validation, rolling vs. integer hasher dispatch (`NtHash2`, `AAHash`,
    `SplitMix64`, `Wang64`, `FNV1a64`), canonical strand-flag propagation, and optional eager
    radix-sorting across [`MinimizerSeeder`][baclib.seq.kmers.seeds.MinimizerSeeder],
    [`SyncmerSeeder`][baclib.seq.kmers.seeds.SyncmerSeeder], and
    [`RandstrobeSeeder`][baclib.seq.kmers.seeds.RandstrobeSeeder].

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] defining valid symbols
            and bit packing.
        hasher: Integer mixer class ([`HasherBase`][baclib.hashing.HasherBase]) or rolling sequence
            hasher ([`SeqHasherBase`][baclib.seq.hashing.SeqHasherBase], such as `NtHash2` or
            `AAHash`).
        k: [k-mer](https://en.wikipedia.org/wiki/K-mer) length in symbols.
        sort_by_hash: If `True`, eagerly invoke [`Seeds.to_sorted`][baclib.seq.kmers.seeds.Seeds.to_sorted]
            on the returned batch for immediate target binary search.
    """

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 10
    sort_by_hash: bool = False
    _hasher_kind: int = field(default=NativeSeq.HASHER_SPLITMIX64, init=False, repr=False, compare=False, hash=False)
    _seq_hasher: SeqHasherBase = field(
        default_factory=lambda: NtHash2.DNA, init=False, repr=False, compare=False, hash=False
    )

    @staticmethod
    def resolve_hasher_kind(use_seq_hasher: bool, int_hasher_cls: type[HasherBase]) -> int:
        r"""Map a sequence-hasher flag and integer mixer class to the native [Rust](https://www.rust-lang.org/) dispatch code.

        Args:
            use_seq_hasher: Whether a rolling [`SeqHasherBase`][baclib.seq.hashing.SeqHasherBase]
                (such as `NtHash2` or `AAHash`) is active.
            int_hasher_cls: Integer [`HasherBase`][baclib.hashing.HasherBase] subclass used
                when `use_seq_hasher` is `False`.

        Returns:
            `NativeSeq.HASHER_*` dispatch constant selecting the Rust hashing kernel.
        """
        if use_seq_hasher:
            return NativeSeq.HASHER_SEQ
        if issubclass(int_hasher_cls, Wang64):
            return NativeSeq.HASHER_WANG64
        if issubclass(int_hasher_cls, FNV1a64):
            return NativeSeq.HASHER_FNV1A64
        return NativeSeq.HASHER_SPLITMIX64

    def resolve_hasher(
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
    def is_canonical(self) -> bool:
        r"""Whether this seeder emits canonical strand-invariant seed hashes."""
        return False

    @abstractmethod
    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        r"""Extract [`Seeds`][baclib.seq.kmers.seeds.Seeds] from a non-empty `batch`."""
        ...

    def __call__(self, seqs: Seqs[Any], /) -> Seeds:
        r"""Extract positional [`Seeds`][baclib.seq.kmers.seeds.Seeds] from every sequence in `seqs`.

        Records canonicality metadata on the output batch and eagerly radix-sorts the seed
        table when `self.sort_by_hash` is `True`.

        Args:
            seqs: Input [`Seqs`][baclib.seq.models.Seqs] batch of biological sequences.

        Returns:
            A [`Seeds`][baclib.seq.kmers.seeds.Seeds] batch aligned 1-to-1 with `seqs`
            (empty when `len(seqs) == 0`).
        """
        if len(seqs) == 0:
            out = Seeds.empty()
            object.__setattr__(out, "_is_canonical", self.is_canonical)
            return out
        inst = self._extract_seeds(seqs)
        object.__setattr__(inst, "_is_canonical", self.is_canonical)
        if isinstance(seqs, Reads) and len(seqs.infos) == len(inst):
            object.__setattr__(inst, "_read_infos", seqs.infos)
        return inst.to_sorted() if self.sort_by_hash else inst


class MinimizerSeeder(SeederBase):
    r"""Windowed $(w, k)$-minimizer seeder ([minimap2](https://github.com/lh3/minimap2) / [simd-minimizers](https://github.com/rust-seq/simd-minimizers) style).

    Slides a window of $w$ consecutive [k-mers](https://en.wikipedia.org/wiki/K-mer) (spanning
    $k + w - 1$ symbols) along each valid non-ambiguous run and emits the minimum-hash k-mer per
    window (deduplicating consecutive identical positions). On random sequences, $(w, k)$-minimizers
    achieve expected seed density $d \approx 2 / (w + 1)$ while guaranteeing at least one seed in
    every window of $w$ k-mers. Runs in $O(L)$ time via the `simd-minimizers`
    [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) fast path (Groot
    Koerkamp & Pibiri 2024) for default unseeded 4-letter DNA `NtHash2` ($k \le 32$, with odd
    $k + w - 1$ when `canonical=True`), while the scalar monotonic ring-buffer deque handles custom
    seeds, RNA, protein (including `Alphabet.AMINO` with `AAHash`), even windows, integer hashers,
    and $k > 32$.

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet].
        hasher: Rolling or integer hasher (pass `NtHash2` for DNA SIMD acceleration or `AAHash`
            for proteins).
        k: k-mer length in symbols.
        w: Window size in consecutive k-mers ($w \ge 1$; `w=1` emits every valid k-mer).
        canonical: If `True`, hash canonical reverse-complement-invariant k-mers and record
            strand orientation (+1, -1, or 0 for palindromes) in `Seeds.strands`.

    References:
        - Roberts, M., et al. (2004). Reducing storage requirements for biological sequence
          comparison. *Bioinformatics*, 20(18), 3363-3369.
        - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences.
          *Bioinformatics*, 34(18), 3094-3100.
        - Groot Koerkamp, R., & Pibiri, G. E. (2024). SimdMinimizers: computing random
          minimizers, fast. *bioRxiv* / *SEA*.

    Examples:
        Extract canonical $(10, 15)$-minimizers and verify expected density $\approx 2/(w+1)$:

        ```python
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.hashing import NtHash2
        from baclib.seq.kmers.seeds import MinimizerSeeder
        from baclib.seq.models import Seqs

        seqs = Seqs.random(Alphabet.DNA, n_seqs=1, length=2000, rng=42)
        seeds = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, w=10, canonical=True)(seqs)
        density = len(seeds[0]) / (2000 - 15 + 1)
        assert 0.12 < density < 0.28
        ```
    """

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 15
    w: int = 10
    canonical: bool = False

    def __post_init__(self) -> None:
        if self.w < 1:
            raise ValueError(f"w must be >= 1; got {self.w}.")
        hk, seq_hasher = self.resolve_hasher(canonical=self.canonical)
        object.__setattr__(self, "_hasher_kind", hk)
        object.__setattr__(self, "_seq_hasher", seq_hasher)

    @property
    def is_canonical(self) -> bool:
        r"""Whether this seeder emits canonical strand-invariant minimizer hashes."""
        return self.canonical

    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        return NativeSeq.extract_minimizers(
            batch, self.k, self.w, self.canonical, self._hasher_kind, self.alphabet, self._seq_hasher, Seeds
        )


class SyncmerSeeder(SeederBase):
    r"""Closed $(k, s)$-syncmer seeder (Edgar 2021).

    Selects every [k-mer](https://en.wikipedia.org/wiki/K-mer) whose smallest-hash internal $s$-mer
    (out of $k - s + 1$ contained $s$-mers) occurs at offset 0 or $k - s$. Because selection
    depends only on the k-mer itself rather than flanking bases, closed syncmers improve seed
    conservation under substitutions and indels while achieving expected density
    $d = 2 / (k - s + 1)$ and a maximum gap of $k - s$ bases between adjacent seeds. Runs in
    $O(L)$ time using the [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
    closed-syncmer fast path ([simd-minimizers](https://github.com/rust-seq/simd-minimizers)) for
    4-letter DNA `NtHash2` ($k \le 32$) and a rolling monotonic deque otherwise.

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet].
        hasher: Rolling or integer hasher (pass `NtHash2` for DNA SIMD acceleration).
        k: Outer k-mer length in symbols.
        s: Internal sub-k-mer length satisfying $1 \le s < k$.
        canonical: If `True`, hash canonical reverse-complement-invariant $s$-mers and $k$-mers
            using tie-safe endpoint equality and record strand orientation (+1, -1, or 0 for
            palindromes) in `Seeds.strands`.

    References:
        - Edgar, R. (2021). Syncmers are more sensitive than minimizers for selecting conserved
          k-mers in biological sequences. *PeerJ*, 9, e10805.
        - Groot Koerkamp, R., & Pibiri, G. E. (2024). SimdMinimizers: computing random
          minimizers, fast. *bioRxiv* / *SEA*.

    Examples:
        Extract closed $(15, 5)$-syncmers and verify the bounded gap property ($\le k - s$):

        ```python
        import numpy as np

        from baclib.seq.alphabet import Alphabet
        from baclib.seq.hashing import NtHash2
        from baclib.seq.kmers.seeds import SyncmerSeeder
        from baclib.seq.models import Seqs

        seqs = Seqs.random(Alphabet.DNA, n_seqs=1, length=1000, rng=19)
        seeds = SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=15, s=5)(seqs)
        pos = seeds[0].positions
        assert len(pos) > 50
        assert int(np.max(np.diff(pos))) <= 15 - 5
        ```
    """

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 15
    s: int = 5
    canonical: bool = False

    def __post_init__(self) -> None:
        hk, seq_hasher = self.resolve_hasher(canonical=self.canonical)
        if self.s < 1 or self.s >= self.k:
            raise ValueError(f"Sub-k-mer size s ({self.s}) must satisfy 1 <= s < k ({self.k}).")
        object.__setattr__(self, "_hasher_kind", hk)
        object.__setattr__(self, "_seq_hasher", seq_hasher)

    @property
    def is_canonical(self) -> bool:
        r"""Whether this seeder emits canonical strand-invariant syncmer hashes."""
        return self.canonical

    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        return NativeSeq.extract_syncmers(
            batch, self.k, self.s, self.canonical, self._hasher_kind, self.alphabet, self._seq_hasher, Seeds
        )


class RandstrobeSeeder(SeederBase):
    r"""Syncmer-linked order-2 randstrobe seeder (Sahlin 2021; [strobealign](https://github.com/ksahlin/strobealign)).

    Extracts closed $(k, s)$-syncmers and links each anchor strobe $i$ to a downstream partner
    strobe $j$ within window $[i + w_{\min}, \min(i + w_{\max}, m - 1)]$ minimizing the mixed
    combined hash of the two strobes. Emits strobe hash, anchor position, and forward strand (+1)
    in $O(L + m (w_{\max} - w_{\min} + 1))$ time. Because the two
    [k-mer](https://en.wikipedia.org/wiki/K-mer) strobes are separated by a flexible gap,
    randstrobes tolerate substitutions and small indels between strobes for both noisy DNA and
    divergent protein seeding.

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet].
        hasher: Rolling or integer hasher.
        k: Individual strobe k-mer length in symbols.
        s: Internal closed-syncmer length satisfying $1 \le s < k$.
        w_min: Minimum partner strobe offset in syncmer units ($w_{\min} \ge 1$).
        w_max: Maximum partner strobe offset in syncmer units ($w_{\max} \ge w_{\min}$).

    References:
        - Sahlin, K. (2021). Effective sequence similarity detection with strobemers. *Genome
          Research*, 31(11), 2080-2094.
        - Sahlin, K. (2022). Strobealign: flexible seed size enables ultra-fast and accurate
          read alignment. *Genome Biology*, 23, 260.

    Examples:
        Seed two homologous DNA sequences differing by a point substitution with randstrobes:

        ```python
        import numpy as np

        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.seeds import RandstrobeSeeder
        from baclib.seq.models import Seqs

        ref = Seqs.random(Alphabet.DNA, n_seqs=1, length=600, rng=29)[0].seq.tobytes()
        mut = ref[:300] + (b"C" if ref[300:301] != b"C" else b"G") + ref[301:]
        seeder = RandstrobeSeeder(alphabet=Alphabet.DNA, k=13, s=9, w_min=2, w_max=6)
        seeds = seeder(Seqs.from_parts([b"ref", b"mut"], [ref, mut]))
        shared = np.intersect1d(seeds[0].hashes, seeds[1].hashes)
        assert len(seeds[0]) > 20 and len(shared) > 15
        ```
    """

    alphabet: Alphabet = Alphabet.MMSEQS
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 10
    s: int = 5
    w_min: int = 1
    w_max: int = 5

    def __post_init__(self) -> None:
        hk, seq_hasher = self.resolve_hasher()
        if self.s < 1 or self.s >= self.k:
            raise ValueError("Sub-k-mer size (s) must be strictly less than k-mer size (k).")
        if self.w_min < 1 or self.w_max < self.w_min:
            raise ValueError(f"Invalid strobe window [{self.w_min}, {self.w_max}].")
        object.__setattr__(self, "_hasher_kind", hk)
        object.__setattr__(self, "_seq_hasher", seq_hasher)

    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        return NativeSeq.extract_randstrobes(
            batch, self.k, self.s, self.w_min, self.w_max, self._hasher_kind, self.alphabet, self._seq_hasher, Seeds
        )


class ProfileSeeder(Tool[Motifs, Seeds]):
    r"""Branch-and-bound [k-mer](https://en.wikipedia.org/wiki/K-mer) neighborhood seeder over [`Motifs`][baclib.seq.motifs.Motifs] and [`Profiles`][baclib.seq.motifs.Profiles] ([MMseqs2](https://github.com/soedinglab/MMseqs2)-style).

    At every length-$k$ column window of a position-specific log-odds matrix, performs
    suffix-upper-bound pruned depth-first search over alphabet symbols ordered by column score to
    retain the top `max_kmer_per_pos` neighborhood k-mers whose cumulative log-odds bit score meets
    `min_score`. Optionally projects profiles onto a reduced alphabet (such as `Alphabet.MMSEQS`)
    before enumeration for sensitive profile-to-sequence prefiltering across protein families or
    regulatory motifs (such as dnaA boxes).

    Attributes:
        alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet] onto which input motifs or
            profiles are projected before seeding (`None` keeps the motif's native alphabet).
        hasher: Rolling or integer hasher used to hash enumerated neighborhood k-mers.
        k: Seed k-mer width in columns ($k \ge 1$).
        min_score: Minimum cumulative log-odds score in bits required to emit a neighborhood k-mer.
        max_kmer_per_pos: Upper cap on the number of highest-scoring neighborhood k-mers kept per
            column window (at least 1).
        canonical: Whether to canonicalize reverse-complement DNA or RNA neighborhood k-mers.
        sort_by_hash: If `True`, eagerly radix-sort the returned [`Seeds`][baclib.seq.kmers.seeds.Seeds].

    References:
        - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence
          searching for the analysis of massive data sets. *Nature Biotechnology*, 35(11),
          1026-1028.

    Examples:
        Enumerate high-scoring neighborhood 7-mers from a conserved dnaA-box motif:

        ```python
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.kmers.seeds import ProfileSeeder
        from baclib.seq.models import Seqs
        from baclib.seq.motifs import Motifs

        sites = Seqs.from_parts(
            [b"b1", b"b2", b"b3", b"b4"],
            [b"TTATCCACA", b"TTATCCACA", b"TTATACACA", b"TTATCCACA"],
        )
        motifs = Motifs.from_seqs(sites, id=b"dnaA_box", alphabet=Alphabet.DNA)
        seeds = ProfileSeeder(k=7, min_score=6.0, max_kmer_per_pos=16)(motifs)
        assert len(seeds) == 1
        assert len(seeds[0]) >= 3
        ```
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

    def __call__(self, motifs: Motifs[Any], /) -> Seeds:
        r"""Extract branch-and-bound neighborhood [`Seeds`][baclib.seq.kmers.seeds.Seeds] from `motifs`.

        Projects `motifs` onto `self.alphabet` when configured, converts natural-log odds into
        bits, and invokes the parallel [Rust](https://www.rust-lang.org/) DFS enumerator.

        Args:
            motifs: Input [`Motifs`][baclib.seq.motifs.Motifs] or
                [`Profiles`][baclib.seq.motifs.Profiles] batch.

        Returns:
            [`Seeds`][baclib.seq.kmers.seeds.Seeds] batch aligned 1-to-1 with `motifs`, optionally
            pre-sorted when `self.sort_by_hash` is `True`.

        Raises:
            ValueError: If the effective alphabet and `(hasher, k, canonical)` configuration fails
                validation (for example `canonical=True` on a non-complementable alphabet or
                `k * bits_per_char > 64` with an integer hasher).
        """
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
        inst = NativeAlign.profile_extract_seeds(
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
            sort_by_hash=False,
            out_cls=Seeds,
        )
        object.__setattr__(inst, "_is_canonical", is_canon)
        return inst.to_sorted() if self.sort_by_hash else inst


# Seed Coloring & Quorum Pseudoalignment Tools -------------------------------------------------------------------------
class SeedColorer(Tool[Seeds, ColoredSeeds]):
    r"""Pipeline [`Tool`][baclib.pipeline.Tool] compiling positional [`Seeds`][baclib.seq.kmers.seeds.Seeds] into [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds].

    Chains after any [`SeederBase`][baclib.seq.kmers.seeds.SeederBase] via `|`
    (e.g., `MinimizerSeeder(k=21, w=5, canonical=True) | SeedColorer(names=loci.ids)`) to build
    a `.bacz`-savable colored seed index in $O(M)$ [Rust](https://www.rust-lang.org/)
    [radix sort](https://en.wikipedia.org/wiki/Radix_sort) time.

    Attributes:
        names: Target color names aligned to indices 0 through `len(seeds) - 1`.
    """

    streamable: ClassVar[bool] = False

    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)

    def __call__(self, seeds: Seeds, /) -> ColoredSeeds:
        r"""Assign deduplicated target color classes to every seed occurrence in `seeds`.

        Args:
            seeds: Target positional [`Seeds`][baclib.seq.kmers.seeds.Seeds] batch.

        Returns:
            A [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds] batch with cached unique-hash
            color lookup table.

        Examples:
            ```python
            from baclib.seq.alphabet import Alphabet
            from baclib.seq.kmers.seeds import MinimizerSeeder, SeedColorer
            from baclib.seq.models import Seqs

            loci = Seqs.random(Alphabet.DNA, n_seqs=2, length=300, rng=5)
            indexer = MinimizerSeeder(k=15, w=5, canonical=True) | SeedColorer(names=loci.ids)
            colored = indexer(loci)
            assert colored.is_colored and colored.num_colors == 2
            ```
        """
        return ColoredSeeds.from_seeds(seeds, names=self.names if len(self.names) > 0 else None)


class Pseudoaligner(Tool[tuple[Seeds, ColoredSeeds], EquivalenceClasses]):
    r"""Parallel quorum and exact equivalence-class pseudoalignment engine over [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds].

    Maps each query sequence or paired template's seed hashes against a pre-indexed
    [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds] target panel in parallel across
    [Rayon](https://github.com/rayon-rs/rayon) workers, aggregating identical compatible target
    sets into weighted [`EquivalenceClasses`][baclib.coloring.EquivalenceClasses]. Supports strict
    intersection (`min_fraction=1.0`, [Kallisto](https://pachterlab.github.io/kallisto/) /
    [Themisto](https://github.com/algbio/themisto) style), error-tolerant quorum voting,
    high-frequency seed capping (`max_targets_per_seed`), and template-level paired-end voting.

    Use `.bind_targets(colored_seeds)` to produce a streamable unary tool composable with any
    seeder (`MinimizerSeeder(...) | Pseudoaligner().bind_targets(colored_seeds)`).

    Attributes:
        min_fraction: Minimum fraction in (0.0, 1.0] of a query's informative matching target seeds
            that must support a target to include it (1.0 enforces strict intersection).
        min_hits: Minimum number of matching target seeds required on a query or template to emit
            an equivalence class (at least 1).
        max_targets_per_seed: Upper cap on color-set cardinality per seed (0 disables capping;
            seeds exceeding the cap are skipped unless all hits on the query exceed it).
        deduplicate_query_hashes: If `True`, deduplicate repeated hashes within each query before
            tallying votes.
        pair_mode: Paired-end template combination strategy when `queries` come from paired
            [`Reads`][baclib.seq.reads.models.Reads] (intersects per-mate equivalence classes with
            single-mate fallback, pools R1 and R2 hashes, or scores mates independently).
    """

    type PairMode = Literal["intersect", "pool", "independent"]

    _PAIR_MODE_CODES: ClassVar[dict[str, int]] = {
        "independent": NativeHash.PAIR_MODE_INDEPENDENT,
        "intersect": NativeHash.PAIR_MODE_INTERSECT,
        "pool": NativeHash.PAIR_MODE_POOL,
    }

    min_fraction: float = 0.8
    min_hits: int = 1
    max_targets_per_seed: int = 0
    deduplicate_query_hashes: bool = True
    pair_mode: PairMode = "intersect"

    def __post_init__(self) -> None:
        mf = float(self.min_fraction)
        if not (0.0 < mf <= 1.0):
            raise ValueError(f"min_fraction must be in (0.0, 1.0], got {self.min_fraction}.")
        if self.min_hits < 1:
            raise ValueError(f"min_hits must be >= 1, got {self.min_hits}.")
        if self.max_targets_per_seed < 0:
            raise ValueError(f"max_targets_per_seed must be >= 0, got {self.max_targets_per_seed}.")
        if self.pair_mode not in self._PAIR_MODE_CODES:
            raise ValueError(f"pair_mode must be 'intersect', 'pool', or 'independent', got {self.pair_mode!r}.")
        object.__setattr__(self, "min_fraction", mf)
        object.__setattr__(self, "min_hits", int(self.min_hits))
        object.__setattr__(self, "max_targets_per_seed", int(self.max_targets_per_seed))
        object.__setattr__(self, "deduplicate_query_hashes", bool(self.deduplicate_query_hashes))

    def __call__(self, queries: Seeds, targets: ColoredSeeds, /) -> EquivalenceClasses:
        r"""Pseudoalign query `Seeds` against a pre-indexed `ColoredSeeds` panel into `EquivalenceClasses`.

        When `queries` carries paired [`ReadInfo`][baclib.seq.reads.models.ReadInfo] metadata propagated
        from [`Reads`][baclib.seq.reads.models.Reads] and `pair_mode != "independent"`, each intact
        (R1, R2) pair is scored as one DNA template (weight 1.0, `n_queries` equal to total
        templates).

        Args:
            queries: Query [`Seeds`][baclib.seq.kmers.seeds.Seeds] extracted from sequencing reads
                or contigs using the same seeder parameters as `targets`.
            targets: Indexed [`ColoredSeeds`][baclib.seq.kmers.seeds.ColoredSeeds] reference panel.

        Returns:
            Weighted [`EquivalenceClasses`][baclib.coloring.EquivalenceClasses] summarizing all
            mapped queries or templates, ready for
            [`EquivalenceClasses.merge`][baclib.coloring.EquivalenceClasses.merge] or
            [`EquivalenceClasses.deconvolve`][baclib.coloring.EquivalenceClasses.deconvolve].

        Examples:
            ```python
            from baclib.seq.alphabet import Alphabet
            from baclib.seq.kmers.seeds import MinimizerSeeder, Pseudoaligner, SeedColorer
            from baclib.seq.models import Seqs

            loci = Seqs.random(Alphabet.DNA, n_seqs=2, length=300, rng=9)
            seeder = MinimizerSeeder(k=15, w=5, canonical=True)
            index = SeedColorer(names=loci.ids)(seeder(loci))
            ecs = Pseudoaligner(min_fraction=0.8)(seeder(loci), index)
            assert ecs.n_mapped == 2 and ecs.num_colors == 2
            ```
        """
        n_q = len(queries)
        pm_code = self._PAIR_MODE_CODES[self.pair_mode]
        read_infos = (
            queries._read_infos
            if (pm_code != NativeHash.PAIR_MODE_INDEPENDENT and len(queries._read_infos) == n_q and n_q > 0)
            else None
        )
        if n_q == 0 or len(targets) == 0 or not targets.is_colored:
            n_q_eff = (
                n_q - int(np.count_nonzero(ReadInfo.intact_pair_starts(read_infos))) if read_infos is not None else n_q
            )
            return EquivalenceClasses(
                meta=targets.color_sets.meta,
                names=targets.color_sets.names,
                query_meta=np.array([n_q_eff, 0], dtype=np.uint64),
            )
        uniq_h, uniq_c = targets.color_lookup()
        nc, n_q_eff, n_mapped, cols, offs, lens, cnts = NativeHash.pseudoalign_quorum(
            queries,
            uniq_h,
            uniq_c,
            targets.color_sets,
            self.min_fraction,
            self.min_hits,
            self.max_targets_per_seed,
            self.deduplicate_query_hashes,
            read_infos,
            pm_code,
        )
        return EquivalenceClasses(
            colors=cols,
            offsets=offs,
            lengths=lens,
            counts=cnts,
            meta=np.array([nc], dtype=np.int32),
            names=targets.color_sets.names if len(targets.color_sets.names) == nc else Types.EMPTY_BYTES,
            query_meta=np.array([n_q_eff, n_mapped], dtype=np.uint64),
        )
