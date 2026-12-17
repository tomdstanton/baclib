r"""Positional sequence seeding engines and strand-aware ragged seed containers.

Positional seeders reduce raw biological sequences or position-specific profiles into sparse,
coordinate-preserving 64-bit hash anchors for downstream alignment and clustering pipelines
(`Seeds -> Anchors -> Chains -> PairwiseAlignments`). In microbial genomics, choosing the
right seeding geometry controls the trade-off between indexing speed and sensitivity across
closely related strain assemblies, error-prone long reads, and divergent protein families.

All extractors inherit from [`Tool`][baclib.pipeline.Tool], dispatch into parallel Rust
kernels (including SIMD fast paths for 4-letter DNA `NtHash2` with $k \le 32$), and return
ragged [`Seeds`][baclib.seq.kmers.seeds.Seeds] containers with lazily cached radix-sorted
lookup tables and blocked Bloom filters:

- [`MinimizerSeeder`][baclib.seq.kmers.seeds.MinimizerSeeder]: Windowed $(w, k)$-minimizers
  (`minimap2` / `simd-minimizers` style) with expected random-sequence density
  $d \approx \frac{2}{w + 1}$ and guaranteed coverage of at least one seed every $w$
  consecutive $k$-mers (Roberts et al. 2004; Groot Koerkamp & Pibiri 2024).
- [`SyncmerSeeder`][baclib.seq.kmers.seeds.SyncmerSeeder]: Closed $(k, s)$-syncmers selecting
  every $k$-mer whose minimum-hash $s$-mer sits at offset $0$ or $k - s$, yielding expected
  density $d = \frac{2}{k - s + 1}$ and bounded inter-seed spacing $\le k - s$ without
  neighboring-window context sensitivity (Edgar 2021).
- [`RandstrobeSeeder`][baclib.seq.kmers.seeds.RandstrobeSeeder]: Order-2 syncmer-linked
  randstrobes pairing each anchor syncmer $h_i$ with a downstream partner $h_j$
  ($j \in [i + w_{\min}, i + w_{\max}]$) minimizing $\operatorname{mix}(h_i \oplus
  \operatorname{mix}(h_j))$ for mutation- and indel-tolerant seeding (Sahlin 2021).
- [`ProfileSeeder`][baclib.seq.kmers.seeds.ProfileSeeder]: Branch-and-bound $k$-mer
  neighborhood enumeration over [`Motifs`][baclib.seq.motifs.Motifs] /
  [`Profiles`][baclib.seq.motifs.Profiles] (`MMseqs2`-style; Steinegger & Söding 2017).

References:
    - Roberts, M., Hayes, W., Hunt, B. R., Mount, S. M., & Yorke, J. A. (2004). Reducing
      storage requirements for biological sequence comparison. *Bioinformatics*, 20(18),
      3363–3369.
    - Groot Koerkamp, R., & Pibiri, G. E. (2024). SimdMinimizers: computing random minimizers,
      fast. *bioRxiv* / *SEA*.
    - Edgar, R. (2021). Syncmers are more sensitive than minimizers for selecting conserved
      k-mers in biological sequences. *PeerJ*, 9, e10805.
    - Sahlin, K. (2021). Effective sequence similarity detection with strobemers. *Genome
      Research*, 31(11), 2080–2094.
    - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence
      searching for the analysis of massive data sets. *Nature Biotechnology*, 35(11),
      1026–1028.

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
    assert bool(fwd.bloom_filter().contains(fwd[0].hashes).all())
    ```
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.align import NativeAlign
from baclib._native.loader import Native
from baclib._native.seq import NativeSeq
from baclib.hashing import BloomFilter, FNV1a64, HasherBase, SplitMix64, Wang64
from baclib.pipeline import Tool
from baclib.seq.alphabet import Alphabet
from baclib.seq.hashing import NtHash2, SeqHasherBase
from baclib.seq.models import Seqs
from baclib.seq.motifs import Motifs
from baclib.struct import RaggedBatch, View
from baclib.types import Types


# Seed Containers ------------------------------------------------------------------------------------------------------
class Seed(View["Seeds"]):
    r"""Zero-copy scalar cursor over one sequence's positional seed hashes, coordinates, and strands in [`Seeds`][baclib.seq.kmers.seeds.Seeds]."""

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


class Seeds(RaggedBatch[Seed]):
    r"""Ragged Structure-of-Arrays (SoA) container for per-sequence strand-aware positional seeds.

    Stores extracted 64-bit seed hashes together with 0-based sequence start coordinates and
    canonical strand orientations (`+1` forward, `-1` reverse complement, `0` palindrome) in
    flat contiguous NumPy arrays. Supports lazy $O(M)$ LSD radix-sorting
    ([`sorted_soa`][baclib.seq.kmers.seeds.Seeds.sorted_soa]) for fast binary-search anchor
    matching and lazy cache-blocked [`BloomFilter`][baclib.hashing.BloomFilter] construction
    ([`bloom_filter`][baclib.seq.kmers.seeds.Seeds.bloom_filter]).

    Attributes:
        hashes: Flat 1D `uint64` array of 64-bit seed hashes concatenated in sequence order.
        positions: Flat 1D `uint32` array of 0-based start coordinates within each source sequence.
        strands: Flat 1D `int8` array of canonical strand signs (`+1`, `-1`, or `0` palindrome).
        offsets: 1D `int32` array of sequence start offsets into `hashes`, `positions`, and
            `strands`.
        lengths: 1D `int32` array of seed counts per sequence.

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
        r"""Whether the hash-sorted target lookup table has already been materialized and cached."""
        return self._sorted_cache is not None

    @property
    def seq_indices(self) -> Types.UInt32Array:
        r"""1D `uint32` array mapping each active seed entry to its 0-based source sequence index."""
        return self.expand_offsets_u32(self.offsets, self.lengths)

    def sorted_soa(self) -> tuple[Types.UInt64Array, Types.UInt32Array, Types.UInt32Array, Types.Int8Array]:
        r"""Lazily radix-sort and cache active seeds by ascending 64-bit hash for binary search.

        Executes an $O(M)$ least-significant-digit radix sort in Rust over all active seeds
        (`M = self.total_elements`) and memoizes the 4-tuple on this batch for repeated
        [`AnchorFinder`][baclib.seq.align.anchors.AnchorFinder] queries.

        Returns:
            A 4-tuple `(t_hashes, t_seq_indices, t_positions, t_strands)` sorted in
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

        Enables fast $O(1)$-per-query negative membership filtering before binary-searching
        target seed tables. Results at the default `fpr=0.01` are cached on the batch.

        Args:
            fpr: Target false-positive probability in `(0.0, 1.0)` (defaults to `0.01`).

        Returns:
            A cache-blocked [`BloomFilter`][baclib.hashing.BloomFilter] populated with all
            active hashes in `self`.
        """
        if fpr == 0.01 and (cached := self._bloom_cache) is not None:
            return cached
        s, e = self.active_bounds
        bf = BloomFilter.from_hashes(self.hashes[s:e], fpr=fpr)
        if fpr == 0.01:
            object.__setattr__(self, "_bloom_cache", bf)
        return bf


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
            and bit packing (defaults to `Alphabet.DNA`).
        hasher: Integer mixer class ([`HasherBase`][baclib.hashing.HasherBase], default
            `SplitMix64`) or rolling sequence hasher ([`SeqHasherBase`][baclib.seq.hashing.SeqHasherBase],
            e.g., `NtHash2` or `AAHash`).
        k: $k$-mer length in symbols (defaults to `10`).
        sort_by_hash: If `True`, eagerly invoke [`Seeds.to_sorted`][baclib.seq.kmers.seeds.Seeds.to_sorted]
            on the returned batch for immediate target binary search.
    """

    alphabet: Alphabet = Alphabet.DNA
    hasher: type[HasherBase] | SeqHasherBase = SplitMix64
    k: int = 10
    sort_by_hash: bool = False

    @staticmethod
    def resolve_hasher_kind(use_seq_hasher: bool, int_hasher_cls: type[HasherBase]) -> int:
        r"""Map a sequence-hasher flag and integer mixer class to the native Rust dispatch code.

        Args:
            use_seq_hasher: Whether a rolling [`SeqHasherBase`][baclib.seq.hashing.SeqHasherBase]
                (such as `NtHash2` or `AAHash`) is active.
            int_hasher_cls: Integer [`HasherBase`][baclib.hashing.HasherBase] subclass used
                when `use_seq_hasher` is `False`.

        Returns:
            An integer `NativeSeq.HASHER_*` dispatch constant selecting the Rust hashing kernel.
        """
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
            object.__setattr__(out, "_is_canonical", self._is_canonical)
            return out
        inst = self._extract_seeds(seqs)
        object.__setattr__(inst, "_is_canonical", self._is_canonical)
        return inst.to_sorted() if self.sort_by_hash else inst


class MinimizerSeeder(SeederBase):
    r"""Windowed $(w, k)$-minimizer seeder (`minimap2` / `simd-minimizers` style).

    Slides a window of $w$ consecutive $k$-mers (spanning $k + w - 1$ symbols) along each
    valid non-ambiguous run and emits the minimum-hash $k$-mer per window (deduplicating
    consecutive identical positions). On random sequences, $(w, k)$-minimizers achieve an
    expected seed density of

    $$d \approx \frac{2}{w + 1}$$

    while strictly guaranteeing at least one seed in every window of $w$ $k$-mers. Runs in
    $O(L)$ linear time via a SIMD vectorized kernel (`simd-minimizers`; Groot Koerkamp &
    Pibiri 2024) for 4-letter DNA `NtHash2` with $k \le 32$, and a cache-friendly monotonic
    ring-buffer deque for arbitrary alphabets (including `Alphabet.AMINO` with `AAHash`),
    integer hashers, or $k > 32$.

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] (defaults to `Alphabet.DNA`).
        hasher: Rolling or integer hasher (defaults to `SplitMix64`; pass `NtHash2` for DNA
            SIMD acceleration or `AAHash` for proteins).
        k: $k$-mer length in symbols (defaults to `15`).
        w: Window size in consecutive $k$-mers ($w \ge 1$; `w=1` emits every valid $k$-mer;
            defaults to `10`).
        canonical: If `True`, hash canonical reverse-complement-invariant $k$-mers and record
            strand orientation (`+1`, `-1`, or `0` palindrome) in `Seeds.strands`.

    References:
        - Roberts, M., et al. (2004). Reducing storage requirements for biological sequence
          comparison. *Bioinformatics*, 20(18), 3363–3369.
        - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences.
          *Bioinformatics*, 34(18), 3094–3100.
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
        self._resolve_hasher(canonical=self.canonical)

    @property
    def _is_canonical(self) -> bool:
        return self.canonical

    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        hk, seq_hasher = self._resolve_hasher(canonical=self.canonical)
        return NativeSeq.extract_minimizers(batch, self.k, self.w, self.canonical, hk, self.alphabet, seq_hasher, Seeds)


class SyncmerSeeder(SeederBase):
    r"""Closed $(k, s)$-syncmer seeder (Edgar 2021).

    Selects every $k$-mer whose smallest-hash internal $s$-mer (out of $m = k - s + 1$
    contained $s$-mers) occurs at the first offset ($t = 0$) or the last offset ($t = k - s$).
    Unlike minimizers, closed syncmer selection depends solely on the $k$-mer itself rather
    than flanking bases, improving seed conservation under substitutions and indels across
    divergent microbial strains while guaranteeing an expected density of

    $$d = \frac{2}{k - s + 1}$$

    and a strict maximum gap of $k - s$ bases between adjacent seeds. Executes in $O(L)$ time
    using the SIMD closed-syncmer fast path for 4-letter DNA `NtHash2` ($k \le 32$) and a
    rolling monotonic deque otherwise.

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] (defaults to `Alphabet.DNA`).
        hasher: Rolling or integer hasher (defaults to `SplitMix64`; pass `NtHash2` for DNA
            SIMD acceleration).
        k: Outer $k$-mer length in symbols (defaults to `15`).
        s: Internal sub-$k$-mer length satisfying $1 \le s < k$ (defaults to `5`).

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

    def __post_init__(self) -> None:
        self._resolve_hasher()
        if self.s < 1 or self.s >= self.k:
            raise ValueError(f"Sub-k-mer size s ({self.s}) must satisfy 1 <= s < k ({self.k}).")

    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        hk, seq_hasher = self._resolve_hasher()
        return NativeSeq.extract_syncmers(batch, self.k, self.s, hk, self.alphabet, seq_hasher, Seeds)


class RandstrobeSeeder(SeederBase):
    r"""Syncmer-linked order-2 randstrobe seeder (Sahlin 2021 / `strobealign`).

    Extracts closed $(k, s)$-syncmers with hashes $h_0, \dots, h_{m-1}$ and start positions
    $p_0, \dots, p_{m-1}$, then links each anchor strobe $i$ to a downstream partner strobe
    $j \in [i + w_{\min},\; \min(i + w_{\max}, m - 1)]$ minimizing the pseudo-random combined
    hash:

    $$h_{\text{strobe}}(i) = \min_{j \in [i + w_{\min},\, \min(i + w_{\max}, m - 1)]} \operatorname{mix}\!\left(h_i \oplus \operatorname{mix}(h_j)\right)$$

    Emits `(h_strobe(i), p_i, +1)` in $O(L + m (w_{\max} - w_{\min} + 1))$ time. Because the
    two $k$-mer strobes are separated by a flexible gap, randstrobes stay intact even when
    substitutions or small indels occur between strobes, making them effective both for noisy
    bacterial DNA and (with default `Alphabet.MMSEQS`) for remote prokaryotic protein
    homology seeding.

    Attributes:
        alphabet: Sequence [`Alphabet`][baclib.seq.alphabet.Alphabet] (defaults to
            `Alphabet.MMSEQS` reduced 13-letter protein alphabet).
        hasher: Rolling or integer hasher (defaults to `SplitMix64`).
        k: Individual strobe $k$-mer length in symbols (defaults to `10`).
        s: Internal closed-syncmer length satisfying $1 \le s < k$ (defaults to `5`).
        w_min: Minimum partner strobe offset in syncmer units ($w_{\min} \ge 1$; defaults to `1`).
        w_max: Maximum partner strobe offset in syncmer units ($w_{\max} \ge w_{\min}$;
            defaults to `5`).

    References:
        - Sahlin, K. (2021). Effective sequence similarity detection with strobemers. *Genome
          Research*, 31(11), 2080–2094.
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
        self._resolve_hasher()
        if self.s < 1 or self.s >= self.k:
            raise ValueError("Sub-k-mer size (s) must be strictly less than k-mer size (k).")
        if self.w_min < 1 or self.w_max < self.w_min:
            raise ValueError(f"Invalid strobe window [{self.w_min}, {self.w_max}].")

    def _extract_seeds(self, batch: Seqs[Any]) -> Seeds:
        hk, seq_hasher = self._resolve_hasher()
        return NativeSeq.extract_randstrobes(
            batch, self.k, self.s, self.w_min, self.w_max, hk, self.alphabet, seq_hasher, Seeds
        )


class ProfileSeeder(Tool[Motifs, Seeds]):
    r"""Branch-and-bound k-mer neighborhood seeder over [`Motifs`][baclib.seq.motifs.Motifs] and [`Profiles`][baclib.seq.motifs.Profiles] (`MMseqs2`-style).

    At every length-$k$ column window $i$ of a position-specific log-odds matrix, performs
    suffix-upper-bound pruned depth-first search over alphabet symbols ordered by column
    score to retain the top `max_kmer_per_pos` neighborhood $k$-mers whose cumulative bit
    score meets `min_score`:

    $$\sum_{d=0}^{k-1} \log_2\!\left(\frac{p_{i+d,\, a_d}}{f_{a_d}}\right) \ge \text{min\_score}$$

    Optionally projects profiles onto a reduced alphabet (such as `Alphabet.MMSEQS`) prior to
    enumeration to mirror MMseqs2 sensitive profile-to-sequence prefiltering across divergent
    bacterial protein families or regulatory binding motifs (e.g., `dnaA` boxes).

    Attributes:
        alphabet: Optional target [`Alphabet`][baclib.seq.alphabet.Alphabet] onto which input
            motifs/profiles are projected before seeding (`None` keeps the motif's native
            alphabet).
        hasher: Rolling or integer hasher used to hash enumerated neighborhood $k$-mers
            (defaults to `SplitMix64`).
        k: Seed $k$-mer width in columns ($k \ge 1$; defaults to `7`).
        min_score: Minimum cumulative log-odds score in bits required to emit a neighborhood
            $k$-mer (defaults to `5.5`).
        max_kmer_per_pos: Upper cap on the number of highest-scoring neighborhood $k$-mers
            kept per column window ($\ge 1$; defaults to `32`).
        canonical: Whether to canonicalize reverse-complement DNA/RNA neighborhood $k$-mers.
        sort_by_hash: If `True`, eagerly radix-sort the returned [`Seeds`][baclib.seq.kmers.seeds.Seeds].

    References:
        - Steinegger, M., & Söding, J. (2017). MMseqs2 enables sensitive protein sequence
          searching for the analysis of massive data sets. *Nature Biotechnology*, 35(11),
          1026–1028.

    Examples:
        Enumerate high-scoring neighborhood 7-mers from a conserved `dnaA`-box motif:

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
        bits ($\log_2$), and invokes the parallel Rust DFS enumerator.

        Args:
            motifs: Input [`Motifs`][baclib.seq.motifs.Motifs] or
                [`Profiles`][baclib.seq.motifs.Profiles] batch.

        Returns:
            A [`Seeds`][baclib.seq.kmers.seeds.Seeds] batch aligned 1-to-1 with `motifs`,
            optionally pre-sorted when `self.sort_by_hash` is `True`.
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
            sort_by_hash=self.sort_by_hash,
            out_cls=Seeds,
        )
        return inst.to_sorted() if self.sort_by_hash else inst
