r"""Non-cryptographic 64-bit integer mixers, [open-addressed](https://en.wikipedia.org/wiki/Open_addressing) hash indices, and cache-line blocked [Bloom filters](https://en.wikipedia.org/wiki/Bloom_filter).

Provides [Rust](https://www.rust-lang.org/)-accelerated hashing and membership primitives for
minimizer/syncmer seeding, FracMinHash sketching, contig and locus-tag interning (NC_000913.3,
dnaA, recA, wzy), and [k-mer](https://en.wikipedia.org/wiki/K-mer) abundance filtering:

- **Stateless 64-bit integer hashers** ([`SplitMix64`][baclib.hashing.SplitMix64],
  [`Wang64`][baclib.hashing.Wang64], [`FNV1a64`][baclib.hashing.FNV1a64], and
  [`RollingHasherBase`][baclib.hashing.RollingHasherBase]): bijective integer finalizers with
  strong [bit avalanche](https://en.wikipedia.org/wiki/Avalanche_effect) plus the coprime 33/31
  split-rotation primitive (period 1023) used by rolling sequence hashers.
- **Open-addressed immutable hash tables** ([`BytesIndex`][baclib.hashing.BytesIndex] and
  [`UInt64Index`][baclib.hashing.UInt64Index]): power-of-two
  [linear-probing](https://en.wikipedia.org/wiki/Linear_probing) tables backed by parallel Rust
  batch lookups in $O(1)$ expected time per query.
- **512-bit cache-line blocked probabilistic filters** ([`BloomFilter`][baclib.hashing.BloomFilter]
  and [`CountingBloomFilter`][baclib.hashing.CountingBloomFilter]): all $k$ probes for a key fall
  within a single 64-byte CPU cache line via Lemire fast-range block selection and enhanced
  [double hashing](https://en.wikipedia.org/wiki/Double_hashing), reducing random DRAM misses per
  query from $k$ to 1.

Examples:
    Hash 64-bit k-mer keys, intern locus tags with `BytesIndex`, and screen membership and counts
    with cache-line blocked Bloom filters:

    ```python
    import numpy as np
    from baclib.hashing import BloomFilter, BytesIndex, CountingBloomFilter, SplitMix64, UInt64Index

    # Deterministic 64-bit mixing over scalar and array inputs
    keys = np.array([101, 202, 303], dtype=np.uint64)
    hashed = SplitMix64.hash(keys)
    assert int(hashed[0]) == SplitMix64.hash(101)

    # Open-addressed O(1) lookup for bacterial locus tags and uint64 k-mer IDs
    b_idx = BytesIndex.build(np.array([b"dnaA", b"recA", b"cirA"], dtype="S4"))
    assert b_idx.get(b"recA") == 1 and b_idx.lookup_batch([b"cirA", b"missing"]).tolist() == [2, -1]

    u_idx = UInt64Index.build(hashed)
    assert u_idx.get(int(hashed[2])) == 2 and u_idx.lookup_batch(hashed).tolist() == [0, 1, 2]

    # Single-cache-line blocked Bloom & 4-bit counting Bloom filters
    bf = BloomFilter.from_hashes(hashed, fpr=0.01)
    assert bf(hashed).all()

    cbf = CountingBloomFilter.from_hashes(np.repeat(hashed, [1, 3, 5]), fpr=0.01)
    assert (cbf(hashed) >= np.array([1, 3, 5], dtype=np.uint8)).all()
    ```
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Self, cast, overload

import numpy as np

from baclib._native.hash import NativeHash
from baclib.struct import Struct, View
from baclib.types import Types


# 1. Non-Cryptographic 64-Bit Hashers ----------------------------------------------------------------------------------
class HasherBase(Struct, ABC):
    r"""Abstract base class for stateless 64-bit integer hash functions.

    Subclasses implement a scalar Python `_kernel` and a parallel [Rust](https://www.rust-lang.org/)
    `_hash_array` kernel that agree bit-for-bit on every 64-bit unsigned integer input, giving
    identical hash values across single-key checks and array pipelines.

    Attributes:
        MASK64: 64-bit unsigned wraparound bitmask ($2^{64} - 1$).
    """

    MASK64: ClassVar[int] = 0xFFFFFFFFFFFFFFFF

    @classmethod
    @abstractmethod
    def _kernel(cls, x: np.uint64) -> np.uint64: ...

    @classmethod
    @abstractmethod
    def _hash_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array: ...

    @overload
    @classmethod
    def hash(cls, x: int | np.integer[Any]) -> int: ...

    @overload
    @classmethod
    def hash(cls, x: Types.UInt64Array) -> Types.UInt64Array: ...

    @classmethod
    def hash(cls, x: int | np.integer[Any] | Types.UInt64Array) -> int | Types.UInt64Array:
        r"""Hash a single 64-bit integer key or a 1D array of keys.

        Scalar inputs run `_kernel` in $O(1)$ time; [NumPy](https://numpy.org/) arrays dispatch to a
        parallel [Rust](https://www.rust-lang.org/) batch kernel in $O(N)$ time with identical
        64-bit outputs.

        Args:
            x: Single 64-bit integer key (masked mod $2^{64}$) or 1D array of keys.

        Returns:
            64-bit unsigned hash for scalar input, or a read-only array of equal length for array
            input.
        """
        if isinstance(x, np.ndarray):
            return cls._hash_array(x)
        return int(cls._kernel(np.uint64(x)))


class SplitMix64(HasherBase):
    r"""Stateless 64-bit SplitMix64 invertible integer mixer with full [bit avalanche](https://en.wikipedia.org/wiki/Avalanche_effect).

    Computes the bijective 3-round xorshift-multiply permutation modulo $2^{64}$ (Steele et al.,
    2014) using the Weyl-sequence increment `GOLDEN_GAMMA` and odd Stafford Mix13 multipliers
    `MIX1` and `MIX2`. Because each step is invertible modulo $2^{64}$, `SplitMix64` is a bijection
    and serves as the default probe mixer for [`UInt64Index`][baclib.hashing.UInt64Index] and
    [`BloomFilter`][baclib.hashing.BloomFilter].

    Attributes:
        GOLDEN_GAMMA: Odd Weyl-sequence constant derived from $\lfloor 2^{64} / \varphi \rfloor$.
        MIX1: First odd 64-bit Stafford Mix13 multiplier.
        MIX2: Second odd 64-bit Stafford Mix13 multiplier.

    References:
        - Steele, G. L., Lea, D., & Flood, C. H. (2014). Fast splittable pseudorandom number
          generators. *OOPSLA 2014*, 453-472.

    Examples:
        Verify determinism and single-bit avalanche across consecutive k-mer encodings:

        ```python
        import numpy as np
        from baclib.hashing import SplitMix64

        h0 = SplitMix64.hash(0)
        h1 = SplitMix64.hash(1)
        assert (h0 ^ h1).bit_count() >= 20
        batch = SplitMix64.hash(np.array([0, 1], dtype=np.uint64))
        assert batch.tolist() == [h0, h1]
        ```
    """

    GOLDEN_GAMMA: ClassVar[np.uint64] = np.uint64(0x9E3779B97F4A7C15)
    MIX1: ClassVar[np.uint64] = np.uint64(0xBF58476D1CE4E5B9)
    MIX2: ClassVar[np.uint64] = np.uint64(0x94D049BB133111EB)

    @staticmethod
    def seed_u64(seed: int) -> np.uint64:
        r"""Sanitize an integer seed into a non-zero unsigned 64-bit PRNG state.

        Masks `seed` modulo $2^{64}$ and substitutes `GOLDEN_GAMMA` whenever the masked value is
        zero so xorshift/xoshiro generators never enter their absorbing all-zero state.

        Args:
            seed: Arbitrary signed or unsigned integer seed.

        Returns:
            Non-zero unsigned 64-bit seed value.
        """
        val = int(seed) & HasherBase.MASK64
        return np.uint64(val) if val != 0 else SplitMix64.GOLDEN_GAMMA

    @classmethod
    def _kernel(cls, x: np.uint64) -> np.uint64:
        r"""Compute the scalar 64-bit SplitMix64 invertible integer mix."""
        m = cls.MASK64
        v = (int(x) + int(cls.GOLDEN_GAMMA)) & m
        v = ((v ^ (v >> 30)) * int(cls.MIX1)) & m
        v = ((v ^ (v >> 27)) * int(cls.MIX2)) & m
        return np.uint64(v ^ (v >> 31))

    @classmethod
    def _hash_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        return NativeHash.splitmix64_batch(keys)


class Wang64(HasherBase):
    r"""Stateless 64-bit Thomas Wang invertible integer hash used for minimizer seeding in [minimap2](https://github.com/lh3/minimap2).

    Applies a multiplication-free bijective sequence of 64-bit shifts, additions, and XOR
    operations modulo $2^{64}$ (Li, 2018). Because it is invertible on $\{0, \dots, 2^{64} - 1\}$,
    distinct 2-bit-encoded [k-mers](https://en.wikipedia.org/wiki/K-mer) ($k \le 32$) never collide
    under `Wang64`, making it suited to minimizer ordering and exact seed indexing.

    References:
        - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences. *Bioinformatics*,
          34(18), 3094-3100.

    Examples:
        Hash packed 2-bit k-mer integers with `Wang64` in scalar and batch modes:

        ```python
        import numpy as np
        from baclib.hashing import Wang64

        kmers = np.array([0, 1, 2, 3], dtype=np.uint64)
        out = Wang64.hash(kmers)
        assert len(set(out.tolist())) == 4
        assert int(out[1]) == Wang64.hash(1)
        ```
    """

    @classmethod
    def _kernel(cls, x: np.uint64) -> np.uint64:
        r"""Compute the scalar invertible 64-bit Thomas Wang hash."""
        m = cls.MASK64
        v = int(x) & m
        v = ((~v & m) + (v << 21)) & m
        v ^= v >> 24
        v = ((v + (v << 3)) + (v << 8)) & m
        v ^= v >> 14
        v = ((v + (v << 2)) + (v << 4)) & m
        v ^= v >> 28
        return np.uint64((v + (v << 31)) & m)

    @classmethod
    def _hash_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        return NativeHash.wang64_batch(keys)


class FNV1a64(HasherBase):
    r"""Stateless 64-bit [Fowler-Noll-Vo](https://en.wikipedia.org/wiki/Fowler%E2%80%93Noll%E2%80%93Vo_hash_function) (FNV-1a) hash over little-endian 8-byte words.

    Processes each byte of a 64-bit integer from least to most significant byte via the
    XOR-then-multiply FNV-1a recurrence modulo $2^{64}$. The byte-span variant also backs
    [`BytesIndex`][baclib.hashing.BytesIndex] for hashing contig accessions and locus tags in
    [Rust](https://www.rust-lang.org/).

    Attributes:
        OFFSET_BASIS: Standard 64-bit FNV-1a initial hash state.
        PRIME: Standard 64-bit FNV prime ($2^{40} + 2^8 + 179$).

    Examples:
        Verify scalar and Rust batch equivalence for `FNV1a64`:

        ```python
        import numpy as np
        from baclib.hashing import FNV1a64

        vals = np.array([0, 42, 123456789], dtype=np.uint64)
        hashes = FNV1a64.hash(vals)
        assert int(hashes[1]) == FNV1a64.hash(42)
        ```
    """

    OFFSET_BASIS: ClassVar[np.uint64] = np.uint64(0xCBF29CE484222325)
    PRIME: ClassVar[np.uint64] = np.uint64(0x100000001B3)

    @classmethod
    def _kernel(cls, x: np.uint64) -> np.uint64:
        r"""Hash an 8-byte unsigned 64-bit word via FNV-1a."""
        m = cls.MASK64
        v = int(x) & m
        h = int(cls.OFFSET_BASIS)
        prime = int(cls.PRIME)
        for i in range(8):
            h = ((h ^ ((v >> (i * 8)) & 0xFF)) * prime) & m
        return np.uint64(h)

    @classmethod
    def _hash_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        return NativeHash.fnv1a64_batch(keys)


class RollingHasherBase(HasherBase, ABC):
    r"""Abstract base class for recursive split-rotation rolling 64-bit sequence hashers.

    Standard 64-bit cyclic left-rotation has period 64, causing hash cancellation on periodic or
    long [k-mers](https://en.wikipedia.org/wiki/K-mer) when $k \ge 64$. As introduced in
    [ntHash2](https://github.com/bcgsc/ntHash) (Kazemi et al., 2022), 1-bit split-rotation rotates
    the low 33 bits and high 31 bits independently as two disjoint cyclic lanes, yielding period
    $\operatorname{lcm}(31, 33) = 1023$ and eliminating periodic collisions across long $k$-mers
    and spaced seeds.

    Attributes:
        SROL1_BODY_MASK: Bitmask clearing bit 32 (MSB of the 33-bit lower lane) and bit 63 (MSB of
            the 31-bit upper lane) before left-shifting by 1.
        HI_BIT0_MASK: Bitmask ($2^{33}$) placing wrapped bit 63 into bit 33.

    References:
        - Kazemi, P., Mohamadi, H., Chu, J., et al. (2022). ntHash2: recursive spaced seed hashing
          for nucleotide sequences. *Bioinformatics*, 38(20), 4812-4813.
    """

    SROL1_BODY_MASK: ClassVar[np.uint64] = np.uint64(0x7FFFFFFEFFFFFFFF)
    HI_BIT0_MASK: ClassVar[np.uint64] = np.uint64(0x200000000)

    @classmethod
    def _kernel(cls, x: np.uint64) -> np.uint64:
        r"""Compute the fallback 64-bit integer mix via `SplitMix64` for single-integer `hash(x)` calls."""
        return SplitMix64._kernel(x)

    @classmethod
    def _hash_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        return NativeHash.splitmix64_batch(keys)

    @classmethod
    def _srol1_kernel(cls, x: np.uint64) -> np.uint64:
        r"""Compute 1-bit split-rotate left across coprime 33-bit and 31-bit lanes (period 1023)."""
        m = cls.MASK64
        v = int(x) & m
        return np.uint64(
            (((v & int(cls.SROL1_BODY_MASK)) << 1) & m) | ((v >> 32) & 1) | ((v >> 30) & int(cls.HI_BIT0_MASK))
        )

    @classmethod
    def _srol1_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        r"""Apply vectorized 1-bit 33/31 split-rotate left over a 1D `UInt64Array`."""
        v = np.ascontiguousarray(keys, dtype=np.uint64)
        return (
            ((v & cls.SROL1_BODY_MASK) << np.uint64(1))
            | ((v >> np.uint64(32)) & np.uint64(1))
            | ((v >> np.uint64(30)) & cls.HI_BIT0_MASK)
        )


# 2. Open-Addressed `BytesIndex` & `UInt64Index` -----------------------------------------------------------------------
class BytesIndex(Struct):
    r"""Immutable [open-addressed](https://en.wikipedia.org/wiki/Open_addressing) 64-bit hash table over a fixed-width `BytesArray`.

    Backed by a power-of-two [linear-probing](https://en.wikipedia.org/wiki/Linear_probing) slot
    array compiled in [Rust](https://www.rust-lang.org/) using length-finalized 64-bit
    [FNV-1a](https://en.wikipedia.org/wiki/Fowler%E2%80%93Noll%E2%80%93Vo_hash_function) hashing.
    Trailing NUL padding bytes from [NumPy](https://numpy.org/) fixed-width byte strings are
    stripped before hashing and equality comparison, giving $O(1)$ expected-time lookups for contig
    accessions (NC_000913.3), locus tags (dnaA, recA), and catalog names without allocating Python
    `dict` objects.

    Attributes:
        raw: 2D byte view of shape $(N, W)$ over the $N$ indexed fixed-width byte strings.
        slots: Power-of-two open-addressed slot table storing 0-based key indices or -1 for empty
            buckets.
        strip_whitespace: Whether leading and trailing ASCII whitespace is trimmed on build and
            lookup.

    Examples:
        Build an index over bacterial contig accessions and resolve a batch of query names:

        ```python
        import numpy as np
        from baclib.hashing import BytesIndex

        accessions = np.array([b"NC_000913.3", b"NZ_CP014225.1", b"pK12_1"], dtype="S13")
        idx = BytesIndex.build(accessions)
        assert idx.get(b"NZ_CP014225.1") == 1
        assert b"NC_000913.3" in idx and b"missing" not in idx
        assert idx.resolve_batch([b"pK12_1", b"NC_000913.3"]).tolist() == [2, 0]
        ```
    """

    raw: Types.UInt8Array[int, int]
    slots: Types.Int32Array
    strip_whitespace: bool = False

    @classmethod
    def build(
        cls,
        keys: Types.BytesArray,
        *,
        strip_whitespace: bool = False,
        skip_empty: bool = False,
    ) -> Self:
        r"""Compile an open-addressed `BytesIndex` over `keys` in $O(N)$ expected time.

        Args:
            keys: Fixed-width byte array whose row indices $0 \dots N - 1$ become the stored
                values. For duplicate keys, the first occurrence wins.
            strip_whitespace: If `True`, trim leading and trailing ASCII whitespace before hashing
                and comparing keys.
            skip_empty: If `True`, omit empty keys (after NUL and optional whitespace stripping)
                from the hash table.

        Returns:
            Immutable [`BytesIndex`][baclib.hashing.BytesIndex] ready for $O(1)$ scalar and
            parallel batch queries.
        """
        arr = np.ascontiguousarray(keys)
        n = len(arr)
        itemsize = int(arr.dtype.itemsize)
        raw = np.empty((n, 0), dtype=np.uint8) if (n == 0 or itemsize == 0) else arr.view(np.uint8).reshape(n, itemsize)
        slots = NativeHash.bytes_index_build(raw, bool(strip_whitespace), bool(skip_empty))
        return cls(raw=raw, slots=slots, strip_whitespace=bool(strip_whitespace))

    def get(self, key: bytes | np.bytes_, default: int = -1) -> int:
        r"""Look up the 0-based index of `key` in $O(1)$ expected time.

        Args:
            key: Byte string to locate.
            default: Sentinel integer returned when `key` is absent.

        Returns:
            Zero-based index into the original `keys` array, or `default` if absent.
        """
        if self.raw.shape[0] == 0:
            return default
        q_buf = np.frombuffer(bytes(key), dtype=np.uint8)
        idx = NativeHash.bytes_index_lookup_one(self.raw, self.slots, self.strip_whitespace, q_buf)
        return default if idx < 0 else idx

    def __contains__(self, key: object) -> bool:
        r"""Return `True` if `key` is a byte string present in this index."""
        return isinstance(key, (bytes, np.bytes_)) and self.get(key) >= 0

    def lookup_batch(self, keys: Types.BytesArray | Iterable[bytes]) -> Types.Int32Array:
        r"""Look up a batch of byte keys in parallel via [Rust](https://www.rust-lang.org/) in $O(M)$ expected time.

        Args:
            keys: Fixed-width byte array or iterable of $M$ byte query keys.

        Returns:
            Array of length $M$ containing 0-based matched indices or -1 for misses.
        """
        arr = (
            np.ascontiguousarray(keys)
            if isinstance(keys, np.ndarray) and keys.dtype.kind in ("S", "a")
            else np.asarray([bytes(k) for k in keys], dtype=np.bytes_)
        )
        if (m := len(arr)) == 0:
            return Types.EMPTY_I32
        itemsize = int(arr.dtype.itemsize)
        q_raw = np.empty((m, 0), dtype=np.uint8) if itemsize == 0 else arr.view(np.uint8).reshape(m, itemsize)
        return NativeHash.bytes_index_lookup_batch(self.raw, self.slots, self.strip_whitespace, q_raw)

    def resolve_batch(
        self,
        keys: bytes | np.bytes_ | Types.BytesArray | Iterable[bytes],
        *,
        label: str = "Key",
    ) -> Types.Int32Array:
        r"""Resolve one or more byte keys strictly to 0-based indices, raising on any miss.

        Args:
            keys: Single byte key, fixed-width byte array, or iterable of byte keys.
            label: Prefix used in `KeyError` messages for missing keys.

        Returns:
            Zero-based indices (length 1 for a scalar key, length $M$ for a batch of $M$ keys).

        Raises:
            KeyError: If any key in `keys` is not present in the index.
        """
        if isinstance(keys, (bytes, np.bytes_)):
            if (pos := self.get(keys)) < 0:
                raise KeyError(f"{label} {bytes(keys)!r} not found")
            return np.array([pos], dtype=np.int32)
        arr = (
            np.ascontiguousarray(keys)
            if isinstance(keys, np.ndarray) and keys.dtype.kind in ("S", "a")
            else np.asarray([bytes(k) for k in keys], dtype=np.bytes_)
        )
        if len(arr) == 0:
            return Types.EMPTY_I32
        idx = self.lookup_batch(arr)
        if np.any(idx < 0):
            bad = bytes(arr[int(np.flatnonzero(idx < 0)[0])])
            raise KeyError(f"{label} {bad!r} not found")
        return idx


class KeyedBase:
    r"""Zero-slot (`__slots__ = ()`) mixin equipping `Batch`, `RaggedBatch`, and `Graphs` containers with $O(1)$ byte-key lookup.

    Subclasses expose a fixed-width `Types.BytesArray` primary-key column named by `_key_field`.
    On first lookup, [`key_index`][baclib.hashing.KeyedBase.key_index] compiles a
    [Rust](https://www.rust-lang.org/) [`BytesIndex`][baclib.hashing.BytesIndex] and caches it in
    `_key_index_cache`, supporting `batch[b"key"]`, `batch[[b"k1", b"k2"]]`, `b"key" in batch`,
    `batch.index(...)`, and automatic `.bacz` [`BatchStore`][baclib.io.store.BatchStore] key
    detection.
    """

    __slots__ = ()
    _IS_KEYED: ClassVar[bool] = True
    _mixin_cache_slots: ClassVar[tuple[str, ...]] = ("_key_index_cache",)
    _key_field: ClassVar[str] = "ids"
    _key_strip_whitespace: ClassVar[bool] = False
    _key_skip_empty: ClassVar[bool] = False

    def key_index(self) -> BytesIndex:
        r"""Return the lazily compiled $O(1)$ [`BytesIndex`][baclib.hashing.BytesIndex] over `_key_field`."""
        if (cache := getattr(self, "_key_index_cache", None)) is None:
            keys: Types.BytesArray = getattr(self, self._key_field)
            cache = BytesIndex.build(
                keys,
                strip_whitespace=self._key_strip_whitespace,
                skip_empty=self._key_skip_empty,
            )
            object.__setattr__(self, "_key_index_cache", cache)
        return cache

    @overload
    def index(self, key_or_keys: bytes | np.bytes_) -> int: ...

    @overload
    def index(self, key_or_keys: Types.BytesArray | Iterable[bytes]) -> Types.Int32Array: ...

    def index(
        self,
        key_or_keys: bytes | np.bytes_ | Types.BytesArray | Iterable[bytes],
    ) -> int | Types.Int32Array:
        r"""Resolve byte identifier(s) to 0-based row indices in $O(1)$ amortized time.

        Args:
            key_or_keys: Single byte identifier, fixed-width byte array, or iterable of byte
                identifiers.

        Returns:
            Scalar index for a single identifier, or 1D index array for batch queries.

        Raises:
            KeyError: If any requested identifier is absent from `_key_field`.
        """
        resolved = self.key_index().resolve_batch(key_or_keys, label=f"{type(self).__name__} key")
        if isinstance(key_or_keys, (bytes, np.bytes_)):
            return int(resolved[0])
        return resolved

    def __contains__(self, key: object) -> bool:
        r"""Return `True` if `key` is a byte identifier present in `key_index()`."""
        return isinstance(key, (bytes, np.bytes_)) and (key in self.key_index())

    def drop(
        self,
        keys: bytes | np.bytes_ | Types.BytesArray | Iterable[bytes],
        *,
        missing_ok: bool = False,
    ) -> Self:
        r"""Return a new batch with the rows matching `keys` removed by primary key.

        Resolves `keys` in $O(M)$ expected time against `key_index()` and slices out matched rows,
        preserving the relative order of remaining records across `Batch`, `RaggedBatch`, and
        `Graphs` containers.

        Args:
            keys: Single byte key, fixed-width byte array, or iterable of byte keys to remove.
            missing_ok: If `False`, raise `KeyError` when any key is absent; if `True`, ignore
                missing keys.

        Returns:
            Filtered batch (or `self` when zero keys match).

        Raises:
            KeyError: If `missing_ok` is `False` and any requested key is absent from `key_index()`.
        """
        n = len(cast(Any, self))
        if isinstance(keys, (bytes, np.bytes_)):
            pos = self.key_index().get(keys)
            if pos < 0:
                if not missing_ok:
                    raise KeyError(f"{type(self).__name__} key {bytes(keys)!r} not found")
                return self
            keep = np.ones(n, dtype=np.bool_)
            keep[pos] = False
            return cast(Self, cast(Any, self)[keep])
        arr = (
            np.ascontiguousarray(keys)
            if isinstance(keys, np.ndarray) and keys.dtype.kind in ("S", "a")
            else np.asarray([bytes(k) for k in keys], dtype=np.bytes_)
        )
        if len(arr) == 0:
            return self
        idx = self.key_index().lookup_batch(arr)
        if not missing_ok and bool(np.any(idx < 0)):
            bad = bytes(arr[int(np.flatnonzero(idx < 0)[0])])
            raise KeyError(f"{type(self).__name__} key {bad!r} not found")
        hits = idx[idx >= 0]
        if len(hits) == 0:
            return self
        keep = np.ones(n, dtype=np.bool_)
        keep[hits] = False
        return cast(Self, cast(Any, self)[keep])

    def upsert(self, incoming: Self | Any) -> Self:
        r"""Replace rows with matching primary keys in place and append novel keys from `incoming`.

        Accepts either a batch of the exact same class `Self` or its matching scalar `View`
        cursor (promoted via `.to_batch()`). Duplicate keys within `incoming` are deduplicated
        with last-wins semantics; keys already present in `self` replace their original row
        positions in place, and novel keys are appended in `incoming` order. Works uniformly
        across `Batch`, `RaggedBatch`, and `Graphs` containers.

        Args:
            incoming: Batch of type `Self` or compatible scalar `View` cursor to merge into `self`.

        Returns:
            New immutable batch of type `Self` reflecting the merged rows.

        Raises:
            TypeError: If `incoming` (after promoting a `View`) is not of exact type `type(self)`.
        """
        inc_batch = incoming.to_batch() if isinstance(incoming, View) else incoming
        if type(inc_batch) is not type(self):
            raise TypeError(f"Expected {type(self).__name__} (or its View), got {type(incoming).__name__}.")
        m_raw = len(cast(Any, inc_batch))
        if m_raw == 0:
            return self
        inc_keys: Types.BytesArray = getattr(inc_batch, self._key_field)
        if m_raw > 1:
            rev_idx = BytesIndex.build(
                inc_keys[::-1],
                strip_whitespace=self._key_strip_whitespace,
                skip_empty=self._key_skip_empty,
            )
            first_in_rev = rev_idx.lookup_batch(inc_keys)
            keep_last = (first_in_rev < 0) | (first_in_rev == (m_raw - 1 - np.arange(m_raw, dtype=np.int32)))
            inc: Any = inc_batch if bool(np.all(keep_last)) else cast(Any, inc_batch)[keep_last]
        else:
            inc = inc_batch
        n_self = len(cast(Any, self))
        if n_self == 0:
            return cast(Self, inc)
        existing_pos = self.key_index().lookup_batch(getattr(inc, self._key_field))
        if bool(np.all(existing_pos < 0)):
            return cast(Self, cast(Any, type(self)).concat((self, inc)))
        m = len(cast(Any, inc))
        combined = cast(Any, type(self)).concat((self, inc))
        base_perm = np.arange(n_self, dtype=np.int32)
        hit_mask = existing_pos >= 0
        inc_indices = np.arange(n_self, n_self + m, dtype=np.int32)
        base_perm[existing_pos[hit_mask]] = inc_indices[hit_mask]
        novel_indices = inc_indices[~hit_mask]
        perm = base_perm if len(novel_indices) == 0 else np.concatenate((base_perm, novel_indices))
        return cast(Self, combined[perm])


class UInt64Index(Struct):
    r"""Immutable [open-addressed](https://en.wikipedia.org/wiki/Open_addressing) 64-bit-to-32-bit hash table backed by [Rust](https://www.rust-lang.org/) `SplitMix64` probing.

    Stores parallel `keys` and `values` arrays indexed by a power-of-two
    [linear-probing](https://en.wikipedia.org/wiki/Linear_probing) slot array hashed with
    [`SplitMix64`][baclib.hashing.SplitMix64]. Provides $O(1)$ expected-time scalar and parallel
    batch lookups for minimizer tables, canonical [k-mer](https://en.wikipedia.org/wiki/K-mer)
    dictionaries, and gene-family hash mappings.

    Attributes:
        keys: Unique stored 64-bit unsigned keys.
        values: Payload values aligned 1-to-1 with `keys`.
        slots: Power-of-two slot table storing indices into `keys`/`values` or -1 for empty
            buckets.

    Examples:
        Map 64-bit k-mer hashes to gene cluster IDs and query a batch in parallel:

        ```python
        import numpy as np
        from baclib.hashing import SplitMix64, UInt64Index

        kmer_hashes = SplitMix64.hash(np.array([10, 20, 30], dtype=np.uint64))
        cluster_ids = np.array([1001, 1002, 1003], dtype=np.uint32)
        table = UInt64Index.build(kmer_hashes, cluster_ids)
        assert len(table) == 3
        assert table.get(int(kmer_hashes[1])) == 1002
        assert table.lookup_batch([int(kmer_hashes[2]), 999999], default=-1).tolist() == [1003, -1]
        ```
    """

    keys: Types.UInt64Array
    values: Types.UInt32Array
    slots: Types.Int32Array

    def __post_init__(self) -> None:
        if len(self.keys) != len(self.values):
            raise ValueError(f"UInt64Index keys ({len(self.keys)}) and values ({len(self.values)}) lengths must match.")
        if len(self.slots) == 0 or (len(self.slots) & (len(self.slots) - 1)) != 0:
            raise ValueError(f"UInt64Index slots length ({len(self.slots)}) must be a positive power of two.")

    @classmethod
    def empty(cls) -> Self:
        r"""Return an empty `UInt64Index` containing zero entries."""
        return cls(
            keys=Types.EMPTY_U64,
            values=Types.EMPTY_U32,
            slots=np.array([-1], dtype=np.int32),
        )

    @classmethod
    def build(
        cls,
        keys: Types.UInt64Array | Iterable[int],
        values: Types.UInt32Array | Iterable[int] | None = None,
    ) -> Self:
        r"""Compile an open-addressed `UInt64Index` mapping 64-bit `keys` to 32-bit `values` in $O(N)$ expected time.

        Args:
            keys: 64-bit unsigned keys.
            values: Optional 32-bit unsigned payloads of equal length. When `None`, uses contiguous
                indices $0 \dots N - 1$.

        Returns:
            Immutable [`UInt64Index`][baclib.hashing.UInt64Index] ready for $O(1)$ scalar and
            parallel batch queries.

        Raises:
            ValueError: If `values` is provided and its length does not match `keys`.
        """
        k_arr = (
            np.ascontiguousarray(keys, dtype=np.uint64).ravel()
            if isinstance(keys, np.ndarray)
            else np.fromiter((int(x) & 0xFFFFFFFFFFFFFFFF for x in keys), dtype=np.uint64)
        )
        n = len(k_arr)
        if n == 0:
            return cls.empty()
        if values is None:
            v_arr = np.arange(n, dtype=np.uint32)
        elif isinstance(values, np.ndarray):
            v_arr = np.ascontiguousarray(values, dtype=np.uint32).ravel()
        else:
            v_arr = np.fromiter((int(v) for v in values), dtype=np.uint32)
        if len(v_arr) != n:
            raise ValueError(f"UInt64Index.build keys ({n}) and values ({len(v_arr)}) must have equal length.")
        return NativeHash.u64_index_build(k_arr, v_arr, cls)

    def __len__(self) -> int:
        r"""Return the number of indexed entries."""
        return len(self.keys)

    def get(self, key: int | np.integer[Any], default: int = -1) -> int:
        r"""Look up the payload mapped to `key` in $O(1)$ expected time.

        Args:
            key: 64-bit integer key to probe.
            default: Sentinel integer returned if `key` is absent.

        Returns:
            Mapped non-negative value if `key` is present, otherwise `default`.
        """
        if len(self.keys) == 0:
            return int(default)
        return NativeHash.u64_index_lookup_one(self.keys, self.values, self.slots, int(key), int(default))

    def __contains__(self, key: object) -> bool:
        r"""Return `True` if integer `key` is present in this index."""
        return isinstance(key, (int, np.integer)) and self.get(key, -1) >= 0

    def lookup_batch(
        self,
        queries: Types.UInt64Array | Iterable[int],
        *,
        default: int = -1,
    ) -> Types.Int64Array:
        r"""Look up a batch of 64-bit query keys in parallel via [Rust](https://www.rust-lang.org/) in $O(M)$ expected time.

        Args:
            queries: $M$ 64-bit query keys.
            default: Signed sentinel written for keys absent from the table.

        Returns:
            Array of length $M$ with matched payloads or `default` on misses.
        """
        q_arr = (
            np.ascontiguousarray(queries, dtype=np.uint64).ravel()
            if isinstance(queries, np.ndarray)
            else np.fromiter((int(x) & 0xFFFFFFFFFFFFFFFF for x in queries), dtype=np.uint64)
        )
        return NativeHash.u64_index_lookup_batch(self.keys, self.values, self.slots, q_arr, int(default))


# 3. 512-Bit Cache-Line Blocked `BloomFilter` & 4-Bit `CountingBloomFilter` --------------------------------------------
class BloomFilter(Struct):
    r"""Immutable 512-bit cache-line blocked [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) with zero false negatives.

    Each 64-bit key is hashed into two independent 64-bit values using
    [`SplitMix64`][baclib.hashing.SplitMix64], mapped to a single 512-bit (64-byte) block via
    Lemire fast-range reduction (Lemire, 2019), and probed at $k$ bit positions inside that block
    via enhanced [double hashing](https://en.wikipedia.org/wiki/Double_hashing) with an odd step
    (Kirsch & Mitzenmacher, 2006), touching at most one CPU cache line per query (Putze et al.,
    2009). To offset per-block Poisson occupancy variance relative to an unblocked filter,
    [`from_hashes`][baclib.hashing.BloomFilter.from_hashes] provisions $1.08\times$ the asymptotic
    bit budget.

    Attributes:
        LN2: Natural logarithm $\ln 2$.
        LN2_SQ: Squared constant $(\ln 2)^2$ used in optimal filter sizing.
        SLOTS_PER_BLOCK: Number of bit slots per 64-byte cache-line block.
        words: Backing 64-bit word array of length `8 * n_blocks` storing all bit blocks.
        k_hashes: Number of in-block bit probes $k \in [1, 16]$ evaluated per key.

    References:
        - Putze, F., Sanders, P., & Singler, J. (2009). Cache-, hash-, and space-efficient Bloom
          filters. *ACM Journal of Experimental Algorithmics*, 14, Article 4.
        - Kirsch, A., & Mitzenmacher, M. (2006). Less hashing, same performance: building a better
          Bloom filter. *ESA 2006*, LNCS 4168, 456-467.
        - Lemire, D. (2019). Fast random integer generation in an interval. *ACM TOMACS*, 29(1).

    Examples:
        Build a k-mer presence filter at 1% false-positive rate and query inserted and unseen
        hashes:

        ```python
        import numpy as np
        from baclib.hashing import BloomFilter, SplitMix64

        present = SplitMix64.hash(np.arange(1, 501, dtype=np.uint64))
        absent = SplitMix64.hash(np.arange(10_000, 10_500, dtype=np.uint64))
        bf = BloomFilter.from_hashes(present, fpr=0.01)

        assert bf(present).all()
        assert int(present[0]) in bf
        assert float(bf(absent).mean()) < 0.05
        ```
    """

    LN2: ClassVar[float] = math.log(2.0)
    LN2_SQ: ClassVar[float] = LN2 * LN2
    SLOTS_PER_BLOCK: ClassVar[int] = 512

    words: Types.UInt64Array
    k_hashes: int = 4

    def __post_init__(self) -> None:
        if len(self.words) % 8 != 0:
            raise ValueError(f"BloomFilter words must be 1D with length divisible by 8, got {self.words.shape}.")
        k = int(self.k_hashes)
        if not (1 <= k <= 16):
            raise ValueError(f"k_hashes must be in [1, 16], got {self.k_hashes}.")
        object.__setattr__(self, "k_hashes", k)

    @classmethod
    def _optimal_params(cls, expected_items: int, fpr: float, slots_per_block: int) -> tuple[int, int]:
        if expected_items < 0:
            raise ValueError(f"expected_items must be >= 0, got {expected_items}.")
        if not (0.0 < fpr < 1.0):
            raise ValueError(f"fpr must be in (0.0, 1.0), got {fpr}.")
        n = max(int(expected_items), 1)
        raw_slots = -1.08 * float(n) * math.log(float(fpr)) / cls.LN2_SQ
        n_blocks = max(1, math.ceil(raw_slots / float(slots_per_block)))
        total_slots = n_blocks * slots_per_block
        k = min(max(round((float(total_slots) / float(n)) * cls.LN2), 1), 16)
        return n_blocks, k

    @staticmethod
    def _as_u64_array(hashes: Types.UInt64Array | Iterable[int]) -> Types.UInt64Array:
        if isinstance(hashes, np.ndarray):
            return np.ascontiguousarray(hashes, dtype=np.uint64).ravel()
        return np.fromiter((int(x) & HasherBase.MASK64 for x in hashes), dtype=np.uint64)

    @property
    def n_blocks(self) -> int:
        r"""Number of 512-bit (64-byte) cache-line blocks in this filter (`len(words) // 8`)."""
        return len(self.words) >> 3

    @property
    def n_bits(self) -> int:
        r"""Total number of addressable bit slots across all blocks (`len(words) * 64`)."""
        return len(self.words) << 6

    @classmethod
    def from_hashes(
        cls,
        hashes: Types.UInt64Array | Iterable[int],
        *,
        fpr: float = 0.01,
        expected_items: int | None = None,
    ) -> Self:
        r"""Construct and populate a blocked `BloomFilter` from 64-bit integer keys in $O(N k)$ time.

        Insertion is parallelized deterministically in [Rust](https://www.rust-lang.org/) by
        sharding keys into disjoint block ranges so each worker thread updates non-overlapping
        cache lines without atomics.

        Args:
            hashes: 64-bit integer keys or hashes to insert.
            fpr: Target false-positive probability $\varepsilon \in (0, 1)$.
            expected_items: Optional capacity hint $n \ge 0$ used to size `n_blocks` and
                `k_hashes` (`len(hashes)` when `None`).

        Returns:
            Populated immutable [`BloomFilter`][baclib.hashing.BloomFilter] with read-only `words`.

        Raises:
            ValueError: If `expected_items < 0` or `fpr` is not strictly inside $(0, 1)$.
        """
        arr = cls._as_u64_array(hashes)
        cap = len(arr) if expected_items is None else int(expected_items)
        n_blocks, k = cls._optimal_params(cap, fpr, cls.SLOTS_PER_BLOCK)
        words = np.zeros(n_blocks * 8, dtype=np.uint64)
        if len(arr) > 0:
            NativeHash.bloom_insert_row(words, arr, n_blocks, k)
        return cls(words=words, k_hashes=k)

    @overload
    def __call__(self, hashes: int | np.integer[Any]) -> bool: ...

    @overload
    def __call__(self, hashes: Types.UInt64Array | Iterable[int]) -> Types.BoolArray: ...

    def __call__(self, hashes: int | np.integer[Any] | Types.UInt64Array | Iterable[int]) -> bool | Types.BoolArray:
        r"""Test membership of one 64-bit key or a batch of keys with zero false negatives.

        Evaluates up to `k_hashes` bit probes within a single 64-byte cache line per key in $O(k)$
        time (early-exiting on the first zero bit), parallelized across batch queries in
        [Rust](https://www.rust-lang.org/).

        Args:
            hashes: Single 64-bit integer key or batch of query keys.

        Returns:
            Scalar boolean for a single key, or a boolean array of equal length where `True`
            indicates probable membership and `False` guarantees absence.
        """
        if isinstance(hashes, (int, np.integer)):
            return self.n_blocks > 0 and NativeHash.bloom_contains_one(
                self.words, int(hashes), self.n_blocks, self.k_hashes
            )
        arr = self._as_u64_array(hashes)
        if len(arr) == 0:
            return Types.EMPTY_BOOL
        if self.n_blocks == 0:
            return np.zeros(len(arr), dtype=np.bool_)
        return NativeHash.bloom_contains_batch(self.words, arr, self.n_blocks, self.k_hashes)

    @classmethod
    def from_hash_arrays(
        cls,
        arrays: Sequence[Types.UInt64Array],
        *,
        fpr: float = 0.01,
        expected_items: int | None = None,
    ) -> Self:
        r"""Build one combined `BloomFilter` from multiple 64-bit hash arrays without concatenating them.

        Sizes the bit array once from the total element count across `arrays` (or `expected_items`)
        and inserts each slice directly into the shared cache-line blocked `words` buffer in
        [Rust](https://www.rust-lang.org/), supporting single-pass multi-database
        [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) sieving (such as KL, OCL, and plasmid
        panels).

        Args:
            arrays: Sequence of 1D 64-bit hash slices to insert.
            fpr: Target false-positive probability in $(0, 1)$.
            expected_items: Optional capacity hint (`sum(len(a) for a in arrays)` when `None`).

        Returns:
            Combined immutable [`BloomFilter`][baclib.hashing.BloomFilter].
        """
        norm = [cls._as_u64_array(a) for a in arrays]
        total = sum(len(a) for a in norm)
        cap = total if expected_items is None else int(expected_items)
        n_blocks, k = cls._optimal_params(cap, fpr, cls.SLOTS_PER_BLOCK)
        words = np.zeros(n_blocks * 8, dtype=np.uint64)
        for arr in norm:
            if len(arr) > 0:
                NativeHash.bloom_insert_row(words, arr, n_blocks, k)
        return cls(words=words, k_hashes=k)

    def __or__(self, other: BloomFilter) -> BloomFilter:
        r"""Return the bitwise union of two identically sized (`n_blocks`, `k_hashes`) `BloomFilter`s."""
        if not isinstance(other, BloomFilter):
            return NotImplemented
        if self.n_blocks != other.n_blocks or self.k_hashes != other.k_hashes:
            raise ValueError(
                f"Cannot bitwise-OR BloomFilters with mismatched shape: "
                f"({self.n_blocks}, k={self.k_hashes}) vs ({other.n_blocks}, k={other.k_hashes}). "
                "Use matching expected_items/fpr or BloomFilter.from_hash_arrays(...)."
            )
        return BloomFilter(words=np.bitwise_or(self.words, other.words), k_hashes=self.k_hashes)

    @classmethod
    def union(cls, filters: Iterable[BloomFilter]) -> Self:
        r"""Compute the bitwise union of one or more identically sized `BloomFilter`s."""
        items = list(filters)
        if not items:
            raise ValueError("BloomFilter.union requires at least one BloomFilter.")
        first = items[0]
        for bf in items[1:]:
            if bf.n_blocks != first.n_blocks or bf.k_hashes != first.k_hashes:
                raise ValueError(
                    f"BloomFilter.union shape mismatch: ({first.n_blocks}, k={first.k_hashes}) "
                    f"vs ({bf.n_blocks}, k={bf.k_hashes})."
                )
        words = first.words if len(items) == 1 else np.bitwise_or.reduce([bf.words for bf in items])
        return cls(words=words, k_hashes=first.k_hashes)

    def __contains__(self, key: object) -> bool:
        r"""Return `True` if integer `key` tests positive in this Bloom filter."""
        return (
            isinstance(key, (int, np.integer))
            and self.n_blocks > 0
            and NativeHash.bloom_contains_one(self.words, int(key), self.n_blocks, self.k_hashes)
        )


class CountingBloomFilter(Struct):
    r"""Immutable 512-bit cache-line blocked 4-bit saturating [counting Bloom filter](https://en.wikipedia.org/wiki/Counting_Bloom_filter).

    Packs 128 four-bit saturating counters (0 to 15) into every 64-byte cache-line block. Each
    64-bit key maps via Lemire fast-range reduction to a single block and probes $k$ nibble slots;
    querying returns the minimum across all $k$ probed counters, giving a one-sided upper bound on
    true multiplicity up to 15. With `conservative=True` (Estan & Varghese, 2002), insertion
    increments only counters tied at the current minimum, limiting collision inflation for
    sequencing-depth and solid-[k-mer](https://en.wikipedia.org/wiki/K-mer) filtering (such as
    discarding singleton read errors).

    Attributes:
        SLOTS_PER_BLOCK: Number of 4-bit counters per 64-byte cache-line block.
        words: Backing 64-bit word array of length `8 * n_blocks` storing packed 4-bit counters.
        k_hashes: Number of in-block counter probes $k \in [1, 16]$ evaluated per key.

    References:
        - Estan, C., & Varghese, G. (2002). New directions in traffic measurement and accounting
          (conservative update counting filters). *ACM SIGCOMM CCR*, 32(4), 323-336.
        - Putze, F., Sanders, P., & Singler, J. (2009). Cache-, hash-, and space-efficient Bloom
          filters. *ACM Journal of Experimental Algorithmics*, 14, Article 4.

    Examples:
        Distinguish singleton error k-mers from multi-copy genomic k-mers using conservative updates:

        ```python
        import numpy as np
        from baclib.hashing import CountingBloomFilter, SplitMix64

        singleton = SplitMix64.hash(np.array([1, 2], dtype=np.uint64))
        solid = SplitMix64.hash(np.array([10, 20], dtype=np.uint64))
        stream = np.concatenate([singleton, np.repeat(solid, 5)])

        cbf = CountingBloomFilter.from_hashes(stream, fpr=0.01, conservative=True)
        assert (cbf(singleton) >= 1).all()
        assert (cbf(solid) >= 5).all()
        ```
    """

    SLOTS_PER_BLOCK: ClassVar[int] = 128

    words: Types.UInt64Array
    k_hashes: int = 4

    def __post_init__(self) -> None:
        if len(self.words) % 8 != 0:
            raise ValueError(
                f"CountingBloomFilter words must be 1D with length divisible by 8, got {self.words.shape}."
            )
        k = int(self.k_hashes)
        if not (1 <= k <= 16):
            raise ValueError(f"k_hashes must be in [1, 16], got {self.k_hashes}.")
        object.__setattr__(self, "k_hashes", k)

    @property
    def n_blocks(self) -> int:
        r"""Number of 64-byte cache-line blocks in this filter (`len(words) // 8`)."""
        return len(self.words) >> 3

    @property
    def n_counters(self) -> int:
        r"""Total number of 4-bit saturating counters across all blocks (`len(words) * 16`)."""
        return len(self.words) << 4

    @classmethod
    def from_hashes(
        cls,
        hashes: Types.UInt64Array | Iterable[int],
        *,
        fpr: float = 0.01,
        expected_items: int | None = None,
        conservative: bool = True,
    ) -> Self:
        r"""Construct and populate a 4-bit `CountingBloomFilter` via block-sharded [Rust](https://www.rust-lang.org/) insertion.

        Args:
            hashes: 64-bit integer keys or hashes (multiplicity equals occurrences in `hashes`).
            fpr: Target per-slot collision rate $\varepsilon \in (0, 1)$ used to size `n_blocks`
                and `k_hashes`.
            expected_items: Optional capacity hint $n \ge 0$ for distinct keys (`len(hashes)` when
                `None`).
            conservative: If `True`, apply Estan & Varghese conservative updates (incrementing only
                counters tied at the current minimum); if `False`, increment all $k$ counters up
                to 15.

        Returns:
            Populated immutable [`CountingBloomFilter`][baclib.hashing.CountingBloomFilter].

        Raises:
            ValueError: If `expected_items < 0` or `fpr` is not strictly inside $(0, 1)$.
        """
        arr = BloomFilter._as_u64_array(hashes)
        cap = len(arr) if expected_items is None else int(expected_items)
        n_blocks, k = BloomFilter._optimal_params(cap, fpr, cls.SLOTS_PER_BLOCK)
        words = np.zeros(n_blocks * 8, dtype=np.uint64)
        if len(arr) > 0:
            NativeHash.cbf_insert_row(words, arr, n_blocks, k, bool(conservative))
        return cls(words=words, k_hashes=k)

    @overload
    def __call__(self, hashes: int | np.integer[Any]) -> int: ...

    @overload
    def __call__(self, hashes: Types.UInt64Array | Iterable[int]) -> Types.UInt8Array: ...

    def __call__(self, hashes: int | np.integer[Any] | Types.UInt64Array | Iterable[int]) -> int | Types.UInt8Array:
        r"""Query saturating count estimates in [0, 15] for one 64-bit key or a batch of keys.

        Returns the minimum across all $k$ probed counters in $O(k)$ time with early exit at 0,
        parallelized in [Rust](https://www.rust-lang.org/) across batch queries.

        Args:
            hashes: Single 64-bit integer key or batch of query keys.

        Returns:
            Scalar count in [0, 15] for a single key, or an array of equal length containing
            upper-bound saturating counts in [0, 15].
        """
        if isinstance(hashes, (int, np.integer)):
            if self.n_blocks == 0:
                return 0
            one = np.array([int(hashes) & HasherBase.MASK64], dtype=np.uint64)
            return int(NativeHash.cbf_counts_batch(self.words, one, self.n_blocks, self.k_hashes)[0])
        arr = BloomFilter._as_u64_array(hashes)
        if len(arr) == 0:
            return Types.EMPTY_U8
        if self.n_blocks == 0:
            return np.zeros(len(arr), dtype=np.uint8)
        return NativeHash.cbf_counts_batch(self.words, arr, self.n_blocks, self.k_hashes)
