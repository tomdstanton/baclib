r"""Non-cryptographic 64-bit integer mixers, open-addressed hash indices, and cache-line blocked Bloom filters.

Large-scale bacterial comparative genomics, minimizer/syncmer seeding, FracMinHash sketching across
thousands of assemblies, contig/locus-tag interning (`NC_000913.3`, `dnaA`, `recA`, `wzy`), and
k-mer abundance filtering, relies on fast deterministic 64-bit hashing and cache-local membership
data structures.

This module provides three families of Rust-accelerated primitives:

1. **Stateless 64-bit integer hashers** ([`SplitMix64`][baclib.hashing.SplitMix64],
   [`Wang64`][baclib.hashing.Wang64], [`FNV1a64`][baclib.hashing.FNV1a64], and
   [`RollingHasherBase`][baclib.hashing.RollingHasherBase]): Bijective integer finalizers with
   strong bit-avalanche properties (flipping any single input bit flips each output bit with
   probability $\approx 1/2$) plus the `(33, 31)` coprime split-rotation primitive (`period = 1023`)
   used by rolling sequence hashers.
2. **Open-addressed immutable hash tables** ([`BytesIndex`][baclib.hashing.BytesIndex] and
   [`UInt64Index`][baclib.hashing.UInt64Index]): Power-of-two linear-probing tables backed by
   parallel Rust batch lookups in $O(1)$ expected time per query.
3. **512-bit cache-line blocked probabilistic filters** ([`BloomFilter`][baclib.hashing.BloomFilter]
   and [`CountingBloomFilter`][baclib.hashing.CountingBloomFilter]): All $k$ probes for a key fall
   within a single 64-byte (`8 x uint64`) CPU cache line via Lemire fast-range block selection and
   enhanced double hashing, reducing random DRAM misses per query from $k$ to $1$.

Examples:
    Hash 64-bit k-mer keys, intern locus tags with `BytesIndex`, and screen membership/counts with
    cache-line blocked Bloom filters:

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
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib._native.hash import NativeHash
from baclib.struct import Struct
from baclib.types import Types


# 1. Non-Cryptographic 64-Bit Hashers ----------------------------------------------------------------------------------
class HasherBase(Struct, ABC):
    r"""Abstract base class for stateless 64-bit integer hash functions.

    Subclasses implement a scalar Python `_kernel` and a parallel Rust `_hash_array` kernel that
    agree bit-for-bit on every 64-bit unsigned integer input, enabling identical hash values across
    single-key diagnostics and multi-million k-mer array pipelines.

    Attributes:
        MASK64: 64-bit unsigned wraparound bitmask (`0xFFFFFFFFFFFFFFFF`, i.e. $2^{64} - 1$).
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
        r"""Hash a single 64-bit integer key or a 1D `UInt64Array` of keys.

        Scalar inputs execute `_kernel` in $O(1)$ time; 1D NumPy arrays dispatch to a parallel Rust
        batch kernel in $O(N)$ time with identical 64-bit outputs.

        Args:
            x: Single 64-bit integer key (masked mod $2^{64}$) or a 1D `Types.UInt64Array` of keys.

        Returns:
            64-bit unsigned integer hash (`int`) for scalar input, or a read-only 1D
            `Types.UInt64Array` of equal length for array input.
        """
        if isinstance(x, np.ndarray):
            return cls._hash_array(x)
        return int(cls._kernel(np.uint64(x)))


class SplitMix64(HasherBase):
    r"""Stateless 64-bit SplitMix64 invertible integer mixer with full bit avalanche.

    Computes the bijective 3-round xorshift-multiply permutation modulo $2^{64}$:

    $$
    \begin{aligned}
    z_0 &= (x + \gamma) \bmod 2^{64}, \\
    z_1 &= \bigl((z_0 \oplus (z_0 \gg 30)) \cdot c_1\bigr) \bmod 2^{64}, \\
    z_2 &= \bigl((z_1 \oplus (z_1 \gg 27)) \cdot c_2\bigr) \bmod 2^{64}, \\
    h(x) &= z_2 \oplus (z_2 \gg 31),
    \end{aligned}
    $$

    where $\gamma = \text{0x9E3779B97F4A7C15}$, $c_1 = \text{0xBF58476D1CE4E5B9}$, and
    $c_2 = \text{0x94D049BB133111EB}$. Because each step is invertible modulo $2^{64}$, `SplitMix64`
    is a bijection with near-ideal strict avalanche ($\Pr[\Delta h_j = 1 \mid \Delta x_i = 1] \approx 0.5$)
    and serves as the default probe mixer for [`UInt64Index`][baclib.hashing.UInt64Index] and
    [`BloomFilter`][baclib.hashing.BloomFilter].

    Attributes:
        GOLDEN_GAMMA: Odd Weyl-sequence constant derived from $\lfloor 2^{64} / \varphi \rfloor$.
        MIX1: First odd 64-bit MurmurHash3/Stafford Mix13 multiplier (`0xBF58476D1CE4E5B9`).
        MIX2: Second odd 64-bit Stafford Mix13 multiplier (`0x94D049BB133111EB`).

    References:
        - Steele, G. L., Lea, D., & Flood, C. H. (2014). Fast splittable pseudorandom number
          generators. *OOPSLA 2014*, 453–472.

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
        r"""Sanitize a Python integer seed into a non-zero unsigned `np.uint64` PRNG state.

        Masks `seed` modulo $2^{64}$ and substitutes `GOLDEN_GAMMA` whenever the masked value is
        zero so xorshift/xoshiro generators never enter their absorbing all-zero state.

        Args:
            seed: Arbitrary signed or unsigned Python integer seed.

        Returns:
            Non-zero `np.uint64` seed value.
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
    r"""Stateless 64-bit Thomas Wang invertible integer hash used for minimizer seeding in `minimap2`.

    Applies a multiplication-free sequence of 64-bit shifts, additions, and XOR operations:

    $$
    \begin{aligned}
    v &\leftarrow (\sim x + (x \ll 21)) \bmod 2^{64}, \quad v \leftarrow v \oplus (v \gg 24), \\
    v &\leftarrow (v + (v \ll 3) + (v \ll 8)) \bmod 2^{64}, \quad v \leftarrow v \oplus (v \gg 14), \\
    v &\leftarrow (v + (v \ll 2) + (v \ll 4)) \bmod 2^{64}, \quad v \leftarrow v \oplus (v \gg 28), \\
    h(x) &= (v + (v \ll 31)) \bmod 2^{64}.
    \end{aligned}
    $$

    Being a bijection on $\{0, \dots, 2^{64} - 1\}$, distinct 2-bit-encoded $k$-mers ($k \le 32$)
    never collide under `Wang64`, making it ideal for minimizer ordering and exact seed indexing.

    References:
        - Li, H. (2018). Minimap2: pairwise alignment for nucleotide sequences. *Bioinformatics*,
          34(18), 3094–3100.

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
    r"""Stateless 64-bit Fowler-Noll-Vo (FNV-1a) hash function over little-endian 8-byte words.

    Processes each byte $b_0, \dots, b_7$ of a 64-bit integer from least to most significant byte
    via the XOR-then-multiply recurrence:

    $$
    h_0 = \text{OFFSET\_BASIS}, \qquad h_{i+1} = \bigl((h_i \oplus b_i) \cdot \text{PRIME}\bigr) \bmod 2^{64}.
    $$

    The byte-span variant of FNV-1a also backs [`BytesIndex`][baclib.hashing.BytesIndex] for fast
    hashing of contig accessions and locus tags in Rust.

    Attributes:
        OFFSET_BASIS: Standard 64-bit FNV-1a initial hash state (`0xCBF29CE484222325`).
        PRIME: Standard 64-bit FNV prime $2^{40} + 2^8 + \text{0xB3}$ (`0x100000001B3`).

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
        r"""Hash an 8-byte `uint64` word via 64-bit FNV-1a."""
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
    r"""Abstract base class for recursive split-rotation (`srol`) rolling 64-bit sequence hashers.

    Standard 64-bit cyclic left-rotation (`rol`) has period $64$, causing hash cancellation on
    periodic or long $k$-mers whenever $k \ge 64$. Split-rotation (`srol1`) instead rotates the
    low 33 bits and high 31 bits independently as two disjoint cyclic rings:

    $$
    \operatorname{srol}_1(x)
    = \bigl((x \mathbin{\&} M_{\text{body}}) \ll 1\bigr)
    \;\mathbin{|}\;
    \bigl((x \gg 32) \mathbin{\&} 1\bigr)
    \;\mathbin{|}\;
    \bigl((x \gg 30) \mathbin{\&} 2^{33}\bigr).
    $$

    Because $\gcd(31, 33) = 1$, the combined permutation has period $\operatorname{lcm}(31, 33) = 1023$,
    eliminating periodic collisions across long bacterial $k$-mers and spaced seeds.

    Attributes:
        SROL1_BODY_MASK: Bitmask `0x7FFFFFFEFFFFFFFF` clearing the wraparound MSB of both the
            33-bit lower lane (bit 32) and 31-bit upper lane (bit 63) before left-shifting by 1.
        HI_BIT0_MASK: Bitmask `0x200000000` ($2^{33}$) placing the wrapped bit 63 into bit 33.

    References:
        - Kazemi, P., Mohamadi, H., Chu, J., et al. (2022). ntHash2: recursive spaced seed hashing
          for nucleotide sequences. *Bioinformatics*, 38(20), 4812–4813.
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
        r"""Compute 1-bit split-rotate left across coprime `(33, 31)` bitfields (period 1023)."""
        m = cls.MASK64
        v = int(x) & m
        return np.uint64(
            (((v & int(cls.SROL1_BODY_MASK)) << 1) & m) | ((v >> 32) & 1) | ((v >> 30) & int(cls.HI_BIT0_MASK))
        )

    @classmethod
    def _srol1_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        r"""Apply vectorized 1-bit `(33, 31)` split-rotate left over a 1D `UInt64Array`."""
        v = np.ascontiguousarray(keys, dtype=np.uint64)
        return (
            ((v & cls.SROL1_BODY_MASK) << np.uint64(1))
            | ((v >> np.uint64(32)) & np.uint64(1))
            | ((v >> np.uint64(30)) & cls.HI_BIT0_MASK)
        )


# 2. Open-Addressed `BytesIndex` & `UInt64Index` -----------------------------------------------------------------------
class BytesIndex(Struct):
    r"""Immutable open-addressed 64-bit hash table over a fixed-width 1D `BytesArray`.

    Backed by a power-of-two linear-probing slot array compiled in Rust using length-finalized
    64-bit FNV-1a hashing. Trailing NUL padding bytes from NumPy's `|S{w}` representation are
    stripped automatically before hashing and equality comparison, providing $O(1)$ expected-time
    lookups for contig accessions (`NC_000913.3`), locus tags (`dnaA`, `recA`), and catalog names
    without allocating Python `dict` objects.

    Attributes:
        raw: 2D `(N, W)` `uint8` byte view over the $N$ indexed fixed-width byte strings.
        slots: 1D `int32` power-of-two open-addressed slot table storing 0-based key indices or `-1`
            for empty buckets.
        strip_whitespace: Whether leading/trailing ASCII whitespace is trimmed on build and lookup.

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
        r"""Compile an open-addressed `BytesIndex` over a 1D `BytesArray` in $O(N)$ expected time.

        Args:
            keys: 1D NumPy `BytesArray` (`dtype.kind == 'S'`) whose row indices `0..N-1` become the
                stored values. If duplicate keys occur, the first occurrence wins.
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
            key: Byte string (`bytes` or `np.bytes_`) to locate.
            default: Sentinel integer returned when `key` is absent (defaults to `-1`).

        Returns:
            0-based integer index into the original `keys` array, or `default` if absent.
        """
        if self.raw.shape[0] == 0:
            return default
        q_buf = np.frombuffer(bytes(key), dtype=np.uint8)
        idx = NativeHash.bytes_index_lookup_one(self.raw, self.slots, self.strip_whitespace, q_buf)
        return default if idx < 0 else idx

    def __contains__(self, key: object) -> bool:
        r"""Return `True` if `key` (`bytes` or `np.bytes_`) is present in this index."""
        return isinstance(key, (bytes, np.bytes_)) and self.get(key) >= 0

    def lookup_batch(self, keys: Types.BytesArray | Iterable[bytes]) -> Types.Int32Array:
        r"""Look up a batch of byte keys in parallel via Rust in $O(M)$ expected time.

        Args:
            keys: 1D `BytesArray` or iterable of $M$ `bytes` query keys.

        Returns:
            1D `int32` array of length $M$ containing 0-based matched indices or `-1` for misses.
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
        r"""Resolve one or more byte keys strictly to 0-based `int32` indices, raising on any miss.

        Args:
            keys: Single `bytes`/`np.bytes_` key, 1D `BytesArray`, or iterable of `bytes` keys.
            label: Human-readable prefix used in `KeyError` messages on missing keys.

        Returns:
            1D `int32` array of 0-based indices (length 1 for a scalar byte key, length $M$ for a
            batch of $M$ keys).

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

    Subclasses expose a 1D fixed-width `Types.BytesArray` primary-key column named by `_key_field`
    (default `"ids"`, overridable to `"names"`, `"accessions"`, `"codes"`, `"uuids"`, `"org_codes"`,
    or `"entry_ids"`). On first lookup, [`key_index`][baclib.hashing.KeyedBase.key_index] compiles
    a Rust [`BytesIndex`][baclib.hashing.BytesIndex] and caches it in the metaclass-synthesized
    `_key_index_cache` slot, unlocking `batch[b"key"]`, `batch[[b"k1", b"k2"]]`, `b"key" in batch`,
    and `batch.index(...)` with zero per-subclass boilerplate and automatic `.bacz`
    [`BatchStore`][baclib.io.store.BatchStore] out-of-core key detection.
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
            key_or_keys: Single byte identifier (`bytes` / `np.bytes_`), `BytesArray`, or iterable
                of byte identifiers.

        Returns:
            Scalar `int` index for a single identifier, or 1D `int32` array of indices for batch queries.

        Raises:
            KeyError: If any requested identifier is absent from `_key_field`.
        """
        resolved = self.key_index().resolve_batch(key_or_keys, label=f"{type(self).__name__} key")
        if isinstance(key_or_keys, (bytes, np.bytes_)):
            return int(resolved[0])
        return resolved

    def __contains__(self, key: object) -> bool:
        r"""Return `True` if `key` is a `bytes`/`np.bytes_` identifier present in `key_index()`."""
        return isinstance(key, (bytes, np.bytes_)) and (key in self.key_index())


class UInt64Index(Struct):
    r"""Immutable open-addressed `uint64 -> uint32` hash table backed by Rust `SplitMix64` probing.

    Stores compact parallel `keys` (`uint64`) and `values` (`uint32`) arrays indexed by a
    power-of-two `int32` linear-probing slot array hashed with [`SplitMix64`][baclib.hashing.SplitMix64].
    Provides $O(1)$ expected-time scalar and parallel batch lookups for minimizer tables, canonical
    $k$-mer dictionaries, and taxonomic or gene-family hash mappings.

    Attributes:
        keys: 1D `uint64` array of unique stored keys.
        values: 1D `uint32` array of payload values aligned 1-to-1 with `keys`.
        slots: 1D `int32` power-of-two slot table storing indices into `keys`/`values` or `-1` for
            empty buckets.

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
        r"""Compile an open-addressed `UInt64Index` mapping 64-bit `keys` to `uint32` `values` in $O(N)$ expected time.

        Args:
            keys: 1D `Types.UInt64Array` or iterable of 64-bit integer keys.
            values: Optional 1D `Types.UInt32Array` or iterable of `uint32` payloads of equal
                length. When `None`, defaults to contiguous indices `0..N-1`.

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
        r"""Return the number of indexed `uint64` entries."""
        return len(self.keys)

    def get(self, key: int | np.integer[Any], default: int = -1) -> int:
        r"""Look up the `uint32` payload mapped to `key` in $O(1)$ expected time.

        Args:
            key: 64-bit integer key to probe.
            default: Sentinel integer returned if `key` is absent (defaults to `-1`).

        Returns:
            Mapped non-negative integer value if `key` is present, otherwise `default`.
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
        r"""Look up a batch of 64-bit query keys in parallel via Rust in $O(M)$ expected time.

        Args:
            queries: 1D `Types.UInt64Array` or iterable of $M$ 64-bit query keys.
            default: Signed `int64` sentinel written for keys absent from the table (defaults to
                `-1`).

        Returns:
            1D `int64` array of length $M$ with matched `uint32` payloads or `default` on misses.
        """
        q_arr = (
            np.ascontiguousarray(queries, dtype=np.uint64).ravel()
            if isinstance(queries, np.ndarray)
            else np.fromiter((int(x) & 0xFFFFFFFFFFFFFFFF for x in queries), dtype=np.uint64)
        )
        return NativeHash.u64_index_lookup_batch(self.keys, self.values, self.slots, q_arr, int(default))


# 3. 512-Bit Cache-Line Blocked `BloomFilter` & 4-Bit `CountingBloomFilter` --------------------------------------------
class BloomFilter(Struct):
    r"""Immutable 512-bit (`8 x uint64`) cache-line blocked Bloom filter with zero false negatives.

    Each 64-bit key $x$ is hashed to two independent 64-bit values
    $h_1 = \operatorname{SplitMix64}(x)$ and $h_2 = \operatorname{SplitMix64}(x \oplus \text{salt})$.
    Lemire fast-range reduction maps the upper 32 bits of $h_1$ to a single 512-bit (64-byte) block
    $b = \lfloor ((h_1 \gg 32) \cdot B) / 2^{32} \rfloor$, and all $k$ bit probes land inside block
    $b$ at positions

    $$
    p_i = \bigl(h_1 + i \cdot (h_2 \mathbin{|} 1)\bigr) \bmod 512, \qquad i \in \{0, \dots, k - 1\}.
    $$

    Because $h_2 \mathbin{|} 1$ is odd (coprime to $512$), probes visit distinct slots without
    cycling while touching at most **one CPU cache line per query** (Putze et al., 2009). To offset
    Poisson variance in per-block occupancy relative to a classic unblocked filter,
    [`from_hashes`][baclib.hashing.BloomFilter.from_hashes] provisions $1.08\times$ the asymptotic
    bit budget:

    $$
    m_{\text{raw}} = -\frac{1.08 \, n \ln \varepsilon}{(\ln 2)^2},
    \qquad
    B = \max\!\left(1,\, \left\lceil \frac{m_{\text{raw}}}{512} \right\rceil\right),
    \qquad
    k = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{512 B}{n}\ln 2\right),\, 1,\, 16\right).
    $$

    Attributes:
        LN2: Natural logarithm $\ln 2 \approx 0.6931$.
        LN2_SQ: Squared constant $(\ln 2)^2 \approx 0.4805$ appearing in optimal Bloom sizing.
        SLOTS_PER_BLOCK: Number of bit slots per 64-byte cache-line block (`512`).
        words: 1D `uint64` backing array of length `8 * n_blocks` storing all bit blocks.
        k_hashes: Number of in-block bit probes $k \in [1, 16]$ evaluated per key.

    References:
        - Putze, F., Sanders, P., & Singler, J. (2009). Cache-, hash-, and space-efficient Bloom
          filters. *ACM Journal of Experimental Algorithmics*, 14, Article 4.
        - Kirsch, A., & Mitzenmacher, M. (2006). Less hashing, same performance: building a better
          Bloom filter. *ESA 2006*, LNCS 4168, 456–467.
        - Lemire, D. (2019). Fast random integer generation in an interval. *ACM TOMACS*, 29(1).

    Examples:
        Build a k-mer presence filter for a bacterial replicon at $\varepsilon = 1\%$ false-positive
        rate and query both inserted and unseen hashes:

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

        Insertion is parallelized deterministically in Rust by sharding keys into disjoint block
        ranges so each worker thread updates non-overlapping cache lines without atomics.

        Args:
            hashes: 1D `Types.UInt64Array` or iterable of 64-bit integer keys/hashes to insert.
            fpr: Target false-positive probability $\varepsilon \in (0, 1)$ (defaults to `0.01`).
            expected_items: Optional capacity hint $n \ge 0$ used to size `n_blocks` and
                `k_hashes`. Defaults to `len(hashes)` when `None`.

        Returns:
            Populated, immutable [`BloomFilter`][baclib.hashing.BloomFilter] with read-only
            `words`.

        Raises:
            ValueError: If `expected_items < 0` or `fpr` is not strictly inside `(0.0, 1.0)`.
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
        time (early-exiting on the first zero bit), parallelized across batch queries in Rust.

        Args:
            hashes: Single 64-bit integer key, 1D `Types.UInt64Array`, or iterable of query keys.

        Returns:
            Python `bool` for a scalar key, or a 1D `Types.BoolArray` of equal length where `True`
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
        r"""Build one combined `BloomFilter` from multiple `uint64` hash arrays without concatenating them.

        Sizes the bit array once from the total element count across `arrays` (or `expected_items`)
        and inserts each slice directly into the shared cache-line blocked `words` buffer in Rust,
        enabling single-pass multi-database FASTQ sieving (e.g. `KL` + `OCL` + plasmid panels).

        Args:
            arrays: Sequence of 1D `Types.UInt64Array` hash slices to insert.
            fpr: Target false-positive probability in `(0.0, 1.0)` (defaults to `0.01`).
            expected_items: Optional capacity hint; defaults to `sum(len(a) for a in arrays)`.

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
    r"""Immutable 512-bit cache-line blocked 4-bit saturating (`0..15`) counting Bloom filter.

    Packs 128 four-bit saturating counters (16 nibbles per `uint64` across 8 words = 64 bytes) into
    every cache-line block. Each 64-bit key maps via Lemire fast-range reduction to a single block
    and probes $k$ nibble slots $s_i = (h_1 + i \cdot (h_2 \mathbin{|} 1)) \bmod 128$. Querying
    returns the minimum across all $k$ probed counters:

    $$
    \hat{c}(x) = \min_{0 \le i < k} C\bigl[b(x),\, s_i(x)\bigr] \in \{0, 1, \dots, 15\},
    $$

    guaranteeing $\hat{c}(x) \ge \min(c_{\text{true}}(x), 15)$ (one-sided overestimation only).
    With `conservative=True` (Estan & Varghese, 2002), insertion increments only counters currently
    at the minimum value $\min_i C[b, s_i]$ (saturating at `15`), sharply suppressing collision
    inflation for bacterial sequencing-depth and solid-$k$-mer filtering (e.g. discarding singleton
    read errors with $\hat{c}(x) < 2$).

    Attributes:
        SLOTS_PER_BLOCK: Number of 4-bit counters per 64-byte cache-line block (`128`).
        words: 1D `uint64` backing array of length `8 * n_blocks` storing packed 4-bit counters.
        k_hashes: Number of in-block counter probes $k \in [1, 16]$ evaluated per key.

    References:
        - Estan, C., & Varghese, G. (2002). New directions in traffic measurement and accounting
          (conservative update counting filters). *ACM SIGCOMM CCR*, 32(4), 323–336.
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
        r"""Construct and populate a 4-bit `CountingBloomFilter` via deterministic block-sharded Rust insertion.

        Args:
            hashes: 1D `Types.UInt64Array` or iterable of 64-bit integer keys/hashes (multiplicity
                equals the number of occurrences in `hashes`).
            fpr: Target per-slot collision rate $\varepsilon \in (0, 1)$ used to size `n_blocks`
                and `k_hashes` (defaults to `0.01`).
            expected_items: Optional capacity hint $n \ge 0$ for distinct keys; defaults to
                `len(hashes)` when `None`.
            conservative: If `True` (default), apply Estan & Varghese conservative updates
                (incrementing only counters tied at the current minimum); if `False`, increment all
                $k$ counters unconditionally up to `15`.

        Returns:
            Populated, immutable [`CountingBloomFilter`][baclib.hashing.CountingBloomFilter].

        Raises:
            ValueError: If `expected_items < 0` or `fpr` is not strictly inside `(0.0, 1.0)`.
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
        r"""Query saturating count estimates in `[0, 15]` for one 64-bit key or a batch of keys.

        Computes $\min_{0 \le i < k} C[b(x), s_i(x)]$ per query in $O(k)$ time with early exit at
        `0`, parallelized in Rust across all $M$ queries.

        Args:
            hashes: Single 64-bit integer key, 1D `Types.UInt64Array`, or iterable of query keys.

        Returns:
            Python `int` in `0..15` for a scalar key, or a 1D `uint8` array of equal length
            containing upper-bound saturating counts in `0..15`.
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
