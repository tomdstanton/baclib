r"""Non-cryptographic 64-bit hash functions, byte-span tables, and cache-line blocked Bloom & Counting Bloom filters."""

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib._native.hash import NativeHash
from baclib.struct import Struct
from baclib.types import Types


# 1. Non-Cryptographic 64-Bit Hashers ----------------------------------------------------------------------------------
class HasherBase(Struct, ABC):
    r"""Abstract base class for stateless 64-bit integer hash functions."""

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
        r"""Hash a single 64-bit integer key or a 1D `UInt64Array` of keys."""
        if isinstance(x, np.ndarray):
            return cls._hash_array(x)
        return int(cls._kernel(np.uint64(x)))

    @overload
    def __call__(self, x: int | np.integer[Any]) -> int: ...

    @overload
    def __call__(self, x: Types.UInt64Array) -> Types.UInt64Array: ...

    def __call__(self, x: int | np.integer[Any] | Types.UInt64Array) -> int | Types.UInt64Array:
        r"""Invoke [`hash`][baclib.hashing.HasherBase.hash] on a stateless hasher instance."""
        return self.hash(x)


class SplitMix64(HasherBase):
    r"""Stateless 64-bit SplitMix64 invertible integer mixer (Steele et al., 2014)."""

    GOLDEN_GAMMA: ClassVar[np.uint64] = np.uint64(0x9E3779B97F4A7C15)
    MIX1: ClassVar[np.uint64] = np.uint64(0xBF58476D1CE4E5B9)
    MIX2: ClassVar[np.uint64] = np.uint64(0x94D049BB133111EB)

    @staticmethod
    def seed_u64(seed: int) -> np.uint64:
        r"""Sanitize a signed Python `seed` integer into a non-zero `np.uint64` PRNG state."""
        val = int(seed) & HasherBase.MASK64
        return np.uint64(val) if val != 0 else SplitMix64.GOLDEN_GAMMA

    @classmethod
    def _kernel(cls, x: np.uint64) -> np.uint64:
        r"""Fast, invertible 64-bit SplitMix64 integer mixing function."""
        m = cls.MASK64
        v = (int(x) + int(cls.GOLDEN_GAMMA)) & m
        v = ((v ^ (v >> 30)) * int(cls.MIX1)) & m
        v = ((v ^ (v >> 27)) * int(cls.MIX2)) & m
        return np.uint64(v ^ (v >> 31))

    @classmethod
    def _hash_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        return NativeHash.splitmix64_batch(keys)


class Wang64(HasherBase):
    r"""Stateless 64-bit Thomas Wang invertible integer hash used in `minimap2` (Li, 2018)."""

    @classmethod
    def _kernel(cls, x: np.uint64) -> np.uint64:
        r"""Invertible 64-bit Thomas Wang hash function (`minimap2`)."""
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
    r"""Stateless 64-bit Fowler-Noll-Vo (FNV-1a) integer hash function."""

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
    r"""Abstract base class for stateless recursive split-rotation (`srol`) rolling 64-bit hash functions."""

    SROL1_BODY_MASK: ClassVar[np.uint64] = np.uint64(0x7FFFFFFEFFFFFFFF)
    HI_BIT0_MASK: ClassVar[np.uint64] = np.uint64(0x200000000)

    @classmethod
    def _kernel(cls, x: np.uint64) -> np.uint64:
        r"""Default 64-bit integer mixing fallback ([`SplitMix64`][baclib.hashing.SplitMix64]) for single-integer `hash(x)` calls."""
        return SplitMix64._kernel(x)

    @classmethod
    def _hash_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        return NativeHash.splitmix64_batch(keys)

    @classmethod
    def _srol1_kernel(cls, x: np.uint64) -> np.uint64:
        r"""1-bit split-rotate left across coprime `(33, 31)` bitfields (period $\operatorname{lcm}(31, 33) = 1023$)."""
        m = cls.MASK64
        v = int(x) & m
        return np.uint64(
            (((v & int(cls.SROL1_BODY_MASK)) << 1) & m) | ((v >> 32) & 1) | ((v >> 30) & int(cls.HI_BIT0_MASK))
        )

    @classmethod
    def _srol1_array(cls, keys: Types.UInt64Array) -> Types.UInt64Array:
        r"""Vectorized 1-bit `(33, 31)` split-rotate left over a 1D `UInt64Array`."""
        v = np.ascontiguousarray(keys, dtype=np.uint64)
        return (
            ((v & cls.SROL1_BODY_MASK) << np.uint64(1))
            | ((v >> np.uint64(32)) & np.uint64(1))
            | ((v >> np.uint64(30)) & cls.HI_BIT0_MASK)
        )


# 2. Open-Addressed `BytesIndex` & `UInt64Index` -----------------------------------------------------------------------
class BytesIndex(Struct):
    r"""Open-addressed 64-bit hash table over a fixed-width 1D `BytesArray` backed by Rust [`FNV1a64`][baclib.hashing.FNV1a64]."""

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
        r"""Compile an open-addressed `BytesIndex` over a 1D `BytesArray`."""
        arr = np.ascontiguousarray(keys)
        n = len(arr)
        itemsize = int(arr.dtype.itemsize)
        raw = np.empty((n, 0), dtype=np.uint8) if (n == 0 or itemsize == 0) else arr.view(np.uint8).reshape(n, itemsize)
        slots = NativeHash.bytes_index_build(raw, bool(strip_whitespace), bool(skip_empty))
        return cls(raw=raw, slots=slots, strip_whitespace=bool(strip_whitespace))

    def get(self, key: bytes | np.bytes_, default: int = -1) -> int:
        r"""Return the 0-based index of `key` or `default` if absent."""
        if self.raw.shape[0] == 0:
            return default
        q_buf = np.frombuffer(bytes(key), dtype=np.uint8)
        idx = NativeHash.bytes_index_lookup_one(self.raw, self.slots, self.strip_whitespace, q_buf)
        return default if idx < 0 else idx

    def __contains__(self, key: object) -> bool:
        r"""Return `True` if `key` (`bytes` or `np.bytes_`) is present in the index."""
        return isinstance(key, (bytes, np.bytes_)) and self.get(key) >= 0

    def lookup_batch(self, keys: Types.BytesArray | Iterable[bytes]) -> Types.Int32Array:
        r"""Look up a batch of byte keys in parallel, returning a 1D `int32` array of indices (`-1` where absent)."""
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
        r"""Resolve a single byte key or batch of byte keys to 0-based `int32` indices, raising `KeyError` on miss."""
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


class UInt64Index(Struct):
    r"""Immutable open-addressed `uint64 -> uint32` hash table backed by Rust [`SplitMix64`][baclib.hashing.SplitMix64] probing."""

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
        r"""Return an empty `UInt64Index`."""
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
        r"""Compile an open-addressed `UInt64Index` mapping 64-bit integer `keys` to `uint32` `values` (default `0..n-1`)."""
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
        return len(self.keys)

    def get(self, key: int | np.integer[Any], default: int = -1) -> int:
        r"""Return the `uint32` value mapped to `key` or `default` (`-1`) if absent."""
        if len(self.keys) == 0:
            return int(default)
        return NativeHash.u64_index_lookup_one(self.keys, self.values, self.slots, int(key), int(default))

    def __contains__(self, key: object) -> bool:
        return isinstance(key, (int, np.integer)) and self.get(key, -1) >= 0

    def lookup_batch(
        self,
        queries: Types.UInt64Array | Iterable[int],
        *,
        default: int = -1,
    ) -> Types.Int64Array:
        r"""Look up a 1D batch of 64-bit `queries` in parallel, returning `int64` values (`default` on miss)."""
        q_arr = (
            np.ascontiguousarray(queries, dtype=np.uint64).ravel()
            if isinstance(queries, np.ndarray)
            else np.fromiter((int(x) & 0xFFFFFFFFFFFFFFFF for x in queries), dtype=np.uint64)
        )
        return NativeHash.u64_index_lookup_batch(self.keys, self.values, self.slots, q_arr, int(default))


# 3. 512-Bit Cache-Line Blocked `BloomFilter` & 4-Bit `CountingBloomFilter` --------------------------------------------
class BloomFilter(Struct):
    r"""Immutable 512-bit (`8 x uint64`) cache-line blocked Bloom filter."""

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
        return np.asarray(list(hashes), dtype=np.uint64)

    @property
    def n_blocks(self) -> int:
        return len(self.words) >> 3

    @property
    def n_bits(self) -> int:
        return len(self.words) << 6

    @classmethod
    def from_hashes(
        cls,
        hashes: Types.UInt64Array | Iterable[int],
        *,
        fpr: float = 0.01,
        expected_items: int | None = None,
    ) -> Self:
        r"""Construct and populate a blocked `BloomFilter` from 64-bit integer keys/hashes."""
        arr = cls._as_u64_array(hashes)
        cap = len(arr) if expected_items is None else int(expected_items)
        n_blocks, k = cls._optimal_params(cap, fpr, cls.SLOTS_PER_BLOCK)
        words = np.zeros(n_blocks * 8, dtype=np.uint64)
        if len(arr) > 0:
            NativeHash.bloom_insert_row(words, arr, n_blocks, k)
        return cls(words=words, k_hashes=k)

    @overload
    def contains(self, hashes: int | np.integer[Any]) -> bool: ...

    @overload
    def contains(self, hashes: Types.UInt64Array) -> Types.BoolArray: ...

    def contains(self, hashes: int | np.integer[Any] | Types.UInt64Array) -> bool | Types.BoolArray:
        r"""Test membership of a single 64-bit key or a 1D `UInt64Array` of keys (zero false negatives)."""
        if isinstance(hashes, np.ndarray):
            if self.n_blocks == 0:
                return np.zeros(len(hashes), dtype=np.bool_)
            return NativeHash.bloom_contains_batch(self.words, hashes, self.n_blocks, self.k_hashes)
        if self.n_blocks == 0:
            return False
        return NativeHash.bloom_contains_one(self.words, int(hashes), self.n_blocks, self.k_hashes)

    def __contains__(self, key: object) -> bool:
        return (
            isinstance(key, (int, np.integer))
            and self.n_blocks > 0
            and NativeHash.bloom_contains_one(self.words, int(key), self.n_blocks, self.k_hashes)
        )


class CountingBloomFilter(Struct):
    r"""Immutable cache-line blocked 4-bit saturating (`0..15`) counting Bloom filter."""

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
        return len(self.words) >> 3

    @property
    def n_counters(self) -> int:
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
        r"""Construct and populate a 4-bit `CountingBloomFilter` via deterministic parallel block-sharded insertion."""
        arr = BloomFilter._as_u64_array(hashes)
        cap = len(arr) if expected_items is None else int(expected_items)
        n_blocks, k = BloomFilter._optimal_params(cap, fpr, cls.SLOTS_PER_BLOCK)
        words = np.zeros(n_blocks * 8, dtype=np.uint64)
        if len(arr) > 0:
            NativeHash.cbf_insert_row(words, arr, n_blocks, k, bool(conservative))
        return cls(words=words, k_hashes=k)

    def counts(self, hashes: Types.UInt64Array | Iterable[int]) -> Types.UInt8Array:
        r"""Return a 1D `UInt8Array` of saturating count estimates (`0..15`) for `hashes`."""
        arr = BloomFilter._as_u64_array(hashes)
        if len(arr) == 0:
            return Types.EMPTY_U8
        if self.n_blocks == 0:
            return np.zeros(len(arr), dtype=np.uint8)
        return NativeHash.cbf_counts_batch(self.words, arr, self.n_blocks, self.k_hashes)
