r"""Genomic interval representation, strand orientations, and vectorized Structure-of-Arrays operations.

This module provides discrete coordinate intervals via [`Interval`][baclib.interval.Interval],
strand representations via [`Strand`][baclib.interval.Strand], and high-performance,
vectorized interval collections via [`Intervals`][baclib.interval.Intervals].
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Self, overload

import numpy as np

from baclib.native.loader import Native
from baclib.struct import Batch, Column, View
from baclib.types import Types


# Enums ----------------------------------------------------------------------------------------------------------------
class Strand(IntEnum):
    r"""Integer representation of genomic strand orientation.

    Attributes:
        FORWARD (int): Forward strand (`+1`).
        REVERSE (int): Reverse strand (`-1`).
        UNSTRANDED (int): Unstranded or unknown orientation (`0`).
    """

    FORWARD = 1
    REVERSE = -1
    UNSTRANDED = 0

    @classmethod
    def parse_bytes(cls, raw: bytes | np.bytes_, *, strict: bool = False) -> Strand:
        r"""Parse single-byte ASCII strand notation (`b'+'`, `b'-'`, or `b'.'`) into a `Strand`."""
        match bytes(raw):
            case b"+":
                return cls.FORWARD
            case b"-":
                return cls.REVERSE
            case b"." | b"" | b"?":
                return cls.UNSTRANDED
            case _ if not strict:
                return cls.UNSTRANDED
            case other:
                raise ValueError(f"Invalid strand byte string: {other!r}")

    def __bytes__(self) -> bytes:
        r"""Return the single-byte ASCII representation of the strand (`b'+'`, `b'-'`, or `b'.'`)."""
        return (b".", b"+", b"-")[self]

    def __str__(self) -> str:
        r"""Return the string representation of the strand (`'+'`, `'-'`, or `'.'`).

        Returns:
            str: Single-character string representation.
        """
        return (".", "+", "-")[self]


# Classes --------------------------------------------------------------------------------------------------------------
class Interval(View["Intervals"]):
    r"""A single 0-based, half-open genomic interval cursor with strand orientation.

    Represents a discrete sequence segment defined by `start` (inclusive), `end` (exclusive),
    and `strand` orientation, backed by an [`Intervals`][baclib.interval.Intervals] batch.
    """

    __slots__ = ()
    _batch: Intervals
    start: Column[int] = Column("starts", int)
    end: Column[int] = Column("ends", int)
    strand: Column[Strand] = Column("strands", Strand)

    def __init__(
        self,
        start: int,
        end: int,
        strand: Strand | int = Strand.UNSTRANDED,
    ) -> None:
        self._bind_row(start=int(start), end=int(end), strand=int(strand))

    def __len__(self) -> int:
        r"""Calculate the length of the interval in base pairs (`end - start`)."""
        return int(self._batch.ends[self._index] - self._batch.starts[self._index])


@dataclass(frozen=True, slots=True)
class Intervals(Batch[Interval]):
    r"""A high-performance Structure-of-Arrays (SoA) collection of genomic intervals.

    Stores starts, ends, and strands as parallel 1D NumPy arrays
    for memory-efficient vectorized operations and Rust spatial algorithms.

    Attributes:
        starts (Int32Array): 1D array of 0-based start coordinates.
        ends (Int32Array): 1D array of 0-based end coordinates.
        strands (Int8Array): 1D array of strand values (+1, -1, 0).
    """

    starts: Types.Int32Array
    ends: Types.Int32Array
    strands: Types.Int8Array

    @property
    def lengths(self) -> Types.Int32Array:
        r"""Compute the lengths of all intervals in base pairs (`ends - starts`)."""
        return self.ends - self.starts

    def overlaps(
        self,
        other: Intervals,
        *,
        strand_aware: bool = False,
        seq_ids_self: Types.Int32Array | Types.UInt32Array | None = None,
        seq_ids_other: Types.Int32Array | Types.UInt32Array | None = None,
    ) -> tuple[Types.Int32Array, Types.Int32Array]:
        r"""Find all overlapping `(idx_self, idx_other)` interval pairs via an implicit max-end interval tree in $O((N+M)\log M + K)$."""
        if len(self) == 0 or len(other) == 0:
            return Types.EMPTY_I32, Types.EMPTY_I32
        ca: Types.Int32Array | None = None
        cb: Types.Int32Array | None = None
        if seq_ids_self is not None:
            ca = np.ascontiguousarray(seq_ids_self, dtype=np.int32).ravel()
            if len(ca) != len(self):
                raise ValueError(f"seq_ids_self length ({len(ca)}) must match len(self) ({len(self)}).")
        if seq_ids_other is not None:
            cb = np.ascontiguousarray(seq_ids_other, dtype=np.int32).ravel()
            if len(cb) != len(other):
                raise ValueError(f"seq_ids_other length ({len(cb)}) must match len(other) ({len(other)}).")
        return Native.intervals_overlaps(
            self.starts, self.ends, self.strands, ca, other.starts, other.ends, other.strands, cb, bool(strand_aware)
        )

    @overload
    def merge(
        self,
        *,
        seq_ids: None = None,
        max_gap: int = 0,
        strand_aware: bool = False,
    ) -> Self: ...

    @overload
    def merge(
        self,
        *,
        seq_ids: Types.Int32Array | Types.UInt32Array,
        max_gap: int = 0,
        strand_aware: bool = False,
    ) -> tuple[Self, Types.Int32Array]: ...

    def merge(
        self,
        *,
        seq_ids: Types.Int32Array | Types.UInt32Array | None = None,
        max_gap: int = 0,
        strand_aware: bool = False,
    ) -> Self | tuple[Self, Types.Int32Array]:
        r"""Coalesce overlapping or book-ended (`<= max_gap`) intervals in $O(N \log N)$ via Rust."""
        if len(self) == 0:
            empty_iv = self.empty()
            return empty_iv if seq_ids is None else (empty_iv, Types.EMPTY_I32)
        c_arr: Types.Int32Array | None = None
        if seq_ids is not None:
            c_arr = np.ascontiguousarray(seq_ids, dtype=np.int32).ravel()
            if len(c_arr) != len(self):
                raise ValueError(f"seq_ids length ({len(c_arr)}) must match len(self) ({len(self)}).")
        out_c, out_s, out_e, out_st = Native.intervals_merge(
            self.starts, self.ends, self.strands, c_arr, int(max_gap), bool(strand_aware)
        )
        merged = type(self)(starts=out_s, ends=out_e, strands=out_st)
        return merged if seq_ids is None else (merged, out_c)

    def ragged_stats(
        self,
        values: Types.Float64Array | Types.Float32Array | Sequence[float],
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        *,
        seq_ids: Types.Int32Array | Types.UInt32Array | Sequence[int] | None = None,
        min_value: float = 1.0,
    ) -> tuple[Types.Float64Array, Types.Float64Array, Types.Float64Array]:
        r"""Compute `(means, breadths, mins)` over ragged per-sequence signals across intervals in parallel."""
        c_arr: Types.Int32Array | None = None
        if seq_ids is not None:
            c_arr = np.ascontiguousarray(seq_ids, dtype=np.int32).ravel()
            if len(c_arr) != len(self):
                raise ValueError(f"seq_ids length ({len(c_arr)}) must match len(self) ({len(self)}).")
        return Native.intervals_ragged_stats(
            self.starts,
            self.ends,
            c_arr,
            np.ascontiguousarray(values, dtype=np.float64),
            np.ascontiguousarray(offsets, dtype=np.int32),
            np.ascontiguousarray(lengths, dtype=np.int32),
            float(min_value),
        )

    def select_non_overlapping(
        self,
        scores: Types.Float64Array | Types.Float32Array | Sequence[float],
        *,
        max_overlap: int = 0,
        seq_ids: Types.Int32Array | Types.UInt32Array | Sequence[int] | None = None,
        strand_aware: bool = False,
    ) -> Types.Int32Array:
        r"""Select an exact maximum-weight subset of intervals overlapping by at most `max_overlap` bp in $O(N \log N)$."""
        if len(self) == 0:
            return Types.EMPTY_I32
        sc_arr = np.ascontiguousarray(scores, dtype=np.float64).ravel()
        if len(sc_arr) != len(self):
            raise ValueError(f"scores length ({len(sc_arr)}) must match len(self) ({len(self)}).")
        c_arr: Types.Int32Array | None = None
        if seq_ids is not None:
            c_arr = np.ascontiguousarray(seq_ids, dtype=np.int32).ravel()
            if len(c_arr) != len(self):
                raise ValueError(f"seq_ids length ({len(c_arr)}) must match len(self) ({len(self)}).")
        return Native.intervals_select_non_overlapping(
            self.starts,
            self.ends,
            self.strands,
            c_arr,
            sc_arr,
            int(max_overlap),
            bool(strand_aware),
        )
