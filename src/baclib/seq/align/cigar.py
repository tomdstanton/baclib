r"""BAM-packed `uint32` CIGAR primitives (`CigarOp`, `CigarStep`) and Rust-accelerated SoA containers (`Cigar`, `Cigars`)."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, ClassVar, Self

import numpy as np

from baclib.bitfield import BitField, BitPacked
from baclib.interval import Intervals, Strand
from baclib.native.align import NativeAlign
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import RaggedBatch, View
from baclib.types import Types


class CigarOp(IntEnum):
    r"""HTSlib / BAM 4-bit CIGAR operation codes."""

    M = 0  # Alignment match (consumes query & target)
    I = 1  # noqa: E741  # Insertion to target (consumes query)
    D = 2  # Deletion from target (consumes target)
    N = 3  # Skipped target region (consumes target)
    S = 4  # Soft clipping (consumes query)
    H = 5  # Hard clipping (consumes neither)
    P = 6  # Padding (consumes neither)
    EQ = 7  # Sequence match '=' (consumes query & target)
    X = 8  # Sequence mismatch 'X' (consumes query & target)


class CigarStep(BitPacked, total_bits=32):
    r"""32-bit BAM-packed CIGAR operation word (`(length << 4) | op`)."""

    __slots__ = ()
    OP = BitField(shift=0, width=4)
    LENGTH = BitField(shift=4, width=28)

    def __new__(cls, val_or_length: int | np.integer[Any], op: CigarOp | int | None = None) -> Self:
        if op is None:
            return super().__new__(cls, int(val_or_length))
        return super().__new__(cls, cls.LENGTH.pack(int(val_or_length)) | cls.OP.pack(int(op)))


class Cigar(View["Cigars"]):
    r"""Lean zero-copy cursor over a single BAM-packed `uint32` CIGAR operation sequence."""

    __slots__ = ()
    _batch: Cigars

    def __init__(self, ops: Types.UInt32Array | Sequence[int] = ()) -> None:
        arr = np.ascontiguousarray(ops, dtype=np.uint32).ravel()
        self._bind_row(ops=arr, offsets=0, lengths=len(arr))

    @property
    def ops(self) -> Types.UInt32Array:
        r"""Zero-copy 1D `uint32` slice of packed `CigarStep` words (`len == 0` indicates `*`)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.ops[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        return int(self._batch.lengths[self._index])


@dataclass(frozen=True, slots=True)
class Cigars(RaggedBatch[Cigar]):
    r"""Ragged Structure-of-Arrays (SoA) batch of BAM-packed `uint32` CIGAR strings."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("ops",)

    ops: Types.UInt32Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @staticmethod
    def validate_pairs(
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None,
        n_queries: int,
        n_targets: int,
        *,
        expected_len: int | None = None,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        r"""Normalize and bounds-check `(query_indices, target_indices)` into equal-length contiguous `uint32` arrays."""
        q_arr = None if query_indices is None else np.ascontiguousarray(query_indices, dtype=np.uint32).ravel()
        t_arr = None if target_indices is None else np.ascontiguousarray(target_indices, dtype=np.uint32).ravel()
        if expected_len is not None:
            n = int(expected_len)
            if q_arr is None:
                q_arr = Types.EMPTY_U32 if n == 0 else np.arange(n, dtype=np.uint32)
            if t_arr is None:
                t_arr = Types.EMPTY_U32 if n == 0 else np.arange(n, dtype=np.uint32)
            if len(q_arr) != n or len(t_arr) != n:
                raise ValueError(
                    f"query_indices ({len(q_arr)}) and target_indices ({len(t_arr)}) must have length {n}."
                )
        elif q_arr is None and t_arr is None:
            if n_queries != n_targets:
                raise ValueError(
                    f"queries ({n_queries}) and targets ({n_targets}) must have equal length when indices are omitted."
                )
            q_arr = Types.EMPTY_U32 if n_queries == 0 else np.arange(n_queries, dtype=np.uint32)
            t_arr = q_arr
        elif q_arr is None:
            assert t_arr is not None
            q_arr = Types.EMPTY_U32 if len(t_arr) == 0 else np.arange(len(t_arr), dtype=np.uint32)
        elif t_arr is None:
            t_arr = Types.EMPTY_U32 if len(q_arr) == 0 else np.arange(len(q_arr), dtype=np.uint32)
        elif len(q_arr) != len(t_arr):
            raise ValueError("query_indices and target_indices must have equal length.")
        if len(q_arr) > 0 and (n_queries <= 0 or int(np.max(q_arr)) >= n_queries):
            raise ValueError(f"query_indices out of bounds for n_queries={n_queries}.")
        if len(t_arr) > 0 and (n_targets <= 0 or int(np.max(t_arr)) >= n_targets):
            raise ValueError(f"target_indices out of bounds for n_targets={n_targets}.")
        return q_arr, t_arr

    @classmethod
    def unannotated(cls, n: int) -> Self:
        r"""Construct `n` zero-operation (`*`) CIGAR records with zero `ops` buffer allocation."""
        if n <= 0:
            return cls.empty()
        return cls(
            ops=Types.EMPTY_U32,
            offsets=np.zeros(int(n), dtype=np.int32),
            lengths=np.zeros(int(n), dtype=np.int32),
        )

    # Parallel Rust Parsing & Formatting -------------------------------------------------------------------------------
    @classmethod
    def from_bytes_spans(cls, buf: Types.UInt8Array, starts: Types.Int32Array, ends: Types.Int32Array) -> Self:
        r"""Parse `len(starts)` ASCII CIGAR slices `buf[starts[i]:ends[i]]` into a `Cigars` batch in parallel."""
        if len(starts) != len(ends):
            raise ValueError(f"starts ({len(starts)}) and ends ({len(ends)}) must have equal length.")
        if len(starts) == 0:
            return cls.empty()
        ok, ops, offsets, lengths = NativeAlign.cigar_parse_spans(buf, starts, ends)
        if not ok:
            raise ValueError("Malformed CIGAR string encountered in byte buffer.")
        return cls(ops=ops, offsets=offsets, lengths=lengths)

    @classmethod
    def parse(cls, strings: Sequence[bytes | str] | Types.BytesArray) -> Self:
        r"""Parse a sequence or byte array of ASCII CIGAR strings (`b"120M"`, `b"10=1X5="`, `b"*"`, `b"0M"`)."""
        n = len(strings)
        if n == 0:
            return cls.empty()
        raw_parts = [(s.encode("ascii") if isinstance(s, str) else bytes(s)) for s in strings]
        lens = np.fromiter((len(p) for p in raw_parts), dtype=np.int32, count=n)
        starts = cls.lengths_to_offsets(lens)
        ends = starts + lens
        joined = b"".join(raw_parts)
        buf = np.frombuffer(joined, dtype=np.uint8) if joined else Types.EMPTY_U8
        return cls.from_bytes_spans(buf, starts, ends)

    @classmethod
    def from_exact_matches(cls, match_lengths: Types.Int32Array | Sequence[int]) -> Self:
        r"""Build single-op `LM` CIGARs from `match_lengths` (negative lengths encode unspecified `*`)."""
        arr = np.ascontiguousarray(match_lengths, dtype=np.int32).ravel()
        if len(arr) == 0:
            return cls.empty()
        has_op = arr >= 0
        counts = has_op.astype(np.int32)
        offsets = cls.lengths_to_offsets(counts)
        valid_lens = arr[has_op]
        if len(valid_lens) > 0 and int(np.max(valid_lens)) > CigarStep.LENGTH.max_val:
            raise ValueError(f"Match length exceeds 28-bit CIGAR limit ({CigarStep.LENGTH.max_val}).")
        ops = CigarStep.LENGTH.pack_array(valid_lens.astype(np.uint32)) | np.uint32(CigarStep.OP.encode(CigarOp.M))
        return cls(ops=ops, offsets=offsets, lengths=counts)

    def format_bytes(self) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        r"""Format all CIGARs in parallel into `(flat_u8_bytes, byte_offsets, byte_lengths)`."""
        if len(self) == 0:
            return Types.EMPTY_U8, Types.EMPTY_I32, Types.EMPTY_I32
        return NativeAlign.cigar_format_bytes(self.ops, self.offsets, self.lengths)

    def to_bytes_list(self) -> list[bytes]:
        r"""Materialize formatted ASCII CIGAR `bytes` strings for every record in `self`."""
        buf, offs, lens = self.format_bytes()
        mv = buf.data
        return [bytes(mv[int(o) : int(o) + int(ln)]) for o, ln in zip(offs, lens, strict=False)]

    # Vectorized Coordinate & Overlap Queries ---------------------------------------------------------------------------
    @property
    def query_lengths(self) -> Types.Int32Array:
        r"""1D `int32` array of query bases consumed (`M, I, S, =, X`) per CIGAR."""
        return NativeAlign.cigar_span_lengths(self.ops, self.offsets, self.lengths)[0]

    @property
    def target_lengths(self) -> Types.Int32Array:
        r"""1D `int32` array of target/reference bases consumed (`M, D, N, =, X`) per CIGAR."""
        return NativeAlign.cigar_span_lengths(self.ops, self.offsets, self.lengths)[1]

    @property
    def alignment_lengths(self) -> Types.Int32Array:
        r"""1D `int32` array of aligned column counts (`M, I, D, =, X`) per CIGAR."""
        return NativeAlign.cigar_span_lengths(self.ops, self.offsets, self.lengths)[2]

    @property
    def exact_overlap_lengths(self) -> Types.Int32Array:
        r"""1D `int32` array giving `L` when the CIGAR is a single `LM` or `L=` op (`0` for `0M`), or `-1` otherwise."""
        return NativeAlign.cigar_span_lengths(self.ops, self.offsets, self.lengths)[3]

    def reverse(self, *, swap_indels: bool = True) -> Self:
        r"""Reverse CIGAR operation order per record, optionally swapping `I <-> D` for bidirected twin edges."""
        if len(self) == 0:
            return self
        rev_ops, out_offs = NativeAlign.cigar_reverse(self.ops, self.offsets, self.lengths, bool(swap_indels))
        return type(self)(ops=rev_ops, offsets=out_offs, lengths=self.lengths.copy())

    # Vectorized Operation Counts, RLE Coalescing & Soft-Clipping -------------------------------------------------------
    @property
    def op_counts(self) -> Types.Int32Array[int, int]:
        r"""2D `(len(self), 9)` `int32` matrix of total residue counts per [`CigarOp`][baclib.seq.align.cigar.CigarOp]."""
        if len(self) == 0:
            return np.empty((0, 9), dtype=np.int32)
        return NativeAlign.cigar_op_stats(self.ops, self.offsets, self.lengths)[0]

    @property
    def gap_opens(self) -> Types.Int32Array:
        r"""1D `int32` array of indel run counts (`I` + `D` operations) per CIGAR."""
        if len(self) == 0:
            return Types.EMPTY_I32
        return NativeAlign.cigar_op_stats(self.ops, self.offsets, self.lengths)[1]

    @property
    def matches(self) -> Types.Int32Array:
        r"""1D `int32` array of exact sequence match (`=`, `CigarOp.EQ`) base counts per CIGAR."""
        return self.op_counts[:, int(CigarOp.EQ)].copy()

    @property
    def mismatches(self) -> Types.Int32Array:
        r"""1D `int32` array of sequence substitution (`X`, `CigarOp.X`) base counts per CIGAR."""
        return self.op_counts[:, int(CigarOp.X)].copy()

    @property
    def insertions(self) -> Types.Int32Array:
        r"""1D `int32` array of query insertion (`I`, `CigarOp.I`) base counts per CIGAR."""
        return self.op_counts[:, int(CigarOp.I)].copy()

    @property
    def deletions(self) -> Types.Int32Array:
        r"""1D `int32` array of target deletion (`D`, `CigarOp.D`) base counts per CIGAR."""
        return self.op_counts[:, int(CigarOp.D)].copy()

    @property
    def gaps(self) -> Types.Int32Array:
        r"""1D `int32` array of total indel (`I` + `D`) base counts per CIGAR."""
        c = self.op_counts
        return c[:, int(CigarOp.I)] + c[:, int(CigarOp.D)]

    def coalesce(self) -> Self:
        r"""Merge adjacent identical [`CigarOp`][baclib.seq.align.cigar.CigarOp] runs per record."""
        if len(self) == 0:
            return self
        ops, offs, lens = NativeAlign.cigar_normalize(self.ops, self.offsets, self.lengths, False, False)
        return type(self)(ops=ops, offsets=offs, lengths=lens)

    def collapse_matches(self) -> Self:
        r"""Collapse extended `=` / `X` operations into classic `M` (`CigarOp.M`) and coalesce adjacent runs."""
        if len(self) == 0:
            return self
        ops, offs, lens = NativeAlign.cigar_normalize(self.ops, self.offsets, self.lengths, True, False)
        return type(self)(ops=ops, offsets=offs, lengths=lens)

    def strip_clips(self) -> Self:
        r"""Remove soft (`S`) and hard (`H`) clipping operations and coalesce any newly adjacent runs."""
        if len(self) == 0:
            return self
        ops, offs, lens = NativeAlign.cigar_normalize(self.ops, self.offsets, self.lengths, False, True)
        return type(self)(ops=ops, offsets=offs, lengths=lens)

    def left_normalize(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        query_intervals: Intervals | None = None,
        target_intervals: Intervals | None = None,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> Self:
        r"""Roll `I` and `D` runs $5'$-ward across identical flanking bases in $O(L)$ per CIGAR."""
        n = len(self)
        if n == 0:
            return self
        q_idx, t_idx = self.validate_pairs(query_indices, target_indices, len(queries), len(targets), expected_len=n)
        def_st = int(Strand.FORWARD if alphabet.supports_canonical else Strand.UNSTRANDED)
        if query_intervals is None:
            qs = np.zeros(n, dtype=np.int32)
            qe = np.ascontiguousarray(queries.lengths[q_idx], dtype=np.int32)
            qst = np.full(n, def_st, dtype=np.int8)
        else:
            if len(query_intervals) != n:
                raise ValueError(f"query_intervals length ({len(query_intervals)}) must match len(self) ({n}).")
            qs, qe, qst = query_intervals.starts, query_intervals.ends, query_intervals.strands
        if target_intervals is None:
            ts = np.zeros(n, dtype=np.int32)
            te = np.ascontiguousarray(targets.lengths[t_idx], dtype=np.int32)
        else:
            if len(target_intervals) != n:
                raise ValueError(f"target_intervals length ({len(target_intervals)}) must match len(self) ({n}).")
            ts, te = target_intervals.starts, target_intervals.ends
        if np.any(qst < 0) and not alphabet.supports_canonical:
            raise ValueError(
                f"Reverse-strand CIGAR left_normalize requires a complement-capable alphabet, got {alphabet}."
            )
        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Alphabet.DNA.complement_lut
        ops, offs, lens = NativeAlign.cigar_left_normalize(
            queries, targets, self.ops, self.offsets, self.lengths, q_idx, t_idx, qs, qe, qst, ts, te, comp_lut
        )
        return type(self)(ops=ops, offsets=offs, lengths=lens)

    def with_soft_clips(
        self,
        q_starts: Types.Int32Array | Sequence[int],
        q_ends: Types.Int32Array | Sequence[int],
        query_lengths: Types.Int32Array | Sequence[int],
    ) -> Self:
        r"""Prepend `{q_start}S` and append `{query_length - q_end}S` soft-clipping steps onto non-empty CIGARs."""
        n = len(self)
        qs = np.ascontiguousarray(q_starts, dtype=np.int32).ravel()
        qe = np.ascontiguousarray(q_ends, dtype=np.int32).ravel()
        ql = np.ascontiguousarray(query_lengths, dtype=np.int32).ravel()
        if len(qs) != n or len(qe) != n or len(ql) != n:
            raise ValueError("q_starts, q_ends, and query_lengths must all match len(self).")
        if n == 0:
            return self
        ops, offs, lens = NativeAlign.cigar_with_soft_clips(self.ops, self.offsets, self.lengths, qs, qe, ql)
        return type(self)(ops=ops, offsets=offs, lengths=lens)
