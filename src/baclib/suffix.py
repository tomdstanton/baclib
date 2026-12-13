r"""Generalized Enhanced Suffix Array (`SuffixArray`), `RepeatIntervals`, and `ExactMatches` over `uint8` and `uint32` tapes."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal, Self

import numpy as np

from baclib.interval import Intervals, Strand
from baclib.native.loader import Native
from baclib.native.suffix import NativeSuffix
from baclib.struct import Batch, Column, RaggedBatch, Struct, View
from baclib.types import Types


class RepeatMode(IntEnum):
    r"""LCP-interval repeat filtering mode for [`SuffixArray.repeats`][baclib.suffix.SuffixArray.repeats]."""

    SUPERMAXIMAL = 0
    MAXIMAL = 1
    ALL = 2


class ExactMatch(View["ExactMatches"]):
    r"""Immutable zero-copy cursor over a single exact match in [`ExactMatches`][baclib.suffix.ExactMatches]."""

    __slots__ = ()
    _batch: ExactMatches
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    q_start: Column[int] = Column("q_starts", int)
    t_start: Column[int] = Column("t_starts", int)
    length: Column[int] = Column("lengths", int)
    strand: Column[Strand] = Column("strands", Strand)

    def __init__(
        self,
        query_index: int,
        target_index: int,
        q_start: int,
        t_start: int,
        length: int,
        strand: Strand | int = Strand.FORWARD,
    ) -> None:
        self._bind_row(
            query_index=int(query_index),
            target_index=int(target_index),
            q_start=int(q_start),
            t_start=int(t_start),
            length=int(length),
            strand=int(strand),
        )

    @property
    def q_end(self) -> int:
        return int(self._batch.q_starts[self._index] + self._batch.lengths[self._index])

    @property
    def t_end(self) -> int:
        return int(self._batch.t_starts[self._index] + self._batch.lengths[self._index])

    def __len__(self) -> int:
        return int(self._batch.lengths[self._index])


@dataclass(frozen=True, slots=True)
class ExactMatches(Batch[ExactMatch]):
    r"""Structure-of-Arrays (SoA) batch of exact substring/subsequence matches, MEMs, or MUMs."""

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    q_starts: Types.Int32Array
    t_starts: Types.Int32Array
    lengths: Types.Int32Array
    strands: Types.Int8Array = field(default_factory=lambda: Types.EMPTY_I8)

    def __post_init__(self) -> None:
        n = len(self.query_indices)
        if n > 0 and len(self.strands) == 0:
            object.__setattr__(self, "strands", np.ones(n, dtype=np.int8))
        self._freeze_arrays()

    @property
    def q_ends(self) -> Types.Int32Array:
        return self.q_starts + self.lengths

    @property
    def t_ends(self) -> Types.Int32Array:
        return self.t_starts + self.lengths

    @property
    def query_intervals(self) -> Intervals:
        return Intervals(self.q_starts, self.q_ends, np.ones(len(self), dtype=np.int8))

    @property
    def target_intervals(self) -> Intervals:
        return Intervals(self.t_starts, self.t_ends, self.strands)


class RepeatInterval(View["RepeatIntervals"]):
    r"""Immutable zero-copy cursor over a single virtual suffix-tree LCP-interval in [`RepeatIntervals`][baclib.suffix.RepeatIntervals]."""

    __slots__ = ()
    _batch: RepeatIntervals
    sa_start: Column[int] = Column("sa_starts", int)
    sa_length: Column[int] = Column("sa_lengths", int)
    depth: Column[int] = Column("depths", int)
    doc_count: Column[int] = Column("doc_counts", int)

    def __init__(self, sa_start: int, sa_length: int, depth: int, doc_count: int = 1) -> None:
        self._bind_row(
            sa_start=int(sa_start),
            sa_length=int(sa_length),
            depth=int(depth),
            doc_count=int(doc_count),
        )

    @property
    def sa_end(self) -> int:
        return int(self._batch.sa_starts[self._index] + self._batch.sa_lengths[self._index])

    def __len__(self) -> int:
        return int(self._batch.depths[self._index])


@dataclass(frozen=True, slots=True)
class RepeatIntervals(Batch[RepeatInterval]):
    r"""Structure-of-Arrays (SoA) batch of LCP-intervals `[sa_start, sa_start + sa_length)` at repeat length `depths`."""

    sa_starts: Types.Int32Array
    sa_lengths: Types.Int32Array
    depths: Types.Int32Array
    doc_counts: Types.Int32Array

    def occurrences(self, index: SuffixArray) -> ExactMatches:
        r"""Materialize all occurrences of each repeat interval as [`ExactMatches`][baclib.suffix.ExactMatches] (`query_indices == repeat_id`)."""
        if len(self) == 0 or len(index) == 0:
            return ExactMatches.empty()
        qi, ti, qs, ts, ln, st = NativeSuffix.expand_repeats(
            index.sa,
            index.doc_offsets,
            index.n_docs,
            index_both_strands=index.both_strands,
            sa_starts=self.sa_starts,
            sa_lengths=self.sa_lengths,
            depths=self.depths,
        )
        return ExactMatches(qi, ti, qs, ts, ln, st)


@dataclass(frozen=True, slots=True)
class SuffixArray(Struct):
    r"""Generalized Induced-Sorting Enhanced Suffix Array (`GSA-IS` + boundary-clamped `LCP` + `BWT`) over `uint8` or `uint32` tapes."""

    tokens: Types.UInt8Array | Types.UInt32Array
    doc_offsets: Types.Int32Array
    sa: Types.Int32Array
    lcp: Types.Int32Array
    bwt: Types.UInt8Array | Types.UInt32Array
    n_docs: int = 1
    both_strands: bool = False
    zero_is_stopper: bool = True
    oriented_u32: bool = False
    char_lut: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    complement_lut: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)

    def __post_init__(self) -> None:
        for fn in ("tokens", "doc_offsets", "sa", "lcp", "bwt", "char_lut", "complement_lut"):
            arr = getattr(self, fn)
            if isinstance(arr, np.ndarray):
                arr.flags.writeable = False

    def __len__(self) -> int:
        return len(self.sa)

    @property
    def is_u8(self) -> bool:
        return self.tokens.dtype == np.uint8

    @staticmethod
    def _resolve_repeat_mode(mode: RepeatMode | Literal["supermaximal", "maximal", "all"]) -> RepeatMode:
        match mode:
            case RepeatMode():
                return mode
            case "supermaximal":
                return RepeatMode.SUPERMAXIMAL
            case "maximal":
                return RepeatMode.MAXIMAL
            case "all":
                return RepeatMode.ALL
            case _:
                raise ValueError(
                    f"Unsupported repeat mode: {mode!r}. Expected 'supermaximal', 'maximal', 'all', or RepeatMode."
                )

    @staticmethod
    def _pack_doc_bounds(
        total_len: int,
        offsets: Types.Int32Array | Sequence[int] | None,
        lengths: Types.Int32Array | Sequence[int] | None,
    ) -> tuple[Types.Int32Array, Types.Int32Array, bool]:
        if offsets is None and lengths is None:
            return np.array([0], dtype=np.int32), np.array([total_len], dtype=np.int32), True
        if lengths is None:
            offs_raw = np.ascontiguousarray(offsets, dtype=np.int32).ravel()
            if len(offs_raw) < 2 or int(offs_raw[0]) != 0 or int(offs_raw[-1]) != total_len:
                raise ValueError(f"Document offsets boundary table must start at 0 and end at {total_len}.")
            return offs_raw[:-1], np.diff(offs_raw).astype(np.int32), True
        lens_arr = np.ascontiguousarray(lengths, dtype=np.int32).ravel()
        offs_arr = (
            RaggedBatch.lengths_to_offsets(lens_arr)
            if offsets is None
            else np.ascontiguousarray(offsets, dtype=np.int32).ravel()
        )
        if len(offs_arr) != len(lens_arr):
            raise ValueError(f"offsets length ({len(offs_arr)}) must match lengths ({len(lens_arr)}).")
        expect_offs = RaggedBatch.lengths_to_offsets(lens_arr)
        is_packed = np.array_equal(offs_arr, expect_offs) and int(np.sum(lens_arr, dtype=np.int64)) == total_len
        return offs_arr, lens_arr, is_packed

    @classmethod
    def _coerce_u8_tape(
        cls,
        data: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        char_lut: Types.UInt8Array | None = None,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        if hasattr(data, "seqs") and hasattr(data, "offsets") and hasattr(data, "lengths"):
            raw_u8 = np.ascontiguousarray(data.seqs, dtype=np.uint8)
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u8), data.offsets, data.lengths)
        elif isinstance(data, (bytes, bytearray, memoryview)):
            raw_u8 = np.frombuffer(data, dtype=np.uint8).copy()
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u8), offsets, lengths)
        elif isinstance(data, np.ndarray) and data.dtype == np.uint8:
            raw_u8 = np.ascontiguousarray(data.ravel(), dtype=np.uint8)
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u8), offsets, lengths)
        elif isinstance(data, Sequence):
            parts = [
                bytes(item)
                if isinstance(item, (bytes, bytearray, memoryview))
                else np.asarray(item, dtype=np.uint8).tobytes()
                for item in data
            ]
            lens = np.fromiter((len(p) for p in parts), dtype=np.int32, count=len(parts))
            offs = RaggedBatch.lengths_to_offsets(lens)
            joined = bytearray().join(parts)
            raw_u8 = np.frombuffer(joined, dtype=np.uint8).copy() if len(joined) > 0 else Types.EMPTY_U8
            is_packed = True
        else:
            raise TypeError(f"Unsupported uint8 input type for SuffixArray: {type(data).__name__}.")

        if not is_packed:
            compact_offs = RaggedBatch.lengths_to_offsets(lens)
            tot = int(compact_offs[-1] + lens[-1]) if len(lens) > 0 else 0
            raw_u8 = Native.ragged_gather(raw_u8, offs, compact_offs, lens, np.arange(len(lens), dtype=np.int32), tot)
            offs = compact_offs
        if char_lut is not None and len(char_lut) == 256 and len(raw_u8) > 0:
            raw_u8 = char_lut[raw_u8]
        return raw_u8, offs, lens

    @classmethod
    def _coerce_u32_tape(
        cls,
        data: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
    ) -> tuple[Types.UInt32Array, Types.Int32Array, Types.Int32Array]:
        if isinstance(data, np.ndarray) and data.ndim == 1 and np.issubdtype(data.dtype, np.integer):
            if np.issubdtype(data.dtype, np.signedinteger) and len(data) > 0 and int(np.min(data)) < 0:
                raise ValueError("SuffixArray uint32 tokens must be non-negative.")
            raw_u32 = np.ascontiguousarray(data, dtype=np.uint32)
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u32), offsets, lengths)
        elif isinstance(data, Sequence) and (len(data) == 0 or isinstance(data[0], (Sequence, np.ndarray))):
            arrs = [np.ascontiguousarray(item, dtype=np.uint32).ravel() for item in data]
            lens = np.fromiter((len(a) for a in arrs), dtype=np.int32, count=len(arrs))
            offs = RaggedBatch.lengths_to_offsets(lens)
            raw_u32 = np.concatenate(arrs) if arrs else Types.EMPTY_U32
            is_packed = True
        else:
            arr1 = np.ascontiguousarray(data, dtype=np.uint32).ravel()
            raw_u32 = arr1
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u32), offsets, lengths)

        if not is_packed:
            compact_offs = RaggedBatch.lengths_to_offsets(lens)
            tot = int(compact_offs[-1] + lens[-1]) if len(lens) > 0 else 0
            raw_u32 = Native.ragged_gather(raw_u32, offs, compact_offs, lens, np.arange(len(lens), dtype=np.int32), tot)
            offs = compact_offs
        return raw_u32, offs, lens

    @staticmethod
    def _reverse_packed_docs[D: np.generic](
        tape: Types.Array[D],
        offs: Types.Int32Array,
        lens: Types.Int32Array,
    ) -> Types.Array[D]:
        if len(lens) <= 1:
            return tape[::-1]
        doc_ids = RaggedBatch.expand_offsets_u32(offs, lens)
        mirror = (2 * offs.astype(np.int64) + lens.astype(np.int64) - 1)[doc_ids] - np.arange(len(tape), dtype=np.int64)
        return tape[mirror]

    @staticmethod
    def encode_oriented_u32(
        ids: Types.UInt32Array | Types.Int32Array | Sequence[int],
        strands: Types.Int8Array | Sequence[int],
        *,
        zero_is_stopper: bool = True,
    ) -> Types.UInt32Array:
        r"""Pack `(ids, strands)` into involution-ready `uint32` tokens (`token ^ 1` complements strand; `0` stays stopper)."""
        id_arr = np.ascontiguousarray(ids, dtype=np.int64).ravel()
        st_arr = np.ascontiguousarray(strands, dtype=np.int8).ravel()
        if len(id_arr) != len(st_arr):
            raise ValueError(f"ids length ({len(id_arr)}) must match strands ({len(st_arr)}).")
        if len(id_arr) > 0 and int(np.min(id_arr)) < 0:
            raise ValueError("Oriented token IDs must be non-negative.")
        is_rev = (st_arr < 0).astype(np.uint32)
        if zero_is_stopper:
            u = id_arr.astype(np.uint32)
            return np.where(u == np.uint32(0), np.uint32(0), (u << np.uint32(1)) | is_rev)
        return ((id_arr.astype(np.uint32) + np.uint32(1)) << np.uint32(1)) | is_rev

    @classmethod
    def from_u8(
        cls,
        tokens: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        zero_is_stopper: bool = True,
        both_strands: bool = False,
        char_lut: Types.UInt8Array | None = None,
        complement_lut: Types.UInt8Array | None = None,
    ) -> Self:
        r"""Construct a Generalized Enhanced Suffix Array over `uint8` byte sequence(s)."""
        c_lut = Types.EMPTY_U8 if char_lut is None else np.ascontiguousarray(char_lut, dtype=np.uint8).ravel()
        rc_lut = (
            Types.EMPTY_U8 if complement_lut is None else np.array(complement_lut, dtype=np.uint8, copy=True).ravel()
        )
        if len(c_lut) not in (0, 256):
            raise ValueError(f"char_lut must be empty or length 256, got {len(c_lut)}.")
        if len(rc_lut) not in (0, 256):
            raise ValueError(f"complement_lut must be empty or length 256, got {len(rc_lut)}.")
        if len(rc_lut) == 256 and zero_is_stopper:
            rc_lut[0] = np.uint8(0)
        if both_strands and len(rc_lut) != 256:
            raise ValueError("both_strands=True on uint8 SuffixArray requires a 256-entry complement_lut.")

        fwd_u8, offs, lens = cls._coerce_u8_tape(
            tokens, offsets, lengths, char_lut=c_lut if len(c_lut) == 256 else None
        )
        n_docs = len(lens)
        if n_docs == 0 or len(fwd_u8) == 0:
            doc_offs = np.zeros((2 * n_docs if both_strands else n_docs) + 1, dtype=np.int32)
            return cls(
                Types.EMPTY_U8,
                doc_offs,
                Types.EMPTY_I32,
                Types.EMPTY_I32,
                Types.EMPTY_U8,
                n_docs=n_docs,
                both_strands=bool(both_strands),
                zero_is_stopper=bool(zero_is_stopper),
                oriented_u32=False,
                char_lut=c_lut,
                complement_lut=rc_lut,
            )

        if both_strands:
            rc_u8 = rc_lut[cls._reverse_packed_docs(fwd_u8, offs, lens)]
            full_u8 = np.concatenate((fwd_u8, rc_u8))
            all_lens = np.concatenate((lens, lens))
        else:
            full_u8, all_lens = fwd_u8, lens

        doc_offs = np.zeros(len(all_lens) + 1, dtype=np.int32)
        np.cumsum(all_lens, out=doc_offs[1:])
        sa, lcp, bwt = NativeSuffix.build_u8(full_u8, doc_offs, zero_is_stopper=bool(zero_is_stopper))
        return cls(
            full_u8,
            doc_offs,
            sa,
            lcp,
            bwt,
            n_docs=n_docs,
            both_strands=bool(both_strands),
            zero_is_stopper=bool(zero_is_stopper),
            oriented_u32=False,
            char_lut=c_lut,
            complement_lut=rc_lut,
        )

    @classmethod
    def from_u32(
        cls,
        tokens: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        zero_is_stopper: bool = True,
        both_strands: bool = False,
        oriented_u32: bool = False,
    ) -> Self:
        r"""Construct a Generalized Enhanced Suffix Array over `uint32` integer token sequence(s)."""
        fwd_u32, offs, lens = cls._coerce_u32_tape(tokens, offsets, lengths)
        n_docs = len(lens)
        if n_docs == 0 or len(fwd_u32) == 0:
            doc_offs = np.zeros((2 * n_docs if both_strands else n_docs) + 1, dtype=np.int32)
            return cls(
                Types.EMPTY_U32,
                doc_offs,
                Types.EMPTY_I32,
                Types.EMPTY_I32,
                Types.EMPTY_U32,
                n_docs=n_docs,
                both_strands=bool(both_strands),
                zero_is_stopper=bool(zero_is_stopper),
                oriented_u32=bool(oriented_u32),
            )

        if both_strands:
            rev_u32 = cls._reverse_packed_docs(fwd_u32, offs, lens)
            if oriented_u32:
                rev_u32 = (
                    np.where(rev_u32 == np.uint32(0), np.uint32(0), rev_u32 ^ np.uint32(1))
                    if zero_is_stopper
                    else (rev_u32 ^ np.uint32(1))
                )
            full_u32 = np.concatenate((fwd_u32, rev_u32))
            all_lens = np.concatenate((lens, lens))
        else:
            full_u32, all_lens = fwd_u32, lens

        doc_offs = np.zeros(len(all_lens) + 1, dtype=np.int32)
        np.cumsum(all_lens, out=doc_offs[1:])
        sa, lcp, bwt = NativeSuffix.build_u32(full_u32, doc_offs, zero_is_stopper=bool(zero_is_stopper))
        return cls(
            full_u32,
            doc_offs,
            sa,
            lcp,
            bwt,
            n_docs=n_docs,
            both_strands=bool(both_strands),
            zero_is_stopper=bool(zero_is_stopper),
            oriented_u32=bool(oriented_u32),
        )

    @classmethod
    def from_oriented_u32(
        cls,
        ids: Types.UInt32Array | Types.Int32Array | Sequence[int],
        strands: Types.Int8Array | Sequence[int],
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        zero_is_stopper: bool = True,
        both_strands: bool = False,
    ) -> Self:
        r"""Construct a strand-involution-capable `uint32` `SuffixArray` from parallel `(ids, strands)` arrays."""
        toks = cls.encode_oriented_u32(ids, strands, zero_is_stopper=zero_is_stopper)
        return cls.from_u32(
            toks,
            offsets,
            lengths,
            zero_is_stopper=zero_is_stopper,
            both_strands=both_strands,
            oriented_u32=True,
        )

    def _prepare_queries(
        self,
        queries: Any,
        offsets: Types.Int32Array | Sequence[int] | None,
        lengths: Types.Int32Array | Sequence[int] | None,
        both_strands: bool,
    ) -> tuple[Types.UInt8Array | Types.UInt32Array, Types.Int32Array, Types.Int32Array, bool]:
        use_rc = bool(both_strands)
        if self.is_u8:
            if use_rc and not self.both_strands and len(self.complement_lut) != 256:
                raise ValueError("both_strands=True requires a SuffixArray with a 256-entry complement_lut.")
            lut = self.char_lut if len(self.char_lut) == 256 else None
            q_toks, q_offs, q_lens = self._coerce_u8_tape(queries, offsets, lengths, char_lut=lut)
            return q_toks, q_offs, q_lens, use_rc
        q_u32, q_offs, q_lens = self._coerce_u32_tape(queries, offsets, lengths)
        return q_u32, q_offs, q_lens, use_rc

    def count(
        self,
        queries: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        both_strands: bool = False,
    ) -> Types.UInt32Array:
        r"""Count exact occurrences of each query sequence in $O(m \log N)$ parallelized across queries."""
        q_toks, q_offs, q_lens, use_rc = self._prepare_queries(queries, offsets, lengths, both_strands)
        return NativeSuffix.count(
            self.tokens,
            self.doc_offsets,
            self.sa,
            zero_is_stopper=self.zero_is_stopper,
            index_both_strands=self.both_strands,
            oriented_u32=self.oriented_u32,
            q_tokens=q_toks,
            q_offsets=q_offs,
            q_lengths=q_lens,
            query_rc=use_rc,
            comp_lut=self.complement_lut,
        )

    def locate(
        self,
        queries: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        both_strands: bool = False,
        max_occurrences: int = 0,
    ) -> ExactMatches:
        r"""Locate exact canonical coordinates and strands for each query sequence."""
        q_toks, q_offs, q_lens, use_rc = self._prepare_queries(queries, offsets, lengths, both_strands)
        qi, ti, qs, ts, ln, st = NativeSuffix.locate(
            self.tokens,
            self.doc_offsets,
            self.n_docs,
            self.sa,
            zero_is_stopper=self.zero_is_stopper,
            index_both_strands=self.both_strands,
            oriented_u32=self.oriented_u32,
            q_tokens=q_toks,
            q_offsets=q_offs,
            q_lengths=q_lens,
            query_rc=use_rc,
            max_occurrences=max_occurrences,
            comp_lut=self.complement_lut,
        )
        return ExactMatches(qi, ti, qs, ts, ln, st)

    def repeats(
        self,
        *,
        min_length: int = 2,
        min_occurrences: int = 2,
        min_docs: int = 1,
        mode: RepeatMode | Literal["supermaximal", "maximal", "all"] = "supermaximal",
    ) -> RepeatIntervals:
        r"""Discover exact repeats / conserved blocks in $O(N)$ via Abouelhoda bottom-up LCP-interval traversal."""
        if len(self) < 2:
            return RepeatIntervals.empty()
        mode_enum = self._resolve_repeat_mode(mode)
        s, ln, d, dc = NativeSuffix.repeats(
            self.sa,
            self.lcp,
            self.bwt,
            self.doc_offsets,
            self.n_docs,
            index_both_strands=self.both_strands,
            zero_is_stopper=self.zero_is_stopper,
            min_length=max(1, int(min_length)),
            min_occurrences=max(2, int(min_occurrences)),
            min_docs=max(1, int(min_docs)),
            mode=int(mode_enum),
        )
        return RepeatIntervals(s, ln, d, dc)

    def _run_matches(
        self,
        queries: Any | None,
        offsets: Types.Int32Array | Sequence[int] | None,
        lengths: Types.Int32Array | Sequence[int] | None,
        *,
        is_mums: bool,
        min_length: int,
        max_occurrences: int,
        both_strands: bool,
        cross_doc_only: bool,
    ) -> ExactMatches:
        if len(self) == 0:
            return ExactMatches.empty()
        is_self = queries is None
        fwd_offs = self.doc_offsets[: self.n_docs]
        fwd_lens = np.diff(self.doc_offsets[: self.n_docs + 1]).astype(np.int32)
        fwd_end = int(self.doc_offsets[self.n_docs])

        if is_self:
            use_rc = bool(both_strands)
            if self.is_u8 and use_rc and not self.both_strands and len(self.complement_lut) != 256:
                raise ValueError("both_strands=True requires a SuffixArray with a 256-entry complement_lut.")
            q_toks, q_offs, q_lens = self.tokens[:fwd_end], fwd_offs, fwd_lens
        else:
            q_toks, q_offs, q_lens, use_rc = self._prepare_queries(queries, offsets, lengths, both_strands)

        qi, ti, qs, ts, ln, st = NativeSuffix.matches(
            self.tokens,
            self.doc_offsets,
            self.n_docs,
            self.sa,
            self.lcp,
            self.bwt,
            zero_is_stopper=self.zero_is_stopper,
            index_both_strands=self.both_strands,
            oriented_u32=self.oriented_u32,
            q_tokens=q_toks,
            q_offsets=q_offs,
            q_lengths=q_lens,
            is_self=is_self and not (is_mums and use_rc and not self.both_strands),
            is_mums=is_mums,
            min_length=min_length,
            max_occurrences=max_occurrences,
            query_rc=use_rc,
            cross_doc_only=cross_doc_only,
            comp_lut=self.complement_lut,
        )
        matches = ExactMatches(qi, ti, qs, ts, ln, st)
        if is_mums and is_self and use_rc and not self.both_strands and len(matches) > 0:
            keep = (matches.query_indices < matches.target_indices) | (
                (matches.query_indices == matches.target_indices)
                & (
                    (matches.q_starts < matches.t_starts)
                    | ((matches.q_starts == matches.t_starts) & (matches.strands < 0))
                )
            )
            return matches[keep]
        return matches

    def mems(
        self,
        queries: Any | None = None,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        min_length: int = 20,
        max_occurrences: int = 0,
        both_strands: bool = False,
        cross_doc_only: bool = False,
    ) -> ExactMatches:
        r"""Discover Maximal Exact Matches (`MEM`s) of length `>= min_length` across or against `queries`."""
        return self._run_matches(
            queries,
            offsets,
            lengths,
            is_mums=False,
            min_length=min_length,
            max_occurrences=max_occurrences,
            both_strands=both_strands,
            cross_doc_only=cross_doc_only,
        )

    def mums(
        self,
        queries: Any | None = None,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        min_length: int = 20,
        both_strands: bool = False,
        cross_doc_only: bool = True,
    ) -> ExactMatches:
        r"""Discover Maximal Unique Matches (`MUM`s) of length `>= min_length` (`MUMmer`-style)."""
        return self._run_matches(
            queries,
            offsets,
            lengths,
            is_mums=True,
            min_length=min_length,
            max_occurrences=0,
            both_strands=both_strands,
            cross_doc_only=cross_doc_only,
        )
