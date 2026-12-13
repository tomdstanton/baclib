r"""Multi-alignment `mpileup` columns (`Pileup`, `Pileups`) and canonical left-normalized `Indel` / `Indels` containers."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

import numpy as np

from baclib.arrow import Arrow
from baclib.interval import Intervals
from baclib.native.loader import Native
from baclib.native.variants import NativeVariants
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Reads, Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


# Indel Containers -----------------------------------------------------------------------------------------------------
class Indel(View["Indels"]):
    r"""Immutable zero-copy cursor for a deduplicated, left-normalized pileup indel allele."""

    __slots__ = ()
    _batch: Indels
    target_index: Column[int] = Column("target_indices", int)
    pos: Column[int] = Column("positions", int)
    ref_length: Column[int] = Column("ref_lengths", int)
    count_fwd: Column[int] = Column("counts_fwd", int)
    count_rev: Column[int] = Column("counts_rev", int)
    qual_sum: Column[int] = Column("qual_sums", int)

    def __init__(
        self,
        target_index: int,
        pos: int,
        ref_length: int,
        alt_allele: Types.UInt8Array | bytes,
        count_fwd: int = 0,
        count_rev: int = 0,
        qual_sum: int = 0,
    ) -> None:
        alt_arr = (
            np.frombuffer(alt_allele, dtype=np.uint8).copy()
            if isinstance(alt_allele, (bytes, bytearray, memoryview))
            else np.ascontiguousarray(alt_allele, dtype=np.uint8).ravel()
        )
        self._bind_row(
            target_indices=target_index,
            positions=pos,
            ref_lengths=ref_length,
            alt_bytes=alt_arr,
            offsets=0,
            lengths=len(alt_arr),
            counts_fwd=count_fwd,
            counts_rev=count_rev,
            qual_sums=qual_sum,
        )

    @property
    def alt_allele(self) -> Types.UInt8Array:
        r"""Zero-copy `uint8` inserted nucleotide/residue sequence (`len == 0` for pure deletions)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.alt_bytes[off : off + int(self._batch.lengths[self._index])]


@dataclass(frozen=True, slots=True)
class Indels(RaggedBatch[Indel]):
    r"""Ragged Structure-of-Arrays (SoA) batch of parsimony left-aligned indel alleles across targets."""

    _ragged_fields: ClassVar[tuple[str, ...]] = ("alt_bytes",)

    target_indices: Types.UInt32Array
    positions: Types.Int32Array
    ref_lengths: Types.Int32Array
    alt_bytes: Types.UInt8Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    counts_fwd: Types.UInt32Array
    counts_rev: Types.UInt32Array
    qual_sums: Types.UInt32Array

    @property
    def counts(self) -> Types.UInt32Array:
        r"""1D `uint32` array of total fragment support (`counts_fwd + counts_rev`) per indel."""
        return self.counts_fwd + self.counts_rev

    @property
    def is_insertion(self) -> Types.BoolArray:
        r"""1D boolean mask indicating pure insertions (`ref_lengths == 0` and `lengths > 0`)."""
        return (self.ref_lengths == 0) & (self.lengths > 0)

    @property
    def is_deletion(self) -> Types.BoolArray:
        r"""1D boolean mask indicating pure deletions (`ref_lengths > 0` and `lengths == 0`)."""
        return (self.ref_lengths > 0) & (self.lengths == 0)


# Pileup Containers ----------------------------------------------------------------------------------------------------
class Pileup(View["Pileups"]):
    r"""Immutable zero-copy cursor for a single target sequence's dense `mpileup` columns and `Indels`."""

    __slots__ = ()
    _batch: Pileups

    def __init__(
        self,
        counts_fwd: Types.UInt32Array[int, int],
        counts_rev: Types.UInt32Array[int, int],
        qual_sums: Types.UInt32Array[int, int] | None = None,
        del_fwd: Types.UInt32Array | None = None,
        del_rev: Types.UInt32Array | None = None,
        span_depths: Types.UInt32Array | None = None,
        indels: Indels | None = None,
    ) -> None:
        cf = np.ascontiguousarray(counts_fwd, dtype=np.uint32)
        cr = np.ascontiguousarray(counts_rev, dtype=np.uint32)
        n_pos, n_syms = cf.shape
        qs = (
            np.zeros((n_pos, n_syms), dtype=np.uint32)
            if qual_sums is None
            else np.ascontiguousarray(qual_sums, dtype=np.uint32)
        )
        df = np.zeros(n_pos, dtype=np.uint32) if del_fwd is None else np.ascontiguousarray(del_fwd, dtype=np.uint32)
        dr = np.zeros(n_pos, dtype=np.uint32) if del_rev is None else np.ascontiguousarray(del_rev, dtype=np.uint32)
        sd = (
            np.ascontiguousarray(cf.sum(axis=1) + cr.sum(axis=1) + df + dr, dtype=np.uint32)
            if span_depths is None
            else np.ascontiguousarray(span_depths, dtype=np.uint32)
        )
        self._bind_batch(
            Pileups(
                counts_fwd=cf,
                counts_rev=cr,
                qual_sums=qs,
                del_fwd=df,
                del_rev=dr,
                span_depths=sd,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([n_pos], dtype=np.int32),
                indels=Indels.empty() if indels is None else indels,
            ),
            0,
        )

    def __len__(self) -> int:
        r"""Length of the target sequence in positions."""
        return int(self._batch.lengths[self._index])

    @property
    def counts_fwd(self) -> Types.UInt32Array[int, int]:
        r"""Zero-copy `(L, K)` `uint32` forward-strand symbol counts."""
        off = int(self._batch.offsets[self._index])
        return self._batch.counts_fwd[off : off + int(self._batch.lengths[self._index])]

    @property
    def counts_rev(self) -> Types.UInt32Array[int, int]:
        r"""Zero-copy `(L, K)` `uint32` reverse-strand symbol counts."""
        off = int(self._batch.offsets[self._index])
        return self._batch.counts_rev[off : off + int(self._batch.lengths[self._index])]

    @property
    def qual_sums(self) -> Types.UInt32Array[int, int]:
        r"""Zero-copy `(L, K)` `uint32` Phred quality sums."""
        off = int(self._batch.offsets[self._index])
        return self._batch.qual_sums[off : off + int(self._batch.lengths[self._index])]

    @property
    def del_fwd(self) -> Types.UInt32Array:
        r"""Zero-copy `(L,)` `uint32` forward-strand spanning deletion counts."""
        off = int(self._batch.offsets[self._index])
        return self._batch.del_fwd[off : off + int(self._batch.lengths[self._index])]

    @property
    def del_rev(self) -> Types.UInt32Array:
        r"""Zero-copy `(L,)` `uint32` reverse-strand spanning deletion counts."""
        off = int(self._batch.offsets[self._index])
        return self._batch.del_rev[off : off + int(self._batch.lengths[self._index])]

    @property
    def span_depths(self) -> Types.UInt32Array:
        r"""Zero-copy `(L,)` `uint32` fragment spanning depths."""
        off = int(self._batch.offsets[self._index])
        return self._batch.span_depths[off : off + int(self._batch.lengths[self._index])]


@dataclass(frozen=True, slots=True)
class Pileups(RaggedBatch[Pileup]):
    r"""Alphabet-general dense column SoA `mpileup` container paired with left-normalized [`Indels`][baclib.seq.align.pileup.Indels]."""

    _ragged_fields: ClassVar[tuple[str, ...]] = (
        "counts_fwd",
        "counts_rev",
        "qual_sums",
        "del_fwd",
        "del_rev",
        "span_depths",
    )

    counts_fwd: Types.UInt32Array[int, int]
    counts_rev: Types.UInt32Array[int, int]
    qual_sums: Types.UInt32Array[int, int]
    del_fwd: Types.UInt32Array
    del_rev: Types.UInt32Array
    span_depths: Types.UInt32Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array
    indels: Indels = field(default_factory=Indels.empty)

    @classmethod
    def empty(cls, n_syms: int = 4) -> Self:
        r"""Construct an empty `Pileups` container for an alphabet of width `n_syms`."""
        k = max(int(n_syms), 1)
        z2_u32 = np.empty((0, k), dtype=np.uint32)
        z1_u32 = np.empty(0, dtype=np.uint32)
        z1_i32 = np.empty(0, dtype=np.int32)
        return cls(
            counts_fwd=z2_u32,
            counts_rev=z2_u32.copy(),
            qual_sums=z2_u32.copy(),
            del_fwd=z1_u32,
            del_rev=z1_u32.copy(),
            span_depths=z1_u32.copy(),
            offsets=z1_i32,
            lengths=z1_i32.copy(),
            indels=Indels.empty(),
        )

    def _slice_indels_contig(self, start: int, stop: int) -> Indels:
        if len(self.indels) == 0 or stop <= start:
            return Indels.empty()
        t_arr = self.indels.target_indices
        lo = int(np.searchsorted(t_arr, np.uint32(start), side="left"))
        hi = int(np.searchsorted(t_arr, np.uint32(stop - 1), side="right"))
        if hi <= lo:
            return Indels.empty()
        sub = self.indels[lo:hi]
        return sub if start == 0 else sub.replace(target_indices=sub.target_indices - np.uint32(start))

    def _slice_indels_gather(self, indices: Types.Int32Array) -> Indels:
        if len(self.indels) == 0 or len(indices) == 0:
            return Indels.empty()
        t_arr = self.indels.target_indices
        idx_u32 = indices.astype(np.uint32, copy=False)
        lo = np.searchsorted(t_arr, idx_u32, side="left")
        hi = np.searchsorted(t_arr, idx_u32, side="right")
        cnts = (hi - lo).astype(np.intp)
        tot = int(np.sum(cnts))
        if tot == 0:
            return Indels.empty()
        nz = cnts > 0
        starts_nz = lo[nz]
        cnts_nz = cnts[nz]
        cum = np.cumsum(cnts_nz)
        flat_i = np.arange(tot, dtype=np.intp) - np.repeat(cum - cnts_nz, cnts_nz) + np.repeat(starts_nz, cnts_nz)
        new_t = np.repeat(np.arange(len(indices), dtype=np.uint32)[nz], cnts_nz)
        return self.indels[flat_i.astype(np.int32)].replace(target_indices=new_t)

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        n_syms = int(self.counts_fwd.shape[1]) if self.counts_fwd.ndim == 2 else 4
        if isinstance(item, slice) and item.step in (None, 1):
            start, stop, _ = item.indices(len(self))
            if stop <= start:
                return self.empty(n_syms)
            return type(self)(
                offsets=self.offsets[start:stop],
                lengths=self.lengths[start:stop],
                indels=self._slice_indels_contig(start, stop),
                **{f: getattr(self, f) for f in self._ragged_array_fields},
            )

        indices = self._normalize_indices(item)
        if len(indices) == 0:
            return self.empty(n_syms)
        new_lengths = self.lengths[indices].astype(np.int32, copy=False)
        new_offsets = self.lengths_to_offsets(new_lengths)
        total_len = int(new_offsets[-1] + new_lengths[-1])
        if total_len == 0:
            ragged_data = {
                f: np.empty((0, *getattr(self, f).shape[1:]), dtype=self._field_dtypes[f])
                for f in self._ragged_array_fields
            }
        else:
            ragged_data = {
                f: Native.ragged_gather(getattr(self, f), self.offsets, new_offsets, new_lengths, indices, total_len)
                for f in self._ragged_array_fields
            }
        return type(self)(
            offsets=new_offsets,
            lengths=new_lengths,
            indels=self._slice_indels_gather(indices),
            **ragged_data,
        )

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        batches_list = [b for b in batches if len(b) > 0]
        if not batches_list:
            return cls.empty()
        if len(batches_list) == 1:
            return batches_list[0]
        all_lengths = np.concatenate([b.lengths for b in batches_list]).astype(np.int32, copy=False)
        kwargs: dict[str, Any] = {"offsets": cls.lengths_to_offsets(all_lengths), "lengths": all_lengths}
        spans = [(int(b.offsets[0]), int(b.offsets[-1]) + int(b.lengths[-1])) for b in batches_list]
        for f in cls._ragged_array_fields:
            parts = [getattr(b, f)[s:e] for b, (s, e) in zip(batches_list, spans, strict=True) if e > s]
            kwargs[f] = (
                np.concatenate(parts, axis=0)
                if parts
                else np.empty((0, *getattr(batches_list[0], f).shape[1:]), dtype=cls._field_dtypes[f])
            )
        indel_parts: list[Indels] = []
        t_base = 0
        for b in batches_list:
            if len(b.indels) > 0:
                indel_parts.append(
                    b.indels
                    if t_base == 0
                    else b.indels.replace(target_indices=b.indels.target_indices + np.uint32(t_base))
                )
            t_base += len(b)
        kwargs["indels"] = Indels.concat(indel_parts) if indel_parts else Indels.empty()
        return cls(**kwargs)

    def _to_arrow_columns(self, prefix: str = "") -> dict[str, Any]:
        s, e = self.active_bounds
        norm_offs = (
            np.ascontiguousarray(self.offsets - s, dtype=np.int32) if len(self.offsets) > 0 and s != 0 else self.offsets
        )
        out: dict[str, Any] = {}
        for f in self._ragged_array_fields:
            out[f"{prefix}{f}"] = Arrow.Column(norm_offs, self.lengths, getattr(self, f)[s:e], binary=False)
        n_t = len(self)
        if n_t == 0 or len(self.indels) == 0:
            i_offs = np.zeros(n_t, dtype=np.int32)
            i_lens = np.zeros(n_t, dtype=np.int32)
        else:
            targets_u32 = np.arange(n_t, dtype=np.uint32)
            i_offs = np.searchsorted(self.indels.target_indices, targets_u32, side="left").astype(np.int32)
            i_ends = np.searchsorted(self.indels.target_indices, targets_u32, side="right").astype(np.int32)
            i_lens = i_ends - i_offs
        for ck, cv in self.indels._to_arrow_columns().items():
            out[f"{prefix}indels.{ck}"] = Arrow.Column(i_offs, i_lens, cv, binary=False)
        return out

    @classmethod
    def _from_arrow_columns(cls, cols: Mapping[str, Any], prefix: str = "") -> Self:
        kwargs: dict[str, Any] = {}
        offsets: Types.Int32Array | None = None
        lengths: Types.Int32Array | None = None
        for f in cls._ragged_array_fields:
            raw_col = cols[f"{prefix}{f}"]
            dt = cls._field_dtypes[f]
            if isinstance(raw_col, Arrow.Column):
                if offsets is None:
                    offsets, lengths = raw_col.offsets, raw_col.lengths
                kwargs[f] = Arrow.coerce_column(raw_col.values, dt)
            else:
                kwargs[f] = Arrow.coerce_column(raw_col, dt)
        sub_prefix = f"{prefix}indels."
        indel_cols: dict[str, Any] = {}
        for ck, cv in cols.items():
            if ck.startswith(sub_prefix):
                indel_cols[ck[len(sub_prefix) :]] = cv.values if isinstance(cv, Arrow.Column) else cv
        kwargs["indels"] = Indels._from_arrow_columns(indel_cols) if indel_cols else Indels.empty()
        if offsets is None or lengths is None:
            offsets, lengths = Types.EMPTY_I32, Types.EMPTY_I32
        kwargs["offsets"] = offsets
        kwargs["lengths"] = lengths
        return cls(**kwargs)

    @property
    def depths(self) -> Types.UInt32Array:
        r"""1D `(total_elements,)` `uint32` base-call depth (`counts_fwd.sum(1) + counts_rev.sum(1)`) across active positions."""
        s, e = self.active_bounds
        if s >= e:
            return Types.EMPTY_U32
        return np.add.reduce(self.counts_fwd[s:e], axis=1, dtype=np.uint32) + np.add.reduce(
            self.counts_rev[s:e], axis=1, dtype=np.uint32
        )

    @classmethod
    def from_alignments(
        cls,
        queries: Seqs[Any],
        targets: Seqs[Any],
        cigars: Cigars,
        query_intervals: Intervals,
        target_intervals: Intervals,
        *,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        pair_ids: Types.Int32Array | Sequence[int] | None = None,
        mapq: Types.UInt8Array | Sequence[int] | None = None,
        alphabet: Alphabet = Alphabet.DNA,
        min_mapq: int = 0,
        min_baseq: int = 13,
        min_pident: float = 0.0,
        edge_trim: int = 0,
        default_qual: int = 30,
    ) -> Self:
        r"""Accumulate exact `Pileups` across `targets` with paired-end overlap reconciliation and indel left-alignment."""
        n_t = len(targets)
        k = len(alphabet.symbols)
        if n_t == 0:
            return cls.empty(k)
        n_aln = len(cigars)
        q_idx, t_idx = SubstitutionMatrix.validate_pairs(
            query_indices, target_indices, len(queries), n_t, expected_len=n_aln
        )
        if n_aln > 0 and np.any(query_intervals.strands < 0) and not alphabet.supports_canonical:
            raise ValueError(f"Reverse-strand pileup requires a complement-capable alphabet, got {alphabet}.")
        p_arr: Types.Int32Array | None = None
        if pair_ids is not None:
            p_arr = np.ascontiguousarray(pair_ids, dtype=np.int32).ravel()
            if len(p_arr) != n_aln:
                raise ValueError("pair_ids length must match len(cigars).")
        m_arr: Types.UInt8Array | None = None
        if mapq is not None:
            m_arr = np.ascontiguousarray(mapq, dtype=np.uint8).ravel()
            if len(m_arr) != n_aln:
                raise ValueError("mapq length must match len(cigars).")
        quals = queries.quals if isinstance(queries, Reads) else None
        (
            counts_fwd,
            counts_rev,
            qual_sums,
            del_fwd,
            del_rev,
            span_depths,
            offsets,
            lengths,
            indel_target_indices,
            indel_positions,
            indel_ref_lengths,
            indel_alt_bytes,
            indel_offsets,
            indel_lengths,
            indel_counts_fwd,
            indel_counts_rev,
            indel_qual_sums,
        ) = NativeVariants.pileup_build(
            queries,
            quals,
            targets,
            cigars,
            q_idx,
            t_idx,
            query_intervals.starts,
            query_intervals.ends,
            query_intervals.strands,
            target_intervals.starts,
            target_intervals.ends,
            p_arr,
            m_arr,
            alphabet,
            min_mapq,
            min_baseq,
            min_pident,
            edge_trim,
            default_qual,
        )
        return cls(
            counts_fwd=counts_fwd,
            counts_rev=counts_rev,
            qual_sums=qual_sums,
            del_fwd=del_fwd,
            del_rev=del_rev,
            span_depths=span_depths,
            offsets=offsets,
            lengths=lengths,
            indels=Indels(
                target_indices=indel_target_indices,
                positions=indel_positions,
                ref_lengths=indel_ref_lengths,
                alt_bytes=indel_alt_bytes,
                offsets=indel_offsets,
                lengths=indel_lengths,
                counts_fwd=indel_counts_fwd,
                counts_rev=indel_counts_rev,
                qual_sums=indel_qual_sums,
            ),
        )

    def interval_stats(
        self,
        intervals: Intervals,
        *,
        seq_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        min_depth: int = 1,
        include_deletions: bool = False,
    ) -> tuple[Types.Float64Array, Types.Float64Array, Types.UInt32Array]:
        r"""Compute `(mean_depths, breadths, min_depths)` per interval via parallel scanning."""
        m = len(intervals)
        if m == 0:
            return Types.EMPTY_F64, Types.EMPTY_F64, Types.EMPTY_U32
        s_idx = (
            np.zeros(m, dtype=np.int32)
            if seq_indices is None
            else np.ascontiguousarray(seq_indices, dtype=np.int32).ravel()
        )
        if len(s_idx) != m:
            raise ValueError("seq_indices length must match len(intervals).")
        return NativeVariants.pileup_interval_stats(
            self.counts_fwd,
            self.counts_rev,
            self.del_fwd,
            self.del_rev,
            self.offsets,
            self.lengths,
            s_idx,
            intervals.starts,
            intervals.ends,
            min_depth,
            include_deletions,
        )

    def consensus(
        self,
        targets: Seqs,
        *,
        min_depth: int = 3,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> tuple[Seqs, Types.Float32Array]:
        r"""Spell quality-weighted majority-vote consensus `(Seqs, mean_depths)` from pileup columns."""
        n_t = len(self)
        if n_t != len(targets):
            raise ValueError(f"len(targets) ({len(targets)}) must match len(pileups) ({n_t}).")
        if n_t == 0:
            return Seqs.empty(), np.empty(0, dtype=np.float32)
        s, e = self.active_bounds
        if s >= e:
            return Seqs(targets.ids, targets.seqs, targets.offsets, targets.lengths), np.zeros(n_t, dtype=np.float32)

        cf = self.counts_fwd[s:e]
        cr = self.counts_rev[s:e]
        tot_sym = cf + cr
        col_depth = np.add.reduce(tot_sym, axis=1, dtype=np.uint32)
        qs = self.qual_sums[s:e]
        best_sym = np.argmax(qs.astype(np.uint64) * np.uint64(1024) + tot_sym.astype(np.uint64), axis=1)
        called_bytes = alphabet.symbols[best_sym]

        t_s, t_e = targets.active_bounds
        ref_slice = targets.seqs[t_s:t_e]
        out_seqs = np.where(col_depth >= np.uint32(max(1, int(min_depth))), called_bytes, ref_slice).astype(np.uint8)
        out_offs = self.lengths_to_offsets(self.lengths)
        mean_d = Native.ragged_reduce_f64(col_depth.astype(np.float64)[:, None], out_offs, self.lengths, 0)[
            :, 0
        ].astype(np.float32)
        return Seqs(targets.ids, out_seqs, out_offs, self.lengths), mean_d
