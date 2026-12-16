r"""Exact 6-frame open reading frame containers (`Orf`, `Orfs`) and Rust-accelerated `OrfFinder`."""

from collections.abc import Iterable, Sequence
from dataclasses import field, replace
from typing import Any, Self

import numpy as np

from baclib._native.loader import Native
from baclib._native.orf import NativeOrf
from baclib.interval import Interval, Intervals
from baclib.seq.alphabet import Alphabet, GeneticCode
from baclib.seq.genome import Genomes
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.struct import Batch, Column, Struct, View
from baclib.types import Types


class Orf[B: Orfs[Any] = Any](View[B]):
    r"""Scalar view of a single extracted or annotated open reading frame."""

    __slots__ = ()
    _batch: B
    interval: Column[Interval] = Column("intervals")
    seq: Column[Seq] = Column("seqs")
    contig_index: Column[int] = Column("contig_indices", int)
    is_partial: Column[bool] = Column("is_partial", bool)
    partial_5p: Column[bool] = Column("partial_5p", bool)
    partial_3p: Column[bool] = Column("partial_3p", bool)

    def __init__(
        self,
        interval: Interval,
        seq: Seq,
        contig_index: int = 0,
        is_partial: bool = False,
        *,
        partial_5p: bool = False,
        partial_3p: bool = False,
    ) -> None:
        self._bind_row(
            intervals=interval.to_batch(),
            seqs=seq.to_batch(),
            contig_index=contig_index,
            is_partial=bool(is_partial or partial_5p or partial_3p),
            partial_5p=partial_5p,
            partial_3p=partial_3p,
        )

    def __len__(self) -> int:
        return int(self._batch.intervals.ends[self._index] - self._batch.intervals.starts[self._index])


class Orfs[T: Orf[Any] = Orf](Batch[T]):
    r"""Structure-of-Arrays (SoA) batch container for extracted 6-frame open reading frames."""

    intervals: Intervals = field(default_factory=Intervals.empty)
    seqs: Seqs = field(default_factory=Seqs.empty)
    contig_indices: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    is_partial: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    partial_5p: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    partial_3p: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    _genetic_code: GeneticCode = field(default=GeneticCode.BACTERIAL, init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        if (n := len(self.intervals)) > 0:
            if len(self.seqs) == 0:
                object.__setattr__(
                    self,
                    "seqs",
                    Seqs(
                        ids=np.zeros(n, dtype="S1"),
                        seqs=np.empty(0, dtype=np.uint8),
                        offsets=np.zeros(n, dtype=np.int32),
                        lengths=np.zeros(n, dtype=np.int32),
                    ),
                )
            if len(self.contig_indices) == 0:
                object.__setattr__(self, "contig_indices", np.zeros(n, dtype=np.uint32))
            if len(self.partial_5p) == 0:
                object.__setattr__(self, "partial_5p", np.zeros(n, dtype=np.bool_))
            if len(self.partial_3p) == 0:
                object.__setattr__(self, "partial_3p", np.zeros(n, dtype=np.bool_))
            if len(self.is_partial) == 0:
                object.__setattr__(self, "is_partial", self.partial_5p | self.partial_3p)
            elif bool(np.any(self.partial_5p)) or bool(np.any(self.partial_3p)):
                merged = self.is_partial | self.partial_5p | self.partial_3p
                if not np.array_equal(merged, self.is_partial):
                    object.__setattr__(self, "is_partial", merged)

    def _container_eq(self, other: object) -> bool:
        if not super()._container_eq(other):
            return False
        assert isinstance(other, Orfs)
        a_gc, b_gc = self._genetic_code, other._genetic_code
        return a_gc is b_gc or (np.array_equal(a_gc.codons, b_gc.codons) and np.array_equal(a_gc.starts, b_gc.starts))

    @property
    def genetic_code(self) -> GeneticCode:
        return self._genetic_code

    def with_genetic_code(self, code: GeneticCode) -> Self:
        if code is self._genetic_code:
            return self
        out = replace(self)
        object.__setattr__(out, "_genetic_code", code)
        return out

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        return super()._get_slice(item).with_genetic_code(self._genetic_code)

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        batches_list = [b for b in batches if len(b) > 0]
        out = super().concat(batches_list)
        return out.with_genetic_code(batches_list[0]._genetic_code) if batches_list else out

    def translate(
        self,
        code: GeneticCode | None = None,
        *,
        to_stop: bool = True,
        init_met: bool = True,
    ) -> Seqs:
        r"""Translate ORF nucleotide sequences into protein [`Seqs`][baclib.seq.models.Seqs]."""
        eff_code = self._genetic_code if code is None else code
        prots = self.seqs.translate(code=eff_code, to_stop=to_stop)
        if not init_met:
            return prots
        return eff_code.patch_initiator_met(self.seqs, prots, self.partial_5p)

    def to_genomes(
        self,
        contigs: Seqs[Any] | None = None,
        *,
        names: Sequence[bytes] | Types.BytesArray | None = None,
        ids: Any | None = None,
        n_contigs: int | None = None,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
        contig_lengths: Sequence[int] | np.ndarray[Any, Any] | None = None,
        per_contig: bool = False,
        genome_offsets: Sequence[int] | np.ndarray[Any, Any] | None = None,
        expand_twins: bool = True,
    ) -> Genomes:
        r"""Compile `Orfs` directly into a CSR [`Genomes`][baclib.seq.genome.Genomes] synteny graph batch."""
        if contigs is not None:
            if contig_lengths is None:
                contig_lengths = contigs.lengths
            if n_contigs is None:
                n_contigs = len(contigs)
            if names is None:
                names = contigs.ids
        n = len(self)
        eff_nc = (
            int(n_contigs)
            if n_contigs is not None
            else (
                len(contig_lengths)
                if contig_lengths is not None
                else (
                    int(np.max(self.contig_indices)) + 1
                    if n > 0
                    else (
                        max(len(genome_offsets) - 1, 0)
                        if genome_offsets is not None
                        else (len(names) if (names is not None and per_contig) else 0)
                    )
                )
            )
        )
        if n == 0 and eff_nc == 0 and genome_offsets is None:
            return Genomes.empty()
        c_lens_arr = (
            np.zeros(eff_nc, dtype=np.int64)
            if contig_lengths is None
            else np.ascontiguousarray(contig_lengths, dtype=np.int64).ravel()
        )
        if genome_offsets is not None:
            g_offs = np.ascontiguousarray(genome_offsets, dtype=np.uint32).ravel()
        elif per_contig:
            counts = (
                np.bincount(self.contig_indices, minlength=eff_nc).astype(np.uint32, copy=False)
                if n > 0
                else np.zeros(eff_nc, dtype=np.uint32)
            )
            g_offs = np.zeros(eff_nc + 1, dtype=np.uint32)
            np.cumsum(counts, out=g_offs[1:])
        else:
            g_offs = np.array([0, n], dtype=np.uint32)
        return Genomes._from_linear_inputs(
            self.intervals,
            None,
            seqs=self.seqs,
            names=names,
            ids=ids,
            contig_indices=self.contig_indices,
            genome_offsets=g_offs,
            circular=circular,
            contig_lengths=c_lens_arr,
            is_partial=self.is_partial,
            expand_twins=expand_twins,
        )

    @staticmethod
    def _resolve_orf_ids(ids: Types.BytesArray, n: int, prefix: bytes, *, pad_width: int = 5) -> Types.BytesArray:
        id_arr = ids if len(ids) == n else np.zeros(n, dtype="S1")
        empty_id = np.flatnonzero(id_arr == b"")
        if len(empty_id) == 0:
            return id_arr
        all_fb = Native.format_prefixed_ids(prefix + b"_", n, pad_width=pad_width, start=1)
        if len(empty_id) == n:
            return all_fb
        fb_ids = all_fb[empty_id]
        id_w = max(id_arr.dtype.itemsize, fb_ids.dtype.itemsize)
        out = id_arr.astype(f"|S{id_w}", copy=True)
        out[empty_id] = fb_ids
        return out

    def to_features(self, *, prefix: bytes = b"orf") -> Features:
        r"""Convert `Orfs` into a [`Features`][baclib.seq.models.Features] batch of `CDS` annotations."""
        if (n := len(self)) == 0:
            return Features.empty()
        id_arr = self._resolve_orf_ids(self.seqs.ids, n, prefix, pad_width=4)
        id_offs, id_lens, id_data = Native.arrow_unpack_fixed_bytes(id_arr)
        part = self.is_partial
        n_part = int(np.count_nonzero(part))
        if n_part == 0:
            quals = Qualifiers(
                keys=np.full(n, b"ID", dtype="|S2"),
                values=id_data,
                offsets=id_offs,
                lengths=id_lens,
            )
            f_offs = np.arange(n, dtype=np.int32)
            f_lens = np.ones(n, dtype=np.int32)
        else:
            f_lens = (1 + part.astype(np.int32)).astype(np.int32)
            f_offs = Features.lengths_to_offsets(f_lens)
            m = n + n_part
            q_keys = np.full(m, b"ID", dtype="|S7")
            q_keys[f_offs[part] + np.int32(1)] = b"partial"
            pool = np.concatenate((id_data, np.frombuffer(b"true", dtype=np.uint8)))
            src_offs = np.empty(n + 1, dtype=np.int32)
            src_offs[:n] = id_offs
            src_offs[n] = len(id_data)
            src_lens = np.empty(n + 1, dtype=np.int32)
            src_lens[:n] = id_lens
            src_lens[n] = 4
            src_idx = np.full(m, n, dtype=np.int32)
            src_idx[f_offs] = np.arange(n, dtype=np.int32)
            q_lens = src_lens[src_idx]
            q_offs = Qualifiers.lengths_to_offsets(q_lens)
            tot_bytes = int(q_offs[-1] + q_lens[-1])
            q_vals = Native.ragged_gather(pool, src_offs, q_offs, q_lens, src_idx, tot_bytes)
            quals = Qualifiers(keys=q_keys, values=q_vals, offsets=q_offs, lengths=q_lens)
        return Features(
            keys=np.full(n, int(FeatureKey.CDS), dtype=np.uint8),
            intervals=self.intervals,
            qualifiers=quals,
            offsets=f_offs,
            lengths=f_lens,
        )


class OrfFinder(Struct):
    r"""Deterministic parallel 6-frame open reading frame scanner."""

    min_length: int = 90
    genetic_code: GeneticCode = GeneticCode.BACTERIAL
    alphabet: Alphabet = Alphabet.DNA
    require_start: bool = True
    longest_per_stop: bool = True
    include_partial: bool = True
    both_strands: bool = True
    alternative_starts: bool = False

    def __post_init__(self) -> None:
        if self.min_length < 3:
            raise ValueError(f"min_length must be >= 3 bp, got {self.min_length}.")
        if self.both_strands and not self.alphabet.supports_canonical:
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {self.alphabet}.")

    @staticmethod
    def _coerce_circular(circular: bool | Sequence[bool] | np.ndarray[Any, Any], n_seqs: int) -> Types.BoolArray | None:
        if isinstance(circular, (bool, np.bool_)):
            return np.ones(n_seqs, dtype=np.bool_) if bool(circular) else None
        arr = np.ascontiguousarray(circular, dtype=np.bool_).ravel()
        if len(arr) != n_seqs:
            raise ValueError(f"circular length ({len(arr)}) must match len(seqs) ({n_seqs}).")
        return arr if bool(np.any(arr)) else None

    def find(
        self,
        seqs: Seqs[Any],
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
        prefix: bytes = b"orf",
    ) -> Orfs:
        r"""Extract 6-frame [`Orfs`][baclib.seq.orf.Orfs] across `seqs`."""
        circ_arr = self._coerce_circular(circular, len(seqs))
        if len(seqs) == 0:
            return Orfs.empty().with_genetic_code(self.genetic_code)
        start_mask, stop_mask = self.genetic_code.codon_masks_64(
            self.alphabet, primary_only=not self.alternative_starts
        )
        comp_lut = self.alphabet.complement_lut if self.alphabet.supports_canonical else Types.IDENT_U8
        starts, ends, strands, c_idx, part_5p, part_3p, cds_buf, cds_offs, cds_lens = NativeOrf.find_6frame(
            seqs,
            self.alphabet.kmer_lut,
            comp_lut,
            start_mask,
            stop_mask,
            self.min_length,
            self.require_start,
            self.longest_per_stop,
            self.include_partial,
            self.both_strands,
            circular=circ_arr,
        )
        n = len(starts)
        if n == 0:
            return Orfs.empty().with_genetic_code(self.genetic_code)
        ids = Native.format_prefixed_ids(prefix + b"_", n, pad_width=5, start=1)
        return Orfs(
            intervals=Intervals(starts, ends, strands),
            seqs=Seqs(ids=ids, seqs=cds_buf, offsets=cds_offs, lengths=cds_lens),
            contig_indices=c_idx,
            is_partial=part_5p | part_3p,
            partial_5p=part_5p,
            partial_3p=part_3p,
        ).with_genetic_code(self.genetic_code)

    def __call__(
        self,
        seqs: Seqs[Any],
        *,
        circular: bool | Sequence[bool] | np.ndarray[Any, Any] = False,
        prefix: bytes = b"orf",
    ) -> Orfs:
        return self.find(seqs, circular=circular, prefix=prefix)
