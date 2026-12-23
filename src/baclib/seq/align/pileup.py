r"""Multi-alignment `mpileup` columns (`Pileup`, `Pileups`) and canonical left-normalized `Indel` / `Indels` containers.

This module implements alphabet-general, base-resolution alignment pileup accumulation
([`Pileups.from_alignments`][baclib.seq.align.pileup.Pileups.from_alignments] and
[`AlignedBase.pileup`][baclib.seq.align.base.AlignedBase.pileup]) alongside
ragged Structure-of-Arrays (SoA) containers for dense per-position base counts
([`Pileup`][baclib.seq.align.pileup.Pileup], [`Pileups`][baclib.seq.align.pileup.Pileups]) and
deduplicated, parsimony left-aligned indel alleles
([`Indel`][baclib.seq.align.pileup.Indel], [`Indels`][baclib.seq.align.pileup.Indels]).

In microbial genomics, base-resolution pileups drive bacterial consensus polishing, variant
calling across chromosomes and plasmids (`NC_000913.3`), strand-bias quality control on
homopolymers, detection of mixed-population allelic heterogeneity via Shannon base entropy, and
gene/operon breadth-of-coverage profiling. The Rust builder natively performs paired-end overlap
reconciliation (preventing mate-pair overlap double counting via `pair_ids`), alignment and
base-quality filtering (`min_mapq`, `min_baseq`, `min_pident`, `edge_trim`), and `vt normalize`
canonical indel left-alignment (Tan et al., 2015).

Per-position statistics and consensus calling:
    At target coordinate $i$ over an alphabet of $K$ symbols, total base-call depth $D_i$ and
    allele frequencies $f_{i,a}$ follow directly from the strand-separated count columns:

    $$
    D_i = \sum_{a=0}^{K-1} \bigl(c_{i,a}^{+} + c_{i,a}^{-}\bigr), \qquad
    f_{i,a} = \frac{c_{i,a}^{+} + c_{i,a}^{-}}{D_i}
    $$

    Per-site allelic heterogeneity is quantified by Shannon base entropy (in bits):

    $$
    H_i = -\sum_{a:\, f_{i,a} > 0} f_{i,a} \log_2 f_{i,a} \in [0, \log_2 K]
    $$

    Quality-weighted majority-vote consensus ([`Pileups.consensus`][baclib.seq.align.pileup.Pileups.consensus])
    calls the symbol maximizing $1024 \cdot Q_{i,a} + (c_{i,a}^{+} + c_{i,a}^{-})$ whenever
    $D_i \ge d_{\min}$, reverting to the reference base at lower coverage. Interval coverage
    ([`Pileups.interval_coverage`][baclib.seq.align.pileup.Pileups.interval_coverage]) returns an
    [`IntervalCoverages`][baclib.seq.align.pileup.IntervalCoverages] batch with mean depth,
    breadth meeting $d_{\min}$, and minimum depth across arbitrary genomic intervals.

References:
    - Li, H. (2011). A statistical framework for SNP calling, mutation discovery, association
      mapping and population genetical parameter estimation from sequencing data. *Bioinformatics*,
      27(21), 2987-2993.
    - Tan, A., Abecasis, G. R., & Kang, H. M. (2015). Unified representation of genetic variants.
      *Bioinformatics*, 31(13), 2202-2204.

Examples:
    Align reads carrying a SNP and a 1 bp deletion to a target locus, build `Pileups`, compute
    Shannon entropy at the polymorphic site, inspect `Indels`, and spell a polished consensus:

    ```python
    import numpy as np
    from baclib.interval import Interval
    from baclib.seq.align.pairwise import PairwiseAligner
    from baclib.seq.align.score import SubstitutionMatrix
    from baclib.seq.models import Seqs

    ref = b"ACGTACGTACGTGGGGCCCCAAAATTTT"
    r_snp = b"ACGTACGTATGTGGGGCCCCAAAATTTT"
    r_del = b"ACGTACGTACGTGGGCCCCAAAATTTT"
    targets = Seqs.from_parts([b"NC_000913_sub"], [ref])
    reads = Seqs.from_parts([b"r0", b"r1", b"r2", b"r3"], [r_snp, r_snp, r_snp, r_del])

    alns = PairwiseAligner(matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, emit_cigar=True)(
        reads, targets, query_indices=[0, 1, 2, 3], target_indices=[0, 0, 0, 0]
    )
    pile = alns.pileup(reads, targets)
    tot = (pile[0].counts_fwd + pile[0].counts_rev).astype(np.float64)
    p = tot[9] / tot[9].sum()
    entropy = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
    assert entropy > 0.7
    assert len(pile.indels) == 1 and bool(pile.indels.is_deletion[0])

    cons, mean_d = pile.consensus(targets, min_depth=3)
    assert cons[0].seq.tobytes()[9:10] == b"T"
    cov = pile.interval_coverage(Interval(0, len(ref)).to_batch(), min_depth=3)
    assert float(cov.breadths[0]) == 1.0 and float(cov.mean_depths[0]) >= 3.0 and float(mean_d[0]) >= 3.0
    ```
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import field
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.loader import Native
from baclib._native.variants import NativeVariants
from baclib.arrow import Arrow
from baclib.interval import Interval, Intervals, LocusBase, Strand
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.seq.reads import Reads
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types


# Indel Containers -----------------------------------------------------------------------------------------------------
class Indel(View["Indels"]):
    r"""Immutable zero-copy cursor for a deduplicated, left-normalized pileup indel allele.

    Backed by a parent [`Indels`][baclib.seq.align.pileup.Indels] batch, exposing target index,
    0-based canonical `pos`, deleted `ref_length`, zero-copy inserted `alt_allele`, strand counts
    (`count_fwd`, `count_rev`), and Phred `qual_sum`.
    """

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


class Indels(RaggedBatch[Indel], LocusBase):
    r"""Ragged Structure-of-Arrays (SoA) batch of parsimony left-aligned indel alleles across targets.

    Stores canonical 0-based indel alleles produced by
    [`Pileups.from_alignments`][baclib.seq.align.pileup.Pileups.from_alignments], sorted by
    `(target_index, pos, ref_length, alt_allele)` so per-target slicing executes via binary search.
    Pure insertions have `ref_lengths == 0` and `lengths > 0` (inserted sequence stored in
    `alt_bytes`), whereas pure deletions have `ref_lengths > 0` and `lengths == 0`.

    Attributes:
        target_indices: 1D `uint32` target sequence index per deduplicated indel allele.
        positions: 1D `int32` 0-based canonical left-aligned target start coordinate.
        ref_lengths: 1D `int32` number of deleted target bases (`0` for pure insertions).
        alt_bytes: Flat 1D `uint8` tape of inserted sequence bytes across all insertions.
        offsets: 1D `int32` starting offset into `alt_bytes` per indel.
        lengths: 1D `int32` inserted byte count per indel (`0` for pure deletions).
        counts_fwd: 1D `uint32` forward-strand supporting fragment count per indel.
        counts_rev: 1D `uint32` reverse-strand supporting fragment count per indel.
        qual_sums: 1D `uint32` summed Phred quality across supporting observations.

    Examples:
        Construct an `Indels` batch from deletion and insertion cursors and classify allele types:

        ```python
        from baclib.seq.align.pileup import Indel, Indels

        batch = Indels.from_list([
            Indel(target_index=0, pos=12, ref_length=3, alt_allele=b"", count_fwd=5, count_rev=4),
            Indel(target_index=0, pos=40, ref_length=0, alt_allele=b"AT", count_fwd=3, count_rev=2),
        ])
        assert batch.counts.tolist() == [9, 5]
        assert batch.is_deletion.tolist() == [True, False]
        assert batch.is_insertion.tolist() == [False, True]
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("alt_bytes",)
    _input_index_fields: ClassVar[tuple[str, ...]] = ("target_indices",)
    _seq_index_field: ClassVar[str | None] = "target_indices"
    _score_field: ClassVar[str | None] = "counts"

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
    def intervals(self) -> Intervals:
        r"""Synthesized unstranded 0-based target [`Intervals`][baclib.interval.Intervals] (`[pos, pos + max(ref_length, 1))`)."""
        return Intervals.unstranded(self.positions, self.positions + np.maximum(self.ref_lengths, 1))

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


# Interval Coverage Containers -----------------------------------------------------------------------------------------
class IntervalCoverage(View["IntervalCoverages"]):
    r"""Zero-copy cursor over one interval's depth, coverage breadth, and minimum coverage."""

    __slots__ = ()
    _batch: IntervalCoverages
    target_index: Column[int] = Column("target_indices", int)
    interval: Column[Interval] = Column("intervals")
    mean_depth: Column[float] = Column("mean_depths", float)
    breadth: Column[float] = Column("breadths", float)
    min_depth: Column[float] = Column("min_depths", float)

    def __init__(
        self,
        target_index: int,
        interval: Interval,
        mean_depth: float,
        breadth: float,
        min_depth: float,
    ) -> None:
        self._bind_row(
            target_indices=int(target_index),
            intervals=interval.to_batch(),
            mean_depths=float(mean_depth),
            breadths=float(breadth),
            min_depths=float(min_depth),
        )


class IntervalCoverages(Batch[IntervalCoverage], LocusBase):
    r"""Structure-of-Arrays batch of per-interval mean depth, breadth, and minimum depth metrics."""

    _input_index_fields: ClassVar[tuple[str, ...]] = ("target_indices",)
    _seq_index_field: ClassVar[str | None] = "target_indices"
    _score_field: ClassVar[str | None] = "mean_depths"

    target_indices: Types.UInt32Array
    intervals: Intervals
    mean_depths: Types.Float32Array
    breadths: Types.Float32Array
    min_depths: Types.Float32Array


# Pileup Containers ----------------------------------------------------------------------------------------------------
class Pileup(View["Pileups"]):
    r"""Immutable zero-copy cursor for a single target sequence's dense `mpileup` columns.

    Backed by a parent [`Pileups`][baclib.seq.align.pileup.Pileups] batch, exposing zero-copy
    `(L, K)` forward/reverse symbol counts (`counts_fwd`, `counts_rev`), Phred quality sums
    (`qual_sums`), and `(L,)` deletion and spanning depth vectors (`del_fwd`, `del_rev`,
    `span_depths`).
    """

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


class Pileups(RaggedBatch[Pileup]):
    r"""Alphabet-general dense column SoA `mpileup` container paired with left-normalized [`Indels`][baclib.seq.align.pileup.Indels].

    Packs per-position `(L, K)` forward/reverse base counts, Phred quality sums, spanning deletion
    counts, and fragment spanning depths across all target sequences into contiguous arrays indexed
    by `offsets` and `lengths`, alongside a target-sorted `indels` batch. Slicing (`pileups[i:j]`,
    fancy indexing), concatenation (`concat`), and Arrow serialization automatically remap and
    re-index `indels.target_indices` to stay synchronized with the target slice.

    Attributes:
        counts_fwd: Flat `(total_pos, K)` `uint32` forward-strand counts per symbol in `alphabet`.
        counts_rev: Flat `(total_pos, K)` `uint32` reverse-strand counts per symbol in `alphabet`.
        qual_sums: Flat `(total_pos, K)` `uint32` summed Phred base qualities per symbol.
        del_fwd: Flat `(total_pos,)` `uint32` forward-strand spanning deletion counts (`D`).
        del_rev: Flat `(total_pos,)` `uint32` reverse-strand spanning deletion counts (`D`).
        span_depths: Flat `(total_pos,)` `uint32` total fragment spanning depth (including base
            calls and spanning deletions, deduplicated across overlapping read pairs).
        offsets: 1D `int32` start row offset of each target sequence inside the flat column arrays.
        lengths: 1D `int32` length of each target sequence in positions.
        indels: Target-sorted [`Indels`][baclib.seq.align.pileup.Indels] batch storing left-aligned
            insertion and deletion alleles observed across all targets.

    Examples:
        Construct a synthetic `Pileups` batch, inspect per-position depth, and call consensus:

        ```python
        import numpy as np
        from baclib.seq.align.pileup import Pileup
        from baclib.seq.models import Seqs

        cf = np.array([[5, 0, 0, 0], [0, 6, 0, 0], [0, 0, 4, 0], [0, 0, 0, 5]], dtype=np.uint32)
        cr = np.array([[5, 0, 0, 0], [0, 4, 0, 0], [0, 0, 6, 0], [0, 0, 0, 5]], dtype=np.uint32)
        pile = Pileup(cf, cr, qual_sums=(cf + cr) * 30).to_batch()
        ref = Seqs.from_parts([b"t0"], [b"AAAA"])
        cons, mean_d = pile.consensus(ref, min_depth=5)
        assert pile.depths.tolist() == [10, 10, 10, 10]
        assert cons[0].seq.tobytes() == b"ACGT"
        assert float(mean_d[0]) == 10.0
        ```
    """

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
        r"""Construct an empty `Pileups` container for an alphabet of width `n_syms`.

        Args:
            n_syms: Alphabet symbol width $K \ge 1$ (`4` for DNA/RNA, `20` for amino acids).

        Returns:
            Zero-length [`Pileups`][baclib.seq.align.pileup.Pileups] batch with `(0, n_syms)`
            column arrays and empty `indels`.
        """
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
        r"""Concatenate multiple `Pileups` batches, remapping `indels.target_indices` offsets.

        Args:
            batches: Iterable of [`Pileups`][baclib.seq.align.pileup.Pileups] batches sharing the
                same alphabet width $K$.

        Returns:
            Single concatenated [`Pileups`][baclib.seq.align.pileup.Pileups] batch containing all
            targets and shifted `indels` in order.
        """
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
        for ck, cv in Arrow.to_columns(self.indels).items():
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
        kwargs["indels"] = Arrow.from_columns(Indels, indel_cols) if indel_cols else Indels.empty()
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
        weights: Types.Float32Array | Types.Float64Array | Sequence[float] | None = None,
        alphabet: Alphabet = Alphabet.DNA,
        min_mapq: int = 0,
        min_baseq: int = 13,
        min_pident: float = 0.0,
        edge_trim: int = 0,
        default_qual: int = 30,
    ) -> Self:
        r"""Accumulate exact `Pileups` across `targets` with paired-end overlap reconciliation and indel left-alignment.

        Walks every CIGAR alignment in parallel in Rust ($O\!\left(\sum_j L_j\right)$),
        reverse-complementing negative-strand query slices automatically, filtering alignments by
        `min_mapq` and `min_pident`, masking `edge_trim` bases at both query termini, filtering
        low-quality bases below `min_baseq`, reconciling overlapping mates sharing a `pair_id`
        (retaining the higher-quality base call so paired fragments are never double-counted), and
        canonically left-aligning every insertion and deletion via `vt normalize` (Tan et al.,
        2015). When `queries` is a [`Reads`][baclib.seq.reads.Reads] batch, real per-base Phred
        qualities are used; otherwise `default_qual` is applied uniformly.

        Args:
            queries: Aligned query [`Seqs`][baclib.seq.models.Seqs] or
                [`Reads`][baclib.seq.reads.Reads] batch.
            targets: Reference target [`Seqs`][baclib.seq.models.Seqs] batch.
            cigars: [`Cigars`][baclib.seq.align.cigar.Cigars] batch describing each alignment.
            query_intervals: Stranded aligned query [`Intervals`][baclib.interval.Intervals].
            target_intervals: Aligned target [`Intervals`][baclib.interval.Intervals].
            query_indices: Optional 1D query indices (defaults to `0..len(cigars)-1`).
            target_indices: Optional 1D target indices (defaults to `0..len(cigars)-1`).
            pair_ids: Optional 1D `int32` fragment identifiers (`len == len(cigars)`); alignments
                sharing a non-negative `pair_id` on the same target are overlap-reconciled.
            mapq: Optional 1D `uint8` mapping qualities (`len == len(cigars)`) filtered by
                `min_mapq`.
            weights: Optional 1D non-negative alignment observation weights (`len == len(cigars)`),
                such as multi-mapper posterior weights from `ReadMappings.weights`. When supplied,
                counts and Phred quality sums accumulate in `float64` per cell before final integer
                rounding, and base qualities are not double-penalized by `mapq == 0`.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] defining the $K$
                pileup symbol columns and complement mapping.
            min_mapq: Minimum alignment `mapq` required to enter the pileup.
            min_baseq: Minimum Phred base quality required to count a residue observation.
            min_pident: Minimum alignment identity fraction in `[0.0, 1.0]` required per alignment.
            edge_trim: Number of bases excluded from both $5'$ and $3'$ ends of each aligned read.
            default_qual: Uniform Phred quality assigned when `queries` does not store `quals`.

        Returns:
            [`Pileups`][baclib.seq.align.pileup.Pileups] batch of length `len(targets)` paired with
            target-sorted, left-normalized [`Indels`][baclib.seq.align.pileup.Indels].

        Raises:
            ValueError: If index, `pair_ids`, or `mapq` lengths mismatch `len(cigars)`, indices are
                out of bounds, or reverse-strand alignments use a non-complementable alphabet.

        References:
            - Tan, A., Abecasis, G. R., & Kang, H. M. (2015). Unified representation of genetic
              variants. *Bioinformatics*, 31(13), 2202-2204.

        Examples:
            Build a pileup from explicit CIGAR alignments with paired-end overlap deduplication:

            ```python
            import numpy as np
            from baclib.interval import Intervals, Strand
            from baclib.seq.align.cigar import Cigars
            from baclib.seq.align.pileup import Pileups
            from baclib.seq.models import Seqs

            target = Seqs.from_parts([b"t0"], [b"ACGTACGTACGT"])
            reads = Seqs.from_parts([b"mate1", b"mate2"], [b"ACGTACGTACGT", b"ACGTACGTACGT"])
            ivs = Intervals(np.array([0, 0]), np.array([12, 12]), np.array([Strand.FORWARD, Strand.FORWARD], dtype=np.int8))
            pile = Pileups.from_alignments(
                reads, target, Cigars.parse([b"12=", b"12="]), ivs, ivs,
                query_indices=[0, 1], target_indices=[0, 0], pair_ids=[7, 7],
            )
            assert int(pile.depths[0]) == 1  # overlapping mates share pair_id=7 -> counted once
            ```
        """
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
        w_arr: Types.Float32Array | None = None
        if weights is not None:
            w_arr = np.ascontiguousarray(weights, dtype=np.float32).ravel()
            if len(w_arr) != n_aln:
                raise ValueError("weights length must match len(cigars).")
            if n_aln > 0 and (not bool(np.all(np.isfinite(w_arr))) or bool(np.any(w_arr < 0.0))):
                raise ValueError("weights must be finite and non-negative.")
        quals = queries.quals if isinstance(queries, Reads) else None
        return NativeVariants.pileup_build(
            queries,
            quals,
            targets,
            cigars,
            q_idx,
            t_idx,
            query_intervals,
            target_intervals,
            p_arr,
            m_arr,
            w_arr,
            alphabet,
            min_mapq,
            min_baseq,
            min_pident,
            edge_trim,
            default_qual,
            cls,
            Indels,
        )

    def interval_coverage(
        self,
        intervals: Intervals | None = None,
        *,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        min_depth: float = 1.0,
        include_deletions: bool = False,
    ) -> IntervalCoverages:
        r"""Compute per-interval `(mean_depth, breadth, min_depth)` as an [`IntervalCoverages`][baclib.seq.align.pileup.IntervalCoverages] batch.

        For each interval $I_k = [s_k, e_k)$ on target `target_indices[k]`, scans pileup positions
        in parallel in Rust ($O\!\left(\sum_k |I_k|\right)$) to compute mean depth, coverage breadth
        $\frac{1}{|I_k|} \sum_{i \in I_k} \mathbb{I}[D_i^{\mathrm{eff}} \ge d_{\min}] \in [0, 1]$,
        and minimum depth across the interval.

        Args:
            intervals: Optional query [`Intervals`][baclib.interval.Intervals] (defaults to full
                target spans `[0, L_t)` for every target in `self`).
            target_indices: Optional 1D target sequence index per interval (defaults to
                `0..len(self)-1` when `intervals is None`, or all `0` when `intervals` is supplied).
            min_depth: Minimum depth threshold $d_{\min}$ used to evaluate coverage breadth.
            include_deletions: If `True`, include spanning deletions (`del_fwd + del_rev`) in the
                effective position depth $D_i^{\mathrm{eff}}$; if `False`, count only base calls.

        Returns:
            [`IntervalCoverages`][baclib.seq.align.pileup.IntervalCoverages] batch aligned 1-to-1
            with `intervals`.

        Raises:
            ValueError: If `target_indices` length mismatches `len(intervals)` or contains negative
                indices.

        Examples:
            Measure gene-window mean depth, breadth, and minimum coverage on a pileup:

            ```python
            import numpy as np
            from baclib.interval import Interval
            from baclib.seq.align.pileup import Pileup

            cf = np.array([[4, 0, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0], [2, 0, 0, 0]], dtype=np.uint32)
            cr = np.zeros_like(cf)
            pile = Pileup(cf, cr).to_batch()
            cov = pile.interval_coverage(Interval(0, 4).to_batch(), min_depth=2.0)
            assert float(cov.mean_depths[0]) == 2.5
            assert float(cov.breadths[0]) == 0.75
            assert float(cov.min_depths[0]) == 0.0
            ```
        """
        if intervals is None:
            n_t = len(self)
            iv_t = np.arange(n_t, dtype=np.uint32)
            ivs = Intervals(
                starts=np.zeros(n_t, dtype=np.int32),
                ends=self.lengths,
                strands=np.full(n_t, int(Strand.FORWARD), dtype=np.int8),
            )
        else:
            ivs = intervals
            if target_indices is None:
                iv_t = np.zeros(len(ivs), dtype=np.uint32)
            else:
                raw_t = np.ascontiguousarray(target_indices).ravel()
                if len(raw_t) != len(ivs):
                    raise ValueError(f"target_indices length ({len(raw_t)}) must match len(intervals) ({len(ivs)}).")
                if len(raw_t) > 0 and np.any(raw_t < 0):
                    raise ValueError("target_indices must be non-negative.")
                iv_t = np.ascontiguousarray(raw_t, dtype=np.uint32)
        return NativeVariants.pileup_interval_coverage(
            self.counts_fwd,
            self.counts_rev,
            self.del_fwd,
            self.del_rev,
            self.offsets,
            self.lengths,
            iv_t,
            ivs,
            float(min_depth),
            bool(include_deletions),
            IntervalCoverages,
        )

    def consensus(
        self,
        targets: Seqs,
        *,
        min_depth: int = 3,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> tuple[Seqs, Types.Float32Array]:
        r"""Spell quality-weighted majority-vote consensus sequences and per-target mean depths.

        At every position $i$ whose base-call depth $D_i = \sum_a (c_{i,a}^{+} + c_{i,a}^{-})$
        meets `max(1, min_depth)`, selects the symbol maximizing
        $1024 \cdot Q_{i,a} + (c_{i,a}^{+} + c_{i,a}^{-})$ (breaking equal quality sums by count);
        positions below `min_depth` retain the original reference byte from `targets`. Runs in
        $O(L_{\mathrm{total}} \cdot K)$ time.

        Args:
            targets: Reference [`Seqs`][baclib.seq.models.Seqs] batch matching `len(self)` and
                target lengths, providing sequence IDs and low-coverage fallback bases.
            min_depth: Minimum base-call depth required to override the reference base (clamped to
                `>= 1`).
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] mapping column indices
                back to ASCII bytes.

        Returns:
            Two-tuple `(consensus_seqs, mean_depths)` where `consensus_seqs` is a
            [`Seqs`][baclib.seq.models.Seqs] batch preserving `targets.ids` and `mean_depths` is a
            1D `float32` array of mean base-call depths per target.

        Raises:
            ValueError: If `len(targets) != len(self)`.

        Examples:
            Polish a 4 bp reference sequence where positions with depth `< min_depth` keep the
            reference base:

            ```python
            import numpy as np
            from baclib.seq.align.pileup import Pileup
            from baclib.seq.models import Seqs

            cf = np.array([[0, 5, 0, 0], [0, 0, 1, 0], [0, 0, 0, 4], [5, 0, 0, 0]], dtype=np.uint32)
            cr = np.zeros_like(cf)
            pile = Pileup(cf, cr, qual_sums=cf * 30).to_batch()
            ref = Seqs.from_parts([b"contig_0"], [b"AAAA"])
            cons, mean_d = pile.consensus(ref, min_depth=3)
            assert cons[0].seq.tobytes() == b"CATA"
            assert abs(float(mean_d[0]) - 3.75) < 1e-6
            ```
        """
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
