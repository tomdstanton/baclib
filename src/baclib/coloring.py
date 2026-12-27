r"""Interned colour-set tables (`ColorSets`), reusable `ColoredBase` mixin, and weighted `EquivalenceClasses`.

Across pangenomics, millions of genomic items ([k-mer](https://en.wikipedia.org/wiki/K-mer) seeds,
sketches, unitigs, or gene nodes) map onto a much smaller family of $K \ll N$ distinct subsets of
$C$ discrete reference colours. Storing each unique sorted subset once in a contiguous
[`RaggedBatch`][baclib.struct.RaggedBatch] table ([`ColorSets`][baclib.coloring.ColorSets]) and
indexing items via compact `color_ids` avoids redundant membership storage and turns per-item set
operations into $O(K + \text{nnz})$ passes.

This module provides three composable primitives:

- **[`ColorSets`][baclib.coloring.ColorSets]** / **[`ColorSet`][baclib.coloring.ColorSet]**:
  deduplicated sorted color-set rows with optional `names` and zero-copy conversion to a binary
  [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
  [`CSRMatrix`][baclib.math.sparse.CSRMatrix] via [`to_csr`][baclib.coloring.ColorSets.to_csr],
  backed by a flat-arena [Rust](https://www.rust-lang.org/) interner.
- **[`ColoredBase`][baclib.coloring.ColoredBase]**:
  zero-slot (`__slots__ = ()`) mixin registering `_shared_fields = ("color_sets",)` across
  `Batch`, `RaggedBatch`, and `Graphs` containers (`ColoredSeeds`, `ColoredSketches`,
  `Assemblies`, `Genomes`, and custom downstream graphs), exposing `.is_colored`, `.num_colors`,
  `.color_names`, `.active_color_ids`, `.item_colors`, `.color_counts()`, and `.color_matrix()`.
- **[`EquivalenceClasses`][baclib.coloring.EquivalenceClasses]** /
  **[`EquivalenceClass`][baclib.coloring.EquivalenceClass]**:
  subclass of [`ColorSets`][baclib.coloring.ColorSets] annotating each compatible target color set
  with an observed read or template multiplicity `counts`, supporting streaming chunk reduction via
  [`merge`][baclib.coloring.EquivalenceClasses.merge] and sparse mixture deconvolution via
  [`deconvolve`][baclib.coloring.EquivalenceClasses.deconvolve].

Examples:
    Intern `(node_id, color_id)` pairs into deduplicated `ColorSets` and inspect CSR export:

    ```python
    import numpy as np
    from baclib.coloring import ColorSets

    cids, csets = ColorSets.intern_pairs(
        item_ids=[0, 0, 1, 2, 2],
        colors=[0, 2, 1, 0, 2],
        n_items=3,
        names=[b"KL1", b"KL2", b"KL107"],
    )
    assert cids.tolist() == [0, 1, 0]
    assert len(csets) == 2 and csets.num_colors == 3
    assert csets[0].colors.tolist() == [0, 2]
    assert csets.to_csr().shape == (2, 3)
    ```
"""

from collections.abc import Iterable, Sequence
from dataclasses import field
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import ArrayLike

from baclib._native.hash import NativeHash
from baclib.math.decomposition import DeconvolutionResult, DirichletModel
from baclib.math.sparse import CSRMatrix
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


# Color-Set Ragged Container -------------------------------------------------------------------------------------------
class ColorSet[B: ColorSets[Any] = Any](View[B]):
    r"""Zero-copy scalar cursor over one sorted color subset in [`ColorSets`][baclib.coloring.ColorSets]."""

    __slots__ = ()
    _batch: B

    def __init__(
        self,
        colors: Types.Int32Array | Sequence[int] = (),
        *,
        num_colors: int | None = None,
    ) -> None:
        arr = np.unique(np.asarray(colors, dtype=np.int32).ravel())
        if len(arr) > 0 and int(arr[0]) < 0:
            raise ValueError("Color indices must be non-negative.")
        nc = (int(arr[-1]) + 1 if len(arr) > 0 else 0) if num_colors is None else int(num_colors)
        self._bind_batch(
            ColorSets(
                colors=arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(arr)], dtype=np.int32),
                meta=np.array([max(nc, 0)], dtype=np.int32),
            ),
            0,
        )

    @property
    def colors(self) -> Types.Int32Array:
        r"""Zero-copy sorted slice of color indices in this subset."""
        off = int(self._batch.offsets[self._index])
        return self._batch.colors[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the cardinality of this color subset."""
        return int(self._batch.lengths[self._index])


class ColorSets[T: ColorSet[Any] = ColorSet[Any]](RaggedBatch[T]):
    r"""Ragged [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) table of deduplicated sorted color subsets.

    Stores $K$ variable-length sorted color sets contiguously in `colors` indexed by `offsets` and
    `lengths`, paired with shared 1-element `meta` (`[num_colors]`) and optional fixed-width
    `names` naming colors 0 to `num_colors - 1`.

    Attributes:
        colors: Flat tape of sorted non-negative color IDs across all color sets.
        offsets: Zero-based start offsets into `colors` for each color set.
        lengths: Cardinalities of each color set.
        meta: Shared 1-element array storing `[num_colors]`.
        names: Optional shared fixed-width byte names of length 0 or `num_colors`.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("colors",)
    _shared_fields: ClassVar[tuple[str, ...]] = ("meta", "names")
    _view_type: ClassVar[type[Any] | None] = ColorSet

    colors: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    meta: Types.Int32Array = field(default_factory=lambda: np.zeros(1, dtype=np.int32))
    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)

    def __post_init__(self) -> None:
        if len(self.meta) == 0:
            inferred = int(self.colors.max()) + 1 if len(self.colors) > 0 else 0
            object.__setattr__(self, "meta", np.array([max(inferred, len(self.names))], dtype=np.int32))
        elif len(self.meta) != 1:
            raise ValueError(f"ColorSets.meta must have length 1 ([num_colors]), got {len(self.meta)}.")
        nc = int(self.meta[0])
        if nc < 0:
            raise ValueError(f"ColorSets num_colors must be >= 0, got {nc}.")
        if len(self.names) > 0:
            if nc < len(self.names):
                object.__setattr__(self, "meta", np.array([len(self.names)], dtype=np.int32))
            elif len(self.names) != nc:
                raise ValueError(f"ColorSets.names length ({len(self.names)}) must match num_colors ({nc}).")
        super().__post_init__()

    @staticmethod
    def coerce_names(
        names: Sequence[bytes | str] | Types.BytesArray | None,
        num_colors: int,
    ) -> tuple[Types.BytesArray, int]:
        r"""Coerce optional color names into a fixed-width `BytesArray` validated against `num_colors`."""
        if names is None:
            return Types.EMPTY_BYTES, num_colors
        if isinstance(names, np.ndarray) and names.dtype.kind == "S":
            arr = np.ascontiguousarray(names).ravel()
            if arr.dtype.itemsize == 0:
                arr = arr.astype("|S1")
        else:
            raw = [n.encode("utf-8") if isinstance(n, str) else bytes(n) for n in names]
            arr = Types.EMPTY_BYTES if len(raw) == 0 else np.array(raw, dtype="S")
            if len(arr) > 0 and arr.dtype.itemsize == 0:
                arr = arr.astype("|S1")
        if len(arr) == 0:
            return Types.EMPTY_BYTES, num_colors
        eff_nc = max(num_colors, len(arr))
        if len(arr) != eff_nc:
            raise ValueError(f"Color names length ({len(arr)}) must match num_colors ({eff_nc}).")
        return arr, eff_nc

    @property
    def num_colors(self) -> int:
        r"""Total number of distinct reference colors $C$ indexed by this table."""
        return int(self.meta[0]) if len(self.meta) > 0 else 0

    @property
    def active_colors(self) -> Types.Int32Array:
        r"""Active color tape spanning `self.active_bounds`."""
        s, e = self.active_bounds
        return self.colors[s:e]

    @property
    def indptr(self) -> Types.Int32Array:
        r"""[Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) row-pointer array of length `len(self) + 1` starting at 0."""
        if len(self) == 0:
            return Types.ZERO_INDPTR_I32
        out = np.empty(len(self) + 1, dtype=np.int32)
        out[0] = 0
        np.cumsum(self.lengths, dtype=np.int32, out=out[1:])
        return out

    def with_names(self, names: Sequence[bytes | str] | Types.BytesArray) -> Self:
        r"""Return a copy attaching fixed-width ASCII/UTF-8 `names` to colors 0 to `num_colors - 1`."""
        arr, eff_nc = self.coerce_names(names, self.num_colors)
        return self.replace(meta=np.array([eff_nc], dtype=np.int32), names=arr)

    def to_csr(self, values: Types.Float64Array | Sequence[float] | None = None) -> CSRMatrix:
        r"""Convert this color-set table to a `(len(self), num_colors)` [`CSRMatrix`][baclib.math.sparse.CSRMatrix].

        Args:
            values: Optional weight array of length `self.total_elements`. When `None`, binary
                indicators (1.0) are used.

        Returns:
            Sparse [`CSRMatrix`][baclib.math.sparse.CSRMatrix] whose row $k$ carries the color
            indices of `self[k]`.

        Raises:
            ValueError: If `values` length differs from `self.total_elements`.
        """
        n_rows, n_cols = len(self), self.num_colors
        if n_rows == 0 or n_cols == 0:
            return CSRMatrix.empty(n_rows, n_cols)
        idx = self.active_colors
        if values is None:
            vals = np.ones(len(idx), dtype=np.float64)
        else:
            vals = np.ascontiguousarray(values, dtype=np.float64).ravel()
            if len(vals) != len(idx):
                raise ValueError(f"CSR values length ({len(vals)}) must match total_elements ({len(idx)}).")
        return CSRMatrix(n_rows=n_rows, n_cols=n_cols, indptr=self.indptr, indices=idx, values=vals)

    @classmethod
    def from_csr(
        cls,
        csr: CSRMatrix,
        *,
        names: Sequence[bytes | str] | Types.BytesArray | None = None,
    ) -> Self:
        r"""Wrap the row support of a [`CSRMatrix`][baclib.math.sparse.CSRMatrix] as a `ColorSets` batch.

        Args:
            csr: Source [`CSRMatrix`][baclib.math.sparse.CSRMatrix] of shape $(K, C)$.
            names: Optional color names of length $C$.

        Returns:
            [`ColorSets`][baclib.coloring.ColorSets] batch sharing `csr.indices` zero-copy.
        """
        arr_names, eff_nc = cls.coerce_names(names, int(csr.n_cols))
        if csr.n_rows == 0:
            return cls(meta=np.array([eff_nc], dtype=np.int32), names=arr_names)
        offs = np.ascontiguousarray(csr.indptr[:-1], dtype=np.int32)
        lens = np.diff(csr.indptr).astype(np.int32, copy=False)
        return cls(
            colors=csr.indices,
            offsets=offs,
            lengths=lens,
            meta=np.array([eff_nc], dtype=np.int32),
            names=arr_names,
        )

    @classmethod
    def from_lists(
        cls,
        sets: Sequence[Sequence[int] | Types.Int32Array],
        *,
        num_colors: int | None = None,
        names: Sequence[bytes | str] | Types.BytesArray | None = None,
    ) -> tuple[Types.UInt32Array, ColorSets]:
        r"""Sort, deduplicate, and intern a sequence of integer color lists in [Rust](https://www.rust-lang.org/).

        Args:
            sets: Per-item color lists (unsorted or duplicate entries are normalized).
            num_colors: Optional minimum total color count $C$.
            names: Optional color names of length $C$.

        Returns:
            Tuple `(color_ids, color_sets)` where `color_ids` has length `len(sets)` indexing rows
            of deduplicated `color_sets`.
        """
        min_nc = 0 if num_colors is None else max(0, int(num_colors))
        arr_names, min_nc = cls.coerce_names(names, min_nc)
        if len(sets) == 0:
            return Types.EMPTY_U32, ColorSets(meta=np.array([min_nc], dtype=np.int32), names=arr_names)
        parts = [np.ascontiguousarray(s, dtype=np.int32).ravel() for s in sets]
        lens = np.fromiter((len(p) for p in parts), dtype=np.int32, count=len(parts))
        offs = cls.lengths_to_offsets(lens)
        flat = np.concatenate(parts) if int(lens.sum()) > 0 else Types.EMPTY_I32
        nc, cids, cols, c_offs, c_lens = NativeHash.color_sets_from_ragged(flat, offs, lens, min_nc)
        if len(arr_names) > 0 and len(arr_names) != nc:
            raise ValueError(f"Color names length ({len(arr_names)}) must match num_colors ({nc}).")
        return cids, ColorSets(
            colors=cols,
            offsets=c_offs,
            lengths=c_lens,
            meta=np.array([nc], dtype=np.int32),
            names=arr_names,
        )

    @classmethod
    def intern_pairs(
        cls,
        item_ids: Types.UInt32Array | Sequence[int],
        colors: Types.Int32Array | Sequence[int],
        *,
        n_items: int | None = None,
        num_colors: int | None = None,
        names: Sequence[bytes | str] | Types.BytesArray | None = None,
    ) -> tuple[Types.UInt32Array, ColorSets]:
        r"""Intern `(item_id, color_id)` pairs into per-item `color_ids` and deduplicated `ColorSets` in $O(N + M)$ time.

        Args:
            item_ids: Zero-based item, node, or seed indices.
            colors: Zero-based non-negative color indices paired 1-to-1 with `item_ids`.
            n_items: Total number of items $N$ (`max(item_ids) + 1` when `None`).
            num_colors: Optional minimum total color count $C$.
            names: Optional color names of length $C$.

        Returns:
            Tuple `(color_ids, color_sets)` where `color_ids` has length $N$ and `color_sets`
            stores each unique sorted color subset once.

        Raises:
            ValueError: If `item_ids` and `colors` lengths differ.
        """
        it_arr = np.ascontiguousarray(item_ids, dtype=np.uint32).ravel()
        cl_arr = np.ascontiguousarray(colors, dtype=np.int32).ravel()
        if len(it_arr) != len(cl_arr):
            raise ValueError(f"item_ids length ({len(it_arr)}) must match colors length ({len(cl_arr)}).")
        eff_n = (int(it_arr.max()) + 1 if len(it_arr) > 0 else 0) if n_items is None else max(0, int(n_items))
        min_nc = 0 if num_colors is None else max(0, int(num_colors))
        arr_names, min_nc = cls.coerce_names(names, min_nc)
        nc, cids, cols, c_offs, c_lens = NativeHash.color_sets_from_pairs(eff_n, it_arr, cl_arr, min_nc)
        if len(arr_names) > 0 and len(arr_names) != nc:
            raise ValueError(f"Color names length ({len(arr_names)}) must match num_colors ({nc}).")
        return cids, ColorSets(
            colors=cols,
            offsets=c_offs,
            lengths=c_lens,
            meta=np.array([nc], dtype=np.int32),
            names=arr_names,
        )


# Reusable Coloring Mixin ----------------------------------------------------------------------------------------------
class ColoredBase:
    r"""Zero-slot (`__slots__ = ()`) mixin equipping `Batch`, `RaggedBatch`, and `Graphs` containers with interned colors.

    Subclasses pair a `color_ids` column (per record on a `Batch`, per ragged element in
    `_ragged_fields`, or per graph vertex in `_node_fields`) with a batch-wide shared
    [`ColorSets`][baclib.coloring.ColorSets] table registered via
    `_shared_fields = ("color_sets",)`.
    """

    __slots__ = ()
    _shared_fields: ClassVar[tuple[str, ...]] = ("color_sets",)

    @property
    def color_ids(self) -> Types.UInt32Array:
        r"""Per-item indices into rows of `color_sets`."""
        raise NotImplementedError

    @property
    def color_sets(self) -> ColorSets:
        r"""Batch-wide shared [`ColorSets`][baclib.coloring.ColorSets] table of unique sorted color subsets."""
        raise NotImplementedError

    @property
    def is_colored(self) -> bool:
        r"""Whether this batch carries a non-empty [`ColorSets`][baclib.coloring.ColorSets] table."""
        return len(self.color_sets) > 0 and self.color_sets.num_colors > 0

    @property
    def num_colors(self) -> int:
        r"""Number of distinct reference colors indexed by `color_sets`."""
        return self.color_sets.num_colors

    @property
    def color_names(self) -> Types.BytesArray:
        r"""Optional fixed-width byte names for colors 0 to `num_colors - 1`."""
        return self.color_sets.names

    @property
    def active_color_ids(self) -> Types.UInt32Array:
        r"""Active slice of `color_ids` respecting `RaggedBatch.active_bounds` or `Graphs.node_offsets`."""
        cids = self.color_ids
        if len(cids) == 0:
            return Types.EMPTY_U32
        if "color_ids" in getattr(self, "_ragged_fields_set", ()):
            s, e = getattr(self, "active_bounds", (0, len(cids)))
            return cids[s:e]
        if getattr(self, "_IS_GRAPH_BATCH", False) and "color_ids" in getattr(self, "_node_fields_set", ()):
            no = getattr(self, "node_offsets", Types.EMPTY_U32)
            if len(no) <= 1:
                return Types.EMPTY_U32
            return cids[int(no[0]) : int(no[-1])]
        return cids

    @property
    def item_colors(self) -> ColorSets:
        r"""Expand `active_color_ids` into a per-item [`ColorSets`][baclib.coloring.ColorSets] batch."""
        cids = self.active_color_ids
        if not self.is_colored or len(cids) == 0:
            return ColorSets(meta=self.color_sets.meta, names=self.color_sets.names)
        return self.color_sets[cids.astype(np.int32)]

    def color_counts(self) -> Types.UInt32Array:
        r"""Count how many active items carry each color $c \in [0, C)$ in $O(N + \text{nnz}_{\text{classes}})$ time.

        Aggregates `active_color_ids` multiplicities across deduplicated color-set classes first so
        items sharing a color class collapse in one pass.

        Returns:
            Array of length `self.num_colors` giving item counts per color (empty when uncolored).
        """
        if not self.is_colored:
            return Types.EMPTY_U32
        n_colors = self.num_colors
        cids = self.active_color_ids
        if len(cids) == 0:
            return np.zeros(n_colors, dtype=np.uint32)
        cs = self.color_sets
        n_classes = len(cs)
        valid = cids < np.uint32(n_classes)
        class_w = np.bincount(cids[valid], minlength=n_classes).astype(np.uint64, copy=False)
        s, e = cs.active_bounds
        if e <= s:
            return np.zeros(n_colors, dtype=np.uint32)
        elem_cls = RaggedBatch.expand_offsets_u32(cs.offsets, cs.lengths)
        return np.bincount(
            cs.colors[s:e],
            weights=class_w[elem_cls].astype(np.float64),
            minlength=n_colors,
        ).astype(np.uint32)

    def color_matrix(self) -> CSRMatrix:
        r"""Materialize the `(len(active_color_ids), num_colors)` binary indicator [`CSRMatrix`][baclib.math.sparse.CSRMatrix]."""
        cids = self.active_color_ids
        if not self.is_colored or len(cids) == 0:
            return CSRMatrix.empty(len(cids), self.num_colors)
        return self.item_colors.to_csr()


# Weighted Equivalence Classes -----------------------------------------------------------------------------------------
class EquivalenceClass(ColorSet["EquivalenceClasses"]):
    r"""Zero-copy cursor over one equivalence class (compatible target `colors` + observed `count`)."""

    __slots__ = ()
    _batch: EquivalenceClasses
    count: Column[float] = Column("counts", float)

    def __init__(
        self,
        colors: Types.Int32Array | Sequence[int] = (),
        count: float = 1.0,
        *,
        num_colors: int | None = None,
    ) -> None:
        arr = np.unique(np.asarray(colors, dtype=np.int32).ravel())
        if len(arr) > 0 and int(arr[0]) < 0:
            raise ValueError("Color indices must be non-negative.")
        nc = (int(arr[-1]) + 1 if len(arr) > 0 else 0) if num_colors is None else int(num_colors)
        cnt = float(count)
        self._bind_batch(
            EquivalenceClasses(
                colors=arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(arr)], dtype=np.int32),
                counts=np.array([cnt], dtype=np.float64),
                meta=np.array([max(nc, 0)], dtype=np.int32),
                query_meta=np.array([int(round(cnt)), int(round(cnt))], dtype=np.uint64),
            ),
            0,
        )


class EquivalenceClasses(ColorSets[EquivalenceClass]):
    r"""Ragged table of deduplicated target compatibility sets paired with observed read/template counts.

    Subclasses [`ColorSets`][baclib.coloring.ColorSets] by adding a per-row `counts` vector and
    shared `query_meta` (`[n_queries, n_mapped]`). Produced by
    [`Pseudoaligner`][baclib.seq.kmers.seeds.Pseudoaligner] and
    [`ColoredSketches.pseudoalign`][baclib.seq.kmers.sketches.ColoredSketches.pseudoalign],
    coalesced across streamed [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) chunks via
    [`merge`][baclib.coloring.EquivalenceClasses.merge], and deconvolved into locus or strain
    proportions via [`deconvolve`][baclib.coloring.EquivalenceClasses.deconvolve].

    Attributes:
        counts: Observed query or read multiplicity per equivalence class.
        query_meta: Shared 2-element array storing `[n_queries, n_mapped]`.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("colors",)
    _record_fields: ClassVar[tuple[str, ...]] = ("counts",)
    _shared_fields: ClassVar[tuple[str, ...]] = ("meta", "names", "query_meta")
    _view_type: ClassVar[type[Any] | None] = EquivalenceClass

    counts: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    query_meta: Types.UInt64Array = field(default_factory=lambda: np.zeros(2, dtype=np.uint64))

    def __post_init__(self) -> None:
        n = len(self.offsets)
        if len(self.counts) == 0 and n > 0:
            object.__setattr__(self, "counts", np.ones(n, dtype=np.float64))
        elif len(self.counts) != n:
            raise ValueError(f"EquivalenceClasses.counts length ({len(self.counts)}) must match offsets ({n}).")
        if len(self.query_meta) == 0:
            object.__setattr__(self, "query_meta", np.zeros(2, dtype=np.uint64))
        elif len(self.query_meta) != 2:
            raise ValueError(f"EquivalenceClasses.query_meta must have length 2, got {len(self.query_meta)}.")
        super().__post_init__()

    @property
    def n_queries(self) -> int:
        r"""Total number of input queries processed across all merged chunks."""
        return int(self.query_meta[0])

    @property
    def n_mapped(self) -> int:
        r"""Total number of queries assigned to at least one compatible target."""
        return int(self.query_meta[1])

    @property
    def mapping_rate(self) -> float:
        r"""Fraction of input queries that mapped (`n_mapped / n_queries`, or 0.0 when empty)."""
        return 0.0 if self.n_queries == 0 else float(self.n_mapped) / float(self.n_queries)

    @property
    def total_counts(self) -> float:
        r"""Total summed equivalence-class observation weight."""
        return float(self.counts.sum()) if len(self.counts) > 0 else 0.0

    @classmethod
    def merge(cls, batches: Iterable[Self]) -> Self:
        r"""Coalesce multiple `EquivalenceClasses` chunks (for example from `.stream(...)`) in $O(\text{nnz})$ [Rust](https://www.rust-lang.org/) time.

        Identical target color subsets across chunks are merged into one row with summed
        `counts`, while `n_queries` and `n_mapped` accumulate across all input chunks.

        Args:
            batches: Equivalence-class batches referencing the same target color index.

        Returns:
            Single deduplicated [`EquivalenceClasses`][baclib.coloring.EquivalenceClasses]
            batch preserving target `names` and summed query statistics.
        """
        bs = list(batches)
        if not bs:
            return cls.empty()
        tot_q = sum(b.n_queries for b in bs)
        tot_m = sum(b.n_mapped for b in bs)
        min_nc = max((b.num_colors for b in bs), default=0)
        eff_names = next((b.names for b in bs if len(b.names) > 0), Types.EMPTY_BYTES)
        non_empty = [b for b in bs if len(b) > 0]
        if not non_empty:
            return cls(
                meta=np.array([max(min_nc, len(eff_names))], dtype=np.int32),
                names=eff_names,
                query_meta=np.array([tot_q, tot_m], dtype=np.uint64),
            )
        all_lens = np.concatenate([b.lengths for b in non_empty]).astype(np.int32, copy=False)
        all_offs = cls.lengths_to_offsets(all_lens)
        col_parts = [b.active_colors for b in non_empty if b.total_elements > 0]
        all_cols = np.concatenate(col_parts) if col_parts else Types.EMPTY_I32
        all_cnts = np.concatenate([b.counts for b in non_empty]).astype(np.float64, copy=False)
        nc, m_cols, m_offs, m_lens, m_cnts = NativeHash.equiv_classes_merge(
            all_cols, all_offs, all_lens, all_cnts, max(min_nc, len(eff_names))
        )
        return cls(
            colors=m_cols,
            offsets=m_offs,
            lengths=m_lens,
            counts=m_cnts,
            meta=np.array([nc], dtype=np.int32),
            names=eff_names if len(eff_names) == nc else Types.EMPTY_BYTES,
            query_meta=np.array([tot_q, tot_m], dtype=np.uint64),
        )

    def deconvolve(
        self,
        *,
        col_weights: Types.Float64Array | ArrayLike | None = None,
        prior: float = 1.0,
        solver: DirichletModel.Solver = "em",
        max_iter: int = 200,
        tol: float = 1e-7,
        min_weight: float = 0.0,
        min_llr: float = 0.0,
        bic_prune: bool = False,
    ) -> DeconvolutionResult:
        r"""Estimate target mixture proportions and exposure-normalized rates from equivalence-class counts.

        Builds the binary compatibility matrix via [`to_csr`][baclib.coloring.ColorSets.to_csr]
        and invokes [`DirichletModel.from_reference`][baclib.math.decomposition.DirichletModel.from_reference]
        followed by [`DirichletModel.deconvolve`][baclib.math.decomposition.DirichletModel.deconvolve].

        Args:
            col_weights: Optional positive per-target exposure weights (such as effective locus
                lengths or indexed seed counts).
            prior: Symmetric [Dirichlet](https://en.wikipedia.org/wiki/Dirichlet_distribution)
                concentration parameter $\alpha > 0$.
            solver: Inference method: SQUAREM
                [EM](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) or
                sparse Dirichlet
                [Variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods).
            max_iter: Maximum solver iterations per fit.
            tol: Convergence tolerance on mixture weights.
            min_weight: Post-convergence sparsity floor zeroing negligible non-essential targets.
            min_llr: Minimum log-likelihood (or ELBO) drop required to keep a non-essential component.
            bic_prune: When `True`, apply block-local
                [BIC](https://en.wikipedia.org/wiki/Bayesian_information_criterion) backward
                elimination to prune redundant mosaic components lacking exclusive support.

        Returns:
            Immutable [`DeconvolutionResult`][baclib.math.decomposition.DeconvolutionResult].
        """
        return DirichletModel.from_reference(
            self.to_csr(),
            exposures=col_weights,
            doc_topic_prior=prior,
        ).deconvolve(
            self.counts,
            solver=solver,
            max_iter=max_iter,
            tol=tol,
            min_weight=min_weight,
            min_llr=min_llr,
            bic_prune=bic_prune,
        )
