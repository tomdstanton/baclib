r"""[Rust](https://www.rust-lang.org/)-accelerated delimited-text (TSV / CSV) writer for `Batch` containers and tabular subclasses.

Microbial genomics workflows export [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA)
[`Batch`][baclib.struct.Batch] results (predicted [`Genes`][baclib.seq.gene.Genes],
[`Variants`][baclib.seq.variants.Variants], [`Consequences`][baclib.seq.variants.Consequences],
[`HmmHits`][baclib.seq.align.hmm.HmmHits], [`Clusters`][baclib.math.clustering.Clusters], and
downstream domain tables) into tab-delimited files or Unix pipelines (stdout) for inspection or
downstream tabular analysis.

[`TsvWriter`][baclib.io.tsv.TsvWriter] pairs automatic 1D column discovery (recursively flattening
nested non-ragged `Batch` objects as `<field>_<subcol>` and serializing 1-to-1
[`Alleles`][baclib.seq.variants.Alleles] and [`Cigars`][baclib.seq.align.cigar.Cigars] directly)
with a [Rayon](https://github.com/rayon-rs/rayon)-parallel Rust columnar formatter that writes
typed [NumPy](https://numpy.org/) arrays, fixed-width byte-string arrays, zero-copy ragged byte
tapes, and $O(1)$-memory broadcast constants directly into a single zero-copy buffer in
$O(N \cdot K)$ time.

Domain-specific delimited formats ([`BedWriter`][baclib.io.bed.BedWriter],
[`VcfWriter`][baclib.io.vcf.VcfWriter], and [`PafWriter`][baclib.io.paf.PafWriter]) as well as
downstream multi-row projection writers subclass `TsvWriter` by declaring `COLUMNS` (or overriding
`_default_columns`) and overriding `_extract_columns(batch, names)`.

Formatting conventions:
    - **Booleans**: lowercase `b"true"` or `b"false"`.
    - **Integers**: base-10 ASCII digits for 8- to 64-bit signed and unsigned integers.
    - **Floats**: `na_rep` for NaN and infinity, otherwise fixed-point ASCII with
      `float_precision` decimal digits.
    - **Bytes and strings**: `na_rep` for `None`, trailing `b"\x00"` padding stripped, and embedded
      `b"\t"`, `b"\r"`, `b"\n"`, or interior `b"\x00"` bytes replaced with ASCII space (`b" "`) so
      rows preserve column alignment.
    - **Bitmasks**: [`TsvWriter.format_flags`][baclib.io.tsv.TsvWriter.format_flags] renders
      `IntFlag` arrays as pipe-joined flag names (for example `b"FLAG_A|FLAG_B"` or `b"NONE"`)
      via a cached 256-entry [lookup table](https://en.wikipedia.org/wiki/Lookup_table).

Examples:
    Serialize an `Intervals` batch directly to TSV bytes, select a reordered column subset, and
    stream a `.bacz` store to a compressed `.tsv.zst` file:

    ```python
    from pathlib import Path
    import numpy as np
    from baclib.interval import Intervals, Strand
    from baclib.io.bacz import BaczWriter
    from baclib.io.tsv import TsvWriter

    ivs = Intervals(
        starts=np.array([10, 200], dtype=np.int32),
        ends=np.array([95, 450], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )
    raw = TsvWriter.to_bytes(ivs, columns=["ends", "starts"])
    assert raw == b"ends\tstarts\n95\t10\n450\t200\n"

    store_path = Path("loci.bacz")
    with BaczWriter(store_path, Intervals) as bw:
        bw.write(ivs)
    tsv_path = Path("loci.tsv.zst")
    n_bytes = TsvWriter.from_store(store_path, tsv_path)
    assert n_bytes > 0 and tsv_path.is_file()
    ```
"""

import math
from collections.abc import Buffer, Iterable, Mapping, Sequence
from dataclasses import field, fields
from enum import IntFlag
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar, cast

import numpy as np

from baclib._native.io import NativeIO
from baclib.io.base import BaseWriter, BioFormat
from baclib.seq.align.cigar import Cigars
from baclib.seq.variants import Alleles
from baclib.struct import Batch, RaggedBatch, Struct, View
from baclib.types import Types


class TsvColumn(Struct):
    r"""Pre-packed columnar byte buffer descriptor for [`TsvWriter`][baclib.io.tsv.TsvWriter].

    Allows custom `TsvWriter` subclasses to pass $O(1)$-memory broadcast constants
    ([`TsvWriter.const_column`][baclib.io.tsv.TsvWriter.const_column]), zero-copy ragged byte
    tapes ([`TsvWriter.ragged_column`][baclib.io.tsv.TsvWriter.ragged_column]), or optional
    trailing columns ([`TsvWriter.optional_trailing`][baclib.io.tsv.TsvWriter.optional_trailing])
    directly to the [Rust](https://www.rust-lang.org/) columnar formatter without per-row Python
    allocations.

    Attributes:
        kind: Numeric `NativeIO.TSV_KIND_*` column tag (`NativeIO.TSV_KIND_RAGGED_BYTES` or
            `NativeIO.TSV_KIND_CONST_BYTES`).
        n_rows: Number of logical rows represented by this column.
        values: Contiguous 1D byte payload buffer.
        offsets: Per-row 0-based start offsets into `values` (empty for constant columns).
        lengths: Per-row byte lengths (-1 marks missing values; empty for constant columns).
        omit_if_empty: When `True`, omit both the preceding column separator and cell bytes
            whenever a row is empty or missing.
    """

    kind: int
    n_rows: int
    values: Types.UInt8Array
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    omit_if_empty: bool = False

    def __len__(self) -> int:
        r"""Return the number of logical rows represented by this column."""
        return int(self.n_rows)


class TsvWriter[T: View = View[Any], B: Batch[Any] = Batch[Any]](BaseWriter[T, B]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated delimited-text (TSV / CSV) writer for any `Batch` or domain subclass.

    Works on any [`Batch`][baclib.struct.Batch] or [`RaggedBatch`][baclib.struct.RaggedBatch] by
    auto-discovering flat 1D columns, recursively flattening nested non-ragged `Batch` fields as
    `<field>_<subcol>`, and formatting 1-to-1 [`Alleles`][baclib.seq.variants.Alleles] and
    [`Cigars`][baclib.seq.align.cigar.Cigars] columns directly while skipping raw
    `_ragged_fields`, `offsets`, `_shared_fields`, and `ndim != 1` arrays.

    Domain subclasses (including [`BedWriter`][baclib.io.bed.BedWriter],
    [`VcfWriter`][baclib.io.vcf.VcfWriter], [`PafWriter`][baclib.io.paf.PafWriter], and custom
    secondary-table writers) declare `COLUMNS` (or override `_default_columns`) and override
    `_extract_columns(batch, names)` to compute only requested columns. Emitted row counts are
    derived strictly from the extracted columns rather than `len(batch)`, enabling one-to-many
    secondary-table projections.

    Attributes:
        COLUMNS: Fixed default column schema for subclasses (empty tuple triggers automatic
            field discovery on the input `Batch`).
        sep: Column delimiter bytes.
        na_rep: Missing or non-finite value placeholder bytes.
        float_precision: Number of fixed-point decimal places for floating-point columns (0 to 15).
        include_header: Whether to emit a delimited header row before data rows.
        columns: Resolved or configured output column names, or `None` before auto-discovery on
            the first batch.

    Examples:
        Subclass `TsvWriter` to export derived columns and pipe-joined `IntFlag` labels:

        ```python
        from enum import IntFlag
        import numpy as np
        from baclib.interval import Intervals, Strand
        from baclib.io.tsv import TsvWriter

        class LocusFlag(IntFlag):
            CORE = 1
            PLASMID = 2

        class LocusTsvWriter(TsvWriter):
            COLUMNS = ("start", "length", "flags")

            def _extract_columns(self, batch, names):
                out = {}
                for name in names:
                    if name == "start":
                        out[name] = batch.starts
                    elif name == "length":
                        out[name] = batch.lengths
                    elif name == "flags":
                        out[name] = self.format_flags(
                            np.array([LocusFlag.CORE | LocusFlag.PLASMID, 0], dtype=np.uint8)[: len(batch)],
                            LocusFlag,
                        )
                return out

        ivs = Intervals(
            starts=np.array([0, 50], dtype=np.int32),
            ends=np.array([30, 120], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
        )
        raw = LocusTsvWriter.to_bytes(ivs)
        assert raw == b"start\tlength\tflags\n0\t30\tCORE|PLASMID\n50\t70\tNONE\n"
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.TSV
    COLUMNS: ClassVar[tuple[str, ...]] = ()
    _FLAG_LUT_CACHE: ClassVar[dict[tuple[type[IntFlag], bytes, bytes], tuple[bytes, ...]]] = {}
    _DTYPE_KIND: ClassVar[dict[np.dtype[Any], int]] = {
        np.dtype(np.bool_): NativeIO.TSV_KIND_BOOL,
        np.dtype(np.int8): NativeIO.TSV_KIND_I8,
        np.dtype(np.int16): NativeIO.TSV_KIND_I16,
        np.dtype(np.int32): NativeIO.TSV_KIND_I32,
        np.dtype(np.int64): NativeIO.TSV_KIND_I64,
        np.dtype(np.uint8): NativeIO.TSV_KIND_U8,
        np.dtype(np.uint16): NativeIO.TSV_KIND_U16,
        np.dtype(np.uint32): NativeIO.TSV_KIND_U32,
        np.dtype(np.uint64): NativeIO.TSV_KIND_U64,
        np.dtype(np.float32): NativeIO.TSV_KIND_F32,
        np.dtype(np.float64): NativeIO.TSV_KIND_F64,
    }

    __slots__ = (
        "_requested_columns",
        "_resolved_columns",
        "_include_header",
        "_sep",
        "_na_rep",
        "_float_precision",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        columns: Sequence[str] | None = None,
        header: bool = True,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b"NA",
        float_precision: int = 6,
    ) -> None:
        """Initialize the stateful delimited-text stream writer.

        Args:
            handle: Open writable binary stream receiving serialized tabular bytes.
            columns: Ordered subset of column names to emit. Validated against `_default_columns`
                on initialization (when `COLUMNS` is static) or on the first batch.
            header: When `True`, emit a delimited column header line once before data rows.
            sep: Non-empty column delimiter as bytes or UTF-8 string.
            na_rep: Placeholder token for `None`, NaN, and infinite cells.
            float_precision: Number of fixed-point decimal places for floats (0 to 15).

        Raises:
            ValueError: If `sep` is empty, `float_precision` is outside 0 to 15, or `columns`
                contains an unknown column name for a fixed-schema subclass.
        """
        super().__init__(handle)
        sep_b = self._norm_bytes(sep)
        if not sep_b:
            raise ValueError("sep must be a non-empty delimiter.")
        prec = int(float_precision)
        if not (0 <= prec <= 15):
            raise ValueError(f"float_precision must be in [0, 15], got {prec}.")
        self._sep = sep_b
        self._na_rep = self._norm_bytes(na_rep)
        self._float_precision = prec
        self._include_header = bool(header)
        self._requested_columns: tuple[str, ...] | None = tuple(columns) if columns is not None else None
        self._resolved_columns: tuple[str, ...] | None = None
        if self._requested_columns is not None and (static_cols := self._default_columns(None)):
            self._validate_requested_columns(self._requested_columns, static_cols)
            self._resolved_columns = self._requested_columns

    @property
    def sep(self) -> bytes:
        r"""Column delimiter bytes emitted between adjacent fields."""
        return self._sep

    @property
    def na_rep(self) -> bytes:
        """ASCII/UTF-8 placeholder bytes emitted for `None`, NaN, and infinite cells."""
        return self._na_rep

    @property
    def float_precision(self) -> int:
        r"""Number of fixed-point fractional digits formatted for floating-point columns."""
        return self._float_precision

    @property
    def include_header(self) -> bool:
        r"""Whether a column header line is emitted once before the first data row."""
        return self._include_header

    @property
    def columns(self) -> tuple[str, ...] | None:
        r"""Resolved or configured output column tuple, or `None` prior to auto-discovery."""
        if self._resolved_columns is not None:
            return self._resolved_columns
        if self._requested_columns is not None:
            return self._requested_columns
        if static_cols := self._default_columns(None):
            return static_cols
        return None

    # Column Helper Constructors & Bitmask Formatting ------------------------------------------------------------------
    @classmethod
    def const_column(
        cls,
        value: bytes | str,
        n_rows: int,
        *,
        omit_if_empty: bool = False,
    ) -> TsvColumn:
        r"""Build an $O(1)$-memory broadcast constant byte column repeated across `n_rows`.

        Args:
            value: Constant bytes or UTF-8 string repeated on every row.
            n_rows: Logical row count matching the other columns in the batch.
            omit_if_empty: When `True` and `value` is empty, omit separator and cell on output.

        Returns:
            [`TsvColumn`][baclib.io.tsv.TsvColumn] descriptor backed by
            `NativeIO.TSV_KIND_CONST_BYTES`.
        """
        raw = cls._norm_bytes(value)
        arr = np.frombuffer(raw, dtype=np.uint8).copy() if raw else Types.EMPTY_U8
        return TsvColumn(
            kind=NativeIO.TSV_KIND_CONST_BYTES,
            n_rows=max(0, int(n_rows)),
            values=arr,
            omit_if_empty=bool(omit_if_empty),
        )

    @classmethod
    def ragged_column(
        cls,
        values: Types.UInt8Array,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        *,
        omit_if_empty: bool = False,
    ) -> TsvColumn:
        """Wrap pre-packed ragged UTF-8/ASCII byte buffers into a zero-copy `TsvColumn`.

        Args:
            values: Flat 1D byte buffer containing concatenated cell bytes.
            offsets: Per-row 0-based start offsets into `values`.
            lengths: Per-row byte lengths (-1 marks missing values).
            omit_if_empty: When `True`, omit separator and cell wherever `lengths[i] <= 0`.

        Returns:
            [`TsvColumn`][baclib.io.tsv.TsvColumn] descriptor backed by
            `NativeIO.TSV_KIND_RAGGED_BYTES`.
        """
        return TsvColumn(
            kind=NativeIO.TSV_KIND_RAGGED_BYTES,
            n_rows=len(lengths),
            values=values,
            offsets=offsets,
            lengths=lengths,
            omit_if_empty=bool(omit_if_empty),
        )

    @classmethod
    def optional_trailing(
        cls,
        items: Sequence[bytes | str | None] | Types.BytesArray,
    ) -> TsvColumn:
        """Pack an optional trailing column whose empty or `None` cells omit both separator and value.

        Used by formats such as [`PafWriter`][baclib.io.paf.PafWriter] to emit optional trailing
        SAM tags (such as `b"cg:Z:..."`) only on rows carrying a non-empty tag value.

        Args:
            items: Sequence of optional byte/string tokens or a 1D `BytesArray`.

        Returns:
            [`TsvColumn`][baclib.io.tsv.TsvColumn] descriptor with `omit_if_empty=True`.
        """
        raw_list: Sequence[Any] = items.tolist() if isinstance(items, np.ndarray) else items
        vals, offs, lens = cls._pack_ragged_sequence(raw_list, float_precision=6)
        return cls.ragged_column(vals, offs, lens, omit_if_empty=True)

    @classmethod
    def _build_flag_lut(
        cls,
        flag_cls: type[IntFlag],
        empty: bytes,
        sep: bytes,
    ) -> tuple[bytes, ...]:
        key = (flag_cls, empty, sep)
        if (cached := cls._FLAG_LUT_CACHE.get(key)) is not None:
            return cached
        members = [(int(m.value), m.name.encode("ascii")) for m in flag_cls if m.value and m.name]
        lut = tuple(
            empty if mask == 0 else (sep.join(name for bit, name in members if (mask & bit) == bit) or empty)
            for mask in range(256)
        )
        cls._FLAG_LUT_CACHE[key] = lut
        return lut

    @classmethod
    def format_flags(
        cls,
        values: np.ndarray[Any, np.dtype[np.integer[Any]]] | Sequence[int],
        flag_cls: type[IntFlag],
        *,
        empty: bytes = b"NONE",
        sep: bytes = b"|",
    ) -> list[bytes]:
        r"""Format integer bitmasks as `sep`-joined `IntFlag` member names using a cached 256-entry [lookup table](https://en.wikipedia.org/wiki/Lookup_table).

        Values from 0 to 255 resolve in $O(1)$ time via a per-`(flag_cls, empty, sep)` table;
        masks of 256 or greater fall back to iterating canonical `flag_cls` members.

        Args:
            values: 1D integer [NumPy](https://numpy.org/) array or sequence of bitmasks.
            flag_cls: `IntFlag` subclass defining canonical named bit positions.
            empty: Byte token emitted when a mask is 0.
            sep: Byte delimiter placed between active flag names.

        Returns:
            Formatted ASCII `bytes` labels aligned with `values`.

        Examples:
            ```python
            import numpy as np
            from baclib.io.tsv import TsvWriter
            from baclib.seq.variants import ConsequenceKind

            masks = np.array(
                [0, int(ConsequenceKind.MISSENSE), int(ConsequenceKind.FRAMESHIFT | ConsequenceKind.STOP_GAINED)],
                dtype=np.uint32,
            )
            labels = TsvWriter.format_flags(masks, ConsequenceKind)
            assert labels == [b"NONE", b"MISSENSE", b"FRAMESHIFT|STOP_GAINED"]
            ```
        """
        lut = cls._build_flag_lut(flag_cls, empty, sep)
        raw_vals = values.tolist() if isinstance(values, np.ndarray) else values
        members: list[tuple[int, bytes]] | None = None
        out: list[bytes] = []
        for raw_v in raw_vals:
            mask = int(raw_v)
            if 0 <= mask < 256:
                out.append(lut[mask])
            else:
                if members is None:
                    members = [(int(m.value), m.name.encode("ascii")) for m in flag_cls if m.value and m.name]
                out.append(sep.join(name for bit, name in members if (mask & bit) == bit) or empty)
        return out

    # Subclassing Hooks & Generic Batch Auto-Discovery -----------------------------------------------------------------
    def _preamble(self) -> bytes:
        r"""Optional meta-header bytes emitted once immediately before the column header line."""
        return b""

    @classmethod
    def _discover_batch_columns(cls, batch: Batch[Any], prefix: str = "") -> list[str]:
        out: list[str] = []
        is_ragged = isinstance(batch, RaggedBatch)
        shared = batch._shared_fields
        ragged = batch._ragged_fields if is_ragged else ()
        for f in fields(batch):
            if not f.init or f.name in shared:
                continue
            if is_ragged and (f.name == "offsets" or f.name in ragged):
                continue
            val = getattr(batch, f.name)
            col_name = f"{prefix}{f.name}"
            if isinstance(val, np.ndarray):
                if val.ndim == 1:
                    out.append(col_name)
            elif isinstance(val, (Alleles, Cigars)):
                out.append(col_name)
            elif isinstance(val, Batch) and not isinstance(val, RaggedBatch):
                out.extend(cls._discover_batch_columns(val, prefix=f"{col_name}_"))
        return out

    @classmethod
    def _extract_batch_columns_into(
        cls,
        batch: Batch[Any],
        wanted: set[str],
        out: dict[str, Any],
        prefix: str = "",
    ) -> None:
        is_ragged = isinstance(batch, RaggedBatch)
        shared = batch._shared_fields
        ragged = batch._ragged_fields if is_ragged else ()
        for f in fields(batch):
            if not f.init or f.name in shared:
                continue
            if is_ragged and (f.name == "offsets" or f.name in ragged):
                continue
            val = getattr(batch, f.name)
            col_name = f"{prefix}{f.name}"
            if isinstance(val, np.ndarray):
                if val.ndim == 1 and col_name in wanted:
                    out[col_name] = val
            elif isinstance(val, Alleles):
                if col_name in wanted:
                    out[col_name] = cls.ragged_column(val.values, val.offsets, val.lengths)
            elif isinstance(val, Cigars):
                if col_name in wanted:
                    out[col_name] = val.to_bytes_list()
            elif isinstance(val, Batch) and not isinstance(val, RaggedBatch):
                sub_prefix = f"{col_name}_"
                if any(w.startswith(sub_prefix) for w in wanted):
                    cls._extract_batch_columns_into(val, wanted, out, prefix=sub_prefix)

    def _default_columns(self, batch: Any = None) -> tuple[str, ...]:
        r"""Return the default ordered column schema for this writer or an input `batch`."""
        if self.COLUMNS:
            return self.COLUMNS
        if isinstance(batch, Batch):
            return tuple(self._discover_batch_columns(batch))
        return ()

    def _validate_requested_columns(
        self,
        requested: tuple[str, ...],
        available: tuple[str, ...],
    ) -> None:
        avail_set = set(available)
        if unknown := [c for c in requested if c not in avail_set]:
            raise ValueError(
                f"Unknown column(s) {unknown!r} for {type(self).__name__}; available columns: {list(available)}."
            )

    def _resolve_columns(self, batch: Any = None) -> tuple[str, ...]:
        if self._resolved_columns is not None:
            return self._resolved_columns
        avail = self._default_columns(batch)
        if self._requested_columns is not None:
            if avail:
                self._validate_requested_columns(self._requested_columns, avail)
                self._resolved_columns = self._requested_columns
            return self._requested_columns
        if avail:
            self._resolved_columns = avail
        return avail

    def _extract_columns(self, batch: B, names: tuple[str, ...]) -> Mapping[str, Any]:
        """Extract only the requested `names` columns from `batch` for [Rust](https://www.rust-lang.org/) formatting.

        Subclasses override this hook to compute domain-specific or derived columns lazily and
        may return more or fewer rows than `len(batch)` for secondary-table projections.

        Args:
            batch: Input [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch`
                to project into tabular columns.
            names: Resolved ordered tuple of requested column names.

        Returns:
            Mapping from each column name in `names` to a 1D [NumPy](https://numpy.org/) array,
            `TsvColumn`, `Alleles`, `Cigars`, or Python `Sequence` of equal row length.
        """
        out: dict[str, Any] = {}
        self._extract_batch_columns_into(batch, set(names), out)
        return out

    # Column Coercion & Rust Formatter Bridge --------------------------------------------------------------------------
    @staticmethod
    def _pack_ragged_sequence(
        items: Sequence[Any],
        *,
        float_precision: int,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        n = len(items)
        if n == 0:
            return Types.EMPTY_U8, Types.EMPTY_I32, Types.EMPTY_I32
        if all(type(x) is bytes for x in items):
            lens = np.fromiter((len(x) for x in items), dtype=np.int32, count=n)
            offs = RaggedBatch.lengths_to_offsets(lens)
            joined = b"".join(items)
            vals = np.frombuffer(joined, dtype=np.uint8).copy() if joined else Types.EMPTY_U8
            return vals, offs, lens

        parts: list[bytes] = []
        lens_list: list[int] = []
        offs_list: list[int] = []
        cur_off = 0
        for item in items:
            if item is None:
                offs_list.append(cur_off)
                lens_list.append(-1)
                continue
            if isinstance(item, bytes):
                b = item
            elif isinstance(item, str):
                b = item.encode("utf-8")
            elif isinstance(item, (bool, np.bool_)):
                b = b"true" if bool(item) else b"false"
            elif isinstance(item, (int, np.integer)):
                b = str(int(item)).encode("ascii")
            elif isinstance(item, (float, np.floating)):
                fv = float(item)
                if not math.isfinite(fv):
                    offs_list.append(cur_off)
                    lens_list.append(-1)
                    continue
                b = f"{fv:.{float_precision}f}".encode("ascii")
            elif isinstance(item, (bytearray, memoryview, np.bytes_)):
                b = bytes(item)
            else:
                b = str(item).encode("utf-8")
            parts.append(b)
            offs_list.append(cur_off)
            blen = len(b)
            lens_list.append(blen)
            cur_off += blen

        joined = b"".join(parts)
        vals = np.frombuffer(joined, dtype=np.uint8).copy() if joined else Types.EMPTY_U8
        return vals, np.array(offs_list, dtype=np.int32), np.array(lens_list, dtype=np.int32)

    def _coerce_column(self, col_name: str, col: Any) -> tuple[tuple[int, int, int, int, Any, Any, Any], int]:
        prec = self._float_precision
        if isinstance(col, TsvColumn):
            flags = NativeIO.TSV_FLAG_OMIT_IF_EMPTY if col.omit_if_empty else 0
            if col.kind == NativeIO.TSV_KIND_RAGGED_BYTES:
                return (col.kind, flags, prec, 0, col.values, col.offsets, col.lengths), col.n_rows
            return (col.kind, flags, prec, 0, col.values, None, None), col.n_rows

        if isinstance(col, Alleles):
            return (
                (NativeIO.TSV_KIND_RAGGED_BYTES, 0, prec, 0, col.values, col.offsets, col.lengths),
                len(col),
            )

        if isinstance(col, Cigars):
            vals, offs, lens = self._pack_ragged_sequence(col.to_bytes_list(), float_precision=prec)
            return (NativeIO.TSV_KIND_RAGGED_BYTES, 0, prec, 0, vals, offs, lens), len(lens)

        if isinstance(col, np.ndarray):
            if col.ndim != 1:
                raise ValueError(f"Column {col_name!r} must be 1D, got shape {col.shape}.")
            n = len(col)
            dt = col.dtype
            if dt.kind == "S":
                stride = int(dt.itemsize)
                if stride == 0 or n == 0:
                    return (NativeIO.TSV_KIND_CONST_BYTES, 0, prec, 0, Types.EMPTY_U8, None, None), n
                u8 = np.ascontiguousarray(col).view(np.uint8)
                return (NativeIO.TSV_KIND_FIXED_BYTES, 0, prec, stride, u8, None, None), n
            if dt == np.dtype(np.float16):
                arr32 = np.ascontiguousarray(col, dtype=np.float32)
                return (NativeIO.TSV_KIND_F32, 0, prec, 0, arr32, None, None), n
            native_dt = dt.newbyteorder("=")
            if (kind := self._DTYPE_KIND.get(native_dt)) is not None:
                arr = np.ascontiguousarray(col, dtype=np.uint8 if kind == NativeIO.TSV_KIND_BOOL else native_dt)
                return (kind, 0, prec, 0, arr, None, None), n
            vals, offs, lens = self._pack_ragged_sequence(col.tolist(), float_precision=prec)
            return (NativeIO.TSV_KIND_RAGGED_BYTES, 0, prec, 0, vals, offs, lens), n

        if isinstance(col, Sequence) and not isinstance(col, (bytes, bytearray, str)):
            vals, offs, lens = self._pack_ragged_sequence(col, float_precision=prec)
            return (NativeIO.TSV_KIND_RAGGED_BYTES, 0, prec, 0, vals, offs, lens), len(lens)

        raise TypeError(
            f"Unsupported column value type for {col_name!r}: {type(col).__name__}. "
            "Expected 1D ndarray, TsvColumn, Alleles, Cigars, or Sequence."
        )

    def _format_header_bytes(self, names: tuple[str, ...]) -> bytes:
        pre = self._preamble()
        if not self._include_header or not names:
            return pre
        hdr_line = self._sep.join(n.encode("utf-8") for n in names) + b"\n"
        return pre + hdr_line if pre else hdr_line

    def _format_columns_buffer(self, cols: Mapping[str, Any], names: tuple[str, ...]) -> Buffer:
        if not names:
            return b""
        specs: list[tuple[int, int, int, int, Any, Any, Any]] = []
        n_rows: int | None = None
        for name in names:
            if name not in cols:
                raise KeyError(f"_extract_columns did not return requested column {name!r}.")
            spec, col_len = self._coerce_column(name, cols[name])
            if n_rows is None:
                n_rows = col_len
            elif col_len != n_rows:
                raise ValueError(
                    f"Extracted column {name!r} has length {col_len}, expected {n_rows} to match earlier columns."
                )
            specs.append(spec)
        if not n_rows:
            return b""
        return NativeIO.tsv_format_batch(specs, n_rows, self._sep, self._na_rep, as_buffer=True)

    def _format_batch_buffer(self, batch: B) -> Buffer:
        names = self._resolve_columns(batch)
        if not names or len(batch) == 0:
            return b""
        cols = self._extract_columns(batch, names)
        return self._format_columns_buffer(cols, names)

    def _format_batch(self, batch: B) -> bytes:
        buf = self._format_batch_buffer(batch)
        return buf if isinstance(buf, bytes) else bytes(buf)

    def _format_scalar(self, item: T) -> bytes:
        batch = item._batch[item._index : item._index + 1] if hasattr(item, "_batch") else item.to_batch()
        return self._format_batch(batch)

    def _write_batch(self, batch: Any) -> int:
        written = 0
        names = self._resolve_columns(batch)
        if not self._wrote_header:
            self._wrote_header = True
            if hdr := self._format_header_bytes(names):
                written += self._handle.write(hdr)
        if not names or len(batch) == 0:
            return written
        cols = self._extract_columns(batch, names)
        payload = self._format_columns_buffer(cols, names)
        if memoryview(payload).nbytes > 0:
            written += self._handle.write(payload)
        return written

    def write(self, data: T | B | Iterable[T | B]) -> int:
        """Write a `Batch`, scalar `View`, or iterable of `View` or `Batch` items as delimited rows.

        Emits any preamble and column header once on the first call (even when `data` contains zero
        records), streams iterables of `Batch` chunks in bounded memory, and formats all columns
        through the [Rayon](https://github.com/rayon-rs/rayon)-parallel
        [Rust](https://www.rust-lang.org/) formatter into a zero-copy buffer.

        Args:
            data: [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) `Batch`, single
                `View` cursor, or iterable of `View` cursors or `Batch` chunks.

        Returns:
            Total number of bytes written to the underlying binary stream.
        """
        if self._is_batch(data) or isinstance(data, Batch):
            return self._write_batch(data)
        if self._is_scalar(data) or isinstance(data, View):
            batch = data._batch[data._index : data._index + 1] if hasattr(data, "_batch") else data.to_batch()
            return self._write_batch(batch)

        it = iter(data)
        first = next(it, None)
        if first is None:
            if not self._wrote_header:
                self._wrote_header = True
                names = self._resolve_columns(None)
                if hdr := self._format_header_bytes(names):
                    return self._handle.write(hdr)
            return 0
        if self._is_batch(first) or isinstance(first, Batch):
            total = self._write_batch(first)
            for chunk in it:
                total += self.write(chunk)
            return total
        if isinstance(first, View):
            items = [first, *(cast(Any, x) for x in it)]
            batch_cls = type(first._batch)
            return self._write_batch(batch_cls.from_list(items))
        raise TypeError(f"Unsupported iterable element type for {type(self).__name__}: {type(first).__name__}.")
