r"""[Rust](https://www.rust-lang.org/)-accelerated delimited-text (`TSV` / `CSV`) reader and writer for `Batch` containers and tabular subclasses.

Provides [`TabularReader`][baclib.io.tabular.TabularReader] and
[`TabularWriter`][baclib.io.tabular.TabularWriter] as the symmetric [Rayon](https://github.com/rayon-rs/rayon)-parallel
columnar engine backing delimited biological formats ([`BedReader`][baclib.io.bed.BedReader],
[`BedWriter`][baclib.io.bed.BedWriter], [`PafReader`][baclib.io.paf.PafReader],
[`PafWriter`][baclib.io.paf.PafWriter], [`VcfWriter`][baclib.io.vcf.VcfWriter]) as well as
tabular client payloads (`UniProtEntries`, `KeggPairs`, `KeggOrganisms`, `SchemeProfiles`, and
`DistanceMatrices` CSV exports).

Examples:
    Serialize an `Intervals` batch to TSV bytes, parse typed columns directly with
    `TabularReader.parse_columns`, and stream a `.bacz` store to compressed `.tsv.zst`:

    ```python
    from pathlib import Path
    import numpy as np
    from baclib.interval import Intervals, Strand
    from baclib.io.bacz import BaczWriter
    from baclib.io.tabular import TabularReader, TabularSpec, TabularWriter

    ivs = Intervals(
        starts=np.array([10, 200], dtype=np.int32),
        ends=np.array([95, 450], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )
    raw = TabularWriter.to_bytes(ivs, columns=["ends", "starts"])
    assert raw == b"ends\tstarts\n95\t10\n450\t200\n"

    n_rows, _, (ends_arr, starts_arr) = TabularReader.parse_columns(
        raw,
        (TabularSpec.col(0, np.int32), TabularSpec.col(1, np.int32)),
        skip_header=True,
    )
    assert n_rows == 2 and starts_arr.tolist() == [10, 200] and ends_arr.tolist() == [95, 450]

    store_path = Path("loci.bacz")
    with BaczWriter(store_path, Intervals) as bw:
        bw.write(ivs)
    tsv_path = Path("loci.tsv.zst")
    n_bytes = TabularWriter.from_store(store_path, tsv_path)
    assert n_bytes > 0 and tsv_path.is_file()
    ```
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Buffer, Mapping, Sequence
from dataclasses import field, fields
from enum import IntFlag
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar, Self, TypeIs, cast

import numpy as np

from baclib._native.io import NativeIO
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.align.cigar import Cigars
from baclib.seq.variants import Alleles
from baclib.struct import Batch, RaggedBatch, Struct, View
from baclib.types import Types


class TabularColumn(Struct):
    r"""Pre-packed columnar byte buffer descriptor for [`TabularWriter`][baclib.io.tabular.TabularWriter].

    Allows custom `TabularWriter` subclasses to pass $O(1)$-memory broadcast constants
    ([`TabularWriter.const_column`][baclib.io.tabular.TabularWriter.const_column]), zero-copy ragged byte
    tapes ([`TabularWriter.ragged_column`][baclib.io.tabular.TabularWriter.ragged_column]), or optional
    trailing columns ([`TabularWriter.optional_trailing`][baclib.io.tabular.TabularWriter.optional_trailing])
    directly to the [Rust](https://www.rust-lang.org/) columnar formatter without per-row Python
    allocations.

    Attributes:
        kind: Numeric `NativeIO.TABULAR_KIND_*` column tag (`TABULAR_KIND_RAGGED_BYTES` or
            `TABULAR_KIND_CONST_BYTES`).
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


class TabularSpec(Struct):
    r"""Declarative column extraction descriptor for [`TabularReader`][baclib.io.tabular.TabularReader].

    Describes either a fixed positional column ([`TabularSpec.col`][baclib.io.tabular.TabularSpec.col])
    or a prefix-matched trailing tag column ([`TabularSpec.tag`][baclib.io.tabular.TabularSpec.tag],
    such as PAF `b"NM:i:"`, `b"AS:i:"`, or zero-copy span `b"cg:Z:"`) parsed in parallel by Rust.

    Attributes:
        kind: Numeric `NativeIO.TABULAR_KIND_*` tag specifying the target output representation.
        col_idx: Zero-based positional column index, or starting column index for prefix tags.
        flags: Bitmask of `NativeIO.TABULAR_PARSE_*` flags.
        prefix: Leading tag bytes matched when `TABULAR_PARSE_PREFIX` is set.
        default_int: Fallback integer emitted for optional missing numeric cells.
        default_float: Fallback float emitted for optional missing floating-point cells.
    """

    BYTES: ClassVar[int] = NativeIO.TABULAR_KIND_FIXED_BYTES
    RAGGED: ClassVar[int] = NativeIO.TABULAR_KIND_RAGGED_BYTES
    SPANS: ClassVar[int] = NativeIO.TABULAR_KIND_SPANS
    _DTYPE_TO_KIND: ClassVar[dict[Any, int]] = {
        bool: NativeIO.TABULAR_KIND_BOOL,
        np.bool_: NativeIO.TABULAR_KIND_BOOL,
        np.int8: NativeIO.TABULAR_KIND_I8,
        np.int16: NativeIO.TABULAR_KIND_I16,
        int: NativeIO.TABULAR_KIND_I32,
        np.int32: NativeIO.TABULAR_KIND_I32,
        np.int64: NativeIO.TABULAR_KIND_I64,
        np.uint8: NativeIO.TABULAR_KIND_U8,
        np.uint16: NativeIO.TABULAR_KIND_U16,
        np.uint32: NativeIO.TABULAR_KIND_U32,
        np.uint64: NativeIO.TABULAR_KIND_U64,
        np.float32: NativeIO.TABULAR_KIND_F32,
        float: NativeIO.TABULAR_KIND_F64,
        np.float64: NativeIO.TABULAR_KIND_F64,
        bytes: NativeIO.TABULAR_KIND_FIXED_BYTES,
    }

    kind: int
    col_idx: int
    flags: int = 0
    prefix: bytes = b""
    default_int: int = 0
    default_float: float = float("nan")

    @classmethod
    def _resolve_kind(cls, kind: Any) -> int:
        if isinstance(kind, int) and not isinstance(kind, bool):
            return int(kind)
        if (mapped := cls._DTYPE_TO_KIND.get(kind)) is not None:
            return mapped
        try:
            dt = np.dtype(kind)
            if dt.kind == "S":
                return NativeIO.TABULAR_KIND_FIXED_BYTES
            if (mapped := cls._DTYPE_TO_KIND.get(dt.type)) is not None:
                return mapped
        except TypeError:
            pass
        raise TypeError(f"Unsupported TabularSpec column kind: {kind!r}.")

    @classmethod
    def col(
        cls,
        col_idx: int,
        kind: Any,
        *,
        optional: bool = False,
        default_int: int = 0,
        default_float: float = float("nan"),
        upper: bool = False,
        first_token: bool = False,
        track_present: bool = False,
    ) -> Self:
        r"""Build a positional column extraction descriptor for column `col_idx`."""
        flags = 0
        if optional:
            flags |= NativeIO.TABULAR_PARSE_OPTIONAL
        if upper:
            flags |= NativeIO.TABULAR_PARSE_UPPER
        if first_token:
            flags |= NativeIO.TABULAR_PARSE_FIRST_TOKEN
        if track_present:
            flags |= NativeIO.TABULAR_PARSE_TRACK_PRESENT
        return cls(
            kind=cls._resolve_kind(kind),
            col_idx=int(col_idx),
            flags=flags,
            default_int=int(default_int),
            default_float=float(default_float),
        )

    @classmethod
    def tag(
        cls,
        prefix: bytes,
        kind: Any,
        *,
        start_col: int = 12,
        default_int: int = 0,
        default_float: float = float("nan"),
        track_present: bool = False,
    ) -> Self:
        r"""Build a prefix-matched trailing tag descriptor scanned from `start_col` onward."""
        flags = NativeIO.TABULAR_PARSE_PREFIX | NativeIO.TABULAR_PARSE_OPTIONAL
        if track_present:
            flags |= NativeIO.TABULAR_PARSE_TRACK_PRESENT
        return cls(
            kind=cls._resolve_kind(kind),
            col_idx=int(start_col),
            flags=flags,
            prefix=bytes(prefix),
            default_int=int(default_int),
            default_float=float(default_float),
        )


class TabularReader[T: View = View[Any], B: Batch[Any] = Batch[Any]](BaseReader[T, B], ABC):
    r"""Abstract [Rust](https://www.rust-lang.org/)-accelerated delimited-text (`TSV` / `CSV`) stream and batch reader.

    Subclasses (such as [`BedReader`][baclib.io.bed.BedReader] and
    [`PafReader`][baclib.io.paf.PafReader]) declare `SPECS`, `SEP`, `MIN_COLS`,
    `COMMENT_PREFIXES`, and `SKIP_HEADER`, then implement `_build_batch(raw_u8, cols)` to
    assemble their domain [`Batch`][baclib.struct.Batch] directly from the
    [Rayon](https://github.com/rayon-rs/rayon)-parsed [NumPy](https://numpy.org/) columns.

    Standalone tabular payloads (such as client TSV/CSV responses) can also invoke
    [`TabularReader.parse_columns`][baclib.io.tabular.TabularReader.parse_columns] or
    [`TabularReader.parse_grid`][baclib.io.tabular.TabularReader.parse_grid] directly without
    subclassing.
    """

    SEP: ClassVar[bytes] = b"\t"
    SKIP_HEADER: ClassVar[bool] = False
    MIN_COLS: ClassVar[int] = 1
    COMMENT_PREFIXES: ClassVar[tuple[bytes, ...]] = (b"#",)
    SPECS: ClassVar[tuple[TabularSpec, ...]] = ()

    __slots__ = ()

    @staticmethod
    def _as_u8(raw: Buffer) -> Types.UInt8Array:
        if isinstance(raw, np.ndarray) and raw.dtype == np.uint8 and raw.ndim == 1 and raw.flags.c_contiguous:
            return raw
        return np.frombuffer(raw, dtype=np.uint8)

    @classmethod
    def parse_columns(
        cls,
        raw: Buffer,
        specs: Sequence[TabularSpec],
        *,
        sep: bytes | None = None,
        skip_header: bool | None = None,
        min_cols: int | None = None,
        comment_prefixes: Sequence[bytes] | None = None,
        limit: int | None = None,
    ) -> tuple[int, Types.UInt8Array, tuple[Any, ...]]:
        r"""Parse typed positional and prefix-tag columns in parallel via Rust.

        Args:
            raw: Uncompressed delimited-text PEP 688 byte buffer.
            specs: Ordered [`TabularSpec`][baclib.io.tabular.TabularSpec] column descriptors.
            sep: Single-byte column delimiter (defaults to `cls.SEP`, i.e. `b"\t"`).
            skip_header: Skip the first non-blank, non-comment line when `True`.
            min_cols: Minimum required delimiter-separated columns per data row.
            comment_prefixes: Line prefixes (after optional leading whitespace) skipped before parsing.
            limit: Maximum number of data rows to parse (`None` parses all rows).

        Returns:
            Tuple `(n_rows, raw_u8, decoded_columns)` where `raw_u8` is a zero-copy 1D byte view
            over `raw` (used by `TabularSpec.SPANS` consumers such as `Cigars.parse_spans`).

        Raises:
            ValueError: If `sep` is not a single byte, a data row has fewer than `min_cols`
                columns, or a required numeric cell fails to parse.
        """
        eff_sep = cls.SEP if sep is None else sep
        if len(eff_sep) != 1:
            raise ValueError(f"TabularReader sep must be a single byte, got {eff_sep!r}.")
        eff_skip = cls.SKIP_HEADER if skip_header is None else bool(skip_header)
        eff_min = cls.MIN_COLS if min_cols is None else int(min_cols)
        eff_comments = cls.COMMENT_PREFIXES if comment_prefixes is None else tuple(comment_prefixes)
        u8 = cls._as_u8(raw)
        if len(u8) == 0 or (limit is not None and limit <= 0):
            empty_cols = tuple(cls._empty_for_spec(sp) for sp in specs)
            return 0, u8, empty_cols
        raw_specs = tuple((sp.kind, sp.flags, sp.col_idx, sp.prefix, sp.default_int, sp.default_float) for sp in specs)
        comments_blob = b"\n".join(p for p in eff_comments if p)
        status, n_rows, cols = NativeIO.tabular_parse(
            u8,
            eff_sep[0],
            eff_skip,
            eff_min,
            0 if limit is None else int(limit),
            comments_blob,
            raw_specs,
        )
        if status == NativeIO.TABULAR_STATUS_MIN_COLS:
            raise ValueError(f"Malformed delimited line with fewer than {eff_min} columns.")
        if status != NativeIO.TABULAR_STATUS_OK:
            raise ValueError("Failed to parse typed value in delimited text buffer.")
        return n_rows, u8, cols

    @staticmethod
    def _empty_for_spec(sp: TabularSpec) -> Any:
        if sp.kind < len(NativeIO._TABULAR_PRIM_DTYPES):
            val: Any = np.empty(0, dtype=NativeIO._TABULAR_PRIM_DTYPES[sp.kind])
        elif sp.kind == NativeIO.TABULAR_KIND_FIXED_BYTES:
            val = Types.EMPTY_BYTES
        elif sp.kind == NativeIO.TABULAR_KIND_RAGGED_BYTES:
            val = (Types.EMPTY_U8, Types.EMPTY_I32, Types.EMPTY_I32)
        else:
            val = (Types.EMPTY_I32, Types.EMPTY_I32)
        return (val, Types.EMPTY_BOOL) if (sp.flags & NativeIO.TABULAR_PARSE_TRACK_PRESENT) else val

    @classmethod
    def parse_grid(
        cls,
        raw: Buffer,
        *,
        sep: bytes = b"\t",
        comment_prefix: bytes = b"#",
        has_header: bool = True,
        has_row_ids: bool = True,
        as_float: bool = False,
    ) -> tuple[Types.BytesArray, Types.BytesArray, np.ndarray[Any, Any]]:
        r"""Parse a rectangular delimited 2D byte or `float64` matrix in parallel via Rust.

        Args:
            raw: Uncompressed delimited-text PEP 688 byte buffer.
            sep: Single-byte column delimiter.
            comment_prefix: Single-byte comment line prefix (`b""` disables comment filtering).
            has_header: When `True`, decode the first non-comment row as column headers (skipping
                column 0 when `has_row_ids=True` so `headers` aligns 1-to-1 with value columns).
            has_row_ids: When `True`, decode column 0 of each data row into `row_ids`.
            as_float: When `True`, parse value cells into a 2D `Float64Array` (`NaN` on empty);
                when `False`, pack value cells into a 2D fixed-width `BytesArray`.

        Returns:
            Tuple `(headers, row_ids, values)` of contiguous read-only arrays.

        Raises:
            ValueError: If `sep` is not 1 byte or `comment_prefix` is longer than 1 byte.
        """
        if len(sep) != 1:
            raise ValueError(f"TabularReader sep must be a single byte, got {sep!r}.")
        if len(comment_prefix) > 1:
            raise ValueError(f"comment_prefix must be empty or 1 byte, got {comment_prefix!r}.")
        u8 = cls._as_u8(raw)
        if len(u8) == 0:
            empty_grid: np.ndarray[Any, Any] = np.empty((0, 0), dtype=np.float64 if as_float else "|S1")
            return Types.EMPTY_BYTES, Types.EMPTY_BYTES, empty_grid
        return NativeIO.tabular_parse_grid(
            u8,
            sep[0],
            comment_prefix[0] if comment_prefix else 0,
            has_header,
            has_row_ids,
            as_float,
        )

    @abstractmethod
    def _build_batch(self, raw_u8: Types.UInt8Array, n_rows: int, cols: tuple[Any, ...]) -> B:
        r"""Assemble a concrete `Batch` from Rayon-parsed columns."""

    def _parse_raw_bytes(self, raw: Buffer, *, limit: int | None = None) -> B:
        n_rows, raw_u8, cols = self.parse_columns(raw, self.SPECS, limit=limit)
        return self._build_batch(raw_u8, n_rows, cols)

    def _pull_chunk_batch(self) -> B | None:
        while (block := self._pull_line_chunk_bytes()) is not None:
            if len(batch := self._parse_raw_bytes(block)) > 0:
                return batch
        return None


class TabularWriter[T: View = View[Any], B: Batch[Any] = Batch[Any]](BaseWriter[T, B]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated delimited-text (`TSV` / `CSV`) writer for any `Batch` or domain subclass.

    Works on any [`Batch`][baclib.struct.Batch] or [`RaggedBatch`][baclib.struct.RaggedBatch] by
    auto-discovering flat 1D columns, recursively flattening nested non-ragged `Batch` fields as
    `<field>_<subcol>`, and formatting 1-to-1 [`Alleles`][baclib.seq.variants.Alleles] and
    [`Cigars`][baclib.seq.align.cigar.Cigars] columns directly while skipping raw
    `_ragged_fields`, `offsets`, `_shared_fields`, and `ndim != 1` arrays.

    Domain subclasses ([`BedWriter`][baclib.io.bed.BedWriter],
    [`VcfWriter`][baclib.io.vcf.VcfWriter], [`PafWriter`][baclib.io.paf.PafWriter], and custom
    secondary-table writers) declare `COLUMNS` (or override `_default_columns`) and override
    `_extract_columns(batch, names)` to compute only requested columns.

    Attributes:
        COLUMNS: Fixed default column schema for subclasses (empty tuple triggers automatic
            field discovery on the input `Batch`).
        sep: Column delimiter bytes.
        na_rep: Missing or non-finite value placeholder bytes.
        float_precision: Number of fixed-point decimal places for floating-point columns (0 to 15).
        header: Whether to emit a delimited header row before data rows.
        columns: Resolved or configured output column names, or `None` before auto-discovery on
            the first batch.

    Examples:
        Subclass `TabularWriter` to export derived columns and pipe-joined `IntFlag` labels:

        ```python
        from enum import IntFlag
        import numpy as np
        from baclib.interval import Intervals, Strand
        from baclib.io.tabular import TabularWriter

        class LocusFlag(IntFlag):
            CORE = 1
            PLASMID = 2

        class LocusTabularWriter(TabularWriter):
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
        raw = LocusTabularWriter.to_bytes(ivs)
        assert raw == b"start\tlength\tflags\n0\t30\tCORE|PLASMID\n50\t70\tNONE\n"
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.TABULAR
    COLUMNS: ClassVar[tuple[str, ...]] = ()
    _FLAG_LUT_CACHE: ClassVar[dict[tuple[type[IntFlag], bytes, bytes], tuple[bytes, ...]]] = {}
    _DTYPE_KIND: ClassVar[dict[np.dtype[Any], int]] = {
        np.dtype(np.bool_): NativeIO.TABULAR_KIND_BOOL,
        np.dtype(np.int8): NativeIO.TABULAR_KIND_I8,
        np.dtype(np.int16): NativeIO.TABULAR_KIND_I16,
        np.dtype(np.int32): NativeIO.TABULAR_KIND_I32,
        np.dtype(np.int64): NativeIO.TABULAR_KIND_I64,
        np.dtype(np.uint8): NativeIO.TABULAR_KIND_U8,
        np.dtype(np.uint16): NativeIO.TABULAR_KIND_U16,
        np.dtype(np.uint32): NativeIO.TABULAR_KIND_U32,
        np.dtype(np.uint64): NativeIO.TABULAR_KIND_U64,
        np.dtype(np.float32): NativeIO.TABULAR_KIND_F32,
        np.dtype(np.float64): NativeIO.TABULAR_KIND_F64,
    }

    __slots__ = (
        "_requested_columns",
        "_resolved_columns",
        "_with_header",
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
            columns: Ordered subset of column names to emit.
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
        self._with_header = bool(header)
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
    def header(self) -> bool:
        r"""Whether a column header line is emitted once before the first data row."""
        return self._with_header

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
    ) -> TabularColumn:
        r"""Build an $O(1)$-memory broadcast constant byte column repeated across `n_rows`."""
        raw = cls._norm_bytes(value)
        arr = np.frombuffer(raw, dtype=np.uint8).copy() if raw else Types.EMPTY_U8
        return TabularColumn(
            kind=NativeIO.TABULAR_KIND_CONST_BYTES,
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
    ) -> TabularColumn:
        """Wrap pre-packed ragged UTF-8/ASCII byte buffers into a zero-copy `TabularColumn`."""
        return TabularColumn(
            kind=NativeIO.TABULAR_KIND_RAGGED_BYTES,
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
    ) -> TabularColumn:
        """Pack an optional trailing column whose empty or `None` cells omit both separator and value."""
        raw_list: Sequence[Any] = items.tolist() if isinstance(items, np.ndarray) else items
        vals, offs, lens = cls._pack_ragged_sequence(raw_list, float_precision=6)
        return cls.ragged_column(vals, offs, lens, omit_if_empty=True)

    @classmethod
    def _build_flag_lut(cls, flag_cls: type[IntFlag], empty: bytes, sep: bytes) -> tuple[bytes, ...]:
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
        r"""Format integer bitmasks as `sep`-joined `IntFlag` member names using a cached 256-entry lookup table.

        Examples:
            ```python
            import numpy as np
            from baclib.io.tabular import TabularWriter
            from baclib.seq.variants import ConsequenceKind

            masks = np.array(
                [0, int(ConsequenceKind.MISSENSE), int(ConsequenceKind.FRAMESHIFT | ConsequenceKind.STOP_GAINED)],
                dtype=np.uint32,
            )
            labels = TabularWriter.format_flags(masks, ConsequenceKind)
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

    def _validate_requested_columns(self, requested: tuple[str, ...], available: tuple[str, ...]) -> None:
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
        """Extract only the requested `names` columns from `batch` for Rust formatting."""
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
        if isinstance(col, TabularColumn):
            flags = NativeIO.TABULAR_FLAG_OMIT_IF_EMPTY if col.omit_if_empty else 0
            if col.kind == NativeIO.TABULAR_KIND_RAGGED_BYTES:
                return (col.kind, flags, prec, 0, col.values, col.offsets, col.lengths), col.n_rows
            return (col.kind, flags, prec, 0, col.values, None, None), col.n_rows

        if isinstance(col, Alleles):
            return (
                (NativeIO.TABULAR_KIND_RAGGED_BYTES, 0, prec, 0, col.values, col.offsets, col.lengths),
                len(col),
            )

        if isinstance(col, Cigars):
            vals, offs, lens = self._pack_ragged_sequence(col.to_bytes_list(), float_precision=prec)
            return (NativeIO.TABULAR_KIND_RAGGED_BYTES, 0, prec, 0, vals, offs, lens), len(lens)

        if isinstance(col, np.ndarray):
            if col.ndim != 1:
                raise ValueError(f"Column {col_name!r} must be 1D, got shape {col.shape}.")
            n = len(col)
            dt = col.dtype
            if dt.kind == "S":
                stride = int(dt.itemsize)
                if stride == 0 or n == 0:
                    return (NativeIO.TABULAR_KIND_CONST_BYTES, 0, prec, 0, Types.EMPTY_U8, None, None), n
                u8 = np.ascontiguousarray(col).view(np.uint8)
                return (NativeIO.TABULAR_KIND_FIXED_BYTES, 0, prec, stride, u8, None, None), n
            if dt == np.dtype(np.float16):
                arr32 = np.ascontiguousarray(col, dtype=np.float32)
                return (NativeIO.TABULAR_KIND_F32, 0, prec, 0, arr32, None, None), n
            native_dt = dt.newbyteorder("=")
            if (kind := self._DTYPE_KIND.get(native_dt)) is not None:
                arr = np.ascontiguousarray(col, dtype=np.uint8 if kind == NativeIO.TABULAR_KIND_BOOL else native_dt)
                return (kind, 0, prec, 0, arr, None, None), n
            vals, offs, lens = self._pack_ragged_sequence(col.tolist(), float_precision=prec)
            return (NativeIO.TABULAR_KIND_RAGGED_BYTES, 0, prec, 0, vals, offs, lens), n

        if isinstance(col, Sequence) and not isinstance(col, (bytes, bytearray, str)):
            vals, offs, lens = self._pack_ragged_sequence(col, float_precision=prec)
            return (NativeIO.TABULAR_KIND_RAGGED_BYTES, 0, prec, 0, vals, offs, lens), len(lens)

        raise TypeError(
            f"Unsupported column value type for {col_name!r}: {type(col).__name__}. "
            "Expected 1D ndarray, TabularColumn, Alleles, Cigars, or Sequence."
        )

    def _format_header_bytes(self, names: tuple[str, ...]) -> bytes:
        pre = self._preamble()
        if not self._with_header or not names:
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
        return NativeIO.tabular_format_batch(specs, n_rows, self._sep, self._na_rep, as_buffer=True)

    def _format_batch_buffer(self, batch: B) -> Buffer:
        names = self._resolve_columns(batch)
        if not names or len(batch) == 0:
            return b""
        cols = self._extract_columns(batch, names)
        return self._format_columns_buffer(cols, names)

    def _is_batch(self, data: object) -> TypeIs[B]:
        return isinstance(data, Batch)

    def _is_scalar(self, data: object) -> TypeIs[T]:
        return isinstance(data, View)

    def _write_batch(self, batch: B) -> int:
        written = 0
        names = self._resolve_columns(batch)
        if not self._wrote_header:
            self._wrote_header = True
            if hdr := self._format_header_bytes(names):
                written += self._write_raw_buf(hdr)
        if not names or len(batch) == 0:
            return written
        cols = self._extract_columns(batch, names)
        payload = self._format_columns_buffer(cols, names)
        written += self._write_raw_buf(payload)
        return written

    def _write_scalar(self, item: T) -> int:
        return self._write_batch(cast(B, item.to_batch()))

    def _write_empty_iterable(self) -> int:
        if not self._wrote_header:
            self._wrote_header = True
            names = self._resolve_columns(None)
            if hdr := self._format_header_bytes(names):
                return self._write_raw_buf(hdr)
        return 0
