r"""Pickle-free `.bacz` binary container wire format and columnar Row-Group codec (`BaczCodec`).

Standard Python serialization (`pickle`) executes arbitrary code on load and cannot slice
individual columns or records out of multi-gigabyte bacterial genome tables without
deserializing the entire object graph. The `.bacz` format is a self-describing, pickle-free,
single-file binary container designed for both immutable [`Struct`][baclib.struct.Struct]
snapshots and Parquet-style columnar [`Batch`][baclib.struct.Batch] archives backing
[`BatchStore`][baclib.io.store.BatchStore] and [`BatchWriter`][baclib.io.store.BatchWriter].

### Logical Wire Layout

An uncompressed `.bacz` byte stream has four contiguous regions (optionally wrapped as a
whole in RFC-8878 multi-frame Seekable Zstandard with `0x8F92EAB1` seek table when compressed):

```text
+-----------------------+-----------------------------------+----------------------+-------------------+
| Header (8 B)          | 8-Byte Aligned Payload Blocks     | Binary Footer        | Trailer (16 B)    |
| b"BACZ\x01\x00\x00\x00"| (Row-Group column buffers or      | [mode: u8]           | <Q footer_off     |
|                       |  ndarray blobs padded via         | MODE_STRUCT (0) or   | <I footer_len     |
|                       |  (-off) & 7 to 64-bit boundaries) | MODE_BATCH (1)       | <4s b"BACZ"       |
+-----------------------+-----------------------------------+----------------------+-------------------+
```

- **Zero-copy 8-byte alignment**: Every array and column payload block is padded to an 8-byte
  (64-bit) boundary in the logical stream and normalized to little-endian byte order so
  uncompressed `.bacz` files can be `mmap`-ed directly into read-only NumPy views without
  copying or alignment faults.
- **Compressed random access vs. `mmap`**: When `compress=False`, readers map the file via OS
  `mmap` and read column slices at memory bandwidth; when `compress=True`, the logical stream
  is wrapped in independent Seekable Zstandard frames so
  [`BatchStore`][baclib.io.store.BatchStore] reads only the 8-byte header, 16-byte trailer,
  footer frame, and touched column frames in $O(\log F)$ seek-table lookups.
- **Variable-width byte-string packing**: NumPy fixed-width `|S` columns (such as contig IDs)
  are decomposed into `.__bytes__`, `.__offsets__`, and `.__lengths__` streams per Row Group
  so an unusually long sequence identifier in one Row Group never inflates fixed-width padding
  across the rest of the cohort.
- **Two archive modes**:
  - `MODE_STRUCT (0)`: Recursive tagged value graph (tags `0`–`12`) encoding Python scalars,
    `IntEnum`s, classes, NumPy scalars/arrays, tuples, and nested `Struct` instances.
  - `MODE_BATCH (1)`: Row-Group columnar layout supporting dense `Batch`, `RaggedBatch`, and
    CSR `GraphBatch` hierarchies via a compact `uint64[n_rg, n_streams, 2]` `(offset, count)`
    stream table.

Examples:
    Round-trip a `Seqs` batch through both uncompressed (inspecting the `BACZ\x01` header and
    16-byte trailer) and Seekable-Zstandard compressed `.bacz` wire payloads:

    ```python
    from baclib.io.bacz import BaczCodec
    from baclib.seq.models import Seqs

    seqs = Seqs.from_parts(
        [b"NC_000913.3_dnaA", b"NC_000913.3_recA"],
        [b"ATGTCACTTTCG", b"ATGGCTATCGAC"],
    )

    raw = BaczCodec.encode_bytes(seqs, compress=False)
    assert raw[:8] == BaczCodec.BACZ_MAGIC
    footer_off, footer_len = BaczCodec.parse_trailer(len(raw), raw[-16:])
    assert footer_off + footer_len + 16 == len(raw)
    assert BaczCodec.decode_bytes(raw, Seqs).ids.tolist() == seqs.ids.tolist()

    zst = BaczCodec.encode_bytes(seqs, compress=True)
    assert zst[:4] == BaczCodec.ZSTD_MAGIC
    assert BaczCodec.decode_bytes(zst, Seqs).lengths.tolist() == [12, 12]
    ```
"""

import importlib
import struct as binstruct
from collections.abc import Buffer, Callable
from dataclasses import MISSING, fields
from enum import IntEnum
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import Native
from baclib._native.zstd import NativeZstd
from baclib.types import Types


@final
class BaczCodec:
    r"""Static namespace implementing the pickle-free `.bacz` binary wire protocol.

    Provides low-level schema flattening, Row-Group column emission, binary footer packing and
    unpacking, recursive tagged `Struct` value encoding, and one-shot `bytes` round-tripping
    used by [`Struct.to_bytes`][baclib.struct.Struct.to_bytes],
    [`BatchWriter`][baclib.io.store.BatchWriter], and
    [`BatchStore`][baclib.io.store.BatchStore].

    Attributes:
        ZSTD_MAGIC: 4-byte RFC-8878 Zstandard frame magic (`b"\x28\xb5\x2f\xfd"`).
        BACZ_MAGIC: 8-byte uncompressed `.bacz` v1 file header (`b"BACZ\x01\x00\x00\x00"`).
        TRAILER_MAGIC: 4-byte ASCII magic (`b"BACZ"`) terminating the 16-byte `<QI4s` trailer.
        MODE_STRUCT: Footer mode byte (`0`) for scalar or composite `Struct` snapshots.
        MODE_BATCH: Footer mode byte (`1`) for Parquet-style Row-Group columnar `Batch` files.
        MAX_CHUNK_U32: Maximum single range-gather span (`1 << 30` = 1 GiB) keeping `uint32`
            byte lengths safe from overflow when reading slices larger than 4 GiB.
    """

    ZSTD_MAGIC: ClassVar[bytes] = b"\x28\xb5\x2f\xfd"
    BACZ_MAGIC: ClassVar[bytes] = b"BACZ\x01\x00\x00\x00"
    TRAILER_MAGIC: ClassVar[bytes] = b"BACZ"
    MODE_STRUCT: ClassVar[int] = 0
    MODE_BATCH: ClassVar[int] = 1
    MAX_CHUNK_U32: ClassVar[int] = 1 << 30

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        """Forbid instantiation of the static `BaczCodec` namespace."""
        raise TypeError("BaczCodec is a static namespace class and cannot be instantiated.")

    @staticmethod
    def resolve_qualname(spec: str) -> type[Any]:
        """Import and resolve a `'module:QualName'` class specification stored in a `.bacz` footer.

        Args:
            spec: Module and qualified class name separated by `":"` (for example
                `"baclib.seq.models:Seqs"`).

        Returns:
            Resolved Python `type` object.

        Raises:
            TypeError: If the resolved attribute is not a class.
        """
        mod_name, qualname = spec.split(":", 1)
        obj: Any = importlib.import_module(mod_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        if not isinstance(obj, type):
            raise TypeError(f"Resolved object {spec!r} is not a class.")
        return obj

    @staticmethod
    def le_dtype(dt: np.dtype[Any]) -> np.dtype[Any]:
        """Validate a NumPy dtype and normalize multi-byte big-endian dtypes to little-endian.

        Args:
            dt: Candidate NumPy `dtype`.

        Returns:
            Little-endian (or byte-order-neutral) NumPy `dtype` safe for `.bacz` wire storage.

        Raises:
            TypeError: If `dt` is a Python `object` dtype or contains embedded object references.
        """
        if dt.kind == "O" or dt.hasobject:
            raise TypeError(f"BACZ serialization does not support Python object dtype {dt}.")
        return dt.newbyteorder("<") if (dt.byteorder == ">" and dt.itemsize > 1) else dt

    @staticmethod
    def row_stride(dt: np.dtype[Any], inner_shape: tuple[int, ...]) -> int:
        """Compute the contiguous byte stride of a single row along axis 0.

        Args:
            dt: Element NumPy `dtype`.
            inner_shape: Trailing dimension tuple `(d1, d2, ...)` after axis 0.

        Returns:
            Exact byte size of one row (`dt.itemsize * prod(inner_shape)`).
        """
        stride = int(dt.itemsize)
        for d in inner_shape:
            stride *= int(d)
        return stride

    @classmethod
    def first_count_stream(cls, batch_cls: type[Any], prefix: str = "") -> str | None:
        r"""Return the Row-Group physical stream name whose item count equals `len(batch)`.

        Used when decoding nested batches to test whether a child batch contains zero rows in a
        given Row Group without reading its payload buffers.

        Args:
            batch_cls: Concrete `Batch`, `RaggedBatch`, or `GraphBatch` subclass.
            prefix: Dotted column prefix for nested child batches (empty for root batch).

        Returns:
            Physical stream name whose `stream_table[g, sid, 1]` entry equals the record count,
            or `None` if `batch_cls` has no non-shared column streams.
        """
        if getattr(batch_cls, "_IS_RAGGED", False):
            return f"{prefix}lengths"
        if getattr(batch_cls, "_IS_GRAPH_BATCH", False):
            return f"{prefix}node_lengths"
        shared = batch_cls._shared_fields_set
        for f, dt in batch_cls._field_dtypes.items():
            if f not in shared:
                return f"{prefix}{f}.__lengths__" if dt.kind == "S" else f"{prefix}{f}"
        for f, child_cls in batch_cls._nested_fields.items():
            if f not in shared and (found := cls.first_count_stream(child_cls, f"{prefix}{f}.")) is not None:
                return found
        return None

    @classmethod
    def parse_trailer(cls, total_size: int, tail_16: Buffer) -> tuple[int, int]:
        r"""Validate the 16-byte `<QI4s` `.bacz` trailer and extract `(footer_offset, footer_len)`.

        Args:
            total_size: Total uncompressed byte length of the logical `.bacz` stream.
            tail_16: Final 16 bytes of the uncompressed `.bacz` stream.

        Returns:
            Tuple `(footer_offset, footer_len)` pointing to the binary footer slice.

        Raises:
            ValueError: If the archive is truncated, the trailing magic is not `b"BACZ"`, or
                the footer bounds are inconsistent with `total_size`.
        """
        t_mv = memoryview(tail_16).cast("B")
        if len(t_mv) != 16 or total_size < 24:
            raise ValueError("Invalid or truncated BACZ archive.")
        f_off, f_len, magic = binstruct.unpack_from("<QI4s", t_mv, 0)
        if magic != cls.TRAILER_MAGIC or f_off < 8 or f_off + f_len + 16 != total_size:
            raise ValueError("Invalid BACZ trailer magic or footer bounds.")
        return int(f_off), int(f_len)

    @classmethod
    def pack_value(cls, val: Any, fbuf: bytearray, emit_block: Callable[[Buffer], int]) -> None:
        r"""Encode a supported Python, NumPy, or `Struct` value into `fbuf` using tagged wire codes.

        Supports 13 pickle-free tags (`0`: `None`, `1`: `bool`, `2`: signed `int64`, `3`:
        arbitrary-precision ASCII decimal `int`, `4`: `float64`, `5`: `bytes`, `6`: UTF-8 `str`,
        `7`: `IntEnum`, `8`: class `type`, `9`: NumPy scalar, `10`: `tuple`, `11`: little-endian
        `ndarray` spilled via `emit_block`, `12`: nested `Struct` with optional `_genetic_code`).

        Args:
            val: Value to serialize.
            fbuf: Mutable footer `bytearray` appended in-place.
            emit_block: Callback accepting a contiguous byte `Buffer` and returning its 8-byte
                aligned logical byte offset in the `.bacz` payload region.

        Raises:
            TypeError: If `val` (or any nested member) is not a supported `.bacz` value type.
        """
        match val:
            case None:
                fbuf.append(0)
            case bool():
                fbuf.extend((1, 1 if val else 0))
            case IntEnum():
                spec = f"{type(val).__module__}:{type(val).__qualname__}".encode()
                fbuf.extend(binstruct.pack("<BH", 7, len(spec)))
                fbuf.extend(spec)
                fbuf.extend(binstruct.pack("<q", int(val)))
            case int():
                if -(1 << 63) <= val < (1 << 63):
                    fbuf.extend(binstruct.pack("<Bq", 2, val))
                else:
                    dec = str(val).encode("ascii")
                    fbuf.extend(binstruct.pack("<BI", 3, len(dec)))
                    fbuf.extend(dec)
            case float():
                fbuf.extend(binstruct.pack("<Bd", 4, val))
            case bytes():
                fbuf.extend(binstruct.pack("<BI", 5, len(val)))
                fbuf.extend(val)
            case str():
                raw_s = val.encode()
                fbuf.extend(binstruct.pack("<BI", 6, len(raw_s)))
                fbuf.extend(raw_s)
            case type():
                spec = f"{val.__module__}:{val.__qualname__}".encode()
                fbuf.extend(binstruct.pack("<BH", 8, len(spec)))
                fbuf.extend(spec)
            case np.generic():
                dt = cls.le_dtype(val.dtype)
                descr_b = dt.str.encode("ascii")
                raw_sc = np.asarray(val, dtype=dt).tobytes()
                fbuf.extend(binstruct.pack("<BB", 9, len(descr_b)))
                fbuf.extend(descr_b)
                fbuf.extend(binstruct.pack("<H", len(raw_sc)))
                fbuf.extend(raw_sc)
            case tuple():
                fbuf.extend(binstruct.pack("<BI", 10, len(val)))
                for item in val:
                    cls.pack_value(item, fbuf, emit_block)
            case np.ndarray():
                dt = cls.le_dtype(val.dtype)
                c_arr = np.ascontiguousarray(val, dtype=dt)
                descr_b = dt.str.encode("ascii")
                nbytes = c_arr.nbytes
                off = emit_block(memoryview(c_arr).cast("B")) if nbytes > 0 else 0
                fbuf.extend(binstruct.pack("<BB", 11, len(descr_b)))
                fbuf.extend(descr_b)
                fbuf.append(c_arr.ndim)
                if c_arr.ndim > 0:
                    fbuf.extend(binstruct.pack(f"<{c_arr.ndim}Q", *c_arr.shape))
                fbuf.extend(binstruct.pack("<QQ", off, nbytes))
            case _ if getattr(type(val), "_IS_STRUCT", False):
                spec = f"{type(val).__module__}:{type(val).__qualname__}".encode()
                init_fields = [f for f in fields(val) if f.init]
                fbuf.extend(binstruct.pack("<BH", 12, len(spec)))
                fbuf.extend(spec)
                fbuf.extend(binstruct.pack("<H", len(init_fields)))
                for f in init_fields:
                    fname = f.name.encode()
                    fbuf.extend(binstruct.pack("<H", len(fname)))
                    fbuf.extend(fname)
                    cls.pack_value(getattr(val, f.name), fbuf, emit_block)
                has_gc = hasattr(val, "_genetic_code") and hasattr(val, "with_genetic_code")
                fbuf.append(1 if has_gc else 0)
                if has_gc:
                    cls.pack_value(val._genetic_code, fbuf, emit_block)
            case _:
                raise TypeError(f"Unsupported value of type {type(val).__name__} for BACZ serialization.")

    @classmethod
    def unpack_value(
        cls,
        f_mv: memoryview,
        pos: int,
        read_block: Callable[[int, int], Buffer],
    ) -> tuple[Any, int]:
        """Decode one tagged value starting at `f_mv[pos]` and return `(value, next_pos)`.

        Reconstructs read-only NumPy arrays by slicing payload blocks via `read_block`, restores
        optional `_genetic_code` attachments, and interns singleton `Struct` constants (such as
        `Alphabet.DNA`) by structural equality.

        Args:
            f_mv: Read-only `memoryview` over the binary footer buffer.
            pos: Starting byte offset within `f_mv`.
            read_block: Callback `(offset, nbytes) -> Buffer` fetching raw array payload bytes
                from the `.bacz` payload region.

        Returns:
            Tuple `(decoded_value, next_pos)` with the reconstructed Python/NumPy/`Struct`
            object and updated byte cursor in `f_mv`.

        Raises:
            ValueError: If an unknown wire tag is encountered.
            TypeError: If a class tag (`12`) does not resolve to a `Struct` subclass.
            KeyError: If a required `Struct` field is absent from the stored payload.
        """
        tag = int(f_mv[pos])
        pos += 1
        match tag:
            case 0:
                return None, pos
            case 1:
                return bool(f_mv[pos]), pos + 1
            case 2:
                return int(binstruct.unpack_from("<q", f_mv, pos)[0]), pos + 8
            case 3:
                (n,) = binstruct.unpack_from("<I", f_mv, pos)
                pos += 4
                return int(bytes(f_mv[pos : pos + n]).decode("ascii")), pos + n
            case 4:
                return float(binstruct.unpack_from("<d", f_mv, pos)[0]), pos + 8
            case 5:
                (n,) = binstruct.unpack_from("<I", f_mv, pos)
                pos += 4
                return bytes(f_mv[pos : pos + n]), pos + n
            case 6:
                (n,) = binstruct.unpack_from("<I", f_mv, pos)
                pos += 4
                return bytes(f_mv[pos : pos + n]).decode(), pos + n
            case 7:
                (slen,) = binstruct.unpack_from("<H", f_mv, pos)
                pos += 2
                enum_cls = cls.resolve_qualname(bytes(f_mv[pos : pos + slen]).decode())
                pos += slen
                (eval_i,) = binstruct.unpack_from("<q", f_mv, pos)
                return enum_cls(int(eval_i)), pos + 8
            case 8:
                (slen,) = binstruct.unpack_from("<H", f_mv, pos)
                pos += 2
                return cls.resolve_qualname(bytes(f_mv[pos : pos + slen]).decode()), pos + slen
            case 9:
                dlen = int(f_mv[pos])
                pos += 1
                dt = np.dtype(bytes(f_mv[pos : pos + dlen]).decode("ascii"))
                pos += dlen
                (nbytes,) = binstruct.unpack_from("<H", f_mv, pos)
                pos += 2
                sc = np.frombuffer(f_mv[pos : pos + nbytes], dtype=dt, count=1)[0]
                return sc, pos + nbytes
            case 10:
                (cnt,) = binstruct.unpack_from("<I", f_mv, pos)
                pos += 4
                items: list[Any] = []
                for _ in range(cnt):
                    it, pos = cls.unpack_value(f_mv, pos, read_block)
                    items.append(it)
                return tuple(items), pos
            case 11:
                dlen = int(f_mv[pos])
                pos += 1
                dt = np.dtype(bytes(f_mv[pos : pos + dlen]).decode("ascii"))
                pos += dlen
                ndim = int(f_mv[pos])
                pos += 1
                shape = binstruct.unpack_from(f"<{ndim}Q", f_mv, pos) if ndim > 0 else ()
                pos += 8 * ndim
                off, nbytes = binstruct.unpack_from("<QQ", f_mv, pos)
                pos += 16
                arr = (
                    np.empty(shape, dtype=dt)
                    if nbytes == 0
                    else np.frombuffer(read_block(int(off), int(nbytes)), dtype=dt).reshape(shape)
                )
                arr.flags.writeable = False
                return arr, pos
            case 12:
                (slen,) = binstruct.unpack_from("<H", f_mv, pos)
                pos += 2
                sub_cls = cls.resolve_qualname(bytes(f_mv[pos : pos + slen]).decode())
                pos += slen
                if not getattr(sub_cls, "_IS_STRUCT", False):
                    raise TypeError(f"Decoded BACZ class {sub_cls!r} is not a Struct subclass.")
                (nf,) = binstruct.unpack_from("<H", f_mv, pos)
                pos += 2
                stored: dict[str, Any] = {}
                for _ in range(nf):
                    (flen,) = binstruct.unpack_from("<H", f_mv, pos)
                    pos += 2
                    fname = bytes(f_mv[pos : pos + flen]).decode()
                    pos += flen
                    stored[fname], pos = cls.unpack_value(f_mv, pos, read_block)
                has_gc = bool(f_mv[pos])
                pos += 1
                gc_val: Any = None
                if has_gc:
                    gc_val, pos = cls.unpack_value(f_mv, pos, read_block)
                kwargs: dict[str, Any] = {}
                for f in fields(sub_cls):
                    if not f.init:
                        continue
                    if f.name in stored:
                        kwargs[f.name] = stored[f.name]
                    elif f.default is not MISSING:
                        kwargs[f.name] = f.default
                    elif f.default_factory is not MISSING:
                        kwargs[f.name] = f.default_factory()
                    else:
                        raise KeyError(f"Missing required field {f.name!r} when decoding {sub_cls.__name__}.")
                obj: Any = sub_cls(**kwargs)
                if has_gc and callable(fn := getattr(obj, "with_genetic_code", None)):
                    obj = fn(gc_val)
                if sub_cls.__dict__.get("__eq__") is None:
                    for v in sub_cls.__dict__.values():
                        if type(v) is sub_cls and sub_cls._struct_eq(obj, v):
                            return v, pos
                return obj, pos
            case _:
                raise ValueError(f"Corrupt BACZ stream: unknown value tag {tag}.")

    # Columnar Row-Group Schema, Emission, & Materialization ----------------------------------------------------------
    @classmethod
    def build_batch_schema(
        cls,
        batch_cls: type[Any],
        proto: Any,
        prefix: str = "",
    ) -> list[tuple[str, np.dtype[Any], tuple[int, ...]]]:
        """Flatten a `Batch`, `RaggedBatch`, or `GraphBatch` hierarchy into physical column streams.

        Decomposes fixed-width `|S` byte-string fields into three variable-width streams
        (`.__bytes__`, `.__offsets__`, `.__lengths__`), emits explicit `offsets`/`lengths` or
        CSR graph topology streams, and skips shared singleton fields stored once in footer
        metadata.

        Args:
            batch_cls: Concrete columnar `Batch` subclass to describe.
            proto: Sample (or empty) instance of `batch_cls` providing trailing `inner_shape`
                metadata for multi-dimensional array fields.
            prefix: Dotted column name prefix used during recursive traversal of nested batches.

        Returns:
            Ordered list of `(stream_name, little_endian_dtype, inner_shape)` schema entries.
        """
        out: list[tuple[str, np.dtype[Any], tuple[int, ...]]] = []

        def reg_col(col_name: str, dt: np.dtype[Any], p_arr: np.ndarray[Any, Any]) -> None:
            if dt.kind == "S":
                out.append((f"{col_name}.__bytes__", np.dtype(np.uint8), ()))
                out.append((f"{col_name}.__offsets__", np.dtype(np.int64), ()))
                out.append((f"{col_name}.__lengths__", np.dtype(np.int32), ()))
            else:
                out.append((col_name, cls.le_dtype(dt), tuple(int(d) for d in p_arr.shape[1:])))

        if getattr(batch_cls, "_IS_GRAPH_BATCH", False):
            for f in batch_cls._record_fields:
                reg_col(f"{prefix}{f}", batch_cls._field_dtypes[f], getattr(proto, f))
            for f, child_cls in batch_cls._record_nested_fields.items():
                out.extend(cls.build_batch_schema(child_cls, getattr(proto, f), f"{prefix}{f}."))
            out.append((f"{prefix}node_offsets", np.dtype(np.int64), ()))
            out.append((f"{prefix}node_lengths", np.dtype(np.int32), ()))
            out.append((f"{prefix}edge_offsets", np.dtype(np.int64), ()))
            out.append((f"{prefix}edge_lengths", np.dtype(np.int32), ()))
            out.append((f"{prefix}node_types", np.dtype(np.uint32), ()))
            out.append((f"{prefix}node_degrees", np.dtype(np.int32), ()))
            for f in batch_cls._node_fields:
                if f in batch_cls._field_dtypes:
                    reg_col(f"{prefix}{f}", batch_cls._field_dtypes[f], getattr(proto, f))
                else:
                    out.extend(cls.build_batch_schema(batch_cls._nested_fields[f], getattr(proto, f), f"{prefix}{f}."))
            out.append((f"{prefix}edge_targets", np.dtype(np.uint32), ()))
            out.append((f"{prefix}edge_types", np.dtype(np.uint32), ()))
            for f in batch_cls._edge_fields:
                if f in batch_cls._field_dtypes:
                    reg_col(f"{prefix}{f}", batch_cls._field_dtypes[f], getattr(proto, f))
                else:
                    out.extend(cls.build_batch_schema(batch_cls._nested_fields[f], getattr(proto, f), f"{prefix}{f}."))
            for ip_f, ch_f in batch_cls._aux_indptr_fields:
                out.append((f"{prefix}{ip_f}", np.dtype(np.int64), ()))
                out.append((f"{prefix}{ip_f}_lengths", np.dtype(np.int32), ()))
                out.extend(
                    cls.build_batch_schema(batch_cls._nested_fields[ch_f], getattr(proto, ch_f), f"{prefix}{ch_f}.")
                )
            return out

        if getattr(batch_cls, "_IS_RAGGED", False):
            for f in batch_cls._record_fields:
                reg_col(f"{prefix}{f}", batch_cls._field_dtypes[f], getattr(proto, f))
            for f, child_cls in batch_cls._record_nested_fields.items():
                out.extend(cls.build_batch_schema(child_cls, getattr(proto, f), f"{prefix}{f}."))
            out.append((f"{prefix}offsets", np.dtype(np.int64), ()))
            out.append((f"{prefix}lengths", np.dtype(np.int32), ()))
            for f in batch_cls._ragged_array_fields:
                reg_col(f"{prefix}{f}", batch_cls._field_dtypes[f], getattr(proto, f))
            for f, child_cls in batch_cls._ragged_nested_fields.items():
                out.extend(cls.build_batch_schema(child_cls, getattr(proto, f), f"{prefix}{f}."))
            return out

        shared = batch_cls._shared_fields_set
        for f in batch_cls._field_dtypes:
            if f not in shared:
                p_arr = getattr(proto, f)
                reg_col(f"{prefix}{f}", p_arr.dtype, p_arr)
        for f, child_cls in batch_cls._nested_fields.items():
            if f not in shared:
                out.extend(cls.build_batch_schema(child_cls, getattr(proto, f), f"{prefix}{f}."))
        return out

    @classmethod
    def capture_batch_meta(cls, batch: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Collect shared batch-level fields and extra metadata (such as `_genetic_code`).

        Args:
            batch: Concrete `Batch` instance whose shared fields (for example `alphabet` or
                shared reference tables) should be written once into the `.bacz` footer.

        Returns:
            Tuple `(shared_meta, extra_meta)` mapping dotted field paths and auxiliary keys to
            their metadata values.
        """
        shared_meta: dict[str, Any] = {}
        extra_meta: dict[str, Any] = {}

        def walk_shared(b_cls: type[Any], sub: Any, prefix: str) -> None:
            for f in b_cls._shared_fields:
                shared_meta[f"{prefix}{f}"] = getattr(sub, f)
            for f, child_cls in b_cls._nested_fields.items():
                if f not in b_cls._shared_fields_set:
                    walk_shared(child_cls, getattr(sub, f), f"{prefix}{f}.")

        walk_shared(type(batch), batch, "")
        if hasattr(batch, "_genetic_code") and hasattr(batch, "with_genetic_code"):
            extra_meta["_genetic_code"] = batch._genetic_code
        return shared_meta, extra_meta

    @classmethod
    def emit_row_group(
        cls,
        batch: Any,
        schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]],
        emit_block: Callable[[Buffer], int],
    ) -> list[tuple[int, int]]:
        """Serialize one Row Group's physical column streams via `emit_block`.

        Rebases ragged `offsets` and CSR `node_offsets`/`edge_targets` to be Row-Group-local
        starting at `0`, unpacks `|S` fixed-width strings via Rust `arrow_unpack_fixed_bytes`,
        and updates any zero-sized placeholder dimensions in `schema` upon seeing the first
        non-empty chunk.

        Args:
            batch: Row-Group `Batch` slice to emit.
            schema: Mutable schema list produced by `build_batch_schema()` (refined in place if
                trailing dimensions were initially `0`).
            emit_block: Callback writing a contiguous byte `Buffer` and returning its aligned
                logical start offset.

        Returns:
            List of `(byte_offset, n_items)` tuples aligned 1:1 with `schema`.

        Raises:
            ValueError: If a column's trailing shape mismatches the established schema.
        """
        entries: list[tuple[int, int]] = []
        cursor = 0

        def push_stream(arr: np.ndarray[Any, Any]) -> None:
            nonlocal cursor
            s_name, s_dt, s_inner = schema[cursor]
            c_arr = np.ascontiguousarray(arr, dtype=s_dt)
            n_items = int(c_arr.shape[0])
            cur_inner = tuple(int(d) for d in c_arr.shape[1:])
            if n_items > 0:
                if any(d == 0 for d in s_inner) and len(cur_inner) == len(s_inner):
                    schema[cursor] = (s_name, s_dt, cur_inner)
                elif cur_inner != s_inner:
                    raise ValueError(f"Column {s_name!r} trailing shape {cur_inner} != expected {s_inner}.")
            off = emit_block(memoryview(c_arr).cast("B")) if c_arr.nbytes > 0 else 0
            entries.append((off, n_items))
            cursor += 1

        def push_col(dt: np.dtype[Any], arr: np.ndarray[Any, Any]) -> None:
            if dt.kind == "S":
                if len(arr) == 0:
                    push_stream(Types.EMPTY_U8)
                    push_stream(Types.EMPTY_I64)
                    push_stream(Types.EMPTY_I32)
                else:
                    offs_i32, lens_i32, raw_u8 = Native.arrow_unpack_fixed_bytes(np.ascontiguousarray(arr))
                    push_stream(raw_u8)
                    push_stream(offs_i32.astype(np.int64))
                    push_stream(lens_i32)
            else:
                push_stream(arr)

        def walk_slice(child_cls: type[Any], ch: Any, s_idx: int, e_idx: int) -> None:
            if len(ch) == 0 or e_idx <= s_idx:
                walk_node(child_cls, child_cls.empty())
            elif s_idx == 0 and e_idx == len(ch):
                walk_node(child_cls, ch)
            else:
                walk_node(child_cls, ch[s_idx:e_idx])

        def walk_node(b_cls: type[Any], sub: Any) -> None:
            if getattr(b_cls, "_IS_GRAPH_BATCH", False):
                n_g = len(sub)
                for f in b_cls._record_fields:
                    push_col(b_cls._field_dtypes[f], getattr(sub, f))
                for f, child_cls in b_cls._record_nested_fields.items():
                    walk_node(child_cls, getattr(sub, f))
                if n_g == 0:
                    push_stream(Types.EMPTY_I64)
                    push_stream(Types.EMPTY_I32)
                    push_stream(Types.EMPTY_I64)
                    push_stream(Types.EMPTY_I32)
                    n_s = n_e = e_s = e_e = 0
                    push_stream(Types.EMPTY_U32)
                    push_stream(Types.EMPTY_I32)
                else:
                    n_s, n_e = int(sub.node_offsets[0]), int(sub.node_offsets[-1])
                    e_s, e_e = int(sub.edge_indptr[n_s]), int(sub.edge_indptr[n_e])
                    g_e_ptr = sub.edge_indptr[sub.node_offsets]
                    push_stream((sub.node_offsets[:-1] - sub.node_offsets[0]).astype(np.int64))
                    push_stream(np.diff(sub.node_offsets).astype(np.int32))
                    push_stream((g_e_ptr[:-1] - np.uint32(e_s)).astype(np.int64))
                    push_stream(np.diff(g_e_ptr).astype(np.int32))
                    push_stream(sub.node_types[n_s:n_e])
                    push_stream(np.diff(sub.edge_indptr[n_s : n_e + 1]).astype(np.int32))
                for f in b_cls._node_fields:
                    if f in b_cls._field_dtypes:
                        push_col(b_cls._field_dtypes[f], getattr(sub, f)[n_s:n_e])
                    else:
                        walk_slice(b_cls._nested_fields[f], getattr(sub, f), n_s, n_e)
                if e_e <= e_s:
                    push_stream(Types.EMPTY_U32)
                    push_stream(Types.EMPTY_U32)
                else:
                    tg_sl = sub.edge_targets[e_s:e_e]
                    push_stream(tg_sl if n_s == 0 else (tg_sl - np.uint32(n_s)))
                    push_stream(sub.edge_types[e_s:e_e])
                for f in b_cls._edge_fields:
                    if f in b_cls._field_dtypes:
                        push_col(b_cls._field_dtypes[f], getattr(sub, f)[e_s:e_e])
                    else:
                        walk_slice(b_cls._nested_fields[f], getattr(sub, f), e_s, e_e)
                for ip_f, ch_f in b_cls._aux_indptr_fields:
                    ip_arr = getattr(sub, ip_f)
                    if n_g == 0 or len(ip_arr) <= 1:
                        push_stream(Types.EMPTY_I64)
                        push_stream(Types.EMPTY_I32)
                        walk_node(b_cls._nested_fields[ch_f], b_cls._nested_fields[ch_f].empty())
                    else:
                        p_s, p_e = int(ip_arr[0]), int(ip_arr[-1])
                        push_stream((ip_arr[:-1] - ip_arr[0]).astype(np.int64))
                        push_stream(np.diff(ip_arr).astype(np.int32))
                        walk_slice(b_cls._nested_fields[ch_f], getattr(sub, ch_f), p_s, p_e)
                return

            if getattr(b_cls, "_IS_RAGGED", False):
                for f in b_cls._record_fields:
                    push_col(b_cls._field_dtypes[f], getattr(sub, f))
                for f, child_cls in b_cls._record_nested_fields.items():
                    walk_node(child_cls, getattr(sub, f))
                if len(sub) == 0:
                    push_stream(Types.EMPTY_I64)
                    push_stream(Types.EMPTY_I32)
                    s_idx, e_idx = 0, 0
                else:
                    lens_i32 = np.ascontiguousarray(sub.lengths, dtype=np.int32)
                    offs_i64 = np.empty(len(lens_i32), dtype=np.int64)
                    offs_i64[0] = 0
                    if len(lens_i32) > 1:
                        np.cumsum(lens_i32[:-1], dtype=np.int64, out=offs_i64[1:])
                    push_stream(offs_i64)
                    push_stream(lens_i32)
                    s_idx, e_idx = sub.active_bounds
                for f in b_cls._ragged_array_fields:
                    push_col(b_cls._field_dtypes[f], getattr(sub, f)[s_idx:e_idx])
                for f, child_cls in b_cls._ragged_nested_fields.items():
                    walk_slice(child_cls, getattr(sub, f), s_idx, e_idx)
                return

            shared = b_cls._shared_fields_set
            for f, dt in b_cls._field_dtypes.items():
                if f not in shared:
                    push_col(dt, getattr(sub, f))
            for f, child_cls in b_cls._nested_fields.items():
                if f not in shared:
                    walk_node(child_cls, getattr(sub, f))

        walk_node(type(batch), batch)
        return entries

    @classmethod
    def pack_batch_footer(
        cls,
        batch_cls: type[Any],
        n_rows: int,
        rg_row_starts: Types.Int64Array,
        schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]],
        stream_table: Types.UInt64Array[int, int, int],
        shared_meta: dict[str, Any],
        extra_meta: dict[str, Any],
        emit_block: Callable[[Buffer], int],
    ) -> bytearray:
        """Encode the `MODE_BATCH` binary footer describing schema, Row Groups, and shared metadata.

        Args:
            batch_cls: Root `Batch` subclass stored in the archive.
            n_rows: Total number of logical records across all Row Groups.
            rg_row_starts: Monotonic `int64` array of length `n_row_groups + 1` mapping each
                Row Group to its cumulative start/end record index.
            schema: Physical column stream schema from `build_batch_schema()`.
            stream_table: `uint64` array of shape `(n_row_groups, n_streams, 2)` holding
                `(byte_offset, n_items)` for each column chunk.
            shared_meta: Shared batch-level fields captured by `capture_batch_meta()`.
            extra_meta: Auxiliary metadata (such as `_genetic_code`) captured alongside the
                batch.
            emit_block: Callback spilling any large NumPy arrays referenced inside `shared_meta`
                or `extra_meta` into the aligned payload region.

        Returns:
            Serialized footer `bytearray` beginning with `MODE_BATCH` (`1`).
        """
        fbuf = bytearray((cls.MODE_BATCH,))
        spec = f"{batch_cls.__module__}:{batch_cls.__qualname__}".encode()
        n_rg = len(rg_row_starts) - 1
        n_streams = len(schema)
        fbuf.extend(binstruct.pack("<HQII", len(spec), int(n_rows), n_rg, n_streams))
        fbuf.extend(spec)
        fbuf.extend(np.ascontiguousarray(rg_row_starts, dtype="<i8").tobytes())
        for s_name, s_dt, s_inner in schema:
            nb = s_name.encode()
            db = s_dt.str.encode("ascii")
            fbuf.extend(binstruct.pack("<H", len(nb)))
            fbuf.extend(nb)
            fbuf.append(len(db))
            fbuf.extend(db)
            fbuf.append(len(s_inner))
            if s_inner:
                fbuf.extend(binstruct.pack(f"<{len(s_inner)}Q", *s_inner))
        if stream_table.size > 0:
            fbuf.extend(np.ascontiguousarray(stream_table, dtype="<u8").tobytes())
        for meta_dict in (shared_meta, extra_meta):
            fbuf.extend(binstruct.pack("<H", len(meta_dict)))
            for k, v in meta_dict.items():
                kb = k.encode()
                fbuf.extend(binstruct.pack("<H", len(kb)))
                fbuf.extend(kb)
                cls.pack_value(v, fbuf, emit_block)
        return fbuf

    @classmethod
    def unpack_batch_footer(
        cls,
        f_mv: memoryview,
        read_block: Callable[[int, int], Buffer],
    ) -> tuple[
        type[Any],
        int,
        Types.Int64Array,
        list[tuple[str, np.dtype[Any], tuple[int, ...]]],
        Types.UInt64Array[int, int, int],
        dict[str, Any],
        dict[str, Any],
    ]:
        """Parse a `MODE_BATCH` binary footer into class, row counts, schema, stream table, and metadata.

        Args:
            f_mv: Read-only `memoryview` spanning the binary footer bytes (`f_mv[0] == MODE_BATCH`).
            read_block: Callback `(offset, nbytes) -> Buffer` used to resolve any array payloads
                referenced inside `shared_meta` or `extra_meta`.

        Returns:
            7-tuple `(batch_cls, n_rows, rg_row_starts, schema, stream_table, shared_meta, extra_meta)`.
        """
        slen, n_rows, n_rg, n_streams = binstruct.unpack_from("<HQII", f_mv, 1)
        pos = 19
        batch_cls = cls.resolve_qualname(bytes(f_mv[pos : pos + slen]).decode())
        pos += slen
        rg_bytes = (n_rg + 1) * 8
        rg_row_starts = np.frombuffer(bytes(f_mv[pos : pos + rg_bytes]), dtype="<i8").astype(np.int64, copy=False)
        rg_row_starts.flags.writeable = False
        pos += rg_bytes

        schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]] = []
        for _ in range(n_streams):
            (nlen,) = binstruct.unpack_from("<H", f_mv, pos)
            pos += 2
            s_name = bytes(f_mv[pos : pos + nlen]).decode()
            pos += nlen
            dlen = int(f_mv[pos])
            pos += 1
            s_dt = np.dtype(bytes(f_mv[pos : pos + dlen]).decode("ascii"))
            pos += dlen
            ndim_in = int(f_mv[pos])
            pos += 1
            s_inner = binstruct.unpack_from(f"<{ndim_in}Q", f_mv, pos) if ndim_in > 0 else ()
            pos += 8 * ndim_in
            schema.append((s_name, s_dt, tuple(int(x) for x in s_inner)))

        tbl_bytes = n_rg * n_streams * 16
        stream_table = (
            np.empty((0, n_streams, 2), dtype=np.uint64)
            if tbl_bytes == 0
            else np.frombuffer(bytes(f_mv[pos : pos + tbl_bytes]), dtype="<u8")
            .astype(np.uint64, copy=False)
            .reshape((n_rg, n_streams, 2))
        )
        stream_table.flags.writeable = False
        pos += tbl_bytes

        dicts: list[dict[str, Any]] = []
        for _ in range(2):
            (n_entries,) = binstruct.unpack_from("<H", f_mv, pos)
            pos += 2
            d_out: dict[str, Any] = {}
            for _ in range(n_entries):
                (klen,) = binstruct.unpack_from("<H", f_mv, pos)
                pos += 2
                k_str = bytes(f_mv[pos : pos + klen]).decode()
                pos += klen
                d_out[k_str], pos = cls.unpack_value(f_mv, pos, read_block)
            dicts.append(d_out)
        return batch_cls, int(n_rows), rg_row_starts, schema, stream_table, dicts[0], dicts[1]

    @classmethod
    def decode_full_rg(
        cls,
        node_cls: type[Any],
        prefix: str,
        stream_idx: dict[str, int],
        schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]],
        rg_s2: Types.UInt64Array | None,
        shared_vals: dict[str, Any],
        mv: memoryview,
    ) -> Any:
        """Reconstruct one complete Row Group from an uncompressed `.bacz` memory view.

        Creates zero-copy read-only NumPy views directly over `mv` for dense numeric streams,
        repacks `|S` byte strings via Rust `arrow_pack_fixed_bytes`, and rebuilds cumulative
        CSR `node_offsets`/`edge_indptr` arrays for `GraphBatch` nodes.

        Args:
            node_cls: Concrete `Batch`, `RaggedBatch`, or `GraphBatch` subclass to construct.
            prefix: Dotted stream prefix for nested child batches (empty at root).
            stream_idx: Mapping from physical stream name to integer column index in `schema`.
            schema: Physical stream schema unpacked from the `.bacz` footer.
            rg_s2: `uint64` array of shape `(n_streams, 2)` giving `(offset, n_items)` for this
                Row Group, or `None` to construct an empty batch.
            shared_vals: Shared batch-level field dictionary unpacked from the footer.
            mv: Read-only `memoryview` over the complete uncompressed `.bacz` payload.

        Returns:
            Materialized instance of `node_cls` for the requested Row Group.
        """

        def read_stream_all(s_name: str) -> np.ndarray[Any, Any]:
            sid = stream_idx[s_name]
            _, dt, inner = schema[sid]
            if rg_s2 is None:
                arr = np.empty((0, *inner), dtype=dt)
                arr.flags.writeable = False
                return arr
            base_off = int(rg_s2[sid, 0])
            n_items = int(rg_s2[sid, 1])
            nbytes = n_items * cls.row_stride(dt, inner)
            arr = (
                np.empty((n_items, *inner), dtype=dt)
                if nbytes == 0
                else np.frombuffer(mv[base_off : base_off + nbytes], dtype=dt).reshape((n_items, *inner))
            )
            arr.flags.writeable = False
            return arr

        def read_col_all(col_key: str, dt: np.dtype[Any]) -> np.ndarray[Any, Any]:
            if dt.kind == "S":
                lens_i32 = read_stream_all(f"{col_key}.__lengths__").astype(np.int32, copy=False)
                n_items = len(lens_i32)
                if n_items == 0:
                    return Types.EMPTY_BYTES
                raw_u8 = read_stream_all(f"{col_key}.__bytes__")
                max_w = max(1, int(np.max(lens_i32)))
                if len(raw_u8) == 0:
                    z = np.zeros(n_items, dtype=f"|S{max_w}")
                    z.flags.writeable = False
                    return z
                offs_i32 = read_stream_all(f"{col_key}.__offsets__").astype(np.int32)
                packed = Native.arrow_pack_fixed_bytes(offs_i32, lens_i32, raw_u8, max_w)
                arr = packed.view(f"|S{max_w}").reshape((n_items,))
                arr.flags.writeable = False
                return arr
            arr = read_stream_all(col_key)
            return arr if arr.dtype == dt else arr.astype(dt, copy=False)

        def decode_child(child_cls: type[Any], child_pfx: str) -> Any:
            cs = cls.first_count_stream(child_cls, child_pfx)
            eff_rg = None if (rg_s2 is None or (cs is not None and int(rg_s2[stream_idx[cs], 1]) == 0)) else rg_s2
            return cls.decode_full_rg(child_cls, child_pfx, stream_idx, schema, eff_rg, shared_vals, mv)

        kwargs: dict[str, Any] = {f: shared_vals[f"{prefix}{f}"] for f in node_cls._shared_fields}
        if getattr(node_cls, "_IS_GRAPH_BATCH", False):
            for f in node_cls._record_fields:
                kwargs[f] = read_col_all(f"{prefix}{f}", node_cls._field_dtypes[f])
            for f, child_cls in node_cls._record_nested_fields.items():
                kwargs[f] = decode_child(child_cls, f"{prefix}{f}.")
            n_lens = read_stream_all(f"{prefix}node_lengths").astype(np.uint32, copy=False)
            n_degs = read_stream_all(f"{prefix}node_degrees").astype(np.uint32, copy=False)
            kwargs["node_offsets"] = (
                np.cumulative_sum(n_lens, dtype=np.uint32, include_initial=True)
                if len(n_lens) > 0
                else Types.ZERO_INDPTR_U32
            )
            kwargs["node_types"] = read_stream_all(f"{prefix}node_types").astype(np.uint32, copy=False)
            kwargs["edge_indptr"] = (
                np.cumulative_sum(n_degs, dtype=np.uint32, include_initial=True)
                if len(n_degs) > 0
                else Types.ZERO_INDPTR_U32
            )
            kwargs["edge_targets"] = read_stream_all(f"{prefix}edge_targets").astype(np.uint32, copy=False)
            kwargs["edge_types"] = read_stream_all(f"{prefix}edge_types").astype(np.uint32, copy=False)
            for f in node_cls._node_fields:
                if f in node_cls._field_dtypes:
                    kwargs[f] = read_col_all(f"{prefix}{f}", node_cls._field_dtypes[f])
                else:
                    kwargs[f] = decode_child(node_cls._nested_fields[f], f"{prefix}{f}.")
            for f in node_cls._edge_fields:
                if f in node_cls._field_dtypes:
                    kwargs[f] = read_col_all(f"{prefix}{f}", node_cls._field_dtypes[f])
                else:
                    kwargs[f] = decode_child(node_cls._nested_fields[f], f"{prefix}{f}.")
            for ip_f, ch_f in node_cls._aux_indptr_fields:
                p_lens = read_stream_all(f"{prefix}{ip_f}_lengths").astype(np.uint32, copy=False)
                kwargs[ip_f] = (
                    np.cumulative_sum(p_lens, dtype=np.uint32, include_initial=True)
                    if len(p_lens) > 0
                    else Types.ZERO_INDPTR_U32
                )
                kwargs[ch_f] = decode_child(node_cls._nested_fields[ch_f], f"{prefix}{ch_f}.")
            return node_cls(**kwargs)

        if not getattr(node_cls, "_IS_RAGGED", False):
            sh = node_cls._shared_fields_set
            for f, dt in node_cls._field_dtypes.items():
                if f not in sh:
                    kwargs[f] = read_col_all(f"{prefix}{f}", dt)
            for f, child_cls in node_cls._nested_fields.items():
                if f not in sh:
                    kwargs[f] = decode_child(child_cls, f"{prefix}{f}.")
            return node_cls(**kwargs)

        for f in node_cls._record_fields:
            kwargs[f] = read_col_all(f"{prefix}{f}", node_cls._field_dtypes[f])
        for f, child_cls in node_cls._record_nested_fields.items():
            kwargs[f] = decode_child(child_cls, f"{prefix}{f}.")
        lens_i32 = read_stream_all(f"{prefix}lengths").astype(np.int32, copy=False)
        offs_i32 = read_stream_all(f"{prefix}offsets").astype(np.int32)
        offs_i32.flags.writeable = False
        kwargs["offsets"] = offs_i32
        kwargs["lengths"] = lens_i32
        for f in node_cls._ragged_array_fields:
            kwargs[f] = read_col_all(f"{prefix}{f}", node_cls._field_dtypes[f])
        for f, child_cls in node_cls._ragged_nested_fields.items():
            kwargs[f] = decode_child(child_cls, f"{prefix}{f}.")
        return node_cls(**kwargs)

    # One-Shot Struct / Batch Bytes & File Serialization --------------------------------------------------------------
    @classmethod
    def encode_bytes(cls, obj: Any, *, compress: bool = True, level: int = 3, frame_size: int = 65_536) -> bytes:
        r"""Serialize a `Struct` or columnar `Batch` to a single `.bacz` byte payload.

        Emits `MODE_BATCH` with one Row Group for columnar `Batch` subclasses (allowing direct
        re-opening via [`BatchStore.from_bytes`][baclib.io.store.BatchStore.from_bytes]) and
        `MODE_STRUCT` for scalar or non-columnar `Struct` instances.

        Args:
            obj: `Struct` or `Batch` instance to serialize.
            compress: If `True` (default), wrap the `.bacz` stream in RFC-8878 multi-frame
                Seekable Zstandard (`0x8F92EAB1`).
            level: Zstandard compression level when `compress=True` (default `3`).
            frame_size: Uncompressed bytes per independent Zstandard frame when `compress=True`
                (default `65_536`).

        Returns:
            Complete `.bacz` binary archive as `bytes`.

        Examples:
            ```python
            from baclib.io.bacz import BaczCodec
            from baclib.seq.models import Seqs

            seqs = Seqs.from_parts([b"cirA"], [b"ATGTCACTTTCG"])
            blob = BaczCodec.encode_bytes(seqs, compress=True)
            assert BaczCodec.decode_bytes(blob, Seqs).ids.tolist() == [b"cirA"]
            ```
        """
        parts: list[Buffer] = [cls.BACZ_MAGIC]
        cur_off = 8

        def emit_block(mv: Buffer) -> int:
            nonlocal cur_off
            pad = (-cur_off) & 7
            if pad:
                parts.append(b"\x00" * pad)
                cur_off += pad
            start = cur_off
            parts.append(mv)
            cur_off += memoryview(mv).nbytes
            return start

        obj_cls = type(obj)
        if getattr(obj_cls, "_IS_COLUMNAR_BATCH", False):
            sample = obj if len(obj) > 0 else obj_cls.empty()
            schema = cls.build_batch_schema(obj_cls, sample)
            shared_meta, extra_meta = cls.capture_batch_meta(obj)
            if hasattr(obj, "_genetic_code"):
                extra_meta["_genetic_code"] = obj._genetic_code
            n_rows = len(obj)
            if n_rows > 0:
                entries = cls.emit_row_group(obj, schema, emit_block)
                rg_starts = np.array([0, n_rows], dtype=np.int64)
                tbl = np.array([entries], dtype=np.uint64)
            else:
                rg_starts = np.array([0], dtype=np.int64)
                tbl = np.empty((0, len(schema), 2), dtype=np.uint64)
            fbuf = cls.pack_batch_footer(obj_cls, n_rows, rg_starts, schema, tbl, shared_meta, extra_meta, emit_block)
        else:
            fbuf = bytearray((cls.MODE_STRUCT,))
            cls.pack_value(obj, fbuf, emit_block)

        footer_off = cur_off
        parts.append(fbuf)
        parts.append(binstruct.pack("<QI4s", footer_off, len(fbuf), cls.TRAILER_MAGIC))
        raw = b"".join(bytes(p) if not isinstance(p, (bytes, bytearray)) else p for p in parts)
        return NativeZstd.compress_seekable(raw, level=level, frame_size=frame_size) if compress else raw

    @classmethod
    def decode_bytes(cls, data: Buffer, target_cls: type[Any], *, compressed: bool | None = None) -> Any:
        r"""Deserialize a `.bacz` byte buffer into an instance of `target_cls`.

        Auto-detects Zstandard compression from the leading 4-byte magic (`\x28\xb5\x2f\xfd`)
        when `compressed` is `None`, decompresses in parallel across Rayon threads when
        compressed, validates the `BACZ\x01` header and 16-byte trailer, and verifies that the
        reconstructed object is an instance of `target_cls`.

        Args:
            data: PEP 688 byte buffer containing a plain or Zstandard-compressed `.bacz`
                archive.
            target_cls: Expected Python class (or base class) of the decoded object.
            compressed: Optional override forcing Zstandard decompression (`True`) or raw
                uncompressed parsing (`False`). Auto-detected from magic bytes when `None`.

        Returns:
            Reconstructed `Struct` or `Batch` instance validated against `target_cls`.

        Raises:
            ValueError: If header magic, trailer bounds, or archive mode are invalid.
            TypeError: If the decoded object is not an instance of `target_cls`.
        """
        in_mv = memoryview(data).cast("B")
        is_zst = bytes(in_mv[:4]) == cls.ZSTD_MAGIC if compressed is None else bool(compressed)
        raw_buf: Buffer = NativeZstd.decompress_buffer(in_mv) if is_zst else in_mv
        mv = memoryview(raw_buf).cast("B")
        if len(mv) < 24 or bytes(mv[:8]) != cls.BACZ_MAGIC:
            raise ValueError("Invalid BACZ header magic.")
        f_off, f_len = cls.parse_trailer(len(mv), mv[len(mv) - 16 :])
        f_mv = mv[f_off : f_off + f_len]
        mode = int(f_mv[0])

        def read_block(off: int, nbytes: int) -> Buffer:
            return mv[off : off + nbytes]

        if mode == cls.MODE_STRUCT:
            obj, _ = cls.unpack_value(f_mv, 1, read_block)
        elif mode == cls.MODE_BATCH:
            b_cls, _, rg_starts, schema, tbl, shared_vals, extra_vals = cls.unpack_batch_footer(f_mv, read_block)
            stream_idx = {name: i for i, (name, _, _) in enumerate(schema)}
            n_rg = len(rg_starts) - 1
            if n_rg == 0:
                obj = cls.decode_full_rg(b_cls, "", stream_idx, schema, None, shared_vals, mv)
            else:
                rg_batches = [
                    cls.decode_full_rg(b_cls, "", stream_idx, schema, tbl[g], shared_vals, mv) for g in range(n_rg)
                ]
                obj = rg_batches[0] if len(rg_batches) == 1 else b_cls.concat(rg_batches)
            if (gc := extra_vals.get("_genetic_code")) is not None and callable(
                fn := getattr(obj, "with_genetic_code", None)
            ):
                obj = fn(gc)
        else:
            raise ValueError(f"Unsupported BACZ archive mode {mode}.")

        if not isinstance(obj, target_cls):
            raise TypeError(f"Decoded {type(obj).__name__} is not an instance of requested {target_cls.__name__}.")
        return obj
