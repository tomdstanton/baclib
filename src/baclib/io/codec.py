r"""[pickle](https://docs.python.org/3/library/pickle.html)-free `.bacz` v2 binary container wire protocol and columnar Row-Group codec (`BaczCodec`).

`.bacz` v2 (`b"BACZ\x02"`) is a single-file binary format supporting both forward sequential
streaming (pipes, stdin/stdout, and sockets via [`BaczReader`][baclib.io.bacz.BaczReader] and
[`BaczWriter`][baclib.io.bacz.BaczWriter]) and $O(1)$ random access
([memory-mapped](https://en.wikipedia.org/wiki/Memory-mapped_file) I/O and
[Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
frame gathering via [`BatchStore`][baclib.io.store.BatchStore]).

### Uncompressed `.bacz` v2 Columnar Batch Wire Layout

```text
+------------------+--------------------------+------------------------+-------------------------+------------------+
| Magic (8 B)      | Inline Header (at 8)     | Row Group 0..G-1       | EOF Index Footer        | Trailer (16 B)   |
| BACZ\x02\0\0\0   | TAG_BATCH_HEADER (1)     | TAG_ROW_GROUP (2)      | TAG_BATCH_FOOTER (3)    | <Q footer_off    |
|                  | <B3xIII + aligned meta   | <BQ + n_items[S]       | <B3xIIQQ + rg_starts    | <I footer_len    |
|                  | + qualname/schema/dicts  | + 8B-aligned col bytes | + stream_table[G,S,2]   | <4s b"BACZ"      |
+------------------+--------------------------+------------------------+-------------------------+------------------+
```

For scalar or non-columnar `Struct` snapshots (`BaczCodec.MODE_STRUCT`), byte 8 carries
`BaczCodec.TAG_STRUCT_BODY` (0), followed by 8-byte-aligned spilled array payloads, a footer
starting with `BaczCodec.MODE_STRUCT` (0) and a tagged recursive value payload, and the 16-byte
`"<QI4s"` trailer.

When compressed, the logical stream is wrapped in RFC 8878 multi-frame Seekable Zstandard
(`0x8F92EAB1` seek table). Flushing a [Zstandard](https://facebook.github.io/zstd/) frame after
the header and after every column block and Row Group enables both live pipe streaming and
single-column random access.

Examples:
    Round-trip a `Seqs` batch through uncompressed and Seekable-Zstandard `.bacz` v2 bytes:

    ```python
    from baclib.io.codec import BaczCodec
    from baclib.seq.models import Seqs

    seqs = Seqs.from_parts(
        [b"NC_000913.3_dnaA", b"NC_000913.3_recA"],
        [b"ATGTCACTTTCG", b"ATGGCTATCGAC"],
    )

    raw = BaczCodec.encode_bytes(seqs, compress=False)
    assert raw[:8] == BaczCodec.BACZ_MAGIC
    footer_off, footer_len = BaczCodec.parse_trailer(len(raw), raw[-16:])
    assert footer_off + footer_len + 16 == len(raw)
    assert BaczCodec.decode_bytes(raw, Seqs) == seqs

    zst = BaczCodec.encode_bytes(seqs, compress=True)
    assert zst[:4] == BaczCodec.ZSTD_MAGIC
    assert BaczCodec.decode_bytes(zst, Seqs) == seqs
    ```
"""

import importlib
import os
import struct as binstruct
import tempfile
from collections.abc import Buffer, Callable, Generator
from contextlib import contextmanager
from dataclasses import MISSING, fields
from enum import IntEnum
from pathlib import Path
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import Native
from baclib._native.zstd import NativeZstd
from baclib.types import Types


@final
class BaczCodec:
    r"""Static namespace implementing the [pickle](https://docs.python.org/3/library/pickle.html)-free `.bacz` v2 binary wire protocol.

    Provides atomic file writing, schema flattening, inline header packing and unpacking,
    Row-Group column preparation and decoding, EOF stream-table footer packing and unpacking,
    recursive tagged `Struct` value encoding, and one-shot `bytes` round-tripping used by
    [`Struct.to_bytes`][baclib.struct.Struct.to_bytes],
    [`BaczReader`][baclib.io.bacz.BaczReader],
    [`BaczWriter`][baclib.io.bacz.BaczWriter], and
    [`BatchStore`][baclib.io.store.BatchStore].

    Attributes:
        ZSTD_MAGIC: 4-byte RFC 8878 [Zstandard](https://facebook.github.io/zstd/) frame magic
            (`b"\x28\xb5\x2f\xfd"`).
        BACZ_MAGIC: 8-byte uncompressed `.bacz` v2 file header (`b"BACZ\x02\x00\x00\x00"`).
        TRAILER_MAGIC: 4-byte ASCII magic (`b"BACZ"`) terminating the 16-byte `"<QI4s"` trailer.
        MODE_STRUCT: Footer mode byte (0) for scalar or composite `Struct` snapshots.
        TAG_STRUCT_BODY: Stream tag (0) at byte 8 identifying a scalar `Struct` payload.
        TAG_BATCH_HEADER: Stream tag (1) at byte 8 introducing the inline columnar header.
        TAG_ROW_GROUP: Stream tag (2) introducing each self-delimiting Row Group.
        TAG_BATCH_FOOTER: Stream tag (3) introducing the EOF random-access index footer.
        MAX_CHUNK_U32: Maximum single range-gather span (`1 << 30` bytes, 1 GiB) keeping 32-bit
            unsigned byte lengths safe from overflow when reading slices larger than 4 GiB.
    """

    ZSTD_MAGIC: ClassVar[bytes] = b"\x28\xb5\x2f\xfd"
    BACZ_MAGIC: ClassVar[bytes] = b"BACZ\x02\x00\x00\x00"
    TRAILER_MAGIC: ClassVar[bytes] = b"BACZ"
    MODE_STRUCT: ClassVar[int] = 0
    TAG_STRUCT_BODY: ClassVar[int] = 0
    TAG_BATCH_HEADER: ClassVar[int] = 1
    TAG_ROW_GROUP: ClassVar[int] = 2
    TAG_BATCH_FOOTER: ClassVar[int] = 3
    MAX_CHUNK_U32: ClassVar[int] = 1 << 30

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        """Forbid instantiation of the static `BaczCodec` namespace."""
        raise TypeError("BaczCodec is a static namespace class and cannot be instantiated.")

    @classmethod
    @contextmanager
    def atomic_output_file(cls, path: str | Path, *, overwrite: bool = True) -> Generator[Path]:
        r"""Yield a writable target path that atomically replaces `path` on clean exit.

        For regular destinations, allocates a sibling temporary file in `path.parent`, yields its
        path, and swaps it into place with `os.replace` once the block exits normally; any raised
        exception unlinks the temporary file so partial archives are never exposed. Existing
        special files such as FIFOs or character devices (for example `/dev/null`) are yielded
        directly in place.

        Args:
            path: Destination filesystem path.
            overwrite: If `False`, raise `FileExistsError` when `path` already exists.

        Yields:
            Writable path (sibling temporary file for regular paths, or `path` itself for
            special files).

        Raises:
            FileExistsError: If `path` already exists and `overwrite=False`.
            IsADirectoryError: If `path` already exists as a directory.
        """
        out_path = Path(path)
        if out_path.exists():
            if not overwrite:
                raise FileExistsError(f"Destination archive already exists: {out_path}")
            if out_path.is_dir():
                raise IsADirectoryError(f"Destination exists as a directory: {out_path}")
            if not out_path.is_file() and not out_path.is_symlink():
                yield out_path
                return
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_str = tempfile.mkstemp(dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp")
        os.close(fd)
        tmp_path = Path(tmp_str)
        try:
            yield tmp_path
            os.replace(tmp_path, out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def resolve_qualname(spec: str) -> type[Any]:
        """Import and resolve a `"module:QualName"` class specification stored in a `.bacz` header."""
        mod_name, qualname = spec.split(":", 1)
        obj: Any = importlib.import_module(mod_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        if not isinstance(obj, type):
            raise TypeError(f"Resolved object {spec!r} is not a class.")
        return obj

    @staticmethod
    def le_dtype(dt: np.dtype[Any]) -> np.dtype[Any]:
        """Validate a [NumPy](https://numpy.org/) dtype and normalize multi-byte big-endian dtypes to little-endian."""
        if dt.kind == "O" or dt.hasobject:
            raise TypeError(f"BACZ serialization does not support Python object dtype {dt}.")
        return dt.newbyteorder("<") if (dt.byteorder == ">" and dt.itemsize > 1) else dt

    @staticmethod
    def row_stride(dt: np.dtype[Any], inner_shape: tuple[int, ...]) -> int:
        """Compute the contiguous byte stride of a single row along axis 0."""
        stride = int(dt.itemsize)
        for d in inner_shape:
            stride *= int(d)
        return stride

    @classmethod
    def first_count_stream(cls, batch_cls: type[Any], prefix: str = "") -> str | None:
        r"""Return the Row-Group physical stream name whose item count equals `len(batch)`."""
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
        """Validate the 16-byte `"<QI4s"` `.bacz` trailer and extract `(footer_offset, footer_len)`."""
        t_mv = memoryview(tail_16).cast("B")
        if len(t_mv) != 16 or total_size < 24:
            raise ValueError("Invalid or truncated BACZ archive.")
        f_off, f_len, magic = binstruct.unpack_from("<QI4s", t_mv, 0)
        if magic != cls.TRAILER_MAGIC or f_off < 8 or f_off + f_len + 16 != total_size:
            raise ValueError("Invalid BACZ trailer magic or footer bounds.")
        return int(f_off), int(f_len)

    @classmethod
    def pack_value(cls, val: Any, fbuf: bytearray, emit_block: Callable[[Buffer], int]) -> None:
        """Encode a supported Python, [NumPy](https://numpy.org/), or `Struct` value into `fbuf` using tagged wire codes."""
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
        """Decode one tagged value starting at `f_mv[pos]` and return `(value, next_pos)`."""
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

    # Columnar Row-Group Schema, Header, Emission, & Materialization --------------------------------------------------
    @classmethod
    def build_batch_schema(
        cls,
        batch_cls: type[Any],
        proto: Any,
        prefix: str = "",
    ) -> list[tuple[str, np.dtype[Any], tuple[int, ...]]]:
        """Flatten a `Batch`, `RaggedBatch`, or `GraphBatch` hierarchy into physical column streams."""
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
        """Collect shared batch-level fields and extra metadata (such as `_genetic_code`)."""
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
        if "_is_canonical" in getattr(type(batch), "_preserve_on_replace", ()):
            extra_meta["_is_canonical"] = bool(getattr(batch, "_is_canonical", False))
        return shared_meta, extra_meta

    @classmethod
    def pack_batch_header(
        cls,
        batch_cls: type[Any],
        schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]],
        shared_meta: dict[str, Any],
        extra_meta: dict[str, Any],
    ) -> tuple[bytes, list[Buffer], bytes]:
        """Encode the inline `TAG_BATCH_HEADER` block emitted at logical byte offset 8.

        Layout:
            - Bytes 8 to 24: `"<B3xIII"` `(TAG_BATCH_HEADER, meta_blob_len, hdr_len, n_streams)`.
            - Bytes 24 to `24 + meta_blob_len`: 8-byte-aligned array payloads referenced by metadata.
            - Bytes `24 + meta_blob_len` to `hdr_end`: encoded `qualname`, `schema`, `shared_meta`,
              and `extra_meta`.

        Returns:
            Tuple `(prefix_16, meta_parts, header_bytes)`.
        """
        meta_cur = 24
        meta_parts: list[Buffer] = []

        def emit_meta_block(mv: Buffer) -> int:
            nonlocal meta_cur
            pad = (-meta_cur) & 7
            if pad:
                meta_parts.append(b"\x00" * pad)
                meta_cur += pad
            start = meta_cur
            meta_parts.append(mv)
            meta_cur += memoryview(mv).nbytes
            return start

        hbuf = bytearray()
        spec = f"{batch_cls.__module__}:{batch_cls.__qualname__}".encode()
        hbuf.extend(binstruct.pack("<H", len(spec)))
        hbuf.extend(spec)
        for s_name, s_dt, s_inner in schema:
            nb = s_name.encode()
            db = s_dt.str.encode("ascii")
            hbuf.extend(binstruct.pack("<H", len(nb)))
            hbuf.extend(nb)
            hbuf.append(len(db))
            hbuf.extend(db)
            hbuf.append(len(s_inner))
            if s_inner:
                hbuf.extend(binstruct.pack(f"<{len(s_inner)}Q", *s_inner))
        for meta_dict in (shared_meta, extra_meta):
            hbuf.extend(binstruct.pack("<H", len(meta_dict)))
            for k, v in meta_dict.items():
                kb = k.encode()
                hbuf.extend(binstruct.pack("<H", len(kb)))
                hbuf.extend(kb)
                cls.pack_value(v, hbuf, emit_meta_block)

        meta_blob_len = meta_cur - 24
        prefix16 = binstruct.pack("<B3xIII", cls.TAG_BATCH_HEADER, meta_blob_len, len(hbuf), len(schema))
        return prefix16, meta_parts, bytes(hbuf)

    @classmethod
    def unpack_batch_header(
        cls,
        h_mv: memoryview,
        n_streams: int,
        read_block: Callable[[int, int], Buffer],
    ) -> tuple[
        type[Any],
        list[tuple[str, np.dtype[Any], tuple[int, ...]]],
        dict[str, Any],
        dict[str, Any],
    ]:
        """Parse an inline `TAG_BATCH_HEADER` descriptor slice into class, schema, and metadata."""
        (slen,) = binstruct.unpack_from("<H", h_mv, 0)
        pos = 2
        batch_cls = cls.resolve_qualname(bytes(h_mv[pos : pos + slen]).decode())
        pos += slen

        schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]] = []
        for _ in range(n_streams):
            (nlen,) = binstruct.unpack_from("<H", h_mv, pos)
            pos += 2
            s_name = bytes(h_mv[pos : pos + nlen]).decode()
            pos += nlen
            dlen = int(h_mv[pos])
            pos += 1
            s_dt = np.dtype(bytes(h_mv[pos : pos + dlen]).decode("ascii"))
            pos += dlen
            ndim_in = int(h_mv[pos])
            pos += 1
            s_inner = binstruct.unpack_from(f"<{ndim_in}Q", h_mv, pos) if ndim_in > 0 else ()
            pos += 8 * ndim_in
            schema.append((s_name, s_dt, tuple(int(x) for x in s_inner)))

        dicts: list[dict[str, Any]] = []
        for _ in range(2):
            (n_entries,) = binstruct.unpack_from("<H", h_mv, pos)
            pos += 2
            d_out: dict[str, Any] = {}
            for _ in range(n_entries):
                (klen,) = binstruct.unpack_from("<H", h_mv, pos)
                pos += 2
                k_str = bytes(h_mv[pos : pos + klen]).decode()
                pos += klen
                d_out[k_str], pos = cls.unpack_value(h_mv, pos, read_block)
            dicts.append(d_out)
        return batch_cls, schema, dicts[0], dicts[1]

    @staticmethod
    def attach_extras(batch: Any, extra_vals: dict[str, Any]) -> Any:
        """Attach auxiliary batch metadata (such as `_genetic_code` and `_is_canonical`) when present."""
        if (gc := extra_vals.get("_genetic_code")) is not None and callable(
            fn := getattr(batch, "with_genetic_code", None)
        ):
            batch = fn(gc)
        if "_is_canonical" in extra_vals and "_is_canonical" in getattr(type(batch), "_preserve_on_replace", ()):
            object.__setattr__(batch, "_is_canonical", bool(extra_vals["_is_canonical"]))
        return batch

    @classmethod
    def parse_inline_header(
        cls,
        hdr_mv: memoryview,
        *,
        expected_streams: int | None = None,
    ) -> tuple[
        type[Any],
        list[tuple[str, np.dtype[Any], tuple[int, ...]]],
        dict[str, Any],
        dict[str, Any],
        int,
    ]:
        """Validate and decode `BACZ_MAGIC` and `TAG_BATCH_HEADER` from a leading memory slice."""
        if len(hdr_mv) < 9 or bytes(hdr_mv[:8]) != cls.BACZ_MAGIC:
            raise ValueError("Invalid BACZ header magic.")
        tag = int(hdr_mv[8])
        if tag == cls.TAG_STRUCT_BODY:
            raise TypeError("BACZ archive contains a scalar Struct snapshot, not a Batch; use Struct.load() instead.")
        if tag != cls.TAG_BATCH_HEADER or len(hdr_mv) < 24:
            raise ValueError("Corrupt BACZ inline batch header.")
        meta_blob_len, hdr_len, n_streams = binstruct.unpack_from("<3xIII", hdr_mv, 9)
        hdr_end = 24 + meta_blob_len + hdr_len
        if (expected_streams is not None and n_streams != expected_streams) or hdr_end > len(hdr_mv):
            raise ValueError("Corrupt BACZ inline batch header.")
        b_cls, schema, shared_vals, extra_vals = cls.unpack_batch_header(
            hdr_mv[24 + meta_blob_len : hdr_end],
            n_streams,
            lambda off, nb: hdr_mv[off : off + nb],
        )
        if not isinstance(b_cls, type) or not getattr(b_cls, "_IS_COLUMNAR_BATCH", False):
            raise TypeError(f"Decoded BACZ type {b_cls!r} is not a Batch subclass.")
        return b_cls, schema, shared_vals, extra_vals, hdr_end

    @classmethod
    def write_row_group(
        cls,
        n_rows: int,
        cols: list[tuple[memoryview, int]],
        write_raw: Callable[[Buffer], None],
        emit_block: Callable[[Buffer], int],
    ) -> list[tuple[int, int]]:
        """Write `TAG_ROW_GROUP` prefix and aligned column blocks, returning `(offset, n_items)` entries."""
        write_raw(binstruct.pack(f"<BQ{len(cols)}Q", cls.TAG_ROW_GROUP, n_rows, *(cnt for _, cnt in cols)))
        return [(emit_block(col_mv) if len(col_mv) > 0 else 0, n_items) for col_mv, n_items in cols]

    @classmethod
    def prepare_row_group(
        cls,
        batch: Any,
        schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]],
    ) -> list[tuple[memoryview, int]]:
        """Collect contiguous `(col_bytes_mv, n_items)` column buffers for one Row Group."""
        cols: list[tuple[memoryview, int]] = []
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
            mv = memoryview(c_arr).cast("B") if c_arr.nbytes > 0 else memoryview(b"")
            cols.append((mv, n_items))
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
        return cols

    @classmethod
    def pack_batch_footer(
        cls,
        n_rows: int,
        hdr_end: int,
        rg_row_starts: Types.Int64Array,
        n_streams: int,
        stream_table: Types.UInt64Array[int, int, int],
    ) -> bytearray:
        """Encode the EOF `TAG_BATCH_FOOTER` random-access index block."""
        n_rg = len(rg_row_starts) - 1
        fbuf = bytearray(binstruct.pack("<B3xIIQQ", cls.TAG_BATCH_FOOTER, n_rg, n_streams, int(n_rows), int(hdr_end)))
        fbuf.extend(np.ascontiguousarray(rg_row_starts, dtype="<i8").tobytes())
        if stream_table.size > 0:
            fbuf.extend(np.ascontiguousarray(stream_table, dtype="<u8").tobytes())
        return fbuf

    @classmethod
    def unpack_batch_footer(
        cls,
        f_mv: memoryview,
    ) -> tuple[int, int, int, int, Types.Int64Array, Types.UInt64Array[int, int, int]]:
        """Parse an EOF `TAG_BATCH_FOOTER` into `(n_rows, n_rg, n_streams, hdr_end, rg_row_starts, stream_table)`."""
        tag, n_rg, n_streams, n_rows, hdr_end = binstruct.unpack_from("<B3xIIQQ", f_mv, 0)
        if tag != cls.TAG_BATCH_FOOTER:
            raise ValueError(f"Expected BACZ batch footer tag {cls.TAG_BATCH_FOOTER}, got {tag}.")
        pos = 28
        rg_bytes = (n_rg + 1) * 8
        rg_row_starts = np.frombuffer(bytes(f_mv[pos : pos + rg_bytes]), dtype="<i8").astype(np.int64, copy=False)
        rg_row_starts.flags.writeable = False
        pos += rg_bytes

        tbl_bytes = n_rg * n_streams * 16
        stream_table = (
            np.empty((0, n_streams, 2), dtype=np.uint64)
            if tbl_bytes == 0
            else np.frombuffer(bytes(f_mv[pos : pos + tbl_bytes]), dtype="<u8")
            .astype(np.uint64, copy=False)
            .reshape((n_rg, n_streams, 2))
        )
        stream_table.flags.writeable = False
        return int(n_rows), int(n_rg), int(n_streams), int(hdr_end), rg_row_starts, stream_table

    @classmethod
    def decode_full_rg(
        cls,
        node_cls: type[Any],
        prefix: str,
        stream_idx: dict[str, int],
        schema: list[tuple[str, np.dtype[Any], tuple[int, ...]]],
        rg_s2: Types.UInt64Array | None,
        shared_vals: dict[str, Any],
        source: memoryview | Callable[[int, int], Buffer],
    ) -> Any:
        """Reconstruct one complete Row Group from an uncompressed buffer or range-read callback."""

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
            if nbytes == 0:
                arr = np.empty((n_items, *inner), dtype=dt)
            else:
                buf = (
                    source[base_off : base_off + nbytes] if isinstance(source, memoryview) else source(base_off, nbytes)
                )
                arr = np.frombuffer(buf, dtype=dt).reshape((n_items, *inner))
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
                offs_i32 = np.cumulative_sum(lens_i32[:-1], dtype=np.int32, include_initial=True)
                packed = Native.arrow_pack_fixed_bytes(offs_i32, lens_i32, raw_u8, max_w)
                arr = packed.view(f"|S{max_w}").reshape((n_items,))
                arr.flags.writeable = False
                return arr
            arr = read_stream_all(col_key)
            return arr if arr.dtype == dt else arr.astype(dt, copy=False)

        def decode_child(child_cls: type[Any], child_pfx: str) -> Any:
            cs = cls.first_count_stream(child_cls, child_pfx)
            eff_rg = None if (rg_s2 is None or (cs is not None and int(rg_s2[stream_idx[cs], 1]) == 0)) else rg_s2
            return cls.decode_full_rg(child_cls, child_pfx, stream_idx, schema, eff_rg, shared_vals, source)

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
        if len(lens_i32) > 0:
            tot_elems = int(np.sum(lens_i32, dtype=np.int64))
            if tot_elems > 2_147_483_647:
                raise OverflowError(
                    f"Materialized RaggedBatch slice exceeds int32 limit ({tot_elems} > 2,147,483,647)."
                )
            offs_i32 = np.cumulative_sum(lens_i32[:-1], dtype=np.int32, include_initial=True)
            offs_i32.flags.writeable = False
        else:
            offs_i32 = Types.EMPTY_I32
        kwargs["offsets"] = offs_i32
        kwargs["lengths"] = lens_i32
        for f in node_cls._ragged_array_fields:
            kwargs[f] = read_col_all(f"{prefix}{f}", node_cls._field_dtypes[f])
        for f, child_cls in node_cls._ragged_nested_fields.items():
            kwargs[f] = decode_child(child_cls, f"{prefix}{f}.")
        return node_cls(**kwargs)

    # One-Shot Struct / Batch Bytes & File Serialization --------------------------------------------------------------
    @classmethod
    def _encode_into(
        cls,
        obj: Any,
        *,
        write_raw: Callable[[memoryview], Any],
        flush_frame: Callable[[], Any] | None,
        row_group_size: int,
    ) -> None:
        if row_group_size < 1:
            raise ValueError(f"row_group_size must be >= 1, got {row_group_size}.")
        cur_off = 0

        def emit_raw(buf: Buffer) -> None:
            nonlocal cur_off
            mv = memoryview(buf).cast("B")
            if len(mv) > 0:
                write_raw(mv)
                cur_off += len(mv)

        def emit_block(mv: Buffer) -> int:
            nonlocal cur_off
            pad = (-cur_off) & 7
            if pad:
                emit_raw(b"\x00" * pad)
            start = cur_off
            emit_raw(mv)
            return start

        emit_raw(cls.BACZ_MAGIC)
        obj_cls = type(obj)
        if getattr(obj_cls, "_IS_COLUMNAR_BATCH", False):
            sample = obj if len(obj) > 0 else obj_cls.empty()
            schema = cls.build_batch_schema(obj_cls, sample)
            shared_meta, extra_meta = cls.capture_batch_meta(obj)
            n_rows = len(obj)
            rg_sz = int(row_group_size)
            first_end = min(rg_sz, n_rows)
            first_cols = (
                cls.prepare_row_group(obj if first_end == n_rows else obj[:first_end], schema) if n_rows > 0 else []
            )
            prefix16, meta_parts, hbuf = cls.pack_batch_header(obj_cls, schema, shared_meta, extra_meta)
            emit_raw(prefix16)
            for mp in meta_parts:
                emit_raw(mp)
            emit_raw(hbuf)
            hdr_end = cur_off
            if flush_frame is not None:
                flush_frame()

            def emit_col_block(mv: Buffer) -> int:
                if flush_frame is not None and cur_off > hdr_end:
                    flush_frame()
                return emit_block(mv)

            rg_starts_l: list[int] = [0]
            rg_entries: list[list[tuple[int, int]]] = []
            if n_rows > 0:
                rg_entries.append(cls.write_row_group(first_end, first_cols, emit_raw, emit_col_block))
                if flush_frame is not None:
                    flush_frame()
                rg_starts_l.append(first_end)
                for start in range(first_end, n_rows, rg_sz):
                    end = min(start + rg_sz, n_rows)
                    sub = obj[start:end]
                    cols = cls.prepare_row_group(sub, schema)
                    rg_entries.append(cls.write_row_group(len(sub), cols, emit_raw, emit_col_block))
                    if flush_frame is not None:
                        flush_frame()
                    rg_starts_l.append(end)
            rg_starts = np.array(rg_starts_l, dtype=np.int64)
            tbl = (
                np.array(rg_entries, dtype=np.uint64) if rg_entries else np.empty((0, len(schema), 2), dtype=np.uint64)
            )
            fbuf = cls.pack_batch_footer(n_rows, hdr_end, rg_starts, len(schema), tbl)
            if flush_frame is not None:
                flush_frame()
        else:
            emit_raw(bytes((cls.TAG_STRUCT_BODY,)))
            fbuf = bytearray((cls.MODE_STRUCT,))
            cls.pack_value(obj, fbuf, emit_block)

        footer_off = cur_off
        emit_raw(fbuf)
        emit_raw(binstruct.pack("<QI4s", footer_off, len(fbuf), cls.TRAILER_MAGIC))

    @classmethod
    def encode_bytes(
        cls,
        obj: Any,
        *,
        compress: bool = True,
        level: int = 3,
        frame_size: int = 65_536,
        row_group_size: int = 65_536,
    ) -> bytes:
        r"""Serialize a `Struct` or columnar `Batch` to a single `.bacz` v2 byte payload.

        Columnar `Batch` instances are chunked into `row_group_size`-record Row Groups with
        column-isolated Seekable Zstandard frames when `compress=True`. Non-batch `Struct`
        snapshots are encoded as single-chunk `MODE_STRUCT` payloads.
        """
        if compress:
            enc = NativeZstd.encoder_open_mem(level=level, frame_size=frame_size)
            try:
                cls._encode_into(
                    obj,
                    write_raw=lambda mv: NativeZstd.encoder_write(enc, mv, drain=False),
                    flush_frame=lambda: NativeZstd.encoder_flush_frame(enc, drain=False),
                    row_group_size=row_group_size,
                )
                return NativeZstd.encoder_finish(enc, drain=True)
            except BaseException:
                enc.close_raw()
                raise
        out = bytearray()
        cls._encode_into(obj, write_raw=out.extend, flush_frame=None, row_group_size=row_group_size)
        return bytes(out)

    @classmethod
    def save_to_path(
        cls,
        obj: Any,
        path: str | Path,
        *,
        compress: bool = True,
        level: int = 3,
        frame_size: int = 65_536,
        row_group_size: int = 65_536,
        overwrite: bool = True,
    ) -> None:
        r"""Write a `Struct` or columnar `Batch` atomically to disk as a `.bacz` v2 archive.

        Streams Row Groups directly through `NativeZstd.encoder_open_path` (when `compress=True`)
        or buffered binary file I/O (when `compress=False`) inside `atomic_output_file`, enabling
        multi-Row-Group random access via `BatchStore.open()` without buffering the full archive
        in RAM.
        """
        with cls.atomic_output_file(path, overwrite=overwrite) as target:
            if compress:
                enc = NativeZstd.encoder_open_path(target, level=level, frame_size=frame_size)
                try:
                    cls._encode_into(
                        obj,
                        write_raw=lambda mv: NativeZstd.encoder_write(enc, mv, drain=False),
                        flush_frame=lambda: NativeZstd.encoder_flush_frame(enc, drain=False),
                        row_group_size=row_group_size,
                    )
                    NativeZstd.encoder_finish(enc, drain=False)
                except BaseException:
                    enc.close_raw()
                    raise
            else:
                with target.open("wb") as fh:
                    cls._encode_into(obj, write_raw=fh.write, flush_frame=None, row_group_size=row_group_size)

    @classmethod
    def decode_bytes(cls, data: Buffer, target_cls: type[Any], *, compressed: bool | None = None) -> Any:
        r"""Deserialize a `.bacz` v2 byte buffer into an instance of `target_cls`."""
        in_mv = memoryview(data).cast("B")
        is_zst = bytes(in_mv[:4]) == cls.ZSTD_MAGIC if compressed is None else bool(compressed)
        raw_buf: Buffer = NativeZstd.decompress_buffer(in_mv) if is_zst else in_mv
        mv = memoryview(raw_buf).cast("B")
        if len(mv) < 24 or bytes(mv[:8]) != cls.BACZ_MAGIC:
            raise ValueError("Invalid BACZ header magic.")
        f_off, f_len = cls.parse_trailer(len(mv), mv[len(mv) - 16 :])
        f_mv = mv[f_off : f_off + f_len]
        mode = int(f_mv[0])

        if mode == cls.MODE_STRUCT:
            if getattr(target_cls, "_IS_COLUMNAR_BATCH", False) or (
                target_cls.__module__ == "baclib.struct" and target_cls.__name__ in ("Batch", "RaggedBatch")
            ):
                raise TypeError(
                    "BACZ archive contains a scalar Struct snapshot, not a Batch; use Struct.load() instead."
                )
            obj, _ = cls.unpack_value(f_mv, 1, lambda off, nb: mv[off : off + nb])
        elif mode == cls.TAG_BATCH_FOOTER:
            _, n_rg, n_streams, hdr_end, _, tbl = cls.unpack_batch_footer(f_mv)
            if hdr_end < 24 or hdr_end > f_off:
                raise ValueError("Invalid BACZ header bounds.")
            b_cls, schema, shared_vals, extra_vals, parsed_end = cls.parse_inline_header(
                mv[:hdr_end], expected_streams=n_streams
            )
            if parsed_end != hdr_end:
                raise ValueError("Corrupt BACZ inline batch header.")
            stream_idx = {name: i for i, (name, _, _) in enumerate(schema)}
            if n_rg == 0:
                obj = cls.decode_full_rg(b_cls, "", stream_idx, schema, None, shared_vals, mv)
            else:
                rg_batches = [
                    cls.decode_full_rg(b_cls, "", stream_idx, schema, tbl[g], shared_vals, mv) for g in range(n_rg)
                ]
                obj = rg_batches[0] if len(rg_batches) == 1 else b_cls.concat(rg_batches)
            obj = cls.attach_extras(obj, extra_vals)
        else:
            raise ValueError(f"Unsupported BACZ archive mode {mode}.")

        if not isinstance(obj, target_cls):
            raise TypeError(f"Decoded {type(obj).__name__} is not an instance of requested {target_cls.__name__}.")
        return obj
