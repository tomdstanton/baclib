r"""Pickle-free `.bacz` wire serializer/deserializer (`BaczCodec`) for `Struct` snapshots and Parquet-style Row-Group `Batch`es."""

import importlib
import struct as binstruct
from collections.abc import Buffer, Callable
from dataclasses import MISSING, fields
from enum import IntEnum
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib.native.loader import Native
from baclib.native.zstd import NativeZstd
from baclib.types import Types


@final
class BaczCodec:
    r"""Pickle-free `.bacz` wire serializer/deserializer for `Struct` snapshots and Parquet-style Row-Group `Batch`es."""

    ZSTD_MAGIC: ClassVar[bytes] = b"\x28\xb5\x2f\xfd"
    BACZ_MAGIC: ClassVar[bytes] = b"BACZ\x01\x00\x00\x00"
    TRAILER_MAGIC: ClassVar[bytes] = b"BACZ"
    MODE_STRUCT: ClassVar[int] = 0
    MODE_BATCH: ClassVar[int] = 1
    MAX_CHUNK_U32: ClassVar[int] = 1 << 30

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        raise TypeError("BaczCodec is a static namespace class and cannot be instantiated.")

    @staticmethod
    def resolve_qualname(spec: str) -> type[Any]:
        mod_name, qualname = spec.split(":", 1)
        obj: Any = importlib.import_module(mod_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        if not isinstance(obj, type):
            raise TypeError(f"Resolved object {spec!r} is not a class.")
        return obj

    @staticmethod
    def le_dtype(dt: np.dtype[Any]) -> np.dtype[Any]:
        if dt.kind == "O" or dt.hasobject:
            raise TypeError(f"BACZ serialization does not support Python object dtype {dt}.")
        return dt.newbyteorder("<") if (dt.byteorder == ">" and dt.itemsize > 1) else dt

    @staticmethod
    def row_stride(dt: np.dtype[Any], inner_shape: tuple[int, ...]) -> int:
        stride = int(dt.itemsize)
        for d in inner_shape:
            stride *= int(d)
        return stride

    @classmethod
    def first_count_stream(cls, batch_cls: type[Any], prefix: str = "") -> str | None:
        r"""Return the Row-Group stream name whose item count equals `len(batch)` for `batch_cls`."""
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
        t_mv = memoryview(tail_16).cast("B")
        if len(t_mv) != 16 or total_size < 24:
            raise ValueError("Invalid or truncated BACZ archive.")
        f_off, f_len, magic = binstruct.unpack_from("<QI4s", t_mv, 0)
        if magic != cls.TRAILER_MAGIC or f_off < 8 or f_off + f_len + 16 != total_size:
            raise ValueError("Invalid BACZ trailer magic or footer bounds.")
        return int(f_off), int(f_len)

    @classmethod
    def pack_value(cls, val: Any, fbuf: bytearray, emit_block: Callable[[Buffer], int]) -> None:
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
        for f, dt in batch_cls._field_dtypes.items():
            if f not in shared:
                reg_col(f"{prefix}{f}", dt, getattr(proto, f))
        for f, child_cls in batch_cls._nested_fields.items():
            if f not in shared:
                out.extend(cls.build_batch_schema(child_cls, getattr(proto, f), f"{prefix}{f}."))
        return out

    @classmethod
    def capture_batch_meta(cls, batch: Any) -> tuple[dict[str, Any], dict[str, Any]]:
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
            shared_meta, extra_meta = cls.capture_batch_meta(sample)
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
