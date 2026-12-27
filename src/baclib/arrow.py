r"""Zero-dependency [Apache Arrow](https://arrow.apache.org/) C Data Interface and PyCapsule column bridge.

Exchanges columnar tables between baclib's [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA)
([`Batch`][baclib.struct.Batch] and [`RaggedBatch`][baclib.struct.RaggedBatch]) containers and
analytical engines such as [Polars](https://pola.rs/), [DuckDB](https://duckdb.org/), and
[PyArrow](https://arrow.apache.org/docs/python/). Implements the full
[Arrow C Data Interface](https://arrow.apache.org/docs/format/CDataInterface.html)
([`ArrowSchema`][baclib.arrow.ArrowSchema], [`ArrowArray`][baclib.arrow.ArrowArray]) and
[Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html)
([`ArrowArrayStream`][baclib.arrow.ArrowArrayStream]) in `ctypes` and [NumPy](https://numpy.org/),
with no runtime dependency on PyArrow while exchanging numeric, fixed-width byte, and ragged
list or byte-tape buffers without copying data.

Supported Arrow C format strings:

- **1D primitives**: `"c"`/`"C"` (signed/unsigned 8-bit), `"s"`/`"S"` (16-bit), `"i"`/`"I"`
  (32-bit), `"l"`/`"L"` (64-bit), `"f"`/`"g"` (32-bit/64-bit floats), and `"b"` (bit-packed
  booleans).
- **Fixed-width binary**: `"w:{W}"` mapped zero-copy to fixed-width NumPy byte arrays
  (`Types.BytesArray`).
- **Variable-length binary / UTF-8**: `"z"`, `"u"`, `"Z"`, `"U"`, and Arrow 1.4 `"vz"`/`"vu"`
  (BinaryView / Utf8View, decoded in [Rust](https://www.rust-lang.org/)) mapped to
  [`Arrow.Column`][baclib.arrow.Arrow.Column] `(offsets, lengths, values)`.
- **Lists**: variable-length `"+l"`/`"+L"` mapped to nested `Arrow.Column`, and 2D fixed-size lists
  `"+w:{W}"` mapped zero-copy to 2D NumPy arrays.

Memory safety across the C ABI is enforced via reference-counted
[PEP 688](https://peps.python.org/pep-0688/) buffer views (`_ArrowChunkOwner` / `_ArrowBuffer`) on
import and pinned callback state (`_LIVE_EXPORTS`) released automatically when consumers invoke
`ArrowArray.release` or `ArrowArrayStream.release`.

Examples:
    Round-trip an `Intervals` batch through an Arrow C Stream PyCapsule without copying numeric
    buffers:

    ```python
    import numpy as np
    from baclib.arrow import Arrow
    from baclib.interval import Intervals, Strand

    genes = Intervals(
        starts=np.array([190, 337, 2801], dtype=np.int32),
        ends=np.array([255, 2799, 3733], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )

    # Export to an Arrow C Stream PyCapsule and import back without external Arrow packages
    capsule = Arrow.export_stream(Arrow.to_columns(genes))
    cols = Arrow.import_columns(capsule)
    rebuilt = Arrow.from_columns(Intervals, cols)
    assert rebuilt == genes
    assert not cols["starts"].flags.writeable

    # Pack ragged byte slices (e.g. contig accessions) into a fixed-width BytesArray
    raw = np.frombuffer(b"dnaArecA", dtype=np.uint8)
    packed = Arrow.pack_bytes(
        np.array([0, 4], dtype=np.int32),
        np.array([4, 4], dtype=np.int32),
        raw,
    )
    assert packed.tolist() == [b"dnaA", b"recA"]
    ```
"""

import ctypes
from collections.abc import Buffer, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Never, final

import numpy as np

from baclib._native.loader import Native
from baclib.types import Types


class ArrowSchema(ctypes.Structure):
    r"""C ABI `ArrowSchema` layout per the [Arrow C Data Interface](https://arrow.apache.org/docs/format/CDataInterface.html).

    Describes a column's format string, name, metadata, nullability flags, child schemas, optional
    dictionary schema, and C `release` destructor callback.
    """


class ArrowArray(ctypes.Structure):
    r"""C ABI `ArrowArray` layout per the [Arrow C Data Interface](https://arrow.apache.org/docs/format/CDataInterface.html).

    Holds row count, null count, logical offset, raw buffer pointers, child arrays, optional
    dictionary array, and the C `release` destructor callback freeing producer-owned buffers.
    """


class ArrowArrayStream(ctypes.Structure):
    r"""C ABI `ArrowArrayStream` layout per the [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html).

    Exposes C function pointers `get_schema`, `get_next`, `get_last_error`, and `release` wrapped
    inside a `b"arrow_array_stream"` PyCapsule for zero-copy streaming table exchange.
    """


ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_void_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
    ("dictionary", ctypes.POINTER(ArrowSchema)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))),
    ("private_data", ctypes.c_void_p),
]

ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
    ("dictionary", ctypes.POINTER(ArrowArray)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))),
    ("private_data", ctypes.c_void_p),
]

ArrowArrayStream._fields_ = [
    ("get_schema", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ArrowArrayStream), ctypes.POINTER(ArrowSchema))),
    ("get_next", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ArrowArrayStream), ctypes.POINTER(ArrowArray))),
    ("get_last_error", ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.POINTER(ArrowArrayStream))),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArrayStream))),
    ("private_data", ctypes.c_void_p),
]


class _ArrowChunkOwner:
    r"""Reference-counted lifecycle guard calling `ArrowArray.release` once all zero-copy [NumPy](https://numpy.org/) views expire."""

    __slots__ = ("_arr",)

    def __init__(self, arr: ArrowArray) -> None:
        self._arr: ArrowArray | None = arr

    def release(self) -> None:
        arr = self._arr
        if arr is not None:
            self._arr = None
            if Arrow._has_fn_ptr(arr.release):
                arr.release(ctypes.byref(arr))

    def __del__(self) -> None:
        self.release()


class _ArrowBuffer(Buffer):
    r"""[PEP 688](https://peps.python.org/pep-0688/) zero-copy `Buffer` view over an `ArrowArray` memory region keeping `_ArrowChunkOwner` alive."""

    __slots__ = ("_owner", "_raw")

    def __init__(self, owner: _ArrowChunkOwner, addr: int, nbytes: int) -> None:
        self._owner = owner
        self._raw = (ctypes.c_uint8 * nbytes).from_address(addr)

    def __buffer__(self, flags: int, /) -> memoryview:
        return memoryview(self._raw)


@final
class Arrow:
    r"""Static namespace for zero-copy [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html) PyCapsule exchange and `Batch` projection.

    Bridges baclib [`Batch`][baclib.struct.Batch] and [`RaggedBatch`][baclib.struct.RaggedBatch]
    containers with any [Apache Arrow](https://arrow.apache.org/) PyCapsule producer or consumer
    ([Polars](https://pola.rs/), [DuckDB](https://duckdb.org/),
    [PyArrow](https://arrow.apache.org/docs/python/)) without requiring PyArrow at runtime.

    Attributes:
        STREAM_CAPSULE_NAME: Canonical PyCapsule name `b"arrow_array_stream"` for the
            [Arrow PyCapsule Interface](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html).

    Examples:
        Export a dictionary of numeric and variable-length binary columns to a PyCapsule and import
        it back:

        ```python
        import numpy as np
        from baclib.arrow import Arrow

        col_ids = Arrow.Column(
            offsets=np.array([0, 4], dtype=np.int32),
            lengths=np.array([4, 4], dtype=np.int32),
            values=np.frombuffer(b"dnaArecA", dtype=np.uint8),
            binary=True,
        )
        capsule = Arrow.export_stream({"locus": col_ids, "length": np.array([1404, 1062], dtype=np.int32)})
        imported = Arrow.import_columns(capsule)
        assert imported["length"].tolist() == [1404, 1062]
        assert Arrow.coerce_column(imported["locus"], "S").tolist() == [b"dnaA", b"recA"]
        ```
    """

    @dataclass(frozen=True, slots=True)
    class Column:
        r"""Intermediate descriptor for [Apache Arrow](https://arrow.apache.org/) variable-length list or binary/UTF-8 columns.

        Mirrors [`RaggedBatch`][baclib.struct.RaggedBatch] tape layout with 0-based start
        `offsets`, element `lengths`, and a flat `values` buffer or nested `Arrow.Column`.

        Attributes:
            offsets: Zero-based start offsets into `values`.
            lengths: Per-row element or byte counts.
            values: Flat 1D [NumPy](https://numpy.org/) array or nested `Arrow.Column`.
            binary: `True` for a raw byte or UTF-8 tape (`"z"`, `"u"`, `"vz"`, `"vu"`); `False`
                for a typed Arrow list (`"+l"`, `"+L"`).
        """

        offsets: Types.Int32Array
        lengths: Types.Int32Array
        values: Any
        binary: bool = False

        def __len__(self) -> int:
            r"""Return the number of rows represented by this ragged column."""
            return len(self.offsets)

    STREAM_CAPSULE_NAME: ClassVar[bytes] = b"arrow_array_stream"

    _SCHEMA_RELEASE_FN: ClassVar[Any] = ArrowSchema._fields_[7][1]
    _ARRAY_RELEASE_FN: ClassVar[Any] = ArrowArray._fields_[8][1]
    _STREAM_GET_SCHEMA_FN: ClassVar[Any] = ArrowArrayStream._fields_[0][1]
    _STREAM_GET_NEXT_FN: ClassVar[Any] = ArrowArrayStream._fields_[1][1]
    _STREAM_GET_LAST_ERROR_FN: ClassVar[Any] = ArrowArrayStream._fields_[2][1]
    _STREAM_RELEASE_FN: ClassVar[Any] = ArrowArrayStream._fields_[3][1]
    _PYCAPSULE_DESTRUCTOR: ClassVar[Any] = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

    _SCHEMA_RELEASE_OFFSET: ClassVar[int] = int(ArrowSchema.__dict__["release"].offset)
    _ARRAY_RELEASE_OFFSET: ClassVar[int] = int(ArrowArray.__dict__["release"].offset)
    _STREAM_RELEASE_OFFSET: ClassVar[int] = int(ArrowArrayStream.__dict__["release"].offset)

    _PRIMITIVE_FORMATS: ClassVar[dict[str, np.dtype[Any]]] = {
        "c": np.dtype(np.int8),
        "C": np.dtype(np.uint8),
        "s": np.dtype(np.int16),
        "S": np.dtype(np.uint16),
        "i": np.dtype(np.int32),
        "I": np.dtype(np.uint32),
        "l": np.dtype(np.int64),
        "L": np.dtype(np.uint64),
        "f": np.dtype(np.float32),
        "g": np.dtype(np.float64),
    }
    _DTYPE_TO_FORMAT: ClassVar[dict[np.dtype[Any], str]] = {v: k for k, v in _PRIMITIVE_FORMATS.items()}

    _LIVE_EXPORTS: ClassVar[dict[int, Any]] = {}
    _CAPSULE_STREAMS: ClassVar[dict[int, Any]] = {}

    _PY_RAW: ClassVar[Any] = ctypes.PyDLL(None)
    _CAPSULE_NEW: ClassVar[Any] = ctypes.pythonapi.PyCapsule_New
    _CAPSULE_GET_PTR: ClassVar[Any] = ctypes.pythonapi.PyCapsule_GetPointer
    _CAPSULE_GET_PTR_RAW: ClassVar[Any] = _PY_RAW.PyCapsule_GetPointer
    _CAPSULE_IS_VALID: ClassVar[Any] = ctypes.pythonapi.PyCapsule_IsValid
    _CAPSULE_IS_VALID_RAW: ClassVar[Any] = _PY_RAW.PyCapsule_IsValid
    _DESTROY_CALLBACK: ClassVar[Any] = None

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        r"""Disallow instantiation of the static `Arrow` namespace."""
        raise TypeError("Arrow is a static namespace class and cannot be instantiated.")

    @classmethod
    def _init_c_api(cls) -> None:
        cls._CAPSULE_NEW.argtypes = [ctypes.c_void_p, ctypes.c_char_p, cls._PYCAPSULE_DESTRUCTOR]
        cls._CAPSULE_NEW.restype = ctypes.py_object
        cls._CAPSULE_GET_PTR.argtypes = [ctypes.py_object, ctypes.c_char_p]
        cls._CAPSULE_GET_PTR.restype = ctypes.c_void_p
        cls._CAPSULE_GET_PTR_RAW.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        cls._CAPSULE_GET_PTR_RAW.restype = ctypes.c_void_p
        cls._CAPSULE_IS_VALID.argtypes = [ctypes.py_object, ctypes.c_char_p]
        cls._CAPSULE_IS_VALID.restype = ctypes.c_int
        cls._CAPSULE_IS_VALID_RAW.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        cls._CAPSULE_IS_VALID_RAW.restype = ctypes.c_int

        @cls._PYCAPSULE_DESTRUCTOR
        def _destroy(capsule_ptr: int) -> None:
            if capsule_ptr and cls._CAPSULE_IS_VALID_RAW(capsule_ptr, cls.STREAM_CAPSULE_NAME):
                addr = int(cls._CAPSULE_GET_PTR_RAW(capsule_ptr, cls.STREAM_CAPSULE_NAME))
                ptr = ctypes.cast(addr, ctypes.POINTER(ArrowArrayStream))
                if cls._has_fn_ptr(ptr.contents.release):
                    ptr.contents.release(ptr)
                cls._CAPSULE_STREAMS.pop(addr, None)

        cls._DESTROY_CALLBACK = _destroy

    @staticmethod
    def _has_fn_ptr(fn_ptr: Any) -> bool:
        return ctypes.cast(fn_ptr, ctypes.c_void_p).value is not None

    @staticmethod
    def _null_release_field(struct_obj: ctypes.Structure, release_offset: int) -> None:
        ctypes.memset(ctypes.addressof(struct_obj) + release_offset, 0, ctypes.sizeof(ctypes.c_void_p))

    @classmethod
    def pack_bytes(
        cls,
        offsets: Types.Int32Array,
        lengths: Types.Int32Array,
        data: Types.UInt8Array,
    ) -> Types.BytesArray:
        r"""Pack variable-length byte slices `(offsets, lengths, data)` into a contiguous fixed-width `BytesArray`.

        Dispatches to a [Rust](https://www.rust-lang.org/) kernel that copies each slice
        `data[offsets[i] : offsets[i] + lengths[i]]` into a zero-padded byte matrix viewed as a
        fixed-width [NumPy](https://numpy.org/) byte array in $O(N \cdot \max_i \ell_i)$ time.

        Args:
            offsets: Zero-based start offsets into `data` for $N$ records.
            lengths: Per-record byte lengths for $N$ records.
            data: Flat contiguous byte tape holding all record bytes.

        Returns:
            Contiguous fixed-width byte array of length $N$ padded to the maximum record length.
        """
        n = len(offsets)
        if n == 0:
            return np.empty(0, dtype="|S1")
        max_len = max(int(np.max(lengths)), 1)
        mat = Native.arrow_pack_fixed_bytes(offsets, lengths, data, max_len)
        return mat.view(f"|S{max_len}").reshape(n)

    @staticmethod
    def unpack_fixed_bytes(
        arr: Types.BytesArray,
        *,
        strip: bool = False,
    ) -> tuple[Types.Int32Array, Types.Int32Array, Types.UInt8Array]:
        r"""Unpack a 1D fixed-width `BytesArray` into ragged `(offsets, lengths, data)` buffers.

        Dispatches to a [Rust](https://www.rust-lang.org/) SIMD kernel that trims trailing NUL
        padding (and surrounding ASCII whitespace when `strip=True`) in $O(N \cdot W)$ time.

        Args:
            arr: 1D fixed-width byte-string array (`|S{W}`).
            strip: When `True`, also trim leading and trailing ASCII whitespace.

        Returns:
            Tuple `(offsets, lengths, data)` of read-only 1D arrays for the unpacked byte slices.
        """
        return Native.arrow_unpack_fixed_bytes(arr, strip=strip)

    # Import Helpers (Arrow C Stream -> Zero-Copy NumPy / `Arrow.Column`) -----------------------------------------------
    @staticmethod
    def _zero_copy_1d(
        owner: _ArrowChunkOwner, ptr_void: int | None, dtype: np.dtype[Any], offset: int, length: int
    ) -> Any:
        if length == 0 or not ptr_void:
            return np.empty(0, dtype=dtype)
        buf = _ArrowBuffer(owner, int(ptr_void) + offset * dtype.itemsize, length * dtype.itemsize)
        arr = np.frombuffer(buf, dtype=dtype, count=length)
        arr.flags.writeable = False
        return arr

    @staticmethod
    def _decode_bool_bitmap(ptr_void: int | None, offset: int, length: int) -> Types.BoolArray:
        if length == 0 or not ptr_void:
            return np.empty(0, dtype=np.bool_)
        byte_start = offset >> 3
        bit_rem = offset & 7
        nbytes = (bit_rem + length + 7) >> 3
        raw = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(int(ptr_void) + byte_start))
        out = np.unpackbits(raw, bitorder="little")[bit_rem : bit_rem + length].astype(np.bool_, copy=True)
        out.flags.writeable = False
        return out

    @classmethod
    def _decode_binary_view(cls, arr: ArrowArray) -> Arrow.Column:
        r"""Decode [Apache Arrow](https://arrow.apache.org/) 1.4 `"vu"` / `"vz"` (Utf8View / BinaryView) descriptors and variadic buffers."""
        length = int(arr.length)
        offset = int(arr.offset)
        if length == 0 or not arr.buffers[1]:
            empty_i32 = np.empty(0, dtype=np.int32)
            return cls.Column(empty_i32, empty_i32, np.empty(0, dtype=np.uint8), binary=True)
        views_addr = int(arr.buffers[1]) + offset * 16
        n_var = max(int(arr.n_buffers) - 2, 0)
        buf_ptrs = np.array([int(arr.buffers[2 + j] or 0) for j in range(n_var)], dtype=np.uint64)
        offsets, lengths, out_data = Native.arrow_decode_binary_view(views_addr, length, buf_ptrs)
        return cls.Column(offsets, lengths, out_data, binary=True)

    @classmethod
    def _import_column_chunk(cls, schema: ArrowSchema, arr: ArrowArray, owner: _ArrowChunkOwner) -> Any:
        fmt = (schema.format or b"").decode("ascii")
        length = int(arr.length)
        offset = int(arr.offset)

        if (dt := cls._PRIMITIVE_FORMATS.get(fmt)) is not None:
            return cls._zero_copy_1d(owner, arr.buffers[1], dt, offset, length)

        if fmt == "b":
            return cls._decode_bool_bitmap(arr.buffers[1], offset, length)

        if fmt.startswith("w:"):
            width = max(int(fmt.split(":", 1)[1]), 1)
            return cls._zero_copy_1d(owner, arr.buffers[1], np.dtype(f"|S{width}"), offset, length)

        if fmt in ("z", "u", "Z", "U"):
            if length == 0:
                empty_i32 = np.empty(0, dtype=np.int32)
                return cls.Column(empty_i32, empty_i32, np.empty(0, dtype=np.uint8), binary=True)
            off_dt = np.dtype(np.int64) if fmt in ("Z", "U") else np.dtype(np.int32)
            raw_ptr = cls._zero_copy_1d(owner, arr.buffers[1], off_dt, offset, length + 1)
            base_byte = int(raw_ptr[0])
            total_bytes = int(raw_ptr[-1]) - base_byte
            offsets = np.ascontiguousarray(raw_ptr[:-1] - base_byte, dtype=np.int32)
            lengths = np.ascontiguousarray(raw_ptr[1:] - raw_ptr[:-1], dtype=np.int32)
            data = cls._zero_copy_1d(owner, arr.buffers[2], np.dtype(np.uint8), base_byte, total_bytes)
            offsets.flags.writeable = False
            lengths.flags.writeable = False
            return cls.Column(offsets, lengths, data, binary=True)

        if fmt in ("vu", "vz"):
            return cls._decode_binary_view(arr)

        if fmt in ("+l", "+L"):
            child_schema = schema.children[0].contents
            child_arr = arr.children[0].contents
            if length == 0:
                empty_i32 = np.empty(0, dtype=np.int32)
                empty_vals = cls._import_column_chunk(child_schema, child_arr, owner)
                return cls.Column(empty_i32, empty_i32, cls._slice_imported_values(empty_vals, 0, 0), binary=False)
            off_dt = np.dtype(np.int64) if fmt == "+L" else np.dtype(np.int32)
            raw_ptr = cls._zero_copy_1d(owner, arr.buffers[1], off_dt, offset, length + 1)
            base_elem = int(raw_ptr[0])
            end_elem = int(raw_ptr[-1])
            offsets = np.ascontiguousarray(raw_ptr[:-1] - base_elem, dtype=np.int32)
            lengths = np.ascontiguousarray(raw_ptr[1:] - raw_ptr[:-1], dtype=np.int32)
            offsets.flags.writeable = False
            lengths.flags.writeable = False
            full_vals = cls._import_column_chunk(child_schema, child_arr, owner)
            sliced_vals = (
                full_vals
                if (base_elem == 0 and end_elem == len(full_vals))
                else cls._slice_imported_values(full_vals, base_elem, end_elem)
            )
            return cls.Column(offsets, lengths, sliced_vals, binary=False)

        if fmt.startswith("+w:"):
            width = int(fmt.split(":", 1)[1])
            child_vals = cls._import_column_chunk(schema.children[0].contents, arr.children[0].contents, owner)
            if not isinstance(child_vals, np.ndarray):
                raise TypeError(f"Unsupported fixed-size list child type for {fmt!r}")
            start = offset * width
            sub = child_vals[start : start + length * width].reshape((length, width))
            sub.flags.writeable = False
            return sub

        raise TypeError(f"Unsupported Arrow C format string {fmt!r} on column {(schema.name or b'').decode('utf-8')!r}")

    @classmethod
    def _slice_imported_values(cls, vals: Any, start: int, stop: int) -> Any:
        if isinstance(vals, cls.Column):
            if stop <= start:
                empty_i32 = np.empty(0, dtype=np.int32)
                return cls.Column(
                    empty_i32, empty_i32, cls._slice_imported_values(vals.values, 0, 0), binary=vals.binary
                )
            sub_len = vals.lengths[start:stop]
            elem_s = int(vals.offsets[start])
            elem_e = int(vals.offsets[stop - 1]) + int(vals.lengths[stop - 1])
            sub_off = np.ascontiguousarray(vals.offsets[start:stop] - elem_s, dtype=np.int32)
            sub_off.flags.writeable = False
            return cls.Column(
                sub_off, sub_len, cls._slice_imported_values(vals.values, elem_s, elem_e), binary=vals.binary
            )
        return vals[start:stop]

    @classmethod
    def _empty_from_schema(cls, schema: ArrowSchema) -> Any:
        fmt = (schema.format or b"").decode("ascii")
        if (dt := cls._PRIMITIVE_FORMATS.get(fmt)) is not None:
            return np.empty(0, dtype=dt)
        if fmt == "b":
            return np.empty(0, dtype=np.bool_)
        if fmt.startswith("w:"):
            return np.empty(0, dtype=f"|S{max(int(fmt.split(':', 1)[1]), 1)}")
        empty_i32 = np.empty(0, dtype=np.int32)
        if fmt in ("z", "u", "Z", "U", "vu", "vz"):
            return cls.Column(empty_i32, empty_i32, np.empty(0, dtype=np.uint8), binary=True)
        if fmt in ("+l", "+L"):
            return cls.Column(empty_i32, empty_i32, cls._empty_from_schema(schema.children[0].contents), binary=False)
        if fmt.startswith("+w:"):
            child = cls._empty_from_schema(schema.children[0].contents)
            return np.empty((0, int(fmt.split(":", 1)[1])), dtype=child.dtype)
        raise TypeError(f"Unsupported Arrow C format string {fmt!r} on column {(schema.name or b'').decode('utf-8')!r}")

    @classmethod
    def _concat_imported_chunks(cls, chunks: list[Any], schema: ArrowSchema) -> Any:
        if len(chunks) == 1:
            return chunks[0]
        if not chunks:
            return cls._empty_from_schema(schema)

        first = chunks[0]
        if isinstance(first, np.ndarray):
            non_empty = [c for c in chunks if len(c) > 0]
            if not non_empty:
                return first
            if len(non_empty) == 1:
                return non_empty[0]
            if first.dtype.kind == "S":
                max_w = max(c.dtype.itemsize for c in non_empty)
                out = np.concatenate([c.astype(f"|S{max_w}", copy=False) for c in non_empty], axis=0)
            else:
                out = np.concatenate(non_empty, axis=0)
            out.flags.writeable = False
            return out

        if isinstance(first, cls.Column):
            non_empty_c = [c for c in chunks if len(c) > 0]
            if not non_empty_c:
                return first
            if len(non_empty_c) == 1:
                return non_empty_c[0]
            lengths = np.concatenate([c.lengths for c in non_empty_c]).astype(np.int32, copy=False)
            offsets = np.empty(len(lengths), dtype=np.int32)
            offsets[0] = 0
            if len(lengths) > 1:
                np.cumsum(lengths[:-1], dtype=np.int32, out=offsets[1:])
            offsets.flags.writeable = False
            lengths.flags.writeable = False
            if first.binary:
                data_parts = [c.values for c in non_empty_c if len(c.values) > 0]
                data = np.concatenate(data_parts) if data_parts else np.empty(0, dtype=np.uint8)
                data.flags.writeable = False
                return cls.Column(offsets, lengths, data, binary=True)
            vals = cls._concat_imported_chunks([c.values for c in non_empty_c], schema.children[0].contents)
            return cls.Column(offsets, lengths, vals, binary=False)

        raise TypeError(f"Unsupported chunk type {type(first).__name__}")

    @classmethod
    def import_columns(cls, source: Any) -> dict[str, Any]:
        r"""Import named columns from any `__arrow_c_stream__` provider with zero-copy numeric and tape buffers.

        Consumes the [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html),
        binds single-chunk primitive, fixed-binary, and byte-tape buffers directly as read-only
        [NumPy](https://numpy.org/) views backed by [PEP 688](https://peps.python.org/pep-0688/)
        `_ArrowBuffer` lifetime guards, decodes bit-packed booleans and Arrow 1.4 Utf8View /
        BinaryView (`"vu"`/`"vz"`) buffers, and concatenates multi-chunk streams into contiguous
        arrays. Releases the C `ArrowSchema` and `ArrowArrayStream` handles before returning.

        Args:
            source: Object exposing `__arrow_c_stream__()` (such as a [Polars](https://pola.rs/)
                DataFrame, [DuckDB](https://duckdb.org/) relation,
                [PyArrow](https://arrow.apache.org/docs/python/) Table, or baclib `Batch`) or a raw
                `b"arrow_array_stream"` PyCapsule.

        Returns:
            Ordered dictionary mapping column names to read-only NumPy arrays or
            [`Arrow.Column`][baclib.arrow.Arrow.Column] descriptors.

        Raises:
            TypeError: If `source` does not provide a valid `b"arrow_array_stream"` PyCapsule, its
                root schema is not a struct (`"+s"`), or a column uses an unsupported Arrow format.
            RuntimeError: If the C stream's `get_schema` or `get_next` returns a non-zero error code.
        """
        stream_fn = getattr(source, "__arrow_c_stream__", None)
        capsule = stream_fn() if callable(stream_fn) else source
        if not cls._CAPSULE_IS_VALID(capsule, cls.STREAM_CAPSULE_NAME):
            raise TypeError(f"Object {type(source).__name__!r} did not provide a valid 'arrow_array_stream' PyCapsule")

        stream_ptr = ctypes.cast(
            cls._CAPSULE_GET_PTR(capsule, cls.STREAM_CAPSULE_NAME), ctypes.POINTER(ArrowArrayStream)
        )
        stream = stream_ptr.contents
        root_schema = ArrowSchema()
        try:
            rc = stream.get_schema(stream_ptr, ctypes.byref(root_schema))
            if rc != 0:
                err_b = stream.get_last_error(stream_ptr) if cls._has_fn_ptr(stream.get_last_error) else b""
                raise RuntimeError(f"ArrowArrayStream.get_schema failed (rc={rc}): {(err_b or b'').decode('utf-8')}")

            root_fmt = (root_schema.format or b"").decode("ascii")
            if root_fmt != "+s":
                raise TypeError(f"Expected top-level struct schema '+s', got {root_fmt!r}")

            n_cols = int(root_schema.n_children)
            col_names = [
                (root_schema.children[j].contents.name or f"col_{j}".encode()).decode("utf-8") for j in range(n_cols)
            ]
            col_chunks: list[list[Any]] = [[] for _ in range(n_cols)]

            while True:
                chunk = ArrowArray()
                rc_next = stream.get_next(stream_ptr, ctypes.byref(chunk))
                if rc_next != 0:
                    err_b = stream.get_last_error(stream_ptr) if cls._has_fn_ptr(stream.get_last_error) else b""
                    raise RuntimeError(
                        f"ArrowArrayStream.get_next failed (rc={rc_next}): {(err_b or b'').decode('utf-8')}"
                    )
                if not cls._has_fn_ptr(chunk.release):
                    break
                owner = _ArrowChunkOwner(chunk)
                if int(chunk.length) == 0:
                    owner.release()
                    continue
                for j in range(n_cols):
                    col_chunks[j].append(
                        cls._import_column_chunk(root_schema.children[j].contents, chunk.children[j].contents, owner)
                    )

            return {
                col_names[j]: cls._concat_imported_chunks(col_chunks[j], root_schema.children[j].contents)
                for j in range(n_cols)
            }
        finally:
            if cls._has_fn_ptr(root_schema.release):
                root_schema.release(ctypes.byref(root_schema))
            if cls._has_fn_ptr(stream.release):
                stream.release(stream_ptr)

    # Export Helpers (Zero-Copy baclib Columns -> Arrow C Stream PyCapsule) ------------------------------------------
    @classmethod
    def _build_schema_node(
        cls, fmt: bytes, name: bytes, children: Sequence[ArrowSchema] = ()
    ) -> tuple[ArrowSchema, list[Any]]:
        keep: list[Any] = [fmt, name]
        schema = ArrowSchema()
        schema.format = fmt
        schema.name = name
        schema.metadata = None
        schema.flags = 0
        schema.n_children = len(children)
        if children:
            ptr_arr = (ctypes.POINTER(ArrowSchema) * len(children))(*[ctypes.pointer(c) for c in children])
            schema.children = ctypes.cast(ptr_arr, ctypes.POINTER(ctypes.POINTER(ArrowSchema)))
            keep.extend(children)
            keep.append(ptr_arr)
        else:
            schema.children = None
        schema.dictionary = None

        state_id_holder: list[int] = []

        @cls._SCHEMA_RELEASE_FN
        def _release_schema(ptr: Any) -> None:
            s = ptr.contents
            if not cls._has_fn_ptr(s.release):
                return
            for idx in range(int(s.n_children)):
                child_p = s.children[idx]
                if cls._has_fn_ptr(child_p.contents.release):
                    child_p.contents.release(child_p)
            cls._null_release_field(s, cls._SCHEMA_RELEASE_OFFSET)
            if state_id_holder:
                cls._LIVE_EXPORTS.pop(state_id_holder[0], None)

        schema.release = _release_schema
        keep.append(_release_schema)
        sid = id(keep)
        state_id_holder.append(sid)
        cls._LIVE_EXPORTS[sid] = keep
        return schema, keep

    @classmethod
    def _build_array_node(
        cls,
        length: int,
        buffers: Sequence[int | None],
        pins: Sequence[Any],
        children: Sequence[ArrowArray] = (),
    ) -> ArrowArray:
        keep: list[Any] = list(pins)
        arr = ArrowArray()
        arr.length = length
        arr.null_count = 0
        arr.offset = 0
        arr.n_buffers = len(buffers)
        buf_arr = (ctypes.c_void_p * len(buffers))(*[ctypes.c_void_p(b or 0) for b in buffers])
        arr.buffers = ctypes.cast(buf_arr, ctypes.POINTER(ctypes.c_void_p))
        keep.append(buf_arr)

        arr.n_children = len(children)
        if children:
            c_ptrs = (ctypes.POINTER(ArrowArray) * len(children))(*[ctypes.pointer(c) for c in children])
            arr.children = ctypes.cast(c_ptrs, ctypes.POINTER(ctypes.POINTER(ArrowArray)))
            keep.extend(children)
            keep.append(c_ptrs)
        else:
            arr.children = None
        arr.dictionary = None

        state_id_holder: list[int] = []

        @cls._ARRAY_RELEASE_FN
        def _release_array(ptr: Any) -> None:
            a = ptr.contents
            if not cls._has_fn_ptr(a.release):
                return
            for idx in range(int(a.n_children)):
                child_p = a.children[idx]
                if cls._has_fn_ptr(child_p.contents.release):
                    child_p.contents.release(child_p)
            cls._null_release_field(a, cls._ARRAY_RELEASE_OFFSET)
            if state_id_holder:
                cls._LIVE_EXPORTS.pop(state_id_holder[0], None)

        arr.release = _release_array
        keep.append(_release_array)
        sid = id(keep)
        state_id_holder.append(sid)
        cls._LIVE_EXPORTS[sid] = keep
        return arr

    @classmethod
    def _prepare_export_spec(
        cls, name: str, col: Any
    ) -> tuple[Callable[[], ArrowSchema], Callable[[], ArrowArray], int]:
        name_b = name.encode("utf-8")

        if isinstance(col, cls.Column):
            n = len(col)
            indptr = np.empty(n + 1, dtype=np.int32)
            indptr[0] = 0
            if n > 0:
                indptr[1:] = col.offsets + col.lengths
            if col.binary:
                data_c = np.ascontiguousarray(col.values, dtype=np.uint8)
                return (
                    lambda: cls._build_schema_node(b"z", name_b)[0],
                    lambda: cls._build_array_node(
                        n,
                        (None, int(indptr.ctypes.data), int(data_c.ctypes.data) if len(data_c) > 0 else 0),
                        (indptr, data_c),
                    ),
                    n,
                )
            child_s_fn, child_a_fn, _ = cls._prepare_export_spec("item", col.values)
            return (
                lambda: cls._build_schema_node(b"+l", name_b, (child_s_fn(),))[0],
                lambda: cls._build_array_node(n, (None, int(indptr.ctypes.data)), (indptr,), (child_a_fn(),)),
                n,
            )

        if not isinstance(col, np.ndarray):
            raise TypeError(f"Cannot export column {name!r} of type {type(col).__name__!r} to Arrow")

        arr_c = np.ascontiguousarray(col)
        n = int(arr_c.shape[0])

        if arr_c.ndim == 2:
            width = int(arr_c.shape[1])
            flat = arr_c.reshape(n * width)
            child_s_fn, child_a_fn, _ = cls._prepare_export_spec("item", flat)
            fmt_b = f"+w:{width}".encode("ascii")
            return (
                lambda: cls._build_schema_node(fmt_b, name_b, (child_s_fn(),))[0],
                lambda: cls._build_array_node(n, (None,), (arr_c,), (child_a_fn(),)),
                n,
            )

        if arr_c.ndim != 1:
            raise ValueError(f"Arrow export supports 1D or 2D columns, got shape {arr_c.shape} for {name!r}")

        if arr_c.dtype.kind == "b":
            packed = (
                np.empty(0, dtype=np.uint8)
                if len(arr_c) == 0
                else np.packbits(np.ascontiguousarray(arr_c, dtype=np.uint8), bitorder="little")
            )
            ptr = int(packed.ctypes.data) if len(packed) > 0 else 0
            return (
                lambda: cls._build_schema_node(b"b", name_b)[0],
                lambda: cls._build_array_node(n, (None, ptr), (packed,)),
                n,
            )

        if arr_c.dtype.kind == "S":
            width = max(int(arr_c.dtype.itemsize), 1)
            fmt_b = f"w:{width}".encode("ascii")
            ptr = int(arr_c.ctypes.data) if n > 0 else 0
            return (
                lambda: cls._build_schema_node(fmt_b, name_b)[0],
                lambda: cls._build_array_node(n, (None, ptr), (arr_c,)),
                n,
            )

        if (fmt_str := cls._DTYPE_TO_FORMAT.get(arr_c.dtype)) is not None:
            fmt_b = fmt_str.encode("ascii")
            ptr = int(arr_c.ctypes.data) if n > 0 else 0
            return (
                lambda: cls._build_schema_node(fmt_b, name_b)[0],
                lambda: cls._build_array_node(n, (None, ptr), (arr_c,)),
                n,
            )

        raise TypeError(f"Unsupported NumPy dtype {arr_c.dtype!r} for Arrow export on {name!r}")

    @classmethod
    def export_stream(cls, columns: Mapping[str, Any]) -> object:
        r"""Export an ordered column mapping as a zero-copy [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html) PyCapsule.

        Constructs a single-chunk `ArrowArrayStream` whose struct (`"+s"`) schema and child
        `ArrowArray` nodes point directly into the supplied C-contiguous [NumPy](https://numpy.org/)
        arrays and [`Arrow.Column`][baclib.arrow.Arrow.Column] buffers. Backing Python objects are
        pinned in `_LIVE_EXPORTS` until the consumer invokes the C `release` callback.

        Args:
            columns: Ordered mapping of column names to equal-length 1D or 2D NumPy arrays or
                [`Arrow.Column`][baclib.arrow.Arrow.Column] descriptors.

        Returns:
            PyCapsule named `b"arrow_array_stream"` consumable by [Polars](https://pola.rs/),
            [DuckDB](https://duckdb.org/), [PyArrow](https://arrow.apache.org/docs/python/), or
            [`import_columns`][baclib.arrow.Arrow.import_columns].

        Raises:
            ValueError: If column lengths disagree or a NumPy array has dimensionality other than
                1D or 2D.
            TypeError: If a column value or NumPy dtype is unsupported for Arrow C export.
        """
        specs = [cls._prepare_export_spec(name, val) for name, val in columns.items()]
        n_rows = specs[0][2] if specs else 0
        for (name, _), (_, _, col_len) in zip(columns.items(), specs, strict=True):
            if col_len != n_rows:
                raise ValueError(f"Column {name!r} length {col_len} does not match expected batch length {n_rows}")

        stream = ArrowArrayStream()
        emitted = [False]
        state_id_holder: list[int] = []

        @cls._STREAM_GET_SCHEMA_FN
        def _get_schema(_stream_ptr: Any, out_ptr: Any) -> int:
            child_schemas = [s_fn() for s_fn, _, _ in specs]
            root_s, _ = cls._build_schema_node(b"+s", b"", child_schemas)
            ctypes.memmove(out_ptr, ctypes.byref(root_s), ctypes.sizeof(ArrowSchema))
            return 0

        @cls._STREAM_GET_NEXT_FN
        def _get_next(_stream_ptr: Any, out_ptr: Any) -> int:
            if emitted[0] or n_rows == 0:
                ctypes.memset(out_ptr, 0, ctypes.sizeof(ArrowArray))
                return 0
            emitted[0] = True
            child_arrays = [a_fn() for _, a_fn, _ in specs]
            root_a = cls._build_array_node(n_rows, (None,), (), child_arrays)
            ctypes.memmove(out_ptr, ctypes.byref(root_a), ctypes.sizeof(ArrowArray))
            return 0

        @cls._STREAM_GET_LAST_ERROR_FN
        def _get_last_error(_stream_ptr: Any) -> bytes | None:
            return None

        @cls._STREAM_RELEASE_FN
        def _release_stream(ptr: Any) -> None:
            s = ptr.contents
            if not cls._has_fn_ptr(s.release):
                return
            cls._null_release_field(s, cls._STREAM_RELEASE_OFFSET)
            if state_id_holder:
                cls._LIVE_EXPORTS.pop(state_id_holder[0], None)

        stream.get_schema = _get_schema
        stream.get_next = _get_next
        stream.get_last_error = _get_last_error
        stream.release = _release_stream

        payload_keep = [specs, _get_schema, _get_next, _get_last_error, _release_stream]
        sid = id(payload_keep)
        state_id_holder.append(sid)
        cls._LIVE_EXPORTS[sid] = payload_keep

        stream_addr = ctypes.addressof(stream)
        cls._CAPSULE_STREAMS[stream_addr] = stream
        return cls._CAPSULE_NEW(stream_addr, cls.STREAM_CAPSULE_NAME, cls._DESTROY_CALLBACK)

    # SoA `Batch` & `RaggedBatch` Column Projection Helpers -------------------------------------------------------------
    @classmethod
    def coerce_column(cls, val: Any, dtype: Any) -> np.ndarray[Any, Any]:
        r"""Coerce an imported [Apache Arrow](https://arrow.apache.org/) column to a target [NumPy](https://numpy.org/) dtype.

        Packs binary [`Arrow.Column`][baclib.arrow.Arrow.Column] instances into fixed-width byte
        arrays when `dtype` is byte-string (`"S"`), unwraps raw byte tapes when `dtype` is
        `np.uint8`, and casts numeric arrays without copying when dtypes already match.

        Args:
            val: Imported column value (`np.ndarray`, `Arrow.Column`, or array-like).
            dtype: Target NumPy dtype or dtype specifier (such as `np.int32` or `"S"`).

        Returns:
            NumPy array matching `dtype`.

        Raises:
            TypeError: If a binary `Arrow.Column` cannot be coerced to `dtype`.
        """
        dt = np.dtype(dtype)
        if isinstance(val, cls.Column):
            if val.binary and dt.kind == "S":
                return cls.pack_bytes(val.offsets, val.lengths, val.values)
            if val.binary and dt == np.dtype(np.uint8):
                return val.values
            if not val.binary:
                return cls.coerce_column(val.values, dt)
            raise TypeError(f"Cannot coerce binary Arrow.Column to {dt!r}")
        if isinstance(val, np.ndarray):
            if dt.kind == "S" and dt.itemsize == 0 and val.dtype.kind == "S":
                return val if val.dtype.itemsize > 0 else val.astype("|S1")
            return val if val.dtype == dt else val.astype(dt, copy=False)
        return np.asarray(val, dtype="S" if (dt.kind == "S" and dt.itemsize == 0) else dt)

    @classmethod
    def to_columns(cls, batch: Any, prefix: str = "") -> dict[str, Any]:
        r"""Flatten a [`Batch`][baclib.struct.Batch] or [`RaggedBatch`][baclib.struct.RaggedBatch] into an [Apache Arrow](https://arrow.apache.org/) column dict.

        Recursively projects nested batches using dotted column prefixes (`f"{prefix}{field}."`),
        packs ragged tape fields into [`Arrow.Column`][baclib.arrow.Arrow.Column] descriptors
        restricted to `active_bounds`, and delegates to `_to_arrow_columns` if defined on the batch
        class.

        Args:
            batch: Concrete `Batch` or `RaggedBatch` instance to project.
            prefix: Optional dotted key prefix prepended to emitted column names.

        Returns:
            Ordered dictionary mapping column names to [NumPy](https://numpy.org/) arrays or
            `Arrow.Column` objects ready for [`export_stream`][baclib.arrow.Arrow.export_stream].
        """
        if (custom := getattr(type(batch), "_to_arrow_columns", None)) is not None:
            return custom(batch, prefix=prefix)
        if getattr(batch, "_IS_RAGGED", False):
            return cls._ragged_to_columns(batch, prefix=prefix)
        if getattr(batch, "_IS_GRAPH_BATCH", False):
            return cls._graph_to_columns(batch, prefix=prefix)
        out: dict[str, Any] = {}
        shared = getattr(batch, "_shared_fields_set", frozenset())
        for f in batch._all_fields:
            if f in shared:
                continue
            key = f"{prefix}{f}"
            if f in batch._field_dtypes:
                out[key] = getattr(batch, f)
            elif f in batch._nested_fields:
                out.update(cls.to_columns(getattr(batch, f), prefix=f"{key}."))
        return out

    @staticmethod
    def _resolve_target_dtype(batch_cls: type[Any], field_name: str, val: Any) -> np.dtype[Any]:
        default_dt = batch_cls._field_dtypes[field_name]
        arr = val.values if isinstance(val, Arrow.Column) else val
        if isinstance(arr, np.ndarray):
            for fn, allowed, _, _ in getattr(batch_cls, "_init_array_specs", ()):
                if fn == field_name and arr.dtype in allowed:
                    return arr.dtype
        return default_dt

    @classmethod
    def from_columns(cls, batch_cls: type[Any], cols: Mapping[str, Any], prefix: str = "") -> Any:
        r"""Reconstruct a [`Batch`][baclib.struct.Batch] or [`RaggedBatch`][baclib.struct.RaggedBatch] from flattened [Apache Arrow](https://arrow.apache.org/) columns.

        Inverse of [`to_columns`][baclib.arrow.Arrow.to_columns]: resolves nested dotted prefixes,
        coerces every column to its registered `Struct` dtype, unpacks ragged `Arrow.Column`
        offsets and lengths, and fills absent `_shared_fields` with empty sentinels.

        Args:
            batch_cls: Target concrete `Batch` or `RaggedBatch` subclass to instantiate.
            cols: Mapping of column names to imported [NumPy](https://numpy.org/) arrays or
                `Arrow.Column` descriptors.
            prefix: Optional dotted column prefix for nested batch reconstruction.

        Returns:
            Reconstructed immutable instance of `batch_cls`.

        Raises:
            KeyError: If a required non-shared column is missing from `cols`.
        """
        if (custom := getattr(batch_cls, "_from_arrow_columns", None)) is not None:
            return custom(cols, prefix=prefix)
        if getattr(batch_cls, "_IS_RAGGED", False):
            return cls._ragged_from_columns(batch_cls, cols, prefix=prefix)
        if getattr(batch_cls, "_IS_GRAPH_BATCH", False):
            return cls._graph_from_columns(batch_cls, cols, prefix=prefix)
        kwargs: dict[str, Any] = {}
        shared = getattr(batch_cls, "_shared_fields_set", frozenset())
        for f in batch_cls._all_fields:
            key = f"{prefix}{f}"
            if f in batch_cls._field_dtypes:
                if key not in cols:
                    if f in shared:
                        kwargs[f] = np.empty((0,) * batch_cls._field_ndims.get(f, 1), dtype=batch_cls._field_dtypes[f])
                        continue
                    raise KeyError(f"Missing required Arrow column {key!r} for {batch_cls.__name__}")
                kwargs[f] = cls.coerce_column(cols[key], cls._resolve_target_dtype(batch_cls, f, cols[key]))
            elif f in batch_cls._nested_fields:
                child_cls = batch_cls._nested_fields[f]
                if f in shared and not any(ck.startswith(f"{key}.") for ck in cols):
                    kwargs[f] = child_cls.empty()
                else:
                    kwargs[f] = cls.from_columns(child_cls, cols, prefix=f"{key}.")
        return batch_cls(**kwargs)

    @classmethod
    def wrap_shared_column(cls, n_rows: int, val: Any) -> Column:
        r"""Wrap a batch-wide shared array or `Arrow.Column` into an `n_rows`-length list column stored at row 0.

        Allows batch-level metadata tables (such as shared contig tables or alphabet LUTs) to ride
        inside a flat [Apache Arrow](https://arrow.apache.org/) table without duplicating the
        payload across all rows: row 0 spans 0 to `len(val)` and subsequent rows are empty lists.

        Args:
            n_rows: Number of rows in the enclosing Arrow table.
            val: Shared 1D [NumPy](https://numpy.org/) array or `Arrow.Column` payload.

        Returns:
            [`Arrow.Column`][baclib.arrow.Arrow.Column] of length `max(n_rows, 0)` carrying `val`
            in row 0.
        """
        if n_rows <= 0:
            return cls.Column(Types.EMPTY_I32, Types.EMPTY_I32, val, binary=False)
        v_len = len(val)
        offs = np.full(n_rows, v_len, dtype=np.int32)
        offs[0] = 0
        lens = np.zeros(n_rows, dtype=np.int32)
        lens[0] = v_len
        return cls.Column(offs, lens, val, binary=False)

    @classmethod
    def _ragged_to_columns(cls, batch: Any, prefix: str = "") -> dict[str, Any]:
        r"""Flatten a `RaggedBatch` into [Apache Arrow](https://arrow.apache.org/) `Arrow.Column` and record columns."""
        out: dict[str, Any] = {}
        s, e = batch.active_bounds
        norm_offsets = (
            np.ascontiguousarray(batch.offsets - s, dtype=np.int32)
            if len(batch.offsets) > 0 and s != 0
            else batch.offsets
        )
        byte_tape_only = (
            len(batch._ragged_array_fields) == 1
            and not batch._ragged_nested_fields
            and batch._field_dtypes[batch._ragged_array_fields[0]] == np.dtype(np.uint8)
            and batch._field_ndims.get(batch._ragged_array_fields[0], 1) == 1
        )

        for f in batch._all_fields:
            if f in ("offsets", "lengths"):
                continue
            key = f"{prefix}{f}"
            if f in batch._record_fields:
                out[key] = getattr(batch, f)
            elif f in batch._record_nested_fields:
                out.update(cls.to_columns(getattr(batch, f), prefix=f"{key}."))
            elif f in batch._ragged_array_fields:
                active = getattr(batch, f)[s:e]
                out[key] = cls.Column(norm_offsets, batch.lengths, active, binary=byte_tape_only)
            elif f in batch._ragged_nested_fields:
                child = getattr(batch, f)
                sub_child = child if (s == 0 and e == len(child)) else child[s:e]
                for ck, cv in cls.to_columns(sub_child).items():
                    out[f"{key}.{ck}"] = cls.Column(norm_offsets, batch.lengths, cv, binary=False)
        n_rec = len(batch)
        for f in getattr(batch, "_shared_fields", ()):
            key = f"{prefix}{f}"
            if f in batch._field_dtypes:
                out[key] = cls.wrap_shared_column(n_rec, getattr(batch, f))
            elif f in batch._nested_fields:
                for ck, cv in cls.to_columns(getattr(batch, f)).items():
                    out[f"{key}.{ck}"] = cls.wrap_shared_column(n_rec, cv)
        return out

    @classmethod
    def _ragged_from_columns(cls, batch_cls: type[Any], cols: Mapping[str, Any], prefix: str = "") -> Any:
        r"""Reconstruct a `RaggedBatch` subclass `batch_cls` from flattened [Apache Arrow](https://arrow.apache.org/) list/binary and record columns."""
        kwargs: dict[str, Any] = {}
        offsets: Types.Int32Array | None = None
        lengths: Types.Int32Array | None = None

        if f"{prefix}offsets" in cols and f"{prefix}lengths" in cols:
            offsets = cls.coerce_column(cols[f"{prefix}offsets"], np.dtype(np.int32))
            lengths = cls.coerce_column(cols[f"{prefix}lengths"], np.dtype(np.int32))

        for f in batch_cls._record_fields:
            key = f"{prefix}{f}"
            if key not in cols:
                raise KeyError(f"Missing required Arrow record column {key!r} for {batch_cls.__name__}")
            kwargs[f] = cls.coerce_column(cols[key], cls._resolve_target_dtype(batch_cls, f, cols[key]))

        for f, child_cls in batch_cls._record_nested_fields.items():
            kwargs[f] = cls.from_columns(child_cls, cols, prefix=f"{prefix}{f}.")

        for f in batch_cls._ragged_array_fields:
            key = f"{prefix}{f}"
            if key not in cols:
                raise KeyError(f"Missing required Arrow ragged column {key!r} for {batch_cls.__name__}")
            raw_col = cols[key]
            dt = cls._resolve_target_dtype(batch_cls, f, raw_col)
            if isinstance(raw_col, cls.Column):
                if offsets is None:
                    offsets, lengths = raw_col.offsets, raw_col.lengths
                kwargs[f] = (
                    raw_col.values
                    if (raw_col.binary and dt == np.dtype(np.uint8))
                    else cls.coerce_column(raw_col.values, dt)
                )
            else:
                kwargs[f] = cls.coerce_column(raw_col, dt)

        for f, child_cls in batch_cls._ragged_nested_fields.items():
            sub_prefix = f"{prefix}{f}."
            child_cols: dict[str, Any] = {}
            for ck, cv in cols.items():
                if ck.startswith(sub_prefix):
                    inner_name = ck[len(sub_prefix) :]
                    if isinstance(cv, cls.Column):
                        if offsets is None:
                            offsets, lengths = cv.offsets, cv.lengths
                        child_cols[inner_name] = cv.values
                    else:
                        child_cols[inner_name] = cv
            kwargs[f] = cls.from_columns(child_cls, child_cols)

        if offsets is None or lengths is None:
            empty_i32 = np.empty(0, dtype=np.int32)
            offsets, lengths = empty_i32, empty_i32

        for f in getattr(batch_cls, "_shared_fields", ()):
            key = f"{prefix}{f}"
            if f in batch_cls._field_dtypes:
                if key in cols:
                    raw_s = cols[key]
                    raw_v = raw_s.values if isinstance(raw_s, cls.Column) and not raw_s.binary else raw_s
                    kwargs[f] = cls.coerce_column(raw_v, batch_cls._field_dtypes[f])
                else:
                    kwargs[f] = np.empty((0,) * batch_cls._field_ndims.get(f, 1), dtype=batch_cls._field_dtypes[f])
            elif f in batch_cls._nested_fields:
                child_cls = batch_cls._nested_fields[f]
                sub_prefix = f"{key}."
                sub_cols = {
                    ck[len(sub_prefix) :]: (cv.values if isinstance(cv, cls.Column) and not cv.binary else cv)
                    for ck, cv in cols.items()
                    if ck.startswith(sub_prefix)
                }
                kwargs[f] = cls.from_columns(child_cls, sub_cols) if sub_cols else child_cls.empty()

        kwargs["offsets"] = offsets
        kwargs["lengths"] = lengths
        return batch_cls(**kwargs)

    @classmethod
    def _graph_to_columns(cls, batch: Any, prefix: str = "") -> dict[str, Any]:
        r"""Flatten a `Graphs` batch into [Apache Arrow](https://arrow.apache.org/) `Arrow.Column` and record columns."""
        has_slack = len(batch.node_offsets) > 1 and (
            int(batch.node_offsets[0]) > 0 or int(batch.node_offsets[-1]) < len(batch.node_types)
        )
        norm = batch.concat([batch], _copy_single=True) if has_slack else batch
        n_g = len(norm)
        n_offs, n_lens = norm.node_offsets[:-1].astype(np.int32), np.diff(norm.node_offsets).astype(np.int32)
        e_offs = norm.edge_indptr[norm.node_offsets[:-1]].astype(np.int32)
        e_lens = np.diff(norm.edge_indptr[norm.node_offsets]).astype(np.int32)
        cols: dict[str, Any] = {
            f"{prefix}node_types": cls.Column(n_offs, n_lens, norm.node_types, binary=False),
            f"{prefix}node_degrees": cls.Column(n_offs, n_lens, np.diff(norm.edge_indptr), binary=False),
            f"{prefix}edge_targets": cls.Column(e_offs, e_lens, norm.edge_targets, binary=False),
            f"{prefix}edge_types": cls.Column(e_offs, e_lens, norm.edge_types, binary=False),
        }
        for flist, fo, fl in ((norm._node_fields, n_offs, n_lens), (norm._edge_fields, e_offs, e_lens)):
            for f in flist:
                if f in norm._field_dtypes:
                    cols[f"{prefix}{f}"] = cls.Column(fo, fl, getattr(norm, f), binary=False)
        for f in norm._record_fields:
            cols[f"{prefix}{f}"] = getattr(norm, f)
        for f in norm._shared_fields:
            if f in norm._field_dtypes:
                cols[f"{prefix}{f}"] = cls.wrap_shared_column(n_g, getattr(norm, f))
        aux_ip_by_child = {ch_f: ip_f for ip_f, ch_f in norm._aux_indptr_fields}
        for f in norm._nested_fields:
            child = getattr(norm, f)
            wrap: tuple[Types.Int32Array, Types.Int32Array] | None = None
            if f in norm._node_fields_set and len(child) == norm.total_nodes > 0:
                wrap = (n_offs, n_lens)
            elif f in norm._edge_fields_set and len(child) == norm.total_nnz > 0:
                wrap = (e_offs, e_lens)
            elif f in aux_ip_by_child and len(child) > 0:
                ip_a = getattr(norm, aux_ip_by_child[f])
                wrap = (ip_a[:-1].astype(np.int32), np.diff(ip_a).astype(np.int32))
            if wrap is not None:
                cols.update(
                    {
                        f"{prefix}{f}.{ck}": cls.Column(*wrap, cv, binary=False)
                        for ck, cv in cls.to_columns(child).items()
                    }
                )
            elif f in norm._shared_fields_set:
                cols.update(
                    {f"{prefix}{f}.{ck}": cls.wrap_shared_column(n_g, cv) for ck, cv in cls.to_columns(child).items()}
                )
            elif getattr(child, "_IS_COLUMNAR_BATCH", False) and len(child) == n_g:
                cols.update(cls.to_columns(child, prefix=f"{prefix}{f}."))
        return cols

    @classmethod
    def _graph_from_columns(cls, batch_cls: type[Any], cols: Mapping[str, Any], prefix: str = "") -> Any:
        r"""Reconstruct a `Graphs` subclass `batch_cls` from flattened [Apache Arrow](https://arrow.apache.org/) columns."""

        def unwrap(raw: Any, dt: np.dtype[Any]) -> np.ndarray[Any, Any]:
            return cls.coerce_column(raw.values if isinstance(raw, cls.Column) else raw, dt)

        nt_raw = cols[f"{prefix}node_types"]
        n_lens = nt_raw.lengths if isinstance(nt_raw, cls.Column) else np.array([len(nt_raw)], dtype=np.int32)
        nt, degs = unwrap(nt_raw, np.dtype(np.uint32)), unwrap(cols[f"{prefix}node_degrees"], np.dtype(np.uint32))
        tg = unwrap(cols[f"{prefix}edge_targets"], np.dtype(np.uint32))
        et = unwrap(cols[f"{prefix}edge_types"], np.dtype(np.uint32))
        no = (
            np.cumulative_sum(n_lens.astype(np.uint32), dtype=np.uint32, include_initial=True)
            if len(n_lens)
            else Types.ZERO_INDPTR_U32
        )
        ip = np.cumulative_sum(degs, dtype=np.uint32, include_initial=True) if len(degs) else Types.ZERO_INDPTR_U32
        kw: dict[str, Any] = dict(zip(batch_cls._GRAPH_FIELDS, (nt, no, ip, tg, et), strict=True))
        kw.update(batch_cls._default_extra_fields(len(nt), len(n_lens), len(tg)))
        for f in (
            *batch_cls._node_fields,
            *batch_cls._edge_fields,
            *batch_cls._record_fields,
            *batch_cls._shared_fields,
        ):
            if f in batch_cls._field_dtypes and f"{prefix}{f}" in cols:
                kw[f] = unwrap(cols[f"{prefix}{f}"], batch_cls._field_dtypes[f])
        aux_ip_by_child = {ch_f: ip_f for ip_f, ch_f in batch_cls._aux_indptr_fields}
        nested_wrapped = (
            batch_cls._shared_fields_set
            | batch_cls._node_fields_set
            | batch_cls._edge_fields_set
            | aux_ip_by_child.keys()
        )
        for f, child_cls in batch_cls._nested_fields.items():
            sub_prefix = f"{prefix}{f}."
            if not any(ck.startswith(sub_prefix) for ck in cols):
                continue
            if f not in nested_wrapped:
                kw[f] = cls.from_columns(child_cls, cols, prefix=sub_prefix)
                continue
            sub_cols: dict[str, Any] = {}
            for ck, cv in cols.items():
                if ck.startswith(sub_prefix):
                    if f in aux_ip_by_child and isinstance(cv, cls.Column):
                        kw[aux_ip_by_child[f]] = np.cumulative_sum(
                            cv.lengths.astype(np.uint32), dtype=np.uint32, include_initial=True
                        )
                    sub_cols[ck[len(sub_prefix) :]] = cv.values if isinstance(cv, cls.Column) and not cv.binary else cv
            kw[f] = cls.from_columns(child_cls, sub_cols)
        return batch_cls(**kw)


Arrow._init_c_api()
