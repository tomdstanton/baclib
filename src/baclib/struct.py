r"""Zero-copy Structure-of-Arrays primitives (`Struct`, `Batch`, `RaggedBatch`, `View`, `Column`, `Embedder`)."""

import annotationlib
import inspect
import sys
from abc import ABC, ABCMeta
from collections.abc import Buffer, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import MISSING, Field, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, ClassVar, Self, TypeAliasType, TypeVar, dataclass_transform, get_args, get_origin, overload

import numpy as np

from baclib._native.loader import Native
from baclib._native.zstd import NativeZstd
from baclib.arrow import Arrow
from baclib.io.bacz import BaczCodec
from baclib.types import Types


# Metaclasses & Root Struct --------------------------------------------------------------------------------------------
class _StructMeta(ABCMeta):
    r"""Metaclass synthesizing `@dataclass(frozen=True, slots=True)` and C-ABI array schemas for `Struct` subclasses."""

    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        *,
        init: bool = True,
        eq: bool = True,
        kw_only: bool = False,
        **kwargs: Any,
    ) -> Any:
        if "__slots__" in namespace:
            return super().__new__(mcls, name, bases, namespace, **kwargs)
        classcell = namespace.get("__classcell__")
        cls: Any = super().__new__(mcls, name, bases, namespace, **kwargs)
        for fname in annotationlib.get_annotations(cls, format=annotationlib.Format.FORWARDREF):
            if fname not in cls.__dict__ and isinstance(getattr(cls, fname, None), property):
                setattr(cls, fname, field())
        cls = dataclass(frozen=True, slots=True, init=init, eq=eq, kw_only=kw_only)(cls)
        if classcell is not None:
            classcell.cell_contents = cls
        cls._init_struct_metadata()
        return cls

    def __init__(
        cls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        *,
        init: bool = True,
        eq: bool = True,
        kw_only: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(name, bases, namespace, **kwargs)


@dataclass_transform(frozen_default=True, field_specifiers=(field,))
class Struct(ABC, metaclass=_StructMeta):
    r"""Root base class for immutable, slotted, C-ABI-aligned structures and SoA batches."""

    __slots__ = ()
    type ArraySpec = tuple[str, tuple[np.dtype[Any], ...], int, bool]

    _IS_STRUCT: ClassVar[bool] = True
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    _field_dtypes: ClassVar[dict[str, np.dtype[Any]]] = {}
    _field_ndims: ClassVar[dict[str, int]] = {}
    _init_array_specs: ClassVar[tuple[ArraySpec, ...]] = ()
    _derived_array_specs: ClassVar[tuple[ArraySpec, ...]] = ()
    _non_init_defaults: ClassVar[tuple[tuple[str, Any, bool], ...]] = ()

    @staticmethod
    def _normalize_array(
        val: Any,
        allowed: tuple[np.dtype[Any], ...],
        ndim: int,
        allow_none: bool,
        cls_name: str,
        field_name: str,
        *,
        lock: bool,
    ) -> np.ndarray[Any, Any] | None:
        if val is None and allow_none:
            return None
        dt0 = allowed[0]
        if dt0.kind == "S":
            if (
                isinstance(val, np.ndarray)
                and val.dtype.kind == "S"
                and val.dtype.itemsize > 0
                and val.ndim == ndim
                and val.flags.c_contiguous
            ):
                if lock and val.flags.writeable:
                    val.flags.writeable = False
                return val
            arr = (
                np.ascontiguousarray(val)
                if (isinstance(val, np.ndarray) and val.dtype.kind == "S")
                else np.ascontiguousarray(val, dtype="S")
            )
            if arr.dtype.itemsize == 0:
                arr = arr.astype("|S1")
        else:
            if (
                isinstance(val, np.ndarray)
                and val.ndim == ndim
                and val.flags.c_contiguous
                and val.dtype.byteorder in ("=", "|")
                and val.dtype in allowed
            ):
                if lock and val.flags.writeable:
                    val.flags.writeable = False
                return val
            target_dt = (
                next(
                    (
                        d
                        for d in allowed
                        if isinstance(val, np.ndarray) and val.dtype.kind == d.kind and val.dtype.itemsize == d.itemsize
                    ),
                    dt0,
                )
                if len(allowed) > 1
                else dt0
            )
            arr = np.ascontiguousarray(val, dtype=target_dt)
        if arr.ndim != ndim:
            raise ValueError(f"{cls_name}.{field_name} expected {ndim}D array, got {arr.ndim}D {arr.shape}.")
        if lock and arr.flags.writeable:
            arr.flags.writeable = False
        return arr

    def _coerce_init_arrays(self, *, lock: bool) -> None:
        cls_name = type(self).__name__
        for fname, allowed, ndim, allow_none in self._init_array_specs:
            cur = getattr(self, fname)
            norm = Struct._normalize_array(cur, allowed, ndim, allow_none, cls_name, fname, lock=lock)
            if norm is not cur:
                object.__setattr__(self, fname, norm)

    def _finalize_arrays(self) -> None:
        self._coerce_init_arrays(lock=True)
        if self._derived_array_specs:
            cls_name = type(self).__name__
            for fname, allowed, ndim, allow_none in self._derived_array_specs:
                cur = getattr(self, fname)
                norm = Struct._normalize_array(cur, allowed, ndim, allow_none, cls_name, fname, lock=True)
                if norm is not cur:
                    object.__setattr__(self, fname, norm)

    def __post_init__(self) -> None:
        if self._init_array_specs or self._derived_array_specs:
            self._finalize_arrays()

    @classmethod
    def _from_native(cls, **slots: Any) -> Self:
        r"""Bind C-contiguous, read-only Rust `BlBuf` arrays directly to slots without `__init__` or `__post_init__`."""
        obj = object.__new__(cls)
        for name, val in slots.items():
            object.__setattr__(obj, name, val)
        for fname, dval, is_factory in cls._non_init_defaults:
            if fname not in slots:
                object.__setattr__(obj, fname, dval() if is_factory else dval)
        return obj

    @classmethod
    def _collect_mro_hints(cls: type[Any]) -> dict[str, Any]:
        hints: dict[str, Any] = {}
        for mro_cls in reversed(cls.__mro__):
            if mro_cls is object:
                continue
            try:
                hints.update(annotationlib.get_annotations(mro_cls, format=annotationlib.Format.VALUE))
            except Exception:
                hints.update(annotationlib.get_annotations(mro_cls, format=annotationlib.Format.FORWARDREF))
        return hints

    @classmethod
    def _init_struct_metadata(cls: type[Any]) -> None:
        if "__dataclass_fields__" not in cls.__dict__:
            return
        if cls.__dict__.get("__eq__") is not None:
            cls.__eq__ = Struct._struct_eq  # type: ignore[method-assign]

        hints = cls._collect_mro_hints()
        dtypes: dict[str, np.dtype[Any]] = {}
        ndims: dict[str, int] = {}
        init_specs: list[Struct.ArraySpec] = []
        derived_specs: list[Struct.ArraySpec] = []
        non_init_defs: list[tuple[str, Any, bool]] = []

        for f in fields(cls):
            if not f.init:
                if f.default is not MISSING:
                    non_init_defs.append((f.name, f.default, False))
                elif f.default_factory is not MISSING:
                    non_init_defs.append((f.name, f.default_factory, True))
            ann = hints.get(f.name, f.type)
            spec = Types.extract_array_specs(ann, cls)
            if spec is None:
                continue
            allowed, ndim, allow_none = spec
            if f.init:
                dtypes[f.name] = allowed[0]
                ndims[f.name] = ndim
                init_specs.append((f.name, allowed, ndim, allow_none))
            else:
                derived_specs.append((f.name, allowed, ndim, allow_none))

        cls._field_dtypes = dtypes
        cls._field_ndims = ndims
        cls._init_array_specs = tuple(init_specs)
        cls._derived_array_specs = tuple(derived_specs)
        cls._non_init_defaults = tuple(non_init_defs)

        user_post = cls.__dict__.get("__post_init__")
        if user_post is not None and (init_specs or derived_specs):

            def _wrapped_post_init(self: Any) -> None:
                self._coerce_init_arrays(lock=False)
                user_post(self)
                self._finalize_arrays()

            cls.__post_init__ = _wrapped_post_init  # type: ignore[method-assign]

    @staticmethod
    def _arrays_equal(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> bool:
        if a is b:
            return True
        return np.array_equal(a, b, equal_nan=(a.dtype.kind == "f" and b.dtype.kind == "f"))

    @staticmethod
    def _values_equal(a: Any, b: Any) -> bool:
        if a is b:
            return True
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and Struct._arrays_equal(a, b)
        if isinstance(a, Struct) and isinstance(b, Struct):
            return a._struct_eq(b)
        if isinstance(a, tuple) and isinstance(b, tuple):
            return len(a) == len(b) and all(Struct._values_equal(x, y) for x, y in zip(a, b, strict=True))
        return bool(a == b)

    def _struct_eq(self, other: object) -> bool:
        r"""Compare two `Struct` instances, handling nested `Struct`, `tuple`, and `np.ndarray` fields safely."""
        if type(self) is not type(other):
            return False
        for f in fields(self):
            if not f.compare:
                continue
            if not self._values_equal(getattr(self, f.name), getattr(other, f.name)):
                return False
        return True

    def replace(self, **changes: Any) -> Self:
        r"""Return a new `Struct` instance with specified fields replaced."""
        return replace(self, **changes)

    def to_bytes(self, *, compress: bool = True, level: int = 3, frame_size: int = 65_536) -> bytes:
        r"""Serialize this `Struct` or `Batch` to a raw or Seekable-Zstandard (`.bacz`) binary payload."""
        return BaczCodec.encode_bytes(self, compress=compress, level=level, frame_size=frame_size)

    @classmethod
    def from_bytes(cls, data: Buffer, *, compressed: bool | None = None) -> Self:
        r"""Deserialize a `Struct` or `Batch` of type `cls` from a raw or Seekable-Zstandard `.bacz` buffer."""
        return BaczCodec.decode_bytes(data, cls, compressed=compressed)  # type: ignore[no-any-return]

    def save(self, path: str | Path, *, compress: bool = True) -> None:
        r"""Serialize this `Struct` or `Batch` to a Seekable-Zstandard `.bacz` file (`compress=True` by default)."""
        Path(path).write_bytes(self.to_bytes(compress=compress))

    @classmethod
    def load(cls, path: str | Path) -> Self:
        r"""Deserialize a `Struct` or `Batch` of type `cls` from a `.bacz` archive on disk."""
        in_path = Path(path)
        with in_path.open("rb") as fh:
            hdr = fh.read(4)
        if hdr == BaczCodec.ZSTD_MAGIC:
            return cls.from_bytes(NativeZstd.decompress_file_buffer(in_path), compressed=False)
        return cls.from_bytes(in_path.read_bytes(), compressed=False)


# Column & Standalone Zero-Copy View Cursor ----------------------------------------------------------------------------
class Column[T]:
    r"""Typed descriptor binding a 1-to-1 array column from the backing `Batch` to a scalar `View` property."""

    __slots__ = ("name", "cast", "_attr_name")

    def __init__(self, name: str | None = None, cast: Callable[[Any], T] | None = None) -> None:
        self.name = name
        self.cast = cast
        self._attr_name: str = name or ""

    def __set_name__(self, owner: type[Any], name: str) -> None:
        if not self.name:
            self.name = name
        self._attr_name = name

    @overload
    def __get__(self, instance: None, owner: type[Any]) -> Self: ...

    @overload
    def __get__(self, instance: View[Any], owner: type[Any] | None = None) -> T: ...

    def __get__(self, instance: View[Any] | None, owner: type[Any] | None = None) -> Any:
        if instance is None:
            return self
        col_name = self.name or self._attr_name
        arr = getattr(instance._batch, col_name)
        val = arr[instance._index]
        if self.cast is not None:
            return self.cast(val)
        match val:
            case np.bool_() | bool():
                return bool(val)
            case np.bytes_() | bytes():
                return bytes(val)
            case np.str_() | str():
                return str(val)
            case np.integer() | int():
                return int(val)
            case np.floating() | float():
                return float(val)
            case _:
                return val


class View[B: Batch[Any] = Any](ABC):
    r"""Zero-copy single-record cursor `(_batch, _index)` into a Structure-of-Arrays [`Batch`][baclib.struct.Batch]."""

    __slots__ = ("_batch", "_index")
    _batch_type: ClassVar[type[Batch[Any]] | None] = None
    _view_fields: ClassVar[tuple[str, ...]] = ()
    _batch: B
    _index: int

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for base in getattr(cls, "__orig_bases__", ()):
            if isinstance(origin := get_origin(base), type) and issubclass(origin, View) and (args := get_args(base)):
                b_arg = get_origin(args[0]) or args[0]
                if isinstance(b_arg, type) and issubclass(b_arg, Batch):
                    cls._batch_type = b_arg
                    break
        if "_view_fields" not in cls.__dict__:
            if "__init__" in cls.__dict__:
                sig = inspect.signature(cls.__init__, annotation_format=annotationlib.Format.FORWARDREF)
                kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                cls._view_fields = tuple(n for n, p in list(sig.parameters.items())[1:] if p.kind in kinds)
            elif cols := tuple(
                dict.fromkeys(
                    k
                    for base in reversed(cls.__mro__)
                    if issubclass(base, View)
                    for k, v in base.__dict__.items()
                    if isinstance(v, Column)
                )
            ):
                cls._view_fields = cols

    def __init__(self, **scalars: Any) -> None:
        self._bind_row(**scalars)

    def _bind_row(self, **scalars: Any) -> None:
        r"""Pack scalar field values into a 1-record batch and bind cursor `(batch, 0)`."""
        batch_cls = self._batch_type
        if batch_cls is None:
            raise TypeError(f"Cannot call _bind_row on {type(self).__name__}: _batch_type is not configured.")
        self._bind_batch(batch_cls.from_row(**scalars), 0)

    def _bind_batch(self, batch: Batch[Any], index: int = 0) -> None:
        r"""Bind this view cursor to `batch` at 0-based record `index`."""
        object.__setattr__(self, "_batch", batch)
        object.__setattr__(self, "_index", int(index))

    @classmethod
    def _from_batch(cls, batch: Batch[Any], index: int = 0) -> Self:
        r"""Create a zero-copy `View` cursor pointing to `batch` at 0-based record `index`."""
        obj = object.__new__(cls)
        object.__setattr__(obj, "_batch", batch)
        object.__setattr__(obj, "_index", int(index))
        return obj

    def to_batch(self) -> B:
        r"""Return a 1-element zero-copy slice of the underlying `Batch` for this record."""
        return self._batch if len(self._batch) == 1 else self._batch[self._index : self._index + 1]

    def __add__(self, other: Self | B) -> B:
        r"""Concatenate this record view with another view or batch of the same record type."""
        match other:
            case _ if isinstance(other, type(self)):
                return type(self._batch).concat((self.to_batch(), other.to_batch()))
            case _ if isinstance(other, type(self._batch)):
                return type(self._batch).concat((self.to_batch(), other))
            case _:
                return NotImplemented

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot assign to {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot delete {name!r}")

    def replace(self, **changes: Any) -> Self:
        r"""Return a new `View` instance with specified logical fields replaced."""
        for k in changes:
            if k not in self._view_fields:
                raise TypeError(f"{type(self).__name__}.replace() got an unexpected keyword argument {k!r}")
        kwargs = {name: changes[name] if name in changes else getattr(self, name) for name in self._view_fields}
        return type(self)(**kwargs)

    def __repr__(self) -> str:
        parts = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._view_fields)
        return f"{type(self).__name__}({parts})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, View) or type(self) is not type(other):
            return False
        if self._batch is other._batch and self._index == other._index:
            return True
        for name in self._view_fields:
            a = getattr(self, name)
            b = getattr(other, name)
            if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
                if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and Struct._arrays_equal(a, b)):
                    return False
            elif a != b:
                return False
        return True

    def to_bytes(self, *, compress: bool = True, level: int = 3, frame_size: int = 65_536) -> bytes:
        r"""Serialize this single-record `View` in memory as a 1-element `.bacz` payload."""
        return self.to_batch().to_bytes(compress=compress, level=level, frame_size=frame_size)

    @classmethod
    def from_bytes(cls, data: Buffer, *, compressed: bool | None = None) -> Self:
        r"""Deserialize a single-record `View` in memory from a 1-element `.bacz` payload."""
        if (batch_cls := cls._batch_type) is None:
            raise TypeError(f"{cls.__name__} has no associated _batch_type for View.from_bytes()")
        return batch_cls.from_bytes(data, compressed=compressed)[0]

    def save(self, path: str | Path, *, compress: bool = True) -> None:
        r"""Serialize this single-record `View` as a 1-element `Batch` to a `.bacz` file."""
        self.to_batch().save(path, compress=compress)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        r"""Deserialize a single-record `View` from a 1-element `.bacz` archive."""
        if (batch_cls := cls._batch_type) is None:
            raise TypeError(f"{cls.__name__} has no associated _batch_type for View.load()")
        return batch_cls.load(path)[0]


# Structure-of-Arrays Batch & RaggedBatch ------------------------------------------------------------------------------
class Batch[T: View[Any] = View[Any]](Struct, ABC):
    r"""Abstract generic base class for Structure-of-Arrays (SoA) batch containers."""

    __slots__ = ()
    _IS_COLUMNAR_BATCH: ClassVar[bool] = False
    _IS_RAGGED: ClassVar[bool] = False
    _IS_GRAPH_BATCH: ClassVar[bool] = False
    _nested_fields: ClassVar[dict[str, type[Any]]] = {}
    _all_fields: ClassVar[tuple[str, ...]] = ()
    _shared_fields: ClassVar[tuple[str, ...]] = ()
    _shared_fields_set: ClassVar[frozenset[str]] = frozenset()
    _primary_field: ClassVar[str] = ""
    _view_type: ClassVar[type[Any] | None] = None

    @classmethod
    def _resolve_nested_spec(cls: type[Any], annotation: Any, field_name: str, *, allow_struct: bool) -> type[Any]:
        r"""Resolve a non-array `Batch` field annotation to a nested `Batch` (or shared `Struct`) subclass."""
        ann = annotation
        if isinstance(ann, (annotationlib.ForwardRef, str)):
            arg = ann.__forward_arg__ if isinstance(ann, annotationlib.ForwardRef) else ann
            mod = sys.modules.get(cls.__module__)
            ann = getattr(mod, arg, arg) if mod is not None else arg
        while isinstance(ann, TypeAliasType):
            ann = ann.__value__
        cand = get_origin(ann) or ann
        if isinstance(cand, type) and (issubclass(cand, Batch) or (allow_struct and issubclass(cand, Struct))):
            return cand
        raise TypeError(f"{cls.__name__}.{field_name} must be annotated as a NumPy array or Batch, got {annotation!r}")

    @classmethod
    def _init_struct_metadata(cls: type[Any]) -> None:
        super()._init_struct_metadata()
        if "_view_type" not in cls.__dict__:
            for base in getattr(cls, "__orig_bases__", ()):
                if (
                    isinstance(origin := get_origin(base), type)
                    and issubclass(origin, Batch)
                    and (args := get_args(base))
                ):
                    cand = getattr(args[0], "__default__", None) if isinstance(args[0], TypeVar) else args[0]
                    if isinstance(cand, type) and issubclass(cand, View):
                        cls._view_type = cand
                        break

        view_cls = cls._view_type
        if (
            view_cls is not None
            and isinstance(view_cls, type)
            and issubclass(view_cls, View)
            and ("_batch_type" not in view_cls.__dict__ or view_cls._batch_type is None)
        ):
            view_cls._batch_type = cls

        if "__dataclass_fields__" not in cls.__dict__:
            return

        shared_acc: list[str] = []
        for mro_cls in reversed(cls.__mro__):
            if issubclass(mro_cls, Batch):
                for sf in mro_cls.__dict__.get("_shared_fields", ()):
                    if sf not in shared_acc:
                        shared_acc.append(sf)
        cls._shared_fields = tuple(shared_acc)
        cls._shared_fields_set = frozenset(shared_acc)

        hints = cls._collect_mro_hints()
        nested: dict[str, type[Any]] = {}
        all_fields: list[str] = []
        for f in fields(cls):
            if not f.init:
                continue
            all_fields.append(f.name)
            if f.name in cls._field_dtypes:
                continue
            ann = hints.get(f.name, f.type)
            nested[f.name] = cls._resolve_nested_spec(ann, f.name, allow_struct=(f.name in cls._shared_fields_set))

        cls._nested_fields = nested
        cls._all_fields = tuple(all_fields)
        if not any("_primary_field" in b.__dict__ and b is not Batch for b in cls.__mro__ if issubclass(b, Batch)):
            cls._primary_field = next(
                (f for f in all_fields if f not in cls._shared_fields_set), all_fields[0] if all_fields else ""
            )
        cls._IS_COLUMNAR_BATCH = bool(cls._IS_RAGGED or cls._IS_GRAPH_BATCH or cls.__len__ is Batch.__len__)
        cls.__eq__ = cls._container_eq  # type: ignore[method-assign]

    def _container_eq(self, other: object) -> bool:
        r"""Compare two containers for exact array and nested-container equality across all registered SoA fields."""
        if type(self) is not type(other):
            return False
        return all(
            Struct._arrays_equal(getattr(self, name), getattr(other, name)) for name in self._field_dtypes
        ) and all(getattr(self, name) == getattr(other, name) for name in self._nested_fields)

    def __len__(self) -> int:
        r"""Return the number of records in the batch."""
        return len(getattr(self, self._primary_field))

    def _resolve_index(self, item: int | np.integer[Any]) -> int:
        r"""Normalize a potentially negative integer index and validate bounds."""
        n = len(self)
        idx = int(item) + n if int(item) < 0 else int(item)
        if idx < 0 or idx >= n:
            raise IndexError(f"{type(self).__name__} index {item} out of range for batch of length {n}")
        return idx

    def _get_view(self, idx: int) -> T:
        r"""Return a zero-copy view cursor `T` at normalized 0-based index `idx`."""
        if (view_cls := self._view_type) is None:
            raise NotImplementedError(f"{type(self).__name__} must implement _get_view(idx)")
        return view_cls._from_batch(self, idx)

    def _empty_preserving_shared(self) -> Self:
        r"""Return a 0-length batch preserving any `_shared_fields` arrays/containers from `self`."""
        shared = self._shared_fields_set
        return type(self)(
            **{
                f: getattr(self, f)
                if f in shared
                else (
                    np.empty((0, *getattr(self, f).shape[1:]), dtype=self._field_dtypes[f])
                    if f in self._field_dtypes
                    else self._nested_fields[f].empty()
                )
                for f in self._all_fields
            }
        )

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        r"""Slice all 1D/ND SoA arrays and 1-to-1 nested containers while preserving `_shared_fields`."""
        shared = self._shared_fields_set
        if isinstance(item, slice) and item.step in (None, 1):
            start, stop, _ = item.indices(len(self))
            if stop <= start:
                return self._empty_preserving_shared()
            return type(self)(
                **{f: getattr(self, f) if f in shared else getattr(self, f)[item] for f in self._all_fields}
            )
        indices = self._normalize_indices(item)
        if len(indices) == 0:
            return self._empty_preserving_shared()
        return type(self)(
            **{f: getattr(self, f) if f in shared else getattr(self, f)[indices] for f in self._all_fields}
        )

    @overload
    def __getitem__(self, item: int | np.integer[Any]) -> T: ...
    @overload
    def __getitem__(self, item: slice | np.ndarray[tuple[int], Any] | list[Any]) -> Self: ...
    @overload
    def __getitem__(
        self, item: int | np.integer[Any] | slice | np.ndarray[tuple[int], Any] | list[Any]
    ) -> T | Self: ...

    def __getitem__(self, item: int | np.integer[Any] | slice | np.ndarray[tuple[int], Any] | list[Any]) -> T | Self:
        r"""Access a single view record `T` by integer index, or a sliced container `Self` by slice/mask."""
        return (
            self._get_view(self._resolve_index(item)) if isinstance(item, (int, np.integer)) else self._get_slice(item)
        )

    def __iter__(self) -> Iterator[T]:
        r"""Iterate over the container, yielding each view `T` in order."""
        for i in range(len(self)):
            yield self._get_view(i)

    def _normalize_indices(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Types.Int32Array:
        r"""Normalize a slice, boolean mask, or integer index sequence into a 1D `int32` index array."""
        n = len(self)
        match item:
            case slice():
                return np.arange(n, dtype=np.int32)[item]
            case np.ndarray() | Sequence() if not isinstance(item, (str, bytes, bytearray)):
                arr = np.asarray(item)
                if arr.dtype.kind == "b":
                    return np.nonzero(arr)[0].astype(np.int32)
                if len(arr) == 0:
                    return np.empty(0, dtype=np.int32)
                indices = arr.astype(np.int32, copy=False)
                return np.where(indices < 0, indices + n, indices) if np.any(indices < 0) else indices
            case _:
                raise TypeError(f"Unsupported index type: {type(item).__name__}")

    def filter(self, mask: Types.BoolArray | list[bool]) -> Self:
        r"""Return a filtered container containing only records where `mask` is True."""
        return self._get_slice(mask)

    @classmethod
    def from_row(cls, **scalars: Any) -> Self:
        r"""Construct a 1-record Structure-of-Arrays batch from scalar field values."""
        kwargs: dict[str, Any] = {}
        for f in cls._all_fields:
            if f in scalars:
                val = scalars[f]
            elif (
                cls._view_type is not None
                and (
                    col_name := next(
                        (
                            k
                            for base in cls._view_type.__mro__
                            if issubclass(base, View)
                            for k, v in base.__dict__.items()
                            if isinstance(v, Column) and (v.name or k) == f and k in scalars
                        ),
                        None,
                    )
                )
                is not None
            ):
                val = scalars[col_name]
            elif f.endswith("s") and f[:-1] in scalars:
                val = scalars[f[:-1]]
            else:
                val = None

            if f in cls._field_dtypes:
                dt = cls._field_dtypes[f]
                ndim = cls._field_ndims.get(f, 1)
                if dt.kind == "S":
                    raw_b = val.encode("utf-8") if isinstance(val, str) else (b"" if val is None else bytes(val))
                    item_len = max(len(raw_b), 1)
                    arr = np.array([raw_b], dtype=f"|S{item_len}")
                elif isinstance(val, np.ndarray):
                    arr = val.astype(dt, copy=False)
                    arr = np.expand_dims(arr, 0) if arr.ndim < ndim else arr
                else:
                    arr = np.array([val], dtype=dt)
                    arr = arr.reshape(1, *arr.shape[1:]) if ndim > 1 and arr.ndim < ndim else arr
                kwargs[f] = arr
            elif f in cls._nested_fields:
                child_cls = cls._nested_fields[f]
                kwargs[f] = val if isinstance(val, child_cls) else child_cls.from_row(**(val or {}))
            else:
                kwargs[f] = val
        return cls(**kwargs)

    @classmethod
    def empty(cls) -> Self:
        r"""Create an empty 0-length container with registered `np.dtype` arrays and empty nested containers."""
        return cls(
            **{f: np.empty((0,) * cls._field_ndims.get(f, 1), dtype=dt) for f, dt in cls._field_dtypes.items()},
            **{f: child_cls.empty() for f, child_cls in cls._nested_fields.items()},
        )

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        r"""Concatenate multiple containers of the same type into a single batch."""
        all_b = list(batches)
        if not (batches_list := [b for b in all_b if len(b) > 0]):
            return all_b[0]._empty_preserving_shared() if all_b else cls.empty()
        if len(batches_list) == 1:
            return batches_list[0]
        shared = cls._shared_fields_set
        return cls(
            **{
                f: getattr(batches_list[0], f) if f in shared else np.concatenate([getattr(b, f) for b in batches_list])
                for f in cls._field_dtypes
            },
            **{
                f: getattr(batches_list[0], f)
                if f in shared
                else child_cls.concat([getattr(b, f) for b in batches_list])
                for f, child_cls in cls._nested_fields.items()
            },
        )

    def __add__(self, other: Self | T) -> Self:
        r"""Concatenate this batch with another batch of the same type or a single view `View`."""
        match other:
            case _ if isinstance(other, type(self)):
                return type(self).concat((self, other))
            case View() if self._view_type is not None and isinstance(other, self._view_type):
                return type(self).concat((self, other.to_batch()))
            case _:
                return NotImplemented

    @classmethod
    def from_list(cls, items: Sequence[T]) -> Self:
        r"""Pack a sequence of [`View`][baclib.struct.View] instances into a batch container."""
        if not items:
            return cls.empty()
        n = len(items)
        first_b = items[0]._batch
        if isinstance(first_b, cls) and all(it._batch is first_b for it in items):
            start_idx = items[0]._index
            if all(it._index == start_idx + i for i, it in enumerate(items)):
                if start_idx == 0 and len(first_b) == n:
                    return first_b
                return first_b._get_slice(slice(start_idx, start_idx + n))
            indices = np.array([it._index for it in items], dtype=np.int32)
            return first_b._get_slice(indices)
        return cls.concat(
            [
                it._batch if (type(it._batch) is cls and len(it._batch) == 1 and it._index == 0) else it.to_batch()
                for it in items
            ]
        )

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        r"""Export this batch as a zero-copy Apache Arrow `arrow_array_stream` PyCapsule."""
        if requested_schema is not None:
            raise NotImplementedError("Schema casting via requested_schema is not supported")
        return Arrow.export_stream(Arrow.to_columns(self))

    @classmethod
    def from_arrow(cls, source: Any) -> Self:
        r"""Construct a `Batch` from any `__arrow_c_stream__` provider (e.g. `DuckDBPyRelation` or `Polars`)."""
        cols = source if isinstance(source, Mapping) else Arrow.import_columns(source)
        return Arrow.from_columns(cls, cols)


class RaggedBatch[T: View[Any] = View[Any]](Batch[T], ABC):
    r"""Abstract generic base class for ragged Structure-of-Arrays (SoA) containers."""

    __slots__ = ()
    _IS_RAGGED: ClassVar[bool] = True
    _ragged_fields: ClassVar[tuple[str, ...]] = ()
    _ragged_fields_set: ClassVar[frozenset[str]] = frozenset()
    _ragged_array_fields: ClassVar[tuple[str, ...]] = ()
    _ragged_nested_fields: ClassVar[dict[str, type[Batch[Any]]]] = {}
    _record_fields: ClassVar[tuple[str, ...]] = ()
    _record_nested_fields: ClassVar[dict[str, type[Batch[Any]]]] = {}

    @property
    def offsets(self) -> Types.Int32Array:
        r"""Per-record 0-based start offsets into ragged element tapes (overridden by concrete subclass slot)."""
        raise NotImplementedError

    @property
    def lengths(self) -> Types.Int32Array:
        r"""Per-record element counts into ragged element tapes (overridden by concrete subclass slot)."""
        raise NotImplementedError

    @classmethod
    def _init_struct_metadata(cls: type[Any]) -> None:
        super()._init_struct_metadata()
        if "__dataclass_fields__" not in cls.__dict__:
            return
        ragged_set = frozenset(cls._ragged_fields)
        shared_set = cls._shared_fields_set
        cls._ragged_fields_set = ragged_set
        cls._ragged_array_fields = tuple(f for f in cls._ragged_fields if f in cls._field_dtypes)
        cls._ragged_nested_fields = {f: c for f, c in cls._nested_fields.items() if f in ragged_set}
        cls._record_fields = tuple(
            f
            for f in cls._field_dtypes
            if f not in ("offsets", "lengths") and f not in ragged_set and f not in shared_set
        )
        cls._record_nested_fields = {
            f: c for f, c in cls._nested_fields.items() if f not in ragged_set and f not in shared_set
        }

    def _container_eq(self, other: object) -> bool:
        r"""Compare two ragged containers across their active `[offsets[0] : offsets[-1] + lengths[-1]]` spans."""
        if not isinstance(other, RaggedBatch) or type(self) is not type(other):
            return False
        if len(self) != len(other):
            return False
        if not np.array_equal(self.lengths, other.lengths):
            return False
        for f in self._record_fields:
            if not Struct._arrays_equal(getattr(self, f), getattr(other, f)):
                return False
        for f in self._record_nested_fields:
            if getattr(self, f) != getattr(other, f):
                return False
        for f in self._shared_fields:
            v_self, v_other = getattr(self, f), getattr(other, f)
            if f in self._field_dtypes:
                if not Struct._arrays_equal(v_self, v_other):
                    return False
            elif v_self != v_other:
                return False
        if len(self) == 0:
            return True
        s_start, s_end = self.active_bounds
        o_start, o_end = other.active_bounds
        for f in self._ragged_array_fields:
            if not Struct._arrays_equal(getattr(self, f)[s_start:s_end], getattr(other, f)[o_start:o_end]):
                return False
        for f in self._ragged_nested_fields:
            s_nb = getattr(self, f)
            o_nb = getattr(other, f)
            s_sub = s_nb if (s_start == 0 and s_end == len(s_nb)) else s_nb[s_start:s_end]
            o_sub = o_nb if (o_start == 0 and o_end == len(o_nb)) else o_nb[o_start:o_end]
            if s_sub != o_sub:
                return False
        return True

    def __len__(self) -> int:
        r"""Return the number of records in the ragged container."""
        return len(self.offsets)

    @property
    def active_bounds(self) -> tuple[int, int]:
        r"""Active `[start, end)` element slice into ragged backing arrays (`(0, 0)` when empty)."""
        if len(self.offsets) == 0:
            return 0, 0
        return int(self.offsets[0]), int(self.offsets[-1]) + int(self.lengths[-1])

    @property
    def total_elements(self) -> int:
        r"""Total number of elements across active records (`offsets[-1] + lengths[-1] - offsets[0]`)."""
        start, end = self.active_bounds
        return end - start

    @staticmethod
    def lengths_to_offsets(lengths: Types.Int32Array) -> Types.Int32Array:
        r"""Compute 0-based exclusive prefix-sum offsets from a 1D array of element lengths."""
        n = len(lengths)
        offsets = np.empty(n, dtype=np.int32)
        if n == 0:
            return offsets
        offsets[0] = 0
        if n > 1:
            np.cumsum(lengths[:-1], dtype=np.int32, out=offsets[1:])
        return offsets

    @staticmethod
    def expand_offsets_u32(offsets: Types.Int32Array, lengths: Types.Int32Array) -> Types.UInt32Array:
        r"""Expand per-record `(offsets, lengths)` into a flat `uint32` record-index array."""
        return Native.ragged_expand_offsets_u32(offsets, lengths)

    @staticmethod
    def bucket_by_u32(
        keys: Types.UInt32Array | Sequence[int], n_buckets: int
    ) -> tuple[Types.Int32Array, Types.UInt32Array]:
        r"""Group `uint32` bucket keys in `[0, n_buckets)` into `(indptr, order)` in $O(N + K)$."""
        return Native.bucket_by_u32(np.ascontiguousarray(keys, dtype=np.uint32), int(n_buckets))

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        r"""Slice both per-record arrays and variable-length ragged arrays/containers in parallel."""
        shared_kw = {f: getattr(self, f) for f in self._shared_fields}
        if isinstance(item, slice) and item.step in (None, 1):
            start, stop, _ = item.indices(len(self))
            if stop <= start:
                return self._empty_preserving_shared()
            return type(self)(
                **{
                    "offsets": self.offsets[start:stop],
                    "lengths": self.lengths[start:stop],
                    **{f: getattr(self, f) for f in self._ragged_array_fields},
                    **{f: getattr(self, f) for f in self._ragged_nested_fields},
                    **{f: getattr(self, f)[start:stop] for f in self._record_fields},
                    **{f: getattr(self, f)[start:stop] for f in self._record_nested_fields},
                    **shared_kw,
                }
            )

        indices = self._normalize_indices(item)
        if len(indices) == 0:
            return self._empty_preserving_shared()

        new_lengths = self.lengths[indices].astype(np.int32, copy=False)
        new_offsets = self.lengths_to_offsets(new_lengths)
        total_len = int(new_offsets[-1] + new_lengths[-1])
        if total_len == 0:
            return type(self)(
                **{
                    "offsets": new_offsets,
                    "lengths": new_lengths,
                    **{
                        f: np.empty((0, *getattr(self, f).shape[1:]), dtype=self._field_dtypes[f])
                        for f in self._ragged_array_fields
                    },
                    **{f: child_cls.empty() for f, child_cls in self._ragged_nested_fields.items()},
                    **{f: getattr(self, f)[indices] for f in self._record_fields},
                    **{f: getattr(self, f)[indices] for f in self._record_nested_fields},
                    **shared_kw,
                }
            )

        ragged_data: dict[str, Any] = {
            f: Native.ragged_gather(getattr(self, f), self.offsets, new_offsets, new_lengths, indices, total_len)
            for f in self._ragged_array_fields
        }

        if self._ragged_nested_fields:
            flat_idx = Native.ragged_expand_indices(self.offsets, new_offsets, new_lengths, indices, total_len)
            ragged_data.update({f: getattr(self, f)[flat_idx] for f in self._ragged_nested_fields})

        return type(self)(
            **{
                "offsets": new_offsets,
                "lengths": new_lengths,
                **ragged_data,
                **{f: getattr(self, f)[indices] for f in self._record_fields},
                **{f: getattr(self, f)[indices] for f in self._record_nested_fields},
                **shared_kw,
            }
        )

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        r"""Concatenate multiple ragged containers into a single contiguous batch."""
        all_b = list(batches)
        if not (batches_list := [b for b in all_b if len(b) > 0]):
            return all_b[0]._empty_preserving_shared() if all_b else cls.empty()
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
        for f, child_cls in cls._ragged_nested_fields.items():
            parts_n = [
                nb_val if (s == 0 and e == len(nb_val)) else nb_val[s:e]
                for b, (s, e) in zip(batches_list, spans, strict=True)
                if e > s and len(nb_val := getattr(b, f)) > 0
            ]
            kwargs[f] = child_cls.concat(parts_n) if parts_n else child_cls.empty()
        for f in cls._record_fields:
            kwargs[f] = np.concatenate([getattr(b, f) for b in batches_list], axis=0)
        for f, child_cls in cls._record_nested_fields.items():
            kwargs[f] = child_cls.concat([getattr(b, f) for b in batches_list])
        for f in cls._shared_fields:
            kwargs[f] = getattr(batches_list[0], f)
        return cls(**kwargs)
