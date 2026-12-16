r"""Indexed reference record catalogs (`Records`, `Record`, and `RecordIndex`)."""

from collections.abc import Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib.hashing import BytesIndex
from baclib.struct import Batch, Column, View
from baclib.types import Types


class RecordIndex(IntEnum):
    r"""Base 0-based contiguous `IntEnum` pointer index (`0..N-1`) for a [`Records`][baclib.catalog.Records] catalog.

    Subclasses are typically declared as `class Index(RecordIndex):` on a [`Records`][baclib.catalog.Records]
    subclass, allowing readable symbolic constants (`MyRecords.Index.MEMBER`) that
    behave natively as `int` values in NumPy array indexing, bitfields, and Rust SIMD kernels with zero
    string-parsing overhead.
    """


class Record[B: Records[Any] = Any](View[B]):
    r"""Immutable scalar view cursor for an ontology or reference database record in [`Records`][baclib.catalog.Records].

    Every `Record` exposes an explicit `name: bytes` attribute backed by `Records.names`.
    """

    __slots__ = ()
    name: Column[bytes] = Column("names")

    def __init__(self, name: bytes) -> None:
        self._bind_row(names=name)

    @property
    def index(self) -> int:
        r"""0-based index of this record within its backing batch."""
        return self._index


class Records[T: Record = Record](Batch[T]):
    r"""Immutable, read-only Structure-of-Arrays (SoA) catalog container for [`Record`][baclib.catalog.Record] entries.

    Extends [`Batch`][baclib.struct.Batch] with:
    - An explicit `names: BytesArray` column and lazy $O(1)$ [`name_index`][baclib.catalog.Records.name_index].
    - Automatic read-only array freezing (`arr.flags.writeable = False`) across all registered NumPy
      arrays upon construction (`__post_init__`).
    - Direct $O(1)$ integer, [`RecordIndex`][baclib.catalog.RecordIndex], `bytes` name, slice, boolean mask,
      and integer/`RecordIndex`/`bytes` array or sequence indexing.
    - Singleton catalog compilation and validation via [`cls.catalog()`][baclib.catalog.Records.catalog]
      paired with `cls.Index`.
    """

    _catalog_cache: ClassVar[dict[type[Any], Any]] = {}

    names: Types.BytesArray
    _name_index: BytesIndex | None = field(default=None, init=False, repr=False, compare=False, hash=False)

    @classmethod
    def _compile(cls) -> Self:
        r"""Compile the singleton catalog for this class."""
        raise NotImplementedError(f"{cls.__name__} must implement _compile()")

    @classmethod
    def catalog(cls) -> Self:
        r"""Build, validate, and cache the singleton catalog for this class."""
        if (cached := cls._catalog_cache.get(cls)) is not None:
            return cached
        container = cls._compile()
        if isinstance(idx_cls := getattr(cls, "Index", None), type) and issubclass(idx_cls, RecordIndex):
            members = tuple(idx_cls)
            expected_ids = tuple(range(len(members)))
            actual_ids = tuple(int(m) for m in members)
            if actual_ids != expected_ids:
                raise ValueError(
                    f"{cls.__name__}.Index members must be contiguous 0-based integers 0..{len(members) - 1}, got {actual_ids}"
                )
            if len(container) != len(members):
                raise ValueError(
                    f"{cls.__name__}._compile() returned {len(container)} records for {len(members)} Index members"
                )
        if (names := getattr(container, "names", None)) is not None and any(not bytes(n).strip() for n in names):
            raise ValueError(f"{cls.__name__}.names must all be explicitly defined non-empty byte strings")
        cls._catalog_cache[cls] = container
        return container

    def _get_cached_index(
        self,
        slot: str,
        values: Types.BytesArray,
        *,
        strip_whitespace: bool = False,
        skip_empty: bool = False,
    ) -> BytesIndex:
        r"""Lazily compile and cache a [`BytesIndex`][baclib.hashing.BytesIndex] in `slot` over `values`."""
        if (idx := getattr(self, slot)) is None:
            idx = BytesIndex.build(values, strip_whitespace=strip_whitespace, skip_empty=skip_empty)
            object.__setattr__(self, slot, idx)
        return idx

    def name_index(self) -> BytesIndex:
        r"""Lazily compiled $O(1)$ [`BytesIndex`][baclib.hashing.BytesIndex] over `self.names`."""
        return self._get_cached_index(
            "_name_index",
            self.names,
            strip_whitespace=True,
            skip_empty=True,
        )

    def _resolve_key(self, key: bytes | np.bytes_) -> int:
        if (pos := self.name_index().get(key)) >= 0:
            return pos
        raise KeyError(f"Unknown {type(self).__name__} name: {bytes(key)!r}")

    def index(self, key: bytes | np.bytes_ | int | np.integer[Any]) -> int:
        r"""Resolve a `bytes` record name or integer/`RecordIndex` to a 0-based index (raising `KeyError`/`IndexError` on miss)."""
        if isinstance(key, (bytes, np.bytes_)):
            return self._resolve_key(key)
        return self._resolve_index(key)

    def __contains__(self, key: object) -> bool:
        r"""Return `True` if `key` (`Record`, `bytes` name, or valid `RecordIndex`) exists in this catalog."""
        match key:
            case bytes() | np.bytes_():
                return key in self.name_index()
            case Record():
                return isinstance(key, self._view_type or Record) and key.name in self.name_index()
            case RecordIndex():
                idx_cls = getattr(type(self), "Index", None)
                return isinstance(idx_cls, type) and isinstance(key, idx_cls) and 0 <= int(key) < len(self)
            case _:
                return False

    @overload
    def __getitem__(self, item: int | np.integer[Any] | bytes | np.bytes_) -> T: ...

    @overload
    def __getitem__(self, item: slice | Types.Array[Any] | Sequence[Any]) -> Self: ...

    @overload
    def __getitem__(
        self,
        item: int | np.integer[Any] | bytes | np.bytes_ | slice | Types.Array[Any] | Sequence[Any],
    ) -> T | Self: ...

    def __getitem__(
        self,
        item: int | np.integer[Any] | bytes | np.bytes_ | slice | Types.Array[Any] | Sequence[Any],
    ) -> T | Self:
        r"""Access a single record `T` by integer/`RecordIndex` or `bytes` name, or slice `Self` by mask/slice/names."""
        if isinstance(item, (bytes, np.bytes_)):
            return self._get_view(self._resolve_key(item))
        if isinstance(item, np.ndarray):
            if item.dtype.kind in ("S", "a"):
                if type(self)._resolve_key is Records._resolve_key:
                    idx = self.name_index().resolve_batch(item, label=f"{type(self).__name__} name")
                else:
                    idx = np.array([self._resolve_key(k) for k in item.ravel()], dtype=np.int32)
                return self._get_slice(idx)
            return self._get_slice(item)
        if isinstance(item, Sequence) and not isinstance(item, (str, bytearray)):
            if len(item) == 0:
                return self.empty()
            if isinstance(item[0], (bytes, np.bytes_)):
                if type(self)._resolve_key is Records._resolve_key:
                    idx = self.name_index().resolve_batch(item, label=f"{type(self).__name__} name")
                else:
                    idx = np.array([self._resolve_key(k) for k in item], dtype=np.int32)
                return self._get_slice(idx)
            return self._get_slice(list(item))
        if isinstance(item, (int, np.integer)):
            return self._get_view(self._resolve_index(item))
        if isinstance(item, slice):
            return self._get_slice(item)
        raise TypeError(f"Unsupported index type: {type(item).__name__}")
