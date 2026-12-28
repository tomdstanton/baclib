r"""Zero-copy [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) core primitives (`Struct`, `Batch`, `RaggedBatch`, `View`, `Column`).

Organizes chromosomes (such as NC_000913.3), gene annotations, sequencing reads, and assembly
graphs into flat, immutable, cache-aligned Structure of Arrays (SoA) containers rather than
per-record Python object lists, avoiding heap overhead and enabling
[SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) vectorization across five
composable base classes:

- [`Struct`][baclib.struct.Struct]: Root metaclass-synthesized `@dataclass(frozen=True, slots=True)`
  base that coerces every `Types.*Array`-annotated field to C-contiguous, native-endian,
  rank-validated, read-only [NumPy](https://numpy.org/) memory, bridges directly to
  [Rust](https://www.rust-lang.org/) `BlBuf` buffers, and persists losslessly to
  [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
  `.bacz` archives (`save`, `load`, `to_bytes`, `from_bytes`).
- [`Batch`][baclib.struct.Batch]: Fixed-length columnar container of $N$ records with $O(1)$
  zero-copy indexing (`batch[i]` returning a `View`), boolean/fancy/slice filtering, concatenation,
  and zero-copy [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html)
  exchange (`__arrow_c_stream__`, `from_arrow`).
- [`RaggedBatch`][baclib.struct.RaggedBatch]: Variable-length columnar container pairing per-record
  `offsets` and `lengths` with flat element tapes (`_ragged_fields`). Record $i$ occupies
  `tape[offsets[i] : offsets[i] + lengths[i]]`, so contiguous slices `batch[a:b]` are $O(1)$
  zero-copy views over the shared tape with active window
  $[\text{offsets}[0],\; \text{offsets}[-1] + \text{lengths}[-1])$.
- [`View`][baclib.struct.View] and [`Column`][baclib.struct.Column]: Standalone `(_batch, _index)`
  cursors and typed descriptors providing scalar access over one row without copying columns.

Examples:
    Define a custom fixed-width `Batch` and a variable-length `RaggedBatch`, slice them without
    copying, and round-trip through compressed `.bacz` bytes:

    ```python
    import numpy as np
    from baclib.interval import Intervals, Strand
    from baclib.struct import Batch, Column, RaggedBatch, View
    from baclib.types import Types


    class LocusView(View):
        __slots__ = ()
        name: Column[bytes] = Column("names")
        gc_pct: Column[float] = Column("gc_pcts", float)


    class LocusBatch(Batch[LocusView]):
        names: Types.BytesArray
        gc_pcts: Types.Float32Array


    loci = LocusBatch(
        names=np.array([b"dnaA", b"recA", b"cirA"], dtype="S4"),
        gc_pcts=np.array([52.1, 53.8, 49.4], dtype=np.float32),
    )
    assert len(loci) == 3 and not loci.gc_pcts.flags.writeable
    assert loci[1].name == b"recA" and loci.filter(loci.gc_pcts > 51.0)[0].name == b"dnaA"

    # Lossless Seekable Zstandard (.bacz) round-trip on any importable Batch
    iv = Intervals(
        starts=np.array([100, 500], dtype=np.int32),
        ends=np.array([400, 900], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )
    assert Intervals.from_bytes(iv.to_bytes()) == iv

    # Prefix-sum offsets for ragged tapes (e.g. concatenated nucleotide sequences)
    lens = np.array([12, 8, 15], dtype=np.int32)
    offs = RaggedBatch.lengths_to_offsets(lens)
    assert offs.tolist() == [0, 12, 20]
    ```
"""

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
from baclib.io.codec import BaczCodec
from baclib.tensor import Tensors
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
        kw_only: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        if "__slots__" in namespace:
            return super().__new__(mcls, name, bases, namespace, **kwargs)
        classcell = namespace.get("__classcell__")
        cls: Any = super().__new__(mcls, name, bases, namespace, **kwargs)
        for fname in annotationlib.get_annotations(cls, format=annotationlib.Format.FORWARDREF):
            if fname not in cls.__dict__ and isinstance(getattr(cls, fname, None), property):
                setattr(cls, fname, field())
        inh = {f for b in bases for a in b.__mro__ for f in a.__dict__.get("__dataclass_fields__", ())}
        extra = [
            s
            for b in bases
            for a in b.__mro__
            for s in a.__dict__.get("_mixin_cache_slots", ())
            if s not in inh and s not in cls.__dict__
        ]
        if extra:
            anns = dict(annotationlib.get_annotations(cls, format=annotationlib.Format.FORWARDREF))
            for sname in dict.fromkeys(extra):
                anns.setdefault(sname, Any)
                setattr(cls, sname, field(default=None, init=False, repr=False, compare=False, hash=False))
            cls.__annotations__ = anns
        eff_kw_only = any(getattr(b, "_DEFAULT_KW_ONLY", False) for b in bases) if kw_only is None else kw_only
        cls = dataclass(frozen=True, slots=True, init=init, eq=eq, kw_only=eff_kw_only)(cls)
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
        kw_only: bool | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name, bases, namespace, **kwargs)


@dataclass_transform(frozen_default=True, field_specifiers=(field,))
class Struct(ABC, metaclass=_StructMeta):
    r"""Root base class for immutable, slotted, C-ABI-aligned structures and [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) batches.

    Subclassing `Struct` synthesizes `@dataclass(frozen=True, slots=True)` via `_StructMeta` (do
    not apply `@dataclass` manually) and inspects field annotations through
    [`Types.extract_array_specs`][baclib.types.Types.extract_array_specs]. On initialization, all
    annotated [NumPy](https://numpy.org/) array fields are coerced to native-endian, C-contiguous
    memory of exact rank and locked read-only (`arr.flags.writeable = False`) so raw data pointers
    cross the [Rust](https://www.rust-lang.org/) C ABI safely without defensive copies.

    Provides NaN-aware deep array equality (`==`), copy-on-write updates via
    [`replace`][baclib.struct.Struct.replace], and
    [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
    `.bacz` binary serialization via [`to_bytes`][baclib.struct.Struct.to_bytes],
    [`from_bytes`][baclib.struct.Struct.from_bytes], [`save`][baclib.struct.Struct.save], and
    [`load`][baclib.struct.Struct.load].

    Examples:
        Declare a custom `Struct` with automatic read-only array locking and functional `replace`:

        ```python
        import numpy as np
        from baclib.struct import Struct
        from baclib.types import Types


        class RepliconSummary(Struct):
            accession: bytes
            window_gc: Types.Float32Array


        rep = RepliconSummary(accession=b"NC_000913.3", window_gc=[0.50, 0.51, 0.52])
        assert rep.window_gc.dtype == np.dtype(np.float32)
        assert not rep.window_gc.flags.writeable
        updated = rep.replace(accession=b"NZ_CP014225.1")
        assert updated.accession == b"NZ_CP014225.1" and np.array_equal(updated.window_gc, rep.window_gc)
        ```
    """

    __slots__ = ()
    type ArraySpec = tuple[str, tuple[np.dtype[Any], ...], int, bool]

    _IS_STRUCT: ClassVar[bool] = True
    _DEFAULT_KW_ONLY: ClassVar[bool] = False
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    _field_dtypes: ClassVar[dict[str, np.dtype[Any]]] = {}
    _field_ndims: ClassVar[dict[str, int]] = {}
    _init_array_specs: ClassVar[tuple[ArraySpec, ...]] = ()
    _derived_array_specs: ClassVar[tuple[ArraySpec, ...]] = ()
    _non_init_defaults: ClassVar[tuple[tuple[str, Any, bool], ...]] = ()
    _preserve_on_replace: ClassVar[tuple[str, ...]] = ()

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
        val = Tensors.coerce_input(val, allowed, ndim)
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
        r"""Bind C-contiguous, read-only [Rust](https://www.rust-lang.org/) `BlBuf` arrays directly to slots without `__init__` or `__post_init__`."""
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
        r"""Return a new `Struct` instance with selected fields replaced while re-validating invariants.

        Args:
            **changes: Field name to replacement value mappings matching init fields on `type(self)`.

        Returns:
            New immutable instance of `type(self)` with updated field values and locked arrays.
        """
        out = replace(self, **changes)
        for fname in type(self)._preserve_on_replace:
            object.__setattr__(out, fname, getattr(self, fname))
        return out

    def to_bytes(self, *, compress: bool = True, level: int = 3, frame_size: int = 65_536) -> bytes:
        r"""Serialize this `Struct` or `Batch` to an in-memory `.bacz` binary payload.

        Encodes the full schema and contiguous [NumPy](https://numpy.org/) buffers into baclib's
        `.bacz` format, optionally wrapped in
        [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
        frames for parallel decompression.

        Args:
            compress: If `True`, compress using Seekable Zstandard frames; if `False`, emit raw
                uncompressed `.bacz` bytes.
            level: [Zstandard](https://facebook.github.io/zstd/) compression level.
            frame_size: Target uncompressed byte size per Seekable Zstandard frame.

        Returns:
            Serialized `.bacz` binary payload.
        """
        return BaczCodec.encode_bytes(self, compress=compress, level=level, frame_size=frame_size)

    @classmethod
    def from_bytes(cls, data: Buffer, *, compressed: bool | None = None) -> Self:
        r"""Deserialize a `Struct` or `Batch` of type `cls` from an in-memory `.bacz` buffer.

        Args:
            data: Readable bytes-like buffer containing a `.bacz` payload created by
                [`to_bytes`][baclib.struct.Struct.to_bytes].
            compressed: Specify whether `data` is [Zstandard](https://facebook.github.io/zstd/)-compressed
                (`True`), uncompressed (`False`), or auto-detected from the Zstandard magic header
                (`None`).

        Returns:
            Reconstructed immutable instance of `cls` with read-only C-contiguous
            [NumPy](https://numpy.org/) arrays.
        """
        return BaczCodec.decode_bytes(data, cls, compressed=compressed)  # type: ignore[no-any-return]

    def save(
        self,
        path: str | Path,
        *,
        compress: bool = True,
        level: int = 3,
        frame_size: int = 65_536,
        row_group_size: int = 65_536,
    ) -> None:
        r"""Write this `Struct` or `Batch` to disk atomically as a `.bacz` archive.

        Args:
            path: Destination filesystem path (conventionally ending in `.bacz`).
            compress: If `True`, write column-isolated
                [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
                frames; if `False`, write uncompressed 8-byte-aligned `.bacz` bytes.
            level: [Zstandard](https://facebook.github.io/zstd/) compression level when `compress=True`.
            frame_size: Target uncompressed byte budget per Seekable Zstandard frame.
            row_group_size: Number of logical records written per Row Group when saving a `Batch`.
        """
        BaczCodec.save_to_path(
            self, path, compress=compress, level=level, frame_size=frame_size, row_group_size=row_group_size
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        r"""Read and deserialize a `Struct` or `Batch` of type `cls` from a `.bacz` file on disk.

        Detects [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
        archives via their 4-byte magic header and decompresses them in parallel in
        [Rust](https://www.rust-lang.org/) before binding zero-copy read-only buffers.

        Args:
            path: Path to an existing `.bacz` file written by [`save`][baclib.struct.Struct.save].

        Returns:
            Reconstructed immutable instance of `cls`.
        """
        in_path = Path(path)
        with in_path.open("rb") as fh:
            hdr = fh.read(4)
        if hdr == BaczCodec.ZSTD_MAGIC:
            return cls.from_bytes(NativeZstd.decompress_file_buffer(in_path), compressed=False)
        return cls.from_bytes(in_path.read_bytes(), compressed=False)

    def to_jax(self, *, device: Any = None) -> Any:
        r"""Export this `Struct` or `Batch` to a cached `NamedTuple` [PyTree](https://docs.jax.dev/en/latest/pytrees.html) of [JAX](https://docs.jax.dev/) arrays.

        Views fixed-width byte columns of width $k$ as `(*shape, k)` unsigned 8-bit arrays and,
        when JAX runs in 32-bit mode (`jax_enable_x64=False`), views unsigned 64-bit columns as
        `(*shape, 2)` unsigned 32-bit little-endian pairs so 64-bit hashes do not truncate.

        Args:
            device: Optional JAX device or `Sharding` forwarded to `jax.device_put`.

        Returns:
            Cached `NamedTuple` PyTree mirroring this `Struct`'s fields with `jax.Array` leaves.
        """
        return Tensors.to_jax(self, device=device)

    def to_torch(self, *, device: Any = None) -> Any:
        r"""Export this `Struct` or `Batch` to a cached `NamedTuple` PyTree of [PyTorch](https://pytorch.org/) tensors.

        Views fixed-width byte columns of width $k$ as `(*shape, k)` unsigned 8-bit tensors, widens
        unsigned 16-bit to signed 32-bit and unsigned 32-bit to signed 64-bit for PyTorch indexing
        compatibility, and bit-preserves unsigned 64-bit values as signed 64-bit.

        Args:
            device: Optional PyTorch device (`"cpu"`, `"cuda"`, `"mps"`, or `torch.device`).

        Returns:
            Cached `NamedTuple` PyTree mirroring this `Struct`'s fields with `torch.Tensor` leaves.
        """
        return Tensors.to_torch(self, device=device)

    def to_mlx(self, *, device: Any = None) -> Any:
        r"""Export this `Struct` or `Batch` to a cached `NamedTuple` PyTree of [MLX](https://ml-explore.github.io/mlx/) arrays.

        Views fixed-width byte columns of width $k$ as `(*shape, k)` unsigned 8-bit arrays, retains
        native unsigned integer widths, and downcasts 64-bit floats to 32-bit floats by default for
        Metal GPU execution (pass `device="cpu"` or `device=mx.cpu` to preserve 64-bit floats).

        Args:
            device: Optional MLX device selector (`None`, `"gpu"`, `"cpu"`, `mx.gpu`, or `mx.cpu`).

        Returns:
            Cached `NamedTuple` PyTree mirroring this `Struct`'s fields with `mlx.core.array` leaves.
        """
        return Tensors.to_mlx(self, device=device)

    @classmethod
    def from_tensors(cls, tree: Any) -> Self:
        r"""Reconstruct an immutable `cls` instance from a [JAX](https://docs.jax.dev/), [PyTorch](https://pytorch.org/), [MLX](https://ml-explore.github.io/mlx/), or [DLPack](https://dmlc.github.io/dlpack/latest/) tensor tree.

        Accepts the `NamedTuple` returned by `to_jax`, `to_torch`, or `to_mlx`, any `Mapping` keyed
        by field name, or another `cls` instance, using zero-copy CPU DLPack views when available
        and reversing fixed-width byte, 64-bit hash, and unsigned integer mappings.

        Args:
            tree: `NamedTuple`, `Mapping`, or `Struct` whose leaves are ML tensors or
                [NumPy](https://numpy.org/) arrays.

        Returns:
            Reconstructed immutable `cls` instance backed by locked C-contiguous CPU arrays.
        """
        return Tensors.from_tensors(cls, tree)


# Column & Standalone Zero-Copy View Cursor ----------------------------------------------------------------------------
class Column[T]:
    r"""Typed descriptor binding a 1-to-1 [`Batch`][baclib.struct.Batch] array column to a [`View`][baclib.struct.View] attribute.

    Reads `getattr(view._batch, name)[view._index]` in $O(1)$ time and converts
    [NumPy](https://numpy.org/) scalar values to native Python primitives (or applies an explicit
    `cast` callable such as `Strand`).

    Attributes:
        name: Backing column attribute name on the parent `Batch` (uses the descriptor's attribute
            name on the `View` class when `None`).
        cast: Optional callable converting the indexed scalar into target type `T`.
    """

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
    r"""Immutable zero-copy single-record cursor `(_batch, _index)` over a [`Batch`][baclib.struct.Batch].

    Indexing any [`Batch`][baclib.struct.Batch] with an integer (`batch[i]`) allocates only a tiny
    two-slot cursor referencing the underlying batch and 0-based row index, never copying backing
    arrays. Subclasses expose purely scalar [`Column`][baclib.struct.Column] descriptors and
    zero-copy slice properties while delegating bulk compute to their parent `Batch` or
    [`Tool`][baclib.pipeline.Tool].
    """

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
        r"""Return a 1-record zero-copy slice of the underlying [`Batch`][baclib.struct.Batch] for this view."""
        return self._batch if len(self._batch) == 1 else self._batch[self._index : self._index + 1]

    def __add__(self, other: Self | B) -> B:
        r"""Concatenate this single-record view with another view or batch of the same record type.

        Args:
            other: Another `View` of the same type or a backing `Batch` of type `B`.

        Returns:
            New concatenated `Batch` containing this record followed by `other`.
        """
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
        r"""Return a new standalone `View` with specified logical fields replaced.

        Args:
            **changes: Logical view field names (from `_view_fields`) mapped to replacement values.

        Returns:
            New 1-record `View` instance with updated field values.

        Raises:
            TypeError: If any keyword argument is not a logical field of this view class.
        """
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
            elif a != b and not (isinstance(a, (float, np.floating)) and a != a and b != b):
                return False
        return True

    def to_bytes(self, *, compress: bool = True, level: int = 3, frame_size: int = 65_536) -> bytes:
        r"""Serialize this single-record `View` as a 1-element `.bacz` payload in memory.

        Args:
            compress: Whether to apply
                [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
                compression.
            level: [Zstandard](https://facebook.github.io/zstd/) compression level.
            frame_size: Target uncompressed byte size per Seekable Zstandard frame.

        Returns:
            Serialized `.bacz` binary payload.
        """
        return self.to_batch().to_bytes(compress=compress, level=level, frame_size=frame_size)

    @classmethod
    def from_bytes(cls, data: Buffer, *, compressed: bool | None = None) -> Self:
        r"""Deserialize a single-record `View` from a 1-element `.bacz` buffer in memory.

        Args:
            data: Bytes-like buffer containing a serialized 1-record batch.
            compressed: Compression override (`True`, `False`, or `None` for magic-header
                detection).

        Returns:
            Reconstructed `View` cursor over the deserialized 1-record batch.

        Raises:
            TypeError: If `cls` has no bound `_batch_type`.
        """
        if (batch_cls := cls._batch_type) is None:
            raise TypeError(f"{cls.__name__} has no associated _batch_type for View.from_bytes()")
        return batch_cls.from_bytes(data, compressed=compressed)[0]

    def save(self, path: str | Path, *, compress: bool = True, level: int = 3, frame_size: int = 65_536) -> None:
        r"""Write this single-record `View` as a 1-element `.bacz` archive on disk.

        Args:
            path: Destination file path.
            compress: Whether to apply
                [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
                compression.
            level: [Zstandard](https://facebook.github.io/zstd/) compression level when `compress=True`.
            frame_size: Target uncompressed byte budget per Seekable Zstandard frame.
        """
        self.to_batch().save(path, compress=compress, level=level, frame_size=frame_size)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        r"""Read and deserialize a single-record `View` from a `.bacz` archive on disk.

        Args:
            path: Path to a `.bacz` archive saved from this view or its parent `Batch`.

        Returns:
            First `View` cursor (`batch[0]`) from the deserialized batch.

        Raises:
            TypeError: If `cls` has no bound `_batch_type`.
        """
        if (batch_cls := cls._batch_type) is None:
            raise TypeError(f"{cls.__name__} has no associated _batch_type for View.load()")
        return batch_cls.load(path)[0]


# Structure-of-Arrays Batch & RaggedBatch ------------------------------------------------------------------------------
class Batch[T: View[Any] = View[Any]](Struct, ABC):
    r"""Abstract generic base class for columnar [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) record batches.

    Every init field of a concrete `Batch[T]` subclass must be a `Types.*Array` column, a nested
    `Batch`, or a batch-wide shared `Struct` listed in `_shared_fields`. At class definition time,
    `Batch` binds the paired cursor class `T` (`_view_type` and `_batch_type`), registers array
    dtypes and ranks, and wires indexing, slicing, concatenation, equality, `.bacz` persistence,
    and zero-copy [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html)
    exchange for [Polars](https://pola.rs/), [DuckDB](https://duckdb.org/), and
    [PyArrow](https://arrow.apache.org/docs/python/).

    Examples:
        Slice, filter, concatenate, and round-trip a custom `Batch` through Arrow C Streams:

        ```python
        import numpy as np
        from baclib.struct import Batch, Column, View
        from baclib.types import Types


        class ReadStat(View):
            __slots__ = ()
            length: Column[int] = Column("lengths", int)
            mean_q: Column[float] = Column("mean_qs", float)


        class ReadStats(Batch[ReadStat]):
            lengths: Types.Int32Array
            mean_qs: Types.Float32Array


        a = ReadStats(lengths=np.array([150, 250], dtype=np.int32), mean_qs=np.array([35.0, 38.5], dtype=np.float32))
        b = ReadStats.from_row(length=500, mean_q=40.0)
        combined = a + b
        assert len(combined) == 3 and combined[2].length == 500
        assert ReadStats.from_arrow(combined) == combined
        ```
    """

    __slots__ = ()
    _IS_COLUMNAR_BATCH: ClassVar[bool] = False
    _IS_RAGGED: ClassVar[bool] = False
    _IS_GRAPH_BATCH: ClassVar[bool] = False
    _IS_KEYED: ClassVar[bool] = False
    _nested_fields: ClassVar[dict[str, type[Any]]] = {}
    _all_fields: ClassVar[tuple[str, ...]] = ()
    _shared_fields: ClassVar[tuple[str, ...]] = ()
    _shared_fields_set: ClassVar[frozenset[str]] = frozenset()
    _input_index_fields: ClassVar[tuple[str, ...]] = ()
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

        shared_acc = list(
            dict.fromkeys(
                sf for m in reversed(cls.__mro__) if m is not object for sf in m.__dict__.get("_shared_fields", ())
            )
        )
        cls._shared_fields, cls._shared_fields_set = tuple(shared_acc), frozenset(shared_acc)
        mro_sub = [m for m in cls.__mro__ if m is not Batch]
        cls._IS_KEYED = any(m.__dict__.get("_IS_KEYED", False) for m in mro_sub)
        cls._input_index_fields = next(
            (m.__dict__["_input_index_fields"] for m in mro_sub if "_input_index_fields" in m.__dict__), ()
        )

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
    def __getitem__(self, item: int | np.integer[Any] | bytes | np.bytes_) -> T: ...
    @overload
    def __getitem__(self, item: slice | np.ndarray[Any, Any] | Sequence[Any]) -> Self: ...
    @overload
    def __getitem__(
        self, item: int | np.integer[Any] | bytes | np.bytes_ | slice | np.ndarray[Any, Any] | Sequence[Any]
    ) -> T | Self: ...

    def __getitem__(
        self, item: int | np.integer[Any] | bytes | np.bytes_ | slice | np.ndarray[Any, Any] | Sequence[Any]
    ) -> T | Self:
        r"""Retrieve a single [`View`][baclib.struct.View] cursor or a sliced sub-batch.

        - Integer index (`batch[i]`): $O(1)$ zero-copy `View` cursor supporting negative indices.
        - Byte key (`batch[b"id"]`, on [`KeyedBase`][baclib.hashing.KeyedBase] batches): $O(1)$
          hash-indexed `View` lookup.
        - Contiguous step-1 slice (`batch[a:b]`): $O(1)$ zero-copy [NumPy](https://numpy.org/) view
          across all columns.
        - Stepped slice, boolean mask, integer sequence/array, or byte-key sequence/array (on
          `KeyedBase` batches): gathers selected rows across all columns and nested batches while
          preserving `_shared_fields`.

        Args:
            item: Integer position, byte key (`KeyedBase`), slice, 1D boolean mask, or 1D
                integer/byte-key sequence or array.

        Returns:
            Zero-copy `View` cursor `T` for scalar integer or byte keys, or a new `Batch` of type
            `Self` for slices, masks, and sequences.

        Raises:
            IndexError: If an integer index falls outside $[-\text{len}(\text{self}), \text{len}(\text{self}))$.
            KeyError: If a byte key is absent from a `KeyedBase` batch.
            TypeError: If `item` is a byte key on a non-`KeyedBase` batch or an unsupported type.
        """
        if isinstance(item, (int, np.integer)):
            return self._get_view(self._resolve_index(item))
        keyed: Any = self
        if isinstance(item, (bytes, np.bytes_)):
            if not self._IS_KEYED:
                raise TypeError(f"{type(self).__name__} does not support byte-key indexing.")
            return self._get_view(int(keyed.index(item)))
        if isinstance(item, (str, bytearray)):
            raise TypeError(f"Unsupported index type: {type(item).__name__}")
        is_bseq = isinstance(item, Sequence) and len(item) > 0 and isinstance(item[0], (bytes, np.bytes_))
        if (isinstance(item, np.ndarray) and item.dtype.kind in ("S", "a")) or is_bseq:
            if not self._IS_KEYED:
                raise TypeError(f"{type(self).__name__} does not support byte-key indexing.")
            return self._get_slice(keyed.index(item))
        return self._get_slice(list(item) if isinstance(item, Sequence) and not isinstance(item, list) else item)

    def __iter__(self) -> Iterator[T]:
        r"""Yield zero-copy [`View`][baclib.struct.View] cursors in row order 0 to `len(self) - 1`."""
        for i in range(len(self)):
            yield self._get_view(i)

    def _normalize_indices(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Types.Int32Array:
        r"""Normalize a slice, boolean mask, or integer index sequence into a 1D index array."""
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
        r"""Return a sub-batch retaining only records where `mask` is `True`.

        Args:
            mask: 1D boolean array or list of length `len(self)` indicating rows to keep.

        Returns:
            New `Batch` containing only rows at `True` mask positions, preserving `_shared_fields`.
        """
        return self._get_slice(mask)

    @classmethod
    def from_row(cls, **scalars: Any) -> Self:
        r"""Construct a 1-record [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) batch from scalar field values.

        Matches each keyword against exact column names, paired [`Column`][baclib.struct.Column]
        descriptor names on `_view_type`, or singularized names (for example `start` to `starts`).

        Args:
            **scalars: Scalar column values or nested-batch dicts for the single record.

        Returns:
            Single-record immutable batch of type `cls`.
        """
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
        r"""Create an empty 0-record batch with typed [NumPy](https://numpy.org/) columns and nested batches.

        Returns:
            Empty immutable batch of type `cls` with `len(batch) == 0`.
        """
        return cls(
            **{f: np.empty((0,) * cls._field_ndims.get(f, 1), dtype=dt) for f, dt in cls._field_dtypes.items()},
            **{f: child_cls.empty() for f, child_cls in cls._nested_fields.items()},
        )

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        r"""Concatenate multiple batches of type `cls` into a single contiguous batch in $O(\sum N_i)$ time.

        Empty inputs are skipped; if only one non-empty batch is present it is returned directly
        without copying. Any `_shared_fields` are preserved from the first non-empty batch.

        Args:
            batches: Iterable of `Batch` instances of type `cls`.

        Returns:
            Single concatenated batch of type `cls` (or `cls.empty()` if `batches` is empty).
        """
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
        r"""Concatenate this batch with another batch of the same type or a single compatible `View`."""
        match other:
            case _ if isinstance(other, type(self)):
                return type(self).concat((self, other))
            case View() if self._view_type is not None and isinstance(other, self._view_type):
                return type(self).concat((self, other.to_batch()))
            case _:
                return NotImplemented

    @classmethod
    def from_list(cls, items: Sequence[T]) -> Self:
        r"""Pack a sequence of [`View`][baclib.struct.View] cursors into a contiguous batch of type `cls`.

        Detects contiguous slices originating from a single backing batch and returns a zero-copy
        view slice in $O(1)$ buffer copies; otherwise gathers or concatenates rows in $O(N)$ time.

        Args:
            items: Sequence of [`View`][baclib.struct.View] instances compatible with `cls`.

        Returns:
            Contiguous batch of type `cls` containing the records from `items` in order.
        """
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

    def _shift_index_fields(self, shifts: Mapping[str, int]) -> Self:
        r"""Return a batch with specified unsigned input-index columns incremented by non-zero chunk offsets."""
        if len(self) == 0:
            return self
        active = {f: int(d) for f, d in shifts.items() if int(d) != 0 and f in self._field_dtypes}
        if not active:
            return self
        return self.replace(**{f: getattr(self, f) + self._field_dtypes[f].type(d) for f, d in active.items()})

    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object:
        r"""Export this batch as a zero-copy [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html) PyCapsule.

        Implements the [Arrow PyCapsule Interface](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html)
        so [Polars](https://pola.rs/) (`pl.from_arrow(batch)`), [DuckDB](https://duckdb.org/)
        (`duckdb.from_arrow(batch)`), and [PyArrow](https://arrow.apache.org/docs/python/)
        (`pa.table(batch)`) consume baclib columns without copying numeric or byte tapes.

        Args:
            requested_schema: Optional target Arrow schema capsule (unsupported; must be `None`).

        Returns:
            PyCapsule named `b"arrow_array_stream"` wrapping an `ArrowArrayStream` struct.

        Raises:
            NotImplementedError: If `requested_schema` is not `None`.
        """
        if requested_schema is not None:
            raise NotImplementedError("Schema casting via requested_schema is not supported")
        return Arrow.export_stream(Arrow.to_columns(self))

    @classmethod
    def from_arrow(cls, source: Any) -> Self:
        r"""Reconstruct a `Batch` of type `cls` from any [Arrow C Stream Interface](https://arrow.apache.org/docs/format/CStreamInterface.html) provider or column mapping.

        Consumes `__arrow_c_stream__` providers (such as [Polars](https://pola.rs/) DataFrame,
        [DuckDB](https://duckdb.org/) relations, [PyArrow](https://arrow.apache.org/docs/python/)
        Table, or another `Batch`) with zero-copy read-only views for numeric buffers.

        Args:
            source: Object implementing `__arrow_c_stream__`, a `b"arrow_array_stream"` PyCapsule,
                or a pre-imported `Mapping` of column names to [NumPy](https://numpy.org/) arrays or
                `Arrow.Column` values.

        Returns:
            Reconstructed immutable `Batch` instance of type `cls`.
        """
        cols = source if isinstance(source, Mapping) else Arrow.import_columns(source)
        return Arrow.from_columns(cls, cols)


class RaggedBatch[T: View[Any] = View[Any]](Batch[T], ABC):
    r"""Abstract generic base class for variable-length [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) tape containers.

    Models variable-length genomics data, such as chromosomes and sequencing reads (`Seqs`) or
    [CIGAR](https://samtools.github.io/hts-specs/SAMv1.pdf) alignment operations (`Cigars`), by
    packing elements contiguously into flat backing tapes (`_ragged_fields`) indexed by parallel
    monotonic `offsets` and `lengths`: record $i$ spans
    `tape[offsets[i] : offsets[i] + lengths[i]]`.

    Contiguous step-1 slices (`batch[a:b]`) slice only `offsets`, `lengths`, and fixed per-record
    fields in $O(1)$ without copying the underlying tape; `active_bounds` tracks the live tape
    window $[\text{offsets}[0],\; \text{offsets}[-1] + \text{lengths}[-1])$. Non-contiguous fancy
    indexing and boolean filtering compact selected spans via a parallel
    [Rust](https://www.rust-lang.org/) `ragged_gather` kernel in
    $O\!\left(\sum_{i \in S} \ell_i\right)$ time.

    Examples:
        Compute ragged prefix offsets, expand per-element record indices, and bucket keys into CSR
        format:

        ```python
        import numpy as np
        from baclib.struct import RaggedBatch

        lengths = np.array([3, 2, 4], dtype=np.int32)
        offsets = RaggedBatch.lengths_to_offsets(lengths)
        assert offsets.tolist() == [0, 3, 5]
        assert RaggedBatch.expand_offsets_u32(offsets, lengths).tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 2]

        # Group 5 features across 3 contigs into CSR (indptr, order)
        indptr, order = RaggedBatch.bucket_by_u32(np.array([2, 0, 2, 1, 0], dtype=np.uint32), n_buckets=3)
        assert indptr.tolist() == [0, 2, 3, 5]
        assert order[indptr[0] : indptr[1]].tolist() == [1, 4]
        ```
    """

    __slots__ = ()
    _IS_RAGGED: ClassVar[bool] = True
    _requires_sorted_unique_elements: ClassVar[bool] = False
    _ragged_fields: ClassVar[tuple[str, ...]] = ()
    _ragged_fields_set: ClassVar[frozenset[str]] = frozenset()
    _ragged_array_fields: ClassVar[tuple[str, ...]] = ()
    _ragged_nested_fields: ClassVar[dict[str, type[Batch[Any]]]] = {}
    _record_fields: ClassVar[tuple[str, ...]] = ()
    _record_nested_fields: ClassVar[dict[str, type[Batch[Any]]]] = {}

    @property
    def offsets(self) -> Types.Int32Array:
        r"""Per-record 0-based start offsets into ragged backing tapes (provided by concrete subclass fields)."""
        raise NotImplementedError

    @property
    def lengths(self) -> Types.Int32Array:
        r"""Per-record element counts into ragged backing tapes (provided by concrete subclass fields)."""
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
        r"""Active [start, end) slice bounds into ragged backing tapes (`(0, 0)` when empty)."""
        if len(self.offsets) == 0:
            return 0, 0
        return int(self.offsets[0]), int(self.offsets[-1]) + int(self.lengths[-1])

    @property
    def total_elements(self) -> int:
        r"""Total number of elements spanning active records (`active_bounds[1] - active_bounds[0]`)."""
        start, end = self.active_bounds
        return end - start

    @property
    def segment_ids(self) -> Types.UInt32Array:
        r"""Array of length `total_elements` mapping each active element to its 0-based record index."""
        return self.expand_offsets_u32(self.offsets, self.lengths)

    def pad(
        self,
        field: str | None = None,
        *,
        max_len: int | None = None,
        pad_value: float | bool = 0,
    ) -> Padded:
        r"""Pack a 1D ragged field into a static-shape 2D [`Padded`][baclib.struct.Padded] batch in [Rust](https://www.rust-lang.org/).

        Right-pads records shorter than `max_len` with `pad_value` and right-truncates longer
        records in a [Rayon](https://github.com/rayon-rs/rayon)-parallel pass, emitting a 2D value
        matrix, boolean validity mask, and clipped length vector ready for `.to_jax()`,
        `.to_torch()`, or `.to_mlx()`.

        Args:
            field: Name of a 1D ragged array field in `_ragged_array_fields` (inferred when the
                batch defines exactly one ragged array field, such as `Seqs.seqs`).
            max_len: Static target width $\ge 0$ (`max(self.lengths)` when `None`, or 0 when empty).
            pad_value: Scalar fill value cast to the selected field's dtype.

        Returns:
            Immutable [`Padded`][baclib.struct.Padded] batch of shape `(len(self), width)`.

        Raises:
            ValueError: If `field` is ambiguous or not a 1D ragged array field, or `max_len < 0`.
        """
        if field is None:
            if len(self._ragged_array_fields) != 1:
                raise ValueError(
                    f"{type(self).__name__} defines ragged fields {self._ragged_array_fields}; specify `field=`."
                )
            field = self._ragged_array_fields[0]
        elif field not in self._ragged_array_fields:
            raise ValueError(
                f"{field!r} is not a ragged array field of {type(self).__name__} ({self._ragged_array_fields})."
            )
        tape = getattr(self, field)
        if tape.ndim != 1:
            raise ValueError(f"{type(self).__name__}.{field} must be 1D for pad(), got {tape.ndim}D.")
        if max_len is None:
            width = int(self.lengths.max()) if len(self) > 0 else 0
        else:
            width = int(max_len)
            if width < 0:
                raise ValueError(f"max_len must be >= 0, got {max_len}.")
        pad_scalar = np.asarray(pad_value, dtype=tape.dtype)
        values, mask, clipped = Native.ragged_pad_2d(tape, self.offsets, self.lengths, width, pad_scalar)
        return Padded._from_native(values=values, mask=mask, lengths=clipped)

    @staticmethod
    def lengths_to_offsets(lengths: Types.Int32Array) -> Types.Int32Array:
        r"""Compute 0-based exclusive [prefix-sum](https://en.wikipedia.org/wiki/Prefix_sum) offsets from per-record element lengths in $O(N)$ time.

        Evaluates $o_0 = 0$ and $o_i = \sum_{j=0}^{i-1} \ell_j$ for $1 \le i < N$.

        Args:
            lengths: Non-negative per-record element lengths of length $N$.

        Returns:
            Packed start offsets of length $N$.
        """
        if len(lengths) == 0:
            return np.empty(0, dtype=np.int32)
        return np.cumulative_sum(lengths, dtype=np.int32, include_initial=True)[:-1]

    @staticmethod
    def expand_offsets_u32(offsets: Types.Int32Array, lengths: Types.Int32Array) -> Types.UInt32Array:
        r"""Expand per-record `(offsets, lengths)` into a flat record-index tape in $O(M)$ time.

        Maps every active tape position $p \in [0, M)$ to its owning 0-based record index via a
        [Rust](https://www.rust-lang.org/) kernel, enabling vectorized elementwise reductions by
        record.

        Args:
            offsets: Monotonic start offsets for $N$ records.
            lengths: Per-record element counts summing to $M$.

        Returns:
            Array of length $M$ where entry $p$ equals the record index owning element $p$.
        """
        return Native.ragged_expand_offsets_u32(offsets, lengths)

    @staticmethod
    def bucket_by_u32(
        keys: Types.UInt32Array | Sequence[int], n_buckets: int
    ) -> tuple[Types.Int32Array, Types.UInt32Array]:
        r"""Group integer bucket keys in $[0, K)$ into [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format)) `(indptr, order)` in $O(N + K)$ time.

        Performs a stable linear-time [counting-sort](https://en.wikipedia.org/wiki/Counting_sort)
        scatter in [Rust](https://www.rust-lang.org/) so items belonging to bucket
        $b \in \{0, \dots, K - 1\}$ appear at `order[indptr[b] : indptr[b + 1]]`.

        Args:
            keys: $N$ bucket IDs in $[0, K)$.
            n_buckets: Total number of buckets $K \ge 0$.

        Returns:
            Tuple `(indptr, order)` where `indptr` has length $K + 1$ giving CSR bucket boundaries
            and `order` is a permutation of $0 \dots N - 1$ grouped by bucket ID.
        """
        return Native.bucket_by_u32(np.ascontiguousarray(keys, dtype=np.uint32), int(n_buckets))

    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        r"""Slice both per-record arrays and variable-length ragged arrays/containers in parallel."""
        shared_kw = {f: getattr(self, f) for f in self._shared_fields}
        rec_fields = (*self._record_fields, *self._record_nested_fields)
        if isinstance(item, slice) and item.step in (None, 1):
            start, stop, _ = item.indices(len(self))
            if stop <= start:
                return self._empty_preserving_shared()
            return type(self)(
                **{
                    "offsets": self.offsets[start:stop],
                    "lengths": self.lengths[start:stop],
                    **{f: getattr(self, f) for f in (*self._ragged_array_fields, *self._ragged_nested_fields)},
                    **{f: getattr(self, f)[start:stop] for f in rec_fields},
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
            ragged_data: dict[str, Any] = {
                **{
                    f: np.empty((0, *getattr(self, f).shape[1:]), dtype=self._field_dtypes[f])
                    for f in self._ragged_array_fields
                },
                **{f: child_cls.empty() for f, child_cls in self._ragged_nested_fields.items()},
            }
        else:
            ragged_data = {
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
                **{f: getattr(self, f)[indices] for f in rec_fields},
                **shared_kw,
            }
        )

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        r"""Concatenate multiple ragged containers into a single compacted contiguous batch.

        Slices each input's ragged tapes strictly to its `active_bounds`, re-bases `offsets`
        sequentially from 0, concatenates fixed per-record columns and nested batches, and
        preserves `_shared_fields` from the first non-empty batch in $O(\sum M_i)$ time.

        Args:
            batches: `RaggedBatch` instances of type `cls`.

        Returns:
            Single compacted `RaggedBatch` of type `cls` (or `cls.empty()` if empty).
        """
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


class PaddedRow(View["Padded"]):
    r"""Zero-copy single-row cursor over a dense 2D [`Padded`][baclib.struct.Padded] batch."""

    __slots__ = ()
    _batch: Padded
    length: Column[int] = Column("lengths", int)

    def __init__(
        self,
        values: Any,
        mask: Types.BoolArray | Sequence[bool] | None = None,
        length: int | None = None,
    ) -> None:
        v_arr = np.ascontiguousarray(values)
        if v_arr.ndim != 1:
            raise ValueError(f"PaddedRow values must be 1D, got {v_arr.ndim}D {v_arr.shape}.")
        if mask is None:
            eff_len = len(v_arr) if length is None else int(length)
            m_arr = np.arange(len(v_arr), dtype=np.int32) < eff_len
        else:
            m_arr = np.ascontiguousarray(mask, dtype=np.bool_)
            eff_len = int(m_arr.sum()) if length is None else int(length)
        self._bind_batch(
            Padded(
                values=v_arr.reshape(1, -1),
                mask=m_arr.reshape(1, -1),
                lengths=np.array([eff_len], dtype=np.int32),
            ),
            0,
        )

    @property
    def values(self) -> np.ndarray[Any, Any]:
        r"""Zero-copy 1D slice of padded row elements."""
        return self._batch.values[self._index]

    @property
    def mask(self) -> Types.BoolArray:
        r"""Zero-copy 1D boolean validity mask (`True` for real positions, `False` for padding)."""
        return self._batch.mask[self._index]

    def __len__(self) -> int:
        r"""Return the unpadded (clipped) valid element count for this row."""
        return int(self._batch.lengths[self._index])


class Padded(Batch[PaddedRow]):
    r"""Fixed-width 2D padded batch (`values`, `mask`, `lengths`) for static-shape ML workflows.

    Produced by [`RaggedBatch.pad`][baclib.struct.RaggedBatch.pad],
    [`Seqs.tokenize`][baclib.seq.models.Seqs.tokenize], and
    [`Tokenizer`][baclib.seq.tokenize.Tokenizer]. Chains directly into `.to_jax()`, `.to_torch()`,
    `.to_mlx()`, `.save(".bacz")`, `BatchStore`, and `__arrow_c_stream__`.

    Attributes:
        values: Padded numeric or token matrix of shape $(B, W)$.
        mask: Boolean validity mask of shape $(B, W)$ (`True` for real positions, `False` for
            padding).
        lengths: Clipped valid element counts in $[0, W]$ of length $B$.
    """

    values: (
        Types.UInt8Array[int, int]
        | Types.Int8Array[int, int]
        | Types.UInt16Array[int, int]
        | Types.Int16Array[int, int]
        | Types.UInt32Array[int, int]
        | Types.Int32Array[int, int]
        | Types.UInt64Array[int, int]
        | Types.Int64Array[int, int]
        | Types.Float32Array[int, int]
        | Types.Float64Array[int, int]
        | Types.BoolArray[int, int]
    )
    mask: Types.BoolArray[int, int]
    lengths: Types.Int32Array

    def __post_init__(self) -> None:
        if self.values.shape != self.mask.shape:
            raise ValueError(f"Padded values shape {self.values.shape} must match mask shape {self.mask.shape}.")
        if len(self.lengths) != self.values.shape[0]:
            raise ValueError(f"Padded lengths ({len(self.lengths)}) must match batch size ({self.values.shape[0]}).")

    @property
    def width(self) -> int:
        r"""Static padded row width (`values.shape[1]`)."""
        return int(self.values.shape[1])
