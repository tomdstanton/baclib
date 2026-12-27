r"""Typed [NumPy](https://numpy.org/) [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) array aliases, frozen sentinels, and runtime dtype introspection.

Containers in baclib store genomic coordinates (such as NC_000913.3), encoded nucleotide tapes,
graph topologies, and alignment tables in flat, C-contiguous, native-endian NumPy arrays rather
than Python object lists, allowing zero-copy pointer handoff across the
[Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
C ABI (`BlBuf`) and the [Arrow C Data Interface](https://arrow.apache.org/docs/format/CDataInterface.html).

The [`Types`][baclib.types.Types] static namespace defines:

- **Variadic $N$-D array aliases** (`Types.UInt8Array`, `Types.Int32Array`,
  `Types.Float64Array[int, int]`, etc.) built with Python 3.14
  [PEP 695](https://peps.python.org/pep-0695/) `TypeAliasType` parameters (`*Shape = *tuple[int]`).
  When omitted, `*Shape` defaults to rank 1 (`ndim = 1`); passing $k$ dimension tokens encodes
  rank $k$.
- **Immutable empty sentinel arrays** (`Types.EMPTY_U8`, `Types.EMPTY_I32`,
  `Types.ZERO_INDPTR_U32`, `Types.IDENT_U8`, etc.) pre-locked with `flags.writeable = False` so
  empty batches and default fields avoid allocation.
- **Runtime annotation introspection** via [`Types.extract_array_specs`][baclib.types.Types.extract_array_specs],
  which [`Struct`][baclib.struct.Struct] calls at class definition time to enforce dtype,
  contiguity, native endianness, dimensionality, and read-only locking.

Examples:
    Inspect variadic array annotations and reuse frozen sentinel buffers:

    ```python
    import numpy as np
    from baclib.types import Types

    # 1D genomic coordinate column and 2D embedding matrix specs
    dtypes_1d, ndim_1d, opt_1d = Types.extract_array_specs(Types.Int32Array)
    assert dtypes_1d == (np.dtype(np.int32),) and ndim_1d == 1 and not opt_1d

    dtypes_2d, ndim_2d, opt_2d = Types.extract_array_specs(Types.Float64Array[int, int])
    assert dtypes_2d == (np.dtype(np.float64),) and ndim_2d == 2 and not opt_2d

    # Union annotations used by dual-width containers such as SuffixArray
    dtypes_u, ndim_u, opt_u = Types.extract_array_specs(Types.UInt8Array | Types.UInt32Array | None)
    assert dtypes_u == (np.dtype(np.uint8), np.dtype(np.uint32)) and ndim_u == 1 and opt_u

    # Pre-allocated read-only sentinels prevent accidental mutation
    assert Types.EMPTY_I32.shape == (0,) and not Types.EMPTY_I32.flags.writeable
    assert len(Types.IDENT_U8) == 256 and int(Types.IDENT_U8[65]) == 65
    ```
"""

import annotationlib
import copyreg
import sys
from collections.abc import Mapping
from types import UnionType
from typing import Any, ClassVar, Never, TypeAliasType, TypeVar, Union, final, get_args, get_origin

import numpy as np


@final
class Types:
    r"""Static namespace of variadic $N$-D [NumPy](https://numpy.org/) array type aliases, frozen sentinels, and `np.dtype` introspection.

    Use `Types.*Array` annotations directly on all [`Struct`][baclib.struct.Struct],
    [`Batch`][baclib.struct.Batch], and [`RaggedBatch`][baclib.struct.RaggedBatch] fields rather
    than raw `np.ndarray` or module-local aliases. At subclass creation time,
    [`Struct`][baclib.struct.Struct] parses these annotations through
    [`extract_array_specs`][baclib.types.Types.extract_array_specs] to enforce C-contiguity,
    native byte order (`"="` or `"|"`), exact rank (`ndim`), and read-only locking
    (`.flags.writeable = False`).

    Attributes:
        Array: Generic $N$-D NumPy array alias parameterized by scalar dtype `D` and variadic
            `*Shape`.
        BoolArray: Boolean array alias.
        Int8Array: Signed 8-bit integer array alias (for example strand flags +1, -1, 0).
        UInt8Array: Unsigned 8-bit integer array alias (for example ASCII sequence tapes and
            [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) scores).
        Int16Array: Signed 16-bit integer array alias (for example alignment scoring tables).
        UInt16Array: Unsigned 16-bit integer array alias (for example compact residue or motif
            indices).
        Int32Array: Signed 32-bit integer array alias (for example 0-based coordinates and tape
            offsets).
        UInt32Array: Unsigned 32-bit integer array alias (for example packed bitfield words and
            record indices).
        Int64Array: Signed 64-bit integer array alias (for example wide sums and multi-genome
            offsets).
        UInt64Array: Unsigned 64-bit integer array alias (for example 64-bit
            [k-mer](https://en.wikipedia.org/wiki/K-mer) hashes and
            [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) words).
        Float32Array: Single-precision floating-point array alias (for example HMM scores and 2D
            coordinates).
        Float64Array: Double-precision floating-point array alias (for example distance matrices
            and E-values).
        BytesArray: Fixed-width byte-string array alias (for example contig accessions and locus
            tags).
        EMPTY_BOOL: Frozen length-0 boolean sentinel array.
        EMPTY_I8: Frozen length-0 signed 8-bit sentinel array.
        EMPTY_U8: Frozen length-0 unsigned 8-bit sentinel array.
        EMPTY_I16: Frozen length-0 signed 16-bit sentinel array.
        EMPTY_U16: Frozen length-0 unsigned 16-bit sentinel array.
        EMPTY_I32: Frozen length-0 signed 32-bit sentinel array.
        EMPTY_U32: Frozen length-0 unsigned 32-bit sentinel array.
        EMPTY_I64: Frozen length-0 signed 64-bit sentinel array.
        EMPTY_U64: Frozen length-0 unsigned 64-bit sentinel array.
        EMPTY_F32: Frozen length-0 single-precision float sentinel array.
        EMPTY_F64: Frozen length-0 double-precision float sentinel array.
        EMPTY_BYTES: Frozen length-0 fixed-width byte-string sentinel array.
        EMPTY_COORDS_2D: Frozen empty 2D coordinate sentinel matrix of shape (0, 2).
        ZERO_INDPTR_I32: Frozen length-1 signed 32-bit
            [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
            pointer sentinel (`[0]`) for empty graphs.
        ZERO_INDPTR_U32: Frozen length-1 unsigned 32-bit CSR pointer sentinel (`[0]`) for empty
            indices.
        IDENT_U8: Frozen 256-byte identity [lookup table](https://en.wikipedia.org/wiki/Lookup_table)
            `np.arange(256, dtype=np.uint8)`.

    Examples:
        Verify that `Types` is a non-instantiable namespace whose sentinels are read-only:

        ```python
        import numpy as np
        from baclib.types import Types

        assert Types.ZERO_INDPTR_I32.tolist() == [0]
        assert Types.EMPTY_COORDS_2D.shape == (0, 2)
        assert Types.EMPTY_U64.dtype == np.dtype(np.uint64)
        assert not Types.EMPTY_U64.flags.writeable
        ```
    """

    type Array[D: np.generic, *Shape = *tuple[int]] = np.ndarray[Any, np.dtype[D]]
    type BoolArray[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.bool_]]
    type Int8Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.int8]]
    type UInt8Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.uint8]]
    type Int16Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.int16]]
    type UInt16Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.uint16]]
    type Int32Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.int32]]
    type UInt32Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.uint32]]
    type Int64Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.int64]]
    type UInt64Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.uint64]]
    type Float32Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.float32]]
    type Float64Array[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.float64]]
    type BytesArray[*Shape = *tuple[int]] = np.ndarray[Any, np.dtype[np.bytes_]]

    @staticmethod
    def locked[A: np.ndarray[Any, Any]](arr: A) -> A:
        r"""Lock a [NumPy](https://numpy.org/) array read-only (`arr.flags.writeable = False`) and return it."""
        arr.flags.writeable = False
        return arr

    EMPTY_BOOL: ClassVar[BoolArray] = locked(np.empty(0, dtype=np.bool_))
    EMPTY_I8: ClassVar[Int8Array] = locked(np.empty(0, dtype=np.int8))
    EMPTY_U8: ClassVar[UInt8Array] = locked(np.empty(0, dtype=np.uint8))
    EMPTY_I16: ClassVar[Int16Array] = locked(np.empty(0, dtype=np.int16))
    EMPTY_U16: ClassVar[UInt16Array] = locked(np.empty(0, dtype=np.uint16))
    EMPTY_I32: ClassVar[Int32Array] = locked(np.empty(0, dtype=np.int32))
    EMPTY_U32: ClassVar[UInt32Array] = locked(np.empty(0, dtype=np.uint32))
    EMPTY_I64: ClassVar[Int64Array] = locked(np.empty(0, dtype=np.int64))
    EMPTY_U64: ClassVar[UInt64Array] = locked(np.empty(0, dtype=np.uint64))
    EMPTY_F32: ClassVar[Float32Array] = locked(np.empty(0, dtype=np.float32))
    EMPTY_F64: ClassVar[Float64Array] = locked(np.empty(0, dtype=np.float64))
    EMPTY_BYTES: ClassVar[BytesArray] = locked(np.empty(0, dtype="S1"))
    EMPTY_COORDS_2D: ClassVar[Float32Array[int, int]] = locked(np.empty((0, 2), dtype=np.float32))
    ZERO_INDPTR_I32: ClassVar[Int32Array] = locked(np.zeros(1, dtype=np.int32))
    ZERO_INDPTR_U32: ClassVar[UInt32Array] = locked(np.zeros(1, dtype=np.uint32))
    IDENT_U8: ClassVar[UInt8Array] = locked(np.arange(256, dtype=np.uint8))

    _ABSTRACT_NP_GENERICS: ClassVar[frozenset[type[Any]]] = frozenset(
        {
            np.generic,
            np.number,
            np.integer,
            np.signedinteger,
            np.unsignedinteger,
            np.inexact,
            np.floating,
            np.complexfloating,
            np.flexible,
            np.character,
        }
    )

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        r"""Disallow instantiation of the static `Types` namespace."""
        raise TypeError("Types is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _resolve_scalar_dtype(
        scalar_t: Any,
        type_env: Mapping[TypeVar, Any] | None = None,
    ) -> np.dtype[Any] | None:
        if isinstance(scalar_t, TypeVar):
            if type_env is not None and scalar_t in type_env:
                scalar_t = type_env[scalar_t]
            elif getattr(scalar_t, "__default__", None) is not None and scalar_t.__default__ is not Any:
                scalar_t = scalar_t.__default__
        match scalar_t:
            case type() as t if issubclass(t, np.generic) and t not in Types._ABSTRACT_NP_GENERICS:
                return np.dtype(t)
            case _:
                return None

    @classmethod
    def _extract_ndarray_spec(
        cls,
        tp: Any,
        type_env: Mapping[TypeVar, Any] | None = None,
    ) -> tuple[np.dtype[Any], int] | None:
        r"""Extract `(np.dtype, ndim)` from a `Types.*Array` alias or `np.ndarray[Shape, np.dtype[Scalar]]` generic."""
        match tp:
            case TypeAliasType(__name__="Array"):
                return None
            case TypeAliasType(__value__=val):
                return cls._extract_ndarray_spec(val, type_env=type_env)
            case t if t is np.ndarray:
                return np.dtype(np.float64), 1

        origin = get_origin(tp)
        match origin:
            case TypeAliasType(__name__="Array"):
                alias_args = get_args(tp)
                if not alias_args:
                    return None
                dt = cls._resolve_scalar_dtype(alias_args[0], type_env=type_env)
                if dt is None:
                    return None
                shape_elems = alias_args[1:]
                if len(shape_elems) == 1 and get_origin(shape_elems[0]) is tuple:
                    tup_args = get_args(shape_elems[0])
                    ndim = len(tup_args) if (tup_args and Ellipsis not in tup_args) else 1
                else:
                    ndim = len(shape_elems) if shape_elems else 1
                return dt, ndim
            case TypeAliasType(__value__=val):
                alias_args = get_args(tp)
                inner_spec = cls._extract_ndarray_spec(val, type_env=type_env)
                if inner_spec is None:
                    return None
                if len(alias_args) == 1 and get_origin(alias_args[0]) is tuple:
                    tup_args = get_args(alias_args[0])
                    ndim = len(tup_args) if (tup_args and Ellipsis not in tup_args) else 1
                else:
                    ndim = len(alias_args) if alias_args else 1
                return inner_spec[0], ndim
            case o if o is np.ndarray:
                args = get_args(tp)
                ndim = 1
                if len(args) >= 1 and get_origin(args[0]) is tuple:
                    shape_args = get_args(args[0])
                    if shape_args and Ellipsis not in shape_args:
                        ndim = len(shape_args)
                if len(args) >= 2:
                    if args[1] is Any:
                        return np.dtype(np.float64), ndim
                    if dtype_inner := get_args(args[1]):
                        dt = cls._resolve_scalar_dtype(dtype_inner[0], type_env=type_env)
                        return (dt, ndim) if dt is not None else None
                return np.dtype(np.float64), ndim
            case _:
                return None

    @classmethod
    def extract_array_specs(
        cls,
        annotation: Any,
        owner_cls: type[Any] | None = None,
    ) -> tuple[tuple[np.dtype[Any], ...], int, bool] | None:
        r"""Resolve a type annotation into `(allowed_dtypes, ndim, allow_none)` if it is purely an array or array union.

        Inspects `Types.*Array` [PEP 695](https://peps.python.org/pep-0695/) aliases,
        `np.ndarray[Shape, np.dtype[Scalar]]` generics, forward references resolved against
        `owner_cls`'s defining module, and unions composed solely of equal-rank array types
        (optionally including `None`). Used by [`Struct`][baclib.struct.Struct] to build C-ABI
        array normalization tables at class creation time in $O(k)$ time for $k$ union arms.

        Args:
            annotation: Field or parameter type annotation (`Types.*Array`, `np.ndarray` generic,
                union of array types, `ForwardRef`, or string expression).
            owner_cls: Optional owning class whose module namespace resolves string or `ForwardRef`
                annotations.

        Returns:
            Tuple `(allowed_dtypes, ndim, allow_none)` where `allowed_dtypes` is a non-empty tuple
            of concrete [NumPy](https://numpy.org/) `dtype` objects (first entry is the default
            coercion target), `ndim` is the required rank, and `allow_none` is `True` if `None` is
            permitted; or `None` if `annotation` is not purely an array specification or mixes
            incompatible ranks.

        Examples:
            Resolve single-dtype, 2D matrix, union, and non-array annotations:

            ```python
            import numpy as np
            from baclib.types import Types

            assert Types.extract_array_specs(Types.UInt32Array) == ((np.dtype(np.uint32),), 1, False)
            assert Types.extract_array_specs(Types.Float32Array[int, int]) == ((np.dtype(np.float32),), 2, False)
            assert Types.extract_array_specs(Types.Int32Array | None) == ((np.dtype(np.int32),), 1, True)
            assert Types.extract_array_specs(int) is None
            ```
        """
        ann = annotation
        if isinstance(ann, (annotationlib.ForwardRef, str)):
            arg = ann.__forward_arg__ if isinstance(ann, annotationlib.ForwardRef) else ann
            mod = sys.modules.get(owner_cls.__module__) if owner_cls is not None else None
            if mod is None or not hasattr(mod, arg):
                return None
            ann = getattr(mod, arg)
        if (single := cls._extract_ndarray_spec(ann)) is not None:
            return (single[0],), single[1], False
        if get_origin(ann) in (UnionType, Union):
            dtypes: list[np.dtype[Any]] = []
            ndim: int | None = None
            allow_none = False
            for part in get_args(ann):
                if part is type(None):
                    allow_none = True
                    continue
                spec = cls._extract_ndarray_spec(part)
                if spec is None:
                    return None
                if ndim is None:
                    ndim = spec[1]
                elif ndim != spec[1]:
                    return None
                if spec[0] not in dtypes:
                    dtypes.append(spec[0])
            if dtypes and ndim is not None:
                return tuple(dtypes), ndim, allow_none
        return None

    @staticmethod
    def _pickle_type_alias(alias: TypeAliasType) -> tuple[Any, ...]:
        r"""Pickle `Types.*Array` `TypeAliasType` instances via `getattr(Types, alias.__name__)`."""
        if getattr(Types, alias.__name__, None) is alias:
            return (getattr, (Types, alias.__name__))
        mod = sys.modules.get(alias.__module__)
        if mod is not None and getattr(mod, alias.__name__, None) is alias:
            return (getattr, (mod, alias.__name__))
        return (getattr, (Types, alias.__name__))


copyreg.pickle(TypeAliasType, Types._pickle_type_alias)
