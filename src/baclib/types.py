r"""Core NumPy array type aliases and runtime `np.dtype` annotation introspection."""

import annotationlib
import contextlib
import copyreg
import sys
from collections.abc import Mapping
from typing import Any, ClassVar, Never, TypeAliasType, TypeVar, final, get_args, get_origin

import numpy as np


@final
class Types:
    r"""Static namespace of variadic $N$-D NumPy array type aliases and runtime `np.dtype` resolution."""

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
    def _locked[A: np.ndarray[Any, Any]](arr: A) -> A:
        arr.flags.writeable = False
        return arr

    EMPTY_BOOL: ClassVar[BoolArray] = _locked(np.empty(0, dtype=np.bool_))
    EMPTY_I8: ClassVar[Int8Array] = _locked(np.empty(0, dtype=np.int8))
    EMPTY_U8: ClassVar[UInt8Array] = _locked(np.empty(0, dtype=np.uint8))
    EMPTY_I16: ClassVar[Int16Array] = _locked(np.empty(0, dtype=np.int16))
    EMPTY_U16: ClassVar[UInt16Array] = _locked(np.empty(0, dtype=np.uint16))
    EMPTY_I32: ClassVar[Int32Array] = _locked(np.empty(0, dtype=np.int32))
    EMPTY_U32: ClassVar[UInt32Array] = _locked(np.empty(0, dtype=np.uint32))
    EMPTY_I64: ClassVar[Int64Array] = _locked(np.empty(0, dtype=np.int64))
    EMPTY_U64: ClassVar[UInt64Array] = _locked(np.empty(0, dtype=np.uint64))
    EMPTY_F32: ClassVar[Float32Array] = _locked(np.empty(0, dtype=np.float32))
    EMPTY_F64: ClassVar[Float64Array] = _locked(np.empty(0, dtype=np.float64))
    EMPTY_BYTES: ClassVar[BytesArray] = _locked(np.empty(0, dtype="S1"))
    EMPTY_COORDS_2D: ClassVar[Float32Array[int, int]] = _locked(np.empty((0, 2), dtype=np.float32))
    ZERO_INDPTR_I32: ClassVar[Int32Array] = _locked(np.zeros(1, dtype=np.int32))
    ZERO_INDPTR_U32: ClassVar[UInt32Array] = _locked(np.zeros(1, dtype=np.uint32))
    IDENT_U8: ClassVar[UInt8Array] = _locked(np.arange(256, dtype=np.uint8))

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
        raise TypeError("Types is a static namespace class and cannot be instantiated.")

    @staticmethod
    def _deref_annotation(annotation: Any, owner_cls: type[Any] | None = None) -> Any:
        r"""Dereference `ForwardRef`, string annotations, and `Self` against `owner_cls`."""
        if isinstance(annotation, (annotationlib.ForwardRef, str)):
            arg = annotation.__forward_arg__ if isinstance(annotation, annotationlib.ForwardRef) else annotation
            if owner_cls is not None:
                if arg in ("Self", owner_cls.__name__):
                    return owner_cls
                if (mod := sys.modules.get(owner_cls.__module__)) is not None and hasattr(mod, arg):
                    return getattr(mod, arg)
            return annotation
        if getattr(annotation, "__name__", "") == "Self" and owner_cls is not None:
            return owner_cls
        return annotation

    @staticmethod
    def _collect_class_hints(target_cls: type[Any]) -> dict[str, Any]:
        r"""Collect resolved field annotations across the MRO of `target_cls`."""
        hints: dict[str, Any] = {}
        for mro_cls in reversed(target_cls.__mro__):
            if mro_cls is object:
                continue
            try:
                hints.update(annotationlib.get_annotations(mro_cls, format=annotationlib.Format.VALUE))
            except Exception:
                with contextlib.suppress(Exception):
                    hints.update(annotationlib.get_annotations(mro_cls, format=annotationlib.Format.FORWARDREF))
        return hints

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
            case t if t is np.bytes_:
                return np.dtype("S")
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
