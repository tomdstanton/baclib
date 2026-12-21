r"""Zero-dependency DLPack and NamedTuple PyTree bridge for JAX, PyTorch, and Apple MLX.

Moves immutable [`Struct`][baclib.struct.Struct], [`Batch`][baclib.struct.Batch], and
[`RaggedBatch`][baclib.struct.RaggedBatch] containers across the CPU/accelerator boundary without
requiring `jax`, `torch`, or `mlx` as runtime dependencies of `baclib`:

- **Cached `NamedTuple` PyTrees**: [`Tensors.tuple_type`][baclib.tensor.Tensors.tuple_type]
  synthesizes a lightweight `NamedTuple` mirror over every `init=True` field of a `Struct` (skipping
  private `init=False` runtime caches). JAX (`@jax.jit`, `@jax.vmap`, `jax.tree.map`) and PyTorch
  (`torch.compile`, `DataLoader`) recognize `NamedTuple` subclasses natively as PyTrees while
  preserving identical dot-attribute access (`batch.starts`, `batch.intervals.starts`) and exposing
  `._asdict()` when mapping into `mlx.utils.tree_map`.
- **Zero-copy CPU DLPack ingestion**: [`Tensors.to_numpy`][baclib.tensor.Tensors.to_numpy] uses
  NumPy's built-in `np.from_dlpack` when a tensor resides on CPU (`kDLCPU`, device type `1`),
  sharing read-only memory directly with `Struct`, and falls back automatically to host transfer
  for CUDA, MPS, TPU, and autograd tensors.
- **Compute-ready lossless dtype bridging**:
  - Fixed-width `|S_k` byte columns (`Types.BytesArray`) view zero-copy as `(*shape, k)` `uint8`
    arrays on export and reverse losslessly on import.
  - Under 32-bit JAX (`jax_enable_x64=False`), `uint64` columns (such as 64-bit k-mer hashes) view
    zero-copy as `(*shape, 2)` `uint32` little-endian words instead of silently truncating.
  - For PyTorch, `uint16` widens to `int32`, `uint32` widens to `int64` (`torch.long` index-ready),
    and `uint64` bit-preserves via `.view(np.int64)`.
  - For Apple MLX on Metal GPU, `float64` downcasts to `float32` (while `device="cpu"` retains
    `float64`).

Examples:
    Inspect the synthesized `NamedTuple` PyTree type and round-trip an `Intervals` batch without
    installing external ML packages:

    ```python
    import numpy as np
    from baclib.interval import Intervals, Strand
    from baclib.tensor import Tensors

    iv = Intervals(
        starts=np.array([100, 500], dtype=np.int32),
        ends=np.array([400, 900], dtype=np.int32),
        strands=np.array([Strand.FORWARD, Strand.REVERSE], dtype=np.int8),
    )
    nt_cls = Tensors.tuple_type(Intervals)
    tree = nt_cls(starts=iv.starts, ends=iv.ends, strands=iv.strands)
    assert Tensors.from_tensors(Intervals, tree) == iv
    assert Tensors.from_tensors(Intervals, tree._asdict()) == iv
    ```
"""

import importlib
from collections.abc import Callable, Mapping
from dataclasses import fields
from enum import IntEnum
from types import UnionType
from typing import Any, ClassVar, NamedTuple, Never, TypeAliasType, Union, cast, final, get_args, get_origin

import numpy as np


@final
class Tensors:
    r"""Static namespace bridging `Struct` / `Batch` containers with JAX, PyTorch, and Apple MLX."""

    _TUPLE_CACHE: ClassVar[dict[type[Any], type[Any]]] = {}

    def __new__(cls, *args: Any, **kwargs: Any) -> Never:
        r"""Disallow instantiation of the static `Tensors` namespace."""
        raise TypeError("Tensors is a static namespace class and cannot be instantiated.")

    @classmethod
    def tuple_type(cls, struct_cls: type[Any]) -> type[Any]:
        r"""Return (and cache) a `NamedTuple` PyTree class mirroring the `init=True` fields of `struct_cls`.

        Args:
            struct_cls: Concrete `Struct`, `Batch`, or `RaggedBatch` subclass.

        Returns:
            Cached `NamedTuple` subclass named `f"{struct_cls.__name__}Tensors"`.
        """
        if (cached := cls._TUPLE_CACHE.get(struct_cls)) is not None:
            return cached
        nt_cls: type[Any] = cast(Any, NamedTuple)(
            f"{struct_cls.__name__}Tensors",
            [(f.name, Any) for f in fields(struct_cls) if f.init],
        )
        cls._TUPLE_CACHE[struct_cls] = nt_cls
        return nt_cls

    @staticmethod
    def is_tensor_like(val: Any) -> bool:
        r"""Return `True` if `val` is a non-NumPy tensor or array exposing DLPack, `__array__`, or `.detach().cpu()`."""
        if isinstance(val, np.ndarray):
            return False
        return (
            hasattr(val, "__dlpack__")
            or hasattr(val, "__array__")
            or (hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"))
        )

    @staticmethod
    def to_numpy(val: Any) -> np.ndarray[Any, Any]:
        r"""Convert a JAX, PyTorch, MLX, CuPy, or DLPack tensor into a CPU `np.ndarray`.

        Uses `np.from_dlpack` for zero-copy CPU buffer sharing whenever `val` exposes a `kDLCPU`
        DLPack capsule, falling back cleanly to device-to-host transfer for GPU, TPU, MPS, and
        autograd tensors without importing any external ML library.

        Args:
            val: Tensor, array, or array-like object to materialize on CPU.

        Returns:
            CPU `np.ndarray` sharing memory with `val` when possible.
        """
        if isinstance(val, np.ndarray):
            return val
        if hasattr(val, "__dlpack__"):
            dev_fn = getattr(val, "__dlpack_device__", None)
            is_cpu = dev_fn is None
            if not is_cpu and callable(dev_fn):
                try:
                    dev_info = dev_fn()
                    is_cpu = isinstance(dev_info, tuple) and len(dev_info) >= 1 and int(dev_info[0]) == 1
                except Exception:
                    is_cpu = False
            if is_cpu:
                try:
                    return np.from_dlpack(val)
                except BufferError, RuntimeError, TypeError, ValueError:
                    pass
        if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
            return np.asarray(val.detach().cpu().numpy())
        if hasattr(val, "get") and type(val).__module__.startswith("cupy"):
            return np.asarray(val.get())
        return np.asarray(val)

    @staticmethod
    def _import_backend(module_name: str, method_name: str, package_hint: str) -> Any:
        try:
            return importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(f"Install `{package_hint}` to use `Struct.{method_name}()`.") from exc

    @staticmethod
    def _prepare_bytes_or_array(arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        if arr.dtype.kind == "S":
            width = max(1, int(arr.dtype.itemsize))
            return arr.view(np.uint8).reshape(*arr.shape, width)
        return arr

    @classmethod
    def _export_value(cls, val: Any, array_fn: Callable[[np.ndarray[Any, Any]], Any]) -> Any:
        if isinstance(val, np.ndarray):
            return array_fn(cls._prepare_bytes_or_array(val))
        if getattr(val, "_IS_STRUCT", False):
            return cls._export_struct(val, array_fn)
        if isinstance(val, bytes):
            return array_fn(np.frombuffer(val, dtype=np.uint8))
        if isinstance(val, str):
            return array_fn(np.frombuffer(val.encode("utf-8"), dtype=np.uint8))
        if isinstance(val, IntEnum):
            return int(val)
        if isinstance(val, tuple):
            return tuple(cls._export_value(item, array_fn) for item in val)
        return val

    @classmethod
    def coerce_input(cls, val: Any, allowed: tuple[np.dtype[Any], ...], ndim: int) -> Any:
        r"""Convert a tensor/DLPack input to CPU NumPy and reverse lossless bridge dtype encodings."""
        if cls.is_tensor_like(val):
            val = cls.to_numpy(val)
        if not isinstance(val, np.ndarray):
            return val
        if allowed[0].kind == "S" and val.dtype == np.uint8 and val.ndim == ndim + 1:
            width = int(val.shape[-1])
            if width == 0:
                return np.zeros(val.shape[:-1], dtype="|S1")
            return np.ascontiguousarray(val).view(f"|S{width}").reshape(val.shape[:-1])
        if val.dtype == np.uint32 and val.ndim == ndim + 1 and val.shape[-1] == 2 and np.dtype(np.uint64) in allowed:
            return np.ascontiguousarray(val).view(np.uint64).reshape(val.shape[:-1])
        if val.dtype == np.int64 and val.ndim == ndim and allowed[0] == np.dtype(np.uint64):
            return np.ascontiguousarray(val).view(np.uint64)
        return val

    @classmethod
    def compact_for_export(cls, obj: Any) -> Any:
        r"""Trim sliced `RaggedBatch` or `Graphs` slack before transferring arrays to an ML backend."""
        if getattr(obj, "_IS_GRAPH_BATCH", False):
            if len(obj) == 0:
                has_slack = len(obj.node_types) > 0 or len(obj.edge_targets) > 0
                return obj._empty_preserving_shared() if has_slack else obj
            if int(obj.node_offsets[0]) > 0 or int(obj.node_offsets[-1]) < len(obj.node_types):
                return obj.concat([obj], _copy_single=True)
            return obj
        if getattr(obj, "_IS_RAGGED", False):
            if len(obj) == 0:
                has_slack = any(len(getattr(obj, f)) > 0 for f in obj._ragged_array_fields) or any(
                    len(getattr(obj, f)) > 0 for f in obj._ragged_nested_fields
                )
                return obj._empty_preserving_shared() if has_slack else obj
            s, e = obj.active_bounds
            has_slack = (
                s != 0
                or any(len(getattr(obj, f)) != e for f in obj._ragged_array_fields)
                or any(len(getattr(obj, f)) != e for f in obj._ragged_nested_fields)
            )
            if not has_slack:
                return obj
            return type(obj)(
                **{
                    "offsets": obj.offsets if s == 0 else (obj.offsets - np.int32(s)),
                    "lengths": obj.lengths,
                    **{f: getattr(obj, f)[s:e] for f in obj._ragged_array_fields},
                    **{f: getattr(obj, f)[s:e] for f in obj._ragged_nested_fields},
                    **{f: getattr(obj, f) for f in obj._record_fields},
                    **{f: getattr(obj, f) for f in obj._record_nested_fields},
                    **{f: getattr(obj, f) for f in obj._shared_fields},
                }
            )
        return obj

    @classmethod
    def _export_struct(cls, obj: Any, array_fn: Callable[[np.ndarray[Any, Any]], Any]) -> Any:
        compact = cls.compact_for_export(obj)
        nt_cls = cls.tuple_type(type(compact))
        return nt_cls(*(cls._export_value(getattr(compact, name), array_fn) for name in nt_cls._fields))

    @classmethod
    def to_jax(cls, obj: Any, *, device: Any = None) -> Any:
        r"""Export a `Struct` or `Batch` to a cached `NamedTuple` PyTree of `jax.Array` leaves.

        Views `|S_k` byte columns as `(*shape, k)` `uint8` arrays and, when `jax_enable_x64` is
        disabled, views `uint64` columns as `(*shape, 2)` `uint32` little-endian pairs to prevent
        silent 32-bit hash truncation.

        Args:
            obj: Immutable `Struct`, `Batch`, or `RaggedBatch` instance to export.
            device: Optional JAX device or `Sharding` forwarded to `jax.device_put`.

        Returns:
            Cached `NamedTuple` PyTree containing `jax.Array` leaves.

        Raises:
            ModuleNotFoundError: If `jax` is not installed.
        """
        jax = cls._import_backend("jax", "to_jax", "jax")
        x64 = bool(getattr(getattr(jax, "config", None), "jax_enable_x64", False))

        def _convert(arr: np.ndarray[Any, Any]) -> Any:
            if arr.dtype == np.uint64 and not x64:
                arr = arr.view(np.uint32).reshape(*arr.shape, 2)
            return jax.device_put(arr) if device is None else jax.device_put(arr, device=device)

        return cls._export_struct(obj, _convert)

    @classmethod
    def to_torch(cls, obj: Any, *, device: Any = None) -> Any:
        r"""Export a `Struct` or `Batch` to a cached `NamedTuple` PyTree of `torch.Tensor` leaves.

        Widens `uint16` to `int32`, `uint32` to `int64` (ready for PyTorch indexing and gather ops),
        bit-preserves `uint64` as `int64`, and avoids non-writable NumPy buffer warnings.

        Args:
            obj: Immutable `Struct`, `Batch`, or `RaggedBatch` instance to export.
            device: Optional PyTorch device (`"cpu"`, `"cuda"`, `"mps"`, or `torch.device`).

        Returns:
            Cached `NamedTuple` PyTree containing `torch.Tensor` leaves.

        Raises:
            ModuleNotFoundError: If `torch` is not installed.
        """
        torch = cls._import_backend("torch", "to_torch", "torch")
        is_accel = device is not None and str(torch.device(device).type) != "cpu"

        def _convert(arr: np.ndarray[Any, Any]) -> Any:
            if arr.dtype == np.uint16:
                arr = arr.astype(np.int32)
            elif arr.dtype == np.uint32:
                arr = arr.astype(np.int64)
            elif arr.dtype == np.uint64:
                arr = arr.view(np.int64)
            if is_accel:
                return torch.tensor(arr, device=device)
            writable = arr if arr.flags.writeable else arr.copy()
            tensor = torch.from_numpy(writable)
            return tensor if device is None else tensor.to(device)

        return cls._export_struct(obj, _convert)

    @classmethod
    def to_mlx(cls, obj: Any, *, device: Any = None) -> Any:
        r"""Export a `Struct` or `Batch` to a cached `NamedTuple` PyTree of `mlx.core.array` leaves.

        Preserves native `uint8`/`uint16`/`uint32`/`uint64` on Apple Silicon unified memory and
        downcasts `float64` to `float32` by default for Metal GPU compatibility (pass
        `device="cpu"` or `device=mx.cpu` to preserve `float64`).

        Args:
            obj: Immutable `Struct`, `Batch`, or `RaggedBatch` instance to export.
            device: Optional MLX device selector (`None`, `"gpu"`, `"cpu"`, `mx.gpu`, or `mx.cpu`).

        Returns:
            Cached `NamedTuple` PyTree containing `mlx.core.array` leaves.

        Raises:
            ModuleNotFoundError: If `mlx` is not installed.
        """
        mx = cls._import_backend("mlx.core", "to_mlx", "mlx")
        keep_f64 = device is not None and ("cpu" in str(device).lower())

        def _convert(arr: np.ndarray[Any, Any]) -> Any:
            if arr.dtype == np.float64 and not keep_f64:
                arr = arr.astype(np.float32)
            return mx.array(arr)

        return cls._export_struct(obj, _convert)

    @staticmethod
    def _unwrap_annotation(ann: Any) -> Any:
        while isinstance(ann, TypeAliasType):
            ann = ann.__value__
        if get_origin(ann) in (UnionType, Union):
            non_none = [a for a in get_args(ann) if a is not type(None)]
            if len(non_none) == 1:
                ann = non_none[0]
                while isinstance(ann, TypeAliasType):
                    ann = ann.__value__
        return ann

    @classmethod
    def _resolve_struct_target(cls, ann: Any) -> type[Any] | None:
        unwrapped = cls._unwrap_annotation(ann)
        cand = get_origin(unwrapped) or unwrapped
        if isinstance(cand, type) and getattr(cand, "_IS_STRUCT", False):
            return cand
        return None

    @classmethod
    def _restore_value(cls, val: Any, ann: Any, is_array_field: bool) -> Any:
        if val is None or is_array_field:
            return val
        if (child_cls := cls._resolve_struct_target(ann)) is not None:
            return val if isinstance(val, child_cls) else cls.from_tensors(child_cls, val)
        unwrapped = cls._unwrap_annotation(ann)
        if unwrapped is bytes and not isinstance(val, (bytes, bytearray, memoryview)):
            return cls.to_numpy(val).astype(np.uint8, copy=False).tobytes()
        if unwrapped is str and not isinstance(val, str):
            return cls.to_numpy(val).astype(np.uint8, copy=False).tobytes().decode("utf-8")
        if isinstance(unwrapped, type) and issubclass(unwrapped, IntEnum) and not isinstance(val, unwrapped):
            raw_int = (
                int(cls.to_numpy(val).item()) if cls.is_tensor_like(val) or isinstance(val, np.ndarray) else int(val)
            )
            return unwrapped(raw_int)
        if unwrapped in (int, float, bool) and (cls.is_tensor_like(val) or isinstance(val, np.ndarray)):
            return unwrapped(cls.to_numpy(val).item())
        if isinstance(val, tuple):
            origin = get_origin(unwrapped)
            t_args = get_args(unwrapped) if origin is tuple else ()
            if len(t_args) == 2 and t_args[1] is Ellipsis:
                return tuple(cls._restore_value(item, t_args[0], False) for item in val)
            if len(t_args) == len(val):
                return tuple(
                    cls._restore_value(item, sub_ann, False) for item, sub_ann in zip(val, t_args, strict=True)
                )
            return tuple(
                cls.to_numpy(item).item() if (cls.is_tensor_like(item) and cls.to_numpy(item).ndim == 0) else item
                for item in val
            )
        return val

    @classmethod
    def from_tensors(cls, struct_cls: type[Any], tree: Any) -> Any:
        r"""Reconstruct a `Struct` or `Batch` of type `struct_cls` from a `NamedTuple` or `Mapping` of tensors.

        Accepts JAX, PyTorch, MLX, CuPy, DLPack, or NumPy leaf tensors without importing any
        external ML framework, reversing `|S_k`, 64-bit hash, and unsigned integer mappings
        automatically via `Struct._normalize_array`.

        Args:
            struct_cls: Target `Struct`, `Batch`, or `RaggedBatch` subclass.
            tree: `NamedTuple` produced by `to_jax`/`to_torch`/`to_mlx`, a `Mapping[str, Any]`
                keyed by field name, or an existing `struct_cls` instance.

        Returns:
            Reconstructed immutable `struct_cls` instance with locked CPU NumPy buffers.

        Raises:
            TypeError: If `tree` is neither a `NamedTuple`, `Mapping`, nor compatible `Struct`.
        """
        if isinstance(tree, struct_cls):
            return tree
        if isinstance(tree, Mapping):
            raw_map: Mapping[str, Any] = tree
        elif isinstance(tree, tuple) and hasattr(tree, "_asdict"):
            raw_map = tree._asdict()
        elif getattr(tree, "_IS_STRUCT", False):
            raw_map = {f.name: getattr(tree, f.name) for f in fields(tree) if f.init}
        else:
            raise TypeError(
                f"{struct_cls.__name__}.from_tensors expected a NamedTuple, Mapping, or Struct, got {type(tree).__name__}."
            )

        hints = struct_cls._collect_mro_hints()
        nested = getattr(struct_cls, "_nested_fields", {})
        array_fields = struct_cls._field_dtypes
        kwargs: dict[str, Any] = {}
        for f in fields(struct_cls):
            if not f.init or f.name not in raw_map:
                continue
            val = raw_map[f.name]
            if f.name in nested:
                child_cls = nested[f.name]
                kwargs[f.name] = (
                    val if (val is None or isinstance(val, child_cls)) else cls.from_tensors(child_cls, val)
                )
            else:
                kwargs[f.name] = cls._restore_value(val, hints.get(f.name, f.type), f.name in array_fields)
        return struct_cls(**kwargs)
