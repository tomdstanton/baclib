r"""Bitfield packing descriptor and bit-packed integer base class for graph nodes and edges."""

from dataclasses import dataclass, field
from typing import Any, ClassVar, cast

import numpy as np

from baclib.struct import Struct
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class BitField(Struct):
    r"""Descriptor defining a bitfield slice (`shift`, `width`, `mask`, `max_val`).

    Provides range-validated bit packing, branchless bit encoding, scalar extraction,
    and vectorized NumPy extraction.
    """

    shift: int
    width: int
    mask: int = field(default=0, init=False)
    max_val: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.shift < 0 or self.width <= 0:
            raise ValueError(f"Invalid BitField(shift={self.shift}, width={self.width})")
        max_val = (1 << self.width) - 1
        object.__setattr__(self, "max_val", max_val)
        object.__setattr__(self, "mask", max_val << self.shift)

    def extract(self, val: int | np.integer[Any]) -> int:
        r"""Extract and right-shift this bitfield's value from an integer."""
        return (int(val) >> self.shift) & self.max_val

    def extract_array[D: np.integer[Any]](self, arr: Types.Array[D]) -> Types.Array[D]:
        r"""Extract and right-shift this bitfield's value across a NumPy array."""
        return cast(Types.Array[D], (arr >> self.shift) & self.max_val)

    def encode(self, field_val: int | np.integer[Any]) -> int:
        r"""Mask and left-shift `field_val` into its bit position (branchless)."""
        return (int(field_val) & self.max_val) << self.shift

    def pack(self, field_val: int) -> int:
        r"""Validate and left-shift `field_val` into its bit position."""
        if not (0 <= field_val <= self.max_val):
            raise ValueError(f"Value {field_val} exceeds {self.width} bits (max {self.max_val})")
        return (field_val & self.max_val) << self.shift

    def pack_array[D: np.integer[Any]](self, arr: Types.Array[D]) -> Types.Array[D]:
        r"""Mask and left-shift a NumPy array of field values into its bit position."""
        return cast(Types.Array[D], (arr & self.max_val) << self.shift)

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        r"""Return `self` on class access or the extracted field integer on instance access."""
        if instance is None:
            return self
        return (int(instance) >> self.shift) & self.max_val

    def __set__(self, instance: Any, value: Any) -> None:
        raise AttributeError("BitField descriptor is read-only")

    def __delete__(self, instance: Any) -> None:
        raise AttributeError("BitField descriptor is read-only")


class _BitPackedMeta(type):
    r"""Metaclass that enforces `__slots__ = ()` across `BitPacked` and all subclasses."""

    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        if namespace.get("__slots__", ()) != ():
            raise TypeError(f"{name} cannot define non-empty __slots__; BitPacked subclasses store state in int")
        namespace["__slots__"] = ()
        return super().__new__(mcls, name, bases, namespace, **kwargs)


class BitPacked(int, metaclass=_BitPackedMeta):
    r"""Immutable, slotted base class for bit-packed primitive integers (`Node`, `Edge`).

    Inherits from Python's built-in `int` for zero-allocation compatibility with NumPy arrays
    and Rust FFI kernels while hosting [`BitField`][baclib.bitfield.BitField] descriptors.
    `_BitPackedMeta` automatically injects `__slots__ = ()` into `BitPacked` and every subclass,
    eliminating per-instance `__dict__` and cyclic GC overhead so instances have the exact memory
    footprint of a raw Python `int`.
    """

    __slots__ = ()
    _fields: ClassVar[dict[str, BitField]] = {}
    _total_bits: ClassVar[int] = 32
    _type_bits: ClassVar[int] = 32
    _type_mask: ClassVar[int] = 0xFFFFFFFF

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot assign to {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot delete {name!r}")

    def __init_subclass__(cls, total_bits: int | None = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        resolved_bits = total_bits if total_bits is not None else getattr(cls, "_total_bits", 32)
        cls._total_bits = resolved_bits
        cls._type_mask = (1 << cls._type_bits) - 1
        fields: dict[str, BitField] = {}
        occupied_mask = 0

        for attr_name, attr_val in cls.__dict__.items():
            if isinstance(attr_val, BitField):
                name_upper = attr_name.upper()
                if attr_val.shift + attr_val.width > resolved_bits:
                    raise ValueError(
                        f"{cls.__name__}.{attr_name} (shift={attr_val.shift}, width={attr_val.width}) "
                        f"exceeds total {resolved_bits} bits."
                    )
                field_mask = attr_val.mask
                if (occupied_mask & field_mask) and not any(
                    f.shift == attr_val.shift and f.width == attr_val.width for f in fields.values()
                ):
                    raise ValueError(
                        f"BitField overlap detected in {cls.__name__} for field '{attr_name}' "
                        f"(shift={attr_val.shift}, width={attr_val.width})."
                    )
                occupied_mask |= field_mask
                fields[name_upper] = attr_val

        # Inherit non-overlapping parent BitFields (e.g. DIRECTED, SOURCE, TARGET from Edge)
        for base in cls.__mro__[1:]:
            if base_fields := getattr(base, "_fields", None):
                for name_upper, bf in base_fields.items():
                    if (
                        name_upper not in fields
                        and (occupied_mask & bf.mask) == 0
                        and bf.shift + bf.width <= resolved_bits
                    ):
                        fields[name_upper] = bf
                        occupied_mask |= bf.mask

        cls._fields = fields

    @property
    def type_id(self) -> int:
        r"""Unsigned attribute payload (`int(self) & self._type_mask`)."""
        return int(self) & self._type_mask

    @classmethod
    def get_field(cls, field_name: str) -> BitField:
        r"""Look up a registered `BitField` descriptor by case-insensitive name."""
        if (bf := cls._fields.get(field_name.upper())) is None:
            raise AttributeError(f"{cls.__name__} has no BitField named '{field_name}'.")
        return bf

    @classmethod
    def pack(cls, **kwargs: int) -> int:
        r"""Pack keyword field values into a composite integer."""
        val = 0
        for name, field_val in kwargs.items():
            val |= cls.get_field(name).pack(field_val)
        return val
