r"""[Bitfield](https://en.wikipedia.org/wiki/Bit_field) descriptors and immutable bit-packed integer primitives for compact genomics structures.

Bacterial assembly graphs, [De Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_graph) unitigs,
[CIGAR](https://samtools.github.io/hts-specs/SAMv1.pdf) alignment steps, and gene-neighborhood edges
often contain millions of small records whose attributes (orientations, operation codes, replicon
flags, and 28-bit node identifiers) fit inside a single 32-bit or 64-bit unsigned machine word.
Packing these fields into one integer word reduces memory footprint relative to multi-attribute
Python objects and lets [NumPy](https://numpy.org/) arrays pass directly into
[Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
kernels without marshaling.

For a [`BitField`][baclib.bitfield.BitField] starting at bit shift $s \ge 0$ with width $b \ge 1$
inside a $W$-bit word ($s + b \le W$), the local mask is $m = (1 \ll b) - 1$, the shifted mask is
$M = m \ll s$, extraction computes $(w \gg s) \mathbin{\&} m$, and encoding computes
$(v \mathbin{\&} m) \ll s$.

[`BitPacked`][baclib.bitfield.BitPacked] subclasses inherit from Python's built-in `int` with
`__slots__ = ()` enforced by `_BitPackedMeta`, validating at class creation that every declared
bitfield fits within `_total_bits` and is pairwise disjoint ($M_i \mathbin{\&} M_j = 0$ for
$i \neq j$).

Examples:
    Define a 32-bit bit-packed locus word encoding replicon class, strand bit, and locus index for
    NC_000913.3 genes, then extract fields across scalars and NumPy arrays:

    ```python
    import numpy as np
    from baclib.bitfield import BitField, BitPacked


    class LocusWord(BitPacked, total_bits=32):
        locus_id = BitField(shift=0, width=28)
        strand_bit = BitField(shift=28, width=1)
        replicon_type = BitField(shift=29, width=3)


    dnaA = LocusWord(LocusWord.pack(locus_id=1, strand_bit=0, replicon_type=1))
    recA = LocusWord(LocusWord.pack(locus_id=2821, strand_bit=1, replicon_type=1))
    assert dnaA.locus_id == 1 and dnaA.strand_bit == 0 and dnaA.replicon_type == 1
    assert recA.locus_id == 2821 and recA.strand_bit == 1

    words = np.array([dnaA, recA], dtype=np.uint32)
    assert LocusWord.locus_id.extract_array(words).tolist() == [1, 2821]
    assert LocusWord.strand_bit.extract_array(words).tolist() == [0, 1]
    ```
"""

from dataclasses import field
from typing import Any, ClassVar, cast

import numpy as np

from baclib.struct import Struct
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class BitField(Struct):
    r"""Immutable descriptor defining a contiguous [bitfield](https://en.wikipedia.org/wiki/Bit_field) slice within an integer word.

    Given bit offset `shift` ($s \ge 0$) and bit width `width` ($b \ge 1$), precomputes the local
    maximum value $m = (1 \ll b) - 1$ (`max_val`) and shifted bitmask $M = m \ll s$ (`mask`).
    Supports both $O(1)$ scalar extraction and packing on [`BitPacked`][baclib.bitfield.BitPacked]
    instances and $O(N)$ vectorized [NumPy](https://numpy.org/) operations across integer array
    columns.

    Attributes:
        shift: Non-negative 0-based starting bit position $s$ from the least significant bit.
        width: Positive number of bits $b \ge 1$ occupied by this field.
        mask: Shifted bitmask $((1 \ll b) - 1) \ll s$ isolating this field inside a word.
        max_val: Maximum unsigned integer value $(1 \ll b) - 1$ representable in `width` bits.

    Examples:
        Pack and extract a 4-bit CIGAR-style operation code alongside a 28-bit match length:

        ```python
        import numpy as np
        from baclib.bitfield import BitField

        op_field = BitField(shift=0, width=4)
        len_field = BitField(shift=4, width=28)

        word = op_field.pack(7) | len_field.pack(150)
        assert op_field.extract(word) == 7
        assert len_field.extract(word) == 150

        ops = np.array([0, 7, 8], dtype=np.uint32)
        lens = np.array([100, 150, 25], dtype=np.uint32)
        packed = op_field.pack_array(ops) | len_field.pack_array(lens)
        assert op_field.extract_array(packed).tolist() == [0, 7, 8]
        assert len_field.extract_array(packed).tolist() == [100, 150, 25]
        ```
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
        r"""Extract and right-shift this bitfield's unsigned integer value from `val`.

        Computes $(w \gg s) \mathbin{\&} ((1 \ll b) - 1)$ in $O(1)$ time.

        Args:
            val: Packed integer word.

        Returns:
            Unsigned field value in $[0, 2^b - 1]$.
        """
        return (int(val) >> self.shift) & self.max_val

    def extract_array[D: np.integer[Any]](self, arr: Types.Array[D]) -> Types.Array[D]:
        r"""Extract this bitfield's values elementwise across a [NumPy](https://numpy.org/) integer array.

        Computes `(arr >> shift) & max_val` (skipping the shift when `shift == 0`) in $O(N)$
        vectorized time, preserving input shape and integer dtype.

        Args:
            arr: Array of packed integer words.

        Returns:
            Array of matching dtype and shape containing extracted field values in $[0, 2^b - 1]$.
        """
        return cast(Types.Array[D], (arr & self.max_val) if self.shift == 0 else ((arr >> self.shift) & self.max_val))

    def extract_bool[D: np.integer[Any]](self, arr: Types.Array[D]) -> Types.BoolArray:
        r"""Test whether this bitfield is non-zero elementwise across a [NumPy](https://numpy.org/) integer array.

        Computes `(arr & mask) != 0` in $O(N)$ vectorized time without shifting or dtype-casting.

        Args:
            arr: Array of packed integer words.

        Returns:
            Boolean array of matching shape (`True` where any bit in `mask` is set).
        """
        return cast(Types.BoolArray, (arr & self.mask) != 0)

    def encode(self, field_val: int | np.integer[Any]) -> int:
        r"""Mask and left-shift `field_val` into this field's bit position without bounds checking.

        Computes $(v \mathbin{\&} ((1 \ll b) - 1)) \ll s$ in $O(1)$ time; bits above `width` are
        silently truncated. Use [`pack`][baclib.bitfield.BitField.pack] when range validation is
        needed.

        Args:
            field_val: Raw integer value to mask and shift.

        Returns:
            Masked `width`-bit value positioned at bit offset `shift`.
        """
        return (int(field_val) & self.max_val) << self.shift

    def pack(self, field_val: int) -> int:
        r"""Validate range and left-shift `field_val` into this field's bit position.

        Checks $0 \le v \le (1 \ll b) - 1$ before returning $v \ll s$ in $O(1)$ time.

        Args:
            field_val: Unsigned value expected to fit within `width` bits.

        Returns:
            Value shifted into bits `shift` through `shift + width - 1`.

        Raises:
            ValueError: If `field_val < 0` or `field_val > max_val`.
        """
        if not (0 <= field_val <= self.max_val):
            raise ValueError(f"Value {field_val} exceeds {self.width} bits (max {self.max_val})")
        return (field_val & self.max_val) << self.shift

    def pack_array[D: np.integer[Any]](self, arr: Types.Array[D]) -> Types.Array[D]:
        r"""Mask and left-shift a [NumPy](https://numpy.org/) array of field values into this field's bit position.

        Computes `(arr & max_val) << shift` (skipping the shift when `shift == 0`) in $O(N)$
        vectorized time. Combine multiple fields by bitwise-ORing their packed arrays.

        Args:
            arr: Per-record field values in an integer dtype wide enough to hold bits up to
                `shift + width`.

        Returns:
            Array of matching dtype and shape with each value masked and shifted into position.
        """
        return cast(Types.Array[D], (arr & self.max_val) if self.shift == 0 else ((arr & self.max_val) << self.shift))

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        r"""Return this descriptor on class access or the extracted unsigned integer on instance access."""
        if instance is None:
            return self
        return (int(instance) >> self.shift) & self.max_val

    def __set__(self, instance: Any, value: Any) -> None:
        r"""Reject attribute assignment because `BitField` descriptors are read-only."""
        raise AttributeError("BitField descriptor is read-only")

    def __delete__(self, instance: Any) -> None:
        r"""Reject attribute deletion because `BitField` descriptors are read-only."""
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
    r"""Immutable, zero-overhead `int` base class for bit-packed primitives (`Node`, `Edge`, `CigarStep`).

    Inherits from Python's built-in `int` so instances store directly in [NumPy](https://numpy.org/)
    integer arrays and cross the [Rust](https://www.rust-lang.org/) C ABI without marshaling while
    exposing typed [`BitField`][baclib.bitfield.BitField] descriptors. `_BitPackedMeta` injects
    `__slots__ = ()` on every subclass, avoiding per-instance `__dict__` overhead. Subclass
    creation (`__init_subclass__`) verifies that all declared bitfields fit within `total_bits`
    (32 by default) and do not overlap, then inherits any non-overlapping parent bitfields.

    Examples:
        Pack and introspect fields on a 32-bit `BitPacked` subclass:

        ```python
        from baclib.bitfield import BitField, BitPacked


        class OrientedUnitig(BitPacked, total_bits=32):
            strand = BitField(shift=0, width=1)
            unitig_id = BitField(shift=1, width=31)


        u = OrientedUnitig(OrientedUnitig.pack(unitig_id=42, strand=1))
        assert u.unitig_id == 42 and u.strand == 1
        assert OrientedUnitig.get_field("UNITIG_ID").width == 31
        ```
    """

    __slots__ = ()
    _fields: ClassVar[dict[str, BitField]] = {}
    _total_bits: ClassVar[int] = 32

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot assign to {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot delete {name!r}")

    def __init_subclass__(cls, total_bits: int | None = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        resolved_bits = total_bits if total_bits is not None else getattr(cls, "_total_bits", 32)
        cls._total_bits = resolved_bits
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

    @classmethod
    def get_field(cls, field_name: str) -> BitField:
        r"""Look up a registered [`BitField`][baclib.bitfield.BitField] descriptor by case-insensitive name.

        Args:
            field_name: Name of a bitfield declared on `cls` or inherited from a parent `BitPacked`
                class (matched case-insensitively).

        Returns:
            Matching [`BitField`][baclib.bitfield.BitField] descriptor.

        Raises:
            AttributeError: If `cls` has no registered bitfield named `field_name`.
        """
        if (bf := cls._fields.get(field_name.upper())) is None:
            raise AttributeError(f"{cls.__name__} has no BitField named '{field_name}'.")
        return bf

    @classmethod
    def pack(cls, **kwargs: int) -> int:
        r"""Pack validated keyword field values into a composite integer word.

        Each keyword argument is matched case-insensitively against registered
        [`BitField`][baclib.bitfield.BitField] descriptors, range-checked via
        [`BitField.pack`][baclib.bitfield.BitField.pack], and combined with bitwise OR.

        Args:
            **kwargs: Mapping from bitfield names to non-negative values within each field's bit
                width. Omitted fields default to 0.

        Returns:
            Composite unsigned integer word encoding all provided bitfields.

        Raises:
            AttributeError: If any keyword name does not match a registered bitfield on `cls`.
            ValueError: If any field value falls outside $[0, 2^{\text{width}} - 1]$.
        """
        val = 0
        for name, field_val in kwargs.items():
            val |= cls.get_field(name).pack(field_val)
        return val
