r"""Interned byte-string reference catalogs with $O(1)$ hash lookup and symbolic integer indices.

Bacterial genomics pipelines repeatedly resolve symbolic identifiers, contig accessions
(`NC_000913.3`), conserved locus symbols (`dnaA`, `recA`, `cirA`, `wzy`), KEGG `KO` numbers,
genetic code tables, and chemical/enzyme registries, into dense 0-based integer indices suitable
for NumPy vectorization and Rust SIMD kernels. Comparing Python `str` keys inside inner loops
causes severe cache misses and GIL contention.

This module provides a three-part catalog pattern built atop [`Batch`][baclib.struct.Batch] and
[`BytesIndex`][baclib.hashing.BytesIndex]:

- [`Records`][baclib.catalog.Records]: An immutable Structure-of-Arrays (SoA) dictionary storing a
  contiguous fixed-width `names: BytesArray` column alongside typed attribute columns, with a
  lazily compiled Rust FNV-1a open-addressed hash table ([`name_index`][baclib.catalog.Records.name_index])
  for $O(1)$ expected-time scalar and parallel batch key resolution.
- [`RecordIndex`][baclib.catalog.RecordIndex]: A 0-based contiguous `IntEnum` (`0..N-1`) attached
  as `cls.Index` on singleton reference catalogs so symbolic names act directly as integers in
  NumPy indexing, bitfields, and C-ABI calls with zero string parsing.
- [`Record`][baclib.catalog.Record]: A lightweight zero-copy [`View`][baclib.struct.View] cursor
  exposing `.name` and `.index` for individual entries.

Examples:
    Define a validated singleton reference catalog for bacterial marker loci and query by
    `RecordIndex`, `bytes` identifier, or vectorized name list:

    ```python
    import numpy as np
    from baclib.catalog import Record, RecordIndex, Records
    from baclib.struct import Column
    from baclib.types import Types


    class MarkerGene(Record["MarkerCatalog"]):
        __slots__ = ()
        length_bp: Column[int] = Column("lengths_bp", int)


    class MarkerCatalog(Records[MarkerGene]):
        lengths_bp: Types.Int32Array

        class Index(RecordIndex):
            DNAA = 0
            RECA = 1
            CIRA = 2

        @classmethod
        def _compile(cls) -> "MarkerCatalog":
            return cls(
                names=np.array([b"dnaA", b"recA", b"cirA"], dtype="S4"),
                lengths_bp=np.array([1404, 1062, 1992], dtype=np.int32),
            )


    cat = MarkerCatalog.catalog()
    assert cat[MarkerCatalog.Index.DNAA].name == b"dnaA"
    assert cat[b"recA"].length_bp == 1062
    assert cat.index(b"cirA") == 2 and b"dnaA" in cat
    subset = cat[[b"cirA", b"dnaA"]]
    assert subset.lengths_bp.tolist() == [1992, 1404]
    ```
"""

from collections.abc import Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib.hashing import BytesIndex
from baclib.struct import Batch, Column, View
from baclib.types import Types


class RecordIndex(IntEnum):
    r"""Contiguous 0-based `IntEnum` handle (`0..N-1`) for a singleton [`Records`][baclib.catalog.Records] catalog.

    Subclasses are conventionally nested as `class Index(RecordIndex):` on a
    [`Records`][baclib.catalog.Records] subclass and validated by
    [`Records.catalog`][baclib.catalog.Records.catalog] to form an exact bijection with row indices
    `0..N-1`, enabling readable constants with raw `int` performance in NumPy and Rust kernels.
    """


class Record[B: Records[Any] = Any](View[B]):
    r"""Immutable zero-copy scalar cursor over a single entry in a [`Records`][baclib.catalog.Records] catalog.

    Cross-references its backing [`Records`][baclib.catalog.Records] batch without copying data and
    exposes the record's byte-string identifier (`name`) and 0-based row position (`index`).

    Attributes:
        name: Byte-string identifier backed by `Records.names[i]`.
    """

    __slots__ = ()
    name: Column[bytes] = Column("names")

    def __init__(self, name: bytes) -> None:
        self._bind_row(names=name)

    @property
    def index(self) -> int:
        r"""0-based integer position of this record within its backing `Records` catalog."""
        return self._index


class Records[T: Record = Record](Batch[T]):
    r"""Immutable Structure-of-Arrays (SoA) catalog of [`Record`][baclib.catalog.Record] entries with $O(1)$ hash lookup.

    Extends [`Batch`][baclib.struct.Batch] with a required fixed-width `names: BytesArray` column
    and a lazily compiled Rust [`BytesIndex`][baclib.hashing.BytesIndex] providing $O(1)$
    expected-time single-key and parallel multi-key byte-string resolution. Singleton reference
    catalogs (such as genetic codes or ontology tables) override `_compile()` and retrieve a
    cached, validated instance via [`catalog`][baclib.catalog.Records.catalog].

    Attributes:
        names: 1D fixed-width `BytesArray` of unique non-empty ASCII/UTF-8 byte identifiers.

    Examples:
        Build an ad-hoc contig identifier catalog and resolve byte keys in $O(1)$ time:

        ```python
        import numpy as np
        from baclib.catalog import Record, Records


        class Contigs(Records[Record["Contigs"]]):
            pass


        contigs = Contigs(names=np.array([b"NC_000913.3", b"pK12_1"], dtype="S11"))
        assert contigs.index(b"pK12_1") == 1
        assert contigs[b"NC_000913.3"].index == 0
        assert b"NC_000913.3" in contigs and b"unknown" not in contigs
        ```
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
        r"""Build, validate, and cache the singleton catalog instance for `cls`.

        Calls `cls._compile()` once per class, verifies that every entry in `names` is non-empty,
        and, when `cls.Index` is a [`RecordIndex`][baclib.catalog.RecordIndex] subclass, verifies
        that enum members are contiguous `0..len(container)-1`. Subsequent calls return the cached
        immutable instance in $O(1)$ time.

        Returns:
            Cached, read-only singleton catalog instance of type `cls`.

        Raises:
            NotImplementedError: If `cls` does not implement `_compile()`.
            ValueError: If `cls.Index` members are non-contiguous, mismatch the compiled catalog
                length, or if any entry in `names` is blank.
        """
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
        r"""Return the lazily compiled $O(1)$ [`BytesIndex`][baclib.hashing.BytesIndex] over `self.names`.

        Compiled on first access in $O(N)$ time with ASCII whitespace trimming and empty-key
        skipping, then cached on the catalog instance for all subsequent lookups.

        Returns:
            Immutable Rust-backed [`BytesIndex`][baclib.hashing.BytesIndex] mapping byte names in
            `self.names` to 0-based row indices.
        """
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
        r"""Resolve a `bytes` record name or integer/`RecordIndex` handle to a normalized 0-based index.

        Runs in $O(1)$ expected time for byte keys via [`name_index`][baclib.catalog.Records.name_index]
        and $O(1)$ worst-case time for integer indices (supporting negative Python indexing).

        Args:
            key: Record identifier as `bytes` / `np.bytes_` or an integer / `RecordIndex` position.

        Returns:
            Normalized 0-based integer index in `[0, len(self))`.

        Raises:
            KeyError: If `key` is a byte string absent from `self.names`.
            IndexError: If `key` is an integer outside `[-len(self), len(self))`.
        """
        if isinstance(key, (bytes, np.bytes_)):
            return self._resolve_key(key)
        return self._resolve_index(key)

    def __contains__(self, key: object) -> bool:
        r"""Check whether a byte name, `Record` cursor, or `RecordIndex` belongs to this catalog.

        Args:
            key: Candidate `bytes`/`np.bytes_` name, [`Record`][baclib.catalog.Record] view, or
                [`RecordIndex`][baclib.catalog.RecordIndex] member.

        Returns:
            `True` if `key` is present and valid for this catalog, otherwise `False`.
        """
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
        r"""Look up a single [`Record`][baclib.catalog.Record] view or slice a sub-catalog by index, mask, or byte names.

        Supports:
        - Scalar `int` / `RecordIndex` $\to$ zero-copy `Record` cursor in $O(1)$.
        - Scalar `bytes` / `np.bytes_` $\to$ zero-copy `Record` cursor via $O(1)$ hash lookup.
        - `slice`, boolean mask, integer array/sequence $\to$ sliced `Records` batch.
        - `BytesArray` or `Sequence[bytes]` $\to$ parallel Rust batch lookup via
          [`BytesIndex.resolve_batch`][baclib.hashing.BytesIndex.resolve_batch] returning a
          reordered/subset `Records` batch.

        Args:
            item: Integer or `RecordIndex`, byte identifier, `slice`, boolean mask, integer
                sequence/array, or sequence/`BytesArray` of byte identifiers.

        Returns:
            Single [`Record`][baclib.catalog.Record] view cursor for scalar keys, or a new
            `Records` sub-batch for slices, masks, and batch lookups.

        Raises:
            KeyError: If any byte name is absent from this catalog.
            IndexError: If an integer index is out of bounds.
            TypeError: If `item` is an unsupported index type (such as `str`).

        Examples:
            Retrieve individual entries and ordered subsets by byte names:

            ```python
            import numpy as np
            from baclib.catalog import Record, Records


            class Loci(Records[Record["Loci"]]):
                pass


            loci = Loci(names=np.array([b"dnaA", b"recA", b"wzy"], dtype="S4"))
            assert loci[0].name == b"dnaA"
            assert loci[b"wzy"].index == 2
            sub = loci[[b"wzy", b"dnaA"]]
            assert [r.name for r in sub] == [b"wzy", b"dnaA"]
            ```
        """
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
