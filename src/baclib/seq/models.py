r"""Structure-of-Arrays biological sequence, read, and feature containers (`Seqs`, `Reads`, `Features`, `Qualifiers`)."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib._native.loader import Native
from baclib._native.seq import NativeSeq
from baclib.hashing import BytesIndex
from baclib.interval import Interval, Intervals, Strand
from baclib.seq.alphabet import Alphabet, AlphabetSniffer, GeneticCode
from baclib.struct import Column, RaggedBatch, View
from baclib.suffix import SuffixArray
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class Seq[B: Seqs[Any] = Any](View[B]):
    r"""A simple, immutable cursor for a single biological sequence."""

    __slots__ = ()
    _batch: B
    id: Column[bytes] = Column("ids", bytes)

    @staticmethod
    def _coerce_u8(data: Types.UInt8Array | bytes) -> Types.UInt8Array:
        if isinstance(data, (bytes, bytearray, memoryview)):
            return np.frombuffer(data, dtype=np.uint8).copy() if len(data) > 0 else np.empty(0, dtype=np.uint8)
        return np.asarray(data, dtype=np.uint8)

    @staticmethod
    def _single_id_array(raw: bytes) -> Types.BytesArray:
        raw_b = bytes(raw)
        return np.array([raw_b], dtype=f"|S{max(len(raw_b), 1)}")

    def __init__(self, id: bytes, seq: Types.UInt8Array | bytes) -> None:
        seq_arr = self._coerce_u8(seq)
        self._bind_batch(
            Seqs(
                ids=self._single_id_array(id),
                seqs=seq_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(seq_arr)], dtype=np.int32),
            ),
            0,
        )

    @property
    def seq(self) -> Types.UInt8Array:
        r"""Zero-copy 1D `uint8` sequence byte array view."""
        off = int(self._batch.offsets[self._index])
        return self._batch.seqs[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the length of the sequence in bytes.

        Returns:
            int: Sequence length in bytes.
        """
        return int(self._batch.lengths[self._index])

    @overload
    def __getitem__(self, item: int) -> int: ...

    @overload
    def __getitem__(self, item: slice) -> Types.UInt8Array: ...

    def __getitem__(self, item: int | slice) -> int | Types.UInt8Array:
        r"""Access sequence bytes by integer index or slice.

        Args:
            item (int | slice): Integer index or slice.

        Returns:
            int | Types.UInt8Array: Sub-sequence view or single byte character (`int`).
        """
        if isinstance(item, int):
            return int(self.seq[item])
        return self.seq[item]


class Seqs[T: Seq[Any] = Seq](RaggedBatch[T]):
    r"""A high-performance SoA container for biological sequences.

    Stores multiple sequences in a flat, contiguous memory layout using a 1D NumPy array
    of unsigned 8-bit integers (`np.uint8`). Individual sequences are accessed via parallel arrays
    of offsets and lengths.

    Attributes:
        ids (Types.BytesArray): 1D byte string array of identifiers for each sequence.
        seqs (Types.UInt8Array): Single flat 1D array containing all sequence byte data concatenated.
        offsets (Types.Int32Array): 1D array of start indices in `seqs`.
        lengths (Types.Int32Array): 1D array of sequence lengths.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("seqs",)
    UPPER_TABLE: ClassVar[bytes] = bytes.maketrans(b"abcdefghijklmnopqrstuvwxyz", b"ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    WHITESPACE: ClassVar[bytes] = b"\r\n\t "

    ids: Types.BytesArray
    seqs: Types.UInt8Array  # concatenated sequences
    offsets: Types.Int32Array  # start index per sequence
    lengths: Types.Int32Array  # length per sequence
    _lookup_cache: BytesIndex | None = field(default=None, init=False, repr=False, compare=False, hash=False)

    @classmethod
    def normalize_seq_bytes(cls, raw: bytes, *, uppercase: bool = True) -> bytes:
        r"""Strip ASCII whitespace (`\r\n\t `) and optionally normalize ASCII letters to uppercase."""
        return raw.translate(cls.UPPER_TABLE if uppercase else None, cls.WHITESPACE)

    @classmethod
    def from_parts(
        cls,
        ids: Sequence[bytes] | Types.BytesArray,
        seq_parts: Sequence[bytes],
        *,
        normalize: bool = False,
        uppercase: bool = True,
    ) -> Self:
        r"""Pack aligned sequence `ids` and `seq_parts` byte buffers into a contiguous `Seqs` SoA batch."""
        if (n := len(seq_parts)) == 0:
            return cls.empty()
        parts = [cls.normalize_seq_bytes(s, uppercase=uppercase) for s in seq_parts] if normalize else seq_parts
        ids_arr = ids if isinstance(ids, np.ndarray) and ids.dtype.kind in ("S", "a") else np.array(ids, dtype="S")
        lengths = np.fromiter((len(s) for s in parts), dtype=np.int32, count=n)
        offsets = cls.lengths_to_offsets(lengths)
        joined_buf = bytearray().join(parts)
        seqs = np.frombuffer(joined_buf, dtype=np.uint8) if len(joined_buf) > 0 else np.empty(0, dtype=np.uint8)
        return cls(ids=ids_arr, seqs=seqs, offsets=offsets, lengths=lengths)

    def gc_contents(self) -> Types.Float32Array:
        r"""Compute per-sequence fractional `G + C` content over `{A, C, G, T, U}` bases (`0.5` if empty)."""
        return NativeSeq.seqs_gc_contents(self)

    def deduplicate(
        self,
        *,
        base: Seqs[Any] | None = None,
        uppercase: bool = False,
    ) -> tuple[Seqs[Any], Types.UInt32Array, Types.UInt32Array]:
        r"""Exact byte-verified 64-bit hash deduplication returning `(unique_seqs, inverse_ids, counts)`.

        When `base` is provided (`U_base = len(base)`), indices `0 .. U_base - 1` remain 100% immutable
        (preserving `base`'s exact sequence order, bytes, and `base.ids`), and newly discovered sequences
        are appended at `U_base .. U_total - 1`. `counts` counts occurrences strictly in `self`
        (`counts.sum() == len(self)`, with `0` for `base` sequences absent from `self`).
        """
        n_base = 0 if base is None else len(base)
        if len(self) == 0 and n_base == 0:
            return Seqs.empty(), Types.EMPTY_U32, Types.EMPTY_U32
        u_seqs, u_offs, u_lens, new_idx, inv_ids, counts = NativeSeq.seqs_deduplicate(self, base, bool(uppercase))
        if base is None or n_base == 0:
            u_ids = self.ids[new_idx] if len(new_idx) > 0 else Types.EMPTY_BYTES
        elif len(new_idx) == 0:
            u_ids = base.ids
        else:
            u_ids = np.concatenate([base.ids, self.ids[new_idx]])
        return Seqs(ids=u_ids, seqs=u_seqs, offsets=u_offs, lengths=u_lens), inv_ids, counts

    def infer_alphabet(self, *, sniffer: AlphabetSniffer | None = None) -> Alphabet:
        r"""Infer `Alphabet.DNA`, `Alphabet.RNA`, or `Alphabet.AMINO` across active sequence bytes."""
        s, e = self.active_bounds
        engine = AlphabetSniffer.DEFAULT if sniffer is None else sniffer
        return engine.sniff(self.seqs[s:e])

    @overload
    def index(self, key_or_keys: bytes | np.bytes_) -> int: ...

    @overload
    def index(self, key_or_keys: Types.BytesArray | Iterable[bytes]) -> Types.Int32Array: ...

    def index(
        self,
        key_or_keys: bytes | np.bytes_ | Types.BytesArray | Iterable[bytes],
    ) -> int | Types.Int32Array:
        r"""Resolve byte identifier(s) to 0-based integer index or `Types.Int32Array` of indices.

        Builds and caches an $O(1)$ hash map on first lookup (preserving first-occurrence index for duplicate IDs).

        Args:
            key_or_keys (bytes | np.bytes_ | Types.BytesArray | Iterable[bytes]): Single sequence ID
                or array/iterable of IDs.

        Returns:
            int | Types.Int32Array: Integer index for scalar queries or 1D `int32` array of indices for batch queries.

        Raises:
            KeyError: If any requested sequence identifier is not found.
        """
        if (cache := self._lookup_cache) is None:
            cache = BytesIndex.build(self.ids)
            object.__setattr__(self, "_lookup_cache", cache)

        resolved = cache.resolve_batch(key_or_keys, label="Sequence identifier")
        if isinstance(key_or_keys, (bytes, np.bytes_)):
            return int(resolved[0])
        return resolved

    @overload
    def __getitem__(self, item: int | np.integer[Any] | bytes | np.bytes_) -> T: ...

    @overload
    def __getitem__(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self: ...

    @overload
    def __getitem__(
        self,
        item: int | np.integer[Any] | slice | np.ndarray[Any, Any] | list[Any] | bytes | np.bytes_,
    ) -> T | Self: ...

    def __getitem__(
        self,
        item: int | np.integer[Any] | slice | np.ndarray[Any, Any] | list[Any] | bytes | np.bytes_,
    ) -> T | Self:
        r"""Access sequences by index, slice, boolean mask, or byte identifier(s)."""
        if isinstance(item, (bytes, np.bytes_)):
            return self._get_view(self.index(item))
        if (isinstance(item, np.ndarray) and item.dtype.kind in ("S", "a")) or (
            isinstance(item, list) and len(item) > 0 and isinstance(item[0], (bytes, np.bytes_))
        ):
            return self._get_slice(self.index(item))
        return super().__getitem__(item)

    def extract(
        self,
        indices: Types.Int32Array,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        strands: Types.Int8Array,
        new_ids: tuple[bytes, ...] | Types.BytesArray | list[bytes] | None = None,
        *,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> Seqs[Any]:
        r"""Vectorized sub-sequence extraction and reverse-complementation across the batch via Rust SIMD."""
        if len(indices) == 0:
            return Seqs.empty()
        if not alphabet.supports_canonical:
            raise ValueError(f"Alphabet {alphabet!r} does not define a nucleotide complement table.")
        if new_ids is None:
            new_ids_arr = Native.format_prefixed_ids(b"seq_", len(indices), pad_width=5, start=1)
        elif isinstance(new_ids, np.ndarray) and new_ids.dtype.kind in ("S", "a"):
            new_ids_arr = new_ids
        else:
            new_ids_arr = np.array(new_ids, dtype="S")

        out_seqs, offsets, lengths = NativeSeq.seqs_extract(
            self, indices, starts, ends, strands, alphabet.complement_lut
        )
        return Seqs(new_ids_arr, out_seqs, offsets, lengths)

    def reverse_complement(self, alphabet: Alphabet = Alphabet.DNA) -> Seqs[Any]:
        r"""Return a new `Seqs` container with every sequence reverse-complemented under `alphabet`."""
        if (n := len(self)) == 0:
            return Seqs.empty()
        if not alphabet.supports_canonical:
            raise ValueError(f"Alphabet {alphabet!r} does not define a nucleotide complement table.")
        out_seqs, offsets, lengths = NativeSeq.seqs_extract(
            self,
            np.arange(n, dtype=np.int32),
            np.zeros(n, dtype=np.int32),
            self.lengths,
            np.full(n, Strand.REVERSE, dtype=np.int8),
            alphabet.complement_lut,
        )
        return Seqs(self.ids, out_seqs, offsets, lengths)

    def canonicalize_circular(self, *, k: int = 21, alphabet: Alphabet = Alphabet.DNA) -> Seqs[Any]:
        r"""Rotate and strand-normalize circular sequences to minimize canonical SplitMix64 `k`-mer hash."""
        if len(self) == 0:
            return Seqs.empty()
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if not alphabet.supports_canonical:
            raise ValueError(f"Alphabet {alphabet!r} does not define a nucleotide complement table.")
        out_offsets = self.lengths_to_offsets(self.lengths)
        out_seqs = NativeSeq.seqs_canonicalize_circular(
            self, alphabet.complement_lut, alphabet.kmer_lut, int(k), out_offsets
        )
        return Seqs(self.ids, out_seqs, out_offsets, self.lengths.copy())

    def translate(
        self,
        code: GeneticCode = GeneticCode.BACTERIAL,
        frames: Types.Int8Array | None = None,
        to_stop: bool = False,
    ) -> Seqs[Seq[Any]]:
        r"""Vectorized translation of nucleotide sequences into protein sequences.

        Translates sequences according to the provided [`GeneticCode`][baclib.seq.alphabet.GeneticCode]
        (defaults to NCBI Translation Table 11: `GeneticCode.BACTERIAL`).

        Args:
            code (GeneticCode): Genetic code translation table to use. Defaults to `GeneticCode.BACTERIAL`.
            frames (Types.Int8Array | None): Reading frame offsets (0, 1, or 2) per sequence.
                Defaults to frame 0 for all.
            to_stop (bool): If True, truncates translation at the first stop codon (*). Defaults to False.

        Returns:
            Seqs: New collection containing translated protein sequences.
        """
        if len(self) == 0:
            return Seqs.empty()
        out_seqs, offsets, lengths = code.translate(
            self.seqs, self.offsets, self.lengths, frames=frames, to_stop=to_stop
        )
        return Seqs(self.ids, out_seqs, offsets, lengths)

    def project_alphabet(self, target_alphabet: Alphabet) -> Seqs[Any]:
        r"""Map sequence bytes onto canonical primary symbols of `target_alphabet` (e.g. `Alphabet.MURPHY`)."""
        if len(self) == 0:
            return Seqs.empty()
        s, e = self.active_bounds
        norm_offs = self.lengths_to_offsets(self.lengths)
        if s >= e:
            return Seqs(self.ids, np.empty(0, dtype=np.uint8), norm_offs, self.lengths.copy())
        byte_lut = target_alphabet.build_lut(
            target_alphabet.symbols,
            default=np.uint8(target_alphabet.wildcard_byte),
        )
        mapped = np.ascontiguousarray(byte_lut[self.seqs[s:e]], dtype=np.uint8)
        return Seqs(self.ids, mapped, norm_offs, self.lengths.copy())

    def suffix_array(
        self,
        *,
        alphabet: Alphabet | None = Alphabet.DNA,
        mask_wildcards: bool = True,
        uppercase: bool = True,
        both_strands: bool = False,
    ) -> SuffixArray:
        r"""Build a Generalized Enhanced Suffix Array ([`SuffixArray`][baclib.suffix.SuffixArray]) over this sequence batch."""
        if both_strands and (alphabet is None or not alphabet.supports_canonical):
            raise ValueError(f"both_strands=True requires a complement-capable alphabet, got {alphabet}.")
        char_lut: Types.UInt8Array | None = None
        if alphabet is not None and mask_wildcards:
            char_lut = alphabet.build_lut(alphabet.symbols, default=np.uint8(0), wildcard_value=np.uint8(0))
        elif uppercase:
            lut = np.arange(256, dtype=np.uint8)
            lut[ord("a") : ord("z") + 1] -= np.uint8(32)
            char_lut = lut
        comp_lut = alphabet.complement_lut if (alphabet is not None and alphabet.supports_canonical) else None
        return SuffixArray.from_u8(
            self,
            zero_is_stopper=bool(mask_wildcards),
            both_strands=both_strands,
            char_lut=char_lut,
            complement_lut=comp_lut,
        )

    @classmethod
    def random(
        cls,
        alphabet: Alphabet = Alphabet.DNA,
        n_seqs: int = 10,
        length: int | tuple[int, int] = (50, 250),
        rng: np.random.Generator | int | None = None,
    ) -> Self:
        r"""Generate a batch of random sequences sampled uniformly from an [`Alphabet`][baclib.seq.alphabet.Alphabet].

        Args:
            alphabet (Alphabet): Alphabet whose primary symbols are sampled uniformly. Defaults to `Alphabet.DNA`.
            n_seqs (int): Number of sequences to generate (`n_seqs >= 0`). Defaults to `10`.
            length (int | tuple[int, int]): Either a fixed integer sequence length or an inclusive
                `(min_len, max_len)` 2-tuple sampled uniformly per sequence. Defaults to `(50, 250)`.
            rng (np.random.Generator | int | None): Optional random generator, integer seed, or `None`
                passed to `np.random.default_rng`.

        Returns:
            Self: A newly generated [`Seqs`][baclib.seq.models.Seqs] container.
        """
        if n_seqs < 0:
            raise ValueError(f"n_seqs must be >= 0; got {n_seqs}.")
        if n_seqs == 0:
            return cls.empty()

        gen = np.random.default_rng(rng)
        if isinstance(length, (int, np.integer)):
            if int(length) < 0:
                raise ValueError(f"length must be >= 0; got {length}.")
            lengths = np.full(n_seqs, int(length), dtype=np.int32)
        else:
            min_len, max_len = int(length[0]), int(length[1])
            if min_len < 0 or max_len < min_len:
                raise ValueError(f"Invalid length range ({min_len}, {max_len}); require 0 <= min_len <= max_len.")
            lengths = gen.integers(min_len, max_len + 1, size=n_seqs, dtype=np.int32)

        offsets = cls.lengths_to_offsets(lengths)
        total_len = int(offsets[-1] + lengths[-1])
        seqs = alphabet.symbols[gen.integers(0, len(alphabet.symbols), size=total_len)]
        ids = Native.format_prefixed_ids(b"", n_seqs, pad_width=0, start=0)
        return cls(ids, seqs, offsets, lengths)


class Read(Seq["Reads"]):
    r"""Immutable zero-copy cursor for a single sequencing read with aligned numeric Phred quality scores."""

    __slots__ = ()

    def __init__(self, id: bytes, seq: Types.UInt8Array | bytes, qual: Types.UInt8Array | bytes) -> None:
        seq_arr = self._coerce_u8(seq)
        qual_arr = self._coerce_u8(qual)
        if len(seq_arr) != len(qual_arr):
            raise ValueError(f"Read seq length ({len(seq_arr)}) must match qual length ({len(qual_arr)}).")
        self._bind_batch(
            Reads(
                ids=self._single_id_array(id),
                seqs=seq_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(seq_arr)], dtype=np.int32),
                quals=qual_arr,
            ),
            0,
        )

    @property
    def qual(self) -> Types.UInt8Array:
        r"""Zero-copy 1D `uint8` numeric Phred quality array view (`0..93`)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.quals[off : off + int(self._batch.lengths[self._index])]


class Reads(Seqs[Read]):
    r"""Ragged Structure-of-Arrays (SoA) container for quality-scored sequencing reads.

    Subclasses [`Seqs`][baclib.seq.models.Seqs] with a base-aligned `quals: Types.UInt8Array`
    buffer storing numeric Phred quality scores (`0..93`), preserving full compatibility with
    every k-mer seeder, sketcher, Bloom filter, aligner, and De Bruijn graph builder.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("seqs", "quals")
    _view_type: ClassVar[type[Any] | None] = Read
    PHRED_ERR_LUT: ClassVar[Types.Float64Array] = Types._locked(10.0 ** (-np.arange(256, dtype=np.float64) / 10.0))

    quals: Types.UInt8Array = field(default_factory=lambda: np.empty(0, dtype=np.uint8))

    def __post_init__(self) -> None:
        if len(self.quals) != len(self.seqs):
            raise ValueError(f"Reads.quals length ({len(self.quals)}) must match seqs length ({len(self.seqs)}).")

    @classmethod
    def from_seqs(cls, seqs: Seqs, *, default_qual: int = 40) -> Self:
        r"""Promote a [`Seqs`][baclib.seq.models.Seqs] batch to `Reads` with uniform Phred score `default_qual`."""
        if isinstance(seqs, cls):
            return seqs
        q_val = np.uint8(min(max(int(default_qual), 0), 93))
        s, e = seqs.active_bounds
        if s == 0 and e == len(seqs.seqs):
            return cls(
                ids=seqs.ids,
                seqs=seqs.seqs,
                offsets=seqs.offsets,
                lengths=seqs.lengths,
                quals=np.full(len(seqs.seqs), q_val, dtype=np.uint8),
            )
        re_offs = cls.lengths_to_offsets(seqs.lengths)
        return cls(
            ids=seqs.ids,
            seqs=seqs.seqs[s:e],
            offsets=re_offs,
            lengths=seqs.lengths,
            quals=np.full(e - s, q_val, dtype=np.uint8),
        )

    @classmethod
    def from_parts(
        cls,
        ids: Sequence[bytes] | Types.BytesArray,
        seq_parts: Sequence[bytes],
        qual_parts: Sequence[bytes | Types.UInt8Array] | None = None,
        *,
        normalize: bool = False,
        uppercase: bool = True,
        phred_offset: int = 0,
        default_qual: int = 40,
    ) -> Self:
        r"""Pack aligned `ids`, `seq_parts`, and `qual_parts` into a contiguous `Reads` batch."""
        base = Seqs.from_parts(ids, seq_parts, normalize=normalize, uppercase=uppercase)
        if qual_parts is None:
            return cls.from_seqs(base, default_qual=default_qual)
        if len(qual_parts) != len(seq_parts):
            raise ValueError(f"qual_parts length ({len(qual_parts)}) must match seq_parts length ({len(seq_parts)}).")
        if len(base) == 0:
            return cls.empty()
        q_chunks = [
            (
                Seqs.normalize_seq_bytes(bytes(q), uppercase=False)
                if (normalize and isinstance(q, (bytes, bytearray)))
                else (q if isinstance(q, (bytes, bytearray, memoryview)) else np.asarray(q, dtype=np.uint8).tobytes())
            )
            for q in qual_parts
        ]
        raw_q = np.frombuffer(bytearray().join(q_chunks), dtype=np.uint8)
        if len(raw_q) != len(base.seqs):
            raise ValueError(f"Concatenated qual length ({len(raw_q)}) must match seq length ({len(base.seqs)}).")
        quals = (
            np.clip(raw_q.astype(np.int16) - np.int16(phred_offset), 0, 93).astype(np.uint8)
            if phred_offset != 0
            else raw_q.copy()
        )
        return cls(ids=base.ids, seqs=base.seqs, offsets=base.offsets, lengths=base.lengths, quals=quals)

    def extract(
        self,
        indices: Types.Int32Array,
        starts: Types.Int32Array,
        ends: Types.Int32Array,
        strands: Types.Int8Array,
        new_ids: tuple[bytes, ...] | Types.BytesArray | list[bytes] | None = None,
        *,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> Reads:
        base = super().extract(indices, starts, ends, strands, new_ids=new_ids, alphabet=alphabet)
        if len(base) == 0:
            return self.empty()
        out_q = NativeSeq.reads_extract_quals(
            self.quals, self.offsets, self.lengths, indices, starts, ends, strands, base.offsets, base.lengths
        )
        return Reads(ids=base.ids, seqs=base.seqs, offsets=base.offsets, lengths=base.lengths, quals=out_q)

    def reverse_complement(self, alphabet: Alphabet = Alphabet.DNA) -> Reads:
        if (n := len(self)) == 0:
            return self.empty()
        base = super().reverse_complement(alphabet=alphabet)
        out_q = NativeSeq.reads_extract_quals(
            self.quals,
            self.offsets,
            self.lengths,
            np.arange(n, dtype=np.int32),
            np.zeros(n, dtype=np.int32),
            self.lengths,
            np.full(n, Strand.REVERSE, dtype=np.int8),
            base.offsets,
            base.lengths,
        )
        return Reads(ids=base.ids, seqs=base.seqs, offsets=base.offsets, lengths=base.lengths, quals=out_q)

    @property
    def mean_quals(self) -> Types.Float32Array:
        r"""Vectorized per-read arithmetic mean Phred quality score (`float32`)."""
        return NativeSeq.reads_qc_stats(
            self.quals, self.offsets, self.lengths, self.PHRED_ERR_LUT, want_means=True, want_ees=False
        )[0]

    @property
    def expected_errors(self) -> Types.Float32Array:
        r"""Vectorized per-read expected error count $\sum_j 10^{-Q_j / 10}$ (`float32`)."""
        return NativeSeq.reads_qc_stats(
            self.quals, self.offsets, self.lengths, self.PHRED_ERR_LUT, want_means=False, want_ees=True
        )[1]

    def filter_by_qual(
        self,
        *,
        min_mean_qual: float = 0.0,
        max_expected_errors: float | None = None,
        min_length: int = 1,
    ) -> Self:
        r"""Filter reads by minimum length, minimum mean Phred quality, and/or maximum expected errors."""
        if len(self) == 0:
            return self
        keep = self.lengths >= int(min_length)
        if min_mean_qual > 0.0 or max_expected_errors is not None:
            means, ees = NativeSeq.reads_qc_stats(
                self.quals,
                self.offsets,
                self.lengths,
                self.PHRED_ERR_LUT,
                want_means=(min_mean_qual > 0.0),
                want_ees=(max_expected_errors is not None),
            )
            if min_mean_qual > 0.0:
                keep &= means >= np.float32(min_mean_qual)
            if max_expected_errors is not None:
                keep &= ees <= np.float32(max_expected_errors)
        return self if bool(np.all(keep)) else self._get_slice(keep)


class FeatureKey(IntEnum):
    r"""Standardized INSDC / GFF3 biological feature key ontology."""

    UNKNOWN = 0
    CDS = 1
    GENE = 2
    TRNA = 3
    RRNA = 4
    TMRNA = 5
    NCRNA = 6
    MISC_RNA = 7
    REGULATORY = 8
    REPEAT_REGION = 9
    MOBILE_ELEMENT = 10
    IS_ELEMENT = 11
    MISC_FEATURE = 12
    SOURCE = 13
    REGION = 14
    BIOSYNTHETIC_GENE_CLUSTER = 15


class Qualifier(View):
    r"""Immutable scalar cursor of a single `(key, value)` feature qualifier."""

    __slots__ = ()
    _batch: Qualifiers
    key: Column[bytes] = Column("keys", bytes)

    def __init__(self, key: bytes, value: Types.UInt8Array | bytes) -> None:
        val_arr = Seq._coerce_u8(value)
        self._bind_batch(
            Qualifiers(
                keys=Seq._single_id_array(key),
                values=val_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(val_arr)], dtype=np.int32),
            ),
            0,
        )

    @property
    def value(self) -> Types.UInt8Array:
        r"""Zero-copy 1D `uint8` qualifier value slice."""
        s = int(self._batch.offsets[self._index])
        return self._batch.values[s : s + int(self._batch.lengths[self._index])]


class Qualifiers(RaggedBatch[Qualifier]):
    r"""Ragged Structure-of-Arrays (SoA) batch of `(key, value)` feature qualifiers.

    Stores qualifier `keys` as a 1D byte-string array and variable-length `values` in a flat,
    contiguous `uint8` byte buffer indexed by `offsets` and `lengths`, avoiding `|S{max}` memory
    inflation when long qualifiers (such as `/translation` or `/note`) are present.

    Attributes:
        keys (Types.BytesArray): 1D byte-string array of qualifier tag names.
        values (Types.UInt8Array): Flat concatenated `uint8` buffer of qualifier value bytes.
        offsets (Types.Int32Array): 1D array of 0-based start offsets into `values`.
        lengths (Types.Int32Array): 1D array of byte lengths in `values` per qualifier.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("values",)

    keys: Types.BytesArray
    values: Types.UInt8Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    def _value_at(self, idx: int) -> bytes:
        r"""Extract the raw `bytes` value for qualifier at 0-based index `idx`."""
        off = int(self.offsets[idx])
        return bytes(self.values.data[off : off + int(self.lengths[idx])])

    def get(self, key: bytes, default: bytes | None = None) -> bytes | None:
        r"""Return the first qualifier value matching `key`, or `default` if not present.

        Args:
            key (bytes): Qualifier tag name to look up.
            default (bytes | None): Fallback value if `key` is absent. Defaults to `None`.

        Returns:
            bytes | None: Matching qualifier byte string or `default`.
        """
        if len(self.keys) == 0 or len(matches := np.nonzero(self.keys == key)[0]) == 0:
            return default
        return self._value_at(int(matches[0]))

    def get_all(self, key: bytes) -> list[bytes]:
        r"""Return all qualifier values matching `key` in order of appearance.

        Args:
            key (bytes): Qualifier tag name to look up.

        Returns:
            list[bytes]: List of matching qualifier values (empty list if none match).
        """
        if len(self.keys) == 0:
            return []
        return [self._value_at(int(i)) for i in np.nonzero(self.keys == key)[0]]

    def __contains__(self, item: object) -> bool:
        r"""Check whether a qualifier tag `key` (`bytes`) or [`Qualifier`][baclib.seq.models.Qualifier] is present."""
        match item:
            case bytes() | np.bytes_():
                return len(self.keys) > 0 and bool(np.any(self.keys == item))
            case Qualifier():
                return any(q == item for q in self)
            case _:
                return False

    @overload
    def __getitem__(self, item: int | np.integer[Any] | bytes) -> Qualifier: ...

    @overload
    def __getitem__(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self: ...

    @overload
    def __getitem__(
        self,
        item: int | np.integer[Any] | bytes | slice | np.ndarray[Any, Any] | list[Any],
    ) -> Qualifier | Self: ...

    def __getitem__(
        self,
        item: int | np.integer[Any] | bytes | slice | np.ndarray[Any, Any] | list[Any],
    ) -> Qualifier | Self:
        r"""Access a [`Qualifier`][baclib.seq.models.Qualifier] by integer index or key, or sliced `Qualifiers`."""
        if isinstance(item, (bytes, np.bytes_)):
            if len(self.keys) > 0 and len(matches := np.nonzero(self.keys == item)[0]) > 0:
                return self._get_view(int(matches[0]))
            raise KeyError(item)
        return super().__getitem__(item)

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[bytes, bytes | Iterable[bytes]] | list[tuple[bytes, bytes]] | tuple[tuple[bytes, bytes], ...],
    ) -> Self:
        r"""Construct `Qualifiers` from a dict/mapping (supporting multi-valued iterables) or `(key, value)` pairs.

        Args:
            mapping: Mapping of `key -> value | Iterable[value]` or sequence of `(key, value)` pairs.

        Returns:
            Self: Packed `Qualifiers` container.
        """
        pairs = (
            [
                (bytes(k), bytes(sub_v))
                for k, v in mapping.items()
                for sub_v in ((v,) if isinstance(v, (bytes, np.bytes_)) else v)
            ]
            if isinstance(mapping, Mapping)
            else [(bytes(k), bytes(v)) for k, v in mapping]
        )
        if not pairs:
            return cls.empty()
        keys = np.array([k for k, _ in pairs], dtype="S")
        lengths = np.fromiter((len(v) for _, v in pairs), dtype=np.int32, count=len(pairs))
        offsets = cls.lengths_to_offsets(lengths)
        joined = b"".join(v for _, v in pairs)
        values = np.frombuffer(joined, dtype=np.uint8).copy() if joined else np.empty(0, dtype=np.uint8)
        return cls(keys=keys, values=values, offsets=offsets, lengths=lengths)


class Feature(View):
    r"""Immutable scalar cursor of a single annotated genomic feature."""

    __slots__ = ()
    _batch: Features
    key: Column[FeatureKey] = Column("keys", lambda v: FeatureKey(int(v)))
    interval: Column[Interval] = Column("intervals")

    def __init__(
        self,
        key: FeatureKey | int,
        interval: Interval,
        qualifiers: Qualifiers | None = None,
    ) -> None:
        quals = Qualifiers.empty() if qualifiers is None else qualifiers
        self._bind_batch(
            Features(
                keys=np.array([int(FeatureKey(int(key)))], dtype=np.uint8),
                intervals=interval.to_batch(),
                qualifiers=quals,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(quals)], dtype=np.int32),
            ),
            0,
        )

    @property
    def qualifiers(self) -> Qualifiers:
        r"""Ragged batch of `(key, value)` qualifiers attached to this feature."""
        off = int(self._batch.offsets[self._index])
        return self._batch.qualifiers[off : off + int(self._batch.lengths[self._index])]


class Features(RaggedBatch[Feature]):
    r"""Ragged Structure-of-Arrays (SoA) container of annotated genomic features.

    Pairs per-feature `keys` (`Types.UInt8Array`) and 1-to-1 nested `intervals`
    ([`Intervals`][baclib.interval.Intervals]) with a concatenated ragged
    [`Qualifiers`][baclib.seq.models.Qualifiers] container indexed by `offsets` and `lengths`.

    Attributes:
        keys (Types.UInt8Array): 1D `uint8` array of [`FeatureKey`][baclib.seq.models.FeatureKey] enum codes.
        intervals (Intervals): 1-to-1 SoA container of feature intervals (`starts`, `ends`, `strands`).
        qualifiers (Qualifiers): Concatenated [`Qualifiers`][baclib.seq.models.Qualifiers] across all features.
        offsets (Types.Int32Array): 1D array of start indices into `qualifiers` per feature.
        lengths (Types.Int32Array): 1D array of qualifier counts per feature.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("qualifiers",)
    FEATURE_KEY_TYPES: ClassVar[dict[FeatureKey, bytes]] = {
        FeatureKey.UNKNOWN: b"unknown",
        FeatureKey.CDS: b"CDS",
        FeatureKey.GENE: b"gene",
        FeatureKey.TRNA: b"tRNA",
        FeatureKey.RRNA: b"rRNA",
        FeatureKey.TMRNA: b"tmRNA",
        FeatureKey.NCRNA: b"ncRNA",
        FeatureKey.MISC_RNA: b"misc_RNA",
        FeatureKey.REGULATORY: b"regulatory",
        FeatureKey.REPEAT_REGION: b"repeat_region",
        FeatureKey.MOBILE_ELEMENT: b"mobile_element",
        FeatureKey.IS_ELEMENT: b"IS_element",
        FeatureKey.MISC_FEATURE: b"misc_feature",
        FeatureKey.SOURCE: b"source",
        FeatureKey.REGION: b"region",
        FeatureKey.BIOSYNTHETIC_GENE_CLUSTER: b"biosynthetic_gene_cluster",
    }
    TYPE_TO_FEATURE_KEY: ClassVar[dict[bytes, FeatureKey]] = {
        **{v.upper(): k for k, v in FEATURE_KEY_TYPES.items() if k is not FeatureKey.UNKNOWN},
        **{k.name.encode("ascii"): k for k in FeatureKey},
    }

    keys: Types.UInt8Array
    intervals: Intervals
    qualifiers: Qualifiers
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @classmethod
    def _from_unpacked(cls, unpacked: tuple[Any, ...]) -> Self:
        r"""Construct a `Features` batch from a `NativeIO` 23-tuple unpacked annotation buffer."""
        (
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            n_features,
            feat_keys,
            starts,
            ends,
            strands,
            fq_offsets,
            fq_lengths,
            n_quals,
            max_qkey,
            qual_keys,
            qual_values,
            qv_offsets,
            qv_lengths,
        ) = unpacked
        if n_features == 0:
            return cls.empty()
        quals = (
            Qualifiers.empty()
            if n_quals == 0
            else Qualifiers(
                keys=qual_keys.view(f"|S{max_qkey}"),
                values=qual_values,
                offsets=qv_offsets,
                lengths=qv_lengths,
            )
        )
        return cls(
            keys=feat_keys,
            intervals=Intervals(starts=starts, ends=ends, strands=strands),
            qualifiers=quals,
            offsets=fq_offsets,
            lengths=fq_lengths,
        )

    def filter_by_key(self, *keys: FeatureKey | int) -> Self:
        r"""Return a subset of features matching one or more [`FeatureKey`][baclib.seq.models.FeatureKey] values.

        Args:
            *keys (FeatureKey | int): Feature key(s) to retain.

        Returns:
            Self: Filtered `Features` container.
        """
        if len(self) == 0 or not keys:
            return self.empty()
        codes = np.array([int(FeatureKey(int(k))) for k in keys], dtype=np.uint8)
        if len(codes) == 1:
            mask: Types.BoolArray = self.keys == codes[0]
        else:
            mask = np.isin(self.keys, codes)
        return self._get_slice(mask)
