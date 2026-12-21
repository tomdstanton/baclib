r"""Structure-of-Arrays biological sequence, quality-scored read, and genomic feature containers.

Storing millions of bacterial contigs, sequencing reads, or GenBank/GFF3 feature annotations as
individual Python objects fragments heap memory and forces pointer-chasing across CPU cache lines.
This module packs variable-length payloads into flat, contiguous `uint8` ragged tapes indexed by
parallel `int32` `offsets` and `lengths` arrays ([`RaggedBatch`][baclib.struct.RaggedBatch]),
passing zero-copy C-ABI views directly into Rust SIMD and Rayon worker kernels.

In microbial genomics, these containers represent linear draft contigs, circular chromosomes and
plasmids (e.g., `NC_000913.3` / `GCF_000005845.2`), quality-scored short and long reads, and
annotated prokaryotic features (`CDS`, `tRNA`, `rRNA`, `IS_element`, `biosynthetic_gene_cluster`):

- **Coordinates & circularity**: Intervals use 0-based half-open `[start, end)` coordinates with
  `Strand.FORWARD` (`+1`) or `Strand.REVERSE` (`-1`). When `end > len(parent)`, [`Seqs.extract`][baclib.seq.models.Seqs.extract]
  wraps seamlessly modulo sequence length across the circular origin of replication (`oriC`).
- **Circular canonicalization**: [`Seqs.canonicalize_circular`][baclib.seq.models.Seqs.canonicalize_circular]
  rotates and strand-orients circular plasmids or chromosomes to a unique SplitMix64 $k$-mer
  breakpoint so differently linearized assemblies of the same replicon become byte-identical.
- **GC composition & Phred error statistics**: Per-sequence fractional GC is
  $\mathrm{GC} = \frac{N_G + N_C}{N_A + N_C + N_G + N_{T/U}}$ (defaulting to `0.5` when empty).
  [`Reads`][baclib.seq.models.Reads] stores numeric Phred scores $Q_j = -10 \log_{10} P_{\mathrm{err}, j} \in [0, 93]$
  and computes per-read expected error counts $E = \sum_{j=0}^{L-1} 10^{-Q_j / 10}$ in $O(L)$ via a
  locked 256-entry `float64` LUT (`Reads.PHRED_ERR_LUT`).

Examples:
    Build bacterial contigs and quality-scored reads, compute GC content, SIMD reverse complements,
    and Phred expected-error filtering:

    ```python
    import numpy as np
    from baclib.seq.models import Reads, Seqs

    contigs = Seqs.from_parts([b"NC_000913.3", b"plasmid_1"], [b"ATGCGCTAA", b"GGGGCCCC"])
    assert np.allclose(contigs.gc_contents(), [4 / 9, 1.0], atol=1e-6)
    assert bytes(contigs.reverse_complement()[0].seq) == b"TTAGCGCAT"

    reads = Reads.from_parts(
        [b"r1", b"r2"],
        [b"ACGTACGT", b"ACGTACGT"],
        [b"IIIIIIII", b"########"],  # Phred+33: Q=40 vs Q=2
        phred_offset=33,
    )
    assert reads.expected_errors[0] < 0.01 and reads.expected_errors[1] > 4.0
    passed = reads.filter_by_qual(min_mean_qual=20.0, max_expected_errors=0.5)
    assert len(passed) == 1 and bytes(passed[0].id) == b"r1"
    ```
"""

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
from baclib.struct import Column, Padded, RaggedBatch, View
from baclib.suffix import SuffixArray
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class Seq[B: Seqs[Any] = Any](View[B]):
    r"""Immutable zero-copy cursor over a single biological sequence in a [`Seqs`][baclib.seq.models.Seqs] batch.

    Exposes the record's byte identifier (`id`) and a zero-copy `uint8` byte slice (`seq`) backed
    directly by its parent [`Seqs`][baclib.seq.models.Seqs] ragged tape.
    """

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
        r"""Return the length of this sequence in bytes."""
        return int(self._batch.lengths[self._index])

    @overload
    def __getitem__(self, item: int) -> int: ...

    @overload
    def __getitem__(self, item: slice) -> Types.UInt8Array: ...

    def __getitem__(self, item: int | slice) -> int | Types.UInt8Array:
        r"""Access a single ASCII byte (`int`) or zero-copy sub-sequence slice (`uint8` array).

        Args:
            item: Integer position index or slice along this sequence.

        Returns:
            ASCII byte integer when `item` is an `int`, or a zero-copy 1D `uint8` sub-sequence view
            when `item` is a `slice`.
        """
        if isinstance(item, int):
            return int(self.seq[item])
        return self.seq[item]


class Seqs[T: Seq[Any] = Seq](RaggedBatch[T]):
    r"""Ragged Structure-of-Arrays (SoA) batch container for biological nucleotide or protein sequences.

    Concatenates all sequence ASCII bytes into a single contiguous 1D `uint8` tape (`seqs`) indexed
    by parallel `int32` `offsets` and `lengths`, enabling zero-copy C-ABI transfer into Rust SIMD
    and Rayon multi-threaded kernels for reverse complementation, GC content, exact deduplication,
    6-frame translation, circular replicon canonicalization, and suffix-array indexing.

    Attributes:
        ids: 1D fixed-width byte-string array of sequence identifiers (e.g., contig or locus names).
        seqs: Flat contiguous 1D `uint8` buffer storing all concatenated ASCII sequence bytes.
        offsets: 1D `int32` array of 0-based start offsets into `seqs` for each sequence.
        lengths: 1D `int32` array of byte lengths for each sequence.

    Examples:
        Construct a batch of bacterial contigs, look up by byte identifier, and deduplicate:

        ```python
        from baclib.seq.models import Seqs

        batch = Seqs.from_parts([b"c1", b"c2", b"c3"], [b"ATGCGT", b"ATGCGT", b"CCGGTA"])
        assert batch.index(b"c3") == 2
        assert bytes(batch[b"c1"].seq) == b"ATGCGT"
        uniq, inv, counts = batch.deduplicate()
        assert len(uniq) == 2 and list(counts) == [2, 1] and inv[0] == inv[1]
        ```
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
        r"""Strip ASCII whitespace (`\r\n\t `) and optionally fold ASCII letters to uppercase.

        Args:
            raw: Raw sequence byte string potentially containing line breaks or lowercase bases.
            uppercase: If `True`, map lowercase ASCII `a..z` to uppercase `A..Z`. Defaults to `True`.

        Returns:
            Normalized `bytes` sequence buffer without ASCII whitespace.
        """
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
        r"""Pack aligned sequence `ids` and `seq_parts` byte buffers into a contiguous `Seqs` batch.

        Args:
            ids: Sequence of byte identifiers or 1D `BytesArray` aligned 1-to-1 with `seq_parts`.
            seq_parts: Sequence of raw `bytes` sequence payloads to concatenate into the ragged tape.
            normalize: If `True`, strip ASCII whitespace via [`normalize_seq_bytes`][baclib.seq.models.Seqs.normalize_seq_bytes].
                Defaults to `False`.
            uppercase: When `normalize=True`, fold lowercase letters to uppercase. Defaults to `True`.

        Returns:
            Newly allocated [`Seqs`][baclib.seq.models.Seqs] SoA batch (or `cls.empty()` if `seq_parts` is empty).
        """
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
        r"""Compute per-sequence fractional GC content in parallel via Rust SIMD.

        Evaluates case-insensitively over unambiguous canonical nucleotide bases:

        $$
        \mathrm{GC}_i = \frac{N_G + N_C}{N_A + N_C + N_G + N_T + N_U}
        $$

        returning `0.5` for sequences containing zero unambiguous nucleotide bases. Runs in
        $O(\sum_i L_i / P)$ time across $P$ Rayon worker threads.

        Returns:
            1D `float32` array of length `len(self)` with per-sequence GC fractions in `[0.0, 1.0]`.
        """
        return NativeSeq.seqs_gc_contents(self)

    def deduplicate(
        self,
        *,
        base: Seqs[Any] | None = None,
        uppercase: bool = False,
    ) -> tuple[Seqs[Any], Types.UInt32Array, Types.UInt32Array]:
        r"""Deduplicate sequences via exact byte-verified 64-bit hashing in $O(\sum_i L_i)$ expected time.

        Useful for collapsing redundant bacterial alleles, CDS catalogs, or amplicon sequences into a
        non-redundant dictionary while retaining deterministic integer back-references. When `base`
        is supplied (`U_base = len(base)`), indices `0 .. U_base - 1` remain strictly immutable
        (preserving `base`'s order, bytes, and `base.ids`), and newly observed unique sequences from
        `self` are appended at `U_base .. U_total - 1`.

        Args:
            base: Optional immutable catalog [`Seqs`][baclib.seq.models.Seqs] whose records are seeded
                first at fixed indices `0 .. len(base) - 1`. Defaults to `None`.
            uppercase: If `True`, fold ASCII lowercase letters to uppercase during hashing and byte
                equality verification. Defaults to `False`.

        Returns:
            Three-tuple `(unique_seqs, inverse_ids, counts)` where `unique_seqs` is the non-redundant
            [`Seqs`][baclib.seq.models.Seqs] catalog, `inverse_ids` (`uint32`, length `len(self)`)
            maps each input row to its index in `unique_seqs`, and `counts` (`uint32`, length
            `len(unique_seqs)`) counts occurrences strictly in `self` (`counts.sum() == len(self)`,
            with `0` for `base` entries absent from `self`).

        Examples:
            Extend an existing bacterial allele catalog without mutating previously assigned IDs:

            ```python
            from baclib.seq.models import Seqs

            catalog = Seqs.from_parts([b"a1", b"a2"], [b"ATGAAA", b"ATGCCC"])
            incoming = Seqs.from_parts([b"x1", b"x2", b"x3"], [b"ATGCCC", b"ATGGGG", b"ATGGGG"])
            merged, inv, counts = incoming.deduplicate(base=catalog)
            assert len(merged) == 3
            assert list(merged.ids) == [b"a1", b"a2", b"x2"]
            assert list(inv) == [1, 2, 2]
            assert list(counts) == [0, 1, 2]
            ```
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
        r"""Infer `Alphabet.DNA`, `Alphabet.RNA`, or `Alphabet.AMINO` from active sequence bytes.

        Args:
            sniffer: Optional configured [`AlphabetSniffer`][baclib.seq.alphabet.AlphabetSniffer].
                Defaults to `None` (uses `AlphabetSniffer.DEFAULT`).

        Returns:
            Inferred [`Alphabet`][baclib.seq.alphabet.Alphabet] singleton.
        """
        s, e = self.active_bounds
        engine = AlphabetSniffer.DEFAULT if sniffer is None else sniffer
        return engine(self.seqs[s:e])

    @overload
    def index(self, key_or_keys: bytes | np.bytes_) -> int: ...

    @overload
    def index(self, key_or_keys: Types.BytesArray | Iterable[bytes]) -> Types.Int32Array: ...

    def index(
        self,
        key_or_keys: bytes | np.bytes_ | Types.BytesArray | Iterable[bytes],
    ) -> int | Types.Int32Array:
        r"""Resolve byte identifier(s) to 0-based row indices via a lazily cached $O(1)$ hash map.

        Builds and caches a [`BytesIndex`][baclib.hashing.BytesIndex] on first lookup, preserving the
        first-occurrence index whenever duplicate identifiers exist.

        Args:
            key_or_keys: Single sequence byte identifier (`bytes` / `np.bytes_`), `BytesArray`, or
                iterable of byte identifiers.

        Returns:
            Scalar `int` index for a single identifier, or 1D `int32` array of indices for batch queries.

        Raises:
            KeyError: If any requested sequence identifier is absent from `self.ids`.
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
        r"""Retrieve a single [`Seq`][baclib.seq.models.Seq] cursor or sliced `Seqs` sub-batch.

        Args:
            item: Integer index or byte ID (returns a `Seq` view), or a slice, boolean mask,
                integer index array, or array/list of byte IDs (returns a sliced `Seqs` batch).

        Returns:
            Single sequence view cursor for scalar keys, or a zero-copy/sliced `Seqs` sub-batch.
        """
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
        r"""Extract oriented sub-sequences in parallel via Rust SIMD, including circular wrap-around.

        Slices 0-based half-open intervals `[starts[i], ends[i])` from `self[indices[i]]` in
        $O(\sum_i (e_i - s_i) / P)$ time across Rayon workers. Intervals with `strands[i] < 0`
        (`Strand.REVERSE`) are reverse-complemented in-place via SIMD LUT shuffles; intervals with
        `ends[i] > len(parent)` wrap seamlessly modulo `len(parent)` across circular replicon origins
        (`oriC`).

        Args:
            indices: 1D `int32` parent sequence indices into `self`.
            starts: 1D `int32` 0-based inclusive start coordinates.
            ends: 1D `int32` 0-based exclusive end coordinates (may exceed parent length on circular replicons).
            strands: 1D `int8` strand orientations (`>= 0` forward, `< 0` reverse-complement).
            new_ids: Optional byte identifiers for the extracted sub-sequences; auto-generated as
                `seq_00001`, `seq_00002`, ... when `None`.
            alphabet: Complement-capable [`Alphabet`][baclib.seq.alphabet.Alphabet] supplying
                `complement_lut`. Defaults to `Alphabet.DNA`.

        Returns:
            Newly allocated [`Seqs`][baclib.seq.models.Seqs] batch containing the extracted
            oriented sub-sequences.

        Raises:
            ValueError: If `alphabet` does not define a nucleotide complement table.

        Examples:
            Extract both a reverse-strand coding region and an origin-spanning circular locus:

            ```python
            import numpy as np
            from baclib.interval import Strand
            from baclib.seq.models import Seqs

            plasmid = Seqs.from_parts([b"p01"], [b"AAATTTGGGCCC"])  # 12 bp circular plasmid
            extracted = plasmid.extract(
                indices=np.array([0, 0], dtype=np.int32),
                starts=np.array([3, 9], dtype=np.int32),
                ends=np.array([9, 15], dtype=np.int32),  # [9, 15) wraps to [9, 12) + [0, 3)
                strands=np.array([Strand.REVERSE, Strand.FORWARD], dtype=np.int8),
                new_ids=[b"rev_gene", b"ori_gene"],
            )
            assert bytes(extracted[b"rev_gene"].seq) == b"CCCAAA"
            assert bytes(extracted[b"ori_gene"].seq) == b"CCCAAA"
            ```
        """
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
        r"""Return a new `Seqs` batch with every sequence reverse-complemented via Rust SIMD.

        Reverses each sequence and translates bases through `alphabet.complement_lut` in $O(\sum_i L_i / P)$
        time across Rayon workers while preserving `self.ids` and letter case.

        Args:
            alphabet: Complement-capable [`Alphabet`][baclib.seq.alphabet.Alphabet] (`Alphabet.DNA`
                or `Alphabet.RNA`). Defaults to `Alphabet.DNA`.

        Returns:
            New [`Seqs`][baclib.seq.models.Seqs] container with reverse-complemented sequences.

        Raises:
            ValueError: If `alphabet` does not define a nucleotide complement table.
        """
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
        r"""Rotate and strand-normalize circular replicons to a unique canonical SplitMix64 $k$-mer origin.

        Different assemblers linearize the same circular bacterial chromosome or plasmid at arbitrary
        breakpoints and on either strand. For each sequence of length $L$, this kernel scans all $2L$
        circular $k$-mers across both strands in $O(L)$ time, selects the unique rotation and strand
        orientation minimizing the SplitMix64 $k$-mer hash, and rotates the sequence so that breakpoint
        begins at index `0`. Two circularly equivalent assemblies therefore produce byte-identical
        outputs ready for exact deduplication or hashing.

        Args:
            k: Circular $k$-mer length (`>= 1`) used to identify the canonical origin. Defaults to `21`.
            alphabet: Complement-capable [`Alphabet`][baclib.seq.alphabet.Alphabet] used for
                reverse complementation and dense base encoding. Defaults to `Alphabet.DNA`.

        Returns:
            New [`Seqs`][baclib.seq.models.Seqs] batch of canonically rotated and strand-oriented
            circular sequences preserving `self.ids` and `self.lengths`.

        Raises:
            ValueError: If `k < 1` or `alphabet` does not support reverse complementation.

        Examples:
            Verify that a rotated plasmid and its reverse complement canonicalize identically:

            ```python
            from baclib.seq.models import Seqs

            p_a = b"ATGCTGACCGGTTAACGGATCGATGCTAGGCTA"
            p_rot = p_a[11:] + p_a[:11]
            batch = Seqs.from_parts([b"orig", b"rot"], [p_a, p_rot])
            rc = batch[[0]].reverse_complement()
            both = Seqs.concat((batch, rc))
            canon = both.canonicalize_circular(k=11)
            assert bytes(canon[0].seq) == bytes(canon[1].seq) == bytes(canon[2].seq)
            ```
        """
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
        r"""Translate nucleotide sequences into protein sequences in parallel via Rust SIMD.

        Uses the 125-entry codon lookup table on `code` (defaulting to NCBI Translation Table 11:
        `GeneticCode.BACTERIAL`) in $O(\sum_i L_i / P)$ time.

        Args:
            code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode] translation table. Defaults to
                `GeneticCode.BACTERIAL`.
            frames: Optional 1D `int8` reading-frame offsets (`0`, `1`, or `2`) per sequence.
                Defaults to `None` (frame `0` for all sequences).
            to_stop: If `True`, terminate translation before the first stop codon (`*`). Defaults to `False`.

        Returns:
            New [`Seqs`][baclib.seq.models.Seqs] container of translated amino-acid sequences aligned
            1-to-1 with `self.ids`.
        """
        if len(self) == 0:
            return Seqs.empty()
        out_seqs, offsets, lengths = NativeSeq.seqs_translate(
            self.seqs,
            self.offsets,
            self.lengths,
            frames,
            Alphabet.DNA.kmer_lut,
            code.codon_map,
            int(code.STOP_BYTE),
            bool(to_stop),
        )
        return Seqs(self.ids, out_seqs, offsets, lengths)

    def project_alphabet(self, target_alphabet: Alphabet) -> Seqs[Any]:
        r"""Project sequence bytes onto the primary symbols of `target_alphabet` via a 256-byte LUT.

        Maps every symbol (and alias) in `target_alphabet` to its canonical uppercase representative
        and replaces unmapped bytes with `target_alphabet.wildcard_byte` (`N` or `X`) in $O(\sum_i L_i)$
        time, for example compressing 20-letter bacterial proteomes onto `Alphabet.MURPHY` or
        `Alphabet.MMSEQS` reduced alphabets for sensitive distant-homology seeding.

        Args:
            target_alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet] defining the output
                symbol set and aliases.

        Returns:
            New [`Seqs`][baclib.seq.models.Seqs] container with compacted, projected ASCII bytes.
        """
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

    def tokenize(
        self,
        alphabet: Alphabet | None = None,
        *,
        max_len: int | None = None,
        pad_value: int | None = None,
    ) -> Padded:
        r"""Tokenize sequences into a dense 2D [`Padded`][baclib.struct.Padded] `uint8` matrix in Rust SIMD.

        Maps ASCII bytes through `alphabet.kmer_lut` (`0 .. len(alphabet) - 1` for canonical
        symbols, `len(alphabet)` for unknown/ambiguous residues) and right-pads or right-truncates
        to `max_len` with `pad_value` (defaulting to `len(alphabet) + 1`, e.g., `5` for DNA and
        `21` for amino acids) in a single fused Rayon + NEON/AVX2 pass.

        Args:
            alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet] (auto-inferred via
                [`infer_alphabet`][baclib.seq.models.Seqs.infer_alphabet] when `None`).
            max_len: Static target width `>= 0` (defaults to `max(self.lengths)`, or `0` when empty).
            pad_value: Byte token written in padded positions (`0..255`; defaults to
                `len(alphabet) + 1`).

        Returns:
            Immutable [`Padded`][baclib.struct.Padded] batch with `(len(self), width)` `uint8`
            tokens, boolean validity mask, and clipped `int32` lengths.

        Raises:
            ValueError: If `max_len < 0` or `pad_value` is outside `[0, 255]`.
        """
        alph = self.infer_alphabet() if alphabet is None else alphabet
        pad_u8 = (len(alph) + 1) if pad_value is None else int(pad_value)
        if not (0 <= pad_u8 <= 255):
            raise ValueError(f"pad_value must be in [0, 255], got {pad_value}.")
        if max_len is None:
            width = int(self.lengths.max()) if len(self) > 0 else 0
        else:
            width = int(max_len)
            if width < 0:
                raise ValueError(f"max_len must be >= 0, got {max_len}.")
        tokens, mask, clipped = Native.seqs_tokenize_2d(self, alph.kmer_lut, width, pad_u8)
        return Padded._from_native(values=tokens, mask=mask, lengths=clipped)

    def suffix_array(
        self,
        *,
        alphabet: Alphabet | None = Alphabet.DNA,
        mask_wildcards: bool = True,
        uppercase: bool = True,
        both_strands: bool = False,
    ) -> SuffixArray:
        r"""Build a Generalized Enhanced Suffix Array ([`SuffixArray`][baclib.suffix.SuffixArray]) over `self`.

        Constructs the induced-sorting suffix array and LCP array over the concatenated sequences in
        $O(\sum_i L_i)$ time, optionally indexing both forward and reverse-complement strands for
        exact maximal-exact-match (MEM) seeding across bacterial genomes.

        Args:
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] used for wildcard masking
                and complementation, or `None` for raw ASCII indexing. Defaults to `Alphabet.DNA`.
            mask_wildcards: If `True` and `alphabet` is provided, map non-alphabet/wildcard bytes to
                sentinel `0` stoppers so matches never span `N`/`X` gaps. Defaults to `True`.
            uppercase: If `True` (and `mask_wildcards=False` or `alphabet=None`), fold lowercase ASCII
                letters to uppercase before indexing. Defaults to `True`.
            both_strands: If `True`, index both forward and reverse-complement strands of every
                sequence. Defaults to `False`.

        Returns:
            Constructed [`SuffixArray`][baclib.suffix.SuffixArray] ready for exact pattern and MEM queries.

        Raises:
            ValueError: If `both_strands=True` is requested without a complement-capable `alphabet`.
        """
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
        r"""Generate a batch of uniformly sampled random sequences over `alphabet`.

        Args:
            alphabet: [`Alphabet`][baclib.seq.alphabet.Alphabet] whose primary symbols are sampled
                independently and uniformly. Defaults to `Alphabet.DNA`.
            n_seqs: Number of sequences to generate (`>= 0`). Defaults to `10`.
            length: Either a fixed non-negative integer length or an inclusive `(min_len, max_len)`
                2-tuple sampled uniformly per sequence. Defaults to `(50, 250)`.
            rng: Optional `np.random.Generator`, integer seed, or `None` passed to
                `np.random.default_rng`.

        Returns:
            Newly generated [`Seqs`][baclib.seq.models.Seqs] batch with IDs `b"0"`, `b"1"`, ...

        Raises:
            ValueError: If `n_seqs < 0`, `length < 0`, or `min_len > max_len`.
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
    r"""Immutable zero-copy cursor over a single quality-scored read in a [`Reads`][baclib.seq.models.Reads] batch.

    Extends [`Seq`][baclib.seq.models.Seq] with a base-aligned `qual` property backed directly by
    its parent `Reads.quals` numeric Phred tape.
    """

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
    r"""Ragged Structure-of-Arrays (SoA) batch of sequencing reads with numeric Phred quality scores.

    Subclasses [`Seqs`][baclib.seq.models.Seqs] with a base-aligned flat `quals` tape storing numeric
    Phred scores $Q_j \in [0, 93]$ (where $Q_j = -10 \log_{10} P_{\mathrm{err}, j}$), keeping full
    drop-in compatibility with every $k$-mer seeder, sketcher, Bloom filter, aligner, and De Bruijn
    graph builder while accelerating read-level QC filtering in Rust SIMD. Expected per-read error
    counts $E = \sum_{j=0}^{L-1} 10^{-Q_j / 10}$ are summed via the locked 256-entry `float64`
    class table `PHRED_ERR_LUT` without per-base exponentiation.

    Attributes:
        quals: Flat contiguous 1D `uint8` array of numeric Phred quality scores (`0..93`) aligned
            byte-for-byte with inherited `seqs` (`len(quals) == len(seqs)`).

    References:
        - Ewing, B., & Green, P. (1998). Base-calling of automated sequencer traces using Phred.
          II. Error probabilities. *Genome Research*, 8(3), 186–194.
        - Edgar, R. C., & Flyvbjerg, H. (2015). Error filtering, pair assembly and error correction
          for next-generation sequencing reads. *Bioinformatics*, 31(21), 3476–3482.

    Examples:
        Construct reads from FASTQ Phred+33 ASCII qualities, reverse-complement sequences and
        qualities jointly, and filter by expected error count:

        ```python
        import numpy as np
        from baclib.seq.models import Reads

        reads = Reads.from_parts(
            [b"read_hq", b"read_lq"],
            [b"ATGCGCTA", b"ATGCGCTA"],
            [b"IIIIIHHH", b"!!######"],
            phred_offset=33,
        )
        rc = reads.reverse_complement()
        assert bytes(rc[0].seq) == b"TAGCGCAT"
        assert np.array_equal(rc[0].qual, reads[0].qual[::-1])
        clean = reads.filter_by_qual(min_mean_qual=30.0, max_expected_errors=0.05)
        assert len(clean) == 1 and bytes(clean[0].id) == b"read_hq"
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("seqs", "quals")
    _view_type: ClassVar[type[Any] | None] = Read
    PHRED_ERR_LUT: ClassVar[Types.Float64Array] = Types._locked(10.0 ** (-np.arange(256, dtype=np.float64) / 10.0))

    quals: Types.UInt8Array = field(default_factory=lambda: np.empty(0, dtype=np.uint8))

    def __post_init__(self) -> None:
        r"""Validate that `self.quals` matches `self.seqs` in total length.

        Raises:
            ValueError: If `len(self.quals) != len(self.seqs)`.
        """
        if len(self.quals) != len(self.seqs):
            raise ValueError(f"Reads.quals length ({len(self.quals)}) must match seqs length ({len(self.seqs)}).")

    @classmethod
    def from_seqs(cls, seqs: Seqs, *, default_qual: int = 40) -> Self:
        r"""Promote a [`Seqs`][baclib.seq.models.Seqs] batch into `Reads` with uniform Phred quality.

        Args:
            seqs: Source [`Seqs`][baclib.seq.models.Seqs] batch (returned unchanged if already an
                instance of `cls`).
            default_qual: Uniform numeric Phred quality score clipped to `[0, 93]`. Defaults to `40`.

        Returns:
            [`Reads`][baclib.seq.models.Reads] batch with base-aligned constant quality scores.
        """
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
        r"""Pack aligned `ids`, `seq_parts`, and `qual_parts` into a contiguous `Reads` batch.

        Args:
            ids: Sequence of byte identifiers or 1D `BytesArray`.
            seq_parts: Sequence of raw `bytes` sequence payloads.
            qual_parts: Optional per-read quality buffers (`bytes` or `uint8` arrays). When `None`,
                promotes `seq_parts` using uniform `default_qual`.
            normalize: If `True`, strip ASCII whitespace from sequences and byte quality strings.
                Defaults to `False`.
            uppercase: When `normalize=True`, fold sequence bytes to uppercase. Defaults to `True`.
            phred_offset: ASCII offset subtracted from `qual_parts` and clamped to `[0, 93]`
                (use `33` for standard Sanger/Illumina 1.8+ FASTQ strings, or `0` for already numeric
                Phred arrays). Defaults to `0`.
            default_qual: Uniform numeric Phred score used only when `qual_parts is None`. Defaults to `40`.

        Returns:
            Newly packed [`Reads`][baclib.seq.models.Reads] container.

        Raises:
            ValueError: If `len(qual_parts) != len(seq_parts)` or total concatenated quality bytes
                do not match total sequence bytes.
        """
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
        r"""Extract oriented read sub-sequences together with their strand-aligned Phred qualities.

        Mirrors [`Seqs.extract`][baclib.seq.models.Seqs.extract] and reverses the corresponding
        per-base quality slices whenever `strands[i] < 0`.

        Args:
            indices: 1D `int32` parent read indices into `self`.
            starts: 1D `int32` 0-based inclusive start coordinates.
            ends: 1D `int32` 0-based exclusive end coordinates.
            strands: 1D `int8` strand orientations (`>= 0` forward, `< 0` reverse-complement).
            new_ids: Optional byte identifiers for the extracted reads.
            alphabet: Complement-capable [`Alphabet`][baclib.seq.alphabet.Alphabet]. Defaults to `Alphabet.DNA`.

        Returns:
            New [`Reads`][baclib.seq.models.Reads] batch with aligned sequences and Phred qualities.
        """
        base = super().extract(indices, starts, ends, strands, new_ids=new_ids, alphabet=alphabet)
        if len(base) == 0:
            return self.empty()
        out_q = NativeSeq.reads_extract_quals(
            self.quals, self.offsets, self.lengths, indices, starts, ends, strands, base.offsets, base.lengths
        )
        return Reads(ids=base.ids, seqs=base.seqs, offsets=base.offsets, lengths=base.lengths, quals=out_q)

    def reverse_complement(self, alphabet: Alphabet = Alphabet.DNA) -> Reads:
        r"""Return a new `Reads` batch with sequences reverse-complemented and quality arrays reversed.

        Args:
            alphabet: Complement-capable [`Alphabet`][baclib.seq.alphabet.Alphabet]. Defaults to `Alphabet.DNA`.

        Returns:
            New [`Reads`][baclib.seq.models.Reads] batch with base-aligned reversed Phred scores.
        """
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
        r"""Per-read arithmetic mean Phred quality score $\frac{1}{L_i}\sum_{j=0}^{L_i-1} Q_{i,j}$ (`float32`)."""
        return NativeSeq.reads_qc_stats(
            self.quals, self.offsets, self.lengths, self.PHRED_ERR_LUT, want_means=True, want_ees=False
        )[0]

    @property
    def expected_errors(self) -> Types.Float32Array:
        r"""Per-read expected base-call error count $E_i = \sum_{j=0}^{L_i-1} 10^{-Q_{i,j} / 10}$ (`float32`)."""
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
        r"""Filter reads by minimum length, mean Phred quality, and/or maximum expected error count.

        Evaluates only the requested quality statistics in a single parallel Rust SIMD pass over
        `self.quals` in $O(\sum_i L_i / P)$ time and returns `self` unchanged if all reads pass.

        Args:
            min_mean_qual: Minimum arithmetic mean Phred quality score required to retain a read.
                Defaults to `0.0` (disabled).
            max_expected_errors: Optional upper bound on per-read expected errors
                $\sum_j 10^{-Q_j / 10}$. Defaults to `None` (disabled).
            min_length: Minimum read length in nucleotides. Defaults to `1`.

        Returns:
            Filtered [`Reads`][baclib.seq.models.Reads] batch containing only passing reads.
        """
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
    r"""Standardized INSDC and GFF3 genomic feature type codes stored in [`Features.keys`][baclib.seq.models.Features].

    Covers canonical prokaryotic chromosomal and plasmid annotations including `CDS`, `GENE`,
    `TRNA`, `RRNA`, `TMRNA`, `NCRNA`, `REGULATORY`, `REPEAT_REGION`, `IS_ELEMENT`, `MOBILE_ELEMENT`,
    and `BIOSYNTHETIC_GENE_CLUSTER`.
    """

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
    r"""Immutable zero-copy cursor over a single `(key, value)` entry in a [`Qualifiers`][baclib.seq.models.Qualifiers] batch."""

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
    r"""Ragged Structure-of-Arrays (SoA) batch of `(key, value)` GenBank/GFF3 feature qualifiers.

    Stores qualifier tag names (`keys`) in a compact 1D byte-string array and variable-length
    values in a flat `uint8` tape indexed by `offsets` and `lengths`, avoiding `|S{max}` memory
    inflation when bacterial annotations include long `/translation` or `/note` values.

    Attributes:
        keys: 1D byte-string array of qualifier tag names (e.g., `b"locus_tag"`, `b"gene"`, `b"product"`).
        values: Flat concatenated 1D `uint8` buffer of raw ASCII qualifier value bytes.
        offsets: 1D `int32` array of 0-based start offsets into `values`.
        lengths: 1D `int32` array of byte lengths in `values` per qualifier.

    Examples:
        Pack multi-valued bacterial gene qualifiers and query by tag name:

        ```python
        from baclib.seq.models import Qualifiers

        quals = Qualifiers.from_mapping({
            b"locus_tag": b"b0001",
            b"gene": b"dnaA",
            b"db_xref": [b"EC:3.6.4.12", b"KEGG:K02313"],
        })
        assert quals.get(b"gene") == b"dnaA"
        assert quals.get_all(b"db_xref") == [b"EC:3.6.4.12", b"KEGG:K02313"]
        assert b"locus_tag" in quals
        ```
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
        r"""Return the first qualifier value matching `key`, or `default` if absent.

        Args:
            key: Qualifier tag name to look up.
            default: Fallback value returned when `key` is not present. Defaults to `None`.

        Returns:
            Matching qualifier byte string, or `default` if no entry matches `key`.
        """
        if len(self.keys) == 0 or len(matches := np.nonzero(self.keys == key)[0]) == 0:
            return default
        return self._value_at(int(matches[0]))

    def get_all(self, key: bytes) -> list[bytes]:
        r"""Return all qualifier values matching `key` in order of appearance.

        Args:
            key: Qualifier tag name to look up.

        Returns:
            List of matching qualifier byte strings (empty list if `key` is absent).
        """
        if len(self.keys) == 0:
            return []
        return [self._value_at(int(i)) for i in np.nonzero(self.keys == key)[0]]

    def __contains__(self, item: object) -> bool:
        r"""Return whether a tag `key` (`bytes`) or [`Qualifier`][baclib.seq.models.Qualifier] exists in `self`.

        Args:
            item: Qualifier tag byte string or [`Qualifier`][baclib.seq.models.Qualifier] cursor to test.

        Returns:
            `True` if a matching tag or qualifier entry is present, otherwise `False`.
        """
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
        r"""Access a [`Qualifier`][baclib.seq.models.Qualifier] by index or tag key, or slice the batch.

        Args:
            item: Integer row index or `bytes` tag name (returns the first matching `Qualifier`), or
                a slice, boolean mask, or integer index sequence (returns a sliced `Qualifiers` batch).

        Returns:
            Single [`Qualifier`][baclib.seq.models.Qualifier] cursor or sliced `Qualifiers` batch.

        Raises:
            KeyError: If a `bytes` tag key is not found in `self.keys`.
        """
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
        r"""Construct `Qualifiers` from a mapping (with optional multi-valued iterables) or `(key, value)` pairs.

        Args:
            mapping: Dictionary/mapping of `key -> value | Iterable[value]` or sequence of
                `(key, value)` byte pairs.

        Returns:
            Packed [`Qualifiers`][baclib.seq.models.Qualifiers] container.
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
    r"""Immutable zero-copy cursor over a single genomic annotation in a [`Features`][baclib.seq.models.Features] batch."""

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
    r"""Ragged Structure-of-Arrays (SoA) batch of annotated genomic features and their qualifiers.

    Pairs per-feature [`FeatureKey`][baclib.seq.models.FeatureKey] codes and 1-to-1 genomic
    [`Intervals`][baclib.interval.Intervals] with a concatenated ragged
    [`Qualifiers`][baclib.seq.models.Qualifiers] container indexed by `offsets` and `lengths`.

    Attributes:
        keys: 1D `uint8` array of [`FeatureKey`][baclib.seq.models.FeatureKey] enum codes.
        intervals: 1-to-1 [`Intervals`][baclib.interval.Intervals] batch (`starts`, `ends`, `strands`).
        qualifiers: Concatenated [`Qualifiers`][baclib.seq.models.Qualifiers] across all features.
        offsets: 1D `int32` start offsets into `qualifiers` per feature.
        lengths: 1D `int32` qualifier counts per feature.

    Examples:
        Construct a batch of prokaryotic `CDS` and `tRNA` features and filter by feature key:

        ```python
        from baclib.interval import Interval, Strand
        from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers

        f1 = Feature(FeatureKey.CDS, Interval(0, 900, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"dnaA"}))
        f2 = Feature(FeatureKey.TRNA, Interval(950, 1026, Strand.REVERSE), Qualifiers.from_mapping({b"product": b"tRNA-Ala"}))
        feats = Features.concat((f1.to_batch(), f2.to_batch()))
        cds_only = feats.filter_by_key(FeatureKey.CDS)
        assert len(cds_only) == 1 and cds_only[0].qualifiers.get(b"gene") == b"dnaA"
        ```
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
        r"""Return a subset of features matching one or more [`FeatureKey`][baclib.seq.models.FeatureKey] codes.

        Args:
            *keys: One or more [`FeatureKey`][baclib.seq.models.FeatureKey] enum members or integer
                codes to retain.

        Returns:
            Filtered [`Features`][baclib.seq.models.Features] container (or `self.empty()` if `keys`
            is empty or no records match).
        """
        if len(self) == 0 or not keys:
            return self.empty()
        codes = np.array([int(FeatureKey(int(k))) for k in keys], dtype=np.uint8)
        if len(codes) == 1:
            mask: Types.BoolArray = self.keys == codes[0]
        else:
            mask = np.isin(self.keys, codes)
        return self._get_slice(mask)
