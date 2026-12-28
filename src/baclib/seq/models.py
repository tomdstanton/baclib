r"""Structure-of-Arrays biological sequence and genomic feature containers.

Packs variable-length sequence and [GenBank](https://www.ncbi.nlm.nih.gov/genbank/)/[GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md)
annotation payloads into flat contiguous byte tapes indexed by parallel `offsets` and `lengths`
arrays ([`RaggedBatch`][baclib.struct.RaggedBatch]), passing zero-copy C-ABI views directly into
[Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)
and [Rayon](https://github.com/rayon-rs/rayon) worker kernels.

These containers represent linear draft contigs, circular chromosomes and plasmids (such as
NC_000913.3 / GCF_000005845.2), and annotated prokaryotic features (CDS, tRNA, rRNA, IS_element,
biosynthetic_gene_cluster):

- **Coordinates and circularity**: Intervals use 0-based half-open [start, end) coordinates with
  `Strand.FORWARD` (+1) or `Strand.REVERSE` (-1). When `end > len(parent)`,
  [`Seqs.extract`][baclib.seq.models.Seqs.extract] wraps modulo sequence length across the
  circular origin of replication (oriC).
- **Circular canonicalization**: [`Seqs.canonicalize_circular`][baclib.seq.models.Seqs.canonicalize_circular]
  rotates and strand-orients circular replicons to a unique SplitMix64
  [k-mer](https://en.wikipedia.org/wiki/K-mer) breakpoint so differently linearized assemblies of
  the same replicon become byte-identical.
- **GC composition and reads**: Per-sequence fractional GC is (G + C) / (A + C + G + T + U)
  (0.5 when empty). [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) quality-scored
  sequencing read containers live in [`baclib.seq.reads.models`][baclib.seq.reads.models.Reads].

Examples:
    Build bacterial contigs and quality-scored reads, compute GC content, SIMD reverse complements,
    and Phred expected-error filtering:

    ```python
    import numpy as np
    from baclib.seq.models import Seqs
    from baclib.seq.reads.models import Reads
    from baclib.seq.reads.qc import ReadTrimmer

    contigs = Seqs.from_parts([b"NC_000913.3", b"plasmid_1"], [b"ATGCGCTAA", b"GGGGCCCC"])
    assert np.allclose(contigs.gc_contents(), [4 / 9, 1.0], atol=1e-6)
    assert bytes(contigs.reverse_complement()[0].seq) == b"TTAGCGCAT"

    reads = Reads.from_parts(
        [b"r1", b"r2"],
        [b"ACGTACGT", b"ACGTACGT"],
        [b"IIIIIIII", b"########"],  # Phred+33: Q=40 vs Q=2
        phred_offset=33,
    )
    assert reads.expected_errors()[0] < 0.01 and reads.expected_errors()[1] > 4.0
    passed = ReadTrimmer(mode="none", min_mean_qual=20.0, max_expected_errors=0.5)(reads)
    assert len(passed) == 1 and bytes(passed[0].id) == b"r1"
    ```
"""

from collections.abc import Iterable, Mapping, Sequence
from enum import IntEnum
from typing import Any, ClassVar, Self, overload

import numpy as np

from baclib._native.loader import Native
from baclib._native.seq import NativeSeq
from baclib.arrow import Arrow
from baclib.hashing import KeyedBase
from baclib.interval import Interval, Intervals, LocusBase, Strand
from baclib.seq.alphabet import Alphabet, AlphabetSniffer, GeneticCode
from baclib.struct import Column, Padded, RaggedBatch, View
from baclib.suffix import SuffixArray
from baclib.types import Types


# Classes --------------------------------------------------------------------------------------------------------------
class Seq[B: Seqs[Any] = Any](View[B]):
    r"""Zero-copy cursor over a single biological sequence in a [`Seqs`][baclib.seq.models.Seqs] batch.

    Exposes the record identifier (`id`) and a zero-copy byte slice (`seq`) backed directly by its
    parent [`Seqs`][baclib.seq.models.Seqs] ragged tape.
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
        r"""Zero-copy sequence byte view."""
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
        r"""Access a single ASCII byte or a zero-copy sub-sequence slice.

        Args:
            item: Position index or slice along this sequence.

        Returns:
            ASCII byte integer for an integer index, or a zero-copy sub-sequence view for a slice.
        """
        if isinstance(item, int):
            return int(self.seq[item])
        return self.seq[item]


class Seqs[T: Seq[Any] = Seq](RaggedBatch[T], KeyedBase):
    r"""Ragged Structure-of-Arrays (SoA) batch container for biological nucleotide or protein sequences.

    Concatenates all sequence ASCII bytes into a single contiguous tape (`seqs`) indexed by
    `offsets` and `lengths`, passing zero-copy C-ABI views into [Rust](https://www.rust-lang.org/)
    [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) and
    [Rayon](https://github.com/rayon-rs/rayon) kernels for reverse complementation, GC content,
    deduplication, 6-frame translation, circular replicon canonicalization, and
    [suffix-array](https://en.wikipedia.org/wiki/Suffix_array) indexing.

    Attributes:
        ids: Fixed-width byte-string sequence identifiers (such as contig or locus names).
        seqs: Concatenated ASCII sequence bytes across all records.
        offsets: 0-based start offsets into `seqs` for each sequence.
        lengths: Byte lengths for each sequence.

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

    @classmethod
    def normalize_seq_bytes(cls, raw: bytes, *, uppercase: bool = True) -> bytes:
        r"""Strip ASCII whitespace (`b"\r\n\t "`) and optionally fold ASCII letters to uppercase.

        Args:
            raw: Raw sequence bytes potentially containing line breaks or lowercase letters.
            uppercase: If `True`, fold lowercase ASCII a-z to uppercase A-Z.

        Returns:
            Normalized sequence bytes without ASCII whitespace.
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
            ids: Byte identifiers aligned 1-to-1 with `seq_parts`.
            seq_parts: Sequence payloads to concatenate into the ragged tape.
            normalize: If `True`, strip ASCII whitespace via
                [`normalize_seq_bytes`][baclib.seq.models.Seqs.normalize_seq_bytes].
            uppercase: When `normalize=True`, fold lowercase letters to uppercase.

        Returns:
            Newly allocated [`Seqs`][baclib.seq.models.Seqs] batch (or `cls.empty()` if `seq_parts`
            is empty).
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
        r"""Compute per-sequence fractional GC content in parallel via [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data).

        Evaluates (G + C) / (A + C + G + T + U) case-insensitively over unambiguous nucleotide
        bases, returning 0.5 for sequences with zero unambiguous bases. Runs in $O(\sum_i L_i / P)$
        time across $P$ [Rayon](https://github.com/rayon-rs/rayon) worker threads.

        Returns:
            Per-sequence GC fractions of length `len(self)` in [0.0, 1.0].
        """
        return NativeSeq.seqs_gc_contents(self)

    def deduplicate(
        self,
        *,
        base: Seqs[Any] | None = None,
        uppercase: bool = False,
    ) -> tuple[Seqs[Any], Types.UInt32Array, Types.UInt32Array]:
        r"""Deduplicate sequences via exact byte-verified 64-bit hashing in $O(\sum_i L_i)$ expected time.

        Collapses redundant alleles, CDS catalogs, or amplicons into a non-redundant dictionary
        with deterministic integer back-references. When `base` is supplied, indices 0 through
        `len(base) - 1` stay immutable (preserving `base`'s order, bytes, and `base.ids`), and
        newly observed unique sequences from `self` are appended after them.

        Args:
            base: Immutable catalog [`Seqs`][baclib.seq.models.Seqs] whose records are seeded first
                at fixed indices 0 through `len(base) - 1`.
            uppercase: If `True`, fold ASCII lowercase letters to uppercase during hashing and byte
                equality verification.

        Returns:
            Three-tuple `(unique_seqs, inverse_ids, counts)` where `unique_seqs` is the
            non-redundant [`Seqs`][baclib.seq.models.Seqs] catalog, `inverse_ids` (length
            `len(self)`) maps each input row to its index in `unique_seqs`, and `counts` (length
            `len(unique_seqs)`) counts occurrences in `self` (`counts.sum() == len(self)`, with 0
            for `base` entries absent from `self`).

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
            sniffer: Configured [`AlphabetSniffer`][baclib.seq.alphabet.AlphabetSniffer] (`None`
                uses `AlphabetSniffer.DEFAULT`).

        Returns:
            Inferred [`Alphabet`][baclib.seq.alphabet.Alphabet] singleton.
        """
        s, e = self.active_bounds
        engine = AlphabetSniffer.DEFAULT if sniffer is None else sniffer
        return engine(self.seqs[s:e])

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
        r"""Extract oriented sub-sequences in parallel via [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data), including circular wrap-around.

        Slices 0-based half-open intervals [starts[i], ends[i]) from `self[indices[i]]` in
        $O(\sum_i (e_i - s_i) / P)$ time across [Rayon](https://github.com/rayon-rs/rayon) workers.
        Intervals with `strands[i] < 0` (`Strand.REVERSE`) are reverse-complemented via SIMD LUT
        shuffles; intervals with `ends[i] > len(parent)` wrap modulo `len(parent)` across circular
        replicon origins (oriC).

        Args:
            indices: 0-based parent sequence indices into `self`.
            starts: 0-based inclusive start coordinates.
            ends: 0-based exclusive end coordinates (may exceed parent length on circular
                replicons).
            strands: Strand orientations (non-negative for forward, negative for reverse
                complement).
            new_ids: Byte identifiers for the extracted sub-sequences (`None` generates
                `b"seq_00001"`, `b"seq_00002"`, ...).
            alphabet: Complement-capable [`Alphabet`][baclib.seq.alphabet.Alphabet] supplying
                `complement_lut`.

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
        r"""Return a new `Seqs` batch with every sequence reverse-complemented via [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data).

        Reverses each sequence and translates bases through `alphabet.complement_lut` in
        $O(\sum_i L_i / P)$ time across [Rayon](https://github.com/rayon-rs/rayon) workers while
        preserving `self.ids` and letter case.

        Args:
            alphabet: Complement-capable [`Alphabet`][baclib.seq.alphabet.Alphabet] (`Alphabet.DNA`
                or `Alphabet.RNA`).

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
        r"""Rotate and strand-normalize circular replicons to a unique canonical SplitMix64 [k-mer](https://en.wikipedia.org/wiki/K-mer) origin.

        For each sequence of length $L$, scans all $2L$ circular k-mers across both strands in
        $O(L)$ time, selects the rotation and strand minimizing the SplitMix64 k-mer hash, and
        rotates the sequence so that breakpoint begins at index 0. Circularly equivalent assemblies
        therefore produce byte-identical outputs for exact deduplication or hashing.

        Args:
            k: Circular k-mer length ($k \ge 1$) used to identify the canonical origin.
            alphabet: Complement-capable [`Alphabet`][baclib.seq.alphabet.Alphabet] used for
                reverse complementation and dense base encoding.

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
        code: GeneticCode | None = GeneticCode.BACTERIAL,
        *,
        frames: Types.Int8Array | None = None,
        to_stop: bool = False,
    ) -> Seqs[Seq[Any]]:
        r"""Translate nucleotide sequences into protein sequences in parallel via [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data).

        Uses the 125-entry codon lookup table on `code` (an
        [NCBI genetic code](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
        table) in $O(\sum_i L_i / P)$ time.

        Args:
            code: [`GeneticCode`][baclib.seq.alphabet.GeneticCode] translation table (`None` uses
                `GeneticCode.BACTERIAL`).
            frames: Per-sequence reading-frame offsets (0, 1, or 2; `None` uses frame 0 for all
                sequences).
            to_stop: If `True`, terminate translation before the first stop codon (*).

        Returns:
            New [`Seqs`][baclib.seq.models.Seqs] container of translated amino-acid sequences
            aligned 1-to-1 with `self.ids`.
        """
        if len(self) == 0:
            return Seqs.empty()
        eff_code = GeneticCode.BACTERIAL if code is None else code
        out_seqs, offsets, lengths = NativeSeq.seqs_translate(
            self.seqs,
            self.offsets,
            self.lengths,
            frames,
            Alphabet.DNA.kmer_lut,
            eff_code.codon_map,
            int(eff_code.STOP_BYTE),
            bool(to_stop),
        )
        return Seqs(self.ids, out_seqs, offsets, lengths)

    def project_alphabet(self, target_alphabet: Alphabet) -> Seqs[Any]:
        r"""Project sequence bytes onto the primary symbols of `target_alphabet` via a 256-byte [lookup table](https://en.wikipedia.org/wiki/Lookup_table).

        Maps every symbol and alias in `target_alphabet` to its canonical uppercase representative
        and replaces unmapped bytes with `target_alphabet.wildcard_byte` (N or X) in $O(\sum_i L_i)$
        time, for example compressing 20-letter proteomes onto `Alphabet.MURPHY` or
        `Alphabet.MMSEQS` for distant-homology seeding.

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
        r"""Tokenize sequences into a dense 2D [`Padded`][baclib.struct.Padded] matrix in [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data).

        Maps ASCII bytes through `alphabet.kmer_lut` ($0 \dots K - 1$ for canonical symbols, $K$
        for unknown or ambiguous residues) and right-pads or right-truncates to `max_len` with
        `pad_value` (using `len(alphabet) + 1`, such as 5 for DNA and 21 for amino acids, when
        `pad_value` is `None`) in a single fused [Rayon](https://github.com/rayon-rs/rayon) and
        SIMD pass.

        Args:
            alphabet: Target [`Alphabet`][baclib.seq.alphabet.Alphabet] (`None` infers via
                [`infer_alphabet`][baclib.seq.models.Seqs.infer_alphabet]).
            max_len: Non-negative static target width (`None` uses `max(self.lengths)`, or 0 when
                empty).
            pad_value: Byte token in [0, 255] written in padded positions (`None` uses
                `len(alphabet) + 1`).

        Returns:
            Immutable [`Padded`][baclib.struct.Padded] batch with `(len(self), width)` tokens,
            boolean validity mask, and clipped lengths.

        Raises:
            ValueError: If `max_len < 0` or `pad_value` is outside [0, 255].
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
        r"""Build a Generalized Enhanced [Suffix Array](https://en.wikipedia.org/wiki/Suffix_array) ([`SuffixArray`][baclib.suffix.SuffixArray]) over `self`.

        Constructs the induced-sorting suffix array and LCP array over the concatenated sequences
        in $O(\sum_i L_i)$ time, optionally indexing both forward and reverse-complement strands
        for maximal-exact-match (MEM) seeding.

        Args:
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] for wildcard masking
                and complementation, or `None` for raw ASCII indexing.
            mask_wildcards: If `True` and `alphabet` is provided, map non-alphabet and wildcard
                bytes to sentinel 0 stoppers so matches never span N or X gaps.
            uppercase: If `True` (and `mask_wildcards=False` or `alphabet=None`), fold lowercase
                ASCII letters to uppercase before indexing.
            both_strands: If `True`, index both forward and reverse-complement strands of every
                sequence.

        Returns:
            Constructed [`SuffixArray`][baclib.suffix.SuffixArray] ready for exact pattern and MEM
            queries.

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
        seed: int = 0,
    ) -> Self:
        r"""Generate a batch of uniformly sampled random sequences over `alphabet`.

        Args:
            alphabet: [`Alphabet`][baclib.seq.alphabet.Alphabet] whose primary symbols are sampled
                independently and uniformly.
            n_seqs: Number of sequences to generate (non-negative).
            length: Fixed non-negative length or inclusive `(min_len, max_len)` range sampled
                uniformly per sequence.
            seed: Integer random seed passed to `np.random.default_rng`.

        Returns:
            Newly generated [`Seqs`][baclib.seq.models.Seqs] batch with IDs `b"0"`, `b"1"`, ...

        Raises:
            ValueError: If `n_seqs < 0`, `length < 0`, or `min_len > max_len`.
        """
        if n_seqs < 0:
            raise ValueError(f"n_seqs must be >= 0; got {n_seqs}.")
        if n_seqs == 0:
            return cls.empty()

        gen = np.random.default_rng(int(seed))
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


class FeatureKey(IntEnum):
    r"""Standardized [INSDC](https://www.insdc.org/) and [GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) genomic feature type codes stored in [`Features.keys`][baclib.seq.models.Features]."""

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
        r"""Zero-copy qualifier value byte slice."""
        s = int(self._batch.offsets[self._index])
        return self._batch.values[s : s + int(self._batch.lengths[self._index])]


class Qualifiers(RaggedBatch[Qualifier]):
    r"""Ragged Structure-of-Arrays (SoA) batch of `(key, value)` [GenBank](https://www.ncbi.nlm.nih.gov/genbank/)/[GFF3](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md) feature qualifiers.

    Stores qualifier tag names (`keys`) in a fixed-width byte-string array and variable-length
    values in a flat byte tape indexed by `offsets` and `lengths`, avoiding fixed-width memory
    inflation when annotations include long translation or note values.

    Attributes:
        keys: Qualifier tag names (such as `b"locus_tag"`, `b"gene"`, `b"product"`).
        values: Concatenated raw ASCII qualifier value bytes.
        offsets: 0-based start offsets into `values`.
        lengths: Byte lengths in `values` per qualifier.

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
            default: Fallback value returned when `key` is not present.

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
    def __getitem__(self, item: int | np.integer[Any] | bytes | np.bytes_) -> Qualifier: ...

    @overload
    def __getitem__(self, item: slice | np.ndarray[Any, Any] | Sequence[Any]) -> Self: ...

    @overload
    def __getitem__(
        self,
        item: int | np.integer[Any] | bytes | np.bytes_ | slice | np.ndarray[Any, Any] | Sequence[Any],
    ) -> Qualifier | Self: ...

    def __getitem__(
        self,
        item: int | np.integer[Any] | bytes | np.bytes_ | slice | np.ndarray[Any, Any] | Sequence[Any],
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
            mapping: Mapping of keys to single or iterable byte values, or a sequence of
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

    def parse_uint(self, indices: Types.Int32Array) -> Types.Int32Array:
        r"""Vectorized ASCII non-negative integer parser over `self` at `indices` (-1 when malformed).

        Parses up to 8 ASCII decimal digits surrounded by optional whitespace/NUL bytes for each
        qualifier index in `indices`, returning `-1` for empty, overly long, or non-integer values.

        Args:
            indices: 0-based qualifier indices into `self`.

        Returns:
            Signed 32-bit integer array of length `len(indices)` with `-1` for invalid entries.
        """
        k = len(indices)
        if k == 0 or len(self.values) == 0:
            return np.full(k, -1, dtype=np.int32)
        lens = self.lengths[indices]
        max_l = min(max(int(np.max(lens)), 1), 8)
        mat = Native.arrow_pack_fixed_bytes(self.offsets[indices], np.minimum(lens, max_l), self.values, max_l)
        ws = (mat == 0) | (mat == 32) | (mat == 9) | (mat == 13) | (mat == 10)
        is_dig = (mat >= ord("0")) & (mat <= ord("9"))
        runs = np.sum(np.diff(is_dig.astype(np.int8), axis=1, prepend=0, append=0) != 0, axis=1)
        valid = (lens <= max_l) & np.all(is_dig | ws, axis=1) & (runs == 2)
        rem = np.cumsum(is_dig[:, ::-1], axis=1)[:, ::-1] - 1
        pow10 = np.power(10, np.maximum(rem, 0), dtype=np.int32)
        vals = np.sum(np.where(is_dig, (mat.astype(np.int32) - ord("0")) * pow10, 0), axis=1, dtype=np.int32)
        return np.where(valid, vals, np.int32(-1))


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


class Features(RaggedBatch[Feature], LocusBase):
    r"""Ragged Structure-of-Arrays (SoA) batch of annotated genomic features and their qualifiers.

    Pairs per-feature [`FeatureKey`][baclib.seq.models.FeatureKey] codes and 1-to-1 genomic
    [`Intervals`][baclib.interval.Intervals] with a concatenated ragged
    [`Qualifiers`][baclib.seq.models.Qualifiers] container indexed by `offsets` and `lengths`.

    Attributes:
        keys: Per-feature [`FeatureKey`][baclib.seq.models.FeatureKey] enum codes.
        intervals: 1-to-1 [`Intervals`][baclib.interval.Intervals] batch (`starts`, `ends`,
            `strands`).
        qualifiers: Concatenated [`Qualifiers`][baclib.seq.models.Qualifiers] across all features.
        offsets: Start offsets into `qualifiers` per feature.
        lengths: Qualifier counts per feature.

    Examples:
        Construct a batch of prokaryotic CDS and tRNA features and filter by feature key:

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
    def from_unpacked(cls, unpacked: tuple[Any, ...]) -> Self:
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

    def first_qualifier_indices(self, priority: tuple[bytes, ...]) -> Types.Int32Array:
        r"""Resolve the first non-empty qualifier index matching `priority` per feature (-1 if absent)."""
        m = len(self)
        chosen = np.full(m, -1, dtype=np.int32)
        s, e = self.active_bounds if m > 0 else (0, 0)
        if m == 0 or s >= e or len(self.qualifiers) == 0:
            return chosen
        quals = self.qualifiers
        q_keys, non_empty = quals.keys[s:e], quals.lengths[s:e] > 0
        f_idx = RaggedBatch.expand_offsets_u32(self.offsets, self.lengths)
        for tag in priority:
            hits = np.flatnonzero((q_keys == tag) & non_empty)
            if len(hits) > 0:
                u_f, first_pos = np.unique(f_idx[hits], return_index=True)
                unset = chosen[u_f] < 0
                if np.any(unset):
                    chosen[u_f[unset]] = s + hits[first_pos[unset]]
        return chosen

    def qualifier_values(
        self,
        keys: bytes | Sequence[bytes],
        *,
        default: bytes = b"",
    ) -> Types.BytesArray:
        r"""Extract the first non-empty qualifier value matching `keys` per feature.

        Probes `keys` in priority order across all features using vectorized
        [Rust](https://www.rust-lang.org/) and [NumPy](https://numpy.org/) operations, packing
        matched ragged byte values into a fixed-width byte-string array and filling unmatched
        features with `default`.

        Args:
            keys: Single qualifier key (such as `b"gene"`) or ordered priority sequence of
                qualifier keys (such as `(b"gene", b"locus_tag", b"product")`).
            default: Fallback byte string used when a feature lacks all requested keys.

        Returns:
            Read-only byte-string array of length `len(self)` aligned 1-to-1 with `self`.

        Examples:
            ```python
            from baclib.interval import Interval, Strand
            from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers

            f1 = Feature(FeatureKey.CDS, Interval(0, 900, Strand.FORWARD), Qualifiers.from_mapping({b"gene": b"wzy"}))
            f2 = Feature(
                FeatureKey.CDS, Interval(900, 1800, Strand.FORWARD), Qualifiers.from_mapping({b"locus_tag": b"KL1_02"})
            )
            f3 = Feature(FeatureKey.CDS, Interval(1800, 2400, Strand.FORWARD), Qualifiers.empty())
            feats = Features.from_list([f1, f2, f3])
            assert feats.qualifier_values((b"gene", b"locus_tag"), default=b"NA").tolist() == [
                b"wzy",
                b"KL1_02",
                b"NA",
            ]
            ```
        """
        m = len(self)
        if m == 0:
            return Types.EMPTY_BYTES
        priority = (bytes(keys),) if isinstance(keys, (bytes, np.bytes_)) else tuple(bytes(k) for k in keys)
        def_b = bytes(default)
        if not priority:
            out = np.full(m, def_b, dtype=f"|S{max(1, len(def_b))}")
            out.flags.writeable = False
            return out
        chosen_q = self.first_qualifier_indices(priority)
        has_q = chosen_q >= 0
        if not bool(np.any(has_q)):
            out = np.full(m, def_b, dtype=f"|S{max(1, len(def_b))}")
            out.flags.writeable = False
            return out
        quals = self.qualifiers
        if bool(np.all(has_q)):
            out = Arrow.pack_bytes(quals.offsets[chosen_q], quals.lengths[chosen_q], quals.values)
            out.flags.writeable = False
            return out
        hit_pos = np.flatnonzero(has_q)
        q_sel = chosen_q[hit_pos]
        packed = Arrow.pack_bytes(quals.offsets[q_sel], quals.lengths[q_sel], quals.values)
        width = max(int(packed.dtype.itemsize), len(def_b), 1)
        out = np.full(m, def_b, dtype=f"|S{width}")
        out[hit_pos] = packed
        out.flags.writeable = False
        return out
