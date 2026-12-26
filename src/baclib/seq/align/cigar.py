r"""BAM-packed CIGAR primitives (`CigarOp`, `CigarStep`) and Rust-accelerated containers (`Cigar`, `Cigars`).

Provides compact, HTSlib/BAM-compatible [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)
storage in a ragged container ([`Cigars`][baclib.seq.align.cigar.Cigars]) with zero-copy cursors
([`Cigar`][baclib.seq.align.cigar.Cigar]). Each operation packs a 4-bit
[`CigarOp`][baclib.seq.align.cigar.CigarOp] code (0 to 8) in bits 0 to 3 and a 28-bit run length
(up to $2^{28} - 1$) in bits 4 to 31 (`(length << 4) | op`), matching the SAM/BAM binary
specification (Li et al., 2009) so [Rust](https://www.rust-lang.org/)
[Rayon](https://github.com/rayon-rs/rayon) kernels can parse, format, coalesce, reverse, count, and
left-normalize alignments without Python object overhead.

Consumed spans follow SAM/BAM rules: query span sums M, I, S, =, X; target span sums M, D, N, =,
X; and alignment length sums M, I, D, =, X. From extended =/X operations, `op_counts` and
`gap_opens` distinguish BLAST-style identity from gap-compressed identity, while `left_normalize`
rolls indels $5'$-ward across homopolymers and tandem repeats prior to variant calling on replicons
such as NC_000913.3 (Tan et al., 2015).

References:
    - Li, H., Handsaker, B., Wysoker, A., et al. (2009). The Sequence Alignment/Map format and
      SAMtools. *Bioinformatics*, 25(16), 2078-2079.
    - Tan, A., Abecasis, G. R., & Kang, H. M. (2015). Unified representation of genetic variants.
      *Bioinformatics*, 31(13), 2202-2204.

Examples:
    Parse extended CIGARs, compare BLAST vs. gap-compressed identity across a 10 bp deletion, and
    left-normalize a homopolymer insertion:

    ```python
    from baclib.seq.align.cigar import Cigars
    from baclib.seq.models import Seqs

    cigs = Cigars.parse([b"50=1X10D49="])
    blast_id = float(cigs.matches[0]) / float(cigs.alignment_lengths[0])
    gc_id = float(cigs.matches[0]) / float(cigs.matches[0] + cigs.mismatches[0] + cigs.gap_opens[0])
    assert int(cigs.query_lengths[0]) == 100
    assert int(cigs.target_lengths[0]) == 110
    assert gc_id > blast_id

    q = Seqs.from_parts([b"q"], [b"ACAAAAT"])
    t = Seqs.from_parts([b"t"], [b"ACAAAT"])
    norm = Cigars.parse([b"4=1I2="]).left_normalize(q, t)
    assert norm.to_bytes_list() == [b"2=1I4="]
    ```
"""

from collections.abc import Sequence
from enum import IntEnum
from typing import Any, ClassVar, Self

import numpy as np

from baclib._native.align import NativeAlign
from baclib.bitfield import BitField, BitPacked
from baclib.interval import Intervals, Strand
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seqs
from baclib.struct import RaggedBatch, View
from baclib.types import Types


class CigarOp(IntEnum):
    r"""HTSlib / BAM 4-bit [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) operation codes.

    Matches the BAM binary specification (0 to 8) and indexes the 9 columns of
    [`Cigars.op_counts`][baclib.seq.align.cigar.Cigars.op_counts]: `M` (0, alignment match), `I`
    (1, query insertion), `D` (2, target deletion), `N` (3, skipped target region), `S` (4, soft
    clip), `H` (5, hard clip), `P` (6, padding), `EQ` (7, sequence match =), and `X` (8, sequence
    mismatch X).
    """

    M = 0  # Alignment match (consumes query & target)
    I = 1  # noqa: E741  # Insertion to target (consumes query)
    D = 2  # Deletion from target (consumes target)
    N = 3  # Skipped target region (consumes target)
    S = 4  # Soft clipping (consumes query)
    H = 5  # Hard clipping (consumes neither)
    P = 6  # Padding (consumes neither)
    EQ = 7  # Sequence match '=' (consumes query & target)
    X = 8  # Sequence mismatch 'X' (consumes query & target)


class CigarStep(BitPacked, total_bits=32):
    r"""32-bit BAM-packed [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) operation word encoding `(length << 4) | op`.

    Stores a 4-bit [`CigarOp`][baclib.seq.align.cigar.CigarOp] in `OP` (bits 0 to 3) and a 28-bit
    run length (up to $2^{28} - 1 = 268{,}435{,}455$) in `LENGTH` (bits 4 to 31). Pass either a
    pre-packed integer word or `(length, op)` to construct an instance.
    """

    __slots__ = ()
    OP = BitField(shift=0, width=4)
    LENGTH = BitField(shift=4, width=28)

    def __new__(cls, val_or_length: int | np.integer[Any], op: CigarOp | int | None = None) -> Self:
        r"""Pack a `(length, op)` pair or wrap an existing 32-bit BAM [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) word.

        Args:
            val_or_length: Pre-packed 32-bit integer word when `op is None`, or 28-bit run length
                when `op` is provided.
            op: 4-bit [`CigarOp`][baclib.seq.align.cigar.CigarOp] code.

        Returns:
            New immutable `CigarStep` bit-packed integer word.
        """
        if op is None:
            return super().__new__(cls, int(val_or_length))
        return super().__new__(cls, cls.LENGTH.pack(int(val_or_length)) | cls.OP.pack(int(op)))


class Cigar(View["Cigars"]):
    r"""Immutable zero-copy cursor over a single BAM-packed [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) operation sequence.

    Backed by a parent [`Cigars`][baclib.seq.align.cigar.Cigars] batch; indexing `cigars[i]`
    returns a lightweight `Cigar` view without copying the underlying `ops` tape.
    """

    __slots__ = ()
    _batch: Cigars

    def __init__(self, ops: Types.UInt32Array | Sequence[int] = ()) -> None:
        arr = np.ascontiguousarray(ops, dtype=np.uint32).ravel()
        self._bind_row(ops=arr, offsets=0, lengths=len(arr))

    @property
    def ops(self) -> Types.UInt32Array:
        r"""Zero-copy slice of packed `CigarStep` words (empty for unannotated * records)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.ops[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Number of packed [`CigarStep`][baclib.seq.align.cigar.CigarStep] operations in this [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        return int(self._batch.lengths[self._index])


class Cigars(RaggedBatch[Cigar]):
    r"""Ragged batch of BAM-packed [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) strings.

    Stores all CIGAR operations across a batch in a contiguous 32-bit word tape (`ops`) indexed by
    per-record `offsets` and `lengths` (4 bytes per operation). An empty slice (`lengths[i] == 0`)
    represents an unannotated SAM * CIGAR. Parsing, ASCII formatting, coordinate span projection,
    operation histograms, coalescing, reversal, and $5'$ left-normalization execute in parallel in
    [Rust](https://www.rust-lang.org/).

    Attributes:
        ops: Flat tape of BAM-packed [`CigarStep`][baclib.seq.align.cigar.CigarStep] words across
            all records in the batch.
        offsets: Start index of each CIGAR within `ops`.
        lengths: Operation count of each CIGAR (0 encodes unannotated *).

    Examples:
        Construct, inspect, and normalize a batch of CIGAR records:

        ```python
        from baclib.seq.align.cigar import Cigars

        cigs = Cigars.parse([b"10=2X3I5=", b"4M6M", b"*"])
        assert len(cigs) == 3
        assert cigs.query_lengths.tolist() == [20, 10, 0]
        assert cigs.target_lengths.tolist() == [17, 10, 0]
        assert cigs.coalesce().to_bytes_list()[1] == b"10M"
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("ops",)

    ops: Types.UInt32Array
    offsets: Types.Int32Array
    lengths: Types.Int32Array

    @staticmethod
    def validate_pairs(
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None,
        n_queries: int,
        n_targets: int,
        *,
        expected_len: int | None = None,
    ) -> tuple[Types.UInt32Array, Types.UInt32Array]:
        r"""Normalize and bounds-check `(query_indices, target_indices)` into contiguous index arrays.

        Resolves omitted index vectors to 0 through $n - 1$ from `expected_len` or the companion
        index array, ensuring both arrays have equal length and lie within $[0, n_{\mathrm{queries}})$
        and $[0, n_{\mathrm{targets}})$.

        Args:
            query_indices: Query index sequence; inferred when `None`.
            target_indices: Target index sequence; inferred when `None`.
            n_queries: Total number of query records available.
            n_targets: Total number of target records available.
            expected_len: Required length of both output index arrays when specified.

        Returns:
            Two-tuple `(q_indices, t_indices)` of equal-length C-contiguous index arrays.

        Raises:
            ValueError: If lengths disagree, cannot be inferred (`n_queries != n_targets` when both
                index arrays and `expected_len` are omitted), or any index is out of bounds.
        """
        q_arr = None if query_indices is None else np.ascontiguousarray(query_indices, dtype=np.uint32).ravel()
        t_arr = None if target_indices is None else np.ascontiguousarray(target_indices, dtype=np.uint32).ravel()
        if expected_len is not None:
            n = int(expected_len)
            if q_arr is None:
                q_arr = Types.EMPTY_U32 if n == 0 else np.arange(n, dtype=np.uint32)
            if t_arr is None:
                t_arr = Types.EMPTY_U32 if n == 0 else np.arange(n, dtype=np.uint32)
            if len(q_arr) != n or len(t_arr) != n:
                raise ValueError(
                    f"query_indices ({len(q_arr)}) and target_indices ({len(t_arr)}) must have length {n}."
                )
        elif q_arr is None and t_arr is None:
            if n_queries != n_targets:
                raise ValueError(
                    f"queries ({n_queries}) and targets ({n_targets}) must have equal length when indices are omitted."
                )
            q_arr = Types.EMPTY_U32 if n_queries == 0 else np.arange(n_queries, dtype=np.uint32)
            t_arr = q_arr
        elif q_arr is None:
            assert t_arr is not None
            q_arr = Types.EMPTY_U32 if len(t_arr) == 0 else np.arange(len(t_arr), dtype=np.uint32)
        elif t_arr is None:
            t_arr = Types.EMPTY_U32 if len(q_arr) == 0 else np.arange(len(q_arr), dtype=np.uint32)
        elif len(q_arr) != len(t_arr):
            raise ValueError("query_indices and target_indices must have equal length.")
        if len(q_arr) > 0 and (n_queries <= 0 or int(np.max(q_arr)) >= n_queries):
            raise ValueError(f"query_indices out of bounds for n_queries={n_queries}.")
        if len(t_arr) > 0 and (n_targets <= 0 or int(np.max(t_arr)) >= n_targets):
            raise ValueError(f"target_indices out of bounds for n_targets={n_targets}.")
        return q_arr, t_arr

    @classmethod
    def unannotated(cls, n: int) -> Self:
        r"""Construct `n` zero-operation (*) [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) records without allocating an `ops` buffer.

        Args:
            n: Number of unannotated CIGAR records to create (returns an empty batch if `n <= 0`).

        Returns:
            `Cigars` batch of length `max(0, n)` with zero `lengths` and empty `ops`.
        """
        if n <= 0:
            return cls.empty()
        return cls(
            ops=Types.EMPTY_U32,
            offsets=np.zeros(int(n), dtype=np.int32),
            lengths=np.zeros(int(n), dtype=np.int32),
        )

    # Parallel Rust Parsing & Formatting -------------------------------------------------------------------------------
    @classmethod
    def from_bytes_spans(cls, buf: Types.UInt8Array, starts: Types.Int32Array, ends: Types.Int32Array) -> Self:
        r"""Parse ASCII [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) byte spans `buf[starts[i]:ends[i]]` into a `Cigars` batch in parallel.

        Designed for zero-copy streaming parsers (PAF, SAM, GFA) holding delimited ASCII records in
        a flat byte buffer. Runs in parallel in $O\!\left(\sum_i (e_i - s_i)\right)$ time.

        Args:
            buf: Contiguous ASCII byte buffer containing CIGAR substrings.
            starts: Inclusive start offsets into `buf`.
            ends: Exclusive end offsets into `buf` (same length as `starts`).

        Returns:
            Parsed [`Cigars`][baclib.seq.align.cigar.Cigars] batch of length `len(starts)`.

        Raises:
            ValueError: If `len(starts) != len(ends)` or any span contains an invalid CIGAR
                operation, overflowed 28-bit length, or trailing digits.
        """
        if len(starts) != len(ends):
            raise ValueError(f"starts ({len(starts)}) and ends ({len(ends)}) must have equal length.")
        if len(starts) == 0:
            return cls.empty()
        ok, cigars = NativeAlign.cigar_parse_spans(buf, starts, ends, cls)
        if not ok:
            raise ValueError("Malformed CIGAR string encountered in byte buffer.")
        return cigars

    @classmethod
    def parse(cls, strings: Sequence[bytes | str] | Types.BytesArray) -> Self:
        r"""Parse a sequence or byte array of ASCII [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) strings into a `Cigars` batch.

        Accepts standard SAM/BAM CIGAR tokens (M, I, D, N, S, H, P, =, X), empty/missing *
        placeholders, and 0M zero-overlap markers (used in GFA assembly graphs). Runs in parallel
        in $O(\mathrm{total\ bytes})$ time.

        Args:
            strings: Sequence of ASCII `bytes` or `str` CIGAR strings, or a
                [NumPy](https://numpy.org/) fixed-width bytes array.

        Returns:
            Parsed [`Cigars`][baclib.seq.align.cigar.Cigars] batch of length `len(strings)`.

        Raises:
            ValueError: If any input string is syntactically malformed or exceeds the 28-bit
                operation length limit.

        Examples:
            Parse mixed extended, classic, and missing CIGAR strings:

            ```python
            from baclib.seq.align.cigar import Cigars

            cigs = Cigars.parse(["15=1I10=", b"25M", b"*"])
            assert cigs.to_bytes_list() == [b"15=1I10=", b"25M", b"*"]
            ```
        """
        n = len(strings)
        if n == 0:
            return cls.empty()
        raw_parts = [(s.encode("ascii") if isinstance(s, str) else bytes(s)) for s in strings]
        lens = np.fromiter((len(p) for p in raw_parts), dtype=np.int32, count=n)
        starts = cls.lengths_to_offsets(lens)
        ends = starts + lens
        joined = b"".join(raw_parts)
        buf = np.frombuffer(joined, dtype=np.uint8) if joined else Types.EMPTY_U8
        return cls.from_bytes_spans(buf, starts, ends)

    @classmethod
    def from_exact_matches(cls, match_lengths: Types.Int32Array | Sequence[int]) -> Self:
        r"""Build single-operation match [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) records from exact overlap or match lengths.

        Non-negative lengths $L \ge 0$ encode a single `CigarOp.M` step (including 0M for blunt
        assembly-graph links), whereas negative lengths encode unannotated * records.

        Args:
            match_lengths: Sequence or array of match lengths.

        Returns:
            [`Cigars`][baclib.seq.align.cigar.Cigars] batch of length `len(match_lengths)`.

        Raises:
            ValueError: If any length exceeds the 28-bit `CigarStep.LENGTH` ceiling
                ($2^{28} - 1$).
        """
        arr = np.ascontiguousarray(match_lengths, dtype=np.int32).ravel()
        if len(arr) == 0:
            return cls.empty()
        has_op = arr >= 0
        counts = has_op.astype(np.int32)
        offsets = cls.lengths_to_offsets(counts)
        valid_lens = arr[has_op]
        if len(valid_lens) > 0 and int(np.max(valid_lens)) > CigarStep.LENGTH.max_val:
            raise ValueError(f"Match length exceeds 28-bit CIGAR limit ({CigarStep.LENGTH.max_val}).")
        ops = CigarStep.LENGTH.pack_array(valid_lens.astype(np.uint32)) | np.uint32(CigarStep.OP.encode(CigarOp.M))
        return cls(ops=ops, offsets=offsets, lengths=counts)

    def format_bytes(self) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        r"""Format all [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) records in parallel into a flat ASCII byte tape.

        Empty records (`lengths[i] == 0`) format as `b"*"`. Runs in parallel in
        $O\!\left(\sum_i |\mathrm{ops}_i|\right)$ time without per-record Python allocations.

        Returns:
            Three-tuple `(flat_bytes, byte_offsets, byte_lengths)` where
            `flat_bytes[byte_offsets[i] : byte_offsets[i] + byte_lengths[i]]` holds the ASCII
            representation of record `i`.
        """
        if len(self) == 0:
            return Types.EMPTY_U8, Types.EMPTY_I32, Types.EMPTY_I32
        return NativeAlign.cigar_format_bytes(self)

    def to_bytes_list(self) -> list[bytes]:
        r"""Materialize formatted ASCII [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) `bytes` strings for every record in `self`.

        Returns:
            List of `len(self)` ASCII `bytes` CIGAR strings (`b"*"` for empty records).
        """
        buf, offs, lens = self.format_bytes()
        mv = buf.data
        return [bytes(mv[int(o) : int(o) + int(ln)]) for o, ln in zip(offs, lens, strict=False)]

    # Vectorized Coordinate & Overlap Queries ---------------------------------------------------------------------------
    @property
    def query_lengths(self) -> Types.Int32Array:
        r"""Query bases consumed (M, I, S, =, X) per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        return NativeAlign.cigar_span_lengths(self)[0]

    @property
    def target_lengths(self) -> Types.Int32Array:
        r"""Target bases consumed (M, D, N, =, X) per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        return NativeAlign.cigar_span_lengths(self)[1]

    @property
    def alignment_lengths(self) -> Types.Int32Array:
        r"""Aligned column counts (M, I, D, =, X) per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        return NativeAlign.cigar_span_lengths(self)[2]

    @property
    def exact_overlap_lengths(self) -> Types.Int32Array:
        r"""Exact length $L$ when a [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) is a single M or = step (0 for 0M), or -1 otherwise."""
        return NativeAlign.cigar_span_lengths(self)[3]

    def reverse(self, *, swap_indels: bool = True) -> Self:
        r"""Reverse [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) operation order per record, optionally swapping insertions and deletions.

        Reversing a CIGAR aligns the reverse-complement orientation of a pair. When
        `swap_indels=True`, `CigarOp.I` and `CigarOp.D` are exchanged to produce the canonical
        twin-edge CIGAR for bidirected assembly graphs (GFA links). Runs in parallel in
        $O(N_{\mathrm{ops}})$ time.

        Args:
            swap_indels: If `True`, swap `CigarOp.I` and `CigarOp.D` while reversing operation
                order.

        Returns:
            New [`Cigars`][baclib.seq.align.cigar.Cigars] batch with reversed operation sequences.

        Examples:
            Reverse an alignment CIGAR with and without indel swapping:

            ```python
            from baclib.seq.align.cigar import Cigars

            c = Cigars.parse([b"10=2I5=1D4="])
            assert c.reverse(swap_indels=True).to_bytes_list() == [b"4=1I5=2D10="]
            assert c.reverse(swap_indels=False).to_bytes_list() == [b"4=1D5=2I10="]
            ```
        """
        if len(self) == 0:
            return self
        return NativeAlign.cigar_reverse(self, bool(swap_indels))

    # Vectorized Operation Counts & RLE Coalescing ----------------------------------------------------------------------
    @property
    def op_counts(self) -> Types.Int32Array[int, int]:
        r"""Per-record matrix of total residue counts across the 9 [`CigarOp`][baclib.seq.align.cigar.CigarOp] codes."""
        if len(self) == 0:
            return np.empty((0, 9), dtype=np.int32)
        return NativeAlign.cigar_op_stats(self)[0]

    @property
    def gap_opens(self) -> Types.Int32Array:
        r"""Indel run counts (`CigarOp.I` + `CigarOp.D` steps) per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        if len(self) == 0:
            return Types.EMPTY_I32
        return NativeAlign.cigar_op_stats(self)[1]

    @property
    def matches(self) -> Types.Int32Array:
        r"""Exact sequence match (`CigarOp.EQ`) base counts per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        return self.op_counts[:, int(CigarOp.EQ)].copy()

    @property
    def mismatches(self) -> Types.Int32Array:
        r"""Sequence substitution (`CigarOp.X`) base counts per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        return self.op_counts[:, int(CigarOp.X)].copy()

    @property
    def insertions(self) -> Types.Int32Array:
        r"""Query insertion (`CigarOp.I`) base counts per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        return self.op_counts[:, int(CigarOp.I)].copy()

    @property
    def deletions(self) -> Types.Int32Array:
        r"""Target deletion (`CigarOp.D`) base counts per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        return self.op_counts[:, int(CigarOp.D)].copy()

    @property
    def gaps(self) -> Types.Int32Array:
        r"""Total indel (`CigarOp.I` + `CigarOp.D`) base counts per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)."""
        c = self.op_counts
        return c[:, int(CigarOp.I)] + c[:, int(CigarOp.D)]

    def coalesce(self) -> Self:
        r"""Merge adjacent identical [`CigarOp`][baclib.seq.align.cigar.CigarOp] runs per record.

        Runs in parallel in $O(N_{\mathrm{ops}})$ time, summing lengths of contiguous steps that
        share the same opcode (for example, `b"3M2M"` becomes `b"5M"`).

        Returns:
            New [`Cigars`][baclib.seq.align.cigar.Cigars] batch with run-length-coalesced steps.
        """
        if len(self) == 0:
            return self
        return NativeAlign.cigar_normalize(self, False, False)

    def collapse_matches(self) -> Self:
        r"""Collapse extended `CigarOp.EQ` and `CigarOp.X` steps into `CigarOp.M` and coalesce adjacent runs.

        Useful when exporting [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)
        strings to legacy SAM/BAM tools that do not accept extended =/X opcodes. Runs in parallel
        in $O(N_{\mathrm{ops}})$ time.

        Returns:
            New [`Cigars`][baclib.seq.align.cigar.Cigars] batch using `CigarOp.M` in place of
            `CigarOp.EQ` and `CigarOp.X`.
        """
        if len(self) == 0:
            return self
        return NativeAlign.cigar_normalize(self, True, False)

    def strip_clips(self) -> Self:
        r"""Remove soft (`CigarOp.S`) and hard (`CigarOp.H`) clipping steps and coalesce newly adjacent runs.

        Runs in parallel in $O(N_{\mathrm{ops}})$ time.

        Returns:
            New [`Cigars`][baclib.seq.align.cigar.Cigars] batch without clipping operations.
        """
        if len(self) == 0:
            return self
        return NativeAlign.cigar_normalize(self, False, True)

    def left_normalize(
        self,
        queries: Seqs[Any],
        targets: Seqs[Any],
        *,
        query_intervals: Intervals | None = None,
        target_intervals: Intervals | None = None,
        query_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        target_indices: Types.UInt32Array | Types.Int32Array | Sequence[int] | None = None,
        alphabet: Alphabet = Alphabet.DNA,
    ) -> Self:
        r"""Roll `CigarOp.I` and `CigarOp.D` runs $5'$-ward across identical flanking bases in $O(L)$ per [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations).

        Shifts every insertion and deletion as far left (toward target coordinate 0) as possible
        while preserving sequence equivalence, eliminating representation ambiguity in homopolymers
        and tandem repeats (Tan et al., 2015). Query slices with negative `query_intervals.strands`
        are reverse-complemented via `alphabet.complement_lut`. Runs in parallel in
        $O\!\left(\sum_i L_i\right)$ time.

        Args:
            queries: Query [`Seqs`][baclib.seq.models.Seqs] batch.
            targets: Target [`Seqs`][baclib.seq.models.Seqs] batch.
            query_intervals: Aligned query intervals; spans full queries when `None`.
            target_intervals: Aligned target intervals; spans full targets when `None`.
            query_indices: Query sequence indices; 0 to `len(self) - 1` when `None`.
            target_indices: Target sequence indices; 0 to `len(self) - 1` when `None`.
            alphabet: Biological [`Alphabet`][baclib.seq.alphabet.Alphabet] providing complement
                mapping for reverse-strand queries.

        Returns:
            New [`Cigars`][baclib.seq.align.cigar.Cigars] batch with canonically left-aligned
            indels and coalesced neighboring runs.

        Raises:
            ValueError: If interval or index lengths disagree with `len(self)`, indices are out of
                bounds, or reverse-strand intervals are paired with a non-complementable alphabet.

        References:
            - Tan, A., Abecasis, G. R., & Kang, H. M. (2015). Unified representation of genetic
              variants. *Bioinformatics*, 31(13), 2202-2204.

        Examples:
            Shift a deletion inside a poly-G tract to its canonical $5'$ coordinate:

            ```python
            from baclib.seq.align.cigar import Cigars
            from baclib.seq.models import Seqs

            q = Seqs.from_parts([b"q"], [b"ATGGGCA"])
            t = Seqs.from_parts([b"t"], [b"ATGGGGCA"])
            norm = Cigars.parse([b"5=1D2="]).left_normalize(q, t)
            assert norm.to_bytes_list() == [b"2=1D5="]
            ```
        """
        n = len(self)
        if n == 0:
            return self
        q_idx, t_idx = self.validate_pairs(query_indices, target_indices, len(queries), len(targets), expected_len=n)
        def_st = int(Strand.FORWARD if alphabet.supports_canonical else Strand.UNSTRANDED)
        if query_intervals is None:
            q_ivs = Intervals(
                np.zeros(n, dtype=np.int32),
                np.ascontiguousarray(queries.lengths[q_idx], dtype=np.int32),
                np.full(n, def_st, dtype=np.int8),
            )
        else:
            if len(query_intervals) != n:
                raise ValueError(f"query_intervals length ({len(query_intervals)}) must match len(self) ({n}).")
            q_ivs = query_intervals
        if target_intervals is None:
            t_ivs = Intervals(
                np.zeros(n, dtype=np.int32),
                np.ascontiguousarray(targets.lengths[t_idx], dtype=np.int32),
                np.full(n, def_st, dtype=np.int8),
            )
        else:
            if len(target_intervals) != n:
                raise ValueError(f"target_intervals length ({len(target_intervals)}) must match len(self) ({n}).")
            t_ivs = target_intervals
        if np.any(q_ivs.strands < 0) and not alphabet.supports_canonical:
            raise ValueError(
                f"Reverse-strand CIGAR left_normalize requires a complement-capable alphabet, got {alphabet}."
            )
        comp_lut = alphabet.complement_lut if alphabet.supports_canonical else Alphabet.DNA.complement_lut
        return NativeAlign.cigar_left_normalize(queries, targets, self, q_idx, t_idx, q_ivs, t_ivs, comp_lut)
