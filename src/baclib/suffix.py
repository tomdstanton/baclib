r"""Generalized Enhanced [Suffix Array](https://en.wikipedia.org/wiki/Suffix_array) (GSA-IS, Kasai LCP, BWT), repeat discovery, and exact/maximal match search.

Provides full-text indexing across concatenated replicons, contigs (such as NC_000913.3, K-12,
Z2491), and discrete gene-family or orthogroup orderings for locating CRISPR spacers or insertion
sequence elements, finding conserved anchors ([MUMmer](https://mummer4.github.io/)-style MEMs and
MUMs), and detecting inverted syntenic operon blocks.

[`SuffixArray`][baclib.suffix.SuffixArray] builds a Generalized Enhanced Suffix Array over $D$
concatenated documents $T = T_0 T_1 \cdots T_{D-1}$ of total length $N$ (unsigned 8-bit byte tapes
or unsigned 32-bit integer token tapes) in [Rust](https://www.rust-lang.org/):

- **Suffix Array (`sa`)**: Constructed in linear $O(N)$ worst-case time via Generalized Induced
  Sorting (GSA-IS; Nong, Zhang & Chan, 2009), sorting all $N$ suffixes lexicographically while
  clamping comparisons at document boundaries (`doc_offsets`) and optional 0 stopper tokens.
- **Boundary-clamped [LCP array](https://en.wikipedia.org/wiki/LCP_array) (`lcp`)**: Built in
  $O(N)$ time via Kasai's algorithm (Kasai et al., 2001) with `lcp[0] == 0`, clamped so no shared
  prefix crosses a replicon boundary or stopper token.
- **[Burrows-Wheeler transform](https://en.wikipedia.org/wiki/Burrows%E2%80%93Wheeler_transform)
  (`bwt`)**: Preceding token per suffix (with boundary sentinels), enabling $O(1)$ left-maximality
  tests during Abouelhoda bottom-up repeat discovery ([`repeats`][baclib.suffix.SuffixArray.repeats])
  and MUMmer-style [`mems`][baclib.suffix.SuffixArray.mems] / [`mums`][baclib.suffix.SuffixArray.mums]
  streaming.

Examples:
    Index two bacterial DNA contigs for exact search, repeat discovery, and MUM anchoring, and
    index oriented 32-bit orthogroup IDs to detect an inverted operon block:

    ```python
    import numpy as np
    from baclib.interval import Strand
    from baclib.suffix import SuffixArray

    # 1. Byte-level Generalized Suffix Array across two contigs
    contigs = [b"ATGCTAGCTAGCGATCGATCGA", b"TTTTAGCTAGCGATCGATCCCC"]
    sa = SuffixArray.from_u8(contigs)
    assert sa.count([b"AGCTAGCGATCGA"]).tolist() == [2]

    hits = sa.locate([b"AGCTAGCGATCGA"])
    assert len(hits) == 2 and sorted(hits.target_indices.tolist()) == [0, 1]

    mums = sa.mums(min_length=10, cross_doc_only=True)
    assert len(mums) == 1 and int(mums.lengths[0]) == 16

    # 2. Oriented uint32 Suffix Array detecting an inverted 3-gene operon (+1,+2,+3 vs -3,-2,-1)
    ids = np.array([1, 2, 3, 9, 3, 2, 1], dtype=np.uint32)
    strands = np.array([1, 1, 1, 1, -1, -1, -1], dtype=np.int8)
    osa = SuffixArray.from_oriented_u32(ids, strands, offsets=[0, 3], lengths=[3, 4], both_strands=True)
    syn = osa.mems(min_length=3, both_strands=True, cross_doc_only=True)
    assert len(syn) >= 1 and Strand.REVERSE in set(syn.strands.tolist())
    ```
"""

from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib._native.loader import Native
from baclib._native.suffix import NativeSuffix
from baclib.interval import Intervals, Strand
from baclib.math.sparse import PairHitsBase
from baclib.struct import Batch, Column, RaggedBatch, Struct, View
from baclib.types import Types


class ExactMatch(View["ExactMatches"]):
    r"""Immutable zero-copy cursor over a single exact match in [`ExactMatches`][baclib.suffix.ExactMatches].

    Exposes 0-based query and target coordinates, match length, and canonical strand orientation
    without copying the backing batch arrays.

    Attributes:
        query_index: 0-based query sequence (or repeat interval) index.
        target_index: 0-based indexed target document index.
        q_start: 0-based inclusive match start on the query sequence.
        t_start: 0-based inclusive match start on the forward-strand target document.
        length: Exact match length in tokens (base pairs or genes).
        strand: Match orientation (`Strand.FORWARD` or `Strand.REVERSE`).
    """

    __slots__ = ()
    _batch: ExactMatches
    query_index: Column[int] = Column("query_indices", int)
    target_index: Column[int] = Column("target_indices", int)
    q_start: Column[int] = Column("q_starts", int)
    t_start: Column[int] = Column("t_starts", int)
    length: Column[int] = Column("lengths", int)
    strand: Column[Strand] = Column("strands", Strand)

    def __init__(
        self,
        query_index: int,
        target_index: int,
        q_start: int,
        t_start: int,
        length: int,
        strand: Strand | int = Strand.FORWARD,
    ) -> None:
        self._bind_row(
            query_index=int(query_index),
            target_index=int(target_index),
            q_start=int(q_start),
            t_start=int(t_start),
            length=int(length),
            strand=int(strand),
        )

    @property
    def q_end(self) -> int:
        r"""0-based exclusive end coordinate on the query (`q_start + length`)."""
        return int(self._batch.q_starts[self._index] + self._batch.lengths[self._index])

    @property
    def t_end(self) -> int:
        r"""0-based exclusive end coordinate on the target (`t_start + length`)."""
        return int(self._batch.t_starts[self._index] + self._batch.lengths[self._index])

    def __len__(self) -> int:
        r"""Return the exact match length in tokens."""
        return int(self._batch.lengths[self._index])


class ExactMatches(Batch[ExactMatch], PairHitsBase):
    r"""[Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) batch of exact substring/subsequence matches, MEMs, MUMs, or repeat hits.

    Stores parallel coordinate columns for query-to-target exact matches produced by
    [`SuffixArray.locate`][baclib.suffix.SuffixArray.locate],
    [`SuffixArray.mems`][baclib.suffix.SuffixArray.mems],
    [`SuffixArray.mums`][baclib.suffix.SuffixArray.mums], and
    [`RepeatIntervals.occurrences`][baclib.suffix.RepeatIntervals.occurrences]. Target coordinates
    [t_starts, t_ends) are always reported in forward-strand coordinates of `target_indices`, with
    `strands` recording forward (+1) or reverse-complement (-1) orientation.

    Attributes:
        query_indices: Zero-based query document (or repeat) indices.
        target_indices: Zero-based target document indices.
        q_starts: Zero-based inclusive query start coordinates.
        t_starts: Zero-based inclusive forward-strand target start coordinates.
        lengths: Exact match lengths in tokens.
        strands: [`Strand`][baclib.interval.Strand] orientations (+1 or -1).
    """

    query_indices: Types.UInt32Array
    target_indices: Types.UInt32Array
    q_starts: Types.Int32Array
    t_starts: Types.Int32Array
    lengths: Types.Int32Array
    strands: Types.Int8Array = field(default_factory=lambda: Types.EMPTY_I8)

    def __post_init__(self) -> None:
        n = len(self.query_indices)
        if n > 0 and len(self.strands) == 0:
            object.__setattr__(self, "strands", np.ones(n, dtype=np.int8))

    @property
    def scores(self) -> Types.Int32Array:
        r"""Exact match lengths used as default hit scores by [`PairHitsBase`][baclib.math.sparse.PairHitsBase]."""
        return self.lengths

    @property
    def q_ends(self) -> Types.Int32Array:
        r"""Zero-based exclusive query end coordinates (`q_starts + lengths`)."""
        return self.q_starts + self.lengths

    @property
    def t_ends(self) -> Types.Int32Array:
        r"""Zero-based exclusive target end coordinates (`t_starts + lengths`)."""
        return self.t_starts + self.lengths

    @property
    def query_intervals(self) -> Intervals:
        r"""Forward-strand [`Intervals`][baclib.interval.Intervals] batch spanning [q_starts, q_ends)."""
        return Intervals(self.q_starts, self.q_ends, np.ones(len(self), dtype=np.int8))

    @property
    def target_intervals(self) -> Intervals:
        r"""Stranded [`Intervals`][baclib.interval.Intervals] batch spanning [t_starts, t_ends) on target documents."""
        return Intervals(self.t_starts, self.t_ends, self.strands)


class RepeatInterval(View["RepeatIntervals"]):
    r"""Immutable zero-copy cursor over a single virtual suffix-tree LCP-interval in [`RepeatIntervals`][baclib.suffix.RepeatIntervals].

    Represents the contiguous suffix-array range [sa_start, sa_end) sharing a common prefix of
    length `depth` across `doc_count` distinct documents.

    Attributes:
        sa_start: Zero-based start index in `SuffixArray.sa`.
        sa_length: Number of suffix occurrences in this repeat interval ($\ge 2$).
        depth: Repeat length in tokens (shared LCP value of the interval).
        doc_count: Number of distinct source documents containing this repeat.
    """

    __slots__ = ()
    _batch: RepeatIntervals
    sa_start: Column[int] = Column("sa_starts", int)
    sa_length: Column[int] = Column("sa_lengths", int)
    depth: Column[int] = Column("depths", int)
    doc_count: Column[int] = Column("doc_counts", int)

    def __init__(self, sa_start: int, sa_length: int, depth: int, doc_count: int = 1) -> None:
        self._bind_row(
            sa_start=int(sa_start),
            sa_length=int(sa_length),
            depth=int(depth),
            doc_count=int(doc_count),
        )

    @property
    def sa_end(self) -> int:
        r"""0-based exclusive end index in `SuffixArray.sa` (`sa_start + sa_length`)."""
        return int(self._batch.sa_starts[self._index] + self._batch.sa_lengths[self._index])

    def __len__(self) -> int:
        r"""Return the repeat string length (`depth`) in tokens."""
        return int(self._batch.depths[self._index])


class RepeatIntervals(Batch[RepeatInterval]):
    r"""[Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) batch of virtual suffix-tree LCP-intervals representing exact repeats.

    Each row $i$ encodes a compact $O(1)$-space suffix-array interval
    $[\text{sa\_starts}[i],\; \text{sa\_starts}[i] + \text{sa\_lengths}[i])$ whose suffixes share an
    exact repeat of length `depths[i]` appearing across `doc_counts[i]` distinct documents. Call
    [`occurrences`][baclib.suffix.RepeatIntervals.occurrences] to expand intervals into explicit
    genomic coordinates.

    Attributes:
        sa_starts: Zero-based start positions in `SuffixArray.sa`.
        sa_lengths: Occurrence multiplicities per repeat interval.
        depths: Exact repeat lengths in tokens.
        doc_counts: Distinct indexed documents containing each repeat.
    """

    sa_starts: Types.Int32Array
    sa_lengths: Types.Int32Array
    depths: Types.Int32Array
    doc_counts: Types.Int32Array

    def occurrences(self, index: SuffixArray) -> ExactMatches:
        r"""Materialize every locus occurrence of each repeat interval as [`ExactMatches`][baclib.suffix.ExactMatches].

        Resolves each suffix-array entry inside [sa_start, sa_start + sa_length) back to canonical
        forward-strand document coordinates and strand in
        $O\!\left(\sum_i \text{sa\_lengths}[i] \log D\right)$ time via
        [Rust](https://www.rust-lang.org/), setting `query_indices` to the 0-based repeat interval
        ID and `q_starts` to 0.

        Args:
            index: The [`SuffixArray`][baclib.suffix.SuffixArray] from which this `RepeatIntervals`
                batch was generated.

        Returns:
            [`ExactMatches`][baclib.suffix.ExactMatches] batch listing every occurrence of every
            repeat interval.
        """
        if len(self) == 0 or len(index) == 0:
            return ExactMatches.empty()
        return NativeSuffix.expand_repeats(
            index.sa,
            index.doc_offsets,
            index.n_docs,
            index_both_strands=index.both_strands,
            sa_starts=self.sa_starts,
            sa_lengths=self.sa_lengths,
            depths=self.depths,
            out_cls=ExactMatches,
        )


class SuffixArray(Struct):
    r"""Generalized Enhanced [Suffix Array](https://en.wikipedia.org/wiki/Suffix_array) (GSA-IS, Kasai [LCP](https://en.wikipedia.org/wiki/LCP_array), and [BWT](https://en.wikipedia.org/wiki/Burrows%E2%80%93Wheeler_transform)) over 8-bit or 32-bit unsigned token tapes.

    Indexes $D$ concatenated documents of total length $N$ in $O(N)$ time and space using
    [Rust](https://www.rust-lang.org/) induced sorting (GSA-IS), boundary-clamped Kasai LCP
    construction, and BWT extraction. When `both_strands` is `True`, the concatenated tape stores
    forward documents $0 \dots D - 1$ followed by their reverse-complement (or strand-inverted)
    mirrors $D \dots 2D - 1$, and all query methods map hits back to canonical forward coordinates
    on documents $0 \dots D - 1$.

    Attributes:
        tokens: Concatenated 8-bit or 32-bit unsigned token tape (length $N$, or $2N_{\text{fwd}}$
            when `both_strands` is `True`).
        doc_offsets: [Compressed Sparse Row](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
            boundary array of length $D_{\text{raw}} + 1$ with `doc_offsets[0] == 0` and
            `doc_offsets[-1] == len(tokens)`.
        sa: Generalized suffix array permutation of $0 \dots \text{len}(\text{tokens}) - 1$.
        lcp: Boundary-clamped Longest Common Prefix array (`lcp[0] == 0`).
        bwt: Burrows-Wheeler transform aligned 1-to-1 with `sa`.
        n_docs: Number of logical forward documents $D$ indexed.
        both_strands: Whether reverse-complement or strand-inverted copies of all $D$ documents are
            co-indexed in the second half of `tokens`.
        zero_is_stopper: If `True`, token value 0 acts as an unmatchable stopper terminating prefix
            extensions (such as masked N bases or unassigned gene clusters).
        oriented_u32: If `True`, 32-bit unsigned tokens encode strand in bit 0 so `token ^ 1`
            computes strand complementation (see
            [`encode_oriented_u32`][baclib.suffix.SuffixArray.encode_oriented_u32]).
        char_lut: Optional 256-byte normalization LUT applied to byte inputs and queries (empty
            when unused).
        complement_lut: Optional 256-byte reverse-complement LUT for dual-strand byte indexing and
            queries (empty when unused).

    References:
        - Nong, G., Zhang, S., & Chan, W. H. (2009). Linear suffix array construction by almost
          pure induced-sorting (SA-IS). *DCC 2009*, 193-202.
        - Kasai, T., Lee, G., Arimura, H., Arikawa, S., & Park, K. (2001). Linear-time
          longest-common-prefix computation in suffix arrays and its applications. *CPM 2001*,
          LNCS 2089, 181-192.
        - Abouelhoda, M. I., Kurtz, S., & Ohlebusch, E. (2004). Replacing suffix trees with
          enhanced suffix arrays. *Journal of Discrete Algorithms*, 2(1), 53-86.
        - Kurtz, S., Phillippy, A., Delcher, A. L., et al. (2004). Versatile and open software for
          comparing large genomes (MUMmer3). *Genome Biology*, 5(2), R12.

    Examples:
        Build an Enhanced Suffix Array over a bacterial sequence and discover exact repeats:

        ```python
        from baclib.suffix import SuffixArray

        sa = SuffixArray.from_u8(b"ATGACCGGTTAAACCGGTTCC")
        assert len(sa) == 21 and sa.is_u8
        assert sa.count([b"ACCGGTT"]).tolist() == [2]
        reps = sa.repeats(min_length=6, min_occurrences=2, mode="supermaximal")
        assert len(reps) == 1 and int(reps.depths[0]) == 7
        occ = reps.occurrences(sa)
        assert sorted(occ.t_starts.tolist()) == [3, 12]
        ```
    """

    type RepeatMode = Literal["supermaximal", "maximal", "all"]
    _REPEAT_MODE_OPCODES: ClassVar[dict[str, int]] = {"supermaximal": 0, "maximal": 1, "all": 2}

    tokens: Types.UInt8Array | Types.UInt32Array
    doc_offsets: Types.Int32Array
    sa: Types.Int32Array
    lcp: Types.Int32Array
    bwt: Types.UInt8Array | Types.UInt32Array
    n_docs: int = 1
    both_strands: bool = False
    zero_is_stopper: bool = True
    oriented_u32: bool = False
    char_lut: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    complement_lut: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)

    def __len__(self) -> int:
        r"""Return the total number of indexed suffix positions (`len(sa)`)."""
        return len(self.sa)

    @property
    def is_u8(self) -> bool:
        r"""Whether this suffix array indexes an 8-bit byte tape (`False` for 32-bit integer token tapes)."""
        return self.tokens.dtype == np.uint8

    @classmethod
    def _resolve_repeat_mode(cls, mode: str) -> int:
        if not isinstance(mode, str) or (mode_id := cls._REPEAT_MODE_OPCODES.get(mode)) is None:
            raise ValueError(f"Unsupported repeat mode: {mode!r}. Expected one of {tuple(cls._REPEAT_MODE_OPCODES)}.")
        return mode_id

    @staticmethod
    def _pack_doc_bounds(
        total_len: int,
        offsets: Types.Int32Array | Sequence[int] | None,
        lengths: Types.Int32Array | Sequence[int] | None,
    ) -> tuple[Types.Int32Array, Types.Int32Array, bool]:
        if offsets is None and lengths is None:
            return np.array([0], dtype=np.int32), np.array([total_len], dtype=np.int32), True
        if lengths is None:
            offs_raw = np.ascontiguousarray(offsets, dtype=np.int32).ravel()
            if len(offs_raw) < 2 or int(offs_raw[0]) != 0 or int(offs_raw[-1]) != total_len:
                raise ValueError(f"Document offsets boundary table must start at 0 and end at {total_len}.")
            return offs_raw[:-1], np.diff(offs_raw).astype(np.int32), True
        lens_arr = np.ascontiguousarray(lengths, dtype=np.int32).ravel()
        offs_arr = (
            RaggedBatch.lengths_to_offsets(lens_arr)
            if offsets is None
            else np.ascontiguousarray(offsets, dtype=np.int32).ravel()
        )
        if len(offs_arr) != len(lens_arr):
            raise ValueError(f"offsets length ({len(offs_arr)}) must match lengths ({len(lens_arr)}).")
        expect_offs = RaggedBatch.lengths_to_offsets(lens_arr)
        is_packed = np.array_equal(offs_arr, expect_offs) and int(np.sum(lens_arr, dtype=np.int64)) == total_len
        return offs_arr, lens_arr, is_packed

    @classmethod
    def _coerce_u8_tape(
        cls,
        data: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        char_lut: Types.UInt8Array | None = None,
    ) -> tuple[Types.UInt8Array, Types.Int32Array, Types.Int32Array]:
        if hasattr(data, "seqs") and hasattr(data, "offsets") and hasattr(data, "lengths"):
            raw_u8 = np.ascontiguousarray(data.seqs, dtype=np.uint8)
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u8), data.offsets, data.lengths)
        elif isinstance(data, (bytes, bytearray, memoryview)):
            raw_u8 = np.frombuffer(data, dtype=np.uint8).copy()
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u8), offsets, lengths)
        elif isinstance(data, np.ndarray) and data.dtype == np.uint8:
            raw_u8 = np.ascontiguousarray(data.ravel(), dtype=np.uint8)
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u8), offsets, lengths)
        elif isinstance(data, Sequence):
            parts = [
                bytes(item)
                if isinstance(item, (bytes, bytearray, memoryview))
                else np.asarray(item, dtype=np.uint8).tobytes()
                for item in data
            ]
            lens = np.fromiter((len(p) for p in parts), dtype=np.int32, count=len(parts))
            offs = RaggedBatch.lengths_to_offsets(lens)
            joined = bytearray().join(parts)
            raw_u8 = np.frombuffer(joined, dtype=np.uint8).copy() if len(joined) > 0 else Types.EMPTY_U8
            is_packed = True
        else:
            raise TypeError(f"Unsupported uint8 input type for SuffixArray: {type(data).__name__}.")

        if not is_packed:
            compact_offs = RaggedBatch.lengths_to_offsets(lens)
            tot = int(compact_offs[-1] + lens[-1]) if len(lens) > 0 else 0
            raw_u8 = Native.ragged_gather(raw_u8, offs, compact_offs, lens, np.arange(len(lens), dtype=np.int32), tot)
            offs = compact_offs
        if char_lut is not None and len(char_lut) == 256 and len(raw_u8) > 0:
            raw_u8 = char_lut[raw_u8]
        return raw_u8, offs, lens

    @classmethod
    def _coerce_u32_tape(
        cls,
        data: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
    ) -> tuple[Types.UInt32Array, Types.Int32Array, Types.Int32Array]:
        if isinstance(data, np.ndarray) and data.ndim == 1 and np.issubdtype(data.dtype, np.integer):
            if np.issubdtype(data.dtype, np.signedinteger) and len(data) > 0 and int(np.min(data)) < 0:
                raise ValueError("SuffixArray uint32 tokens must be non-negative.")
            raw_u32 = np.ascontiguousarray(data, dtype=np.uint32)
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u32), offsets, lengths)
        elif isinstance(data, Sequence) and (len(data) == 0 or isinstance(data[0], (Sequence, np.ndarray))):
            arrs = [np.ascontiguousarray(item, dtype=np.uint32).ravel() for item in data]
            lens = np.fromiter((len(a) for a in arrs), dtype=np.int32, count=len(arrs))
            offs = RaggedBatch.lengths_to_offsets(lens)
            raw_u32 = np.concatenate(arrs) if arrs else Types.EMPTY_U32
            is_packed = True
        else:
            arr1 = np.ascontiguousarray(data, dtype=np.uint32).ravel()
            raw_u32 = arr1
            offs, lens, is_packed = cls._pack_doc_bounds(len(raw_u32), offsets, lengths)

        if not is_packed:
            compact_offs = RaggedBatch.lengths_to_offsets(lens)
            tot = int(compact_offs[-1] + lens[-1]) if len(lens) > 0 else 0
            raw_u32 = Native.ragged_gather(raw_u32, offs, compact_offs, lens, np.arange(len(lens), dtype=np.int32), tot)
            offs = compact_offs
        return raw_u32, offs, lens

    @staticmethod
    def _reverse_packed_docs[D: np.generic](
        tape: Types.Array[D],
        offs: Types.Int32Array,
        lens: Types.Int32Array,
    ) -> Types.Array[D]:
        if len(lens) <= 1:
            return tape[::-1]
        doc_ids = RaggedBatch.expand_offsets_u32(offs, lens)
        mirror = (2 * offs.astype(np.int64) + lens.astype(np.int64) - 1)[doc_ids] - np.arange(len(tape), dtype=np.int64)
        return tape[mirror]

    @staticmethod
    def encode_oriented_u32(
        ids: Types.UInt32Array | Types.Int32Array | Sequence[int],
        strands: Types.Int8Array | Sequence[int],
        *,
        zero_is_stopper: bool = True,
    ) -> Types.UInt32Array:
        r"""Pack parallel `(ids, strands)` into involution-ready 32-bit tokens for strand-aware gene-order indexing.

        Maps each non-negative token ID $g$ and strand sign $s \in \{-1, +1\}$ to
        $(g \ll 1) \mathbin{|} \mathbb{I}[s < 0]$ when `zero_is_stopper` is `True` (keeping 0
        invariant as a stopper), or $((g + 1) \ll 1) \mathbin{|} \mathbb{I}[s < 0]$ when `False`.
        Complementing any non-stopper token's strand is a single bitwise XOR `token ^ 1`, while 0
        breaks syntenic block extension.

        Args:
            ids: Non-negative discrete token or orthogroup IDs.
            strands: Signed strand orientations of equal length (negative for reverse strand,
                non-negative for forward strand).
            zero_is_stopper: If `True`, preserve 0 as a stopper; if `False`, shift all IDs by 1 so
                ID 0 is a matchable token.

        Returns:
            Oriented 32-bit tokens ready for [`from_u32`][baclib.suffix.SuffixArray.from_u32] with
            `oriented_u32=True`.

        Raises:
            ValueError: If `ids` and `strands` lengths differ or any entry in `ids` is negative.
        """
        id_arr = np.ascontiguousarray(ids, dtype=np.int64).ravel()
        st_arr = np.ascontiguousarray(strands, dtype=np.int8).ravel()
        if len(id_arr) != len(st_arr):
            raise ValueError(f"ids length ({len(id_arr)}) must match strands ({len(st_arr)}).")
        if len(id_arr) > 0 and int(np.min(id_arr)) < 0:
            raise ValueError("Oriented token IDs must be non-negative.")
        is_rev = (st_arr < 0).astype(np.uint32)
        if zero_is_stopper:
            u = id_arr.astype(np.uint32)
            return np.where(u == np.uint32(0), np.uint32(0), (u << np.uint32(1)) | is_rev)
        return ((id_arr.astype(np.uint32) + np.uint32(1)) << np.uint32(1)) | is_rev

    @classmethod
    def from_u8(
        cls,
        tokens: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        zero_is_stopper: bool = True,
        both_strands: bool = False,
        char_lut: Types.UInt8Array | None = None,
        complement_lut: Types.UInt8Array | None = None,
    ) -> Self:
        r"""Construct a Generalized Enhanced [Suffix Array](https://en.wikipedia.org/wiki/Suffix_array) over byte sequence(s) in $O(N)$ time.

        Accepts a `Seqs` ragged batch (reading `.seqs`, `.offsets`, and `.lengths`), raw bytes-like
        buffers, a 1D `UInt8Array` (optionally partitioned via `offsets` and `lengths`), or a
        sequence of byte strings. Runs [Rust](https://www.rust-lang.org/) GSA-IS, Kasai
        [LCP](https://en.wikipedia.org/wiki/LCP_array), and
        [BWT](https://en.wikipedia.org/wiki/Burrows%E2%80%93Wheeler_transform) construction in
        linear time.

        Args:
            tokens: Input `Seqs` batch, bytes-like buffer, 1D byte array, or sequence of byte
                sequences representing $D$ documents.
            offsets: Optional 0-based start offsets into a flat `tokens` buffer (length $D$ paired
                with `lengths`, or a length $D + 1$
                [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
                boundary array starting at 0 and ending at `len(tokens)` when `lengths` is `None`).
            lengths: Optional per-document byte lengths of length $D$.
            zero_is_stopper: If `True`, byte value 0 terminates prefix matches (such as ambiguous
                bases mapped to 0 by `char_lut`).
            both_strands: If `True`, co-index reverse-complement copies of all $D$ documents using
                `complement_lut`.
            char_lut: Optional 256-byte normalization lookup table applied to indexed bytes and
                subsequent queries (for example uppercasing ASCII DNA or masking N to 0).
            complement_lut: Optional 256-byte reverse-complement lookup table (required when
                `both_strands` is `True` on construction or query).

        Returns:
            Immutable [`SuffixArray`][baclib.suffix.SuffixArray] over 8-bit byte tokens.

        Raises:
            ValueError: If `char_lut` or `complement_lut` length is neither 0 nor 256, if
                `both_strands` is `True` without a 256-entry `complement_lut`, or if `offsets` /
                `lengths` are malformed.
            TypeError: If `tokens` is not a supported byte-sequence container.
        """
        c_lut = Types.EMPTY_U8 if char_lut is None else np.ascontiguousarray(char_lut, dtype=np.uint8).ravel()
        rc_lut = (
            Types.EMPTY_U8 if complement_lut is None else np.array(complement_lut, dtype=np.uint8, copy=True).ravel()
        )
        if len(c_lut) not in (0, 256):
            raise ValueError(f"char_lut must be empty or length 256, got {len(c_lut)}.")
        if len(rc_lut) not in (0, 256):
            raise ValueError(f"complement_lut must be empty or length 256, got {len(rc_lut)}.")
        if len(rc_lut) == 256 and zero_is_stopper:
            rc_lut[0] = np.uint8(0)
        if both_strands and len(rc_lut) != 256:
            raise ValueError("both_strands=True on uint8 SuffixArray requires a 256-entry complement_lut.")

        fwd_u8, offs, lens = cls._coerce_u8_tape(
            tokens, offsets, lengths, char_lut=c_lut if len(c_lut) == 256 else None
        )
        n_docs = len(lens)
        if n_docs == 0 or len(fwd_u8) == 0:
            doc_offs = np.zeros((2 * n_docs if both_strands else n_docs) + 1, dtype=np.int32)
            return cls(
                Types.EMPTY_U8,
                doc_offs,
                Types.EMPTY_I32,
                Types.EMPTY_I32,
                Types.EMPTY_U8,
                n_docs=n_docs,
                both_strands=bool(both_strands),
                zero_is_stopper=bool(zero_is_stopper),
                oriented_u32=False,
                char_lut=c_lut,
                complement_lut=rc_lut,
            )

        if both_strands:
            rc_u8 = rc_lut[cls._reverse_packed_docs(fwd_u8, offs, lens)]
            full_u8 = np.concatenate((fwd_u8, rc_u8))
            all_lens = np.concatenate((lens, lens))
        else:
            full_u8, all_lens = fwd_u8, lens

        doc_offs = np.zeros(len(all_lens) + 1, dtype=np.int32)
        np.cumsum(all_lens, out=doc_offs[1:])
        full_u8.flags.writeable = False
        doc_offs.flags.writeable = False
        c_lut.flags.writeable = False
        rc_lut.flags.writeable = False
        return NativeSuffix.build(
            full_u8,
            doc_offs,
            zero_is_stopper=bool(zero_is_stopper),
            out_cls=cls,
            n_docs=n_docs,
            both_strands=bool(both_strands),
            oriented_u32=False,
            char_lut=c_lut,
            complement_lut=rc_lut,
        )

    @classmethod
    def from_u32(
        cls,
        tokens: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        zero_is_stopper: bool = True,
        both_strands: bool = False,
        oriented_u32: bool = False,
    ) -> Self:
        r"""Construct a Generalized Enhanced [Suffix Array](https://en.wikipedia.org/wiki/Suffix_array) over unsigned 32-bit token sequence(s) in $O(N)$ time.

        Suited to discrete alphabets beyond 256 symbols, such as orthogroup IDs,
        [KEGG](https://www.genome.jp/kegg/) KO numbers,
        [Pfam](https://www.ebi.ac.uk/interpro/entry/pfam/) domain architectures, or minimizer token
        streams.

        Args:
            tokens: Flat 1D non-negative integer array (partitioned via `offsets`/`lengths`) or a
                sequence of 1D integer sequences (one per document).
            offsets: Optional 0-based document start offsets (length $D$ with `lengths`, or length
                $D + 1$ boundary array when `lengths` is `None`).
            lengths: Optional per-document token lengths of length $D$.
            zero_is_stopper: If `True`, token 0 acts as an unmatchable stopper breaking exact match
                extensions.
            both_strands: If `True`, co-index reversed copies of every document (and XOR non-zero
                tokens with 1 when `oriented_u32` is `True`).
            oriented_u32: If `True`, treat bit 0 of each token as a strand flag complemented by
                `token ^ 1` (see [`encode_oriented_u32`][baclib.suffix.SuffixArray.encode_oriented_u32]).

        Returns:
            Immutable [`SuffixArray`][baclib.suffix.SuffixArray] over unsigned 32-bit tokens.

        Raises:
            ValueError: If signed input tokens contain negative values or `offsets`/`lengths` are
                invalid.
        """
        fwd_u32, offs, lens = cls._coerce_u32_tape(tokens, offsets, lengths)
        n_docs = len(lens)
        if n_docs == 0 or len(fwd_u32) == 0:
            doc_offs = np.zeros((2 * n_docs if both_strands else n_docs) + 1, dtype=np.int32)
            return cls(
                Types.EMPTY_U32,
                doc_offs,
                Types.EMPTY_I32,
                Types.EMPTY_I32,
                Types.EMPTY_U32,
                n_docs=n_docs,
                both_strands=bool(both_strands),
                zero_is_stopper=bool(zero_is_stopper),
                oriented_u32=bool(oriented_u32),
            )

        if both_strands:
            rev_u32 = cls._reverse_packed_docs(fwd_u32, offs, lens)
            if oriented_u32:
                rev_u32 = (
                    np.where(rev_u32 == np.uint32(0), np.uint32(0), rev_u32 ^ np.uint32(1))
                    if zero_is_stopper
                    else (rev_u32 ^ np.uint32(1))
                )
            full_u32 = np.concatenate((fwd_u32, rev_u32))
            all_lens = np.concatenate((lens, lens))
        else:
            full_u32, all_lens = fwd_u32, lens

        doc_offs = np.zeros(len(all_lens) + 1, dtype=np.int32)
        np.cumsum(all_lens, out=doc_offs[1:])
        full_u32.flags.writeable = False
        doc_offs.flags.writeable = False
        return NativeSuffix.build(
            full_u32,
            doc_offs,
            zero_is_stopper=bool(zero_is_stopper),
            out_cls=cls,
            n_docs=n_docs,
            both_strands=bool(both_strands),
            oriented_u32=bool(oriented_u32),
            char_lut=Types.EMPTY_U8,
            complement_lut=Types.EMPTY_U8,
        )

    @classmethod
    def from_oriented_u32(
        cls,
        ids: Types.UInt32Array | Types.Int32Array | Sequence[int],
        strands: Types.Int8Array | Sequence[int],
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        zero_is_stopper: bool = True,
        both_strands: bool = False,
    ) -> Self:
        r"""Construct a strand-involution-capable 32-bit `SuffixArray` from parallel `(ids, strands)` arrays.

        Calls [`encode_oriented_u32`][baclib.suffix.SuffixArray.encode_oriented_u32] followed by
        [`from_u32`][baclib.suffix.SuffixArray.from_u32] with `oriented_u32=True` for detecting
        collinear and inverted gene-order synteny blocks across chromosomes and plasmids.

        Args:
            ids: Non-negative gene-family or orthogroup IDs of total length $N$.
            strands: Signed strand orientations (+1 or -1) aligned 1-to-1 with `ids`.
            offsets: Optional 0-based replicon start offsets into `ids`.
            lengths: Optional per-replicon gene counts.
            zero_is_stopper: If `True`, ID 0 stays 0 as an unmatchable stopper.
            both_strands: If `True`, co-index strand-inverted reverse copies of all replicons.

        Returns:
            Immutable [`SuffixArray`][baclib.suffix.SuffixArray] with `oriented_u32=True`.

        Raises:
            ValueError: If `ids` and `strands` lengths mismatch, `ids` contains negatives, or
                `offsets`/`lengths` are malformed.
        """
        toks = cls.encode_oriented_u32(ids, strands, zero_is_stopper=zero_is_stopper)
        return cls.from_u32(
            toks,
            offsets,
            lengths,
            zero_is_stopper=zero_is_stopper,
            both_strands=both_strands,
            oriented_u32=True,
        )

    def _prepare_queries(
        self,
        queries: Any,
        offsets: Types.Int32Array | Sequence[int] | None,
        lengths: Types.Int32Array | Sequence[int] | None,
        both_strands: bool,
    ) -> tuple[Types.UInt8Array | Types.UInt32Array, Types.Int32Array, Types.Int32Array, bool]:
        use_rc = bool(both_strands)
        if self.is_u8:
            if use_rc and not self.both_strands and len(self.complement_lut) != 256:
                raise ValueError("both_strands=True requires a SuffixArray with a 256-entry complement_lut.")
            lut = self.char_lut if len(self.char_lut) == 256 else None
            q_toks, q_offs, q_lens = self._coerce_u8_tape(queries, offsets, lengths, char_lut=lut)
            return q_toks, q_offs, q_lens, use_rc
        q_u32, q_offs, q_lens = self._coerce_u32_tape(queries, offsets, lengths)
        return q_u32, q_offs, q_lens, use_rc

    def count(
        self,
        queries: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        both_strands: bool = False,
    ) -> Types.UInt32Array:
        r"""Count exact occurrences of each query pattern in $O(m \log N)$ time parallelized across queries.

        Performs lower- and upper-bound binary searches over `self.sa` in
        [Rust](https://www.rust-lang.org/) for each query of length $m$, respecting document
        boundaries and `zero_is_stopper`.

        Args:
            queries: Query sequence(s) matching this suffix array's width (`Seqs`, `bytes`,
                `UInt8Array`, or sequence of byte strings when `is_u8` is `True`; integer array or
                sequence of integer sequences otherwise).
            offsets: Optional 0-based query start offsets into a flat `queries` tape.
            lengths: Optional per-query lengths.
            both_strands: If `True`, include reverse-complement or strand-inverted matches.

        Returns:
            Array of length $Q$ giving total exact occurrence counts per query.

        Raises:
            ValueError: If `both_strands` is `True` on a forward-only byte index without a
                256-entry `complement_lut`.
        """
        q_toks, q_offs, q_lens, use_rc = self._prepare_queries(queries, offsets, lengths, both_strands)
        return NativeSuffix.count(
            self.tokens,
            self.doc_offsets,
            self.sa,
            zero_is_stopper=self.zero_is_stopper,
            index_both_strands=self.both_strands,
            oriented_u32=self.oriented_u32,
            q_tokens=q_toks,
            q_offsets=q_offs,
            q_lengths=q_lens,
            query_rc=use_rc,
            comp_lut=self.complement_lut,
        )

    def locate(
        self,
        queries: Any,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        both_strands: bool = False,
        max_occurrences: int = 0,
    ) -> ExactMatches:
        r"""Locate exact canonical forward-strand coordinates and strands for each query pattern.

        Locates every suffix-array hit via $O(m \log N + k)$ binary search and resolves raw tape
        positions back to 0-based `(target_index, t_start, strand)` coordinates in parallel in
        [Rust](https://www.rust-lang.org/).

        Args:
            queries: Query sequence(s) matching this suffix array's token width.
            offsets: Optional 0-based query start offsets into a flat `queries` tape.
            lengths: Optional per-query lengths.
            both_strands: If `True`, also search reverse-complement or strand-inverted occurrences.
            max_occurrences: Optional cap on reported hits per query (0 means unlimited).

        Returns:
            [`ExactMatches`][baclib.suffix.ExactMatches] batch of all located exact hits.

        Raises:
            ValueError: If `both_strands` is `True` on a forward-only byte index without a
                256-entry `complement_lut`.
        """
        q_toks, q_offs, q_lens, use_rc = self._prepare_queries(queries, offsets, lengths, both_strands)
        return NativeSuffix.locate(
            self.tokens,
            self.doc_offsets,
            self.n_docs,
            self.sa,
            zero_is_stopper=self.zero_is_stopper,
            index_both_strands=self.both_strands,
            oriented_u32=self.oriented_u32,
            q_tokens=q_toks,
            q_offsets=q_offs,
            q_lengths=q_lens,
            query_rc=use_rc,
            max_occurrences=max_occurrences,
            out_cls=ExactMatches,
            comp_lut=self.complement_lut,
        )

    def repeats(
        self,
        *,
        min_length: int = 2,
        min_occurrences: int = 2,
        min_docs: int = 1,
        mode: SuffixArray.RepeatMode = "supermaximal",
    ) -> RepeatIntervals:
        r"""Discover exact repeats or multi-genome conserved blocks in $O(N)$ time via [LCP](https://en.wikipedia.org/wiki/LCP_array)-interval traversal.

        Runs Abouelhoda et al.'s (2004) bottom-up virtual suffix-tree stack traversal over
        `(sa, lcp, bwt)` in [Rust](https://www.rust-lang.org/), returning compact
        [`RepeatIntervals`][baclib.suffix.RepeatIntervals] without materializing quadratic pairwise
        match lists. Set `min_docs >= 2` to isolate blocks shared across multiple genomes or
        replicons.

        Repeat filtering modes (`mode`):

        - `"supermaximal"`: Emit only supermaximal repeats (local maxima in `lcp` whose
          [BWT](https://en.wikipedia.org/wiki/Burrows%E2%80%93Wheeler_transform) characters are
          pairwise distinct, not nested inside any longer repeat).
        - `"maximal"`: Emit all left- and right-maximal repeats (LCP-intervals with at least two
          distinct preceding BWT tokens).
        - `"all"`: Emit every non-trivial LCP-interval meeting the length, occurrence, and document
          thresholds regardless of left-maximality.

        Args:
            min_length: Minimum repeat length (`depth`, clamped to $\ge 1$).
            min_occurrences: Minimum total suffix occurrences (`sa_length`, clamped to $\ge 2$).
            min_docs: Minimum number of distinct logical source documents (1 to `n_docs`) that must
                contain the repeat.
            mode: Repeat maximality filter.

        Returns:
            [`RepeatIntervals`][baclib.suffix.RepeatIntervals] batch of qualifying LCP-intervals.

        Raises:
            ValueError: If `mode` is not a valid `SuffixArray.RepeatMode`.

        References:
            - Abouelhoda, M. I., Kurtz, S., & Ohlebusch, E. (2004). Replacing suffix trees with
              enhanced suffix arrays. *Journal of Discrete Algorithms*, 2(1), 53-86.
        """
        mode_id = self._resolve_repeat_mode(mode)
        if len(self) < 2:
            return RepeatIntervals.empty()
        return NativeSuffix.repeats(
            self.sa,
            self.lcp,
            self.bwt,
            self.doc_offsets,
            self.n_docs,
            index_both_strands=self.both_strands,
            zero_is_stopper=self.zero_is_stopper,
            min_length=max(1, int(min_length)),
            min_occurrences=max(2, int(min_occurrences)),
            min_docs=max(1, int(min_docs)),
            mode=mode_id,
            out_cls=RepeatIntervals,
        )

    def _run_matches(
        self,
        queries: Any | None,
        offsets: Types.Int32Array | Sequence[int] | None,
        lengths: Types.Int32Array | Sequence[int] | None,
        *,
        is_mums: bool,
        min_length: int,
        max_occurrences: int,
        both_strands: bool,
        cross_doc_only: bool,
    ) -> ExactMatches:
        if len(self) == 0:
            return ExactMatches.empty()
        is_self = queries is None
        fwd_offs = self.doc_offsets[: self.n_docs]
        fwd_lens = np.diff(self.doc_offsets[: self.n_docs + 1]).astype(np.int32)
        fwd_end = int(self.doc_offsets[self.n_docs])

        if is_self:
            use_rc = bool(both_strands)
            if self.is_u8 and use_rc and not self.both_strands and len(self.complement_lut) != 256:
                raise ValueError("both_strands=True requires a SuffixArray with a 256-entry complement_lut.")
            q_toks, q_offs, q_lens = self.tokens[:fwd_end], fwd_offs, fwd_lens
        else:
            q_toks, q_offs, q_lens, use_rc = self._prepare_queries(queries, offsets, lengths, both_strands)

        matches = NativeSuffix.matches(
            self.tokens,
            self.doc_offsets,
            self.n_docs,
            self.sa,
            self.lcp,
            self.bwt,
            zero_is_stopper=self.zero_is_stopper,
            index_both_strands=self.both_strands,
            oriented_u32=self.oriented_u32,
            q_tokens=q_toks,
            q_offsets=q_offs,
            q_lengths=q_lens,
            is_self=is_self and not (is_mums and use_rc and not self.both_strands),
            is_mums=is_mums,
            min_length=min_length,
            max_occurrences=max_occurrences,
            query_rc=use_rc,
            cross_doc_only=cross_doc_only,
            out_cls=ExactMatches,
            comp_lut=self.complement_lut,
        )
        if is_mums and is_self and use_rc and not self.both_strands and len(matches) > 0:
            keep = (matches.query_indices < matches.target_indices) | (
                (matches.query_indices == matches.target_indices)
                & (
                    (matches.q_starts < matches.t_starts)
                    | ((matches.q_starts == matches.t_starts) & (matches.strands < 0))
                )
            )
            return matches[keep]
        return matches

    def mems(
        self,
        queries: Any | None = None,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        min_length: int = 20,
        max_occurrences: int = 0,
        both_strands: bool = False,
        cross_doc_only: bool = False,
    ) -> ExactMatches:
        r"""Discover Maximal Exact Matches (MEMs) of length $\ge \text{min\_length}$ across or against `queries`.

        A MEM is an exact match between query $Q[i : i + \ell)$ and target $T[j : j + \ell)$ that
        cannot be extended left ($Q[i - 1] \neq T[j - 1]$ or boundary) or right
        ($Q[i + \ell] \neq T[j + \ell]$ or boundary). Streams queries in parallel in
        [Rust](https://www.rust-lang.org/); when `queries` is `None`, compares the indexed
        documents against themselves.

        Args:
            queries: Optional query sequence(s) matching this index's token width. When `None`,
                compares the indexed forward documents against themselves.
            offsets: Optional 0-based query start offsets into a flat `queries` tape.
            lengths: Optional per-query lengths.
            min_length: Minimum match length $\ell$ in tokens.
            max_occurrences: Optional upper limit on target occurrences emitted per MEM seed (0 for
                unlimited).
            both_strands: If `True`, discover matches on both forward and reverse-complement or
                inverted strands.
            cross_doc_only: If `True`, suppress intra-document matches where
                `query_index == target_index`.

        Returns:
            [`ExactMatches`][baclib.suffix.ExactMatches] batch of discovered MEMs.

        Raises:
            ValueError: If `both_strands` is `True` on a forward-only byte index without a
                256-entry `complement_lut`.
        """
        return self._run_matches(
            queries,
            offsets,
            lengths,
            is_mums=False,
            min_length=min_length,
            max_occurrences=max_occurrences,
            both_strands=both_strands,
            cross_doc_only=cross_doc_only,
        )

    def mums(
        self,
        queries: Any | None = None,
        offsets: Types.Int32Array | Sequence[int] | None = None,
        lengths: Types.Int32Array | Sequence[int] | None = None,
        *,
        min_length: int = 20,
        both_strands: bool = False,
        cross_doc_only: bool = True,
    ) -> ExactMatches:
        r"""Discover Maximal Unique Matches (MUMs) of length $\ge \text{min\_length}$ ([MUMmer](https://mummer4.github.io/)-style).

        A MUM is a Maximal Exact Match that occurs uniquely in the target index (or uniquely in
        each compared document for self-comparison), providing whole-genome alignment anchors
        between strains (such as K-12 vs Z2491) while excluding multicopy rRNA operons and
        insertion sequences.

        Args:
            queries: Optional query sequence(s) matching this index's token width. When `None`,
                discovers cross-document MUMs among the indexed forward documents.
            offsets: Optional 0-based query start offsets into a flat `queries` tape.
            lengths: Optional per-query lengths.
            min_length: Minimum MUM length $\ell$ in tokens.
            both_strands: If `True`, discover MUMs on both forward and reverse-complement or
                inverted strands.
            cross_doc_only: If `True`, restrict matches to distinct documents
                (`query_index != target_index`).

        Returns:
            [`ExactMatches`][baclib.suffix.ExactMatches] batch of discovered MUM anchors.

        Raises:
            ValueError: If `both_strands` is `True` on a forward-only byte index without a
                256-entry `complement_lut`.

        References:
            - Kurtz, S., Phillippy, A., Delcher, A. L., et al. (2004). Versatile and open software
              for comparing large genomes (MUMmer3). *Genome Biology*, 5(2), R12.
        """
        return self._run_matches(
            queries,
            offsets,
            lengths,
            is_mums=True,
            min_length=min_length,
            max_occurrences=0,
            both_strands=both_strands,
            cross_doc_only=cross_doc_only,
        )
