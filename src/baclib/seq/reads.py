r"""Unified sequencing read containers (`Read`, `Reads`) with bit-packed pairing, chemistry, and run provenance.

Microbial isolate and metagenomic samples frequently combine multiple
[FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) runs in one analysis: paired-end short reads
(R1 and R2 across sequencing lanes), unpaired singleton survivors after quality filtering,
mate-pair libraries (RF), and long-read runs (ONT Simplex/Duplex or PacBio HiFi). Rather than
splitting pipelines across separate single-end and paired-end container types,
[`Reads`][baclib.seq.reads.Reads] subclasses [`Seqs`][baclib.seq.models.Seqs] and packs per-read
structural, platform, and run metadata into a 32-bit unsigned
[`ReadInfo`][baclib.seq.reads.ReadInfo] word (`infos`, 4 bytes per read):

- `ReadInfo.MATE` (bits 0-1): [`ReadMate`][baclib.seq.reads.ReadMate] template segment role.
- `ReadInfo.ORIENTATION` (bits 2-3): [`PairOrientation`][baclib.seq.reads.PairOrientation]
  library orientation (FR, RF, FF, or none).
- `ReadInfo.CHEMISTRY` (bits 4-7): [`ReadChemistry`][baclib.seq.reads.ReadChemistry] platform
  and chemistry class.
- `ReadInfo.IS_LONG` (bit 8): explicit long-read flag (derived from `chemistry.is_long_default`
  when unspecified).
- `ReadInfo.RUN_ID` (bits 9-15): 7-bit index (0 to 127) into the shared `run_names` table,
  merged and remapped across multi-file runs by [`Reads.concat`][baclib.seq.reads.Reads.concat].
- `ReadInfo.PAIR_TAG` (bits 16-31): 0 for unpaired or orphaned reads, or a cycling non-zero
  16-bit tag (1 to 65535) shared by adjacent lockstep (R1, R2) mates. Contiguous slices preserve
  `PAIR_TAG` zero-copy for lossless `.bacz` row-group reunification, while non-contiguous slices
  and quality filtering clear `PAIR_TAG` to 0 on orphaned survivors so adjacent orphans never
  falsely pair.

Examples:
    Build a hybrid sample combining paired-end short reads (FR, Illumina) with long reads (ONT),
    filter low-quality mates without breaking pairing integrity, and inspect template counts:

    ```python
    from baclib.seq.reads import PairOrientation, ReadChemistry, ReadMate, Reads, ReadTrimmer

    r1 = Reads.from_parts([b"frag0/1", b"frag1/1"], [b"ATGCGCTA", b"GCTAGCTA"], [b"IIIIIIII", b"IIIIIIII"], phred_offset=33)
    r2 = Reads.from_parts([b"frag0/2", b"frag1/2"], [b"TAGCGCAT", b"TAGCTAGC"], [b"IIIIIIII", b"########"], phred_offset=33)
    pe = Reads.from_paired(r1, r2, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA, run_name=b"lane1")
    ont = Reads.from_parts([b"long0"], [b"ACGT" * 20], [b"I" * 80], chemistry=ReadChemistry.ONT, run_name=b"ont_r10", phred_offset=33)

    sample = Reads.concat([pe, ont])
    assert len(sample) == 5 and sample.n_pairs == 2 and sample.n_templates == 3
    assert sample.run_names.tolist() == [b"lane1", b"ont_r10"]
    assert sample[0].info.mate is ReadMate.R1 and sample[1].info.mate is ReadMate.R2 and sample[4].info.is_long

    kept = ReadTrimmer(mode="none", min_mean_qual=30.0, keep_orphans=True)(sample)
    assert len(kept) == 4 and kept.n_pairs == 1 and kept.n_templates == 3
    ```
"""

from collections.abc import Iterable, Sequence
from dataclasses import field
from enum import IntEnum
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib._native.loader import Native
from baclib._native.reads import NativeReads
from baclib.bitfield import BitField, BitPacked
from baclib.interval import Strand
from baclib.pipeline import Tool
from baclib.seq.alphabet import Alphabet
from baclib.seq.models import Seq, Seqs
from baclib.struct import Column
from baclib.types import Types


# Read Metadata Enums & Bit-Packed Word --------------------------------------------------------------------------------
class ReadMate(IntEnum):
    r"""Template segment role of a sequencing read inside [`ReadInfo`][baclib.seq.reads.ReadInfo].

    Attributes:
        UNPAIRED: Single-end short read, long read, or unlinked single-molecule record.
        R1: Forward / first mate of a paired-end or mate-pair template.
        R2: Reverse / second mate of a paired-end or mate-pair template.
    """

    UNPAIRED = 0
    R1 = 1
    R2 = 2


class PairOrientation(IntEnum):
    r"""Expected library mate-pair strand orientation encoded in [`ReadInfo`][baclib.seq.reads.ReadInfo].

    Attributes:
        NONE: Unpaired or single-molecule library without mate orientation constraints.
        FR: Inward-facing paired-end library (Illumina / BGI / Element).
        RF: Outward-facing mate-pair / jumping library.
        FF: Tandem same-strand paired library.
    """

    NONE = 0
    FR = 1
    RF = 2
    FF = 3


class ReadChemistry(IntEnum):
    r"""Sequencing platform and chemistry class encoded in [`ReadInfo`][baclib.seq.reads.ReadInfo].

    Captures both read-length regime (short vs. long) and error-profile family (substitution-dominated
    vs. homopolymer/indel-prone) for downstream seeders, pseudoaligners, and mappers.
    """

    UNKNOWN = 0
    ILLUMINA = 1
    BGI = 2
    ELEMENT = 3
    ION_TORRENT = 4
    ONT = 5
    ONT_DUPLEX = 6
    PACBIO_CLR = 7
    PACBIO_HIFI = 8
    SANGER = 9

    @property
    def is_long_default(self) -> bool:
        r"""Whether this chemistry produces long reads by default (ONT, ONT Duplex, PacBio CLR, PacBio HiFi)."""
        return self in (
            ReadChemistry.ONT,
            ReadChemistry.ONT_DUPLEX,
            ReadChemistry.PACBIO_CLR,
            ReadChemistry.PACBIO_HIFI,
        )


class ReadInfo(BitPacked, total_bits=32):
    r"""32-bit bit-packed metadata word stored per read in [`Reads.infos`][baclib.seq.reads.Reads].

    Synchronized with `rust/src/hash/colors/pseudoalign.rs` (4 bytes per read).

    Attributes:
        MATE: 2-bit template mate role (bits 0-1, [`ReadMate`][baclib.seq.reads.ReadMate]).
        ORIENTATION: 2-bit pair orientation (bits 2-3, [`PairOrientation`][baclib.seq.reads.PairOrientation]).
        CHEMISTRY: 4-bit platform/chemistry code (bits 4-7, [`ReadChemistry`][baclib.seq.reads.ReadChemistry]).
        IS_LONG: 1-bit long-read regime flag (bit 8).
        RUN_ID: 7-bit source run index (bits 9-15, 0 to 127) into `Reads.run_names`.
        PAIR_TAG: 16-bit cycling non-zero template tag (bits 16-31, 1 to 65535) linking adjacent
            (R1, R2) mates, or 0 for unpaired/orphaned reads.
    """

    __slots__ = ()
    MATE = BitField(shift=0, width=2)
    ORIENTATION = BitField(shift=2, width=2)
    CHEMISTRY = BitField(shift=4, width=4)
    IS_LONG = BitField(shift=8, width=1)
    RUN_ID = BitField(shift=9, width=7)
    PAIR_TAG = BitField(shift=16, width=16)

    @property
    def mate(self) -> ReadMate:
        r"""Template mate role as a [`ReadMate`][baclib.seq.reads.ReadMate]."""
        return ReadMate(ReadInfo.MATE.extract(self))

    @property
    def orientation(self) -> PairOrientation:
        r"""Expected pair orientation as a [`PairOrientation`][baclib.seq.reads.PairOrientation]."""
        return PairOrientation(ReadInfo.ORIENTATION.extract(self))

    @property
    def chemistry(self) -> ReadChemistry:
        r"""Sequencing chemistry and platform as a [`ReadChemistry`][baclib.seq.reads.ReadChemistry]."""
        return ReadChemistry(ReadInfo.CHEMISTRY.extract(self))

    @property
    def is_long(self) -> bool:
        r"""Whether this read belongs to a long-read regime."""
        return bool(ReadInfo.IS_LONG.extract(self))

    @property
    def run_id(self) -> int:
        r"""0-based run/file provenance index (0 to 127) into `Reads.run_names`."""
        return ReadInfo.RUN_ID.extract(self)

    @property
    def pair_tag(self) -> int:
        r"""16-bit cycling template tag (0 for unpaired/orphaned, 1 to 65535 for paired)."""
        return ReadInfo.PAIR_TAG.extract(self)

    @classmethod
    def encode_base(
        cls,
        *,
        mate: ReadMate = ReadMate.UNPAIRED,
        orientation: PairOrientation = PairOrientation.NONE,
        chemistry: ReadChemistry = ReadChemistry.UNKNOWN,
        is_long: bool | None = None,
        run_id: int = 0,
        pair_tag: int = 0,
    ) -> int:
        r"""Encode read metadata fields into a single 32-bit `ReadInfo` unsigned integer word."""
        chem = ReadChemistry(chemistry)
        long_bit = int(chem.is_long_default if is_long is None else bool(is_long))
        return (
            cls.MATE.pack(int(ReadMate(mate)))
            | cls.ORIENTATION.pack(int(PairOrientation(orientation)))
            | cls.CHEMISTRY.pack(int(chem))
            | cls.IS_LONG.pack(long_bit)
            | cls.RUN_ID.pack(int(run_id))
            | cls.PAIR_TAG.pack(int(pair_tag))
        )

    @classmethod
    def make_paired_infos(
        cls,
        n_pairs: int,
        *,
        base_pair_index: int = 0,
        orientation: PairOrientation = PairOrientation.FR,
        chemistry: ReadChemistry = ReadChemistry.UNKNOWN,
        is_long: bool | None = None,
        run_id: int = 0,
    ) -> Types.UInt32Array:
        r"""Build a `2 * n_pairs` interleaved (R1, R2) `ReadInfo` array with cycling `PAIR_TAG` values."""
        if n_pairs <= 0:
            return Types.EMPTY_U32
        tags = (1 + ((np.arange(n_pairs, dtype=np.uint64) + np.uint64(base_pair_index)) % np.uint64(65535))).astype(
            np.uint32
        )
        shifted_tags = cls.PAIR_TAG.pack_array(tags)
        b1 = np.uint32(
            cls.encode_base(
                mate=ReadMate.R1,
                orientation=orientation,
                chemistry=chemistry,
                is_long=is_long,
                run_id=run_id,
            )
        )
        b2 = np.uint32(
            cls.encode_base(
                mate=ReadMate.R2,
                orientation=orientation,
                chemistry=chemistry,
                is_long=is_long,
                run_id=run_id,
            )
        )
        out = np.empty(n_pairs * 2, dtype=np.uint32)
        out[0::2] = b1 | shifted_tags
        out[1::2] = b2 | shifted_tags
        return out

    @classmethod
    def intact_pair_starts(cls, infos: Types.UInt32Array) -> Types.BoolArray:
        r"""Return a mask of length `max(len(infos) - 1, 0)` flagging every index `i` where `(i, i + 1)` is a live (R1, R2) pair."""
        if len(infos) < 2:
            return Types.EMPTY_BOOL
        mates = cls.MATE.extract_array(infos)
        tags = cls.PAIR_TAG.extract_array(infos)
        return (
            (mates[:-1] == np.uint32(ReadMate.R1))
            & (mates[1:] == np.uint32(ReadMate.R2))
            & (tags[:-1] != 0)
            & (tags[:-1] == tags[1:])
        )

    @classmethod
    def clear_orphaned_pair_tags(cls, infos: Types.UInt32Array, indices: Types.Int32Array) -> Types.UInt32Array:
        r"""Slice `infos[indices]` and clear `PAIR_TAG` to 0 on any read whose adjacent mate was dropped or separated."""
        if len(indices) == 0:
            return Types.EMPTY_U32
        sub = infos[indices]
        if not bool(np.any(cls.PAIR_TAG.extract_array(sub))):
            return sub
        clear_mask = np.uint32(~cls.PAIR_TAG.mask & 0xFFFFFFFF)
        if len(sub) == 1:
            return sub & clear_mask
        adj_same = (indices[:-1] + 1 == indices[1:]) & cls.intact_pair_starts(sub)
        keep_tag = np.zeros(len(sub), dtype=np.bool_)
        keep_tag[:-1] |= adj_same
        keep_tag[1:] |= adj_same
        return np.where(keep_tag, sub, sub & clear_mask)


# Read Cursor & Unified Reads Batch ------------------------------------------------------------------------------------
class Read(Seq["Reads"]):
    r"""Immutable zero-copy cursor over a single quality-scored read in a [`Reads`][baclib.seq.reads.Reads] batch.

    Extends [`Seq`][baclib.seq.models.Seq] with a base-aligned `qual` property, the bit-packed
    [`ReadInfo`][baclib.seq.reads.ReadInfo] word (`info`, exposing `mate`, `orientation`,
    `chemistry`, `is_long`, `run_id`, and `pair_tag`), `run_name`, and `is_paired`.
    """

    __slots__ = ()
    _batch: Reads
    info: Column[ReadInfo] = Column("infos", ReadInfo)

    def __init__(
        self,
        id: bytes,
        seq: Types.UInt8Array | bytes,
        qual: Types.UInt8Array | bytes,
        *,
        mate: ReadMate = ReadMate.UNPAIRED,
        orientation: PairOrientation = PairOrientation.NONE,
        chemistry: ReadChemistry = ReadChemistry.UNKNOWN,
        is_long: bool | None = None,
        run_id: int = 0,
        run_name: bytes | str | None = None,
    ) -> None:
        seq_arr = self._coerce_u8(seq)
        qual_arr = self._coerce_u8(qual)
        if len(seq_arr) != len(qual_arr):
            raise ValueError(f"Read seq length ({len(seq_arr)}) must match qual length ({len(qual_arr)}).")
        word = ReadInfo.encode_base(
            mate=mate,
            orientation=orientation,
            chemistry=chemistry,
            is_long=is_long,
            run_id=run_id,
        )
        self._bind_batch(
            Reads(
                ids=self._single_id_array(id),
                seqs=seq_arr,
                offsets=np.array([0], dtype=np.int32),
                lengths=np.array([len(seq_arr)], dtype=np.int32),
                quals=qual_arr,
                infos=np.array([word], dtype=np.uint32),
                run_names=Reads.coerce_run_names(run_name),
            ),
            0,
        )

    @property
    def qual(self) -> Types.UInt8Array:
        r"""Zero-copy numeric [Phred quality score](https://en.wikipedia.org/wiki/Phred_quality_score) view (0 to 93)."""
        off = int(self._batch.offsets[self._index])
        return self._batch.quals[off : off + int(self._batch.lengths[self._index])]

    @property
    def run_name(self) -> bytes:
        r"""Provenance name from `Reads.run_names[self.info.run_id]`, or `b""` if unnamed."""
        rn = self._batch.run_names
        rid = self.info.run_id
        return bytes(rn[rid]) if 0 <= rid < len(rn) else b""

    @property
    def is_paired(self) -> bool:
        r"""Whether this read currently has an intact adjacent mate in its parent `Reads` batch."""
        infos = self._batch.infos
        idx = self._index
        w = int(infos[idx])
        tag = ReadInfo.PAIR_TAG.extract(w)
        if tag == 0:
            return False
        m = ReadInfo.MATE.extract(w)
        if m == ReadMate.R1 and idx + 1 < len(infos):
            w2 = int(infos[idx + 1])
            return ReadInfo.MATE.extract(w2) == ReadMate.R2 and ReadInfo.PAIR_TAG.extract(w2) == tag
        if m == ReadMate.R2 and idx > 0:
            w1 = int(infos[idx - 1])
            return ReadInfo.MATE.extract(w1) == ReadMate.R1 and ReadInfo.PAIR_TAG.extract(w1) == tag
        return False


class Reads(Seqs[Read]):
    r"""Ragged Structure-of-Arrays (SoA) batch of sequencing reads for a single sample or hybrid run set.

    Subclasses [`Seqs`][baclib.seq.models.Seqs] with a base-aligned flat `quals` tape storing
    numeric [Phred quality scores](https://en.wikipedia.org/wiki/Phred_quality_score)
    $Q_j \in [0, 93]$ ($Q_j = -10 \log_{10} P_{\mathrm{err}, j}$), a per-read 32-bit
    [`ReadInfo`][baclib.seq.reads.ReadInfo] column (`infos`) encoding mate role, pair orientation,
    sequencing chemistry, long/short regime, run ID, and adjacent mate linkage, and a shared
    `run_names` table for multi-file provenance.

    Because `Reads` subclasses `Seqs`, single-end, lockstep paired-end (R1, R2), orphan-filtered,
    and hybrid short/long sample batches pass through every `Tool[Seqs, ...]` in baclib (seeders,
    sketchers, aligners, pileup/variant callers,
    [`Pseudoaligner`][baclib.seq.kmers.seeds.Pseudoaligner], and `.bacz`
    [`BatchStore`][baclib.io.store.BatchStore]).

    Attributes:
        quals: Flat contiguous numeric Phred quality scores (0 to 93) aligned byte-for-byte with
            inherited `seqs` (`len(quals) == len(seqs)`).
        infos: Per-read bit-packed [`ReadInfo`][baclib.seq.reads.ReadInfo] words
            (`len(infos) == len(offsets)`).
        run_names: Shared table naming source runs 0 to $K - 1$ referenced by `ReadInfo.RUN_ID`.
        PHRED_ERR_LUT: Read-only 256-entry lookup table mapping numeric Phred scores to error
            probabilities $10^{-Q / 10}$.

    References:
        - Ewing, B., & Green, P. (1998). Base-calling of automated sequencer traces using Phred.
          II. Error probabilities. *Genome Research*, 8(3), 186-194.
        - Edgar, R. C., & Flyvbjerg, H. (2015). Error filtering, pair assembly and error correction
          for next-generation sequencing reads. *Bioinformatics*, 31(21), 3476-3482.

    Examples:
        Construct reads from [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) Phred+33 ASCII
        qualities, reverse-complement sequences and qualities jointly, and filter by expected
        error count:

        ```python
        import numpy as np
        from baclib.seq.reads import Reads, ReadTrimmer

        reads = Reads.from_parts(
            [b"read_hq", b"read_lq"],
            [b"ATGCGCTA", b"ATGCGCTA"],
            [b"IIIIIHHH", b"!!######"],
            phred_offset=33,
        )
        rc = reads.reverse_complement()
        assert bytes(rc[0].seq) == b"TAGCGCAT"
        assert np.array_equal(rc[0].qual, reads[0].qual[::-1])
        clean = ReadTrimmer(mode="none", min_mean_qual=30.0, max_expected_errors=0.05)(reads)
        assert len(clean) == 1 and bytes(clean[0].id) == b"read_hq"
        ```
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("seqs", "quals")
    _shared_fields: ClassVar[tuple[str, ...]] = ("run_names",)
    _view_type: ClassVar[type[Any] | None] = Read
    PHRED_ERR_LUT: ClassVar[Types.Float64Array] = Types.locked(10.0 ** (-np.arange(256, dtype=np.float64) / 10.0))

    quals: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    infos: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    run_names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)

    def __post_init__(self) -> None:
        r"""Validate `quals` and `infos` alignment, initializing empty `infos` to zeros."""
        if len(self.quals) != len(self.seqs):
            raise ValueError(f"Reads.quals length ({len(self.quals)}) must match seqs length ({len(self.seqs)}).")
        n = len(self.offsets)
        if len(self.infos) == 0 and n > 0:
            object.__setattr__(self, "infos", np.zeros(n, dtype=np.uint32))
        elif len(self.infos) != n:
            raise ValueError(f"Reads.infos length ({len(self.infos)}) must match offsets length ({n}).")

    @staticmethod
    def coerce_run_names(
        run_name: bytes | str | Sequence[bytes | str] | Types.BytesArray | None,
    ) -> Types.BytesArray:
        r"""Coerce an optional run name or sequence of run names into a contiguous fixed-width `BytesArray`."""
        if run_name is None:
            return Types.EMPTY_BYTES
        if isinstance(run_name, (bytes, bytearray, memoryview)):
            raw = bytes(run_name)
            return np.array([raw], dtype=f"|S{max(len(raw), 1)}")
        if isinstance(run_name, str):
            raw = run_name.encode("utf-8")
            return np.array([raw], dtype=f"|S{max(len(raw), 1)}")
        if isinstance(run_name, np.ndarray) and run_name.dtype.kind == "S":
            arr = np.ascontiguousarray(run_name).ravel()
            return arr.astype("|S1") if arr.dtype.itemsize == 0 else arr
        items = [r.encode("utf-8") if isinstance(r, str) else bytes(r) for r in run_name]
        if not items:
            return Types.EMPTY_BYTES
        arr = np.array(items, dtype="S")
        return arr.astype("|S1") if arr.dtype.itemsize == 0 else arr

    @staticmethod
    def strip_mate_suffix(raw_id: bytes) -> bytes:
        r"""Strip a trailing `b"/1"`, `b"/2"`, `b".1"`, or `b".2"` mate suffix when present (leaving stems of length >= 1)."""
        if len(raw_id) >= 3 and raw_id[-2] in (47, 46) and raw_id[-1] in (49, 50):
            return raw_id[:-2]
        return raw_id

    @staticmethod
    def mates_match_bytes(id1: bytes, id2: bytes) -> bool:
        r"""Return `True` if two truncated read IDs match directly or up to `b"/1"`/`b"/2"` or `b".1"`/`b".2"` suffixes."""
        if id1 == id2:
            return True
        if id1.endswith(b"/1") and id2.endswith(b"/2") and len(id1) > 2 and id1[:-2] == id2[:-2]:
            return True
        return bool(id1.endswith(b".1") and id2.endswith(b".2") and len(id1) > 2 and id1[:-2] == id2[:-2])

    @classmethod
    def from_seqs(
        cls,
        seqs: Seqs[Any],
        *,
        default_qual: int = 40,
        chemistry: ReadChemistry | None = None,
        is_long: bool | None = None,
        run_name: bytes | str | None = None,
    ) -> Self:
        r"""Promote a [`Seqs`][baclib.seq.models.Seqs] batch into `Reads` with uniform [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) quality and metadata.

        When `seqs` is already a `Reads` batch, preserves existing qualities, pairing metadata, and
        run provenance, updating only explicitly provided `chemistry`, `is_long`, or `run_name`
        fields.
        """
        rn = cls.coerce_run_names(run_name)
        if isinstance(seqs, cls):
            if chemistry is None and is_long is None and run_name is None:
                return seqs
            infos = seqs.infos
            clear_bits = 0
            set_bits = 0
            if chemistry is not None:
                chem = ReadChemistry(chemistry)
                clear_bits |= ReadInfo.CHEMISTRY.mask
                set_bits |= ReadInfo.CHEMISTRY.pack(int(chem))
                if is_long is None:
                    clear_bits |= ReadInfo.IS_LONG.mask
                    set_bits |= ReadInfo.IS_LONG.pack(int(chem.is_long_default))
            if is_long is not None:
                clear_bits |= ReadInfo.IS_LONG.mask
                set_bits |= ReadInfo.IS_LONG.pack(int(bool(is_long)))
            if run_name is not None:
                clear_bits |= ReadInfo.RUN_ID.mask
            if clear_bits != 0:
                keep_mask = np.uint32(~clear_bits & 0xFFFFFFFF)
                infos = (infos & keep_mask) | np.uint32(set_bits)
            out_rn = rn if run_name is not None else seqs.run_names
            return seqs.replace(infos=infos, run_names=out_rn)
        eff_chem = ReadChemistry.UNKNOWN if chemistry is None else ReadChemistry(chemistry)
        base_word = ReadInfo.encode_base(chemistry=eff_chem, is_long=is_long)
        q_val = np.uint8(min(max(int(default_qual), 0), 93))
        infos = np.full(len(seqs), np.uint32(base_word), dtype=np.uint32)
        s, e = seqs.active_bounds
        if s == 0 and e == len(seqs.seqs):
            return cls(
                ids=seqs.ids,
                seqs=seqs.seqs,
                offsets=seqs.offsets,
                lengths=seqs.lengths,
                quals=np.full(len(seqs.seqs), q_val, dtype=np.uint8),
                infos=infos,
                run_names=rn,
            )
        re_offs = cls.lengths_to_offsets(seqs.lengths)
        return cls(
            ids=seqs.ids,
            seqs=seqs.seqs[s:e],
            offsets=re_offs,
            lengths=seqs.lengths,
            quals=np.full(e - s, q_val, dtype=np.uint8),
            infos=infos,
            run_names=rn,
        )

    @classmethod
    def from_parts(
        cls,
        ids: Sequence[bytes] | Types.BytesArray,
        seq_parts: Sequence[bytes],
        qual_parts: Sequence[bytes | Types.UInt8Array] | None = None,
        *,
        infos: Types.UInt32Array | None = None,
        chemistry: ReadChemistry = ReadChemistry.UNKNOWN,
        is_long: bool | None = None,
        run_name: bytes | str | None = None,
        normalize: bool = False,
        uppercase: bool = True,
        phred_offset: int = 0,
        default_qual: int = 40,
    ) -> Self:
        r"""Pack aligned `ids`, `seq_parts`, `qual_parts`, and optional `ReadInfo` metadata into a `Reads` batch."""
        base = Seqs.from_parts(ids, seq_parts, normalize=normalize, uppercase=uppercase)
        rn = cls.coerce_run_names(run_name)
        if qual_parts is None:
            out = cls.from_seqs(
                base, default_qual=default_qual, chemistry=chemistry, is_long=is_long, run_name=run_name
            )
            return out if infos is None else out.replace(infos=infos)
        if len(qual_parts) != len(seq_parts):
            raise ValueError(f"qual_parts length ({len(qual_parts)}) must match seq_parts length ({len(seq_parts)}).")
        if len(base) == 0:
            return cls.empty().replace(run_names=rn)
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
        if infos is None:
            word = np.uint32(ReadInfo.encode_base(chemistry=chemistry, is_long=is_long))
            info_arr = np.full(len(base), word, dtype=np.uint32)
        else:
            info_arr = infos
        return cls(
            ids=base.ids,
            seqs=base.seqs,
            offsets=base.offsets,
            lengths=base.lengths,
            quals=quals,
            infos=info_arr,
            run_names=rn,
        )

    @classmethod
    def from_paired(
        cls,
        r1: Seqs[Any],
        r2: Seqs[Any],
        *,
        default_qual: int = 40,
        orientation: PairOrientation = PairOrientation.FR,
        chemistry: ReadChemistry = ReadChemistry.UNKNOWN,
        is_long: bool | None = None,
        run_name: bytes | str | None = None,
        validate_mates: bool = True,
    ) -> Self:
        r"""Interleave equal-length `r1` and `r2` batches into lockstep paired `Reads` with shared `PAIR_TAG` values.

        Validates mate-ID synchronization (allowing identical IDs, `b"/1"`/`b"/2"`, or
        `b".1"`/`b".2"` pairs) and strips trailing `b"/1"`, `b"/2"`, `b".1"`, and `b".2"` suffixes
        so both mates share one canonical template identifier.

        Args:
            r1: Forward (R1) read or sequence batch.
            r2: Reverse (R2) read or sequence batch of equal length.
            default_qual: Uniform [Phred quality score](https://en.wikipedia.org/wiki/Phred_quality_score)
                used when promoting plain `Seqs` without qualities.
            orientation: Expected library mate orientation.
            chemistry: Sequencing platform and chemistry class.
            is_long: Explicit long-read flag (`None` uses `chemistry.is_long_default`).
            run_name: Run/lane provenance label stored in `Reads.run_names`.
            validate_mates: When `True`, verify that `r1[i].id` and `r2[i].id` match.

        Returns:
            Interleaved `Reads` batch of length `2 * len(r1)` in lockstep (R1, R2) order.

        Raises:
            ValueError: If `len(r1) != len(r2)` or any pair fails mate-ID validation.
        """
        b1 = cls.from_seqs(r1, default_qual=default_qual)
        b2 = cls.from_seqs(r2, default_qual=default_qual)
        n = len(b1)
        if len(b2) != n:
            raise ValueError(f"Paired R1 ({n}) and R2 ({len(b2)}) batches must have equal length.")
        rn = cls.coerce_run_names(run_name)
        if n == 0:
            return cls.empty().replace(run_names=rn)

        # Vectorized 2D uint8 mate ID validation and suffix stripping
        w1 = max(b1.ids.dtype.itemsize, 1)
        w2 = max(b2.ids.dtype.itemsize, 1)
        w = max(w1, w2)
        m1 = b1.ids.view(np.uint8).reshape(n, w1)
        m2 = b2.ids.view(np.uint8).reshape(n, w2)
        nz1 = m1 != 0
        nz2 = m2 != 0
        len1 = np.where(np.any(nz1, axis=1), w1 - np.argmax(nz1[:, ::-1], axis=1), 0)
        len2 = np.where(np.any(nz2, axis=1), w2 - np.argmax(nz2[:, ::-1], axis=1), 0)

        rows = np.arange(n)
        has3_1 = len1 >= 3
        has3_2 = len2 >= 3
        c1_prev = m1[rows, np.maximum(len1 - 2, 0)]
        c1_last = m1[rows, np.maximum(len1 - 1, 0)]
        c2_prev = m2[rows, np.maximum(len2 - 2, 0)]
        c2_last = m2[rows, np.maximum(len2 - 1, 0)]

        strip1 = has3_1 & ((c1_prev == 47) | (c1_prev == 46)) & ((c1_last == 49) | (c1_last == 50))
        strip2 = has3_2 & ((c2_prev == 47) | (c2_prev == 46)) & ((c2_last == 49) | (c2_last == 50))

        out_mat = np.zeros((2 * n, w), dtype=np.uint8)
        view1 = out_mat[0::2]
        view2 = out_mat[1::2]
        view1[:, :w1] = m1
        view2[:, :w2] = m2

        exact_eq = np.all(view1 == view2, axis=1) if validate_mates else None
        if bool(np.any(strip1)):
            r1_s = rows[strip1]
            l1_s = len1[strip1]
            view1[r1_s, l1_s - 2] = 0
            view1[r1_s, l1_s - 1] = 0
        if bool(np.any(strip2)):
            r2_s = rows[strip2]
            l2_s = len2[strip2]
            view2[r2_s, l2_s - 2] = 0
            view2[r2_s, l2_s - 1] = 0

        if validate_mates:
            assert exact_eq is not None
            suf1_slash1 = has3_1 & (c1_prev == 47) & (c1_last == 49)
            suf2_slash2 = has3_2 & (c2_prev == 47) & (c2_last == 50)
            suf1_dot1 = has3_1 & (c1_prev == 46) & (c1_last == 49)
            suf2_dot2 = has3_2 & (c2_prev == 46) & (c2_last == 50)
            pair_suf = (len1 == len2) & ((suf1_slash1 & suf2_slash2) | (suf1_dot1 & suf2_dot2))
            ok = exact_eq.copy()
            need_stem = (~ok) & pair_suf
            if bool(np.any(need_stem)):
                ok[need_stem] = np.all(view1[need_stem] == view2[need_stem], axis=1)
            if not bool(np.all(ok)):
                bad_i = int(np.flatnonzero(~ok)[0])
                raise ValueError(
                    f"Paired mate ID mismatch at pair {bad_i}: {bytes(b1.ids[bad_i])!r} vs {bytes(b2.ids[bad_i])!r}."
                )

        new_len1 = np.where(strip1, len1 - 2, len1)
        new_len2 = np.where(strip2, len2 - 2, len2)
        out_w = max(int(np.max(new_len1)), int(np.max(new_len2)), 1)
        if out_w < w:
            out_mat = np.ascontiguousarray(out_mat[:, :out_w])
        id_arr = out_mat.view(f"|S{out_w}").reshape(2 * n)

        # Single-allocation interleaved seqs and quals assembly
        out_lens = np.empty(2 * n, dtype=np.int32)
        out_lens[0::2] = b1.lengths
        out_lens[1::2] = b2.lengths
        out_offs = cls.lengths_to_offsets(out_lens)
        s1, e1 = b1.active_bounds
        s2, e2 = b2.active_bounds
        n1_bp = int(np.sum(b1.lengths, dtype=np.int64))
        n2_bp = int(np.sum(b2.lengths, dtype=np.int64))
        total_bp = n1_bp + n2_bp
        if total_bp == 0:
            out_seqs = Types.EMPTY_U8
            out_quals = Types.EMPTY_U8
        else:
            out_seqs = np.empty(total_bp, dtype=np.uint8)
            out_quals = np.empty(total_bp, dtype=np.uint8)
            packed1 = (e1 - s1 == n1_bp) and (
                n == 1 or bool(np.all(b1.offsets[1:] == b1.offsets[:-1] + b1.lengths[:-1]))
            )
            packed2 = (e2 - s2 == n2_bp) and (
                n == 1 or bool(np.all(b2.offsets[1:] == b2.offsets[:-1] + b2.lengths[:-1]))
            )
            l1_0 = int(b1.lengths[0])
            l2_0 = int(b2.lengths[0])
            uniform = (
                packed1
                and packed2
                and n1_bp == n * l1_0
                and n2_bp == n * l2_0
                and bool(np.all(b1.lengths == l1_0))
                and bool(np.all(b2.lengths == l2_0))
            )
            if uniform:
                s_2d = out_seqs.reshape(n, l1_0 + l2_0)
                q_2d = out_quals.reshape(n, l1_0 + l2_0)
                if l1_0 > 0:
                    s_2d[:, :l1_0] = b1.seqs[s1:e1].reshape(n, l1_0)
                    q_2d[:, :l1_0] = b1.quals[s1:e1].reshape(n, l1_0)
                if l2_0 > 0:
                    s_2d[:, l1_0:] = b2.seqs[s2:e2].reshape(n, l2_0)
                    q_2d[:, l1_0:] = b2.quals[s2:e2].reshape(n, l2_0)
            else:
                is_r1 = (cls.expand_offsets_u32(out_offs, out_lens) & np.uint32(1)) == 0
                if packed1:
                    out_seqs[is_r1] = b1.seqs[s1:e1]
                    out_quals[is_r1] = b1.quals[s1:e1]
                else:
                    idx1 = Native.ragged_expand_indices(
                        b1.offsets, cls.lengths_to_offsets(b1.lengths), b1.lengths, np.arange(n, dtype=np.int32), n1_bp
                    )
                    out_seqs[is_r1] = b1.seqs[idx1]
                    out_quals[is_r1] = b1.quals[idx1]
                if packed2:
                    out_seqs[~is_r1] = b2.seqs[s2:e2]
                    out_quals[~is_r1] = b2.quals[s2:e2]
                else:
                    idx2 = Native.ragged_expand_indices(
                        b2.offsets, cls.lengths_to_offsets(b2.lengths), b2.lengths, np.arange(n, dtype=np.int32), n2_bp
                    )
                    out_seqs[~is_r1] = b2.seqs[idx2]
                    out_quals[~is_r1] = b2.quals[idx2]

        pair_infos = ReadInfo.make_paired_infos(
            n,
            orientation=orientation,
            chemistry=chemistry,
            is_long=is_long,
        )
        return cls(
            ids=id_arr,
            seqs=out_seqs,
            offsets=out_offs,
            lengths=out_lens,
            quals=out_quals,
            infos=pair_infos,
            run_names=rn,
        )

    # Bit-Packed Metadata Properties & Selectors -----------------------------------------------------------------------
    @property
    def mates(self) -> Types.UInt8Array:
        r"""Per-read [`ReadMate`][baclib.seq.reads.ReadMate] codes."""
        return ReadInfo.MATE.extract_array(self.infos).astype(np.uint8)

    @property
    def orientations(self) -> Types.UInt8Array:
        r"""Per-read [`PairOrientation`][baclib.seq.reads.PairOrientation] codes."""
        return ReadInfo.ORIENTATION.extract_array(self.infos).astype(np.uint8)

    @property
    def chemistries(self) -> Types.UInt8Array:
        r"""Per-read [`ReadChemistry`][baclib.seq.reads.ReadChemistry] codes."""
        return ReadInfo.CHEMISTRY.extract_array(self.infos).astype(np.uint8)

    @property
    def run_ids(self) -> Types.UInt8Array:
        r"""Per-read 7-bit run provenance indices (0 to 127) into `self.run_names`."""
        return ReadInfo.RUN_ID.extract_array(self.infos).astype(np.uint8)

    @property
    def is_long_mask(self) -> Types.BoolArray:
        r"""Per-read boolean mask flagging long-read records (`ReadInfo.IS_LONG`)."""
        return ReadInfo.IS_LONG.extract_array(self.infos) != 0

    @property
    def pair_mask(self) -> Types.BoolArray:
        r"""Per-read boolean mask flagging reads participating in an intact adjacent (R1, R2) pair."""
        n = len(self)
        if n < 2:
            return np.zeros(n, dtype=np.bool_)
        starts = ReadInfo.intact_pair_starts(self.infos)
        mask = np.zeros(n, dtype=np.bool_)
        mask[:-1] |= starts
        mask[1:] |= starts
        return mask

    @property
    def n_pairs(self) -> int:
        r"""Number of intact adjacent (R1, R2) template pairs in this batch."""
        return int(np.count_nonzero(ReadInfo.intact_pair_starts(self.infos)))

    @property
    def n_templates(self) -> int:
        r"""Total number of physical DNA templates (intact pairs counted once plus unpaired/orphan reads)."""
        return len(self) - self.n_pairs

    @property
    def r1(self) -> Self:
        r"""Sub-batch of forward (R1) mates from intact pairs, ordered 1-to-1 with `self.r2`."""
        if len(self) < 2:
            return self._empty_preserving_shared()
        starts = np.flatnonzero(ReadInfo.intact_pair_starts(self.infos)).astype(np.int32)
        return self._get_slice(starts)

    @property
    def r2(self) -> Self:
        r"""Sub-batch of reverse (R2) mates from intact pairs, ordered 1-to-1 with `self.r1`."""
        if len(self) < 2:
            return self._empty_preserving_shared()
        starts = np.flatnonzero(ReadInfo.intact_pair_starts(self.infos)).astype(np.int32)
        return self._get_slice(starts + np.int32(1))

    @property
    def paired(self) -> Self:
        r"""Sub-batch retaining only intact adjacent (R1, R2) paired templates."""
        mask = self.pair_mask
        return self if bool(np.all(mask)) else self._get_slice(mask)

    @property
    def unpaired(self) -> Self:
        r"""Sub-batch retaining only single-end, long-read, and orphaned singleton reads."""
        mask = ~self.pair_mask
        return self if bool(np.all(mask)) else self._get_slice(mask)

    def select_templates(
        self,
        selection: Types.BoolArray | Types.Int32Array | Types.UInt32Array | Types.Int64Array | Sequence[int | bool],
    ) -> Self:
        r"""Select complete physical templates (expanding hit mates to intact (R1, R2) pairs).

        Accepts either a boolean mask of length `len(self)` or a sequence/array of read indices
        (such as `ReadMappings.query_indices`, which may be unsorted or contain duplicate
        multi-mapping hits). Whenever either mate of an intact adjacent (R1, R2) pair is selected,
        both mates are retained in lockstep (R1, R2) order with their `PAIR_TAG` preserved;
        unpaired, long, and already-orphaned reads are retained iff directly selected.

        Args:
            selection: Boolean mask of length `len(self)` or integer indices referencing rows in
                `self`.

        Returns:
            Deduplicated sub-batch of `Self` preserving original row order and intact mate pairing.

        Raises:
            ValueError: If `selection` is not 1D or a boolean mask length disagrees with `len(self)`.
            IndexError: If any integer index is out of bounds for `len(self)`.
            TypeError: If `selection` has an unsupported dtype.
        """
        n = len(self)
        arr = np.asarray(selection)
        if arr.ndim != 1:
            raise ValueError(f"selection must be 1D, got shape {arr.shape}.")
        if arr.dtype.kind == "b":
            if len(arr) != n:
                raise ValueError(f"Boolean selection mask length ({len(arr)}) must match len(reads) ({n}).")
            if n == 0:
                return self._empty_preserving_shared()
            keep: Types.BoolArray = arr.copy()
        elif arr.dtype.kind in ("i", "u") or len(arr) == 0:
            if len(arr) == 0:
                return self._empty_preserving_shared()
            if n == 0:
                raise IndexError("Read index out of bounds for empty Reads batch.")
            idx = arr.astype(np.int64, copy=False)
            if arr.dtype.kind == "i" and bool(np.any(idx < 0)):
                idx = np.where(idx < 0, idx + n, idx)
            if int(np.min(idx)) < 0 or int(np.max(idx)) >= n:
                raise IndexError(f"Read index out of bounds for Reads batch of length {n}.")
            keep = np.zeros(n, dtype=np.bool_)
            keep[idx] = True
        else:
            raise TypeError(f"selection must be a 1D boolean mask or integer index array, got dtype {arr.dtype}.")

        if n >= 2:
            starts = ReadInfo.intact_pair_starts(self.infos)
            hit_pair = starts & (keep[:-1] | keep[1:])
            keep[:-1] |= hit_pair
            keep[1:] |= hit_pair

        if not bool(np.any(keep)):
            return self._empty_preserving_shared()
        return self if bool(np.all(keep)) else self._get_slice(keep)

    # Slicing, Multi-Run Concatenation, & Quality Operations -----------------------------------------------------------
    def _get_slice(self, item: slice | np.ndarray[Any, Any] | list[Any]) -> Self:
        if isinstance(item, slice) and item.step in (None, 1):
            return super()._get_slice(item)
        indices = self._normalize_indices(item)
        sub = super()._get_slice(indices)
        if len(sub) == 0:
            return sub
        cleaned = ReadInfo.clear_orphaned_pair_tags(self.infos, indices)
        return sub if np.array_equal(cleaned, sub.infos) else sub.replace(infos=cleaned)

    @classmethod
    def concat(cls, batches: Iterable[Self]) -> Self:
        r"""Concatenate `Reads` batches, auto-merging distinct `run_names` and remapping 7-bit `RUN_ID`s."""
        all_b = list(batches)
        if not (batches_list := [b for b in all_b if len(b) > 0]):
            return all_b[0]._empty_preserving_shared() if all_b else cls.empty()
        if len(batches_list) == 1:
            return batches_list[0]

        first_rn = batches_list[0].run_names
        same_rn = all(np.array_equal(b.run_names, first_rn) for b in batches_list[1:])
        if same_rn:
            merged_rn = first_rn
            remapped_infos: list[Types.UInt32Array] = [b.infos for b in batches_list]
        else:
            name_to_id: dict[bytes, int] = {}
            merged_list: list[bytes] = []
            remapped_infos = []
            clear_run = np.uint32(~ReadInfo.RUN_ID.mask & 0xFFFFFFFF)
            for b in batches_list:
                rids = ReadInfo.RUN_ID.extract_array(b.infos)
                lut = np.zeros(128, dtype=np.uint32)
                if len(b.run_names) > 0:
                    for old_id, raw_n in enumerate(b.run_names):
                        key = bytes(raw_n)
                        if key not in name_to_id:
                            if len(merged_list) >= 128:
                                raise ValueError("Reads.concat supports at most 128 distinct run_names per sample.")
                            name_to_id[key] = len(merged_list)
                            merged_list.append(key)
                        lut[old_id] = np.uint32(ReadInfo.RUN_ID.pack(name_to_id[key]))
                else:
                    if b"" not in name_to_id:
                        if len(merged_list) >= 128:
                            raise ValueError("Reads.concat supports at most 128 distinct run_names per sample.")
                        name_to_id[b""] = len(merged_list)
                        merged_list.append(b"")
                    lut[:] = np.uint32(ReadInfo.RUN_ID.pack(name_to_id[b""]))
                remapped_infos.append((b.infos & clear_run) | lut[rids])
            merged_rn = cls.coerce_run_names(merged_list)

        out = super().concat(batches_list)
        infos_cat = np.concatenate(remapped_infos) if not same_rn else out.infos.copy()
        clear_tag = np.uint32(~ReadInfo.PAIR_TAG.mask & 0xFFFFFFFF)
        boundary_fixed = False
        pos = 0
        for idx in range(len(batches_list) - 1):
            b_prev, b_next = batches_list[idx], batches_list[idx + 1]
            pos += len(b_prev)
            w_prev, w_next = int(infos_cat[pos - 1]), int(infos_cat[pos])
            tag_prev = ReadInfo.PAIR_TAG.extract(w_prev)
            if (
                tag_prev != 0
                and ReadInfo.MATE.extract(w_prev) == ReadMate.R1
                and ReadInfo.MATE.extract(w_next) == ReadMate.R2
                and ReadInfo.PAIR_TAG.extract(w_next) == tag_prev
                and not cls.mates_match_bytes(bytes(b_prev.ids[-1]), bytes(b_next.ids[0]))
            ):
                if not infos_cat.flags.writeable:
                    infos_cat = infos_cat.copy()
                infos_cat[pos - 1] &= clear_tag
                infos_cat[pos] &= clear_tag
                boundary_fixed = True

        if same_rn and not boundary_fixed:
            return out
        return out.replace(infos=infos_cat, run_names=merged_rn)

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
        r"""Extract oriented read sub-sequences together with strand-aligned [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) qualities and metadata."""
        base = super().extract(indices, starts, ends, strands, new_ids=new_ids, alphabet=alphabet)
        if len(base) == 0:
            return self._empty_preserving_shared()
        out_q = NativeReads.reads_extract_quals(
            self.quals, self.offsets, self.lengths, indices, starts, ends, strands, base.offsets, base.lengths
        )
        idx_i32 = np.ascontiguousarray(indices, dtype=np.int32)
        out_infos = ReadInfo.clear_orphaned_pair_tags(self.infos, idx_i32)
        return Reads(
            ids=base.ids,
            seqs=base.seqs,
            offsets=base.offsets,
            lengths=base.lengths,
            quals=out_q,
            infos=out_infos,
            run_names=self.run_names,
        )

    def reverse_complement(self, alphabet: Alphabet = Alphabet.DNA) -> Reads:
        r"""Return a new `Reads` batch with sequences reverse-complemented and quality arrays reversed."""
        if (n := len(self)) == 0:
            return self._empty_preserving_shared()
        base = super().reverse_complement(alphabet=alphabet)
        out_q = NativeReads.reads_extract_quals(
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
        return Reads(
            ids=base.ids,
            seqs=base.seqs,
            offsets=base.offsets,
            lengths=base.lengths,
            quals=out_q,
            infos=self.infos,
            run_names=self.run_names,
        )

    @property
    def mean_quals(self) -> Types.Float32Array:
        r"""Per-read arithmetic mean [Phred quality score](https://en.wikipedia.org/wiki/Phred_quality_score) $\frac{1}{L_i}\sum_{j=0}^{L_i-1} Q_{i,j}$."""
        return NativeReads.reads_qc_stats(
            self.quals, self.offsets, self.lengths, self.PHRED_ERR_LUT, want_means=True, want_ees=False
        )[0]

    @property
    def expected_errors(self) -> Types.Float32Array:
        r"""Per-read expected base-call error count $E_i = \sum_{j=0}^{L_i-1} 10^{-Q_{i,j} / 10}$."""
        return NativeReads.reads_qc_stats(
            self.quals, self.offsets, self.lengths, self.PHRED_ERR_LUT, want_means=False, want_ees=True
        )[1]


# Streamable Read Quality Trimming & Filtering Tool --------------------------------------------------------------------
class ReadTrimmer(Tool[Reads, Reads]):
    r"""Fused [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) read quality trimmer and QC filter.

    Performs per-read coordinate trimming and post-trim quality filtering in a single parallel
    [Rayon](https://github.com/rayon-rs/rayon)/SIMD pass while preserving paired-end
    [`ReadInfo`][baclib.seq.reads.ReadInfo] provenance (clearing `PAIR_TAG` on surviving orphans
    when `keep_orphans=True`, or dropping both mates of incomplete pairs when
    `keep_orphans=False`). When every read passes unchanged, returns the original
    [`Reads`][baclib.seq.reads.Reads] batch zero-copy without allocating new buffers.

    Per-read trimming stages execute in deterministic order:
        1. Fixed hard crops (`crop_front`, `crop_tail`, `max_crop_length`).
        2. 2-color dark-cycle 3' poly-G tail stripping (`poly_g_min_len > 0`).
        3. Leading and trailing ambiguous N stripping (`trim_n=True`).
        4. Quality coordinate trimming (`mode` using `"mott"`, `"window"`, `"tails"`, or `"none"`).
        5. Post-trim length (`min_length`, `max_length`), mean
           [Phred quality](https://en.wikipedia.org/wiki/Phred_quality_score) (`min_mean_qual`),
           expected error (`max_expected_errors`), and internal N count (`max_n_count`) filtering.

    Pipes via `|` into downstream read engines (`ReadTrimmer() | Assembler()` or
    `ReadTrimmer() | mapper.bind_targets(index)`) and streams chunked
    [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) inputs out-of-core via `.stream()` and
    `.to_store()`.

    Attributes:
        mode: Quality trimming algorithm: `"mott"`
            ([Kadane's maximum-subarray](https://en.wikipedia.org/wiki/Maximum_subarray_problem)
            error-limit trimming), `"window"` (sliding-window 5'/3' cutting), `"tails"` (per-base
            end stripping), or `"none"` (skip quality coordinate trimming).
        trim_qual: Phred quality cutoff for quality trimming (0.0 disables quality coordinate
            trimming).
        window_size: Sliding window width in base pairs for `mode="window"`.
        cut_front: Whether to trim the 5' end in `"window"` and `"tails"` modes.
        cut_tail: Whether to trim the 3' end in `"window"` and `"tails"` modes.
        crop_front: Fixed number of 5' bases removed before quality trimming.
        crop_tail: Fixed number of 3' bases removed before quality trimming.
        max_crop_length: Hard cap on read length after front/tail cropping (`None` disables).
        trim_n: If `True`, strip leading and trailing N bases prior to quality trimming.
        poly_g_min_len: Minimum 3' poly-G tail length (0 disables; e.g., 10 for 2-color
            Illumina/Element dark-cycle tails).
        min_length: Minimum surviving trimmed length in base pairs ($\ge 1$).
        max_length: Maximum surviving trimmed length (`None` disables).
        min_mean_qual: Minimum post-trim arithmetic mean Phred quality.
        max_expected_errors: Maximum post-trim expected error sum (`None` disables).
        max_n_count: Maximum internal N base count after trimming (`None` disables).
        keep_orphans: If `True`, a passing mate whose partner fails QC survives as an unpaired
            singleton with `PAIR_TAG` cleared; if `False`, both mates are dropped.

    Examples:
        Trim low-quality 3' tails and 2-color poly-G artifacts while filtering short fragments:

        ```python
        from baclib.seq.reads import Reads, ReadTrimmer

        reads = Reads.from_parts(
            [b"r_clean", b"r_poly_g", b"r_poor"],
            [b"ACGTACGTACGT", b"ACGTACGTACGTGGGGGGGGGG", b"ACGTACGTACGT"],
            [b"IIIIIIIIIIII", b"IIIIIIIIIIIIIIIIIIIIII", b"############"],
            phred_offset=33,
        )
        trimmer = ReadTrimmer(mode="mott", trim_qual=20.0, poly_g_min_len=10, min_length=8)
        out = trimmer(reads)
        assert len(out) == 2
        assert bytes(out[0].seq) == b"ACGTACGTACGT"
        assert bytes(out[1].seq) == b"ACGTACGTACGT"
        ```
    """

    type Mode = Literal["mott", "window", "tails", "none"]
    _MODE_CODES: ClassVar[dict[str, int]] = {"none": 0, "mott": 1, "window": 2, "tails": 3}
    streamable: ClassVar[bool] = True

    mode: ReadTrimmer.Mode = "mott"
    trim_qual: float = 20.0
    window_size: int = 4
    cut_front: bool = True
    cut_tail: bool = True
    crop_front: int = 0
    crop_tail: int = 0
    max_crop_length: int | None = None
    trim_n: bool = True
    poly_g_min_len: int = 0
    min_length: int = 1
    max_length: int | None = None
    min_mean_qual: float = 0.0
    max_expected_errors: float | None = None
    max_n_count: int | None = None
    keep_orphans: bool = True

    def __post_init__(self) -> None:
        if self.mode not in self._MODE_CODES:
            raise ValueError(f"Unsupported ReadTrimmer mode={self.mode!r}; expected one of {tuple(self._MODE_CODES)}.")
        if float(self.trim_qual) < 0.0 or not np.isfinite(float(self.trim_qual)):
            raise ValueError(f"ReadTrimmer trim_qual must be finite and >= 0.0, got {self.trim_qual}.")
        if int(self.window_size) < 1:
            raise ValueError(f"ReadTrimmer window_size must be >= 1, got {self.window_size}.")
        if int(self.crop_front) < 0 or int(self.crop_tail) < 0:
            raise ValueError("ReadTrimmer crop_front and crop_tail must be >= 0.")
        if self.max_crop_length is not None and int(self.max_crop_length) < 1:
            raise ValueError(f"ReadTrimmer max_crop_length must be >= 1, got {self.max_crop_length}.")
        if int(self.poly_g_min_len) < 0:
            raise ValueError(f"ReadTrimmer poly_g_min_len must be >= 0, got {self.poly_g_min_len}.")
        if int(self.min_length) < 1:
            raise ValueError(f"ReadTrimmer min_length must be >= 1, got {self.min_length}.")
        if self.max_length is not None and int(self.max_length) < int(self.min_length):
            raise ValueError(f"ReadTrimmer max_length ({self.max_length}) must be >= min_length ({self.min_length}).")
        if float(self.min_mean_qual) < 0.0 or not np.isfinite(float(self.min_mean_qual)):
            raise ValueError(f"ReadTrimmer min_mean_qual must be finite and >= 0.0, got {self.min_mean_qual}.")
        if self.max_expected_errors is not None and (
            float(self.max_expected_errors) < 0.0 or not np.isfinite(float(self.max_expected_errors))
        ):
            raise ValueError(
                f"ReadTrimmer max_expected_errors must be finite and >= 0.0, got {self.max_expected_errors}."
            )
        if self.max_n_count is not None and int(self.max_n_count) < 0:
            raise ValueError(f"ReadTrimmer max_n_count must be >= 0, got {self.max_n_count}.")
        super().__post_init__()

    def __call__(self, reads: Reads, /) -> Reads:
        r"""Trim and filter `reads` in a single parallel [Rust](https://www.rust-lang.org/) pass.

        Args:
            reads: Input quality-scored [`Reads`][baclib.seq.reads.Reads] batch.

        Returns:
            Trimmed and QC-filtered [`Reads`][baclib.seq.reads.Reads] batch preserving `run_names`
            and synchronized `ReadInfo` pairing metadata (returning `reads` zero-copy when every
            read passes unmodified).
        """
        if len(reads) == 0:
            return reads
        status, n_kept, kept_idx, out_seqs, out_quals, out_offs, out_lens = NativeReads.reads_trim(
            reads,
            Reads.PHRED_ERR_LUT,
            mode_code=self._MODE_CODES[self.mode],
            trim_qual=float(self.trim_qual),
            window_size=int(self.window_size),
            cut_front=bool(self.cut_front),
            cut_tail=bool(self.cut_tail),
            crop_front=int(self.crop_front),
            crop_tail=int(self.crop_tail),
            max_crop_length=0 if self.max_crop_length is None else int(self.max_crop_length),
            trim_n=bool(self.trim_n),
            poly_g_min_len=int(self.poly_g_min_len),
            min_length=int(self.min_length),
            max_length=0 if self.max_length is None else int(self.max_length),
            min_mean_qual=float(self.min_mean_qual),
            max_ee=-1.0 if self.max_expected_errors is None else float(self.max_expected_errors),
            max_n_count=-1 if self.max_n_count is None else int(self.max_n_count),
            keep_orphans=bool(self.keep_orphans),
        )
        if status == 1:
            return reads
        if n_kept == 0:
            return reads._empty_preserving_shared()
        out_ids = reads.ids[kept_idx]
        out_infos = ReadInfo.clear_orphaned_pair_tags(reads.infos, kept_idx)
        return Reads(
            ids=out_ids,
            seqs=out_seqs,
            offsets=out_offs,
            lengths=out_lens,
            quals=out_quals,
            infos=out_infos,
            run_names=reads.run_names,
        )
