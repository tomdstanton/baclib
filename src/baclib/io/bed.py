r"""Browser Extensible Data (`BED3`/`BED6`) streaming and Structure-of-Arrays `Features` / `Intervals` I/O."""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, BytesIO, RawIOBase
from typing import IO, ClassVar

import numpy as np

from baclib.interval import Interval, Intervals, Strand
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.models import Feature, FeatureKey, Features, Qualifiers
from baclib.types import Types


class _BaseBed:
    r"""Shared `BED` format constants and qualifier keys."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.BED
    CHROM_KEY: ClassVar[bytes] = b"chrom"
    ID_KEY: ClassVar[bytes] = b"ID"
    SCORE_KEY: ClassVar[bytes] = b"score"

    __slots__ = ()


class BedReader(_BaseBed, BaseReader[Feature, Features]):
    r"""Streaming and batch `BED3`/`BED6+` reader producing [`Features`][baclib.seq.models.Features] and [`Intervals`][baclib.interval.Intervals]."""

    __slots__ = ()

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Return `True` when `peek` matches the 0-based `BED3`..`BED12` tab-delimited grammar."""
        checked = 0
        for raw_ln in peek[:8192].splitlines()[:32]:
            ln = raw_ln.strip()
            if not ln or ln.startswith((b"#", b"track ", b"track\t", b"browser ", b"browser\t")):
                continue
            cols = ln.split(b"\t")
            ncols = len(cols)
            if not (3 <= ncols <= 12):
                return False
            if ncols == 9 and cols[3].isdigit() and cols[4].isdigit() and cols[6] in (b"+", b"-", b".", b"?"):
                return False
            if ncols == 12 and cols[4] in (b"+", b"-") and cols[6].isdigit() and cols[11].isdigit():
                return False
            if not (cols[1].isdigit() and cols[2].isdigit()):
                return False
            if int(cols[1]) > int(cols[2]):
                return False
            if ncols >= 6 and cols[5] not in (b"+", b"-", b"."):
                return False
            checked += 1
            if checked >= 4:
                return True
        return checked > 0

    @classmethod
    def parse_with_chroms(cls, raw: Buffer, *, limit: int | None = None) -> tuple[Features, Types.BytesArray]:
        r"""Parse `BED` bytes into `(Features, per_feature_chrom_ids)`."""
        if limit is not None and limit <= 0:
            return Features.empty(), Types.EMPTY_BYTES
        text = bytes(raw)
        if not text.strip():
            return Features.empty(), Types.EMPTY_BYTES

        chroms: list[bytes] = []
        starts: list[int] = []
        ends: list[int] = []
        strands: list[int] = []
        f_keys: list[int] = []
        q_pairs: list[tuple[bytes, bytes]] = []
        q_lens: list[int] = []

        for raw_ln in text.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith((b"#", b"track ", b"track\t", b"browser ", b"browser\t")):
                continue
            cols = ln.split(b"\t")
            if len(cols) < 3:
                raise ValueError(f"Malformed BED line with {len(cols)} columns (expected >= 3).")
            chrom = cols[0]
            st = int(cols[1])
            en = int(cols[2])
            if st < 0 or en < st:
                raise ValueError(f"Invalid 0-based BED interval [{st}, {en}).")

            name = cols[3].strip() if len(cols) >= 4 else b""
            score = cols[4].strip() if len(cols) >= 5 else b""
            strand = Strand.parse_bytes(cols[5].strip()) if len(cols) >= 6 else Strand.UNSTRANDED

            fk = FeatureKey.REGION
            cnt = 1
            q_pairs.append((cls.CHROM_KEY, chrom))
            if name and name != b".":
                norm = name.upper().replace(b"-", b"_").replace(b" ", b"_")
                fk = Features.TYPE_TO_FEATURE_KEY.get(norm, FeatureKey.REGION)
                q_pairs.append((cls.ID_KEY, name))
                cnt += 1
            if score and score != b".":
                q_pairs.append((cls.SCORE_KEY, score))
                cnt += 1

            chroms.append(chrom)
            starts.append(st)
            ends.append(en)
            strands.append(int(strand))
            f_keys.append(int(fk))
            q_lens.append(cnt)

            if limit is not None and len(starts) >= limit:
                break

        if not starts:
            return Features.empty(), Types.EMPTY_BYTES

        lens_arr = np.array(q_lens, dtype=np.int32)
        offs_arr = Features.lengths_to_offsets(lens_arr)
        feats = Features(
            keys=np.array(f_keys, dtype=np.uint8),
            intervals=Intervals(
                starts=np.array(starts, dtype=np.int32),
                ends=np.array(ends, dtype=np.int32),
                strands=np.array(strands, dtype=np.int8),
            ),
            qualifiers=Qualifiers.from_mapping(q_pairs),
            offsets=offs_arr,
            lengths=lens_arr,
        )
        return feats, np.array(chroms, dtype="S")

    @classmethod
    def parse_bytes(cls, raw: Buffer, *, limit: int | None = None) -> Features:
        r"""Parse an in-memory `BED` buffer directly into [`Features`][baclib.seq.models.Features]."""
        return cls.parse_with_chroms(raw, limit=limit)[0]

    @classmethod
    def parse_intervals(cls, raw: Buffer, *, limit: int | None = None) -> Intervals:
        r"""Parse an in-memory `BED` buffer directly into [`Intervals`][baclib.interval.Intervals]."""
        return cls.parse_with_chroms(raw, limit=limit)[0].intervals

    def _iter_records(self) -> Iterator[Feature]:
        for block in self._iter_line_chunks():
            yield from self.parse_bytes(block)

    def load(self, limit: int | None = None) -> Features:
        r"""Load the `BED` stream into a contiguous `Features` SoA batch."""
        if limit is not None and limit <= 0:
            return Features.empty()
        if limit is None or self._raw_bytes is not None or isinstance(self._handle, BytesIO):
            return self.parse_bytes(self._read_all_bytes(), limit=limit)
        return super().load(limit=limit)


class BedWriter(_BaseBed, BaseWriter[Feature, Features]):
    r"""Serializer for [`Features`][baclib.seq.models.Features] and [`Intervals`][baclib.interval.Intervals] into `BED3`/`BED6`."""

    __slots__ = ("_seqid", "_bed6")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        seqid: bytes | str = b"contig_1",
        *,
        bed6: bool = True,
    ) -> None:
        super().__init__(handle)
        self._seqid = self._norm_bytes(seqid) or b"contig_1"
        self._bed6 = bool(bed6)

    def _format_batch(self, batch: Features) -> bytes:
        n = len(batch)
        if n == 0:
            return b""
        ivs = batch.intervals
        quals = batch.qualifiers
        lines: list[bytes] = []

        for i in range(n):
            qs = int(batch.offsets[i])
            qe = qs + int(batch.lengths[i])
            chrom = self._seqid
            name = b""
            score = b"0"
            for q_idx in range(qs, qe):
                qk = bytes(quals.keys[q_idx])
                if qk == self.CHROM_KEY:
                    chrom = quals._value_at(q_idx) or self._seqid
                elif qk in (self.ID_KEY, b"Name", b"locus_tag", b"gene") and not name:
                    name = quals._value_at(q_idx)
                elif qk == self.SCORE_KEY:
                    score = quals._value_at(q_idx) or b"0"

            st, en = int(ivs.starts[i]), int(ivs.ends[i])
            if not self._bed6:
                lines.append(b"%s\t%d\t%d\n" % (chrom, st, en))
                continue

            if not name:
                fk = FeatureKey(int(batch.keys[i]))
                name = Features.FEATURE_KEY_TYPES.get(fk, b".")
            strand_b = bytes(Strand(int(ivs.strands[i])))
            lines.append(b"%s\t%d\t%d\t%s\t%s\t%s\n" % (chrom, st, en, name, score, strand_b))
        return b"".join(lines)

    def _format_scalar(self, item: Feature) -> bytes:
        return self._format_batch(item.to_batch())

    @classmethod
    def intervals_to_bytes(
        cls,
        data: Intervals | Interval,
        *,
        seqid: bytes | str = b"contig_1",
        bed6: bool = False,
    ) -> bytes:
        r"""Format [`Intervals`][baclib.interval.Intervals] or [`Interval`][baclib.interval.Interval] directly into `BED3`/`BED6` bytes."""
        ivs = data.to_batch() if isinstance(data, Interval) else data
        n = len(ivs)
        if n == 0:
            return b""
        chrom = cls._norm_bytes(seqid) or b"contig_1"
        if not bed6:
            return b"".join(b"%s\t%d\t%d\n" % (chrom, int(ivs.starts[i]), int(ivs.ends[i])) for i in range(n))
        return b"".join(
            b"%s\t%d\t%d\t.\t0\t%s\n"
            % (chrom, int(ivs.starts[i]), int(ivs.ends[i]), bytes(Strand(int(ivs.strands[i]))))
            for i in range(n)
        )
