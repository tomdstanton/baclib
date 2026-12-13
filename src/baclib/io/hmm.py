r"""HMMER3 ASCII Plan7 Profile-HMM (`.hmm`) streaming and Structure-of-Arrays `HmmProfiles` I/O."""

from collections.abc import Buffer, Iterator
from io import BytesIO
from typing import ClassVar

from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.native.hmm import NativeHmm
from baclib.seq.align.hmm import HmmProfile, HmmProfiles


class HmmReader(BaseReader[HmmProfile, HmmProfiles]):
    r"""Streaming and batch HMMER3/f `.hmm` reader backed by vendored HMMER 3.4 (`HmmProfiles.from_p7hmm`)."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.HMM

    __slots__ = ()

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Return `True` when `peek` starts with a `HMMER3/` ASCII model header."""
        return peek.lstrip(b" \t\r\n").startswith(b"HMMER3/")

    @classmethod
    def _slice_models(cls, raw: bytes | bytearray | memoryview, limit: int) -> bytes | memoryview:
        mv = memoryview(raw)
        buf = bytes(mv)
        count = 0
        pos = 0
        while count < limit:
            sep = buf.find(b"\n//", pos)
            if sep < 0:
                return mv
            nl = buf.find(b"\n", sep + 3)
            if nl < 0:
                return mv
            if buf[sep + 3 : nl].strip(b" \t\r") == b"":
                count += 1
            pos = nl + 1
        return mv[:pos]

    @classmethod
    def parse_bytes(cls, raw: Buffer, *, limit: int | None = None) -> HmmProfiles:
        r"""Parse an in-memory HMMER3 `.hmm` byte buffer into [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles]."""
        if limit is not None and limit <= 0:
            return HmmProfiles.empty()
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        if memoryview(mv).nbytes == 0 or (not bytes(memoryview(mv)[:64]).strip() and not bytes(mv).strip()):
            return HmmProfiles.empty()
        sub = cls._slice_models(mv, int(limit)) if limit is not None else mv
        profs = HmmProfiles.from_p7hmm(sub)
        return profs[:limit] if (limit is not None and len(profs) > limit) else profs

    def _iter_records(self) -> Iterator[HmmProfile]:
        buf = bytearray()
        while chunk := self._handle.read(self._chunk_size):
            buf.extend(chunk)
            while (sep := buf.find(b"\n//")) >= 0:
                nl = buf.find(b"\n", sep + 3)
                if nl < 0:
                    break
                if buf[sep + 3 : nl].strip(b" \t\r") != b"":
                    nl_next = buf.find(b"\n//", sep + 3)
                    if nl_next < 0:
                        break
                    continue
                rec_bytes = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                if rec_bytes.strip():
                    yield from HmmProfiles.from_p7hmm(rec_bytes)
        if (tail := bytes(buf)).strip():
            yield from HmmProfiles.from_p7hmm(tail)

    def load(self, limit: int | None = None) -> HmmProfiles:
        r"""Load the `.hmm` stream into a contiguous `HmmProfiles` SoA batch."""
        if limit is not None and limit <= 0:
            return HmmProfiles.empty()
        if limit is None or self._raw_bytes is not None or isinstance(self._handle, BytesIO):
            return self.parse_bytes(self._read_all_bytes(), limit=limit)
        return super().load(limit=limit)


class HmmWriter(BaseWriter[HmmProfile, HmmProfiles]):
    r"""HMMER3/f `[3.4]` ASCII `.hmm` stream writer and `HmmProfiles` serializer."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.HMM

    __slots__ = ()

    def _format_batch_buffer(self, batch: HmmProfiles) -> Buffer:
        if len(batch) == 0:
            return b""
        return NativeHmm.hmm_format_p7hmm(batch.calibrated(), as_buffer=True)

    def _format_batch(self, batch: HmmProfiles) -> bytes:
        if len(batch) == 0:
            return b""
        out = NativeHmm.hmm_format_p7hmm(batch.calibrated(), as_buffer=False)
        return out if isinstance(out, bytes) else bytes(out)

    def _format_scalar(self, item: HmmProfile) -> bytes:
        return self._format_batch(item.to_batch())
