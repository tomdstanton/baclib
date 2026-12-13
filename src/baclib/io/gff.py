r"""High-performance Rust-accelerated Structure-of-Arrays GFF3 I/O (`Features` & multi-contig `AnnotatedSeqs`)."""

from collections.abc import Buffer, Iterable, Iterator
from io import BufferedIOBase, BytesIO, RawIOBase
from typing import IO, ClassVar, cast

import numpy as np

from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.native.io import NativeIO
from baclib.seq.genome import AnnotatedSeq, AnnotatedSeqs
from baclib.seq.models import Feature, Features, Seqs


class _BaseGff:
    r"""Shared GFF3 format tag for `GffReader` and `GffWriter`."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.GFF
    __slots__ = ()


class GffReader(_BaseGff, BaseReader[AnnotatedSeq, AnnotatedSeqs]):
    r"""High-performance GFF3 stream iterator, multi-contig `AnnotatedSeqs` loader, and flat `Features` parser."""

    __slots__ = ("_seqs", "_uppercase")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        seqs: Seqs | None = None,
        uppercase: bool = True,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        self._seqs = seqs
        self._uppercase = bool(uppercase)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        s = peek.lstrip(b" \t\r\n")
        if s.startswith((b"##gff-version", b"#!gff")):
            return True
        for raw_ln in s.splitlines()[:32]:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith(b"##FASTA"):
                return False
            if ln.startswith(b"#"):
                continue
            cols = ln.split(b"\t")
            return len(cols) == 9 and cols[3].isdigit() and cols[4].isdigit() and cols[6] in (b"+", b"-", b".", b"?")
        return False

    @classmethod
    def parse_features(cls, raw: Buffer, *, limit: int | None = None) -> Features:
        r"""Parse an in-memory GFF3 byte buffer directly into a flat contig-agnostic `Features` SoA batch via Rust."""
        if limit is not None and limit <= 0:
            return Features.empty()
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(mv, dtype=np.uint8)
        if len(u8) == 0:
            return Features.empty()
        unpacked = NativeIO.gff_parse_features(u8, int(limit) if limit is not None else 0)
        return Features._from_unpacked(unpacked)

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        seqs: Seqs | None = None,
        uppercase: bool = True,
        limit: int | None = None,
    ) -> AnnotatedSeqs:
        r"""Parse multi-contig GFF3 (`seqid`, `##sequence-region`, `Is_circular=true`, and `##FASTA` or `seqs`) into `AnnotatedSeqs`."""
        if limit is not None and limit <= 0:
            return AnnotatedSeqs.empty()
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(mv, dtype=np.uint8)
        if len(u8) == 0 and (seqs is None or len(seqs) == 0):
            return AnnotatedSeqs.empty()
        unpacked = NativeIO.gff_parse_annotated(u8, seqs, bool(uppercase))
        ann = AnnotatedSeqs._from_unpacked(unpacked)
        return ann if limit is None else ann[:limit]

    def _iter_feature_batches(self, limit: int | None = None) -> Iterator[Features]:
        buf = bytearray()
        rem = None if limit is None else int(limit)
        stopped = False
        while not stopped and (rem is None or rem > 0):
            chunk = self._handle.read(self._chunk_size)
            eof = not chunk
            if chunk:
                buf.extend(chunk)
            if not buf:
                break
            if eof:
                block = bytes(buf)
                buf.clear()
            else:
                nl = buf.rfind(b"\n")
                if nl < 0:
                    continue
                block = bytes(buf[: nl + 1])
                del buf[: nl + 1]

            if block.lstrip(b" \t\r\n").startswith(b"##FASTA"):
                break
            if (fa_pos := block.find(b"\n##FASTA")) >= 0:
                block = block[:fa_pos]
                stopped = True

            batch = self.parse_features(block, limit=rem)
            if len(batch) > 0:
                if rem is not None:
                    rem -= len(batch)
                yield batch
            if eof:
                break

    def load_features(self, limit: int | None = None) -> Features:
        r"""Load the GFF3 stream into a flat contig-agnostic `Features` SoA batch via Rust."""
        if limit is not None and limit <= 0:
            return Features.empty()
        if limit is None or self._raw_bytes is not None or isinstance(self._handle, BytesIO):
            return self.parse_features(self._read_all_bytes(), limit=limit)
        parts = list(self._iter_feature_batches(limit=limit))
        if not parts:
            return Features.empty()
        return parts[0] if len(parts) == 1 else Features.concat(parts)

    def _iter_records(self) -> Iterator[AnnotatedSeq]:
        r"""Yield per-contig `AnnotatedSeq` records parsed from the GFF3 stream."""
        yield from self.load()

    def load(self, limit: int | None = None) -> AnnotatedSeqs:
        r"""Load the GFF3 stream into a multi-contig `AnnotatedSeqs` SoA batch via Rust."""
        if limit is not None and limit <= 0:
            return AnnotatedSeqs.empty()
        return self.parse_bytes(self._read_all_bytes(), seqs=self._seqs, uppercase=self._uppercase, limit=limit)


class GffWriter(_BaseGff, BaseWriter[AnnotatedSeq, AnnotatedSeqs]):
    r"""High-performance Rust-accelerated binary GFF3 stream writer and `AnnotatedSeqs` / `Features` serializer."""

    type Writable = AnnotatedSeq | AnnotatedSeqs | Feature | Features | Iterable[AnnotatedSeq] | Iterable[Feature]

    __slots__ = (
        "_seqid",
        "_source",
        "_include_header",
        "_include_fasta",
        "_emit_region_features",
        "_score",
        "_phase",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        seqid: bytes | str = b"contig_1",
        source: bytes | str = b".",
        *,
        include_header: bool = True,
        include_fasta: bool = True,
        emit_region_features: bool = False,
        score: bytes | str | float | None = None,
        phase: bytes | str | int | None = None,
    ) -> None:
        super().__init__(handle)
        self._seqid = self._norm_bytes(seqid) or b"contig_1"
        self._source = self._norm_bytes(source) or b"."
        self._include_header = bool(include_header)
        self._include_fasta = bool(include_fasta)
        self._emit_region_features = bool(emit_region_features)
        self._score = score
        self._phase = phase

    def _header(self) -> bytes:
        return b"##gff-version 3\n" if self._include_header else b""

    def _resolve_overrides(self) -> tuple[bytes | None, bytes | None]:
        match self._score:
            case None:
                sc_b = None
            case int() | float() as sc:
                sc_b = f"{sc:.2f}".encode("ascii")
            case sc:
                sc_b = self._norm_bytes(sc)

        match self._phase:
            case None:
                ph_b = None
            case int() as ph:
                ph_b = b"%d" % ph
            case ph:
                ph_b = self._norm_bytes(ph)
        return sc_b, ph_b

    def _format_features_buffer(self, batch: Features) -> Buffer:
        if len(batch) == 0:
            return b""
        sc_b, ph_b = self._resolve_overrides()
        return NativeIO.gff_format_features(self._seqid, self._source, sc_b, ph_b, batch, as_buffer=True)

    def _format_batch_buffer(self, batch: AnnotatedSeqs) -> Buffer:
        return NativeIO.gff_format_annotated(
            batch,
            self._source,
            False,
            self._include_fasta,
            self._emit_region_features,
            as_buffer=True,
        )

    def _format_batch(self, batch: AnnotatedSeqs) -> bytes:
        out = NativeIO.gff_format_annotated(
            batch,
            self._source,
            False,
            self._include_fasta,
            self._emit_region_features,
            as_buffer=False,
        )
        return out if isinstance(out, bytes) else bytes(out)

    def _format_scalar(self, item: AnnotatedSeq) -> bytes:
        return self._format_batch(item.to_batch())

    def _write_features_batch(self, batch: Features) -> int:
        written = 0
        if not self._wrote_header:
            self._wrote_header = True
            if hdr := self._header():
                written += self._handle.write(hdr)
        payload = self._format_features_buffer(batch)
        if memoryview(payload).nbytes > 0:
            written += self._handle.write(payload)
        return written

    def write_annotated(
        self,
        data: AnnotatedSeq | AnnotatedSeqs,
        *,
        include_fasta: bool | None = None,
        emit_region_features: bool | None = None,
    ) -> int:
        r"""Serialize an `AnnotatedSeq` or `AnnotatedSeqs` batch (with optional `##FASTA`) to the underlying stream."""
        ann = data.to_batch() if isinstance(data, AnnotatedSeq) else data
        inc_hdr = self._include_header and not self._wrote_header
        self._wrote_header = True
        inc_fa = self._include_fasta if include_fasta is None else bool(include_fasta)
        emit_reg = self._emit_region_features if emit_region_features is None else bool(emit_region_features)
        payload = NativeIO.gff_format_annotated(
            ann,
            self._source,
            inc_hdr,
            inc_fa,
            emit_reg,
            as_buffer=True,
        )
        return self._handle.write(payload) if memoryview(payload).nbytes > 0 else 0

    def write(self, data: Writable) -> int:
        r"""Write `AnnotatedSeqs`, `AnnotatedSeq`, `Features`, `Feature`, or an iterable thereof to the GFF3 stream."""
        if isinstance(data, (AnnotatedSeq, AnnotatedSeqs)):
            return self.write_annotated(data)
        if isinstance(data, Features):
            return self._write_features_batch(data)
        if isinstance(data, Feature):
            return self._write_features_batch(data.to_batch())
        items = list(data)
        if not items:
            if not self._wrote_header:
                self._wrote_header = True
                if hdr := self._header():
                    return self._handle.write(hdr)
            return 0
        if isinstance(items[0], AnnotatedSeq):
            return self.write_annotated(AnnotatedSeqs.from_list(cast(list[AnnotatedSeq], items)))
        return self._write_features_batch(Features.from_list(cast(list[Feature], items)))

    @classmethod
    def to_annotated_bytes(
        cls,
        data: AnnotatedSeq | AnnotatedSeqs,
        *,
        source: bytes | str = b".",
        include_header: bool = True,
        include_fasta: bool = True,
        emit_region_features: bool = False,
    ) -> bytes:
        r"""Format an `AnnotatedSeq` or `AnnotatedSeqs` batch directly into a GFF3 byte string via Rust."""
        ann = data.to_batch() if isinstance(data, AnnotatedSeq) else data
        src_b = cls._norm_bytes(source) or b"."
        out = NativeIO.gff_format_annotated(
            ann,
            src_b,
            bool(include_header),
            bool(include_fasta),
            bool(emit_region_features),
            as_buffer=False,
        )
        return out if isinstance(out, bytes) else bytes(out)
