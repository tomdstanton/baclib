r"""High-performance read-only Rust-accelerated INSDC GenBank (`.gb`, `.gbk`, `.gbff`) stream & batch parser."""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, BytesIO, RawIOBase
from typing import IO, ClassVar

import numpy as np

from baclib.io.base import BaseReader, BioFormat
from baclib.native.io import NativeIO
from baclib.seq.genome import AnnotatedSeq, AnnotatedSeqs


class GenBankReader(BaseReader[AnnotatedSeq, AnnotatedSeqs]):
    r"""Read-only nucleotide INSDC GenBank stream iterator and 1-pass Rust `AnnotatedSeqs` loader.

    Implements a high-throughput subset of the INSDC flat-file specification in Rust:
    - Multi-record streaming delimited by column-0 `//` terminators (with transparent `.gz`/`.bz2`/`.xz`/`.zst` support).
    - Tokenized `LOCUS` parsing (`circular` vs `linear` topology; rejects amino-acid GenPept `aa` records),
      header ID resolution (`VERSION` -> `ACCESSION` -> `LOCUS`), and `ORGANISM` / `lineage` / `PUBMED` / `BioSample`
      promotion onto `FeatureKey.SOURCE` qualifiers.
    - Numeric `FEATURES` locations (`a..b`, single-base `a`, `complement(...)`, `<`/`>` partial flags, collinear
      `join(...)` / `order(...)`, and circular origin-wrapping `join(...)` encoded via `Interval(start, seq_len + wrap_end)`).
    - Column-5/21 qualifier state machine (`""` quote unescaping, whitespace stripping on `/translation`,
      single-space line joining on prose qualifiers, and `b""` on bare flags like `/pseudo`).
    - Fast `ORIGIN` digit/whitespace/`/` stripping and optional uppercase normalization.
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.GENBANK

    __slots__ = ("_uppercase",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        uppercase: bool = True,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful nucleotide GenBank stream reader."""
        self._uppercase = bool(uppercase)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        s = peek.lstrip(b" \t\r\n")
        return s.startswith((b"LOCUS ", b"LOCUS\t")) or b"\nLOCUS " in peek[:2048]

    @staticmethod
    def _find_record_end(buf: bytearray | bytes, search_from: int = 0) -> tuple[int, int]:
        r"""Locate the next column-0 `//` record terminator in `buf`, returning `(rec_end, next_pos)` or `(-1, -1)`."""
        pos = search_from
        while True:
            slash = buf.find(b"\n//", pos)
            if slash < 0:
                return -1, -1
            after = slash + 3
            nl = buf.find(b"\n", after)
            if nl < 0:
                return -1, -1
            if buf[after:nl].strip(b"\r ") == b"":
                return slash, nl + 1
            pos = after

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        uppercase: bool = True,
        limit: int | None = None,
    ) -> AnnotatedSeqs:
        r"""Parse an in-memory GenBank buffer directly into a contiguous `AnnotatedSeqs` SoA batch via Rust."""
        if limit is not None and limit <= 0:
            return AnnotatedSeqs.empty()
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(mv, dtype=np.uint8)
        if len(u8) == 0:
            return AnnotatedSeqs.empty()
        unpacked = NativeIO.genbank_parse(u8, bool(uppercase), int(limit) if limit is not None else 0)
        if unpacked[0] == 1:
            raise ValueError("GenBankReader supports nucleotide records only; got protein ('aa') LOCUS.")
        return AnnotatedSeqs._from_unpacked(unpacked)

    def _iter_records(self) -> Iterator[AnnotatedSeq]:
        r"""Stream `AnnotatedSeq` records across chunk boundaries in linear time."""
        buf = bytearray()
        scan_pos = 0
        while chunk := self._handle.read(self._chunk_size):
            buf.extend(chunk)
            while True:
                rec_end, next_pos = self._find_record_end(buf, scan_pos)
                if rec_end < 0:
                    scan_pos = max(0, len(buf) - 64)
                    break
                raw_rec = bytes(buf[:rec_end])
                del buf[:next_pos]
                scan_pos = 0
                batch = self.parse_bytes(raw_rec, uppercase=self._uppercase, limit=1)
                if len(batch) > 0:
                    yield batch[0]

        tail = bytes(buf).strip()
        if tail:
            batch = self.parse_bytes(tail, uppercase=self._uppercase, limit=1)
            if len(batch) > 0:
                yield batch[0]

    def load(self, limit: int | None = None) -> AnnotatedSeqs:
        r"""Load the GenBank stream into a contiguous `AnnotatedSeqs` SoA batch (up to `limit` records)."""
        if limit is not None and limit <= 0:
            return AnnotatedSeqs.empty()
        if limit is None or self._raw_bytes is not None or isinstance(self._handle, BytesIO):
            return self.parse_bytes(self._read_all_bytes(), uppercase=self._uppercase, limit=limit)
        return super().load(limit=limit)
