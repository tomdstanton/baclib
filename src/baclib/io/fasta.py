"""High-performance parallel Rust SIMD FASTA stream/batch readers and writers."""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, BytesIO, RawIOBase
from typing import IO, ClassVar

import numpy as np

from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.native.io import NativeIO
from baclib.seq.models import Seq, Seqs


class _BaseFastaIO:
    _FORMAT: ClassVar[BioFormat | None] = BioFormat.FASTA
    __slots__ = ()


class FastaReader(_BaseFastaIO, BaseReader[Seq, Seqs]):
    r"""High-performance stateful FASTA stream iterator and parallel SIMD batch loader."""

    __slots__ = ("_truncate_id", "_uppercase")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        truncate_id: bool = True,
        uppercase: bool = True,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        """Initialize the stateful FASTA reader."""
        self._truncate_id = truncate_id
        self._uppercase = uppercase
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        s = peek.lstrip(b" \t\r\n")
        return s.startswith(b">")

    def _iter_records(self) -> Iterator[Seq]:
        """Stateful generator yielding `Seq` records across chunk boundaries via Rust SIMD chunk parsing."""
        buf = bytearray()
        started = False

        while chunk := self._handle.read(self._chunk_size):
            buf.extend(chunk)
            if not started:
                if buf[0] == 62:  # ord('>')
                    started = True
                elif (nl_gt := buf.find(b"\n>")) == -1:
                    if buf.endswith(b"\n"):
                        del buf[:-1]
                    else:
                        buf.clear()
                    continue
                else:
                    del buf[: nl_gt + 1]
                    started = True

            if (cut := buf.rfind(b"\n>")) > 0:
                complete = bytes(buf[:cut])
                del buf[: cut + 1]
                batch = self.parse_bytes(complete, truncate_id=self._truncate_id, uppercase=self._uppercase)
                yield from batch

        if started and buf:
            batch = self.parse_bytes(bytes(buf), truncate_id=self._truncate_id, uppercase=self._uppercase)
            yield from batch

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        truncate_id: bool = True,
        uppercase: bool = True,
        limit: int | None = None,
    ) -> Seqs:
        r"""Parse an in-memory FASTA byte buffer into a contiguous [`Seqs`][baclib.seq.models.Seqs] batch via Rust SIMD."""
        if limit is not None and limit <= 0:
            return Seqs.empty()
        buf_mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(buf_mv, dtype=np.uint8)
        if len(u8) == 0:
            return Seqs.empty()
        max_recs = int(limit) if limit is not None else 0
        n_recs, max_id, ids_flat, seqs_u8, offs, lens = NativeIO.fasta_parse(
            u8, bool(truncate_id), bool(uppercase), max_recs
        )
        if n_recs == 0:
            return Seqs.empty()
        return Seqs(ids=ids_flat.view(f"|S{max_id}"), seqs=seqs_u8, offsets=offs, lengths=lens)

    def load(self, limit: int | None = None) -> Seqs:
        r"""Load the FASTA stream into memory as a contiguous [`Seqs`][baclib.seq.models.Seqs] batch."""
        if limit is not None and limit <= 0:
            return Seqs.empty()

        if limit is None or self._raw_bytes is not None or isinstance(self._handle, BytesIO):
            return self.parse_bytes(
                self._read_all_bytes(),
                truncate_id=self._truncate_id,
                uppercase=self._uppercase,
                limit=limit,
            )

        target = int(limit)
        chunks: list[bytes] = []
        started = False
        boundary_count = 0
        tail = b""

        while chunk := self._handle.read(self._chunk_size):
            raw_chunk = chunk if isinstance(chunk, bytes) else bytes(chunk)
            chunks.append(raw_chunk)
            scan = tail + raw_chunk
            if not started:
                if scan[0] == 62:  # ord('>')
                    started = True
                    boundary_count += scan.count(b"\n>")
                elif (nl_gt := scan.find(b"\n>")) != -1:
                    started = True
                    boundary_count += scan.count(b"\n>", nl_gt + 2)
            else:
                boundary_count += scan.count(b"\n>")
            if started and boundary_count >= target:
                break
            tail = raw_chunk[-1:]

        if not chunks:
            return Seqs.empty()
        return self.parse_bytes(
            b"".join(chunks),
            truncate_id=self._truncate_id,
            uppercase=self._uppercase,
            limit=target,
        )


class FastaWriter(_BaseFastaIO, BaseWriter[Seq, Seqs]):
    r"""High-performance parallel SIMD FASTA stream writer and batch serializer."""

    __slots__ = ("_use_indices", "_record_index")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        use_indices: bool = False,
    ) -> None:
        """Initialize the stateful FASTA writer."""
        super().__init__(handle)
        self._use_indices = use_indices
        self._record_index = 0

    def _format_scalar(self, item: Seq) -> bytes:
        """Format a single `Seq` as a FASTA entry."""
        if self._use_indices:
            idx = self._record_index
            self._record_index += 1
            return b">%d\n%s\n" % (idx, item.seq.tobytes())
        return b">%s\n%s\n" % (item.id, item.seq.tobytes())

    def _format_batch_impl(self, batch: Seqs, *, as_buffer: bool) -> Buffer:
        n = len(batch.ids)
        if n == 0:
            return b""
        id_stride = max(batch.ids.dtype.itemsize, 1)
        ids_u8 = np.ascontiguousarray(batch.ids).view(np.uint8).reshape(n, id_stride)
        base = self._record_index
        if self._use_indices:
            self._record_index += n
        return NativeIO.fasta_format_batch(
            ids_u8,
            n,
            id_stride,
            batch.seqs,
            batch.offsets,
            batch.lengths,
            self._use_indices,
            base,
            as_buffer=as_buffer,
        )

    def _format_batch(self, batch: Seqs) -> bytes:
        """Format a `Seqs` batch directly from its contiguous `uint8` buffer via Rust SIMD."""
        out = self._format_batch_impl(batch, as_buffer=False)
        return out if isinstance(out, bytes) else bytes(out)

    def _format_batch_buffer(self, batch: Seqs) -> Buffer:
        """Format a `Seqs` batch as a zero-copy Rust `BlBuf` view."""
        return self._format_batch_impl(batch, as_buffer=True)
