"""High-performance parallel Rust SIMD FASTA stream/batch readers and writers."""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, RawIOBase
from typing import IO, ClassVar

import numpy as np

from baclib._native.io import NativeIO
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.models import Seq, Seqs


class _BaseFastaIO:
    _FORMAT: ClassVar[BioFormat | None] = BioFormat.FASTA
    __slots__ = ()


class FastaReader(_BaseFastaIO, BaseReader[Seq, Seqs]):
    r"""High-performance stateful FASTA stream iterator and parallel SIMD batch loader."""

    __slots__ = ("_truncate_id", "_uppercase", "_buf", "_started", "_eof", "_rem")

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
        self._buf = bytearray()
        self._started = False
        self._eof = False
        self._rem: Seqs | None = None
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        s = peek.lstrip(b"\xef\xbb\xbf \t\r\n")
        return s.startswith(b">")

    def _pull_chunk_batch(self) -> Seqs | None:
        if self._rem is not None and len(self._rem) > 0:
            out = self._rem
            self._rem = None
            return out
        buf = self._buf
        while not self._eof:
            chunk = self._handle.read(self._chunk_size)
            if not chunk:
                self._eof = True
                break
            buf.extend(chunk)
            if not self._started:
                lead = 0
                n_buf = len(buf)
                if n_buf >= 3 and buf[0] == 0xEF and buf[1] == 0xBB and buf[2] == 0xBF:
                    lead = 3
                while lead < n_buf and buf[lead] in (32, 9, 13, 10):
                    lead += 1
                if lead > 0:
                    del buf[:lead]
                if not buf:
                    continue
                if buf[0] == 62:  # ord('>')
                    self._started = True
                elif (nl_gt := buf.find(b"\n>")) == -1:
                    if buf.endswith(b"\n"):
                        del buf[:-1]
                    else:
                        buf.clear()
                    continue
                else:
                    del buf[: nl_gt + 1]
                    self._started = True

            if (cut := buf.rfind(b"\n>")) > 0:
                complete = bytes(buf[:cut])
                del buf[: cut + 1]
                batch = self.parse_bytes(complete, truncate_id=self._truncate_id, uppercase=self._uppercase)
                if len(batch) > 0:
                    return batch

        if self._started and buf:
            tail = bytes(buf)
            buf.clear()
            batch = self.parse_bytes(tail, truncate_id=self._truncate_id, uppercase=self._uppercase)
            if len(batch) > 0:
                return batch
        return None

    def iter_batches(self, batch_size: int = 4096) -> Iterator[Seqs]:
        r"""Stream vectorized Rust SIMD [`Seqs`][baclib.seq.models.Seqs] batches of up to `batch_size` records."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        target = int(batch_size)
        acc: list[Seqs] = []
        acc_n = 0
        while (batch := self._pull_chunk_batch()) is not None:
            pos = 0
            n_b = len(batch)
            while pos < n_b:
                need = target - acc_n
                take = min(need, n_b - pos)
                sub = batch if (pos == 0 and take == n_b) else batch[pos : pos + take]
                pos += take
                if acc_n == 0 and take == target:
                    if pos < n_b:
                        self._rem = batch[pos:]
                    yield sub
                    if self._rem is not None:
                        batch = self._rem
                        self._rem = None
                        pos, n_b = 0, len(batch)
                    continue
                acc.append(sub)
                acc_n += take
                if acc_n == target:
                    out = acc[0] if len(acc) == 1 else Seqs.concat(acc)
                    acc.clear()
                    acc_n = 0
                    if pos < n_b:
                        self._rem = batch[pos:]
                    yield out
                    if self._rem is not None:
                        batch = self._rem
                        self._rem = None
                        pos, n_b = 0, len(batch)
        if acc:
            yield acc[0] if len(acc) == 1 else Seqs.concat(acc)

    def _iter_records(self) -> Iterator[Seq]:
        """Stateful generator yielding `Seq` records across chunk boundaries via Rust SIMD chunk parsing."""
        while (batch := self._pull_chunk_batch()) is not None:
            n = len(batch)
            for i in range(n):
                self._rem = batch[i + 1 :] if i + 1 < n else None
                yield batch[i]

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
        lead = 0
        n_u8 = len(u8)
        if n_u8 >= 3 and u8[0] == 0xEF and u8[1] == 0xBB and u8[2] == 0xBF:
            lead = 3
        while lead < n_u8 and int(u8[lead]) in (32, 9, 13, 10):
            lead += 1
        if lead > 0:
            u8 = u8[lead:]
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
        r"""Load up to `limit` records (or all remaining records when `limit=None`) as a contiguous [`Seqs`][baclib.seq.models.Seqs] batch."""
        if limit is not None and limit <= 0:
            return Seqs.empty()
        if (
            limit is None
            and not self._started
            and not self._eof
            and not self._buf
            and self._rem is None
            and not self._stream_started
        ):
            self._eof = True
            return self.parse_bytes(
                self._read_all_bytes(),
                truncate_id=self._truncate_id,
                uppercase=self._uppercase,
            )
        if limit is not None:
            return next(self.iter_batches(int(limit)), Seqs.empty())
        parts: list[Seqs] = []
        while (batch := self._pull_chunk_batch()) is not None:
            parts.append(batch)
        if not parts:
            return Seqs.empty()
        return parts[0] if len(parts) == 1 else Seqs.concat(parts)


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
