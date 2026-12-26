r"""[Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) multi-[FASTA](https://en.wikipedia.org/wiki/FASTA_format) reader (`FastaReader`) and parallel batch writer (`FastaWriter`).

Multi-FASTA files (`.fa`, `.fna`, `.faa`, `.ffn`, `.fas`, `.fasta`, plain or compressed with
`.gz`, `.bz2`, `.xz`, or seekable `.zst`) are the primary interchange format for bacterial
chromosomes, plasmids, draft contigs, and predicted proteomes. Parsing large
[RefSeq](https://www.ncbi.nlm.nih.gov/refseq/) or pangenome FASTA collections line-by-line in
Python allocates millions of temporary string objects and bottlenecks on line-wrap stripping.

This module parses and formats FASTA streams directly into [`Seqs`][baclib.seq.models.Seqs]
batches:

- **SIMD boundary & whitespace scanning**: Locates `b"\n>"` record boundaries and strips
  intra-sequence whitespace (newlines, carriage returns, spaces, and tabs) using vector lanes
  while optionally folding lowercase ASCII letters to uppercase directly into one contiguous
  sequence byte tape paired with offset/length arrays and fixed-width byte IDs.
- **Zero-copy bulk load vs. bounded streaming**: On an unread regular file,
  [`FastaReader.load`][baclib.io.fasta.FastaReader.load] memory-maps uncompressed files with
  `mmap` (or decompresses seekable `.zst` files in parallel via
  [`SeekableZstd.decompress_file`][baclib.io.zstd.SeekableZstd.decompress_file]) and parses in
  a single parallel SIMD pass. For multi-gigabyte cohorts exceeding RAM,
  [`FastaReader.iter_batches`][baclib.io.fasta.FastaReader.iter_batches] splits records safely
  at `b"\n>"` boundaries in $O(\text{chunk\_size} + \text{batch\_size})$ memory.
- **Parallel batch formatting**: [`FastaWriter`][baclib.io.fasta.FastaWriter] formats entire
  `Seqs` batches directly from their contiguous sequence buffer in Rust into a zero-copy output
  view, supporting monotonic 0-based numeric headers (`use_indices=True`).

Examples:
    Write bacterial gene sequences to a seekable [Zstandard](https://facebook.github.io/zstd/)
    multi-FASTA file, load them back into `Seqs` with Rust SIMD parsing, and stream them in
    fixed-size batches:

    ```python
    from pathlib import Path
    from baclib.io.fasta import FastaReader, FastaWriter
    from baclib.seq.models import Seqs

    path = Path("genes.fna.zst")
    seqs = Seqs.from_parts(
        [b"NC_000913.3_dnaA", b"NC_000913.3_recA", b"NC_000913.3_cirA"],
        [b"ATGTCACTTTCG", b"ATGGCTATCGAC", b"ATGAACAAACCA"],
    )
    FastaWriter.to_file(path, seqs)

    with FastaReader.from_file(path) as r:
        loaded = r.load()
    assert loaded.ids.tolist() == seqs.ids.tolist()
    assert loaded.lengths.tolist() == [12, 12, 12]

    with FastaReader.from_file(path) as r:
        batch_lens = [len(b) for b in r.iter_batches(batch_size=2)]
    assert batch_lens == [2, 1]
    ```
"""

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
    r"""Stateful multi-[FASTA](https://en.wikipedia.org/wiki/FASTA_format) stream iterator and parallel [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) `Seqs` batch loader.

    Strips an optional UTF-8 BOM and leading whitespace, handles LF and CRLF wrapped sequence
    lines of arbitrary width, and packs parsed records directly into contiguous
    [`Seqs`][baclib.seq.models.Seqs] batches in Rust.

    Supports scalar iteration (`for seq in reader`), bounded-memory batch streaming
    ([`iter_batches`][baclib.io.fasta.FastaReader.iter_batches]), zero-copy `mmap` bulk
    loading ([`load`][baclib.io.fasta.FastaReader.load]), and direct in-memory buffer parsing
    ([`parse_bytes`][baclib.io.fasta.FastaReader.parse_bytes]).
    """

    __slots__ = ("_truncate_id", "_uppercase", "_buf", "_started", "_eof", "_rem")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        truncate_id: bool = True,
        uppercase: bool = True,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        """Initialize the stateful [FASTA](https://en.wikipedia.org/wiki/FASTA_format) stream reader.

        Args:
            handle: Open readable binary stream positioned at the start of FASTA data.
            truncate_id: Strip header descriptions at the first ASCII space or tab so
                `b">NC_000913.3 chromosome"` yields `b"NC_000913.3"`; when `False`, retain
                the full header line (minus leading `>` and trailing newline).
            uppercase: Fold lowercase ASCII sequence bytes (a-z) to uppercase (A-Z) via
                [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) during
                parsing.
            chunk_size: Raw read buffer size in bytes for chunked streaming iteration.
        """
        self._truncate_id = truncate_id
        self._uppercase = uppercase
        self._buf = bytearray()
        self._started = False
        self._eof = False
        self._rem: Seqs | None = None
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Return `True` if `peek` (after optional UTF-8 BOM and whitespace) begins with `b">"`.

        Args:
            peek: Uncompressed leading byte slice from a candidate stream.

        Returns:
            `True` when the first non-whitespace byte after an optional BOM is `b">"`.
        """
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
        r"""Stream [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [`Seqs`][baclib.seq.models.Seqs] batches of up to `batch_size` records.

        Reads binary chunks of size `chunk_size`, splits strictly on complete `b"\n>"` record
        boundaries, parses each chunk in Rust SIMD, and re-packs slices to yield exact
        `batch_size`-record batches (with a possibly smaller final batch) in
        $O(\text{chunk\_size} + \text{batch\_size})$ memory.

        Args:
            batch_size: Maximum number of sequences per yielded `Seqs` batch (must be at
                least 1).

        Yields:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] batches of at most `batch_size`
            records.

        Raises:
            ValueError: If `batch_size < 1`.

        Examples:
            ```python
            from baclib.io.fasta import FastaReader

            raw = b">c1\natgc\n>c2\nggcc\n>c3\nttaa\n"
            with FastaReader.from_bytes(raw) as reader:
                batches = list(reader.iter_batches(batch_size=2))
            assert [len(b) for b in batches] == [2, 1]
            assert batches[0][0].seq.tobytes() == b"ATGC"
            ```
        """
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
        """Yield `Seq` records across chunk boundaries via [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) chunk parsing."""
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
        r"""Parse an in-memory [FASTA](https://en.wikipedia.org/wiki/FASTA_format) byte buffer into a contiguous `Seqs` batch via [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data).

        Views `raw` without copying through the buffer protocol, strips any leading UTF-8 BOM
        and whitespace, and parses records directly in Rust.

        Args:
            raw: Uncompressed byte buffer containing FASTA records.
            truncate_id: Stop each record ID at the first space or tab.
            uppercase: Uppercase ASCII sequence letters via SIMD.
            limit: Maximum number of records to parse (`limit <= 0` returns `Seqs.empty()`).

        Returns:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] batch containing parsed IDs and
            unwrapped sequence bytes.

        Examples:
            ```python
            from baclib.io.fasta import FastaReader

            raw = b">NC_000913.3 dnaA initiation protein\natgtc\nactttcg\n"
            seqs = FastaReader.parse_bytes(raw, truncate_id=True, uppercase=True)
            assert seqs.ids.tolist() == [b"NC_000913.3"]
            assert seqs[0].seq.tobytes() == b"ATGTCACTTTCG"
            ```
        """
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
        r"""Load up to `limit` records (or all remaining records) as a contiguous `Seqs` batch.

        When called on an unread reader with `limit=None`, uses the zero-copy bulk fast path
        (OS `mmap` for plain regular files, [Rayon](https://github.com/rayon-rs/rayon)-parallel
        decompression for seekable `.zst` files, or direct `Buffer` reuse from `from_bytes()`)
        to parse the entire payload in a single parallel [Rust](https://www.rust-lang.org/)
        [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) pass.

        Args:
            limit: Maximum number of records to load (`None` loads until EOF; `limit <= 0`
                returns `Seqs.empty()`).

        Returns:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] batch of loaded sequences.
        """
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
    r"""Parallel [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) multi-[FASTA](https://en.wikipedia.org/wiki/FASTA_format) stream writer and `Seqs` batch serializer.

    Formats [`Seqs`][baclib.seq.models.Seqs] batches directly from their contiguous sequence
    and identifier buffers in Rust, returning a zero-copy output buffer written straight to the
    stream without per-record Python allocations. Supports monotonic 0-based numeric headers
    via `use_indices=True`.

    Examples:
        Serialize a `Seqs` batch using either original sequence identifiers or sequential
        integer indices:

        ```python
        from baclib.io.fasta import FastaWriter
        from baclib.seq.models import Seqs

        seqs = Seqs.from_parts([b"dnaA", b"recA"], [b"ATGTCACTTTCG", b"ATGGCTATCGAC"])
        assert FastaWriter.to_bytes(seqs) == b">dnaA\nATGTCACTTTCG\n>recA\nATGGCTATCGAC\n"
        assert FastaWriter.to_bytes(seqs, use_indices=True) == b">0\nATGTCACTTTCG\n>1\nATGGCTATCGAC\n"
        ```
    """

    __slots__ = ("_use_indices", "_record_index")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        use_indices: bool = False,
    ) -> None:
        """Initialize the stateful [FASTA](https://en.wikipedia.org/wiki/FASTA_format) writer.

        Args:
            handle: Open writable binary stream receiving serialized FASTA bytes.
            use_indices: Emit sequential 0-based integer headers (`b">0"`, `b">1"`, ...) across
                all `write()` calls instead of record `ids`.
        """
        super().__init__(handle)
        self._use_indices = use_indices
        self._record_index = 0

    def _format_scalar(self, item: Seq) -> bytes:
        """Format a single `Seq` as a [FASTA](https://en.wikipedia.org/wiki/FASTA_format) entry."""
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
        """Format a `Seqs` batch directly from its contiguous byte buffer via [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data)."""
        out = self._format_batch_impl(batch, as_buffer=False)
        return out if isinstance(out, bytes) else bytes(out)

    def _format_batch_buffer(self, batch: Seqs) -> Buffer:
        """Format a `Seqs` batch as a zero-copy [Rust](https://www.rust-lang.org/) buffer view."""
        return self._format_batch_impl(batch, as_buffer=True)
