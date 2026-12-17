r"""FASTQ (`.fq`, `.fastq`, `.gz`, `.zst`) streaming readers, writers, and Bloom-filtered read sieves.

FASTQ is the standard sequencing read format for short-read (Illumina) and long-read
(ONT, PacBio) microbial genomics, pairing each nucleotide sequence with per-base Phred
quality scores in a 4-line record layout (`@header`, sequence, `+`, ASCII quality).

Encoding & format notes:
    - **Phred quality encoding**: ASCII quality characters $c$ are decoded as
      $Q = \operatorname{ord}(c) - \text{offset}$ into `uint8` Phred scores ($Q \in [0, 93]$)
      stored in [`Reads`][baclib.seq.models.Reads] (default `phred_offset=33` for
      Sanger / Illumina 1.8+, ASCII 33–126; `phred_offset=64` for legacy Illumina 1.3–1.7).
      On write, scores are re-encoded as $\min(Q + \text{offset}, 126)$.
    - **Fast path & wrapped fallback**: [`FastqReader`][baclib.io.fastq.FastqReader] uses a
      parallel Rust SIMD parser for standard 4-line FASTQ records and automatically falls back
      to a line-buffered parser for legacy multi-line wrapped records.
    - **Compression & streaming**: Plain, `.gz`, `.bz2`, `.xz`, and `.zst` inputs are handled
      transparently through [`BaseReader`][baclib.io.base.BaseReader] and
      [`BaseWriter`][baclib.io.base.BaseWriter].

Examples:
    Round-trip sequencing reads through `FastqWriter` and `FastqReader` and verify Phred-33
    decoding (`I` = ASCII 73 $\to Q = 40$, `#` = ASCII 35 $\to Q = 2$):

    ```python
    from baclib.io.fastq import FastqReader, FastqWriter
    from baclib.seq.models import Reads

    reads = Reads.from_parts(
        [b"NC_000913_r1", b"NC_000913_r2"],
        [b"ATGCGTACGTAGCTAGCTAG", b"GCTAGCTAGCTA"],
        [b"IIIIIIIIIIIIIIIIIIII", b"############"],
        phred_offset=33,
    )
    payload = FastqWriter.to_bytes(reads)
    parsed = FastqReader.parse_bytes(payload)
    assert len(parsed) == 2
    assert parsed[0].id == b"NC_000913_r1"
    assert int(parsed[0].qual[0]) == 40
    assert int(parsed[1].qual[0]) == 2
    ```
"""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, BytesIO, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar

import numpy as np

from baclib._native.io import NativeIO
from baclib.hashing import BloomFilter
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.hashing import NtHash2, SeqHasherBase
from baclib.seq.models import Read, Reads, Seq, Seqs
from baclib.types import Types


class _BaseFastqIO:
    """Shared `BioFormat.FASTQ` format binding for FASTQ readers and writers."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.FASTQ
    __slots__ = ()


class FastqReader(_BaseFastqIO, BaseReader[Read, Reads]):
    r"""Streaming FASTQ reader, parallel Rust SIMD batch loader, and $k$-mer Bloom read sieve.

    Parses standard 4-line FASTQ records into contiguous Structure-of-Arrays
    [`Reads`][baclib.seq.models.Reads] batches (or scalar [`Read`][baclib.seq.models.Read]
    views) via Rust SIMD kernels, automatically falling back to a general line-buffered parser
    when records span multiple wrapped sequence or quality lines.

    Use [`from_file`][baclib.io.base.BaseReader.from_file] or
    [`from_bytes`][baclib.io.base.BaseReader.from_bytes] for streaming iteration and
    [`parse_bytes`][baclib.io.fastq.FastqReader.parse_bytes] for one-shot buffer parsing.
    For targeted read recruitment directly from compressed FASTQ streams, use
    [`iter_filtered`][baclib.io.fastq.FastqReader.iter_filtered].

    Examples:
        Stream fixed-size batches from an in-memory FASTQ payload:

        ```python
        from baclib.io.fastq import FastqReader

        raw = (
            b"@read_1 lane=1\nACGTACGT\n+\nIIIIIIII\n"
            b"@read_2 lane=1\nTTTTCCCC\n+\n########\n"
        )
        with FastqReader.from_bytes(raw) as reader:
            batches = list(reader.iter_batches(batch_size=1))
        assert len(batches) == 2
        assert batches[0][0].id == b"read_1"
        assert batches[1][0].seq.tobytes() == b"TTTTCCCC"
        ```
    """

    __slots__ = ("_truncate_id", "_uppercase", "_phred_offset", "_buf", "_eof", "_rem")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        truncate_id: bool = True,
        uppercase: bool = True,
        phred_offset: int = 33,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful FASTQ stream reader.

        Args:
            handle: Open binary stream yielding uncompressed FASTQ bytes.
            truncate_id: When `True`, keep only the first whitespace-delimited token after `@`
                as the read identifier; when `False`, preserve the full header line.
            uppercase: When `True`, normalize lowercase ASCII bases (`a`/`c`/`g`/`t`/`n`) to
                uppercase during parsing.
            phred_offset: ASCII offset subtracted from quality characters (`33` for Sanger /
                Illumina 1.8+, or `64` for legacy Illumina 1.3–1.7).
            chunk_size: Read buffer size in bytes for incremental streaming chunks.

        Raises:
            ValueError: If `phred_offset` is not `33` or `64`.
        """
        if phred_offset not in (33, 64):
            raise ValueError(f"phred_offset must be 33 or 64, got {phred_offset}.")
        self._truncate_id = bool(truncate_id)
        self._uppercase = bool(uppercase)
        self._phred_offset = int(phred_offset)
        self._buf = bytearray()
        self._eof = False
        self._rem: Reads | None = None
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match FASTQ record structure.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when the trimmed buffer begins with `@` and contains a `+` separator
            line within the first few lines.
        """
        s = peek.lstrip(b" \t\r\n")
        if not s.startswith(b"@"):
            return False
        lines = s.splitlines()
        return len(lines) >= 3 and any(ln.startswith(b"+") for ln in lines[1:8])

    # Multi-Line Wrapped FASTQ Fallback & Streaming Parser --------------------------------------------------------------
    @staticmethod
    def _extract_id(header: bytes, truncate_id: bool) -> bytes:
        stripped = header.strip(b" \t\r")
        if truncate_id:
            parts = stripped.split(None, 1)
            return parts[0] if parts else b""
        return stripped

    @classmethod
    def _consume_records_from_buffer(
        cls,
        buf: bytearray,
        *,
        eof: bool,
        truncate_id: bool,
        uppercase: bool,
        limit: int | None = None,
    ) -> tuple[list[bytes], list[bytes], list[bytes]]:
        r"""Consume complete 4-line or wrapped multi-line FASTQ records from `buf`, leaving any partial tail intact."""
        ids_out: list[bytes] = []
        seqs_out: list[bytes] = []
        quals_out: list[bytes] = []
        n = len(buf)
        pos = 0

        while pos < n:
            if limit is not None and len(ids_out) >= limit:
                break
            while pos < n and buf[pos] in (10, 13, 32, 9):
                pos += 1
            if pos >= n:
                break
            if buf[pos] != 64:  # '@'
                raise ValueError(f"Expected FASTQ '@' record header at byte {pos}, found {chr(buf[pos])!r}.")

            nl0 = buf.find(10, pos + 1)
            if nl0 == -1:
                if eof:
                    raise ValueError("Truncated FASTQ record: missing sequence and quality lines.")
                break
            header_bytes = bytes(buf[pos + 1 : nl0])

            seq_chunks: list[bytes] = []
            seq_len = 0
            cur = nl0 + 1
            found_plus = False
            nl_plus = -1
            while cur < n:
                nl = buf.find(10, cur)
                if nl == -1:
                    if eof:
                        line = bytes(buf[cur:])
                        if line.startswith(b"+"):
                            found_plus, nl_plus = True, n
                        cur = n
                    break
                if buf[cur] == 43:  # '+'
                    found_plus = True
                    nl_plus = nl
                    break
                norm_s = Seqs.normalize_seq_bytes(bytes(buf[cur:nl]), uppercase=uppercase)
                seq_chunks.append(norm_s)
                seq_len += len(norm_s)
                cur = nl + 1

            if not found_plus:
                if eof:
                    raise ValueError("Truncated FASTQ record: missing '+' separator line.")
                break

            qual_chunks: list[bytes] = []
            qual_len = 0
            q_cur = nl_plus + 1
            complete_qual = seq_len == 0
            if seq_len == 0 and q_cur < n:
                nl_empty = buf.find(10, q_cur)
                if nl_empty == -1 and not eof:
                    break
                if nl_empty != -1 and nl_empty == q_cur or (nl_empty == q_cur + 1 and buf[q_cur] == 13):
                    q_cur = nl_empty + 1

            while not complete_qual and q_cur < n:
                nl_q = buf.find(10, q_cur)
                if nl_q == -1:
                    if not eof:
                        break
                    norm_q = Seqs.normalize_seq_bytes(bytes(buf[q_cur:]), uppercase=False)
                    q_cur = n
                else:
                    norm_q = Seqs.normalize_seq_bytes(bytes(buf[q_cur:nl_q]), uppercase=False)
                    q_cur = nl_q + 1
                qual_chunks.append(norm_q)
                qual_len += len(norm_q)
                if qual_len >= seq_len:
                    complete_qual = True
                    break

            if not complete_qual:
                if eof:
                    raise ValueError(
                        f"Truncated FASTQ quality block for {header_bytes!r}: got {qual_len} bytes, expected {seq_len}."
                    )
                break
            if qual_len != seq_len:
                raise ValueError(
                    f"FASTQ quality length ({qual_len}) does not match sequence length ({seq_len}) for {header_bytes!r}."
                )

            ids_out.append(cls._extract_id(header_bytes, truncate_id))
            seqs_out.append(b"".join(seq_chunks) if len(seq_chunks) != 1 else seq_chunks[0])
            quals_out.append(b"".join(qual_chunks) if len(qual_chunks) != 1 else qual_chunks[0])
            pos = q_cur

        if pos > 0:
            del buf[:pos]
        elif eof:
            buf.clear()
        return ids_out, seqs_out, quals_out

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        truncate_id: bool = True,
        uppercase: bool = True,
        phred_offset: int = 33,
        limit: int | None = None,
    ) -> Reads:
        r"""Parse an in-memory FASTQ byte buffer into a contiguous `Reads` batch.

        Attempts the parallel Rust SIMD 4-line parser first and transparently falls back to
        multi-line wrapped FASTQ parsing if non-4-line records are encountered.

        Args:
            raw: Uncompressed FASTQ byte buffer (`bytes`, `bytearray`, `memoryview`, or `Buffer`).
            truncate_id: When `True`, truncate each `@` header at the first whitespace byte.
            uppercase: When `True`, convert lowercase sequence letters to uppercase.
            phred_offset: ASCII Phred quality encoding offset (`33` or `64`).
            limit: Maximum number of read records to parse, or `None` to parse the full buffer.

        Returns:
            Contiguous [`Reads`][baclib.seq.models.Reads] Structure-of-Arrays batch with decoded
            `uint8` Phred quality scores in `Reads.quals`.

        Raises:
            ValueError: If `phred_offset` is not `33` or `64`, or if a fallback wrapped FASTQ
                record is truncated or has mismatched sequence and quality lengths.

        Examples:
            Parse raw FASTQ bytes with Phred-64 encoding and a record limit:

            ```python
            from baclib.io.fastq import FastqReader

            fq = b"@r1\nacgt\n+\nhhhh\n@r2\ntttt\n+\nBBBB\n"
            batch = FastqReader.parse_bytes(fq, phred_offset=64, limit=1)
            assert len(batch) == 1
            assert batch[0].seq.tobytes() == b"ACGT"
            assert int(batch[0].qual[0]) == 40
            ```
        """
        if phred_offset not in (33, 64):
            raise ValueError(f"phred_offset must be 33 or 64, got {phred_offset}.")
        if limit is not None and limit <= 0:
            return Reads.empty()
        buf_bytes = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(buf_bytes, dtype=np.uint8)
        if len(u8) == 0:
            return Reads.empty()

        max_recs = int(limit) if limit is not None else 0
        ok, n_recs, max_id, ids_flat, seqs, quals, offs, lens = NativeIO.fastq_parse_4line(
            u8, bool(truncate_id), bool(uppercase), int(phred_offset), max_recs
        )
        if ok:
            if n_recs == 0:
                return Reads.empty()
            return Reads(ids=ids_flat.view(f"|S{max_id}"), seqs=seqs, offsets=offs, lengths=lens, quals=quals)

        mut_buf = bytearray(buf_bytes)
        ids_l, seqs_l, quals_l = cls._consume_records_from_buffer(
            mut_buf,
            eof=True,
            truncate_id=bool(truncate_id),
            uppercase=bool(uppercase),
            limit=limit,
        )
        if not ids_l:
            return Reads.empty()
        return Reads.from_parts(ids_l, seqs_l, quals_l, normalize=False, uppercase=False, phred_offset=phred_offset)

    def _pull_chunk_batch(self, max_recs: int = 0, max_bp: int = 0) -> Reads | None:
        if self._rem is not None and len(self._rem) > 0:
            out = self._rem
            self._rem = None
            return out
        buf = self._buf
        while True:
            if not self._eof and not buf:
                chunk = self._handle.read(self._chunk_size)
                if not chunk:
                    self._eof = True
                else:
                    buf.extend(chunk)
            if not buf:
                return None
            while True:
                u8_view = np.frombuffer(buf, dtype=np.uint8)
                res_c, consumed = NativeIO.fastq_parse_4line_chunk(
                    u8_view,
                    self._truncate_id,
                    self._uppercase,
                    self._phred_offset,
                    max_recs,
                    max_bp,
                    self._eof,
                )
                del u8_view
                if res_c[0]:
                    if consumed > 0:
                        del buf[:consumed]
                    elif self._eof:
                        buf.clear()
                    batch_c = self._tuple_to_reads(res_c)
                    if len(batch_c) > 0:
                        return batch_c
                else:
                    ids_l, seqs_l, quals_l = self._consume_records_from_buffer(
                        buf,
                        eof=self._eof,
                        truncate_id=self._truncate_id,
                        uppercase=self._uppercase,
                        limit=max_recs if max_recs > 0 else None,
                    )
                    if ids_l:
                        return Reads.from_parts(
                            ids_l, seqs_l, quals_l, normalize=False, uppercase=False, phred_offset=self._phred_offset
                        )
                if self._eof:
                    return None
                chunk = self._handle.read(self._chunk_size)
                if not chunk:
                    self._eof = True
                else:
                    buf.extend(chunk)

    def iter_batches(self, batch_size: int = 4096) -> Iterator[Reads]:
        r"""Stream contiguous `Reads` batches of up to `batch_size` records.

        Args:
            batch_size: Maximum number of reads emitted per yielded batch (must be `>= 1`).

        Yields:
            Contiguous [`Reads`][baclib.seq.models.Reads] batches containing up to `batch_size`
            records each (the final batch may be smaller).

        Raises:
            ValueError: If `batch_size < 1`.

        Examples:
            Iterate over reads in fixed-size batches:

            ```python
            from baclib.io.fastq import FastqReader

            fq = b"@r1\nACGT\n+\nIIII\n@r2\nTGCA\n+\nHHHH\n@r3\nGGCC\n+\nGGGG\n"
            with FastqReader.from_bytes(fq) as reader:
                sizes = [len(b) for b in reader.iter_batches(batch_size=2)]
            assert sizes == [2, 1]
            ```
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        target = int(batch_size)
        acc: list[Reads] = []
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
                    out = acc[0] if len(acc) == 1 else Reads.concat(acc)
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
            yield acc[0] if len(acc) == 1 else Reads.concat(acc)

    def _iter_records(self) -> Iterator[Read]:
        while (batch := self._pull_chunk_batch()) is not None:
            n = len(batch)
            for i in range(n):
                self._rem = batch[i + 1 :] if i + 1 < n else None
                yield batch[i]

    def load(self, limit: int | None = None, *, max_bases: int | None = None) -> Reads:
        r"""Load reads from the stream into a contiguous `Reads` batch.

        Supports capping memory usage either by record count (`limit`) or cumulative base count
        (`max_bases`). Any unconsumed reads remain buffered on the reader for subsequent calls.

        Args:
            limit: Maximum number of read records to load, or `None` for no record-count cap.
            max_bases: Soft upper bound on cumulative nucleotide bases to load (capped internally
                at 2 billion bases per batch), or `None` for no explicit base cap.

        Returns:
            Contiguous [`Reads`][baclib.seq.models.Reads] batch (empty if EOF or non-positive
            limits are supplied).

        Examples:
            Load a bounded prefix of reads capped by total bases:

            ```python
            from baclib.io.fastq import FastqReader

            fq = b"@r1\nACGTACGT\n+\nIIIIIIII\n@r2\nGGGGCCCC\n+\nIIIIIIII\n"
            with FastqReader.from_bytes(fq) as reader:
                first = reader.load(max_bases=10)
                rest = reader.load()
            assert len(first) == 1 and first[0].id == b"r1"
            assert len(rest) == 1 and rest[0].id == b"r2"
            ```
        """
        if (limit is not None and limit <= 0) or (max_bases is not None and max_bases <= 0):
            return Reads.empty()
        is_fresh = not self._eof and not self._buf and self._rem is None and not self._stream_started
        if limit is None and max_bases is None and is_fresh:
            if self._raw_bytes is not None or isinstance(self._handle, BytesIO):
                self._eof = True
                return self.parse_bytes(
                    self._read_all_bytes(),
                    truncate_id=self._truncate_id,
                    uppercase=self._uppercase,
                    phred_offset=self._phred_offset,
                )
            raw_all = self._read_all_bytes()
            self._eof = True
            if memoryview(raw_all).nbytes < 3_800_000_000:
                return self.parse_bytes(
                    raw_all,
                    truncate_id=self._truncate_id,
                    uppercase=self._uppercase,
                    phred_offset=self._phred_offset,
                )
            self._buf = bytearray(raw_all)

        target = int(limit) if limit is not None else (1 << 60)
        bp_cap = min(int(max_bases), 2_000_000_000) if max_bases is not None else 2_000_000_000
        batches: list[Reads] = []
        acc_recs = 0
        acc_bp = 0
        while acc_recs < target and acc_bp < bp_cap:
            rem = target - acc_recs
            rem_bp = max(bp_cap - acc_bp, 1)
            batch_c = self._pull_chunk_batch(0 if rem >= (1 << 59) else rem, rem_bp)
            if batch_c is None:
                break
            if len(batch_c) > rem:
                self._rem = batch_c[rem:]
                batch_c = batch_c[:rem]
            cum_bp = np.cumsum(batch_c.lengths, dtype=np.int64) + acc_bp
            if cum_bp[-1] > bp_cap:
                keep_n = int(np.searchsorted(cum_bp, bp_cap, side="right"))
                if acc_bp == 0 and keep_n == 0:
                    keep_n = 1
                if keep_n < len(batch_c):
                    tail = batch_c[keep_n:]
                    self._rem = tail if self._rem is None else Reads.concat((tail, self._rem))
                if keep_n > 0:
                    batches.append(batch_c[:keep_n])
                break
            batches.append(batch_c)
            acc_recs += len(batch_c)
            acc_bp = int(cum_bp[-1])

        if not batches:
            return Reads.empty()
        return batches[0] if len(batches) == 1 else Reads.concat(batches)

    # Native `libz` / BGZF + `BloomFilter` Streaming Read Sieve ---------------------------------------------------------
    @staticmethod
    def _is_native_gz_or_plain_path(src: object) -> Path | None:
        if not isinstance(src, (str, Path)):
            return None
        path = Path(src)
        name_low = path.name.lower()
        if name_low.endswith(
            (".fastq", ".fq", ".fastq.gz", ".fq.gz", ".fastq.zst", ".fq.zst", ".fastq.zstd", ".fq.zstd")
        ):
            return path
        return None

    @staticmethod
    def _tuple_to_reads(
        parsed: tuple[
            bool, int, int, Types.UInt8Array, Types.UInt8Array, Types.UInt8Array, Types.Int32Array, Types.Int32Array
        ],
    ) -> Reads:
        _, n_recs, max_id, ids_flat, seqs, quals, offs, lens = parsed
        if n_recs == 0:
            return Reads.empty()
        return Reads(ids=ids_flat.view(f"|S{max_id}"), seqs=seqs, offsets=offs, lengths=lens, quals=quals)

    @classmethod
    def _sieve_reads_batch(
        cls,
        batch: Reads,
        bloom: BloomFilter,
        hasher: SeqHasherBase,
        k: int,
        canonical: bool,
        min_hits: int,
    ) -> Reads:
        if len(batch) == 0 or min_hits <= 0:
            return batch
        n = len(batch)
        id_stride = max(batch.ids.dtype.itemsize, 1)
        ids_u8 = np.ascontiguousarray(batch.ids).view(np.uint8).reshape(n, id_stride)
        buf_4line = NativeIO.fastq_format_batch(
            ids_u8,
            n,
            id_stride,
            batch.seqs,
            batch.quals,
            batch.offsets,
            batch.lengths,
            False,
            0,
            33,
            True,
            73,
            as_buffer=True,
        )
        res, _ = NativeIO.fastq_sieve_chunk(
            np.frombuffer(buf_4line, dtype=np.uint8),
            True,
            False,
            False,
            33,
            0,
            hasher.seed_lut,
            hasher.comp_seed_lut,
            k,
            canonical,
            bloom.words,
            bloom.n_blocks,
            bloom.k_hashes,
            min_hits,
        )
        return cls._tuple_to_reads(res)

    @classmethod
    def _stream_filtered_handle(
        cls,
        handle: IO[bytes],
        bloom: BloomFilter,
        hasher: SeqHasherBase,
        eff_k: int,
        eff_canon: bool,
        req_hits: int,
        truncate_id: bool,
        uppercase: bool,
        phred_offset: int,
        chunk_size: int,
        limit: int | None,
    ) -> Iterator[Reads]:
        buf = bytearray()
        rem = None if limit is None else int(limit)
        while rem is None or rem > 0:
            chunk = handle.read(chunk_size)
            eof = not chunk
            if chunk:
                buf.extend(chunk)
            if not buf:
                break
            u8_view = np.frombuffer(buf, dtype=np.uint8)
            res_c, consumed = NativeIO.fastq_sieve_chunk(
                u8_view,
                eof,
                truncate_id,
                uppercase,
                phred_offset,
                0 if rem is None else rem,
                hasher.seed_lut,
                hasher.comp_seed_lut,
                eff_k,
                eff_canon,
                bloom.words,
                bloom.n_blocks,
                bloom.k_hashes,
                req_hits,
            )
            del u8_view
            if res_c[0]:
                if rem is not None and consumed > 0:
                    n_scanned = max(bytes(buf[:consumed]).count(b"\n") // 4, res_c[1])
                    rem = max(0, rem - n_scanned)
                if consumed > 0:
                    del buf[:consumed]
                elif eof:
                    buf.clear()
                batch_c = cls._tuple_to_reads(res_c)
                if len(batch_c) > 0:
                    yield batch_c
            else:
                ids_l, seqs_l, quals_l = cls._consume_records_from_buffer(
                    buf,
                    eof=eof,
                    truncate_id=truncate_id,
                    uppercase=uppercase,
                    limit=rem,
                )
                if ids_l:
                    if rem is not None:
                        rem = max(0, rem - len(ids_l))
                    fb = Reads.from_parts(
                        ids_l, seqs_l, quals_l, normalize=False, uppercase=False, phred_offset=phred_offset
                    )
                    kept = cls._sieve_reads_batch(fb, bloom, hasher, eff_k, eff_canon, req_hits)
                    if len(kept) > 0:
                        yield kept
            if eof:
                break

    @classmethod
    def iter_filtered(
        cls,
        source: str | Path | Buffer | IO[bytes],
        bloom: BloomFilter,
        *,
        hasher: SeqHasherBase = NtHash2.DNA,
        k: int = 31,
        canonical: bool = True,
        min_hits: int = 1,
        truncate_id: bool = True,
        uppercase: bool = True,
        phred_offset: int = 33,
        chunk_size: int = 8 * 1024 * 1024,
        limit: int | None = None,
    ) -> Iterator[Reads]:
        r"""Stream FASTQ reads matching a rolling $k$-mer `BloomFilter` sieve.

        Evaluates rolling $k$-mer hashes against `bloom` directly inside the Rust FASTQ parser
        so non-matching reads are discarded before allocating Python or NumPy buffers. Native
        plain, `.gz`, and `.zst` file paths take a zero-copy file-backed fast path when
        `limit=None`.

        Args:
            source: File path (`str` or `Path`), raw FASTQ `Buffer`, or readable binary stream.
            bloom: Pre-populated [`BloomFilter`][baclib.hashing.BloomFilter] containing target
                $k$-mer hashes built with matching `hasher`, `k`, and `canonical` settings.
            hasher: Sequence $k$-mer hasher (defaults to [`NtHash2.DNA`][baclib.seq.hashing.NtHash2]).
            k: $k$-mer length used for rolling hash queries.
            canonical: When `True`, hash canonical $k$-mers ($\min(\text{fwd}, \text{rc})$).
            min_hits: Minimum number of $k$-mer hits required for a read to pass the filter.
            truncate_id: When `True`, truncate each `@` header at the first whitespace byte.
            uppercase: When `True`, normalize bases to uppercase in retained reads.
            phred_offset: ASCII Phred quality encoding offset (`33` or `64`).
            chunk_size: Chunk size in bytes when streaming from handles or buffers.
            limit: Maximum number of input records to inspect, or `None` to scan the full stream.

        Yields:
            Non-empty [`Reads`][baclib.seq.models.Reads] batches containing only reads with at
            least `min_hits` matching $k$-mers in `bloom`.

        Raises:
            ValueError: If `phred_offset` is not `33` or `64`, or if `k` / `canonical` are
                invalid for `hasher`.

        Examples:
            Recruit reads sharing at least one canonical 7-mer with a target replicon:

            ```python
            from baclib.hashing import BloomFilter
            from baclib.io.fastq import FastqReader
            from baclib.seq.alphabet import Alphabet
            from baclib.seq.hashing import NtHash2
            from baclib.seq.kmers.seeds import MinimizerSeeder
            from baclib.seq.models import Reads, Seqs

            target = Seqs.from_parts([b"NC_000913"], [b"ATGCGTACGTAGCTAGCTAG"])
            seeds = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=7, w=1, canonical=True)(target)
            bloom = BloomFilter.from_hashes(seeds.hashes, fpr=0.001)

            fq = (
                b"@hit\nATGCGTACGTAGCTAGCTAG\n+\nIIIIIIIIIIIIIIIIIIII\n"
                b"@miss\nCCCCCCCCCCCCCCCCCCCC\n+\nIIIIIIIIIIIIIIIIIIII\n"
            )
            kept = Reads.concat(FastqReader.iter_filtered(fq, bloom, hasher=NtHash2.DNA, k=7, min_hits=1))
            assert len(kept) == 1 and kept[0].id == b"hit"
            ```
        """
        if phred_offset not in (33, 64):
            raise ValueError(f"phred_offset must be 33 or 64, got {phred_offset}.")
        if limit is not None and limit <= 0:
            return
        eff_k, eff_canon, _, _ = SeqHasherBase.validate_kmer_params(hasher.target_alphabet, hasher, k, canonical)
        req_hits = max(int(min_hits), 0)

        if limit is None and (native_path := cls._is_native_gz_or_plain_path(source)) is not None:
            res = NativeIO.fastq_sieve_file(
                str(native_path).encode("utf-8"),
                truncate_id,
                uppercase,
                phred_offset,
                0,
                hasher.seed_lut,
                hasher.comp_seed_lut,
                eff_k,
                eff_canon,
                bloom.words,
                bloom.n_blocks,
                bloom.k_hashes,
                req_hits,
            )
            if res[0]:
                batch = cls._tuple_to_reads(res)
                if len(batch) > 0:
                    yield batch
                return

        if isinstance(source, (bytes, bytearray, memoryview)):
            u8 = np.frombuffer(source, dtype=np.uint8)
            res, _ = NativeIO.fastq_sieve_chunk(
                u8,
                True,
                truncate_id,
                uppercase,
                phred_offset,
                0 if limit is None else int(limit),
                hasher.seed_lut,
                hasher.comp_seed_lut,
                eff_k,
                eff_canon,
                bloom.words,
                bloom.n_blocks,
                bloom.k_hashes,
                req_hits,
            )
            if res[0]:
                batch = cls._tuple_to_reads(res)
                if len(batch) > 0:
                    yield batch
                return
            full = cls.parse_bytes(
                source, truncate_id=truncate_id, uppercase=uppercase, phred_offset=phred_offset, limit=limit
            )
            kept = cls._sieve_reads_batch(full, bloom, hasher, eff_k, eff_canon, req_hits)
            if len(kept) > 0:
                yield kept
            return

        if isinstance(source, (str, Path)):
            with cls._open_path(source, "rb") as fh:
                yield from cls._stream_filtered_handle(
                    fh,
                    bloom,
                    hasher,
                    eff_k,
                    eff_canon,
                    req_hits,
                    truncate_id,
                    uppercase,
                    phred_offset,
                    chunk_size,
                    limit,
                )
        elif isinstance(source, Buffer):
            yield from cls._stream_filtered_handle(
                BytesIO(memoryview(source).tobytes()),
                bloom,
                hasher,
                eff_k,
                eff_canon,
                req_hits,
                truncate_id,
                uppercase,
                phred_offset,
                chunk_size,
                limit,
            )
        else:
            yield from cls._stream_filtered_handle(
                source,
                bloom,
                hasher,
                eff_k,
                eff_canon,
                req_hits,
                truncate_id,
                uppercase,
                phred_offset,
                chunk_size,
                limit,
            )


class FastqWriter(_BaseFastqIO, BaseWriter[Seq[Any], Seqs[Any]]):
    r"""Parallel Rust SIMD FASTQ 4-line stream writer and batch serializer.

    Serializes both [`Reads`][baclib.seq.models.Reads] (encoding per-base `uint8` Phred scores
    as ASCII $\min(Q + \text{offset}, 126)$) and plain [`Seqs`][baclib.seq.models.Seqs]
    (synthesizing uniform quality lines using `default_qual`).

    Use [`to_bytes`][baclib.io.base.BaseWriter.to_bytes] or
    [`to_file`][baclib.io.base.BaseWriter.to_file] for one-shot serialization, or
    [`from_file`][baclib.io.base.BaseWriter.from_file] as a context manager for streaming
    output (including `.fastq.gz` and `.fastq.zst`).

    Examples:
        Write plain `Seqs` as synthetic Q40 FASTQ records:

        ```python
        from baclib.io.fastq import FastqReader, FastqWriter
        from baclib.seq.models import Seqs

        seqs = Seqs.from_parts([b"dnaA_frag"], [b"ATGAAACGC"])
        raw = FastqWriter.to_bytes(seqs, phred_offset=33, default_qual=40)
        assert raw == b"@dnaA_frag\nATGAAACGC\n+\nIIIIIIIII\n"
        parsed = FastqReader.parse_bytes(raw)
        assert int(parsed[0].qual[0]) == 40
        ```
    """

    __slots__ = ("_phred_offset", "_default_qual", "_use_indices", "_record_index")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        phred_offset: int = 33,
        default_qual: int = 40,
        use_indices: bool = False,
    ) -> None:
        r"""Initialize the stateful FASTQ stream writer.

        Args:
            handle: Open writable binary stream for formatted FASTQ output.
            phred_offset: ASCII Phred quality offset (`33` for Sanger / Illumina 1.8+, or `64`
                for legacy Illumina 1.3–1.7).
            default_qual: Uniform Phred quality score (clamped to `0..93`) synthesized when
                writing plain [`Seq`][baclib.seq.models.Seq] / [`Seqs`][baclib.seq.models.Seqs]
                records without quality arrays.
            use_indices: When `True`, replace sequence identifiers with monotonically increasing
                0-based integer record indices (`@0`, `@1`, ...).

        Raises:
            ValueError: If `phred_offset` is not `33` or `64`.
        """
        if phred_offset not in (33, 64):
            raise ValueError(f"phred_offset must be 33 or 64, got {phred_offset}.")
        super().__init__(handle)
        self._phred_offset = int(phred_offset)
        self._default_qual = min(max(int(default_qual), 0), 93)
        self._use_indices = bool(use_indices)
        self._record_index = 0

    def _format_scalar(self, item: Seq[Any]) -> bytes:
        if self._use_indices:
            hdr = b"%d" % self._record_index
            self._record_index += 1
        else:
            hdr = bytes(item.id)
        seq_b = item.seq.tobytes()
        if isinstance(item, Read):
            q_arr = np.minimum(item.qual.astype(np.uint16) + np.uint16(self._phred_offset), 126).astype(np.uint8)
            qual_b = q_arr.tobytes()
        else:
            qual_b = bytes([min(126, self._default_qual + self._phred_offset)]) * len(seq_b)
        return b"@%s\n%s\n+\n%s\n" % (hdr, seq_b, qual_b)

    def _format_batch_impl(self, batch: Seqs[Any], *, as_buffer: bool) -> Buffer:
        n = len(batch)
        if n == 0:
            return b""
        id_stride = max(batch.ids.dtype.itemsize, 1)
        ids_u8 = np.ascontiguousarray(batch.ids).view(np.uint8).reshape(n, id_stride)
        base_idx = self._record_index
        if self._use_indices:
            self._record_index += n
        is_reads = isinstance(batch, Reads)
        q_buf = batch.quals if is_reads else Types.EMPTY_U8
        return NativeIO.fastq_format_batch(
            ids_u8,
            n,
            id_stride,
            batch.seqs,
            q_buf,
            batch.offsets,
            batch.lengths,
            self._use_indices,
            base_idx,
            self._phred_offset,
            is_reads,
            min(126, self._default_qual + self._phred_offset),
            as_buffer=as_buffer,
        )

    def _format_batch(self, batch: Seqs[Any]) -> bytes:
        out = self._format_batch_impl(batch, as_buffer=False)
        return out if isinstance(out, bytes) else bytes(out)

    def _format_batch_buffer(self, batch: Seqs[Any]) -> Buffer:
        return self._format_batch_impl(batch, as_buffer=True)
