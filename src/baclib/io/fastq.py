"""High-performance parallel Rust SIMD FASTQ stream/batch readers, writers, and paired-end helpers."""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, BytesIO, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar

import numpy as np

from baclib.hashing import BloomFilter
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.native.io import NativeIO
from baclib.seq.hashing import NtHash2, SeqHasherBase
from baclib.seq.models import Read, Reads, Seq, Seqs
from baclib.types import Types


class _BaseFastqIO:
    _FORMAT: ClassVar[BioFormat | None] = BioFormat.FASTQ
    __slots__ = ()


class FastqReader(_BaseFastqIO, BaseReader[Read, Reads]):
    r"""High-performance stateful FASTQ stream iterator and parallel SIMD batch loader."""

    __slots__ = ("_truncate_id", "_uppercase", "_phred_offset")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        truncate_id: bool = True,
        uppercase: bool = True,
        phred_offset: int = 33,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        if phred_offset not in (33, 64):
            raise ValueError(f"phred_offset must be 33 or 64, got {phred_offset}.")
        self._truncate_id = bool(truncate_id)
        self._uppercase = bool(uppercase)
        self._phred_offset = int(phred_offset)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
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
        r"""Parse an in-memory FASTQ byte buffer into a contiguous [`Reads`][baclib.seq.models.Reads] batch."""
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

    def _iter_records(self) -> Iterator[Read]:
        buf = bytearray()
        while True:
            chunk = self._handle.read(self._chunk_size)
            eof = not chunk
            if chunk:
                buf.extend(chunk)
            if not buf:
                break
            u8_view = np.frombuffer(buf, dtype=np.uint8)
            res_c, consumed = NativeIO.fastq_parse_4line_chunk(
                u8_view,
                self._truncate_id,
                self._uppercase,
                self._phred_offset,
                0,
                0,
                eof,
            )
            del u8_view
            if res_c[0]:
                if consumed > 0:
                    del buf[:consumed]
                elif eof:
                    buf.clear()
                batch_c = self._tuple_to_reads(res_c)
                if len(batch_c) > 0:
                    yield from batch_c
            else:
                ids_l, seqs_l, quals_l = self._consume_records_from_buffer(
                    buf,
                    eof=eof,
                    truncate_id=self._truncate_id,
                    uppercase=self._uppercase,
                )
                if ids_l:
                    yield from Reads.from_parts(
                        ids_l, seqs_l, quals_l, normalize=False, uppercase=False, phred_offset=self._phred_offset
                    )
            if eof:
                break

    def load(self, limit: int | None = None, *, max_bases: int | None = None) -> Reads:
        if (limit is not None and limit <= 0) or (max_bases is not None and max_bases <= 0):
            return Reads.empty()
        if limit is None and max_bases is None and (self._raw_bytes is not None or isinstance(self._handle, BytesIO)):
            return self.parse_bytes(
                self._read_all_bytes(),
                truncate_id=self._truncate_id,
                uppercase=self._uppercase,
                phred_offset=self._phred_offset,
                limit=limit,
            )

        target = int(limit) if limit is not None else (1 << 60)
        bp_cap = min(int(max_bases), 2_000_000_000) if max_bases is not None else 2_000_000_000
        if limit is None and max_bases is None:
            raw_all = self._read_all_bytes()
            if memoryview(raw_all).nbytes < 3_800_000_000:
                return self.parse_bytes(
                    raw_all,
                    truncate_id=self._truncate_id,
                    uppercase=self._uppercase,
                    phred_offset=self._phred_offset,
                )
            buf = bytearray(raw_all)
        else:
            buf = bytearray()

        batches: list[Reads] = []
        acc_recs = 0
        acc_bp = 0
        while acc_recs < target and acc_bp < bp_cap:
            chunk = self._handle.read(self._chunk_size)
            eof = not chunk
            if chunk:
                buf.extend(chunk)
            if not buf:
                break
            rem = target - acc_recs
            rem_bp = max(bp_cap - acc_bp, 1)
            u8_view = np.frombuffer(buf, dtype=np.uint8)
            res_c, consumed = NativeIO.fastq_parse_4line_chunk(
                u8_view,
                self._truncate_id,
                self._uppercase,
                self._phred_offset,
                0 if rem >= (1 << 59) else rem,
                rem_bp,
                eof,
            )
            del u8_view
            if res_c[0]:
                if consumed > 0:
                    del buf[:consumed]
                elif eof:
                    buf.clear()
                batch_c = self._tuple_to_reads(res_c)
                if len(batch_c) > 0:
                    cum_bp = np.cumsum(batch_c.lengths, dtype=np.int64) + acc_bp
                    if cum_bp[-1] > bp_cap:
                        keep_n = int(np.searchsorted(cum_bp, bp_cap, side="right"))
                        if acc_bp == 0 and keep_n == 0:
                            keep_n = 1
                        if keep_n > 0:
                            sub = batch_c[:keep_n]
                            batches.append(sub)
                        break
                    batches.append(batch_c)
                    acc_recs += len(batch_c)
                    acc_bp = int(cum_bp[-1])
            else:
                ids_l, seqs_l, quals_l = self._consume_records_from_buffer(
                    buf,
                    eof=eof,
                    truncate_id=self._truncate_id,
                    uppercase=self._uppercase,
                    limit=rem,
                )
                if ids_l:
                    keep_ids: list[bytes] = []
                    keep_seqs: list[bytes] = []
                    keep_quals: list[bytes] = []
                    hit_cap = False
                    for rid, rs, rq in zip(ids_l, seqs_l, quals_l, strict=True):
                        if acc_bp > 0 and acc_bp + len(rs) > bp_cap:
                            hit_cap = True
                            break
                        keep_ids.append(rid)
                        keep_seqs.append(rs)
                        keep_quals.append(rq)
                        acc_bp += len(rs)
                    if keep_ids:
                        batches.append(
                            Reads.from_parts(
                                keep_ids,
                                keep_seqs,
                                keep_quals,
                                normalize=False,
                                uppercase=False,
                                phred_offset=self._phred_offset,
                            )
                        )
                        acc_recs += len(keep_ids)
                    if hit_cap:
                        break
            if eof:
                break

        if not batches:
            return Reads.empty()
        return batches[0] if len(batches) == 1 else Reads.concat(batches)

    # Paired-End Loader -------------------------------------------------------------------------------------------------
    @classmethod
    def _load_one_source(
        cls,
        src: str | Path | Buffer | IO[bytes],
        *,
        limit: int | None,
        kwargs: dict[str, Any],
    ) -> Reads:
        if isinstance(src, (str, Path)):
            with cls.from_file(src, **kwargs) as rdr:
                return rdr.load(limit=limit)
        if isinstance(src, (bytes, bytearray, memoryview, Buffer)):
            return cls.parse_bytes(
                src,
                truncate_id=kwargs.get("truncate_id", True),
                uppercase=kwargs.get("uppercase", True),
                phred_offset=kwargs.get("phred_offset", 33),
                limit=limit,
            )
        return cls(src, **kwargs).load(limit=limit)

    @classmethod
    def read_paired(
        cls,
        r1: str | Path | Buffer | IO[bytes],
        r2: str | Path | Buffer | IO[bytes] | None = None,
        *,
        verify_mate_ids: bool = True,
        limit: int | None = None,
        **kwargs: Any,
    ) -> tuple[Reads, Reads]:
        r"""Load paired-end reads from twin `(r1, r2)` sources or a single interleaved stream (`r2=None`)."""
        if r2 is None:
            interleaved = cls._load_one_source(r1, limit=(None if limit is None else int(limit) * 2), kwargs=kwargs)
            if len(interleaved) % 2 != 0:
                raise ValueError(f"Interleaved FASTQ stream has an odd number of reads ({len(interleaved)}).")
            idx1 = np.arange(0, len(interleaved), 2, dtype=np.int64)
            idx2 = np.arange(1, len(interleaved), 2, dtype=np.int64)
            reads1, reads2 = interleaved[idx1], interleaved[idx2]
        else:
            reads1 = cls._load_one_source(r1, limit=limit, kwargs=kwargs)
            reads2 = cls._load_one_source(r2, limit=limit, kwargs=kwargs)
            if len(reads1) != len(reads2):
                raise ValueError(f"Mate count mismatch: R1 has {len(reads1)} reads, R2 has {len(reads2)} reads.")

        if verify_mate_ids and len(reads1) > 0 and (bad := NativeIO.fastq_verify_mate_ids(reads1.ids, reads2.ids)) >= 0:
            raise ValueError(f"Paired-end mate ID mismatch at index {bad}: {reads1.ids[bad]!r} vs {reads2.ids[bad]!r}.")
        return reads1, reads2

    # Native `libz` / BGZF + `BloomFilter` Streaming Read Sieve ---------------------------------------------------------
    @staticmethod
    def _is_native_gz_or_plain_path(src: object) -> Path | None:
        if not isinstance(src, (str, Path)):
            return None
        path = Path(src)
        name_low = path.name.lower()
        if name_low.endswith((".fastq", ".fq", ".fastq.gz", ".fq.gz")):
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
        r"""Stream chunks from `source` and yield `Reads` batches passing `bloom` (`>= min_hits` rolling $k$-mer hits)."""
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
    r"""High-performance parallel SIMD FASTQ stream writer and batch serializer."""

    __slots__ = ("_phred_offset", "_default_qual", "_use_indices", "_record_index")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        phred_offset: int = 33,
        default_qual: int = 40,
        use_indices: bool = False,
    ) -> None:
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

    @classmethod
    def _write_one_dest(
        cls,
        dest: str | Path | IO[bytes],
        batch: Reads | Seqs[Any],
        kwargs: dict[str, Any],
    ) -> int:
        if isinstance(dest, (str, Path)):
            with cls.from_file(dest, **kwargs) as wrt:
                return wrt.write(batch)
        return cls(dest, **kwargs).write(batch)

    @classmethod
    def write_paired(
        cls,
        r1_dest: str | Path | IO[bytes],
        reads1: Reads | Seqs[Any],
        reads2: Reads | Seqs[Any],
        r2_dest: str | Path | IO[bytes] | None = None,
        **kwargs: Any,
    ) -> int:
        r"""Write paired-end reads to twin `(r1_dest, r2_dest)` targets or an interleaved stream (`r2_dest=None`)."""
        if len(reads1) != len(reads2):
            raise ValueError(f"Mate count mismatch: reads1 has {len(reads1)} reads, reads2 has {len(reads2)} reads.")
        if r2_dest is None:
            n = len(reads1)
            if n == 0:
                return cls._write_one_dest(r1_dest, Reads.empty(), kwargs)
            b1 = (
                reads1
                if isinstance(reads1, Reads)
                else Reads.from_seqs(reads1, default_qual=kwargs.get("default_qual", 40))
            )
            b2 = (
                reads2
                if isinstance(reads2, Reads)
                else Reads.from_seqs(reads2, default_qual=kwargs.get("default_qual", 40))
            )
            cat = Reads.concat([b1, b2])
            order = np.empty(2 * n, dtype=np.int64)
            order[0::2] = np.arange(n, dtype=np.int64)
            order[1::2] = np.arange(n, 2 * n, dtype=np.int64)
            return cls._write_one_dest(r1_dest, cat[order], kwargs)
        w1 = cls._write_one_dest(r1_dest, reads1, kwargs)
        w2 = cls._write_one_dest(r2_dest, reads2, kwargs)
        return w1 + w2
