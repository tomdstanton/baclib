r"""[FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) (`.fq`, `.fastq`, `.gz`, `.zst`) streaming readers, paired-end lockstep loaders, [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) sieves, and writers.

FASTQ is the standard sequencing read format for short-read and long-read microbial genomics, pairing
each nucleotide sequence with per-base [Phred quality scores](https://en.wikipedia.org/wiki/Phred_quality_score)
in a 4-line record layout (`@header`, sequence, `+`, ASCII quality).

Encoding & streaming architecture:
    - **Phred quality encoding**: ASCII quality characters $c$ are decoded as
      $Q = \operatorname{ord}(c) - \text{offset}$ into Phred scores ($Q \in [0, 93]$)
      stored in [`Reads`][baclib.seq.reads.Reads] (`phred_offset=33`; legacy offset 64 also
      supported). On write, scores are re-encoded as $\min(Q + \text{offset}, 126)$.
    - **Unified single-end, interleaved, and paired-end (R1 + R2) loading**:
      [`FastqReader`][baclib.io.fastq.FastqReader] reads single-end files (`from_file`), interleaved
      paired-end files (`interleaved="auto"` by default via a non-destructive 64 KiB header peek, or
      explicit `interleaved=True`/`False`), and lockstep dual-file pairs (`from_paired(r1, r2)`),
      stamping [`ReadInfo`][baclib.seq.reads.ReadInfo] metadata (`ReadMate`, `PairOrientation`,
      `ReadChemistry`, `IS_LONG`, `RUN_ID`, and adjacent `PAIR_TAG`), validating mate synchronization
      in [Rust](https://www.rust-lang.org/), and stripping trailing `/1` and `/2` suffixes when
      `truncate_id=True`.
    - **Integrated Rust Bloom filter read sieving**: Passing `bloom` to `FastqReader` evaluates
      rolling [`NtHash2`][baclib.seq.hashing.NtHash2] $k$-mers directly inside Rust so non-matching
      reads or pairs are discarded before allocating Python or [NumPy](https://numpy.org/) buffers.
      In paired mode, `pair_mode="any"` keeps both mates in lockstep whenever either R1 or R2 hits
      the filter (OR-gated), while `pair_mode="both"` requires both mates to hit (AND-gated).
    - **Compression & fallback**: Plain, `.gz`/[BGZF](https://samtools.github.io/hts-specs/SAMv1.pdf),
      `.bz2`, `.xz`, and seekable [Zstandard](https://facebook.github.io/zstd/) (`.zst`) inputs are
      handled transparently, with automatic fallback for wrapped multi-line FASTQ records.

Examples:
    Round-trip sequencing reads through `FastqWriter` and `FastqReader` and verify Phred-33
    decoding (`b"I"` = ASCII 73 $\to Q = 40$, `b"#"` = ASCII 35 $\to Q = 2$):

    ```python
    from baclib.io.fastq import FastqReader, FastqWriter
    from baclib.seq.reads import Reads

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

import bz2
import gzip
import lzma
from collections.abc import Buffer, Iterator
from compression import zstd
from io import BufferedIOBase, BytesIO, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar, Literal, Self

import numpy as np

from baclib._native.io import NativeIO
from baclib.hashing import BloomFilter
from baclib.io.base import BaseReader, BaseWriter, BioFormat, PeekableReader
from baclib.io.zstd import SeekableZstdFile
from baclib.seq.hashing import NtHash2, SeqHasherBase
from baclib.seq.models import Seq, Seqs
from baclib.seq.reads import PairOrientation, Read, ReadChemistry, ReadInfo, Reads
from baclib.types import Types


class _BaseFastqIO:
    """Shared `BioFormat.FASTQ` format binding for [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) readers and writers."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.FASTQ
    __slots__ = ()


class FastqReader(_BaseFastqIO, BaseReader[Read, Reads]):
    r"""Streaming single-end, interleaved, and paired-end [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) reader with [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) sieving.

    Parses standard 4-line FASTQ records into contiguous [`Reads`][baclib.seq.reads.Reads]
    batches (or scalar [`Read`][baclib.seq.reads.Read] cursors) via Rust SIMD kernels,
    falling back to a line-buffered parser for wrapped multi-line records.

    Use [`from_file`][baclib.io.fastq.FastqReader.from_file],
    [`from_paired`][baclib.io.fastq.FastqReader.from_paired], or
    [`from_bytes`][baclib.io.base.BaseReader.from_bytes] for streaming or one-shot loading, and
    pass `bloom` to screen out off-target reads or pairs inside Rust before materialization.

    Examples:
        Recruit paired templates where either mate matches a 7-mer `BloomFilter`:

        ```python
        from baclib.hashing import BloomFilter
        from baclib.io.fastq import FastqReader
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.hashing import NtHash2
        from baclib.seq.kmers.seeds import MinimizerSeeder
        from baclib.seq.models import Seqs

        target = Seqs.from_parts([b"KL1"], [b"ATGCGTACGTAGCTAGCTAG"])
        seeds = MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=7, w=1, canonical=True)(target)
        bf = BloomFilter.from_hashes(seeds.hashes, fpr=0.001)

        r1 = b"@p1/1\nATGCGTACGTAGCTAGCTAG\n+\nIIIIIIIIIIIIIIIIIIII\n@p2/1\nCCCCCCCCCCCCCCCCCCCC\n+\nIIIIIIIIIIIIIIIIIIII\n"
        r2 = b"@p1/2\nTTTTTTTTTTTTTTTTTTTT\n+\nHHHHHHHHHHHHHHHHHHHH\n@p2/2\nGGGGGGGGGGGGGGGGGGGG\n+\nHHHHHHHHHHHHHHHHHHHH\n"
        with FastqReader.from_paired(r1, r2, bloom=bf, hasher=NtHash2.DNA, k=7) as reader:
            kept = reader.load()
        assert len(kept) == 2 and kept.n_pairs == 1 and kept[0].id == b"p1" and kept[1].id == b"p1"
        ```
    """

    type PairSieveMode = Literal["any", "both"]
    type InterleavedMode = bool | Literal["auto"]

    _AUTO_PEEK_BYTES: ClassVar[int] = 65_536

    __slots__ = (
        "_truncate_id",
        "_uppercase",
        "_phred_offset",
        "_interleaved",
        "_validate_mates",
        "_orientation",
        "_chemistry",
        "_is_long",
        "_run_names",
        "_bloom",
        "_hasher",
        "_eff_k",
        "_eff_canon",
        "_min_hits",
        "_pair_mode",
        "_handle_r2",
        "_source_path",
        "_source_path_r2",
        "_buf",
        "_buf2",
        "_eof",
        "_eof2",
        "_consumed_any",
        "_rem",
        "_pair_counter",
        "_wrap_r1",
        "_wrap_r2",
    )

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        handle_r2: IO[bytes] | BufferedIOBase | RawIOBase | None = None,
        interleaved: InterleavedMode = "auto",
        validate_mates: bool = True,
        orientation: PairOrientation = PairOrientation.FR,
        chemistry: ReadChemistry = ReadChemistry.UNKNOWN,
        is_long: bool | None = None,
        run_name: bytes | str | None = None,
        bloom: BloomFilter | None = None,
        hasher: SeqHasherBase = NtHash2.DNA,
        k: int = 31,
        canonical: bool = True,
        min_hits: int = 1,
        pair_mode: PairSieveMode = "any",
        truncate_id: bool = True,
        uppercase: bool = True,
        phred_offset: int = 33,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful single-end, interleaved, or dual-stream paired [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) reader.

        Args:
            handle: Open binary stream yielding uncompressed FASTQ bytes (R1 in dual-stream mode).
            handle_r2: Second binary stream for lockstep R2 reads.
            interleaved: Single-stream interleaved pairing mode. `"auto"` performs a non-destructive
                64 KiB header peek (up to 16 records) when `handle_r2` is `None` to detect
                interleaved R1/R2 pairs (and resolves to dual-stream paired when `handle_r2` is
                provided); `True` or `False` forces the exact mode.
            validate_mates: Verify mate counts and mate IDs in paired mode.
            orientation: Expected library pair orientation stamped on paired reads.
            chemistry: Sequencing chemistry stamped in `ReadInfo`.
            is_long: Explicit long-read flag (`None` derives from `chemistry.is_long_default`).
            run_name: Run or lane provenance label stored in `Reads.run_names`.
            bloom: [`BloomFilter`][baclib.hashing.BloomFilter] for in-[Rust](https://www.rust-lang.org/)
                rolling $k$-mer [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) sieving.
            hasher: Rolling sequence hasher matching `bloom`.
            k: $k$-mer length used for Bloom filter probing.
            canonical: Whether to probe canonical $k$-mers against `bloom`.
            min_hits: Minimum matching $k$-mers required per read (or per matching mate).
            pair_mode: Paired gating rule; `"any"` retains a pair when either mate hits `bloom`,
                while `"both"` requires both mates to hit.
            truncate_id: Keep only the first whitespace-delimited header token (and strip
                trailing `/1` or `/2` in paired mode).
            uppercase: Normalize lowercase ASCII bases to uppercase.
            phred_offset: ASCII [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) offset
                subtracted from quality bytes (33 or 64).
            chunk_size: Incremental streaming buffer size in bytes.

        Raises:
            ValueError: If `phred_offset`, `pair_mode`, `interleaved`, `interleaved=True` with
                `handle_r2`, or $k$-mer parameters are invalid.
        """
        if phred_offset not in (33, 64):
            raise ValueError(f"phred_offset must be 33 or 64, got {phred_offset}.")
        if not isinstance(interleaved, bool) and interleaved != "auto":
            raise ValueError(f"interleaved must be True, False, or 'auto', got {interleaved!r}.")
        if handle_r2 is not None and interleaved is True:
            raise ValueError("Cannot combine handle_r2 (dual-stream paired) with interleaved=True.")
        if pair_mode not in ("any", "both"):
            raise ValueError(f"pair_mode must be 'any' or 'both', got {pair_mode!r}.")
        eff_k, eff_canon = int(k), bool(canonical)
        if bloom is not None:
            eff_k, eff_canon, _, _ = SeqHasherBase.validate_kmer_params(hasher.target_alphabet, hasher, k, canonical)

        self._truncate_id = bool(truncate_id)
        self._uppercase = bool(uppercase)
        self._phred_offset = int(phred_offset)
        self._interleaved = False
        self._validate_mates = bool(validate_mates)
        self._orientation = PairOrientation(orientation)
        self._chemistry = ReadChemistry(chemistry)
        self._is_long = is_long
        self._run_names = Reads._coerce_run_names(run_name)
        self._bloom = bloom
        self._hasher = hasher
        self._eff_k = eff_k
        self._eff_canon = eff_canon
        self._min_hits = max(int(min_hits), 0)
        self._pair_mode: FastqReader.PairSieveMode = pair_mode
        self._handle_r2 = handle_r2
        self._source_path: Path | None = None
        self._source_path_r2: Path | None = None
        self._buf = bytearray()
        self._buf2 = bytearray()
        self._eof = False
        self._eof2 = handle_r2 is None
        self._consumed_any = False
        self._rem: Reads | None = None
        self._pair_counter = 0
        self._wrap_r1: tuple[list[bytes], list[bytes], list[bytes]] = ([], [], [])
        self._wrap_r2: tuple[list[bytes], list[bytes], list[bytes]] = ([], [], [])
        super().__init__(handle, chunk_size=chunk_size)
        if handle_r2 is None:
            self._interleaved = interleaved if isinstance(interleaved, bool) else self._auto_detect_interleaved()

    @property
    def is_paired(self) -> bool:
        r"""Whether this reader yields lockstep paired R1/R2 reads."""
        return self._handle_r2 is not None or self._interleaved

    def close(self) -> None:
        r"""Release any memory-mapped view and close both primary and optional R2 streams."""
        try:
            super().close()
        finally:
            if self._handle_r2 is not None:
                self._handle_r2.close()

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) record structure."""
        s = peek.lstrip(b" \t\r\n")
        if not s.startswith(b"@"):
            return False
        lines = s.splitlines()
        return len(lines) >= 3 and any(ln.startswith(b"+") for ln in lines[1:8])

    @classmethod
    def _scan_fastq_headers(
        cls,
        peek: bytes | bytearray,
        *,
        eof: bool,
        max_records: int = 16,
    ) -> tuple[list[bytes], int, bool]:
        try:
            hdrs, _, _, pos = cls._scan_records(
                peek, eof=eof, limit=max_records if max_records > 0 else None, return_raw_headers=True
            )
        except ValueError:
            return [], 0, False
        return [h.strip(b" \t\r") for h in hdrs], pos, True

    @classmethod
    def _detect_interleaved_bytes(cls, peek: bytes | bytearray, *, eof: bool = False) -> bool:
        headers, pos, valid = cls._scan_fastq_headers(peek, eof=eof, max_records=16)
        if not valid or len(headers) < 2:
            return False
        n = len(peek)
        pos_ws = pos
        while pos_ws < n and peek[pos_ws] in (10, 13, 32, 9):
            pos_ws += 1
        at_end = pos_ws >= n
        if eof and at_end and (len(headers) & 1) != 0:
            return False

        m = len(headers) // 2
        used_equal_tok = False
        tokens: list[bytes] = []
        for i in range(m):
            if not headers[2 * i] or not headers[2 * i + 1]:
                return False
            tok_a, desc_a = (headers[2 * i].split(None, 1) + [b""])[:2]
            tok_b, desc_b = (headers[2 * i + 1].split(None, 1) + [b""])[:2]
            tokens.extend((tok_a, tok_b))
            if tok_a == tok_b:
                casava = (
                    len(desc_a) >= 2
                    and len(desc_b) >= 2
                    and desc_a[1] == 58 == desc_b[1]
                    and 48 <= desc_a[0] <= 57
                    and 48 <= desc_b[0] <= 57
                )
                if casava and (desc_a[0] != 49 or desc_b[0] != 50):
                    return False
                used_equal_tok = True
            elif not (
                len(tok_a) > 2
                and tok_a[:-2] == tok_b[:-2]
                and (
                    (tok_a.endswith(b"/1") and tok_b.endswith(b"/2"))
                    or (m >= 2 and tok_a.endswith(b".1") and tok_b.endswith(b".2"))
                )
            ):
                return False

        if m >= 2 and used_equal_tok:
            if not any(
                Reads.strip_mate_suffix(tokens[2 * i + 1]) != Reads.strip_mate_suffix(tokens[2 * i + 2])
                for i in range(m - 1)
            ):
                return False

        if eof and not at_end:
            rem_hdrs, _, rem_valid = cls._scan_fastq_headers(peek[pos_ws:], eof=True, max_records=0)
            if not rem_valid or ((len(headers) + len(rem_hdrs)) & 1) != 0:
                return False
        return True

    def _auto_detect_interleaved(self) -> bool:
        h = self._handle
        is_decompressor = isinstance(h, (gzip.GzipFile, bz2.BZ2File, lzma.LZMAFile, zstd.ZstdFile, SeekableZstdFile))
        if isinstance(h, BytesIO) or (
            not isinstance(h, PeekableReader) and not is_decompressor and hasattr(h, "seekable") and h.seekable()
        ):
            pos = h.tell()
            sample = h.read(self._AUTO_PEEK_BYTES)
            eof = len(sample) < self._AUTO_PEEK_BYTES and h.read(1) == b""
            h.seek(pos)
            return self._detect_interleaved_bytes(sample, eof=eof)

        is_live_pipe = (
            not h._is_seekable_raw()
            if isinstance(h, PeekableReader)
            else not (is_decompressor or (hasattr(h, "seekable") and h.seekable()))
        )
        read1 = getattr(h, "read1", None) if is_live_pipe else None
        while len(self._buf) < self._AUTO_PEEK_BYTES:
            req = self._AUTO_PEEK_BYTES - len(self._buf)
            chunk = read1(req) if callable(read1) else h.read(req)
            if not chunk:
                self._eof = True
                break
            self._buf.extend(chunk)
            if is_live_pipe and len(chunk) < req:
                hdrs, _, _ = self._scan_fastq_headers(self._buf, eof=False, max_records=4)
                if len(hdrs) >= 2:
                    break
        return self._detect_interleaved_bytes(self._buf, eof=self._eof)

    @staticmethod
    def _is_native_gz_or_plain_path(src: object) -> Path | None:
        if not isinstance(src, (str, Path)):
            return None
        path = Path(src)
        if path.name.lower().endswith(
            (".fastq", ".fq", ".fastq.gz", ".fq.gz", ".fastq.zst", ".fq.zst", ".fastq.zstd", ".fq.zstd")
        ):
            return path
        return None

    @classmethod
    def _open_source_handle(
        cls, src: str | Path | Buffer | IO[bytes]
    ) -> tuple[IO[bytes] | BufferedIOBase | RawIOBase, Path | None]:
        if isinstance(src, (str, Path)):
            return cls._open_path(src, mode="rb"), cls._is_native_gz_or_plain_path(src)
        if isinstance(src, Buffer):
            mv = memoryview(src)
            hdr = bytes(mv[:6])
            bio = BytesIO(src)
            return (cls.wrap_decompressor(bio) if cls.detect_compression(hdr) is not None else bio), None
        return src, None

    @classmethod
    def from_file(cls, filepath: str | Path, **kwargs: Any) -> Self:
        r"""Open a plain or compressed [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) file for single-end or interleaved reading and optional [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) sieving."""
        inst = super().from_file(filepath, **kwargs)
        inst._source_path = cls._is_native_gz_or_plain_path(filepath)
        return inst

    @classmethod
    def from_paired(
        cls,
        r1: str | Path | Buffer | IO[bytes],
        r2: str | Path | Buffer | IO[bytes],
        *,
        orientation: PairOrientation = PairOrientation.FR,
        chemistry: ReadChemistry = ReadChemistry.UNKNOWN,
        **kwargs: Any,
    ) -> Self:
        r"""Open lockstep R1 and R2 [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) files, buffers, or streams as a single paired `FastqReader`.

        Supports plain, `.gz`/[BGZF](https://samtools.github.io/hts-specs/SAMv1.pdf), `.bz2`,
        `.xz`, and seekable `.zst` sources, in-[Rust](https://www.rust-lang.org/) OR/AND-gated
        [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) sieving (`bloom`, `pair_mode`),
        mate-ID validation (`validate_mates`), and streaming directly into `Tool.stream(reader)`
        pipelines.
        """
        h1, p1 = cls._open_source_handle(r1)
        try:
            h2, p2 = cls._open_source_handle(r2)
        except Exception:
            if isinstance(r1, (str, Path, Buffer)):
                h1.close()
            raise
        try:
            inst = cls(h1, handle_r2=h2, orientation=orientation, chemistry=chemistry, **kwargs)
        except Exception:
            if isinstance(r1, (str, Path, Buffer)):
                h1.close()
            if isinstance(r2, (str, Path, Buffer)):
                h2.close()
            raise
        inst._source_path = p1
        inst._source_path_r2 = p2
        return inst

    # Internal Rust Flag & ReadInfo Builders ---------------------------------------------------------------------------
    def _rust_flags(self, *, force_interleaved: bool = False) -> int:
        return (
            (NativeIO.FQ_TRUNC_ID if self._truncate_id else 0)
            | (NativeIO.FQ_UPPER if self._uppercase else 0)
            | (NativeIO.FQ_INTERLEAVED if (self._interleaved or force_interleaved) else 0)
            | (NativeIO.FQ_VALIDATE_MATES if self._validate_mates else 0)
            | (NativeIO.FQ_REQUIRE_BOTH if self._pair_mode == "both" else 0)
            | (NativeIO.FQ_CANONICAL if self._eff_canon else 0)
        )

    def _make_read_cfg(self, max_records: int = 0, max_bases: int = 0, *, force_interleaved: bool = False) -> Any:
        flags = self._rust_flags(force_interleaved=force_interleaved)
        if self._bloom is not None and self._min_hits > 0:
            return NativeIO.make_read_cfg(
                flags,
                self._phred_offset,
                max_records,
                max_bases,
                seed_lut=self._hasher.seed_lut,
                comp_seed_lut=self._hasher.comp_seed_lut,
                k=self._eff_k,
                bloom_words=self._bloom.words,
                n_blocks=self._bloom.n_blocks,
                num_hashes=self._bloom.k_hashes,
                min_hits=self._min_hits,
            )
        return NativeIO.make_read_cfg(flags, self._phred_offset, max_records, max_bases)

    def _tuple_to_reads(
        self,
        parsed: tuple[
            int, int, int, Types.UInt8Array, Types.UInt8Array, Types.UInt8Array, Types.Int32Array, Types.Int32Array
        ],
    ) -> Reads:
        _, n_recs, max_id, ids_flat, seqs, quals, offs, lens = parsed
        if n_recs == 0:
            return Reads.empty().replace(run_names=self._run_names)
        if self.is_paired:
            n_pairs = n_recs // 2
            infos = ReadInfo.make_paired_infos(
                n_pairs,
                base_pair_index=self._pair_counter,
                orientation=self._orientation,
                chemistry=self._chemistry,
                is_long=self._is_long,
            )
            self._pair_counter += n_pairs
        else:
            word = ReadInfo.encode_base(chemistry=self._chemistry, is_long=self._is_long)
            infos = Types.EMPTY_U32 if word == 0 else np.full(n_recs, np.uint32(word), dtype=np.uint32)
        return Reads(
            ids=ids_flat.view(f"|S{max_id}"),
            seqs=seqs,
            offsets=offs,
            lengths=lens,
            quals=quals,
            infos=infos,
            run_names=self._run_names,
        )

    def _sieve_reads_batch(self, batch: Reads) -> Reads:
        if self._bloom is None or len(batch) == 0 or self._min_hits <= 0:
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
        cfg = NativeIO.make_read_cfg(
            (NativeIO.FQ_INTERLEAVED if self.is_paired else 0)
            | (NativeIO.FQ_REQUIRE_BOTH if self._pair_mode == "both" else 0)
            | (NativeIO.FQ_CANONICAL if self._eff_canon else 0),
            33,
            0,
            0,
            seed_lut=self._hasher.seed_lut,
            comp_seed_lut=self._hasher.comp_seed_lut,
            k=self._eff_k,
            bloom_words=self._bloom.words,
            n_blocks=self._bloom.n_blocks,
            num_hashes=self._bloom.k_hashes,
            min_hits=self._min_hits,
        )
        res, _ = NativeIO.fastq_read_chunk(np.frombuffer(buf_4line, dtype=np.uint8), True, cfg)
        return self._tuple_to_reads(res)

    # Multi-Line Wrapped FASTQ Fallback Parser -------------------------------------------------------------------------
    @staticmethod
    def _extract_id(header: bytes, truncate_id: bool, *, strip_mate: bool = False) -> bytes:
        stripped = header.strip(b" \t\r")
        if truncate_id:
            parts = stripped.split(None, 1)
            tok = parts[0] if parts else b""
            return Reads.strip_mate_suffix(tok) if strip_mate else tok
        return stripped

    @staticmethod
    def _header_token(header: bytes) -> bytes:
        parts = header.strip(b" \t\r").split(None, 1)
        return parts[0] if parts else b""

    @classmethod
    def _scan_records(
        cls,
        buf: bytes | bytearray,
        *,
        eof: bool,
        truncate_id: bool = False,
        uppercase: bool = False,
        limit: int | None = None,
        return_raw_headers: bool = False,
    ) -> tuple[list[bytes], list[bytes], list[bytes], int]:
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
            if buf[pos] != 64:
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
                if buf[cur] == 43:
                    found_plus, nl_plus = True, nl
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
                if nl_empty != -1 and (nl_empty == q_cur or (nl_empty == q_cur + 1 and buf[q_cur] == 13)):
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

            ids_out.append(header_bytes if return_raw_headers else cls._extract_id(header_bytes, truncate_id))
            seqs_out.append(b"".join(seq_chunks) if len(seq_chunks) != 1 else seq_chunks[0])
            quals_out.append(b"".join(qual_chunks) if len(qual_chunks) != 1 else qual_chunks[0])
            pos = q_cur

        return ids_out, seqs_out, quals_out, pos

    @classmethod
    def _consume_records_from_buffer(
        cls,
        buf: bytearray,
        *,
        eof: bool,
        truncate_id: bool,
        uppercase: bool,
        limit: int | None = None,
        return_raw_headers: bool = False,
    ) -> tuple[list[bytes], list[bytes], list[bytes]]:
        ids_out, seqs_out, quals_out, pos = cls._scan_records(
            buf,
            eof=eof,
            truncate_id=truncate_id,
            uppercase=uppercase,
            limit=limit,
            return_raw_headers=return_raw_headers,
        )
        if pos > 0:
            del buf[:pos]
        elif eof:
            buf.clear()
        return ids_out, seqs_out, quals_out

    def _build_wrapped_paired(
        self,
        raw_h1: list[bytes],
        seqs1: list[bytes],
        quals1: list[bytes],
        raw_h2: list[bytes],
        seqs2: list[bytes],
        quals2: list[bytes],
    ) -> Reads:
        n_pairs = len(raw_h1)
        if n_pairs == 0:
            return Reads.empty().replace(run_names=self._run_names)
        ids_out: list[bytes] = []
        seqs_out: list[bytes] = []
        quals_out: list[bytes] = []
        for i in range(n_pairs):
            if self._validate_mates and not Reads.mates_match_bytes(
                self._header_token(raw_h1[i]), self._header_token(raw_h2[i])
            ):
                raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
            ids_out.append(self._extract_id(raw_h1[i], self._truncate_id, strip_mate=True))
            seqs_out.append(seqs1[i])
            quals_out.append(quals1[i])
            ids_out.append(self._extract_id(raw_h2[i], self._truncate_id, strip_mate=True))
            seqs_out.append(seqs2[i])
            quals_out.append(quals2[i])
        infos = ReadInfo.make_paired_infos(
            n_pairs,
            base_pair_index=self._pair_counter,
            orientation=self._orientation,
            chemistry=self._chemistry,
            is_long=self._is_long,
        )
        self._pair_counter += n_pairs
        batch = Reads.from_parts(
            ids_out,
            seqs_out,
            quals_out,
            infos=infos,
            normalize=False,
            uppercase=False,
            phred_offset=self._phred_offset,
        ).replace(run_names=self._run_names)
        return self._sieve_reads_batch(batch)

    def _pull_wrapped_single_or_interleaved(self, limit: int | None) -> Reads | None:
        if not self._interleaved:
            ids_l, seqs_l, quals_l = self._consume_records_from_buffer(
                self._buf, eof=self._eof, truncate_id=self._truncate_id, uppercase=self._uppercase, limit=limit
            )
            if not ids_l:
                return None
            word = ReadInfo.encode_base(chemistry=self._chemistry, is_long=self._is_long)
            infos = np.full(len(ids_l), np.uint32(word), dtype=np.uint32) if word != 0 else None
            batch = Reads.from_parts(
                ids_l,
                seqs_l,
                quals_l,
                infos=infos,
                normalize=False,
                uppercase=False,
                phred_offset=self._phred_offset,
            ).replace(run_names=self._run_names)
            return self._sieve_reads_batch(batch)

        h_l, s_l, q_l = self._consume_records_from_buffer(
            self._buf, eof=self._eof, truncate_id=False, uppercase=self._uppercase, limit=limit, return_raw_headers=True
        )
        w_h, w_s, w_q = self._wrap_r1
        w_h.extend(h_l)
        w_s.extend(s_l)
        w_q.extend(q_l)
        n_pairs = len(w_h) // 2
        if n_pairs == 0:
            if self._eof and len(w_h) > 0:
                raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
            return None
        take = n_pairs * 2
        rh1, rh2 = w_h[0:take:2], w_h[1:take:2]
        sq1, sq2 = w_s[0:take:2], w_s[1:take:2]
        ql1, ql2 = w_q[0:take:2], w_q[1:take:2]
        del w_h[:take], w_s[:take], w_q[:take]
        return self._build_wrapped_paired(rh1, sq1, ql1, rh2, sq2, ql2)

    def _pull_wrapped_dual(self, max_pairs: int | None) -> Reads | None:
        h1, s1, q1 = self._consume_records_from_buffer(
            self._buf,
            eof=self._eof,
            truncate_id=False,
            uppercase=self._uppercase,
            limit=max_pairs,
            return_raw_headers=True,
        )
        h2, s2, q2 = self._consume_records_from_buffer(
            self._buf2,
            eof=self._eof2,
            truncate_id=False,
            uppercase=self._uppercase,
            limit=max_pairs,
            return_raw_headers=True,
        )
        w1, w2 = self._wrap_r1, self._wrap_r2
        w1[0].extend(h1)
        w1[1].extend(s1)
        w1[2].extend(q1)
        w2[0].extend(h2)
        w2[1].extend(s2)
        w2[2].extend(q2)
        n_pairs = min(len(w1[0]), len(w2[0]))
        if max_pairs is not None and max_pairs > 0:
            n_pairs = min(n_pairs, max_pairs)
        if n_pairs == 0:
            if self._eof and self._eof2 and (len(w1[0]) != len(w2[0])):
                raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
            return None
        rh1, sq1, ql1 = w1[0][:n_pairs], w1[1][:n_pairs], w1[2][:n_pairs]
        rh2, sq2, ql2 = w2[0][:n_pairs], w2[1][:n_pairs], w2[2][:n_pairs]
        del w1[0][:n_pairs], w1[1][:n_pairs], w1[2][:n_pairs]
        del w2[0][:n_pairs], w2[1][:n_pairs], w2[2][:n_pairs]
        return self._build_wrapped_paired(rh1, sq1, ql1, rh2, sq2, ql2)

    # One-Shot Byte Parsing & Chunked Streaming ------------------------------------------------------------------------
    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        truncate_id: bool = True,
        uppercase: bool = True,
        phred_offset: int = 33,
        limit: int | None = None,
        interleaved: InterleavedMode = "auto",
        validate_mates: bool = True,
        orientation: PairOrientation = PairOrientation.FR,
        chemistry: ReadChemistry = ReadChemistry.UNKNOWN,
        is_long: bool | None = None,
        run_name: bytes | str | None = None,
        bloom: BloomFilter | None = None,
        hasher: SeqHasherBase = NtHash2.DNA,
        k: int = 31,
        canonical: bool = True,
        min_hits: int = 1,
        pair_mode: PairSieveMode = "any",
    ) -> Reads:
        r"""Parse an in-memory [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) byte buffer into a contiguous [`Reads`][baclib.seq.reads.Reads] batch."""
        if phred_offset not in (33, 64):
            raise ValueError(f"phred_offset must be 33 or 64, got {phred_offset}.")
        rn = Reads._coerce_run_names(run_name)
        if limit is not None and limit <= 0:
            return Reads.empty().replace(run_names=rn)
        with cls.from_bytes(
            raw,
            truncate_id=truncate_id,
            uppercase=uppercase,
            phred_offset=phred_offset,
            interleaved=interleaved,
            validate_mates=validate_mates,
            orientation=orientation,
            chemistry=chemistry,
            is_long=is_long,
            run_name=run_name,
            bloom=bloom,
            hasher=hasher,
            k=k,
            canonical=canonical,
            min_hits=min_hits,
            pair_mode=pair_mode,
        ) as reader:
            return reader.load(limit=limit)

    def _refill_one(self) -> bool:
        if self._eof:
            return False
        chunk = self._handle.read(self._chunk_size)
        if not chunk:
            self._eof = True
            return False
        self._buf.extend(chunk)
        return True

    def _refill_two(self) -> bool:
        if self._eof2 or self._handle_r2 is None:
            return False
        chunk = self._handle_r2.read(self._chunk_size)
        if not chunk:
            self._eof2 = True
            return False
        self._buf2.extend(chunk)
        return True

    def _pull_paired_chunk_batch(self, max_recs: int = 0, max_bp: int = 0) -> Reads | None:
        buf1, buf2 = self._buf, self._buf2
        max_pairs = 0 if (max_recs <= 0 or self._bloom is not None) else max(1, (max_recs + 1) // 2)
        while True:
            if not self._eof and not buf1:
                self._refill_one()
            if not self._eof2 and not buf2:
                self._refill_two()
            if not buf1 and not buf2 and not self._wrap_r1[0] and not self._wrap_r2[0]:
                return None

            while True:
                u1, u2 = np.frombuffer(buf1, dtype=np.uint8), np.frombuffer(buf2, dtype=np.uint8)
                res_c, c1, c2 = NativeIO.fastq_read_paired_chunk(
                    u1, self._eof, u2, self._eof2, self._make_read_cfg(max_pairs, max_bp)
                )
                del u1, u2
                status = res_c[0]
                if status == NativeIO.FASTQ_ERR_MATE:
                    raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
                if status == NativeIO.FASTQ_OK:
                    if c1 > 0:
                        del buf1[:c1]
                    elif self._eof and not buf2:
                        buf1.clear()
                    if c2 > 0:
                        del buf2[:c2]
                    elif self._eof2 and not buf1:
                        buf2.clear()
                    batch_c = self._tuple_to_reads(res_c)
                    if len(batch_c) > 0:
                        return batch_c
                    if c1 == 0 and c2 == 0:
                        if self._eof and self._eof2:
                            if buf1 or buf2:
                                raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
                            return None
                        got1 = self._refill_one() if not self._eof else False
                        got2 = self._refill_two() if not self._eof2 else False
                        if not got1 and not got2 and self._eof and self._eof2:
                            if buf1 or buf2:
                                raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
                            return None
                    elif not buf1 or not buf2:
                        break
                else:
                    wrapped = self._pull_wrapped_dual(max_pairs if max_pairs > 0 else None)
                    if wrapped is not None and len(wrapped) > 0:
                        return wrapped
                    if self._eof and self._eof2:
                        if self._wrap_r1[0] or self._wrap_r2[0]:
                            raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
                        return None
                    self._refill_one()
                    self._refill_two()

    def _pull_chunk_batch(self, max_recs: int = 0, max_bp: int = 0) -> Reads | None:
        self._consumed_any = True
        if self._rem is not None and len(self._rem) > 0:
            out = self._rem
            self._rem = None
            return out
        if self._handle_r2 is not None:
            return self._pull_paired_chunk_batch(max_recs=max_recs, max_bp=max_bp)

        buf = self._buf
        eff_max = (
            0
            if (max_recs <= 0 or self._bloom is not None)
            else (((int(max_recs) + 1) & ~1) if self._interleaved else int(max_recs))
        )
        while True:
            if not self._eof and not buf:
                self._refill_one()
            if not buf and not self._wrap_r1[0]:
                return None
            while True:
                u8_view = np.frombuffer(buf, dtype=np.uint8)
                res_c, consumed = NativeIO.fastq_read_chunk(u8_view, self._eof, self._make_read_cfg(eff_max, max_bp))
                del u8_view
                status = res_c[0]
                if status == NativeIO.FASTQ_ERR_MATE:
                    raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
                if status == NativeIO.FASTQ_OK:
                    if consumed > 0:
                        del buf[:consumed]
                    elif self._eof:
                        buf.clear()
                    batch_c = self._tuple_to_reads(res_c)
                    if len(batch_c) > 0:
                        return batch_c
                    if consumed == 0 and self._eof:
                        return None
                    if consumed > 0 and not buf:
                        break
                else:
                    wrapped = self._pull_wrapped_single_or_interleaved(eff_max if eff_max > 0 else None)
                    if wrapped is not None and len(wrapped) > 0:
                        return wrapped
                if self._eof:
                    if self._interleaved and self._wrap_r1[0]:
                        raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
                    return None
                self._refill_one()

    def iter_batches(self, batch_size: int = 4096) -> Iterator[Reads]:
        r"""Stream contiguous [`Reads`][baclib.seq.reads.Reads] batches of up to `batch_size` records (pair-aligned in paired mode)."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        target = ((int(batch_size) + 1) & ~1) if self.is_paired else int(batch_size)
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
                    out: Reads | None = sub
                else:
                    acc.append(sub)
                    acc_n += take
                    out = None if acc_n < target else (acc[0] if len(acc) == 1 else Reads.concat(acc))
                    if out is not None:
                        acc.clear()
                        acc_n = 0
                if out is not None:
                    if pos < n_b:
                        self._rem = batch[pos:]
                    yield out
                    if self._rem is not None:
                        batch, self._rem = self._rem, None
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
        r"""Load reads from the stream into a contiguous [`Reads`][baclib.seq.reads.Reads] batch with optional `limit` and `max_bases` caps."""
        if (limit is not None and limit <= 0) or (max_bases is not None and max_bases <= 0):
            return Reads.empty().replace(run_names=self._run_names)
        is_fresh = not self._consumed_any and self._rem is None and not self._stream_started
        if limit is None and max_bases is None and is_fresh:
            if self._handle_r2 is not None and self._source_path is not None and self._source_path_r2 is not None:
                res = NativeIO.fastq_read_paired_files(
                    str(self._source_path).encode("utf-8"),
                    str(self._source_path_r2).encode("utf-8"),
                    self._make_read_cfg(0, 0),
                )
                if res[0] == NativeIO.FASTQ_ERR_MATE:
                    raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
                if res[0] == NativeIO.FASTQ_OK:
                    self._buf.clear()
                    self._buf2.clear()
                    self._eof = True
                    self._eof2 = True
                    self._consumed_any = True
                    return self._tuple_to_reads(res)
            elif self._handle_r2 is None and self._source_path is not None:
                res = NativeIO.fastq_read_file(str(self._source_path).encode("utf-8"), self._make_read_cfg(0, 0))
                if res[0] == NativeIO.FASTQ_ERR_MATE:
                    raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
                if res[0] == NativeIO.FASTQ_OK:
                    self._buf.clear()
                    self._eof = True
                    self._consumed_any = True
                    return self._tuple_to_reads(res)
            elif self._handle_r2 is None:
                if not self._buf and not self._eof:
                    raw_all: Buffer = self._read_all_bytes()
                else:
                    raw_all = bytes(self._buf) if self._eof else (bytes(self._buf) + bytes(self._read_all_bytes()))
                    self._buf.clear()
                self._eof = True
                self._consumed_any = True
                if memoryview(raw_all).nbytes < 3_800_000_000:
                    u8 = np.frombuffer(raw_all, dtype=np.uint8)
                    if len(u8) == 0:
                        return Reads.empty().replace(run_names=self._run_names)
                    res, _ = NativeIO.fastq_read_chunk(u8, True, self._make_read_cfg(0, 0))
                    if res[0] == NativeIO.FASTQ_ERR_MATE:
                        raise ValueError("Paired FASTQ mate mismatch or unequal R1/R2 record counts.")
                    if res[0] == NativeIO.FASTQ_OK:
                        return self._tuple_to_reads(res)
                self._buf = bytearray(raw_all)

        target = int(limit) if limit is not None else (1 << 60)
        if limit is not None and self.is_paired:
            target = (target + 1) & ~1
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
                    keep_n = 2 if self.is_paired else 1
                if self.is_paired and (keep_n & 1) != 0:
                    keep_n = min(len(batch_c), keep_n + 1) if acc_bp == 0 and keep_n == 1 else keep_n - 1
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
            return Reads.empty().replace(run_names=self._run_names)
        return batches[0] if len(batches) == 1 else Reads.concat(batches)


class FastqWriter(_BaseFastqIO, BaseWriter[Seq[Any], Seqs[Any]]):
    r"""Parallel [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) 4-line stream writer and single/paired-file batch serializer.

    Serializes both [`Reads`][baclib.seq.reads.Reads] (encoding per-base
    [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) scores as ASCII
    $\min(Q + \text{offset}, 126)$) and plain [`Seqs`][baclib.seq.models.Seqs] (synthesizing
    uniform quality lines using `default_qual`). Use
    [`to_paired_files`][baclib.io.fastq.FastqWriter.to_paired_files] to split a paired or hybrid
    `Reads` batch into synchronized R1, R2, and optional unpaired FASTQ outputs.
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
        r"""Initialize the stateful [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) stream writer.

        Args:
            handle: Open writable binary stream for formatted FASTQ output.
            phred_offset: ASCII [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) quality
                offset (33 or 64).
            default_qual: Fallback Phred quality score (0 to 93) used when serializing plain `Seqs`.
            use_indices: Emit sequential 0-based numeric headers instead of record `ids`.

        Raises:
            ValueError: If `phred_offset` is not 33 or 64.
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

    @classmethod
    def to_paired_files(
        cls,
        reads: Reads,
        r1_dest: str | Path | IO[bytes],
        r2_dest: str | Path | IO[bytes],
        *,
        unpaired_dest: str | Path | IO[bytes] | None = None,
        compression: str | None = None,
        phred_offset: int = 33,
        default_qual: int = 40,
    ) -> None:
        r"""Write intact paired mates of `reads` into synchronized R1 and R2 [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) outputs.

        Args:
            reads: Input [`Reads`][baclib.seq.reads.Reads] batch containing paired (and optionally
                unpaired or orphaned) records.
            r1_dest: Output destination for R1 mates.
            r2_dest: Output destination for R2 mates.
            unpaired_dest: Output destination receiving unpaired, long, or orphaned reads.
            compression: Explicit compression codec override (inferred from path suffix when `None`).
            phred_offset: ASCII [Phred](https://en.wikipedia.org/wiki/Phred_quality_score) quality
                offset (33 or 64).
            default_qual: Fallback Phred quality score (0 to 93).
        """
        cls._write_dest(
            reads.r1, r1_dest, compression=compression, phred_offset=phred_offset, default_qual=default_qual
        )
        cls._write_dest(
            reads.r2, r2_dest, compression=compression, phred_offset=phred_offset, default_qual=default_qual
        )
        if unpaired_dest is not None:
            cls._write_dest(
                reads.unpaired,
                unpaired_dest,
                compression=compression,
                phred_offset=phred_offset,
                default_qual=default_qual,
            )

    @classmethod
    def _write_dest(
        cls,
        batch: Reads,
        dest: str | Path | IO[bytes],
        *,
        compression: str | None,
        phred_offset: int,
        default_qual: int,
    ) -> None:
        handle, close_on_exit = cls.open_output_stream(dest, compression=compression)
        writer = cls(handle, phred_offset=phred_offset, default_qual=default_qual)
        try:
            writer.write(batch)
        finally:
            if close_on_exit:
                handle.close()
