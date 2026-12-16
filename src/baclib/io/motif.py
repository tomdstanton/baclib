r"""High-performance Rust-accelerated `MEME` (v4/v5) and `TRANSFAC` / `PFM` motif readers and writers."""

from collections.abc import Buffer, Iterable, Iterator
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar

import numpy as np

from baclib._native.io import NativeIO
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.alphabet import Alphabet
from baclib.seq.motifs import Motif, Motifs


class _BaseMotifIO:
    r"""Shared `BlMotifsParseResult` unpacker for `MemeReader` and `TransfacReader`."""

    __slots__ = ()

    @staticmethod
    def _pack_motifs(unpacked: tuple[Any, ...], *, fmt_name: str) -> Motifs:
        status, n_m, _, max_id, ids_u8, probs, log_odds, offsets, lengths, symbols, background = unpacked
        if status != 0:
            raise ValueError(f"Malformed {fmt_name} motif stream.")
        if n_m == 0:
            alph = Motifs._resolve_alphabet_symbols(symbols) if len(symbols) > 0 else Alphabet.DNA
            empty_m = Motifs.empty(alphabet=alph)
            if len(background) == len(alph):
                return empty_m.replace(background=background)
            return empty_m
        return Motifs(
            ids=ids_u8.view(f"|S{max_id}"),
            probs=probs,
            log_odds=log_odds,
            offsets=offsets,
            lengths=lengths,
            symbols=symbols,
            background=background,
        )


class MemeReader(_BaseMotifIO, BaseReader[Motif, Motifs]):
    r"""Rust-accelerated `MEME` (minimal / v4 / v5) position-probability motif reader."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.MEME

    __slots__ = ("_pseudocount",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        pseudocount: float = 0.0,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        self._pseudocount = float(pseudocount)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        upper = peek[:8192].upper()
        if b"MEME VERSION" in upper:
            return True
        return b"LETTER-PROBABILITY MATRIX:" in upper and (b"MOTIF " in upper or b"ALPHABET" in upper)

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        pseudocount: float = 0.0,
        limit: int | None = None,
    ) -> Motifs:
        r"""Parse an in-memory `MEME` byte buffer directly into a [`Motifs`][baclib.seq.motifs.Motifs] batch via Rust."""
        if limit is not None and limit <= 0:
            return Motifs.empty(alphabet=Alphabet.DNA)
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(mv, dtype=np.uint8)
        if len(u8) == 0 or not bytes(mv).strip():
            return Motifs.empty(alphabet=Alphabet.DNA)
        unpacked = NativeIO.meme_parse(u8, float(pseudocount), 0 if limit is None else int(limit))
        return cls._pack_motifs(unpacked, fmt_name="MEME")

    def load(self, limit: int | None = None) -> Motifs:
        r"""Load the `MEME` stream into a contiguous `Motifs` SoA batch."""
        if limit is not None and limit <= 0:
            return Motifs.empty(alphabet=Alphabet.DNA)
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes(), pseudocount=self._pseudocount)
        return super().load(limit=limit)

    def _iter_records(self) -> Iterator[Motif]:
        yield from self.parse_bytes(self._read_all_bytes(), pseudocount=self._pseudocount)


class MemeWriter(_BaseMotifIO, BaseWriter[Motif, Motifs]):
    r"""Rust-accelerated `MEME` v5 motif serializer."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.MEME

    __slots__ = ("_both_strands",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        both_strands: bool = True,
    ) -> None:
        super().__init__(handle)
        self._both_strands = bool(both_strands)

    def _format_batch_buffer(self, batch: Motifs) -> Buffer:
        if len(batch) == 0:
            return b""
        return NativeIO.meme_format(batch, both_strands=self._both_strands, as_buffer=True)

    def _format_batch(self, batch: Motifs) -> bytes:
        if len(batch) == 0:
            return b""
        out = NativeIO.meme_format(batch, both_strands=self._both_strands, as_buffer=False)
        return out if isinstance(out, bytes) else bytes(out)

    def _format_scalar(self, item: Motif) -> bytes:
        return self._format_batch(item.to_batch())

    def write(self, data: Motif | Motifs | Iterable[Motif]) -> int:
        if self._is_batch(data):
            batch = data
        elif self._is_scalar(data):
            batch = data.to_batch()
        else:
            items = list(data)
            if not items:
                return 0
            batch = Motifs.from_list(items)
        payload = self._format_batch_buffer(batch)
        return self._handle.write(payload) if memoryview(payload).nbytes > 0 else 0


class TransfacReader(_BaseMotifIO, BaseReader[Motif, Motifs]):
    r"""Rust-accelerated `TRANSFAC` / `PFM` motif stream iterator and batch loader."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.TRANSFAC
    TF_TAGS: ClassVar[frozenset[bytes]] = frozenset({b"AC", b"ID", b"NA", b"BF", b"DE", b"P0", b"PO", b"XX", b"CC"})

    __slots__ = ("_pseudocount",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        pseudocount: float = 0.0,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        self._pseudocount = float(pseudocount)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        saw_tag = False
        saw_matrix = False
        for raw_ln in peek[:8192].splitlines()[:64]:
            ln = raw_ln.strip()
            if not ln or ln.startswith(b"#"):
                continue
            if ln.startswith(b"//"):
                return saw_tag and saw_matrix
            tag2 = ln[:2].upper()
            has_sep = len(ln) == 2 or ln[2] in (9, 32)
            if has_sep and tag2 in cls.TF_TAGS:
                saw_tag = True
                if tag2 in (b"P0", b"PO"):
                    saw_matrix = True
            elif has_sep and ln[:2].isdigit():
                saw_matrix = True
            elif not saw_tag:
                return False
        return saw_tag and saw_matrix

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        pseudocount: float = 0.0,
        limit: int | None = None,
    ) -> Motifs:
        r"""Parse an in-memory `TRANSFAC` byte buffer directly into a [`Motifs`][baclib.seq.motifs.Motifs] batch via Rust."""
        if limit is not None and limit <= 0:
            return Motifs.empty(alphabet=Alphabet.DNA)
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(mv, dtype=np.uint8)
        if len(u8) == 0 or not bytes(mv).strip():
            return Motifs.empty(alphabet=Alphabet.DNA)
        unpacked = NativeIO.transfac_parse(u8, float(pseudocount), 0 if limit is None else int(limit))
        return cls._pack_motifs(unpacked, fmt_name="TRANSFAC")

    def _iter_records(self) -> Iterator[Motif]:
        buf = bytearray()
        while chunk := self._handle.read(self._chunk_size):
            buf.extend(chunk)
            while (sep := buf.find(b"\n//")) >= 0:
                nl = buf.find(b"\n", sep + 3)
                if nl < 0:
                    break
                if buf[sep + 3 : nl].strip(b" \t\r") != b"":
                    break
                rec_bytes = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                if rec_bytes.strip():
                    yield from self.parse_bytes(rec_bytes, pseudocount=self._pseudocount)
        if (tail := bytes(buf)).strip():
            yield from self.parse_bytes(tail, pseudocount=self._pseudocount)

    def load(self, limit: int | None = None) -> Motifs:
        r"""Load the `TRANSFAC` stream into a contiguous `Motifs` SoA batch."""
        if limit is not None and limit <= 0:
            return Motifs.empty(alphabet=Alphabet.DNA)
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes(), pseudocount=self._pseudocount)
        return super().load(limit=limit)


class TransfacWriter(_BaseMotifIO, BaseWriter[Motif, Motifs]):
    r"""Rust-accelerated `TRANSFAC` motif serializer."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.TRANSFAC

    __slots__ = ("_scale",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        scale: float = 100.0,
    ) -> None:
        super().__init__(handle)
        self._scale = float(scale)

    def _format_batch_buffer(self, batch: Motifs) -> Buffer:
        if len(batch) == 0:
            return b""
        return NativeIO.transfac_format(batch, scale=self._scale, as_buffer=True)

    def _format_batch(self, batch: Motifs) -> bytes:
        if len(batch) == 0:
            return b""
        out = NativeIO.transfac_format(batch, scale=self._scale, as_buffer=False)
        return out if isinstance(out, bytes) else bytes(out)

    def _format_scalar(self, item: Motif) -> bytes:
        return self._format_batch(item.to_batch())
