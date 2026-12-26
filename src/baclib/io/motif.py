r"""[MEME](https://meme-suite.org/) (minimal/v4/v5) and [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) / [JASPAR](https://jaspar.elixir.no/) motif matrix I/O for `Motifs`.

[Position-specific probability matrices](https://en.wikipedia.org/wiki/Position_weight_matrix)
(PPMs) and position frequency matrices (PFMs) model conserved sequence motifs in microbial
genomics such as transcription factor binding sites (LexA, Fur, Crp boxes), sigma-factor
promoters, and ribosome binding sites.

Supported formats & probability conventions:
    - **MEME ([`MemeReader`][baclib.io.motif.MemeReader] / [`MemeWriter`][baclib.io.motif.MemeWriter])**:
      Parses minimal, v4, and v5 MEME files (`ALPHABET`, `Background letter frequencies`,
      `MOTIF`, `letter-probability matrix:`) in [Rust](https://www.rust-lang.org/) and
      serializes MEME v5 matrices with optional `strands: + -` declaration (`both_strands=True`).
    - **TRANSFAC / JASPAR-TRANSFAC ([`TransfacReader`][baclib.io.motif.TransfacReader] /
      [`TransfacWriter`][baclib.io.motif.TransfacWriter])**: Parses `//`-delimited `AC`,
      `ID`, `NA`, and `P0`/`PO` count or frequency tables (including JASPAR exports in
      TRANSFAC format), row-normalizing counts with an optional additive `pseudocount` into
      [`Motifs`][baclib.seq.motifs.Motifs] probability (`probs`) and log-odds (`log_odds`)
      tables, and serializing probabilities back as scaled count tables via `scale`.

Examples:
    Round-trip a 3 bp DNA binding motif through both MEME v5 and TRANSFAC formats:

    ```python
    import numpy as np
    from baclib.io.motif import MemeReader, MemeWriter, TransfacReader, TransfacWriter
    from baclib.seq.alphabet import Alphabet
    from baclib.seq.motifs import Motifs

    probs = np.array(
        [[0.85, 0.05, 0.05, 0.05], [0.05, 0.85, 0.05, 0.05], [0.05, 0.05, 0.85, 0.05]],
        dtype=np.float32,
    )
    motifs = Motifs.from_probs([b"LexA_box"], [probs], alphabet=Alphabet.DNA)

    meme_rt = MemeReader.parse_bytes(MemeWriter.to_bytes(motifs))
    tf_rt = TransfacReader.parse_bytes(TransfacWriter.to_bytes(motifs))
    assert len(meme_rt) == 1 and meme_rt[0].id == b"LexA_box"
    assert len(tf_rt) == 1 and tf_rt[0].id == b"LexA_box"
    np.testing.assert_allclose(meme_rt[0].probs, probs, atol=1e-4)
    np.testing.assert_allclose(tf_rt[0].probs, probs, atol=1e-4)
    ```
"""

from collections.abc import Buffer, Iterable, Iterator
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar, cast

import numpy as np

from baclib._native.io import NativeIO
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.alphabet import Alphabet
from baclib.seq.motifs import Motif, Motifs


class _BaseMotifIO:
    r"""Shared motif parse-result unpacker for `MemeReader` and `TransfacReader`."""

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
    r"""[Rust](https://www.rust-lang.org/)-accelerated [MEME](https://meme-suite.org/) (minimal/v4/v5) [position weight matrix](https://en.wikipedia.org/wiki/Position_weight_matrix) reader.

    Parses MEME alphabet headers, background letter frequencies, and `MOTIF` /
    `letter-probability matrix:` blocks directly into [`Motifs`][baclib.seq.motifs.Motifs],
    applying optional additive `pseudocount` smoothing and computing per-position log-odds
    scores against the background distribution.

    Examples:
        Parse a minimal MEME DNA motif directly from bytes:

        ```python
        from baclib.io.motif import MemeReader

        meme = (
            b"MEME version 5\n\n"
            b"ALPHABET= ACGT\n\n"
            b"MOTIF dnaA_box\n"
            b"letter-probability matrix: alength= 4 w= 2\n"
            b"0.90 0.05 0.025 0.025\n"
            b"0.05 0.05 0.05 0.85\n"
        )
        motifs = MemeReader.parse_bytes(meme)
        assert len(motifs) == 1 and motifs[0].id == b"dnaA_box"
        assert motifs[0].probs.shape == (2, 4)
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.MEME

    __slots__ = ("_pseudocount",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        pseudocount: float = 0.0,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful [MEME](https://meme-suite.org/) motif stream reader.

        Args:
            handle: Open binary stream yielding uncompressed MEME bytes.
            pseudocount: Non-negative additive pseudocount blended into each probability row
                before renormalization and log-odds calculation (0.0 preserves raw matrix
                probabilities).
            chunk_size: Read buffer size in bytes for streaming chunk reads.
        """
        self._pseudocount = float(pseudocount)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match [MEME](https://meme-suite.org/) header or matrix syntax.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when `peek` contains `MEME VERSION` or a `LETTER-PROBABILITY MATRIX:` block
            paired with a `MOTIF` or `ALPHABET` header (case-insensitive).
        """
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
        r"""Parse an in-memory [MEME](https://meme-suite.org/) byte buffer into a `Motifs` batch.

        Args:
            raw: Uncompressed MEME minimal/v4/v5 byte buffer.
            pseudocount: Additive pseudocount added to motif rows prior to normalization.
            limit: Maximum number of motifs to parse (`None` parses all motifs).

        Returns:
            Contiguous [`Motifs`][baclib.seq.motifs.Motifs] batch with normalized
            probabilities, log-odds matrices, and background frequencies.

        Raises:
            ValueError: If `raw` contains malformed MEME header or matrix data.

        Examples:
            Parse a MEME motif with pseudocount smoothing enabled:

            ```python
            from baclib.io.motif import MemeReader

            meme = (
                b"MEME version 5\nALPHABET= ACGT\n"
                b"MOTIF m1\nletter-probability matrix: alength= 4 w= 1\n"
                b"1.0 0.0 0.0 0.0\n"
            )
            motifs = MemeReader.parse_bytes(meme, pseudocount=0.1)
            assert len(motifs) == 1 and float(motifs[0].probs[0, 1]) > 0.0
            ```
        """
        if limit is not None and limit <= 0:
            return Motifs.empty(alphabet=Alphabet.DNA)
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        u8 = np.frombuffer(mv, dtype=np.uint8)
        if len(u8) == 0 or not bytes(mv).strip():
            return Motifs.empty(alphabet=Alphabet.DNA)
        unpacked = NativeIO.meme_parse(u8, float(pseudocount), 0 if limit is None else int(limit))
        return cls._pack_motifs(unpacked, fmt_name="MEME")

    def load(self, limit: int | None = None) -> Motifs:
        r"""Load the [MEME](https://meme-suite.org/) stream into a contiguous `Motifs` batch.

        Args:
            limit: Maximum number of motifs to load (`None` loads all motifs).

        Returns:
            Contiguous [`Motifs`][baclib.seq.motifs.Motifs] batch.

        Raises:
            ValueError: If the stream contains malformed MEME records.
        """
        if limit is not None and limit <= 0:
            return Motifs.empty(alphabet=Alphabet.DNA)
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes(), pseudocount=self._pseudocount)
        return super().load(limit=limit)

    def _iter_records(self) -> Iterator[Motif]:
        yield from self.parse_bytes(self._read_all_bytes(), pseudocount=self._pseudocount)


class MemeWriter(_BaseMotifIO, BaseWriter[Motif, Motifs]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [MEME](https://meme-suite.org/) v5 motif serializer.

    Formats [`Motifs`][baclib.seq.motifs.Motifs] (or scalar [`Motif`][baclib.seq.motifs.Motif]
    views) into standard MEME version 5 text including `ALPHABET`, `strands` (for DNA motifs
    when `both_strands=True`), `Background letter frequencies`, and `letter-probability
    matrix:` blocks.

    Examples:
        Serialize a DNA motif to MEME v5 bytes and check its version header:

        ```python
        import numpy as np
        from baclib.io.motif import MemeReader, MemeWriter
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.motifs import Motifs

        probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1]], dtype=np.float32)
        raw = MemeWriter.to_bytes(Motifs.from_probs([b"M001"], [probs], alphabet=Alphabet.DNA))
        assert raw.startswith(b"MEME version 5\n")
        assert MemeReader.sniff(raw)
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.MEME

    __slots__ = ("_both_strands",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        both_strands: bool = True,
    ) -> None:
        r"""Initialize the stateful [MEME](https://meme-suite.org/) v5 stream writer.

        Args:
            handle: Open writable binary stream for formatted MEME v5 output.
            both_strands: Emit `strands: + -` for nucleotide motifs; when `False`, emit
                single-strand header metadata.
        """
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

    def write(self, data: Motif | Motifs | Iterable[Motif | Motifs]) -> int:
        r"""Write one or more motifs as a complete [MEME](https://meme-suite.org/) v5 document to the stream.

        Args:
            data: [`Motifs`][baclib.seq.motifs.Motifs] batch, single
                [`Motif`][baclib.seq.motifs.Motif], or an iterable of them.

        Returns:
            Number of bytes written to the underlying binary stream.
        """
        if self._is_batch(data):
            batch = data
        elif self._is_scalar(data):
            batch = data.to_batch()
        else:
            it = iter(data)
            first = next(it, None)
            if first is None:
                return 0
            if isinstance(first, Motifs):
                batch = Motifs.concat([first, *(cast(Motifs, c) for c in it)])
            else:
                batch = Motifs.from_list([first, *(cast(Motif, m) for m in it)])
        payload = self._format_batch_buffer(batch)
        return self._handle.write(payload) if memoryview(payload).nbytes > 0 else 0


class TransfacReader(_BaseMotifIO, BaseReader[Motif, Motifs]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) / [JASPAR](https://jaspar.elixir.no/) [position frequency matrix](https://en.wikipedia.org/wiki/Position_weight_matrix) reader.

    Parses `//`-delimited TRANSFAC matrix blocks (`AC`/`ID`/`NA` metadata and `P0`/`PO`
    position count or frequency rows, including JASPAR exports in TRANSFAC syntax) into
    [`Motifs`][baclib.seq.motifs.Motifs], normalizing rows with optional additive
    `pseudocount` smoothing into probability and log-odds tables.

    Attributes:
        TF_TAGS: Two-letter TRANSFAC record tags recognized during format sniffing.

    Examples:
        Parse a TRANSFAC / JASPAR-TRANSFAC position frequency matrix from bytes:

        ```python
        from baclib.io.motif import TransfacReader

        tf = (
            b"AC  M0001\n"
            b"ID  Fur_box\n"
            b"P0      A      C      G      T\n"
            b"01     90      3      4      3\n"
            b"02      5      5     85      5\n"
            b"//\n"
        )
        motifs = TransfacReader.parse_bytes(tf)
        assert len(motifs) == 1 and motifs[0].id == b"Fur_box"
        assert motifs[0].probs.shape == (2, 4)
        ```
    """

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
        r"""Initialize the stateful [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) motif stream reader.

        Args:
            handle: Open binary stream yielding uncompressed TRANSFAC or
                [position frequency matrix](https://en.wikipedia.org/wiki/Position_weight_matrix)
                bytes.
            pseudocount: Non-negative additive pseudocount added to matrix counts before
                row normalization and log-odds computation.
            chunk_size: Read buffer size in bytes for streaming chunk reads.
        """
        self._pseudocount = float(pseudocount)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) matrix block grammar.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when `peek` contains recognized two-letter TRANSFAC metadata tags
            (`TF_TAGS`) alongside a `P0`/`PO` header or numbered matrix rows.
        """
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
        r"""Parse an in-memory [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) byte buffer into a `Motifs` batch.

        Args:
            raw: Uncompressed TRANSFAC or [JASPAR](https://jaspar.elixir.no/)-TRANSFAC byte
                buffer containing one or more `//`-delimited motif blocks.
            pseudocount: Additive pseudocount added to each matrix row before normalization.
            limit: Maximum number of motifs to parse (`None` parses all records).

        Returns:
            Contiguous [`Motifs`][baclib.seq.motifs.Motifs] batch.

        Raises:
            ValueError: If `raw` contains malformed TRANSFAC matrix rows or headers.

        Examples:
            Parse the first motif from a multi-record TRANSFAC buffer:

            ```python
            from baclib.io.motif import TransfacReader

            blk1 = b"ID  m1\nP0  A  C  G  T\n01  80  10  5  5\n//\n"
            blk2 = b"ID  m2\nP0  A  C  G  T\n01  5  5  10  80\n//\n"
            motifs = TransfacReader.parse_bytes(blk1 + blk2, limit=1)
            assert len(motifs) == 1 and motifs[0].id == b"m1"
            ```
        """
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
        r"""Load the [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) stream into a contiguous `Motifs` batch.

        Args:
            limit: Maximum number of motifs to load (`None` loads all motifs).

        Returns:
            Contiguous [`Motifs`][baclib.seq.motifs.Motifs] batch.

        Raises:
            ValueError: If the stream contains malformed TRANSFAC blocks.
        """
        if limit is not None and limit <= 0:
            return Motifs.empty(alphabet=Alphabet.DNA)
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes(), pseudocount=self._pseudocount)
        return super().load(limit=limit)


class TransfacWriter(_BaseMotifIO, BaseWriter[Motif, Motifs]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) motif serializer.

    Serializes each motif in a [`Motifs`][baclib.seq.motifs.Motifs] batch as a `//`-terminated
    TRANSFAC record (`ID`, `BF`, `P0` header, and 1-based position rows) with probabilities
    multiplied by `scale`.

    Examples:
        Serialize a DNA motif as a TRANSFAC table scaled to counts out of 100:

        ```python
        import numpy as np
        from baclib.io.motif import TransfacReader, TransfacWriter
        from baclib.seq.alphabet import Alphabet
        from baclib.seq.motifs import Motifs

        probs = np.array([[0.8, 0.1, 0.05, 0.05]], dtype=np.float32)
        raw = TransfacWriter.to_bytes(Motifs.from_probs([b"M01"], [probs], alphabet=Alphabet.DNA), scale=100.0)
        assert TransfacReader.sniff(raw) and raw.rstrip().endswith(b"//")
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.TRANSFAC

    __slots__ = ("_scale",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        scale: float = 100.0,
    ) -> None:
        r"""Initialize the stateful [TRANSFAC](https://en.wikipedia.org/wiki/TRANSFAC) stream writer.

        Args:
            handle: Open writable binary stream for formatted TRANSFAC output.
            scale: Positive multiplier applied to each matrix probability when formatting
                `P0` count rows.
        """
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
