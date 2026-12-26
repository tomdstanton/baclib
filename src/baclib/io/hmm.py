r"""[HMMER](http://hmmer.org/) 3 ASCII Plan7 profile-HMM (`.hmm`) streaming readers and writers for `HmmProfiles`.

HMMER3/f ASCII `.hmm` files are the standard profile hidden Markov model distribution format
used by [Pfam](https://www.ebi.ac.uk/interpro/) (PF00005) and
[NCBIFAMs](https://www.ncbi.nlm.nih.gov/genome/annotation_prok/evidence/) for sensitive protein
domain annotation across microbial proteomes. Both [`HmmReader`][baclib.io.hmm.HmmReader] and
[`HmmWriter`][baclib.io.hmm.HmmWriter] delegate parsing and formatting to vendored HMMER 3.4
Plan7 routines via [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles].

Encoding & calibration conventions:
    - **Negative natural-log probability tables**: Inside `.hmm` files, match emissions,
      insert emissions, and the 7 Plan7 state transitions
      ($m \to m, m \to i, m \to d, i \to m, i \to i, d \to m, d \to d$) are stored as
      negative natural logarithms $v = -\ln P$ (with `*` denoting $P = 0$, i.e., $+\infty$).
      [`HmmReader`][baclib.io.hmm.HmmReader] converts each entry back to probabilities
      $P = e^{-v}$ in `HmmProfiles.match_emissions`, `insert_emissions`, and `transitions`;
      [`HmmWriter`][baclib.io.hmm.HmmWriter] converts probabilities back to $-\ln P$ ASCII
      tables.
    - **Automatic E-value calibration**: [`HmmWriter`][baclib.io.hmm.HmmWriter] calls
      `batch.calibrated()` before formatting so emitted `.hmm` profiles always carry valid
      `STATS LOCAL` MSV, Viterbi, and Forward null-model parameters compatible with `hmmsearch`.
    - **Multi-model libraries**: Concatenated libraries separated by `//` record terminators
      stream record-by-record via `HmmReader` with transparent `.gz`/`.bz2`/`.xz`/`.zst`
      decompression.

Examples:
    Build a Plan7 protein profile, serialize it to HMMER3/f ASCII bytes, and verify round-trip
    probability fidelity:

    ```python
    import numpy as np
    from baclib.io.hmm import HmmReader, HmmWriter
    from baclib.seq.align.hmm import HmmProfiles
    from baclib.seq.models import Seqs

    prot = Seqs.from_parts(
        [b"PF00005_seed"],
        [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELK"],
    )
    profiles = HmmProfiles.from_seqs(prot)
    hmm_bytes = HmmWriter.to_bytes(profiles)
    assert hmm_bytes.startswith(b"HMMER3/f")
    assert hmm_bytes.rstrip().endswith(b"//")

    parsed = HmmReader.parse_bytes(hmm_bytes)
    assert len(parsed) == 1 and parsed[0].id == b"PF00005_seed"
    np.testing.assert_allclose(parsed[0].match_emissions, profiles[0].match_emissions, atol=1e-4)
    ```
"""

from collections.abc import Buffer, Iterator
from typing import ClassVar

from baclib._native.hmm import NativeHmm
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.align.hmm import HmmProfile, HmmProfiles


class HmmReader(BaseReader[HmmProfile, HmmProfiles]):
    r"""Streaming and batch [HMMER](http://hmmer.org/) 3 `.hmm` reader producing `HmmProfiles`.

    Parses single- or multi-model `//`-delimited amino-acid HMMER3 ASCII files using vendored
    HMMER 3.4 ([`HmmProfiles.from_p7hmm`][baclib.seq.align.hmm.HmmProfiles.from_p7hmm]),
    converting ASCII negative natural-log tables ($v = -\ln P$, `*` for $P = 0$) into
    probabilities $P = e^{-v}$ alongside `STATS LOCAL` E-value calibration parameters.

    Examples:
        Stream two concatenated HMMER3 profiles record-by-record:

        ```python
        from baclib.io.hmm import HmmReader, HmmWriter
        from baclib.seq.align.hmm import HmmProfiles
        from baclib.seq.models import Seqs

        prot = Seqs.from_parts(
            [b"PF00005_a"],
            [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQ"],
        )
        single = HmmWriter.to_bytes(HmmProfiles.from_seqs(prot))
        with HmmReader.from_bytes(single + single) as reader:
            records = list(reader)
        assert len(records) == 2 and records[0].id == b"PF00005_a"
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.HMM

    __slots__ = ()

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes start with an [HMMER](http://hmmer.org/) `b"HMMER3/"` ASCII header.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when `peek` (after leading ASCII whitespace) begins with `b"HMMER3/"`.
        """
        return peek.lstrip(b" \t\r\n").startswith(b"HMMER3/")

    @classmethod
    def _slice_models(cls, raw: bytes | bytearray | memoryview, limit: int) -> bytes | memoryview:
        mv = memoryview(raw)
        buf = bytes(mv)
        count = 0
        pos = 0
        while count < limit:
            sep = buf.find(b"\n//", pos)
            if sep < 0:
                return mv
            nl = buf.find(b"\n", sep + 3)
            if nl < 0:
                return mv
            if buf[sep + 3 : nl].strip(b" \t\r") == b"":
                count += 1
            pos = nl + 1
        return mv[:pos]

    @classmethod
    def parse_bytes(cls, raw: Buffer, *, limit: int | None = None) -> HmmProfiles:
        r"""Parse an in-memory [HMMER](http://hmmer.org/) 3 `.hmm` byte buffer into an `HmmProfiles` batch.

        Converts $-\ln P$ emission and transition tables into probabilities in
        [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles]. When `limit` is provided, only the
        first `limit` `//`-terminated models are sliced and parsed.

        Args:
            raw: Uncompressed HMMER3/f ASCII `.hmm` byte buffer containing one or more
                amino-acid Plan7 profiles.
            limit: Maximum number of HMM profiles to parse (`None` parses all models).

        Returns:
            Contiguous [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch.

        Raises:
            ValueError: If `raw` contains invalid, truncated, or non-amino-acid HMMER3 data.

        Examples:
            Parse only the first model from a two-model `.hmm` library buffer:

            ```python
            from baclib.io.hmm import HmmReader, HmmWriter
            from baclib.seq.align.hmm import HmmProfiles
            from baclib.seq.models import Seqs

            prot = Seqs.from_parts(
                [b"m1", b"m2"],
                [
                    b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQ",
                    b"GQRWELALGRFWDYLRWVQMKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQS",
                ],
            )
            lib = HmmWriter.to_bytes(HmmProfiles.from_seqs(prot))
            first = HmmReader.parse_bytes(lib, limit=1)
            assert len(first) == 1 and first[0].id == b"m1"
            ```
        """
        if limit is not None and limit <= 0:
            return HmmProfiles.empty()
        mv = raw if isinstance(raw, (bytes, bytearray, memoryview)) else memoryview(raw)
        if memoryview(mv).nbytes == 0 or (not bytes(memoryview(mv)[:64]).strip() and not bytes(mv).strip()):
            return HmmProfiles.empty()
        sub = cls._slice_models(mv, int(limit)) if limit is not None else mv
        profs = HmmProfiles.from_p7hmm(sub)
        return profs[:limit] if (limit is not None and len(profs) > limit) else profs

    def _iter_records(self) -> Iterator[HmmProfile]:
        buf = bytearray()
        while chunk := self._handle.read(self._chunk_size):
            buf.extend(chunk)
            while (sep := buf.find(b"\n//")) >= 0:
                nl = buf.find(b"\n", sep + 3)
                if nl < 0:
                    break
                if buf[sep + 3 : nl].strip(b" \t\r") != b"":
                    nl_next = buf.find(b"\n//", sep + 3)
                    if nl_next < 0:
                        break
                    continue
                rec_bytes = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                if rec_bytes.strip():
                    yield from HmmProfiles.from_p7hmm(rec_bytes)
        if (tail := bytes(buf)).strip():
            yield from HmmProfiles.from_p7hmm(tail)

    def load(self, limit: int | None = None) -> HmmProfiles:
        r"""Load the [HMMER](http://hmmer.org/) `.hmm` stream into a contiguous `HmmProfiles` batch.

        Args:
            limit: Maximum number of HMM profiles to load (`None` loads all remaining models).

        Returns:
            Contiguous [`HmmProfiles`][baclib.seq.align.hmm.HmmProfiles] batch.

        Raises:
            ValueError: If the stream contains invalid, truncated, or non-amino-acid HMMER3
                model blocks.
        """
        if limit is not None and limit <= 0:
            return HmmProfiles.empty()
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes())
        return super().load(limit=limit)


class HmmWriter(BaseWriter[HmmProfile, HmmProfiles]):
    r"""[HMMER](http://hmmer.org/) 3.4 ASCII `.hmm` stream writer and `HmmProfiles` serializer.

    Ensures input profiles are E-value calibrated via `batch.calibrated()` and formats
    emission and transition probability arrays back into HMMER3/f negative natural-log
    ($-\ln P$) ASCII tables terminated by `//`.

    Examples:
        Write a calibrated `HmmProfiles` batch to bytes and verify its header format:

        ```python
        from baclib.io.hmm import HmmReader, HmmWriter
        from baclib.seq.align.hmm import HmmProfiles
        from baclib.seq.models import Seqs

        prot = Seqs.from_parts(
            [b"PF00005"],
            [b"MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQ"],
        )
        raw = HmmWriter.to_bytes(HmmProfiles.from_seqs(prot))
        assert HmmReader.sniff(raw)
        assert b"STATS LOCAL MSV" in raw
        ```
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.HMM

    __slots__ = ()

    def _format_batch_buffer(self, batch: HmmProfiles) -> Buffer:
        if len(batch) == 0:
            return b""
        return NativeHmm.hmm_format_p7hmm(batch.calibrated(), as_buffer=True)

    def _format_batch(self, batch: HmmProfiles) -> bytes:
        if len(batch) == 0:
            return b""
        out = NativeHmm.hmm_format_p7hmm(batch.calibrated(), as_buffer=False)
        return out if isinstance(out, bytes) else bytes(out)

    def _format_scalar(self, item: HmmProfile) -> bytes:
        return self._format_batch(item.to_batch())
