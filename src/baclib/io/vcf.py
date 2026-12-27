r"""Variant Call Format ([VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) v4.2/v4.3) streaming readers and writers for `Variants`.

Variant Call Format (VCF) is the standard tab-delimited text format for single-nucleotide
variants (SNPs), short insertions/deletions (indels), and phased haplotypes in bacterial
resequencing and population genomics.

Coordinate & allele normalization conventions:
    - **1-based anchored `POS` $\leftrightarrow$ 0-based anchor-free `position`**: Standard
      VCF uses 1-based `POS` with a mandatory shared leading (or trailing at `POS = 1`) anchor
      base on indels. [`VcfReader`][baclib.io.vcf.VcfReader] subtracts 1 (`pos0 = POS - 1`),
      trims shared prefix/suffix bases between `REF` and `ALT`, and left-aligns pure indels
      across tandem repeats whenever reference `seqs` are provided:
        - SNP `POS=6, REF=C, ALT=T` $\to$ 0-based `position=5`, `ref=b"C"`, `alt=b"T"` (span [5, 6)).
        - Deletion `POS=10, REF=AGT, ALT=A` $\to$ 0-based `position=10`, `ref=b"GT"`, `alt=b""`
          (span [10, 12)).
        - Insertion `POS=14, REF=G, ALT=GAA` $\to$ 0-based `position=14`, `ref=b""`, `alt=b"AA"`
          (zero-width [14, 14)).
    - **Multi-allelic splitting**: Comma-separated `ALT` alleles are expanded into separate
      [`Variant`][baclib.seq.variants.Variant] rows (skipping `*` spanning deletion tokens),
      distributing per-allele `AF` and `AO` (or `AD[1:]`) `INFO` fields alongside `DP` and
      haplotype cluster `HP`.
    - **Re-anchoring on write**: [`VcfWriter`][baclib.io.vcf.VcfWriter] restores 1-based `POS`
      and re-anchors empty `REF` or `ALT` alleles using the preceding base from `seqs` (or
      trailing base at `position=0`, falling back to N when `seqs` is omitted).

Examples:
    Round-trip SNP, deletion, and phased insertion calls against a reference contig:

    ```python
    import numpy as np
    from baclib.io.vcf import VcfReader, VcfWriter
    from baclib.seq.models import Seqs
    from baclib.seq.variants import Variant, Variants

    ref = Seqs.from_parts([b"NC_000913.3"], [b"AAAAACGTACGTACGTACGTGGGG"])
    calls = Variants.from_list(
        [
            Variant(0, 5, b"C", b"T", qual=90.0, frequency=1.0, depth=30, alt_depth=30),
            Variant(0, 10, b"GT", b"", qual=85.0, frequency=0.5, depth=20, alt_depth=10),
            Variant(0, 14, b"", b"AA", qual=80.0, frequency=0.75, depth=20, alt_depth=15, haplotype_id=1),
        ]
    )
    vcf_bytes = VcfWriter.to_bytes(calls, seqs=ref)
    parsed, chroms = VcfReader.parse_with_chroms(vcf_bytes, seqs=ref)
    assert chroms.tolist() == [b"NC_000913.3"]
    np.testing.assert_array_equal(parsed.positions, np.array([5, 10, 14], dtype=np.int32))
    assert [bytes(v.ref_allele.values) for v in parsed] == [b"C", b"GT", b""]
    assert [bytes(v.alt_allele.values) for v in parsed] == [b"T", b"", b"AA"]
    ```
"""

from collections.abc import Buffer, Iterator, Sequence
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar

import numpy as np

from baclib.io.base import BaseReader, BioFormat
from baclib.io.tsv import TsvWriter
from baclib.seq.models import Seqs
from baclib.seq.variants import Alleles, Variant, Variants
from baclib.types import Types


class _BaseVcf:
    r"""Shared [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) v4.2/v4.3 header definitions and allele left-normalization."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.VCF
    DEFAULT_HEADER: ClassVar[bytes] = (
        b"##fileformat=VCFv4.3\n"
        b'##INFO=<ID=DP,Number=1,Type=Integer,Description="Total read depth">\n'
        b'##INFO=<ID=AF,Number=A,Type=Float,Description="Allele frequency">\n'
        b'##INFO=<ID=AO,Number=A,Type=Integer,Description="Alternate allele observation count">\n'
        b'##INFO=<ID=HP,Number=1,Type=Integer,Description="Phased haplotype cluster identifier">\n'
        b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    )

    __slots__ = ()

    @staticmethod
    def _normalize_alleles(
        pos0: int,
        ref_b: bytes,
        alt_b: bytes,
        contig_seq: Types.UInt8Array | None = None,
    ) -> tuple[int, bytes, bytes]:
        r"""Trim [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) anchor bases into 0-based baclib `Variants` representation and left-align when `contig_seq` is given."""
        r_len, a_len = len(ref_b), len(alt_b)
        if r_len == a_len:
            if r_len > 1:
                p = 0
                while p < r_len and ref_b[p] == alt_b[p]:
                    p += 1
                s = 0
                while s < (r_len - p) and ref_b[r_len - 1 - s] == alt_b[a_len - 1 - s]:
                    s += 1
                if p > 0 or s > 0:
                    if p + s >= r_len:
                        return pos0, ref_b[:1], alt_b[:1]
                    return pos0 + p, ref_b[p : r_len - s], alt_b[p : a_len - s]
            return pos0, ref_b, alt_b

        p = 0
        lim = min(r_len, a_len)
        while p < lim and ref_b[p] == alt_b[p]:
            p += 1
        pos0 += p
        ref_trim = ref_b[p:]
        alt_trim = alt_b[p:]

        s = 0
        rem = min(len(ref_trim), len(alt_trim))
        while s < rem and ref_trim[len(ref_trim) - 1 - s] == alt_trim[len(alt_trim) - 1 - s]:
            s += 1
        if s > 0:
            ref_trim = ref_trim[: len(ref_trim) - s]
            alt_trim = alt_trim[: len(alt_trim) - s]

        if contig_seq is not None and len(contig_seq) > 0:
            t_len = len(contig_seq)
            if len(alt_trim) == 0 and len(ref_trim) > 0:
                del_len = len(ref_trim)
                while pos0 > 0 and (pos0 + del_len - 1) < t_len:
                    if int(contig_seq[pos0 - 1]) & ~32 != int(contig_seq[pos0 + del_len - 1]) & ~32:
                        break
                    pos0 -= 1
                if pos0 + del_len <= t_len:
                    ref_trim = bytes(contig_seq[pos0 : pos0 + del_len]).upper()
            elif len(ref_trim) == 0 and len(alt_trim) > 0:
                ins = bytearray(alt_trim)
                ins_len = len(ins)
                while pos0 > 0 and pos0 <= t_len:
                    prev_b = int(contig_seq[pos0 - 1]) & ~32
                    if prev_b != (ins[ins_len - 1] & ~32):
                        break
                    last_b = ins.pop()
                    ins.insert(0, last_b)
                    pos0 -= 1
                alt_trim = bytes(ins)

        return pos0, ref_trim, alt_trim


class VcfReader(_BaseVcf, BaseReader[Variant, Variants]):
    r"""Streaming and batch [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) (v4.2/v4.3) reader producing `Variants`.

    Converts 1-based anchored VCF records into baclib's 0-based anchor-free
    [`Variants`][baclib.seq.variants.Variants] representation, splits multi-allelic `ALT`
    rows, extracts `DP`, `AF`, `AO`/`AD`, and `HP` `INFO` tags, and left-aligns indels when
    reference `seqs` are provided.

    When `seqs` is supplied, `seq_indices` map directly into `seqs.ids`; otherwise, contig
    indices are assigned in `##contig` header and first-seen order (retrievable via
    [`parse_with_chroms`][baclib.io.vcf.VcfReader.parse_with_chroms]).

    Examples:
        Parse a raw VCF snippet and verify 1-based `POS` to 0-based `position` normalization:

        ```python
        from baclib.io.vcf import VcfReader

        vcf = (
            b"##fileformat=VCFv4.3\n"
            b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            b"NC_000913.3\t6\t.\tC\tT\t95.0\tPASS\tDP=40;AF=1.0;AO=40\n"
            b"NC_000913.3\t10\t.\tAGT\tA\t80.0\tLowQual\tDP=20;AF=0.5;AO=10\n"
        )
        passed = VcfReader.parse_bytes(vcf, pass_only=True)
        assert len(passed) == 1
        assert int(passed.positions[0]) == 5
        assert bytes(passed[0].ref_allele.values) == b"C"
        assert bytes(passed[0].alt_allele.values) == b"T"
        ```
    """

    __slots__ = ("_seqs", "_pass_only", "_default_qual")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        seqs: Seqs[Any] | None = None,
        pass_only: bool = False,
        default_qual: float = 100.0,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) stream reader.

        Args:
            handle: Open binary stream yielding uncompressed VCF bytes.
            seqs: Reference [`Seqs`][baclib.seq.models.Seqs] batch used to resolve `#CHROM`
                names to `seq_indices` and left-align pure indels across repeats.
            pass_only: Retain only variants whose `FILTER` column is `PASS` or `.`.
            default_qual: Fallback [Phred quality score](https://en.wikipedia.org/wiki/Phred_quality_score)
                assigned when `QUAL` is `.` or empty.
            chunk_size: Read buffer size in bytes for streaming chunk reads.
        """
        self._seqs = seqs
        self._pass_only = bool(pass_only)
        self._default_qual = float(default_qual)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) header or data-row grammar.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when `peek` starts with `b"##fileformat=VCF"`, contains the `#CHROM` column
            header, or opens with a valid 8+-column VCF variant line.
        """
        s = peek.lstrip(b" \t\r\n")
        if s.startswith(b"##fileformat=VCF"):
            return True
        for raw_ln in s[:8192].splitlines()[:64]:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith(b"#CHROM\tPOS\tID\tREF\tALT"):
                return True
            if ln.startswith(b"##"):
                continue
            if ln.startswith(b"#"):
                return False
            cols = ln.split(b"\t")
            return (
                len(cols) >= 8
                and cols[1].isdigit()
                and int(cols[1]) >= 1
                and all(c in b"ACGTNacgtn*" for c in cols[3])
                and len(cols[3]) >= 1
            )
        return False

    @classmethod
    def parse_with_chroms(
        cls,
        raw: Buffer,
        *,
        seqs: Seqs[Any] | None = None,
        pass_only: bool = False,
        default_qual: float = 100.0,
        limit: int | None = None,
    ) -> tuple[Variants, Types.BytesArray]:
        r"""Parse [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) bytes into a `(Variants, contig_ids)` pair.

        Normalizes 1-based VCF `POS` and anchored alleles into 0-based anchor-free
        [`Variants`][baclib.seq.variants.Variants], splitting multi-allelic rows into separate
        records (excluding `*` spanning deletions).

        Args:
            raw: Uncompressed VCF byte buffer.
            seqs: Reference [`Seqs`][baclib.seq.models.Seqs] batch for contig index resolution
                and repeat left-alignment of indels.
            pass_only: Skip records whose `FILTER` column is neither `PASS` nor `.`.
            default_qual: [Phred quality score](https://en.wikipedia.org/wiki/Phred_quality_score)
                used when `QUAL` is `.` or empty.
            limit: Maximum number of emitted variant alleles to parse (`None` parses all).

        Returns:
            Tuple of the parsed [`Variants`][baclib.seq.variants.Variants] batch and the
            1D byte array of contig identifiers indexed by `Variants.seq_indices`.

        Raises:
            ValueError: If a data line has fewer than 8 tab-separated columns or `POS < 1`.

        Examples:
            Discover contig names automatically from a VCF without supplying reference `seqs`:

            ```python
            from baclib.io.vcf import VcfReader

            vcf = (
                b"##fileformat=VCFv4.3\n"
                b"##contig=<ID=NC_000913.3,length=1000>\n"
                b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                b"NC_000913.3\t12\t.\tG\tA,C\t50\tPASS\tDP=20;AF=0.6,0.4;AO=12,8\n"
            )
            variants, contigs = VcfReader.parse_with_chroms(vcf)
            assert contigs.tolist() == [b"NC_000913.3"]
            assert len(variants) == 2
            assert [int(p) for p in variants.positions] == [11, 11]
            ```
        """
        return cls._parse_with_map(raw, seqs=seqs, pass_only=pass_only, default_qual=default_qual, limit=limit)

    @classmethod
    def _parse_with_map(
        cls,
        raw: Buffer,
        *,
        seqs: Seqs[Any] | None = None,
        pass_only: bool = False,
        default_qual: float = 100.0,
        limit: int | None = None,
        contig_map: dict[bytes, int] | None = None,
    ) -> tuple[Variants, Types.BytesArray]:
        if limit is not None and limit <= 0:
            return Variants.empty(), Types.EMPTY_BYTES
        text = bytes(raw)
        if not text.strip():
            return Variants.empty(), Types.EMPTY_BYTES

        contig_map = {} if contig_map is None else contig_map
        contig_names: list[bytes] = []

        parsed_rows: list[
            tuple[bytes, int, float, int, list[float], list[int], int, bytes, list[tuple[int, bytes]]]
        ] = []
        row_chroms: list[bytes] = []
        emitted_count = 0

        for raw_ln in text.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith(b"##contig=<") and seqs is None:
                body = ln[10:].rstrip(b">")
                for kv in body.split(b","):
                    k, sep, v = kv.partition(b"=")
                    if sep and k.strip() == b"ID":
                        cid = v.strip()
                        if cid not in contig_map:
                            contig_map[cid] = len(contig_map)
                            contig_names.append(cid)
                continue
            if ln.startswith(b"#"):
                continue

            cols = ln.split(b"\t")
            if len(cols) < 8:
                raise ValueError(f"Malformed VCF data line with {len(cols)} columns (expected >= 8).")
            chrom, pos_b, _, ref_raw, alt_raw, qual_b, filt_b, info_b = cols[:8]
            if pass_only and filt_b not in (b"PASS", b"."):
                continue

            pos1 = int(pos_b)
            if pos1 < 1:
                raise ValueError(f"VCF POS must be >= 1, got {pos1}.")
            qual = float(default_qual) if qual_b in (b".", b"") else float(qual_b)

            dp_val = 1
            af_vals: list[float] = []
            ao_vals: list[int] = []
            hp_val = -1
            if info_b and info_b != b".":
                for tok in info_b.split(b";"):
                    k, sep, v = tok.partition(b"=")
                    if not sep or not v or v == b".":
                        continue
                    if k == b"DP":
                        dp_val = max(0, int(v.split(b",")[0]))
                    elif k == b"AF":
                        af_vals = [float(x) for x in v.split(b",") if x and x != b"."]
                    elif k == b"AO":
                        ao_vals = [max(0, int(x)) for x in v.split(b",") if x and x != b"."]
                    elif k == b"AD" and not ao_vals:
                        ad_parts = [max(0, int(x)) for x in v.split(b",") if x and x != b"."]
                        if len(ad_parts) >= 2:
                            ao_vals = ad_parts[1:]
                    elif k == b"HP":
                        hp_val = int(v.split(b",")[0])

            ref_up = ref_raw.upper()
            raw_alts = [a.strip().upper() for a in alt_raw.split(b",") if a.strip() and a.strip() != b"."]
            valid_alts = [(a_idx, alt_up) for a_idx, alt_up in enumerate(raw_alts) if alt_up != b"*"]
            if seqs is None and chrom not in contig_map:
                contig_map[chrom] = len(contig_map)
                contig_names.append(chrom)
            if not valid_alts:
                continue

            if limit is not None and emitted_count + len(valid_alts) > limit:
                valid_alts = valid_alts[: limit - emitted_count]

            row_chroms.append(chrom)
            parsed_rows.append((chrom, pos1, qual, dp_val, af_vals, ao_vals, hp_val, ref_up, valid_alts))
            emitted_count += len(valid_alts)
            if limit is not None and emitted_count >= limit:
                break

        out_c = (
            seqs.ids if seqs is not None else (np.array(contig_names, dtype="S") if contig_names else Types.EMPTY_BYTES)
        )
        if not parsed_rows:
            return Variants.empty(), out_c

        row_sis = seqs.index(row_chroms) if seqs is not None else None

        seq_indices: list[int] = []
        positions: list[int] = []
        ref_parts: list[bytes] = []
        alt_parts: list[bytes] = []
        qualities: list[float] = []
        frequencies: list[float] = []
        depths: list[int] = []
        alt_depths: list[int] = []
        haplotype_ids: list[int] = []

        for r_idx, (chrom, pos1, qual, dp_val, af_vals, ao_vals, hp_val, ref_up, valid_alts) in enumerate(parsed_rows):
            if seqs is not None and row_sis is not None:
                si = int(row_sis[r_idx])
                s_off = int(seqs.offsets[si])
                c_seq: Types.UInt8Array | None = seqs.seqs[s_off : s_off + int(seqs.lengths[si])]
            else:
                si = contig_map[chrom]
                c_seq = None

            for a_idx, alt_up in valid_alts:
                p0, norm_ref, norm_alt = cls._normalize_alleles(pos1 - 1, ref_up, alt_up, c_seq)
                af = af_vals[a_idx] if a_idx < len(af_vals) else (af_vals[0] if af_vals else 1.0)
                ao = (
                    ao_vals[a_idx]
                    if a_idx < len(ao_vals)
                    else (ao_vals[0] if ao_vals else max(1, int(round(af * dp_val))))
                )
                seq_indices.append(si)
                positions.append(p0)
                ref_parts.append(norm_ref)
                alt_parts.append(norm_alt)
                qualities.append(qual)
                frequencies.append(af)
                depths.append(max(dp_val, ao))
                alt_depths.append(ao)
                haplotype_ids.append(hp_val)

        variants = Variants(
            seq_indices=np.array(seq_indices, dtype=np.uint32),
            positions=np.array(positions, dtype=np.int32),
            refs=Alleles.from_parts(ref_parts),
            alts=Alleles.from_parts(alt_parts),
            qualities=np.array(qualities, dtype=np.float32),
            frequencies=np.array(frequencies, dtype=np.float32),
            depths=np.array(depths, dtype=np.uint32),
            alt_depths=np.array(alt_depths, dtype=np.uint32),
            haplotype_ids=np.array(haplotype_ids, dtype=np.int32),
        )
        return variants, out_c

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        seqs: Seqs[Any] | None = None,
        pass_only: bool = False,
        default_qual: float = 100.0,
        limit: int | None = None,
    ) -> Variants:
        r"""Parse an in-memory [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) byte buffer into a `Variants` batch.

        Args:
            raw: Uncompressed VCF byte buffer.
            seqs: Reference [`Seqs`][baclib.seq.models.Seqs] batch for contig index mapping and
                indel left-alignment.
            pass_only: Keep only `PASS` or `.` records.
            default_qual: Fallback [Phred quality score](https://en.wikipedia.org/wiki/Phred_quality_score)
                when `QUAL` is `.` or empty.
            limit: Maximum number of emitted variant alleles (`None` parses all).

        Returns:
            Contiguous [`Variants`][baclib.seq.variants.Variants] batch.

        Raises:
            ValueError: If a VCF record has fewer than 8 columns or `POS < 1`.

        Examples:
            Parse a single deletion and inspect its trimmed 0-based coordinates:

            ```python
            from baclib.io.vcf import VcfReader

            vcf = b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\nctg1\t5\t.\tATC\tA\t60\tPASS\tDP=15\n"
            variants = VcfReader.parse_bytes(vcf)
            assert len(variants) == 1
            assert int(variants.positions[0]) == 5
            assert bytes(variants[0].ref_allele.values) == b"TC"
            assert bytes(variants[0].alt_allele.values) == b""
            ```
        """
        return cls.parse_with_chroms(raw, seqs=seqs, pass_only=pass_only, default_qual=default_qual, limit=limit)[0]

    def _iter_records(self) -> Iterator[Variant]:
        contig_map: dict[bytes, int] | None = {} if self._seqs is None else None
        for block in self._iter_line_chunks():
            yield from self._parse_with_map(
                block,
                seqs=self._seqs,
                pass_only=self._pass_only,
                default_qual=self._default_qual,
                contig_map=contig_map,
            )[0]

    def load(self, limit: int | None = None) -> Variants:
        r"""Load the [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) stream into a contiguous `Variants` batch.

        Args:
            limit: Maximum number of variant records to load (`None` loads all remaining rows).

        Returns:
            Contiguous [`Variants`][baclib.seq.variants.Variants] batch.
        """
        if limit is not None and limit <= 0:
            return Variants.empty()
        if limit is None and not self._stream_started:
            return self.parse_bytes(
                self._read_all_bytes(),
                seqs=self._seqs,
                pass_only=self._pass_only,
                default_qual=self._default_qual,
            )
        return super().load(limit=limit)


class VcfWriter(_BaseVcf, TsvWriter[Variant, Variants]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) v4.3 writer subclassing `TsvWriter` for `Variants`.

    Emits VCF v4.3 meta-information headers via `_preamble()` (including
    `##contig=<ID=...,length=...>` when `seqs` is provided), re-anchors anchor-free indels using
    the reference base preceding `position` (or the base following `position=0`, falling back to
    N when `seqs` is absent), converts 0-based coordinates back to 1-based `POS`, and formats
    all columns through the [Rayon](https://github.com/rayon-rs/rayon)-parallel TSV formatter.

    Attributes:
        COLUMNS: Canonical 8-column VCF v4.3 table header (`#CHROM`, `POS`, `ID`, `REF`, `ALT`,
            `QUAL`, `FILTER`, `INFO`).

    Examples:
        Serialize a SNP batch with explicit contig names and inspect the 1-based `POS` column:

        ```python
        from baclib.io.vcf import VcfWriter
        from baclib.seq.variants import Variant, Variants

        batch = Variants.from_list([Variant(0, 9, b"G", b"A", qual=80.0, frequency=1.0, depth=25, alt_depth=25)])
        raw = VcfWriter.to_bytes(batch, contig_ids=[b"NC_000913.3"])
        assert b"##fileformat=VCFv4.3\n" in raw
        assert b"NC_000913.3\t10\t.\tG\tA\t80.00\tPASS\tDP=25;AF=1;AO=25\n" in raw
        ```
    """

    COLUMNS: ClassVar[tuple[str, ...]] = ("#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO")

    __slots__ = ("_seqs", "_contig_ids")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        seqs: Seqs[Any] | None = None,
        *,
        contig_ids: Sequence[bytes | str] | Types.BytesArray | None = None,
        include_header: bool = True,
        columns: Sequence[str] | None = None,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b".",
        float_precision: int = 2,
    ) -> None:
        r"""Initialize the stateful [VCF](https://samtools.github.io/hts-specs/VCFv4.3.pdf) v4.3 stream writer.

        Args:
            handle: Open writable binary stream for formatted VCF output.
            seqs: Reference [`Seqs`][baclib.seq.models.Seqs] batch used to emit `##contig`
                header lines, map `seq_indices` to `#CHROM`, and supply true reference anchor
                bases for indels.
            contig_ids: Fallback sequence of contig names used when `seqs` is `None`
                (`contig_1`, `contig_2`, ... are synthesized if neither is provided).
            include_header: Emit VCF v4.3 meta-headers and the `#CHROM` header row once before
                the first record.
            columns: Ordered subset of VCF column names to emit.
            sep: Column delimiter.
            na_rep: Missing-value placeholder token.
            float_precision: Decimal precision for `QUAL` formatting.
        """
        self._seqs = seqs
        self._contig_ids: Types.BytesArray | None = (
            seqs.ids
            if seqs is not None
            else (np.array([self._norm_bytes(c) for c in contig_ids], dtype="S") if contig_ids is not None else None)
        )
        super().__init__(
            handle,
            columns=columns,
            header=include_header,
            sep=sep,
            na_rep=na_rep,
            float_precision=float_precision,
        )

    def _preamble(self) -> bytes:
        if not self._include_header:
            return b""
        meta_lines = self.DEFAULT_HEADER.splitlines(keepends=True)[:-1]
        if self._seqs is None or len(self._seqs) == 0:
            return b"".join(meta_lines)
        contig_lines = b"".join(
            b"##contig=<ID=%s,length=%d>\n" % (bytes(self._seqs.ids[i]), int(self._seqs.lengths[i]))
            for i in range(len(self._seqs))
        )
        return meta_lines[0] + contig_lines + b"".join(meta_lines[1:])

    def _anchor_alleles(self, si: int, pos0: int, ref_b: bytes, alt_b: bytes) -> tuple[int, bytes, bytes]:
        if len(ref_b) > 0 and len(alt_b) > 0:
            return pos0 + 1, ref_b, alt_b

        if self._seqs is not None and 0 <= si < len(self._seqs):
            s_off = int(self._seqs.offsets[si])
            c_len = int(self._seqs.lengths[si])
            c_seq = self._seqs.seqs[s_off : s_off + c_len]
            if pos0 > 0 and pos0 <= c_len:
                anc = bytes([int(c_seq[pos0 - 1])]).upper()
                return pos0, anc + ref_b, anc + alt_b
            if pos0 == 0 and len(ref_b) < c_len:
                anc = bytes([int(c_seq[len(ref_b)])]).upper()
                return 1, ref_b + anc, alt_b + anc

        if pos0 > 0:
            return pos0, b"N" + ref_b, b"N" + alt_b
        return 1, ref_b + b"N", alt_b + b"N"

    def _extract_columns(self, batch: Variants, names: tuple[str, ...]) -> dict[str, Any]:
        n = len(batch)
        needed = set(names)
        out: dict[str, Any] = {}

        if "#CHROM" in needed:
            cids = self._contig_ids
            si_arr = batch.seq_indices
            if cids is not None and len(cids) > 0 and int(si_arr.min()) >= 0 and int(si_arr.max()) < len(cids):
                out["#CHROM"] = cids[si_arr]
            else:
                n_cids = len(cids) if cids is not None else 0
                out["#CHROM"] = [
                    bytes(cids[si]) if (cids is not None and 0 <= si < n_cids) else (b"contig_%d" % (si + 1))
                    for si in si_arr.tolist()
                ]

        if needed & {"POS", "REF", "ALT"}:
            has_indel = bool((batch.refs.lengths == 0).any() or (batch.alts.lengths == 0).any())
            if not has_indel:
                if "POS" in needed:
                    out["POS"] = batch.positions + np.int32(1)
                if "REF" in needed:
                    out["REF"] = batch.refs
                if "ALT" in needed:
                    out["ALT"] = batch.alts
            else:
                r_vals, r_offs, r_lens = batch.refs.values, batch.refs.offsets.tolist(), batch.refs.lengths.tolist()
                a_vals, a_offs, a_lens = batch.alts.values, batch.alts.offsets.tolist(), batch.alts.lengths.tolist()
                sis = batch.seq_indices.tolist()
                pos0s = batch.positions.tolist()
                vcf_pos = np.empty(n, dtype=np.int32)
                vcf_refs: list[bytes] = []
                vcf_alts: list[bytes] = []
                for i in range(n):
                    ro, rl = r_offs[i], r_lens[i]
                    ao, al = a_offs[i], a_lens[i]
                    vp, vr, va = self._anchor_alleles(
                        sis[i],
                        pos0s[i],
                        bytes(r_vals[ro : ro + rl]),
                        bytes(a_vals[ao : ao + al]),
                    )
                    vcf_pos[i] = vp
                    vcf_refs.append(vr)
                    vcf_alts.append(va)
                if "POS" in needed:
                    out["POS"] = vcf_pos
                if "REF" in needed:
                    out["REF"] = vcf_refs
                if "ALT" in needed:
                    out["ALT"] = vcf_alts

        if "ID" in needed:
            out["ID"] = self.const_column(b".", n)
        if "QUAL" in needed:
            out["QUAL"] = batch.qualities
        if "FILTER" in needed:
            out["FILTER"] = self.const_column(b"PASS", n)
        if "INFO" in needed:
            dps = batch.depths.tolist()
            afs = batch.frequencies.tolist()
            aos = batch.alt_depths.tolist()
            hps = batch.haplotype_ids.tolist()
            out["INFO"] = [
                (b"DP=%d;AF=%.6g;AO=%d;HP=%d" % (dp, af, ao, hp))
                if hp >= 0
                else (b"DP=%d;AF=%.6g;AO=%d" % (dp, af, ao))
                for dp, af, ao, hp in zip(dps, afs, aos, hps, strict=True)
            ]
        return out
