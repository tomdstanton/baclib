r"""Variant Call Format (`VCF` v4.2/v4.3) streaming and Structure-of-Arrays `Variants` I/O."""

from collections.abc import Buffer, Iterator, Sequence
from io import BufferedIOBase, RawIOBase
from typing import IO, Any, ClassVar

import numpy as np

from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.models import Seqs
from baclib.seq.variants import Alleles, Variant, Variants
from baclib.types import Types


class _BaseVcf:
    r"""Shared `VCF` v4.2/v4.3 header definitions and allele left-normalization."""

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
        r"""Trim VCF anchor bases into 0-based `baclib` `Variants` representation and left-align when `contig_seq` is given."""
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
    r"""Streaming and batch `VCF` (v4.2/v4.3) reader producing [`Variants`][baclib.seq.variants.Variants]."""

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
        self._seqs = seqs
        self._pass_only = bool(pass_only)
        self._default_qual = float(default_qual)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Return `True` when `peek` matches `##fileformat=VCF` or `#CHROM\tPOS\tID\tREF\tALT`."""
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
        r"""Parse `VCF` bytes into `(Variants, contig_ids)`."""
        if limit is not None and limit <= 0:
            return Variants.empty(), Types.EMPTY_BYTES
        text = bytes(raw)
        if not text.strip():
            return Variants.empty(), Types.EMPTY_BYTES

        contig_map: dict[bytes, int] = {}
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
                    if sep and k.strip() == b"ID" and v.strip() not in contig_map:
                        cid = v.strip()
                        contig_map[cid] = len(contig_names)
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
                contig_map[chrom] = len(contig_names)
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
        r"""Parse an in-memory `VCF` buffer directly into [`Variants`][baclib.seq.variants.Variants]."""
        return cls.parse_with_chroms(raw, seqs=seqs, pass_only=pass_only, default_qual=default_qual, limit=limit)[0]

    def _iter_records(self) -> Iterator[Variant]:
        if self._seqs is None:
            yield from self.parse_bytes(
                self._read_all_bytes(),
                seqs=self._seqs,
                pass_only=self._pass_only,
                default_qual=self._default_qual,
            )
            return
        for block in self._iter_line_chunks():
            yield from self.parse_bytes(
                block,
                seqs=self._seqs,
                pass_only=self._pass_only,
                default_qual=self._default_qual,
            )

    def load(self, limit: int | None = None) -> Variants:
        r"""Load the `VCF` stream into a contiguous `Variants` SoA batch."""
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


class VcfWriter(_BaseVcf, BaseWriter[Variant, Variants]):
    r"""Serializer for [`Variants`][baclib.seq.variants.Variants] into standard `VCF` v4.3."""

    __slots__ = ("_seqs", "_contig_ids", "_include_header")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        seqs: Seqs[Any] | None = None,
        *,
        contig_ids: Sequence[bytes | str] | Types.BytesArray | None = None,
        include_header: bool = True,
    ) -> None:
        super().__init__(handle)
        self._seqs = seqs
        self._contig_ids: Types.BytesArray | None = (
            seqs.ids
            if seqs is not None
            else (np.array([self._norm_bytes(c) for c in contig_ids], dtype="S") if contig_ids is not None else None)
        )
        self._include_header = bool(include_header)

    def _header(self) -> bytes:
        if not self._include_header:
            return b""
        if self._seqs is None or len(self._seqs) == 0:
            return self.DEFAULT_HEADER
        contig_lines = b"".join(
            b"##contig=<ID=%s,length=%d>\n" % (bytes(self._seqs.ids[i]), int(self._seqs.lengths[i]))
            for i in range(len(self._seqs))
        )
        lines = self.DEFAULT_HEADER.splitlines(keepends=True)
        return lines[0] + contig_lines + b"".join(lines[1:])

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

    def _format_batch(self, batch: Variants) -> bytes:
        n = len(batch)
        if n == 0:
            return b""
        r_vals = batch.refs.values
        r_offs = batch.refs.offsets
        r_lens = batch.refs.lengths
        a_vals = batch.alts.values
        a_offs = batch.alts.offsets
        a_lens = batch.alts.lengths
        lines: list[bytes] = []

        for i in range(n):
            si = int(batch.seq_indices[i])
            pos0 = int(batch.positions[i])
            ro, rl = int(r_offs[i]), int(r_lens[i])
            ao, al = int(a_offs[i]), int(a_lens[i])
            ref_b = bytes(r_vals[ro : ro + rl])
            alt_b = bytes(a_vals[ao : ao + al])

            chrom = (
                bytes(self._contig_ids[si])
                if (self._contig_ids is not None and 0 <= si < len(self._contig_ids))
                else (b"contig_%d" % (si + 1))
            )
            vcf_pos, vcf_ref, vcf_alt = self._anchor_alleles(si, pos0, ref_b, alt_b)
            qual = float(batch.qualities[i])
            dp = int(batch.depths[i])
            af = float(batch.frequencies[i])
            alt_dp = int(batch.alt_depths[i])
            hp = int(batch.haplotype_ids[i])

            info = b"DP=%d;AF=%.6g;AO=%d" % (dp, af, alt_dp)
            if hp >= 0:
                info = b"%s;HP=%d" % (info, hp)
            lines.append(b"%s\t%d\t.\t%s\t%s\t%.2f\tPASS\t%s\n" % (chrom, vcf_pos, vcf_ref, vcf_alt, qual, info))
        return b"".join(lines)

    def _format_scalar(self, item: Variant) -> bytes:
        return self._format_batch(item.to_batch())
