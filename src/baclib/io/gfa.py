r"""High-performance Rust-accelerated GFA v1.0 / v1.1 (`H`, `S`, `L`, `P`, `W`) stream/batch readers & writers."""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, BytesIO, RawIOBase
from typing import IO, ClassVar

import numpy as np

from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.math.sparse import CSRMatrix
from baclib.native.io import NativeIO
from baclib.seq.align.cigar import Cigars
from baclib.seq.assembly import Assemblies, Assembly, ContigPaths
from baclib.seq.models import Seqs
from baclib.types import Types


class _BaseGfaIO:
    _FORMAT: ClassVar[BioFormat | None] = BioFormat.GFA
    __slots__ = ()


class GfaReader(_BaseGfaIO, BaseReader[Assembly, Assemblies]):
    r"""High-performance GFA v1.0 / v1.1 stream iterator and Rust-accelerated `Assemblies` batch loader."""

    __slots__ = ("_uppercase", "_expand_twins")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        uppercase: bool = True,
        expand_twins: bool = True,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        self._uppercase = bool(uppercase)
        self._expand_twins = bool(expand_twins)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        for raw_ln in peek.splitlines()[:32]:
            ln = raw_ln.lstrip(b" \r")
            if not ln or ln.startswith(b"#"):
                continue
            return ln.startswith((b"H\t", b"S\t", b"L\t", b"P\t", b"W\t", b"C\t", b"J\t"))
        return False

    @classmethod
    def _parse_single_graph_bytes(
        cls,
        raw: bytes | bytearray | memoryview,
        *,
        uppercase: bool,
        expand_twins: bool,
    ) -> Assemblies:
        u8 = np.frombuffer(raw, dtype=np.uint8)
        if len(u8) == 0:
            return Assemblies.from_parts(Seqs.empty(), expand_twins=expand_twins)

        (
            status,
            n_v,
            max_sid,
            seg_ids_u8,
            seqs_u8,
            seq_offs,
            seq_lens,
            s_ln,
            s_kc,
            s_dp,
            n_l,
            srcs,
            tgts,
            l_sr,
            l_tr,
            l_wt,
            c_ops,
            c_offs,
            c_lens,
            n_pw,
            max_pid,
            path_ids_u8,
            p_nodes,
            p_strands,
            p_offs,
            p_lens,
            has_colors,
            n_color_classes,
            num_colors,
            cids,
            cs_indptr,
            cs_indices,
        ) = NativeIO.gfa_parse_block(u8, bool(uppercase))

        if status == 1:
            raise ValueError("GFA 'L' link references an unknown segment identifier.")
        if status == 2:
            raise ValueError("Malformed CIGAR string encountered in GFA 'L' link.")
        if status == 3:
            raise ValueError("GFA 'P' or 'W' record references an unknown segment or malformed step.")
        if n_v == 0:
            return Assemblies.from_parts(Seqs.empty(), expand_twins=expand_twins)

        contigs = Seqs(ids=seg_ids_u8.view(f"|S{max_sid}"), seqs=seqs_u8, offsets=seq_offs, lengths=seq_lens)
        cigars = Cigars(ops=c_ops, offsets=c_offs, lengths=c_lens) if n_l > 0 else Cigars.empty()
        paths = (
            ContigPaths(
                ids=path_ids_u8.view(f"|S{max_pid}"),
                nodes=p_nodes,
                strands=p_strands,
                offsets=p_offs,
                lengths=p_lens,
            )
            if n_pw > 0
            else ContigPaths.empty()
        )
        color_csr = (
            CSRMatrix(
                n_rows=n_color_classes,
                n_cols=num_colors,
                indptr=cs_indptr,
                indices=cs_indices,
                values=np.ones(len(cs_indices), dtype=np.float64),
            )
            if has_colors
            else Assemblies.EMPTY_COLOR_CSR
        )

        return Assemblies.from_parts(
            contigs,
            contig_lengths=s_ln,
            kmer_counts=s_kc,
            depths=s_dp,
            sources=srcs if n_l > 0 else Types.EMPTY_I32,
            targets=tgts if n_l > 0 else Types.EMPTY_I32,
            src_revs=l_sr,
            tgt_revs=l_tr,
            weights=l_wt,
            cigars=cigars,
            paths=paths,
            color_ids=cids,
            color_sets=color_csr,
            expand_twins=expand_twins,
        )

    @staticmethod
    def _split_gfa_blocks_from_buffer(
        buf: bytearray,
        *,
        eof: bool,
        limit: int | None = None,
    ) -> list[bytes]:
        blocks: list[bytes] = []
        n = len(buf)
        block_start = 0
        seen_body = False
        has_any_record = False
        pos = 0

        while pos < n:
            nl = buf.find(10, pos)
            if nl == -1:
                if not eof:
                    break
                nl = n
            ls = pos
            while ls < nl and buf[ls] in (32, 9):
                ls += 1
            if ls + 1 < nl and buf[ls + 1] == 9:
                rec = buf[ls]
                if rec == 72:  # 'H'
                    if seen_body:
                        blocks.append(bytes(buf[block_start:pos]))
                        block_start = pos
                        seen_body = False
                        has_any_record = True
                        if limit is not None and len(blocks) >= limit:
                            del buf[:block_start]
                            return blocks
                    else:
                        has_any_record = True
                elif rec in (83, 76, 80, 87, 67, 74):
                    seen_body = True
                    has_any_record = True
            pos = nl + 1 if nl < n else n

        if eof:
            if has_any_record and block_start < n and (limit is None or len(blocks) < limit):
                blocks.append(bytes(buf[block_start:n]))
            buf.clear()
        elif block_start > 0:
            del buf[:block_start]
        return blocks

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        uppercase: bool = True,
        expand_twins: bool = True,
        limit: int | None = None,
    ) -> Assemblies:
        r"""Parse an in-memory GFA v1.0 / v1.1 buffer into an [`Assemblies`][baclib.seq.assembly.Assemblies] batch."""
        if limit is not None and limit <= 0:
            return Assemblies.empty()
        buf_b = raw if isinstance(raw, (bytes, bytearray)) else bytes(raw)
        if not buf_b.strip():
            return Assemblies.empty()
        if buf_b.find(b"\nH\t") == -1 and limit in (None, 1):
            return cls._parse_single_graph_bytes(buf_b, uppercase=uppercase, expand_twins=expand_twins)

        mut = bytearray(buf_b)
        blocks = cls._split_gfa_blocks_from_buffer(mut, eof=True, limit=limit)
        if not blocks:
            return Assemblies.empty()
        return Assemblies.concat(
            cls._parse_single_graph_bytes(blk, uppercase=uppercase, expand_twins=expand_twins) for blk in blocks
        )

    def _iter_records(self) -> Iterator[Assembly]:
        buf = bytearray()
        while chunk := self._handle.read(self._chunk_size):
            buf.extend(chunk)
            for blk in self._split_gfa_blocks_from_buffer(buf, eof=False):
                parsed = self._parse_single_graph_bytes(blk, uppercase=self._uppercase, expand_twins=self._expand_twins)
                yield parsed[0] if len(parsed) > 0 else Assembly()
        if buf:
            for blk in self._split_gfa_blocks_from_buffer(buf, eof=True):
                parsed = self._parse_single_graph_bytes(blk, uppercase=self._uppercase, expand_twins=self._expand_twins)
                yield parsed[0] if len(parsed) > 0 else Assembly()

    def load(self, limit: int | None = None) -> Assemblies:
        if limit is not None and limit <= 0:
            return Assemblies.empty()
        if limit is None or self._raw_bytes is not None or isinstance(self._handle, BytesIO):
            return self.parse_bytes(
                self._read_all_bytes(),
                uppercase=self._uppercase,
                expand_twins=self._expand_twins,
                limit=limit,
            )
        target = int(limit)
        buf = bytearray()
        blocks: list[bytes] = []
        while len(blocks) < target and (chunk := self._handle.read(self._chunk_size)):
            buf.extend(chunk)
            blocks.extend(self._split_gfa_blocks_from_buffer(buf, eof=False, limit=target - len(blocks)))
        if len(blocks) < target and buf:
            blocks.extend(self._split_gfa_blocks_from_buffer(buf, eof=True, limit=target - len(blocks)))
        if not blocks:
            return Assemblies.empty()
        return Assemblies.concat(
            self._parse_single_graph_bytes(blk, uppercase=self._uppercase, expand_twins=self._expand_twins)
            for blk in blocks
        )


class GfaWriter(_BaseGfaIO, BaseWriter[Assembly, Assemblies]):
    r"""High-performance Rust-accelerated binary GFA v1.0 / v1.1 stream writer and `Assemblies` serializer."""

    __slots__ = ("_version", "_deduplicate_twins", "_write_walks")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        version: bytes = b"1.1",
        deduplicate_twins: bool = True,
        write_walks: bool = False,
    ) -> None:
        super().__init__(handle)
        self._version = bytes(version)
        self._deduplicate_twins = bool(deduplicate_twins)
        self._write_walks = bool(write_walks)

    def _format_scalar_buffer(self, item: Assembly) -> Buffer:
        return NativeIO.gfa_format_graph(
            item, self._version, self._deduplicate_twins, self._write_walks, as_buffer=True
        )

    def _format_scalar(self, item: Assembly) -> bytes:
        out = NativeIO.gfa_format_graph(
            item, self._version, self._deduplicate_twins, self._write_walks, as_buffer=False
        )
        return out if isinstance(out, bytes) else bytes(out)

    def _format_batch_buffer(self, batch: Assemblies) -> Buffer:
        if len(batch) == 0:
            return b""
        if len(batch) == 1:
            return self._format_scalar_buffer(batch[0])
        return self._format_batch(batch)

    def _format_batch(self, batch: Assemblies) -> bytes:
        return b"".join(self._format_scalar(batch[i]) for i in range(len(batch)))
