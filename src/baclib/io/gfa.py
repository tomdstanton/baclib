r"""Graphical Fragment Assembly ([GFA](https://gfa-spec.github.io/GFA-spec/) v1.0/v1.1) streaming readers and writers for `Assemblies`.

GFA v1 is the standard tab-delimited assembly graph format emitted by microbial
[de Bruijn](https://en.wikipedia.org/wiki/De_Bruijn_graph) and overlap-layout-consensus
assemblers to represent unitig sequences, circular plasmids, repeat tangles, and colored
pangenome graphs.

Record & bidirected graph conventions:
    - **`H` (Header)**: Declares GFA version (`VN:Z:1.0` / `VN:Z:1.1`). A subsequent `H` line
      appearing after graph body records delimits concatenated multi-graph streams into
      separate [`Assembly`][baclib.seq.assembly.Assembly] entries inside one
      [`Assemblies`][baclib.seq.assembly.Assemblies] batch.
    - **`S` (Segment)**: Stores unitig/contig identifiers and nucleotide sequences (`*` when
      omitted), alongside optional `LN:i:` (length), `KC:i:` ($k$-mer count), `dp:f:` (read
      depth), and `CL:Z:` (colored de Bruijn graph color-class membership into
      [`CSRMatrix`][baclib.math.sparse.CSRMatrix]).
    - **`L` (Link)**: Encodes bidirected `+/-` overlap edges between segment ends with
      [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) overlaps (for
      example, `0M` for blunt/adjacent unitigs or `31M` for $k$-mer overlaps). When
      `expand_twins=True`, [`GfaReader`][baclib.io.gfa.GfaReader] adds the canonical
      reverse-complement twin edge $(v, \neg s_2) \to (u, \neg s_1)$ for each link
      $(u, s_1) \to (v, s_2)$; [`GfaWriter`][baclib.io.gfa.GfaWriter] deduplicates twin edges
      when `deduplicate_twins=True`.
    - **`P` / `W` (Paths & Walks)**: GFA v1.0 `P` paths and GFA v1.1 `W` walks are loaded into
      [`Walks`][baclib.graph.walks.Walks].

Examples:
    Parse a two-segment bidirected assembly graph with an overlap link and path, then
    round-trip through `GfaWriter`:

    ```python
    from baclib.io.gfa import GfaReader, GfaWriter

    gfa = (
        b"H\tVN:Z:1.0\n"
        b"S\ts1\tACGTACGT\tdp:f:42.5\n"
        b"S\ts2\tTCGATCGA\tdp:f:41.0\n"
        b"L\ts1\t+\ts2\t+\t0M\n"
        b"P\tchr1\ts1+,s2+\t*\n"
    )
    asm = GfaReader.parse_bytes(gfa)
    assert len(asm) == 1 and asm.total_nodes == 2
    assert len(asm.paths) == 1 and asm.paths[0].id == b"chr1"
    rt = GfaReader.parse_bytes(GfaWriter.to_bytes(asm))
    assert rt.total_nodes == 2 and rt.contigs[0].id == b"s1"
    ```
"""

from collections.abc import Buffer, Iterator
from io import BufferedIOBase, RawIOBase
from typing import IO, ClassVar

import numpy as np

from baclib._native.io import NativeIO
from baclib.coloring import ColorSets
from baclib.graph.walks import Walks
from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.seq.align.cigar import Cigars
from baclib.seq.assembly import Assemblies, Assembly
from baclib.seq.models import Seqs
from baclib.types import Types


class _BaseGfaIO:
    """Shared `BioFormat.GFA` format binding for [GFA](https://gfa-spec.github.io/GFA-spec/) readers and writers."""

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.GFA
    __slots__ = ()


class GfaReader(_BaseGfaIO, BaseReader[Assembly, Assemblies]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [GFA](https://gfa-spec.github.io/GFA-spec/) v1.0/v1.1 stream iterator and `Assemblies` batch loader.

    Parses `H`, `S`, `L`, `P`, and `W` records in Rust into
    [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))-backed
    [`Assemblies`][baclib.seq.assembly.Assemblies] batches (or scalar
    [`Assembly`][baclib.seq.assembly.Assembly] graph views), extracting segment metadata
    (`LN:i:`, `KC:i:`, `dp:f:`), colored unitig classes (`CL:Z:`), link
    [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) overlaps, and
    contig paths/walks.

    Concatenated GFA streams separated by new `b"H\t"` headers after body records are
    automatically split into individual graphs within the returned `Assemblies` batch.

    Examples:
        Parse a circular single-contig plasmid graph (s1+ -> s1+) without twin expansion:

        ```python
        from baclib.io.gfa import GfaReader

        gfa = b"H\tVN:Z:1.1\nS\tp1\tATGCGTACGT\nL\tp1\t+\tp1\t+\t0M\n"
        asm = GfaReader.parse_bytes(gfa, expand_twins=False)
        assert asm.total_nodes == 1 and asm.total_edges == 1
        assert asm.contigs[0].seq.tobytes() == b"ATGCGTACGT"
        ```
    """

    __slots__ = ("_uppercase", "_expand_twins")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        uppercase: bool = True,
        expand_twins: bool = True,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful [GFA](https://gfa-spec.github.io/GFA-spec/) stream reader.

        Args:
            handle: Open binary stream yielding uncompressed GFA v1.0/v1.1 bytes.
            uppercase: Normalize `S` segment sequences to uppercase ASCII.
            expand_twins: Insert the canonical reverse-complement twin edge for every `L` link
                so bidirectional traversals see symmetric adjacency.
            chunk_size: Read buffer size in bytes for streaming chunk reads.
        """
        self._uppercase = bool(uppercase)
        self._expand_twins = bool(expand_twins)
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes begin with a valid [GFA](https://gfa-spec.github.io/GFA-spec/) v1 record tag.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when the first non-empty, non-comment line begins with `b"H\t"`, `b"S\t"`,
            `b"L\t"`, `b"P\t"`, `b"W\t"`, `b"C\t"`, or `b"J\t"`.
        """
        for raw_ln in peek.splitlines()[:32]:
            ln = raw_ln.lstrip(b" \r")
            if not ln or ln.startswith(b"#"):
                continue
            return ln.startswith((b"H\t", b"S\t", b"L\t", b"P\t", b"W\t", b"C\t", b"J\t"))
        return False

    @staticmethod
    def _extract_header_name(raw: bytes | bytearray | memoryview) -> bytes | None:
        raw_b = raw if isinstance(raw, (bytes, bytearray)) else bytes(raw)
        for ln in raw_b.splitlines()[:16]:
            s = ln.lstrip(b" \r")
            if not s or s.startswith(b"#"):
                continue
            if not s.startswith(b"H\t"):
                break
            for tag in s.rstrip(b"\r").split(b"\t")[1:]:
                if tag.startswith(b"NM:Z:") and len(tag) > 5:
                    return bytes(tag[5:])
        return None

    @classmethod
    def _parse_single_graph_bytes(
        cls,
        raw: bytes | bytearray | memoryview,
        *,
        uppercase: bool,
        expand_twins: bool,
    ) -> Assemblies:
        u8 = np.frombuffer(raw, dtype=np.uint8)
        hdr_name = cls._extract_header_name(raw)
        if len(u8) == 0:
            return Assemblies.from_parts(Seqs.empty(), names=hdr_name, expand_twins=expand_twins)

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
            _n_color_classes,
            num_colors,
            cids,
            cs_offsets,
            cs_lengths,
            cs_indices,
        ) = NativeIO.gfa_parse_block(u8, bool(uppercase))

        if status == 1:
            raise ValueError("GFA 'L' link references an unknown segment identifier.")
        if status == 2:
            raise ValueError("Malformed CIGAR string encountered in GFA 'L' link.")
        if status == 3:
            raise ValueError("GFA 'P' or 'W' record references an unknown segment or malformed step.")
        if n_v == 0:
            return Assemblies.from_parts(Seqs.empty(), names=hdr_name, expand_twins=expand_twins)

        contigs = Seqs(ids=seg_ids_u8.view(f"|S{max_sid}"), seqs=seqs_u8, offsets=seq_offs, lengths=seq_lens)
        cigars = Cigars(ops=c_ops, offsets=c_offs, lengths=c_lens) if n_l > 0 else Cigars.empty()
        paths = (
            Walks(
                ids=path_ids_u8.view(f"|S{max_pid}"),
                nodes=p_nodes,
                strands=p_strands,
                offsets=p_offs,
                lengths=p_lens,
            )
            if n_pw > 0
            else Walks.empty()
        )
        color_sets = (
            ColorSets(
                colors=cs_indices,
                offsets=cs_offsets,
                lengths=cs_lengths,
                meta=np.array([num_colors], dtype=np.int32),
            )
            if has_colors
            else ColorSets.empty()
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
            color_sets=color_sets,
            names=hdr_name,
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
        r"""Parse an in-memory [GFA](https://gfa-spec.github.io/GFA-spec/) v1.0/v1.1 byte buffer into an `Assemblies` batch.

        Args:
            raw: Uncompressed GFA byte buffer containing one or more graphs (multi-graph
                buffers are split on subsequent `b"H\t"` headers after body records).
            uppercase: Normalize segment sequences to uppercase.
            expand_twins: Expand each `L` link with its reverse-complement twin.
            limit: Maximum number of assembly graphs to parse (`None` parses all graphs).

        Returns:
            Contiguous [`Assemblies`][baclib.seq.assembly.Assemblies] batch.

        Raises:
            ValueError: If an `L` link references an unknown segment identifier, carries a
                malformed [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)
                overlap string, or a `P`/`W` record references an unknown segment or malformed
                walk step.

        Examples:
            Parse two concatenated GFA graphs into a single `Assemblies` batch:

            ```python
            from baclib.io.gfa import GfaReader

            gfa = b"H\tVN:Z:1.0\nS\ta\tACGT\nH\tVN:Z:1.0\nS\tb\tTGCA\n"
            batch = GfaReader.parse_bytes(gfa)
            assert len(batch) == 2 and batch.total_nodes == 2
            ```
        """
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
        r"""Load the [GFA](https://gfa-spec.github.io/GFA-spec/) stream into a contiguous `Assemblies` batch.

        Args:
            limit: Maximum number of assembly graphs to load (`None` loads all graphs).

        Returns:
            Contiguous [`Assemblies`][baclib.seq.assembly.Assemblies] batch.

        Raises:
            ValueError: If any graph block contains unknown segment references or malformed
                link [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations)
                or path records.
        """
        if limit is not None and limit <= 0:
            return Assemblies.empty()
        if limit is None and not self._stream_started:
            return self.parse_bytes(
                self._read_all_bytes(),
                uppercase=self._uppercase,
                expand_twins=self._expand_twins,
            )
        return super().load(limit=limit)


class GfaWriter(_BaseGfaIO, BaseWriter[Assembly, Assemblies]):
    r"""[Rust](https://www.rust-lang.org/)-accelerated [GFA](https://gfa-spec.github.io/GFA-spec/) v1.0/v1.1 stream writer and `Assemblies` serializer.

    Serializes each [`Assembly`][baclib.seq.assembly.Assembly] in an
    [`Assemblies`][baclib.seq.assembly.Assemblies] batch as an `H` header followed by `S`
    segments (with `LN:i:`, `KC:i:`, `dp:f:`, and optional `CL:Z:` color tags), `L` bidirected
    overlap links (deduplicating symmetric reverse-complement twins when `deduplicate_twins=True`),
    and `P` paths (or GFA v1.1 `W` walks when `write_walks=True`).

    Examples:
        Serialize an `Assemblies` graph built from contigs into GFA v1.1 bytes:

        ```python
        from baclib.io.gfa import GfaReader, GfaWriter
        from baclib.seq.assembly import Assemblies
        from baclib.seq.models import Seqs

        asm = Assemblies.from_seqs(Seqs.from_parts([b"u1", b"u2"], [b"ATGCGT", b"GCTAGC"]))
        raw = GfaWriter.to_bytes(asm, version=b"1.1")
        assert raw.startswith(b"H\tVN:Z:1.1\n")
        assert GfaReader.parse_bytes(raw).total_nodes == 2
        ```
    """

    __slots__ = ("_version", "_deduplicate_twins", "_write_walks")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        version: bytes = b"1.1",
        deduplicate_twins: bool = True,
        write_walks: bool = False,
    ) -> None:
        r"""Initialize the stateful [GFA](https://gfa-spec.github.io/GFA-spec/) stream writer.

        Args:
            handle: Open writable binary stream for formatted GFA output.
            version: GFA header version tag written in `H\tVN:Z:<version>`.
            deduplicate_twins: Emit only one canonical `L` record for each symmetric pair of
                reverse-complement twin edges.
            write_walks: Serialize [`Walks`][baclib.graph.walks.Walks] as GFA v1.1 `W` walk
                records instead of GFA v1.0 `P` path records.
        """
        super().__init__(handle)
        self._version = bytes(version)
        self._deduplicate_twins = bool(deduplicate_twins)
        self._write_walks = bool(write_walks)

    def _inject_header_name(self, raw: bytes, name: bytes) -> bytes:
        nl = raw.find(b"\n")
        if nl != -1 and raw.startswith(b"H\t"):
            return raw[:nl] + b"\tNM:Z:" + name + raw[nl:]
        return b"H\tVN:Z:" + self._version + b"\tNM:Z:" + name + b"\n" + raw

    def _format_scalar_buffer(self, item: Assembly) -> Buffer:
        if item.name:
            return self._format_scalar(item)
        return NativeIO.gfa_format_graph(
            item, self._version, self._deduplicate_twins, self._write_walks, as_buffer=True
        )

    def _format_scalar(self, item: Assembly) -> bytes:
        out = NativeIO.gfa_format_graph(
            item, self._version, self._deduplicate_twins, self._write_walks, as_buffer=False
        )
        raw = out if isinstance(out, bytes) else bytes(out)
        return self._inject_header_name(raw, item.name) if item.name else raw

    def _format_batch_buffer(self, batch: Assemblies) -> Buffer:
        if len(batch) == 0:
            return b""
        if len(batch) == 1:
            return self._format_scalar_buffer(batch[0])
        return self._format_batch(batch)

    def _format_batch(self, batch: Assemblies) -> bytes:
        return b"".join(self._format_scalar(batch[i]) for i in range(len(batch)))
