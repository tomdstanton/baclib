r"""[Newick](https://en.wikipedia.org/wiki/Newick_format) phylogenetic tree (`.nwk`, `.newick`) streaming readers and writers for `PhyloTrees`.

Newick is the standard parenthetical grammar `(A:0.1,B:0.2)95:0.05;` for representing
bacterial core-genome phylogenies, cgMLST dendrograms, and bootstrap replicate forests.
Both [`NewickReader`][baclib.io.newick.NewickReader] and
[`NewickWriter`][baclib.io.newick.NewickWriter] use strictly iterative traversals (avoiding
Python recursion limits on deep thousand-tip microbial trees) backed by
[CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))-native
[`PhyloTrees`][baclib.phylo.models.PhyloTrees].

Encoding & round-trip conventions:
    - **1-based taxon identifiers**: Leaf (and named internal) labels map to 1-based
      `taxon_id = index + 1` into the `taxa` byte array returned by
      [`NewickReader.parse_with_taxa`][baclib.io.newick.NewickReader.parse_with_taxa];
      `taxon_id == 0` denotes an unlabeled internal node.
    - **Branch lengths**: Colon-delimited edge lengths (`:0.05`) are stored on
      [`PhyloEdge`][baclib.phylo.models.PhyloEdge] in
      [IEEE 754](https://en.wikipedia.org/wiki/Half-precision_floating-point_format) half
      precision (preserving ~3-4 significant digits across round-trips), and the root incoming
      branch length is normalized to 0.0.
    - **Bootstrap support**: Numeric labels on internal nodes not matching an explicit taxon
      name are parsed as support values stored in `PhyloNode.SUPPORT` (0 to 100); fractional
      values containing a decimal point in $[0.0, 1.0]$ (for example, 0.88) are rescaled by
      $\times 100$ (88). Unannotated nodes carry `PhyloNode.UNANNOTATED_SUPPORT`.
    - **Quoting & comments**: Single-quoted labels (`'AB307-0294'` with `''` escaping)
      preserve spaces and Newick punctuation, and nested `[...]` / `[&&NHX:...]` comments
      outside quotes are stripped cleanly before parsing.

Examples:
    Parse a tree with quoted labels, an NHX comment, and mixed integer/fractional bootstrap
    supports, then verify patristic-distance round-trip fidelity:

    ```python
    import numpy as np
    from baclib.io.newick import NewickReader, NewickWriter

    nwk = b"((Z2491:0.12,'AB307-0294':0.18)[&&NHX:S=cladeA]95:0.25,(B5055:0.05,K12:0.07)0.88:0.15);\n"
    trees, taxa = NewickReader.parse_with_taxa(nwk)
    assert len(trees) == 1
    assert taxa.tolist() == [b"Z2491", b"AB307-0294", b"B5055", b"K12"]
    assert {95, 88}.issubset(set(trees.supports.tolist()))

    out = NewickWriter.to_bytes(trees, taxa=taxa)
    rt_trees, _ = NewickReader.parse_with_taxa(out, taxa=taxa)
    np.testing.assert_allclose(
        rt_trees.patristic_distances(tips_only=True),
        trees.patristic_distances(tips_only=True),
        atol=1e-2,
    )
    ```
"""

from collections.abc import Buffer, Iterator, Sequence
from io import BufferedIOBase, RawIOBase
from typing import IO, ClassVar

import numpy as np

from baclib.io.base import BaseReader, BaseWriter, BioFormat
from baclib.phylo.models import PhyloEdge, PhyloNode, PhyloTree, PhyloTrees
from baclib.types import Types


class _BaseNewick:
    r"""Shared [Newick](https://en.wikipedia.org/wiki/Newick_format) lexical constants, comment stripper, and quote escaping utilities.

    Attributes:
        DELIMS: Byte values acting as unquoted Newick token delimiters.
        NEEDS_QUOTE: Byte values requiring single-quote wrapping on serialization.
    """

    _FORMAT: ClassVar[BioFormat | None] = BioFormat.NEWICK
    DELIMS: ClassVar[frozenset[int]] = frozenset(b"(),:;[] \t\r\n")
    NEEDS_QUOTE: ClassVar[frozenset[int]] = frozenset(b"(),:;[]' \t\r\n")

    __slots__ = ()

    @classmethod
    def _strip_comments_and_split(cls, raw: bytes) -> list[bytes]:
        r"""Strip `[...]` and `[&&NHX:...]` [Newick](https://en.wikipedia.org/wiki/Newick_format) comments outside single-quoted labels and split `;`-delimited trees."""
        trees: list[bytes] = []
        cur = bytearray()
        in_quote = False
        bracket_depth = 0
        i = 0
        n = len(raw)
        while i < n:
            b = raw[i]
            if in_quote:
                cur.append(b)
                if b == 39:  # "'"
                    if i + 1 < n and raw[i + 1] == 39:
                        cur.append(39)
                        i += 2
                        continue
                    in_quote = False
                i += 1
                continue

            if bracket_depth > 0:
                if b == 91:  # '['
                    bracket_depth += 1
                elif b == 93:  # ']'
                    bracket_depth -= 1
                i += 1
                continue

            if b == 91:  # '['
                bracket_depth = 1
                i += 1
                continue
            if b == 39:  # "'"
                in_quote = True
                cur.append(b)
                i += 1
                continue
            if b == 59:  # ';'
                if stmt := bytes(cur).strip():
                    trees.append(stmt)
                cur.clear()
                i += 1
                continue
            cur.append(b)
            i += 1
        if bytes(cur).strip():
            raise ValueError("Unterminated Newick tree record (missing trailing ';').")
        return trees

    @classmethod
    def _format_label(cls, raw: bytes) -> bytes:
        if not raw:
            return b""
        if any(b in cls.NEEDS_QUOTE for b in raw):
            return b"'" + raw.replace(b"'", b"''") + b"'"
        return raw


class NewickReader(_BaseNewick, BaseReader[PhyloTree, PhyloTrees]):
    r"""Iterative [Newick](https://en.wikipedia.org/wiki/Newick_format) parser producing [CSR](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))-native `PhyloTrees` batches.

    Parses one or more `;`-delimited Newick trees without recursion, stripping `[...]` and
    `[&&NHX:...]` comments outside single-quoted labels, decoding branch lengths into
    [`PhyloEdge`][baclib.phylo.models.PhyloEdge], and extracting integer (0 to 100) or
    fractional (0.0 to 1.0) internal-node bootstrap supports into
    [`PhyloNode`][baclib.phylo.models.PhyloNode].

    Pass a fixed `taxa` sequence to enforce a shared 1-based taxon table across trees, or
    omit `taxa` and call [`parse_with_taxa`][baclib.io.newick.NewickReader.parse_with_taxa] to
    auto-discover labels in first-seen order.

    Examples:
        Parse multiple `;`-delimited trees sharing a common discovered taxon vocabulary:

        ```python
        from baclib.io.newick import NewickReader

        forest = b"(Z2491:0.1,B5055:0.2);\n(B5055:0.15,Z2491:0.25);\n"
        trees, taxa = NewickReader.parse_with_taxa(forest)
        assert len(trees) == 2
        assert taxa.tolist() == [b"Z2491", b"B5055"]
        ```
    """

    __slots__ = ("_taxa",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        taxa: Sequence[bytes | str] | Types.BytesArray | None = None,
        chunk_size: int = 4 * 1024 * 1024,
    ) -> None:
        r"""Initialize the stateful [Newick](https://en.wikipedia.org/wiki/Newick_format) stream reader.

        Args:
            handle: Open binary stream yielding uncompressed Newick bytes.
            taxa: Fixed taxon label table (`taxon_id = index + 1`). When provided, any
                unrecognized leaf/internal taxon label raises `KeyError`; when `None`, labels
                are registered dynamically in first-seen order.
            chunk_size: Read buffer size in bytes for streaming chunk reads.
        """
        self._taxa = taxa
        super().__init__(handle, chunk_size=chunk_size)

    @classmethod
    def sniff(cls, peek: bytes) -> bool:
        r"""Check whether leading uncompressed bytes match [Newick](https://en.wikipedia.org/wiki/Newick_format) parenthetical syntax.

        Args:
            peek: Leading uncompressed byte slice sampled from the input stream.

        Returns:
            `True` when `peek` (after optional whitespace and leading `[...]` comments) starts
            with `(` and maintains balanced parentheses up to a terminating `;` (or stays
            balanced across an 8 KiB prefix for very large trees).
        """
        s = peek.lstrip(b" \t\r\n")
        while s.startswith(b"["):
            end_c = s.find(b"]")
            if end_c < 0:
                return False
            s = s[end_c + 1 :].lstrip(b" \t\r\n")
        if not s.startswith(b"("):
            return False
        depth = 0
        in_quote = False
        in_comment = 0
        saw_close = False
        for b in s[:8192]:
            if in_quote:
                if b == 39:
                    in_quote = False
                continue
            if in_comment > 0:
                if b == 91:
                    in_comment += 1
                elif b == 93:
                    in_comment -= 1
                continue
            if b == 39:
                in_quote = True
            elif b == 91:
                in_comment = 1
            elif b == 40:  # '('
                depth += 1
            elif b == 41:  # ')'
                depth -= 1
                if depth < 0:
                    return False
                if depth == 0:
                    saw_close = True
            elif b == 59:  # ';'
                return saw_close and depth == 0
        return len(s) >= 8192 and depth > 0

    @classmethod
    def _read_token(cls, buf: bytes, pos: int) -> tuple[bytes, int]:
        n = len(buf)
        while pos < n and buf[pos] in (9, 10, 13, 32):
            pos += 1
        if pos >= n:
            return b"", pos
        if buf[pos] == 39:  # single-quoted label
            pos += 1
            out = bytearray()
            while pos < n:
                b = buf[pos]
                if b == 39:
                    if pos + 1 < n and buf[pos + 1] == 39:
                        out.append(39)
                        pos += 2
                        continue
                    pos += 1
                    break
                out.append(b)
                pos += 1
            return bytes(out), pos
        start = pos
        delims = cls.DELIMS
        while pos < n and buf[pos] not in delims:
            pos += 1
        return buf[start:pos], pos

    @staticmethod
    def _parse_support_or_taxon(
        label: bytes,
        is_internal: bool,
        taxon_map: dict[bytes, int],
        taxon_list: list[bytes],
        fixed_taxa: bool,
    ) -> tuple[int, int]:
        if not label:
            return 0, PhyloNode.UNANNOTATED_SUPPORT
        if is_internal and label not in taxon_map:
            try:
                val = float(label)
                if b"." in label and 0.0 <= val <= 1.0:
                    return 0, min(100, max(0, int(round(val * 100.0))))
                if 0.0 <= val <= 100.0:
                    return 0, min(100, max(0, int(round(val))))
            except ValueError:
                pass
        tid_opt = taxon_map.get(label)
        if tid_opt is not None:
            return tid_opt, PhyloNode.UNANNOTATED_SUPPORT
        if fixed_taxa:
            raise KeyError(f"Taxon label {label!r} not found in provided taxa table.")
        taxon_list.append(label)
        tid = len(taxon_list)
        taxon_map[label] = tid
        return tid, PhyloNode.UNANNOTATED_SUPPORT

    @classmethod
    def _parse_single_stmt(
        cls,
        stmt: bytes,
        taxon_map: dict[bytes, int],
        taxon_list: list[bytes],
        fixed_taxa: bool,
    ) -> PhyloTrees:
        n = len(stmt)
        pos = 0
        parents: list[int] = [-1]
        is_internal: list[bool] = [False]
        taxon_ids: list[int] = [0]
        supports: list[int] = [PhyloNode.UNANNOTATED_SUPPORT]
        branch_lengths: list[float] = [0.0]

        stack: list[int] = []
        cur = 0
        expect_node = True

        while pos < n:
            while pos < n and stmt[pos] in (9, 10, 13, 32):
                pos += 1
            if pos >= n:
                break
            ch = stmt[pos]
            if ch == 40:  # '('
                if not expect_node:
                    raise ValueError(f"Unexpected '(' at byte {pos} in Newick string.")
                is_internal[cur] = True
                stack.append(cur)
                child = len(parents)
                parents.append(cur)
                is_internal.append(False)
                taxon_ids.append(0)
                supports.append(PhyloNode.UNANNOTATED_SUPPORT)
                branch_lengths.append(0.0)
                cur = child
                pos += 1
                expect_node = True
            elif ch == 44:  # ','
                if not stack:
                    raise ValueError(f"Unexpected ',' outside clade at byte {pos} in Newick string.")
                parent = stack[-1]
                sibling = len(parents)
                parents.append(parent)
                is_internal.append(False)
                taxon_ids.append(0)
                supports.append(PhyloNode.UNANNOTATED_SUPPORT)
                branch_lengths.append(0.0)
                cur = sibling
                pos += 1
                expect_node = True
            elif ch == 41:  # ')'
                if not stack:
                    raise ValueError(f"Unbalanced ')' at byte {pos} in Newick string.")
                cur = stack.pop()
                pos += 1
                expect_node = False
                while pos < n and stmt[pos] in (9, 10, 13, 32):
                    pos += 1
                if pos < n and stmt[pos] not in (40, 41, 44, 58):
                    lbl, pos = cls._read_token(stmt, pos)
                    tid, sup = cls._parse_support_or_taxon(lbl, True, taxon_map, taxon_list, fixed_taxa)
                    taxon_ids[cur] = tid
                    supports[cur] = sup
                while pos < n and stmt[pos] in (9, 10, 13, 32):
                    pos += 1
                if pos < n and stmt[pos] == 58:
                    pos += 1
                    bl_tok, pos = cls._read_token(stmt, pos)
                    branch_lengths[cur] = float(bl_tok) if bl_tok else 0.0
            elif ch == 58:  # ':' on unnamed leaf/root
                expect_node = False
                pos += 1
                bl_tok, pos = cls._read_token(stmt, pos)
                branch_lengths[cur] = float(bl_tok) if bl_tok else 0.0
            else:
                if not expect_node:
                    raise ValueError(f"Unexpected token at byte {pos} in Newick string.")
                expect_node = False
                lbl, pos = cls._read_token(stmt, pos)
                tid, sup = cls._parse_support_or_taxon(lbl, False, taxon_map, taxon_list, fixed_taxa)
                taxon_ids[cur] = tid
                supports[cur] = sup
                while pos < n and stmt[pos] in (9, 10, 13, 32):
                    pos += 1
                if pos < n and stmt[pos] == 58:
                    pos += 1
                    bl_tok, pos = cls._read_token(stmt, pos)
                    branch_lengths[cur] = float(bl_tok) if bl_tok else 0.0

        if stack:
            raise ValueError("Unbalanced '(' in Newick string.")
        branch_lengths[0] = 0.0
        return PhyloTrees.from_parents(
            parents,
            taxon_ids=taxon_ids,
            supports=supports,
            branch_lengths=branch_lengths,
        )

    @classmethod
    def parse_with_taxa(
        cls,
        raw: Buffer,
        *,
        taxa: Sequence[bytes | str] | Types.BytesArray | None = None,
        limit: int | None = None,
    ) -> tuple[PhyloTrees, Types.BytesArray]:
        r"""Parse [Newick](https://en.wikipedia.org/wiki/Newick_format) bytes into a `(PhyloTrees, taxa_labels)` pair.

        Strips `[...]` comments, splits `;`-terminated tree statements, and encodes each tree
        iteratively into [`PhyloTrees`][baclib.phylo.models.PhyloTrees] with 1-based taxon IDs
        (`taxon_id = index + 1` into `taxa_labels`).

        Args:
            raw: Uncompressed Newick byte buffer containing one or more `;`-terminated trees.
            taxa: Fixed sequence of taxon labels (`None` discovers labels dynamically across
                all parsed trees).
            limit: Maximum number of trees to parse (`None` parses all trees).

        Returns:
            Tuple of the parsed [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch and the
            1D byte array of taxon labels indexed by `taxon_id - 1`.

        Raises:
            ValueError: If a tree statement is missing its trailing `;` or has unbalanced
                parentheses or unexpected tokens.
            KeyError: If `taxa` is explicitly supplied and a tree contains an unlisted taxon
                label.

        Examples:
            Parse a single tree with bootstrap support and retrieve its taxon table:

            ```python
            from baclib.io.newick import NewickReader

            trees, taxa = NewickReader.parse_with_taxa(b"(dnaA:0.05,recA:0.12)98;\n")
            assert len(trees) == 1
            assert taxa.tolist() == [b"dnaA", b"recA"]
            assert 98 in trees.supports.tolist()
            ```
        """
        empty_t = np.empty(0, dtype="|S1")
        if limit is not None and limit <= 0:
            return PhyloTrees.empty(), empty_t
        raw_b = bytes(raw)
        if not raw_b.strip():
            return PhyloTrees.empty(), empty_t

        taxon_list: list[bytes] = []
        taxon_map: dict[bytes, int] = {}
        fixed_taxa = taxa is not None
        if taxa is not None:
            seq_items = taxa.ravel().tolist() if isinstance(taxa, np.ndarray) else taxa
            for idx, item in enumerate(seq_items):
                tb = cls._norm_bytes(item)
                taxon_list.append(tb)
                if tb not in taxon_map:
                    taxon_map[tb] = idx + 1

        stmts = cls._strip_comments_and_split(raw_b)
        if limit is not None:
            stmts = stmts[: int(limit)]
        if not stmts:
            out_taxa = np.array(taxon_list, dtype="S") if taxon_list else empty_t
            return PhyloTrees.empty(), out_taxa

        trees = [cls._parse_single_stmt(stmt, taxon_map, taxon_list, fixed_taxa) for stmt in stmts]
        batch = trees[0] if len(trees) == 1 else PhyloTrees.concat(trees)
        out_taxa = np.array(taxon_list, dtype="S") if taxon_list else empty_t
        return batch, out_taxa

    @classmethod
    def parse_bytes(
        cls,
        raw: Buffer,
        *,
        taxa: Sequence[bytes | str] | Types.BytesArray | None = None,
        limit: int | None = None,
    ) -> PhyloTrees:
        r"""Parse an in-memory [Newick](https://en.wikipedia.org/wiki/Newick_format) byte buffer into a `PhyloTrees` batch.

        Args:
            raw: Uncompressed Newick byte buffer.
            taxa: Fixed taxon label table (`taxon_id = index + 1`).
            limit: Maximum number of trees to parse (`None` parses all trees).

        Returns:
            Contiguous [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch.

        Raises:
            ValueError: If the Newick syntax is malformed or missing a trailing `;`.
            KeyError: If `taxa` is supplied and an unknown taxon label is encountered.

        Examples:
            Parse the first tree from a two-tree Newick buffer with a fixed taxon list:

            ```python
            from baclib.io.newick import NewickReader

            buf = b"(A:0.1,B:0.2);\n(B:0.3,A:0.4);\n"
            batch = NewickReader.parse_bytes(buf, taxa=[b"A", b"B"], limit=1)
            assert len(batch) == 1
            ```
        """
        return cls.parse_with_taxa(raw, taxa=taxa, limit=limit)[0]

    def _iter_records(self) -> Iterator[PhyloTree]:
        yield from self.parse_bytes(self._read_all_bytes(), taxa=self._taxa)

    def load(self, limit: int | None = None) -> PhyloTrees:
        r"""Load the [Newick](https://en.wikipedia.org/wiki/Newick_format) stream into a `PhyloTrees` batch.

        Args:
            limit: Maximum number of trees to load (`None` loads all trees).

        Returns:
            Contiguous [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch.
        """
        if limit is not None and limit <= 0:
            return PhyloTrees.empty()
        if limit is None and not self._stream_started:
            return self.parse_bytes(self._read_all_bytes(), taxa=self._taxa)
        return super().load(limit=limit)


class NewickWriter(_BaseNewick, BaseWriter[PhyloTree, PhyloTrees]):
    r"""Iterative post-order serializer for `PhyloTrees` into [Newick](https://en.wikipedia.org/wiki/Newick_format) format.

    Traverses each rooted tree in [`PhyloTrees`][baclib.phylo.models.PhyloTrees] iteratively
    (safe for arbitrarily deep phylogenies), maps 1-based `taxon_id` values via `taxa`
    (falling back to `t{taxon_id}` when `taxa` is omitted), automatically wraps labels
    containing whitespace or Newick punctuation in single quotes (doubling internal `'`), and
    optionally emits internal bootstrap supports and colon-prefixed branch lengths.

    Examples:
        Serialize a parsed `PhyloTrees` batch without branch lengths and with quoted labels:

        ```python
        from baclib.io.newick import NewickReader, NewickWriter

        trees, taxa = NewickReader.parse_with_taxa(b"('strain 1':0.1,strain_2:0.2)90;\n")
        topology = NewickWriter.to_bytes(trees, taxa=taxa, include_branch_lengths=False)
        assert topology == b"('strain 1',strain_2)90;\n"
        ```
    """

    __slots__ = ("_taxa", "_include_branch_lengths", "_include_support", "_precision")

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        taxa: Sequence[bytes | str] | Types.BytesArray | None = None,
        *,
        include_branch_lengths: bool = True,
        include_support: bool = True,
        precision: int = 5,
    ) -> None:
        r"""Initialize the stateful [Newick](https://en.wikipedia.org/wiki/Newick_format) stream writer.

        Args:
            handle: Open writable binary stream for formatted Newick output.
            taxa: Sequence of taxon labels indexed by `taxon_id - 1` (falls back to
                `t{taxon_id}` when omitted or out of range).
            include_branch_lengths: Emit `:length` suffixes on non-root edges.
            include_support: Emit integer bootstrap support labels (0 to 100) on unnamed
                internal nodes whose support is annotated.
            precision: Number of significant digits used to format branch lengths (at least 1).
        """
        super().__init__(handle)
        self._taxa: list[bytes] | None = (
            [self._norm_bytes(t) for t in (taxa.ravel().tolist() if isinstance(taxa, np.ndarray) else taxa)]
            if taxa is not None
            else None
        )
        self._include_branch_lengths = bool(include_branch_lengths)
        self._include_support = bool(include_support)
        self._precision = max(1, int(precision))

    def _node_label(self, nt_word: int, is_internal: bool) -> bytes:
        tid = PhyloNode.TAXON_ID.extract(nt_word)
        if tid > 0:
            if self._taxa is not None and (tid - 1) < len(self._taxa):
                return self._format_label(self._taxa[tid - 1])
            return b"t%d" % tid
        if is_internal and self._include_support:
            sup = PhyloNode.SUPPORT.extract(nt_word)
            if sup < PhyloNode.UNANNOTATED_SUPPORT:
                return b"%d" % sup
        return b""

    def _format_single_tree(self, batch: PhyloTrees, tree_idx: int) -> bytes:
        n_s, n_e = int(batch.node_offsets[tree_idx]), int(batch.node_offsets[tree_idx + 1])
        n_v = n_e - n_s
        if n_v == 0:
            return b"();\n"

        nt = batch.node_types[n_s:n_e]
        indptr = batch.edge_indptr[n_s : n_e + 1]
        base_e = int(indptr[0])
        targets = batch.edge_targets[base_e : int(indptr[-1])] - np.uint32(n_s)
        etypes = batch.edge_types[base_e : int(indptr[-1])]

        roots = np.flatnonzero(PhyloNode.IS_ROOT.extract_array(nt) != 0)
        root = int(roots[0]) if len(roots) > 0 else 0

        children: list[list[tuple[int, float]]] = [[] for _ in range(n_v)]
        visited = bytearray(n_v)
        bfs = [root]
        visited[root] = 1
        head = 0
        while head < len(bfs):
            u = bfs[head]
            head += 1
            es = int(indptr[u]) - base_e
            ee = int(indptr[u + 1]) - base_e
            for ei in range(es, ee):
                v = int(targets[ei])
                if not visited[v]:
                    visited[v] = 1
                    bl = PhyloEdge._decode_branch_length(PhyloEdge.BRANCH_LENGTH_F16.extract(int(etypes[ei])))
                    children[u].append((v, bl))
                    bfs.append(v)

        sub_strs: list[bytes] = [b""] * n_v
        fmt_spec = f"{{:.{self._precision}g}}"
        # Iterative post-order traversal
        order: list[tuple[int, float, bool]] = [(root, 0.0, False)]
        while order:
            u, in_bl, done = order.pop()
            ch_u = children[u]
            if ch_u and not done:
                order.append((u, in_bl, True))
                for v, bl_v in reversed(ch_u):
                    order.append((v, bl_v, False))
                continue

            is_int = len(ch_u) > 0
            lbl = self._node_label(int(nt[u]), is_int)
            core = (b"(" + b",".join(sub_strs[v] for v, _ in ch_u) + b")" + lbl) if is_int else (lbl or (b"n%d" % u))
            if u != root and self._include_branch_lengths:
                bl_b = fmt_spec.format(in_bl).encode("ascii")
                sub_strs[u] = core + b":" + bl_b
            else:
                sub_strs[u] = core

        return sub_strs[root] + b";\n"

    def _format_batch(self, batch: PhyloTrees) -> bytes:
        n_g = len(batch)
        if n_g == 0:
            return b""
        return b"".join(self._format_single_tree(batch, g) for g in range(n_g))

    def _format_scalar(self, item: PhyloTree) -> bytes:
        return self._format_batch(item.to_batch())
