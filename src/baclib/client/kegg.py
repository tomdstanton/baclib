r"""[KEGG](https://www.genome.jp/kegg/) REST API client, flatfile/TSV models, and pathway graph hydration.

Queries the public KEGG REST API for KEGG Orthology (KO, for example K02847), metabolic
reactions (R00200), compounds (C00031), pathways (map00010), modules (M00001), organism lists
(enriched with BRITE br:br08601), gene [FASTA](https://en.wikipedia.org/wiki/FASTA_format)
sequences, cross-database ID conversions, links, and KGML/Module metabolic graph construction
directly into CSR [`Pathways`][baclib.graph.pathway.Pathways].

No API key is required for academic REST access. [`KeggClient`][baclib.client.kegg.KeggClient]
enforces KEGG's documented batch limits (at most 10 entries per get request and 100 per list,
conv, or link request) with automatic retries on HTTP 403, 429, and 5xx errors.

Examples:
    Parse KEGG 2-column TSV and flatfile payloads offline:

    ```python
    from baclib.client.kegg import KeggEntries, KeggPairs

    pairs = KeggPairs.from_tsv_bytes(b"ko:K02847\tpath:map00540\nko:K00844\tpath:map00010\n")
    assert len(pairs) == 2
    assert pairs[0].source == b"ko:K02847"
    assert pairs[0].target == b"path:map00540"

    flat = (
        b"ENTRY       K02847                      KO\n"
        b"NAME        waaL, rfaL\n"
        b"DEFINITION  O-antigen ligase\n"
        b"///\n"
    )
    entries = KeggEntries.from_flatfile_bytes(flat)
    assert entries[0].entry_id == b"K02847"
    assert entries[0].names == b"waaL;rfaL"
    ```

    Query KEGG orthology definitions, links, and metabolic pathway graphs over the network:

    <!-- live-network -->
    ```python
    import numpy as np
    from baclib.client.kegg import KeggClient

    with KeggClient() as client:
        entries = client.fetch_entries(np.array([b"K02847"], dtype="S"))
        links = client.link(b"pathway", np.array([b"ko:K02847"], dtype="S"))
        pathways = client.fetch_pathways(np.array([b"M00001"], dtype="S"), include_cofactors=False)
        assert len(entries) == 1
        assert len(links) >= 0
        assert len(pathways) == 1
    ```
"""

import re
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib.arrow import Arrow
from baclib.client.base import Client
from baclib.graph.pathway import (
    MetaboliteKind,
    MetaboliteNode,
    MetaboliteRole,
    Pathways,
    ReactionCatalog,
    ReactionEdge,
    TransitionRole,
)
from baclib.hashing import BytesIndex, KeyedBase
from baclib.io.fasta import FastaReader
from baclib.io.tabular import TabularReader, TabularSpec
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


# 1. Two-Column TSV Records (list / find / conv / link) ----------------------------------------------------------------
class KeggPair(View["KeggPairs"]):
    """Row view for a 2-column tab-delimited [KEGG](https://www.genome.jp/kegg/) TSV pair.

    Attributes:
        source: First tab-delimited column (identifier or source key).
        target: Second tab-delimited column (description, target ID, or `b""`).
    """

    __slots__ = ()
    _batch: KeggPairs

    source = Column("sources", bytes)
    target = Column("targets", bytes)

    def __init__(self, source: bytes, target: bytes) -> None:
        self._bind_row(sources=source, targets=target)


class KeggPairs(Batch[KeggPair]):
    """Columnar batch of 2-column [KEGG](https://www.genome.jp/kegg/) TSV pairs.

    Returned by [`KeggClient.list_database`][baclib.client.kegg.KeggClient.list_database],
    [`KeggClient.list_entries`][baclib.client.kegg.KeggClient.list_entries],
    [`KeggClient.find`][baclib.client.kegg.KeggClient.find],
    [`KeggClient.conv_database`][baclib.client.kegg.KeggClient.conv_database],
    [`KeggClient.conv`][baclib.client.kegg.KeggClient.conv],
    [`KeggClient.link_database`][baclib.client.kegg.KeggClient.link_database], and
    [`KeggClient.link`][baclib.client.kegg.KeggClient.link].

    Attributes:
        sources: Left-column tokens.
        targets: Right-column tokens or descriptions.
    """

    sources: Types.BytesArray
    targets: Types.BytesArray

    @classmethod
    def from_tsv_bytes(cls, payloads: bytes | Iterable[bytes]) -> Self:
        """Parse one or more 2-column tab-delimited [KEGG](https://www.genome.jp/kegg/) TSV buffers in Rust into `KeggPairs`.

        Args:
            payloads: Single TSV byte buffer or iterable of TSV byte chunks.

        Returns:
            [`KeggPairs`][baclib.client.kegg.KeggPairs] batch (empty when no non-blank rows are
            present).
        """
        raw = payloads if isinstance(payloads, bytes) else b"\n".join(c for c in payloads if c)
        if not raw:
            return cls.empty()
        n_rows, _, (srcs, dsts) = TabularReader.parse_columns(
            raw,
            (TabularSpec.col(0, bytes), TabularSpec.col(1, bytes, optional=True)),
            comment_prefixes=(),
        )
        if n_rows == 0:
            return cls.empty()
        if bool(np.any(empty := srcs == b"")):
            keep = ~empty
            if not bool(np.any(keep)):
                return cls.empty()
            srcs, dsts = srcs[keep], dsts[keep]
        return cls(sources=srcs, targets=dsts)


# 2. Organism Records (/list/genome + /get/br:br08601) -----------------------------------------------------------------
class KeggOrganism(View["KeggOrganisms"]):
    """Row view for a [KEGG](https://www.genome.jp/kegg/) organism entry in [`KeggOrganisms`][baclib.client.kegg.KeggOrganisms].

    Attributes:
        t_number: KEGG genome T-number identifier (for example T00007).
        org_code: 3- or 4-letter KEGG organism code (for example eco).
        species_name: Organism or strain display name.
        phylogeny: Semicolon-delimited taxonomic lineage from BRITE br:br08601, or `b""`.
    """

    __slots__ = ()
    _batch: KeggOrganisms

    t_number = Column("t_numbers", bytes)
    org_code = Column("org_codes", bytes)
    species_name = Column("species_names", bytes)
    phylogeny = Column("phylogenies", bytes)

    def __init__(
        self,
        t_number: bytes,
        org_code: bytes,
        species_name: bytes,
        phylogeny: bytes = b"",
    ) -> None:
        self._bind_row(t_numbers=t_number, org_codes=org_code, species_names=species_name, phylogenies=phylogeny)


class KeggOrganisms(Batch[KeggOrganism], KeyedBase):
    """Columnar batch of [KEGG](https://www.genome.jp/kegg/) organism records.

    Attributes:
        t_numbers: KEGG T-numbers.
        org_codes: KEGG organism codes (for example eco or bsu).
        species_names: Organism names.
        phylogenies: Semicolon-delimited taxonomic hierarchies.
    """

    _key_field: ClassVar[str] = "org_codes"
    t_numbers: Types.BytesArray
    org_codes: Types.BytesArray
    species_names: Types.BytesArray
    phylogenies: Types.BytesArray

    @staticmethod
    def _parse_brite_phylogenies(brite_raw: bytes) -> dict[bytes, bytes]:
        """Parse [KEGG](https://www.genome.jp/kegg/) BRITE br:br08601 hierarchy bytes into an organism-code-to-phylogeny map."""
        if not brite_raw:
            return {}
        levels: list[bytes] = [b"", b"", b"", b""]
        phylo_map: dict[bytes, bytes] = {}
        for line in brite_raw.splitlines():
            if not line:
                continue
            head = line[0]
            if 65 <= head <= 68:
                depth = head - 65
                label = line[1:].strip()
                if label.endswith(b")") and (lparen := label.rfind(b" (")) > 0 and label[lparen + 2 : -1].isdigit():
                    label = label[:lparen].rstrip()
                levels[depth] = label
                for k in range(depth + 1, 4):
                    levels[k] = b""
            elif head == 69 and (body := line[1:].strip()):
                if org_code := body.split(None, 1)[0].strip():
                    phylo_map[org_code] = b";".join(lvl for lvl in levels if lvl)
        return phylo_map

    @staticmethod
    def _strip_gn_prefix(col: Types.BytesArray) -> Types.BytesArray:
        """Strip a leading `b'gn:'` prefix from a 1D `BytesArray` vectorially."""
        n = len(col)
        if n == 0 or int(col.dtype.itemsize) < 3:
            return col
        offs, lens, tape = Arrow.unpack_fixed_bytes(col, strip=True)
        if len(tape) < 3:
            return col
        max_i = len(tape) - 1
        has_gn = (
            (lens >= 3)
            & (tape[np.minimum(offs, max_i)] == ord("g"))
            & (tape[np.minimum(offs + 1, max_i)] == ord("n"))
            & (tape[np.minimum(offs + 2, max_i)] == ord(":"))
        )
        if not bool(np.any(has_gn)):
            return col
        shift = has_gn.astype(np.int32) * 3
        return Arrow.pack_bytes(offs + shift, lens - shift, tape)

    @staticmethod
    def _split_genome_col1(
        col1: Types.BytesArray,
        fallback_codes: Types.BytesArray,
    ) -> tuple[Types.BytesArray, Types.BytesArray]:
        """Split 2-column `/list/genome` descriptions (`eco, K-12; Name`) into `(org_codes, species_names)` vectorially."""
        n = len(col1)
        w = int(col1.dtype.itemsize)
        if n == 0 or w == 0:
            return fallback_codes, col1
        mat = np.ascontiguousarray(col1).view(np.uint8).reshape(n, w)
        flat = mat.ravel()
        row_base = (np.arange(n, dtype=np.int32) * w).astype(np.int32, copy=False)
        cols = np.arange(w, dtype=np.int32)

        non_nul = mat != 0
        has_any = np.any(non_nul, axis=1)
        row_lens = np.where(has_any, w - np.argmax(non_nul[:, ::-1], axis=1), 0).astype(np.int32, copy=False)

        is_semi = mat == ord(";")
        has_semi = np.any(is_semi, axis=1)
        semi_pos = np.argmax(is_semi, axis=1).astype(np.int32, copy=False)

        is_comma = (mat == ord(",")) & (cols[None, :] < semi_pos[:, None])
        has_comma = np.any(is_comma, axis=1)
        code_end = np.where(has_comma, np.argmax(is_comma, axis=1), semi_pos).astype(np.int32, copy=False)

        raw_codes = Arrow.pack_bytes(row_base, np.where(has_semi, code_end, 0).astype(np.int32, copy=False), flat)
        c_offs, c_lens, c_tape = Arrow.unpack_fixed_bytes(raw_codes, strip=True)
        parsed_codes = Arrow.pack_bytes(c_offs, c_lens, c_tape)
        codes = np.where(has_semi, parsed_codes, fallback_codes)

        sp_start = np.where(has_semi, semi_pos + 1, 0).astype(np.int32, copy=False)
        sp_lens = np.maximum(row_lens - sp_start, 0).astype(np.int32, copy=False)
        raw_species = Arrow.pack_bytes(row_base + sp_start, sp_lens, flat)
        s_offs, s_lens, s_tape = Arrow.unpack_fixed_bytes(raw_species, strip=True)
        species = Arrow.pack_bytes(s_offs, s_lens, s_tape)
        return codes, species

    @classmethod
    def from_tsv_bytes(cls, raw: bytes, *, brite_raw: bytes = b"") -> Self:
        r"""Parse [KEGG](https://www.genome.jp/kegg/) genome or organism TSV bytes in Rust into `KeggOrganisms`.

        Handles both 2-column `/list/genome` and 3/4-column `/list/organism` layouts vectorially
        via [`TabularReader.parse_columns`][baclib.io.tabular.TabularReader.parse_columns].

        Args:
            raw: Raw TSV bytes returned by the KEGG genome (2-column) or organism (3/4-column)
                list endpoint.
            brite_raw: Raw bytes from BRITE br:br08601 used to populate `phylogenies` when the
                primary table omits taxonomic lineage columns.

        Returns:
            [`KeggOrganisms`][baclib.client.kegg.KeggOrganisms] batch.

        Examples:
            ```python
            from baclib.client.kegg import KeggOrganisms

            raw = b"gn:T00007\teco, K-12 MG1655; Taxon 511145\n"
            orgs = KeggOrganisms.from_tsv_bytes(raw)
            assert orgs[0].t_number == b"T00007"
            assert orgs[0].org_code == b"eco"
            assert orgs[0].species_name == b"Taxon 511145"
            ```
        """
        if not raw:
            return cls.empty()
        specs = (
            TabularSpec.col(0, bytes),
            TabularSpec.col(1, bytes, optional=True),
            TabularSpec.col(2, bytes, optional=True),
            TabularSpec.col(3, bytes, optional=True),
        )
        n_rows, _, (col0, col1, col2, col3) = TabularReader.parse_columns(raw, specs, comment_prefixes=())
        if n_rows == 0:
            return cls.empty()

        t_nums = cls._strip_gn_prefix(col0)
        is_multi = col2 != b""
        if bool(np.all(is_multi)):
            codes, species, phylos = col1, col2, col3
        elif not bool(np.any(is_multi)):
            codes, species = cls._split_genome_col1(col1, t_nums)
            phylos = col3
        else:
            two_codes, two_species = cls._split_genome_col1(col1, t_nums)
            codes = np.where(is_multi, col1, two_codes)
            species = np.where(is_multi, col2, two_species)
            phylos = np.where(is_multi, col3, b"")

        valid = (t_nums != b"") & (codes != b"") & (col1 != b"")
        if not bool(np.all(valid)):
            if not bool(np.any(valid)):
                return cls.empty()
            t_nums, codes, species, phylos = t_nums[valid], codes[valid], species[valid], phylos[valid]

        if brite_raw and bool(np.any(empty_p := phylos == b"")):
            if brite_map := cls._parse_brite_phylogenies(brite_raw):
                b_keys = np.array(list(brite_map.keys()), dtype="S")
                b_vals = np.array(list(brite_map.values()), dtype="S")
                hit = BytesIndex.build(b_keys, skip_empty=True).lookup_batch(codes[empty_p])
                if bool(np.any(matched := hit >= 0)):
                    fill = np.where(matched, b_vals[np.maximum(hit, 0)], b"")
                    out_w = max(int(phylos.dtype.itemsize), int(fill.dtype.itemsize), 1)
                    phylo_out = phylos.astype(f"|S{out_w}", copy=True)
                    phylo_out[empty_p] = fill.astype(f"|S{out_w}", copy=False)
                    phylos = phylo_out

        return cls(t_numbers=t_nums, org_codes=codes, species_names=species, phylogenies=phylos)


# 3. Flatfile Entry Records (/get/<dbentries>) -------------------------------------------------------------------------
class KeggEntry(View["KeggEntries"]):
    """Row view for a parsed [KEGG](https://www.genome.jp/kegg/) flatfile record in [`KeggEntries`][baclib.client.kegg.KeggEntries].

    Attributes:
        entry_id: Primary KEGG entry identifier (for example K02847, R00200, or map00010).
        division: Trailing tokens from the ENTRY line (for example KO or Reaction).
        names: Semicolon-delimited deduplicated tokens parsed from the NAME section.
        definition: Space-joined text from the DEFINITION section.
        organism: First line of the ORGANISM section, if present.
        orthology: Newline-joined lines from the ORTHOLOGY section.
        pathways: Newline-joined lines from the PATHWAY section.
        dblinks: Newline-joined lines from the DBLINKS section.
        raw: Complete unparsed flatfile block preceding the `///` delimiter.
    """

    __slots__ = ()
    _batch: KeggEntries

    entry_id = Column("entry_ids", bytes)
    division = Column("divisions", bytes)
    names = Column("names", bytes)
    definition = Column("definitions", bytes)
    organism = Column("organisms", bytes)
    orthology = Column("orthologies", bytes)
    pathways = Column("pathways", bytes)
    dblinks = Column("dblinks", bytes)
    raw = Column("raws", bytes)

    def __init__(
        self,
        entry_id: bytes = b"",
        division: bytes = b"",
        names: bytes = b"",
        definition: bytes = b"",
        organism: bytes = b"",
        orthology: bytes = b"",
        pathways: bytes = b"",
        dblinks: bytes = b"",
        raw: bytes = b"",
    ) -> None:
        self._bind_row(
            entry_ids=entry_id,
            divisions=division,
            names=names,
            definitions=definition,
            organisms=organism,
            orthologies=orthology,
            pathways=pathways,
            dblinks=dblinks,
            raws=raw,
        )


class KeggEntries(Batch[KeggEntry], KeyedBase):
    """Columnar batch of parsed [KEGG](https://www.genome.jp/kegg/) flatfile records.

    Attributes:
        entry_ids: Primary entry identifiers.
        divisions: KEGG entry division labels.
        names: Semicolon-delimited entry names and symbols.
        definitions: Functional definitions.
        organisms: Organism lines.
        orthologies: ORTHOLOGY section blocks.
        pathways: PATHWAY section blocks.
        dblinks: DBLINKS cross-reference blocks.
        raws: Full raw flatfile blocks.
    """

    _key_field: ClassVar[str] = "entry_ids"
    _RECORD_SEP_RE: ClassVar[re.Pattern[bytes]] = re.compile(rb"(?m)^///[ \t\r]*$")
    entry_ids: Types.BytesArray
    divisions: Types.BytesArray
    names: Types.BytesArray
    definitions: Types.BytesArray
    organisms: Types.BytesArray
    orthologies: Types.BytesArray
    pathways: Types.BytesArray
    dblinks: Types.BytesArray
    raws: Types.BytesArray

    @staticmethod
    def _parse_flatfile_sections(block: bytes, *, strip_body: bool = True) -> dict[bytes, list[bytes]]:
        sec_lines: dict[bytes, list[bytes]] = {}
        current_key = b""
        for raw_line in block.splitlines():
            if raw_line.startswith(b"///"):
                break
            if not raw_line.strip():
                continue
            head = raw_line[:12].strip()
            body = raw_line[12:].strip() if strip_body else raw_line[12:].rstrip()
            if head:
                current_key = head.split(None, 1)[0].upper()
                sec_lines.setdefault(current_key, []).append(body)
            elif current_key:
                sec_lines[current_key].append(body)
        return sec_lines

    @classmethod
    def from_flatfile_bytes(cls, payloads: bytes | Iterable[bytes]) -> Self:
        """Parse one or more `///`-delimited [KEGG](https://www.genome.jp/kegg/) flatfile buffers into `KeggEntries`.

        Args:
            payloads: Single flatfile byte buffer or iterable of flatfile byte chunks.

        Returns:
            [`KeggEntries`][baclib.client.kegg.KeggEntries] batch skipping blocks without an
            ENTRY header.
        """
        chunks = (payloads,) if isinstance(payloads, bytes) else payloads
        id_l, div_l, name_l, def_l, org_l, orth_l, path_l, dbl_l, raw_l = [], [], [], [], [], [], [], [], []
        for chunk in chunks:
            if not chunk:
                continue
            for block in cls._RECORD_SEP_RE.split(chunk):
                if not (cleaned := block.strip()):
                    continue
                sec_lines = cls._parse_flatfile_sections(cleaned)
                if not (entry_lines := sec_lines.get(b"ENTRY")) or not (entry_tokens := b" ".join(entry_lines).split()):
                    continue
                dedup_names = (
                    b";".join(
                        dict.fromkeys(
                            s
                            for part in b";".join(name_sec).split(b";")
                            for sub in part.split(b",")
                            if (s := sub.strip())
                        )
                    )
                    if (name_sec := sec_lines.get(b"NAME"))
                    else b""
                )
                id_l.append(entry_tokens[0])
                div_l.append(b" ".join(entry_tokens[1:]) if len(entry_tokens) > 1 else b"")
                name_l.append(dedup_names)
                def_l.append(b" ".join(line for line in sec_lines.get(b"DEFINITION", ()) if line))
                org_l.append(org_sec[0] if (org_sec := sec_lines.get(b"ORGANISM")) else b"")
                orth_l.append(b"\n".join(sec_lines.get(b"ORTHOLOGY", ())))
                path_l.append(b"\n".join(sec_lines.get(b"PATHWAY", ())))
                dbl_l.append(b"\n".join(sec_lines.get(b"DBLINKS", ())))
                raw_l.append(cleaned)

        if not id_l:
            return cls.empty()
        return cls(
            entry_ids=np.array(id_l, dtype="S"),
            divisions=np.array(div_l, dtype="S"),
            names=np.array(name_l, dtype="S"),
            definitions=np.array(def_l, dtype="S"),
            organisms=np.array(org_l, dtype="S"),
            orthologies=np.array(orth_l, dtype="S"),
            pathways=np.array(path_l, dtype="S"),
            dblinks=np.array(dbl_l, dtype="S"),
            raws=np.array(raw_l, dtype="S"),
        )


# 4. KEGG REST Client --------------------------------------------------------------------------------------------------
class KeggClient(Client):
    """HTTP client for the [KEGG](https://www.genome.jp/kegg/) REST API.

    Separates database-wide listing/conversion/link methods (`list_database`, `conv_database`,
    `link_database`) from entry-batch operations (`list_entries`, `conv`, `link`), and provides
    strict 1-to-1 aligned loaders for flatfile records
    ([`fetch_entries`][baclib.client.kegg.KeggClient.fetch_entries]), nucleotide and protein
    sequences ([`fetch_seqs`][baclib.client.kegg.KeggClient.fetch_seqs]), and reconstructed
    metabolic graphs ([`fetch_pathways`][baclib.client.kegg.KeggClient.fetch_pathways]).

    Attributes:
        DEFAULT_BASE_URL: Default KEGG REST API root URL.

    Examples:
        <!-- live-network -->
        ```python
        import numpy as np
        from baclib.client.kegg import KeggClient

        with KeggClient() as client:
            ko_entries = client.fetch_entries(np.array([b"K02847", b"K00844"], dtype="S"))
            seqs = client.fetch_seqs(np.array([b"eco:b0002"], dtype="S"), seq_type="aaseq")
            assert len(ko_entries) == 2
            assert len(seqs) == 1
        ```
    """

    type FindOption = Literal["formula", "exact_mass", "mol_weight", "nop"]

    DEFAULT_BASE_URL: ClassVar[str] = "https://rest.kegg.jp"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-kegg-client/0.1"
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 3
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.35
    DEFAULT_MAX_RETRIES: ClassVar[int] = 4
    DEFAULT_RETRY_BACKOFF: ClassVar[float] = 1.5
    DEFAULT_RETRY_STATUSES: ClassVar[frozenset[int]] = frozenset((403, 429, 500, 502, 503, 504))
    DEFAULT_HEADERS: ClassVar[dict[str, str]] = {"Accept": "text/plain, */*"}
    _MAX_GET_BATCH: ClassVar[int] = 10
    _MAX_QUERY_BATCH: ClassVar[int] = 100

    def __init__(self, *, base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(base_url=base_url, **kwargs)

    @staticmethod
    def _require_db(database: bytes, *, label: str) -> bytes:
        if not isinstance(database, (bytes, bytearray, np.bytes_)):
            raise TypeError(f"{label} must be bytes, got {type(database).__name__}.")
        if not (clean := bytes(database).strip()):
            raise ValueError(f"{label} must not be empty.")
        return clean

    @classmethod
    def _extract_ids(
        cls,
        entries: Types.BytesArray | KeggPairs | KeggEntries,
        *,
        label: str,
    ) -> Types.BytesArray:
        if isinstance(entries, KeggPairs):
            return cls.require_bytes_array(entries.targets, label=label)
        if isinstance(entries, KeggEntries):
            return cls.require_bytes_array(entries.entry_ids, label=label)
        return cls.require_bytes_array(entries, label=label)

    @staticmethod
    def _strip_prefix_array(arr: Types.BytesArray) -> Types.BytesArray:
        """Strip leading `<prefix>:` namespaces from a 1D `BytesArray` vectorially."""
        if len(arr) == 0:
            return Types.EMPTY_BYTES
        offs, lens, tape = Arrow.unpack_fixed_bytes(arr, strip=True)
        if len(tape) == 0:
            return arr
        colon_pos = np.flatnonzero(tape == ord(":"))
        if len(colon_pos) == 0:
            return Arrow.pack_bytes(offs, lens, tape)
        idx = np.searchsorted(colon_pos, offs, side="left")
        in_bounds = idx < len(colon_pos)
        cand = colon_pos[np.minimum(idx, len(colon_pos) - 1)]
        ends = offs + lens
        has_colon = in_bounds & (cand < ends)
        if not bool(np.any(has_colon)):
            return Arrow.pack_bytes(offs, lens, tape)
        new_offs = np.where(has_colon, cand + 1, offs).astype(np.int32, copy=False)
        new_lens = (ends - new_offs).astype(np.int32, copy=False)
        packed = Arrow.pack_bytes(new_offs, new_lens, tape)
        t_offs, t_lens, t_tape = Arrow.unpack_fixed_bytes(packed, strip=True)
        return Arrow.pack_bytes(t_offs, t_lens, t_tape)

    @staticmethod
    def _first_token_array(arr: Types.BytesArray) -> Types.BytesArray:
        """Extract the first whitespace-delimited token from each element of a 1D `BytesArray`."""
        n = len(arr)
        if n == 0 or (w := int(arr.dtype.itemsize)) == 0:
            return Types.EMPTY_BYTES
        raw = np.ascontiguousarray(arr).view(np.uint8).reshape(n, w)
        is_ws = (raw == 32) | (raw == 9) | (raw == 10) | (raw == 13)
        has_ws = np.any(is_ws, axis=1)
        if not bool(np.any(has_ws)):
            return arr
        first_ws = np.argmax(is_ws, axis=1)
        cols = np.arange(w, dtype=np.int32)
        keep = (~has_ws[:, None]) | (cols[None, :] < first_ws[:, None])
        return np.ascontiguousarray(np.where(keep, raw, np.uint8(0))).view(f"|S{w}").reshape(n)

    @staticmethod
    def _quote_token(token: bytes) -> str:
        return urllib.parse.quote_from_bytes(token, safe=b":_.-")

    def _batched_get_bytes(
        self,
        op: str,
        ids: Types.BytesArray,
        *,
        prefix: bytes = b"",
        suffix: str = "",
        batch_size: int,
    ) -> list[bytes]:
        if len(ids) == 0:
            return []
        prefix_str = self._quote_token(prefix.strip(b"/")) if prefix.strip(b"/") else ""
        suffix_clean = suffix.strip("/")
        suffix_str = urllib.parse.quote(suffix_clean, safe=":_.-") if suffix_clean else ""

        async def _fetch_chunk(chunk: Types.BytesArray) -> bytes:
            joined = "+".join(self._quote_token(bytes(x)) for x in chunk)
            parts = [p for p in (op, prefix_str, joined, suffix_str) if p]
            res = await self.aget_bytes("/".join(parts), allow_404=True)
            return res if res.strip() else b""

        return [raw for raw in self.map_batches(ids, max(1, int(batch_size)), _fetch_chunk) if raw]

    # Core REST Operations (`list`, `find`, `conv`, `link`) ------------------------------------------------------------
    def list_database(self, database: bytes, *, org: bytes | None = None) -> KeggPairs:
        """List all entries in a [KEGG](https://www.genome.jp/kegg/) database, optionally scoped to `org`.

        Args:
            database: KEGG database slug (for example `b"pathway"`, `b"ko"`, or `b"eco"`).
            org: Optional KEGG organism code scoping a pathway or gene listing.

        Returns:
            [`KeggPairs`][baclib.client.kegg.KeggPairs] batch of `(entry_id, label)` pairs.

        Raises:
            TypeError: If `database` or `org` is not `bytes`.
            ValueError: If `database` or `org` is empty.
        """
        db = self._require_db(database, label="KEGG database")
        if org is not None:
            org_b = self._require_db(org, label="KEGG organism")
            ep = f"list/{self._quote_token(db)}/{self._quote_token(org_b)}"
        else:
            ep = f"list/{self._quote_token(db)}"
        return KeggPairs.from_tsv_bytes(self.get_bytes(ep, allow_404=True))

    def list_entries(
        self,
        entries: Types.BytesArray | KeggPairs | KeggEntries,
        *,
        batch_size: int = 100,
    ) -> KeggPairs:
        """Resolve `(entry_id, label)` metadata for explicit [KEGG](https://www.genome.jp/kegg/) entry IDs.

        Args:
            entries: 1D `BytesArray`, [`KeggPairs`][baclib.client.kegg.KeggPairs] (uses
                `targets`), or [`KeggEntries`][baclib.client.kegg.KeggEntries] (uses `entry_ids`).
            batch_size: Maximum entry IDs batched per request (clamped to 1 through 100).

        Returns:
            [`KeggPairs`][baclib.client.kegg.KeggPairs] batch of `(entry_id, label)` pairs.
        """
        uniq, _ = self.unique_bytes(self._extract_ids(entries, label="KEGG entry"), label="KEGG entry")
        if len(uniq) == 0:
            return KeggPairs.empty()
        chunks = self._batched_get_bytes("list", uniq, batch_size=min(max(1, int(batch_size)), self._MAX_QUERY_BATCH))
        return KeggPairs.from_tsv_bytes(chunks)

    def list_organisms(self, *, include_phylogeny: bool = True) -> KeggOrganisms:
        """Fetch all [KEGG](https://www.genome.jp/kegg/) genomes and organisms, optionally enriched with BRITE phylogeny.

        Args:
            include_phylogeny: If `True`, concurrently fetch BRITE br:br08601 to populate
                semicolon-delimited taxonomic lineages in `phylogenies`.

        Returns:
            [`KeggOrganisms`][baclib.client.kegg.KeggOrganisms] batch.
        """
        if include_phylogeny:

            async def _fetch(ep: str) -> bytes:
                return await self.aget_bytes(ep, allow_404=True)

            genome_raw, brite_raw = self.map_concurrent(_fetch, ("list/genome", "get/br:br08601"))
            return KeggOrganisms.from_tsv_bytes(genome_raw, brite_raw=brite_raw)
        return KeggOrganisms.from_tsv_bytes(self.get_bytes("list/genome", allow_404=True))

    def find(self, database: bytes, query: str, *, option: FindOption | None = None) -> KeggPairs:
        """Search a [KEGG](https://www.genome.jp/kegg/) database by keyword, formula, or molecular mass.

        Args:
            database: Target KEGG database (for example `b"ko"`, `b"compound"`, `b"reaction"`,
                or `b"genes"`).
            query: Search string, chemical formula, or numeric range.
            option: Search mode qualifier.

        Returns:
            [`KeggPairs`][baclib.client.kegg.KeggPairs] batch of matching entries.

        Raises:
            TypeError: If `database` is not `bytes` or `query` is not `str`.
            ValueError: If `database` or `query` is empty.
        """
        db = self._require_db(database, label="KEGG database")
        if not isinstance(query, str):
            raise TypeError(f"KEGG find query must be str, got {type(query).__name__}.")
        if not (q := query.strip()):
            raise ValueError("KEGG find query must not be empty.")
        endpoint = f"find/{self._quote_token(db)}/{urllib.parse.quote(q)}"
        if option is not None:
            endpoint = f"{endpoint}/{urllib.parse.quote(option)}"
        return KeggPairs.from_tsv_bytes(self.get_bytes(endpoint, allow_404=True))

    def conv_database(self, target_db: bytes, source_db: bytes) -> KeggPairs:
        """Convert all identifiers between two [KEGG](https://www.genome.jp/kegg/) or external database namespaces.

        Args:
            target_db: Target database namespace (for example `b"uniprot"` or `b"ncbi-proteinid"`).
            source_db: Source database namespace (for example `b"eco"`).

        Returns:
            [`KeggPairs`][baclib.client.kegg.KeggPairs] mapping source to target IDs.
        """
        t_db = self._require_db(target_db, label="KEGG target_db")
        s_db = self._require_db(source_db, label="KEGG source_db")
        return KeggPairs.from_tsv_bytes(
            self.get_bytes(f"conv/{self._quote_token(t_db)}/{self._quote_token(s_db)}", allow_404=True)
        )

    def conv(
        self,
        target_db: bytes,
        entries: Types.BytesArray | KeggPairs | KeggEntries,
        *,
        batch_size: int = 100,
    ) -> KeggPairs:
        """Convert explicit entry identifiers between [KEGG](https://www.genome.jp/kegg/) and external databases.

        Args:
            target_db: Target database namespace (for example `b"uniprot"` or `b"eco"`).
            entries: 1D `BytesArray`, [`KeggPairs`][baclib.client.kegg.KeggPairs], or
                [`KeggEntries`][baclib.client.kegg.KeggEntries] of prefixed entry IDs.
            batch_size: Maximum entry IDs per request (clamped to 1 through 100).

        Returns:
            [`KeggPairs`][baclib.client.kegg.KeggPairs] mapping source to target IDs.
        """
        t_db = self._require_db(target_db, label="KEGG target_db")
        uniq, _ = self.unique_bytes(self._extract_ids(entries, label="KEGG entry"), label="KEGG entry")
        if len(uniq) == 0:
            return KeggPairs.empty()
        chunks = self._batched_get_bytes(
            "conv", uniq, prefix=t_db, batch_size=min(max(1, int(batch_size)), self._MAX_QUERY_BATCH)
        )
        return KeggPairs.from_tsv_bytes(chunks)

    def link_database(self, target_db: bytes, source_db: bytes) -> KeggPairs:
        """Retrieve all cross-database relationships between two [KEGG](https://www.genome.jp/kegg/) databases.

        Args:
            target_db: Target KEGG database (for example `b"pathway"`, `b"ko"`, or `b"reaction"`).
            source_db: Source KEGG database (for example `b"ko"` or `b"eco"`).

        Returns:
            [`KeggPairs`][baclib.client.kegg.KeggPairs] of linked `(source, target)` identifiers.
        """
        t_db = self._require_db(target_db, label="KEGG target_db")
        s_db = self._require_db(source_db, label="KEGG source_db")
        return KeggPairs.from_tsv_bytes(
            self.get_bytes(f"link/{self._quote_token(t_db)}/{self._quote_token(s_db)}", allow_404=True)
        )

    def link(
        self,
        target_db: bytes,
        entries: Types.BytesArray | KeggPairs | KeggEntries,
        *,
        batch_size: int = 100,
    ) -> KeggPairs:
        """Retrieve cross-database relationships from [KEGG](https://www.genome.jp/kegg/) for explicit entry IDs.

        Args:
            target_db: Target KEGG database (for example `b"pathway"`, `b"ko"`, `b"reaction"`,
                or `b"enzyme"`).
            entries: 1D `BytesArray`, [`KeggPairs`][baclib.client.kegg.KeggPairs], or
                [`KeggEntries`][baclib.client.kegg.KeggEntries] of entry IDs.
            batch_size: Maximum entry IDs per request (clamped to 1 through 100).

        Returns:
            [`KeggPairs`][baclib.client.kegg.KeggPairs] of linked `(source, target)` identifiers.
        """
        t_db = self._require_db(target_db, label="KEGG target_db")
        uniq, _ = self.unique_bytes(self._extract_ids(entries, label="KEGG entry"), label="KEGG entry")
        if len(uniq) == 0:
            return KeggPairs.empty()
        chunks = self._batched_get_bytes(
            "link", uniq, prefix=t_db, batch_size=min(max(1, int(batch_size)), self._MAX_QUERY_BATCH)
        )
        return KeggPairs.from_tsv_bytes(chunks)

    # High-Level Domain Helpers ----------------------------------------------------------------------------------------
    def fetch_entries(
        self,
        entries: Types.BytesArray | KeggPairs,
        *,
        batch_size: int = 10,
    ) -> KeggEntries:
        """Fetch and parse [KEGG](https://www.genome.jp/kegg/) flatfile records aligned 1-to-1 into `KeggEntries`.

        Args:
            entries: 1D `BytesArray` or [`KeggPairs`][baclib.client.kegg.KeggPairs] of KEGG entry
                IDs (for example `b"K02847"`, `b"ko:K02847"`, or `b"R00200"`).
            batch_size: Maximum entries requested per call (clamped to 1 through 10).

        Returns:
            [`KeggEntries`][baclib.client.kegg.KeggEntries] batch aligned 1-to-1 with `entries`.

        Raises:
            KeyError: If any requested entry is not found.
        """
        uniq, inv = self.unique_bytes(self._extract_ids(entries, label="KEGG entry"), label="KEGG entry")
        if len(uniq) == 0:
            return KeggEntries.empty()
        eff_batch = min(max(1, int(batch_size)), self._MAX_GET_BATCH)
        parsed = KeggEntries.from_flatfile_bytes(self._batched_get_bytes("get", uniq, batch_size=eff_batch))
        return self.scatter_keyed(parsed, self._strip_prefix_array(uniq), inv, label="KEGG entry")

    def fetch_seqs(
        self,
        entries: Types.BytesArray | KeggPairs | KeggEntries,
        *,
        seq_type: Literal["aaseq", "ntseq"] = "aaseq",
        batch_size: int = 10,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Fetch [KEGG](https://www.genome.jp/kegg/) amino-acid or nucleotide [FASTA](https://en.wikipedia.org/wiki/FASTA_format) sequences aligned 1-to-1 into `Seqs`.

        Args:
            entries: 1D `BytesArray`, [`KeggPairs`][baclib.client.kegg.KeggPairs], or
                [`KeggEntries`][baclib.client.kegg.KeggEntries] of KEGG gene identifiers (for
                example `b"eco:b0002"`).
            seq_type: Sequence type to retrieve (`"aaseq"` or `"ntseq"`).
            batch_size: Maximum entries requested per call (clamped to 1 through 10).
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, normalize sequence bytes to ASCII uppercase.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 with `entries`.

        Raises:
            KeyError: If any requested sequence is not found.
        """
        uniq, inv = self.unique_bytes(self._extract_ids(entries, label="KEGG sequence"), label="KEGG sequence")
        if len(uniq) == 0:
            return Seqs.empty()
        eff_batch = min(max(1, int(batch_size)), self._MAX_GET_BATCH)
        chunks = self._batched_get_bytes("get", uniq, suffix=seq_type, batch_size=eff_batch)
        seqs = (
            FastaReader.parse_bytes(b"\n".join(chunks), truncate_id=truncate_id, uppercase=uppercase)
            if chunks
            else Seqs.empty()
        )
        id_tokens = seqs.ids if truncate_id else self._first_token_array(seqs.ids)
        return self.scatter_keyed(
            seqs,
            self._strip_prefix_array(uniq),
            inv,
            label="KEGG sequence",
            resolved_keys=self._strip_prefix_array(id_tokens),
        )

    # Chemical Structure & Pathway Synthesis Helpers -------------------------------------------------------------------
    @staticmethod
    def _strip_kegg_prefix(token: bytes) -> bytes:
        head, sep, tail = token.strip().partition(b":")
        return tail.strip() if sep else head

    @staticmethod
    def _raw_section(raw: bytes, key: bytes) -> bytes:
        secs = KeggEntries._parse_flatfile_sections(raw, strip_body=False)
        return b"\n".join(line for line in secs.get(key, ()) if line)

    @classmethod
    def _parse_reaction_equation_bytes(
        cls, eq_bytes: bytes
    ) -> tuple[list[tuple[bytes, int]], list[tuple[bytes, int]], bool]:
        line = b" ".join(eq_bytes.splitlines()).strip()
        if b"<=>" in line:
            lhs, _, rhs = line.partition(b"<=>")
            directed = False
        elif b"=>" in line:
            lhs, _, rhs = line.partition(b"=>")
            directed = True
        elif b"<=" in line:
            rhs, _, lhs = line.partition(b"<=")
            directed = True
        elif b"->" in line:
            lhs, _, rhs = line.partition(b"->")
            directed = True
        else:
            return [], [], True

        def _parse_side(side: bytes) -> list[tuple[bytes, int]]:
            items: list[tuple[bytes, int]] = []
            for term in side.split(b"+"):
                if not (toks := term.strip().split()):
                    continue
                stoich, cpd_raw = 1, toks[-1]
                if len(toks) >= 2 and (coef_tok := toks[0].rstrip(b"n()")).isdigit():
                    stoich = max(1, min(7, int(coef_tok)))
                if (paren := cpd_raw.find(b"(")) > 0:
                    cpd_raw = cpd_raw[:paren]
                if (cpd := cls._strip_kegg_prefix(cpd_raw)) and cpd[0] in (67, 71, 68):
                    items.append((cpd, stoich))
            return items

        return _parse_side(lhs), _parse_side(rhs), directed

    @classmethod
    def _parse_rclass_pairs_bytes(cls, rclass_bytes: bytes) -> set[tuple[bytes, bytes]]:
        pairs: set[tuple[bytes, bytes]] = set()
        for tok in rclass_bytes.split():
            if b"_" in tok:
                a_raw, _, b_raw = tok.partition(b"_")
                if (a := cls._strip_kegg_prefix(a_raw)) and (b := cls._strip_kegg_prefix(b_raw)):
                    pairs.add((a, b))
                    pairs.add((b, a))
        return pairs

    @classmethod
    def _parse_kgml_bytes(
        cls, kgml_raw: bytes
    ) -> tuple[
        dict[bytes, tuple[float, float]],
        list[tuple[bytes, bool, list[bytes], list[bytes], list[list[bytes]]]],
    ]:
        """Parse [KEGG](https://www.genome.jp/kegg/) KGML XML bytes via `xml.etree.ElementTree` into `(compound_coords_2d, kgml_reactions)`."""
        if not kgml_raw or not kgml_raw.strip():
            return {}, []
        try:
            root = ET.fromstring(kgml_raw)
        except ET.ParseError:
            return {}, []

        cpd_coords: dict[bytes, tuple[float, float]] = {}
        entry_catalysts: dict[str, list[bytes]] = {}
        rxn_catalysts: dict[bytes, list[list[bytes]]] = {}

        for entry in root.findall("entry"):
            e_id = entry.get("id", "").strip()
            e_name = entry.get("name", "").encode("ascii", errors="ignore")
            e_type = entry.get("type", "").strip()
            e_rxn = entry.get("reaction", "").encode("ascii", errors="ignore")

            match e_type:
                case "compound" | "glycan":
                    if (gfx := entry.find("graphics")) is not None and (xb := gfx.get("x")) and (yb := gfx.get("y")):
                        try:
                            coords = (float(xb), float(yb))
                        except ValueError:
                            continue
                        for tok in e_name.split():
                            if cpd_code := cls._strip_kegg_prefix(tok):
                                cpd_coords.setdefault(cpd_code, coords)
                case "ortholog" | "gene" | "enzyme":
                    if cats := [c for tok in e_name.split() if (c := cls._strip_kegg_prefix(tok))]:
                        if e_id:
                            entry_catalysts[e_id] = cats
                        for r_tok in e_rxn.split():
                            if r_code := cls._strip_kegg_prefix(r_tok):
                                rxn_catalysts.setdefault(r_code, []).extend([[c] for c in cats])
                case "group" if e_rxn:
                    comp_cats: list[list[bytes]] = [[]]
                    for comp in entry.findall("component"):
                        if alts := entry_catalysts.get(comp.get("id", "").strip()):
                            comp_cats = [existing + [alt] for existing in comp_cats for alt in alts]
                    if valid_complexes := [c for c in comp_cats if c]:
                        for r_tok in e_rxn.split():
                            if r_code := cls._strip_kegg_prefix(r_tok):
                                rxn_catalysts.setdefault(r_code, []).extend(valid_complexes)

        kgml_reactions: list[tuple[bytes, bool, list[bytes], list[bytes], list[list[bytes]]]] = []
        for rxn_el in root.findall("reaction"):
            r_names = rxn_el.get("name", "").encode("ascii", errors="ignore")
            directed = rxn_el.get("type", "").strip() != "reversible"
            subs = list(
                dict.fromkeys(
                    c
                    for sub in rxn_el.findall("substrate")
                    for tok in sub.get("name", "").encode("ascii", errors="ignore").split()
                    if (c := cls._strip_kegg_prefix(tok))
                )
            )
            prods = list(
                dict.fromkeys(
                    c
                    for prod in rxn_el.findall("product")
                    for tok in prod.get("name", "").encode("ascii", errors="ignore").split()
                    if (c := cls._strip_kegg_prefix(tok))
                )
            )
            if subs or prods:
                for r_tok in r_names.split():
                    if r_code := cls._strip_kegg_prefix(r_tok):
                        kgml_reactions.append((r_code, directed, subs, prods, rxn_catalysts.get(r_code, [])))
        return cpd_coords, kgml_reactions

    @classmethod
    def _enrich_reaction_from_entry(
        cls,
        r_ent: KeggEntry | None,
        subs: list[tuple[bytes, int]],
        prods: list[tuple[bytes, int]],
        directed: bool,
        main_pairs: set[tuple[bytes, bytes]],
        dnf_list: list[list[bytes]],
        *,
        use_equation: bool,
    ) -> tuple[
        list[tuple[bytes, int]], list[tuple[bytes, int]], bool, bool, set[tuple[bytes, bytes]], list[list[bytes]]
    ]:
        is_spont = False
        if r_ent is not None:
            secs = KeggEntries._parse_flatfile_sections(r_ent.raw, strip_body=False)
            if rclass_sec := b"\n".join(line for line in secs.get(b"RCLASS", ()) if line):
                main_pairs = main_pairs | cls._parse_rclass_pairs_bytes(rclass_sec)
            if (
                comment_sec := b"\n".join(line for line in secs.get(b"COMMENT", ()) if line)
            ) and b"spontaneous" in comment_sec.lower():
                is_spont = True
            if not dnf_list and r_ent.orthology:
                for o_line in r_ent.orthology.splitlines():
                    if o_toks := o_line.strip().split():
                        dnf_list.append([cls._strip_kegg_prefix(o_toks[0])])
            if use_equation and (eq_sec := b"\n".join(line for line in secs.get(b"EQUATION", ()) if line)):
                eq_s, eq_p, eq_dir = cls._parse_reaction_equation_bytes(eq_sec)
                if eq_s and eq_p:
                    if not (subs and prods):
                        directed = eq_dir
                    subs, prods = eq_s, eq_p
        return subs, prods, directed, is_spont, main_pairs, dnf_list

    def fetch_pathways(
        self,
        pathway_ids: Types.BytesArray | KeggPairs | KeggEntries,
        *,
        include_cofactors: bool = True,
        batch_size: int = 10,
    ) -> Pathways:
        """Fetch and build CSR metabolic `Pathways` graphs aligned 1-to-1 with `pathway_ids`.

        Combines KEGG flatfile entries, KGML reaction and layout XML (preferring reaction maps
        over KO maps for reference pathways), REACTION equations, RCLASS main reactant pairs, and
        KO DNF catalyst complexes directly into CSR [`Pathways`][baclib.graph.pathway.Pathways]
        arrays without intermediate per-pathway views.

        Args:
            pathway_ids: 1D `BytesArray`, [`KeggPairs`][baclib.client.kegg.KeggPairs], or
                [`KeggEntries`][baclib.client.kegg.KeggEntries] of KEGG pathway (`b"map00010"`)
                or module (`b"M00001"`) IDs.
            include_cofactors: If `True`, retain ubiquitous cofactors tagged as
                `TransitionRole.COFACTOR` and expand reactions using full EQUATION stoichiometry;
                if `False`, filter out ubiquitous cofactors.
            batch_size: Maximum entry IDs requested per call (clamped to 1 through 10).

        Returns:
            CSR-backed [`Pathways`][baclib.graph.pathway.Pathways] batch aligned 1-to-1 with
            `pathway_ids`.

        Raises:
            KeyError: If any requested pathway or module ID is not found.

        Examples:
            <!-- live-network -->
            ```python
            import numpy as np
            from baclib.client.kegg import KeggClient

            with KeggClient() as client:
                pathways = client.fetch_pathways(np.array([b"map00010"], dtype="S"), include_cofactors=False)
                assert len(pathways) == 1
                assert pathways[0].code == b"map00010"
            ```
        """
        raw_ids = self._extract_ids(pathway_ids, label="KEGG pathway")
        if len(raw_ids) == 0:
            return Pathways.empty()
        uniq, inv = self.unique_bytes(self._strip_prefix_array(raw_ids), label="KEGG pathway")

        pw_entries = self.fetch_entries(uniq, batch_size=batch_size)
        uniq_list = [bytes(p) for p in uniq]
        map_pids = [p for p in uniq_list if not (p.startswith(b"M") and len(p) == 6 and p[1:].isdigit())]

        async def _fetch_one_kgml(pid: bytes) -> tuple[bytes, bytes]:
            if pid.startswith(b"map"):
                num = pid[3:].decode("ascii")
                raw = await self.aget_bytes(f"get/rn{num}/kgml", allow_404=True)
                if not raw:
                    raw = await self.aget_bytes(f"get/ko{num}/kgml", allow_404=True)
                return pid, raw
            return pid, await self.aget_bytes(f"get/{self._quote_token(pid)}/kgml", allow_404=True)

        kgml_by_pw: dict[
            bytes,
            tuple[
                dict[bytes, tuple[float, float]],
                list[tuple[bytes, bool, list[bytes], list[bytes], list[list[bytes]]]],
            ],
        ] = {}
        seen_rxns: dict[bytes, None] = {}
        for pid, kgml_raw in self.map_concurrent(_fetch_one_kgml, map_pids):
            if kgml_raw:
                coords_map, kgml_rxns = self._parse_kgml_bytes(kgml_raw)
                kgml_by_pw[pid] = (coords_map, kgml_rxns)
                for r_code, _, _, _, _ in kgml_rxns:
                    seen_rxns.setdefault(r_code, None)

        for idx in range(len(pw_entries)):
            if rxn_sec := self._raw_section(pw_entries[idx].raw, b"REACTION"):
                for line in rxn_sec.splitlines():
                    if toks := line.strip().split():
                        for r_tok in toks[0].split(b","):
                            if (r_code := self._strip_kegg_prefix(r_tok)).startswith(b"R") and len(r_code) == 6:
                                seen_rxns.setdefault(r_code, None)

        rxn_entries_map: dict[bytes, KeggEntry] = {}
        if seen_rxns:
            eff_batch = min(max(1, int(batch_size)), self._MAX_GET_BATCH)
            rxn_arr = np.array(list(seen_rxns), dtype="S")
            rxn_batch = KeggEntries.from_flatfile_bytes(self._batched_get_bytes("get", rxn_arr, batch_size=eff_batch))
            rxn_entries_map = {self._strip_kegg_prefix(re_item.entry_id): re_item for re_item in rxn_batch}

        global_cpds: list[bytes] = []
        global_cpd_map: dict[bytes, int] = {}
        rxn_dedup: dict[tuple[bytes, tuple[tuple[bytes, ...], ...]], int] = {}
        global_rxn_codes: list[bytes] = []
        global_rxn_complexes: list[list[list[bytes]]] = []

        all_node_types: list[int] = []
        all_coords: list[tuple[float, float]] = []
        node_offsets_list: list[int] = [0]
        all_edge_u: list[int] = []
        all_edge_v: list[int] = []
        all_edge_et: list[int] = []
        pw_names: list[bytes] = []

        for pw_i, pid in enumerate(uniq_list):
            ent = pw_entries[pw_i]
            pw_names.append(ent.names)
            coords_map, kgml_rxns = kgml_by_pw.get(pid, ({}, []))

            mod_dnf_steps = [
                step_dnf
                for def_line in (ent.definition.splitlines() if ent.definition else ())
                for step_tok in def_line.strip().split()
                if (step_dnf := ReactionCatalog.parse_dnf_bytes(step_tok))
            ]

            pw_rxn_records: list[
                tuple[
                    bytes,
                    bool,
                    bool,
                    list[tuple[bytes, int]],
                    list[tuple[bytes, int]],
                    set[tuple[bytes, bytes]],
                    list[list[bytes]],
                ]
            ] = []
            if kgml_rxns:
                for r_code, kgml_dir, k_subs, k_prods, k_dnf in kgml_rxns:
                    mp = {(u, v) for u in k_subs for v in k_prods} | {(v, u) for u in k_subs for v in k_prods}
                    subs_r, prods_r, dir_r, is_spont, mp, dnf_r = self._enrich_reaction_from_entry(
                        rxn_entries_map.get(r_code),
                        [(s, 1) for s in k_subs],
                        [(p, 1) for p in k_prods],
                        kgml_dir,
                        mp,
                        list(k_dnf),
                        use_equation=include_cofactors,
                    )
                    pw_rxn_records.append((r_code, dir_r, is_spont, subs_r, prods_r, mp, dnf_r))
            elif ent_rxn_sec := self._raw_section(ent.raw, b"REACTION"):
                for step_i, r_line in enumerate(ent_rxn_sec.splitlines()):
                    if not (r_line_clean := r_line.strip()):
                        continue
                    r_head, _, r_eq_part = r_line_clean.partition(b" ")
                    if not (r_codes_step := [r for rt in r_head.split(b",") if (r := self._strip_kegg_prefix(rt))]):
                        continue
                    r_code = r_codes_step[0]
                    s0, p0, d0 = self._parse_reaction_equation_bytes(r_eq_part)
                    mp = {(u, v) for u, _ in s0 for v, _ in p0} | {(v, u) for u, _ in s0 for v, _ in p0}
                    dnf0 = mod_dnf_steps[step_i] if step_i < len(mod_dnf_steps) else []
                    subs_r, prods_r, dir_r, is_spont, mp, dnf_r = self._enrich_reaction_from_entry(
                        rxn_entries_map.get(r_code),
                        s0,
                        p0,
                        d0,
                        mp,
                        list(dnf0),
                        use_equation=include_cofactors or not (s0 and p0),
                    )
                    if subs_r and prods_r:
                        pw_rxn_records.append((r_code, dir_r, is_spont, subs_r, prods_r, mp, dnf_r))

            node_base = len(all_node_types)
            local_cpds: list[bytes] = []
            cpd_to_local: dict[bytes, int] = {}
            in_rxn_sets: dict[int, set[int]] = {}
            out_rxn_sets: dict[int, set[int]] = {}
            donor_nodes: set[int] = set()
            local_rxn_counter = 0

            for r_code, is_dir, is_spont, subs_list, prods_list, main_pairs, dnf_list in pw_rxn_records:
                if not include_cofactors:
                    subs_list = [(c, st) for c, st in subs_list if c not in Pathways.UBIQUITOUS_COFACTORS]
                    prods_list = [(c, st) for c, st in prods_list if c not in Pathways.UBIQUITOUS_COFACTORS]
                if not subs_list or not prods_list:
                    continue

                local_rxn_i = local_rxn_counter
                local_rxn_counter += 1
                norm_dnf = tuple(grp for g in dnf_list if (grp := tuple(c for c in g if c)))
                r_key = (r_code, norm_dnf)
                if r_code and (existing_rid := rxn_dedup.get(r_key)) is not None:
                    global_rxn_i = existing_rid
                else:
                    global_rxn_i = len(global_rxn_codes)
                    if r_code:
                        rxn_dedup[r_key] = global_rxn_i
                    global_rxn_codes.append(r_code)
                    global_rxn_complexes.append([list(grp) for grp in norm_dnf])

                for c_code, _ in subs_list + prods_list:
                    if c_code not in cpd_to_local:
                        u_loc = len(local_cpds)
                        cpd_to_local[c_code] = u_loc
                        local_cpds.append(c_code)
                        in_rxn_sets[u_loc], out_rxn_sets[u_loc] = set(), set()

                for s_code, s_stoich in subs_list:
                    u = cpd_to_local[s_code]
                    s_is_cof = s_code in Pathways.UBIQUITOUS_COFACTORS
                    for p_code, _ in prods_list:
                        if (v := cpd_to_local[p_code]) == u:
                            continue
                        if s_is_cof or p_code in Pathways.UBIQUITOUS_COFACTORS:
                            t_role = TransitionRole.COFACTOR
                        elif (s_code, p_code) in main_pairs or not main_pairs:
                            t_role = TransitionRole.MAIN
                        else:
                            t_role = TransitionRole.DONOR
                            donor_nodes.add(u)
                        if t_role != TransitionRole.COFACTOR:
                            out_rxn_sets[u].add(local_rxn_i)
                            in_rxn_sets[v].add(local_rxn_i)
                        all_edge_u.append(node_base + u)
                        all_edge_v.append(node_base + v)
                        all_edge_et.append(
                            ReactionEdge.pack(
                                reaction_id=global_rxn_i,
                                transition_role=t_role,
                                stoichiometry=s_stoich,
                                is_spontaneous=is_spont,
                                directed=is_dir,
                                weight=1,
                            )
                        )

            for u, c_code in enumerate(local_cpds):
                if (mol_id := global_cpd_map.get(c_code)) is None:
                    mol_id = len(global_cpds)
                    global_cpd_map[c_code] = mol_id
                    global_cpds.append(c_code)
                all_coords.append(coords_map.get(c_code, (0.0, 0.0)))
                kind = MetaboliteKind.GLYCAN if c_code.startswith(b"G") else MetaboliteKind.SMALL_MOLECULE
                n_in, n_out = len(in_rxn_sets[u]), len(out_rxn_sets[u])
                if c_code in Pathways.UBIQUITOUS_COFACTORS:
                    role = MetaboliteRole.COFACTOR
                elif u in donor_nodes and n_in == 0:
                    role = MetaboliteRole.DONOR
                elif n_in == 0 and n_out > 0:
                    role = MetaboliteRole.PRECURSOR
                elif n_in > 0 and n_out == 0:
                    role = MetaboliteRole.PRODUCT
                else:
                    role = MetaboliteRole.INTERMEDIATE
                all_node_types.append(
                    MetaboliteNode.pack(mol_id=mol_id, kind=kind, role=role, is_branch_point=(n_in > 1 or n_out > 1))
                )
            node_offsets_list.append(len(all_node_types))

        total_nodes = len(all_node_types)
        node_offsets = np.array(node_offsets_list, dtype=np.uint32)
        if total_nodes == 0:
            node_types = Types.EMPTY_U32
            edge_indptr = Types.ZERO_INDPTR_U32
            edge_targets = Types.EMPTY_U32
            edge_types = Types.EMPTY_U32
            coords_2d = Types.EMPTY_COORDS_2D
        else:
            node_types = np.array(all_node_types, dtype=np.uint32)
            coords_2d = np.array(all_coords, dtype=np.float32).reshape(total_nodes, 2)
            if all_edge_u:
                edge_indptr, edge_targets, edge_types = Pathways._coo_to_csr(
                    total_nodes,
                    np.array(all_edge_u, dtype=np.uint32),
                    np.array(all_edge_v, dtype=np.uint32),
                    np.array(all_edge_et, dtype=np.uint32),
                    expand_undirected=True,
                )
            else:
                edge_indptr = np.zeros(total_nodes + 1, dtype=np.uint32)
                edge_targets = Types.EMPTY_U32
                edge_types = Types.EMPTY_U32

        names_raw = np.array(pw_names, dtype="S")
        names_arr = names_raw if names_raw.dtype.itemsize > 0 else names_raw.astype("|S1")
        cpd_arr = np.array(global_cpds, dtype="S") if global_cpds else Types.EMPTY_BYTES
        catalog = ReactionCatalog.from_dnf(
            reaction_codes=global_rxn_codes,
            reaction_complexes=global_rxn_complexes,
        )
        unique_pathways = Pathways(
            node_types=node_types,
            node_offsets=node_offsets,
            edge_indptr=edge_indptr,
            edge_targets=edge_targets,
            edge_types=edge_types,
            coords_2d=coords_2d,
            codes=uniq,
            names=names_arr,
            compound_codes=cpd_arr,
            reactions=catalog,
        )
        if len(inv) == len(uniq) and np.array_equal(inv, np.arange(len(uniq), dtype=np.int32)):
            return unique_pathways
        return unique_pathways[inv]
