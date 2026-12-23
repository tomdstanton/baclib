r"""Binary-first KEGG REST API client, SoA flatfile/TSV models, and pathway graph hydration.

Queries the public KEGG REST API (`https://rest.kegg.jp`) for KEGG Orthology (`KO`, e.g.
`K02847`), metabolic reactions (`R00200`), compounds (`C00031`), pathways (`map00010`),
modules (`M00001`), organism lists (`/list/genome` enriched with BRITE `br:br08601`), gene
sequences (`aaseq`/`ntseq`), cross-database ID conversions (`conv`), links (`link`), and
KGML/Module metabolic graph construction into CSR [`Pathways`][baclib.graph.pathway.Pathways].

No API key is required for academic REST access. [`KeggClient`][baclib.client.kegg.KeggClient]
enforces KEGG's documented batch limits (at most 10 entries per `/get` call and 100 per
`/list`, `/conv`, or `/link` call) with conservative default pacing (`polite_delay=0.35` s,
`max_concurrency=3`) and automatic exponential retries on HTTP `403`, `429`, and `5xx`.

Examples:
    Parse KEGG 2-column TSV and flatfile payloads offline into SoA batches:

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

    Query KEGG orthology definitions, sequences, and metabolic pathway graphs over the network:

    <!-- live-network -->
    ```python
    from baclib.client.kegg import KeggClient

    with KeggClient() as client:
        entries = client.fetch_entries(["K02847"])
        links = client.link("pathway", ["ko:K02847"])
        pathways = client.fetch_pathways(["M00001"], include_cofactors=False)
        assert len(entries) == 1
        assert len(links) >= 0
        assert len(pathways) == 1
    ```
"""

import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib.client.base import Client
from baclib.graph.pathway import (
    MetaboliteKind,
    MetaboliteNode,
    MetaboliteRole,
    Pathway,
    Pathways,
    ReactionCatalog,
    ReactionEdge,
    TransitionRole,
)
from baclib.hashing import KeyedBase
from baclib.io.fasta import FastaReader
from baclib.seq.models import Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


# 1. Two-Column TSV Records (list / find / conv / link) ----------------------------------------------------------------
class KeggPair(View["KeggPairs"]):
    r"""Zero-copy scalar cursor for a 2-column KEGG TSV row (`source \t target`).

    Attributes:
        source: First tab-delimited column bytes (identifier or source key).
        target: Second tab-delimited column bytes (description, target ID, or `b""`).
    """

    __slots__ = ()
    _batch: KeggPairs

    source = Column("sources", bytes)
    target = Column("targets", bytes)

    def __init__(self, source: bytes, target: bytes) -> None:
        self._bind_row(sources=source, targets=target)


class KeggPairs(Batch[KeggPair]):
    """Contiguous Structure-of-Arrays (SoA) batch of 2-column KEGG TSV pairs.

    Returned by [`KeggClient.list_entries`][baclib.client.kegg.KeggClient.list_entries],
    [`KeggClient.find`][baclib.client.kegg.KeggClient.find],
    [`KeggClient.conv`][baclib.client.kegg.KeggClient.conv], and
    [`KeggClient.link`][baclib.client.kegg.KeggClient.link].

    Attributes:
        sources: 1D fixed-width byte array of left-column tokens.
        targets: 1D fixed-width byte array of right-column tokens or descriptions.
    """

    sources: Types.BytesArray
    targets: Types.BytesArray

    @classmethod
    def from_tsv_bytes(cls, payloads: bytes | Iterable[bytes]) -> Self:
        r"""Parse one or more raw 2-column tab-delimited KEGG buffers into `KeggPairs`.

        Args:
            payloads: Single TSV byte buffer or iterable of TSV byte chunks separated by
                `\t` and newlines.

        Returns:
            Contiguous [`KeggPairs`][baclib.client.kegg.KeggPairs] SoA batch (empty when no
            non-blank rows are present).
        """
        chunks = (payloads,) if isinstance(payloads, bytes) else payloads
        src_list: list[bytes] = []
        dst_list: list[bytes] = []
        for chunk in chunks:
            if not chunk:
                continue
            for line in chunk.splitlines():
                if not (stripped := line.strip()):
                    continue
                col0, sep, col1 = stripped.partition(b"\t")
                if c0 := col0.strip():
                    src_list.append(c0)
                    dst_list.append(col1.strip() if sep else b"")
        if not src_list:
            return cls.empty()
        return cls(sources=np.array(src_list, dtype="S"), targets=np.array(dst_list, dtype="S"))


# 2. Organism Records (/list/genome + /get/br:br08601) -----------------------------------------------------------------
class KeggOrganism(View["KeggOrganisms"]):
    """Zero-copy scalar cursor for a KEGG organism entry in [`KeggOrganisms`][baclib.client.kegg.KeggOrganisms].

    Attributes:
        t_number: KEGG genome T-number identifier bytes (e.g. `b"T00007"`).
        org_code: 3- or 4-letter KEGG organism code bytes (e.g. `b"eco"`).
        species_name: Organism/strain display name bytes.
        phylogeny: Semicolon-delimited taxonomic lineage from BRITE `br:br08601`, or `b""`.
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
    """Contiguous Structure-of-Arrays (SoA) batch of KEGG organisms from `/list/genome`.

    Attributes:
        t_numbers: 1D fixed-width byte array of KEGG T-numbers (`T#####`).
        org_codes: 1D fixed-width byte array of KEGG organism codes (`eco`, `bsu`, etc.).
        species_names: 1D fixed-width byte array of organism names.
        phylogenies: 1D fixed-width byte array of `;`-delimited taxonomic hierarchies.
    """

    _key_field: ClassVar[str] = "org_codes"
    t_numbers: Types.BytesArray
    org_codes: Types.BytesArray
    species_names: Types.BytesArray
    phylogenies: Types.BytesArray

    @staticmethod
    def _parse_brite_phylogenies(brite_raw: bytes) -> dict[bytes, bytes]:
        """Parse KEGG BRITE `br:br08601` organism hierarchy bytes into an `org_code -> phylogeny` map."""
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

    @classmethod
    def from_tsv_bytes(cls, raw: bytes, *, brite_raw: bytes = b"") -> Self:
        r"""Parse `/list/genome` or legacy `/list/organism` TSV bytes into `KeggOrganisms`.

        Args:
            raw: Raw TSV bytes returned by `/list/genome` (2-column) or `/list/organism`
                (4-column).
            brite_raw: Optional raw bytes from `/get/br:br08601` used to populate `phylogenies`
                when the primary table omits taxonomic lineage columns.

        Returns:
            Contiguous [`KeggOrganisms`][baclib.client.kegg.KeggOrganisms] batch.

        Examples:
            ```python
            from baclib.client.kegg import KeggOrganisms

            raw = b"gn:T00007\teco, K-12 MG1655; Escherichia coli K-12 MG1655\n"
            orgs = KeggOrganisms.from_tsv_bytes(raw)
            assert orgs[0].t_number == b"T00007"
            assert orgs[0].org_code == b"eco"
            ```
        """
        if not raw:
            return cls.empty()
        brite_map = cls._parse_brite_phylogenies(brite_raw) if brite_raw else {}
        t_list, code_list, name_list, phylo_list = [], [], [], []
        for line in raw.splitlines():
            if not (stripped := line.strip()):
                continue
            match stripped.split(b"\t"):
                case [col0, col1, col2, *rest]:
                    t_num = col0.strip().removeprefix(b"gn:")
                    code, species, phylo = col1.strip(), col2.strip(), (rest[0].strip() if rest else b"")
                case [col0, col1]:
                    t_num = col0.strip().removeprefix(b"gn:")
                    rhs = col1.strip()
                    if b";" in rhs:
                        code_part, _, name_part = rhs.partition(b";")
                        code, species = code_part.partition(b",")[0].strip(), name_part.strip()
                    else:
                        code, species = t_num, rhs
                    phylo = b""
                case _:
                    continue
            if not t_num or not code:
                continue
            t_list.append(t_num)
            code_list.append(code)
            name_list.append(species)
            phylo_list.append(phylo or brite_map.get(code, b""))

        if not t_list:
            return cls.empty()
        return cls(
            t_numbers=np.array(t_list, dtype="S"),
            org_codes=np.array(code_list, dtype="S"),
            species_names=np.array(name_list, dtype="S"),
            phylogenies=np.array(phylo_list, dtype="S"),
        )


# 3. Flatfile Entry Records (/get/<dbentries>) -------------------------------------------------------------------------
class KeggEntry(View["KeggEntries"]):
    """Zero-copy scalar cursor for a parsed KEGG flatfile record in [`KeggEntries`][baclib.client.kegg.KeggEntries].

    Attributes:
        entry_id: Primary KEGG entry identifier (e.g. `b"K02847"`, `b"R00200"`, `b"map00010"`).
        division: Trailing tokens from the `ENTRY` line (e.g. `b"KO"`, `b"Reaction"`).
        names: Semicolon-delimited deduplicated tokens parsed from the `NAME` section.
        definition: Space-joined text from the `DEFINITION` section.
        organism: First line of the `ORGANISM` section, if present.
        orthology: Newline-joined lines from the `ORTHOLOGY` section.
        pathways: Newline-joined lines from the `PATHWAY` section.
        dblinks: Newline-joined lines from the `DBLINKS` section.
        raw: Complete unparsed flatfile block bytes preceding the `///` delimiter.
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
    """Contiguous Structure-of-Arrays (SoA) batch of parsed KEGG flatfile records.

    Attributes:
        entry_ids: 1D fixed-width byte array of primary entry identifiers.
        divisions: 1D fixed-width byte array of KEGG entry division labels.
        names: 1D fixed-width byte array of `;`-delimited entry names/symbols.
        definitions: 1D fixed-width byte array of functional definitions.
        organisms: 1D fixed-width byte array of organism lines.
        orthologies: 1D fixed-width byte array of `ORTHOLOGY` section blocks.
        pathways: 1D fixed-width byte array of `PATHWAY` section blocks.
        dblinks: 1D fixed-width byte array of `DBLINKS` cross-reference blocks.
        raws: 1D fixed-width byte array of full raw flatfile blocks.
    """

    _key_field: ClassVar[str] = "entry_ids"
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
        """Parse one or more `///`-delimited KEGG flatfile buffers into `KeggEntries`.

        Args:
            payloads: Single flatfile byte buffer or iterable of flatfile byte chunks returned
                by `/get/<dbentries>`.

        Returns:
            Contiguous [`KeggEntries`][baclib.client.kegg.KeggEntries] batch skipping blocks
            without an `ENTRY` header.
        """
        chunks = (payloads,) if isinstance(payloads, bytes) else payloads
        id_l, div_l, name_l, def_l, org_l, orth_l, path_l, dbl_l, raw_l = [], [], [], [], [], [], [], [], []
        for chunk in chunks:
            if not chunk:
                continue
            for block in chunk.split(b"///"):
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
    """Binary-first HTTP client for the KEGG REST API (`info`, `list`, `find`, `get`, `conv`, `link`).

    Supports raw REST primitives as well as higher-level SoA loaders for flatfile records
    ([`fetch_entries`][baclib.client.kegg.KeggClient.fetch_entries]), nucleotide/protein
    sequences ([`fetch_seqs`][baclib.client.kegg.KeggClient.fetch_seqs]), and
    reconstructed metabolic graphs ([`fetch_pathways`][baclib.client.kegg.KeggClient.fetch_pathways]).

    Attributes:
        DEFAULT_BASE_URL: Default KEGG REST API root URL (`https://rest.kegg.jp`).

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.kegg import KeggClient

        with KeggClient() as client:
            ko_entries = client.fetch_entries(["K02847", "K00844"])
            seqs = client.fetch_seqs(["eco:b0002"], seq_type="aaseq")
            assert len(ko_entries) == 2
            assert len(seqs) == 1
        ```
    """

    type GetOption = Literal["aaseq", "ntseq", "image", "image2x", "conf", "kgml", "json"]
    type FindOption = Literal["formula", "exact_mass", "mol_weight", "nop"]

    DEFAULT_BASE_URL: ClassVar[str] = "https://rest.kegg.jp"
    _MAX_GET_BATCH: ClassVar[int] = 10
    _MAX_QUERY_BATCH: ClassVar[int] = 100

    def __init__(
        self,
        base_url: str | bytes = DEFAULT_BASE_URL,
        *,
        timeout: float = 30.0,
        max_concurrency: int = 3,
        polite_delay: float = 0.35,
        max_retries: int = 4,
        retry_backoff: float = 1.5,
        retry_statuses: Iterable[int] = (403, 429, 500, 502, 503, 504),
        recorder: Any | None = None,
        user_agent: str | bytes = "baclib-kegg-client/0.1",
        **kwargs: Any,
    ) -> None:
        headers = dict(kwargs.pop("headers", None) or {})
        headers.setdefault("Accept", "text/plain, */*")
        super().__init__(
            base_url=base_url,
            user_agent=user_agent,
            timeout=timeout,
            max_concurrency=max_concurrency,
            polite_delay=polite_delay,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            retry_statuses=retry_statuses,
            recorder=recorder,
            headers=headers,
            **kwargs,
        )

    @staticmethod
    def _clean_token(val: Client.IdLike) -> bytes:
        if isinstance(val, bytes):
            return val.strip()
        if isinstance(val, str):
            return val.strip().encode("utf-8")
        return bytes(val).strip()

    @classmethod
    def _normalize_entries(cls, entries: Client.IdInput | Types.BytesArray) -> list[bytes]:
        if isinstance(entries, (bytes, str, np.bytes_)):
            raw_items: Iterable[Any] = (cls._clean_token(entries),)
        elif isinstance(entries, np.ndarray):
            raw_items = entries.tolist()
        else:
            raw_items = entries
        return list(
            dict.fromkeys(
                clean
                for item in raw_items
                if (b_item := cls._clean_token(item))
                for sub in b_item.split(b"+")
                if (clean := sub.strip())
            )
        )

    @staticmethod
    def _quote_token(token: bytes) -> str:
        return urllib.parse.quote_from_bytes(token, safe=b":_.-")

    def _batched_get_bytes(
        self,
        op: str,
        ids: Sequence[bytes],
        *,
        prefix: bytes = b"",
        suffix: str | bytes = "",
        batch_size: int,
    ) -> list[bytes]:
        if not ids:
            return []
        prefix_str = self._quote_token(prefix.strip(b"/")) if prefix.strip(b"/") else ""
        suffix_bytes = self._clean_token(suffix).strip(b"/") if suffix else b""
        suffix_str = self._quote_token(suffix_bytes) if suffix_bytes else ""

        async def _fetch_chunk(chunk: Sequence[bytes]) -> bytes:
            joined = "+".join(self._quote_token(x) for x in chunk)
            parts = [p for p in (op, prefix_str, joined, suffix_str) if p]
            res = await self.aget_bytes("/".join(parts), allow_404=True)
            return res if res.strip() else b""

        return [raw for raw in self.map_batches(ids, batch_size, _fetch_chunk, label=f"KEGG {op}") if raw]

    # Core REST Operations (`info`, `list`, `find`, `get`, `conv`, `link`) ---------------------------------------------
    def info(self, database: Client.IdLike = b"kegg") -> bytes:
        """Fetch release version and entry statistics via `/info/{database}`.

        Translates legacy `b"organism"` requests to `b"genome"` automatically.

        Args:
            database: KEGG database slug (e.g. `b"kegg"`, `b"ko"`, `b"pathway"`, `b"eco"`).

        Returns:
            Raw plain-text statistics bytes, or `b""` on HTTP 404.

        Raises:
            ValueError: If `database` is empty or whitespace-only.
        """
        if not (db := self._clean_token(database)):
            raise ValueError("KEGG database name must not be empty.")
        return self.get_bytes(f"info/{self._quote_token(b'genome' if db == b'organism' else db)}", allow_404=True)

    def list_entries(
        self, target: Client.IdInput | Types.BytesArray, *, org: Client.IdLike | None = None, batch_size: int = 100
    ) -> KeggPairs:
        """List entries in a KEGG database or resolve metadata for explicit entry IDs via `/list`.

        Args:
            target: Single KEGG database name (e.g. `"pathway"`, `"ko"`, `"eco"`), `+`-joined
                entry list, sequence of entry IDs, or 1D `BytesArray`.
            org: Optional KEGG organism code scoping `/list/{target}/{org}` (e.g.
                `target="pathway", org="eco"`).
            batch_size: Maximum entry IDs batched per `/list` request (capped at 100).

        Returns:
            Contiguous [`KeggPairs`][baclib.client.kegg.KeggPairs] batch of `(entry_id, label)`.

        Raises:
            ValueError: If a single `target` token is empty.
        """
        if isinstance(target, (bytes, str, np.bytes_)):
            clean_t = self._clean_token(target)
            if b"+" not in clean_t:
                if not clean_t:
                    raise ValueError("KEGG list target must not be empty.")
                org_b = self._clean_token(org) if org is not None else b""
                if not org_b and clean_t == b"organism":
                    clean_t = b"genome"
                ep = (
                    f"list/{self._quote_token(clean_t)}/{self._quote_token(org_b)}"
                    if org_b
                    else f"list/{self._quote_token(clean_t)}"
                )
                return KeggPairs.from_tsv_bytes(self.get_bytes(ep, allow_404=True))

        chunks = self._batched_get_bytes(
            "list", self._normalize_entries(target), batch_size=min(batch_size, self._MAX_QUERY_BATCH)
        )
        return KeggPairs.from_tsv_bytes(chunks)

    def list_organisms(self, *, include_phylogeny: bool = True) -> KeggOrganisms:
        """Fetch all KEGG genomes/organisms via `/list/genome`, optionally enriched with phylogeny.

        Args:
            include_phylogeny: If `True`, concurrently fetch `/get/br:br08601` to populate
                semicolon-delimited taxonomic lineages in `phylogenies`.

        Returns:
            Contiguous [`KeggOrganisms`][baclib.client.kegg.KeggOrganisms] SoA batch.
        """
        if include_phylogeny:
            genome_raw, brite_raw = self.map_concurrent(
                lambda ep: self.get_bytes(ep, allow_404=True), ("list/genome", "get/br:br08601")
            )
            return KeggOrganisms.from_tsv_bytes(genome_raw, brite_raw=brite_raw)
        return KeggOrganisms.from_tsv_bytes(self.get_bytes("list/genome", allow_404=True))

    def find(self, database: Client.IdLike, query: Client.IdLike, *, option: FindOption | None = None) -> KeggPairs:
        """Search a KEGG database by keyword, formula, or molecular mass via `/find`.

        Args:
            database: Target KEGG database (e.g. `"ko"`, `"compound"`, `"reaction"`, `"genes"`).
            query: Search string, chemical formula, or numeric range.
            option: Optional KEGG `/find` qualifier (`"formula"`, `"exact_mass"`,
                `"mol_weight"`, or `"nop"`).

        Returns:
            Contiguous [`KeggPairs`][baclib.client.kegg.KeggPairs] batch of matching entries.

        Raises:
            ValueError: If `database` or `query` is empty.
        """
        db, q = self._clean_token(database), self._clean_token(query)
        if not db or not q:
            raise ValueError("KEGG database and query must not be empty.")
        endpoint = f"find/{self._quote_token(db)}/{urllib.parse.quote_from_bytes(q)}"
        if option is not None:
            endpoint = f"{endpoint}/{urllib.parse.quote(option)}"
        return KeggPairs.from_tsv_bytes(self.get_bytes(endpoint, allow_404=True))

    def get(
        self, dbentries: Client.IdInput | Types.BytesArray, *, option: GetOption | None = None, batch_size: int = 10
    ) -> bytes:
        """Fetch raw `/get/<dbentries>[/<option>]` payload bytes in KEGG-compliant batches.

        Args:
            dbentries: Single entry ID, `+`-delimited string, sequence of IDs, or 1D `BytesArray`.
            option: Optional output format suffix (`"aaseq"`, `"ntseq"`, `"image"`, `"image2x"`,
                `"conf"`, `"kgml"`, or `"json"`).
            batch_size: Maximum entry IDs per `/get` request (clamped to `[1, 10]`).

        Returns:
            Newline-concatenated raw bytes across all batches, or `b""` when `dbentries` is empty.
        """
        ids = self._normalize_entries(dbentries)
        if not ids:
            return b""
        eff_batch = min(max(1, int(batch_size)), self._MAX_GET_BATCH)
        return b"\n".join(self._batched_get_bytes("get", ids, suffix=option or "", batch_size=eff_batch))

    def _pair_operation(
        self,
        op: Literal["conv", "link"],
        target_db: Client.IdLike,
        source: Client.IdInput | Types.BytesArray,
        *,
        batch_size: int = 100,
    ) -> KeggPairs:
        if not (t_db := self._clean_token(target_db)):
            raise ValueError("target_db must not be empty.")
        if isinstance(source, (bytes, str, np.bytes_)):
            s_clean = self._clean_token(source)
            if b"+" not in s_clean:
                if not s_clean:
                    return KeggPairs.empty()
                return KeggPairs.from_tsv_bytes(
                    self.get_bytes(f"{op}/{self._quote_token(t_db)}/{self._quote_token(s_clean)}", allow_404=True)
                )
        chunks = self._batched_get_bytes(
            op, self._normalize_entries(source), prefix=t_db, batch_size=min(batch_size, self._MAX_QUERY_BATCH)
        )
        return KeggPairs.from_tsv_bytes(chunks)

    def conv(
        self, target_db: Client.IdLike, source: Client.IdInput | Types.BytesArray, *, batch_size: int = 100
    ) -> KeggPairs:
        """Convert identifiers between KEGG and external databases via `/conv/{target_db}/{source}`.

        Args:
            target_db: Target database namespace (e.g. `"uniprot"`, `"ncbi-proteinid"`, `"eco"`).
            source: Source database namespace or one or more prefixed entry IDs.
            batch_size: Maximum entry IDs per request (capped at 100).

        Returns:
            Contiguous [`KeggPairs`][baclib.client.kegg.KeggPairs] mapping source to target IDs.

        Raises:
            ValueError: If `target_db` is empty.
        """
        return self._pair_operation("conv", target_db, source, batch_size=batch_size)

    def link(
        self, target_db: Client.IdLike, source: Client.IdInput | Types.BytesArray, *, batch_size: int = 100
    ) -> KeggPairs:
        """Retrieve cross-database relationships via `/link/{target_db}/{source}`.

        Args:
            target_db: Target KEGG database (e.g. `"pathway"`, `"ko"`, `"reaction"`, `"enzyme"`).
            source: Source KEGG database name or one or more entry IDs.
            batch_size: Maximum entry IDs per request (capped at 100).

        Returns:
            Contiguous [`KeggPairs`][baclib.client.kegg.KeggPairs] of linked `(source, target)`
            identifiers.

        Raises:
            ValueError: If `target_db` is empty.
        """
        return self._pair_operation("link", target_db, source, batch_size=batch_size)

    # High-Level Domain Helpers ----------------------------------------------------------------------------------------
    def fetch_entries(
        self,
        dbentries: Client.IdInput | Types.BytesArray,
        *,
        allow_missing: bool = False,
        batch_size: int = 10,
    ) -> KeggEntries:
        """Fetch and parse one or more KEGG flatfile records into a `KeggEntries` batch.

        Args:
            dbentries: Single KEGG entry ID, sequence of IDs, or 1D `BytesArray` (e.g.
                `["K02847", "R00200"]`).
            allow_missing: If `False` (default), raise `KeyError` when any requested entry is
                missing from the response; if `True`, silently skip missing entries.
            batch_size: Maximum entries requested per `/get` call (clamped to `[1, 10]`).

        Returns:
            Contiguous [`KeggEntries`][baclib.client.kegg.KeggEntries] SoA batch.

        Raises:
            KeyError: If any entry is missing while `allow_missing=False`.
        """
        ids = self._normalize_entries(dbentries)
        if not ids:
            return KeggEntries.empty()
        eff_batch = min(max(1, int(batch_size)), self._MAX_GET_BATCH)
        entries = KeggEntries.from_flatfile_bytes(self._batched_get_bytes("get", ids, batch_size=eff_batch))
        if not allow_missing:
            found: set[bytes] = set()
            for eid in entries.entry_ids.tolist():
                low = bytes(eid).strip().lower()
                if low:
                    found.add(low)
                    found.add(self._strip_kegg_prefix(low))
            missing = [
                req.decode("utf-8", errors="ignore")
                for req in ids
                if req.lower() not in found and self._strip_kegg_prefix(req.lower()) not in found
            ]
            self._check_missing(missing, label="KEGG entry", allow_missing=False)
        return entries

    def fetch_seqs(
        self,
        dbentries: Client.IdInput | Types.BytesArray,
        *,
        seq_type: Literal["aaseq", "ntseq"] = "aaseq",
        allow_missing: bool = False,
        batch_size: int = 10,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Fetch amino-acid (`aaseq`) or nucleotide (`ntseq`) FASTA sequences into `Seqs`.

        Args:
            dbentries: One or more KEGG gene identifiers (e.g. `["eco:b0002", "eco:b0003"]`).
            seq_type: Sequence alphabet suffix (`"aaseq"` for protein, `"ntseq"` for DNA).
            allow_missing: If `False` (default), raise `KeyError` when any requested identifier
                returns no FASTA sequence; if `True`, silently skip missing identifiers.
            batch_size: Maximum entries requested per `/get` call (clamped to `[1, 10]`).
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, normalize sequence bytes to ASCII uppercase.

        Returns:
            Contiguous [`Seqs`][baclib.seq.models.Seqs] batch.

        Raises:
            KeyError: If any sequence is missing while `allow_missing=False`.
        """
        ids = self._normalize_entries(dbentries)
        if not ids:
            return Seqs.empty()
        raw_fasta = self.get(ids, option=seq_type, batch_size=batch_size)
        seqs = (
            Seqs.empty()
            if not raw_fasta
            else FastaReader.parse_bytes(raw_fasta, truncate_id=truncate_id, uppercase=uppercase)
        )
        if not allow_missing:
            found: set[bytes] = set()
            for sid in seqs.ids.tolist():
                low = bytes(sid).strip().lower()
                if low:
                    found.add(low)
                    found.add(self._strip_kegg_prefix(low))
            missing = [
                req.decode("utf-8", errors="ignore")
                for req in ids
                if req.lower() not in found and self._strip_kegg_prefix(req.lower()) not in found
            ]
            self._check_missing(missing, label="KEGG sequence", allow_missing=False)
        return seqs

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
        """Parse KEGG KGML XML bytes via `xml.etree.ElementTree` into `(compound_coords_2d, kgml_reactions)`."""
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
        pathway_ids: Client.IdInput | Types.BytesArray,
        *,
        include_cofactors: bool = True,
        allow_missing: bool = False,
        batch_size: int = 10,
    ) -> Pathways:
        """Fetch and synthesize CSR metabolic `Pathways` graphs from KEGG Pathway or Module IDs.

        Combines KEGG flatfile entries, KGML reaction/layout XML (preferring `rn#####` then
        `ko#####` for `map#####` reference maps), `REACTION` equations, `RCLASS` main reactant
        pairs, and KO DNF catalyst complexes into [`Pathways`][baclib.graph.pathway.Pathways].

        Args:
            pathway_ids: One or more KEGG pathway (`"map00010"`, `"eco00010"`) or module
                (`"M00001"`) identifiers.
            include_cofactors: If `True`, retain ubiquitous cofactors (ATP, NAD, H2O, etc.)
                tagged as `TransitionRole.COFACTOR` and expand reactions using full `EQUATION`
                stoichiometry; if `False`, filter out ubiquitous cofactors.
            allow_missing: If `False` (default), raise `KeyError` when any requested pathway or
                module ID is missing; if `True`, silently skip missing IDs.
            batch_size: Maximum entry IDs requested per `/get` call (clamped to `[1, 10]`).

        Returns:
            CSR-backed [`Pathways`][baclib.graph.pathway.Pathways] batch with 2D coordinates,
            metabolite roles, and DNF reaction-catalyst catalogs.

        Raises:
            KeyError: If any pathway or module ID is missing while `allow_missing=False`.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.kegg import KeggClient

            with KeggClient() as client:
                pathways = client.fetch_pathways(["map00010"], include_cofactors=False)
                assert len(pathways) == 1
                assert pathways[0].code == b"map00010"
            ```
        """
        if not (raw_ids := self._normalize_entries(pathway_ids)) or not (
            clean_pw_ids := [p for pid in raw_ids if (p := self._strip_kegg_prefix(pid))]
        ):
            return Pathways.empty()

        pw_entries = self.fetch_entries(clean_pw_ids, allow_missing=allow_missing, batch_size=batch_size)
        entry_by_id: dict[bytes, KeggEntry] = {self._strip_kegg_prefix(e.entry_id): e for e in pw_entries}

        map_pids = [p for p in clean_pw_ids if not (p.startswith(b"M") and len(p) == 6 and p[1:].isdigit())]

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
                dict[bytes, tuple[float, float]], list[tuple[bytes, bool, list[bytes], list[bytes], list[list[bytes]]]]
            ],
        ] = {}
        seen_rxns: dict[bytes, None] = {}
        for pid, kgml_raw in self.map_concurrent(_fetch_one_kgml, map_pids):
            if kgml_raw:
                coords_map, kgml_rxns = self._parse_kgml_bytes(kgml_raw)
                kgml_by_pw[pid] = (coords_map, kgml_rxns)
                for r_code, _, _, _, _ in kgml_rxns:
                    seen_rxns.setdefault(r_code, None)

        for pid in clean_pw_ids:
            if (ent := entry_by_id.get(pid)) is not None and (rxn_sec := self._raw_section(ent.raw, b"REACTION")):
                for line in rxn_sec.splitlines():
                    if toks := line.strip().split():
                        for r_tok in toks[0].split(b","):
                            if (r_code := self._strip_kegg_prefix(r_tok)).startswith(b"R") and len(r_code) == 6:
                                seen_rxns.setdefault(r_code, None)

        rxn_entries_map: dict[bytes, KeggEntry] = (
            {
                self._strip_kegg_prefix(re_item.entry_id): re_item
                for re_item in self.fetch_entries(list(seen_rxns), batch_size=batch_size)
            }
            if seen_rxns
            else {}
        )

        built_pathways: list[Pathway] = []
        for pid in clean_pw_ids:
            ent = entry_by_id.get(pid)
            pw_name = ent.names if ent is not None else b""
            coords_map, kgml_rxns = kgml_by_pw.get(pid, ({}, []))

            mod_dnf_steps = [
                step_dnf
                for def_line in (ent.definition.splitlines() if (ent is not None and ent.definition) else ())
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
            elif ent is not None and (ent_rxn_sec := self._raw_section(ent.raw, b"REACTION")):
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

            local_cpds: list[bytes] = []
            cpd_to_local: dict[bytes, int] = {}
            in_rxn_sets: dict[int, set[int]] = {}
            out_rxn_sets: dict[int, set[int]] = {}
            donor_nodes: set[int] = set()
            rxn_codes_out: list[bytes] = []
            rxn_complexes_out: list[list[list[bytes]]] = []
            edges_out: list[ReactionEdge] = []

            for r_code, is_dir, is_spont, subs_list, prods_list, main_pairs, dnf_list in pw_rxn_records:
                if not include_cofactors:
                    subs_list = [(c, st) for c, st in subs_list if c not in Pathways.UBIQUITOUS_COFACTORS]
                    prods_list = [(c, st) for c, st in prods_list if c not in Pathways.UBIQUITOUS_COFACTORS]
                if not subs_list or not prods_list:
                    continue
                rxn_idx = len(rxn_codes_out)
                rxn_codes_out.append(r_code)
                rxn_complexes_out.append(dnf_list)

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
                            out_rxn_sets[u].add(rxn_idx)
                            in_rxn_sets[v].add(rxn_idx)
                        edges_out.append(
                            ReactionEdge(
                                u,
                                v,
                                reaction_id=rxn_idx,
                                transition_role=t_role,
                                stoichiometry=s_stoich,
                                is_spontaneous=is_spont,
                                directed=is_dir,
                                weight=1,
                            )
                        )

            nodes_out: list[MetaboliteNode] = []
            coords_arr = np.zeros((len(local_cpds), 2), dtype=np.float32)
            for u, c_code in enumerate(local_cpds):
                if c_code in coords_map:
                    coords_arr[u, 0], coords_arr[u, 1] = coords_map[c_code]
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
                nodes_out.append(MetaboliteNode(u, kind=kind, role=role, is_branch_point=(n_in > 1 or n_out > 1)))

            built_pathways.append(
                Pathway(
                    nodes=nodes_out,
                    edges=edges_out,
                    code=pid,
                    name=pw_name,
                    coords_2d=coords_arr,
                    compound_codes=local_cpds,
                    reactions=ReactionCatalog.from_dnf(
                        reaction_codes=rxn_codes_out,
                        reaction_complexes=rxn_complexes_out,
                    ),
                )
            )

        return Pathways.from_list(built_pathways)
