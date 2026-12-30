r"""Streaming and batch client for the [UniProt](https://www.uniprot.org/) REST API.

Queries the public UniProt REST service for curated Swiss-Prot and TrEMBL prokaryotic protein
entries (P0A7V0, dnaA, recA), UniRef sequence clusters, and UniParc archive entries.

[`UniProtClient`][baclib.client.uniprot.UniProtClient] selects the search endpoint when
`limit <= 500` for fast server-side caps and switches to the stream endpoint for larger or
unbounded queries. [FASTA](https://en.wikipedia.org/wiki/FASTA_format) streams feed directly
into [`FastaReader`][baclib.io.fasta.FastaReader] in constant memory, while TSV metadata
payloads parse directly from UTF-8 bytes into [`UniProtEntries`][baclib.client.uniprot.UniProtEntries].

No API key is required.

Examples:
    Parse a UniProt TSV response buffer offline into `UniProtEntries`:

    ```python
    from baclib.client.uniprot import UniProtEntries

    tsv = (
        b"Entry\tEntry Name\tReviewed\tProtein names\tGene Names\tOrganism\tOrganism (ID)\tLength\tFragment\tSequence\n"
        b"P0A7V0\tRS2_ECOLI\treviewed\tSmall ribosomal subunit protein uS2\trpsB\tEscherichia coli\t83333\t5\t\tMATVS\n"
    )
    entries = UniProtEntries.from_tsv_bytes(tsv)
    assert len(entries) == 1
    assert entries[0].accession == b"P0A7V0"
    assert entries[0].reviewed is True
    assert bytes(entries[0].seq) == b"MATVS"
    ```

    Fetch reviewed bacterial protein entries and sequences over the network:

    <!-- live-network -->
    ```python
    from baclib.client.uniprot import UniProtClient

    with UniProtClient() as client:
        entries = client.fetch_entries(["P0A7V0"])
        seqs = client.search_seqs("gene:dnaA AND taxonomy_id:83333 AND reviewed:true", limit=5)
        assert len(entries) == 1
        assert len(seqs) >= 1
    ```
"""

from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib.arrow import Arrow
from baclib.client.base import Client
from baclib.hashing import KeyedBase
from baclib.io.fasta import FastaReader
from baclib.io.tabular import TabularReader, TabularSpec
from baclib.seq.models import Seq, Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


class UniProtEntry(View["UniProtEntries"]):
    """Row view for a [UniProt](https://www.uniprot.org/) record in [`UniProtEntries`][baclib.client.uniprot.UniProtEntries].

    Attributes:
        accession: Primary accession (for example P0A7V0, UniRef90 cluster ID, or UniParc UPI).
        id: Entry name or cluster identifier (for example RS2_ECOLI).
        protein_name: Recommended protein or cluster name.
        gene_names: Space-delimited deduplicated gene symbols.
        organism_name: Source organism name.
        organism_id: First NCBI Taxonomy ID associated with the entry (0 if absent).
        length: Amino-acid sequence length in residues.
        reviewed: `True` for curated Swiss-Prot entries, `False` for TrEMBL or unreviewed entries.
        is_fragment: Whether the entry is annotated as a sequence fragment.
    """

    __slots__ = ()
    _batch: UniProtEntries

    accession = Column("accessions", bytes)
    id = Column("ids", bytes)
    protein_name = Column("protein_names", bytes)
    gene_names = Column("gene_names", bytes)
    organism_name = Column("organism_names", bytes)
    organism_id = Column("organism_ids", int)
    length = Column("lengths", int)
    reviewed = Column("reviewed", bool)
    is_fragment = Column("is_fragment", bool)

    def __init__(
        self,
        accession: bytes = b"",
        id: bytes = b"",
        protein_name: bytes = b"",
        gene_names: bytes = b"",
        organism_name: bytes = b"",
        organism_id: int = 0,
        length: int = 0,
        reviewed: bool = False,
        is_fragment: bool = False,
        seq: Types.UInt8Array | bytes = b"",
    ) -> None:
        seq_arr = (
            np.frombuffer(seq, dtype=np.uint8).copy()
            if isinstance(seq, (bytes, bytearray, memoryview))
            else np.asarray(seq, dtype=np.uint8)
        )
        eff_len = int(length) if int(length) > 0 else len(seq_arr)
        seq_id = accession or id
        self._bind_row(
            accessions=accession,
            ids=id,
            protein_names=protein_name,
            gene_names=gene_names,
            organism_names=organism_name,
            organism_ids=int(organism_id),
            lengths=eff_len,
            reviewed=bool(reviewed),
            is_fragment=bool(is_fragment),
            sequences=Seqs.from_row(ids=seq_id, seqs=seq_arr, offsets=0, lengths=len(seq_arr)),
        )

    @property
    def record(self) -> Seq:
        """[`Seq`][baclib.seq.models.Seq] view for this entry."""
        return self._batch.sequences[self._index]

    @property
    def seq(self) -> Types.UInt8Array:
        """Zero-copy ASCII sequence array view."""
        return self._batch.sequences[self._index].seq


class UniProtEntries(Batch[UniProtEntry], KeyedBase):
    """Columnar batch of [UniProt](https://www.uniprot.org/) metadata with embedded sequences.

    Attributes:
        accessions: Primary accessions.
        ids: Entry or cluster identifiers.
        protein_names: Protein or cluster descriptions.
        gene_names: Space-separated gene names.
        organism_names: Organism names.
        organism_ids: Primary NCBI Taxonomy IDs.
        lengths: Residue lengths.
        reviewed: Flags indicating Swiss-Prot reviewed records.
        is_fragment: Flags indicating partial or fragment entries.
        sequences: Embedded [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 by row index.
    """

    _key_field: ClassVar[str] = "accessions"
    accessions: Types.BytesArray
    ids: Types.BytesArray
    protein_names: Types.BytesArray
    gene_names: Types.BytesArray
    organism_names: Types.BytesArray
    organism_ids: Types.Int32Array
    lengths: Types.Int32Array
    reviewed: Types.BoolArray
    is_fragment: Types.BoolArray
    sequences: Seqs

    @staticmethod
    def _lower_bytes_array(arr: Types.BytesArray) -> Types.BytesArray:
        if len(arr) == 0:
            return arr
        w = max(int(arr.dtype.itemsize), 1)
        u8 = np.ascontiguousarray(arr).view(np.uint8).copy()
        upper = (u8 >= 65) & (u8 <= 90)
        u8[upper] += 32
        return u8.view(f"|S{w}").reshape(len(arr))

    @classmethod
    def from_tsv_bytes(cls, raw: bytes, *, limit: int | None = None) -> Self:
        r"""Parse a [UniProt](https://www.uniprot.org/) TSV byte buffer directly into `UniProtEntries`.

        Uses [`TabularReader.parse_columns`][baclib.io.tabular.TabularReader.parse_columns] in
        [Rust](https://www.rust-lang.org/) to parse standard columns across UniProtKB, UniRef,
        and UniParc exports and construct embedded [`Seqs`][baclib.seq.models.Seqs] zero-copy.

        Args:
            raw: Raw tab-delimited response bytes including the header row.
            limit: Maximum number of data rows to parse.

        Returns:
            [`UniProtEntries`][baclib.client.uniprot.UniProtEntries] batch (empty when `raw`
            contains fewer than two lines or `limit <= 0`).

        Examples:
            ```python
            from baclib.client.uniprot import UniProtEntries

            tsv = b"Entry\tReviewed\tLength\tSequence\nP0A7V0\treviewed\t4\tmatv\n"
            batch = UniProtEntries.from_tsv_bytes(tsv)
            assert batch[0].accession == b"P0A7V0"
            assert bytes(batch[0].seq) == b"MATV"
            ```
        """
        if not raw or (limit is not None and limit <= 0):
            return cls.empty()

        hdr_line, sep, body = raw.partition(b"\n")
        if not sep or not body.strip():
            return cls.empty()

        headers = [h.strip().lower() for h in hdr_line.rstrip(b"\r").split(b"\t")]
        col_map: dict[bytes, int] = {h: idx for idx, h in enumerate(headers)}

        acc_col = next(
            (col_map[k] for k in (b"entry", b"cluster id", b"uniparc id", b"accession", b"upi") if k in col_map),
            0,
        )
        id_col = next((col_map[k] for k in (b"entry name", b"id", b"cluster id", b"uniparc id") if k in col_map), -1)
        rev_col = col_map.get(b"reviewed", -1)
        pname_col = next(
            (col_map[k] for k in (b"protein names", b"cluster name", b"protein_name", b"name") if k in col_map),
            -1,
        )
        gene_col = next((col_map[k] for k in (b"gene names", b"gene_names", b"genes") if k in col_map), -1)
        org_col = next((col_map[k] for k in (b"organism", b"organisms", b"organism_name") if k in col_map), -1)
        tax_col = next(
            (col_map[k] for k in (b"organism (id)", b"organism ids", b"organism_id", b"taxid") if k in col_map),
            -1,
        )
        len_col = col_map.get(b"length", -1)
        frag_col = col_map.get(b"fragment", -1)
        seq_col = col_map.get(b"sequence", -1)

        specs: list[TabularSpec] = [TabularSpec.col(acc_col, bytes, optional=True)]
        slots: dict[str, int] = {}
        for name, c_idx, spec_fn in (
            ("id", id_col, lambda c: TabularSpec.col(c, bytes, optional=True)),
            ("pname", pname_col, lambda c: TabularSpec.col(c, bytes, optional=True)),
            ("gene", gene_col, lambda c: TabularSpec.col(c, bytes, optional=True)),
            ("org", org_col, lambda c: TabularSpec.col(c, bytes, optional=True)),
            ("tax", tax_col, lambda c: TabularSpec.col(c, np.int32, optional=True, default_int=0, first_token=True)),
            ("len", len_col, lambda c: TabularSpec.col(c, np.int32, optional=True, default_int=-1, first_token=True)),
            ("rev", rev_col, lambda c: TabularSpec.col(c, bytes, optional=True)),
            ("frag", frag_col, lambda c: TabularSpec.col(c, bytes, optional=True)),
            ("seq", seq_col, lambda c: TabularSpec.col(c, TabularSpec.RAGGED, optional=True, upper=True)),
        ):
            if c_idx >= 0:
                slots[name] = len(specs)
                specs.append(spec_fn(c_idx))

        n_rows, _, cols = TabularReader.parse_columns(
            body, specs, sep=b"\t", skip_header=False, min_cols=1, comment_prefixes=(), limit=limit
        )
        if n_rows == 0:
            return cls.empty()

        acc_arr: Types.BytesArray = cols[0]
        keep = acc_arr != b""
        if not bool(np.any(keep)):
            return cls.empty()

        empty_b = np.full(n_rows, b"", dtype="|S1")
        id_arr = cols[slots["id"]] if "id" in slots else acc_arr
        if "id" in slots:
            id_arr = np.where(id_arr != b"", id_arr, acc_arr)
        pname_arr = cols[slots["pname"]] if "pname" in slots else empty_b
        if "gene" in slots:
            raw_genes = cols[slots["gene"]]
            gene_arr = np.array([b" ".join(dict.fromkeys(g.split())) for g in raw_genes.tolist()], dtype="S")
        else:
            gene_arr = empty_b
        org_arr = cols[slots["org"]] if "org" in slots else empty_b
        tax_arr = (
            np.maximum(cols[slots["tax"]], 0).astype(np.int32) if "tax" in slots else np.zeros(n_rows, dtype=np.int32)
        )

        if "seq" in slots:
            s_tape, s_offs, s_lens = cols[slots["seq"]]
            seqs = Seqs(ids=acc_arr, seqs=s_tape, offsets=s_offs, lengths=s_lens)
        else:
            seqs = Seqs(
                ids=acc_arr,
                seqs=Types.EMPTY_U8,
                offsets=np.zeros(n_rows, dtype=np.int32),
                lengths=np.zeros(n_rows, dtype=np.int32),
            )
        if "len" in slots:
            raw_len = cols[slots["len"]]
            len_arr = np.where(raw_len >= 0, raw_len, seqs.lengths).astype(np.int32)
        else:
            len_arr = seqs.lengths

        if "rev" in slots:
            low_rev = cls._lower_bytes_array(cols[slots["rev"]])
            rev_arr = (low_rev == b"reviewed") | (low_rev == b"true") | (low_rev == b"1")
        else:
            rev_arr = np.zeros(n_rows, dtype=np.bool_)
        if "frag" in slots:
            low_frag = cls._lower_bytes_array(cols[slots["frag"]])
            frag_arr = (
                (low_frag == b"fragment") | (low_frag == b"fragments") | (low_frag == b"true") | (low_frag == b"1")
            )
        else:
            frag_arr = np.zeros(n_rows, dtype=np.bool_)

        batch = cls(
            accessions=acc_arr,
            ids=id_arr,
            protein_names=pname_arr,
            gene_names=gene_arr,
            organism_names=org_arr,
            organism_ids=tax_arr,
            lengths=len_arr,
            reviewed=rev_arr,
            is_fragment=frag_arr,
            sequences=seqs,
        )
        return batch if bool(np.all(keep)) else batch[keep]


class UniProtClient(Client):
    """Streaming and batch HTTP client for the [UniProt](https://www.uniprot.org/) REST API.

    Targets UniProtKB, UniRef, and UniParc endpoints. Uses the search endpoint when
    `limit <= 500` for bounded low-latency queries and switches to the stream endpoint when
    `limit > 500` or `limit is None`, feeding raw binary streams directly into
    [`FastaReader`][baclib.io.fasta.FastaReader] and
    [`UniProtEntries.from_tsv_bytes`][baclib.client.uniprot.UniProtEntries.from_tsv_bytes].

    Attributes:
        DEFAULT_BASE_URL: Default UniProt REST API root URL.
        DEFAULT_TSV_FIELDS: Mapping from database slug to the default comma-separated `fields`
            list requested by [`search_entries`][baclib.client.uniprot.UniProtClient.search_entries].

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.uniprot import UniProtClient

        with UniProtClient() as client:
            batch = client.search_entries("gene:recA AND reviewed:true AND taxonomy_id:83333", limit=5)
            assert len(batch) >= 1
        ```
    """

    type Database = Literal["uniprotkb", "uniref", "uniparc"]

    DEFAULT_BASE_URL: ClassVar[str] = "https://rest.uniprot.org"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-uniprot-client/0.1"
    DEFAULT_TIMEOUT: ClassVar[float] = 40.0
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 4
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.05
    DEFAULT_TSV_FIELDS: ClassVar[dict[str, str]] = {
        "uniprotkb": "accession,id,reviewed,protein_name,gene_names,organism_name,organism_id,length,fragment,sequence",
        "uniref": "id,name,organism,organism_id,length,sequence",
        "uniparc": "upi,organism,organism_id,length,sequence",
    }
    _MAX_SEARCH_SIZE: ClassVar[int] = 500

    def __init__(self, *, base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(base_url=base_url, **kwargs)

    @staticmethod
    def _format_query(
        query: str,
        database: Database,
        include_fragments: bool,
    ) -> str:
        """Normalize a [UniProt](https://www.uniprot.org/) query, appending `AND fragment:false` for UniProtKB when requested."""
        if not (q := query.strip()):
            raise ValueError("UniProt query must not be empty.")
        if database == "uniprotkb" and not include_fragments and "fragment:" not in q.lower():
            return f"({q}) AND fragment:false"
        return q

    def _build_fasta_request(
        self,
        query: str,
        *,
        database: Database,
        limit: int | None,
        include_fragments: bool,
        compressed: bool,
        include_isoform: bool = False,
    ) -> tuple[str, dict[str, str]]:
        """Resolve the search or stream endpoint and query parameters for [FASTA](https://en.wikipedia.org/wiki/FASTA_format) retrieval."""
        formatted_query = self._format_query(query, database, include_fragments)
        use_search = limit is not None and 0 < limit <= self._MAX_SEARCH_SIZE
        endpoint = f"{database}/search" if use_search else f"{database}/stream"
        params: dict[str, str] = {
            "query": formatted_query,
            "format": "fasta",
        }
        if use_search and limit is not None:
            params["size"] = str(limit)
        if compressed:
            params["compressed"] = "true"
        if database == "uniprotkb" and include_isoform:
            params["includeIsoform"] = "true"
        return endpoint, params

    @staticmethod
    def _accession_field(database: Database) -> str:
        match database:
            case "uniprotkb":
                return "accession"
            case "uniref":
                return "id"
            case _:
                return "upi"

    def stream_seqs(
        self,
        query: str,
        *,
        database: Database = "uniprotkb",
        include_fragments: bool = False,
        compressed: bool = False,
        include_isoform: bool = False,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> FastaReader:
        """Open a streaming [`FastaReader`][baclib.io.fasta.FastaReader] over matching [UniProt](https://www.uniprot.org/) protein sequences.

        Streams [FASTA](https://en.wikipedia.org/wiki/FASTA_format) bytes through
        [`Client.stream_reader`][baclib.client.base.Client.stream_reader] directly into
        [`FastaReader`][baclib.io.fasta.FastaReader], decompressing gzip responses when
        `compressed=True`. Use as a context manager (`with client.stream_seqs(...) as reader:`)
        and consume via `reader.iter_batches()`, `reader.load(limit=...)`, or scalar iteration.

        Args:
            query: UniProt query expression (for example `"gene:dnaA AND reviewed:true"`).
            database: Target UniProt database.
            include_fragments: If `False` on UniProtKB, appends `AND fragment:false` unless
                `query` already filters on `fragment:`.
            compressed: If `True`, request gzip-compressed FASTA and decompress on the fly.
            include_isoform: If `True` on UniProtKB, include splice and isoform sequences.
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, normalize residue bytes to ASCII uppercase.

        Returns:
            Context-managed [`FastaReader`][baclib.io.fasta.FastaReader] streaming sequences
            directly from the HTTP socket.

        Raises:
            ValueError: If `query` is empty or whitespace-only.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.uniprot import UniProtClient

            with UniProtClient() as client, client.stream_seqs("accession:P0A7V0") as reader:
                seqs = reader.load(limit=1)
                assert len(seqs) == 1
            ```
        """
        endpoint, params = self._build_fasta_request(
            query,
            database=database,
            limit=None,
            include_fragments=include_fragments,
            compressed=compressed,
            include_isoform=include_isoform,
        )
        stream = self.stream_reader(
            "GET",
            endpoint,
            params=params,
            headers={"Accept": "text/plain; format=fasta"},
            allow_404=True,
            decompress=True,
        )
        try:
            return FastaReader(stream, truncate_id=truncate_id, uppercase=uppercase)
        except BaseException:
            stream.close()
            raise

    def search_seqs(
        self,
        query: str,
        *,
        database: Database = "uniprotkb",
        limit: int | None = 200,
        include_fragments: bool = False,
        compressed: bool = False,
        include_isoform: bool = False,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Search [UniProt](https://www.uniprot.org/) protein [FASTA](https://en.wikipedia.org/wiki/FASTA_format) sequences into `Seqs`.

        Args:
            query: UniProt query expression.
            database: Target UniProt database.
            limit: Maximum number of sequences to retrieve (`None` streams all matches).
            include_fragments: If `False` on UniProtKB, excludes annotated fragments.
            compressed: If `True`, request gzip-compressed responses.
            include_isoform: If `True` on UniProtKB, include isoform sequences.
            truncate_id: If `True`, truncate FASTA headers at the first whitespace character.
            uppercase: If `True`, convert residue bytes to ASCII uppercase.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch (empty when `limit <= 0` or no records match).

        Raises:
            ValueError: If `query` is empty or whitespace-only.
        """
        if limit is not None and limit <= 0:
            return Seqs.empty()

        if limit is not None and limit <= self._MAX_SEARCH_SIZE:
            endpoint, params = self._build_fasta_request(
                query,
                database=database,
                limit=limit,
                include_fragments=include_fragments,
                compressed=compressed,
                include_isoform=include_isoform,
            )
            raw = self.get_bytes(
                endpoint,
                params=params,
                headers={"Accept": "text/plain; format=fasta"},
                allow_404=True,
                decompress=True,
            )
            return FastaReader.parse_bytes(raw, truncate_id=truncate_id, uppercase=uppercase, limit=limit)

        with self.stream_seqs(
            query,
            database=database,
            include_fragments=include_fragments,
            compressed=compressed,
            include_isoform=include_isoform,
            truncate_id=truncate_id,
            uppercase=uppercase,
        ) as reader:
            return reader.load(limit=limit)

    @staticmethod
    def _normalize_fasta_ids(ids: Types.BytesArray) -> Types.BytesArray:
        if len(ids) == 0:
            return ids
        offs, lens, tape = Arrow.unpack_fixed_bytes(ids, strip=True)
        if not bool(np.any(tape == 124)):
            return Arrow.pack_bytes(offs, lens, tape)
        out_offs = offs.copy()
        out_lens = lens.copy()
        for i in range(len(offs)):
            s, ln = int(offs[i]), int(lens[i])
            seg = tape[s : s + ln]
            pipes = np.flatnonzero(seg == 124)
            if len(pipes) >= 2:
                out_offs[i] = s + int(pipes[0]) + 1
                out_lens[i] = int(pipes[1]) - int(pipes[0]) - 1
            elif len(pipes) == 1:
                out_offs[i] = s + int(pipes[0]) + 1
                out_lens[i] = ln - int(pipes[0]) - 1
        return Arrow.pack_bytes(out_offs, out_lens, tape)

    def fetch_seqs(
        self,
        accessions: Types.BytesArray | UniProtEntries,
        *,
        database: Database = "uniprotkb",
        batch_size: int = 200,
        uppercase: bool = True,
    ) -> Seqs:
        """Batch-fetch [UniProt](https://www.uniprot.org/) protein sequences aligned 1-to-1 with `accessions`.

        Returns `accessions.sequences` directly when passed an existing
        [`UniProtEntries`][baclib.client.uniprot.UniProtEntries] batch. Otherwise deduplicates
        accessions, fetches grouped FASTA chunks concurrently, normalizes `sp|ACC|NAME` headers
        to canonical accessions, and scatters 1-to-1 back to input order.

        Args:
            accessions: 1D `BytesArray` of accessions or a [`UniProtEntries`][baclib.client.uniprot.UniProtEntries]
                batch.
            database: Target UniProt database.
            batch_size: Maximum unique accessions per grouped search request.
            uppercase: If `True`, convert residue bytes to ASCII uppercase.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch aligned 1-to-1 with `accessions`.

        Raises:
            TypeError: If `accessions` is neither `UniProtEntries` nor a 1D `BytesArray`.
            KeyError: If any accession is missing from the UniProt response.
        """
        if isinstance(accessions, UniProtEntries):
            return accessions.sequences
        uniq, inv = self.unique_bytes(accessions, label="UniProt accession")
        if len(uniq) == 0:
            return Seqs.empty()

        key_field = self._accession_field(database)

        async def _fetch_chunk(chunk: Types.BytesArray) -> bytes:
            clause = " OR ".join(tok.decode("utf-8") for tok in chunk.tolist())
            params = {
                "query": f"{key_field}:({clause})",
                "format": "fasta",
                "size": str(self._MAX_SEARCH_SIZE),
                "compressed": "true",
            }
            return await self.aget_bytes(
                f"{database}/search",
                params=params,
                headers={"Accept": "text/plain; format=fasta"},
                allow_404=True,
                decompress=True,
            )

        raw_chunks = [c for c in self.map_batches(uniq, min(max(1, int(batch_size)), 250), _fetch_chunk) if c.strip()]
        if not raw_chunks:
            raise KeyError(f"UniProt sequence {bytes(uniq[0])!r} not found.")
        seqs = FastaReader.parse_bytes(b"\n".join(raw_chunks), truncate_id=True, uppercase=uppercase)
        seqs = seqs.replace(ids=self._normalize_fasta_ids(seqs.ids))
        return self.scatter_keyed(seqs, uniq, inv, label="UniProt")

    def search_entries(
        self,
        query: str,
        *,
        database: Database = "uniprotkb",
        limit: int | None = 25,
        include_fragments: bool = False,
        compressed: bool = False,
    ) -> UniProtEntries:
        """Search [UniProt](https://www.uniprot.org/) metadata records via TSV into `UniProtEntries`.

        Args:
            query: UniProt query expression.
            database: Target UniProt database.
            limit: Maximum number of records to return (`None` streams all matches).
            include_fragments: If `False` on UniProtKB, appends `AND fragment:false`.
            compressed: If `True`, request gzip-compressed TSV payloads.

        Returns:
            [`UniProtEntries`][baclib.client.uniprot.UniProtEntries] batch containing metadata
            columns and embedded [`Seqs`][baclib.seq.models.Seqs].

        Raises:
            ValueError: If `query` is empty or whitespace-only.
        """
        if limit is not None and limit <= 0:
            return UniProtEntries.empty()
        formatted_query = self._format_query(query, database, include_fragments)
        use_search = limit is not None and limit <= self._MAX_SEARCH_SIZE
        endpoint = f"{database}/search" if use_search else f"{database}/stream"
        params: dict[str, str] = {
            "query": formatted_query,
            "format": "tsv",
            "fields": self.DEFAULT_TSV_FIELDS[database],
        }
        if use_search and limit is not None:
            params["size"] = str(limit)
        if compressed:
            params["compressed"] = "true"

        headers = {"Accept": "text/plain; format=tsv"}
        if not use_search and limit is not None:
            buf = bytearray()
            newlines = 0
            need = int(limit) + 1
            with self.stream_reader(
                "GET",
                endpoint,
                params=params,
                headers=headers,
                allow_404=True,
                decompress=True,
            ) as raw_stream:
                while chunk := raw_stream.read(65536):
                    buf.extend(chunk)
                    newlines += chunk.count(b"\n")
                    if newlines >= need:
                        break
            raw = bytes(buf)
        else:
            raw = self.get_bytes(
                endpoint,
                params=params,
                headers=headers,
                allow_404=True,
                decompress=True,
            )
        return UniProtEntries.from_tsv_bytes(raw, limit=limit)

    def fetch_entries(
        self,
        accessions: Types.BytesArray,
        *,
        database: Database = "uniprotkb",
        batch_size: int = 200,
    ) -> UniProtEntries:
        """Batch-fetch [UniProt](https://www.uniprot.org/) entries aligned 1-to-1 with `accessions`.

        Deduplicates accessions, queries grouped chunks concurrently with gzip compression, and
        scatters entries back 1-to-1 with `accessions`.

        Args:
            accessions: 1D `BytesArray` of accessions.
            database: Target UniProt database.
            batch_size: Maximum unique accessions per grouped request.

        Returns:
            [`UniProtEntries`][baclib.client.uniprot.UniProtEntries] batch aligned 1-to-1 with
            `accessions`.

        Raises:
            TypeError: If `accessions` is not a 1D `BytesArray`.
            KeyError: If any accession is missing from the UniProt response.

        Examples:
            <!-- live-network -->
            ```python
            import numpy as np
            from baclib.client.uniprot import UniProtClient

            with UniProtClient() as client:
                entries = client.fetch_entries(np.array([b"P0A7V0", b"P0A7V3"]))
                assert len(entries) == 2
            ```
        """
        uniq, inv = self.unique_bytes(accessions, label="UniProt accession")
        if len(uniq) == 0:
            return UniProtEntries.empty()

        key_field = self._accession_field(database)
        tsv_fields = self.DEFAULT_TSV_FIELDS[database]

        async def _fetch_chunk(chunk: Types.BytesArray) -> UniProtEntries:
            clause = " OR ".join(tok.decode("utf-8") for tok in chunk.tolist())
            params = {
                "query": f"{key_field}:({clause})",
                "format": "tsv",
                "fields": tsv_fields,
                "size": str(self._MAX_SEARCH_SIZE),
                "compressed": "true",
            }
            raw = await self.aget_bytes(
                f"{database}/search",
                params=params,
                headers={"Accept": "text/plain; format=tsv"},
                allow_404=True,
                decompress=True,
            )
            return UniProtEntries.from_tsv_bytes(raw)

        batches = [b for b in self.map_batches(uniq, min(max(1, int(batch_size)), 250), _fetch_chunk) if len(b) > 0]
        if not batches:
            raise KeyError(f"UniProt entry {bytes(uniq[0])!r} not found.")
        entries = batches[0] if len(batches) == 1 else UniProtEntries.concat(batches)
        return self.scatter_keyed(entries, uniq, inv, label="UniProt")
