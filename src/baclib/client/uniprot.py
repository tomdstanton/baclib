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

import io
from collections.abc import Iterator, Sequence
from itertools import islice
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib.client.base import Client
from baclib.hashing import KeyedBase
from baclib.io.fasta import FastaReader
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
    def _parse_first_int(raw: bytes, default: int = 0) -> int:
        """Parse the first integer token from a byte slice (handling semicolon-separated taxIDs)."""
        return int(cleaned) if (cleaned := raw.split(b";", 1)[0].strip()).isdigit() else default

    @classmethod
    def from_tsv_bytes(cls, raw: bytes, *, limit: int | None = None) -> Self:
        r"""Parse a [UniProt](https://www.uniprot.org/) TSV byte buffer directly into `UniProtEntries`.

        Maps standard column headers across UniProtKB, UniRef, and UniParc TSV exports,
        uppercases embedded sequences, and parses directly from bytes without intermediate Python
        string decoding.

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

        lines = raw.splitlines()
        if len(lines) < 2:
            return cls.empty()

        headers = [h.strip().lower() for h in lines[0].split(b"\t")]
        col_map: dict[bytes, int] = {h: idx for idx, h in enumerate(headers)}

        acc_col = next(
            (col_map[k] for k in (b"entry", b"cluster id", b"uniparc id", b"accession", b"upi") if k in col_map),
            0,
        )
        id_col = next(
            (col_map[k] for k in (b"entry name", b"id", b"cluster id", b"uniparc id") if k in col_map),
            acc_col,
        )
        rev_col = col_map.get(b"reviewed", -1)
        pname_col = next(
            (col_map[k] for k in (b"protein names", b"cluster name", b"protein_name", b"name") if k in col_map),
            -1,
        )
        gene_col = next(
            (col_map[k] for k in (b"gene names", b"gene_names", b"genes") if k in col_map),
            -1,
        )
        org_col = next(
            (col_map[k] for k in (b"organism", b"organisms", b"organism_name") if k in col_map),
            -1,
        )
        tax_col = next(
            (col_map[k] for k in (b"organism (id)", b"organism ids", b"organism_id", b"taxid") if k in col_map),
            -1,
        )
        len_col = col_map.get(b"length", -1)
        frag_col = col_map.get(b"fragment", -1)
        seq_col = col_map.get(b"sequence", -1)

        acc_list: list[bytes] = []
        id_list: list[bytes] = []
        pname_list: list[bytes] = []
        gene_list: list[bytes] = []
        org_list: list[bytes] = []
        tax_list: list[int] = []
        len_list: list[int] = []
        rev_list: list[bool] = []
        frag_list: list[bool] = []
        seq_parts: list[bytes] = []

        data_lines = lines[1 : 1 + int(limit)] if limit is not None else lines[1:]

        for line in data_lines:
            if not line.strip():
                continue
            cols = line.split(b"\t")
            if acc_col >= (n_cols := len(cols)) or not (acc := cols[acc_col].strip()):
                continue
            ent_id = cols[id_col].strip() if 0 <= id_col < n_cols else acc
            pname = cols[pname_col].strip() if 0 <= pname_col < n_cols else b""
            gnames = b" ".join(dict.fromkeys(cols[gene_col].split())) if 0 <= gene_col < n_cols else b""
            oname = cols[org_col].strip() if 0 <= org_col < n_cols else b""
            tax_id = max(0, cls._parse_first_int(cols[tax_col], 0)) if 0 <= tax_col < n_cols else 0

            seq_raw = Seqs.normalize_seq_bytes(cols[seq_col], uppercase=True) if 0 <= seq_col < n_cols else b""
            seq_len = cls._parse_first_int(cols[len_col], len(seq_raw)) if 0 <= len_col < n_cols else len(seq_raw)
            if seq_len < 0:
                seq_len = len(seq_raw)

            is_rev = 0 <= rev_col < n_cols and cols[rev_col].strip().lower() in (b"reviewed", b"true", b"1")
            is_frag = 0 <= frag_col < n_cols and cols[frag_col].strip().lower() in (
                b"fragment",
                b"fragments",
                b"true",
                b"1",
            )

            acc_list.append(acc)
            id_list.append(ent_id or acc)
            pname_list.append(pname)
            gene_list.append(gnames)
            org_list.append(oname)
            tax_list.append(tax_id)
            len_list.append(seq_len)
            rev_list.append(is_rev)
            frag_list.append(is_frag)
            seq_parts.append(seq_raw)

        if not acc_list:
            return cls.empty()

        acc_arr = np.array(acc_list, dtype="S")
        return cls(
            accessions=acc_arr,
            ids=np.array(id_list, dtype="S"),
            protein_names=np.array(pname_list, dtype="S"),
            gene_names=np.array(gene_list, dtype="S"),
            organism_names=np.array(org_list, dtype="S"),
            organism_ids=np.array(tax_list, dtype=np.int32),
            lengths=np.array(len_list, dtype=np.int32),
            reviewed=np.array(rev_list, dtype=np.bool_),
            is_fragment=np.array(frag_list, dtype=np.bool_),
            sequences=Seqs.from_parts(acc_arr, seq_parts),
        )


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
    DEFAULT_TSV_FIELDS: ClassVar[dict[str, str]] = {
        "uniprotkb": "accession,id,reviewed,protein_name,gene_names,organism_name,organism_id,length,fragment,sequence",
        "uniref": "id,name,organism,organism_id,length,sequence",
        "uniparc": "upi,organism,organism_id,length,sequence",
    }
    _MAX_SEARCH_SIZE: ClassVar[int] = 500

    def __init__(
        self,
        base_url: str | bytes = DEFAULT_BASE_URL,
        *,
        timeout: float = 40.0,
        max_concurrency: int = 4,
        polite_delay: float = 0.05,
        recorder: Any | None = None,
        user_agent: str | bytes = "baclib-uniprot-client/0.1",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            base_url=base_url,
            user_agent=user_agent,
            timeout=timeout,
            max_concurrency=max_concurrency,
            polite_delay=polite_delay,
            recorder=recorder,
            **kwargs,
        )

    @classmethod
    def _format_query(
        cls,
        query: str | bytes,
        database: Database,
        include_fragments: bool,
    ) -> str:
        """Normalize a [UniProt](https://www.uniprot.org/) query, appending `AND fragment:false` for UniProtKB when requested."""
        if not (q := cls.to_str(query).strip()):
            raise ValueError("UniProt query must not be empty.")
        if database == "uniprotkb" and not include_fragments and "fragment:" not in q.lower():
            return f"({q}) AND fragment:false"
        return q

    def _build_fasta_request(
        self,
        query: str | bytes,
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
        query: str | bytes,
        *,
        database: Database = "uniprotkb",
        limit: int | None = None,
        include_fragments: bool = False,
        compressed: bool = False,
        include_isoform: bool = False,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Iterator[Seq]:
        """Stream matching [UniProt](https://www.uniprot.org/) protein sequences in constant memory.

        Streams [FASTA](https://en.wikipedia.org/wiki/FASTA_format) bytes through
        [`Client.stream_reader`][baclib.client.base.Client.stream_reader] and
        [`FastaReader`][baclib.io.fasta.FastaReader], decompressing gzip responses when
        `compressed=True`.

        Args:
            query: UniProt query expression (for example `"gene:dnaA AND reviewed:true"`).
            database: Target UniProt database.
            limit: Maximum number of [`Seq`][baclib.seq.models.Seq] records to yield.
            include_fragments: If `False` on UniProtKB, appends `AND fragment:false` unless
                `query` already filters on `fragment:`.
            compressed: If `True`, request gzip-compressed FASTA and decompress on the fly.
            include_isoform: If `True` on UniProtKB, include splice and isoform sequences.
            truncate_id: If `True`, keep only the first whitespace-delimited FASTA header token.
            uppercase: If `True`, normalize residue bytes to ASCII uppercase.

        Yields:
            Individual [`Seq`][baclib.seq.models.Seq] records parsed from the UniProt FASTA stream.

        Raises:
            ValueError: If `query` is empty or whitespace-only.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.uniprot import UniProtClient

            with UniProtClient() as client:
                records = list(client.stream_seqs("accession:P0A7V0", limit=1))
                assert len(records) == 1
            ```
        """
        if limit is not None and limit <= 0:
            return
        endpoint, params = self._build_fasta_request(
            query,
            database=database,
            limit=limit,
            include_fragments=include_fragments,
            compressed=compressed,
            include_isoform=include_isoform,
        )
        with (
            self.stream_reader(
                "GET",
                endpoint,
                params=params,
                headers={"Accept": "text/plain; format=fasta"},
                allow_404=True,
                decompress=True,
            ) as stream,
            FastaReader(stream, truncate_id=truncate_id, uppercase=uppercase) as reader,
        ):
            records: Iterator[Seq] = islice(reader, limit) if limit is not None else reader
            yield from records

    def search_seqs(
        self,
        query: str | bytes,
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

        endpoint, params = self._build_fasta_request(
            query,
            database=database,
            limit=limit,
            include_fragments=include_fragments,
            compressed=compressed,
            include_isoform=include_isoform,
        )
        if limit is not None and limit <= self._MAX_SEARCH_SIZE:
            raw = self.get_bytes(
                endpoint,
                params=params,
                headers={"Accept": "text/plain; format=fasta"},
                allow_404=True,
                decompress=True,
            )
            return FastaReader.parse_bytes(raw, truncate_id=truncate_id, uppercase=uppercase, limit=limit)

        with (
            self.stream_reader(
                "GET",
                endpoint,
                params=params,
                headers={"Accept": "text/plain; format=fasta"},
                allow_404=True,
                decompress=True,
            ) as stream,
            FastaReader(stream, truncate_id=truncate_id, uppercase=uppercase) as reader,
        ):
            return reader.load(limit=limit)

    def fetch_seqs(
        self,
        accessions: Client.IdInput | Types.BytesArray,
        *,
        database: Database = "uniprotkb",
        allow_missing: bool = False,
        compressed: bool = False,
        include_isoform: bool = False,
        truncate_id: bool = True,
        uppercase: bool = True,
    ) -> Seqs:
        """Batch-fetch [UniProt](https://www.uniprot.org/) [FASTA](https://en.wikipedia.org/wiki/FASTA_format) sequences by accession into `Seqs`.

        Deduplicates accessions and queries chunks of 100 using OR-joined accession predicates,
        retaining fragments so explicitly requested accessions are not dropped.

        Args:
            accessions: One or more accessions.
            database: Target UniProt database.
            allow_missing: If `True`, skip missing accessions instead of raising `KeyError`.
            compressed: If `True`, request gzip-compressed responses.
            include_isoform: If `True` on UniProtKB, include isoform sequences.
            truncate_id: If `True`, truncate FASTA headers at the first whitespace character.
            uppercase: If `True`, convert residue bytes to ASCII uppercase.

        Returns:
            [`Seqs`][baclib.seq.models.Seqs] batch.

        Raises:
            KeyError: If any accession is missing while `allow_missing=False`.
        """
        if not (clean_accs := self._normalize_tokens(accessions)):
            return Seqs.empty()

        key_field = self._accession_field(database)

        def _fetch_chunk(chunk: Sequence[str]) -> Seqs:
            query = " OR ".join(f"{key_field}:{acc}" for acc in chunk)
            return self.search_seqs(
                query,
                database=database,
                limit=None if include_isoform else len(chunk),
                include_fragments=True,
                compressed=compressed,
                include_isoform=include_isoform,
                truncate_id=truncate_id,
                uppercase=uppercase,
            )

        batches = [b for b in self.map_batches(clean_accs, 100, _fetch_chunk, label="UniProt FASTA") if len(b) > 0]
        result = batches[0] if len(batches) == 1 else (Seqs.concat(batches) if batches else Seqs.empty())
        if not allow_missing:
            found: set[str] = set()
            for raw_id in result.ids.tolist():
                sid = raw_id.decode("utf-8", errors="ignore").strip().lower()
                for part in sid.split("|"):
                    if part:
                        found.add(part)
                        found.add(part.partition("-")[0])
                        found.add(part.partition(".")[0])
            missing = [
                acc for acc in clean_accs if acc.lower() not in found and acc.lower().partition("-")[0] not in found
            ]
            self._check_missing(missing, label="UniProt", allow_missing=False)
        return result

    def search_entries(
        self,
        query: str | bytes,
        *,
        database: Database = "uniprotkb",
        limit: int = 25,
        include_fragments: bool = False,
        compressed: bool = False,
        fields: Sequence[str | bytes] | None = None,
    ) -> UniProtEntries:
        """Search [UniProt](https://www.uniprot.org/) metadata records via TSV into `UniProtEntries`.

        Args:
            query: UniProt query expression.
            database: Target UniProt database.
            limit: Maximum number of records to return.
            include_fragments: If `False` on UniProtKB, appends `AND fragment:false`.
            compressed: If `True`, request gzip-compressed TSV payloads.
            fields: UniProt return-field names overriding `DEFAULT_TSV_FIELDS[database]`.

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
        resolved_fields = (
            ",".join(s for f in fields if (s := self.to_str(f).strip()))
            if fields
            else self.DEFAULT_TSV_FIELDS.get(database, self.DEFAULT_TSV_FIELDS["uniprotkb"])
        )
        params: dict[str, str] = {
            "query": formatted_query,
            "format": "tsv",
            "fields": resolved_fields,
        }
        if use_search and limit is not None:
            params["size"] = str(limit)
        if compressed:
            params["compressed"] = "true"

        headers = {"Accept": "text/plain; format=tsv"}
        if not use_search and limit is not None:
            collected: list[bytes] = []
            with self.stream_reader(
                "GET",
                endpoint,
                params=params,
                headers=headers,
                allow_404=True,
                decompress=True,
            ) as raw_stream:
                reader: Any = io.BufferedReader(raw_stream) if isinstance(raw_stream, io.RawIOBase) else raw_stream
                try:
                    has_header = False
                    for raw_line in reader:
                        if raw_line.strip():
                            collected.append(raw_line)
                            has_header = True
                            break
                    if has_header:
                        n_rows = 0
                        for raw_line in reader:
                            if raw_line.strip():
                                collected.append(raw_line)
                                n_rows += 1
                                if n_rows >= limit:
                                    break
                finally:
                    if reader is not raw_stream:
                        reader.detach()
            raw = b"".join(collected)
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
        accessions: Client.IdInput | Types.BytesArray,
        *,
        database: Database = "uniprotkb",
        fields: Sequence[str | bytes] | None = None,
        allow_missing: bool = False,
    ) -> UniProtEntries:
        """Batch-fetch [UniProt](https://www.uniprot.org/) entries by accession into `UniProtEntries`.

        Deduplicates accessions and queries chunks of 100 using OR-joined accession predicates,
        retaining fragments so explicitly requested accessions are never silently dropped.

        Args:
            accessions: One or more accessions.
            database: Target UniProt database.
            fields: UniProt TSV return-field names overriding `DEFAULT_TSV_FIELDS[database]`.
            allow_missing: If `True`, skip missing accessions instead of raising `KeyError`.

        Returns:
            Concatenated [`UniProtEntries`][baclib.client.uniprot.UniProtEntries] batch.

        Raises:
            KeyError: If any accession is missing while `allow_missing=False`.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.uniprot import UniProtClient

            with UniProtClient() as client:
                entries = client.fetch_entries(["P0A7V0", "P0A7V3"])
                assert len(entries) == 2
            ```
        """
        if not (clean_accs := self._normalize_tokens(accessions)):
            return UniProtEntries.empty()

        key_field = self._accession_field(database)

        def _fetch_chunk(chunk: Sequence[str]) -> UniProtEntries:
            query = " OR ".join(f"{key_field}:{acc}" for acc in chunk)
            return self.search_entries(
                query,
                database=database,
                limit=len(chunk),
                include_fragments=True,
                fields=fields,
            )

        batches = [b for b in self.map_batches(clean_accs, 100, _fetch_chunk, label="UniProt entries") if len(b) > 0]
        result = (
            batches[0] if len(batches) == 1 else (UniProtEntries.concat(batches) if batches else UniProtEntries.empty())
        )
        if not allow_missing:
            found: set[str] = set()
            for raw_acc in result.accessions.tolist():
                tok = raw_acc.decode("utf-8", errors="ignore").strip().lower()
                if tok:
                    found.add(tok)
                    found.add(tok.partition("-")[0])
                    found.add(tok.partition(".")[0])
            missing = [
                acc for acc in clean_accs if acc.lower() not in found and acc.lower().partition("-")[0] not in found
            ]
            self._check_missing(missing, label="UniProt", allow_missing=False)
        return result
