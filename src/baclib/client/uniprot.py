"""Binary-first streaming and batch client for the UniProt REST API (`uniprotkb`, `uniref`, `uniparc`)."""

from collections.abc import Iterator, Sequence
from itertools import islice
from typing import Any, ClassVar, Literal, Self

import numpy as np

from baclib.client.base import Client
from baclib.io.fasta import FastaReader
from baclib.seq.models import Seq, Seqs
from baclib.struct import Batch, Column, View
from baclib.types import Types


class UniProtEntry(View["UniProtEntries"]):
    """Zero-copy scalar cursor for a UniProtKB, UniRef, or UniParc record in a [`UniProtEntries`][baclib.client.uniprot.UniProtEntries] batch."""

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
        """Zero-copy [`Seq`][baclib.seq.models.Seq] view for this entry."""
        return self._batch.sequences[self._index]

    @property
    def seq(self) -> Types.UInt8Array:
        """Zero-copy 1D `uint8` sequence array view."""
        return self._batch.sequences[self._index].seq


class UniProtEntries(Batch[UniProtEntry]):
    """Contiguous Structure-of-Arrays batch of UniProt metadata records with an embedded [`Seqs`][baclib.seq.models.Seqs] batch."""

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
        """Parse a UniProt `format=tsv` byte buffer directly into a `UniProtEntries` SoA batch without string decoding."""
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
    """Binary-first streaming and batch HTTP client for the UniProt REST API (`uniprotkb`, `uniref`, `uniparc`).

    Uses `/<database>/search?size=limit` when `limit <= 500` for fast server-side page caps,
    and `/<database>/stream` when `limit > 500` or `limit is None`, feeding raw HTTP binary streams
    directly into [`FastaReader`][baclib.io.fasta.FastaReader] and [`UniProtEntries.from_tsv_bytes`][baclib.client.uniprot.UniProtEntries.from_tsv_bytes].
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
        """Normalize a UniProt query string/bytes, appending `AND fragment:false` for `uniprotkb` when requested."""
        if not (q := cls._to_str(query).strip()):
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
        """Resolve the optimal endpoint (`search` vs `stream`) and query parameters for FASTA retrieval."""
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

    def stream_sequences(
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
        """Stream [`Seq`][baclib.seq.models.Seq] records from UniProt in $O(1)$ memory via [`Client.stream_reader`][baclib.client.base.Client.stream_reader]."""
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

    def fetch_sequences(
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
        """Fetch matching UniProt sequences directly into a contiguous [`Seqs`][baclib.seq.models.Seqs] SoA batch."""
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

    def search(
        self,
        query: str | bytes,
        *,
        database: Database = "uniprotkb",
        limit: int = 25,
        include_fragments: bool = False,
        compressed: bool = False,
        fields: Sequence[str | bytes] | None = None,
    ) -> UniProtEntries:
        """Search UniProt metadata records via binary `format=tsv` and return a [`UniProtEntries`][baclib.client.uniprot.UniProtEntries] SoA batch."""
        if limit <= 0:
            return UniProtEntries.empty()
        formatted_query = self._format_query(query, database, include_fragments)
        use_search = limit <= self._MAX_SEARCH_SIZE
        endpoint = f"{database}/search" if use_search else f"{database}/stream"
        resolved_fields = (
            ",".join(s for f in fields if (s := self._to_str(f).strip()))
            if fields
            else self.DEFAULT_TSV_FIELDS.get(database, self.DEFAULT_TSV_FIELDS["uniprotkb"])
        )
        params: dict[str, str] = {
            "query": formatted_query,
            "format": "tsv",
            "fields": resolved_fields,
        }
        if use_search:
            params["size"] = str(limit)
        if compressed:
            params["compressed"] = "true"

        raw = self.get_bytes(
            endpoint,
            params=params,
            headers={"Accept": "text/plain; format=tsv"},
            allow_404=True,
            decompress=True,
        )
        return UniProtEntries.from_tsv_bytes(raw, limit=limit)

    def fetch_entries(
        self,
        accessions: str | bytes | Sequence[str | bytes] | Types.BytesArray,
        *,
        database: Database = "uniprotkb",
        fields: Sequence[str | bytes] | None = None,
    ) -> UniProtEntries:
        """Fetch one or more UniProt entries by accession into a [`UniProtEntries`][baclib.client.uniprot.UniProtEntries] SoA batch."""
        raw_seq: Sequence[Any] = (
            (accessions,)
            if isinstance(accessions, (str, bytes, np.bytes_))
            else (accessions.tolist() if isinstance(accessions, np.ndarray) else accessions)
        )
        clean_accs: list[str] = []
        seen: set[str] = set()
        for item in raw_seq:
            tok = self._to_str(item).strip()
            if tok and tok not in seen:
                seen.add(tok)
                clean_accs.append(tok)
        if not clean_accs:
            return UniProtEntries.empty()

        match database:
            case "uniprotkb":
                key_field = "accession"
            case "uniref":
                key_field = "id"
            case _:
                key_field = "upi"

        chunk_size = 100
        batches: list[UniProtEntries] = []
        for start in range(0, len(clean_accs), chunk_size):
            chunk = clean_accs[start : start + chunk_size]
            query = " OR ".join(f"{key_field}:{acc}" for acc in chunk)
            batch = self.search(
                query,
                database=database,
                limit=len(chunk),
                include_fragments=True,
                fields=fields,
            )
            if len(batch) > 0:
                batches.append(batch)
        return UniProtEntries.concat(batches) if batches else UniProtEntries.empty()
