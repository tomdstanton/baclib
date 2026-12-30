"""[DSMZ](https://bacdive.dsmz.de/) StrainInfo v2 REST client and culture-collection models.

Queries the public DSMZ StrainInfo v2 API to resolve microbial strain identifiers (SI-IDs),
culture collection numbers (DSM 30083, ATCC 25238, NCTC), type-strain flags, BacDive
cross-reference IDs (`bacdive_id`), NCBI Taxonomy IDs, PubMed and DOI citations, and linked
INSDC sequence and genome accessions (GCA_/GCF_) into
[`StrainPassports`][baclib.client.dsmz.StrainPassports] batches.

No API key is required for public StrainInfo v2 queries.

Examples:
    Pack StrainInfo v2 JSON objects offline into a `StrainPassports` batch:

    ```python
    from baclib.client.dsmz import StrainPassports

    raw = [
        {
            "strain": {
                "siID": 104,
                "bdID": 4831,
                "typeStrain": True,
                "taxon": {"name": "Escherichia coli", "ncbi": 562},
                "relation": {"deposit": [{"designation": "DSM 30083"}]},
                "sequence": [{"accessionNumber": "GCF_000005845.2", "type": "genome"}],
            }
        }
    ]
    batch = StrainPassports.from_raw_dicts(raw)
    assert len(batch) == 1
    assert batch[0].si_id == 104
    assert batch[0].bacdive_id == 4831
    assert batch[0].genome_accessions == b"GCF_000005845.2"
    ```

    Query culture collection numbers and fetch full strain passports over the network:

    <!-- live-network -->
    ```python
    import numpy as np
    from baclib.client.dsmz import StrainInfoClient

    with StrainInfoClient() as client:
        si_ids = client.search_by_cc_no(np.array([b"DSM 30083"], dtype="S"))
        passports = client.fetch_passports(si_ids)
        assert len(passports) >= 1
    ```
"""

import urllib.parse
from collections.abc import Iterable
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.struct import Batch, Column, View
from baclib.types import Types


class StrainPassport(View["StrainPassports"]):
    """Row view for a [DSMZ](https://bacdive.dsmz.de/) StrainInfo v2 passport in [`StrainPassports`][baclib.client.dsmz.StrainPassports].

    Attributes:
        si_id: Positive StrainInfo numeric identifier (SI-ID).
        taxon_name: Taxonomic name reported for the strain.
        ncbi_taxid: NCBI Taxonomy numeric identifier (0 if absent).
        bacdive_id: Linked DSMZ BacDive numeric identifier (0 if absent).
        type_strain: Whether the strain is marked as a taxonomic type strain.
        designations: Semicolon-delimited culture-collection numbers and strain designations.
        pmids: Semicolon-delimited PubMed IDs associated with the strain.
        dois: Semicolon-delimited DOIs associated with the strain.
        sequence_accessions: Semicolon-delimited non-genome INSDC sequence accessions.
        genome_accessions: Semicolon-delimited genome assembly accessions (GCA_/GCF_).
    """

    __slots__ = ()
    _batch: StrainPassports

    si_id = Column("si_ids", int)
    taxon_name = Column("taxon_names", bytes)
    ncbi_taxid = Column("ncbi_taxids", int)
    bacdive_id = Column("bacdive_ids", int)
    type_strain = Column("type_strains", bool)
    designations = Column("designations", bytes)
    pmids = Column("pmids", bytes)
    dois = Column("dois", bytes)
    sequence_accessions = Column("sequence_accessions", bytes)
    genome_accessions = Column("genome_accessions", bytes)

    def __init__(
        self,
        si_id: int,
        taxon_name: bytes = b"",
        ncbi_taxid: int = 0,
        bacdive_id: int = 0,
        type_strain: bool = False,
        designations: bytes = b"",
        pmids: bytes = b"",
        dois: bytes = b"",
        sequence_accessions: bytes = b"",
        genome_accessions: bytes = b"",
    ) -> None:
        self._bind_row(
            si_ids=int(si_id),
            taxon_names=taxon_name,
            ncbi_taxids=int(ncbi_taxid),
            bacdive_ids=int(bacdive_id),
            type_strains=bool(type_strain),
            designations=designations,
            pmids=pmids,
            dois=dois,
            sequence_accessions=sequence_accessions,
            genome_accessions=genome_accessions,
        )


class StrainPassports(Batch[StrainPassport]):
    """Columnar batch of [DSMZ](https://bacdive.dsmz.de/) StrainInfo v2 strain passports.

    Attributes:
        si_ids: StrainInfo numeric identifiers (SI-IDs).
        taxon_names: Taxonomic names.
        ncbi_taxids: NCBI Taxonomy IDs (0 when unannotated).
        bacdive_ids: Linked BacDive IDs (0 when unlinked).
        type_strains: Flags marking taxonomic type strains.
        designations: Semicolon-delimited strain and deposit designations.
        pmids: Semicolon-delimited PubMed IDs.
        dois: Semicolon-delimited literature DOIs.
        sequence_accessions: Semicolon-delimited non-genome sequence accessions.
        genome_accessions: Semicolon-delimited genome assembly accessions.
    """

    si_ids: Types.Int32Array
    taxon_names: Types.BytesArray
    ncbi_taxids: Types.Int32Array
    bacdive_ids: Types.Int32Array
    type_strains: Types.BoolArray
    designations: Types.BytesArray
    pmids: Types.BytesArray
    dois: Types.BytesArray
    sequence_accessions: Types.BytesArray
    genome_accessions: Types.BytesArray

    @classmethod
    def from_raw_dicts(cls, items: Iterable[dict[str, Any]]) -> Self:
        """Pack [DSMZ](https://bacdive.dsmz.de/) StrainInfo v2 strain JSON objects into `StrainPassports`.

        Deduplicates culture-collection designations, literature identifiers, and INSDC
        accessions per strain while preserving encounter order and skipping entries without a
        positive integer `siID`.

        Args:
            items: Strain JSON dictionaries returned by the StrainInfo v2 API.

        Returns:
            [`StrainPassports`][baclib.client.dsmz.StrainPassports] batch (empty if no valid
            records are present).

        Examples:
            ```python
            from baclib.client.dsmz import StrainPassports

            batch = StrainPassports.from_raw_dicts(
                [{"siID": 1, "taxon": {"name": "Bacillus subtilis", "ncbi": 1423}, "typeStrain": True}]
            )
            assert batch[0].ncbi_taxid == 1423
            assert batch[0].type_strain is True
            ```
        """
        si_list: list[int] = []
        tax_list: list[bytes] = []
        ncbi_list: list[int] = []
        bd_list: list[int] = []
        ts_list: list[bool] = []
        des_col: list[bytes] = []
        pmid_col: list[bytes] = []
        doi_col: list[bytes] = []
        seq_col: list[bytes] = []
        gen_col: list[bytes] = []

        for raw in items:
            if not isinstance(raw, dict):
                continue
            si_obj = strain_sub if isinstance(strain_sub := raw.get("strain"), dict) else raw
            raw_id = raw_si if (raw_si := si_obj.get("siID")) is not None else si_obj.get("id")
            if (si_id := Client.clean_int(raw_id, 0)) <= 0:
                continue

            taxon = si_obj.get("taxon")
            if isinstance(taxon, dict):
                taxon_name = Client.clean_bytes(taxon.get("name"))
                ncbi_taxid = max(0, Client.clean_int(taxon.get("ncbi"), 0))
            else:
                taxon_name = b""
                ncbi_taxid = 0

            raw_bd = bd_val if (bd_val := si_obj.get("bdID")) is not None else si_obj.get("bacdive")
            bacdive_id = max(0, Client.clean_int(raw_bd, 0))
            type_strain = bool(si_obj["typeStrain"] if "typeStrain" in si_obj else si_obj.get("type_strain"))

            des_seen: dict[bytes, None] = {}
            if isinstance(rel := si_obj.get("relation"), dict):
                for c_item in (rel.get("deposit") or ()) or (rel.get("culture") or ()):
                    if isinstance(c_item, dict) and (
                        sn := str(c_item.get("designation") or c_item.get("strain_number") or "").strip()
                    ):
                        des_seen.setdefault(sn.encode("utf-8"), None)
                for d_item in rel.get("designation") or ():
                    if sn_d := str(d_item.get("designation") if isinstance(d_item, dict) else d_item or "").strip():
                        des_seen.setdefault(sn_d.encode("utf-8"), None)
            for dep_item in raw.get("deposits") or ():
                if isinstance(dep_item, dict) and (sn_dep := str(dep_item.get("designation") or "").strip()):
                    des_seen.setdefault(sn_dep.encode("utf-8"), None)

            pmid_seen: dict[bytes, None] = {}
            doi_seen: dict[bytes, None] = {}
            for lit in si_obj.get("literature") or ():
                if isinstance(lit, dict):
                    if (pm_raw := str(lit.get("pubmed") or "").strip()).isdigit() and int(pm_raw) > 0:
                        pmid_seen.setdefault(pm_raw.encode("ascii"), None)
                    if doi_raw := str(lit.get("doi") or "").strip():
                        doi_seen.setdefault(doi_raw.encode("utf-8"), None)

            seq_seen: dict[bytes, None] = {}
            gen_seen: dict[bytes, None] = {}
            for seq in (si_obj.get("sequence") or ()) or (si_obj.get("sequences") or ()):
                if isinstance(seq, dict) and (
                    acc := str(seq.get("accessionNumber") or seq.get("accession") or "").strip()
                ):
                    acc_b = acc.encode("ascii", errors="ignore")
                    s_type = str(seq.get("type") or "").lower()
                    if "genome" in s_type or acc.startswith(("GCA_", "GCF_")):
                        gen_seen.setdefault(acc_b, None)
                    elif s_type != "rrnaop":
                        seq_seen.setdefault(acc_b, None)

            si_list.append(si_id)
            tax_list.append(taxon_name)
            ncbi_list.append(ncbi_taxid)
            bd_list.append(bacdive_id)
            ts_list.append(type_strain)
            des_col.append(b";".join(des_seen))
            pmid_col.append(b";".join(pmid_seen))
            doi_col.append(b";".join(doi_seen))
            seq_col.append(b";".join(seq_seen))
            gen_col.append(b";".join(gen_seen))

        if not si_list:
            return cls.empty()
        return cls(
            si_ids=np.array(si_list, dtype=np.int32),
            taxon_names=np.array(tax_list, dtype="S"),
            ncbi_taxids=np.array(ncbi_list, dtype=np.int32),
            bacdive_ids=np.array(bd_list, dtype=np.int32),
            type_strains=np.array(ts_list, dtype=np.bool_),
            designations=np.array(des_col, dtype="S"),
            pmids=np.array(pmid_col, dtype="S"),
            dois=np.array(doi_col, dtype="S"),
            sequence_accessions=np.array(seq_col, dtype="S"),
            genome_accessions=np.array(gen_col, dtype="S"),
        )


class StrainInfoClient(Client):
    """Rate-limited HTTP client for the public [DSMZ](https://bacdive.dsmz.de/) StrainInfo v2 REST API.

    Resolves culture collection numbers, strain designations, collection codes, and taxonomic
    names to SI-IDs and batch-fetches full strain passports with linked BacDive IDs and genome
    accessions.

    Attributes:
        DEFAULT_BASE_URL: Default DSMZ StrainInfo v2 REST API root URL.

    Examples:
        <!-- live-network -->
        ```python
        import numpy as np
        from baclib.client.dsmz import StrainInfoClient

        with StrainInfoClient() as client:
            ids = client.search_by_cc_no(np.array([b"ATCC 25238"]))
            passports = client.fetch_passports(ids)
            assert len(passports) >= 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://api.straininfo.dsmz.de/v2"
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-straininfo-client/0.1"
    DEFAULT_POLITE_DELAY: ClassVar[float] = 0.05
    DEFAULT_HEADERS: ClassVar[dict[str, str]] = {"Accept": "application/json"}

    def __init__(self, *, base_url: str | None = None, **kwargs: Any) -> None:
        super().__init__(base_url=base_url, **kwargs)

    def _search_ids_batch(self, prefix: str, queries: Types.BytesArray, *, label: str) -> Types.Int32Array:
        uniq, _ = self.unique_bytes(queries, label=label)
        if len(uniq) == 0:
            return Types.EMPTY_I32

        async def _fetch_one(tok: bytes) -> list[int]:
            path = f"{prefix}/{urllib.parse.quote(tok.decode('utf-8'))}"
            if isinstance(raw_ids := await self.aget_json(path, allow_404=True), list):
                return [int(x) for x in raw_ids]
            return []

        chunks: list[list[int]] = self.map_concurrent(_fetch_one, uniq.tolist())
        flat = [v for chunk in chunks for v in chunk if v > 0]
        if not flat:
            return Types.EMPTY_I32
        return np.unique(np.array(flat, dtype=np.int32))

    def search_by_taxon(self, taxon_names: Types.BytesArray) -> Types.Int32Array:
        """Search [DSMZ](https://bacdive.dsmz.de/) StrainInfo SI-IDs matching a batch of taxon names.

        Args:
            taxon_names: 1D `BytesArray` of taxonomic names queried concurrently.

        Returns:
            Sorted unique [NumPy](https://numpy.org/) array of matching positive SI-IDs.
        """
        return self._search_ids_batch("search/strain/tax_name", taxon_names, label="StrainInfo taxon name")

    def search_by_cc_no(self, cc_nos: Types.BytesArray) -> Types.Int32Array:
        """Search [DSMZ](https://bacdive.dsmz.de/) StrainInfo SI-IDs matching culture collection numbers.

        Args:
            cc_nos: 1D `BytesArray` of culture collection numbers (for example `b"DSM 30083"`).

        Returns:
            Sorted unique [NumPy](https://numpy.org/) array of matching positive SI-IDs.
        """
        return self._search_ids_batch("search/strain/cc_no", cc_nos, label="StrainInfo culture collection number")

    def search_by_designation(self, designations: Types.BytesArray) -> Types.Int32Array:
        """Search [DSMZ](https://bacdive.dsmz.de/) StrainInfo SI-IDs matching strain designations.

        Args:
            designations: 1D `BytesArray` of strain designations queried concurrently.

        Returns:
            Sorted unique [NumPy](https://numpy.org/) array of matching positive SI-IDs.
        """
        return self._search_ids_batch("search/strain/des", designations, label="StrainInfo designation")

    def search_by_collection(self, collection_codes: Types.BytesArray) -> Types.Int32Array:
        """List all [DSMZ](https://bacdive.dsmz.de/) StrainInfo SI-IDs deposited in culture collections.

        Args:
            collection_codes: 1D `BytesArray` of collection acronyms (for example `b"DSM"`,
                `b"NCTC"`, `b"ATCC"`).

        Returns:
            Sorted unique [NumPy](https://numpy.org/) array of positive SI-IDs.
        """
        return self._search_ids_batch("search/strain/cc", collection_codes, label="StrainInfo collection code")

    def fetch_passports(
        self,
        si_ids: Types.Int32Array,
        *,
        batch_size: int = 50,
    ) -> StrainPassports:
        """Batch-fetch strain passports for positive [DSMZ](https://bacdive.dsmz.de/) StrainInfo SI-IDs.

        Deduplicates `si_ids`, partitions unique IDs into chunks of `batch_size`, dispatches
        chunks concurrently, and scatters results back 1-to-1 with `si_ids`.

        Args:
            si_ids: 1D integer array of positive StrainInfo SI-IDs.
            batch_size: Maximum SI-IDs combined into a single HTTP request.

        Returns:
            [`StrainPassports`][baclib.client.dsmz.StrainPassports] batch aligned 1-to-1 with
            `si_ids`.

        Raises:
            TypeError: If `si_ids` is not a 1D integer NumPy array.
            ValueError: If `si_ids` contains non-positive integers.
            KeyError: If any requested SI-ID is missing from the server response.

        Examples:
            <!-- live-network -->
            ```python
            import numpy as np
            from baclib.client.dsmz import StrainInfoClient

            with StrainInfoClient() as client:
                passports = client.fetch_passports(np.array([104, 105], dtype=np.int32), batch_size=25)
                assert len(passports) == 2
            ```
        """
        uniq, inv = self.unique_i32(si_ids, label="StrainInfo SI-ID", positive=True)
        if len(uniq) == 0:
            return StrainPassports.empty()

        async def _fetch_chunk(chunk: Types.Int32Array) -> list[dict[str, Any]]:
            joined = ",".join(str(x) for x in chunk.tolist())
            if isinstance(items := await self.aget_json(f"data/strain/max/{joined}", allow_404=True), list):
                return [item for item in items if isinstance(item, dict)]
            return []

        batches = self.map_batches(uniq, batch_size, _fetch_chunk)
        passports = StrainPassports.from_raw_dicts(d for res in batches for d in res)
        return self.scatter_i32(passports, passports.si_ids, uniq, inv, label="StrainInfo SI-ID")
