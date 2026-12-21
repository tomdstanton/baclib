"""Binary-first DSMZ StrainInfo v2 REST API client and SoA culture-collection models.

Queries the public DSMZ StrainInfo v2 API (`https://api.straininfo.dsmz.de/v2`) to resolve
microbial strain identifiers (`SI-ID`s), culture collection numbers (`DSM 30083`, `ATCC 25238`,
`NCTC`), type-strain flags, BacDive cross-reference IDs (`bacdive_id`), NCBI Taxonomy IDs,
PubMed/DOI citations, and linked INSDC sequence and genome accessions (`GCA_`/`GCF_`) into
contiguous Structure-of-Arrays [`StrainPassports`][baclib.client.dsmz.StrainPassports] batches.

No API key is required for public StrainInfo v2 queries. [`StrainInfoClient`][baclib.client.dsmz.StrainInfoClient]
applies a default `polite_delay=0.05` s and up to `max_concurrency=5` concurrent requests.

Examples:
    Pack StrainInfo v2 JSON objects offline into a zero-copy `StrainPassports` batch:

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
    from baclib.client.dsmz import StrainInfoClient

    with StrainInfoClient() as client:
        si_ids = client.search_by_cc_no(b"DSM 30083")
        passports = client.fetch_passports(si_ids)
        assert len(passports) >= 1
    ```
"""

import urllib.parse
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.struct import Batch, Column, View
from baclib.types import Types


class StrainPassport(View["StrainPassports"]):
    """Zero-copy scalar cursor for a DSMZ StrainInfo v2 passport in [`StrainPassports`][baclib.client.dsmz.StrainPassports].

    Attributes:
        si_id: Positive StrainInfo numeric identifier (`SI-ID`).
        taxon_name: UTF-8 taxonomic name reported for the strain.
        ncbi_taxid: NCBI Taxonomy numeric identifier (`0` if absent).
        bacdive_id: Linked DSMZ BacDive numeric identifier (`0` if absent).
        type_strain: Whether the strain is marked as a taxonomic type strain.
        designations: Semicolon-delimited (`;`) UTF-8 culture-collection numbers and strain
            designations.
        pmids: Semicolon-delimited ASCII PubMed IDs associated with the strain.
        dois: Semicolon-delimited UTF-8 DOIs associated with the strain.
        sequence_accessions: Semicolon-delimited ASCII non-genome INSDC sequence accessions.
        genome_accessions: Semicolon-delimited ASCII genome assembly accessions (`GCA_`/`GCF_`).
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
    """Contiguous Structure-of-Arrays (SoA) batch of DSMZ StrainInfo v2 strain passports.

    Attributes:
        si_ids: 1D `int32` array of StrainInfo numeric identifiers (`SI-ID`s).
        taxon_names: 1D fixed-width byte array of taxonomic names.
        ncbi_taxids: 1D `int32` array of NCBI Taxonomy IDs (`0` when unannotated).
        bacdive_ids: 1D `int32` array of linked BacDive IDs (`0` when unlinked).
        type_strains: 1D boolean array flagging taxonomic type strains.
        designations: 1D fixed-width byte array of `;`-delimited strain/deposit designations.
        pmids: 1D fixed-width byte array of `;`-delimited PubMed IDs.
        dois: 1D fixed-width byte array of `;`-delimited literature DOIs.
        sequence_accessions: 1D fixed-width byte array of `;`-delimited non-genome sequence
            accessions.
        genome_accessions: 1D fixed-width byte array of `;`-delimited genome assembly accessions.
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
        """Pack StrainInfo `/v2/data/strain/max/` JSON objects into a `StrainPassports` batch.

        Deduplicates culture-collection designations, literature identifiers, and INSDC
        accessions per strain while preserving encounter order and skipping entries without a
        positive integer `siID`.

        Args:
            items: Iterable of JSON dictionaries returned by `/v2/data/strain/max/{ids}`.

        Returns:
            Contiguous [`StrainPassports`][baclib.client.dsmz.StrainPassports] batch (empty if
            no valid records are present).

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
            if not ((raw_id_s := str(raw_id or "")).isdigit() and (si_id := int(raw_id_s)) > 0):
                continue

            taxon = si_obj.get("taxon")
            if isinstance(taxon, dict):
                taxon_name = str(taxon.get("name") or "").strip().encode("utf-8")
                ncbi_taxid = int(ncbi_s) if (ncbi_s := str(taxon.get("ncbi") or "")).isdigit() else 0
            else:
                taxon_name = b""
                ncbi_taxid = 0

            raw_bd = bd_val if (bd_val := si_obj.get("bdID")) is not None else si_obj.get("bacdive")
            bacdive_id = int(raw_bd_s) if (raw_bd_s := str(raw_bd or "")).isdigit() else 0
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
    """Rate-limited HTTP client for the public DSMZ StrainInfo v2 REST API.

    Resolves culture collection numbers, strain designations, collection codes, and taxonomic
    names to `SI-ID`s and batch-hydrates full strain passports with linked BacDive IDs and
    genome accessions.

    Attributes:
        DEFAULT_BASE_URL: Default DSMZ StrainInfo v2 REST API root URL
            (`https://api.straininfo.dsmz.de/v2`).

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.dsmz import StrainInfoClient

        with StrainInfoClient() as client:
            ids = client.search_by_cc_no(b"ATCC 25238")
            passports = client.fetch_passports(ids)
            assert len(passports) >= 1
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://api.straininfo.dsmz.de/v2"

    def __init__(
        self,
        *,
        base_url: str | bytes = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        max_concurrency: int = 5,
        polite_delay: float = 0.05,
        recorder: Any | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            user_agent="baclib-straininfo-client/0.1",
            timeout=timeout,
            max_concurrency=max_concurrency,
            polite_delay=polite_delay,
            recorder=recorder,
            headers={"Accept": "application/json"},
        )

    def _search_ids(self, path: str) -> Types.Int32Array:
        if isinstance(raw_ids := self.get_json(path, allow_404=True), list) and raw_ids:
            return np.array([v for x in raw_ids if (v := int(x)) > 0], dtype=np.int32)
        return Types.EMPTY_I32

    def search_by_taxon(self, taxon_name: str | bytes) -> Types.Int32Array:
        """Search StrainInfo IDs (`SI-ID`s) matching a species or genus name.

        Args:
            taxon_name: Taxonomic name string or UTF-8 bytes queried against
                `search/strain/tax_name/{taxon_name}`.

        Returns:
            1D `int32` NumPy array of matching positive `SI-ID`s (empty on HTTP 404 or no match).
        """
        return self._search_ids(f"search/strain/tax_name/{urllib.parse.quote(self._to_str(taxon_name).strip())}")

    def search_by_cc_no(self, cc_no: str | bytes) -> Types.Int32Array:
        """Search StrainInfo IDs (`SI-ID`s) matching a culture collection number.

        Args:
            cc_no: Culture collection catalog identifier such as `b"DSM 30083"` or
                `b"ATCC 25238"`.

        Returns:
            1D `int32` NumPy array of matching positive `SI-ID`s.
        """
        return self._search_ids(f"search/strain/cc_no/{urllib.parse.quote(self._to_str(cc_no).strip())}")

    def search_by_designation(self, designation: str | bytes) -> Types.Int32Array:
        """Search StrainInfo IDs (`SI-ID`s) matching a strain designation.

        Args:
            designation: Strain designation string or UTF-8 bytes queried against
                `search/strain/des/{designation}`.

        Returns:
            1D `int32` NumPy array of matching positive `SI-ID`s.
        """
        return self._search_ids(f"search/strain/des/{urllib.parse.quote(self._to_str(designation).strip())}")

    def search_by_collection(self, collection_code: str | bytes) -> Types.Int32Array:
        """List all StrainInfo IDs (`SI-ID`s) deposited in a culture collection.

        Args:
            collection_code: Acronym of the culture collection (for example `b"DSM"`,
                `b"NCTC"`, `b"ATCC"`, or `b"CNCTC"`).

        Returns:
            1D `int32` NumPy array of positive `SI-ID`s held by that collection.
        """
        return self._search_ids(f"search/strain/cc/{urllib.parse.quote(self._to_str(collection_code).strip())}")

    def fetch_passports(
        self,
        si_ids: Client.IntIdInput | Types.Int32Array | Types.UInt32Array,
        *,
        allow_missing: bool = False,
        batch_size: int = 50,
    ) -> StrainPassports:
        """Batch-fetch strain passports for one or more `SI-ID`s via `/v2/data/strain/max/{ids}`.

        Deduplicates positive `SI-ID`s, partitions them into chunks of `batch_size`, dispatches
        chunks concurrently via [`Client.map_batches`][baclib.client.base.Client.map_batches],
        and packs all responses into a single SoA batch.

        Args:
            si_ids: Single integer `SI-ID`, sequence of IDs, or 1D `int32`/`uint32` array.
            allow_missing: If `False` (default), raise `KeyError` when any requested `SI-ID` is
                absent from the response; if `True`, silently skip missing IDs.
            batch_size: Maximum number of `SI-ID`s combined into a single HTTP request.

        Returns:
            Contiguous [`StrainPassports`][baclib.client.dsmz.StrainPassports] batch.

        Raises:
            KeyError: If any requested `SI-ID` is missing while `allow_missing=False`.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.dsmz import StrainInfoClient

            with StrainInfoClient() as client:
                passports = client.fetch_passports([104, 105], batch_size=25)
                assert len(passports) >= 1
            ```
        """
        if not (unique_ids := self._normalize_int_ids(si_ids, positive_only=True)):
            return StrainPassports.empty()

        async def _fetch_chunk(chunk: Sequence[int]) -> list[dict[str, Any]]:
            joined = ",".join(str(x) for x in chunk)
            if isinstance(items := await self.aget_json(f"data/strain/max/{joined}", allow_404=True), list):
                return [item for item in items if isinstance(item, dict)]
            return []

        batches = self.map_batches(
            unique_ids, batch_size, _fetch_chunk, label="StrainInfo passports", report_single=True
        )
        passports = StrainPassports.from_raw_dicts(d for res in batches for d in res)
        if not allow_missing:
            found = set(passports.si_ids.tolist())
            missing = [str(uid) for uid in unique_ids if uid not in found]
            self._check_missing(missing, label="StrainInfo SI-ID", allow_missing=False)
        return passports

    def fetch_taxon_passports(self, taxon_name: str | bytes, *, batch_size: int = 50) -> StrainPassports:
        """Search all strains for `taxon_name` and batch-fetch their full strain passports.

        Args:
            taxon_name: Species or genus name passed to
                [`search_by_taxon`][baclib.client.dsmz.StrainInfoClient.search_by_taxon].
            batch_size: Maximum `SI-ID`s fetched per `/v2/data/strain/max/` request.

        Returns:
            Contiguous [`StrainPassports`][baclib.client.dsmz.StrainPassports] batch for all
            matching strains.
        """
        return self.fetch_passports(self.search_by_taxon(taxon_name), allow_missing=True, batch_size=batch_size)
