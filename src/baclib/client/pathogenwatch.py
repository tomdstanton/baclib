"""Binary-first genomic surveillance collection REST API client and SoA metadata models.

Provides [`PathogenwatchClient`][baclib.client.pathogenwatch.PathogenwatchClient],
[`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections], and
[`PathogenwatchCollectionBundle`][baclib.client.pathogenwatch.PathogenwatchCollectionBundle]
for programmatic retrieval of genome collections, paginated assembly record lists, typing
analysis CSV exports (such as ST/cgMLST/typing jobs), isolate metadata tables, pairwise
genomic distance matrices, and Newick trees from `https://pathogen.watch/api`.

Authentication requires a non-empty `api_key` (or `PW_API_KEY` / `PATHOGENWATCH_API_KEY`
environment variable), sent via the `X-API-Key` HTTP header.

Examples:
    Pack collection JSON records offline into a `PathogenwatchCollections` SoA batch:

    ```python
    from baclib.client.pathogenwatch import PathogenwatchCollectionBundle, PathogenwatchCollections

    cols = PathogenwatchCollections.from_dicts(
        [
            {
                "uuid": "col-001",
                "name": "Reference cgMLST panel",
                "size": 42,
                "organismId": "562",
                "organismName": "Taxon 562",
                "access": "PUBLIC",
                "showcase": True,
            }
        ]
    )
    assert len(cols) == 1
    assert cols[0].uuid == b"col-001"
    assert cols[0].size == 42
    assert cols[0].showcase is True

    bundle = PathogenwatchCollectionBundle(uuid=b"col-001", name=b"Reference cgMLST panel", collections=cols)
    assert len(bundle.collections) == 1
    ```

    List collections and download a full in-memory collection bundle over the network:

    <!-- live-network -->
    ```python
    from baclib.client.pathogenwatch import PathogenwatchClient

    with PathogenwatchClient(api_key="YOUR_API_KEY") as client:
        collections = client.list_collections(limit=10)
        if len(collections) > 0:
            bundle = client.fetch_collection_bundle(collections[0].uuid, with_distances=True)
            assert bundle.uuid == collections[0].uuid
    ```
"""

import json
import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import field
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.client.progress import ProgressReporter
from baclib.hashing import KeyedBase
from baclib.struct import Batch, Column, Struct, View
from baclib.types import Types


class PathogenwatchCollection(View["PathogenwatchCollections"]):
    """Zero-copy scalar cursor for a genome collection in [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections].

    Attributes:
        uuid: Collection UUID bytes.
        name: Human-readable collection title bytes.
        description: Optional collection description text bytes.
        size: Number of genome assemblies in the collection (`-1` if unreported).
        organism_id: Numeric NCBI Taxonomy ID associated with the collection (`0` if absent).
        organism_name: Organism name bytes reported or resolved for the collection.
        owner: Ownership scope or owner identifier bytes (e.g. `b"me"`, `b"shared"`).
        access: Access visibility level bytes (e.g. `b"PUBLIC"`, `b"PRIVATE"`).
        binned: Whether the collection has been moved to the archive/bin.
        showcase: Whether the collection is flagged as a featured showcase collection.
        created_at: ISO-8601 creation timestamp bytes.
    """

    __slots__ = ()
    _batch: PathogenwatchCollections

    uuid = Column("uuids", bytes)
    name = Column("names", bytes)
    description = Column("descriptions", bytes)
    size = Column("sizes", int)
    organism_id = Column("organism_ids", int)
    organism_name = Column("organism_names", bytes)
    owner = Column("owners", bytes)
    access = Column("access_levels", bytes)
    binned = Column("binned", bool)
    showcase = Column("showcase", bool)
    created_at = Column("created_at", bytes)

    def __init__(
        self,
        uuid: bytes,
        name: bytes = b"",
        description: bytes = b"",
        size: int = -1,
        organism_id: int = 0,
        organism_name: bytes = b"",
        owner: bytes = b"",
        access: bytes = b"",
        binned: bool = False,
        showcase: bool = False,
        created_at: bytes = b"",
    ) -> None:
        self._bind_row(
            uuids=uuid,
            names=name,
            descriptions=description,
            sizes=int(size),
            organism_ids=int(organism_id),
            organism_names=organism_name,
            owners=owner,
            access_levels=access,
            binned=bool(binned),
            showcase=bool(showcase),
            created_at=created_at,
        )


class PathogenwatchCollections(Batch[PathogenwatchCollection], KeyedBase):
    """Contiguous Structure-of-Arrays (SoA) batch of genome collection metadata records.

    Attributes:
        uuids: 1D fixed-width byte array of collection UUIDs.
        names: 1D fixed-width byte array of collection names.
        descriptions: 1D fixed-width byte array of collection descriptions.
        sizes: 1D `int32` array of assembly counts (`-1` when unavailable).
        organism_ids: 1D `int32` array of numeric taxon identifiers.
        organism_names: 1D fixed-width byte array of taxon names.
        owners: 1D fixed-width byte array of collection ownership scopes (`b"me"`, `b"shared"`).
        access_levels: 1D fixed-width byte array of visibility labels (`b"PUBLIC"`, `b"PRIVATE"`).
        binned: 1D boolean array flagging archived/binned collections.
        showcase: 1D boolean array flagging featured showcase collections.
        created_at: 1D fixed-width byte array of ISO-8601 creation timestamps.
    """

    _key_field: ClassVar[str] = "uuids"
    uuids: Types.BytesArray
    names: Types.BytesArray
    descriptions: Types.BytesArray
    sizes: Types.Int32Array
    organism_ids: Types.Int32Array
    organism_names: Types.BytesArray
    owners: Types.BytesArray
    access_levels: Types.BytesArray
    binned: Types.BoolArray
    showcase: Types.BoolArray
    created_at: Types.BytesArray

    @classmethod
    def from_dicts(
        cls,
        items: Iterable[dict[str, Any]],
        organism_names: Mapping[int, str | bytes] | None = None,
    ) -> Self:
        """Pack collection JSON dictionaries into a `PathogenwatchCollections` SoA batch.

        Normalizes payloads from `collections/list`, `collections/binned`, `collections/recent`,
        and `collections/details`, resolving assembly counts from `size`, `genomeCount`,
        `genome_count`, or `len(genomeIds)`, and resolving organism names from `organismName`,
        `supportedOrganism.name`, or an optional `organism_names` lookup mapping. Records missing
        a non-empty `uuid` are skipped.

        Args:
            items: Iterable of JSON collection metadata dictionaries.
            organism_names: Optional mapping of numeric `organism_id` to taxon name (`str` or
                `bytes`), used when collection rows omit inline organism names (as in
                `collections/list`).

        Returns:
            Contiguous [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections]
            batch.

        Examples:
            ```python
            from baclib.client.pathogenwatch import PathogenwatchCollections

            batch = PathogenwatchCollections.from_dicts(
                [{"uuid": "abc123", "name": "ST131 panel", "size": 12, "organismId": "562"}],
                organism_names={562: b"Taxon 562"},
            )
            assert batch[0].size == 12
            assert batch[0].organism_id == 562
            assert batch[0].organism_name == b"Taxon 562"
            ```
        """
        uuid_list: list[bytes] = []
        name_list: list[bytes] = []
        desc_list: list[bytes] = []
        size_list: list[int] = []
        org_id_list: list[int] = []
        org_name_list: list[bytes] = []
        owner_list: list[bytes] = []
        access_list: list[bytes] = []
        binned_list: list[bool] = []
        showcase_list: list[bool] = []
        created_list: list[bytes] = []

        for data in items:
            if not isinstance(data, dict) or not (uuid_str := str(data.get("uuid") or "").strip()):
                continue
            name_b = str(data.get("name") or "").strip().encode("utf-8")
            desc_b = str(data.get("description") or "").strip().encode("utf-8")

            size_val = data.get("size")
            if size_val is None:
                size_val = data.get("genomeCount")
            if size_val is None:
                size_val = data.get("genome_count")
            if size_val is None and isinstance(genome_ids := data.get("genomeIds"), list):
                size_val = len(genome_ids)
            try:
                size_int = int(size_val) if size_val is not None else -1
            except ValueError, TypeError:
                size_int = -1

            org_id_raw = raw_oid if (raw_oid := data.get("organismId")) is not None else data.get("organism_id")
            org_id_int = int(org_id_str) if (org_id_str := str(org_id_raw or "").strip()).isdigit() else 0

            org_name_raw: Any = data.get("organismName") or data.get("organism_name")
            if not org_name_raw and isinstance(sup_org := data.get("supportedOrganism"), Mapping):
                org_name_raw = sup_org.get("name") or sup_org.get("fullName")
            if not org_name_raw and organism_names is not None and org_id_int in organism_names:
                org_name_raw = organism_names[org_id_int]
            if isinstance(org_name_raw, bytes):
                org_name_b = org_name_raw.strip()
            else:
                org_name_b = str(org_name_raw or "").strip().encode("utf-8")

            owner_raw = data["group"] if data.get("group") in ("me", "shared") else (data.get("owner") or "")
            owner_b = str(owner_raw).strip().encode("utf-8")
            access_b = str(data.get("access") or "").strip().encode("utf-8")
            is_binned = bool(data.get("binned"))
            is_showcase = bool(data.get("showcase"))
            created_b = str(data.get("createdAt") or data.get("created_at") or "").strip().encode("utf-8")

            uuid_list.append(uuid_str.encode("utf-8"))
            name_list.append(name_b)
            desc_list.append(desc_b)
            size_list.append(size_int)
            org_id_list.append(org_id_int)
            org_name_list.append(org_name_b)
            owner_list.append(owner_b)
            access_list.append(access_b)
            binned_list.append(is_binned)
            showcase_list.append(is_showcase)
            created_list.append(created_b)

        if not uuid_list:
            return cls.empty()
        return cls(
            uuids=np.array(uuid_list, dtype="S"),
            names=np.array(name_list, dtype="S"),
            descriptions=np.array(desc_list, dtype="S"),
            sizes=np.array(size_list, dtype=np.int32),
            organism_ids=np.array(org_id_list, dtype=np.int32),
            organism_names=np.array(org_name_list, dtype="S"),
            owners=np.array(owner_list, dtype="S"),
            access_levels=np.array(access_list, dtype="S"),
            binned=np.array(binned_list, dtype=np.bool_),
            showcase=np.array(showcase_list, dtype=np.bool_),
            created_at=np.array(created_list, dtype="S"),
        )


class PathogenwatchCollectionBundle(Struct):
    """Immutable binary-serializable bundle of downloaded collection exports.

    Consolidates collection metadata, raw JSON payloads, typing analysis CSVs, isolate
    metadata CSV, pairwise distance matrix CSV, and an optional fallback Newick tree into a
    single [`Struct`][baclib.struct.Struct] suitable for caching or downstream parsing.

    Attributes:
        uuid: Collection UUID bytes.
        name: Resolved dataset display name bytes.
        collections: Single-row [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections]
            summary for the downloaded collection.
        details_json: Compact UTF-8 JSON bytes returned by `collections/details`.
        records_json: Compact UTF-8 JSON bytes of the paginated genome records list.
        analyses: Tuple of `(analysis_name_ascii, csv_bytes)` pairs for requested typing exports.
        metadata_csv: Raw CSV bytes downloaded from `downloads/metadata`, or `b""`.
        matrix_csv: Raw CSV bytes downloaded from `downloads/matrix/{type}`, or `b""`.
        fallback_newick: First tree's Newick string bytes extracted from collection details when
            present, or `b""`.
    """

    uuid: bytes
    name: bytes
    collections: PathogenwatchCollections = field(default_factory=PathogenwatchCollections.empty)
    details_json: bytes = b"{}"
    records_json: bytes = b"[]"
    analyses: tuple[tuple[bytes, bytes], ...] = ()
    metadata_csv: bytes = b""
    matrix_csv: bytes = b""
    fallback_newick: bytes = b""


class PathogenwatchClient(Client):
    """Authenticated binary-first client for the genomic collection REST API.

    Attaches the required `api_key` (falling back to `PW_API_KEY` or `PATHOGENWATCH_API_KEY`)
    via the `X-API-Key` HTTP header and normalizes `base_url` so paths resolve cleanly under
    `/api`.

    Attributes:
        DEFAULT_BASE_URL: Default REST API base URL (`https://pathogen.watch/api`).

    Examples:
        <!-- live-network -->
        ```python
        from baclib.client.pathogenwatch import PathogenwatchClient

        with PathogenwatchClient(api_key="YOUR_API_KEY") as client:
            cols = client.list_collections(binned=False, limit=5)
            assert len(cols) >= 0
        ```
    """

    DEFAULT_BASE_URL: ClassVar[str] = "https://pathogen.watch/api"

    def __init__(
        self,
        api_key: str | bytes | None = None,
        *,
        base_url: str | bytes = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        max_concurrency: int = 8,
        polite_delay: float = 0.0,
        recorder: Any | None = None,
    ) -> None:
        clean_key = (
            self._to_str(api_key).strip()
            if api_key is not None
            else (os.environ.get("PW_API_KEY") or os.environ.get("PATHOGENWATCH_API_KEY") or "").strip()
        )
        if not clean_key:
            raise ValueError("A non-empty Pathogenwatch API key is required (pass api_key or set PW_API_KEY).")
        resolved_url = f"{self._to_str(base_url).rstrip('/').removesuffix('/api')}/api"

        super().__init__(
            base_url=resolved_url,
            api_key_header="X-API-Key",
            api_key=clean_key,
            user_agent="baclib-pathogenwatch-client/0.1",
            timeout=timeout,
            max_concurrency=max_concurrency,
            polite_delay=polite_delay,
            recorder=recorder,
            headers={"Accept": "application/json"},
        )
        self._organism_names: dict[int, bytes] | None = None

    def _get_organism_names(self) -> dict[int, bytes]:
        if self._organism_names is not None:
            return self._organism_names
        mapping: dict[int, bytes] = {}
        try:
            res = self.get_json("organisms/supported")
        except Exception:
            return mapping
        if isinstance(res, list):
            for item in res:
                if not isinstance(item, Mapping):
                    continue
                oid_str = str(item.get("organismId") or "").strip()
                name_str = str(item.get("fullName") or item.get("name") or "").strip()
                if oid_str.isdigit() and name_str:
                    mapping[int(oid_str)] = name_str.encode("utf-8")
            self._organism_names = mapping
        return mapping

    def list_collections(
        self,
        owner: str | bytes | None = None,
        organism_id: int | str | bytes | None = None,
        binned: bool | None = False,
        limit: int | None = None,
    ) -> PathogenwatchCollections:
        """List genome collections visible to the authenticated API key.

        Resolves missing inline taxon names from `organisms/supported` concurrently on the
        first call and caches the lookup table on the client instance.

        Args:
            owner: Optional ownership filter (`"me"`, `"shared"`, or `"me,shared"`).
            organism_id: Optional numeric NCBI Taxonomy ID filter (`organismId`).
            binned: Archive selection mode. `False` (default) queries active collections via
                `collections/list`, `True` queries archived collections via `collections/binned`,
                and `None` merges both endpoints concurrently.
            limit: Optional maximum number of collections returned.

        Returns:
            Contiguous [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections]
            batch.
        """
        owner_str = self._to_str(owner).strip() if owner is not None else None
        if organism_id is None:
            oid_str: str | None = None
        elif isinstance(organism_id, int):
            oid_str = str(organism_id)
        else:
            oid_str = self._to_str(organism_id).strip() or None

        list_params: dict[str, str] = {}
        if owner_str:
            list_params["owner"] = owner_str
        if oid_str:
            list_params["organismId"] = oid_str
        if limit is not None:
            list_params["limit"] = str(limit)

        binned_params = (
            {"limit": str(limit)} if (binned is True and limit is not None and not owner_str and not oid_str) else None
        )

        tasks: list[str] = []
        if binned is False or binned is None:
            tasks.append("list")
        if binned is True or binned is None:
            tasks.append("binned")
        if self._organism_names is None:
            tasks.append("organisms")

        def _fetch_task(kind: str) -> tuple[str, Any]:
            if kind == "list":
                return kind, self.get_json("collections/list", params=list_params or None)
            if kind == "binned":
                return kind, self.get_json("collections/binned", params=binned_params)
            return kind, self._get_organism_names()

        results = [_fetch_task(tasks[0])] if len(tasks) == 1 else self.map_concurrent(_fetch_task, tasks)
        raw_items: list[dict[str, Any]] = []
        org_map: Mapping[int, bytes] | None = self._organism_names
        for kind, payload in results:
            if kind == "organisms" and isinstance(payload, Mapping):
                org_map = payload
            elif isinstance(payload, list):
                raw_items.extend(item for item in payload if isinstance(item, dict))

        batch = PathogenwatchCollections.from_dicts(raw_items, organism_names=org_map)
        if binned is not False and len(batch) > 0:
            mask = np.ones(len(batch), dtype=np.bool_)
            if oid_str and oid_str.isdigit():
                mask &= batch.organism_ids == int(oid_str)
            if owner_str:
                allowed = [part.strip().encode("utf-8") for part in owner_str.split(",") if part.strip()]
                if allowed:
                    mask &= np.isin(batch.owners, np.array(allowed, dtype="S"))
            if not bool(np.all(mask)):
                batch = batch[mask]
            if limit is not None and len(batch) > limit:
                batch = batch[:limit]
        return batch

    def get_collection(self, uuid: str | bytes) -> dict[str, Any]:
        """Fetch full collection metadata, available typing download jobs, and tree records.

        Args:
            uuid: Target collection UUID string or bytes.

        Returns:
            Parsed JSON dictionary from `collections/details`, or `{}` if the payload is not a
            JSON object.
        """
        res = self.get_json("collections/details", params={"uuid": self._to_str(uuid)})
        return res if isinstance(res, dict) else {}

    def get_collection_genomes(
        self,
        uuid: str | bytes,
        share_id: str | bytes | None = None,
        page: int = 1,
        all_pages: bool = True,
    ) -> list[dict[str, Any]]:
        """Fetch paginated genome assembly and typing records for a collection.

        Reports incremental page-level progress to the active
        [`ProgressReporter`][baclib.client.progress.ProgressReporter] when paginating through
        multiple pages.

        Args:
            uuid: Target collection UUID string or bytes.
            share_id: Optional collection share token passed as `shareId`.
            page: 1-based starting page index (defaults to `1`).
            all_pages: If `True`, keep fetching pages while `hasMore` is truthy; otherwise fetch
                only `page`.

        Returns:
            List of raw JSON genome record dictionaries.
        """
        all_records: list[dict[str, Any]] = []
        current_page = page
        prog = ProgressReporter.current()
        uuid_str = self._to_str(uuid)
        share_str = self._to_str(share_id) if share_id is not None else None

        while True:
            params: dict[str, str] = {"uuid": uuid_str, "page": str(current_page)}
            if share_str:
                params["shareId"] = share_str

            if not isinstance(res := self.get_json("collections/genomes", params=params), dict):
                break

            records = res.get("genomes") or res.get("genome") or []
            all_records.extend(records)

            if not all_pages or not res.get("hasMore") or not records:
                break

            if prog.is_active:
                prog.report(
                    min(0.95, 1.0 - 1.0 / (current_page + 1.0)),
                    detail=f"Fetched page {current_page} ({len(all_records):,} genomes)...",
                )
            current_page += 1

        return all_records

    def download_distance_matrix(
        self,
        uuid: str | bytes,
        matrix_type: str | bytes = "difference",
    ) -> bytes:
        """Download the pairwise genomic distance matrix CSV bytes for a collection.

        Args:
            uuid: Target collection UUID string or bytes.
            matrix_type: Distance matrix variant slug (for example `"difference"` or `"cgmlst"`).

        Returns:
            Raw CSV payload bytes from `downloads/matrix/{matrix_type}`.
        """
        m_type = self._to_str(matrix_type)
        return self.get_bytes(f"downloads/matrix/{m_type}", params={"uuid": self._to_str(uuid)})

    def download_analysis(
        self,
        uuid: str | bytes,
        download_type: str | bytes,
        job: str | bytes | None = None,
        genome_ids: Sequence[str | bytes] | None = None,
        prefix: str | bytes | None = None,
    ) -> bytes:
        """Download a discrete typing analysis CSV export for a collection.

        Resolves the server-side `job` identifier automatically from
        [`get_collection`][baclib.client.pathogenwatch.PathogenwatchClient.get_collection] when
        `job` is omitted.

        Args:
            uuid: Target collection UUID string or bytes.
            download_type: Analysis export slug (case-insensitive, matched against the
                collection's `downloads` list).
            job: Optional explicit job identifier bypassing a `collections/details` lookup.
            genome_ids: Optional explicit sequence of genome IDs to export; defaults to all
                genomes in the collection.
            prefix: Optional filename prefix forwarded as the `prefix` query parameter.

        Returns:
            Raw analysis CSV payload bytes.

        Raises:
            ValueError: If `download_type` is not listed in the collection's available downloads
                or if no genome IDs exist for the collection.
        """
        uuid_str = self._to_str(uuid)
        dtype_str = self._to_str(download_type).lower()
        job_str = self._to_str(job) if job is not None else None

        if job_str is None:
            details = self.get_collection(uuid_str)
            downloads = details.get("downloads", [])
            job_str = next(
                (str(d.get("job") or "") for d in downloads if str(d.get("name", "")).lower() == dtype_str), ""
            )
            if not job_str:
                raise ValueError(
                    f"Analysis download '{dtype_str}' not found in collection '{uuid_str}'. "
                    f"Available downloads: {[d.get('name') for d in downloads]}"
                )

        return self._download_by_ids(
            f"downloads/{dtype_str}",
            uuid_str,
            genome_ids=genome_ids,
            prefix=prefix,
            extra_params={"job": job_str},
        )

    def _download_by_ids(
        self,
        endpoint: str,
        uuid: str | bytes,
        genome_ids: Sequence[str | bytes] | None = None,
        prefix: str | bytes | None = None,
        extra_params: dict[str, str] | None = None,
    ) -> bytes:
        uuid_str = self._to_str(uuid)
        if genome_ids is None:
            records = self.get_collection_genomes(uuid_str, all_pages=True)
            g_ids = [str(r["id"]) for r in records if "id" in r]
        else:
            g_ids = [self._to_str(x) for x in genome_ids]
        if not g_ids:
            raise ValueError(f"No genomes found for collection '{uuid_str}'.")

        params: dict[str, str] = {"collection": uuid_str}
        if extra_params:
            params.update(extra_params)
        if prefix is not None:
            params["prefix"] = self._to_str(prefix)

        return self.post_bytes(
            endpoint,
            params=params or None,
            json={"ids": ",".join(g_ids)},
        )

    def download_metadata(
        self,
        uuid: str | bytes,
        genome_ids: Sequence[str | bytes] | None = None,
        prefix: str | bytes | None = None,
    ) -> bytes:
        """Download isolate metadata CSV bytes for a collection.

        Args:
            uuid: Target collection UUID string or bytes.
            genome_ids: Optional explicit sequence of genome IDs; fetches all collection genome
                IDs when `None`.
            prefix: Optional export prefix forwarded as the `prefix` query parameter.

        Returns:
            Raw metadata CSV payload bytes from `downloads/metadata`.

        Raises:
            ValueError: If the collection contains no genome IDs.
        """
        return self._download_by_ids("downloads/metadata", uuid, genome_ids=genome_ids, prefix=prefix)

    def fetch_collection_bundle(
        self,
        uuid: str | bytes,
        *,
        with_distances: bool = True,
        with_metadata: bool = True,
        matrix_type: str | bytes = "difference",
        dataset_name: str | bytes | None = None,
        strict_distances: bool = False,
        analysis_types: Sequence[str | bytes] | str | bytes | None = None,
        prefix: str | bytes | None = None,
    ) -> PathogenwatchCollectionBundle:
        """Concurrently download collection metadata, typing analyses, and distance matrix in memory.

        Fetches collection details and paginated genome IDs concurrently, then dispatches
        requested typing analysis CSVs, isolate metadata CSV, and pairwise distance matrix
        downloads in parallel while reporting hierarchical progress through
        [`ProgressReporter`][baclib.client.progress.ProgressReporter].

        Args:
            uuid: Target collection UUID string or bytes.
            with_distances: If `True`, download the pairwise distance matrix CSV.
            with_metadata: If `True`, download the isolate metadata CSV.
            matrix_type: Distance matrix slug passed to
                [`download_distance_matrix`][baclib.client.pathogenwatch.PathogenwatchClient.download_distance_matrix].
            dataset_name: Optional override for the bundle's `name` field.
            strict_distances: If `True`, re-raise distance matrix download failures; if `False`,
                fall back to `fallback_newick` (emitting a `RuntimeWarning` when no tree is
                available).
            analysis_types: Optional single analysis slug or sequence of analysis slugs to export
                (only slugs present in the collection's `downloads` manifest are requested).
            prefix: Optional export prefix forwarded to CSV download endpoints.

        Returns:
            Populated [`PathogenwatchCollectionBundle`][baclib.client.pathogenwatch.PathogenwatchCollectionBundle].

        Raises:
            ValueError: If the collection contains no genomes or yields no export payloads.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.pathogenwatch import PathogenwatchClient

            with PathogenwatchClient(api_key="YOUR_API_KEY") as client:
                bundle = client.fetch_collection_bundle(
                    "collection-uuid",
                    with_distances=True,
                    with_metadata=True,
                    analysis_types=["mlst"],
                )
                assert bundle.metadata_csv or bundle.matrix_csv
            ```
        """
        uuid_str = self._to_str(uuid)
        uuid_b = self._to_bytes(uuid)
        m_type_str = self._to_str(matrix_type)
        prog = ProgressReporter.current()
        prog.report(
            0.05,
            message="Fetching Pathogenwatch collection",
            detail=f"Metadata and isolate list for {uuid_str}...",
            force=True,
        )

        with prog.subrange(0.05, 0.25, message="Fetching Pathogenwatch collection"):
            stage1 = self.map_concurrent(
                lambda task: (
                    self.get_collection(uuid_str)
                    if task == "details"
                    else self.get_collection_genomes(uuid_str, all_pages=True)
                ),
                ("details", "records"),
            )
            details: dict[str, Any] = stage1[0]
            records: list[dict[str, Any]] = stage1[1]

        resolved_name_str = (
            self._to_str(dataset_name)
            if dataset_name is not None
            else (str(details.get("name") or "") or f"Pathogenwatch {uuid_str}")
        )
        genome_ids = [str(r["id"]) for r in records if "id" in r]
        if not genome_ids:
            raise ValueError(f"Collection '{resolved_name_str}' ({uuid_str}) contains no genomes.")

        raw_downloads = details.get("downloads", [])
        available_downloads = {
            str(d.get("name", "")).strip().lower(): str(d.get("job") or "")
            for d in raw_downloads
            if isinstance(d, dict) and d.get("name")
        }

        match analysis_types:
            case None:
                requested_analyses: list[str] = []
            case str() | bytes():
                clean_a = self._to_str(analysis_types).strip().lower()
                requested_analyses = [clean_a] if clean_a in available_downloads else []
            case _:
                requested_analyses = list(
                    dict.fromkeys(
                        clean_a
                        for a in analysis_types
                        if (clean_a := self._to_str(a).strip().lower()) in available_downloads
                    )
                )

        trees_list = details.get("trees") or []
        fallback_newick = (
            str(trees_list[0].get("newick", "")).strip().encode("utf-8")
            if (isinstance(trees_list, list) and trees_list and isinstance(trees_list[0], dict))
            else b""
        )

        prog.report(
            0.25,
            message=f"Downloading '{resolved_name_str}' ({len(genome_ids):,} isolates)",
            detail="Requesting genotypes, metadata, and distance matrix...",
            force=True,
        )

        tasks: list[tuple[str, str]] = [("analysis", k) for k in requested_analyses]
        if with_metadata:
            tasks.append(("meta", ""))
        if with_distances:
            tasks.append(("dist", ""))

        def _execute_task(spec: tuple[str, str]) -> tuple[str, str, bytes]:
            kind, arg = spec
            if kind == "analysis":
                raw = self.download_analysis(
                    uuid=uuid_str,
                    download_type=arg,
                    job=available_downloads[arg],
                    genome_ids=genome_ids,
                    prefix=prefix,
                )
                return kind, arg, raw
            if kind == "meta":
                return kind, arg, self.download_metadata(uuid=uuid_str, genome_ids=genome_ids, prefix=prefix)
            try:
                return kind, arg, self.download_distance_matrix(uuid=uuid_str, matrix_type=m_type_str)
            except Exception as exc:
                if strict_distances:
                    raise
                if not fallback_newick:
                    warnings.warn(
                        f"Could not download '{m_type_str}' distance matrix for Pathogenwatch collection "
                        f"'{uuid_str}' ({exc}); proceeding without pairwise distances.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                return kind, arg, b""

        results = self.map_concurrent(_execute_task, tasks)
        geno_items: list[tuple[bytes, bytes]] = []
        meta_csv = b""
        dist_csv = b""
        for kind, arg, payload in results:
            if kind == "analysis":
                geno_items.append((arg.encode("ascii"), payload))
            elif kind == "meta":
                meta_csv = payload
            else:
                dist_csv = payload

        prog.report(1.0, message=f"Downloaded '{resolved_name_str}'", force=True)
        if not geno_items and not meta_csv and not dist_csv:
            raise ValueError(f"Collection '{uuid_str}' has no genotype or metadata exports available.")

        detail_record = {"uuid": uuid_str, "name": resolved_name_str, **details}
        return PathogenwatchCollectionBundle(
            uuid=uuid_b,
            name=resolved_name_str.encode("utf-8"),
            collections=PathogenwatchCollections.from_dicts([detail_record], organism_names=self._organism_names),
            details_json=json.dumps(details, separators=(",", ":")).encode("utf-8"),
            records_json=json.dumps(records, separators=(",", ":")).encode("utf-8"),
            analyses=tuple(geno_items),
            metadata_csv=meta_csv,
            matrix_csv=dist_csv,
            fallback_newick=fallback_newick,
        )
