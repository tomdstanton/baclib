"""[Pathogenwatch](https://pathogen.watch/) REST API client and collection metadata models.

Provides [`PathogenwatchClient`][baclib.client.pathogenwatch.PathogenwatchClient] and
[`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections] for listing
genome collections and retrieving pairwise genomic distance matrices
([`DistanceMatrices`][baclib.phylo.models.DistanceMatrices]) and phylogenetic trees
([`PhyloTrees`][baclib.phylo.models.PhyloTrees]).

Authentication requires a non-empty `api_key` (or `PW_API_KEY` / `PATHOGENWATCH_API_KEY`
environment variable), sent via the `X-API-Key` HTTP header.

Examples:
    Pack collection JSON records offline into `PathogenwatchCollections`:

    ```python
    from baclib.client.pathogenwatch import PathogenwatchCollections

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
    ```

    List collections and fetch distance matrices and trees as `Batch` containers over the network:

    <!-- live-network -->
    ```python
    from baclib.client.pathogenwatch import PathogenwatchClient

    with PathogenwatchClient(api_key="YOUR_API_KEY") as client:
        collections = client.list_collections(limit=10)
        if len(collections) > 0:
            dms = client.fetch_distance_matrices(collections[:1])
            trees = client.fetch_trees(collections[:1])
            assert len(dms) == 1 and len(trees) == 1
    ```
"""

import urllib.parse
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.hashing import KeyedBase
from baclib.io.newick import NewickReader
from baclib.io.tabular import TabularReader
from baclib.phylo.models import DistanceMatrices, PhyloNode, PhyloTrees
from baclib.struct import Batch, Column, View
from baclib.types import Types


class PathogenwatchCollection(View["PathogenwatchCollections"]):
    """Row view for a [Pathogenwatch](https://pathogen.watch/) collection in [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections].

    Attributes:
        uuid: Collection UUID.
        name: Human-readable collection title.
        description: Collection description text.
        size: Number of genome assemblies in the collection (-1 if unreported).
        organism_id: Numeric NCBI Taxonomy ID associated with the collection (0 if absent).
        organism_name: Organism name reported or resolved for the collection.
        owner: Ownership scope or owner identifier (for example me or shared).
        access: Access visibility level (for example PUBLIC or PRIVATE).
        binned: Whether the collection has been moved to the archive/bin.
        showcase: Whether the collection is flagged as a featured showcase collection.
        created_at: ISO-8601 creation timestamp.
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
    """Columnar batch of [Pathogenwatch](https://pathogen.watch/) genome collection metadata records.

    Attributes:
        uuids: Collection UUIDs.
        names: Collection names.
        descriptions: Collection descriptions.
        sizes: Assembly counts (-1 when unavailable).
        organism_ids: Numeric taxon identifiers.
        organism_names: Taxon names.
        owners: Collection ownership scopes (for example me or shared).
        access_levels: Visibility labels (for example PUBLIC or PRIVATE).
        binned: Flags indicating archived/binned collections.
        showcase: Flags indicating featured showcase collections.
        created_at: ISO-8601 creation timestamps.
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
        """Pack [Pathogenwatch](https://pathogen.watch/) collection JSON dictionaries into `PathogenwatchCollections`.

        Normalizes payloads from the list, binned, recent, and details endpoints, resolving
        assembly counts from `size`, `genomeCount`, `genome_count`, or `len(genomeIds)` and
        organism names from `organismName`, `supportedOrganism.name`, or `organism_names`.
        Records missing a non-empty `uuid` are skipped.

        Args:
            items: Collection metadata JSON dictionaries.
            organism_names: Lookup mapping from numeric `organism_id` to taxon name used when
                collection rows omit inline organism names.

        Returns:
            [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections]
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
            if not isinstance(data, dict) or not (uuid_b := Client.clean_bytes(data.get("uuid"))):
                continue
            name_b = Client.clean_bytes(data.get("name"))
            desc_b = Client.clean_bytes(data.get("description"))

            size_val = data.get("size")
            if size_val is None:
                size_val = data.get("genomeCount")
            if size_val is None:
                size_val = data.get("genome_count")
            if size_val is None and isinstance(genome_ids := data.get("genomeIds"), list):
                size_val = len(genome_ids)
            size_int = Client.clean_int(size_val, -1)

            org_id_raw = raw_oid if (raw_oid := data.get("organismId")) is not None else data.get("organism_id")
            org_id_int = max(0, Client.clean_int(org_id_raw, 0))

            org_name_raw: Any = data.get("organismName") or data.get("organism_name")
            if not org_name_raw and isinstance(sup_org := data.get("supportedOrganism"), Mapping):
                org_name_raw = sup_org.get("name") or sup_org.get("fullName")
            if not org_name_raw and organism_names is not None and org_id_int in organism_names:
                org_name_raw = organism_names[org_id_int]
            org_name_b = Client.clean_bytes(org_name_raw)

            owner_raw = data["group"] if data.get("group") in ("me", "shared") else (data.get("owner") or "")
            owner_b = Client.clean_bytes(owner_raw)
            access_b = Client.clean_bytes(data.get("access"))
            is_binned = bool(data.get("binned"))
            is_showcase = bool(data.get("showcase"))
            created_b = Client.clean_bytes(data.get("createdAt") or data.get("created_at"))

            uuid_list.append(uuid_b)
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


class PathogenwatchClient(Client):
    """Authenticated HTTP client for the [Pathogenwatch](https://pathogen.watch/) REST API.

    Attaches `api_key` (falling back to `PW_API_KEY` or `PATHOGENWATCH_API_KEY`) via the
    `X-API-Key` HTTP header and normalizes `base_url` to end in `/api`.

    Attributes:
        DEFAULT_BASE_URL: Default Pathogenwatch REST API root URL.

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
    DEFAULT_USER_AGENT: ClassVar[str] = "baclib-pathogenwatch-client/0.1"
    DEFAULT_MAX_CONCURRENCY: ClassVar[int] = 8
    DEFAULT_HEADERS: ClassVar[dict[str, str]] = {"Accept": "application/json"}
    API_KEY_HEADER: ClassVar[str | None] = "X-API-Key"
    API_KEY_ENV_VARS: ClassVar[tuple[str, ...]] = ("PW_API_KEY", "PATHOGENWATCH_API_KEY")

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        clean_key = self._resolve_api_key(api_key)
        if not clean_key:
            raise ValueError("A non-empty Pathogenwatch API key is required (pass api_key or set PW_API_KEY).")
        raw_base = self.DEFAULT_BASE_URL if base_url is None else base_url
        resolved_url = f"{raw_base.rstrip('/').removesuffix('/api')}/api"
        super().__init__(base_url=resolved_url, api_key=clean_key, **kwargs)
        self._organism_names: dict[int, bytes] | None = None

    async def _aget_organism_names(self) -> dict[int, bytes]:
        if self._organism_names is not None:
            return self._organism_names
        mapping: dict[int, bytes] = {}
        res = await self.aget_json("organisms/supported", allow_404=True)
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
        *,
        owner: str | None = None,
        organism_id: int | None = None,
        binned: bool | None = False,
        limit: int | None = None,
    ) -> PathogenwatchCollections:
        """List [Pathogenwatch](https://pathogen.watch/) genome collections visible to the API key.

        Resolves missing inline taxon names from `organisms/supported` concurrently on the first
        call and caches the lookup table on the client instance.

        Args:
            owner: Ownership filter (`"me"`, `"shared"`, or `"me,shared"`).
            organism_id: Numeric NCBI Taxonomy ID filter (`organismId`).
            binned: Archive filter: `False` queries active collections, `True` queries archived
                collections, and `None` merges both concurrently.
            limit: Maximum number of collections returned.

        Returns:
            [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections]
            batch.
        """
        owner_str = owner.strip() if owner is not None else None
        oid_str = str(int(organism_id)) if organism_id is not None else None

        list_params: dict[str, str] = {}
        if owner_str:
            list_params["owner"] = owner_str
        if oid_str:
            list_params["organismId"] = oid_str
        if limit is not None:
            list_params["limit"] = str(int(limit))

        binned_params = (
            {"limit": str(int(limit))}
            if (binned is True and limit is not None and not owner_str and not oid_str)
            else None
        )

        tasks: list[str] = []
        if binned is False or binned is None:
            tasks.append("list")
        if binned is True or binned is None:
            tasks.append("binned")
        if self._organism_names is None:
            tasks.append("organisms")

        async def _fetch_task(kind: str) -> tuple[str, Any]:
            if kind == "list":
                return kind, await self.aget_json("collections/list", params=list_params or None)
            if kind == "binned":
                return kind, await self.aget_json("collections/binned", params=binned_params)
            return kind, await self._aget_organism_names()

        results = self.map_concurrent(_fetch_task, tasks)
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
            if organism_id is not None:
                mask &= batch.organism_ids == int(organism_id)
            if owner_str:
                allowed = [part.strip().encode("utf-8") for part in owner_str.split(",") if part.strip()]
                if allowed:
                    mask &= np.isin(batch.owners, np.array(allowed, dtype="S"))
            if not bool(np.all(mask)):
                batch = batch[mask]
            if limit is not None and len(batch) > limit:
                batch = batch[:limit]
        return batch

    @classmethod
    def _extract_uuids(
        cls, collections: PathogenwatchCollections | Types.BytesArray
    ) -> tuple[Types.BytesArray, Types.Int32Array]:
        raw = collections.uuids if isinstance(collections, PathogenwatchCollections) else collections
        return cls.unique_bytes(raw, label="Pathogenwatch collection UUID")

    def fetch_distance_matrices(
        self,
        collections: PathogenwatchCollections | Types.BytesArray,
        *,
        matrix_type: str = "difference",
    ) -> DistanceMatrices:
        """Concurrently download pairwise genomic distance matrices into `DistanceMatrices`.

        Deduplicates collection UUIDs, parses each CSV distance matrix in parallel via
        [`TabularReader.parse_grid`][baclib.io.tabular.TabularReader.parse_grid], and scatters
        matrices back 1-to-1 with `collections`.

        Args:
            collections: [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections]
                batch or 1D `BytesArray` of collection UUIDs.
            matrix_type: Distance matrix variant slug (for example `"difference"` or `"cgmlst"`).

        Returns:
            [`DistanceMatrices`][baclib.phylo.models.DistanceMatrices] batch aligned 1-to-1 with
            `collections`.

        Raises:
            TypeError: If `collections` is neither `PathogenwatchCollections` nor a 1D `BytesArray`.
            KeyError: If any collection lacks a valid distance matrix export.
        """
        uniq, inv = self._extract_uuids(collections)
        if len(uniq) == 0:
            return DistanceMatrices.empty()
        ep = f"downloads/matrix/{urllib.parse.quote(matrix_type.strip())}"

        async def _fetch_one(u: bytes) -> bytes:
            return await self.aget_bytes(ep, params={"uuid": u.decode("utf-8")}, allow_404=True)

        payloads: list[bytes] = self.map_concurrent(_fetch_one, uniq.tolist())
        dms: list[DistanceMatrices] = []
        for u, raw in zip(uniq.tolist(), payloads, strict=True):
            if not raw or not raw.strip():
                raise KeyError(f"Pathogenwatch distance matrix ({matrix_type!r}) not found for collection {u!r}.")
            _, row_ids, mat = TabularReader.parse_grid(
                raw, sep=b",", comment_prefix=b"", has_header=True, has_row_ids=True, as_float=True
            )
            if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[0] != mat.shape[1]:
                raise ValueError(f"Malformed Pathogenwatch distance matrix for collection {u!r}: shape {mat.shape}.")
            tids: Types.UInt32Array | None = None
            if len(row_ids) == mat.shape[0]:
                rid_list = row_ids.tolist()
                if all(tok.isdigit() for tok in rid_list):
                    parsed_ids = [int(tok) for tok in rid_list]
                    if parsed_ids and max(parsed_ids) <= PhyloNode.MAX_TAXON_ID:
                        tids = np.array(parsed_ids, dtype=np.uint32)
            dms.append(DistanceMatrices.from_dense(mat, taxon_ids=tids))
        unique_dms = dms[0] if len(dms) == 1 else DistanceMatrices.concat(dms)
        return unique_dms[inv]

    def fetch_trees(self, collections: PathogenwatchCollections | Types.BytesArray) -> PhyloTrees:
        """Concurrently download collection phylogenetic trees into `PhyloTrees`.

        Deduplicates collection UUIDs, fetches Newick trees from `collections/details`, parses all
        unique trees in a single [`NewickReader.parse_bytes`][baclib.io.newick.NewickReader.parse_bytes]
        pass, and scatters back 1-to-1 with `collections`.

        Args:
            collections: [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections]
                batch or 1D `BytesArray` of collection UUIDs.

        Returns:
            [`PhyloTrees`][baclib.phylo.models.PhyloTrees] batch aligned 1-to-1 with `collections`.

        Raises:
            TypeError: If `collections` is neither `PathogenwatchCollections` nor a 1D `BytesArray`.
            KeyError: If any collection is missing or contains no Newick tree.
        """
        uniq, inv = self._extract_uuids(collections)
        if len(uniq) == 0:
            return PhyloTrees.empty()

        async def _fetch_one(u: bytes) -> Any:
            return await self.aget_json("collections/details", params={"uuid": u.decode("utf-8")}, allow_404=True)

        payloads = self.map_concurrent(_fetch_one, uniq.tolist())
        newicks: list[bytes] = []
        for u, details in zip(uniq.tolist(), payloads, strict=True):
            trees_list = details.get("trees") if isinstance(details, Mapping) else None
            nwk = (
                str(trees_list[0].get("newick", "")).strip().encode("utf-8")
                if (isinstance(trees_list, list) and trees_list and isinstance(trees_list[0], Mapping))
                else b""
            )
            if not nwk:
                raise KeyError(f"Pathogenwatch tree not found for collection {u!r}.")
            newicks.append(nwk)
        unique_trees = NewickReader.parse_bytes(b"\n".join(newicks))
        return unique_trees[inv]
