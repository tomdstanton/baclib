"""Binary-first Pathogenwatch REST API client and SoA collection metadata models."""

import json
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

import numpy as np

from baclib.client.base import Client
from baclib.client.progress import ProgressReporter
from baclib.struct import Batch, Column, Struct, View
from baclib.types import Types


class PathogenwatchCollection(View["PathogenwatchCollections"]):
    """Zero-copy scalar cursor representing a Pathogenwatch collection in a [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections] batch."""

    __slots__ = ()
    _batch: PathogenwatchCollections

    uuid = Column("uuids", bytes)
    name = Column("names", bytes)
    id = Column("ids", bytes)
    description = Column("descriptions", bytes)
    size = Column("sizes", int)
    organism_id = Column("organism_ids", int)
    organism_name = Column("organism_names", bytes)
    owner = Column("owners", bytes)
    access = Column("access_levels", bytes)
    binned = Column("binned", bool)
    created_at = Column("created_at", bytes)

    def __init__(
        self,
        uuid: bytes,
        name: bytes = b"",
        id: bytes = b"",
        description: bytes = b"",
        size: int = -1,
        organism_id: int = 0,
        organism_name: bytes = b"",
        owner: bytes = b"",
        access: bytes = b"",
        binned: bool = False,
        created_at: bytes = b"",
    ) -> None:
        self._bind_row(
            uuids=uuid,
            names=name,
            ids=id,
            descriptions=description,
            sizes=int(size),
            organism_ids=int(organism_id),
            organism_names=organism_name,
            owners=owner,
            access_levels=access,
            binned=bool(binned),
            created_at=created_at,
        )


@dataclass(frozen=True, slots=True)
class PathogenwatchCollections(Batch[PathogenwatchCollection]):
    """Contiguous Structure-of-Arrays batch of Pathogenwatch collection metadata records."""

    uuids: Types.BytesArray
    names: Types.BytesArray
    ids: Types.BytesArray
    descriptions: Types.BytesArray
    sizes: Types.Int32Array
    organism_ids: Types.Int32Array
    organism_names: Types.BytesArray
    owners: Types.BytesArray
    access_levels: Types.BytesArray
    binned: Types.BoolArray
    created_at: Types.BytesArray

    @classmethod
    def from_dicts(cls, items: Iterable[dict[str, Any]]) -> Self:
        """Pack an iterable of Pathogenwatch collection JSON dictionaries into a `PathogenwatchCollections` SoA batch."""
        uuid_list: list[bytes] = []
        name_list: list[bytes] = []
        id_list: list[bytes] = []
        desc_list: list[bytes] = []
        size_list: list[int] = []
        org_id_list: list[int] = []
        org_name_list: list[bytes] = []
        owner_list: list[bytes] = []
        access_list: list[bytes] = []
        binned_list: list[bool] = []
        created_list: list[bytes] = []

        for data in items:
            if not isinstance(data, dict) or not (uuid_str := str(data.get("uuid") or data.get("id") or "").strip()):
                continue
            name_b = str(data.get("name") or "").strip().encode("utf-8")
            id_b = str(data.get("id") or "").strip().encode("utf-8")
            desc_b = str(data.get("description") or "").strip().encode("utf-8")

            if (size_val := data.get("size")) is None and (size_val := data.get("genomeCount")) is None:
                size_val = data.get("genome_count")
            try:
                size_int = int(size_val) if size_val is not None else -1
            except ValueError, TypeError:
                size_int = -1

            org_id_raw = raw_oid if (raw_oid := data.get("organismId")) is not None else data.get("organism_id")
            org_id_int = int(org_id_str) if (org_id_str := str(org_id_raw or "").strip()).isdigit() else 0

            org_name_raw = data.get("organismName") or data.get("organism_name")
            org_name_b = str(org_name_raw or "").strip().encode("utf-8")

            owner_b = str(data.get("owner") or "").strip().encode("utf-8")
            access_b = str(data.get("access") or "").strip().encode("utf-8")
            is_binned = bool(data.get("binned"))
            created_b = str(data.get("createdAt") or data.get("created_at") or "").strip().encode("utf-8")

            uuid_list.append(uuid_str.encode("utf-8"))
            name_list.append(name_b)
            id_list.append(id_b)
            desc_list.append(desc_b)
            size_list.append(size_int)
            org_id_list.append(org_id_int)
            org_name_list.append(org_name_b)
            owner_list.append(owner_b)
            access_list.append(access_b)
            binned_list.append(is_binned)
            created_list.append(created_b)

        if not uuid_list:
            return cls.empty()
        return cls(
            uuids=np.array(uuid_list, dtype="S"),
            names=np.array(name_list, dtype="S"),
            ids=np.array(id_list, dtype="S"),
            descriptions=np.array(desc_list, dtype="S"),
            sizes=np.array(size_list, dtype=np.int32),
            organism_ids=np.array(org_id_list, dtype=np.int32),
            organism_names=np.array(org_name_list, dtype="S"),
            owners=np.array(owner_list, dtype="S"),
            access_levels=np.array(access_list, dtype="S"),
            binned=np.array(binned_list, dtype=np.bool_),
            created_at=np.array(created_list, dtype="S"),
        )


@dataclass(frozen=True, slots=True)
class PathogenwatchCollectionBundle(Struct):
    """Binary-serializable collection download bundle from Pathogenwatch."""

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
    """Binary-first client for interacting with the Pathogenwatch REST API."""

    DEFAULT_BASE_URL: ClassVar[str] = "https://pathogen.watch/api"

    def __init__(
        self,
        api_key: str | bytes,
        base_url: str | bytes = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        *,
        max_concurrency: int = 8,
        polite_delay: float = 0.0,
        recorder: Any | None = None,
    ) -> None:
        if not (clean_key := self._to_str(api_key).strip()):
            raise ValueError("A non-empty Pathogenwatch API key is required.")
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

    def get_collections(
        self,
        owner: str | bytes | None = None,
        exclude: str | bytes | None = None,
        binned: bool | None = None,
        limit: int | None = None,
    ) -> PathogenwatchCollections:
        """Fetch collections available to the authenticated account or public collections into a [`PathogenwatchCollections`][baclib.client.pathogenwatch.PathogenwatchCollections] SoA batch."""
        params: dict[str, str] = {}
        if owner is not None:
            params["owner"] = self._to_str(owner)
        if exclude is not None:
            params["exclude"] = self._to_str(exclude)
        if binned is not None:
            params["binned"] = "true" if binned else "false"
        if limit is not None:
            params["limit"] = str(limit)

        if isinstance(res := self.get_json("collections/list", params=params or None), list):
            return PathogenwatchCollections.from_dicts(res)
        return PathogenwatchCollections.empty()

    def get_collection(self, uuid: str | bytes) -> dict[str, Any]:
        """Fetch complete metadata and analysis jobs for a specific collection."""
        res = self.get_json("collections/details", params={"uuid": self._to_str(uuid)})
        return res if isinstance(res, dict) else {}

    def get_collection_genomes(
        self,
        uuid: str | bytes,
        share_id: str | bytes | None = None,
        page: int = 1,
        all_pages: bool = True,
    ) -> list[dict[str, Any]]:
        """Fetch genome analysis records for a collection."""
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
        """Download pairwise genomic distance matrix CSV `bytes` for a collection."""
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
        """Download discrete analysis CSV `bytes` (e.g. Kleborate, Kaptive) for a collection."""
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

        params: dict[str, str] = dict(extra_params) if extra_params else {}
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
        """Download isolate metadata CSV `bytes` for a collection."""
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
        """Download collection details, genomes, analyses, metadata, and distance matrix in memory as `bytes`."""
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
            collections=PathogenwatchCollections.from_dicts([detail_record]),
            details_json=json.dumps(details, separators=(",", ":")).encode("utf-8"),
            records_json=json.dumps(records, separators=(",", ":")).encode("utf-8"),
            analyses=tuple(geno_items),
            metadata_csv=meta_csv,
            matrix_csv=dist_csv,
            fallback_newick=fallback_newick,
        )
