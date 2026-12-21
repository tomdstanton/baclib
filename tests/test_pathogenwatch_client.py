"""Offline deterministic tests for `baclib.client.pathogenwatch`."""

import json
import threading
from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from baclib.client.pathogenwatch import (
    PathogenwatchClient,
    PathogenwatchCollection,
    PathogenwatchCollectionBundle,
    PathogenwatchCollections,
)


class MockPathogenwatchClient(PathogenwatchClient):
    """Deterministic offline `PathogenwatchClient` stubbing `request_bytes` against in-memory routes."""

    def __init__(self, routes: Mapping[tuple[str, str, str], bytes]) -> None:
        super().__init__(api_key="test-key", polite_delay=0.0, max_concurrency=4)
        self._routes = dict(routes)
        self._lock = threading.Lock()
        self.calls: list[tuple[str, str, str]] = []

    def request_bytes(
        self,
        method: str | bytes,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        decompress: bool = False,
        **kwargs: Any,
    ) -> bytes:
        verb = self._to_str(method).upper()
        ep_str = self._to_str(endpoint)
        full_url = ep_str if ep_str.startswith(("http://", "https://")) else f"{self.base_url}/{ep_str.lstrip('/')}"
        parsed = urlsplit(full_url)
        qmap = {k: v[-1] for k, v in parse_qs(parsed.query).items() if v}
        params = kwargs.get("params")
        if isinstance(params, Mapping):
            for k, v in params.items():
                qmap[self._to_str(k)] = self._to_str(v)
        norm_q = "&".join(f"{k}={qmap[k]}" for k in sorted(qmap))
        key = (verb, parsed.path.rstrip("/"), norm_q)
        with self._lock:
            self.calls.append(key)
        raw = self._routes.get(key)
        if raw is None:
            if allow_404:
                return b""
            raise ValueError(f"Unstubbed route: {key!r}")
        return self._maybe_gunzip(raw, decompress)


class TestPathogenwatchClient:
    """Offline tests covering OpenAPI 3.0 schema parsing, routing, caching, and bundle assembly."""

    @staticmethod
    def _json_bytes(payload: Any) -> bytes:
        return json.dumps(payload).encode("utf-8")

    def test_from_dicts_formats_and_roundtrips(self) -> None:
        raw_items = [
            {
                "uuid": "kM6bbYZYy3HGXqdsCswLc2",
                "name": "Panel 573-A",
                "description": "Reference panel A",
                "size": 100,
                "organismId": "573",
                "owner": "shared",
                "access": "PUBLIC",
                "binned": False,
                "showcase": True,
                "createdAt": "2025-02-07T09:37:06.158Z",
            },
            {
                "id": 10537,
                "uuid": "myp3PKqcM1tiqWVmFcEVHn",
                "name": "Panel 562-B",
                "description": None,
                "size": 42,
                "organismId": "562",
                "organismName": "Taxon 562",
                "access": "PUBLIC",
                "binned": False,
                "showcase": False,
                "createdAt": "2024-10-02T10:08:06.047Z",
            },
            {
                "id": 9465,
                "uuid": "oR1yNGu6wXoEgx3RAE2sXR",
                "name": "Archived 666-C",
                "description": "Binned dataset",
                "genomeIds": [101, 102, 103],
                "organismId": "666",
                "supportedOrganism": {"name": "Taxon 666"},
                "owner": "cmi378muh0001r55obktrw6z6",
                "group": "me",
                "access": "PRIVATE",
                "binned": True,
                "showcase": False,
                "createdAt": "2024-05-01T00:00:00.000Z",
            },
            {"id": 99999, "name": "Missing UUID should be skipped"},
        ]
        batch = PathogenwatchCollections.from_dicts(raw_items, organism_names={573: b"Taxon 573"})
        assert len(batch) == 3
        assert not hasattr(batch, "ids")

        r0: PathogenwatchCollection = batch[0]
        assert r0.uuid == b"kM6bbYZYy3HGXqdsCswLc2"
        assert r0.size == 100
        assert r0.organism_id == 573
        assert r0.organism_name == b"Taxon 573"
        assert r0.owner == b"shared"
        assert r0.access == b"PUBLIC"
        assert r0.binned is False
        assert r0.showcase is True

        r1 = batch[1]
        assert r1.uuid == b"myp3PKqcM1tiqWVmFcEVHn"
        assert r1.organism_name == b"Taxon 562"
        assert r1.showcase is False

        r2 = batch[2]
        assert r2.uuid == b"oR1yNGu6wXoEgx3RAE2sXR"
        assert r2.size == 3
        assert r2.organism_name == b"Taxon 666"
        assert r2.owner == b"me"
        assert r2.binned is True

        assert PathogenwatchCollections.from_arrow(batch) == batch
        assert PathogenwatchCollections.from_bytes(batch.to_bytes()) == batch

        row_direct = PathogenwatchCollection(
            uuid=b"row-1",
            name=b"Direct",
            size=5,
            organism_id=573,
            organism_name=b"Taxon 573",
            showcase=True,
        )
        assert row_direct.showcase is True and row_direct.organism_name == b"Taxon 573"

        bundle = PathogenwatchCollectionBundle(uuid=b"kM6bbYZYy3HGXqdsCswLc2", name=b"Panel 573-A", collections=batch)
        assert PathogenwatchCollectionBundle.from_bytes(bundle.to_bytes()) == bundle

    def test_list_collections_organism_caching_and_routing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PW_API_KEY", "env-key-1")
        assert PathogenwatchClient().api_key == "env-key-1"
        monkeypatch.delenv("PW_API_KEY", raising=False)
        monkeypatch.delenv("PATHOGENWATCH_API_KEY", raising=False)
        with pytest.raises(ValueError, match="PW_API_KEY"):
            PathogenwatchClient()
        orgs_payload = [
            {"organismId": "573", "fullName": "Taxon 573"},
            {"organismId": "562", "fullName": "Taxon 562"},
        ]
        list_payload = [
            {
                "uuid": "col-active-573",
                "name": "Active 573",
                "description": "",
                "size": 12,
                "organismId": "573",
                "owner": "shared",
                "access": "PUBLIC",
                "binned": False,
                "showcase": True,
                "createdAt": "2026-01-01T00:00:00.000Z",
            }
        ]
        filtered_list_payload = [
            {
                "uuid": "col-filtered-573",
                "name": "Filtered 573",
                "description": "",
                "size": 8,
                "organismId": "573",
                "owner": "me",
                "access": "PRIVATE",
                "binned": False,
                "showcase": False,
                "createdAt": "2026-02-01T00:00:00.000Z",
            }
        ]
        binned_payload = [
            {
                "id": 101,
                "uuid": "col-binned-562",
                "name": "Binned 562",
                "description": "",
                "genomeIds": [1, 2],
                "organismId": "562",
                "owner": "cuid-1",
                "group": "me",
                "access": "PRIVATE",
                "binned": True,
                "showcase": False,
                "createdAt": "2025-01-01T00:00:00.000Z",
            },
            {
                "id": 102,
                "uuid": "col-binned-573-a",
                "name": "Binned 573 A",
                "description": "",
                "genomeIds": [3, 4, 5],
                "organismId": "573",
                "owner": "cuid-1",
                "group": "me",
                "access": "PRIVATE",
                "binned": True,
                "showcase": False,
                "createdAt": "2025-01-02T00:00:00.000Z",
            },
            {
                "id": 103,
                "uuid": "col-binned-573-b",
                "name": "Binned 573 B",
                "description": "",
                "genomeIds": [6],
                "organismId": "573",
                "owner": "cuid-2",
                "group": "shared",
                "access": "PRIVATE",
                "binned": True,
                "showcase": False,
                "createdAt": "2025-01-03T00:00:00.000Z",
            },
        ]

        routes = {
            ("GET", "/api/organisms/supported", ""): self._json_bytes(orgs_payload),
            ("GET", "/api/collections/list", ""): self._json_bytes(list_payload),
            ("GET", "/api/collections/list", "limit=5&organismId=573&owner=me,shared"): self._json_bytes(
                filtered_list_payload
            ),
            ("GET", "/api/collections/binned", ""): self._json_bytes(binned_payload),
            ("GET", "/api/collections/binned", "limit=2"): self._json_bytes(binned_payload[:2]),
        }
        client = MockPathogenwatchClient(routes)

        # First call fetches collections/list and organisms/supported concurrently
        active = client.list_collections()
        assert len(active) == 1
        assert active[0].organism_name == b"Taxon 573"
        assert active[0].showcase is True
        assert active[0].binned is False
        assert sum(1 for _, p, _ in client.calls if p == "/api/organisms/supported") == 1

        # Second call reuses cached organism lookup and forwards owner + organismId + limit
        filtered = client.list_collections(owner="me,shared", organism_id=573, limit=5)
        assert filtered.uuids.tolist() == [b"col-filtered-573"]
        assert filtered.organism_names.tolist() == [b"Taxon 573"]
        assert sum(1 for _, p, _ in client.calls if p == "/api/organisms/supported") == 1

        # binned=True without owner/organism_id forwards limit directly to collections/binned
        binned_direct = client.list_collections(binned=True, limit=2)
        assert binned_direct.uuids.tolist() == [b"col-binned-562", b"col-binned-573-a"]
        assert binned_direct.sizes.tolist() == [2, 3]
        assert binned_direct.organism_names.tolist() == [b"Taxon 562", b"Taxon 573"]
        assert binned_direct.binned.tolist() == [True, True]

        # binned=True with organism_id + owner filters client-side without unsupported query params
        binned_filtered = client.list_collections(binned=True, organism_id=573, owner="me", limit=1)
        assert binned_filtered.uuids.tolist() == [b"col-binned-573-a"]

        # binned=None merges active and binned collections concurrently
        merged = client.list_collections(binned=None)
        assert merged.uuids.tolist() == [
            b"col-active-573",
            b"col-binned-562",
            b"col-binned-573-a",
            b"col-binned-573-b",
        ]
        assert merged.binned.tolist() == [False, True, True, True]

    def test_list_collections_degrades_gracefully_without_organisms_endpoint(self) -> None:
        routes = {
            ("GET", "/api/collections/list", ""): self._json_bytes(
                [{"uuid": "col-no-org", "name": "No org lookup", "size": 4, "organismId": "573", "showcase": False}]
            )
        }
        client = MockPathogenwatchClient(routes)
        cols = client.list_collections()
        assert len(cols) == 1
        assert cols[0].organism_id == 573
        assert cols[0].organism_name == b""

        # Primary collections/list errors still propagate
        with pytest.raises(ValueError, match="Unstubbed route"):
            client.list_collections(limit=99)

    def test_fetch_collection_bundle_passes_collection_param_on_downloads(self) -> None:
        uuid = "kM6bbYZYy3HGXqdsCswLc2"
        routes = {
            ("GET", "/api/collections/details", f"uuid={uuid}"): self._json_bytes(
                {
                    "id": 10537,
                    "uuid": uuid,
                    "name": "Panel 573",
                    "size": 2,
                    "organismId": "573",
                    "organismName": "Taxon 573",
                    "access": "PUBLIC",
                    "binned": False,
                    "downloads": [{"name": "mlst", "job": "mlst-573-1"}],
                    "trees": [{"name": "Tree", "newick": "(1:0.1,2:0.1);"}],
                }
            ),
            ("GET", "/api/collections/genomes", f"page=1&uuid={uuid}"): self._json_bytes(
                {"genomes": [{"id": 1001}, {"id": 1002}], "hasMore": False}
            ),
            ("POST", "/api/downloads/mlst", f"collection={uuid}&job=mlst-573-1"): b"id,ST\n1001,39\n1002,39\n",
            ("POST", "/api/downloads/metadata", f"collection={uuid}"): b"id,year\n1001,2025\n1002,2025\n",
            ("GET", "/api/downloads/matrix/difference", f"uuid={uuid}"): b",1001,1002\n1001,0,2\n1002,2,0\n",
        }
        client = MockPathogenwatchClient(routes)
        bundle = client.fetch_collection_bundle(uuid, analysis_types=["mlst"])
        assert bundle.uuid == uuid.encode("utf-8")
        assert len(bundle.collections) == 1
        assert bundle.collections[0].organism_name == b"Taxon 573"
        assert bundle.analyses == ((b"mlst", b"id,ST\n1001,39\n1002,39\n"),)
        assert bundle.metadata_csv == b"id,year\n1001,2025\n1002,2025\n"
        assert bundle.matrix_csv == b",1001,1002\n1001,0,2\n1002,2,0\n"
        assert bundle.fallback_newick == b"(1:0.1,2:0.1);"
