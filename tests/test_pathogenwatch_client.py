r"""Offline deterministic tests for `baclib.client.pathogenwatch`."""

from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
import pytest

from baclib.client.pathogenwatch import (
    PathogenwatchClient,
    PathogenwatchCollection,
    PathogenwatchCollections,
)

type _StubFn = Callable[[Any, Mapping[Any, Any]], list[Any]]


class TestPathogenwatchClient:
    """Offline tests covering PathogenwatchCollections, list_collections, DistanceMatrices, and PhyloTrees."""

    def test_from_dicts_formats_and_roundtrips(self) -> None:
        raw_items: list[dict[str, Any]] = [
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
        assert len(batch) == 3 and not hasattr(batch, "ids")

        r0: PathogenwatchCollection = batch[0]
        assert r0.uuid == b"kM6bbYZYy3HGXqdsCswLc2" and r0.size == 100
        assert r0.organism_id == 573 and r0.organism_name == b"Taxon 573"
        assert r0.owner == b"shared" and r0.access == b"PUBLIC" and r0.showcase is True
        assert batch[1].organism_name == b"Taxon 562" and batch[2].size == 3 and batch[2].owner == b"me"

        assert PathogenwatchCollections.from_arrow(batch) == batch
        assert PathogenwatchCollections.from_bytes(batch.to_bytes()) == batch

        row_direct = PathogenwatchCollection(
            uuid=b"row-1", name=b"Direct", size=5, organism_id=573, organism_name=b"Taxon 573", showcase=True
        )
        assert row_direct.showcase is True and row_direct.organism_name == b"Taxon 573"

    def test_list_collections_caching_routing_and_degradation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        stub_client: _StubFn,
    ) -> None:
        monkeypatch.setenv("PW_API_KEY", "env-key-1")
        assert PathogenwatchClient().api_key == "env-key-1"
        monkeypatch.delenv("PW_API_KEY", raising=False)
        monkeypatch.delenv("PATHOGENWATCH_API_KEY", raising=False)
        with pytest.raises(ValueError, match="PW_API_KEY"):
            PathogenwatchClient()
        pw_cfg = PathogenwatchClient(
            api_key="test-key", base_url="https://pw.example", user_agent="pw-ua/1", headers={"X-Team": "bio"}
        )
        assert pw_cfg.base_url == "https://pw.example/api" and pw_cfg.headers["X-API-Key"] == "test-key"

        orgs_payload = [
            {"organismId": "573", "fullName": "Taxon 573"},
            {"organismId": "562", "fullName": "Taxon 562"},
        ]
        active_payload = [
            {
                "uuid": "col-active-573",
                "name": "Active 573",
                "size": 12,
                "organismId": "573",
                "owner": "shared",
                "access": "PUBLIC",
                "binned": False,
                "showcase": True,
            }
        ]
        filtered_payload = [
            {
                "uuid": "col-filtered-573",
                "name": "Filtered 573",
                "size": 8,
                "organismId": "573",
                "owner": "me",
                "access": "PRIVATE",
                "binned": False,
            }
        ]
        binned_payload = [
            {
                "uuid": "col-binned-562",
                "name": "B562",
                "genomeIds": [1, 2],
                "organismId": "562",
                "group": "me",
                "binned": True,
            },
            {
                "uuid": "col-binned-573-a",
                "name": "B573A",
                "genomeIds": [3, 4, 5],
                "organismId": "573",
                "group": "me",
                "binned": True,
            },
            {
                "uuid": "col-binned-573-b",
                "name": "B573B",
                "genomeIds": [6],
                "organismId": "573",
                "group": "shared",
                "binned": True,
            },
        ]

        client = PathogenwatchClient(api_key="test-key", polite_delay=0.0, max_concurrency=4)
        calls = stub_client(
            client,
            {
                ("/api/organisms/supported", ""): orgs_payload,
                ("/api/collections/list", ""): active_payload,
                ("/api/collections/list", "limit=5&organismId=573&owner=me,shared"): filtered_payload,
                ("/api/collections/binned", ""): binned_payload,
                ("/api/collections/binned", "limit=2"): binned_payload[:2],
            },
        )

        active = client.list_collections()
        assert len(active) == 1 and active[0].organism_name == b"Taxon 573"
        assert sum(1 for c in calls if c.path == "/api/organisms/supported") == 1

        filtered = client.list_collections(owner="me,shared", organism_id=573, limit=5)
        assert filtered.uuids.tolist() == [b"col-filtered-573"] and filtered.organism_names.tolist() == [b"Taxon 573"]

        binned_direct = client.list_collections(binned=True, limit=2)
        assert binned_direct.uuids.tolist() == [b"col-binned-562", b"col-binned-573-a"]
        assert binned_direct.sizes.tolist() == [2, 3]

        binned_filtered = client.list_collections(binned=True, organism_id=573, owner="me", limit=1)
        assert binned_filtered.uuids.tolist() == [b"col-binned-573-a"]

        merged = client.list_collections(binned=None)
        assert len(merged) == 4 and merged.binned.tolist() == [False, True, True, True]

        no_org = PathogenwatchClient(api_key="test-key", polite_delay=0.0, max_concurrency=4)
        stub_client(
            no_org,
            {
                ("/api/organisms/supported", ""): 404,
                ("/api/collections/list", ""): [
                    {"uuid": "col-no-org", "name": "No org", "size": 4, "organismId": "573"}
                ],
            },
        )
        cols = no_org.list_collections()
        assert len(cols) == 1 and cols[0].organism_name == b""

    def test_fetch_distance_matrices_and_trees_batch_scatter(self, stub_client: _StubFn) -> None:
        u1, u2 = "col-uuid-1", "col-uuid-2"
        client = PathogenwatchClient(api_key="test-key", polite_delay=0.0, max_concurrency=4)
        calls = stub_client(
            client,
            {
                ("/api/downloads/matrix/difference", f"uuid={u1}"): b",1001,1002\n1001,0,2\n1002,2,0\n",
                ("/api/downloads/matrix/difference", f"uuid={u2}"): b",10,20,30\n10,0,1,4\n20,1,0,5\n30,4,5,0\n",
                ("/api/downloads/matrix/difference", "uuid=missing"): 404,
                ("/api/collections/details", f"uuid={u1}"): {"trees": [{"newick": "(1:0.1,2:0.2);"}]},
                ("/api/collections/details", f"uuid={u2}"): {"trees": [{"newick": "((1:0.1,2:0.1):0.2,3:0.3);"}]},
                ("/api/collections/details", "uuid=no-tree"): {"trees": []},
            },
        )

        # Duplicate UUIDs trigger only 1 fetch per unique UUID and scatter 1-to-1 to input order.
        req_uuids = np.array([u2.encode(), u1.encode(), u2.encode()])
        dms = client.fetch_distance_matrices(req_uuids)
        assert len(dms) == 3
        assert sum(1 for c in calls if "/matrix/" in c.path) == 2
        assert dms.to_dense(0).shape == (3, 3) and dms.to_dense(1).shape == (2, 2)
        np.testing.assert_allclose(dms.to_dense(0), dms.to_dense(2))
        assert dms[1].taxon_ids.tolist() == [1001, 1002]

        # Accepts PathogenwatchCollections Batch directly.
        cols = PathogenwatchCollections.from_dicts([{"uuid": u1, "name": "C1"}, {"uuid": u2, "name": "C2"}])
        trees = client.fetch_trees(cols)
        assert len(trees) == 2 and int(trees[:1].is_leaf.sum()) == 2 and int(trees[1:2].is_leaf.sum()) == 3

        with pytest.raises(TypeError, match="BytesArray"):
            client.fetch_distance_matrices(cast(Any, u1))
        with pytest.raises(KeyError):
            client.fetch_distance_matrices(np.array([b"missing"]))
        with pytest.raises(KeyError):
            client.fetch_trees(np.array([b"no-tree"]))
