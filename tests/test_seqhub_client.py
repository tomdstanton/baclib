r"""Offline deterministic tests for `baclib.client.seqhub`."""

import json
from collections.abc import Callable, Mapping
from http.client import HTTPMessage
from io import BytesIO
from typing import Any, cast
from urllib.error import HTTPError

import numpy as np
import pytest

from baclib.client.seqhub import ProteinAnnotation, ProteinAnnotations, SeqHubClient
from baclib.seq.models import Seqs

type _StubFn = Callable[[Any, Mapping[Any, Any]], list[Any]]


class TestSeqHubClient:
    """Offline tests covering ProteinAnnotations, Bearer auth, vectorized preprocessing, and batching."""

    def test_protein_annotations_from_dicts_keyed_and_roundtrips(self) -> None:
        raw_items: list[dict[str, Any]] = [
            {
                "id": "P0A6F5",
                "description": "Chaperonin GroEL",
                "score": 0.954,
                "percentIdentity": 98.2,
                "queryCoverage": 100.0,
            },
            {
                "id": "P54735",
                "description": "Serine/threonine-protein kinase D",
                "score": 0.729,
                "percentIdentity": None,
                "queryCoverage": None,
            },
        ]
        anns = ProteinAnnotations.from_dicts(raw_items, query_ids=np.array([b"groL", b"pknD"]))
        assert len(anns) == 2
        row0: ProteinAnnotation = anns[b"groL"]
        assert row0.query_id == b"groL"
        assert row0.accession == b"P0A6F5"
        assert row0.description == b"Chaperonin GroEL"
        assert np.isclose(row0.score, 0.954, atol=1e-4)
        assert np.isclose(row0.fident, 0.982, atol=1e-4)
        assert np.isclose(row0.query_coverage, 1.0, atol=1e-4)

        row1 = anns[1]
        assert row1.accession == b"P54735" and np.isnan(row1.fident) and np.isnan(row1.query_coverage)

        assert ProteinAnnotations.from_arrow(anns) == anns
        assert ProteinAnnotations.from_bytes(anns.to_bytes()) == anns
        assert ProteinAnnotations.from_dicts([]) == ProteinAnnotations.empty()

        with pytest.raises(TypeError, match="BytesArray"):
            ProteinAnnotations.from_dicts(raw_items, query_ids=cast(Any, [b"groL", b"pknD"]))
        with pytest.raises(ValueError, match="query_ids length"):
            ProteinAnnotations.from_dicts(raw_items, query_ids=np.array([b"only_one"]))
        with pytest.raises(ValueError, match="query_ids length"):
            ProteinAnnotations.from_dicts([], query_ids=np.array([b"extra"]))

    def test_auth_env_resolution_and_base_url_normalization(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SEQHUB_TOKEN", raising=False)
        monkeypatch.delenv("SEQHUB_API_KEY", raising=False)
        with pytest.raises(ValueError, match="SEQHUB_TOKEN"):
            SeqHubClient()

        monkeypatch.setenv("SEQHUB_API_KEY", "seqhub_fallback")
        with SeqHubClient() as c_fb:
            assert c_fb.api_key == "seqhub_fallback"
            assert c_fb.headers["Authorization"] == "Bearer seqhub_fallback"
            assert "seqhub_fallback" not in repr(c_fb)

        monkeypatch.setenv("SEQHUB_TOKEN", "Bearer seqhub_primary")
        with SeqHubClient(base_url="https://api.seqhub.org") as c_pri:
            assert c_pri.api_key == "seqhub_primary"
            assert c_pri.headers["Authorization"] == "Bearer seqhub_primary"
            assert c_pri.base_url == "https://api.seqhub.org/api/v1"

        with SeqHubClient(api_key="seqhub_explicit", base_url="https://proxy.example/api/v1/") as c_exp:
            assert c_exp.api_key == "seqhub_explicit"
            assert c_exp.base_url == "https://proxy.example/api/v1"

    def test_annotate_proteins_dedup_vectorized_norm_and_sliced_seqs(self, stub_client: _StubFn) -> None:
        seqs = Seqs.from_parts(
            [b"skip0", b"q_lower_star", b"q_upper", b"q_oj_star", b"q_x_dup", b"q_distinct"],
            [b"INVALID99", b"mkvl*", b"MKVL", b"Mkvloj**", b"MKVLXX", b"MSTNPKPQRU"],
        )
        sliced = seqs[1:]

        annotations_by_seq = {
            "MKVL": {
                "id": "A7MXP0",
                "description": "Vitamin B12-binding protein",
                "score": 0.98,
                "percentIdentity": 33.7,
                "queryCoverage": 86.5,
            },
            "MKVLXX": {
                "id": "Q47085",
                "description": "Permease CbrB",
                "score": 0.85,
                "percentIdentity": 41.0,
                "queryCoverage": None,
            },
            "MSTNPKPQRU": {
                "id": "Q7N3Q4",
                "description": "Import ATP-binding protein BtuD",
                "score": 0.91,
                "percentIdentity": 62.5,
                "queryCoverage": 95.0,
            },
        }

        sent_chunks: list[list[str]] = []

        def _handle(call: Any) -> dict[str, Any]:
            assert call.headers["Authorization"] == "Bearer seqhub_test"
            payload = json.loads(call.body.decode("utf-8"))
            chunk = payload["sequences"]
            sent_chunks.append(chunk)
            return {"annotations": [annotations_by_seq[s] for s in chunk]}

        client = SeqHubClient(api_key="seqhub_test", max_concurrency=2)
        calls = stub_client(client, {("POST", "/api/v1/protein-annotations"): _handle})

        assert client.annotate_proteins(Seqs.empty()) == ProteinAnnotations.empty()
        assert len(calls) == 0

        anns = client.annotate_proteins(sliced, batch_size=2)
        assert len(calls) == 2
        assert sent_chunks == [["MKVL", "MKVLXX"], ["MSTNPKPQRU"]]
        assert anns.query_ids.tolist() == [b"q_lower_star", b"q_upper", b"q_oj_star", b"q_x_dup", b"q_distinct"]
        assert anns.accessions.tolist() == [b"A7MXP0", b"A7MXP0", b"Q47085", b"Q47085", b"Q7N3Q4"]
        assert np.isclose(anns[b"q_lower_star"].fident, 0.337, atol=1e-4)
        assert np.isclose(anns[b"q_upper"].query_coverage, 0.865, atol=1e-4)
        assert np.isnan(anns[b"q_oj_star"].query_coverage)
        assert np.isclose(anns[b"q_distinct"].fident, 0.625, atol=1e-4)

    def test_validation_guards_and_problem_detail_errors(self, stub_client: _StubFn) -> None:
        client = SeqHubClient(api_key="seqhub_test")
        calls = stub_client(client, {})

        with pytest.raises(TypeError, match="Seqs"):
            client.annotate_proteins(cast(Any, ["MKVL"]))
        for bad_bs in (0, 129):
            with pytest.raises(ValueError, match="batch_size"):
                client.annotate_proteins(Seqs.from_parts([b"a"], [b"MKVL"]), batch_size=bad_bs)
        for bad_seq in (b"", b"**", b"M" * 15_001, b"MK*VL", b"MK9VL"):
            with pytest.raises(ValueError):
                client.annotate_proteins(Seqs.from_parts([b"bad"], [bad_seq]))
        assert len(calls) == 0

        problem = json.dumps(
            {
                "title": "Unprocessable Entity",
                "status": 422,
                "detail": "Validation failed",
                "errors": [{"location": "body.sequences.0", "detail": "Invalid character", "type": "value_error"}],
            }
        ).encode("utf-8")
        err_422 = HTTPError(
            "https://api.seqhub.org/api/v1/protein-annotations",
            422,
            "Unprocessable Entity",
            HTTPMessage(),
            BytesIO(problem),
        )
        stub_client(client, {("POST", "/api/v1/protein-annotations"): err_422})
        with pytest.raises(HTTPError, match="Validation failed; body.sequences.0: Invalid character"):
            client.annotate_proteins(Seqs.from_parts([b"p1"], [b"MKVL"]))

        stub_client(client, {("POST", "/api/v1/protein-annotations"): {"annotations": []}})
        with pytest.raises(ValueError, match="returned 0 annotations for 1"):
            client.annotate_proteins(Seqs.from_parts([b"p1"], [b"MKVL"]))
