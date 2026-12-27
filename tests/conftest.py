r"""Pytest configuration pinning single-threaded native execution per `pytest-xdist` worker and shared HTTP client stub."""

import importlib
import json
import os
import threading
from collections import deque
from collections.abc import Callable, Mapping
from http.client import HTTPMessage
from pathlib import Path
from typing import Any, NamedTuple
from urllib.error import HTTPError
from urllib.parse import parse_qsl, urlsplit

import pytest

_MISSING = object()


class StubCall(NamedTuple):
    """Captured outbound HTTP request recorded by `stub_client`."""

    method: str
    path: str
    query: str
    body: bytes
    headers: dict[str, str]


def pytest_configure(config: pytest.Config) -> None:
    del config
    if "PYTEST_XDIST_WORKER" in os.environ:
        os.environ.setdefault("BACLIB_THREADS", "1")
    if os.environ.get("BACLIB_REQUIRE_WHEEL") == "1":
        baclib_mod = importlib.import_module("baclib")
        mod_file = baclib_mod.__file__ or importlib.import_module("baclib.interval").__file__
        assert mod_file is not None
        parts = Path(mod_file).resolve().parts
        assert "site-packages" in parts, f"Expected baclib loaded from installed wheel, got {mod_file}"


@pytest.fixture
def stub_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Any, Mapping[Any, Any]], list[StubCall]]:
    """Patch `client.request_bytes` & `arequest_bytes` against normalized `(verb, path, sorted_query)` routes."""

    def _install(client: Any, routes: Mapping[Any, Any]) -> list[StubCall]:
        table = {k: deque(v) if isinstance(v, deque) else v for k, v in routes.items()}
        lock = threading.Lock()
        calls: list[StubCall] = []

        def _dispatch(
            method: str | bytes,
            endpoint: str | bytes,
            *,
            allow_404: bool = False,
            decompress: bool = False,
            include_default_headers: bool = True,
            **kwargs: Any,
        ) -> bytes:
            verb, full_url, req_headers, body = client._prepare_request_args(
                method, endpoint, include_default_headers=include_default_headers, **kwargs
            )
            parsed = urlsplit(full_url)
            q_pairs = sorted(parse_qsl(parsed.query, keep_blank_values=True))
            norm_q = "&".join(f"{k}={v}" for k, v in q_pairs)
            path = parsed.path.rstrip("/")
            raw_body = bytes(body) if body is not None else b""
            call = StubCall(verb, path, norm_q, raw_body, dict(req_headers))
            with lock:
                calls.append(call)
                item = table.get((verb, path, norm_q), _MISSING)
                if item is _MISSING and verb == "GET":
                    item = table.get((path, norm_q), _MISSING)
                if item is _MISSING:
                    item = table.get((verb, path), _MISSING)
                if isinstance(item, deque):
                    if not item:
                        raise AssertionError(f"Exhausted stubbed response queue for route: {(verb, path, norm_q)!r}")
                    item = item.popleft()
            if item is _MISSING:
                raise ValueError(f"Unstubbed route: {(verb, path, norm_q)!r}")
            if callable(item):
                item = item(call)
            if isinstance(item, int) and not isinstance(item, bool):
                if item == 404 and allow_404:
                    return b""
                raise HTTPError(full_url, item, f"HTTP {item}", HTTPMessage(), None)
            if isinstance(item, HTTPError):
                if item.code == 404 and allow_404:
                    return b""
                raise item
            if isinstance(item, Exception):
                raise item
            raw = (
                item
                if isinstance(item, bytes)
                else (item.encode("utf-8") if isinstance(item, str) else json.dumps(item).encode("utf-8"))
            )
            return client._maybe_gunzip(raw, decompress)

        async def _adispatch(method: str | bytes, endpoint: str | bytes, **kwargs: Any) -> bytes:
            return _dispatch(method, endpoint, **kwargs)

        monkeypatch.setattr(client, "request_bytes", _dispatch)
        monkeypatch.setattr(client, "arequest_bytes", _adispatch)
        return calls

    return _install
