r"""Unified binary-first HTTP/1.1 keep-alive client built on standard-library transport primitives.

Provides [`Client`][baclib.client.base.Client], [`AsyncClientProxy`][baclib.client.base.AsyncClientProxy],
and [`HttpStreamReader`][baclib.client.base.HttpStreamReader] as the shared transport layer
for every microbial genomics repository client in `baclib.client`. Built strictly on Python's
standard library (`http.client`, `urllib`, `ssl`, `compression.zlib`, and `asyncio`), it adds
zero third-party HTTP runtime dependencies.

Key transport mechanisms:

- **Per-host keep-alive pooling**: Reuses open HTTP/HTTPS sockets via thread-safe `LifoQueue`
  pools keyed by `(scheme, host, port)` and transparently replaces stale server-closed sockets.
- **Global rate pacing & exponential retry backoff**: Coordinates request spacing across
  concurrent threads and `asyncio` tasks via a shared monotonic dispatch horizon spaced by
  `polite_delay`. Transient transport errors and retryable HTTP status codes (default
  `429, 502, 503, 504`) advance the global cooldown horizon exponentially on attempt
  $k \in \{0, \dots, R - 1\}$:

  $$\Delta t_k = t_0 \cdot 2^k, \qquad t_{\text{next}} \leftarrow \max(t_{\text{next}},\; t_{\text{now}} + \Delta t_k)$$

  where $t_0 = \text{retry\_backoff}$ and $R = \text{max\_retries}$.
- **Streaming binary I/O**: [`Client.stream_reader`][baclib.client.base.Client.stream_reader]
  exposes a [`RawIOBase`][io.RawIOBase] stream with lazy gzip magic-byte (`0x1f 0x8b`) detection
  and [`ProgressReporter`][baclib.client.progress.ProgressReporter] integration that feeds
  directly into `FastaReader` or `BaseReader`.
- **Bounded concurrency**: [`Client.map_batches`][baclib.client.base.Client.map_batches],
  [`Client.map_concurrent`][baclib.client.base.Client.map_concurrent], and
  [`Client.amap_concurrent`][baclib.client.base.Client.amap_concurrent] execute sync or async
  chunk fetchers under an `asyncio.Semaphore(max_concurrency)`.

Examples:
    Configure a client offline, inspect credential redaction, and run local bounded batching:

    ```python
    from baclib.client.base import Client

    with Client(
        "https://api.example.org/v1/",
        api_key_header="X-API-Key",
        api_key="secret-token",
        max_concurrency=2,
    ) as client:
        assert client.base_url == "https://api.example.org/v1"
        assert "secret-token" not in repr(client)
        batches = client.map_batches(["GCF_000005845.2", "NZ_CP009273.1", "NC_000913.3"], 2, list)
        assert batches == [["GCF_000005845.2", "NZ_CP009273.1"], ["NC_000913.3"]]
    ```

    Perform live synchronous or asynchronous HTTP requests against a REST endpoint:

    <!-- live-network -->
    ```python
    from baclib.client.base import Client

    with Client("https://rest.uniprot.org", polite_delay=0.05) as client:
        entry = client.get_json("uniprotkb/P0A7V0.json")
        assert entry["primaryAccession"] == "P0A7V0"
    ```
"""

import asyncio
import functools
import hashlib
import inspect
import ssl
import threading
import time
from collections.abc import Buffer, Callable, Iterable, Mapping, Sequence
from compression import zlib
from concurrent.futures import ThreadPoolExecutor
from http.client import (
    CannotSendRequest,
    HTTPConnection,
    HTTPException,
    HTTPMessage,
    HTTPResponse,
    HTTPSConnection,
    RemoteDisconnected,
)
from io import BytesIO, RawIOBase
from itertools import batched
from json import dumps as json_dumps
from json import loads as json_loads
from queue import Empty, Full, LifoQueue
from types import TracebackType
from typing import Any, ClassVar, Self
from urllib.error import HTTPError
from urllib.parse import urlencode, urljoin, urlsplit

import numpy as np

from baclib.client.progress import ProgressReporter
from baclib.io.base import _BaseIO
from baclib.types import Types


class HttpStreamReader(RawIOBase):
    """Readable binary `RawIOBase` stream wrapping a pooled `http.client.HTTPResponse`.

    Inspects the first received chunk for the gzip magic header (`0x1f 0x8b`) and transparently
    decompresses on the fly when `decompress=True`. Reports byte-level progress to the active
    [`ProgressReporter`][baclib.client.progress.ProgressReporter] when the server provides a
    positive `Content-Length` header, and returns the underlying keep-alive socket to the
    [`Client`][baclib.client.base.Client] connection pool once EOF is reached cleanly.

    Construct via [`Client.stream_reader`][baclib.client.base.Client.stream_reader] and manage
    with a `with` statement to ensure sockets are always released or closed.
    """

    __slots__ = (
        "_client",
        "_endpoint",
        "_chunk_size",
        "_allow_404",
        "_decompress",
        "_pool_key",
        "_conn",
        "_resp",
        "_total_bytes",
        "_received",
        "_t_req",
        "_checked_magic",
        "_decompressor",
        "_pending",
        "_eof",
        "_closed_flag",
    )

    def __init__(
        self,
        client: Client,
        opener: Callable[[], tuple[Client.PoolKey, HTTPConnection, HTTPResponse, float]],
        endpoint: str,
        *,
        chunk_size: int = 65536,
        allow_404: bool = False,
        decompress: bool = True,
    ) -> None:
        super().__init__()
        self._client = client
        self._endpoint = endpoint
        self._chunk_size = max(4096, int(chunk_size))
        self._allow_404 = bool(allow_404)
        self._decompress = bool(decompress)
        self._pool_key: Client.PoolKey | None = None
        self._conn: HTTPConnection | None = None
        self._resp: HTTPResponse | None = None
        self._total_bytes: int | None = None
        self._received: int = 0
        self._t_req: float = time.perf_counter()
        self._checked_magic: bool = False
        self._decompressor: Any = None
        self._pending: bytes = b""
        self._eof: bool = False
        self._closed_flag: bool = False
        self._open(opener)

    def _open(self, opener: Callable[[], tuple[Client.PoolKey, HTTPConnection, HTTPResponse, float]]) -> None:
        try:
            key, conn, resp, t_req = opener()
            self._pool_key = key
            self._conn = conn
            self._resp = resp
            self._t_req = t_req
            self._total_bytes = (
                n
                if (raw_len := resp.getheader("Content-Length")) and raw_len.isdigit() and (n := int(raw_len)) > 0
                else None
            )
        except HTTPError as exc:
            if self._allow_404 and exc.code == 404:
                self._eof = True
                return
            raise

    def _close_transport(self, *, reusable: bool = False) -> None:
        if self._conn is not None:
            conn = self._conn
            key = self._pool_key
            resp = self._resp
            self._conn = None
            self._pool_key = None
            self._resp = None
            can_reuse = bool(reusable and key is not None and resp is not None and not resp.will_close)
            try:
                if can_reuse and key is not None:
                    self._client._release_connection(key, conn, reusable=True)
                else:
                    conn.close()
            finally:
                self._client.polite_sleep(self._t_req)

    def readable(self) -> bool:
        """Return `True`, indicating that this stream supports binary reads.

        Returns:
            Always `True`.
        """
        return True

    def _report_stream_progress(self, prog: Any | None = None) -> None:
        if self._total_bytes is None:
            return
        rep = ProgressReporter.current() if prog is None else prog
        if rep.is_active:
            rep.report(
                min(1.0, self._received / self._total_bytes),
                detail=f"Streaming {self._endpoint} ({self._received:,} / {self._total_bytes:,} B)",
            )

    def _pull_next_decoded_chunk(self, amount: int) -> bytes:
        if self._eof or self._resp is None:
            return b""
        prog = ProgressReporter.current()
        while chunk := self._resp.read(max(self._chunk_size, amount)):
            self._received += len(chunk)
            self._report_stream_progress(prog)

            if not self._checked_magic:
                self._checked_magic = True
                if self._decompress and chunk.startswith(_BaseIO.MAGIC_GZIP):
                    self._decompressor = zlib.decompressobj(Client.GZIP_WBITS)

            if self._decompressor is None:
                return chunk

            if out := self._decompressor.decompress(chunk):
                return out

        self._eof = True
        self._close_transport(reusable=True)
        if self._decompressor is not None:
            tail = self._decompressor.flush()
            self._decompressor = None
            return tail
        return b""

    def readinto(self, b: Buffer) -> int:
        """Read up to `len(b)` decoded bytes directly into writable buffer `b`.

        Uses a zero-copy `HTTPResponse.readinto` fast path when the response is known to be
        uncompressed and no buffered bytes remain.

        Args:
            b: Writable buffer implementing the Python buffer protocol.

        Returns:
            Number of bytes written into `b`, or `0` at end-of-stream.

        Raises:
            ValueError: If the stream has already been closed.
        """
        if self._closed_flag:
            raise ValueError("I/O operation on closed HttpStreamReader.")
        mv = memoryview(b).cast("B")
        target_len = len(mv)
        if target_len == 0:
            return 0

        # Fast zero-copy path when stream is known to be uncompressed and no pending buffer remains
        if self._checked_magic and self._decompressor is None and not self._pending:
            if self._eof or self._resp is None:
                return 0
            n = self._resp.readinto(mv)
            if not n:
                self._eof = True
                self._close_transport(reusable=True)
                return 0
            self._received += n
            self._report_stream_progress()
            return n

        data = self.read(target_len)
        n = len(data)
        mv[:n] = data
        return n

    def read(self, size: int | None = -1) -> bytes:
        """Read and return up to `size` decoded bytes from the HTTP response stream.

        Args:
            size: Maximum number of bytes to return. Passing `None` or a negative integer
                reads until EOF via [`readall`][baclib.client.base.HttpStreamReader.readall].

        Returns:
            Decoded bytes read from the stream (`b""` at EOF or when `size == 0`).

        Raises:
            ValueError: If the stream has already been closed.
        """
        if self._closed_flag:
            raise ValueError("I/O operation on closed HttpStreamReader.")
        if size is None or size < 0:
            return self.readall()
        if size == 0:
            return b""

        if self._pending:
            if len(self._pending) <= size:
                out = self._pending
                self._pending = b""
                return out
            out = self._pending[:size]
            self._pending = self._pending[size:]
            return out

        chunk = self._pull_next_decoded_chunk(size)
        if len(chunk) <= size:
            return chunk
        self._pending = chunk[size:]
        return chunk[:size]

    def readall(self) -> bytes:
        """Drain and return all remaining decoded bytes until EOF.

        Returns:
            Concatenated remaining bytes from the HTTP response stream.

        Raises:
            ValueError: If the stream has already been closed.
        """
        if self._closed_flag:
            raise ValueError("I/O operation on closed HttpStreamReader.")
        parts: list[bytes] = []
        if self._pending:
            parts.append(self._pending)
            self._pending = b""
        while chunk := self._pull_next_decoded_chunk(self._chunk_size):
            parts.append(chunk)
        return b"".join(parts)

    def close(self) -> None:
        """Close the stream and release or close the underlying HTTP connection.

        If EOF was reached cleanly and the server permits keep-alive, the connection is
        returned to the parent [`Client`][baclib.client.base.Client] pool; otherwise the
        socket is closed immediately.
        """
        if not self._closed_flag:
            self._closed_flag = True
            self._pending = b""
            self._close_transport(reusable=self._eof)
        super().close()


class AsyncClientProxy[C: Client]:
    """Asynchronous proxy dispatching [`Client`][baclib.client.base.Client] methods over `asyncio`.

    Attribute lookups first check for a native coroutine method named `a<method>` (such as
    `aget_bytes` or `aget_json`) on the wrapped client so rate pacing and retries remain
    non-blocking; other synchronous callables are transparently offloaded via
    [`asyncio.to_thread`][asyncio.to_thread].

    Obtain an instance via [`Client.as_async`][baclib.client.base.Client.as_async] or by
    entering `async with client:`.
    """

    __slots__ = ("_client",)

    def __init__(self, client: C) -> None:
        self._client = client

    @property
    def sync_client(self) -> C:
        """Underlying synchronous [`Client`][baclib.client.base.Client] instance."""
        return self._client

    def __repr__(self) -> str:
        return f"AsyncClientProxy({self._client!r})"

    def __cache_fingerprint__(self) -> tuple[str, str, str]:
        return self._client.__cache_fingerprint__()

    async def aclose(self) -> None:
        """Close all pooled connections held by the wrapped synchronous client."""
        self._client.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def __getattr__(self, name: str) -> Any:
        # Prefer native async transport methods (`aget_bytes`, `arequest_bytes`, etc.) when present
        async_alt = getattr(self._client, f"a{name}", None)
        if callable(async_alt) and inspect.iscoroutinefunction(async_alt):
            return async_alt

        attr = getattr(self._client, name)
        if not callable(attr) or inspect.iscoroutinefunction(attr):
            return attr

        @functools.wraps(attr)
        async def _async_method(*args: Any, **kwargs: Any) -> Any:
            return await asyncio.to_thread(attr, *args, **kwargs)

        _async_method.__dict__["__self__"] = self._client
        return _async_method


class Client:
    r"""Binary-first HTTP/1.1 keep-alive client powered by standard-library `http.client`, `urllib`, and `asyncio`.

    Provides raw-byte transport methods ([`request_bytes`][baclib.client.base.Client.request_bytes],
    [`get_bytes`][baclib.client.base.Client.get_bytes], [`post_bytes`][baclib.client.base.Client.post_bytes]),
    JSON helpers ([`request_json`][baclib.client.base.Client.request_json],
    [`get_json`][baclib.client.base.Client.get_json], [`post_json`][baclib.client.base.Client.post_json]),
    their native `asyncio` counterparts (`arequest_bytes`, `aget_bytes`, `amap_concurrent`),
    and a context-managed binary [`HttpStreamReader`][baclib.client.base.HttpStreamReader]
    ([`stream_reader`][baclib.client.base.Client.stream_reader]) that feeds directly into
    [`BaseReader`][baclib.io.base.BaseReader] / [`FastaReader`][baclib.io.fasta.FastaReader].

    Retryable HTTP status codes (`retry_statuses`) and transient socket disconnects trigger
    exponential cooldown backoff across all concurrent workers:

    $$\Delta t_k = \text{retry\_backoff} \cdot 2^k, \qquad k \in \{0, 1, \dots, \text{max\_retries} - 1\}$$

    Cross-host HTTP redirects automatically strip `api_key_header` to prevent credential leakage.

    Attributes:
        REDIRECT_STATUSES: HTTP status codes followed automatically when `follow_redirects=True`
            (`301`, `302`, `303`, `307`, `308`).
        MAX_REDIRECTS: Maximum redirect hops allowed per request before raising `HTTPError` (310).
        TRANSIENT_CONN_ERRORS: Socket and HTTP protocol exception types retried automatically.
        GZIP_WBITS: `zlib` window-bits flag (`16 + MAX_WBITS`) enabling gzip stream decoding.
        base_url (str): Normalized base URL with trailing slashes stripped.
        api_key_header (str | None): HTTP header name carrying `api_key`, or `None`.
        user_agent (str): Default `User-Agent` header sent on every request.
        timeout (float): Per-socket connect and read timeout in seconds.
        follow_redirects (bool): Whether HTTP 3xx redirects are followed automatically.
        max_concurrency (int): Maximum concurrent requests permitted by `map_concurrent` and
            `amap_concurrent`.
        polite_delay (float): Minimum global inter-request spacing in seconds across workers.
        max_retries (int): Maximum retry attempts after an initial retryable failure.
        retry_backoff (float): Base cooldown duration $t_0$ in seconds for exponential backoff.
        retry_statuses (frozenset[int]): HTTP status codes that trigger exponential retry backoff.
        recorder (Any | None): Optional HTTP cassette recorder hook used in replay tests.
        headers (dict[str, str]): Default HTTP headers merged into every outbound request.

    Examples:
        Construct a client and inspect its async proxy and deterministic cache fingerprint offline:

        ```python
        from baclib.client.base import Client

        client = Client("https://rest.kegg.jp", polite_delay=0.35, max_concurrency=3)
        proxy = client.as_async()
        assert proxy.sync_client is client
        assert client.__cache_fingerprint__()[1] == "https://rest.kegg.jp"
        client.close()
        ```

        Stream a remote text payload with automatic gzip handling:

        <!-- live-network -->
        ```python
        from baclib.client.base import Client

        with Client("https://rest.kegg.jp", polite_delay=0.35) as client:
            raw = client.get_bytes("info/kegg")
            assert b"kegg" in raw.lower()
        ```
    """

    type PoolKey = tuple[str, str, int]
    type IdLike = str | bytes | np.bytes_
    type IdInput = IdLike | Sequence[IdLike]
    type IntIdInput = int | np.integer | Sequence[int | np.integer]

    REDIRECT_STATUSES: ClassVar[frozenset[int]] = frozenset((301, 302, 303, 307, 308))
    MAX_REDIRECTS: ClassVar[int] = 10
    TRANSIENT_CONN_ERRORS: ClassVar[tuple[type[BaseException], ...]] = (
        RemoteDisconnected,
        CannotSendRequest,
        BrokenPipeError,
        ConnectionResetError,
        TimeoutError,
        HTTPException,
        OSError,
    )
    GZIP_WBITS: ClassVar[int] = 16 + zlib.MAX_WBITS

    def __init__(
        self,
        base_url: str | bytes,
        api_key_header: str | bytes | None = None,
        api_key: str | bytes | None = None,
        user_agent: str | bytes = "baclib-client/0.1",
        timeout: float = 30.0,
        *,
        max_concurrency: int = 5,
        polite_delay: float = 0.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        retry_statuses: Iterable[int] = (429, 502, 503, 504),
        follow_redirects: bool = True,
        recorder: Any | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        clean_base = self._to_str(base_url).rstrip("/")
        self.base_url: str = clean_base
        self.api_key_header: str | None = self._to_str(api_key_header) if api_key_header is not None else None
        self._api_key: str | None = self._to_str(api_key) if api_key is not None else None
        self.user_agent: str = self._to_str(user_agent)
        self.timeout = float(timeout)
        self.follow_redirects = bool(follow_redirects)
        self.max_concurrency = max(1, int(max_concurrency))
        self.polite_delay = float(polite_delay)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff = max(0.0, float(retry_backoff))
        self.retry_statuses: frozenset[int] = frozenset(int(s) for s in retry_statuses)
        self.recorder = recorder
        self._rate_lock = threading.Lock()
        self._next_request_ts: float = 0.0
        self._pool_lock = threading.Lock()
        self._pools: dict[Client.PoolKey, LifoQueue[HTTPConnection]] = {}
        self._ssl_ctx: ssl.SSLContext = ssl.create_default_context()

        self._base_headers: dict[str, str] = {
            "User-Agent": self.user_agent,
            "Accept": "*/*",
            "Connection": "keep-alive",
        }
        req_headers = dict(self._base_headers)
        if self.api_key_header and self._api_key:
            req_headers[self.api_key_header] = self._api_key
        if headers:
            req_headers.update(headers)
        self.headers: dict[str, str] = req_headers

    @staticmethod
    def _to_str(val: str | bytes | np.bytes_) -> str:
        """Convert an ASCII/UTF-8 `bytes` or `str` token to `str` for URL and header builders."""
        return val.decode("utf-8") if isinstance(val, (bytes, np.bytes_)) else val

    @staticmethod
    def _to_bytes(val: str | Buffer) -> bytes:
        """Normalize a `str` or buffer object to `bytes` without copying when `val` is already `bytes`."""
        if isinstance(val, bytes):
            return val
        if isinstance(val, str):
            return val.encode("utf-8")
        return bytes(val)

    @staticmethod
    def _clean_bytes(val: Any, *, collapse_whitespace: bool = False) -> bytes:
        """Normalize an optional JSON scalar (`str` or `bytes`, excluding `None`/`bool`) to stripped UTF-8 `bytes`."""
        if val is None or isinstance(val, bool):
            return b""
        if isinstance(val, bytes):
            raw = val.strip()
            return b" ".join(raw.split()) if collapse_whitespace else raw
        s = str(val).strip()
        if collapse_whitespace:
            s = " ".join(s.split())
        return s.encode("utf-8")

    @classmethod
    def _normalize_tokens(cls, values: IdInput | Types.BytesArray, *, deduplicate: bool = True) -> list[str]:
        """Normalize scalar, sequence, or 1D `BytesArray` string/byte identifiers to stripped strings."""
        if isinstance(values, (str, bytes, np.bytes_)):
            raw_iter: Iterable[Any] = (values,)
        elif isinstance(values, np.ndarray):
            raw_iter = values.tolist()
        else:
            raw_iter = values
        tokens = [s for item in raw_iter if (s := cls._to_str(item).strip())]
        return list(dict.fromkeys(tokens)) if deduplicate else tokens

    @classmethod
    def _normalize_int_ids(
        cls,
        values: IntIdInput | Types.Int32Array | Types.UInt32Array,
        *,
        positive_only: bool = False,
        deduplicate: bool = True,
    ) -> list[int]:
        """Normalize scalar, sequence, or 1D integer-array IDs to Python integers."""
        if isinstance(values, bool):
            raise TypeError("Expected integer ID(s), got bool.")
        if isinstance(values, (int, np.integer)):
            raw_iter: Iterable[Any] = (int(values),)
        elif isinstance(values, np.ndarray):
            raw_iter = values.tolist()
        else:
            raw_iter = values
        ids: list[int] = []
        for item in raw_iter:
            if isinstance(item, bool):
                raise TypeError("Expected integer ID(s), got bool.")
            val = int(item)
            if not positive_only or val > 0:
                ids.append(val)
        return list(dict.fromkeys(ids)) if deduplicate else ids

    @staticmethod
    def _check_missing(missing: Sequence[str], *, label: str, allow_missing: bool) -> None:
        """Raise `KeyError` when `missing` identifiers exist and `allow_missing` is `False`."""
        if missing and not allow_missing:
            raise KeyError(f"{label} identifier(s) not found: {', '.join(missing)}")

    @property
    def api_key(self) -> str | None:
        """Configured API key string, or `None` if unauthenticated."""
        return self._api_key

    def __repr__(self) -> str:
        key_repr = "'**********'" if self._api_key else "None"
        return f"{self.__class__.__name__}(base_url='{self.base_url}', api_key={key_repr})"

    def __cache_fingerprint__(self) -> tuple[str, str, str]:
        """Return a deterministic, credential-safe fingerprint tuple for content-addressable caches."""
        key_digest = hashlib.sha256((self._api_key or "").encode("utf-8")).hexdigest()[:16] if self._api_key else ""
        return (type(self).__qualname__, self.base_url, key_digest)

    # Connection Pool Lifecycle ----------------------------------------------------------------------------------------
    def _create_connection(self, key: PoolKey) -> HTTPConnection:
        scheme, host, port = key
        if scheme == "https":
            return HTTPSConnection(host, port, timeout=self.timeout, context=self._ssl_ctx)
        return HTTPConnection(host, port, timeout=self.timeout)

    def _checkout_connection(self, key: PoolKey) -> tuple[HTTPConnection, bool]:
        with self._pool_lock:
            if (pool := self._pools.get(key)) is None:
                pool = LifoQueue(maxsize=max(4, self.max_concurrency * 2))
                self._pools[key] = pool
        while True:
            try:
                conn = pool.get_nowait()
            except Empty:
                return self._create_connection(key), False
            if conn.sock is not None:
                return conn, True
            conn.close()

    def _release_connection(self, key: PoolKey, conn: HTTPConnection | None, *, reusable: bool = True) -> None:
        if conn is None:
            return
        if not reusable or conn.sock is None:
            conn.close()
            return
        with self._pool_lock:
            pool = self._pools.get(key)
        if pool is None:
            conn.close()
            return
        try:
            pool.put_nowait(conn)
        except Full:
            conn.close()

    def close(self) -> None:
        """Close all pooled HTTP/HTTPS keep-alive connections."""
        with self._pool_lock:
            pools = list(self._pools.values())
            self._pools.clear()
        for pool in pools:
            while True:
                try:
                    conn = pool.get_nowait()
                except Empty:
                    break
                try:
                    conn.close()
                except Exception:
                    pass

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def as_async(self) -> AsyncClientProxy[Self]:
        """Return an [`AsyncClientProxy`][baclib.client.base.AsyncClientProxy] wrapping this client."""
        return AsyncClientProxy(self)

    async def __aenter__(self) -> AsyncClientProxy[Self]:
        return AsyncClientProxy(self)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    # Rate Pacing & Cooldowns ------------------------------------------------------------------------------------------
    def _reserve_rate_wait(self) -> float:
        """Compute and reserve the next dispatch slot under `_rate_lock`, returning required wait seconds."""
        if self.polite_delay <= 0.0 and self._next_request_ts <= 0.0:
            return 0.0
        with self._rate_lock:
            now = time.perf_counter()
            target = max(now, self._next_request_ts)
            if self.polite_delay > 0.0 and self.recorder is None:
                self._next_request_ts = target + self.polite_delay
            return max(0.0, target - now)

    def _acquire_rate_slot(self) -> None:
        """Reserve a thread-safe dispatch timestamp spaced by `polite_delay` across all concurrent workers."""
        if (wait_s := self._reserve_rate_wait()) > 0.0:
            time.sleep(wait_s)

    async def _acquire_rate_slot_async(self) -> None:
        """Non-blocking `asyncio` dispatch slot reservation spaced by `polite_delay`."""
        if (wait_s := self._reserve_rate_wait()) > 0.0:
            await asyncio.sleep(wait_s)

    def _apply_rate_cooldown(self, delay: float) -> None:
        """Push the global dispatch horizon forward by `delay` seconds across all concurrent workers."""
        if delay <= 0.0:
            return
        with self._rate_lock:
            now = time.perf_counter()
            self._next_request_ts = max(self._next_request_ts, now + delay)

    def polite_sleep(self, t_req: float, delay: float | None = None) -> None:
        """Sleep politely after a live network request when an explicit delay or recorder is active.

        Skips sleeping for fast local cassette replays (`elapsed < 0.25` s when `recorder` is
        attached) and for near-instant calls (`elapsed <= 0.02` s).

        Args:
            t_req: `time.perf_counter()` timestamp recorded immediately before dispatching the
                HTTP request.
            delay: Explicit cooldown duration in seconds. Defaults to `self.polite_delay`.
        """
        if delay is None and self.recorder is None:
            return
        wait_s = self.polite_delay if delay is None else delay
        if wait_s <= 0.0:
            return
        elapsed = time.perf_counter() - t_req
        if not (self.recorder is not None and elapsed < 0.25) and elapsed > 0.02:
            self._apply_rate_cooldown(wait_s)
            time.sleep(wait_s)

    # Request Construction & Low-Level Dispatch ------------------------------------------------------------------------
    def _prepare_request_args(
        self,
        method: str | bytes,
        endpoint: str | bytes,
        *,
        params: Mapping[str, str | bytes] | Sequence[tuple[str, str | bytes]] | None = None,
        headers: Mapping[str, str | bytes] | Sequence[tuple[str, str | bytes]] | None = None,
        json: Any = None,
        data: Mapping[str, str | bytes] | Sequence[tuple[str, str | bytes]] | Buffer | None = None,
        content: Buffer | None = None,
        include_default_headers: bool = True,
    ) -> tuple[str, str, dict[str, str], bytes | memoryview | None]:
        """Resolve `(method_str, full_url, headers_dict, body)` for `http.client` dispatch."""
        method_str = self._to_str(method).upper()
        ep_str = self._to_str(endpoint)
        full_url = ep_str if ep_str.startswith(("http://", "https://")) else f"{self.base_url}/{ep_str.lstrip('/')}"

        if params:
            p_items = params.items() if isinstance(params, Mapping) else params
            if query_str := urlencode([(self._to_str(k), self._to_str(v)) for k, v in p_items], doseq=True):
                sep = "&" if "?" in full_url else "?"
                full_url = f"{full_url}{sep}{query_str}"

        req_headers: dict[str, str] = dict(self.headers if include_default_headers else self._base_headers)
        if headers:
            h_items = headers.items() if isinstance(headers, Mapping) else headers
            for k, v in h_items:
                req_headers[self._to_str(k)] = self._to_str(v)

        body: bytes | memoryview | None = None
        if json is not None:
            body = json_dumps(json).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        elif data is not None:
            if isinstance(data, (bytes, bytearray)):
                body = bytes(data)
            elif isinstance(data, Buffer):
                body = memoryview(data)
            else:
                d_items = data.items() if isinstance(data, Mapping) else data
                body = urlencode([(self._to_str(k), self._to_str(v)) for k, v in d_items], doseq=True).encode("utf-8")
                req_headers.setdefault("Content-Type", "application/x-www-form-urlencoded")
        elif content is not None:
            body = content if isinstance(content, bytes) else memoryview(content)

        return method_str, full_url, req_headers, body

    def _dispatch_once(
        self,
        method_str: str,
        full_url: str,
        req_headers: dict[str, str],
        body: bytes | memoryview | None,
    ) -> tuple[PoolKey, HTTPConnection, HTTPResponse]:
        """Execute one HTTP request (following redirects if enabled) and return `(pool_key, conn, resp)`."""
        cur_method = method_str
        cur_url = full_url
        cur_headers = dict(req_headers)
        cur_body = body

        for _ in range(self.MAX_REDIRECTS + 1):
            parsed = urlsplit(cur_url)
            scheme = (parsed.scheme or "https").lower()
            host = parsed.hostname or ""
            port = parsed.port or (443 if scheme == "https" else 80)
            target_path = f"{parsed.path or '/'}?{parsed.query}" if parsed.query else (parsed.path or "/")
            key: Client.PoolKey = (scheme, host, port)

            conn, reused = self._checkout_connection(key)
            try:
                conn.request(cur_method, target_path, body=cur_body, headers=cur_headers)
                resp = conn.getresponse()
            except self.TRANSIENT_CONN_ERRORS:
                conn.close()
                if not reused:
                    raise
                # Transparently replace an idle keep-alive socket that the remote server closed
                conn = self._create_connection(key)
                try:
                    conn.request(cur_method, target_path, body=cur_body, headers=cur_headers)
                    resp = conn.getresponse()
                except BaseException:
                    conn.close()
                    raise
            except BaseException:
                conn.close()
                raise

            status = resp.status
            if self.follow_redirects and status in self.REDIRECT_STATUSES and (location := resp.getheader("Location")):
                try:
                    resp.read()
                    self._release_connection(key, conn, reusable=not resp.will_close)
                except Exception:
                    conn.close()
                next_url = urljoin(cur_url, location)
                next_host = urlsplit(next_url).hostname or ""
                if next_host != host and self.api_key_header:
                    cur_headers.pop(self.api_key_header, None)
                if status == 303 or (status in (301, 302) and cur_method == "POST"):
                    cur_method = "GET"
                    cur_body = None
                    cur_headers.pop("Content-Type", None)
                    cur_headers.pop("Content-Length", None)
                cur_url = next_url
                continue

            if status >= 400:
                try:
                    err_body = resp.read()
                    self._release_connection(key, conn, reusable=not resp.will_close)
                except Exception:
                    err_body = b""
                    conn.close()
                raise HTTPError(cur_url, status, resp.reason, resp.headers, BytesIO(err_body))

            return key, conn, resp

        raise HTTPError(cur_url, 310, "Too many redirects", HTTPMessage(), None)

    def _open_with_retry(
        self,
        method: str | bytes,
        endpoint: str | bytes,
        *,
        include_default_headers: bool = True,
        **kwargs: Any,
    ) -> tuple[PoolKey, HTTPConnection, HTTPResponse, float]:
        """Open an HTTP response with thread-safe rate pacing and exponential backoff on `retry_statuses`."""
        method_str, full_url, req_headers, body = self._prepare_request_args(
            method,
            endpoint,
            include_default_headers=include_default_headers,
            **kwargs,
        )
        for attempt in range(self.max_retries + 1):
            self._acquire_rate_slot()
            t_req = time.perf_counter()
            try:
                key, conn, resp = self._dispatch_once(method_str, full_url, req_headers, body)
                return key, conn, resp, t_req
            except HTTPError as exc:
                self.polite_sleep(t_req)
                if exc.code in self.retry_statuses and attempt < self.max_retries:
                    self._apply_rate_cooldown(self.retry_backoff * (2**attempt))
                    continue
                raise
            except self.TRANSIENT_CONN_ERRORS:
                self.polite_sleep(t_req)
                if attempt < self.max_retries:
                    self._apply_rate_cooldown(self.retry_backoff * (2**attempt))
                    continue
                raise
        raise RuntimeError("Unreachable retry loop exit")

    @classmethod
    def _maybe_gunzip(cls, raw: bytes, decompress: bool) -> bytes:
        """Decompress `raw` if `decompress` is enabled and `raw` starts with the gzip magic header."""
        if decompress and raw.startswith(_BaseIO.MAGIC_GZIP):
            return zlib.decompress(raw, cls.GZIP_WBITS)
        return raw

    def _read_response_body(self, key: PoolKey, conn: HTTPConnection, resp: HTTPResponse, t_req: float) -> bytes:
        try:
            raw = resp.read()
        except BaseException:
            conn.close()
            raise
        else:
            self._release_connection(key, conn, reusable=not resp.will_close)
        finally:
            self.polite_sleep(t_req)
        return raw

    def _read_once_sync(
        self,
        method_str: str,
        full_url: str,
        req_headers: dict[str, str],
        body: bytes | memoryview | None,
    ) -> bytes:
        """Execute one synchronous request and read its full response body on a worker thread."""
        t_req = time.perf_counter()
        key, conn, resp = self._dispatch_once(method_str, full_url, req_headers, body)
        return self._read_response_body(key, conn, resp, t_req)

    # 1. Binary Transport Methods (Synchronous & Asyncio) --------------------------------------------------------------
    def request_bytes(
        self,
        method: str | bytes,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        decompress: bool = False,
        include_default_headers: bool = True,
        **kwargs: Any,
    ) -> bytes:
        r"""Send an HTTP request synchronously and return the raw response body bytes.

        Applies thread-safe rate pacing (`polite_delay`) and exponential retry backoff
        ($\Delta t_k = \text{retry\_backoff} \cdot 2^k$) on `retry_statuses` and transient
        connection errors.

        Args:
            method: HTTP verb such as `"GET"` or `"POST"`.
            endpoint: Relative path joined against `base_url`, or an absolute `http(s)://` URL.
            allow_404: If `True`, return `b""` instead of raising `HTTPError` on HTTP 404.
            decompress: If `True`, transparently gunzip responses starting with the gzip magic
                header (`0x1f 0x8b`).
            include_default_headers: If `True`, merge `self.headers` (including any configured
                API key header) into the request; otherwise include only base headers.
            **kwargs: Extra request parameters forwarded to request assembly (`params`, `headers`,
                `json`, `data`, `content`).

        Returns:
            Raw (or gzip-decompressed) response payload bytes, or `b""` on HTTP 404 when
            `allow_404=True`.

        Raises:
            urllib.error.HTTPError: If the server returns an HTTP status `>= 400` (other than
                404 with `allow_404=True`) after exhausting retries.
            OSError: If a network or socket failure persists after `max_retries`.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.base import Client

            with Client("https://rest.kegg.jp", polite_delay=0.35) as client:
                body = client.request_bytes("GET", "list/pathway", allow_404=True)
                assert len(body) > 0
            ```
        """
        try:
            key, conn, resp, t_req = self._open_with_retry(
                method,
                endpoint,
                include_default_headers=include_default_headers,
                **kwargs,
            )
            return self._maybe_gunzip(self._read_response_body(key, conn, resp, t_req), decompress)
        except HTTPError as exc:
            if allow_404 and exc.code == 404:
                return b""
            raise

    async def arequest_bytes(
        self,
        method: str | bytes,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        decompress: bool = False,
        include_default_headers: bool = True,
        **kwargs: Any,
    ) -> bytes:
        r"""Asynchronously send an HTTP request with non-blocking `asyncio.sleep` rate pacing and backoff.

        Reserves global dispatch slots with `asyncio.sleep`, executes the blocking socket read
        in `asyncio.to_thread`, and retries transient failures with exponential cooldown
        $\Delta t_k = \text{retry\_backoff} \cdot 2^k$.

        Args:
            method: HTTP verb such as `"GET"` or `"POST"`.
            endpoint: Relative path joined against `base_url`, or an absolute `http(s)://` URL.
            allow_404: If `True`, return `b""` instead of raising `HTTPError` on HTTP 404.
            decompress: If `True`, transparently gunzip responses starting with the gzip magic
                header.
            include_default_headers: If `True`, include `self.headers` on the outbound request.
            **kwargs: Extra request parameters (`params`, `headers`, `json`, `data`, `content`).

        Returns:
            Raw (or gzip-decompressed) response payload bytes, or `b""` on HTTP 404 when
            `allow_404=True`.

        Raises:
            urllib.error.HTTPError: If a non-404 (or non-allowed 404) HTTP error persists after
                retries.
            OSError: If a network or socket failure persists after `max_retries`.
        """
        method_str, full_url, req_headers, body = self._prepare_request_args(
            method,
            endpoint,
            include_default_headers=include_default_headers,
            **kwargs,
        )
        for attempt in range(self.max_retries + 1):
            await self._acquire_rate_slot_async()
            try:
                raw = await asyncio.to_thread(self._read_once_sync, method_str, full_url, req_headers, body)
                return self._maybe_gunzip(raw, decompress)
            except HTTPError as exc:
                if allow_404 and exc.code == 404:
                    return b""
                if exc.code in self.retry_statuses and attempt < self.max_retries:
                    self._apply_rate_cooldown(self.retry_backoff * (2**attempt))
                    continue
                raise
            except self.TRANSIENT_CONN_ERRORS:
                if attempt < self.max_retries:
                    self._apply_rate_cooldown(self.retry_backoff * (2**attempt))
                    continue
                raise
        raise RuntimeError("Unreachable retry loop exit")

    def get_bytes(
        self,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        decompress: bool = False,
        **kwargs: Any,
    ) -> bytes:
        """Perform a synchronous HTTP `GET` request and return raw response bytes.

        Args:
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `b""` on HTTP 404 instead of raising.
            decompress: If `True`, transparently gunzip gzip-encoded response payloads.
            **kwargs: Additional arguments forwarded to
                [`request_bytes`][baclib.client.base.Client.request_bytes].

        Returns:
            Response payload bytes, or `b""` on HTTP 404 when `allow_404=True`.
        """
        return self.request_bytes("GET", endpoint, allow_404=allow_404, decompress=decompress, **kwargs)

    async def aget_bytes(
        self,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        decompress: bool = False,
        **kwargs: Any,
    ) -> bytes:
        """Perform an asynchronous HTTP `GET` request and return raw response bytes.

        Args:
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `b""` on HTTP 404 instead of raising.
            decompress: If `True`, transparently gunzip gzip-encoded response payloads.
            **kwargs: Additional arguments forwarded to
                [`arequest_bytes`][baclib.client.base.Client.arequest_bytes].

        Returns:
            Response payload bytes, or `b""` on HTTP 404 when `allow_404=True`.
        """
        return await self.arequest_bytes("GET", endpoint, allow_404=allow_404, decompress=decompress, **kwargs)

    def post_bytes(
        self,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        decompress: bool = False,
        **kwargs: Any,
    ) -> bytes:
        """Perform a synchronous HTTP `POST` request and return raw response bytes.

        Args:
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `b""` on HTTP 404 instead of raising.
            decompress: If `True`, transparently gunzip gzip-encoded response payloads.
            **kwargs: Additional arguments forwarded to
                [`request_bytes`][baclib.client.base.Client.request_bytes] (such as `json`,
                `data`, or `content`).

        Returns:
            Response payload bytes, or `b""` on HTTP 404 when `allow_404=True`.
        """
        return self.request_bytes("POST", endpoint, allow_404=allow_404, decompress=decompress, **kwargs)

    async def apost_bytes(
        self,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        decompress: bool = False,
        **kwargs: Any,
    ) -> bytes:
        """Perform an asynchronous HTTP `POST` request and return raw response bytes.

        Args:
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `b""` on HTTP 404 instead of raising.
            decompress: If `True`, transparently gunzip gzip-encoded response payloads.
            **kwargs: Additional arguments forwarded to
                [`arequest_bytes`][baclib.client.base.Client.arequest_bytes].

        Returns:
            Response payload bytes, or `b""` on HTTP 404 when `allow_404=True`.
        """
        return await self.arequest_bytes("POST", endpoint, allow_404=allow_404, decompress=decompress, **kwargs)

    # 2. JSON Transport Methods (Synchronous & Asyncio) ----------------------------------------------------------------
    def request_json(
        self,
        method: str | bytes,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Send an HTTP request synchronously and deserialize the JSON response body.

        Automatically enables gzip decompression on the underlying response bytes.

        Args:
            method: HTTP verb such as `"GET"` or `"POST"`.
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `None` instead of raising on HTTP 404.
            **kwargs: Additional arguments forwarded to
                [`request_bytes`][baclib.client.base.Client.request_bytes].

        Returns:
            Parsed Python object produced by `json.loads`, or `None` on HTTP 404 when
            `allow_404=True`.

        Raises:
            urllib.error.HTTPError: On HTTP error status codes after exhausting retries.
            json.JSONDecodeError: If the response body is not valid JSON.
        """
        raw = self.request_bytes(method, endpoint, allow_404=allow_404, decompress=True, **kwargs)
        if not raw and allow_404:
            return None
        return json_loads(raw)

    async def arequest_json(
        self,
        method: str | bytes,
        endpoint: str | bytes,
        *,
        allow_404: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Asynchronously send an HTTP request and deserialize the JSON response body.

        Args:
            method: HTTP verb such as `"GET"` or `"POST"`.
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `None` instead of raising on HTTP 404.
            **kwargs: Additional arguments forwarded to
                [`arequest_bytes`][baclib.client.base.Client.arequest_bytes].

        Returns:
            Parsed Python object produced by `json.loads`, or `None` on HTTP 404 when
            `allow_404=True`.
        """
        raw = await self.arequest_bytes(method, endpoint, allow_404=allow_404, decompress=True, **kwargs)
        if not raw and allow_404:
            return None
        return json_loads(raw)

    def get_json(self, endpoint: str | bytes, *, allow_404: bool = False, **kwargs: Any) -> Any:
        """Perform a synchronous HTTP `GET` request and return parsed JSON.

        Args:
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `None` on HTTP 404 instead of raising.
            **kwargs: Additional arguments forwarded to
                [`request_json`][baclib.client.base.Client.request_json].

        Returns:
            Deserialized JSON payload, or `None` on HTTP 404 when `allow_404=True`.
        """
        return self.request_json("GET", endpoint, allow_404=allow_404, **kwargs)

    async def aget_json(self, endpoint: str | bytes, *, allow_404: bool = False, **kwargs: Any) -> Any:
        """Perform an asynchronous HTTP `GET` request and return parsed JSON.

        Args:
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `None` on HTTP 404 instead of raising.
            **kwargs: Additional arguments forwarded to
                [`arequest_json`][baclib.client.base.Client.arequest_json].

        Returns:
            Deserialized JSON payload, or `None` on HTTP 404 when `allow_404=True`.
        """
        return await self.arequest_json("GET", endpoint, allow_404=allow_404, **kwargs)

    def post_json(self, endpoint: str | bytes, *, allow_404: bool = False, **kwargs: Any) -> Any:
        """Perform a synchronous HTTP `POST` request and return parsed JSON.

        Args:
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `None` on HTTP 404 instead of raising.
            **kwargs: Additional arguments forwarded to
                [`request_json`][baclib.client.base.Client.request_json].

        Returns:
            Deserialized JSON payload, or `None` on HTTP 404 when `allow_404=True`.
        """
        return self.request_json("POST", endpoint, allow_404=allow_404, **kwargs)

    async def apost_json(self, endpoint: str | bytes, *, allow_404: bool = False, **kwargs: Any) -> Any:
        """Perform an asynchronous HTTP `POST` request and return parsed JSON.

        Args:
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            allow_404: If `True`, return `None` on HTTP 404 instead of raising.
            **kwargs: Additional arguments forwarded to
                [`arequest_json`][baclib.client.base.Client.arequest_json].

        Returns:
            Deserialized JSON payload, or `None` on HTTP 404 when `allow_404=True`.
        """
        return await self.arequest_json("POST", endpoint, allow_404=allow_404, **kwargs)

    # 3. Streaming Binary I/O ------------------------------------------------------------------------------------------
    def stream_reader(
        self,
        method: str | bytes,
        endpoint: str | bytes,
        *,
        chunk_size: int = 65536,
        allow_404: bool = False,
        decompress: bool = True,
        **kwargs: Any,
    ) -> HttpStreamReader:
        """Open a context-managed binary stream for direct consumption by `BaseReader`.

        Streams response chunks without buffering the entire HTTP body in memory, supporting
        lazy gzip decompression and byte-level progress reporting.

        Args:
            method: HTTP verb such as `"GET"` or `"POST"`.
            endpoint: Relative path joined against `base_url`, or an absolute URL.
            chunk_size: Minimum socket read size in bytes (clamped to at least 4096).
            allow_404: If `True`, return an immediately exhausted stream on HTTP 404 instead
                of raising `HTTPError`.
            decompress: If `True`, automatically gunzip streams starting with gzip magic bytes.
            **kwargs: Additional request options (`params`, `headers`, `json`, `data`, `content`).

        Returns:
            An open [`HttpStreamReader`][baclib.client.base.HttpStreamReader] implementing
            `io.RawIOBase`.

        Examples:
            <!-- live-network -->
            ```python
            from baclib.client.base import Client
            from baclib.io.fasta import FastaReader

            with (
                Client("https://rest.uniprot.org") as client,
                client.stream_reader("GET", "uniprotkb/P0A7V0.fasta") as stream,
                FastaReader(stream) as reader,
            ):
                seqs = reader.load()
                assert len(seqs) == 1
            ```
        """
        ep_str = self._to_str(endpoint)
        return HttpStreamReader(
            self,
            lambda: self._open_with_retry(method, ep_str, **kwargs),
            ep_str,
            chunk_size=chunk_size,
            allow_404=allow_404,
            decompress=decompress,
        )

    # 4. Asyncio & Thread-Pool Concurrency Helpers ---------------------------------------------------------------------
    def map_batches[T, R](
        self,
        items: Sequence[T],
        batch_size: int,
        fetch_chunk: Callable[[Sequence[T]], Any],
        *,
        label: str = "",
        report_single: bool = False,
    ) -> list[R]:
        """Split `items` into fixed-size chunks, dispatch `fetch_chunk` concurrently, and report progress.

        Executes up to `max_concurrency` chunk invocations simultaneously while preserving
        chunk order in the returned list. Emits batch-level updates to the active
        [`ProgressReporter`][baclib.client.progress.ProgressReporter] when `label` is non-empty.

        Args:
            items: Ordered sequence of identifiers or payloads to partition into batches.
            batch_size: Maximum number of elements per chunk (clamped to at least 1).
            fetch_chunk: Synchronous callable or `async def` coroutine accepting a chunk
                sequence and returning the chunk result.
            label: Optional prefix shown in progress detail messages.
            report_single: If `True`, emit progress even when `items` fits into a single batch.

        Returns:
            List of per-chunk results in input batch order (empty list when `items` is empty).

        Examples:
            ```python
            from baclib.client.base import Client

            with Client("https://example.org", max_concurrency=2) as client:
                chunks = client.map_batches(["K02847", "K00844", "K01810"], 2, lambda c: len(c))
            assert chunks == [2, 1]
            ```
        """
        if not items:
            return []
        chunks = list(batched(items, max(1, int(batch_size)), strict=False))
        total = len(chunks)
        prog = ProgressReporter.current()
        completed = 0
        lock = threading.Lock()
        is_coro = inspect.iscoroutinefunction(fetch_chunk)

        async def _run_chunk(chunk: Sequence[T]) -> R:
            nonlocal completed
            try:
                if is_coro:
                    return await fetch_chunk(chunk)
                return await asyncio.to_thread(fetch_chunk, chunk)
            finally:
                with lock:
                    completed += 1
                    done = completed
                if prog.is_active and label and (total > 1 or report_single):
                    prog.report(done / total, detail=f"{label}: batch {done}/{total}")

        return self.map_concurrent(_run_chunk, chunks)

    async def amap_concurrent[T, R](self, fn: Callable[[T], Any], items: Iterable[T]) -> list[R]:
        """Execute `fn` concurrently across `items` inside an `asyncio` event loop.

        Bounds active tasks with `asyncio.Semaphore(self.max_concurrency)` and preserves the
        input ordering of `items`. Synchronous callables are offloaded to worker threads via
        `asyncio.to_thread`.

        Args:
            fn: Synchronous callable or `async def` coroutine applied to each element.
            items: Iterable of inputs to process concurrently.

        Returns:
            List of results corresponding positionally to `items`.
        """
        item_list = list(items)
        if not item_list:
            return []
        sem = asyncio.Semaphore(self.max_concurrency)
        is_coro = inspect.iscoroutinefunction(fn)

        async def _run_one(item: T) -> R:
            async with sem:
                if is_coro:
                    return await fn(item)
                return await asyncio.to_thread(fn, item)

        return list(await asyncio.gather(*(_run_one(x) for x in item_list)))

    def map_concurrent[T, R](self, fn: Callable[[T], Any], items: Iterable[T]) -> list[R]:
        """Execute `fn` concurrently across `items`, safely bridging sync and running-loop callers.

        Runs [`amap_concurrent`][baclib.client.base.Client.amap_concurrent] directly via
        `asyncio.run` when no event loop is running on the current thread, or isolates execution
        on a helper thread when invoked from inside an active event loop.

        Args:
            fn: Synchronous callable or `async def` coroutine applied to each element.
            items: Iterable of inputs to process concurrently.

        Returns:
            List of results corresponding positionally to `items`.

        Examples:
            ```python
            from baclib.client.base import Client

            with Client("https://example.org", max_concurrency=2) as client:
                out = client.map_concurrent(lambda acc: acc.upper(), ["pf00005", "ipr003439"])
            assert out == ["PF00005", "IPR003439"]
            ```
        """
        item_list = list(items)
        if not item_list:
            return []
        if not inspect.iscoroutinefunction(fn) and (len(item_list) == 1 or self.max_concurrency <= 1):
            return [fn(x) for x in item_list]
        try:
            asyncio.get_running_loop()
            has_loop = True
        except RuntimeError:
            has_loop = False
        if not has_loop:
            return asyncio.run(self.amap_concurrent(fn, item_list))
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(self.amap_concurrent(fn, item_list))).result()
