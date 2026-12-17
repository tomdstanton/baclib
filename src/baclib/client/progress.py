r"""Zero-dependency, context-propagated hierarchical progress reporting for bulk downloads.

Provides [`ProgressReporter`][baclib.client.progress.ProgressReporter], a lightweight progress
tracker backed by Python's standard-library [`contextvars.ContextVar`][contextvars.ContextVar]
so progress callbacks propagate automatically into concurrent worker threads spawned via
`asyncio.to_thread` without passing callback parameters through every client method.

Nested stages compose via [`ProgressReporter.subrange`][baclib.client.progress.ProgressReporter.subrange],
which affinely maps child progress fractions $f \in [0, 1]$ into a parent sub-interval
$[a, b] \subseteq [0, 1]$ while enforcing global monotonicity and optional time-based throttling.

Examples:
    Track a two-stage genome retrieval workflow with nested sub-ranges:

    ```python
    from baclib.client.progress import ProgressReporter

    events: list[tuple[float, str | None, str | None]] = []

    with ProgressReporter.context(
        lambda frac, msg, detail: events.append((round(frac, 2), msg, detail)),
        message="Fetching GCF_000005845.2",
    ) as prog:
        with prog.subrange(0.0, 0.5, detail_prefix="reports") as stage1:
            stage1.report(1.0, detail="1/1 batch")
        with prog.subrange(0.5, 1.0, detail_prefix="seqs") as stage2:
            stage2.report(0.5, detail="contigs")
            stage2.report(1.0, detail="done")

    assert [e[0] for e in events] == [0.5, 0.75, 1.0]
    assert events[0][2] == "reports · 1/1 batch"
    assert ProgressReporter.current() is ProgressReporter.NOOP
    ```
"""

import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import ClassVar


@dataclass(slots=True)
class _SharedProgressState:
    """Shared root state across a hierarchy of scoped `ProgressReporter` instances."""

    callback: ProgressReporter.Callback | None
    min_interval_sec: float = 0.0
    last_emit_time: float = 0.0
    max_fraction: float = 0.0


@dataclass(slots=True)
class ProgressReporter:
    r"""Hierarchical, rate-throttled progress reporter with affine sub-range composition.

    Each reporter maps local progress $f \in [0, 1]$ into its allocated global interval
    $[\text{start}, \text{end}] \subseteq [0, 1]$ and enforces non-decreasing global progress:

    $$f_{\text{global}} = \max\!\left(f_{\max},\; \text{start} + \operatorname{clip}(f, 0, 1) \cdot (\text{end} - \text{start})\right)$$

    where $f_{\max}$ is the highest fraction emitted so far across the shared reporter tree.

    Attributes:
        NOOP: Process-wide inactive sentinel reporter returned by [`current`][baclib.client.progress.ProgressReporter.current]
            when no [`context`][baclib.client.progress.ProgressReporter.context] manager is active.
        start: Lower bound of this reporter's global progress interval in `[0.0, 1.0]`.
        end: Upper bound of this reporter's global progress interval in `[0.0, 1.0]`.
        default_message: Fallback top-level status message emitted when `message` is omitted.
        detail_prefix: Optional hierarchical prefix prepended to per-update detail strings
            with `" · "` separators.
    """

    type Callback = Callable[[float, str | None, str | None], None]

    NOOP: ClassVar[ProgressReporter]
    _ACTIVE: ClassVar[ContextVar[ProgressReporter | None]] = ContextVar("baclib_active_progress", default=None)

    _shared: _SharedProgressState = field(default_factory=lambda: _SharedProgressState(callback=None))
    start: float = 0.0
    end: float = 1.0
    default_message: str | None = None
    detail_prefix: str | None = None

    @classmethod
    def current(cls) -> ProgressReporter:
        """Return the active context-local reporter, or `ProgressReporter.NOOP` if unbound.

        Returns:
            The [`ProgressReporter`][baclib.client.progress.ProgressReporter] bound to the
            current `ContextVar` scope, or `ProgressReporter.NOOP` when no progress listener
            is installed.
        """
        return active if (active := cls._ACTIVE.get()) is not None else cls.NOOP

    @classmethod
    @contextmanager
    def context(
        cls,
        callback: Callback,
        *,
        message: str | None = None,
        min_interval_sec: float = 0.0,
    ) -> Generator[ProgressReporter]:
        """Bind a root `ProgressReporter` to the current execution context.

        The bound reporter propagates automatically across `asyncio` tasks and
        `asyncio.to_thread` worker pools via `ContextVar` copying, and is restored to the
        previous scope upon exiting the context manager.

        Args:
            callback: Callable invoked with `(fraction, message, detail)` on each emitted
                progress update, where `fraction` lies in `[0.0, 1.0]`.
            message: Optional default status message for updates that do not pass `message`.
            min_interval_sec: Minimum monotonic interval in seconds between non-forced,
                non-terminal (`fraction < 1.0`) callback invocations. Defaults to `0.0`
                (unthrottled).

        Yields:
            Root [`ProgressReporter`][baclib.client.progress.ProgressReporter] spanning
            `[0.0, 1.0]` bound for the duration of the `with` block.

        Examples:
            ```python
            from baclib.client.progress import ProgressReporter

            seen: list[float] = []
            with ProgressReporter.context(lambda f, _m, _d: seen.append(f)) as rep:
                assert rep.is_active
                rep.report(0.25)
                rep.report(1.0)
            assert seen == [0.25, 1.0]
            ```
        """
        shared = _SharedProgressState(callback=callback, min_interval_sec=min_interval_sec)
        reporter = cls(_shared=shared, start=0.0, end=1.0, default_message=message)
        token = cls._ACTIVE.set(reporter)
        try:
            yield reporter
        finally:
            cls._ACTIVE.reset(token)

    @property
    def is_active(self) -> bool:
        """Whether an active listener callback is bound to this reporter."""
        return self._shared.callback is not None

    def report(
        self,
        fraction: float,
        message: str | None = None,
        detail: str | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Emit a progress update affinely mapped into `[start, end]`.

        Out-of-range values of `fraction` are clamped to `[0.0, 1.0]` and never decrease the
        shared maximum progress fraction emitted so far. No-op when `is_active` is `False`.

        Args:
            fraction: Local completion fraction in `[0.0, 1.0]` within this reporter's range.
            message: Optional primary status message overriding `default_message`.
            detail: Optional fine-grained detail text appended to `detail_prefix` if present.
            force: If `True`, bypass `min_interval_sec` throttling and emit immediately.
        """
        if (cb := self._shared.callback) is None:
            return

        if message is not None and self.detail_prefix is None:
            self.default_message = message

        clamped = min(1.0, max(0.0, float(fraction)))
        span = max(0.0, self.end - self.start)
        mapped = min(1.0, max(self._shared.max_fraction, self.start + clamped * span))

        now = time.monotonic()
        if (
            not force
            and self._shared.min_interval_sec > 0.0
            and clamped < 1.0
            and (now - self._shared.last_emit_time) < self._shared.min_interval_sec
        ):
            return

        self._shared.last_emit_time = now
        self._shared.max_fraction = mapped

        if self.detail_prefix is not None:
            eff_message = self.default_message if self.default_message is not None else message
        else:
            eff_message = message if message is not None else self.default_message
        if self.detail_prefix and detail:
            eff_detail: str | None = f"{self.detail_prefix} · {detail}"
        elif self.detail_prefix:
            eff_detail = self.detail_prefix
        else:
            eff_detail = detail

        cb(mapped, eff_message, eff_detail)

    @contextmanager
    def subrange(
        self,
        start: float,
        end: float,
        *,
        message: str | None = None,
        detail_prefix: str | None = None,
    ) -> Generator[ProgressReporter]:
        """Scope nested `ProgressReporter.current()` calls into a sub-interval of this reporter.

        Maps child updates linearly from `[0.0, 1.0]` onto `[start, end]` relative to the
        parent reporter's own span, chaining `detail_prefix` labels with `" · "`. When the
        parent reporter is inactive, yields `self` without allocating a child instance.

        Args:
            start: Relative start fraction in `[0.0, 1.0]` within the parent's interval.
            end: Relative end fraction in `[start, 1.0]` within the parent's interval.
            message: Optional default status message for the child scope; inherits the
                parent's `default_message` when `None`.
            detail_prefix: Optional stage label concatenated onto the parent's `detail_prefix`.

        Yields:
            Scoped child [`ProgressReporter`][baclib.client.progress.ProgressReporter] bound
            as the active context-local reporter for the `with` block.

        Examples:
            ```python
            from baclib.client.progress import ProgressReporter

            fractions: list[float] = []
            with ProgressReporter.context(lambda f, _m, _d: fractions.append(round(f, 2))) as root:
                with root.subrange(0.2, 0.8, detail_prefix="download"):
                    ProgressReporter.current().report(0.5)
            assert fractions == [0.5]
            ```
        """
        if not self.is_active:
            yield self
            return

        s_clamped = min(1.0, max(0.0, float(start)))
        e_clamped = min(1.0, max(s_clamped, float(end)))
        span = max(0.0, self.end - self.start)
        child_start = self.start + s_clamped * span
        child_end = self.start + e_clamped * span

        if self.detail_prefix and detail_prefix:
            combined_prefix: str | None = f"{self.detail_prefix} · {detail_prefix}"
        else:
            combined_prefix = detail_prefix or self.detail_prefix

        child = ProgressReporter(
            _shared=self._shared,
            start=child_start,
            end=child_end,
            default_message=message if message is not None else self.default_message,
            detail_prefix=combined_prefix,
        )
        token = self._ACTIVE.set(child)
        try:
            yield child
        finally:
            self._ACTIVE.reset(token)


ProgressReporter.NOOP = ProgressReporter()
