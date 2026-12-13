"""Zero-dependency, context-propagated hierarchical progress reporting."""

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
    """Hierarchical, rate-throttled progress reporter with sub-range composition."""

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
        """Return the context-local `ProgressReporter` (or `ProgressReporter.NOOP` if unbound)."""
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
        """Bind a root `ProgressReporter` to the current execution context (propagates into `asyncio.to_thread`)."""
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
        """Emit a progress update mapped into `[self.start, self.end]`."""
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
        """Scope nested `ProgressReporter.current()` calls into `[start, end]` of the current range."""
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
