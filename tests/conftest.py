r"""Pytest configuration pinning single-threaded native execution per `pytest-xdist` worker."""

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    del config
    if "PYTEST_XDIST_WORKER" in os.environ:
        os.environ.setdefault("BACLIB_THREADS", "1")
