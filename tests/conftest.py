"""`--part K/N`: keep one share of the collected tests, so the suite can run as N processes at once.

A test's share comes from its name alone, not from its place in the collection, so two processes agree on it
whatever order they collect in. `scripts/suite_parts.py` starts the parts and adds them up.
"""

from __future__ import annotations

import zlib

import pytest


def in_part(nodeid: str, part: str) -> bool:
    """Whether the test of this name belongs to part "K/N", with K from 0 to N-1."""
    k, n = (int(x) for x in part.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"no part {part}")
    return zlib.crc32(nodeid.encode()) % n == k


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--part", default=None, metavar="K/N", help="run only the K-th of N shares of the tests")


def pytest_collectreport(report: pytest.CollectReport) -> None:
    if report.skipped:  # a module skipped as a whole holds no test to share out, so every part reports it
        WHOLE_SKIPS.append(report.nodeid)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    part = config.getoption("--part")
    if part:
        total = len(items)
        items[:] = [x for x in items if in_part(x.nodeid, part)]
        config.stash[NOTE] = f"PART {part} collected={total} kept={len(items)} module_skips={len(WHOLE_SKIPS)}"


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    if NOTE in config.stash:
        terminalreporter.write_line(config.stash[NOTE])


NOTE = pytest.StashKey[str]()
WHOLE_SKIPS: list[str] = []
