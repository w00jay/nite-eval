"""Fixtures for the engine tests: a working folder with an empty `.env`, and stub servers.

The hook tests run from a folder of their own that holds an empty `.env`.

Inspect walks up from the working directory for a `.env` and loads the first one it finds into the process, and
the launcher refuses a non-empty one. Run from the checkout, a test would depend on what lies above it: a fresh
clone has no `.env`, so the walk goes on into its parent folders. An empty `.env` in the test's own folder ends
the walk there. Nothing here imports Inspect, so the suite still runs without the engine extra.
"""

import pytest


@pytest.fixture
def dotenv_free_cwd(tmp_path_factory, monkeypatch):
    cwd = tmp_path_factory.mktemp("cwd")
    (cwd / ".env").write_text("")
    monkeypatch.chdir(cwd)
    return cwd


@pytest.fixture
def stub():
    """Start stub servers from scripts (see `hook_support.Stub`); all are closed after the test."""
    pytest.importorskip("inspect_ai")  # without Inspect a test that asks for a stub is skipped, not an error
    from .hook_support import Stub  # imported here: it needs Inspect, and this file must load without it

    made: list[Stub] = []

    def start(script, **kw):
        made.append(Stub(script, **kw))
        return made[-1]

    yield start
    for s in made:
        s.close()
