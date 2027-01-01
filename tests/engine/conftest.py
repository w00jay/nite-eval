"""Fixtures for the engine tests: a working folder with an empty `.env`, stub servers, and the configs
an intake or a night runs on.

The hook tests run from a folder of their own that holds an empty `.env`.

Inspect walks up from the working directory for a `.env` and loads the first one it finds into the process, and
the launcher refuses a non-empty one. Run from the checkout, a test would depend on what lies above it: a fresh
clone has no `.env`, so the walk goes on into its parent folders. An empty `.env` in the test's own folder ends
the walk there. Nothing here imports Inspect, so the suite still runs without the engine extra.
"""

import json

import pytest

CARD = "GPU-aaaaaaaa-0000-0000-0000-000000000000"
FIVE = ["gated_alert.quiet", "move_ticket.by_title"]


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


@pytest.fixture
def api_stub():
    """Start stubs of the Messages API from scripts; all are closed after the test."""
    pytest.importorskip("inspect_ai")
    from .api_support import ApiStub  # imported here, as in `stub`

    made: list[ApiStub] = []

    def start(script: list) -> ApiStub:
        made.append(ApiStub(script))
        return made[-1]

    yield start
    for s in made:
        s.close()


@pytest.fixture
def host(tmp_path):
    """A config naming model `m`, a swap config pinning it to the card with the cache off, and the arguments."""
    (tmp_path / "eval.yaml").write_text(
        "target:\n  base_url: http://127.0.0.1:9\n  llama_swap_config: swap.yaml\nmodels:\n  - name: m\n  - name: n\n"
    )
    (tmp_path / "engine_settings.yaml").write_text("")
    (tmp_path / "swap.yaml").write_text(
        "models:\n  m:\n    cmd: llama-server --ctx-size 65536 --no-cache-prompt\n"
        f"    env:\n      - CUDA_VISIBLE_DEVICES={CARD}\n"
    )
    (tmp_path / "home.db").write_text("")
    return tmp_path


@pytest.fixture
def night(tmp_path, monkeypatch):
    """Configs naming models `m` and `n`, a runner file, a nightly config, and a home that holds every kept item of
    both at this tree's hash, each stored as taking 30 seconds."""
    pytest.importorskip("inspect_ai")
    from nite_engine.hook import nightly, nightly_stack  # imported here, as in `stub`

    items = nightly.kept_items()
    (tmp_path / "eval.yaml").write_text(
        "target:\n  base_url: http://127.0.0.1:9\n  llama_swap_config: swap.yaml\nmodels:\n  - name: m\n  - name: n\n"
    )
    entry = f"    cmd: llama-server --ctx-size 65536 --no-cache-prompt\n    env:\n      - CUDA_VISIBLE_DEVICES={CARD}\n"
    (tmp_path / "engine_settings.yaml").write_text("")
    (tmp_path / "swap.yaml").write_text(f"models:\n  m:\n{entry}  n:\n{entry}")
    (tmp_path / "home.db").write_text("")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "runner.py").write_text("one\n")
    (tmp_path / "nightly.yaml").write_text(
        f"anchor:\n  model: m\n  items: {json.dumps(FIVE)}\nmodels:\n  m: native\n  n: text\n"
        "stack:\n  runner: ['src/*.py']\ncard_minutes: 60\nnight_minutes: 480\n"
    )
    state = {"have": {(m, i): v[2] for m in ("m", "n") for i, v in items.items()}, "driver": "1.0", "clock": 0}
    state["secs"] = dict.fromkeys(state["have"], 30.0)
    monkeypatch.setattr(nightly, "read_home", lambda path: (state["have"], state["secs"]))
    monkeypatch.setattr(nightly_stack, "driver", lambda: state["driver"])

    def tick():
        state["clock"] += 1
        return f"2026-01-01T00:{state['clock'] // 60:02d}:{state['clock'] % 60:02d}+00:00"

    monkeypatch.setattr(nightly, "now", tick)
    monkeypatch.chdir(tmp_path)
    state["dir"] = tmp_path
    return state
