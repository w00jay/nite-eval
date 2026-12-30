"""The launcher's exit code on the hosted path, against the stub of the Messages API: 5 says items are owed
because the cap stopped the run before them, and a failed export is never hidden behind it."""

import json

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import launch  # noqa: E402
from nite_engine.hook.api_key import ENV_VAR, WRAPPED_VAR  # noqa: E402
from nite_engine.hook.export import ExportError  # noqa: E402
from nite_eval.results_db import ResultsDB  # noqa: E402

from .api_support import MODEL, script_of  # noqa: E402
from .test_api_path import api_stub, trajectory  # noqa: E402, F401

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")


def argv(tmp_path, stub, *cases):
    return ["--family", "gated_alert", "--model", MODEL, "--path", "api", "--effort", "low", "--max-cost", "0.0001",
            "--log-dir", str(tmp_path / "logs"), "--cases", *cases, "--base-url", stub.base_url]  # fmt: skip


@pytest.fixture
def wrapped(monkeypatch):
    monkeypatch.setenv(ENV_VAR, "not-a-key")
    monkeypatch.setenv(WRAPPED_VAR, "1")


def test_the_cap_crossed_by_the_last_item_with_nothing_left_to_start_is_not_exit_5(api_stub, tmp_path, wrapped, capsys):  # noqa: F811
    s = api_stub(script_of(trajectory("one_high")))
    assert launch.main(argv(tmp_path, s, "one_high")) == 0
    out = json.loads(capsys.readouterr().out)
    assert [i["kind"] for i in out["items"]] == ["answered"] and out["spent_usd"] >= out["max_cost_usd"]


def test_a_failed_export_is_exit_1_even_when_the_cap_was_reached(api_stub, tmp_path, wrapped, capsys, monkeypatch):  # noqa: F811
    def refuse(*args, **kw):
        raise ExportError("the export broke")

    monkeypatch.setattr(launch, "export_log", refuse)
    db = tmp_path / "api.db"
    ResultsDB(db).close()
    s = api_stub(script_of(trajectory("one_high")))
    assert launch.main([*argv(tmp_path, s, "one_high", "quiet"), "--db", str(db)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["export_error"] == "the export broke"
    assert [i["kind"] for i in out["items"]] == ["answered", "harness_fault"]
