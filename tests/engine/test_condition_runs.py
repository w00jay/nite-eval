"""A run under a condition, against the stub server and with no model: what is sent on each tool path, what the log
and the store keep, that a re-score rebuilds the same case, that `--owed` keeps the two apart, and that the table
never lets a conditioned run stand in for a plain one, in either order.
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai.log import read_eval_log, write_eval_log  # noqa: E402
from inspect_ai.model import get_model  # noqa: E402
from inspect_ai.model._openai import openai_chat_tools  # noqa: E402
from inspect_ai.util._json import JSON_SCHEMA_EXTENDED_FIELDS  # noqa: E402

from nite_engine import rescore, store, table, view  # noqa: E402
from nite_engine.families import registered  # noqa: E402
from nite_engine.families.gated_alert import FAMILY as GATED  # noqa: E402
from nite_engine.families.relay_verbatim import FAMILY as RELAY  # noqa: E402
from nite_engine.family import CONDITIONS, say  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import main, make_model, request_config, run  # noqa: E402
from nite_engine.hook.task import tool_infos  # noqa: E402

from .hook_support import chat, native_script, text_script  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")
SCRIPTS = {"native": native_script, "text": text_script}
CONFIG = Path(__file__).resolve().parents[2] / "config" / "eval_config.yaml"
CASES = list(GATED.cases)


def script(path, fam=GATED, fail=()):
    """Every case played by its first valid trajectory; a case in `fail` ends on an empty answer."""
    trajectories = {c: fam.trajectories(c, fam.cases[c].params)[0] for c in fam.cases}
    return [e for c, t in trajectories.items() for e in SCRIPTS[path]([*t[:-1], say("")] if c in fail else t)]


def go(stub, tmp_path, condition, path="native", fam=GATED, fail=(), model="m"):
    s = stub(script(path, fam, fail))
    log = run(fam, make_model(model, path, s.base_url, {"name": model}), tmp_path / "logs", condition=condition)
    assert log.status == "success"
    return s, log, export_log(tmp_path / "r.db", log)[0]


def printed(module, db, capsys, *args):
    assert module.main(["--db", str(db), *args]) == 0
    return capsys.readouterr().out


def whole(schemas):
    """The schemas with the one thing the runner adds to every tool: its own default for undeclared arguments."""
    out = json.loads(json.dumps(schemas))
    for t in out:
        t["function"]["parameters"]["additionalProperties"] = False
    return out


@pytest.mark.parametrize("path", ["native", "text"])
def test_every_schema_goes_over_the_wire_whole_on_both_paths(path, stub, tmp_path):
    s, _, _ = go(stub, tmp_path, "cat72", path)
    if path == "native":
        sent = s.bodies[0]["tools"]
        assert {t["function"].pop("strict") for t in sent} == {True}  # Inspect's own flag, on every tool of every run
    else:
        sent = json.loads(s.bodies[0]["messages"][0]["content"].split("<tools>\n")[1].split("\n</tools>")[0])
    assert sent == whole(GATED.build("quiet", condition="cat72").world.schemas)
    assert sum("pattern" in json.dumps(t) for t in sent) > 40


def test_a_plain_run_sends_the_bytes_inspects_own_native_class_sends(stub, tmp_path):
    ours, _, _ = go(stub, tmp_path, "")
    theirs = stub(script("native"))
    stock = get_model("openai-api/local/m", base_url=theirs.base_url, api_key="local", max_retries=0,
                      config=request_config({"name": "m"}))  # fmt: skip
    log = run(GATED, stock, tmp_path / "stock")
    assert log.status == "success" and ours.bodies == theirs.bodies and len(ours.bodies) > 8
    [run_id] = export_log(tmp_path / "stock.db", log)
    conn = store.open_readonly(tmp_path / "stock.db")
    assert conn.execute("SELECT path, model_name FROM fam_runs WHERE run_id = ?", (run_id,)).fetchone()[:] == (
        "native",
        "m",
    )


def test_no_familys_own_tools_use_a_keyword_inspects_class_takes_out():
    for fam in registered(dropped=True):
        for case in fam.cases:
            tools = tool_infos(fam.build(case).world.schemas)
            assert openai_chat_tools(tools) == openai_chat_tools(tools, exclude=JSON_SCHEMA_EXTENDED_FIELDS), fam.name


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("fam", [GATED, RELAY], ids=lambda f: f.name)
def test_every_request_carries_the_whole_list_and_the_store_keeps_the_condition(fam, path, stub, tmp_path):
    s, log, run_id = go(stub, tmp_path, "cat72", path, fam)
    want = [t["function"]["name"] for t in fam.build(next(iter(fam.cases)), condition="cat72").world.schemas]
    for body in s.bodies:
        if path == "native":
            assert [t["function"]["name"] for t in body["tools"]] == want
        else:
            block = body["messages"][0]["content"].split("<tools>\n")[1].split("\n</tools>")[0]
            assert [t["function"]["name"] for t in json.loads(block)] == want and "tools" not in body
    conn = store.open_readonly(tmp_path / "r.db")
    rows = conn.execute("SELECT * FROM fam_items ORDER BY task_id").fetchall()
    assert [r["task_id"] for r in rows] == sorted(f"{fam.name}.{c}.p1@cat72" for c in fam.cases)
    for r in rows:
        case = fam.build(r["case_name"], condition="cat72")
        assert r["condition"] == "cat72" and (r["item_hash"], r["prompt_hash"]) == store.case_hashes(case)
        assert json.loads(r["limits_json"])["wall_seconds"] == case.limits.wall_seconds
    assert store.condition_of(conn, run_id) == "cat72" and store.family_score(conn, run_id)["score"] == 1.0


def test_a_rescore_rebuilds_the_conditioned_case_and_replays_it(stub, tmp_path, monkeypatch):
    _, _, run_id = go(stub, tmp_path, "cat72")
    conn = store.connect(tmp_path / "r.db")
    assert rescore.rescore_run(conn, run_id, commit="t") == 2
    latest = store.latest_scoring(conn, run_id)
    assert latest is not None
    rows = store.item_scores(conn, latest["scoring_id"])
    assert [(r["end_source"], r["passed"]) for r in rows] == [("replayed", 1)] * 4
    monkeypatch.delitem(CONDITIONS, "cat72")
    rescore.rescore_run(conn, run_id, commit="t")
    latest = store.latest_scoring(conn, run_id)
    assert latest is not None
    rows = store.item_scores(conn, latest["scoring_id"])
    assert {(r["end_source"], r["passed"], r["detail"]) for r in rows} == {
        ("diverged", None, "the condition cat72 is no longer in the engine")}  # fmt: skip


@pytest.mark.parametrize("order", [("", "cat72"), ("cat72", "")], ids=["plain first", "conditioned first"])
def test_in_the_table_the_two_are_rows_of_their_own_whichever_ran_later(order, stub, tmp_path, capsys):
    runs = {c: go(stub, tmp_path, c, fail=("one_high",) if c else ())[2] for c in order}
    out = printed(table, tmp_path / "r.db", capsys, "--form", "narrow")
    assert out.startswith("Family table: 1 family by 1 model\n") and "Runs left out" not in out
    lines = out.splitlines()
    assert [x.split() for x in lines if x.startswith("gated_alert")] == [
        ["gated_alert", "1.000"], ["gated_alert@cat72", "0.667"]]  # fmt: skip
    assert f"  m1 gated_alert: {runs['']} (seq 1)" in lines
    assert f"  m1 gated_alert@cat72: {runs['cat72']} (seq 1)" in lines
    assert "NOT THE SAME ITEMS" not in out and "family@condition:" in out


def test_a_later_run_replaces_only_its_own_kind(stub, tmp_path, capsys):
    plain = go(stub, tmp_path, "")[2]
    first, second = go(stub, tmp_path, "cat72")[2], go(stub, tmp_path, "cat72", fail=("quiet",))[2]
    out = printed(table, tmp_path / "r.db", capsys, "--width", "1000")
    assert f"  {first} (m, gated_alert@cat72): shown instead {second}" in out
    assert f"gated_alert: {plain} (seq 1)" in out and out.count("shown instead") == 1


def test_a_table_with_no_conditioned_run_says_nothing_of_conditions_and_a_long_row_name_keeps_the_grid(
        stub, tmp_path, capsys):  # fmt: skip
    go(stub, tmp_path, "")
    assert "@" not in printed(table, tmp_path / "r.db", capsys)
    go(stub, tmp_path, "cat72", fam=RELAY)
    out = printed(table, tmp_path / "r.db", capsys, "--form", "narrow")
    head, plain, conditioned = (next(x for x in out.splitlines() if x.strip().startswith(k))
                                for k in ("m1  ", "gated_alert ", "relay_verbatim@cat72 "))  # fmt: skip
    assert head and len(plain) == len(conditioned)


def test_the_view_names_the_condition_in_the_runs_header_and_only_then(stub, tmp_path, capsys):
    plain, conditioned = go(stub, tmp_path, "")[2], go(stub, tmp_path, "cat72")[2]
    assert "family gated_alert, model m, path native" in printed(view, tmp_path / "r.db", capsys, "--run", plain)
    out = printed(view, tmp_path / "r.db", capsys, "--run", conditioned, "--passed", "--short")
    assert "family gated_alert@cat72, model m, path native" in out and "gated_alert.quiet.p1@cat72" in out


def test_items_under_two_conditions_in_one_run_are_refused(stub, tmp_path):
    run_id = go(stub, tmp_path, "")[2]
    conn = store.connect(tmp_path / "r.db")
    old = conn.execute("SELECT * FROM fam_items LIMIT 1").fetchone()
    db_row = dict(old) | {"task_id": "gated_alert.x.p1@cat72", "condition": "cat72"}
    conn.execute("PRAGMA foreign_keys = OFF")
    with conn:
        store.insert(conn, "fam_items", db_row)
    with pytest.raises(store.StoreError, match="more than one condition"):
        store.condition_of(conn, run_id)


def test_a_log_from_before_conditions_exports_as_plain(stub, tmp_path):
    s = stub(script("native"))
    log = run(GATED, make_model("m", "native", s.base_url, {"name": "m"}), tmp_path / "logs")
    old = read_eval_log(log.location)
    for x in old.samples or []:
        assert x.metadata.pop("condition") == ""
    write_eval_log(old, str(tmp_path / "old.eval"))
    [run_id] = export_log(tmp_path / "old.db", tmp_path / "old.eval")
    assert store.condition_of(store.open_readonly(tmp_path / "old.db"), run_id) == ""


def cli(s, tmp_path, *extra):
    return main(["--family", "gated_alert", "--model", "qwen3.8-27b", "--path", "native", "--base-url", s.base_url,
                 "--log-dir", str(tmp_path / "logs"), "--config", str(CONFIG), *extra])  # fmt: skip


def test_owed_runs_only_what_is_owed_under_the_condition_asked_for(stub, tmp_path, capsys):
    db, busy = str(tmp_path / "r.db"), (503, {"error": {"message": "busy"}})
    assert cli(stub([(200, chat("OK")), busy]), tmp_path, "--cases", "quiet", "--condition", "cat72", "--db", db) == 0
    assert [r["item_id"] for r in json.loads(capsys.readouterr().out)["items"]] == ["gated_alert.quiet.p1@cat72"]
    idle = stub([(200, chat("OK"))])
    assert cli(idle, tmp_path, "--owed", db) == 0  # nothing plain is owed
    assert json.loads(capsys.readouterr().out)["status"] == "nothing_owed" and idle.bodies == []
    again = stub([(200, chat("OK")), *native_script(GATED.trajectories("quiet", {})[0])])
    assert cli(again, tmp_path, "--owed", db, "--condition", "cat72", "--db", db) == 0
    [row] = json.loads(capsys.readouterr().out)["items"]
    assert row["item_id"] == "gated_alert.quiet.p1@cat72" and row["passed"] is True
    assert store.owed(store.connect(db), "qwen3.8-27b") == []


def test_the_command_refuses_a_condition_it_does_not_know(stub, tmp_path, capsys):
    idle = stub([(200, chat("OK"))])
    with pytest.raises(SystemExit) as e:
        cli(idle, tmp_path, "--condition", "cat73")
    assert e.value.code == 2 and "cat73" in capsys.readouterr().err and idle.bodies == []
