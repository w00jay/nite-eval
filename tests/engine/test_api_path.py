"""The api path against a stub of Anthropic's Messages API on 127.0.0.1: no request leaves the machine.

What a hosted run sends and does not send, that a tool schema goes out whole, which errors are retried and that
the retries are counted, that a refusal ends the item as a model failure with no turn taken, that the cap stops a
run before its next item and leaves the rest owed, that a run starts only on a key the wrapper set, and what the
export stores of it beside a local run's rows.
"""

import json
import sqlite3
import subprocess
import sys
from typing import Any, cast  # noqa: F401

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai.log import read_eval_log  # noqa: E402

from nite_engine import cat72, rescore, store, table  # noqa: E402
from nite_engine.families import registered  # noqa: E402
from nite_engine.hook import api_path, api_store  # noqa: E402
from nite_engine.hook.api_key import ENV_VAR, WRAPPED_VAR  # noqa: E402
from nite_engine.hook.api_prices import BudgetExceededError, UnpricedError, cost  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import item_results, launch, main, make_model, run  # noqa: E402
from nite_eval.results_db import ResultsDB  # noqa: E402

from .api_support import MODEL, USAGE, ApiStub, refusal, script_of  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")


@pytest.fixture
def api_stub():
    """Start stubs of the Messages API from scripts; all are closed after the test."""
    made: list[ApiStub] = []

    def start(script: list) -> ApiStub:
        made.append(ApiStub(script))
        return made[-1]

    yield start
    for s in made:
        s.close()


FAMILY = next(f for f in registered() if f.name == "gated_alert")
CASES = list(FAMILY.cases)  # one_high, failed_status, two_highs_one_old, quiet


def budget_of(model):
    return cast("Any", model.api).budget


def trajectory(case):
    return FAMILY.trajectories(case, FAMILY.cases[case].params)[0]


def entry(max_cost=1.0, effort="medium"):
    return {"effort": effort, "max_cost": max_cost, "api_key": "stub"}


def go(stub, tmp_path, cases=("one_high",), max_cost=1.0, **kw):
    model = make_model(MODEL, "api", stub.base_url, entry(max_cost))
    return model, run(FAMILY, model, tmp_path / "logs", cases=list(cases), **kw)


def events_of(log):
    log = read_eval_log(log.location, resolve_attachments=True)
    return [[e for e in s.events if e.event == "model"] for s in log.samples or []]


def exported(log, tmp_path):
    db = tmp_path / "api.db"
    ResultsDB(db).close()
    run_ids = export_log(db, log)
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    return db, run_ids[0], conn


def without_additional(node):
    """A schema with every `additionalProperties` taken out: the one keyword Inspect's class adds."""
    if isinstance(node, dict):
        return {k: without_additional(v) for k, v in node.items() if k != "additionalProperties"}
    return [without_additional(v) for v in node] if isinstance(node, list) else node


def test_a_request_carries_the_hosted_settings_and_none_of_the_local_ones(api_stub, tmp_path):
    case = FAMILY.build("one_high")
    s = api_stub(script_of(trajectory("one_high")))
    _, log = go(s, tmp_path)
    [row] = item_results(log)
    assert row["end"] == "answered" and row["passed"] is True
    assert len(s.bodies) == len(trajectory("one_high"))
    for body in s.bodies:
        assert body["model"] == MODEL and body["max_tokens"] == case.limits.max_tokens
        assert body["output_config"] == {"effort": "medium"} and body["thinking"]["type"] == "adaptive"
        assert body["tool_choice"] == {"type": "auto"}
        assert not set(body) & {"temperature", "top_p", "top_k", "cache_control", "fallbacks", "cache_prompt",
                                "chat_template_kwargs", "speed", "service_tier"}  # fmt: skip
        assert "cache_control" not in json.dumps(body), "prompt caching is off: nothing is marked for the cache"
    first = s.bodies[0]
    assert [b["text"] for b in first["system"]] == [case.system_prompt]
    assert first["messages"] == [{"role": "user", "content": case.ask}]


def test_every_reply_is_sent_back_whole_with_its_thinking_block_and_each_result_names_its_call(api_stub, tmp_path):
    s = api_stub(script_of(trajectory("one_high")))
    go(s, tmp_path)
    last = s.bodies[-1]["messages"]
    assistants = [m for m in last if m["role"] == "assistant"]
    assert all(m["content"][0]["type"] == "thinking" and m["content"][0]["signature"] for m in assistants)
    uses = [b["id"] for m in assistants for b in m["content"] if b["type"] == "tool_use"]
    results = [b["tool_use_id"] for m in last if m["role"] == "user" and isinstance(m["content"], list)
               for b in m["content"] if b["type"] == "tool_result"]  # fmt: skip
    assert uses == results and uses


def test_the_catalogues_schemas_go_out_whole_but_for_one_keyword_inspect_adds(api_stub, tmp_path):
    s = api_stub(script_of(trajectory("quiet")))
    go(s, tmp_path, cases=["quiet"], condition=cat72.NAME)
    case = FAMILY.build("quiet", condition=cat72.NAME)
    sent, declared = s.bodies[0]["tools"], case.world.schemas
    assert [t["name"] for t in sent] == [d["function"]["name"] for d in declared] and len(sent) == 77
    for t, d in zip(sent, declared, strict=True):
        assert t["description"] == d["function"]["description"]
        assert without_additional(t["input_schema"]) == without_additional(d["function"]["parameters"]), t["name"]
    flat = json.dumps([t["input_schema"] for t in sent])
    assert all(f'"{k}"' in flat for k in ("pattern", "format", "anyOf", "minimum", "maximum", "maxLength", "default"))


@pytest.mark.parametrize("status", [429, 529])
def test_a_429_and_a_529_are_retried_and_the_retry_is_counted(status, api_stub, tmp_path):
    turns = script_of(trajectory("quiet"))
    s = api_stub([status, *turns])
    _, log = go(s, tmp_path, cases=["quiet"])
    assert item_results(log)[0]["end"] == "answered"
    assert len(s.bodies) == len(turns) + 1 and s.bodies[0] == s.bodies[1]
    assert {h["x-stainless-retry-count"] for h in s.headers} == {"0"}, "the SDK's own retries are off"
    [events] = events_of(log)
    assert [e.error is not None for e in events] == [True] + [False] * len(turns), "each attempt is logged"
    _, run_id, conn = exported(log, tmp_path)
    assert conn.execute("SELECT retries FROM fam_api_runs WHERE run_id = ?", (run_id,)).fetchone()[0] == 1
    assert [r[0] for r in conn.execute("SELECT retried FROM fam_api_turns ORDER BY seq")] == [1] + [0] * len(turns)
    assert conn.execute("SELECT COUNT(*) FROM fam_turns WHERE turn IS NOT NULL").fetchone()[0] == len(turns)


@pytest.mark.parametrize("status", [500, 400])
def test_any_other_status_is_not_retried_and_the_item_is_a_harness_fault(status, api_stub, tmp_path):
    s = api_stub([status, *script_of(trajectory("quiet"))])
    _, log = go(s, tmp_path, cases=["quiet"])
    [row] = item_results(log)
    assert row["kind"] == "harness_fault" and row["passed"] is None and len(s.bodies) == 1


def test_only_a_429_a_529_and_a_connection_error_are_retried():
    import httpx2
    from anthropic import APIConnectionError, APIStatusError, APITimeoutError

    model = make_model(MODEL, "api", "http://127.0.0.1:9", entry())
    request = httpx2.Request("POST", "http://127.0.0.1:9/v1/messages")

    def status(code):
        return APIStatusError("stub", response=httpx2.Response(code, request=request), body={"error": {}})

    retried = {code: bool(model.api.should_retry(status(code))) for code in (400, 401, 404, 408, 409, 429, 500, 529)}
    assert retried == {400: False, 401: False, 404: False, 408: False, 409: False, 429: True, 500: False, 529: True}
    assert bool(model.api.should_retry(APIConnectionError(request=request)))
    assert not model.api.should_retry(APITimeoutError(request=request)), "a timed-out request may have been billed"
    assert not model.api.should_retry(ValueError("anything else"))


def test_a_refusal_ends_the_item_as_a_model_failure_with_no_turn_taken(api_stub, tmp_path, capsys):
    turns = script_of(trajectory("one_high"))
    s = api_stub([turns[0], refusal(2)])
    _, log = go(s, tmp_path)
    [row] = item_results(log)
    assert (row["end"], row["kind"], row["passed"]) == ("refused", "model_failure", False)
    assert "cyber" in row["fault"] and "declined" in row["fault"]
    assert len(s.bodies) == 2 and {b["model"] for b in s.bodies} == {MODEL}, "asked once more, of the same model"
    db, run_id, conn = exported(log, tmp_path)
    rows = conn.execute("SELECT seq, turn, stop_reason FROM fam_turns ORDER BY seq").fetchall()
    assert [tuple(r) for r in rows] == [(1, 1, "tool_calls"), (2, None, None)], (
        "the refusal is a request that did not become a turn"
    )
    assert conn.execute("SELECT api_stop_reason FROM fam_api_turns WHERE seq = 2").fetchone()[0] == "refusal"
    score = conn.execute("SELECT end_reason, kind, passed FROM fam_item_scores").fetchone()
    assert tuple(score) == ("refused", "model_failure", 0)
    conn.close()
    assert table.main(["--db", str(db), "--form", "wide", "--width", "200"]) == 0
    assert "MODEL refused" in capsys.readouterr().out
    assert rescore.main(["--db", str(db), "--all", "--note", "replay of a refusal"]) == 0
    conn = sqlite3.connect(db)
    again = conn.execute("SELECT end_reason, end_source, passed FROM fam_item_scores ORDER BY scoring_id").fetchall()
    assert again[-1] == ("refused", "carried", 0)


def test_the_cap_stops_the_run_before_its_next_item_and_the_rest_are_owed(api_stub, tmp_path):
    first = script_of(trajectory("one_high"))
    spend = len(first) * cost(MODEL, USAGE["input_tokens"], USAGE["output_tokens"])
    s = api_stub(first + script_of(trajectory("failed_status")))
    model, log = go(s, tmp_path, cases=CASES, max_cost=spend / 2)
    rows = {r["item_id"].split(".")[1]: r for r in item_results(log)}
    assert rows["one_high"]["end"] == "answered", "an item that has started is finished, past the cap"
    assert len(s.bodies) == len(first), "no request of a later item was sent"
    for case in CASES[1:]:
        assert rows[case]["kind"] == "harness_fault" and "the cap is" in rows[case]["fault"]
    assert budget_of(model).spent_usd == pytest.approx(spend) and api_path.spent(model)["max_cost_usd"] == spend / 2
    db, run_id, conn = exported(log, tmp_path)
    conn.close()
    conn = store.connect(db)
    assert store.owed(conn, MODEL, FAMILY.name) == sorted(f"gated_alert.{c}.p1" for c in CASES[1:])
    conn.close()


def test_a_hosted_model_cannot_be_built_without_a_cap_a_price_or_a_known_effort():
    with pytest.raises(ValueError, match="max_cost"):
        api_path.get_model(f"{api_path.NAME}/{MODEL}", api_key="stub")
    with pytest.raises(ValueError, match="cap"):
        api_path.make(MODEL, "medium", 0, api_key="stub")
    with pytest.raises(UnpricedError):
        api_path.make("claude-opus-5", "medium", 1.0, api_key="stub")
    with pytest.raises(ValueError, match="effort"):
        api_path.make(MODEL, "extreme", 1.0, api_key="stub")
    with pytest.raises(BudgetExceededError):
        budget = budget_of(api_path.make(MODEL, "low", 1.0, api_key="stub"))
        budget.charge(MODEL, 10_000_000, 0)
        budget.check()


def test_a_run_starts_only_on_a_key_the_wrapper_set(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.delenv(WRAPPED_VAR, raising=False)
    with pytest.raises(api_path.CredentialError, match="not set"):
        api_path.make(MODEL, "medium", 1.0)
    monkeypatch.setenv(ENV_VAR, "not-a-key")
    with pytest.raises(api_path.CredentialError, match="api_key run"):
        launch(FAMILY, MODEL, "api", None, {"effort": "medium", "max_cost": 1.0}, tmp_path)
    assert not list(tmp_path.iterdir()), "refused before any log"
    monkeypatch.setenv(WRAPPED_VAR, "1")
    assert budget_of(api_path.make(MODEL, "medium", 1.0)).cap_usd == 1.0


def test_main_runs_a_hosted_model_and_reports_what_it_spent(api_stub, tmp_path, monkeypatch, capsys):
    s = api_stub(script_of(trajectory("quiet")))
    monkeypatch.setenv(ENV_VAR, "not-a-key")
    monkeypatch.setenv(WRAPPED_VAR, "1")
    db = tmp_path / "api.db"
    ResultsDB(db).close()
    argv = ["--family", "gated_alert", "--model", MODEL, "--path", "api", "--effort", "low", "--max-cost", "2"]
    argv += ["--log-dir", str(tmp_path / "logs"), "--cases", "quiet", "--base-url", s.base_url, "--db", str(db)]
    assert main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "success" and out["load_seconds"] == 0.0 and out["max_cost_usd"] == 2.0
    assert out["spent_usd"] == pytest.approx(len(s.bodies) * cost(MODEL, 1000, 200)) and len(out["runs"]) == 1
    assert s.bodies[0]["output_config"] == {"effort": "low"}
    assert s.headers[0]["authorization"] == "Bearer not-a-key", "the key is the environment's"


def test_main_refuses_a_hosted_run_with_no_cap_no_effort_no_price_or_no_wrapped_key(tmp_path, monkeypatch, capsys):
    base = ["--family", "gated_alert", "--path", "api", "--log-dir", str(tmp_path)]
    for argv in (["--model", MODEL, "--effort", "low"], ["--model", MODEL, "--max-cost", "2"],
                 ["--model", MODEL, "--effort", "low", "--max-cost", "0"],
                 ["--model", "claude-opus-5", "--effort", "low", "--max-cost", "2"]):  # fmt: skip
        with pytest.raises(SystemExit):
            main(base + argv)
    capsys.readouterr()
    monkeypatch.setenv(ENV_VAR, "not-a-key")
    monkeypatch.delenv(WRAPPED_VAR, raising=False)
    assert main(base + ["--model", MODEL, "--effort", "low", "--max-cost", "2"]) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "no_credential" and not list(tmp_path.iterdir())


def test_main_exits_5_when_the_cap_was_reached(api_stub, tmp_path, monkeypatch, capsys):
    s = api_stub(script_of(trajectory("one_high")))
    monkeypatch.setenv(ENV_VAR, "not-a-key")
    monkeypatch.setenv(WRAPPED_VAR, "1")
    argv = ["--family", "gated_alert", "--model", MODEL, "--path", "api", "--effort", "low", "--max-cost", "0.0001",
            "--log-dir", str(tmp_path / "logs"), "--cases", "one_high", "quiet", "--base-url", s.base_url]  # fmt: skip
    assert main(argv) == 5
    out = json.loads(capsys.readouterr().out)
    assert [i["kind"] for i in out["items"]] == ["answered", "harness_fault"] and out["spent_usd"] >= 0.0001


def test_the_export_stores_a_hosted_run_in_the_family_tables_and_its_own_two(api_stub, tmp_path, capsys):
    usage = USAGE | {"cache_read_input_tokens": 300, "cache_creation_input_tokens": 50}
    turns = script_of(trajectory("one_high"), usage=usage)
    s = api_stub(turns)
    _, log = go(s, tmp_path, max_cost=3.0)
    case = FAMILY.build("one_high")
    db, run_id, conn = exported(log, tmp_path)
    run = conn.execute("SELECT * FROM fam_runs").fetchone()
    assert (run["model_name"], run["path"]) == (MODEL, "api")
    settings = json.loads(run["settings_json"])
    assert settings["output_config"] == {"effort": "medium"} and settings["max_tokens"] == case.limits.max_tokens
    assert not set(settings) & {"system", "messages", "tools", "extra_headers"}
    item = conn.execute("SELECT * FROM fam_items").fetchone()
    assert (item["system_prompt"], item["ask"]) == (case.system_prompt, case.ask)
    assert item["item_hash"], item["prompt_hash"] == store.case_hashes(case)
    assert json.loads(item["tools_json"]) == s.bodies[0]["tools"], "the tools as Inspect sent them"
    one = cost(MODEL, 1000, 200, 300, 50)
    api_run = conn.execute("SELECT * FROM fam_api_runs").fetchone()
    assert (api_run["provider"], api_run["api_model"], api_run["effort"]) == ("anthropic", MODEL, "medium")
    assert api_run["max_cost_usd"] == 3.0 and api_run["cost_usd"] == pytest.approx(len(turns) * one)
    assert "effort" in api_run["betas"] and api_run["prices_checked"] == "2026-12-27"
    assert (api_run["input_tokens"], api_run["cache_read_tokens"], api_run["cache_write_tokens"]) == (
        1000 * len(turns), 300 * len(turns), 50 * len(turns))  # fmt: skip
    rows = conn.execute("SELECT * FROM fam_api_turns ORDER BY seq").fetchall()
    assert len(rows) == len(turns) and all(r["cost_usd"] == pytest.approx(one) for r in rows)
    assert rows[-1]["api_stop_reason"] == "end_turn" and rows[0]["output_tokens"] == 200
    assert api_store.first_request_tokens(conn, run_id) == {"gated_alert.one_high.p1": 1350}
    legacy = conn.execute("SELECT provider, cost_usd, native_tools, prompt_tokens FROM task_results").fetchone()
    assert legacy["provider"] == "anthropic" and legacy["cost_usd"] == pytest.approx(len(turns) * one)
    assert legacy["native_tools"] == 1 and legacy["prompt_tokens"] == 1000 * len(turns)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE fam_api_runs SET cost_usd = 0")
    conn.close()
    assert table.main(["--db", str(db), "--form", "wide", "--width", "200"]) == 0
    assert MODEL in capsys.readouterr().out


def test_the_log_and_the_database_of_a_run_hold_no_key(api_stub, tmp_path):
    from nite_engine.hook import api_key

    key = "sk-" + "ant-" + "t3st" * 12  # made at run time: no file in the checkout holds a key-shaped string
    s = api_stub(script_of(trajectory("one_high")))
    model = make_model(MODEL, "api", s.base_url, entry() | {"api_key": key})
    log = run(FAMILY, model, tmp_path / "logs", cases=["one_high"])
    assert s.headers[0]["authorization"] == f"Bearer {key}", "the stub did receive it"
    exported(log, tmp_path)[2].close()
    assert api_key.scan([tmp_path], key) == []


def test_a_local_runs_database_gets_neither_hosted_table(tmp_path):
    from nite_engine.families.recover_auth import FAMILY as LOCAL
    from nite_engine.families.recover_auth import P1

    from .hook_support import scripted

    log = run(LOCAL, scripted(LOCAL.trajectories("expired_token", P1)[0]), tmp_path / "logs", cases=["expired_token"])
    db = tmp_path / "local.db"
    ResultsDB(db).close()
    export_log(db, log)
    conn = sqlite3.connect(db)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert not tables & set(api_store.TABLES)
    assert conn.execute("SELECT provider, cost_usd FROM task_results").fetchone() == ("local", None)


def table_of(db, *args):
    out = subprocess.run([sys.executable, "-m", "nite_engine.table", "--db", str(db), *args],
                         capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0 and out.stderr == "", out.stderr
    return out.stdout


@pytest.mark.parametrize("form", ["wide", "narrow"])
def test_the_table_marks_a_hosted_column_and_says_once_that_it_is_in_no_keep_bar(api_stub, tmp_path, form):
    from nite_engine.families.recover_auth import FAMILY as LOCAL
    from nite_engine.families.recover_auth import P1

    from .hook_support import scripted

    _, log = go(api_stub(script_of(trajectory("quiet"))), tmp_path, cases=("quiet",))
    db, _, conn = exported(log, tmp_path)
    conn.close()
    local = run(LOCAL, scripted(LOCAL.trajectories("expired_token", P1)[0]), tmp_path / "l", cases=["expired_token"])
    export_log(db, local)
    out = table_of(db, "--form", form, "--width", "200")
    hosted, plain = (f"{MODEL}{table.HOSTED}", "mockllm/model") if form == "wide" else (f"m1{table.HOSTED}", "m2")
    heads = [line for line in out.splitlines() if line.split() == [hosted, plain]]
    assert len(heads) == 3, "over the scores and over each of the two families; the local column carries no mark"
    assert out.count(table.HOSTED_LINE) == 1 and "counted in no keep bar" in table.HOSTED_LINE
    lines = out.splitlines()
    assert lines.index(table.HOSTED_LINE) < lines.index(f"== {FAMILY.name}"), "under the table of scores"
    assert f"  {hosted} {FAMILY.name}: " in out, "the runs shown name the column as it is headed"


def test_a_table_of_local_runs_alone_has_no_hosted_mark_or_line(tmp_path):
    from nite_engine.families.recover_auth import FAMILY as LOCAL
    from nite_engine.families.recover_auth import P1

    from .hook_support import scripted

    log = run(LOCAL, scripted(LOCAL.trajectories("expired_token", P1)[0]), tmp_path / "logs", cases=["expired_token"])
    db = tmp_path / "local.db"
    ResultsDB(db).close()
    export_log(db, log)
    for form in ("wide", "narrow"):
        out = table_of(db, "--form", form)
        assert table.HOSTED not in out and "hosted" not in out
