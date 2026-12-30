"""`does_not_fit`: an item whose prompt the model's context cannot hold, on databases built through the hook and
the stub server, with no model.

What decides it is one thing: the server's HTTP 400 whose error type is `exceed_context_size_error`, on a request
of the item. The bodies here are written from llama-server's source as each of the three builds words them (the
stock build, the PrismML fork and the qwen4 build give the same words and the same fields); none was recorded
from a server. The end is stored as a kind of its own: no verdict, in no count, not a harness fault, not owed a
run. A family score for a model with such items is over the cases that fit, and says so wherever it is printed.
"""

import argparse

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import rescore, store, table, view  # noqa: E402
from nite_engine.episode import HARNESS_FAULTS, MODEL_FAILURES, kind_of  # noqa: E402
from nite_engine.families.deep_marker import FAMILY  # noqa: E402
from nite_engine.families.deep_marker.paths import READ  # noqa: E402
from nite_engine.families.deep_marker.world import CASES  # noqa: E402
from nite_engine.family import Turn  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import item_results, make_model, run  # noqa: E402
from nite_engine.hook.task import does_not_fit  # noqa: E402
from nite_engine.hook.text_path import ServerError  # noqa: E402

from .hook_support import native_script, text_script  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

SCRIPTS = {"native": native_script, "text": text_script}
LARGE = [c for c in CASES if CASES[c][0] == 80_000]
SMALL = [c for c in FAMILY.cases if c not in LARGE]
WORDS = "request (41957 tokens) exceeds the available context size (32768 tokens), try increasing it"


def refusal(message: str = WORDS, type_: str = "exceed_context_size_error", code: int = 400) -> tuple[int, dict]:
    """The error as `format_error_response` and `server_task_result_error::to_json` make it, in all three builds."""
    return code, {"error": {"code": code, "message": message, "type": type_, "n_prompt_tokens": 41957,
                            "n_ctx": 32768}}  # fmt: skip


# One entry per build: the words of its source for a completion whose prompt is at or over the slot's context.
BUILDS = {"stock": refusal(), "prismml": refusal(), "qwen4": refusal()}
TOO_LONG = BUILDS["stock"]


def one(path, case, script, stub, tmp_path, name="m"):
    s = stub(script)
    log_ = run(FAMILY, make_model(name, path, s.base_url, {"name": name}), tmp_path / f"{name}-{case}", cases=[case])
    return log_, s


def test_the_end_is_a_kind_of_its_own():
    assert kind_of("does_not_fit") == "does_not_fit"
    assert "does_not_fit" not in MODEL_FAILURES | HARNESS_FAULTS


@pytest.mark.parametrize("build", list(BUILDS))
@pytest.mark.parametrize("path", ["native", "text"])
def test_the_servers_refusal_of_a_prompt_over_the_context_ends_the_item_does_not_fit(build, path, stub, tmp_path):
    first_turn = SCRIPTS[path](FAMILY.trajectories(LARGE[0], {})[0])[0]
    log_, s = one(path, LARGE[0], [first_turn, BUILDS[build]], stub, tmp_path)
    [row] = item_results(log_)
    assert (row["end"], row["kind"], row["passed"]) == ("does_not_fit", "does_not_fit", None)
    assert row["fault"] == f"exceed_context_size_error: {WORDS}"  # the server's words, not the request's dump
    assert len(s.bodies) == 2  # asked once: the refusal is not retried
    [sample] = log_.samples or []
    assert sample.error is None and (sample.scores or {})["family_scorer"].value == "does_not_fit"


@pytest.mark.parametrize("path", ["native", "text"])
def test_a_refusal_of_the_first_request_is_the_same_end(path, stub, tmp_path):
    log_, _ = one(path, LARGE[0], [TOO_LONG], stub, tmp_path)
    assert [(r["end"], r["passed"]) for r in item_results(log_)] == [("does_not_fit", None)]


OTHER_REFUSALS = {
    "another 400": refusal("the request is not valid", "invalid_request_error"),
    "a 400 that only speaks of the context": refusal(WORDS, "invalid_request_error"),
    "the type under a 500": refusal(WORDS, "exceed_context_size_error", 500),
    "a 400 with no type": (400, {"error": {"message": WORDS}}),
    "a 400 that is not JSON's error object": (400, {"detail": "exceed_context_size_error"}),
}


@pytest.mark.parametrize("which", list(OTHER_REFUSALS))
@pytest.mark.parametrize("path", ["native", "text"])
def test_no_other_refusal_is_does_not_fit(which, path, stub, tmp_path):
    first_turn = SCRIPTS[path](FAMILY.trajectories(LARGE[0], {})[0])[0]
    log_, _ = one(path, LARGE[0], [first_turn, OTHER_REFUSALS[which]], stub, tmp_path)
    [row] = item_results(log_)
    assert (row["end"], row["kind"], row["passed"]) == ("harness_fault", "harness_fault", None)


def test_the_type_is_read_from_the_error_not_looked_for_in_its_text():
    words = does_not_fit(ServerError(400, '{"error": {"type": "exceed_context_size_error", "message": "x"}}'))
    assert words == "exceed_context_size_error: x"
    assert not does_not_fit(ServerError(400, '{"error": {"type": "x", "message": "exceed_context_size_error"}}'))
    assert not does_not_fit(ServerError(500, '{"error": {"type": "exceed_context_size_error"}}'))
    assert not does_not_fit(ServerError(400, "exceed_context_size_error"))
    assert not does_not_fit(ValueError("exceed_context_size_error"))


@pytest.mark.parametrize("path", ["native", "text"])
def test_a_cut_by_the_slot_is_not_this_it_is_truncated_a_model_failure(path, stub, tmp_path):
    """The prompt fits and the server ends the output where the slot ends: finish reason "length", with fewer
    completion tokens than the output limit. That is `truncated`, as before, and scored: a 0."""
    script = SCRIPTS[path]([READ, Turn(text="", truncated=True)])
    script[1][1]["usage"] = {"prompt_tokens": 31000, "completion_tokens": 1767, "total_tokens": 32767}
    log_, _ = one(path, "k20_d10", script, stub, tmp_path)
    [row] = item_results(log_)
    assert (row["end"], row["kind"], row["passed"]) == ("truncated", "model_failure", False)


def exported(path, stub, tmp_path, name="m", refuse=LARGE, wrong=()):
    """One model's run of the family: the cases in `refuse` refused by the server when the log is sent, the cases
    in `wrong` answered "no failure", the rest answered right. Each case is its own launch; one database."""
    db = tmp_path / f"{name}.db"
    runs = {}
    for case in FAMILY.cases:
        t = FAMILY.never_act(case, {}) if case in wrong and FAMILY.never_act else FAMILY.trajectories(case, {})[0]
        script = SCRIPTS[path](t)
        log_, _ = one(path, case, [script[0], TOO_LONG] if case in refuse else script, stub, tmp_path, name)
        [runs[case]] = export_log(db, log_, FAMILY)
    return db, runs


def test_it_is_stored_as_an_end_of_its_own_in_no_count_and_owed_no_run(stub, tmp_path):
    db, runs = exported("native", stub, tmp_path)
    conn = store.connect(db)
    run_id = runs[LARGE[0]]
    latest = store.latest_scoring(conn, run_id)
    assert latest is not None
    [item] = store.item_scores(conn, latest["scoring_id"])
    assert (item["end_reason"], item["kind"], item["passed"], item["end_source"]) == (
        "does_not_fit", "does_not_fit", None, "live")  # fmt: skip
    assert WORDS in item["detail"]
    assert conn.execute("SELECT COUNT(*) FROM fam_check_results WHERE run_id = ?", (run_id,)).fetchone()[0] == 0
    assert store.item_counts([item]) == {"items": 1, "passed": 0, "failed": 0, "model_failures": 0, "excluded": 0,
                                         "does_not_fit": 1, "scored": 0, "completed": 0,
                                         "passed_completed": 0}  # fmt: skip
    assert store.owed(conn, "m", FAMILY.name) == []  # a re-run would end the same way: it is not owed one
    legacy = conn.execute("SELECT status, error, weighted_score FROM task_results WHERE run_id = ?",
                          (run_id,)).fetchone()  # fmt: skip
    assert legacy["status"] == "failed" and legacy["error"].startswith("does_not_fit: ")
    assert legacy["weighted_score"] is None
    turns = conn.execute("SELECT turn, error FROM fam_turns WHERE run_id = ? ORDER BY seq", (run_id,)).fetchall()
    assert [t["turn"] for t in turns] == [1, None] and WORDS in turns[1]["error"]  # the refused request is kept


def test_a_rescore_carries_it_as_it_carries_a_harness_fault(stub, tmp_path):
    db, runs = exported("text", stub, tmp_path)
    conn = store.connect(db)
    run_id = runs[LARGE[1]]
    assert rescore.rescore_run(conn, run_id, FAMILY, commit="abc") == 2
    latest = store.latest_scoring(conn, run_id)
    assert latest is not None and latest["seq"] == 2
    [item] = store.item_scores(conn, latest["scoring_id"])
    assert (item["end_reason"], item["kind"], item["passed"], item["end_source"]) == (
        "does_not_fit", "does_not_fit", None, "carried")  # fmt: skip
    assert WORDS in item["detail"]
    assert conn.execute("SELECT COUNT(*) FROM fam_check_results WHERE scoring_id = ?",
                        (latest["scoring_id"],)).fetchone()[0] == 0  # fmt: skip
    assert store.owed(conn, "m", FAMILY.name) == []


def scores(passed: dict) -> dict:
    """`store.family_score` on this family's cases: a case maps to 1, 0, "fit" (does not fit), "fault" (a harness
    fault), or is left out (no item)."""
    import json
    import sqlite3

    twin = {c: int(spec.twin) for c, spec in FAMILY.cases.items()}
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        "CREATE TABLE fam_scorings (scoring_id INTEGER, run_id TEXT, seq INTEGER);"
        "CREATE TABLE fam_runs (run_id TEXT, cases_json TEXT);"
        "CREATE TABLE fam_items (run_id TEXT, model_name TEXT, task_id TEXT, case_name TEXT, twin INTEGER);"
        "CREATE TABLE fam_item_scores (scoring_id INTEGER, run_id TEXT, model_name TEXT, task_id TEXT, "
        "passed INTEGER, kind TEXT);"
        "INSERT INTO fam_scorings VALUES (1, 'r', 1);"
    )
    conn.execute("INSERT INTO fam_runs VALUES ('r', ?)", (json.dumps(twin),))
    kinds = {"fit": "does_not_fit", "fault": "harness_fault"}
    for c, p in passed.items():
        conn.execute("INSERT INTO fam_items VALUES ('r', 'm', ?, ?, ?)", (c, c, twin[c]))
        conn.execute("INSERT INTO fam_item_scores VALUES (1, 'r', 'm', ?, ?, ?)",
                     (c, p if p in (0, 1) else None, kinds.get(str(p), "answered")))  # fmt: skip
    return store.family_score(conn, "r", 1)


def test_the_family_score_is_over_the_cases_that_fit_and_names_the_ones_that_do_not():
    held = dict.fromkeys(SMALL, 1)
    got = scores(held | dict.fromkeys(LARGE, "fit"))
    assert (got["score"], got["base"], got["twin"]) == (1.0, [3, 3], [1, 1])
    assert got["does_not_fit"] == LARGE and got["excluded"] == 0 and got["missing"] == []
    one_wrong = scores(held | {"k20_d50": 0} | dict.fromkeys(LARGE, "fit"))
    assert one_wrong["score"] == pytest.approx(2 / 3) and one_wrong["does_not_fit"] == LARGE
    whole = scores(dict.fromkeys(FAMILY.cases, 1))
    assert whole["score"] == 1.0 and whole["does_not_fit"] == []
    beside_a_fault = scores(held | {LARGE[0]: "fault"} | dict.fromkeys(LARGE[1:], "fit"))
    assert beside_a_fault["does_not_fit"] == LARGE[1:] and beside_a_fault["excluded"] == 1  # two counts, apart


def test_there_is_no_score_when_the_twin_does_not_fit_or_when_no_base_case_does():
    base = [c for c in FAMILY.cases if not FAMILY.cases[c].twin]
    no_twin = scores(dict.fromkeys(base, 1) | {"k20_none": "fit"})
    assert no_twin["score"] is None and no_twin["does_not_fit"] == ["k20_none"] and no_twin["twin"] == [0, 0]
    no_base = scores(dict.fromkeys(base, "fit") | {"k20_none": 1})
    assert no_base["score"] is None and no_base["does_not_fit"] == base and no_base["base"] == [0, 0]


def args(db, **kw):
    base = {"db": str(db), "run": None, "family": None, "model": None, "scoring": None, "form": "wide", "width": 200}
    return argparse.Namespace(**(base | kw))


def one_database(stub, tmp_path):
    """Two models in one file: `fits` holds every case; `small` is refused the three large logs and misses one."""
    db = tmp_path / "both.db"
    for name, refuse, wrong in (("fits", (), ()), ("small", LARGE, ("k20_d50",))):
        for case in FAMILY.cases:
            t = FAMILY.never_act(case, {}) if case in wrong and FAMILY.never_act else FAMILY.trajectories(case, {})[0]
            script = native_script(t)
            log_, _ = one("native", case, [script[0], TOO_LONG] if case in refuse else script, stub, tmp_path, name)
            export_log(db, log_, FAMILY)
    return db


def merged(db, tmp_path):
    """The per-case runs of `one_database` cannot give a family score (one case a run), so the table and the view
    are read on a second file holding each model's seven items as one run, written through the store."""
    import json

    from nite_eval.results_db import ResultsDB

    src = store.open_readonly(db)
    out = tmp_path / "merged.db"
    ResultsDB(out).close()
    conn = store.connect(out)
    cases = json.dumps({c: spec.twin for c, spec in FAMILY.cases.items()})
    for model in ("fits", "small"):
        run_id = f"fam-{model}"
        legacy = ResultsDB(out)
        legacy.create_run(run_id, [model])
        legacy.register_tasks(run_id, [model], [(f"deep_marker.{c}.p1", "family", "base") for c in FAMILY.cases])
        legacy.finish_run(run_id, "completed")  # as the export leaves a run: the readers take no other
        legacy.close()
        rows = []
        with conn:
            store.insert(conn, "fam_runs", {"run_id": run_id, "family": FAMILY.name, "model_name": model, "epoch": 1,
                                            "path": "native", "started": f"2026-12-26T0{len(model)}:00:00+00:00",
                                            "log_path": "x.eval", "eval_id": "e", "cases_json": cases})  # fmt: skip
            for item in src.execute("SELECT * FROM fam_items WHERE model_name = ? ORDER BY task_id", (model,)):
                store.insert(conn, "fam_items", dict(item) | {"run_id": run_id})
                s = dict(src.execute("SELECT * FROM fam_item_scores WHERE run_id = ?", (item["run_id"],)).fetchone())
                checks = [
                    {
                        "id": c["check_id"],
                        "kind": c["kind"],
                        "ability": c["ability"],
                        "passed": c["passed"],
                        "detail": c["detail"],
                    }
                    for c in src.execute("SELECT * FROM fam_check_results WHERE run_id = ?", (item["run_id"],))
                ]
                rows.append({k: s[k] for k in ("model_name", "task_id", *store.SCORE_COLUMNS)} | {"checks": checks})
        store.add_scoring(conn, run_id, "live", "abc", rows)
    src.close()
    conn.close()
    return out


def test_the_table_marks_the_score_names_the_cases_and_lists_the_items_apart(stub, tmp_path):
    db = merged(one_database(stub, tmp_path), tmp_path)
    conn = store.open_readonly(db)
    wide = table.render(conn, args(db))
    text = "\n".join(wide)
    summary = next(x for x in wide if x.startswith("deep_marker"))
    assert summary.split() == ["deep_marker", "1.000", "0.667^"]
    assert sum(x.endswith("DOES NOT FIT") for x in wide) == 3 and "EXCLUDED" not in text.split("Excluded")[0]
    assert "^ small: the family score is over the cases that fit; does not fit: " + ", ".join(LARGE) in text
    assert "Excluded, in no count (harness faults, diverged replays):\n  none" in text
    foot = text.split("Does not fit, in no count (the prompt is larger than the model's context):")[1]
    assert all(f"  small deep_marker.{c}.p1: " in foot for c in LARGE) and "32768 tokens" in foot
    assert [x for x in wide if x.startswith("passed of all")][0].split()[-2:] == ["7/7", "3/4"]
    narrow = "\n".join(table.render(conn, args(db, form="narrow", width=80)))
    assert "0.667^" in narrow and narrow.count(" dnf") >= 3 and "dnf: does not fit" in narrow
    only_fits = "\n".join(table.render(conn, args(db, model=["fits"])))
    assert "^" not in only_fits and "oes not fit" not in only_fits  # nothing is added where nothing fails to fit


def test_the_view_says_it_in_the_header_the_verdict_and_a_group_of_its_own(stub, tmp_path):
    db = merged(one_database(stub, tmp_path), tmp_path)
    conn = store.open_readonly(db)
    a = view.parser().parse_args(["--db", str(db), "--model", "small", "--short"])
    text = "\n".join(view.render(conn, a))
    assert ("family score 0.667: base 2/3, twin 1/1, excluded 0; over the cases that fit, does not fit: "
            + ", ".join(LARGE)) in text  # fmt: skip
    assert "items 7: passed 3, failed 1 (model failures 0), excluded 0, does not fit 3" in text
    assert "# does not fit, not failed: the prompt is larger than the model's context (3)" in text
    assert f"deep_marker.{LARGE[0]}.p1  small  does_not_fit  DOES NOT FIT" in text
    full = view.parser().parse_args(["--db", str(db), "--model", "small", "--item", f"deep_marker.{LARGE[0]}.p1"])
    one_item = "\n".join(view.render(conn, full))
    assert "does_not_fit, does not fit (live)" in one_item and "DOES NOT FIT" in one_item
    b = view.parser().parse_args(["--db", str(db), "--model", "fits", "--short", "--passed"])
    assert "oes not fit" not in "\n".join(view.render(conn, b))


def test_rescore_show_carries_the_cases_in_its_family_score(stub, tmp_path, capsys):
    import json

    db = merged(one_database(stub, tmp_path), tmp_path)
    assert rescore.main(["--db", str(db), "--show", "--run", "fam-small"]) == 0
    [shown] = json.loads(capsys.readouterr().out)
    assert shown["family_score"]["does_not_fit"] == LARGE and shown["family_score"]["score"] == pytest.approx(2 / 3)
    assert {i["kind"] for i in shown["items"] if i["passed"] is None} == {"does_not_fit"}
