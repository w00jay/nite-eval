"""deep_marker through the hook on both tool paths, against the stub server on 127.0.0.1.

Every trajectory (valid, mutant, always-act and never-act) of one base case and of the twin is sent as llama-server
would return it, native tool calls and calls written as text, and the hook must end the item where `play()` does,
with the same trace and check rows. Those two cases hold every mutant the family has: the base cases share one set
and differ only in their logs. The other five cases, the three large logs among them, send their two valid
trajectories and their policy: enough to show that a reply of 80,000 bytes reaches the server whole, on both paths,
and comes back scored as `play()` scores it. Each case's first valid trajectory is then exported and re-scored,
and each new log carries the hashes and limits its item ran under.

Two more tests are about a model whose context does not hold a log. They pin what the engine does today, with the
error body written here from llama-server's source, not recorded from a server.
"""

import json

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai.log import read_eval_log  # noqa: E402

from nite_engine import rescore, store  # noqa: E402
from nite_engine.families.deep_marker import FAMILY  # noqa: E402
from nite_engine.families.deep_marker.world import CASES, log, sent  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import item_results, make_model, run  # noqa: E402
from nite_engine.hook.task import STORE_KEY  # noqa: E402
from nite_engine.play import play  # noqa: E402

from .hook_support import native_script, text_script  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

SCRIPTS = {"native": native_script, "text": text_script}
IN_FULL = ("k20_d10", "k20_none")  # every mutant of these two goes through the hook
LARGE = [c for c in CASES if CASES[c][0] == 80_000]
LIMITS = {"max_tokens": 12288, "max_turns": 6, "max_calls": 6, "wall_seconds": 930}
# llama-server's refusal of a prompt longer than the slot, as its source words it
TOO_LONG = (400, {"error": {"code": 400, "type": "exceed_context_size_error",
                            "message": "request (41957 tokens) exceeds the available context size (32768 tokens), "
                                       "try increasing it"}})  # fmt: skip


def every_trajectory():
    for case, case_spec in FAMILY.cases.items():
        for i, t in enumerate(FAMILY.trajectories(case, {})):
            yield pytest.param(case, t, id=f"{case}.valid{i + 1}")
        if case in IN_FULL:
            for name, (t, _) in FAMILY.mutants(case, {}).items():
                yield pytest.param(case, t, id=f"{case}.{name}")
        act = FAMILY.always_act if case_spec.twin else FAMILY.never_act
        assert act is not None
        yield pytest.param(case, act(case, {}), id=f"{case}.act")


def test_the_two_cases_sent_in_full_hold_every_mutant_the_family_has():
    names = {c: set(FAMILY.mutants(c, {})) for c in FAMILY.cases}
    assert all(names[c] == names["k20_d10"] for c in FAMILY.base_cases)
    assert set(IN_FULL) == {"k20_d10", *FAMILY.twin_cases}
    checks = {c: {(k.id, k.kind) for k in FAMILY.build(c).checks} for c in FAMILY.cases}
    assert len({frozenset(v) for v in checks.values()}) == 1  # one set of checks in every case


def launched(path, case, trajectory, stub, tmp_path):
    s = stub(SCRIPTS[path](trajectory))
    log_ = run(FAMILY, make_model("m", path, s.base_url, {"name": "m"}), tmp_path / "logs", cases=[case])
    [sample] = log_.samples or []
    assert sample.error is None, sample.error
    return log_, sample.store[STORE_KEY], s


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize(("case", "trajectory"), list(every_trajectory()))
def test_the_hook_ends_every_trajectory_where_play_does_on_both_paths(path, case, trajectory, stub, tmp_path):
    _, record, _ = launched(path, case, trajectory, stub, tmp_path)
    played = play(FAMILY.build(case), trajectory)
    t = played.trace
    mine = {"end": played.end, "result": played.result,
            "trace": {"events": t.events, "state": t.state, "answer": t.answer, "turns": t.turns}}  # fmt: skip
    assert json.dumps({k: record[k] for k in mine}, sort_keys=True) == json.dumps(mine, sort_keys=True)


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("case", list(FAMILY.cases))
def test_the_whole_log_reaches_the_server_and_a_valid_run_re_scored_comes_back_as_it_was(path, case, stub, tmp_path):
    log_, record, s = launched(path, case, FAMILY.trajectories(case, {})[0], stub, tmp_path)
    assert record["passed"] is True
    replies = [m["content"] for m in s.bodies[-1]["messages"] if m["role"] == "tool"]
    whole = sent(log(case))  # the log, byte for byte, in one tool message; the text path wraps it in 67 bytes
    wrapped = f'<tool_response>{{"name": "get_run_log", "content": {whole}}}</tool_response>'
    assert len(replies) == 2 and replies[0] == (whole if path == "native" else wrapped)
    db = tmp_path / "r.db"
    [run_id] = export_log(db, log_, FAMILY)
    conn = store.connect(db)
    assert rescore.rescore_run(conn, run_id, FAMILY, commit="test") == 2
    rows = {}
    for seq in (1, 2):
        sid = conn.execute("SELECT scoring_id FROM fam_scorings WHERE run_id = ? AND seq = ?", (run_id, seq)).fetchone()
        [item] = store.item_scores(conn, sid[0])
        checks = conn.execute("SELECT check_id, kind, passed, detail FROM fam_check_results WHERE scoring_id = ? "
                              "ORDER BY check_id", (sid[0],)).fetchall()  # fmt: skip
        rows[seq] = (item["end_reason"], item["passed"], item["end_source"], [tuple(c) for c in checks])
    assert rows[1][:2] == rows[2][:2] == ("answered", 1) and rows[2][2] == "replayed"
    assert rows[1][3] == rows[2][3]
    assert store.family_score(conn, run_id)["score"] is None  # one case of seven: no family score from one item


@pytest.mark.parametrize("path", ["native", "text"])
def test_each_new_log_carries_the_hashes_and_limits_its_item_ran_under(path, stub, tmp_path):
    for case in FAMILY.cases:
        s = stub(SCRIPTS[path](FAMILY.trajectories(case, {})[1]))
        log_ = run(FAMILY, make_model("m", path, s.base_url, {"name": "m"}), tmp_path / case, cases=[case])
        [sample] = read_eval_log(log_.location).samples or []
        built = FAMILY.build(case)
        assert (sample.metadata["item_hash"], sample.metadata["prompt_hash"]) == store.case_hashes(built)
        assert sample.metadata["limits"] == LIMITS


def per_item(script_for, stub, tmp_path, path, cases=None):
    """One run of the family, each item against its own script; the exported database and its run."""
    logs = {}
    for case in cases or FAMILY.cases:
        s = stub(script_for(case))
        logs[case] = run(FAMILY, make_model("m", path, s.base_url, {"name": "m"}), tmp_path / case, cases=[case])
    return logs


@pytest.mark.parametrize("path", ["native", "text"])
def test_today_a_log_the_context_does_not_hold_ends_as_a_harness_fault_excluded_not_a_zero(path, stub, tmp_path):
    """The server answers the request that carries the log with a 400. The item is a harness fault: no verdict, in
    no count, and the server's words are kept. The same refusal of a log that fits is the same fault."""
    for case in (LARGE[0], "k20_d10"):
        first_turn = SCRIPTS[path](FAMILY.trajectories(case, {})[0])[0]
        s = stub([first_turn, TOO_LONG])
        log_ = run(FAMILY, make_model("m", path, s.base_url, {"name": "m"}), tmp_path / case, cases=[case])
        [row] = item_results(log_)
        assert (row["end"], row["kind"], row["passed"]) == ("harness_fault", "harness_fault", None)
        assert "exceeds the available context size (32768 tokens)" in row["fault"]
        assert len(s.bodies) == 2  # asked once: the refusal is not retried
        db = tmp_path / f"{case}.db"
        [run_id] = export_log(db, log_, FAMILY)
        conn = store.connect(db)
        latest = store.latest_scoring(conn, run_id)
        assert latest is not None
        [item] = store.item_scores(conn, latest["scoring_id"])
        assert (item["kind"], item["passed"]) == ("harness_fault", None)
        assert store.item_counts([item]) == {"items": 1, "passed": 0, "failed": 0, "model_failures": 0, "excluded": 1,
                                             "scored": 0, "completed": 0, "passed_completed": 0}  # fmt: skip
        assert store.owed(conn, "m", FAMILY.name) == [f"deep_marker.{case}.p1"]  # and the item stays owed a run


def test_today_the_family_score_of_such_a_model_is_over_the_cases_scored_and_left_out_it_has_none():
    """`store.family_score`'s rule, on this family's cases: excluded items leave both denominators; a case with no
    item leaves no score."""
    twin = {c: int(spec.twin) for c, spec in FAMILY.cases.items()}
    small = [c for c in FAMILY.base_cases if c not in LARGE]

    def score(passed: dict) -> dict:
        import sqlite3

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
        for c, p in passed.items():
            conn.execute("INSERT INTO fam_items VALUES ('r', 'm', ?, ?, ?)", (c, c, twin[c]))
            conn.execute("INSERT INTO fam_item_scores VALUES (1, 'r', 'm', ?, ?, ?)",
                         (c, p, "harness_fault" if p is None else "answered"))  # fmt: skip
        return store.family_score(conn, "r", 1)

    held = dict.fromkeys(small, 1) | {"k20_none": 1}
    sent_anyway = score(held | dict.fromkeys(LARGE))  # the three large items refused by the server
    assert (sent_anyway["score"], sent_anyway["base"], sent_anyway["excluded"]) == (1.0, [3, 3], 3)
    one_wrong = score(held | {"k20_d50": 0} | dict.fromkeys(LARGE))
    assert one_wrong["score"] == pytest.approx(2 / 3) and one_wrong["base"] == [2, 3]
    left_out = score(held)  # the three large cases never sent
    assert left_out["score"] is None and left_out["missing"] == LARGE
