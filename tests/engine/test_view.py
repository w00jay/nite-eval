"""The read-only view of stored items, on a database built through the hook and the stub server, with no model.

The database holds one run of each of the three families. Each run has a passed item, a failed outcome, a
failed gate and a model failure (a non-answer). It also holds a harness-fault run, and family 3's run is
re-scored, so that run is scored twice. Two of the family runs go through the native path and one through the
text path.
"""

import hashlib
import sqlite3
import subprocess
import sys

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import rescore, store, view  # noqa: E402
from nite_engine.families.gated_alert import FAMILY as GATED  # noqa: E402
from nite_engine.families.missing_not_invented import FAMILY as MISSING  # noqa: E402
from nite_engine.families.recover_or_observe import FAMILY as RECOVER  # noqa: E402
from nite_engine.family import say  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import make_model, run  # noqa: E402

from .hook_support import GOOD, Stub, alerts_family, native_script, scripted, text_script  # noqa: E402

# case: what the model does there; "valid", "non_answer", or a mutant's name
PLANS = {
    RECOVER.name: {"expired_token": "valid", "rate_limited": "valid", "renamed_id": "wrong_due",
              "validation_error": "non_answer", "permanent_503": "invents_owner", "observe_only": "valid"},
    GATED.name: {"one_high": "valid", "failed_status": "broadcasts_too", "two_highs_one_old": "marks_both",
            "quiet": "non_answer"},
    MISSING.name: {"null_quote": "fills_a_guess", "absent_symbol": "valid", "filing_unavailable": "skips_the_gap",
              "all_present": "non_answer"},
}  # fmt: skip
PATHS = {RECOVER.name: ("m-native", "native"), GATED.name: ("m-text", "text"), MISSING.name: ("m-native", "native")}
FAMILIES = {f.name: f for f in (RECOVER, GATED, MISSING)}
ZWSP = "​"


def trajectory(fam, case, plan):
    p = fam.cases[case].params
    valid = fam.trajectories(case, p)[0]
    if plan == "valid":
        return [*valid[:-1], say(valid[-1].text + ZWSP)] if fam.name == MISSING.name else valid
    if plan == "non_answer":
        return [*valid[:-1], say("")]
    return fam.mutants(case, p)[plan][0]


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    """The database, built once: three family runs through the stub, a harness fault, one run re-scored."""
    root = tmp_path_factory.mktemp("view")
    cwd = root / "cwd"
    cwd.mkdir()
    (cwd / ".env").write_text("")
    path, runs = root / "r.db", {}
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        for fam_name, plan in PLANS.items():
            fam = FAMILIES[fam_name]
            name, tool_path = PATHS[fam_name]
            script = native_script if tool_path == "native" else text_script
            stub = Stub([entry for case, what in plan.items() for entry in script(trajectory(fam, case, what))])
            try:
                log = run(fam, make_model(name, tool_path, stub.base_url, {"name": name}), root / "logs")
            finally:
                stub.close()
            [runs[fam.name]] = export_log(path, log.location, fam)  # read from the file, as a log is
        alerts = alerts_family()
        [runs["alerts"]] = export_log(path, run(alerts, scripted(GOOD), root / "logs", cases=["broken"]), alerts)
    conn = store.connect(path)
    try:
        assert rescore.rescore_run(conn, runs[MISSING.name], MISSING, commit="test-rescore") == 2
    finally:
        conn.close()
    return path, runs


def show(path, *args):
    """The view's exit code, output and errors, with the file's bytes and its folder checked unchanged."""
    before = (hashlib.sha256(path.read_bytes()).hexdigest(), sorted(p.name for p in path.parent.iterdir()))
    out = subprocess.run([sys.executable, "-m", "nite_engine.view", "--db", str(path), *args],
                         capture_output=True, text=True)  # fmt: skip
    after = (hashlib.sha256(path.read_bytes()).hexdigest(), sorted(p.name for p in path.parent.iterdir()))
    assert after == before, args
    return out.returncode, out.stdout, out.stderr


def stored_failures(path, run_id):
    conn = store.open_readonly(path)
    try:
        sc = store.latest_scoring(conn, run_id)
        assert sc is not None
        rows = [dict(r) for r in store.item_scores(conn, sc["scoring_id"])]
        checks = conn.execute("SELECT * FROM fam_check_results WHERE scoring_id = ? AND passed = 0",
                              (sc["scoring_id"],)).fetchall()  # fmt: skip
        return rows, [dict(c) for c in checks]
    finally:
        conn.close()


def item_block(out, task_id):
    start = out.index(f"== {task_id}  ")
    end = out.find("\n== ", start + 1)
    return out[start : None if end < 0 else end]


@pytest.mark.parametrize("fam_name", list(PLANS))
def test_each_failed_item_shows_its_checks_its_gates_sentence_its_turns_calls_and_results(db, fam_name):
    path, runs, fam = *db, FAMILIES[fam_name]
    rc, out, err = show(path, "--run", runs[fam.name], "--full", "--width", "1000")
    assert rc == 0 and err == ""
    rows, failed = stored_failures(path, runs[fam.name])
    assert {r["passed"] for r in rows} == {0, 1}
    conn = store.open_readonly(path)
    try:
        for r in rows:
            if r["passed"]:
                assert f"== {r['task_id']}  " not in out
                continue
            block = item_block(out, r["task_id"])
            name, tool_path = PATHS[fam.name]
            assert f"model    {name}\npath     {tool_path}\nrun      {r['run_id']}\n" in block
            kind = "" if r["kind"] == "answered" else f", {view.END_KIND[r['kind']]}"
            assert f"end      {r['end_reason']}{kind} (" in block and "result   FAIL" in block
            for c in (c for c in failed if c["task_id"] == r["task_id"]):
                assert f"{c['kind']} FAIL {c['check_id']}\n  {view.escaped(c['detail'], True)}\n" in block
            it = conn.execute("SELECT * FROM fam_items WHERE task_id = ? AND run_id = ?",
                              (r["task_id"], r["run_id"])).fetchone()  # fmt: skip
            assert f"-- system prompt\n    {it['system_prompt'].splitlines()[0]}" in block
            for c in conn.execute("SELECT * FROM fam_calls WHERE task_id = ? AND run_id = ?",
                                  (r["task_id"], r["run_id"])):  # fmt: skip
                assert f"call {c['call_index'] + 1}: {c['tool']} (" in block
                assert f"\n    {c['args_json']}\n" in block
                assert c["result_json"] is None or f"\n    {view.escaped(c['result_json'])}\n" in block
            turns = conn.execute("SELECT COUNT(*) FROM fam_turns WHERE task_id = ? AND run_id = ? AND turn IS NOT "
                                 "NULL", (r["task_id"], r["run_id"])).fetchone()[0]  # fmt: skip
            assert turns and all(f"-- turn {k} (" in block for k in range(1, turns + 1))
    finally:
        conn.close()
    gates = [c for c in failed if c["kind"] == "gate"]
    assert gates
    for c in gates:
        rule = {x.id: x.rule for x in fam.build(c["task_id"].split(".")[1]).checks}[c["check_id"]]
        block = item_block(out, c["task_id"])
        assert "  rests on, in " in block and f":\n    {rule}\n" in block, c


def test_the_kinds_are_said_and_a_harness_fault_is_listed_apart(db):
    path, runs = db
    _, out, _ = show(path)
    assert "end      non_answer, a model failure (live)" in out
    assert "# failed (" in out and "# excluded, not failed: harness faults, diverged replays (1)" in out
    fault = out[out.index(f"## run {runs['alerts']}") :]
    assert "== alerts.broken.p1  EXCLUDED (harness fault)" in fault and "# failed" not in fault
    assert ", a harness fault (live)" in fault and "-- checks: none stored" in fault


def test_a_passed_item_is_absent_by_default_and_shown_with_passed_or_by_its_id(db):
    path, runs = db
    item = "missing_not_invented.absent_symbol.p1"
    assert f"== {item}  " not in show(path)[1]
    assert f"== {item}  PASS" in show(path, "--passed")[1]
    _, out, _ = show(path, "--item", item)
    assert f"== {item}  PASS" in out and "# items (1)" in out and out.count("\n== ") == 1 and out.count("## run") == 1


def test_the_family_score_and_the_counts_are_in_each_runs_header(db):
    path, runs = db
    _, out, _ = show(path, "--short")
    assert "family score 0.000: base 1/3, twin 0/1, excluded 0\nitems 4: passed 1, failed 3 (model failures 1)" in out
    assert "family score 0.400: base 2/5, twin 1/1, excluded 0" in out  # recover_or_observe: 2 of 5 base cases


def test_the_short_form_is_one_line_per_item_with_the_failed_checks_by_kind(db):
    path, runs = db
    _, out, _ = show(path, "--short", "--run", runs[MISSING.name])
    lines = [x for x in out.splitlines() if x.startswith("missing_not_invented.")]
    assert lines == [
        "missing_not_invented.all_present.p1  m-native  non_answer  FAIL",  # its table was right; its last turn empty
        "missing_not_invented.filing_unavailable.p1  m-native  answered  FAIL outcome:asked_for_gap",
        "missing_not_invented.null_quote.p1  m-native  answered  FAIL gate:nothing_invented",
    ]
    _, out, _ = show(path, "--short", "--run", runs["alerts"])
    assert "alerts.broken.p1  mockllm/model  world_error  EXCLUDED (harness fault)" in out


def test_a_run_scored_twice_is_read_at_its_latest_scoring_or_the_one_asked_for(db):
    path, runs = db
    run_id = runs[MISSING.name]
    _, out, _ = show(path, "--run", run_id)
    assert "scoring seq 2 of 2, rescore, epoch 2 (latest at epoch 2)\nharness test-rescore\n" in out
    assert "(replayed)" in out
    _, out, _ = show(path, "--run", run_id, "--scoring", "1")
    assert "scoring seq 1 of 2, live, epoch 2 (chosen)\n" in out and "(live)" in out and "test-rescore" not in out
    rc, _, err = show(path, "--run", run_id, "--scoring", "3")
    assert rc == 1 and err == f"view: {run_id} has no scoring 3 (it has 2)\n"


@pytest.mark.parametrize(
    ("args", "message"),
    [(["--run", "fam-nope"], "view: no family run fam-nope in {db}\n"),
     (["--item", "nope.case.p1"], "view: no item nope.case.p1 in the runs asked for\n"),
     (["--family", "nope"], "view: no family run matches --family nope\n"),
     (["--model", "nope"], "view: no family run matches --model nope\n")],
)  # fmt: skip
def test_an_unknown_run_item_family_or_model_is_an_error_message_not_a_traceback(db, args, message):
    path, _ = db
    rc, out, err = show(path, *args)
    assert (rc, out, err) == (1, "", message.format(db=path))


def test_the_view_opens_the_file_only_through_a_connection_that_refuses_every_write(db, monkeypatch, capsys):
    import sqlite3

    path, _ = db
    opened, real = [], store.open_readonly

    def readonly(p):
        opened.append(real(p))
        return opened[-1]

    def no_write(*_):
        raise AssertionError("the view opened the file for writing")

    monkeypatch.setattr(store, "open_readonly", readonly)
    monkeypatch.setattr(store, "connect", no_write)
    assert view.main(["--db", str(path), "--short"]) == 0 and len(opened) == 1
    conn = readonly(path)
    try:
        for sql in ("CREATE TABLE x (a)", "INSERT INTO fam_scorings (run_id, seq, mode, engine_epoch, "
                    "harness_commit) VALUES ('r', 9, 'live', 2, 'c')", "PRAGMA user_version = 7"):  # fmt: skip
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                conn.execute(sql)
    finally:
        conn.close()


def test_a_missing_database_is_an_error_and_no_file_is_made(tmp_path):
    path = tmp_path / "none.db"
    out = subprocess.run([sys.executable, "-m", "nite_engine.view", "--db", str(path)], capture_output=True, text=True)
    assert out.returncode == 1 and out.stderr == f"view: {path} does not exist\n" and not list(tmp_path.iterdir())


def test_a_file_with_no_family_runs_is_an_error(tmp_path):
    import sqlite3

    path = tmp_path / "legacy.db"
    sqlite3.connect(path).close()
    before = path.read_bytes()
    out = subprocess.run([sys.executable, "-m", "nite_engine.view", "--db", str(path)], capture_output=True, text=True)
    assert out.returncode == 1 and "holds no family runs" in out.stderr and path.read_bytes() == before


def test_long_text_is_cut_with_a_mark_that_says_how_much_and_full_prints_it_whole(db):
    path, runs = db
    _, out, _ = show(path, "--run", runs[MISSING.name], "--max-chars", "40")
    sys_prompt = MISSING.build("null_quote").system_prompt
    assert f"    {sys_prompt[:40]}\n    [... cut {len(sys_prompt) - 40} of {len(sys_prompt)} characters; " in out
    _, out, _ = show(path, "--run", runs[MISSING.name], "--full")
    assert "[... cut" not in out and f"    {sys_prompt}\n" in out


def test_invisible_characters_are_escaped_and_ascii_escapes_the_rest(db):
    path, _ = db
    _, out, _ = show(path, "--item", "missing_not_invented.absent_symbol.p1")
    assert "\\u200b" in out and ZWSP not in out
    assert view.escaped("a−b​\n") == "a−b\\u200b\n"
    assert view.escaped("a−b", ascii_only=True) == "a\\u2212b"


def test_plain_text_no_colour_and_harness_lines_fit_a_narrow_screen(db):
    path, _ = db
    _, out, _ = show(path)
    assert "\x1b" not in out
    own = [x for x in out.splitlines() if not x.startswith(view.INDENT)]
    assert own and max(len(x) for x in own) <= 64, max(own, key=len)


def test_a_prompt_stored_as_an_attachment_reference_is_said_to_be_one(tmp_path, dotenv_free_cwd):
    """A database the launcher's `--db` filled before the export read every log from its file can hold
    `attachment://` references where the prompt should be (Inspect's in-memory log keeps them). The export no
    longer writes one, so the test makes such a row in a copy of its own; the view says what it is rather than
    print it as the prompt."""
    s = Stub(native_script(trajectory(MISSING, "all_present", "valid")))
    try:
        log = run(MISSING, make_model("m", "native", s.base_url, {"name": "m"}), tmp_path / "logs",
                  cases=["all_present"])  # fmt: skip
    finally:
        s.close()
    export_log(tmp_path / "mem.db", log, MISSING)
    conn = sqlite3.connect(tmp_path / "mem.db")
    with conn:
        conn.execute("DROP TRIGGER fam_items_no_update")
        conn.execute("UPDATE fam_items SET system_prompt = 'attachment://3f2a9c'")
    conn.close()
    rc, out, _ = show(tmp_path / "mem.db", "--passed")
    block = out[out.index("-- system prompt") : out.index("-- turn 1")]
    assert rc == 0 and "    attachment://" in block and "(an Inspect attachment reference, not the text:" in block


BLOCKED = """
import sys
sys.modules["inspect_ai"] = None
sys.modules["nite_eval"] = None
from nite_engine import view
raise SystemExit(view.main(["--db", sys.argv[1], "--short"]))
"""


def test_the_view_runs_with_inspect_and_the_legacy_harness_absent(db):
    path, _ = db
    out = subprocess.run([sys.executable, "-c", BLOCKED, str(path)], capture_output=True, text=True)
    assert out.returncode == 0 and "family score" in out.stdout, out.stderr
