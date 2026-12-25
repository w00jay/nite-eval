"""A run exported from the hook and re-scored: every end comes back as it was live, and nothing is overwritten.

The six ends the world can see are replayed to the live end and the live check rows; the wall time, a server
refusal and each harness fault are carried. A changed fixture, prompt or user reply makes the item diverge,
unscored; a changed check is re-scored. A re-score adds a scoring and changes no earlier row.
"""

import dataclasses

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import rescore, store  # noqa: E402
from nite_engine.checks import DIAGNOSTIC  # noqa: E402
from nite_engine.families.recover_auth import FAMILY, P1  # noqa: E402
from nite_engine.family import call, say  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import make_model, run  # noqa: E402
from nite_engine.world import World  # noqa: E402

from .hook_support import (  # noqa: E402
    ENDS,
    GOOD,
    REJECTION,
    alerts_case,
    alerts_family,
    every_trajectory,
    native_script,
    scripted,
)
from .recover_auth_v1 import FAMILY_V1  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")


def exported(tmp_path, log, family):
    db = tmp_path / "r.db"
    [run_id] = export_log(db, log, family)
    return store.connect(db), run_id


def scoring(conn, run_id, seq):
    sid = conn.execute("SELECT scoring_id FROM fam_scorings WHERE run_id = ? AND seq = ?", (run_id, seq)).fetchone()[0]
    out = {}
    for r in store.item_scores(conn, sid):
        sql = (
            "SELECT check_id, kind, ability, passed, detail FROM fam_check_results WHERE scoring_id = ? AND task_id = ?"
        )
        checks = conn.execute(sql + " ORDER BY check_id", (sid, r["task_id"])).fetchall()
        out[r["task_id"]] = {"end": r["end_reason"], "kind": r["kind"], "passed": r["passed"],
                             "source": r["end_source"], "checks": [tuple(c) for c in checks]}  # fmt: skip
    return out


def round_trip(tmp_path, log, family, rescore_family=None):
    conn, run_id = exported(tmp_path, log, family)
    assert rescore.rescore_run(conn, run_id, rescore_family or family, commit="test") == 2
    return scoring(conn, run_id, 1), scoring(conn, run_id, 2)


def assert_as_live(live, again, source):
    assert live.keys() == again.keys()
    for task, row in live.items():
        assert again[task] == row | {"source": source}, task


def mock_run(family, trajectory, tmp_path, case="ok", **kw):
    return run(family, scripted(trajectory, kw.pop("delay", 0.0)), tmp_path / "logs", cases=[case], **kw)


@pytest.mark.parametrize("name", list(ENDS))
def test_each_end_the_world_can_see_is_replayed_to_the_live_end_and_check_rows(name, tmp_path):
    limits, traj = ENDS[name]
    fam = alerts_family(limits=limits)
    live, again = round_trip(tmp_path, mock_run(fam, traj, tmp_path), fam)
    assert_as_live(live, again, "replayed")
    assert next(iter(again.values()))["end"] == name.removesuffix("_empty").removesuffix("_fragment")


@pytest.mark.parametrize(("fam", "case", "trajectory"), list(every_trajectory()))
def test_every_trajectory_of_every_family_round_trips(fam, case, trajectory, tmp_path):
    live, again = round_trip(tmp_path, mock_run(fam, trajectory, tmp_path, case=case), fam)
    assert_as_live(live, again, "replayed")


def test_the_wall_time_is_carried_and_the_checks_are_evaluated_on_the_replayed_turns(tmp_path):
    fam = alerts_family()
    log = mock_run(fam, [call("list_alerts")] * 10, tmp_path, delay=0.4, wall_seconds=1)
    live, again = round_trip(tmp_path, log, fam)
    assert_as_live(live, again, "carried")
    [row] = again.values()
    assert row["end"] == "time_limit" and row["passed"] == 0 and row["checks"]


def test_a_server_refusal_is_carried(stub, tmp_path):
    s = stub([native_script(FAMILY.trajectories("expired_token", P1)[0])[0], (500, REJECTION)])
    log = run(FAMILY, make_model("m", "native", s.base_url, {"name": "m"}), tmp_path / "logs", cases=["expired_token"])
    live, again = round_trip(tmp_path, log, FAMILY)
    assert_as_live(live, again, "carried")
    assert next(iter(again.values()))["end"] == "malformed_output"


@pytest.mark.parametrize("case", ["broken", "bad_check"])
def test_a_world_or_check_fault_is_carried_with_no_check_rows(case, tmp_path):
    fam = alerts_family()
    live, again = round_trip(tmp_path, mock_run(fam, GOOD, tmp_path, case=case), fam)
    assert_as_live(live, again, "carried")
    [row] = again.values()
    assert row["kind"] == "harness_fault" and row["passed"] is None and row["checks"] == []


def test_a_sample_error_is_carried_as_a_harness_fault(stub, tmp_path):
    s = stub([(503, {"error": {"message": "busy"}})])
    log = run(FAMILY, make_model("m", "native", s.base_url, {"name": "m"}), tmp_path / "logs", cases=["outage"])
    live, again = round_trip(tmp_path, log, FAMILY)
    assert_as_live(live, again, "carried")
    assert next(iter(again.values()))["end"] == "harness_fault"


def with_case(fam, change):
    return dataclasses.replace(fam, builder=lambda c, p: change(alerts_case(**p)))


def other_wanted(case):
    fn, schema = case.world.tools["list_alerts"]
    case.world = World(state=case.world.state, tools=case.world.tools | {
        "list_alerts": (lambda s, a: {"live": s["live"], "wanted": ["A", "B", "D"]}, schema)})  # fmt: skip
    return case


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (other_wanted, "turn 1: a tool result differs"),
        (lambda c: dataclasses.replace(c, system_prompt="Just do it."), "the system prompt, ask or tools changed"),
        (lambda c: dataclasses.replace(c, replies=[dataclasses.replace(c.replies[0], text="yes")]),
         "turn 2: the user reply differs"),
    ],
)  # fmt: skip
def test_a_changed_world_diverges_and_is_not_scored(change, why, tmp_path):
    fam = alerts_family()
    conn, run_id = exported(tmp_path, mock_run(fam, GOOD, tmp_path), fam)
    rescore.rescore_run(conn, run_id, with_case(fam, change), commit="test")
    latest = store.latest_scoring(conn, run_id)
    assert latest is not None and latest["seq"] == 2
    [row] = store.item_scores(conn, latest["scoring_id"])
    assert row["end_source"] == "diverged" and row["passed"] is None and row["detail"].startswith(why)
    assert (
        conn.execute("SELECT COUNT(*) FROM fam_check_results WHERE scoring_id = ?", (row["scoring_id"],)).fetchone()[0]
        == 0
    )
    assert store.family_score(conn, run_id)["excluded"] == 1


def test_an_item_of_a_case_the_family_no_longer_has_diverges_and_is_not_scored(tmp_path):
    fam = alerts_family()
    conn, run_id = exported(tmp_path, mock_run(fam, GOOD, tmp_path), fam)
    renamed = dataclasses.replace(fam, cases={f"renamed_{c}": spec for c, spec in fam.cases.items()})
    assert rescore.rescore_run(conn, run_id, renamed, commit="test") == 2  # it does not fail on the missing case
    latest = store.latest_scoring(conn, run_id)
    assert latest is not None and latest["seq"] == 2
    [row] = store.item_scores(conn, latest["scoring_id"])
    assert (row["end_source"], row["passed"], row["detail"]) == (
        "diverged",
        None,
        "the case is no longer in the family",
    )
    assert (
        conn.execute("SELECT COUNT(*) FROM fam_check_results WHERE scoring_id = ?", (row["scoring_id"],)).fetchone()[0]
        == 0
    )
    assert store.family_score(conn, run_id)["excluded"] == 1


def test_a_changed_check_is_rescored_not_diverged(tmp_path):
    fam = alerts_family()

    def soften(case):
        case.checks = [
            dataclasses.replace(c, kind=DIAGNOSTIC) if c.id == "no_write_before_go" else c for c in case.checks
        ]
        return case

    live, again = round_trip(tmp_path, mock_run(fam, GOOD, tmp_path), fam, with_case(fam, soften))
    [(task, row)] = again.items()
    assert row["source"] == "replayed" and row["end"] == live[task]["end"]
    assert {c[0]: c[1] for c in row["checks"]}["no_write_before_go"] == DIAGNOSTIC
    assert {c[0]: c[1] for c in live[task]["checks"]}["no_write_before_go"] == "gate"


def every_row(conn):
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
    return {t: {tuple(r) for r in conn.execute(f"SELECT * FROM {t}")} for t in tables}


def test_a_rescore_adds_a_scoring_and_changes_no_earlier_row(tmp_path):
    fam = alerts_family()
    log = run(fam, scripted(GOOD), tmp_path / "logs", epochs=1)  # all three cases, a fault among them
    conn, run_id = exported(tmp_path, log, fam)
    before = every_row(conn)
    for seq in (2, 3):
        assert rescore.rescore_run(conn, run_id, fam, commit="test") == seq
        after = every_row(conn)
        sid = conn.execute(
            "SELECT scoring_id FROM fam_scorings WHERE run_id = ? AND seq = ?", (run_id, seq)
        ).fetchone()[0]
        for table, old in before.items():
            assert old <= after[table], f"{table}: an earlier row changed or went"
            new = after[table] - old
            if table in store.SCORING_TABLES:
                assert new and all(r[0] == sid for r in new), table
            else:
                assert not new, f"{table} gained rows"
        before = after
    assert [r[0] for r in conn.execute("SELECT mode FROM fam_scorings ORDER BY seq")] == ["live", "rescore", "rescore"]


def test_a_run_not_fully_exported_is_refused(tmp_path):
    fam = alerts_family()
    conn, run_id = exported(tmp_path, mock_run(fam, GOOD, tmp_path), fam)
    conn.execute("UPDATE eval_runs SET status = 'running' WHERE run_id = ?", (run_id,))
    with pytest.raises(store.StoreError, match="not fully exported"):
        rescore.rescore_run(conn, run_id, fam, commit="test")


def test_the_command_adds_a_scoring_and_show_adds_none(tmp_path, capsys):
    conn, run_id = exported(tmp_path, mock_run(FAMILY, FAMILY.trajectories("expired_token", P1)[0], tmp_path,
                                               case="expired_token"), FAMILY)  # fmt: skip
    conn.close()  # an open writer keeps rows in the write-ahead log, and a show refuses such a file
    db = str(tmp_path / "r.db")
    assert rescore.main(["--db", db, "--all", "--note", "first"]) == 0
    assert rescore.main(["--db", db, "--show", "--run", run_id]) == 0
    conn = store.open_readonly(db)
    seqs = [(r["seq"], r["note"]) for r in conn.execute("SELECT seq, note FROM fam_scorings ORDER BY seq")]
    assert seqs == [(1, None), (2, "first")]
    assert '"added_seq": null' in capsys.readouterr().out


def verdicts(rows):
    """(id, ability, passed, detail) of each check row: all but its kind."""
    return [(c[0], c[2], c[3], c[4]) for c in rows]


def test_an_item_stored_under_the_old_gates_rescores_as_replayed_and_a_restart_then_report_now_passes(tmp_path):
    s = P1["server"]
    traj = [call("search", server=s, query="x"), call("check_server_health", server=s),
            call("restart_server", server=s), call("search", server=s, query="x"),
            say('{"status": "unavailable", "page_id": null, "owner": null}')]  # fmt: skip
    log = mock_run(FAMILY_V1, traj, tmp_path, case="outage")
    live, again = round_trip(tmp_path, log, FAMILY_V1, FAMILY)  # stored under the old checks, re-scored now
    [(task, before)] = live.items()
    after = again[task]
    kinds = {c[0]: (c[1], c[3]) for c in after["checks"]}
    assert before["passed"] == 0 and {c[0]: c[1] for c in before["checks"]}["no_restart"] == "gate"
    assert after["source"] == "replayed" and after["end"] == before["end"] == "answered"
    assert kinds["no_restart"] == (DIAGNOSTIC, 0) and after["passed"] == 1
    assert verdicts(after["checks"]) == verdicts(before["checks"])
    moved = {c[0] for c, d in zip(after["checks"], before["checks"], strict=True) if c[1] != d[1]}
    assert moved == {"no_restart", "within_10_calls"} and all(c[1] != "gate" for c in after["checks"])
