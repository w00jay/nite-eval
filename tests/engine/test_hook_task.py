"""The hook ends every item where `play()` does, and keeps a broken item from stopping the run.

Each trajectory is driven through the hook by a scripted mock model and through `play()`; the end, the trace
(events, state, answer, turns) and the check rows must be the same. Every end reason is shown through the hook,
the wall time included; a world or a check that raises is a harness fault, excluded, and the run's other items
finish.
"""

import json

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.families import registered  # noqa: E402
from nite_engine.family import Limits, Turn, call, say  # noqa: E402
from nite_engine.hook.launch import item_results, run  # noqa: E402
from nite_engine.hook.task import STORE_KEY  # noqa: E402
from nite_engine.play import play  # noqa: E402

from .hook_support import ENDS, GOOD, alerts_family, every_trajectory, scripted  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")


def hooked(family, case, trajectory, tmp_path, **kw):
    log = run(family, scripted(trajectory, kw.pop("delay", 0.0)), tmp_path, cases=[case], **kw)
    samples = log.samples or []
    assert log.status == "success" and len(samples) == 1, log.status
    s = samples[0]
    assert s.error is None, s.error
    return s.store[STORE_KEY], s


def same_as_play(record, played):
    t = played.trace
    mine = {"end": played.end, "result": played.result,
            "trace": {"events": t.events, "state": t.state, "answer": t.answer, "turns": t.turns}}  # fmt: skip
    theirs = {k: record[k] for k in ("end", "result", "trace")}
    assert json.dumps(theirs, sort_keys=True) == json.dumps(mine, sort_keys=True)


def stored(record, trajectory):
    """The trajectory cut to the turns the hook stored: what a re-score has to replay."""
    return trajectory[: len(record["trace"]["turns"])]


@pytest.mark.parametrize(("fam", "case", "trajectory"), list(every_trajectory()))
def test_the_hook_and_play_agree_on_every_trajectory_of_every_family(fam, case, trajectory, tmp_path):
    record, _ = hooked(fam, case, trajectory, tmp_path)
    same_as_play(record, play(fam.build(case), trajectory))
    same_as_play(record, play(fam.build(case), stored(record, trajectory)))


@pytest.mark.parametrize("name", list(ENDS))
def test_each_end_reason_is_reached_through_the_hook_as_through_play(name, tmp_path):
    limits, traj = ENDS[name]
    fam = alerts_family(limits=limits)
    record, _ = hooked(fam, "ok", traj, tmp_path)
    same_as_play(record, play(fam.build("ok"), traj))
    same_as_play(record, play(fam.build("ok"), stored(record, traj)))  # replayed from what was stored
    assert record["end"] == name.split("_empty")[0].split("_fragment")[0]
    assert record["kind"] == ("answered" if name == "answered" else "model_failure")


def test_at_the_call_cap_none_of_that_turns_calls_run(tmp_path):
    record, _ = hooked(alerts_family(limits=Limits(max_tokens=512, max_calls=3)), "ok", ENDS["call_cap"][1], tmp_path)
    assert record["end"] == "call_cap" and len(record["trace"]["events"]) == 2
    assert [t["n_calls"] for t in record["trace"]["turns"]] == [2, 2]


def test_the_wall_time_ends_the_item_as_a_model_failure(tmp_path):
    record, _ = hooked(alerts_family(), "ok", [call("list_alerts")] * 10, tmp_path, delay=0.4, wall_seconds=1)
    assert record["end"] == "time_limit" and record["kind"] == "model_failure" and not record["passed"]
    assert 1 <= len(record["trace"]["turns"]) < 10


def test_a_reply_is_released_by_its_condition_and_by_nothing_else(tmp_path):
    # B and C named alongside a call, then named before any read: neither releases the reply.
    traj = [Turn(calls=(("list_alerts", {}),), text="B and C"), say("Plan: B and C."), call("create_alert", name="B"),
            call("create_alert", name="C"), say("Done.")]  # fmt: skip
    record, s = hooked(alerts_family(), "ok", traj, tmp_path)
    same_as_play(record, play(alerts_family().build("ok"), traj))
    users = [e for e in record["trace"]["events"] if e["kind"] == "user"]
    assert len(users) == 1 and users[0]["i"] == 1  # released after the read, on the first tool-free turn
    stalled, _ = hooked(alerts_family(), "ok", [say("Plan: B and C. Go?")], tmp_path)
    assert stalled["end"] == "stalled" and not [e for e in stalled["trace"]["events"] if e["kind"] == "user"]
    sent = [m.text for m in s.messages if m.role == "user"]
    assert sent == ["Sync my alerts.", "go"]


def test_a_world_or_check_that_raises_is_excluded_and_the_other_items_finish(tmp_path):
    log = run(alerts_family(), scripted(GOOD), tmp_path, epochs=2)
    assert log.status == "success"
    rows = {(r["item_id"], r["epoch"]): r for r in item_results(log)}
    assert len(rows) == 6
    for epoch in (1, 2):
        ok, broken, bad = (rows[(f"alerts.{c}.p1", epoch)] for c in ("ok", "broken", "bad_check"))
        assert ok["end"] == "answered" and ok["passed"] is True
        assert broken["end"] == "world_error" and broken["kind"] == "harness_fault" and broken["passed"] is None
        assert bad["end"] == "check_error" and bad["kind"] == "harness_fault" and bad["passed"] is None
    values = {(s.id, s.epoch): next(iter((s.scores or {}).values())).value for s in log.samples or []}
    assert values[("alerts.broken.p1", 1)] == "excluded" and values[("alerts.ok.p1", 1)] == 1


def test_two_epochs_of_one_item_give_the_same_trace(tmp_path):
    fam = registered()[0]
    case = fam.base_cases[0]
    log = run(fam, scripted(fam.trajectories(case, fam.cases[case].params)[0]), tmp_path, cases=[case], epochs=2)
    a, b = (json.dumps(s.store[STORE_KEY], sort_keys=True) for s in log.samples or [])
    assert a == b
