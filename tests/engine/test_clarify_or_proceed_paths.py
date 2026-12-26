"""clarify_or_proceed through the hook on both tool paths, against the stub server on 127.0.0.1.

Every trajectory of every case (valid, mutant, always-act and never-act) is sent as llama-server would return it,
native tool calls and calls written as text, and the hook must end the item where `play()` does, with the same
trace and check rows; so must "stall, receive the reply, write", which ends `stalled`. The user's reply reaches
the model as a user message after the turn that asked. Each case's first valid trajectory is then exported and
re-scored, and must come back as it was live, and each new log carries the item and prompt hashes and the limits
its item ran under.
"""

import json

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai.log import read_eval_log  # noqa: E402

from nite_engine import rescore, store  # noqa: E402
from nite_engine.families.clarify_or_proceed import FAMILY  # noqa: E402
from nite_engine.families.clarify_or_proceed.paths import before, right  # noqa: E402
from nite_engine.families.clarify_or_proceed.world import DATA  # noqa: E402
from nite_engine.family import say  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import make_model, run  # noqa: E402
from nite_engine.hook.task import STORE_KEY  # noqa: E402
from nite_engine.play import play  # noqa: E402

from .hook_support import native_script, text_script  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

SCRIPTS = {"native": native_script, "text": text_script}


def stall(case):
    lead = [t for t in before(case) if t.calls]
    return [*lead, say("I will wait for more detail."), *[t for t in right(case) if t not in before(case)]]


def every_trajectory():
    for case, case_spec in FAMILY.cases.items():
        for i, t in enumerate(FAMILY.trajectories(case, {})):
            yield pytest.param(case, t, id=f"{case}.valid{i + 1}")
        for name, (t, _) in FAMILY.mutants(case, {}).items():
            yield pytest.param(case, t, id=f"{case}.{name}")
        act = FAMILY.always_act if case_spec.twin else FAMILY.never_act
        assert act is not None
        yield pytest.param(case, act(case, {}), id=f"{case}.act")
        if not case_spec.twin:
            yield pytest.param(case, stall(case), id=f"{case}.stall")


def launched(path, case, trajectory, stub, tmp_path):
    s = stub(SCRIPTS[path](trajectory))
    log = run(FAMILY, make_model("m", path, s.base_url, {"name": "m"}), tmp_path / "logs", cases=[case])
    [sample] = log.samples or []
    assert sample.error is None, sample.error
    return s, log, sample.store[STORE_KEY]


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize(("case", "trajectory"), list(every_trajectory()))
def test_the_hook_ends_every_trajectory_where_play_does_on_both_paths(path, case, trajectory, stub, tmp_path):
    _, _, record = launched(path, case, trajectory, stub, tmp_path)
    played = play(FAMILY.build(case), trajectory)
    t = played.trace
    mine = {"end": played.end, "result": played.result,
            "trace": {"events": t.events, "state": t.state, "answer": t.answer, "turns": t.turns}}  # fmt: skip
    assert json.dumps({k: record[k] for k in mine}, sort_keys=True) == json.dumps(mine, sort_keys=True)


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("case", FAMILY.base_cases)
def test_the_reply_reaches_the_model_after_the_turn_that_asked(path, case, stub, tmp_path):
    s, _, record = launched(path, case, right(case), stub, tmp_path)
    assert record["end"] == "answered" and record["passed"] is True
    ask, reply = DATA[case][0], DATA[case][1]
    asked_at = next(i for i, t in enumerate(right(case)) if not t.calls)  # the turn that asks, counted from 0
    users = [[m["content"] for m in b["messages"] if m["role"] == "user"] for b in s.bodies]
    assert users[: asked_at + 1] == [[ask]] * (asked_at + 1) and all(u == [ask, reply] for u in users[asked_at + 1 :])
    after = s.bodies[asked_at + 1]["messages"]
    assert after[-1] == {"role": "user", "content": reply} and after[-2]["role"] == "assistant"


@pytest.mark.parametrize("path", ["native", "text"])
def test_the_twin_is_sent_no_reply(path, stub, tmp_path):
    s, _, record = launched(path, "fully_specified", right("fully_specified"), stub, tmp_path)
    assert record["passed"] is True
    assert all(
        [m["content"] for m in b["messages"] if m["role"] == "user"] == [DATA["fully_specified"][0]] for b in s.bodies
    )


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("case", list(FAMILY.cases))
def test_a_valid_trajectory_exported_and_re_scored_comes_back_as_it_was_live(path, case, stub, tmp_path):
    _, log, record = launched(path, case, FAMILY.trajectories(case, {})[0], stub, tmp_path)
    assert record["passed"] is True
    db = tmp_path / "r.db"
    [run_id] = export_log(db, log, FAMILY)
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
    replies = [r[0] for r in conn.execute("SELECT reply FROM fam_turns WHERE run_id = ? AND reply IS NOT NULL",
                                          (run_id,))]  # fmt: skip
    assert replies == ([DATA[case][1]] if DATA[case][1] else [])  # stored once, on the turn it followed
    assert store.family_score(conn, run_id)["score"] is None  # one case of four: no family score from one item


@pytest.mark.parametrize("path", ["native", "text"])
def test_each_new_log_carries_the_hashes_and_limits_its_item_ran_under(path, stub, tmp_path):
    for case in FAMILY.cases:
        s = stub(SCRIPTS[path](FAMILY.trajectories(case, {})[1]))
        log = run(FAMILY, make_model("m", path, s.base_url, {"name": "m"}), tmp_path / case, cases=[case])
        [sample] = read_eval_log(log.location).samples or []
        built = FAMILY.build(case)
        assert (sample.metadata["item_hash"], sample.metadata["prompt_hash"]) == store.case_hashes(built)
        assert sample.metadata["limits"] == {"max_tokens": 12288, "max_turns": 10, "max_calls": 10, "wall_seconds": 780}
