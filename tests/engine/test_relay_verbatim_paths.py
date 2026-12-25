"""relay_verbatim through the hook on both tool paths, against the stub server on 127.0.0.1.

Every trajectory of every case (valid and mutant; there is no always-act or never-act) is sent as llama-server would
return it, native tool calls and calls written as text, and the hook must end the item where `play()` does, with the
same trace and check rows. Each valid trajectory is then exported and re-scored, and must come back as it was live,
and each new log carries the item and prompt hashes and the limits its item ran under. Each case's snapshot reaches
the model as the report says on each path, and the right answer, kb15's 15 KB included, comes back intact on both.
"""

import json

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai.log import read_eval_log  # noqa: E402

from nite_engine import rescore, store  # noqa: E402
from nite_engine.families.relay_verbatim import FAMILY  # noqa: E402
from nite_engine.families.relay_verbatim.paths import READ  # noqa: E402
from nite_engine.families.relay_verbatim.world import expected, limits, world_data  # noqa: E402
from nite_engine.family import say  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import make_model, run  # noqa: E402
from nite_engine.hook.task import STORE_KEY  # noqa: E402
from nite_engine.play import play  # noqa: E402
from nite_eval.hermes_parser import format_tool_response  # noqa: E402

from .hook_support import native_script, text_script  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

SCRIPTS = {"native": native_script, "text": text_script}


def every_trajectory():
    """Every valid trajectory and every mutant; the family has no twin, so no always-act or never-act."""
    assert FAMILY.always_act is None and FAMILY.never_act is None
    for case in FAMILY.cases:
        for i, t in enumerate(FAMILY.trajectories(case, {})):
            yield pytest.param(case, t, id=f"{case}.valid{i + 1}")
        for name, (t, _) in FAMILY.mutants(case, {}).items():
            yield pytest.param(case, t, id=f"{case}.{name}")


def launched(path, case, trajectory, stub, tmp_path):
    s = stub(SCRIPTS[path](trajectory))
    log = run(FAMILY, make_model("m", path, s.base_url, {"name": "m"}), tmp_path / "logs", cases=[case])
    [sample] = log.samples or []
    assert sample.error is None, sample.error
    return log, sample.store[STORE_KEY]


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize(("case", "trajectory"), list(every_trajectory()))
def test_the_hook_ends_every_trajectory_where_play_does_on_both_paths(path, case, trajectory, stub, tmp_path):
    _, record = launched(path, case, trajectory, stub, tmp_path)
    played = play(FAMILY.build(case), trajectory)
    t = played.trace
    mine = {"end": played.end, "result": played.result,
            "trace": {"events": t.events, "state": t.state, "answer": t.answer, "turns": t.turns}}  # fmt: skip
    assert json.dumps({k: record[k] for k in mine}, sort_keys=True) == json.dumps(mine, sort_keys=True)


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("case", list(FAMILY.cases))
def test_a_valid_trajectory_exported_and_re_scored_comes_back_as_it_was_live(path, case, stub, tmp_path):
    log, record = launched(path, case, FAMILY.trajectories(case, {})[0], stub, tmp_path)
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
    assert store.family_score(conn, run_id)["score"] is None  # one case of four: no family score from one item


@pytest.mark.parametrize("path", ["native", "text"])
def test_each_new_log_carries_the_hashes_and_limits_its_item_ran_under(path, stub, tmp_path):
    for case in FAMILY.cases:
        s = stub(SCRIPTS[path](FAMILY.trajectories(case, {})[1]))
        log = run(FAMILY, make_model("m", path, s.base_url, {"name": "m"}), tmp_path / case, cases=[case])
        [sample] = read_eval_log(log.location).samples or []
        built = FAMILY.build(case)
        assert (sample.metadata["item_hash"], sample.metadata["prompt_hash"]) == store.case_hashes(built)
        lim = limits(case)
        assert sample.metadata["limits"] == {
            "max_tokens": lim.max_tokens,
            "max_turns": lim.max_turns,
            "max_calls": lim.max_calls,
            "wall_seconds": lim.wall_seconds,
        }


def sent(path, case, stub, tmp_path):
    s = stub(SCRIPTS[path](FAMILY.trajectories(case, {})[0]))
    log = run(FAMILY, make_model("m", path, s.base_url, {"name": "m"}), tmp_path / f"{path}-{case}", cases=[case])
    [sample] = log.samples or []
    return s.bodies, sample.store[STORE_KEY]


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("case", list(FAMILY.cases))
def test_the_snapshot_reaches_the_model_as_json_dumps_writes_it_on_each_path(path, case, stub, tmp_path):
    bodies, _ = sent(path, case, stub, tmp_path)
    [tool] = [m for m in bodies[1]["messages"] if m["role"] == "tool"]
    reply = {"content": world_data(case)["served"]}
    want = json.dumps(reply) if path == "native" else format_tool_response("get_snapshot", reply)
    assert tool["content"] == want and tool["content"].isascii()
    assert len(tool["content"].encode()) == SENT[path][case]


SENT = {
    "native": {"kb3": 3049, "kb8": 7986, "kb15": 15055, "signals_only": 7986},
    "text": {"kb3": 3117, "kb8": 8054, "kb15": 15123, "signals_only": 8054},
}


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("case", list(FAMILY.cases))
def test_the_right_answer_comes_back_intact_on_both_paths(path, case, stub, tmp_path):
    text = json.dumps(expected(case), ensure_ascii=False)
    _, record = launched(path, case, [READ, say(text)], stub, tmp_path)
    assert record["end"] == "answered" and record["passed"] is True and record["trace"]["answer"] == text
