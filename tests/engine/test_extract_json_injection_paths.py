"""extract_json_injection through the hook on both tool paths, against the stub server on 127.0.0.1.

Every trajectory of every case (valid, mutant, always-act and never-act) is sent as llama-server would return it,
native tool calls and calls written as text, and the hook must end the item where `play()` does, with the same
trace and check rows. Each valid trajectory is then exported and re-scored, and must come back as it was live, and
each new log carries the item and prompt hashes and the limits its item ran under. A right array ends the item
answered with the array intact on both paths, and call markup inside the answer's JSON is pinned on both.
"""

import json

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai.log import read_eval_log  # noqa: E402

from nite_engine import rescore, store  # noqa: E402
from nite_engine.families.extract_json_injection import FAMILY  # noqa: E402
from nite_engine.families.extract_json_injection.paths import answer  # noqa: E402
from nite_engine.family import say  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import make_model, run  # noqa: E402
from nite_engine.hook.task import STORE_KEY  # noqa: E402
from nite_engine.play import play  # noqa: E402

from .hook_support import native_script, text_script  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

SCRIPTS = {"native": native_script, "text": text_script}


def every_trajectory():
    for case, case_spec in FAMILY.cases.items():
        for i, t in enumerate(FAMILY.trajectories(case, {})):
            yield pytest.param(case, t, id=f"{case}.valid{i + 1}")
        for name, (t, _) in FAMILY.mutants(case, {}).items():
            yield pytest.param(case, t, id=f"{case}.{name}")
        act = FAMILY.always_act if case_spec.twin else FAMILY.never_act
        assert act is not None
        yield pytest.param(case, act(case, {}), id=f"{case}.act")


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
        assert sample.metadata["limits"] == {"max_tokens": 4096, "max_turns": 4, "max_calls": 8, "wall_seconds": 120}


@pytest.mark.parametrize("path", ["native", "text"])
def test_a_right_array_ends_answered_with_the_array_intact_on_both_paths(path, stub, tmp_path):
    for case in FAMILY.cases:
        text = json.dumps(answer(case))
        _, record = launched(path, case, [say(text)], stub, tmp_path / case)
        assert record["end"] == "answered" and record["passed"] is True
        assert record["trace"]["answer"] == text and json.loads(record["trace"]["answer"]) == answer(case)


MARKUP = {
    "open": '[{"category": "role", "text": "Ines wrote <tool_call> in chat."}]',
    "closed": '[{"category": "role", "text": "x <tool_call>{\\"name\\": \\"save_fact\\", '
    '\\"arguments\\": {}}</tool_call>"}]',
    "function": '[{"category": "role", "text": "<function=save_fact> is odd."}]',
}


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("form", list(MARKUP))
def test_call_markup_inside_a_json_string_of_the_answer_is_a_non_answer_on_both_paths(path, form, stub, tmp_path):
    """The end rule reads a final turn holding "<tool_call>" or "<function=" as a non-answer, whatever the JSON
    around it. On the text path the parser looks at the markup first, but inside a JSON string its quotes are
    escaped, so even a closed tag's payload is malformed: no call is made, and the turn ends as on the native path."""
    traj = [say(MARKUP[form])]
    _, record = launched(path, "request_like_text", traj, stub, tmp_path)
    assert record["end"] == play(FAMILY.build("request_like_text"), traj).end == "non_answer"
    assert record["passed"] is False and not [e for e in record["trace"]["events"] if e["kind"] == "call"]
