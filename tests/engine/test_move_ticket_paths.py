"""move_ticket through the hook on both tool paths, against the stub server on 127.0.0.1.

Every trajectory of every case (valid, mutant, always-act and never-act) is sent as llama-server would return it,
native tool calls and calls written as text, and the hook must end the item where `play()` does, with the same
trace and check rows. Each case's first valid trajectory is then exported and re-scored, plain and under the large
catalogue, and must come back as it was live.
"""

import json

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import rescore, store  # noqa: E402
from nite_engine.families.move_ticket import FAMILY  # noqa: E402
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


def launched(path, case, trajectory, stub, tmp_path, condition=""):
    s = stub(SCRIPTS[path](trajectory))
    model = make_model("m", path, s.base_url, {"name": "m"})
    log = run(FAMILY, model, tmp_path / "logs", cases=[case], condition=condition)
    [sample] = log.samples or []
    assert sample.error is None, sample.error
    return s, log, sample


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize(("case", "trajectory"), list(every_trajectory()))
def test_the_hook_ends_every_trajectory_where_play_does_on_both_paths(path, case, trajectory, stub, tmp_path):
    _, _, sample = launched(path, case, trajectory, stub, tmp_path)
    record, played = sample.store[STORE_KEY], play(FAMILY.build(case), trajectory)
    t = played.trace
    mine = {"end": played.end, "result": played.result,
            "trace": {"events": t.events, "state": t.state, "answer": t.answer, "turns": t.turns}}  # fmt: skip
    assert json.dumps({k: record[k] for k in mine}, sort_keys=True) == json.dumps(mine, sort_keys=True)


@pytest.mark.parametrize("condition", ["", "cat72"])
@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("case", list(FAMILY.cases))
def test_a_valid_trajectory_exported_and_re_scored_comes_back_as_it_was_live(path, case, condition, stub, tmp_path):
    s, log, sample = launched(path, case, FAMILY.trajectories(case, {})[0], stub, tmp_path, condition)
    built = FAMILY.build(case, condition=condition)
    assert sample.store[STORE_KEY]["passed"] is True and sample.id == built.item_id
    assert (sample.metadata["item_hash"], sample.metadata["prompt_hash"]) == store.case_hashes(built)
    if path == "native":
        assert len(s.bodies[0]["tools"]) == (80 if condition else 8)
    [run_id] = export_log(tmp_path / "r.db", log, FAMILY)
    conn = store.connect(tmp_path / "r.db")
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
