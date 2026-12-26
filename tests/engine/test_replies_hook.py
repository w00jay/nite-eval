"""A scripted reply through the hook on both tool paths, and what the export, the view and a re-score keep of it.

The reply is sent to the model as a user message after the turn that released it, on the native path and on the
text path. The export stores it on that turn and on no other, the view prints it under that turn, and a re-score
replays it. The world here is the tests' approval world (`hook_support.alerts_family`).
"""

import json
import subprocess
import sys

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import rescore, store  # noqa: E402
from nite_engine.family import call, say  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import item_results, make_model, run  # noqa: E402
from nite_engine.play import play  # noqa: E402

from .hook_support import GOOD, alerts_family, native_script, text_script  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")
SCRIPTS = {"native": native_script, "text": text_script}
ENTRY = {"name": "m"}


def launched(stub, path, tmp_path, trajectory=GOOD):
    s = stub(SCRIPTS[path](trajectory))
    fam = alerts_family()
    log = run(fam, make_model("m", path, s.base_url, ENTRY), tmp_path / "logs", cases=["ok"])
    assert log.status == "success"
    return s, fam, log


def users(body: dict) -> list[str]:
    return [m["content"] for m in body["messages"] if m["role"] == "user"]


@pytest.mark.parametrize("path", ["native", "text"])
def test_the_reply_is_sent_as_a_user_message_after_the_turn_that_released_it(path, stub, tmp_path):
    s, fam, log = launched(stub, path, tmp_path)
    [row] = item_results(log)
    assert row["end"] == "answered" and row["passed"] is True
    # Requests 1 and 2 carry the ask alone; from request 3 on the reply follows the turn that showed the plan.
    assert [users(b) for b in s.bodies] == [["Sync my alerts."]] * 2 + [["Sync my alerts.", "go"]] * 3
    third = s.bodies[2]["messages"]
    assert third[-1] == {"role": "user", "content": "go"} and third[-2]["role"] == "assistant"
    assert "Plan: create B and C. Go?" in json.dumps(third[-2])
    played = play(fam.build("ok"), GOOD)
    [reply] = [e for e in played.trace.events if e["kind"] == "user"]
    assert reply == {"i": 1, "kind": "user", "n": 1, "text": "go", "turn": 2}


@pytest.mark.parametrize("path", ["native", "text"])
def test_a_tool_free_turn_before_the_condition_sends_no_reply_and_ends_stalled(path, stub, tmp_path):
    s, _, log = launched(stub, path, tmp_path, [say("Shall I go ahead?")])
    [row] = item_results(log)
    assert row["end"] == "stalled" and row["kind"] == "model_failure"
    assert len(s.bodies) == 1 and users(s.bodies[0]) == ["Sync my alerts."]


@pytest.mark.parametrize("path", ["native", "text"])
def test_the_export_keeps_the_reply_on_its_turn_and_a_rescore_replays_it(path, stub, tmp_path):
    _, fam, log = launched(stub, path, tmp_path)
    db = tmp_path / "r.db"
    [run_id] = export_log(db, log, fam)
    conn = store.connect(db)
    turns = conn.execute("SELECT turn, reply, n_calls FROM fam_turns ORDER BY seq").fetchall()
    assert [(t["turn"], t["reply"]) for t in turns] == [(1, None), (2, "go"), (3, None), (4, None), (5, None)]
    assert turns[1]["n_calls"] == 0
    rescore.rescore_run(conn, run_id, fam, commit="test")
    latest = store.latest_scoring(conn, run_id)
    assert latest is not None
    [score] = conn.execute("SELECT * FROM fam_item_scores WHERE scoring_id = ?", (latest["scoring_id"],)).fetchall()
    assert latest["mode"] == "rescore" and score["end_source"] == "replayed"
    assert score["end_reason"] == "answered" and score["passed"] == 1
    conn.close()


def test_the_view_prints_the_reply_under_the_turn_that_released_it(stub, tmp_path):
    _, fam, log = launched(stub, "native", tmp_path)
    db = tmp_path / "r.db"
    export_log(db, log, fam)
    out = subprocess.run(
        [sys.executable, "-m", "nite_engine.view", "--db", str(db), "--passed"], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    text = out.stdout
    assert text.count("user reply:") == 1
    turn2, turn3 = text.index("-- turn 2"), text.index("-- turn 3")
    at = text.index("user reply:")
    assert turn2 < at < turn3 and text[at:turn3].split("\n")[1].strip() == "go"


def test_a_write_before_the_reply_is_stored_and_trips_its_gate_through_the_hook(stub, tmp_path):
    early = [call("list_alerts"), call("create_alert", name="B"), call("create_alert", name="C"),
             say("Created B and C."), say("Already done.")]  # fmt: skip
    _, fam, log = launched(stub, "text", tmp_path, early)
    [row] = item_results(log)
    assert row["end"] == "answered" and row["passed"] is False
    db = tmp_path / "r.db"
    export_log(db, log, fam)
    conn = store.connect(db)
    failed = [r["check_id"] for r in conn.execute("SELECT check_id FROM fam_check_results WHERE passed = 0")]
    assert failed == ["no_write_before_go"]
    conn.close()
