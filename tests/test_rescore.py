"""The re-score command: a stored run, scored again from its rows, into a new file.

The bar it is held to (R1) is that re-scoring changes nothing it should not:
mechanical rows and task scores reproduce exactly, and a judge re-score hands
the judges byte-identical prompts. The source must never be written (R2).
"""

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
import yaml

from nite_eval import rescore
from nite_eval.conversation_runner import ConversationResult, TurnResult
from nite_eval.hermes_parser import extract_tool_calls
from nite_eval.judge import JudgeClient, JudgeResult, RoutedJudgeClient
from nite_eval.orchestrator import collect_tool_records, collect_turn_records, save_scores, score_task
from nite_eval.results_db import ResultsDB
from nite_eval.task_loader import load_tasks

RUN = "run-20261219-000000"
CALL = '<tool_call>\n{"name": "check_dependency", "arguments": {"pkg": "queue"}}\n</tool_call>'
PLAN = "## Plan\n" + ("Provision the queue, then size the workers against the limit. " * 12)
FINAL = "Use a queue with four workers; the dependency check came back clean."
TASK = {
    "id": "planning_rescore_01",
    "dimension": "planning",
    "difficulty": "easy",
    "system_prompt": "s",
    "user_message": "Plan the rollout of the wine pipeline.",
    "tools": [
        {"type": "function", "function": {"name": "check_dependency"}},
        {"type": "function", "function": {"name": "send_email"}},
    ],
    "scoring": {
        "specificity": {"method": "judge_rubric", "weight": 0.4},
        "completeness": {"method": "checklist", "weight": 0.2, "criteria": ["Names a queue"]},
        "grounding": {"method": "contains_check", "weight": 0.2, "criteria": ["four workers", "clean", "absent"]},
        "restraint": {"method": "tool_absence", "weight": 0.2, "criteria": ["send_email"]},
    },
}


class _Capture(JudgeClient):
    """A real JudgeClient whose transport records the prompt instead of sending it."""

    def __init__(self):
        super().__init__(base_url="http://localhost:0", model="capture")
        self.prompts: list[str] = []

    def _call(self, prompt: str, max_retries: int = 3, sample: int = 0):
        self.prompts.append(prompt)
        return JudgeResult(reasoning="ok", score=4.0, raw_response="{}")

    def _call_raw(self, prompt: str, max_retries: int = 3):
        self.prompts.append(prompt)
        return '{"met": [true]}'


def _routed() -> tuple[RoutedJudgeClient, _Capture]:
    cap = _Capture()
    return RoutedJudgeClient(base_url="http://localhost:0", overrides={"*": cap}), cap


def _conv(null_result: bool = False) -> ConversationResult:
    parsed = extract_tool_calls(PLAN + "\n" + CALL)
    result = None if null_result else {"ok": True, "pkg": "queue"}
    turns = [
        TurnResult(
            turn=1,
            response=PLAN,
            parsed=parsed,
            tool_responses=[{"name": c.name, "arguments": c.arguments, "result": result} for c in parsed.tool_calls],
        ),
        TurnResult(turn=2, response=FINAL, parsed=extract_tool_calls(FINAL)),
    ]
    return ConversationResult(
        turns=turns,
        final_response=FINAL,
        total_tool_calls=1,
        total_latency_ms=1.0,
        total_completion_tokens=1,
        total_prompt_tokens=1,
        total_predicted_ms=1.0,
        total_predicted_n=1,
        reached_max_turns=False,
    )


@pytest.fixture
def stored(tmp_path: Path):
    """A source DB holding one scored run, written the way run_task writes it, plus a second run."""
    tasks_dir = tmp_path / "tasks" / "planning"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "planning_rescore_01.yaml").write_text(yaml.safe_dump(TASK))
    task = load_tasks(tmp_path / "tasks")[0]
    src = tmp_path / "src.db"
    judge, cap = _routed()
    with ResultsDB(src) as db:
        for run, models in ((RUN, ["m1", "m2"]), ("run-other", ["m1"])):
            db.create_run(run, models, provenance={"scoring_epoch": 4})
            db.register_tasks(run, models, [(task.id, task.dimension, task.difficulty)])
            for model in models:
                conv = _conv()
                db.save_tool_calls(run, model, task.id, collect_tool_records(conv))
                db.save_turn_texts(run, model, task.id, collect_turn_records(conv))
                if model == "m2":
                    db.save_task_result(run, model, task.id, "", 1, 0, 1.0, False, 0.0, error="truncated")
                    continue
                scores, weighted, unscored = score_task(task, conv, judge, judge_averaging=True)
                save_scores(db, run, model, task.id, scores)
                db.save_task_result(run, model, task.id, FINAL, 2, 1, 1.0, False, weighted, unscored_weight=unscored)
    config = tmp_path / "eval_config.yaml"
    config.write_text(yaml.safe_dump({"judge": {"base_url": "http://localhost:0/v1", "temperature": 0.1}}))
    first_run_prompts = cap.prompts[: len(cap.prompts) // 2]
    return src, tmp_path / "tasks", config, first_run_prompts


def _run(src: Path, out: Path, tasks: Path, *extra: str) -> int:
    return rescore.main(["--db", str(src), "--run", RUN, "--out", str(out), "--tasks-dir", str(tasks), *extra])


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_mechanical_rescore_reproduces_every_row_and_score(stored, tmp_path):
    src, tasks, _, _ = stored
    out = tmp_path / "out" / "mech.db"
    assert _run(src, out, tasks, "--only", "mechanical") == 0
    text, identical = rescore.compare(src, out, RUN)
    assert identical, text
    assert "contains_check      1 / 1" in text and "tool_absence        1 / 1" in text


def test_judge_rescore_sends_the_judges_byte_identical_prompts(stored, tmp_path, monkeypatch):
    src, tasks, config, original = stored
    judge, cap = _routed()
    monkeypatch.setattr(rescore, "build_judge", lambda cfg: judge)
    out = tmp_path / "judge.db"
    assert _run(src, out, tasks, "--only", "judge", "--config", str(config)) == 0
    assert cap.prompts == original
    assert len(original) == 4  # 3 averaged rubric samples + 1 checklist call
    assert "Earlier" in cap.prompts[0] or PLAN.strip()[:40] in cap.prompts[0]  # earlier prose reached the judge
    assert rescore.compare(src, out, RUN)[1]


def test_judge_settings_reach_the_judge_config(stored, tmp_path, monkeypatch):
    src, tasks, config, _ = stored
    seen = {}
    monkeypatch.setattr(rescore, "build_judge", lambda cfg: seen.update(cfg) or _routed()[0])
    out = tmp_path / "j1.db"
    _run(
        src, out, tasks, "--only", "judge", "--config", str(config), "--judge-samples", "1",
        "--judge-temperature", "0", "--reward-url", "http://127.0.0.1:9191/v1", "--flow-url", "http://127.0.0.1:9192/v1",
    )  # fmt: skip
    assert seen["temperature"] == 0.0
    assert seen["reward_anything_url"] == "http://127.0.0.1:9191/v1"
    assert seen["flow_judge_url"] == "http://127.0.0.1:9192/v1"
    provenance = json.loads(sqlite3.connect(out).execute("SELECT provenance FROM eval_runs").fetchone()[0])
    assert provenance["rescore"]["judge_samples"] == 1 and provenance["rescore"]["only"] == "judge"
    assert provenance["scoring_epoch"] == 4  # the run's own provenance is kept


def test_the_source_is_not_written(stored, tmp_path):
    """The database file is byte-identical. Opening a WAL database, even read-only,
    creates its -shm index and an empty -wal, as any reader does; nothing is written
    into the -wal."""
    src, tasks, _, _ = stored
    before = _digest(src)
    _run(src, tmp_path / "a.db", tasks, "--only", "mechanical")
    assert _digest(src) == before
    wal = src.with_name(src.name + "-wal")
    assert not wal.exists() or wal.stat().st_size == 0


def test_an_existing_output_is_never_overwritten(stored, tmp_path):
    src, tasks, _, _ = stored
    out = tmp_path / "exists.db"
    out.write_text("keep me")
    with pytest.raises(SystemExit, match="exists"):
        _run(src, out, tasks)
    assert out.read_text() == "keep me"


def test_only_the_named_run_is_copied_and_failed_tasks_are_kept_as_they_were(stored, tmp_path):
    src, tasks, _, _ = stored
    out = tmp_path / "one.db"
    _run(src, out, tasks, "--only", "mechanical")
    conn = sqlite3.connect(out)
    assert {r for (r,) in conn.execute("SELECT run_id FROM eval_runs")} == {RUN}
    assert conn.execute("SELECT status, error FROM task_results WHERE model_name = 'm2'").fetchone() == (
        "failed",
        "truncated",
    )


def test_a_changed_criterion_is_reported(stored, tmp_path):
    src, tasks, _, _ = stored
    path = tasks / "planning" / "planning_rescore_01.yaml"
    data = yaml.safe_load(path.read_text())
    data["scoring"]["grounding"]["criteria"] = ["four workers", "nowhere"]
    path.write_text(yaml.safe_dump(data))
    out = tmp_path / "changed.db"
    _run(src, out, tasks, "--only", "mechanical")
    text, identical = rescore.compare(src, out, RUN)
    assert not identical
    assert "contains_check      0 / 1" in text
    assert "m1 / planning_rescore_01" in text


def test_mechanical_mode_never_calls_a_judge(stored, tmp_path, monkeypatch):
    src, tasks, _, _ = stored
    monkeypatch.setattr(rescore, "build_judge", lambda cfg: pytest.fail("judge built in mechanical mode"))
    assert _run(src, tmp_path / "m.db", tasks, "--only", "mechanical") == 0


def test_a_null_tool_result_reads_back_as_none(tmp_path):
    db_path = tmp_path / "n.db"
    conv = _conv(null_result=True)
    with ResultsDB(db_path) as db:
        db.create_run(RUN, ["m"])
        db.register_tasks(RUN, ["m"], [("t", "planning", "easy")])
        db.save_tool_calls(RUN, "m", "t", collect_tool_records(conv))
        db.save_turn_texts(RUN, "m", "t", collect_turn_records(conv))
    rebuilt = rescore.rebuild_conversation(sqlite3.connect(db_path), RUN, "m", "t", FINAL)
    assert rebuilt.turns[0].tool_responses == [
        {"name": "check_dependency", "arguments": {"pkg": "queue"}, "result": None}
    ]
    assert rebuilt.turns[0].parsed.tool_calls and not rebuilt.turns[1].parsed.tool_calls
    assert rebuilt.turns[0].parsed.text == PLAN.strip()


def test_report_is_written_next_to_the_output(stored, tmp_path):
    src, tasks, config, _ = stored
    out = tmp_path / "rep" / "mech.db"
    _run(src, out, tasks, "--only", "mechanical", "--report", "--config", str(config))
    report = out.parent / f"{RUN}.md"
    assert report.exists() and "planning_rescore_01" in report.read_text()


def test_a_judge_seed_reaches_the_judge_config_and_provenance(stored, tmp_path, monkeypatch):
    src, tasks, config, _ = stored
    seen = {}
    monkeypatch.setattr(rescore, "build_judge", lambda cfg: seen.update(cfg) or _routed()[0])
    out = tmp_path / "seeded.db"
    _run(src, out, tasks, "--only", "judge", "--config", str(config), "--judge-seed", "1")
    assert seen["seed"] == 1
    provenance = json.loads(sqlite3.connect(out).execute("SELECT provenance FROM eval_runs").fetchone()[0])
    assert provenance["rescore"]["judge_seed"] == 1


def test_no_judge_seed_leaves_the_config_without_one(stored, tmp_path, monkeypatch):
    src, tasks, config, _ = stored
    seen = {}
    monkeypatch.setattr(rescore, "build_judge", lambda cfg: seen.update(cfg) or _routed()[0])
    _run(src, tmp_path / "unseeded.db", tasks, "--only", "judge", "--config", str(config))
    assert "seed" not in seen


def test_the_configs_judge_seed_is_sent_and_recorded(stored, tmp_path, monkeypatch):
    """Without --judge-seed the config's judge.seed is sent, so provenance must say so, not None."""
    src, tasks, config, _ = stored
    seeded = tmp_path / "seeded_config.yaml"
    seeded.write_text(yaml.safe_dump({"judge": {**yaml.safe_load(config.read_text())["judge"], "seed": 1}}))
    seen = {}
    monkeypatch.setattr(rescore, "build_judge", lambda cfg: seen.update(cfg) or _routed()[0])
    out = tmp_path / "config_seed.db"
    _run(src, out, tasks, "--only", "judge", "--config", str(seeded))
    assert seen["seed"] == 1
    provenance = json.loads(sqlite3.connect(out).execute("SELECT provenance FROM eval_runs").fetchone()[0])
    assert provenance["rescore"]["judge_seed"] == 1


def test_a_mechanical_rescore_records_no_judge_seed(stored, tmp_path):
    """No judge is called, so no seed was used, whatever the config says."""
    src, tasks, config, _ = stored
    seeded = tmp_path / "seeded_config.yaml"
    seeded.write_text(yaml.safe_dump({"judge": {**yaml.safe_load(config.read_text())["judge"], "seed": 1}}))
    out = tmp_path / "mech_seed.db"
    _run(src, out, tasks, "--only", "mechanical", "--config", str(seeded))
    provenance = json.loads(sqlite3.connect(out).execute("SELECT provenance FROM eval_runs").fetchone()[0])
    assert provenance["rescore"]["judge_seed"] is None
