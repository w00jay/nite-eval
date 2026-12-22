"""Cut-over 1, change 7: Flow-Judge retired, every local rubric criterion to RewardAnything.

Flow-Judge judged one task, agentic_wine_medium_01's reasoning_quality and
practical_output (16 of 435 judged rows on the 12-19 night). Change 4 needs the
memory it held on the 3060.
"""

import sqlite3
from pathlib import Path

import yaml

from nite_eval.judge import FLOW_JUDGE_DIMENSIONS, build_judge
from nite_eval.orchestrator import save_scores
from nite_eval.results_db import ResultsDB
from nite_eval.scoring import ScoreResult
from nite_eval.task_loader import load_tasks

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_JUDGE = yaml.safe_load((ROOT / "config" / "eval_config.yaml").read_text())["judge"]
REWARD_URL = SHIPPED_JUDGE["reward_anything_url"]
RETIRED = ("reasoning_quality", "practical_output")


def test_no_dimension_routes_to_flow_judge():
    assert len(FLOW_JUDGE_DIMENSIONS) == 0


def test_the_two_retired_criteria_go_to_reward_anything():
    routed = build_judge(SHIPPED_JUDGE)
    for dim in RETIRED:
        judge = routed._select(dim)
        assert judge.model == "reward-anything", dim
        assert judge.base_url == REWARD_URL, dim
    routed.close()


def test_every_rubric_criterion_in_the_suite_goes_to_reward_anything():
    routed = build_judge(SHIPPED_JUDGE)
    dims = {d for task in load_tasks(ROOT / "tasks") for d in task.judge_dimensions}
    assert set(RETIRED) <= dims  # agentic_wine_medium_01 still declares both
    assert {routed._select(d).model for d in dims} == {"reward-anything"}
    routed.close()


def test_no_flow_judge_client_is_built():
    routed = build_judge(SHIPPED_JUDGE)
    assert routed._flow is None
    routed.close()


def test_stored_rows_name_reward_anything(tmp_path):
    scores = [ScoreResult(d, "judge_rubric", 0.75, 0.3, {"reasoning": "r", "confidence": "high"}) for d in RETIRED]
    db_path = tmp_path / "r.db"
    with ResultsDB(db_path) as db:
        db.create_run("run-x", ["m"], provenance={})
        db.register_tasks("run-x", ["m"], [("agentic_wine_medium_01", "agentic", "medium")])
        save_scores(db, "run-x", "m", "agentic_wine_medium_01", scores)
    rows = sqlite3.connect(db_path).execute("SELECT dimension, judge_model FROM score_details").fetchall()
    assert sorted(rows) == [("practical_output", "reward-anything"), ("reasoning_quality", "reward-anything")]
