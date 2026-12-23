"""Re-score a stored run under the current code, into a separate database.

    python -m nite_eval.rescore --db SRC --run RUN --out results/rescore/LABEL.db
        [--only mechanical|judge] [--models M ...] [--tasks T ...]
        [--judge-samples 1|3] [--judge-temperature T] [--judge-seed N] [--reward-url URL] [--flow-url URL]
        [--tasks-dir DIR] [--report]

    python -m nite_eval.rescore compare A.db B.db RUN

The source is opened read-only (SQLite refuses every write) and only the one
run's rows are copied into OUT, which must not exist yet. Each completed task's
conversation is rebuilt from its stored tool calls, per-turn texts and final
answer, and scored again by `orchestrator.score_task`, the same function and
aggregation a run uses. The criteria not being re-scored are passed in as
`carried`, so their stored rows go through that aggregation unchanged.

Coding's `automated` rows are always carried: the hidden suites need the
container. Task YAMLs come from the commit in the run's provenance, not from
the working tree, so a later task edit is never applied to an old answer.

`compare` reports, per scoring method, how many criterion rows of a run are
identical between two databases, and which tasks' weighted scores differ.
"""

from __future__ import annotations

import argparse
import io
import json
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from nite_eval.conversation_runner import ConversationResult, TurnResult
from nite_eval.hermes_parser import ParsedResponse, ToolCall
from nite_eval.judge import build_judge
from nite_eval.orchestrator import save_scores, score_task
from nite_eval.provenance import harness_info
from nite_eval.results_db import ResultsDB
from nite_eval.scoring import ScoreResult
from nite_eval.task_loader import TaskDefinition, load_tasks

REPO = Path(__file__).resolve().parents[2]
TABLES = ("eval_runs", "task_results", "score_details", "tool_calls", "turn_texts")
MECHANICAL = frozenset(
    {
        "sequence_match",
        "subset_match",
        "contains_check",
        "tool_args_match",
        "tool_absence",
        "tool_ordering",
        "deterministic",
        "partial_match",
        "exact_match",
    }
)
JUDGED = frozenset({"judge_rubric", "checklist"})
SELECTED = {"mechanical": MECHANICAL, "judge": JUDGED, "all": MECHANICAL | JUDGED}
TOLERANCE = 1e-9
DESCRIPTION = "Re-score a stored run under the current code, into a separate database."


class NoJudge:
    """Stands in when no criterion needs a judge; any call is a bug in the selection."""

    def __getattr__(self, name: str):
        raise RuntimeError(f"a judge was needed ({name}) but this re-score runs without one")


def copy_run(src: Path, out: Path, run_id: str) -> sqlite3.Connection:
    """Create OUT with the current schema and copy the run's rows from SRC, read-only."""
    out.parent.mkdir(parents=True, exist_ok=True)
    ResultsDB(out).close()
    conn = sqlite3.connect(f"file:{out}", uri=True)
    conn.execute("ATTACH DATABASE ? AS src", (f"file:{src.resolve()}?mode=ro",))
    if not conn.execute("SELECT 1 FROM src.eval_runs WHERE run_id = ?", (run_id,)).fetchone():
        raise SystemExit(f"{run_id} is not in {src}")
    for table in TABLES:
        mine = [r[1] for r in conn.execute(f"PRAGMA main.table_info({table})")]
        theirs = {r[1] for r in conn.execute(f"PRAGMA src.table_info({table})")}
        cols = ", ".join(c for c in mine if c in theirs)
        conn.execute(f"INSERT INTO main.{table} ({cols}) SELECT {cols} FROM src.{table} WHERE run_id = ?", (run_id,))
    conn.commit()
    conn.execute("DETACH DATABASE src")
    return conn


def tasks_at_commit(commit: str, dest: Path) -> Path:
    """Extract tasks/ as it was at `commit` into dest, and return that tasks/ path."""
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", "--format=tar", commit, "tasks"], capture_output=True, check=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        tar.extractall(dest, filter="data")
    return dest / "tasks"


def rebuild_conversation(conn: sqlite3.Connection, run: str, model: str, task: str, final: str) -> ConversationResult:
    """The parts of a ConversationResult that scoring reads, from stored rows."""
    calls: dict[int, list[dict]] = {}
    for turn, name, args, result in conn.execute(
        "SELECT turn, tool_name, arguments, result FROM tool_calls "
        "WHERE run_id = ? AND model_name = ? AND task_id = ? ORDER BY turn, call_index",
        (run, model, task),
    ):
        # NULL is what an absent value was written as, so it reads back as None.
        calls.setdefault(turn, []).append(
            {
                "name": name,
                "arguments": json.loads(args) if args is not None else None,
                "result": json.loads(result) if result is not None else None,
            }
        )
    texts = {
        turn: (content or "", bool(made), bool(from_reasoning))
        for turn, content, made, from_reasoning in conn.execute(
            "SELECT turn, content, made_tool_call, from_reasoning FROM turn_texts "
            "WHERE run_id = ? AND model_name = ? AND task_id = ?",
            (run, model, task),
        )
    }
    turns = []
    for turn in sorted(set(calls) | set(texts)):
        responses = calls.get(turn, [])
        content, made, from_reasoning = texts.get(turn, ("", bool(responses), False))
        parsed_calls = [ToolCall(name=r["name"], arguments=r["arguments"] or {}, raw="") for r in responses]
        if made and not parsed_calls:
            parsed_calls = [ToolCall(name="", arguments={}, raw="")]
        turns.append(
            TurnResult(
                turn=turn,
                response=content,
                parsed=ParsedResponse(tool_calls=parsed_calls if made else [], text=content),
                tool_responses=responses,
                from_reasoning=from_reasoning,
            )
        )
    return ConversationResult(
        turns=turns,
        final_response=final,
        total_tool_calls=sum(len(r) for r in calls.values()),
        total_latency_ms=0.0,
        total_completion_tokens=0,
        total_prompt_tokens=0,
        total_predicted_ms=0.0,
        total_predicted_n=0,
        reached_max_turns=False,
    )


def stored_scores(conn: sqlite3.Connection, run: str, model: str, task: str) -> dict[str, ScoreResult]:
    return {
        dim: ScoreResult(
            dimension=dim,
            method=method,
            score=normalized or 0.0,
            weight=weight or 0.0,
            details=json.loads(details) if details else {},
        )
        for dim, method, normalized, weight, details in conn.execute(
            "SELECT dimension, method, normalized, weight, details_json FROM score_details "
            "WHERE run_id = ? AND model_name = ? AND task_id = ?",
            (run, model, task),
        )
    }


def rescore(args: argparse.Namespace) -> int:
    src, out = Path(args.db), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; the re-score writes only to a new file")
    selected = SELECTED[args.only]
    conn = copy_run(src, out, args.run)
    provenance = json.loads(conn.execute("SELECT provenance FROM eval_runs").fetchone()[0] or "{}")

    with tempfile.TemporaryDirectory() as tmp:
        if args.tasks_dir:
            tasks_dir, tasks_from = Path(args.tasks_dir), f"dir {args.tasks_dir}"
        else:
            commit = (provenance.get("harness") or {}).get("commit")
            if not commit:
                raise SystemExit(f"{args.run} records no harness commit; pass --tasks-dir")
            tasks_dir, tasks_from = tasks_at_commit(commit, Path(tmp)), f"commit {commit}"
        tasks: dict[str, TaskDefinition] = {t.id: t for t in load_tasks(tasks_dir)}

        judge: Any
        # The seed the judge actually sends: --judge-seed, else the config's
        # judge.seed (1 since scoring epoch 6), else none. Recording the flag
        # alone wrote None for a re-score that sent the config's seed.
        judge_seed: int | None = None
        if selected & JUDGED:
            cfg = yaml.safe_load(Path(args.config).read_text())
            judge_cfg = dict(cfg["judge"], temperature=args.judge_temperature)
            if args.judge_seed is not None:
                judge_cfg["seed"] = args.judge_seed
            if args.reward_url:
                judge_cfg["reward_anything_url"] = args.reward_url
            if args.flow_url:
                judge_cfg["flow_judge_url"] = args.flow_url
            judge_seed = judge_cfg.get("seed")
            judge = build_judge(judge_cfg)
            if not conn.execute("SELECT 1 FROM turn_texts LIMIT 1").fetchone():
                print(
                    f"WARNING: {args.run} stored no per-turn text (before scoring epoch 3); research, planning "
                    "and agentic judges will see the final answer only, not what that run's judges saw"
                )
        else:
            judge = NoJudge()

        rows = conn.execute(
            "SELECT model_name, task_id, final_response FROM task_results "
            "WHERE status = 'completed' ORDER BY model_name, task_id"
        ).fetchall()
        db = ResultsDB(out)
        done = Counter()
        for model, task_id, final in rows:
            if (args.models and model not in args.models) or (args.tasks and task_id not in args.tasks):
                continue
            task = tasks.get(task_id)
            stored = stored_scores(conn, args.run, model, task_id)
            if task is None or not stored:
                done["skipped"] += 1
                continue
            conv = rebuild_conversation(conn, args.run, model, task_id, final or "")
            carried = {dim: sr for dim, sr in stored.items() if sr.method not in selected}
            scores, weighted, unscored = score_task(
                task, conv, judge, judge_averaging=args.judge_samples == 3, carried=carried
            )
            save_scores(db, args.run, model, task_id, [sr for sr in scores if sr.dimension not in carried])
            conn.execute(
                "UPDATE task_results SET weighted_score = ?, unscored_weight = ? WHERE model_name = ? AND task_id = ?",
                (weighted, unscored, model, task_id),
            )
            conn.commit()
            done["rescored"] += 1
            print(f"  {model} / {task_id}: {weighted:.3f}", flush=True)

        provenance["rescore"] = {
            "source_db": str(src.resolve()),
            "run_id": args.run,
            "at": time.time(),
            "code": harness_info(REPO),
            "only": args.only,
            "tasks_from": tasks_from,
            "judge_samples": args.judge_samples,
            "judge_temperature": args.judge_temperature,
            "judge_seed": judge_seed,
            "reward_url": args.reward_url,
            "flow_url": args.flow_url,
        }
        conn.execute("UPDATE eval_runs SET provenance = ?", (json.dumps(provenance, default=str),))
        conn.commit()
        if args.report:
            write_report(conn, db, args, out, tasks, judged=bool(selected & JUDGED))
        db.close()
    conn.close()
    print(f"{args.run}: {done['rescored']} tasks re-scored, {done['skipped']} skipped -> {out}")
    print(compare(src, out, args.run)[0])
    return 0


def write_report(
    conn: sqlite3.Connection,
    db: ResultsDB,
    args: argparse.Namespace,
    out: Path,
    tasks: dict[str, TaskDefinition],
    judged: bool,
) -> None:
    """The usual report, built with the settings the run itself recorded, as the orchestrator builds it."""
    from nite_eval.report import save_report
    from nite_eval.run_health import HealthThresholds

    snapshot = conn.execute("SELECT config_snapshot FROM eval_runs").fetchone()[0]
    cfg = json.loads(snapshot) if snapshot else yaml.safe_load(Path(args.config).read_text())
    scoring = cfg.get("scoring", {})
    averaged = cfg.get("evaluation", {}).get("judge_averaging", True)
    path = save_report(
        db,
        args.run,
        out.parent,
        scoring.get("dimension_weights"),
        mdd=float(scoring.get("min_detectable_difference", 0.05)),
        dimension_mdd={str(k): float(v) for k, v in (scoring.get("dimension_min_detectable_difference") or {}).items()},
        judge_samples=args.judge_samples if judged else (3 if averaged else 1),
        health_thresholds=HealthThresholds.from_config(cfg),
        canaries={t.id: t.canaries for t in tasks.values() if t.canaries},
        composite_excluded={t.id for t in tasks.values() if not t.in_composite},
    )
    print(f"report: {path}")


def compare(a: Path, b: Path, run: str) -> tuple[str, bool]:
    """Per method, how many criterion rows are identical in A and B; and every task whose score moved."""
    conn = sqlite3.connect(f"file:{a.resolve()}?mode=ro", uri=True)
    conn.execute("ATTACH DATABASE ? AS b", (f"file:{b.resolve()}?mode=ro",))
    same, total, lines = Counter(), Counter(), []
    for model, task, dim, method, na, nb, wa, wb, ra, rb, xa, xb, da, db_ in conn.execute(
        "SELECT a.model_name, a.task_id, a.dimension, a.method, a.normalized, b.normalized, a.weight, b.weight, "
        "a.reasoning, b.reasoning, a.raw_score, b.raw_score, a.details_json, b.details_json "
        "FROM main.score_details a "
        "JOIN b.score_details b USING (run_id, model_name, task_id, dimension) WHERE a.run_id = ? "
        "ORDER BY 1, 2, 3",
        (run,),
    ):
        total[method] += 1
        if (na, wa, ra, xa, da) == (nb, wb, rb, xb, db_):
            same[method] += 1
        elif method not in JUDGED:
            lines.append(f"    {method} differs: {model} / {task} / {dim}: {na} w{wa} -> {nb} w{wb}")
    moved = conn.execute(
        "SELECT a.model_name, a.task_id, a.weighted_score, b.weighted_score, a.unscored_weight, b.unscored_weight "
        "FROM main.task_results a JOIN b.task_results b USING (run_id, model_name, task_id) "
        "WHERE a.run_id = ? AND (abs(coalesce(a.weighted_score, 0) - coalesce(b.weighted_score, 0)) > ? "
        "OR abs(coalesce(a.unscored_weight, 0) - coalesce(b.unscored_weight, 0)) > ?) ORDER BY 1, 2",
        (run, TOLERANCE, TOLERANCE),
    ).fetchall()
    tasks = conn.execute("SELECT count(*) FROM main.task_results WHERE run_id = ?", (run,)).fetchone()[0]
    conn.close()
    out = [f"compare {a} vs {b}, {run}: criterion rows identical, by method"]
    out += [f"  {m:16} {same[m]:4} / {total[m]}" for m in sorted(total)]
    out += lines
    out.append(
        f"  tasks whose weighted_score or unscored_weight moved by more than {TOLERANCE}: {len(moved)} of {tasks}"
    )
    out += [f"    {m} / {t}: {wa} -> {wb} (unscored {ua} -> {ub})" for m, t, wa, wb, ua, ub in moved]
    return "\n".join(out), not moved and same == total


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["compare"]:
        p = argparse.ArgumentParser(prog="python -m nite_eval.rescore compare")
        p.add_argument("a")
        p.add_argument("b")
        p.add_argument("run")
        c = p.parse_args(argv[1:])
        text, identical = compare(Path(c.a), Path(c.b), c.run)
        print(text)
        return 0 if identical else 1

    p = argparse.ArgumentParser(prog="python -m nite_eval.rescore", description=DESCRIPTION)
    p.add_argument("--db", required=True, help="source results DB, opened read-only")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True, help="new DB to write; must not exist")
    p.add_argument("--only", choices=["mechanical", "judge", "all"], default="all")
    p.add_argument("--models", nargs="*")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--judge-samples", type=int, choices=[1, 3], default=3)
    p.add_argument("--judge-temperature", type=float, default=0.1)
    p.add_argument(
        "--judge-seed",
        type=int,
        help="base seed for judge requests (default: judge.seed from --config; none sent if it has none)",
    )
    p.add_argument("--reward-url")
    p.add_argument("--flow-url")
    p.add_argument("--config", default="config/eval_config.yaml", help="judge settings (judged rows only)")
    p.add_argument("--tasks-dir", help="load tasks from here instead of the run's recorded commit")
    p.add_argument("--report", action="store_true", help="write the usual report next to OUT")
    return rescore(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
