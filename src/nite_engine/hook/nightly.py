"""The nightly: decide what tonight needs, print the plan, run it through the intake's steps, leave one record.

    python -m nite_engine.hook.nightly --home HOME --nights DIR --gpu-uuid UUID
        [--nightly config/nightly.yaml] [--config config/eval_config.yaml] [--swap-config PATH] [--swap-bin PATH]
        [--dry-run | --adopt-stack]

Nothing starts this command: it has no timer and no unit. It does not run the legacy judged tasks and is apart
from `scripts/run_nightly.sh`, which it neither calls nor changes.

What a night is, decided from the home (the baseline), the nightly config and the stack, in this order:

- a full pass, when the stack changed: a part of its fingerprint (`hook/nightly_stack.py`) differs from the one
  stored in `DIR/stack.json`, or none is stored. Every model in the nightly config runs every kept item.
- what is missing, when a model lacks a kept item: the home has no result of it for that model at the item hash
  this tree builds (a new model lacks them all; a changed item is lacked by every model). Those items alone run,
  for those models alone. An item an earlier night ran on tonight's stack, which waits in that night's folder to be
  entered in the home, is not run again; one run on another stack (a model's settings are a part of it) is.
- the anchor, otherwise: the config's few items on its one model.

Each model's items are one job, carried out by the intake's own steps (`hook/intake.py`): the config checks, the
card's lock, one measured load, the launches, the release, the export, the regression check against the home,
and the page. A job of every kept item is an intake, smoke step and all; a job of some items has no smoke step.
Each job has its own folder `DIR/<night>/<model>/` with the intake's record, and holds the card for no longer
than `card_minutes`. A job the night has no room left for (`night_minutes`, by the home's stored times) is not
started, and none is started after a card that was not released. A job that stops otherwise, a flip included,
does not stop the jobs after it.

`DIR/<night>/night.json` is the night's one record: the case and why, the home and its sha256, the stack, and a
row a job with its verdict, its regression line, the items it ran, each item's verdict, the minutes it held the
card and the loads llama-swap's log shows. It is rewritten after every job. The night's name and `started` are
one reading of the clock, and a line is printed with them before anything is read. The home
is never changed: entering a night's results in it is a decision, not a step. After a full pass in which every
job ran its items, the stack is stored, flips or no flips, so that the next night is not a full pass again.

`--dry-run` prints the case, each job with its minutes and its commands, and the total; it runs nothing, takes
no lock and writes nothing. `--adopt-stack` stores the stack as it is now and runs nothing: it says that the
home's results were made on this stack. Items waiting from nights on another stack then wait no more: they run again.

The last line printed is the night's verdict and its counts (`tally`): jobs completed of those planned, items run,
passed and without a verdict, flips and verdicts lost, and the minutes on the card.

Exit code: 0 when every job completed, 1 when one stopped or was not started, 2 when the configs or the home
could not be used. A job stops at its regression check on a flip or on a verdict the baseline had and it lost.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import time
from pathlib import Path

import yaml

from nite_engine import regress, store
from nite_engine.families import registered
from nite_engine.hook import intake, nightly_stack
from nite_engine.hook.intake_host import Host
from nite_engine.hook.intake_record import now

STEPS = "config, card, fit, the launches, release, export, regress, report"
LEAST = 5  # minutes: with this or less left no job is started, as a load alone would use them up


class NightlyError(RuntimeError):
    pass


def kept_items() -> dict[str, tuple[str, str, str]]:
    """Plain item id -> its family, its case and the item hash this tree builds."""
    built = [(f.name, c, f.build(c)) for f in registered() for c in f.cases]
    return {b.item_id: (name, case, store.case_hashes(b)[0]) for name, case, b in built}


def load_config(path: str, kept: dict) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) or {}
    names = {f"{family}.{case}": item for item, (family, case, _) in kept.items()}
    anchor, models = cfg.get("anchor") or {}, cfg.get("models") or {}
    items, problems = anchor.get("items") or [], []
    if anchor.get("model") not in models:
        problems.append(f"the anchor model {anchor.get('model')!r} is not under models")
    if unknown := [x for x in items if x not in names] or ([] if items else ["(none)"]):
        problems.append(f"anchor.items must name kept items as family.case, not {', '.join(map(str, unknown))}")
    if bad := [m for m, p in models.items() if p not in ("native", "text")]:
        problems.append(f"a model's path is native or text: {', '.join(bad)}")
    if not (cfg.get("stack") or {}).get("runner"):
        problems.append("stack.runner names no file")
    if problems:
        raise NightlyError(f"{path}: " + "; ".join(problems))
    return {
        "anchor": anchor["model"],
        "items": [names[x] for x in items],
        "models": dict(models),
        "runner": list(cfg["stack"]["runner"]),
        "card_minutes": float(cfg.get("card_minutes", 180)),
        "night_minutes": float(cfg.get("night_minutes", 480)),
    }


def read_home(path: str) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], float]]:
    """(model, item) -> the item hash the home holds it at, and -> the seconds it stores for it. Read-only."""
    conn = store.open_readonly(path)
    try:
        have = {k: v["hash"] for k, v in regress.items(conn, "the home database").items()}
        took = conn.execute(
            "SELECT model_name, task_id, total_latency_ms FROM task_results WHERE total_latency_ms IS NOT NULL"
        ).fetchall()
    finally:
        conn.close()
    return have, {(r[0], r[1]): r[2] / 1000 for r in took}


def awaiting(nights: Path, stack: dict[str, str]) -> dict[tuple[str, str], str]:
    """(model, item) -> the item hash an earlier night ran it at, from the records of the nights on this stack."""
    out: dict[tuple[str, str], str] = {}
    for rec in sorted(nights.glob("*/night.json")):
        night = json.loads(rec.read_text())
        for job in night.get("jobs", []) if night.get("stack") == stack else []:
            out.update({(job["model"], item): h for item, h in (job.get("ran") or {}).items()})
    return out


def decide(cfg: dict, kept: dict, have: dict, waiting: dict, changed: list[str] | None) -> dict:
    """Tonight's case, why, and its jobs. `changed` is the stack's parts that differ; None when none is stored."""
    everything = sorted(kept)
    if changed is None or changed:
        why = "the stack changed: " + ", ".join(changed) if changed else "no stack is stored for the home's results"
        jobs = [{"model": m, "path": p, "kind": "full pass", "items": everything} for m, p in cfg["models"].items()]
        return {"case": "full pass", "why": why, "jobs": jobs, "waits": 0}
    jobs, waits = [], 0
    for model, path in cfg["models"].items():
        lacks = [i for i in everything if have.get((model, i)) != kept[i][2]]
        run = [i for i in lacks if waiting.get((model, i)) != kept[i][2]]
        waits += len(lacks) - len(run)
        if run:
            kind = "missing items" if any(k[0] == model for k in have) else "new model"
            jobs.append({"model": model, "path": path, "kind": kind, "items": run})
    if jobs:
        n = sum(len(j["items"]) for j in jobs)
        why = f"the home lacks {_n(n, 'item')} at this tree's item hash, of {_n(len(jobs), 'model')}"
        return {"case": "missing", "why": why, "jobs": jobs, "waits": waits}
    anchor = {"model": cfg["anchor"], "path": cfg["models"][cfg["anchor"]], "kind": "anchor", "items": cfg["items"]}
    return {
        "case": "anchor",
        "why": "the stack is as stored and no model lacks an item",
        "jobs": [anchor],
        "waits": waits,
    }


def job_plan(a: argparse.Namespace, job: dict, kept: dict, out: Path, card_minutes: float) -> dict:
    """The intake's plan for one job: every step and command, in the job's own folder."""
    only: dict[str, list[str]] | None = None
    if len(job["items"]) < len(kept):
        only = {}
        for item in job["items"]:
            only.setdefault(kept[item][0], []).append(kept[item][1])
    ns = argparse.Namespace(
        model=job["model"], path=job["path"], out=str(out / job["model"]), config=a.config, swap_config=a.swap_config,
        swap_bin=a.swap_bin, gpu_uuid=a.gpu_uuid, home=a.home, lock_wait=a.lock_wait, card_minutes=card_minutes,
        accept_no_fit_check=False, launch_timeout=a.launch_timeout, legacy_dir=None, legacy_db=None,
    )  # fmt: skip
    return intake.plan_of(ns, only)


def minutes(job: dict, secs: dict) -> float | None:
    """The minutes the home stores for the job's items; None when it stores none of them."""
    took = [secs[(job["model"], i)] for i in job["items"] if (job["model"], i) in secs]
    return sum(took) / 60 if took else None


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'s' * (count != 1)}"


def _head(k: int, plan: dict, job: dict, secs: dict) -> str:
    took = minutes(job, secs)
    time_ = f"about {_n(round(took), 'minute')} of items" if took is not None else "no stored times"
    what = f"{job['model']} ({job['path']}), {job['kind']}, {_n(len(job['items']), 'item')}"
    return f"job {k} of {len(plan['jobs'])}: {what}, {time_}, plus one load"


def describe(a: argparse.Namespace, cfg: dict, plan: dict, kept: dict, secs: dict, out: Path, parts: list[str]) -> str:
    lines = [
        f"DRY RUN: the night {out.name}; nothing below is run, locked or written",
        "stack: " + "; ".join(parts),
        f"case: {plan['case']}: {plan['why']}",
    ]
    if plan["waits"]:
        lines.append(
            f"{_n(plan['waits'], 'item')} run on an earlier night await{'s' * (plan['waits'] == 1)} entry into the home"
        )
    for k, job in enumerate(plan["jobs"], 1):
        jp = job_plan(a, job, kept, out, cfg["card_minutes"])
        problems = intake.config_problems(jp)
        lines.append(_head(k, plan, job, secs))
        lines.append("    config: " + ("WOULD STOP HERE: " + "; ".join(problems) if problems else "passed"))
        lines += ["    " + shlex.join(argv) for argv in (*jp["smoke"], *jp["families"])]
    known = [m for m in (minutes(j, secs) for j in plan["jobs"]) if m is not None]
    lines += [
        f"total: about {_n(round(sum(known)), 'minute')} of items in {_n(len(plan['jobs']), 'job')}"
        + (f", {len(plan['jobs']) - len(known)} of them with no stored times" if len(known) < len(plan["jobs"]) else "")
        + f", plus a load a job; caps in minutes: {cfg['card_minutes']:g} a job on the card, "
        f"{cfg['night_minutes']:g} the night",
        f"each job goes through the intake's steps: {STEPS}",
        f"bar at regress: no flip and no verdict lost against {a.home}",
        f"record: {out / 'night.json'}",
    ]
    return "\n".join(lines)


def carry_out(a: argparse.Namespace, cfg: dict, plan: dict, kept: dict, secs: dict, out: Path, record: dict,
              runner: Host | None) -> None:  # fmt: skip
    """Run the jobs in order, each through the intake, and write the record after each."""

    def save() -> None:
        (out / "night.json").write_text(json.dumps(record, indent=1) + "\n")

    save()
    start, halted = time.monotonic(), None
    for k, job in enumerate(plan["jobs"], 1):
        left, took = cfg["night_minutes"] - (time.monotonic() - start) / 60, minutes(job, secs) or 0
        row: dict = {
            "model": job["model"],
            "kind": job["kind"],
            "items": len(job["items"]),
            "out": f"{out.name}/{job['model']}",
        }
        print(f"{now()} {_head(k, plan, job, secs)}", flush=True)
        if halted:
            row["verdict"] = f"not started: {halted}"
        elif left <= max(took, LEAST):
            room = f"{max(left, 0):.0f} of the night's {cfg['night_minutes']:g} minutes are left"
            why = f"its items take about {took:.0f}" if took > LEAST else f"no job is started with {LEAST} or less"
            row["verdict"] = f"not started: {room} and {why}"
        else:
            stopped, verdict = intake.carry_out(
                job_plan(a, job, kept, out, round(min(cfg["card_minutes"], left), 2)), runner or Host()
            )
            inner = json.loads((out / job["model"] / "intake.json").read_text())
            card = inner.get("card") or {}
            row |= {"verdict": verdict, "stopped": stopped, "regression": inner.get("regression"),
                    "card_minutes": card.get("held_minutes"), "loads": card.get("loads"),
                    "results": inner.get("results")}  # fmt: skip
            if any(s["name"] == "export" and s["status"] == intake.PASSED for s in inner["steps"]):
                row["ran"] = {item: kept[item][2] for item in job["items"]}
            if stopped == "release":
                halted = f"the card was not released after {job['model']}"
        record["jobs"].append(row)
        save()
        print(f"{now()} {job['model']}: {row['verdict']}", flush=True)
    done = sum(j["verdict"] == "completed" for j in record["jobs"])
    record["verdict"] = (
        "completed"
        if done == len(record["jobs"])
        else f"stopped: {len(record['jobs']) - done} of {len(record['jobs'])} jobs did not complete"
    )
    record["finished"] = now()
    save()


def tally(jobs: list[dict]) -> str:
    """The night in counts, from the record's rows: flips and lost verdicts as the regression lines count them."""
    words = [w for j in jobs for w in (j.get("results") or {}).values()]
    lines = [j["regression"] for j in jobs if j.get("regression")]
    flips, gone = (
        sum(int(n) for x in lines for n in re.findall(rf"(\d+) {w}\b", x)) for w in ("flips", "verdicts lost")
    )
    bare = f" ({_n(len(jobs) - len(lines), 'job')} with no regression line)" if len(lines) < len(jobs) else ""
    return (
        f"{sum(j['verdict'] == 'completed' for j in jobs)} of {len(jobs)} jobs completed; {len(words)} items run, "
        f"{words.count('pass')} passed, {sum(w not in ('pass', 'fail') for w in words)} without a verdict; "
        f"{flips} flips, {gone} verdicts lost{bare}; {sum(j.get('card_minutes') or 0 for j in jobs):.1f} card minutes"
    )


def main(argv: list[str] | None = None, runner: Host | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Decide what tonight needs, run it through the intake's steps, leave a record."
    )
    p.add_argument("--home", required=True, help="the home database: the baseline, never changed")
    p.add_argument("--nights", required=True, help="the folder of nights; tonight's is a new folder in it")
    p.add_argument("--nightly", default="config/nightly.yaml", help="the anchor, its items, the models, the stack")
    p.add_argument("--gpu-uuid", default=os.environ.get("TARGET_GPU_UUID"), help="the card; default TARGET_GPU_UUID")
    p.add_argument("--config", default="config/eval_config.yaml")
    p.add_argument("--swap-config", help="default: the config's target.llama_swap_config")
    p.add_argument("--swap-bin", default=os.environ.get("LLAMA_SWAP_BIN"), help="default: LLAMA_SWAP_BIN")
    p.add_argument("--launch-timeout", type=float, default=7200.0, help="seconds one command may take")
    p.add_argument("--lock-wait", type=float, default=0.0, help="seconds to wait for the card's lock, a job")
    p.add_argument("--dry-run", action="store_true", help="print the plan; run and write nothing")
    p.add_argument("--adopt-stack", action="store_true", help="store the stack as it is now; run nothing")
    a = p.parse_args(argv)
    started, nights = now(), Path(a.nights).resolve()
    out = nights / "".join(ch for ch in started[:19] if ch.isdigit() or ch == "T")
    print(f"{started} {out.name}: reading the configs, the home and the stack", flush=True)
    kept = kept_items()
    try:
        cfg = load_config(a.nightly, kept)
        have, secs = read_home(a.home)
        base = job_plan(a, {"model": cfg["anchor"], "path": "native", "items": list(kept)}, kept, out, 0)
        stack = nightly_stack.fingerprint(
            cfg["runner"],
            Path.cwd(),
            Path(base["swap_config"]),
            base["swap"][0],
            Path(base["config"]),
            list(cfg["models"]),
        )
    except (NightlyError, store.StoreError, regress.RegressError, OSError, ValueError, yaml.YAMLError) as e:
        print(e, file=sys.stderr)
        return 2
    stored = nights / "stack.json"
    if a.adopt_stack:
        nights.mkdir(parents=True, exist_ok=True)
        stored.write_text(json.dumps({"parts": stack, "at": now(), "by": "adopted"}, indent=1) + "\n")
        print(f"stack stored in {stored}: " + "; ".join(f"{k} {v}" for k, v in stack.items()))
        return 0
    was = json.loads(stored.read_text())["parts"] if stored.is_file() else None
    changed = None if was is None else nightly_stack.changed(stack, was)
    plan = decide(cfg, kept, have, awaiting(nights, stack), changed)
    if a.dry_run:
        parts = [
            f"{k} {'not stored' if was is None else 'changed' if k in (changed or []) else 'as stored'}" for k in stack
        ]
        print(describe(a, cfg, plan, kept, secs, out, parts))
        return 0
    if out.exists():
        print(f"{out} already exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    print(f"{now()} the night {out.name}: {plan['case']}: {plan['why']}", flush=True)
    home = Path(a.home).resolve()
    record = {"night": out.name, "started": started, "case": plan["case"], "why": plan["why"],
              "home": {"path": str(home), "sha256": hashlib.sha256(home.read_bytes()).hexdigest()},
              "stack": stack, "stack_changed": changed, "verdict": "running", "jobs": []}  # fmt: skip
    carry_out(a, cfg, plan, kept, secs, out, record, runner)
    if plan["case"] == "full pass" and all("ran" in j for j in record["jobs"]):
        stored.write_text(json.dumps({"parts": stack, "at": now(), "by": out.name}, indent=1) + "\n")
    print(f"{now()} the night {out.name}: {record['verdict']}; {tally(record['jobs'])}; "
          f"record {out / 'night.json'}", flush=True)  # fmt: skip
    return 0 if record["verdict"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
