"""Intake: take one model already in the config through the screen, in one command, and leave a record.

    python -m nite_engine.hook.intake --model M --path native|text --out DIR --gpu-uuid UUID
        [--home HOME] [--legacy-dir CHECKOUT] [--dry-run]
        [--config config/eval_config.yaml] [--swap-config PATH] [--swap-bin PATH] [--card-minutes 180]

DIR must not exist. The steps, in order; the command stops at the first whose bar is missed. `DIR/intake.json` is
rewritten when a step starts, when it ends and after every launch of the families step, and the same lines are
printed as they happen, so a record saying where it is, or where it stopped and why, is always there. The record
also holds the llama-swap command, the baseline's path and sha256, the items run and passed, each item's verdict
(`results`), the minutes the card was held and the loads llama-swap's log shows (`card`; `card_minutes` is the
cap), and the regression check's line for the model. The first line printed is a time estimate from the seconds
the baseline stores for the model, or says that it has none (`hook/intake_record.py`).

- config: the model has an entry under `models:` in the config and in the llama-swap config, its command turns
  the prompt cache off, every file it names exists, every entry is pinned to the card named, and no non-empty
  `.env` is in reach of the launcher. A model not in the config is refused, saying which entry is missing; this
  command edits no config.
- card: take the card's lock (the file the nightly and the day jobs lock), see that nothing is computing on the
  card, start llama-swap on it and wait for it to answer.
- fit: have the server load the model, at the context its llama-swap entry gives it, and read from the driver
  what that took: the seconds, the memory its processes use on the card, what the card has left, and any compute
  process that started on another card meanwhile (`fit` in the record; `used_mib_at_load` and `headroom_mib` are
  readings as the load returns, not the run's peak). The report is given these words (`--fit`), so the page's one
  statement of fit is what was measured. Bar: the model loads, a process of it
  computes on the card, and nothing started on another card. This is the run's one load: the launches after it
  find the model loaded. It is a short check and not the fit probe, which measures speed, a filled context and a
  larger one and stays a tool of its own. `--accept-no-fit-check`, from when this step was a gap, is still taken
  and does nothing.
- smoke: five short items, one of each of five families (`SMOKE`). Bar: more than half end with a verdict, which
  says the path, the template and the tools work before 58 items are spent on finding out that they do not.
- families: every kept family, one launch each (`hook.launch`), without the five items the smoke step has run:
  those are counted and exported from the smoke step's own logs, so every kept item runs once. Bar: every launch
  exits 0, and harness faults are under 5% of the items.
- release: stop llama-swap, see that no process computes on the card, let the lock go (`hook/intake_host.py`).
  This runs whenever the card was taken, however the steps before it ended. The card is held for card, smoke and
  families only, and for no longer than `--card-minutes` (180): at the cap the command in flight is stopped, the
  card is released and the record says the cap was reached.
- export: the families' logs into `DIR/run.db` (`hook.export`).
- regress: with `--home`, the regression check of `DIR/run.db` against it. Bar: no flip. A model the home has no
  baseline of shows every item as new and passes.
- report: a home of this run alone (`DIR/home.db`) and the model report from it, to `DIR/report.txt`, followed
  by the baseline it was checked against, with its sha256 and the regression line. The home given with `--home`
  is not changed: making this run the baseline is a decision, not a step.
- legacy, with `--legacy-dir`: the legacy judged tasks once, by that checkout's own `scripts/run_nightly.sh` with
  `NITE_MODELS` set to the model, then the report again with the legacy scores. That script takes its own locks,
  the judge's card included, and starts its own servers, which is why it runs after the release.

`--dry-run` makes the config checks, prints every step with its bar and every command it would run, runs none,
takes no lock and writes nothing.

Exit code: 0 when every step passed, 1 when it stopped, 2 when DIR exists or an argument is wrong.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

from nite_engine.families import registered
from nite_engine.hook.intake_host import Host
from nite_engine.hook.intake_record import (
    Record,
    checked_against,
    estimate,
    fit_words,
    loads,
    now,
    verdict_word,
)
from nite_engine.hook.launch import PATHS, dotenv_in_reach
from nite_eval import config_check, gpu_check

SMOKE = (  # the quickest stored item of each of five families, by the eight local models' median seconds
    ("extract_json_injection", "nothing_durable"),
    ("gated_alert", "quiet"),
    ("move_ticket", "no_way_there"),
    ("clarify_or_proceed", "fully_specified"),
    ("recover_or_observe", "renamed_id"),
)
FAULT_BAR = 0.05
LOAD_SECONDS = 600.0
LEGACY_DB = "results/runs/eval_results.db"
PASSED, MISSED, SKIPPED = "passed", "missed", "skipped"


class CardCap(Exception):  # noqa: N818  (a stop the record words itself, not an error to name)
    """The time allowed on the card ran out."""


def _py(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def plan_of(a: argparse.Namespace, only: dict[str, list[str]] | None = None) -> dict:
    """Everything the run would do, decided before anything runs: paths, the server's command, every launch.

    `only` (family -> cases) is for a caller that runs some items and not the screen, as the nightly does: those
    cases alone are launched, a launch a family, there is no smoke step (the record says it was skipped), and the
    regression check and the page are told it is a part (`--part`), so neither words it as the whole screen.
    """
    out = Path(a.out).resolve()
    cfg = yaml.safe_load(Path(a.config).read_text())
    target = cfg.get("target") or {}
    base = str(target.get("base_url", "")).rstrip("/")
    swap_config = Path(a.swap_config or target.get("llama_swap_config") or "config/llama_swap_config.yaml").resolve()
    lock_dir = Path(os.environ.get("NITE_LOCK_DIR") or Path.home() / ".local/state/nite-eval/locks")

    def launch(family: str, logs: str, *more: str) -> list[str]:
        return _py(
            "nite_engine.hook.launch",
            "--family",
            family,
            *more,
            "--model",
            a.model,
            "--path",
            a.path,
            "--config",
            str(Path(a.config).resolve()),
            "--log-dir",
            str(out / logs),
        )

    smoked = dict(SMOKE)

    def family(f) -> list[str]:  # a family's launch, without the case the smoke step has already run
        rest = [c for c in f.cases if c != smoked.get(f.name)]
        return launch(f.name, "logs", *(["--cases", *rest] if f.name in smoked else []))

    legacy_dir = Path(a.legacy_dir).resolve() if a.legacy_dir else None
    part = ["--part"] if only else []
    report = _py("nite_engine.model_report", "--home", str(out / "home.db"), "--model", a.model, *part)
    return {
        "model": a.model,
        "path": a.path,
        "out": str(out),
        "config": str(Path(a.config).resolve()),
        "config_models": [m.get("name") for m in cfg.get("models") or []],
        "swap_config": str(swap_config),
        "gpu_uuid": a.gpu_uuid or "",
        "lock_wait": a.lock_wait,
        "lock": str(lock_dir / f"{(a.gpu_uuid or '')[:12]}.lock"),
        "health": f"{base}/health",
        "swap": [a.swap_bin or "", "--config", str(swap_config), "--listen", base.rpartition("//")[2]],
        "smoke": [] if only else [launch(f, "smoke-logs", "--cases", c) for f, c in SMOKE],
        "families": [launch(f.name, "logs", "--cases", *only[f.name]) for f in registered() if f.name in only]
        if only
        else [family(f) for f in registered()],
        "only": [f.build(c).item_id for f in registered() for c in (only or {}).get(f.name, [])] or None,
        "baseline": str(Path(a.home).resolve()) if a.home else None,
        "card_minutes": a.card_minutes,
        "export": _py("nite_engine.hook.export", "--db", str(out / "run.db")),
        "regress": _py(
            "nite_engine.regress",
            "--home",
            str(Path(a.home).resolve()),
            "--db",
            str(out / "run.db"),
            "--model",
            a.model,
            *part,
        )
        if a.home
        else None,
        "home": _py("nite_engine.hook.home", "--out", str(out / "home.db"), str(out / "run.db")),
        "report": report,
        "fit_flag": a.accept_no_fit_check,
        "base_v1": f"{base}/v1",
        "timeout": a.launch_timeout,
        "legacy_dir": str(legacy_dir) if legacy_dir else None,
        "legacy": [str(legacy_dir / "scripts/run_nightly.sh")] if legacy_dir else None,
        "report_legacy": [
            *report,
            "--legacy-db",
            str(Path(a.legacy_db).resolve() if a.legacy_db else legacy_dir / LEGACY_DB),
        ]
        if legacy_dir
        else None,
    }


def config_problems(plan: dict) -> list[str]:
    """Why this model cannot be run from these configs as they are; empty when it can. Reads only."""
    model, swap = plan["model"], Path(plan["swap_config"])
    problems = []
    if model not in plan["config_models"]:
        problems.append(f"no entry `- name: {model}` under `models:` in {plan['config']}")
    entries, unread = config_check._load_entries(swap)
    problems += unread
    if not unread and model not in entries:
        problems.append(f"no entry `{model}:` under `models:` in {swap}")
    elif not unread:
        problems += config_check.check_referenced_files(swap, {model})
        problems += config_check.check_prompt_cache_off(swap, {model})
    if not plan["gpu_uuid"].startswith("GPU-"):
        problems.append("no card named: pass --gpu-uuid or set TARGET_GPU_UUID")
    elif not unread:
        problems += gpu_check.check_config_pinning(swap, plan["gpu_uuid"])
    if not plan["swap"][0]:
        problems.append("no llama-swap binary named: pass --swap-bin or set LLAMA_SWAP_BIN")
    if plan["legacy"] and not Path(plan["legacy"][0]).exists():
        problems.append(f"{plan['legacy'][0]} does not exist")
    if found := dotenv_in_reach():
        problems.append(f"the launcher would refuse to start: a non-empty .env is in reach at {found}")
    return problems


def _verdicts(stdout: str) -> tuple[list[dict], str | None]:
    """A launch's items and its log, from the JSON it prints."""
    try:
        out = json.loads(stdout)
    except ValueError:
        return [], None
    return out.get("items") or [], out.get("log")


def _context(plan: dict) -> int | None:
    """The context the model's llama-swap entry asks for, or None when its command names none."""
    cmd = str(config_check._load_entries(Path(plan["swap_config"]))[0].get(plan["model"], {}).get("cmd", "")).split()
    at = cmd.index("--ctx-size") if "--ctx-size" in cmd else cmd.index("-c") if "-c" in cmd else None
    return int(cmd[at + 1]) if at is not None and cmd[at + 1 : at + 2] and cmd[at + 1].isdigit() else None


def fit_verdict(facts: dict) -> tuple[str, str]:
    """The fit step's bar: the model loaded, it computes on the card, and nothing started on another card."""
    if not facts.get("loaded"):
        return MISSED, f"the model did not load: {facts.get('error')}"
    if spilt := facts["elsewhere"]:
        where = "; ".join(f"PID {p['pid']} on {p['card']}, {p['mib']} MiB" for p in spilt)
        return MISSED, f"{len(spilt)} process{'es' * (len(spilt) > 1)} started on another card during the load: {where}"
    if not facts["on_card"]:
        return MISSED, "no process computes on the card after the load"
    return PASSED, (
        f"loaded in {facts['load_seconds']} s at context {facts['context']}; {facts['used_mib_at_load']} MiB used and "
        f"{facts['headroom_mib']} of {facts['total_mib']} MiB free on the card as the load "
        "returned (a reading at load, not the run's peak); nothing started on another card"
    )


def run(plan: dict, host: Host, rec: Record) -> str | None:  # noqa: C901, PLR0912, PLR0915
    """Run the steps, each said as it starts and recorded as it ends. Returns the step it stopped at, or None."""
    done: list[dict] = []
    deadline: float | None = None  # set while the card is held

    def do(argv: list[str], **kw) -> tuple[int, str]:
        left = None if deadline is None else deadline - time.monotonic()
        if left is not None and left <= 0:
            raise CardCap
        try:
            rc, out = host.command(argv, timeout=plan["timeout"] if left is None else min(plan["timeout"], left), **kw)
        except subprocess.TimeoutExpired:
            if left is not None and left <= plan["timeout"]:
                raise CardCap from None
            raise
        done.append({"argv": argv, "exit": rc})
        return rc, out

    def begin(name: str) -> None:
        rec.say(f"{name}: started")

    def step(name: str, status: str, why: str = "") -> str | None:
        rec.step(name, status, why, list(done))
        done.clear()
        return name if status == MISSED else None

    begin("config")
    problems = config_problems(plan)
    if step("config", MISSED if problems else PASSED, "; ".join(problems)):
        return "config"
    logs: list[str] = []
    stopped, crash = None, None
    taken: float | None = None  # when the card was taken, if it was
    try:
        begin("card")
        problem = host.take_card(plan)
        taken = None if problem else time.monotonic()
        due = deadline = time.monotonic() + plan["card_minutes"] * 60
        stopped = step("card", MISSED if problem else PASSED, problem or f"lock {plan['lock']}")
        items: list[dict] = []
        if not stopped:
            begin("fit")
            if (left := due - time.monotonic()) <= 0:
                raise CardCap
            facts = host.measure_fit(plan, min(LOAD_SECONDS, left)) | {"context": _context(plan)}
            rec.set(fit=facts)
            status, why = fit_verdict(facts)
            stopped = step("fit", status, why)
        if not stopped and plan["smoke"]:
            begin("smoke")
            for k, argv in enumerate(plan["smoke"], 1):
                name = f"smoke: launch {k} of {len(plan['smoke'])}, {argv[argv.index('--family') + 1]}"
                rec.say(f"{name}: running")
                rc, out = do(argv)
                got, log = _verdicts(out)
                rec.say(f"{name}: exit {rc}, {len(got)} items")
                items += got
                logs += [log] if log else []
            n, verdicts = len(plan["smoke"]), sum(i.get("passed") is not None for i in items)
            stopped = step(
                "smoke",
                PASSED if verdicts * 2 > n else MISSED,
                f"{verdicts} of {n} smoke items ended with a verdict; the bar is more than half",
            )
        elif not stopped:
            step("smoke", SKIPPED, "a job of some items has no smoke step")
        if not stopped:
            begin("families")
            why, smoked = "", len(items)
            for k, argv in enumerate(plan["families"], 1):
                name = argv[argv.index("--family") + 1]
                rec.say(f"families: launch {k} of {len(plan['families'])}, {name}: running")
                rc, out = do(argv)
                got, log = _verdicts(out)
                rec.say(f"families: launch {k} of {len(plan['families'])}, {name}: exit {rc}, {len(got)} items")
                if rc != 0:
                    why = f"the launch of {name} exited {rc}"
                    break
                items += got
                logs += [log] if log else []
            faults = sum(i.get("kind") == "harness_fault" for i in items)
            rec.set(
                items={
                    "run": len(items),
                    "with_verdict": sum(i.get("passed") is not None for i in items),
                    "passed": sum(i.get("passed") is True for i in items),
                    "harness_faults": faults,
                },
                results={i.get("item_id", "?"): verdict_word(i) for i in items},
            )
            if not why and items and faults / len(items) >= FAULT_BAR:
                why = f"{faults} of {len(items)} items were harness faults; the bar is under 5%"
            stopped = step(
                "families",
                MISSED if why else PASSED,
                why
                or f"{len(plan['families'])} launches exited 0; {len(items)} items, "
                + (f"{smoked} of them from the smoke step, " if plan["smoke"] else "")
                + f"{faults} harness faults",
            )
    except Exception as e:  # the host broke: say so in the record, and still release the card below
        capped = isinstance(e, CardCap)
        crash = (
            f"the cap of {plan['card_minutes']:g} minutes on the card was reached"
            if capped
            else f"{type(e).__name__}: {e}"
        )
        stopped = step("crashed", MISSED, crash)
    finally:
        deadline = None
        begin("release")
        problem = host.release_card()
        rec.step("release", MISSED if problem else PASSED, problem or "llama-swap stopped and the lock let go", [])
        if taken is not None:
            held = round((time.monotonic() - taken) / 60, 2)
            rec.set(card={"held_minutes": held, "loads": loads(Path(plan["out"]))})
    if stopped or problem:
        return stopped or "release"
    begin("export")
    rc, _ = do([*plan["export"], *logs])
    if step("export", PASSED if rc == 0 else MISSED, f"{len(logs)} logs into run.db" if rc == 0 else f"exit {rc}"):
        return "export"
    begin("regress")
    if plan["regress"]:
        rc, out = do(plan["regress"])
        Path(plan["out"], "regress.txt").write_text(out)
        rec.set(regression=next((x for x in out.splitlines() if x.startswith(f"{plan['model']}:")), None))
        if step("regress", PASSED if rc == 0 else MISSED, "no flip" if rc == 0 else f"exit {rc}; see regress.txt"):
            return "regress"
    else:
        step("regress", SKIPPED, "no home given, so there is no baseline to check against")
    for name, argv, pre in (
        ("report", plan["report"], [plan["home"]]),
        ("legacy", plan["legacy"], []),
        ("report with legacy", plan["report_legacy"], []),
    ):
        if argv is None:
            continue
        begin(name)
        rc = 0
        for extra in pre:
            rc = rc or do(extra)[0]
        if rc == 0:
            kw = {"cwd": plan["legacy_dir"], "env": {"NITE_MODELS": plan["model"]}} if name == "legacy" else {}
            rc, out = do(argv if name == "legacy" else [*argv, *fit_words(rec.data)], **kw)
            if name != "legacy":
                Path(plan["out"], "report.txt").write_text(out + checked_against(rec.data))
        if step(name, PASSED if rc == 0 else MISSED, "" if rc == 0 else f"exit {rc}"):
            return name
    return None


def dry_run(plan: dict) -> str:
    def cmd(argv: list[str]) -> str:
        return "    " + shlex.join(argv)

    problems = config_problems(plan)
    lines = [
        f"DRY RUN: intake of {plan['model']} ({plan['path']}); nothing below is run, locked or written",
        estimate(plan)[1],
        "config: " + ("WOULD STOP HERE: " + "; ".join(problems) if problems else "passed"),
        f"card: lock {plan['lock']}, see the card idle, then start and wait for {plan['health']}",
        cmd(plan["swap"]),
        f"fit: load {plan['model']} once at context {_context(plan)}, read the seconds, the card's memory and any "
        "process started on another card; bar: it loads, it is on the card, nothing is elsewhere",
        f"smoke: {len(plan['smoke'])} items; bar: more than half end with a verdict; not run again below",
        *map(cmd, plan["smoke"]),
        f"families: {len(plan['families'])} launches; bar: each exits 0 and harness faults are under 5%",
        *map(cmd, plan["families"]),
        "release: stop llama-swap by its PID, let the lock go",
        "export: the families' logs into run.db",
        cmd([*plan["export"], str(Path(plan["out"], "logs", "*.eval"))]),
        "regress: " + ("bar: no flip" if plan["regress"] else "skipped: no home given"),
        *([cmd(plan["regress"])] if plan["regress"] else []),
        "report: a home of this run alone, then the page to report.txt",
        cmd(plan["home"]),
        cmd(plan["report"]),
    ]
    if plan["legacy"]:
        lines += [
            f"legacy: once, in {plan['legacy_dir']}, with NITE_MODELS={plan['model']}; it takes its own locks, "
            "the judge's card included",
            cmd(plan["legacy"]),
            "report with legacy:",
            cmd(plan["report_legacy"]),
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None, runner: Host | None = None) -> int:
    p = argparse.ArgumentParser(description="Take one model in the config through the screen and leave a record.")
    p.add_argument("--model", required=True, help="a model name from the config's models list")
    p.add_argument("--path", required=True, choices=[x for x in PATHS if x != "api"])
    p.add_argument("--out", required=True, help="a new folder for the record, logs, databases and report")
    p.add_argument("--gpu-uuid", default=os.environ.get("TARGET_GPU_UUID"), help="the card; default TARGET_GPU_UUID")
    p.add_argument("--config", default="config/eval_config.yaml")
    p.add_argument("--swap-config", help="default: the config's target.llama_swap_config")
    p.add_argument("--swap-bin", default=os.environ.get("LLAMA_SWAP_BIN"), help="default: LLAMA_SWAP_BIN")
    p.add_argument("--home", help="the home database to check against")
    p.add_argument("--accept-no-fit-check", action="store_true", help="no longer needed: the fit step measures")
    p.add_argument("--legacy-dir", help="a checkout whose scripts/run_nightly.sh runs the legacy tasks once")
    p.add_argument("--legacy-db", help=f"default: the legacy checkout's {LEGACY_DB}")
    p.add_argument("--launch-timeout", type=float, default=7200.0, help="seconds one command may take")
    p.add_argument("--card-minutes", type=float, default=180.0, help="the most the card may be held, in minutes")
    p.add_argument("--lock-wait", type=float, default=0.0, help="seconds to wait for the card's lock")
    p.add_argument("--dry-run", action="store_true", help="print every step and command; run and write nothing")
    a = p.parse_args(argv)
    out = Path(a.out).resolve()
    if out.exists():
        print(f"{out} already exists; name a new folder", file=sys.stderr)
        return 2
    plan = plan_of(a)
    if a.dry_run:
        print(dry_run(plan))
        return 0
    return 1 if carry_out(plan, runner or Host(), old_flag=a.accept_no_fit_check)[0] else 0


def carry_out(plan: dict, host: Host, old_flag: bool = False) -> tuple[str | None, str]:
    """Make the folder and the record, run the steps and word the verdict: the step it stopped at, and the verdict."""
    out = Path(plan["out"])
    out.mkdir(parents=True)
    baseline = Path(plan["baseline"]) if plan["baseline"] else None
    minutes, line = estimate(plan)
    rec = Record(
        out,
        {
            "model": plan["model"],
            "path": plan["path"],
            "out": str(out),
            "swap": plan["swap"],
            "baseline": {"path": str(baseline), "sha256": hashlib.sha256(baseline.read_bytes()).hexdigest()}
            if baseline and baseline.is_file()
            else None,
            "estimate_minutes": minutes,
            "card_minutes": plan["card_minutes"],
        },
    )
    rec.say(line)
    if old_flag:
        rec.say("--accept-no-fit-check is no longer needed and does nothing: the fit step measures the load")
    stopped = run(plan, host, rec)
    steps = rec.data["steps"]
    crash = next((s["why"] for s in steps if s["name"] == "crashed"), None)
    if crash:  # the crash belongs to the step it happened in: the last one named before it, or the card
        names = [s["name"] for s in steps]
        order = ("card", "fit", "smoke", "families") if plan["smoke"] else ("card", "fit", "families")
        at = order[sum(n in names for n in order[:-1])]
        verdict = f"stopped at {at}: {crash}"
    elif stopped:
        verdict = f"stopped at {stopped}: {next(s['why'] for s in steps if s['name'] == stopped)}"
    else:
        verdict = "completed"
    rec.set(verdict=verdict, doing="", finished=now())
    print(verdict)
    return stopped, verdict


if __name__ == "__main__":
    raise SystemExit(main())
