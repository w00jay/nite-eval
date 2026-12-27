"""Intake: take one model already in the config through the screen, in one command, and leave a record.

    python -m nite_engine.hook.intake --model M --path native|text --out DIR --gpu-uuid UUID
        [--home HOME] [--accept-no-fit-check] [--legacy-dir CHECKOUT] [--dry-run]
        [--config config/eval_config.yaml] [--swap-config PATH] [--swap-bin PATH]

DIR must not exist. The steps, in order; the command stops at the first whose bar is missed, and `DIR/intake.json`
is written after every step, so a record saying where it stopped and why is always left:

- config: the model has an entry under `models:` in the config and in the llama-swap config, its command turns
  the prompt cache off, every file it names exists, every entry is pinned to the card named, and no non-empty
  `.env` is in reach of the launcher. A model not in the config is refused, saying which entry is missing; this
  command edits no config.
- fit: a named gap. No fit probe is in this tree, so nothing measures whether the model fits the card at the
  context the config gives it. The step is missed unless `--accept-no-fit-check` is given, and then it is recorded
  as a gap accepted, never as passed.
- card: take the card's lock (the file the nightly and the day jobs lock), see that nothing is computing on the
  card, start llama-swap on it and wait for it to answer.
- smoke: five short items, one of each of five families (`SMOKE`). Bar: more than half end with a verdict, which
  says the path, the template and the tools work before 58 items are spent on finding out that they do not.
- families: every kept family, one launch each (`hook.launch`). Bar: every launch exits 0, and harness faults are
  under 5% of the items.
- release: stop llama-swap, see the card clear, let the lock go. This runs whenever the card was taken, however
  the steps before it ended. The card is held for card, smoke and families only.
- export: the families' logs into `DIR/run.db` (`hook.export`).
- regress: with `--home`, the regression check of `DIR/run.db` against it. Bar: no flip. A model the home has no
  baseline of shows every item as new and passes.
- report: a home of this run alone (`DIR/home.db`) and the model report from it, to `DIR/report.txt`. The home
  given with `--home` is not changed: making this run the baseline is a decision, not a step.
- legacy, with `--legacy-dir`: the legacy judged tasks once, by that checkout's own `scripts/run_nightly.sh` with
  `NITE_MODELS` set to the model, then the report again with the legacy scores. That script takes its own locks,
  the judge's card included, and starts its own servers, which is why it runs after the release.

`--dry-run` makes the config checks, prints every step with its bar and every command it would run, runs none,
takes no lock and writes nothing.

Exit code: 0 when every step passed, 1 when it stopped, 2 when DIR exists or an argument is wrong.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import httpx
import yaml

from nite_engine.families import registered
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
FIT_GAP = (
    "no fit probe is in this tree, so whether the model fits the card at its context is not measured; "
    "pass --accept-no-fit-check to go on without it"
)
LEGACY_DB = "results/runs/eval_results.db"
PASSED, MISSED, SKIPPED, GAP = "passed", "missed", "skipped", "gap accepted"


class Host:
    """The real host: commands by subprocess, the card by its lock file, llama-swap as a child process."""

    def __init__(self) -> None:
        self.lock: int | None = None
        self.swap: subprocess.Popen | None = None

    def command(
        self, argv: list[str], cwd: str | None = None, env: dict | None = None, timeout: float | None = None
    ) -> tuple[int, str]:
        done = subprocess.run(
            argv, cwd=cwd, env={**os.environ, **(env or {})}, timeout=timeout, text=True, stdout=subprocess.PIPE
        )
        return done.returncode, done.stdout

    def _computing(self, uuid: str) -> list[int]:
        return [p.pid for p in gpu_check.list_compute_processes() if p.gpu_uuid == uuid]

    def take_card(self, plan: dict) -> str | None:
        """Lock the card, see it idle, start llama-swap holding the lock, wait for it. Returns what went wrong."""
        lock = Path(plan["lock"])
        lock.parent.mkdir(parents=True, exist_ok=True)
        self.lock = os.open(lock, os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.monotonic() + plan["lock_wait"]
        while True:
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    return f"card lock held: {lock} is in use by another job; not free after {plan['lock_wait']}s"
                time.sleep(5)
        if busy := self._computing(plan["gpu_uuid"]):
            return f"the card is in use: processes {busy} are computing on it"
        # the child inherits the lock, as the nightly's servers do: the card is free only once it has gone
        with Path(plan["out"], "llama-swap.log").open("w") as log:
            self.swap = subprocess.Popen(
                plan["swap"],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                pass_fds=(self.lock,),
                start_new_session=True,
            )
        Path(plan["out"], "llama-swap.pid").write_text(f"{self.swap.pid}\n")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.swap.poll() is not None:
                return f"llama-swap exited {self.swap.returncode} at start; see llama-swap.log"
            try:
                if httpx.get(plan["health"], timeout=2).status_code == 200:
                    return None
            except httpx.HTTPError:
                pass
            time.sleep(1)
        return f"llama-swap did not answer at {plan['health']} in 60s"

    def release_card(self) -> str | None:
        """Stop the llama-swap this command started, by its PID, and let the lock go. Returns what went wrong."""
        problem = None
        if self.swap is not None and self.swap.poll() is None:
            self.swap.terminate()
            try:
                self.swap.wait(timeout=60)
            except subprocess.TimeoutExpired:
                problem = f"llama-swap (PID {self.swap.pid}) did not stop in 60s; it still holds the card's lock"
        if self.lock is not None:
            os.close(self.lock)
            self.lock = None
        return problem


def _py(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def plan_of(a: argparse.Namespace) -> dict:
    """Everything the run would do, decided before anything runs: paths, the server's command, every launch."""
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

    legacy_dir = Path(a.legacy_dir).resolve() if a.legacy_dir else None
    report = _py("nite_engine.model_report", "--home", str(out / "home.db"), "--model", a.model)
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
        "smoke": [launch(f, "smoke-logs", "--cases", c) for f, c in SMOKE],
        "families": [launch(f.name, "logs") for f in registered()],
        "export": _py("nite_engine.hook.export", "--db", str(out / "run.db")),
        "regress": _py(
            "nite_engine.regress",
            "--home",
            str(Path(a.home).resolve()),
            "--db",
            str(out / "run.db"),
            "--model",
            a.model,
        )
        if a.home
        else None,
        "home": _py("nite_engine.hook.home", "--out", str(out / "home.db"), str(out / "run.db")),
        "report": report,
        "fit_accepted": a.accept_no_fit_check,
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


def run(plan: dict, host: Host, write) -> str | None:  # noqa: C901
    """Run the steps. `write(name, status, why, commands)` records one. Returns the step it stopped at, or None."""
    done: list[dict] = []

    def do(argv: list[str], **kw) -> tuple[int, str]:
        rc, out = host.command(argv, timeout=plan["timeout"], **kw)
        done.append({"argv": argv, "exit": rc})
        return rc, out

    def step(name: str, status: str, why: str = "") -> str | None:
        write(name, status, why, list(done))
        done.clear()
        return name if status == MISSED else None

    problems = config_problems(plan)
    if step("config", MISSED if problems else PASSED, "; ".join(problems)):
        return "config"
    if step("fit", GAP if plan["fit_accepted"] else MISSED, FIT_GAP):
        return "fit"
    logs: list[str] = []
    stopped, crash = None, None
    try:
        problem = host.take_card(plan)
        stopped = step("card", MISSED if problem else PASSED, problem or f"lock {plan['lock']}")
        if not stopped:
            verdicts = 0
            for argv in plan["smoke"]:
                items, _ = _verdicts(do(argv)[1])
                verdicts += sum(i.get("passed") is not None for i in items)
            n = len(plan["smoke"])
            stopped = step(
                "smoke",
                PASSED if verdicts * 2 > n else MISSED,
                f"{verdicts} of {n} smoke items ended with a verdict; the bar is more than half",
            )
        if not stopped:
            items, why = [], ""
            for argv in plan["families"]:
                rc, out = do(argv)
                if rc != 0:
                    why = f"the launch of {argv[argv.index('--family') + 1]} exited {rc}"
                    break
                got, log = _verdicts(out)
                items += got
                logs += [log] if log else []
            faults = sum(i.get("kind") == "harness_fault" for i in items)
            if not why and items and faults / len(items) >= FAULT_BAR:
                why = f"{faults} of {len(items)} items were harness faults; the bar is under 5%"
            stopped = step(
                "families",
                MISSED if why else PASSED,
                why or f"{len(plan['families'])} launches exited 0; {len(items)} items, {faults} harness faults",
            )
    except Exception as e:  # the host broke: say so in the record, and still release the card below
        crash = f"{type(e).__name__}: {e}"
        stopped = step("crashed", MISSED, crash)
    finally:
        problem = host.release_card()
        write("release", MISSED if problem else PASSED, problem or "llama-swap stopped and the lock let go", [])
    if stopped or problem:
        return stopped or "release"
    rc, _ = do([*plan["export"], *logs])
    if step("export", PASSED if rc == 0 else MISSED, f"{len(logs)} logs into run.db" if rc == 0 else f"exit {rc}"):
        return "export"
    if plan["regress"]:
        rc, out = do(plan["regress"])
        Path(plan["out"], "regress.txt").write_text(out)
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
        rc = 0
        for extra in pre:
            rc = rc or do(extra)[0]
        if rc == 0:
            kw = {"cwd": plan["legacy_dir"], "env": {"NITE_MODELS": plan["model"]}} if name == "legacy" else {}
            rc, out = do(argv, **kw)
            if name != "legacy":
                Path(plan["out"], "report.txt").write_text(out)
        if step(name, PASSED if rc == 0 else MISSED, "" if rc == 0 else f"exit {rc}"):
            return name
    return None


def dry_run(plan: dict) -> str:
    def cmd(argv: list[str]) -> str:
        return "    " + shlex.join(argv)

    problems = config_problems(plan)
    lines = [
        f"DRY RUN: intake of {plan['model']} ({plan['path']}); nothing below is run, locked or written",
        "config: " + ("WOULD STOP HERE: " + "; ".join(problems) if problems else "passed"),
        "fit: " + ("gap accepted" if plan["fit_accepted"] else "WOULD STOP HERE") + f": {FIT_GAP}",
        f"card: lock {plan['lock']}, see the card idle, then start and wait for {plan['health']}",
        cmd(plan["swap"]),
        f"smoke: {len(plan['smoke'])} items; bar: more than half end with a verdict",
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
    p.add_argument("--accept-no-fit-check", action="store_true", help="go on though nothing measures the fit")
    p.add_argument("--legacy-dir", help="a checkout whose scripts/run_nightly.sh runs the legacy tasks once")
    p.add_argument("--legacy-db", help=f"default: the legacy checkout's {LEGACY_DB}")
    p.add_argument("--launch-timeout", type=float, default=7200.0, help="seconds one command may take")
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
    out.mkdir(parents=True)
    record = {"model": a.model, "path": a.path, "out": str(out), "started": _now(), "verdict": "running", "steps": []}

    def write(name: str, status: str, why: str, commands: list[dict]) -> None:
        record["steps"].append({"name": name, "status": status, "why": why, "at": _now(), "commands": commands})
        (out / "intake.json").write_text(json.dumps(record, indent=1) + "\n")

    stopped = run(plan, runner or Host(), write)
    crash = next((s["why"] for s in record["steps"] if s["name"] == "crashed"), None)
    if crash:  # the crash belongs to the step it happened in: the last one named before it, or the card
        names = [s["name"] for s in record["steps"]]
        at = ("card", "smoke", "families")[sum(n in names for n in ("card", "smoke"))]
        record["verdict"] = f"stopped at {at}: {crash}"
    elif stopped:
        record["verdict"] = f"stopped at {stopped}: {next(s['why'] for s in record['steps'] if s['name'] == stopped)}"
    else:
        record["verdict"] = "completed"
    record["finished"] = _now()
    (out / "intake.json").write_text(json.dumps(record, indent=1) + "\n")
    print(record["verdict"])
    return 1 if stopped else 0


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


if __name__ == "__main__":
    raise SystemExit(main())
