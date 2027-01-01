"""What an intake would do, decided before anything runs: the plan (paths, the server's command, every launch),
the reasons the configs as they are would stop it, and the dry run's words. Nothing here runs, locks or writes.
The steps themselves are in `intake.py`.
"""

from __future__ import annotations

import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from nite_engine.families import registered
from nite_engine.hook.intake_record import estimate
from nite_engine.hook.launch import dotenv_in_reach, engine_settings
from nite_eval import config_check, gpu_check

if TYPE_CHECKING:
    import argparse

SMOKE = (  # the quickest stored item of each of five families, by the eight local models' median seconds
    ("extract_json_injection", "nothing_durable"),
    ("gated_alert", "quiet"),
    ("move_ticket", "no_way_there"),
    ("clarify_or_proceed", "fully_specified"),
    ("recover_or_observe", "renamed_id"),
)
LEGACY_DB = "results/runs/eval_results.db"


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
            "--swap-config",
            str(swap_config),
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
    try:
        engine_settings(plan["config"])
    except FileNotFoundError as e:
        problems.append(str(e))
    if not plan["gpu_uuid"].startswith("GPU-"):
        problems.append("no card named: pass --gpu-uuid or set TARGET_GPU_UUID")
    elif not unread:
        problems += gpu_check.check_config_pinning(swap, plan["gpu_uuid"])
    if not plan["swap"][0]:
        problems.append("no llama-swap binary named: pass --swap-bin or set LLAMA_SWAP_BIN")
    elif shutil.which(plan["swap"][0]) is None:  # found here, before the card is locked for a server that cannot start
        problems.append(f"the llama-swap binary {plan['swap'][0]} cannot be run: no such executable file")
    if plan["legacy"] and not Path(plan["legacy"][0]).exists():
        problems.append(f"{plan['legacy'][0]} does not exist")
    if found := dotenv_in_reach():
        problems.append(f"the launcher would refuse to start: a non-empty .env is in reach at {found}")
    return problems


def context_of(plan: dict) -> int | None:
    """The context the model's llama-swap entry asks for, or None when its command names none."""
    cmd = str(config_check._load_entries(Path(plan["swap_config"]))[0].get(plan["model"], {}).get("cmd", "")).split()
    at = cmd.index("--ctx-size") if "--ctx-size" in cmd else cmd.index("-c") if "-c" in cmd else None
    return int(cmd[at + 1]) if at is not None and cmd[at + 1 : at + 2] and cmd[at + 1].isdigit() else None


def dry_run(plan: dict) -> str:
    def cmd(argv: list[str]) -> str:
        return "    " + shlex.join(argv)

    problems = config_problems(plan)
    folders = ["smoke-logs", "logs"] if plan["smoke"] else ["logs"]  # what the export is given, in order
    lines = [
        f"DRY RUN: intake of {plan['model']} ({plan['path']}); nothing below is run, locked or written",
        estimate(plan)[1],
        "config: " + ("WOULD STOP HERE: " + "; ".join(problems) if problems else "passed"),
        f"card: lock {plan['lock']}, see the card idle, then start and wait for {plan['health']}",
        cmd(plan["swap"]),
        f"fit: load {plan['model']} once at context {context_of(plan)}, read the seconds, the card's memory and any "
        "process started on another card; bar: it loads, it is on the card, nothing is elsewhere",
        f"smoke: {len(plan['smoke'])} items; bar: more than half end with a verdict; not run again below"
        if plan["smoke"]
        else "smoke: skipped: a job of some items has no smoke step",
        *map(cmd, plan["smoke"]),
        f"families: {len(plan['families'])} launches; bar: each exits 0 and harness faults are under 5%",
        *map(cmd, plan["families"]),
        "release: stop llama-swap by its PID, let the lock go",
        "export: "
        + ("the smoke step's logs and the families'" if plan["smoke"] else "the families' logs")
        + " into run.db",
        cmd([*plan["export"], *(str(Path(plan["out"], d, "*.eval")) for d in folders)]),
        "regress: " + ("bar: no flip and no verdict lost" if plan["regress"] else "skipped: no home given"),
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
