"""What the intake command leaves and says: the record file, the time estimate, the page's lines on the baseline."""

from __future__ import annotations

import datetime
import json
import sqlite3
from typing import TYPE_CHECKING

from nite_engine import store

if TYPE_CHECKING:
    from pathlib import Path


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


class Record:
    """`DIR/intake.json`, rewritten at every change, and the same news printed a line at a time."""

    def __init__(self, out: Path, head: dict) -> None:
        self.path = out / "intake.json"
        self.data = {**head, "started": now(), "verdict": "running", "doing": "", "steps": []}

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=1) + "\n")

    def say(self, text: str) -> None:
        self.data["doing"] = text
        self.save()
        print(f"{now()} {text}", flush=True)

    def set(self, **facts) -> None:
        self.data.update(facts)
        self.save()

    def step(self, name: str, status: str, why: str, commands: list[dict]) -> None:
        self.data["steps"].append({"name": name, "status": status, "why": why, "at": now(), "commands": commands})
        self.say(f"{name}: {status}" + (f": {why}" if why else ""))


def loads(out: Path) -> int | None:
    """How many times llama-swap brought a model up, by its own log in the run's folder: it writes "Health check
    passed" once for each. None when there is no log, which is a run that started no llama-swap."""
    log = out / "llama-swap.log"
    return log.read_text(errors="replace").count("Health check passed") if log.is_file() else None


def verdict_word(item: dict) -> str:
    """A launched item's verdict in a word: pass, fail, or the kind of end that has no verdict."""
    passed = item.get("passed")
    return str(item.get("kind")) if passed is None else "pass" if passed else "fail"


def stored_seconds(home: str | None, model: str, only: list[str] | None = None) -> tuple[float, int] | None:
    """The seconds the baseline stores for the model's items (those in `only`, when given), and how many items
    store them; None when it has none."""
    if not home:
        return None
    try:
        conn = store.open_readonly(home)
        rows = conn.execute(
            "SELECT task_id, total_latency_ms FROM task_results WHERE model_name = ? AND total_latency_ms IS NOT NULL",
            (model,),
        ).fetchall()
        conn.close()
    except (store.StoreError, sqlite3.Error):
        return None
    took = [r[1] for r in rows if only is None or r[0] in only]
    return (sum(took) / 1000, len(took)) if took else None


def estimate(plan: dict) -> tuple[int | None, str]:
    only = plan.get("only")
    got = (
        stored_seconds(plan["baseline"], plan["model"], only)
        if only
        else stored_seconds(plan["baseline"], plan["model"])
    )
    cap = f"cap on the card {plan['card_minutes']:g} minutes"
    if got is None:
        return None, f"estimate: none, the baseline stores no times for {plan['model']}; {cap}"
    minutes = round(got[0] / 60)
    return minutes, (
        f"estimate: about {minutes} minutes of items ({got[1]} items, by the baseline's stored times for "
        f"{plan['model']}), plus the load; {cap}"
    )


def checked_against(facts: dict) -> str:
    """The lines the page gets after the report's own: which baseline this run was checked against."""
    if not facts.get("baseline"):
        return "\n== Checked against\nno baseline was given, so nothing was checked\n"
    return (
        "\n== Checked against\n"
        f"baseline: {facts['baseline']['path']}\nsha256: {facts['baseline']['sha256']}\n"
        f"{facts.get('regression') or 'no regression line'}\n"
        "The home named at the top of this page is the home of this run alone, not the baseline.\n"
    )


def fit_words(facts: dict) -> list[str]:
    """The report command's arguments that give the page the fit this run measured, as its one statement of fit."""
    fit = next((s["why"] for s in facts["steps"] if s["name"] == "fit" and s["status"] == "passed"), None)
    return ["--fit", f"measured at intake, by one load: {fit}"] if fit else []
