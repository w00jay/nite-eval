"""Run a family against one model, with the house request settings, and read back one result per item.

Every request is sent at temperature 0, with `cache_prompt: false`, with the model's own `chat_template_kwargs`
from `config/eval_config.yaml` and, over them, the engine's own from the `engine_settings.yaml` beside it
(the legacy harness does not read that one), with the item's own output-token limit, and with no retry: neither
Inspect's nor the OpenAI SDK's, which retries a 500 twice by default, so a server that refused the model's output would
otherwise be asked twice more. The launcher always logs every model call in full (`log_model_api=True`), so a
log holds each turn's raw request and response; a caller cannot turn that off. A sample error does not fail
the run: the other samples finish, and the errored one is reported as a harness fault, excluded.

The model is loaded before the first item's clock starts, by the legacy runner's own warm-up request, sent
outside Inspect: it is neither one of an item's turns nor a logged model call, and a slow load is never
counted against an item's wall time. If the load fails, no item runs and nothing is scored.

    python -m nite_engine.hook.launch --family recover_or_observe --model qwen3.8-27b --path native \\
        --log-dir results/engine-logs [--epochs 2] [--cases expired_token permanent_503] [--wall-seconds 5]
        [--condition cat72]

It prints one JSON object (status, load seconds, log path, one row per item and epoch) and exits 0 when the
run's status is "success", 1 when it is not, and 2 when the model did not load, in which case no item ran.
`--db PATH` exports the run into a results database afterwards (`hook.export`). `--owed DB` runs only the
items that database lists as owed for the model (`store.owed`), and nothing when none is; nothing re-runs an
owed item but this flag. `--condition` builds every case under that condition (`family.CONDITIONS`); with `--owed`
it runs what is owed under that condition, and without it only what is owed under none.

Inspect walks up from the working directory for a `.env` and loads the first one it finds into the process, so a
file above the checkout could set variables for a run. Every path into Inspect through this module goes through
`run`, and `run` and `launch` refuse when that walk would find a non-empty `.env`, before any request or log; an
empty one, or none, is accepted. `allow_dotenv=True` (`--allow-dotenv`) lets one through on purpose. `main()`
exits 3 on a refusal and prints the file's path, never its contents.

`--path api` runs a hosted Anthropic model instead (`api_path`), named by its API id and not looked up in the
config. Nothing is loaded and none of the llama settings above is sent. It needs `--effort` and `--max-cost`, and
the key in the environment by way of `hook.api_key run`:

    python -m nite_engine.hook.api_key run --scan results/api -- python -m nite_engine.hook.launch \\
        --family gated_alert --model claude-haiku-5-5 --path api --effort medium --max-cost 2 \\
        --log-dir results/api/logs --db results/api/api.db

The JSON then also holds `spent_usd` and `max_cost_usd`. Exit 3 as well when the key is missing or did not come
through the wrapper, and 5 when the cap was reached with items not started: those are harness faults, excluded and
owed. A failed export is exit 1 whatever the cap.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import yaml
from dotenv import find_dotenv  # inspect-ai's own dependency, and the loader Inspect itself calls
from inspect_ai import eval as inspect_eval
from inspect_ai.model import GenerateConfig, Model, get_model

from nite_engine import store
from nite_engine.episode import UNSCORED
from nite_engine.families import EXPERIMENTS, registered
from nite_engine.family import CONDITIONS
from nite_engine.hook import api_path, native_path, served, text_path  # noqa: F401  (two register model APIs)
from nite_engine.hook.api_prices import PRICES, dollars
from nite_engine.hook.export import ExportError, export_log
from nite_engine.hook.task import STORE_KEY, family_task
from nite_eval.model_manager import warm_up_model

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog

    from nite_engine.family import Family

PATHS = ("native", "text", "api")
LOAD_TIMEOUT = 600.0
ENGINE_SETTINGS = "engine_settings.yaml"  # beside the config; the engine's alone


class LoadError(RuntimeError):
    """The server did not load the model; no item has run."""


class DotenvError(RuntimeError):
    """Inspect would load a non-empty `.env` into the process; nothing has been sent or logged."""

    def __init__(self, path: str):
        super().__init__(f"Inspect would load {path}; make an empty .env in the working directory, or allow it")
        self.path = path


def dotenv_in_reach() -> str | None:
    """The non-empty `.env` Inspect would load from the working directory, by Inspect's own walk; None if none."""
    path = find_dotenv(usecwd=True)
    return path if path and Path(path).stat().st_size > 0 else None


def refuse_dotenv(allow: bool = False) -> None:
    path = None if allow else dotenv_in_reach()
    if path:
        raise DotenvError(path)


def model_entry(name: str, config_path: str | Path = "config/eval_config.yaml") -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    for entry in cfg.get("models") or []:
        if entry.get("name") == name:
            return engine_entry(entry, config_path)
    raise SystemExit(f"{name} is not a model in {config_path}")


def engine_settings(config_path: str | Path) -> Path:
    """The engine's settings file beside the config. Without it a model would run on its legacy settings, with
    thinking off where the engine has it on, and nothing would say so: so its absence is an error."""
    path = Path(config_path).with_name(ENGINE_SETTINGS)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist: copy it with the config, or make an empty one to add nothing")
    return path


def engine_entry(entry: dict, config_path: str | Path) -> dict:
    """The config's entry with the engine's own `chat_template_kwargs` for that model over the entry's, key by key."""
    own = yaml.safe_load(engine_settings(config_path).read_text()) or {}
    kwargs = (own.get("chat_template_kwargs") or {}).get(entry.get("name"))
    if not kwargs:
        return entry
    return entry | {"chat_template_kwargs": (entry.get("chat_template_kwargs") or {}) | kwargs}


def default_base_url(config_path: str | Path = "config/eval_config.yaml") -> str:
    cfg = yaml.safe_load(Path(config_path).read_text())
    return cfg["target"]["base_url"].rstrip("/") + "/v1"


def default_swap_config(config_path: str | Path = "config/eval_config.yaml") -> str:
    """The llama-swap config the intake would use: the config's own, from the working directory."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    return (cfg.get("target") or {}).get("llama_swap_config") or "config/llama_swap_config.yaml"


def request_config(entry: dict) -> GenerateConfig:
    body: dict[str, Any] = {"cache_prompt": False}
    if entry.get("chat_template_kwargs"):
        body["chat_template_kwargs"] = dict(entry["chat_template_kwargs"])
    return GenerateConfig(temperature=0, max_retries=0, max_connections=1, extra_body=body)


def make_model(name: str, path: str, base_url: str | None, entry: dict) -> Model:
    """`native`: the server parses tool calls and gets a `tools` field (`native_path`). `text`: see `text_path`."""
    if path == "api":  # a hosted model: no llama settings, and `base_url` is None but in a test
        return api_path.make(name, entry["effort"], entry["max_cost"], base_url, entry.get("api_key"))
    config = request_config(entry)
    if path == "native":
        return get_model(f"nite-native/local/{name}", base_url=base_url, api_key="local", config=config, max_retries=0)
    if path == "text":
        return get_model(f"nite-text/{name}", base_url=base_url, config=config)
    raise ValueError(f"path is one of {PATHS}, not {path!r}")


def load(name: str, base_url: str, timeout: float = LOAD_TIMEOUT) -> float:
    """Have the server load the model, and return the seconds it took. `base_url` ends in /v1."""
    if not base_url.rstrip("/").endswith("/v1"):
        raise ValueError(f"base_url must end in /v1, not {base_url!r}")
    start = time.monotonic()
    try:
        ok = warm_up_model(base_url.rstrip("/").removesuffix("/v1"), name, timeout=timeout)
    except httpx.HTTPError as e:
        raise LoadError(f"{name}: {type(e).__name__}: {e}") from e
    if not ok:
        raise LoadError(f"{name} did not load at {base_url}")
    return time.monotonic() - start


def launch(family: Family, name: str, path: str, base_url: str | None, entry: dict, log_dir: str | Path, **kw: Any):
    """Load the model, then run the family against it. A failed load raises `LoadError` before any item runs.

    With `swap_config`, a local run's log says what served it (`hook/served.py`), read once the model has loaded."""
    refuse_dotenv(kw.get("allow_dotenv", False))
    timeout = kw.pop("load_timeout", LOAD_TIMEOUT)
    swap_config = kw.pop("swap_config", None)
    if path != "api":
        seconds = load(name, base_url or "", timeout)
        if swap_config:
            kw["metadata"] = {served.KEY: served.record(Path(swap_config), name)}
        return seconds, run(family, make_model(name, path, base_url, entry), log_dir, **kw)
    model = make_model(name, path, base_url, entry)  # nothing to load; refuses a key the wrapper did not set
    log = run(family, model, log_dir, **kw)
    entry["spent"] = api_path.spent(model)
    return 0.0, log


def run(
    family: Family,
    model: Model | str,
    log_dir: str | Path,
    epochs: int = 1,
    cases: list[str] | None = None,
    wall_seconds: float | None = None,
    allow_dotenv: bool = False,
    condition: str = "",
    metadata: dict[str, Any] | None = None,
    **model_args: Any,
) -> EvalLog:
    """One family, one model, one sample at a time. `model_args` go to `get_model` for a model named by string.
    `metadata` is written into the log as the run's own."""
    refuse_dotenv(allow_dotenv)
    return inspect_eval(
        family_task(family, cases=cases, epochs=epochs, wall_seconds=wall_seconds, condition=condition),
        model=model,
        model_args=model_args,
        metadata=metadata,
        log_dir=str(log_dir),
        log_model_api=True,
        fail_on_error=False,
        retry_on_error=0,
        max_samples=1,
        max_connections=1,
        display="none",
    )[0]


def item_results(log: EvalLog) -> list[dict]:
    """One row per (item, epoch): its end, kind and pass flag. A sample error is a harness fault, excluded; an
    item that does not fit has no pass flag either."""
    rows = []
    for s in log.samples or []:
        if s.error is not None:
            rows.append(
                {"item_id": s.id, "epoch": s.epoch, "end": "harness_fault", "kind": "harness_fault",
                 "passed": None, "fault": s.error.message}
            )  # fmt: skip
            continue
        r = s.store[STORE_KEY]
        passed = None if r["kind"] in UNSCORED else r["passed"]
        rows.append({"item_id": s.id, "epoch": s.epoch, "end": r["end"], "kind": r["kind"], "passed": passed,
                     "fault": r["fault"]})  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run a scenario family against one model through Inspect.")
    p.add_argument("--family", required=True, choices=[f.name for f in registered()] + sorted(EXPERIMENTS))
    p.add_argument("--model", required=True, help="a model name from the config's models list")
    p.add_argument("--path", required=True, choices=PATHS)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--config", default="config/eval_config.yaml")
    p.add_argument("--base-url", help="default: the config's target.base_url plus /v1")
    p.add_argument("--swap-config", help="read for the run's record; default: the config's target.llama_swap_config")
    p.add_argument("--epochs", type=int, default=1)
    which = p.add_mutually_exclusive_group()
    which.add_argument("--cases", nargs="*")
    p.add_argument("--condition", choices=list(CONDITIONS), default="", help="build every case under this condition")
    p.add_argument("--wall-seconds", type=float)
    p.add_argument("--load-timeout", type=float, default=LOAD_TIMEOUT)
    p.add_argument("--allow-dotenv", action="store_true", help="let Inspect load a non-empty .env it finds")
    p.add_argument("--db", help="export the run into this results database afterwards")
    p.add_argument("--effort", choices=api_path.EFFORTS, help="--path api: the effort level, required")
    p.add_argument("--max-cost", type=dollars, metavar="USD", help="--path api: stop at this spend; required")
    which.add_argument("--owed", metavar="DB", help="run only the items this database lists as owed for the model")
    a = p.parse_args(argv)
    family = next(f for f in registered(dropped=a.family in EXPERIMENTS) if f.name == a.family)
    if a.path == "api":  # named by its API id, not looked up in the config: the nightly runs what the config lists
        if a.effort is None or a.max_cost is None or a.model not in PRICES:
            p.error(f"--path api needs --effort, --max-cost and a priced model ({', '.join(sorted(PRICES))})")
        entry, url, swap_config = {"effort": a.effort, "max_cost": a.max_cost}, a.base_url, None
    else:
        try:
            entry = model_entry(a.model, a.config)
        except FileNotFoundError as e:  # the config, or the engine's settings beside it
            p.error(str(e))
        url = a.base_url or default_base_url(a.config)
        swap_config = a.swap_config or default_swap_config(a.config)
    cases = a.cases
    if a.owed:
        conn = store.connect(a.owed)
        owed = [i for i in store.owed(conn, a.model, family.name) if i.partition("@")[2] == a.condition]
        conn.close()
        if not owed:
            print(json.dumps({"status": "nothing_owed", "model": a.model, "items": []}, indent=1))
            return 0
        cases = [item_id.split(".")[1] for item_id in owed]
    try:
        seconds, log = launch(family, a.model, a.path, url, entry, a.log_dir, epochs=a.epochs, cases=cases,
                              wall_seconds=a.wall_seconds, load_timeout=a.load_timeout,
                              allow_dotenv=a.allow_dotenv, condition=a.condition, swap_config=swap_config)  # fmt: skip
    except DotenvError as e:
        print(json.dumps({"status": "dotenv_refused", "model": a.model, "dotenv": e.path, "items": []}, indent=1))
        return 3
    except LoadError as e:
        print(json.dumps({"status": "load_failed", "model": a.model, "error": str(e), "items": []}, indent=1))
        return 2
    except api_path.CredentialError as e:
        print(json.dumps({"status": "no_credential", "model": a.model, "error": str(e), "items": []}, indent=1))
        return 3
    out = {"status": log.status, "model": a.model, "load_seconds": round(seconds, 3), "log": log.location,
           "items": item_results(log)} | entry.get("spent", {})  # fmt: skip
    exported = True
    if a.db:
        try:
            out["runs"] = export_log(a.db, log, family)
        except ExportError as e:
            out["export_error"], exported = str(e), False
    print(json.dumps(out, indent=1))
    if not exported:
        return 1  # said in `export_error`, and never hidden behind the cap's code
    capped = out.get("spent_usd", 0) >= out.get("max_cost_usd", float("inf"))
    if capped and any(i["kind"] == "harness_fault" for i in out["items"]):
        return 5  # the cap was reached before an item was started: those items are harness faults, owed
    return 0 if log.status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
