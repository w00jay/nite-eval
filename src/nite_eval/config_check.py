"""Existence checks for paths named in the llama-swap config.

llama-swap resolves a model's command line only when it swaps that model in,
so a missing binary or GGUF surfaces mid-sweep as a load failure rather than
as a setup problem. This turns that into a pre-run check.

It matters most for entries that do not use the stock llama.cpp build:
`bonsai2-27b-ptq1` points at a separate PrismML fork checkout, because stock
llama.cpp rejects PQ2_0/PTQ1_0 as unknown quant types. Nothing else in the repo
references that checkout, so a rebuild or a `git clean` there breaks exactly one
model with no other warning.
"""

from __future__ import annotations

from pathlib import Path

import yaml


def _referenced_paths(cmd: str) -> list[str]:
    """Absolute paths a llama-server command line depends on.

    Covers the binary itself and every flag value that names a file — `-m` for
    the GGUF, but also `--chat-template-file` and friends, which are equally
    fatal when absent. Relative paths are skipped: a bare `llama-server` is
    resolved against PATH and is not ours to verify.
    """
    return [tok for tok in cmd.split() if tok.startswith("/")]


def _load_entries(config_path: Path) -> tuple[dict, list[str]]:
    """The config's `models:` mapping, or a problem saying why it could not be read."""
    if not config_path.exists():
        return {}, [f"{config_path} not found — cannot verify referenced files"]
    try:
        cfg = yaml.safe_load(config_path.read_text()) or {}
    except yaml.YAMLError as e:
        return {}, [f"{config_path} is not valid YAML: {e}"]
    return cfg.get("models") or {}, []


def check_referenced_files(config_path: Path, model_names: set[str] | None = None) -> list[str]:
    """Confirm the binaries and model files named in the config exist.

    Pass `model_names` to check only the entries a run will actually use — a
    sweep of one model must not fail because an unrelated entry's GGUF has
    moved. Returns human-readable problems; empty means everything resolves.
    """
    entries, problems = _load_entries(config_path)
    for name, entry in entries.items():
        if model_names is not None and name not in model_names:
            continue
        cmd = str((entry or {}).get("cmd", ""))
        for path in _referenced_paths(cmd):
            if not Path(path).exists():
                problems.append(f"{name}: {path} does not exist (named in {config_path})")
    return problems


def check_prompt_cache_off(config_path: Path, model_names: set[str] | None = None) -> list[str]:
    """Confirm every target command turns llama-server's prompt cache off.

    The cache is on by default and carries state from one task to the next, so
    an answer depended on which tasks ran before it (P1, 2026-12-14: qwen3.8 on
    `planning_finance_hard_01` made 14 tool calls alone and 0 after two other
    planning tasks; `--no-cache-prompt` alone removed the difference). Scoring
    epoch 4 assumes the flag on every target, and the flag lives in the
    gitignored swap config, so this is what keeps the two in step.
    """
    entries, problems = _load_entries(config_path)
    for name, entry in entries.items():
        if model_names is not None and name not in model_names:
            continue
        if "--no-cache-prompt" not in str((entry or {}).get("cmd", "")).split():
            problems.append(f"{name}: command lacks --no-cache-prompt (in {config_path})")
    return problems
