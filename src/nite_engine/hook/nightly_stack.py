"""The stack's fingerprint: what a model's answers rest on besides the model and the item.

Five parts, each a short value. When one differs from the stored one, the nightly makes a full pass.

- runner: the files the nightly config names (`stack.runner`, globs from the working directory), by path and bytes;
- server: the server binary each model's llama-swap command names (its first absolute path) and every shared
  library beside it, by name and bytes: the llama.cpp build;
- llama_swap: the llama-swap binary, by bytes;
- driver: the driver's version, from `nvidia-smi`;
- settings: each model's llama-swap command and its entry in the config, with the engine's own settings over it.

Not in it: the model files. A file replaced under the same name is not seen here and starts no full pass; it is
seen in the record of every run made after it (`hook/served.py`), which nothing compares yet.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from nite_engine.hook.launch import engine_entry
from nite_eval import config_check, gpu_check


def _sha(files: list[tuple[str, Path]]) -> str:
    h = hashlib.sha256()
    for name, path in sorted(files):
        h.update(name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()[:16]


def driver() -> str:
    return ",".join(sorted({row[0] for row in gpu_check._nvidia_smi("driver_version")}))


def fingerprint(
    runner: list[str], root: Path, swap_config: Path, swap_bin: str, config: Path, models: list[str]
) -> dict[str, str]:
    """The five parts as they are now. Reads only. ValueError when the runner's globs name no file."""
    files = sorted({p for glob in runner for p in root.glob(glob) if p.is_file()})
    if not files:
        raise ValueError(f"stack.runner names no file under {root}: {', '.join(runner)}")
    entries, _ = config_check._load_entries(swap_config)
    cmds = {m: str((entries.get(m) or {}).get("cmd", "")) for m in models}
    servers = {next((Path(t) for t in cmd.split() if t.startswith("/")), None) for cmd in cmds.values()}
    built = [
        (str(p), p) for s in servers if s and s.is_file() for p in (s, *sorted(s.parent.glob("*.so*"))) if p.is_file()
    ]
    listed = yaml.safe_load(config.read_text()).get("models") or []
    named = [engine_entry(e, config) for e in listed if e.get("name") in models]
    swap = Path(swap_bin) if swap_bin else None
    return {
        "runner": _sha([(str(p.relative_to(root)), p) for p in files]),
        "server": _sha(built) if built else "no server binary named by an absolute path",
        "llama_swap": _sha([("llama-swap", swap)]) if swap and swap.is_file() else "no llama-swap binary",
        "driver": driver(),
        "settings": hashlib.sha256(json.dumps([cmds, named], sort_keys=True).encode()).hexdigest()[:16],
    }


def changed(now: dict[str, str], was: dict[str, str]) -> list[str]:
    """The parts that differ, in the order above."""
    return [part for part in now if now[part] != was.get(part)]
