"""What served a local run: the model file and the server binary the model's llama-swap command names.

The launcher takes this once a model has loaded and puts it in the log; the export copies it into the run's
provenance. So a model file replaced under its own name, or a server built again, is seen in every run's record.

- model_file: its path, size, modification time and the legacy fingerprint (`nite_eval.provenance`): a sha256 over
  the size, the first MiB and the last MiB, 16 hex digits. A change only to the middle of a file of the same size
  is not in the fingerprint; the modification time is all that would show it.
- server: its path and what `<binary> --version` prints, the lines that name the build. The binary is run with
  every card hidden (`CUDA_VISIBLE_DEVICES` empty), so reading its version takes no memory on a card that holds a
  model.

Both are read from the config, not asked of the running server: they say what the command names at that moment.
What is missing (the config, the model's entry, a file) is written as an `error` and raises nothing.
"""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING, Any

from nite_eval import config_check, provenance

if TYPE_CHECKING:
    from pathlib import Path

KEY = "served"  # the record's key, in the log's metadata and in the run's provenance
VERSION_TIMEOUT = 15.0  # seconds, the legacy record's


def version(binary: str | None) -> dict[str, Any]:
    if not binary:
        return {"error": "the command names no binary"}
    try:
        proc = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT,
            check=False,
            env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
        )
    except (OSError, subprocess.SubprocessError) as e:
        return {"path": binary, "error": str(e)}
    lines = (proc.stdout + proc.stderr).strip().splitlines()
    named = [ln for ln in lines if ln.startswith(("version", "built with"))] or lines[:3]
    return {"path": binary, "version": "\n".join(named)}


def record(swap_config: Path, model: str) -> dict[str, Any]:
    entries, problems = config_check._load_entries(swap_config)
    if problems:
        return {"error": problems[0]}
    cmd = str((entries.get(model) or {}).get("cmd", ""))
    if not cmd:
        return {"error": f"{swap_config} has no command for {model}"}
    binary, gguf = provenance.parse_server_cmd(cmd)
    file = provenance.gguf_fingerprint(gguf) if gguf else {"error": "the command names no model file (-m)"}
    return {"model_file": file, "server": version(binary)}
