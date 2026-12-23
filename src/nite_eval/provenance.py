"""Record what produced a run, so two runs' scores can be compared honestly.

A run stored its config and nothing else. The same model name has meant
different llama.cpp builds (qwen3.8-27b needs >= cd26896c1, bonsai2 runs on a
separate PrismML fork, qwen4-35b-a3b on its own build), different GGUF files
after a re-download, and different harness commits, and none of that was
recorded. When a score moved, there was no way to tell a model change from a
harness, build, judge or sandbox change.

collect_provenance() captures, best effort:
  - harness: git commit, branch, whether tracked files were modified
  - targets: per local model, the llama-swap command line, the server binary's
    `--version`, and the GGUF's size, mtime and a fingerprint
  - judges: the server binary's `--version`, the GGUF fingerprints, and what
    each running judge reports at /props
  - sandbox images: the local image ID for each coding image
  - the scoring epoch and the Python version

Nothing here can fail a run: every probe that errors records the error instead.

The GGUF fingerprint is sha256 over the file size plus its first and last
1 MiB. Hashing a 20 GB file every night would take minutes; the head holds the
GGUF header and tensor index, which change with any requantisation, and the
tail plus size catch a truncated or swapped file. It identifies a file, it does
not verify one.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import yaml

# Bump this when a change makes new scores incomparable with old ones: a new
# scoring rule, a changed rubric or judge prompt, a task rewritten in place, a
# different default for averaging or failure handling. Runs from different
# epochs must not be ranked against each other. NULL in the DB means the run
# predates this field.
#
# 1: 2026-12-06, the first recorded epoch. Runs before it carry no epoch and
#    are not known to share one; compare them with care.
# 2: 2026-12-12, research_wine_medium_01 rewritten in place: verdicts removed
#    from its fixtures, one contradicting fact planted, `grounding` and
#    `contradiction_handling` added and the other weights cut to fit; and
#    agentic_brain_easy_01 the same way (an earlier decision planted in its
#    search results). Research, agentic and the composite move for every model.
# 3: 2026-12-12, research/planning/agentic judges see every turn. Prose of 300+
#    chars written alongside an earlier tool call is added, labelled by turn,
#    before the final answer (judge_text.py). Moves any model that writes
#    before calling tools; coding and single-turn answers are unchanged.
# 4: 2026-12-15, llama-server's prompt cache turned off on every target model
#    (`--no-cache-prompt` in the gitignored llama_swap_config.yaml, enforced by
#    config_check.check_prompt_cache_off). With it on, an answer depended on the
#    tasks run before it: qwen3.8 on planning_finance_hard_01 made 14 tool calls
#    alone and 0 after two other planning tasks (P1, 2026-12-14). Turning it off
#    changes generation on every task, so every model's scores move; one coding
#    cell went 0.675 -> 0.058 on one run. The judges are unchanged.
# 5: 2026-12-18, planning phase 3: planning_artemis_medium_01 and
#    planning_brain_hard_01 added. Tasks 15 -> 17, so planning and the
#    composite move for every model. Held until epoch 4, because with the prompt
#    cache on, adding tasks changed the order and moved unrelated tasks' scores.
#    Also in epoch 5: the Hermes parser trims a surplus closing brace
#    (hermes_parser._trim_surplus_closing_braces). A call it rescues used to be
#    retried, or dropped unrecorded beside a call that parsed, so the
#    conversation changes from that turn. In the 40-cell planning re-pilot
#    run-20261219-161340 it changed 2 cells, both qwen4 builds; outside planning
#    its effect is first measured on the first epoch-5 nightly.
# 6: 2026-12-21, the judges are seeded and their prompt cache is off. With
#    `judge.seed: 1` each request's seed is 1 + sample * 3 + (attempt - 1), so
#    the three averaged samples draw from seeds 1, 4 and 7 (retries 2-3, 5-6,
#    8-9) and a judged row repeats: two re-score passes of run-20261218-060112
#    matched on 353 of 353 judged rows, and seed 1 matched across a judge-server
#    restart. Every judged row's draw changes: 1 of 306 rubric rows matched that
#    night as stored, and model means moved by up to 0.017. The judges start with
#    --no-cache-prompt, as in every judge pass measured. The score parser reads a
#    bold "Score:" label with the digit after it, so a sample in that shape scores
#    instead of being dropped. Coding containers normalise loopback ports, Go heap
#    pointers, Go TempDir names, /proc's link count, slog JSON clocks and Deno's
#    SQLite side files, and coding_artemis_medium_01 pins PYTHONHASHSEED=0; a
#    coding cell that hit one of these takes a different, repeatable path.
# 7: 2026-12-23, cut-over 1. The judge runs with reasoning off (run_nightly.sh
#    passes --reasoning off --reasoning-budget 0 and each request sends
#    enable_thinking false) and judge.max_tokens is 256, down from 2048. A
#    judgment that yields no score is a failure counted by kind on its row
#    (details["failed_judgments"]: overflow, truncated, unparsable, transport,
#    empty, checklist_length; a regex-fallback score is counted as label), and
#    run health marks a run unhealthy above 2% of judge calls. Flow-Judge is
#    retired: RewardAnything judges every rubric criterion, which moves
#    agentic_wine_medium_01's reasoning_quality and practical_output. A task
#    with an unknown scoring method, or a tool_args_match without
#    args_must_contain, fails to load. A conversation that ends without an
#    answer fails as non_answer:<kind> (empty, tool_call_fragment, no_work)
#    instead of being judged. Hidden suites score from the test runner's own
#    report, per test named in environment.hidden_tests; a test skipped or not
#    run counts as not passed. agentic_mcp_hard_01's correct_fix requires
#    auth_type oauth2; coding_mcp_easy_01, coding_artemis_medium_01,
#    planning_wine_easy_01 and agentic_wine_medium_01 change their prompt,
#    suite or fixtures, and coding_mcp_hard_01's suite renames its helpers.
#    agentic_mcp_hard_01 is in_composite: false, so agentic is over 4 tasks and
#    the composite over 16 of 17. Not in epoch 7: the judge stays at
#    --ctx-size 4,096. 16,384 with start-up checks and a 30,240-character code
#    cap was measured as pass 3 on 2026-12-22 and held out: it met six of its
#    seven preregistered checks, and on K4b (Pearson r of score with code size,
#    whole cells passing 90% of hidden tests) it gave +0.421 against the
#    base's -0.227, where the bar asked for a smaller magnitude.
SCORING_EPOCH = 7

_FINGERPRINT_CHUNK = 1 << 20
_VERSION_TIMEOUT_S = 15
_PROPS_TIMEOUT_S = 5
_PROPS_KEYS = ("model_path", "build_info", "n_ctx", "total_slots", "chat_template_hash")


def gguf_fingerprint(path: str | Path) -> dict[str, Any]:
    """Size, mtime and a cheap content fingerprint of a model file."""
    p = Path(path)
    try:
        st = p.stat()
        h = hashlib.sha256(str(st.st_size).encode())
        with p.open("rb") as f:
            h.update(f.read(_FINGERPRINT_CHUNK))
            if st.st_size > 2 * _FINGERPRINT_CHUNK:
                f.seek(-_FINGERPRINT_CHUNK, os.SEEK_END)
                h.update(f.read(_FINGERPRINT_CHUNK))
        return {
            "path": str(p),
            "size": st.st_size,
            "mtime": int(st.st_mtime),
            "fingerprint": h.hexdigest()[:16],
        }
    except OSError as e:
        return {"path": str(p), "error": str(e)}


def binary_version(path: str | None) -> dict[str, Any]:
    """What `<binary> --version` prints. llama-server writes it to stderr."""
    if not path:
        return {"error": "no binary configured"}
    try:
        proc = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=_VERSION_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return {"path": path, "error": str(e)}
    text = (proc.stdout + proc.stderr).strip()
    # Keep the lines that identify the build; drop CUDA device enumeration.
    lines = [ln for ln in text.splitlines() if ln.startswith(("version", "built with"))] or text.splitlines()[:3]
    return {"path": path, "version": "\n".join(lines)}


def parse_server_cmd(cmd: str) -> tuple[str | None, str | None]:
    """(binary, gguf) from a llama-swap `cmd`, skipping an `env VAR=...` prefix."""
    tokens = cmd.split()
    i = 0
    if tokens and tokens[0] == "env":
        i = 1
        while i < len(tokens) and "=" in tokens[i] and not tokens[i].startswith("-"):
            i += 1
    binary = tokens[i] if i < len(tokens) else None
    gguf = None
    for j, tok in enumerate(tokens):
        if tok in ("-m", "--model") and j + 1 < len(tokens):
            gguf = tokens[j + 1]
            break
    return binary, gguf


def harness_info(repo_dir: str | Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo_dir), *args], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e)}


def judge_props(base_url: str) -> dict[str, Any]:
    """What a running llama-server judge says about itself."""
    url = base_url.rstrip("/").removesuffix("/v1") + "/props"
    try:
        with urllib.request.urlopen(url, timeout=_PROPS_TIMEOUT_S) as resp:  # noqa: S310 - local judge URL from config
            data = json.loads(resp.read().decode())
    except Exception as e:  # noqa: BLE001 - best effort
        return {"url": url, "error": str(e)}
    out: dict[str, Any] = {"url": url}
    for key in _PROPS_KEYS:
        if key in data:
            out[key] = data[key]
    settings = data.get("default_generation_settings") or {}
    if "n_ctx" in settings and "n_ctx" not in out:
        out["n_ctx"] = settings["n_ctx"]
    return out


def sandbox_image_ids(images: set[str] | list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for image in sorted(images):
        try:
            proc = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Id}}", image],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            out[image] = proc.stdout.strip() if proc.returncode == 0 else f"error: {proc.stderr.strip()[:200]}"
        except (OSError, subprocess.SubprocessError) as e:
            out[image] = f"error: {e}"
    return out


def collect_provenance(
    *,
    repo_dir: str | Path,
    swap_config: str | Path | None,
    local_models: list[str],
    judge_cfg: dict | None = None,
    sandbox_images: set[str] | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Everything that can change a score without the config changing."""
    env = dict(os.environ if env is None else env)
    prov: dict[str, Any] = {
        "scoring_epoch": SCORING_EPOCH,
        "harness": harness_info(repo_dir),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }

    # Targets, from the live llama-swap config. The same binary is usually
    # shared by several models, so each is probed once.
    targets: dict[str, Any] = {}
    versions: dict[str, dict[str, Any]] = {}
    swap_models: dict[str, Any] = {}
    if swap_config and Path(swap_config).exists():
        try:
            swap_models = (yaml.safe_load(Path(swap_config).read_text()) or {}).get("models") or {}
        except yaml.YAMLError as e:
            prov["swap_config_error"] = str(e)
    for name in local_models:
        entry = swap_models.get(name) or {}
        cmd = " ".join(str(entry.get("cmd", "")).split())
        if not cmd:
            targets[name] = {"error": "not in llama-swap config"}
            continue
        binary, gguf = parse_server_cmd(cmd)
        if binary and binary not in versions:
            versions[binary] = binary_version(binary)
        targets[name] = {
            "cmd": cmd,
            "server": versions.get(binary or "", {"error": "no binary in cmd"}),
            "gguf": gguf_fingerprint(gguf) if gguf else {"error": "no -m in cmd"},
        }
    prov["targets"] = targets

    # Judges: the binary run_nightly.sh starts them with, their GGUFs, and what
    # the running servers report.
    judge_bin = env.get("JUDGE_LLAMA_SERVER_BIN") or env.get("LLAMA_SERVER_BIN")
    judges: dict[str, Any] = {"server": binary_version(judge_bin) if judge_bin else {"error": "not set"}}
    model_dir = env.get("JUDGE_MODEL_DIR")
    if model_dir:
        for label, key, default in (
            ("reward", "REWARD_MODEL_FILE", "RewardAnything-8B-v1.Q6_K.gguf"),
            ("flow", "FLOW_MODEL_FILE", "Flow-Judge-v0.1.Q6_K.gguf"),
        ):
            judges[label] = gguf_fingerprint(Path(model_dir) / env.get(key, default))
    jc = judge_cfg or {}
    for label, key in (("reward_props", "reward_anything_url"), ("flow_props", "flow_judge_url")):
        url = jc.get(key) or jc.get("base_url")
        if url:
            judges[label] = judge_props(url)
    if jc.get("frontier"):
        judges["frontier"] = {k: v for k, v in jc["frontier"].items() if k != "api_key"}
    prov["judges"] = judges

    if sandbox_images:
        prov["sandbox_images"] = sandbox_image_ids(sandbox_images)

    return prov


def provenance_drift(old: dict | None, new: dict | None) -> list[str]:
    """Differences between two provenance records that would make scores incomparable."""
    if not old or not new:
        return []
    drift: list[str] = []
    if old.get("scoring_epoch") != new.get("scoring_epoch"):
        drift.append(f"scoring epoch {old.get('scoring_epoch')} -> {new.get('scoring_epoch')}")
    oc = (old.get("harness") or {}).get("commit")
    nc = (new.get("harness") or {}).get("commit")
    if oc and nc and oc != nc:
        drift.append(f"harness commit {oc[:10]} -> {nc[:10]}")
    for name, o in (old.get("targets") or {}).items():
        n = (new.get("targets") or {}).get(name)
        if not n:
            continue
        ov = (o.get("server") or {}).get("version")
        nv = (n.get("server") or {}).get("version")
        if ov and nv and ov != nv:
            drift.append(f"{name}: server build changed")
        of = (o.get("gguf") or {}).get("fingerprint")
        nf = (n.get("gguf") or {}).get("fingerprint")
        if of and nf and of != nf:
            drift.append(f"{name}: GGUF changed")
    for image, oid in (old.get("sandbox_images") or {}).items():
        nid = (new.get("sandbox_images") or {}).get(image)
        if nid and oid != nid:
            drift.append(f"sandbox image {image} changed")
    return drift
