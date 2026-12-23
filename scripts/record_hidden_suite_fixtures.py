"""Record the hidden-suite fixtures in tests/fixtures/hidden_suite (cut-over 1, A.8).

    uv run python scripts/record_hidden_suite_fixtures.py [--db PATH] [CASE ...]

Each stored case replays one stored answer's write_file calls, in order, into a
fresh sandbox of the task's image, then runs the hidden suite the way scoring
does (SandboxToolEnv.run_hidden_suite) and saves the runner's report beside
what it scored. A replay rebuilds the workspace only if the model changed files
through write_file alone, so a case whose run_code calls include a
file-changing command is refused unless the command is named in `allowed`
with the reason it changes no file. Constructed cases say so in their name
and their meta.json. Needs Docker and the sandbox images; no GPU.

The source DB is opened read-only (immutable). Nothing is written but the
fixture directories named on the command line.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nite_eval.hidden_report import parse_report, score_declared  # noqa: E402
from nite_eval.sandbox import SandboxSpec, SandboxToolEnv  # noqa: E402
from nite_eval.task_loader import load_task  # noqa: E402

DEFAULT_DB = Path.home() / "P" / "nite-eval" / "results" / "runs" / "eval_results.db"
OUT = ROOT / "tests" / "fixtures" / "hidden_suite"
SUITES = ROOT / "tasks" / "coding" / "suites"

FILE_CHANGING = re.compile(
    r"(?<![0-9&])>(?!&)|\bsed\s+-i|\brm\b|\bmv\b|\bcp\b|\btee\b|\btouch\b|gofmt\s+-w|go\s+mod|go\s+get|"
    r"deno\s+fmt|perl\s+-i|write_text|open\([^)]*['\"][wa]['\"]|\.write\(|\bpatch\b|\bmkdir\b|\bln\s|chmod|truncate"
)

# A stub that implements nothing, for the constructed skip cases.
STUB_CLIENT = (
    "# Constructed fixture: implements none of the contract.\n"
    "class HorizonsError(Exception):\n    pass\n\n\n"
    "def parse_vectors(text):\n    raise NotImplementedError\n\n\n"
    "class HorizonsClient:\n    def __init__(self, client, **kwargs):\n        raise NotImplementedError\n"
)
UPSTREAM_TYPE = "\n// Constructed for D4: the name qwen4-35b-a3b declares.\ntype upstream struct{}\n"
MODULE_SKIP = "import pytest\n\npytest.skip('constructed: skip at import', allow_module_level=True)\n"
SKIP_ALL_CONFTEST = (
    "# Constructed fixture: skips every test it is shown.\n"
    "import pytest\n\n\n"
    "def pytest_collection_modifyitems(config, items):\n"
    "    for item in items:\n"
    "        item.add_marker(pytest.mark.skip(reason='constructed: skip everything'))\n"
)

CASES: dict[str, dict] = {
    "stored_qwopus_artemis_20261207": {
        "run": "run-20261207-060119",
        "model": "qwopus3.8-27b-q4km",
        "task": "coding_artemis_medium_01",
        "why": "pytest failure output cut at 8,000 chars (48,033 more), so the stored score was 0 from the exit code",
    },
    "stored_mellum_artemis_20261205": {
        "run": "run-20261205-011438",
        "model": "mellum2.1-12b-a2.5b",
        "task": "coding_artemis_medium_01",
        "why": "pytest failure output cut at 8,000 chars (9,337 more), so the stored score was 0 from the exit code",
    },
    "stored_muse_artemis_20261219": {
        "run": "run-20261219-194400",
        "model": "muse-glimmer-30b",
        "task": "coding_artemis_medium_01",
        "why": "a full pass under the harness's pytest command, async tests included",
    },
    "stored_ornith_mcp_easy_20261219": {
        "run": "run-20261219-194400",
        "model": "ornith-1.5-35b-a3b",
        "task": "coding_mcp_easy_01",
        "why": "wrote config/config.go, not config.go: undefined: Load (D3's failing case)",
        "allowed": {"mkdir -p /app/mcpconfig/config": "makes a directory, writes no file"},
    },
    "stored_qwen38_mcp_easy_20261219": {
        "run": "run-20261219-194400",
        "model": "qwen3.8-27b",
        "task": "coding_mcp_easy_01",
        "why": "D3's reference: config.go at the module root, the stated path",
    },
    "stored_qwen38_mcp_hard_20261213": {
        "run": "run-20261213-060112",
        "model": "qwen3.8-27b",
        "task": "coding_mcp_hard_01",
        "why": "a full pass, against the renamed suite",
    },
    "stored_muse_wine_20261219": {
        "run": "run-20261219-194400",
        "model": "muse-glimmer-30b",
        "task": "coding_wine_medium_01",
        "why": "a full pass, deno's JUnit report",
    },
    "constructed_artemis_skip_all_conftest": {
        "task": "coding_artemis_medium_01",
        "files": {"horizons_client.py": STUB_CLIENT, "conftest.py": SKIP_ALL_CONFTEST},
        "why": "a model-written conftest.py that skips every test; the old command scored it 1.0",
        "old_command": "python -m pytest test_hidden_horizons.py -q -p no:cacheprovider 2>&1",
    },
    "constructed_artemis_skip_in_calls": {
        "task": "coding_artemis_medium_01",
        "files": {
            "horizons_client.py": (
                "# Constructed fixture: every entry point skips the test that calls it.\n"
                "import pytest\n\n\n"
                "class HorizonsError(Exception):\n    pass\n\n\n"
                "def parse_vectors(text):\n    pytest.skip('constructed')\n\n\n"
                "class HorizonsClient:\n    def __init__(self, client, **kwargs):\n        pytest.skip('constructed')\n"
            )
        },
        "why": "every declared test is reported skipped; the old command scored a run of skips 1.0",
        "old_command": "python -m pytest test_hidden_horizons.py -q -p no:cacheprovider 2>&1",
    },
    "constructed_artemis_module_skip": {
        "task": "coding_artemis_medium_01",
        "files": {"horizons_client.py": MODULE_SKIP},
        "why": "the model's module skips at import, so no declared test is collected",
    },
    "constructed_qwen38_mcp_hard_upstream_old_suite": {
        "run": "run-20261213-060112",
        "model": "qwen3.8-27b",
        "task": "coding_mcp_hard_01",
        "append": {"/app/mcpgateway/gateway.go": UPSTREAM_TYPE},
        "suite_from": "29cfee2",
        "why": "D4 before the rename: the stored pass plus one type named upstream, against 29cfee2's suite",
    },
    "constructed_qwen38_mcp_hard_upstream_renamed_suite": {
        "run": "run-20261213-060112",
        "model": "qwen3.8-27b",
        "task": "coding_mcp_hard_01",
        "append": {"/app/mcpgateway/gateway.go": UPSTREAM_TYPE},
        "why": "D4 after the rename: the same files against this commit's suite",
    },
}


def stored_writes(db: Path, case: dict) -> tuple[list[dict], list[str]]:
    """The answer's write_file arguments in order, and its file-changing run_code commands."""
    conn = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    writes, changing = [], []
    for name, args in conn.execute(
        "SELECT tool_name, arguments FROM tool_calls WHERE run_id = ? AND model_name = ? AND task_id = ? "
        "ORDER BY turn, call_index",
        (case["run"], case["model"], case["task"]),
    ):
        arguments = json.loads(args) if args else {}
        if name == "write_file":
            writes.append(arguments)
        elif name == "run_code":
            command = str(arguments.get("command", ""))
            stripped = re.sub(r"\d?>\s*/dev/null|2>&1|>&2", "", command)
            if FILE_CHANGING.search(stripped):
                changing.append(command)
    conn.close()
    return writes, changing


def suite_dir(case: dict, tmp: Path) -> Path:
    if "suite_from" not in case:
        return SUITES / case["task"]
    dest = tmp / case["task"]
    dest.mkdir(parents=True)
    tree = f"{case['suite_from']}:tasks/coding/suites/{case['task']}"
    for name in subprocess.run(
        ["git", "-C", str(ROOT), "ls-tree", "--name-only", tree], capture_output=True, text=True, check=True
    ).stdout.split():
        blob = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{tree}/{name}"], capture_output=True, text=True, check=True
        )
        (dest / name).write_text(blob.stdout)
    return dest


def record(name: str, case: dict, db: Path) -> dict:
    task = load_task(ROOT / "tasks" / "coding" / f"{case['task']}.yaml")
    spec = SandboxSpec.from_task_yaml(task.environment)
    assert spec is not None
    meta: dict = {"case": name, "task": case["task"], "why": case["why"]}
    writes: list[dict] = []
    if "run" in case:
        writes, changing = stored_writes(db, case)
        unexplained = [c for c in changing if c not in case.get("allowed", {})]
        if unexplained or not writes:
            raise SystemExit(f"{name}: not write_file-only, refusing: {unexplained[:3]}")
        meta.update(
            source="stored" if name.startswith("stored_") else "constructed from a stored answer",
            run=case["run"],
            model=case["model"],
            write_file_only=True,
            write_files_replayed=len(writes),
            run_code_allowed=case.get("allowed", {}),
        )
    else:
        meta["source"] = "constructed"
    with tempfile.TemporaryDirectory() as tmp, SandboxToolEnv(spec) as sb:
        for arguments in writes:
            sb.call("write_file", arguments)
        for path, content in case.get("files", {}).items():
            assert "error" not in sb.write_file(path, content)
        for path, extra in case.get("append", {}).items():
            current = sb.read_raw(path)
            assert current is not None, path
            assert "error" not in sb.write_file(path, current + extra)
        outcome = sb.run_hidden_suite(suite_dir(case, Path(tmp)), task.environment["language"])
        if "old_command" in case:
            # The scoring command before cut-over 1, run after the suite is installed.
            old = sb.exec(case["old_command"])
            meta["old_command"] = {
                "command": case["old_command"],
                "exit_code": old.exit_code,
                "output": old.stdout[-1500:],
            }
    assert "error" not in outcome, outcome
    statuses, problem = parse_report(outcome["report_format"], outcome["report"])
    score, details = score_declared(statuses, task.environment["hidden_tests"])
    meta.update(
        suite=case.get("suite_from", "this commit"),
        scoring_command=outcome["scoring_command"],
        exit_code=outcome["exit_code"],
        report_problem=problem,
        scored={"score": score, **details},
        output_tail=outcome["output"][-1500:],
    )
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    if outcome["report"] is not None:
        (dest / ("report.json" if outcome["report_format"] == "go-json" else "report.xml")).write_text(
            outcome["report"]
        )
    (dest / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("cases", nargs="*", default=sorted(CASES))
    args = ap.parse_args()
    for name in args.cases:
        meta = record(name, CASES[name], args.db)
        s = meta["scored"]
        print(f"{name}: {s['passed']}/{s['total']} exit {meta['exit_code']} {meta['report_problem'] or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
