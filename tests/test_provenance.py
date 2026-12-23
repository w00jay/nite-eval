"""Run provenance: what produced a run is recorded, shown and compared."""

from __future__ import annotations

import importlib.util
import os
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from nite_eval.provenance import (
    SCORING_EPOCH,
    collect_provenance,
    gguf_fingerprint,
    parse_server_cmd,
    provenance_drift,
)
from nite_eval.report import generate_report
from nite_eval.results_db import ResultsDB

_GATE = Path(__file__).resolve().parents[1] / "scripts" / "check_determinism_gate.py"
_spec = importlib.util.spec_from_file_location("check_determinism_gate_prov", _GATE)
assert _spec and _spec.loader
gate = importlib.util.module_from_spec(_spec)
sys.modules["check_determinism_gate_prov"] = gate
_spec.loader.exec_module(gate)


def test_parse_cmd_skips_env_prefix():
    cmd = (
        "env CUDA_VISIBLE_DEVICES=GPU-abc /opt/llama.cpp/build/bin/llama-server "
        "-m /models/a.gguf --port ${PORT} -ngl 999"
    )
    assert parse_server_cmd(cmd) == ("/opt/llama.cpp/build/bin/llama-server", "/models/a.gguf")
    assert parse_server_cmd("/bin/llama-server --model /m.gguf") == ("/bin/llama-server", "/m.gguf")
    assert parse_server_cmd("/bin/llama-server -hf org/repo") == ("/bin/llama-server", None)


def test_fingerprint_changes_with_content_and_reports_missing(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"GGUF" + os.urandom(3 << 20))
    a = gguf_fingerprint(f)
    assert a["size"] == f.stat().st_size and len(a["fingerprint"]) == 16
    with f.open("r+b") as fh:
        fh.seek(-10, os.SEEK_END)
        fh.write(b"0123456789")
    assert gguf_fingerprint(f)["fingerprint"] != a["fingerprint"]
    assert "error" in gguf_fingerprint(tmp_path / "missing.gguf")


def _fake_server(tmp_path: Path, version: str) -> Path:
    b = tmp_path / "llama-server"
    b.write_text(f"#!/usr/bin/env bash\necho 'version: {version}' >&2\necho 'built with cc' >&2\n")
    b.chmod(0o755)
    return b


def test_collect_provenance_from_swap_config(tmp_path):
    server = _fake_server(tmp_path, "7001 (abc1234)")
    gguf = tmp_path / "a.gguf"
    gguf.write_bytes(b"GGUF" + b"x" * 1000)
    swap = tmp_path / "swap.yaml"
    swap.write_text(
        "models:\n"
        "  a:\n"
        f"    cmd: >\n      env CUDA_VISIBLE_DEVICES=GPU-1\n      {server}\n      -m {gguf}\n      --port ${{PORT}}\n"
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    (repo / "f").write_text("1")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)

    prov = collect_provenance(
        repo_dir=repo,
        swap_config=swap,
        local_models=["a", "not-configured"],
        judge_cfg={},
        env={"LLAMA_SERVER_BIN": str(server), "JUDGE_MODEL_DIR": str(tmp_path)},
    )
    assert prov["scoring_epoch"] == SCORING_EPOCH
    assert prov["harness"]["branch"] == "main" and prov["harness"]["dirty"] is False
    a = prov["targets"]["a"]
    assert a["server"]["version"].startswith("version: 7001 (abc1234)")
    assert a["gguf"]["path"] == str(gguf)
    assert prov["targets"]["not-configured"] == {"error": "not in llama-swap config"}
    assert prov["judges"]["server"]["version"].startswith("version: 7001")
    # Judge GGUFs that are not there are recorded as errors, not raised.
    assert "error" in prov["judges"]["reward"]


def _prov(commit="aaaa", build="version: 1", fp="f1", epoch=SCORING_EPOCH):
    return {
        "scoring_epoch": epoch,
        "harness": {"commit": commit, "branch": "main", "dirty": False},
        "targets": {
            "m": {
                "server": {"version": build},
                "gguf": {"path": "/m/a.gguf", "size": 2**30, "fingerprint": fp},
            }
        },
        "judges": {"server": {"version": "version: 1"}},
        "python": "3.12",
        "platform": "Linux",
    }


def test_drift_names_what_changed():
    assert provenance_drift(_prov(), _prov()) == []
    drift = provenance_drift(_prov(), _prov(commit="bbbb", build="version: 2", fp="f2"))
    assert "harness commit aaaa -> bbbb" in drift
    assert "m: server build changed" in drift
    assert "m: GGUF changed" in drift
    assert provenance_drift(None, _prov()) == []


def test_db_stores_provenance_and_report_shows_it():
    db = ResultsDB(tempfile.mktemp(suffix=".db"))
    db.create_run("run-1", ["m"], {"x": 1}, provenance=_prov())
    db.register_tasks("run-1", ["m"], [("t1", "research", "easy")])
    prov, epoch = db.get_run_provenance("run-1")
    assert prov["harness"]["commit"] == "aaaa" and epoch == SCORING_EPOCH
    report = generate_report(db, "run-1")
    assert f"**Harness:** `aaaa` (main) · **Scoring epoch:** {SCORING_EPOCH}" in report
    assert "## Provenance" in report
    assert "| m | version: 1 | a.gguf | 1.0 GiB | `f1` |" in report


def test_report_for_old_run_says_provenance_unknown():
    db = ResultsDB(tempfile.mktemp(suffix=".db"))
    db.create_run("run-old", ["m"])
    db.register_tasks("run-old", ["m"], [("t1", "research", "easy")])
    report = generate_report(db, "run-old")
    assert "**Harness:** not recorded" in report
    assert "## Provenance" not in report


def test_determinism_gate_refuses_mixed_epochs():
    path = tempfile.mktemp(suffix=".db")
    db = ResultsDB(path)
    db.create_run("r1", ["m"], provenance=_prov())
    db.create_run("r2", ["m"], provenance=_prov(epoch=SCORING_EPOCH + 1))
    db.create_run("r3", ["m"], provenance=_prov(commit="cccc"))
    db.close()
    conn = sqlite3.connect(path)
    errors, _ = gate.mixed_provenance(conn, ["r1", "r2"])
    assert errors and "scoring epochs" in errors[0]
    errors, warnings = gate.mixed_provenance(conn, ["r1", "r3"])
    assert errors == []
    assert "runs come from 2 harness commits" in warnings


def test_the_current_epoch_has_its_note():
    # Every epoch is explained beside the constant, so a run's epoch can be read
    # back to what changed. A bump without its note fails here.
    source = (Path(__file__).resolve().parents[1] / "src" / "nite_eval" / "provenance.py").read_text()
    notes = source[: source.index("\nSCORING_EPOCH = ")]
    assert f"\n# {SCORING_EPOCH}: " in notes
    assert f"\n# {SCORING_EPOCH + 1}: " not in notes


def test_epoch_7_says_what_it_is_and_what_it_is_not():
    source = (Path(__file__).resolve().parents[1] / "src" / "nite_eval" / "provenance.py").read_text()
    note = source[source.index("\n# 7: ") : source.index("\nSCORING_EPOCH = ")]
    for part in ("reasoning off", "256", "RewardAnything", "Flow-Judge", "non_answer", "hidden_tests", "in_composite"):
        assert part in note, part
    assert "4,096" in note and "16,384" in note and "K4b" in note
