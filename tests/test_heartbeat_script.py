"""scripts/lib/heartbeat.sh: which URL each outcome pings, and that it never fails the run."""

import os
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

LIB = Path(__file__).resolve().parent.parent / "scripts" / "lib" / "heartbeat.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _run(tmp_path, script, env=None, curl_exit=0):
    # A fake curl on PATH records the URL it was given instead of calling out.
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    log = tmp_path / "curl.log"
    fake = bindir / "curl"
    fake.write_text(
        textwrap.dedent(f"""\
        #!/usr/bin/env bash
        for a in "$@"; do last="$a"; done
        echo "$last" >> {log}
        exit {curl_exit}
        """)
    )
    fake.chmod(0o755)
    full_env = {"PATH": f"{bindir}:{os.environ['PATH']}"}
    full_env.update(env or {})
    proc = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; . "{LIB}"; {script}'],
        env=full_env,
        capture_output=True,
        text=True,
        check=False,
    )
    urls = log.read_text().split() if log.exists() else []
    return proc, urls


def test_no_url_means_no_ping(tmp_path):
    proc, urls = _run(tmp_path, "heartbeat_ping start; heartbeat_finish 0; heartbeat_finish 3")
    assert proc.returncode == 0
    assert urls == []


def test_success_and_failure_urls(tmp_path):
    env = {"NITE_HEARTBEAT_URL": "https://hc.example/abc/"}
    proc, urls = _run(tmp_path, "heartbeat_finish 0; heartbeat_finish 3", env)
    assert proc.returncode == 0
    assert urls == ["https://hc.example/abc", "https://hc.example/abc/fail"]


def test_start_ping_is_opt_in(tmp_path):
    env = {"NITE_HEARTBEAT_URL": "https://hc.example/abc"}
    _, urls = _run(tmp_path, "heartbeat_ping start", env)
    assert urls == []
    _, urls = _run(tmp_path, "heartbeat_ping start", {**env, "NITE_HEARTBEAT_START": "1"})
    assert urls == ["https://hc.example/abc/start"]


def test_unreachable_monitor_does_not_fail_the_caller(tmp_path):
    env = {"NITE_HEARTBEAT_URL": "https://hc.example/abc"}
    proc, _ = _run(tmp_path, "heartbeat_finish 0; echo still-here", env, curl_exit=7)
    assert proc.returncode == 0
    assert "still-here" in proc.stdout
    assert "heartbeat ping (success) failed" in proc.stderr


SCHEDULED = LIB.parent.parent / "nightly_scheduled.sh"


def _scheduled_repo(tmp_path, branch="main"):
    """A throwaway checkout holding only the scripts, enough for the preflight checks."""
    repo = tmp_path / "repo"
    (repo / "scripts" / "lib").mkdir(parents=True)
    shutil.copy(SCHEDULED, repo / "scripts" / "nightly_scheduled.sh")
    shutil.copy(LIB, repo / "scripts" / "lib" / "heartbeat.sh")
    # A stand-in run_nightly.sh, so a run that passes preflight is visible.
    stub = repo / "scripts" / "run_nightly.sh"
    stub.write_text("#!/usr/bin/env bash\necho RUN_NIGHTLY_CALLED\n")
    stub.chmod(0o755)
    (repo / "tracked.txt").write_text("v1\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q", "-b", branch], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    return repo


def _run_scheduled(tmp_path, repo):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    log = tmp_path / "curl.log"
    fake = bindir / "curl"
    fake.write_text(f'#!/usr/bin/env bash\nfor a in "$@"; do last="$a"; done\necho "$last" >> {log}\n')
    fake.chmod(0o755)
    env = {
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "NITE_HEARTBEAT_URL": "https://hc.example/abc",
        "NITE_PULL": "0",
    }
    proc = subprocess.run(
        ["bash", str(repo / "scripts" / "nightly_scheduled.sh")], env=env, capture_output=True, text=True, check=False
    )
    urls = log.read_text().split() if log.exists() else []
    return proc, urls


def test_scheduled_refuses_wrong_branch(tmp_path):
    repo = _scheduled_repo(tmp_path, branch="experiment")
    proc, urls = _run_scheduled(tmp_path, repo)
    assert proc.returncode == 1
    assert "expected 'main'" in proc.stdout
    assert "RUN_NIGHTLY_CALLED" not in proc.stdout
    assert urls == ["https://hc.example/abc/fail"]


def test_scheduled_refuses_dirty_checkout(tmp_path):
    repo = _scheduled_repo(tmp_path)
    (repo / "tracked.txt").write_text("edited\n")
    proc, urls = _run_scheduled(tmp_path, repo)
    assert proc.returncode == 1
    assert "uncommitted changes" in proc.stdout
    assert urls == ["https://hc.example/abc/fail"]


def test_scheduled_runs_clean_checkout_and_logs(tmp_path):
    repo = _scheduled_repo(tmp_path)
    proc, urls = _run_scheduled(tmp_path, repo)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "RUN_NIGHTLY_CALLED" in proc.stdout
    # The wrapper leaves the run's own pings to run_nightly.sh.
    assert urls == []
    logs = list((repo / "results").glob("nightly-*.log"))
    assert len(logs) == 1
