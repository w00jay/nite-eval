"""scripts/lib/card_lock.sh and its use in run_nightly.sh (cut-over 1, commit E).

By day the 3060 re-scores and the 3090 probes; those drivers hold
~/.local/state/nite-eval/locks/GPU-<first 8>.lock with flock. The nightly takes
the same files, waits up to 2 h, and fails loudly rather than sharing a card.
"""

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "scripts" / "lib" / "card_lock.sh"
NIGHTLY = ROOT / "scripts" / "run_nightly.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("flock") is None, reason="needs bash and flock"
)

JUDGE = "GPU-144ccc5f-0000-0000-0000-000000000000"
TARGET = "GPU-d5346770-0000-0000-0000-000000000000"


def _env(tmp_path: Path, **extra: str) -> dict:
    return {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "NITE_LOCK_WAIT": "1", **extra}


def _run(tmp_path: Path, script: str, **extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", f'set -euo pipefail; . "{LIB}"; {script}'],
        env=_env(tmp_path, **extra),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _locks(tmp_path: Path) -> Path:
    return tmp_path / ".local" / "state" / "nite-eval" / "locks"


def _hold(path: Path) -> subprocess.Popen:
    """Another job holding a card's lock: flock(2) on the same file, in one process,
    so killing it frees the lock (a `flock -c` would leave its child holding it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "import fcntl, sys, time; f = open(sys.argv[1], 'w'); fcntl.flock(f, fcntl.LOCK_EX); "
        "print('held', flush=True); time.sleep(30)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "held"
    return proc


def test_lock_path_is_the_drivers_path(tmp_path):
    proc = _run(tmp_path, f'card_lock_path "{JUDGE}"')
    assert proc.stdout == f"{_locks(tmp_path)}/GPU-144ccc5f.lock"


def test_takes_both_locks_and_creates_the_directory(tmp_path):
    assert not _locks(tmp_path).exists()
    proc = _run(tmp_path, f'take_card_locks "target={TARGET}" "judge={JUDGE}"; echo done')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().endswith("done")
    assert sorted(p.name for p in _locks(tmp_path).iterdir()) == ["GPU-144ccc5f.lock", "GPU-d5346770.lock"]
    assert "Card lock held: GPU-d5346770 (target)" in proc.stdout
    assert "Card lock held: GPU-144ccc5f (judge)" in proc.stdout


def test_the_same_card_twice_is_one_lock_not_a_deadlock(tmp_path):
    proc = _run(tmp_path, f'take_card_locks "target={JUDGE}" "judge={JUDGE}"; echo done')
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("Card lock held") == 1


@pytest.mark.parametrize("pair", ["judge=", "judge"])
def test_a_missing_uuid_is_an_error_naming_the_card(tmp_path, pair):
    proc = _run(tmp_path, f'take_card_locks "target={TARGET}" "{pair}"; echo done')
    assert proc.returncode == 1
    assert "done" not in proc.stdout
    assert "no GPU UUID for the judge card" in proc.stdout


def test_a_held_lock_times_out_loudly_naming_the_card(tmp_path):
    holder = _hold(_locks(tmp_path) / "GPU-144ccc5f.lock")
    try:
        start = time.monotonic()
        proc = _run(tmp_path, f'take_card_locks "target={TARGET}" "judge={JUDGE}"; echo done')
        assert time.monotonic() - start < 10
    finally:
        holder.kill()
        holder.wait()
    assert proc.returncode == 1
    assert "done" not in proc.stdout
    assert "card lock held: GPU-144ccc5f (judge)" in proc.stdout


def test_a_lock_freed_within_the_wait_is_taken(tmp_path):
    holder = _hold(_locks(tmp_path) / "GPU-144ccc5f.lock")
    subprocess.Popen(["bash", "-c", f"sleep 1; kill {holder.pid}"])
    proc = _run(tmp_path, f'take_card_locks "judge={JUDGE}"; echo done', NITE_LOCK_WAIT="20")
    holder.wait()
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_a_process_the_nightly_started_keeps_the_lock_until_it_stops(tmp_path):
    """The lock is on the open file, which every child inherits: llama-swap and the
    judge hold it too, so it is free only once cleanup has stopped them."""
    child = subprocess.Popen(
        ["bash", "-c", f'. "{LIB}"; take_card_locks "judge={JUDGE}" >/dev/null; sleep 30 >/dev/null & echo $!'],
        env=_env(tmp_path),
        stdout=subprocess.PIPE,
        text=True,
    )
    out, _ = child.communicate(timeout=30)
    sleeper = int(out.strip())
    proc = _run(tmp_path, f'take_card_locks "judge={JUDGE}"')
    assert proc.returncode == 1, "the started child still holds the lock"
    os.kill(sleeper, 9)
    time.sleep(0.2)
    assert _run(tmp_path, f'take_card_locks "judge={JUDGE}"').returncode == 0


def test_the_default_wait_is_two_hours(tmp_path):
    env = _env(tmp_path)
    del env["NITE_LOCK_WAIT"]
    proc = subprocess.run(
        ["bash", "-c", f'. "{LIB}"; echo "$NITE_LOCK_WAIT"'], env=env, capture_output=True, text=True, check=False
    )
    assert proc.stdout.strip() == "7200"


# --- run_nightly.sh takes them before it starts anything ---


def test_run_nightly_takes_the_target_and_judge_locks_once():
    text = NIGHTLY.read_text()
    calls = re.findall(r"^take_card_locks (.*)$", text, re.M)
    assert calls == ['"target=$TARGET_GPU_UUID" "judge=${REWARD_GPU_UUID:-$JUDGE_GPU_UUID}"']
    assert '. "$PROJECT_DIR/scripts/lib/card_lock.sh"' in text


def test_run_nightly_locks_after_the_gpu_check_and_before_any_server():
    text = NIGHTLY.read_text()
    lock = text.index("\ntake_card_locks ")
    assert text.index('echo "GPU assignment OK') < lock
    for later in (
        "Checking coding sandbox images",
        '"$LLAMA_SWAP" \\',
        'start_judge "$REWARD_MODEL"',
        "nite_eval.orchestrator",
    ):
        assert lock < text.index(later), later


def test_a_third_card_is_refused(tmp_path):
    third = "GPU-219f27f6-0000-0000-0000-000000000000"
    proc = _run(tmp_path, f'take_card_locks "target={TARGET}" "judge={JUDGE}" "spare={third}"')
    assert proc.returncode == 1
    assert "spare would be a third" in proc.stdout
