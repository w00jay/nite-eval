"""The pre-push scan: what a push would publish is checked before it leaves.

The repository is public and a push cannot be taken back, so the commits a push would send are read first: every
line they add, every path they touch and every message. They are checked against the tracked list of general
patterns and a local list of words that cannot be written in a public file.

Each sample below is put together from pieces, so that this file passes the scan it tests.
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "scripts" / "prepush_scan.py"
TRACKED = ROOT / "config" / "prepush_patterns.txt"
_spec = importlib.util.spec_from_file_location("prepush_scan", TOOL)
assert _spec and _spec.loader
scan = importlib.util.module_from_spec(_spec)
sys.modules["prepush_scan"] = scan
_spec.loader.exec_module(scan)

ZERO = "0" * 40
HOME_PATH = "/ho" + "me/somebody/notes.txt"
STEP = "S" + "41"
ENV = {
    **os.environ,
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, env=ENV, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo: Path, name: str, text: str, message: str = "a change") -> str:
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text)
    git(repo, "add", "--", name)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with one commit that `origin` already has."""
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    base = commit(r, "README.md", "hello\n", "start")
    git(r, "update-ref", "refs/remotes/origin/main", base)
    return r


def run(repo: Path, *args: str, stdin: str = "", local: Path | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(TOOL), "--patterns", str(TRACKED), "--local", str(local or repo / "no-such-file")]
    return subprocess.run([*cmd, *args], cwd=repo, env=ENV, input=stdin, capture_output=True, text=True)


def pushed(repo: Path, branch: str = "main") -> str:
    """The line git gives a pre-push hook for a branch the remote does not have yet."""
    return f"refs/heads/{branch} {git(repo, 'rev-parse', branch)} refs/heads/{branch} {ZERO}\n"


def test_a_clean_commit_passes_and_says_how_many_commits_it_read(repo: Path):
    commit(repo, "a.py", "x = 1\n")
    out = run(repo, "--hook", "origin", stdin=pushed(repo))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "1 commit" in out.stdout


def test_an_added_line_with_a_home_path_is_refused_and_the_commit_and_file_are_named(repo: Path):
    sha = commit(repo, "src/a.py", f"x = 1\nP = '{HOME_PATH}'\n")
    out = run(repo, "--hook", "origin", stdin=pushed(repo))
    assert out.returncode == 1
    assert sha[:7] in out.stdout and "src/a.py" in out.stdout and HOME_PATH in out.stdout


def test_a_message_with_a_step_number_is_refused(repo: Path):
    commit(repo, "a.py", "x = 1\n", f"Fix the leftovers of {STEP}")
    out = run(repo, "--hook", "origin", stdin=pushed(repo))
    assert out.returncode == 1 and "message" in out.stdout


def test_a_path_is_read_as_well_as_the_lines(repo: Path):
    commit(repo, "notes/HANDOF" + "F-1.md", "nothing private in here\n")
    assert run(repo, "--hook", "origin", stdin=pushed(repo)).returncode == 1


def test_a_line_added_and_then_removed_is_still_refused_because_the_history_is_what_is_sent(repo: Path):
    commit(repo, "a.py", f"P = '{HOME_PATH}'\n")
    commit(repo, "a.py", "P = 'elsewhere'\n")
    assert run(repo, "--hook", "origin", stdin=pushed(repo)).returncode == 1


def test_what_the_remote_already_has_is_not_read_again(repo: Path):
    old = commit(repo, "a.py", f"P = '{HOME_PATH}'\n")
    git(repo, "update-ref", "refs/remotes/origin/main", old)
    commit(repo, "a.py", f"P = '{HOME_PATH}'\nx = 2\n")  # the old line stays; only `x = 2` is added
    out = run(repo, "--hook", "origin", stdin=pushed(repo))
    assert out.returncode == 0, out.stdout
    assert "1 commit" in out.stdout


def test_a_line_added_in_a_merge_is_read(repo: Path):
    git(repo, "switch", "-q", "-c", "side")
    commit(repo, "b.py", "y = 1\n")
    git(repo, "switch", "-q", "main")
    commit(repo, "a.py", "x = 1\n")
    git(repo, "merge", "-q", "--no-ff", "--no-commit", "side")
    (repo / "b.py").write_text(f"y = 1\nP = '{HOME_PATH}'\n")
    git(repo, "add", "--", "b.py")
    git(repo, "commit", "-q", "-m", "merge side")
    out = run(repo, "--hook", "origin", stdin=pushed(repo))
    assert out.returncode == 1 and "b.py" in out.stdout


def test_a_deleted_branch_sends_nothing_and_every_pushed_ref_is_read(repo: Path):
    git(repo, "switch", "-q", "-c", "other")
    commit(repo, "a.py", f"P = '{HOME_PATH}'\n")
    gone = f"(delete) {ZERO} refs/heads/gone {git(repo, 'rev-parse', 'main')}\n"
    assert run(repo, "--hook", "origin", stdin=gone).returncode == 0
    assert run(repo, "--hook", "origin", stdin=gone + pushed(repo, "other")).returncode == 1


def test_a_range_can_be_given_by_hand(repo: Path):
    commit(repo, "a.py", f"P = '{HOME_PATH}'\n")
    assert run(repo, "--revs", "origin/main..main").returncode == 1
    assert run(repo, "--revs", "main..main").returncode == 0


def test_a_local_word_is_matched_in_any_case_and_as_plain_text(repo: Path, tmp_path: Path):
    local = tmp_path / "words"
    local.write_text("# words that are themselves private\n\nbox.name+1\n")
    commit(repo, "a.py", "host = 'BOX.NAME+1'\n")
    assert run(repo, "--hook", "origin", stdin=pushed(repo), local=local).returncode == 1
    assert run(repo, "--hook", "origin", stdin=pushed(repo)).returncode == 0  # the same push, with no local list
    commit(repo, "b.py", "host = 'boxxname+1'\n")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD~1")
    assert run(repo, "--hook", "origin", stdin=pushed(repo), local=local).returncode == 0  # the dot is not a wildcard


def test_no_local_list_is_said_out_loud(repo: Path):
    commit(repo, "a.py", "x = 1\n")
    assert "no local list" in run(repo, "--hook", "origin", stdin=pushed(repo)).stdout


def test_a_missing_or_empty_tracked_list_refuses_the_push(repo: Path, tmp_path: Path):
    commit(repo, "a.py", "x = 1\n")
    empty = tmp_path / "empty.txt"
    empty.write_text("# nothing\n")
    for patterns in (tmp_path / "absent.txt", empty):
        cmd = [sys.executable, str(TOOL), "--patterns", str(patterns), "--local", str(tmp_path / "none"), "--hook", "o"]
        out = subprocess.run(cmd, cwd=repo, env=ENV, input=pushed(repo), capture_output=True, text=True)
        assert out.returncode == 2, out.stdout


HITS = [
    "/ho" + "me/somebody/x",
    "/Us" + "ers/somebody/x",
    "GPU-" + "0a1b2c3d-4e5f-6a7b-8c9d-0e1f2a3b4c5d",
    "after " + "S" + "262b we",
    "PLAN" + " A.2",
    "the coordi" + "nator said",
    "HAND" + "OFF-1.md",
    "LOCAL" + "_PLAN/x",
    "PRE" + "REG-DRAFT.md",
    "Claude" + "-Session: x",
    "Co-authored" + "-by: x",
    "/tmp/cla" + "ude-1000/s/1/x",
    "192." + "168.1.20",
    "10." + "0.0.7",
    "100." + "101.4.9",
    "session" + "_01Ab23Cd45Ef67",
    "go und" + "er R3",
    "key = sk-" + "ant-api03-" + "Ab1_" * 6,
    "sk-" + "proj-" + "Ab1_" * 6,
    "token gh" + "p_" + "Ab12" * 9,
    "gh" + "s_" + "Ab12" * 9,
    "-----BEGIN " + "OPENSSH PRIVATE KEY-----",
    "-----BEGIN " + "PRIVATE KEY-----",
]
PASSES = [
    "# noqa: S310 - a local URL",
    "GPU-aaaaaaaa-0000-0000-0000-000000000000",
    "the lock is GPU-d5346770.lock",
    "a ferry operator",
    "~/models and build/bin",
    "version 10.2.1 of it",
    "HTTP/2 and S3 and SHA256",
    "results/stage-d/x",
    "a key begins sk-ant- and is long",
    "the ghp_ prefix of a token",
    "-----BEGIN PUBLIC KEY-----",
]


@pytest.mark.parametrize("text", HITS)
def test_the_tracked_list_catches(text: str):
    assert scan.first_hit(text, scan.load_patterns(TRACKED, None)) is not None


@pytest.mark.parametrize("text", PASSES)
def test_the_tracked_list_lets_through(text: str):
    assert scan.first_hit(text, scan.load_patterns(TRACKED, None)) is None


@pytest.mark.parametrize("path", [TRACKED, TOOL, Path(__file__), ROOT / ".github" / "workflows" / "ci.yml"])
def test_the_scan_and_its_own_files_pass_the_tracked_list(path: Path):
    patterns = scan.load_patterns(TRACKED, None)
    bad = [line for line in path.read_text().splitlines() if scan.first_hit(line, patterns)]
    assert bad == []


def test_every_tracked_pattern_compiles_and_none_is_so_wide_it_matches_a_plain_sentence():
    patterns = scan.load_patterns(TRACKED, None)
    assert len(patterns) >= 10
    assert scan.first_hit("The suite runs in parts and adds them up.", patterns) is None
    assert all(isinstance(p.regex, re.Pattern) for p in patterns)


@pytest.fixture
def remote(repo: Path, tmp_path: Path) -> Path:
    """A real remote for `repo`, in a folder: a push to it runs the installed hook."""
    bare = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", str(bare))
    git(repo, "update-ref", "-d", "refs/remotes/origin/main")
    git(repo, "remote", "add", "origin", str(bare))
    git(repo, "push", "-q", "origin", "main")
    return bare


def install(where: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(TOOL), "--install"], cwd=where, env=ENV, capture_output=True, text=True)


def push(where: Path, branch: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "push", "origin", branch], cwd=where, env=ENV, capture_output=True, text=True)


def test_installed_in_a_plain_clone_the_hook_refuses_a_real_push_and_lets_a_clean_one_through(repo: Path, remote: Path):
    assert install(repo).returncode == 0
    commit(repo, "a.py", "x = 1\n")
    assert push(repo, "main").returncode == 0
    commit(repo, "b.py", f"P = '{HOME_PATH}'\n")
    out = push(repo, "main")
    assert out.returncode != 0 and "b.py" in out.stdout + out.stderr
    assert git(remote, "rev-parse", "main") == git(repo, "rev-parse", "HEAD~1")  # the remote did not get it


def test_installed_in_a_linked_worktree_it_is_that_worktrees_hook_only(repo: Path, remote: Path, tmp_path: Path):
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "-q", "-b", "work", str(linked), "main")
    out = install(linked)
    assert out.returncode == 0, out.stdout + out.stderr
    commit(linked, "b.py", f"P = '{HOME_PATH}'\n")
    assert push(linked, "work").returncode != 0
    commit(repo, "c.py", f"P = '{HOME_PATH}'\n")
    assert push(repo, "main").returncode == 0  # the first worktree has no hook: nothing was installed there
    assert not (repo / ".git" / "hooks" / "pre-push").exists()


def test_the_installed_hook_still_scans_on_a_branch_that_does_not_hold_the_script(repo: Path, remote: Path):
    """The hook keeps its own copy: a branch cut before the scan existed is checked all the same."""
    install(repo)
    hooks = Path(git(repo, "rev-parse", "--path-format=absolute", "--git-path", "hooks"))
    assert (hooks / "prepush_scan.py").read_text() == TOOL.read_text()
    assert (hooks / "prepush_patterns.txt").read_text() == TRACKED.read_text()
    commit(repo, "b.py", f"P = '{HOME_PATH}'\n")
    assert push(repo, "main").returncode != 0
