"""Sandbox safety: what a path, a leftover container and the container's user may do."""

import ast
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from nite_eval import sandbox
from nite_eval.sandbox import ExecResult, SandboxSpec, SandboxToolEnv

ROOT = Path(__file__).resolve().parent.parent
GO_SUITES = sorted((ROOT / "tasks" / "coding" / "suites").glob("*/*_test.go"))


# --- a hidden Go suite shares the model's package, so its helpers carry a reserved prefix ---


def test_every_helper_in_every_go_suite_is_prefixed():
    assert len(GO_SUITES) == 2, GO_SUITES
    for suite in GO_SUITES:
        names = re.findall(r"^(?:func|type|var|const) (\w+)", suite.read_text(), re.MULTILINE)
        helpers = [n for n in names if not n.startswith("TestHidden")]
        assert helpers, suite
        assert all(n.startswith("hidden") for n in helpers), (suite.name, helpers)


def _commands(call) -> list[str]:
    """The shell commands `call` hands to exec(), with exec() itself stubbed."""
    env = SandboxToolEnv(SandboxSpec(image="x", test_cmd="go test ./..."), container_id="fake")
    with patch.object(SandboxToolEnv, "exec", return_value=ExecResult(0, "", "")) as run:
        call(env)
    return [c.args[0] for c in run.call_args_list]


# --- a path is one shell word ---


def test_read_file_passes_a_path_with_a_space_as_one_word():
    assert _commands(lambda e: e.read_file("my notes.txt")) == ["cat '/workspace/my notes.txt'"]


def test_read_file_does_not_run_what_a_path_holds():
    assert _commands(lambda e: e.read_file("a.go; rm -rf .")) == ["cat '/workspace/a.go; rm -rf .'"]


def test_run_tests_passes_a_directory_with_a_space_as_one_word():
    assert _commands(lambda e: e.run_tests("my pkg")) == ["cd 'my pkg' && go test ./..."]


def test_a_plain_path_gives_the_command_it_always_gave():
    """Every read_file path and run_tests directory stored up to 2026-12-30 is plain."""
    assert _commands(lambda e: e.read_file("pkg/config.go")) == ["cat /workspace/pkg/config.go"]
    assert _commands(lambda e: e.read_file("/workspace/a_b-c.py")) == ["cat /workspace/a_b-c.py"]
    assert _commands(lambda e: e.run_tests("internal/auth")) == ["cd internal/auth && go test ./..."]


# --- a leftover container is told from a live one ---


def _fake_docker(started: dict[str, str]):
    """A stand-in for sandbox._docker over containers and their start times."""
    removed: list[str] = []

    def run(args: list[str], timeout: int) -> CompletedProcess[str]:
        if args[0] == "ps":
            return CompletedProcess(args, 0, "\n".join(started) + "\n", "")
        if args[0] == "inspect":
            return CompletedProcess(args, 0, started[args[-1]] + "\n", "")
        if args[0] == "rm":
            removed.append(args[-1])
            return CompletedProcess(args, 0, "", "")
        raise AssertionError(args)

    return run, removed


def _started(minutes_ago: float) -> str:
    return (datetime.now(UTC) - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")


def test_the_start_up_age_spares_a_task_in_flight_and_takes_a_leftover():
    """The longest coding task stored up to 2026-12-30 held its container 36.9 minutes."""
    run, removed = _fake_docker({"live": _started(37), "left": _started(60 * 24)})
    with patch("nite_eval.sandbox._docker", side_effect=run):
        assert sandbox.reap_orphans(older_than_seconds=sandbox.ORPHAN_AGE_SECONDS) == ["left"]
    assert removed == ["left"]
    assert sandbox.ORPHAN_AGE_SECONDS >= 4 * 37 * 60


def test_a_container_carries_its_own_process_label_beside_the_shared_one():
    with patch("nite_eval.sandbox._docker", return_value=CompletedProcess([], 0, "abc123\n", "")) as docker:
        SandboxToolEnv(SandboxSpec(image="some-image")).start()
    args = docker.call_args_list[0].args[0]
    labels = [args[i + 1] for i, a in enumerate(args) if a == "--label"]
    assert labels == [f"{sandbox.SANDBOX_LABEL}=1", f"{sandbox.PROCESS_LABEL}=1"]
    assert sandbox.PROCESS_LABEL != sandbox.SANDBOX_LABEL
    assert max(args.index("--label"), len(args) - 1 - args[::-1].index("--label")) < args.index("some-image")


def test_reaping_by_the_process_label_asks_docker_for_that_label_only():
    run, removed = _fake_docker({"mine": _started(0.1)})
    with patch("nite_eval.sandbox._docker", side_effect=run) as docker:
        assert sandbox.reap_orphans(label=sandbox.PROCESS_LABEL) == ["mine"]
    assert docker.call_args_list[0].args[0] == ["ps", "--quiet", "--filter", f"label={sandbox.PROCESS_LABEL}=1"]


def test_no_caller_reaps_every_sandbox_on_the_host_at_any_age():
    """reap_orphans() bare removed a live run's container once; a caller says an age or its own label."""
    bare = []
    for path in sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "scripts").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            said = {k.arg for k in node.keywords} & {"older_than_seconds", "label"}
            if name == "reap_orphans" and not said and not node.args:
                bare.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert bare == []


# --- model code runs as a user that is not root ---


def _run_args() -> list[str]:
    spec = SandboxSpec(image="some-image", workdir="/app/x")
    with patch("nite_eval.sandbox._docker", return_value=CompletedProcess([], 0, "abc123\n", "")) as docker:
        SandboxToolEnv(spec).start()
    return docker.call_args_list[0].args[0]


def test_the_container_is_started_as_the_sandbox_user_whatever_the_image_says():
    args = _run_args()
    assert sandbox.SANDBOX_USER == "10001:10001"
    assert args[args.index("--user") + 1] == sandbox.SANDBOX_USER
    assert args.index("--user") < args.index("some-image")


def test_the_workspace_belongs_to_the_sandbox_user():
    """`cp -a /skeleton/. <workdir>/` sets the times and mode of the workdir itself, which only its owner may."""
    mounts = [_run_args()[i + 1] for i, a in enumerate(_run_args()) if a == "--tmpfs"]
    assert mounts == ["/app/x:rw,exec,size=1g,uid=10001,gid=10001", "/tmp:rw,exec,size=2g"]


def test_every_sandbox_image_is_built_to_run_as_the_same_user():
    dockerfiles = sorted(ROOT.glob("Dockerfile.sandbox-*"))
    assert len(dockerfiles) == 3
    for dockerfile in dockerfiles:
        lines = [ln.strip() for ln in dockerfile.read_text().splitlines()]
        users = [ln for ln in lines if ln.startswith("USER ")]
        assert users == [f"USER {sandbox.SANDBOX_USER}"], dockerfile.name
        after = lines[lines.index(users[0]) + 1 :]
        assert not [ln for ln in after if ln.startswith(("RUN ", "COPY ", "ADD "))], dockerfile.name
        assert any(("adduser" in ln or "useradd" in ln) and "10001" in ln for ln in lines), dockerfile.name
