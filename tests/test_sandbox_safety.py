"""Sandbox safety: what a path, a leftover container and the container's user may do."""

from unittest.mock import patch

from nite_eval.sandbox import ExecResult, SandboxSpec, SandboxToolEnv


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
