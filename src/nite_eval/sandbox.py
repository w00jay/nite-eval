"""Real execution environment for coding tasks.

Replaces the mock tools with a container the model can actually write to and
run commands in. The mocks reported success unconditionally — `run_tests`
returned `{passed: 4, failed: 0}` before the model had written anything, and
`run_code` returned empty stdout with exit 0 — so a model that emitted garbage
and one that emitted a correct implementation received identical feedback, and
models burned their turn budgets retrying for output that never came.

`SandboxToolEnv` exposes the same `call(tool_name, arguments)` interface as
`MockToolEnv`, so `run_conversation` does not know the difference.

Security: this executes model-generated code. Containers run with no network,
a non-root user, a read-only root filesystem, capped memory/CPU/PIDs, and hard
timeouts. Nothing is mounted from the host — files are streamed in over stdin,
never a bind mount, so a symlink in model output cannot reach host paths.

The non-root user is uid and gid 10001 (SANDBOX_USER), set twice: `docker run
--user` in start(), which holds for any image, and a `USER` line in each
Dockerfile.sandbox-*, which gives the uid a name and a home. Until 2026-12-30
neither existed and everything here ran as root, whatever this paragraph said.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shlex
import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from nite_eval.hidden_report import HIDDEN_DIR, runner_for

logger = logging.getLogger(__name__)

# Resource ceilings for model-generated code.
# Sized for compiling, not just running. `go test -race` forks a compiler and
# a vet process per package and writes a large build cache; at 256 PIDs and a
# 256m /tmp it failed with "resource temporarily unavailable" and "no space
# left on device", which reads exactly like a failing race check.
DEFAULT_MEMORY = "2g"
DEFAULT_CPUS = "2"
DEFAULT_PIDS = 1024
DEFAULT_WORKSPACE_SIZE = "1g"
DEFAULT_TMP_SIZE = "2g"
DEFAULT_COMMAND_TIMEOUT = 120
CONTAINER_START_TIMEOUT = 60
MAX_OUTPUT_CHARS = 8000

# Every sandbox carries this label so orphans can be found and removed. A
# process killed mid-task (a CI timeout, Ctrl-C) never runs stop(), and the
# container then idles indefinitely holding memory.
SANDBOX_LABEL = "nite-eval-sandbox"

# Who model code runs as. Numeric, so `docker run --user` needs no entry in the
# image's /etc/passwd; each Dockerfile.sandbox-* creates the same uid by name.
SANDBOX_UID = 10001
SANDBOX_USER = f"{SANDBOX_UID}:{SANDBOX_UID}"

# A second label, this process's own. A run cleaning up after itself reaps by
# it, at any age, and so cannot take a container another run on the host holds.
PROCESS_LABEL = f"{SANDBOX_LABEL}-{uuid.uuid4().hex[:12]}"

# The age past which a sandbox under the shared label is a leftover. A live
# task holds its container for the whole task: the longest of 1,199 coding
# tasks stored up to 2026-12-30 took 36.9 minutes. Four hours is over six
# times that; a leftover idles until the next run starts, so waiting costs
# memory and nothing else.
ORPHAN_AGE_SECONDS = 4 * 60 * 60


class SandboxError(RuntimeError):
    """Raised when the sandbox itself fails, as distinct from the code in it."""


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclass
class SandboxSpec:
    """Execution environment declared by a task's `environment:` block."""

    image: str
    workdir: str = "/workspace"
    test_cmd: str = ""
    # Command used for scoring. `test_cmd` collects the whole workspace, which
    # includes the model's own tests — scoring on that lets a model that writes
    # many trivial passing tests dilute the hidden suite toward 1.0. Falls back
    # to test_cmd when a task has no separate scoring command.
    # Shell globs for the model's own test files. They are moved aside before
    # the hidden suite runs: a helper the model happens to name the same as one
    # of ours collides at compile time and zeroes the whole package, which is a
    # harness artefact rather than a fact about the model's code.
    isolate_globs: str = ""
    setup_cmd: str = ""
    memory: str = DEFAULT_MEMORY
    cpus: str = DEFAULT_CPUS
    command_timeout: int = DEFAULT_COMMAND_TIMEOUT
    # Docker network mode. Defaults to "none": the sandbox runs model-generated
    # code, and a test that reaches a live service is both an egress path and a
    # source of failures that look like model regressions. Opt in per task only
    # where a stub cannot test the same thing.
    network: str = "none"
    pids: int = DEFAULT_PIDS
    workspace_size: str = DEFAULT_WORKSPACE_SIZE
    tmp_size: str = DEFAULT_TMP_SIZE
    # Environment variables set on the container, so every exec inherits them.
    # coding_artemis_medium_01 sets PYTHONHASHSEED=0: CPython salts str hashes
    # per process, and pytest prints a failed dict comparison's differing keys
    # in set order, so the same failure listed its lines in a different order
    # on each run and the conversation diverged from there.
    env: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_task_yaml(cls, data: dict | None) -> SandboxSpec | None:
        if not data or not data.get("image"):
            return None
        return cls(
            image=data["image"],
            workdir=data.get("workdir", "/workspace"),
            test_cmd=data.get("test_cmd", ""),
            isolate_globs=data.get("isolate_globs", ""),
            setup_cmd=data.get("setup_cmd", ""),
            memory=data.get("memory", DEFAULT_MEMORY),
            network=data.get("network", "none"),
            pids=int(data.get("pids", DEFAULT_PIDS)),
            workspace_size=data.get("workspace_size", DEFAULT_WORKSPACE_SIZE),
            tmp_size=data.get("tmp_size", DEFAULT_TMP_SIZE),
            cpus=str(data.get("cpus", DEFAULT_CPUS)),
            command_timeout=int(data.get("command_timeout", DEFAULT_COMMAND_TIMEOUT)),
            env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
        )


# An `ls -l` entry: mode bits, link count, owner, group, size, then the date.
# Anchored to the start of a line and required to carry the whole prefix, so a
# date inside file contents cannot match — every shell result passes through
# here, including `cat` behind read_file, and rewriting source the model is
# about to copy would be far worse than the non-determinism being fixed.
# `find -ls`, `ls -li` and `ls -ls` prefix each entry with an inode and/or a
# block count, so the mode bits are not at the line start and the date was
# leaking through. The prefix is optional and purely numeric; the whole
# mode/links/owner/group/size run is still required, so the safety property
# above is unchanged.
_LS_ENTRY = r"^(\s*(?:\d+\s+){0,2}[bcdlps-][rwxsStT-]{9}[.+]?\s+\d+\s+\S+\s+\S+\s+\d+\s+)"
_LS_DATE_RE = re.compile(_LS_ENTRY + r"(\w{3}\s+\d{1,2}\s+(?:\d{2}:\d{2}|\d{4}))", re.MULTILINE)
_LS_ISO_RE = re.compile(
    _LS_ENTRY + r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\s+[+-]\d{4})?)",
    re.MULTILINE,
)
# Terminal escape sequences, stripped before anything else so every anchor
# below sees clean text. deno colourizes its test output even with no TTY —
# `docker exec` runs without -t and colour was assumed off, which cost a gate
# run: `... ok (4ms)` arrives as `... \x1b[0m\x1b[32mok\x1b[0m \x1b[38;5;245m(4ms)\x1b[0m`
# and the deno anchor never matched. Canonical CSI form, so only real escape
# sequences match — a literal "[0m" in file contents is untouched.
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

_LS_DATE_PLACEHOLDER = "Jan  1 00:00"
_LS_ISO_PLACEHOLDER = "1970-01-01 00:00:00.000000000 +0000"

# CPython's default repr carries the object's heap address, which ASLR moves on
# every container start: `<horizons_client.HorizonsClient object at 0x7038...>`.
# It reaches the model through pytest failure output. Anchored on both sides —
# ` at ` before, the closing `>` after — so a hex literal in source or in a test
# assertion is never touched.
_PY_ADDR_RE = re.compile(r"( at )0x[0-9a-fA-F]{4,}(?=>)")
_PY_ADDR_PLACEHOLDER = "0x0000000000"

# `go test` prints wall-clock elapsed per package and per test, and two runs of
# identical code differ in the last millisecond (`0.005s` vs `0.006s`). Anchored
# to the status line's own shape — a leading `ok`/`FAIL` plus the package, or a
# `--- PASS:` header — so a duration a program prints itself survives. Neither
# is anchored to end-of-line, so `coverage:` trailers are preserved.
_GO_PKG_TIME_RE = re.compile(r"^(ok|FAIL)([ \t]+\S+[ \t]+)\d+\.\d+s", re.MULTILINE)
_GO_TEST_TIME_RE = re.compile(r"^([ \t]*--- (?:PASS|FAIL|SKIP): \S+ \()\d+\.\d+s\)", re.MULTILINE)
_GO_PKG_TIME_PLACEHOLDER = "0.000s"
_GO_TEST_TIME_PLACEHOLDER = "0.00s)"

# pytest's summary line, the third runtime's version of the same leak:
# `1 failed, 3 passed, 1 skipped, 1 warning in 0.02s`, optionally padded with
# `=` when the task does not pass -q. Anchored at BOTH ends of the line — it
# must be nothing but pytest's own `<n> <word>` run followed by the duration —
# so `cache warmed: 2 passed in 0.5s` and `2 failed in 0.34s window` survive.
# A line that is exactly `2 passed in 0.5s` and came from the model's own code
# is indistinguishable from pytest's and is rewritten; nothing can separate them.
# The `in 125.34s (0:02:05)` form pytest uses past a minute is deliberately not
# matched — unobserved here, and failing to match only leaves it alone.
_PYTEST_SUMMARY_RE = re.compile(
    r"^(=*[ ]*\d+ [a-z]+(?:, \d+ [a-z]+)* in )\d+\.\d+s(?=[ ]*=*$)",
    re.MULTILINE,
)
_PYTEST_SUMMARY_PLACEHOLDER = "0.00s"

# `deno test` does the same at millisecond resolution: `... ok (5ms)` per case
# and `ok | 3 passed | 0 failed (12ms)` in the summary. Anchored on deno's own
# `... ok` marker and on the summary's `N failed` field.
_DENO_CASE_TIME_RE = re.compile(r"(\.{3} (?:ok|FAILED|ignored|cancelled)) \(\d+(?:\.\d+)?m?s\)")
_DENO_SUMMARY_TIME_RE = re.compile(r"^((?:ok|FAILED) \|.*\d+ failed[^(\n]*)\(\d+(?:\.\d+)?m?s\)", re.MULTILINE)
_DENO_TIME_PLACEHOLDER = "(0ms)"

# Wall clock printed by code the MODEL wrote. Only two shapes are covered: Go's
# `log` default prefix (`Ldate|Ltime`, optionally `Lmicroseconds`) at the start
# of a line, and `log/slog`'s text handler, anchored on its literal `time=` key.
# Line-start plus a full date-and-time is the tightest anchor available here.
_GO_LOG_TIME_RE = re.compile(r"^\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?", re.MULTILINE)
_SLOG_TIME_RE = re.compile(r"\btime=\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?")
_GO_LOG_TIME_PLACEHOLDER = "1970/01/01 00:00:00"
_SLOG_TIME_PLACEHOLDER = "time=1970-01-01T00:00:00Z"

# Docker names a container after the first 12 hex of its id, and the model sees
# that whenever it runs `env`. Anchored on the variable name and a whole line,
# because a bare `hostname` call emits the same 12 characters with no context to
# separate them from a digest — that call stays unhandled rather than guessed at.
_HOSTNAME_RE = re.compile(r"^(HOSTNAME=)[0-9a-f]{12}$", re.MULTILINE)
_HOSTNAME_PLACEHOLDER = "sandbox"

# A port the kernel picked for a loopback listener: Go's httptest.NewServer and
# any `:0` bind land in the ephemeral range, and the URL reaches the model
# through test output (`stub URL: http://127.0.0.1:37291`, `Post
# "http://127.0.0.1:43663": context deadline exceeded`). Only 127.0.0.1 and only
# Linux's ephemeral range 32768-60999 are replaced, because read_file output
# passes through here too and a fixed port in the model's own source
# (`127.0.0.1:8080`) must survive for it to copy.
_LOOPBACK_PORT_RE = re.compile(r"(?<![\d.])(127\.0\.0\.1:)(\d{5})(?!\d)")
_EPHEMERAL_PORTS = range(32768, 61000)
_LOOPBACK_PORT_PLACEHOLDER = "40000"

# A Go heap pointer. The Go runtime's heap arena on linux/amd64 starts at
# 0xc000000000, so `%p`, `%v` of a pointer and httptest's
# `*net.TCPConn 0xc0000c4228 ... in state active` all print 0xc000 followed by
# six hex digits. That shape has no reason to appear as a literal in source, so
# it is matched as a whole token rather than through its context, which differs
# with every printer.
_GO_PTR_RE = re.compile(r"(?<![0-9A-Za-z_])0xc000[0-9a-f]{6}(?![0-9A-Za-z_])")
_GO_PTR_PLACEHOLDER = "0xc000000000"

# Go's t.TempDir(): os.MkdirTemp appends random digits to the test's name, then
# numbers the directories inside it (`/tmp/TestLoadErrorIdentifiesServer150728433/001/`).
# Anchored on `/tmp/Test` and the three-digit child. The lazy name and greedy
# digits mean a test whose name ends in a digit loses that digit too, which is
# harmless: the rewrite is the same on every run.
_GO_TEMPDIR_RE = re.compile(r"(/tmp/Test[A-Za-z0-9_]*?)\d+(/\d{3}(?![0-9]))")
_GO_TEMPDIR_PLACEHOLDER = "0"

# `ls -l /` shows /proc with a link count equal to the number of entries in it,
# one per process, so it moves with whatever else is running in the container
# (`dr-xr-xr-x  851 root root 0 Jan  1 00:00 proc` vs 850). Matched on the full
# listing shape and the name `proc` at the end of the line.
_PROC_LINKS_RE = re.compile(
    r"^(\s*(?:\d+\s+){0,2}dr-xr-xr-x\s+)\d+(\s+\S+\s+\S+\s+0\s+.*\sproc/?)$",
    re.MULTILINE,
)
_PROC_LINKS_PLACEHOLDER = "1"

# A wall-clock ISO 8601 timestamp at sub-millisecond precision, as Go's slog JSON
# handler writes it (`{"time":"2026-12-18T15:49:05.687922337Z",...}`) and Python's
# datetime.isoformat() does. Matched by shape, not by key, because the key is the
# logger's choice. Four or more fractional digits are required: a timestamp a
# model writes into a fixture or test (`2024-09-15T00:05:00Z`,
# `2024-01-15T10:30:00.000Z`) has none or three, and must reach it unchanged
# through read_file. A clock reading has nine (Go) or six (Python) unless its
# trailing digits happen to be zero. Any zone suffix is left as it was.
_ISO_CLOCK_RE = re.compile(r"(?<![\w.:-])\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{4,9}(?![\d])")
_ISO_CLOCK_PLACEHOLDER = "1970-01-01T00:00:00.000000"

# Deno keeps its caches in SQLite files under $DENO_DIR (/tmp/deno in the
# sandbox image), in WAL mode, and whether a `-wal` or `-shm` file is on disk
# when the model looks depends on when SQLite last checkpointed. `ls -la
# /tmp/deno` on ornith-1.5-35b-a3b / coding_wine_medium_01 listed
# `check_cache_v2-wal` in one run, `check_cache_v2-shm` and a larger `-wal` in
# another and neither in a third, with `total` and the size of `.` (tmpfs
# counts its entries) moving with them. In a listing that holds a Deno cache
# file, the side files are dropped and `total` and the size of `.` are
# replaced. A listing without one is left alone, so `total` keeps its meaning
# everywhere else. A line that is only a side file's name or path (`find`,
# `ls -1`) is dropped wherever it appears.
_LS_LINE = r"[ \t]*(?:\d+[ \t]+){0,2}[bcdlps-][rwxsStT-]{9}[.+]?[ \t]+\d+[ \t]+\S+[ \t]+\S+[ \t]+\d+[ \t]+[^\n]*"
_LS_BLOCK_RE = re.compile(r"^total \d+\n(?:" + _LS_LINE + r"(?:\n|$))+", re.MULTILINE)
_DENO_CACHE_ENTRY_RE = re.compile(r"[ \t][a-z0-9_]+_cache_v\d+(?:-wal|-shm)?$")
_DENO_SIDECAR_ENTRY_RE = re.compile(r"[ \t][a-z0-9_]+_cache_v\d+-(?:wal|shm)$")
_LS_DOT_SIZE_RE = re.compile(
    r"^([ \t]*(?:\d+[ \t]+){0,2}d[rwxsStT-]{9}[.+]?[ \t]+\d+[ \t]+\S+[ \t]+\S+[ \t]+)\d+(?=[ \t].*[ \t]\.$)"
)
_DENO_SIDECAR_PATH_RE = re.compile(r"^(?:\S*/)?[a-z0-9_]+_cache_v\d+-(?:wal|shm)(?:\n|$)", re.MULTILINE)
_DENO_LS_SIZE_PLACEHOLDER = "0"


def _drop_deno_cache_sidecars(block: re.Match[str]) -> str:
    lines = block.group(0).split("\n")
    entries = lines[1:]
    if not any(_DENO_CACHE_ENTRY_RE.search(line) for line in entries):
        return block.group(0)
    kept = [
        _LS_DOT_SIZE_RE.sub(lambda m: m.group(1) + _DENO_LS_SIZE_PLACEHOLDER, line)
        for line in entries
        if not _DENO_SIDECAR_ENTRY_RE.search(line)
    ]
    return "\n".join(["total " + _DENO_LS_SIZE_PLACEHOLDER, *kept])


def _normalize_volatile(text: str) -> str:
    """Blank out per-container variation, so two runs see byte-identical output.

    A directory's mtime is the container's creation time, so `ls -la` on turn 1
    differs between two runs of the same model and the conversation diverges
    from turn 2 onward — at temperature 0, producing different code and
    different automated scores. Measuring repeat runs found the first differing
    tool-call argument always landed immediately after the first differing tool
    result, on one of seven surfaces: `ls` mtimes, ASLR heap addresses in Python
    reprs, elapsed times from all three test runners the sandbox images provide
    (`pytest`, `go test`, `deno test`), a wall clock printed by the model's own
    generated code, and the container hostname. The caching-off nightlies of
    2026-12-15 to 12-17 found four more: ephemeral loopback ports, Go heap
    pointers, Go t.TempDir() names, and /proc's link count in `ls -l /`. The
    three-run proof of those on 2026-12-18 found two more: sub-millisecond ISO
    timestamps (slog's JSON handler) and Deno's SQLite cache side files.

    Every pattern is anchored to the context that identifies it, never to the
    bare volatile token, because every shell result passes through here —
    including `cat` behind read_file. Rewriting source the model is about to
    copy would be worse than the non-determinism being fixed.

    **Model-authored output is only partly controllable.** The harness does not
    choose the log format of code it did not write, so only Go's `log` default
    prefix, `log/slog`'s `time=` key and ISO timestamps with four or more
    fractional digits are handled. A model that formats its own timestamp more
    coarsely, prints a duration (`latency_ms`), or seeds from the clock still
    diverges.

    **An eighth surface is out of reach of substitution entirely: Go randomizes
    map iteration order per process**, so a table-driven test backed by a map
    emits its subtest blocks in a different order each run (measured on
    coding_mcp_easy_01, ornith-1.5-35b-a3b, two runs of TestLoadInvalidURL).
    That is the order of lines, not a token within one, and normalising it would
    mean sorting output — which mangles interleaved writers and is not this
    function's job. See test_sandbox_normalization.py.

    So this makes coding markedly less non-deterministic, not reproducible.
    """
    text = _ANSI_CSI_RE.sub("", text)
    text = _LS_ISO_RE.sub(lambda m: m.group(1) + _LS_ISO_PLACEHOLDER, text)
    text = _LS_DATE_RE.sub(lambda m: m.group(1) + _LS_DATE_PLACEHOLDER, text)
    text = _PY_ADDR_RE.sub(lambda m: m.group(1) + _PY_ADDR_PLACEHOLDER, text)
    text = _PYTEST_SUMMARY_RE.sub(lambda m: m.group(1) + _PYTEST_SUMMARY_PLACEHOLDER, text)
    text = _GO_PKG_TIME_RE.sub(lambda m: m.group(1) + m.group(2) + _GO_PKG_TIME_PLACEHOLDER, text)
    text = _GO_TEST_TIME_RE.sub(lambda m: m.group(1) + _GO_TEST_TIME_PLACEHOLDER, text)
    text = _DENO_CASE_TIME_RE.sub(lambda m: m.group(1) + " " + _DENO_TIME_PLACEHOLDER, text)
    text = _DENO_SUMMARY_TIME_RE.sub(lambda m: m.group(1) + _DENO_TIME_PLACEHOLDER, text)
    text = _GO_LOG_TIME_RE.sub(_GO_LOG_TIME_PLACEHOLDER, text)
    text = _SLOG_TIME_RE.sub(_SLOG_TIME_PLACEHOLDER, text)
    text = _LOOPBACK_PORT_RE.sub(
        lambda m: m.group(1) + (_LOOPBACK_PORT_PLACEHOLDER if int(m.group(2)) in _EPHEMERAL_PORTS else m.group(2)),
        text,
    )
    text = _GO_PTR_RE.sub(_GO_PTR_PLACEHOLDER, text)
    text = _GO_TEMPDIR_RE.sub(lambda m: m.group(1) + _GO_TEMPDIR_PLACEHOLDER + m.group(2), text)
    text = _PROC_LINKS_RE.sub(lambda m: m.group(1) + _PROC_LINKS_PLACEHOLDER + m.group(2), text)
    text = _ISO_CLOCK_RE.sub(_ISO_CLOCK_PLACEHOLDER, text)
    text = _LS_BLOCK_RE.sub(_drop_deno_cache_sidecars, text)
    text = _DENO_SIDECAR_PATH_RE.sub("", text)
    return _HOSTNAME_RE.sub(lambda m: m.group(1) + _HOSTNAME_PLACEHOLDER, text)


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n[... {len(text) - MAX_OUTPUT_CHARS} more chars truncated ...]"


def _docker(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def docker_available() -> bool:
    """Whether a Docker daemon is reachable.

    Honours DOCKER_HOST, so an orchestrator running in a pod can drive a daemon
    elsewhere rather than needing a socket mounted into it.
    """
    try:
        return _docker(["info", "--format", "{{.ServerVersion}}"], timeout=15).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def missing_images(images: set[str]) -> list[str]:
    """Sandbox images the Docker host does not have.

    The coding images are local-only tags, so `docker run` on an absent one
    falls back to a registry pull and fails with "pull access denied". Nothing
    stops the run: each coding task fails on its own, scores 0.00, and the
    sweep carries on. run-20261204-060611 lost its whole coding dimension on
    both models that way after the dellbox images had gone missing.
    """
    return sorted(image for image in images if _docker(["image", "inspect", image], timeout=15).returncode != 0)


# Label a sandbox image carries with the sha256 of the Dockerfile it was built
# from. The coding images are local tags, so nothing else ties an image on the
# host to the Dockerfile in the checkout: an image built in April from an
# unpinned base and an image built today read the same to `docker run`.
DOCKERFILE_LABEL = "nite-eval.dockerfile-sha256"


def dockerfile_for(image: str, repo_dir: Path | None = None) -> Path | None:
    """`Dockerfile.sandbox-go` for `nite-eval-go:1.23`; None outside the convention."""
    name = image.split(":", 1)[0]
    if not name.startswith("nite-eval-"):
        return None
    return (repo_dir or Path()) / f"Dockerfile.sandbox-{name.removeprefix('nite-eval-')}"


def dockerfile_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_command(image: str) -> str:
    """The `docker build` that produces a sandbox image, by repo convention.

    `nite-eval-go:1.23` comes from `Dockerfile.sandbox-go`. An image outside
    that convention is not ours to build, so it gets a pull instead. When the
    Dockerfile is reachable from the working directory, the command labels the
    image with its hash so stale_images() can tell it apart from an old build.
    """
    dockerfile = dockerfile_for(image)
    if dockerfile is None:
        return f"docker pull {image}"
    cmd = f"docker build -f {dockerfile} -t {image}"
    if dockerfile.exists():
        cmd += f" --label {DOCKERFILE_LABEL}={dockerfile_sha256(dockerfile)}"
    return cmd + " ."


def stale_images(images: set[str], repo_dir: Path | None = None) -> list[tuple[str, str]]:
    """(image, reason) for sandbox images not built from the checkout's Dockerfile.

    An image with no label predates labelling and may have been built from a
    different base than the Dockerfile now pins. It still runs, so this warns
    rather than failing; scripts/run_nightly.sh rebuilds such images.
    """
    out: list[tuple[str, str]] = []
    for image in sorted(images):
        dockerfile = dockerfile_for(image, repo_dir)
        if dockerfile is None or not dockerfile.exists():
            continue
        proc = _docker(
            ["image", "inspect", "--format", f'{{{{ index .Config.Labels "{DOCKERFILE_LABEL}" }}}}', image],
            timeout=15,
        )
        if proc.returncode != 0:
            continue  # absent images are missing_images()' job
        built_from = proc.stdout.strip()
        if built_from in ("", "<no value>"):
            out.append((image, "built before Dockerfile labelling; base image unknown"))
        elif built_from != dockerfile_sha256(dockerfile):
            out.append((image, f"built from a different {dockerfile.name}"))
    return out


def reap_orphans(older_than_seconds: int = 0, label: str = SANDBOX_LABEL) -> list[str]:
    """Remove sandbox containers left behind by an interrupted run.

    Returns the ids removed. Only touches containers carrying `label`, so it
    cannot disturb anything else on the host.

    `older_than_seconds` guards against reaping a live run. Reaping purely by
    label destroyed an in-flight evaluation once: the test suite exercises this
    function, and running the tests while an eval was going removed that eval's
    container mid-task, which surfaced as "No such container" and an unscored
    criterion. Every caller passes one of two things, and a test holds them to
    it: `older_than_seconds=ORPHAN_AGE_SECONDS` to clear other processes'
    leftovers, or `label=PROCESS_LABEL` to clear its own at any age. Tests
    pass their own `label`.
    """
    listing = _docker(["ps", "--quiet", "--filter", f"label={label}=1"], timeout=15)
    if listing.returncode != 0:
        return []

    removed = []
    for container_id in listing.stdout.split():
        if older_than_seconds:
            started = _docker(["inspect", "-f", "{{.State.StartedAt}}", container_id], timeout=15)
            if started.returncode != 0:
                continue
            try:
                began = datetime.fromisoformat(started.stdout.strip().replace("Z", "+00:00"))
            except ValueError:
                continue
            if (datetime.now(UTC) - began).total_seconds() < older_than_seconds:
                continue
        if _docker(["rm", "--force", container_id], timeout=30).returncode == 0:
            removed.append(container_id)
            logger.warning("Reaped orphaned sandbox %s", container_id[:12])
    return removed


@dataclass
class SandboxToolEnv:
    """A running container the model writes files into and executes commands in."""

    spec: SandboxSpec
    container_id: str = ""
    call_log: list[dict] = field(default_factory=list)
    files_written: list[str] = field(default_factory=list)

    def start(self) -> None:
        """Launch the container. It idles until commands are exec'd into it."""
        name = f"nite-eval-{uuid.uuid4().hex[:12]}"
        result = _docker(
            [
                "run",
                "--detach",
                "--name",
                name,
                "--label",
                f"{SANDBOX_LABEL}=1",
                "--label",
                f"{PROCESS_LABEL}=1",
                "--network",
                self.spec.network,
                "--memory",
                self.spec.memory,
                "--memory-swap",
                self.spec.memory,  # equal to memory disables swap
                "--cpus",
                self.spec.cpus,
                "--pids-limit",
                str(self.spec.pids),
                "--user",
                SANDBOX_USER,
                "--read-only",
                # The workspace is the sandbox user's own. World-writable was
                # not enough: every task's setup_cmd is `cp -a /skeleton/. .`,
                # which sets the times and mode of the workdir itself.
                "--tmpfs",
                f"{self.spec.workdir}:rw,exec,size={self.spec.workspace_size},uid={SANDBOX_UID},gid={SANDBOX_UID}",
                "--tmpfs",
                f"/tmp:rw,exec,size={self.spec.tmp_size}",
                "--security-opt",
                "no-new-privileges",
                "--cap-drop",
                "ALL",
                "--workdir",
                self.spec.workdir,
                *(arg for key, value in self.spec.env.items() for arg in ("--env", f"{key}={value}")),
                self.spec.image,
                "sleep",
                "infinity",
            ],
            timeout=CONTAINER_START_TIMEOUT,
        )
        if result.returncode != 0:
            raise SandboxError(f"failed to start sandbox from {self.spec.image}: {result.stderr.strip()}")

        self.container_id = result.stdout.strip()
        logger.info("Sandbox %s started from %s", self.container_id[:12], self.spec.image)
        if self.spec.network != "none":
            logger.warning(
                "Sandbox %s has network access (%s) — model-generated code can reach the network, "
                "and live-service failures will look like model regressions",
                self.container_id[:12],
                self.spec.network,
            )

        if self.spec.setup_cmd:
            setup = self.exec(self.spec.setup_cmd)
            if setup.exit_code != 0:
                logger.warning("Sandbox setup_cmd failed (%d): %s", setup.exit_code, setup.stderr[:200])

    def stop(self) -> None:
        if not self.container_id:
            return
        _docker(["rm", "--force", self.container_id], timeout=30)
        logger.info("Sandbox %s removed", self.container_id[:12])
        self.container_id = ""

    def exec(self, command: str, timeout: int | None = None) -> ExecResult:
        """Run a shell command inside the sandbox."""
        if not self.container_id:
            raise SandboxError("sandbox is not running")

        limit = timeout or self.spec.command_timeout
        try:
            # Nothing from `command` is interpolated into the docker argv; it is
            # passed as a single argument to the container's own shell.
            result = _docker(
                ["exec", "--workdir", self.spec.workdir, self.container_id, "sh", "-c", command],
                timeout=limit,
            )
        except subprocess.TimeoutExpired:
            return ExecResult(
                exit_code=124,
                stdout="",
                stderr=f"command exceeded {limit}s and was killed",
                timed_out=True,
            )
        return ExecResult(
            exit_code=result.returncode,
            stdout=_truncate(_normalize_volatile(result.stdout)),
            stderr=_truncate(_normalize_volatile(result.stderr)),
        )

    def write_file(self, path: str, content: str) -> dict:
        """Write a file into the sandbox by streaming it to `cat` over stdin.

        Not `docker cp`: the daemon refuses to copy into a container whose
        rootfs is read-only, even when the destination is a writable tmpfs, and
        dropping --read-only to satisfy it would trade isolation for
        convenience. Not a bind mount either, so a symlink in model output
        cannot reach host paths. Content travels on stdin rather than inside
        the command string, so quoting in generated source cannot break out.
        """
        if not self.container_id:
            raise SandboxError("sandbox is not running")

        dest = path if path.startswith("/") else f"{self.spec.workdir}/{path}"
        resolved = PurePosixPath(dest)
        allowed = PurePosixPath(self.spec.workdir)
        if not (resolved == allowed or allowed in resolved.parents) or ".." in resolved.parts:
            return {"error": f"refusing to write outside the workspace: {path}"}

        try:
            result = subprocess.run(
                [
                    "docker",
                    "exec",
                    "-i",
                    "--workdir",
                    self.spec.workdir,
                    self.container_id,
                    "sh",
                    "-c",
                    'mkdir -p "$(dirname "$1")" && cat > "$1"',
                    "sh",
                    dest,
                ],
                input=content,
                capture_output=True,
                text=True,
                timeout=self.spec.command_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"write timed out after {self.spec.command_timeout}s"}

        if result.returncode != 0:
            return {"error": f"write failed: {result.stderr.strip()}"}

        self.files_written.append(dest)
        return {"status": "written", "path": dest, "bytes": len(content.encode())}

    def read_file(self, path: str) -> dict:
        dest = path if path.startswith("/") else f"{self.spec.workdir}/{path}"
        # Quoted: the path is the model's, and unquoted it was shell text.
        result = self.exec(f"cat {shlex.quote(dest)}")
        if result.exit_code != 0:
            return {"error": f"could not read {dest}: {result.stderr.strip()}"}
        return {"content": result.stdout}

    def run_tests(self, directory: str = "", command: str = "") -> dict:
        chosen = command or self.spec.test_cmd
        if not chosen:
            return {"error": "no test command configured for this task"}
        cmd = f"cd {shlex.quote(directory)} && {chosen}" if directory else chosen
        result = self.exec(cmd)
        return {
            "exit_code": result.exit_code,
            "passed": result.exit_code == 0,
            "output": result.stdout or result.stderr,
            "timed_out": result.timed_out,
        }

    # --- MockToolEnv-compatible interface ---

    @staticmethod
    def _as_text(value: object) -> str:
        """Coerce a model-supplied argument to text.

        Tool arguments are whatever the model put in its JSON. A model writing a
        config file may pass `content` as an object rather than a string, and
        that object went straight into subprocess(input=...), which raised
        'dict' object has no attribute 'encode' and killed the task. Structured
        values are serialised as JSON, which is what the model meant by them.
        """
        if isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            return json.dumps(value, indent=2)
        if value is None:
            return ""
        return str(value)

    def call(self, tool_name: str, arguments: dict) -> dict:
        """Dispatch a tool call. Mirrors MockToolEnv.call's contract."""
        self.call_log.append({"name": tool_name, "arguments": arguments})

        try:
            if tool_name == "write_file":
                return {
                    "content": self.write_file(
                        self._as_text(arguments.get("path", "")),
                        self._as_text(arguments.get("content", "")),
                    )
                }
            if tool_name == "read_file":
                return {"content": self.read_file(self._as_text(arguments.get("path", "")))}
            if tool_name == "run_tests":
                return {"content": self.run_tests(self._as_text(arguments.get("directory", "")))}
            if tool_name == "run_code":
                result = self.exec(self._as_text(arguments.get("command", "")))
                return {
                    "content": {
                        "exit_code": result.exit_code,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                        "timed_out": result.timed_out,
                    }
                }
        except SandboxError as e:
            return {"error": f"sandbox error: {e}"}

        return {"error": f"tool '{tool_name}' is not available in the execution environment"}

    def read_raw(self, path: str) -> str | None:
        """A file's text, neither normalised nor cut. For the harness only: the
        model never sees what this returns, so nothing in it can steer a run."""
        if not self.container_id:
            raise SandboxError("sandbox is not running")
        try:
            result = _docker(["exec", self.container_id, "cat", path], timeout=self.spec.command_timeout)
        except subprocess.TimeoutExpired:
            return None
        return result.stdout if result.returncode == 0 else None

    def run_hidden_suite(self, suite_dir: Path, language: str) -> dict:
        """Copy our test files in and run them against the model's code.

        The model's own tests stay visible to it for iteration, but they do not
        decide the score — a model that writes trivial tests would otherwise
        grade itself. Files are copied after the conversation ends so the model
        never sees them. The runner's command and its report path come from the
        harness (hidden_report.RUNNERS), not from the task or the workspace.
        """
        if not suite_dir.exists():
            return {"error": f"hidden suite not found: {suite_dir}"}
        runner = runner_for(language)
        if runner is None:
            return {"error": f"no hidden-suite runner for language {language!r}"}

        # Move the model's own tests out of the way first. coding_mcp_hard_01
        # declared a `upstream(...)` helper, as did our hidden suite; Go saw
        # "upstream redeclared in this block", the package failed to compile,
        # and both test_pass_rate and race_detector_clean scored 0 without a
        # single test running.
        if self.spec.isolate_globs:
            moved = self.exec(
                f"mkdir -p /tmp/model_tests && for f in {self.spec.isolate_globs}; do "
                '[ -e "$f" ] && mv "$f" /tmp/model_tests/ || true; done; true'
            )
            if moved.exit_code != 0:
                logger.warning("Could not isolate the model's tests: %s", moved.stderr[:200])

        copied = []
        for path in sorted(suite_dir.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(suite_dir).as_posix()
            result = self.write_file(rel, path.read_text())
            if "error" in result:
                return {"error": f"could not install {rel}: {result['error']}"}
            copied.append(rel)

        # /tmp is writable by the model, so the report directory is made fresh.
        reset = self.exec(f"rm -rf {HIDDEN_DIR} && mkdir -p {HIDDEN_DIR}")
        if reset.exit_code != 0:
            return {"error": f"could not reset {HIDDEN_DIR}: {reset.stderr.strip()[:200]}"}

        command = runner.command.format(files=" ".join(shlex.quote(f) for f in copied), dir=HIDDEN_DIR)
        result = self.exec(command)
        return {
            "exit_code": result.exit_code,
            "output": result.stdout or result.stderr,
            "timed_out": result.timed_out,
            "report": self.read_raw(f"{HIDDEN_DIR}/{runner.report}"),
            "report_format": runner.fmt,
            "hidden_files": copied,
            "scoring_command": command,
        }

    def get_call_log(self) -> list[dict]:
        return self.call_log

    def __enter__(self) -> SandboxToolEnv:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
