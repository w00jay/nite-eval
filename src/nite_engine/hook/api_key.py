"""Run a command with a hosted model's API key in its environment, then look for the key in what the run wrote.

    python -m nite_engine.hook.api_key run --scan PATH [--scan PATH ...] -- COMMAND [ARG ...]
    python -m nite_engine.hook.api_key scan PATH [PATH ...]

The key lives in one file outside every checkout, `~/.config/nite-eval/anthropic.env` (or the file
`NITE_ANTHROPIC_KEY_FILE` names), holding one line, `ANTHROPIC_API_KEY=...`. The file must be a regular file owned
by the user running the command with mode 600 or 400; anything else is refused before the command starts. The key
is never an argument: it is set in the command's environment only, so it is in no process list and no shell
history. It must not go in the checkout's `.env`: the launcher refuses to run when Inspect would load one. The
command's environment also gets `NITE_API_KEY_WRAPPED=1`; a hosted run refuses to start without it (`api_path`).

`run` needs at least one `--scan`: after the command ends, whatever it exited with, every file under those paths
is searched for the key itself and for anything shaped like an Anthropic key. Zip archives are searched member by
member, because Inspect's `.eval` logs are zip files and a search of their bytes would find nothing. Inspect
compresses them with zstd, which `zipfile` reads only once `zipfile_zstd` is imported (before Python 3.14); it is
installed with Inspect. A hit is printed as a path and what matched, never the text, and the exit status is 4.

A file, an archive or a member of one that cannot be read is never passed over: it is printed as NOT SCANNED with
the reason, the rest is still searched, and the exit status is 6 when no key was found elsewhere. With neither a
hit nor an unread file the status is the command's own. `scan` does the search alone and needs no key file; with
one in place it looks for that key too.

Exit status: the command's; 3 when the key file is refused (nothing ran); 4 when the scan found a key; 6 when it
found none but could not read everything, or a `--scan` path was absent after the command, whatever its status.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import stat
import subprocess
import sys
import zipfile
from contextlib import suppress
from pathlib import Path
from typing import BinaryIO

with suppress(ImportError):  # before Python 3.14 the zstd method comes from this package, which Inspect installs
    import zipfile_zstd  # noqa: F401  (importing it teaches `zipfile` the method)

ENV_VAR = "ANTHROPIC_API_KEY"
FILE_VAR = "NITE_ANTHROPIC_KEY_FILE"
WRAPPED_VAR = "NITE_API_KEY_WRAPPED"  # set to 1 beside the key, so a run can tell it was started here
DEFAULT_FILE = "~/.config/nite-eval/anthropic.env"
MODES = (0o600, 0o400)
SHAPE = re.compile(rb"sk-ant-[A-Za-z0-9_\-]{16,}")  # long enough that the bare prefix in a doc or a test is no hit
CHUNK = 1 << 20
OVERLAP = 512  # longer than any key, so one cut across two chunks is still found
REFUSED, LEAKED, UNSCANNED = 3, 4, 6
UNREAD = "could not be read"


class KeyFileError(RuntimeError):
    """The key file is missing, not private, or holds no key. Its message never includes the file's contents."""


def key_file() -> Path:
    return Path(os.environ.get(FILE_VAR) or DEFAULT_FILE).expanduser()


def load_key(path: Path | None = None) -> str:
    """The key from the key file. Refuses a file that is not a regular file of this user's with mode 600 or 400."""
    path = path or key_file()
    try:
        info = path.lstat()
    except OSError as e:
        raise KeyFileError(f"{path}: {e.strerror or 'cannot be read'}") from None
    if not stat.S_ISREG(info.st_mode):
        raise KeyFileError(f"{path} is not a regular file")
    if info.st_uid != os.getuid():
        raise KeyFileError(f"{path} belongs to another user")
    mode = stat.S_IMODE(info.st_mode)
    if mode not in MODES:
        raise KeyFileError(f"{path} has mode {mode:03o}; it must be 600 (chmod 600)")
    for line in path.read_text().splitlines():
        name, eq, value = line.strip().removeprefix("export ").partition("=")
        if eq and name.strip() == ENV_VAR:
            value = value.strip().strip("\"'")
            if value:
                return value
    raise KeyFileError(f"{path} has no {ENV_VAR}=... line")


def _search(stream: BinaryIO, needles: list[bytes]) -> set[str]:
    """What a stream holds of the needles and of the key shape: "the key" and "a key-shaped string"."""
    found: set[str] = set()
    tail = b""
    while chunk := stream.read(CHUNK):
        window = tail + chunk
        if any(n in window for n in needles):
            found.add("the key")
        if SHAPE.search(window):
            found.add("a key-shaped string")
        tail = window[-OVERLAP:]
    return found


def _unread(where: str, e: Exception) -> tuple[str, str]:
    return where, f"{UNREAD}: {type(e).__name__}: {e}"


def _scan_file(path: Path, needles: list[bytes]) -> list[tuple[str, str]]:
    """A file's hits, and those of each member when it is a zip archive. Whatever cannot be read, the file, the
    archive or one member of it, is returned as a finding of its own and the rest is still searched."""
    hits: list[tuple[str, str]] = []
    try:
        with path.open("rb") as f:
            hits += [(str(path), what) for what in sorted(_search(f, needles))]
        if not zipfile.is_zipfile(path):
            return hits
        archive = zipfile.ZipFile(path)
    except Exception as e:  # nothing here may end the scan: an unread file is reported, never skipped
        return [*hits, _unread(str(path), e)]
    with archive as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            where = f"{path}!{member.filename}"
            try:
                with z.open(member) as f:
                    inner = io.BufferedReader(f)  # type: ignore[arg-type]
                    hits += [(where, what) for what in sorted(_search(inner, needles))]
            except Exception as e:  # an unsupported compression, a damaged or encrypted member
                hits.append(_unread(where, e))
    return hits


def scan(paths: list[Path], key: str | None = None) -> list[tuple[str, str]]:
    """(where, what) for every file under `paths` that holds `key` or a key-shaped string, and for every file or
    archive member that could not be read (`unread` picks those out). A path that does not exist is an error: a
    scan of nothing must not read as a clean scan, and neither must a scan of something it could not open."""
    needles = [key.encode()] if key else []
    hits: list[tuple[str, str]] = []
    for root in paths:
        if not root.exists():
            raise FileNotFoundError(f"{root}: nothing to scan")
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink())
        for path in files:
            hits += _scan_file(path, needles)
    return hits


def unread(hits: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [h for h in hits if h[1].startswith(UNREAD)]


def status_of(hits: list[tuple[str, str]], clean: int = 0) -> int:
    """4 when a key was found, 6 when none was but something could not be read, else `clean`."""
    if len(unread(hits)) < len(hits):
        return LEAKED
    return UNSCANNED if hits else clean


def report(hits: list[tuple[str, str]]) -> None:
    for where, what in hits:
        if what.startswith(UNREAD):
            print(f"NOT SCANNED: {where} {what}", file=sys.stderr)
        else:
            print(f"KEY LEAK: {where} holds {what}", file=sys.stderr)


def run(command: list[str], scan_paths: list[Path], path: Path | None = None) -> int:
    """Run `command` with the key in its environment, then scan. The command's status; 4 on a hit; 6 when a
    scan path is absent or something could not be read."""
    key = load_key(path)
    status = subprocess.run(command, env={**os.environ, ENV_VAR: key, WRAPPED_VAR: "1"}, check=False).returncode
    hits = scan([p for p in scan_paths if p.exists()], key)
    missing = [str(p) for p in scan_paths if not p.exists()]
    report(hits)
    if missing:  # a scan of nothing is not a clean scan: the command may have written somewhere else
        print(f"NOT SCANNED, absent after the run: {', '.join(missing)}; the command's own status was {status}",
              file=sys.stderr)  # fmt: skip
        return LEAKED if status_of(hits) == LEAKED else UNSCANNED
    return status_of(hits, clean=status)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run a command with the hosted-model key, and look for the key after.")
    sub = p.add_subparsers(dest="what", required=True)
    r = sub.add_parser("run", help="run COMMAND with the key in its environment, then scan")
    r.add_argument("--scan", action="append", required=True, type=Path, metavar="PATH",
                   help="a file or folder the command writes; searched for the key afterwards")  # fmt: skip
    r.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND [ARG ...]")
    s = sub.add_parser("scan", help="search files and folders for a key")
    s.add_argument("paths", nargs="+", type=Path)
    a = p.parse_args(argv)
    if a.what == "scan":
        try:
            key = load_key()
        except KeyFileError:
            key = None  # the shape is still looked for
        hits = scan(a.paths, key)
        report(hits)
        where = ", ".join(str(x) for x in a.paths)
        print(f"{len(hits) - len(unread(hits))} hit(s), {len(unread(hits))} not read, under {where}")
        return status_of(hits)
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        p.error("run needs a command after --")
    try:
        return run(command, a.scan)
    except KeyFileError as e:
        print(f"key file refused: {e}", file=sys.stderr)
        return REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
