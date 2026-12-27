#!/usr/bin/env python3
"""Refuse a push whose commits hold a private detail. Standard library only.

A push to a public repository cannot be taken back, so this reads what a push would send before it leaves: every
line the commits add, every path they touch and every message. A line that was added and later removed is still
read, because the history is what is sent. Each is checked against two lists:

- the tracked list of general patterns, `config/prepush_patterns.txt` (regular expressions);
- a local list of words that are themselves private and so cannot be in a public file: one plain word a line,
  matched in any case. It is optional; its absence is printed.

As a pre-push hook:   prepush_scan.py --patterns FILE --local FILE --hook REMOTE   (git's lines on stdin)
By hand:              prepush_scan.py --revs origin/main..my-branch
To install the hook:  prepush_scan.py --install

`--install` puts the hook, with a copy of this script and of the tracked list, in the hooks folder of the
checkout it is run from, so a branch cut before this script existed is scanned too. Run it again after either
file changes. In a linked worktree the hook is that worktree's alone: it goes in the worktree's own git folder
and `core.hooksPath` is set in the worktree's own config, which needs `extensions.worktreeConfig` in the shared one.

Exit 0: nothing found. Exit 1: something found, each printed with its commit and place. Exit 2: the scan could
not be done (no tracked list, a git error), which refuses the push as well.

Not read: a binary file's contents, an author's name or address, and anything already on the remote.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

ZERO = "0" * 40
HOOK = """#!/bin/sh
# Installed by scripts/prepush_scan.py --install: refuses a push whose commits hold a private detail.
here=$(cd "$(dirname "$0")" && pwd)
exec python3 "$here/prepush_scan.py" --patterns "$here/prepush_patterns.txt" --local "$here/prepush-scan.local" \\
  --hook "$1"
"""


class Pattern(NamedTuple):
    shown: str
    regex: re.Pattern[str]


class Hit(NamedTuple):
    commit: str
    where: str
    text: str
    shown: str


class ScanError(Exception):
    pass


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], capture_output=True, text=True, errors="replace")
    if done.returncode != 0:
        raise ScanError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def _lines(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text().splitlines() if x.strip() and not x.lstrip().startswith("#")]


def load_patterns(tracked: Path, local: Path | None) -> list[Pattern]:
    """The tracked expressions, then the local words as plain text in any case."""
    if not tracked.is_file():
        raise ScanError(f"no tracked list at {tracked}")
    patterns = [Pattern(x, re.compile(x)) for x in _lines(tracked)]
    if not patterns:
        raise ScanError(f"the tracked list at {tracked} is empty")
    if local is not None and local.is_file():
        patterns += [
            Pattern("a word of the local list", re.compile(re.escape(x), re.IGNORECASE)) for x in _lines(local)
        ]
    return patterns


def first_hit(text: str, patterns: list[Pattern]) -> str | None:
    return next((p.shown for p in patterns if p.regex.search(text)), None)


def commits_to_send(hook_lines: list[str], remote: str) -> list[str]:
    """The commits of every pushed ref that no branch of the remote, as last fetched, already has."""
    shas: list[str] = []
    for line in hook_lines:
        parts = line.split()
        if len(parts) != 4:
            raise ScanError(f"not a pre-push line: {line!r}")
        if parts[1] != ZERO:  # all zeros is a branch being deleted: nothing is sent
            shas += git("rev-list", parts[1], "--not", f"--remotes={remote}").split()
    return list(dict.fromkeys(shas))


def added(sha: str) -> list[tuple[str, str]]:
    """(place, text) for the message, each path and each added line of one commit."""
    out = [("message", x) for x in git("show", "-s", "--format=%B", sha).splitlines()]
    parents = len(git("rev-list", "--parents", "-n", "1", sha).split()) - 1
    width = max(parents, 1)  # a merge's diff has one marker column a parent; a line it adds has no "-" in them
    path = "?"
    for line in git("show", "--format=", "--unified=0", "--no-color", "--no-ext-diff", "--cc", sha).splitlines():
        if line.startswith("+++ "):
            path = line[4:].removeprefix("b/")
            out.append((path, path))
        elif line.startswith(("--- ", "diff ", "index ", "@@")):
            continue
        elif "+" in line[:width] and "-" not in line[:width]:
            out.append((path, line[width:]))
    return out


def scan(shas: list[str], patterns: list[Pattern]) -> list[Hit]:
    hits = []
    for sha in shas:
        for where, text in added(sha):
            shown = first_hit(text, patterns)
            if shown:
                hits.append(Hit(sha[:7], where, text.strip()[:160], shown))
    return hits


def install() -> int:
    """Put the hook and its copies in this checkout's hooks folder; in a linked worktree, for that worktree only."""
    git_dir = Path(git("rev-parse", "--path-format=absolute", "--git-dir").strip())
    common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir").strip())
    if git_dir == common:
        hooks = Path(git("rev-parse", "--path-format=absolute", "--git-path", "hooks").strip())
    else:
        hooks = git_dir / "hooks"
        git("config", "extensions.worktreeConfig", "true")
        git("config", "--worktree", "core.hooksPath", str(hooks))
    hooks.mkdir(parents=True, exist_ok=True)
    if (hooks / "pre-push").exists() and "prepush_scan.py" not in (hooks / "pre-push").read_text():
        raise ScanError(f"{hooks / 'pre-push'} is another hook; it was left as it is")
    shutil.copyfile(Path(__file__).resolve(), hooks / "prepush_scan.py")
    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "config" / "prepush_patterns.txt", hooks / "prepush_patterns.txt"
    )
    (hooks / "pre-push").write_text(HOOK)
    (hooks / "pre-push").chmod(0o755)
    print(f"installed {hooks / 'pre-push'}")
    print(f"local list (optional, one plain word a line): {hooks / 'prepush-scan.local'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--patterns", type=Path, default=here.parent / "config" / "prepush_patterns.txt")
    parser.add_argument("--local", type=Path, default=None, help="the local list of private words")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--hook", metavar="REMOTE", help="read git's pre-push lines from stdin")
    what.add_argument("--revs", help="a range to read, such as origin/main..my-branch")
    what.add_argument("--install", action="store_true", help="install the pre-push hook in this checkout")
    args = parser.parse_args(argv)
    try:
        if args.install:
            return install()
        patterns = load_patterns(args.patterns, args.local)
        if args.hook:
            shas = commits_to_send(sys.stdin.read().splitlines(), args.hook)
        else:
            shas = git("rev-list", args.revs).split()
        hits = scan(shas, patterns)
    except ScanError as err:
        print(f"pre-push scan: could not be done, so the push is refused: {err}")
        return 2
    local = "with the local list" if args.local and args.local.is_file() else "no local list"
    count = f"{len(shas)} commit{'' if len(shas) == 1 else 's'}"
    for hit in hits:
        print(f"{hit.commit} {hit.where}: {hit.text}    [{hit.shown}]")
    if hits:
        print(f"pre-push scan: REFUSED, {len(hits)} found in {count}, {len(patterns)} patterns, {local}")
        return 1
    print(f"pre-push scan: passed, {count}, {len(patterns)} patterns, {local}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
