#!/usr/bin/env python3
"""Run the suite as N processes at once, every test in exactly one, and add the parts up.

Usage: suite_parts.py N [pytest arguments]

Each part is `python -m pytest --part K/N` (tests/conftest.py) with a temporary folder of its own. Printed for each
part: its exit code, its summary line and its failures; then the total. The exit code is 0 only if every part
passed and the parts' shares add up to what each of them collected, so a test that no part ran cannot pass
unseen. A module skipped as a whole is reported by every part and counted once in the total. Run it from the
checkout, with the interpreter that has the suite's packages.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main(argv: list[str]) -> int:
    n, extra = int(argv[0]), argv[1:]
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="suite-parts-") as tmp:
        procs = []
        for k in range(n):
            log = (Path(tmp) / f"part-{k}.out").open("w")
            cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--part", f"{k}/{n}"]
            cmd += [f"--basetemp={tmp}/bt-{k}", *extra]
            procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in procs]
        texts = [(Path(tmp) / f"part-{k}.out").read_text() for k in range(n)]
    sums: dict[str, int] = {}
    collected, kept, whole_skips = set(), 0, []
    for k, text in enumerate(texts):
        note = re.search(r"collected=(\d+) kept=(\d+)", text)
        if note:
            collected.add(int(note[1]))
            kept += int(note[2])
        whole_skips += [int(m[1]) for m in [re.search(r"module_skips=(\d+)", text)] if m]
        lines = text.splitlines()
        last = next((x for x in reversed(lines) if re.search(r"\d+ \w+.* in [\d.]+s", x)), "NO SUMMARY")
        for count, word in re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected)", last):
            sums[word] = sums.get(word, 0) + int(count)
        print(f"part {k}: exit {codes[k]}; {last}")
        for line in lines:
            if line.startswith(("FAILED", "ERROR")):
                print(f"    {line}")
        if codes[k] not in (0, 5) and last == "NO SUMMARY":  # 5 is a part with no test in it
            print("\n".join(f"    {x}" for x in lines[-15:]))
    if whole_skips and "skipped" in sums:  # every part reported them: keep one part's count of them
        sums["skipped"] -= sum(whole_skips) - max(whole_skips)
    whole = len(collected) == 1 and kept == next(iter(collected))
    print(f"collected per part {sorted(collected)}; kept in all {kept} of {next(iter(collected), '?')}")
    print("TOTAL " + ", ".join(f"{v} {w}" for w, v in sums.items()) + f" in {time.monotonic() - start:.0f}s, {n} parts")
    ok = whole and all(c in (0, 5) for c in codes) and 0 in codes
    print("PARTS PASSED" if ok else "PARTS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
