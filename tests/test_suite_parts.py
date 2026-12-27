"""The suite in parts: every test runs in exactly one part, and the parts are added up.

One process takes about forty minutes over the whole suite, most of it waiting and not computing, so it is run as
several processes at once: `--part K/N` (tests/conftest.py) keeps one share of the collected tests and
`scripts/suite_parts.py N` starts the N parts, adds their counts and fails if any part failed or if the shares do
not add up to what was collected.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from .conftest import in_part

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "suite_parts.py"
IDS = [f"tests/test_x.py::test_case[{i}]" for i in range(500)]


@pytest.mark.parametrize("n", [1, 2, 8, 44])
def test_every_test_is_in_exactly_one_part(n: int):
    assert all(sum(in_part(i, f"{k}/{n}") for k in range(n)) == 1 for i in IDS)


def test_a_share_depends_on_the_tests_name_alone_so_two_processes_agree_whatever_order_they_collect_in():
    assert [i for i in reversed(IDS) if in_part(i, "3/8")] == [i for i in IDS if in_part(i, "3/8")][::-1]
    assert 30 < sum(in_part(i, "3/8") for i in IDS) < 95  # near an eighth of 500, not all or none


@pytest.mark.parametrize("part", ["8/8", "-1/8", "x/8", "3", "3/0"])
def test_a_part_that_cannot_be_is_an_error(part: str):
    with pytest.raises(ValueError):
        in_part(IDS[0], part)


def collected(*args: str) -> set[str]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "--collect-only",
        "-q",
        "-p",
        "no:cacheprovider",
        "tests/test_suite_parts.py",
    ]
    out = subprocess.run([*cmd, *args], cwd=ROOT, capture_output=True, text=True).stdout
    return {x for x in out.splitlines() if "::" in x}


def test_the_option_splits_a_real_collection_with_nothing_lost_and_nothing_twice():
    whole, parts = collected(), [collected("--part", f"{k}/3") for k in range(3)]
    assert len(whole) > 10 and set().union(*parts) == whole
    assert sum(len(p) for p in parts) == len(whole)


def test_the_runner_adds_the_parts_up_and_fails_when_a_part_fails(tmp_path: Path):
    only = ["tests/test_suite_parts.py", "-k", "exactly_one_part or cannot_be"]
    good = subprocess.run([sys.executable, str(RUNNER), "3", *only], cwd=ROOT, capture_output=True, text=True)
    assert good.returncode == 0, good.stdout + good.stderr
    total = re.search(r"TOTAL (\d+) passed.* 3 parts", good.stdout)
    assert total and int(total[1]) == 9
    assert "kept in all 12 of 12" in good.stdout  # the shares are of the whole file, before `-k` chooses
    bad = subprocess.run(
        [sys.executable, str(RUNNER), "2", "tests/no_such_test.py"], cwd=ROOT, capture_output=True, text=True
    )
    assert bad.returncode != 0
