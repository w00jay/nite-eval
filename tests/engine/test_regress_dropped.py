"""The regression check against a home made before a family was dropped: the home still holds that family's items, no
run can hold them any more, and the check does not say the run lacks them. It says how many there are."""

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import regress

from .test_home import DROPPED, FAIL, GATED, MOVE, T2, add_run, all_pass, item_id
from .test_regress import check

GONE = len(DROPPED.cases)
ALL = len(GATED.cases) + len(MOVE.cases) + GONE


@pytest.fixture
def older(tmp_path):
    """Two kept families and one dropped since, all passed by `m`."""
    for k, fam in enumerate((GATED, MOVE, DROPPED)):
        add_run(tmp_path / "older.db", f"fam-{k}", fam, all_pass(fam))
    return tmp_path / "older.db"


def test_a_whole_run_lacks_no_item_of_a_dropped_family_and_the_line_counts_them(older, tmp_path):
    add_run(tmp_path / "r.db", "fam-8", GATED, all_pass(GATED), started=T2)
    add_run(tmp_path / "r.db", "fam-9", MOVE, all_pass(MOVE), started=T2)
    result = check(older, tmp_path / "r.db")
    assert result["m"]["lacks"] == [] and result["m"]["baseline"] == ALL
    text = regress.render(result)
    assert f"0 lacking, 0 verdicts lost, 0 without a verdict (baseline {ALL}, {GONE} of it in dropped families)" in text
    assert "LACKS" not in text


def test_a_kept_item_the_run_did_not_run_is_still_lacking(older, tmp_path):
    add_run(tmp_path / "r.db", "fam-8", GATED, all_pass(GATED), started=T2)
    result = check(older, tmp_path / "r.db")
    assert result["m"]["lacks"] == sorted(item_id(MOVE, c) for c in MOVE.cases)
    assert f"  LACKS {len(MOVE.cases)}: move_ticket {len(MOVE.cases)}" in regress.render(result).splitlines()


def test_an_older_run_that_holds_the_dropped_family_is_compared_as_before(older, tmp_path):
    first = next(iter(DROPPED.cases))
    add_run(tmp_path / "r.db", "fam-9", DROPPED, all_pass(DROPPED) | {first: FAIL}, started=T2)
    got = check(older, tmp_path / "r.db")["m"]
    assert [f["item"] for f in got["flips"]] == [item_id(DROPPED, first)] and got["same"] == GONE - 1


def test_a_part_says_it_too(older, tmp_path):
    add_run(tmp_path / "r.db", "fam-8", GATED, all_pass(GATED), started=T2)
    text = regress.render(check(older, tmp_path / "r.db"), part=True)
    n = len(GATED.cases)
    assert f"({n} items run of the baseline's {ALL}, {GONE} of it in dropped families)" in text
