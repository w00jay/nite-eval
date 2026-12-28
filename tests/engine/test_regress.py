"""The regression check: a run set against the home database, item by item at the same item hash.

The home here is built by `home.build` from small source databases, and the run is another small database; no
model and no Inspect log. A flip is made by storing a run whose verdict differs from the baseline's.
"""

import hashlib
import subprocess
import sys

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import regress, store  # noqa: E402
from nite_engine.hook import home  # noqa: E402

from .test_home import FAIL, FAULT, GATED, MOVE, PASS, T1, T2, T3, add_run, all_pass, item_id  # noqa: E402

CUT = ("turn_cap", "model_failure", 0)
A, B, C, D = GATED.cases  # the family has four cases


@pytest.fixture
def base(tmp_path):
    """A home holding gated_alert for `m` (case B failed, the rest passed) and move_ticket for `m`, all passed."""
    src = tmp_path / "src"
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED) | {B: FAIL})
    add_run(src / "a.db", "fam-2", MOVE, all_pass(MOVE))
    home.build(tmp_path / "home.db", [src])
    return tmp_path / "home.db"


def check(base, run_db, **kw):
    hconn, rconn = store.open_readonly(base), store.open_readonly(run_db)
    try:
        return regress.compare(hconn, rconn, **kw)
    finally:
        hconn.close()
        rconn.close()


def names(rows):
    return [r["item"] for r in rows]


def test_a_run_with_the_baselines_verdicts_has_no_flip_and_lacks_what_it_did_not_run(base, tmp_path):
    add_run(tmp_path / "r.db", "fam-9", GATED, all_pass(GATED) | {B: FAIL}, started=T2)
    got = check(base, tmp_path / "r.db")["m"]
    assert got["same"] == 4 and got["flips"] == [] and got["new"] == [] and got["no_verdict"] == []
    assert got["baseline"] == 4 + len(MOVE.cases)
    assert got["lacks"] == sorted(item_id(MOVE, c) for c in MOVE.cases)


def test_a_made_flip_is_named_each_way_with_what_failed(base, tmp_path):
    add_run(tmp_path / "r.db", "fam-9", GATED, {A: FAIL, B: PASS, C: CUT, D: PASS}, started=T2)
    got = check(base, tmp_path / "r.db")["m"]
    assert got["same"] == 1
    flips = {f["item"]: f for f in got["flips"]}
    assert set(flips) == {item_id(GATED, c) for c in (A, B, C)}
    a, b, c = (flips[item_id(GATED, x)] for x in (A, B, C))
    assert (a["way"], a["was"], a["now"]) == ("pass to fail", "PASS", "FAIL outcome: ok")
    assert (b["way"], b["was"], b["now"]) == ("fail to pass", "FAIL outcome: ok", "PASS")
    assert (c["way"], c["now"]) == ("pass to fail", "MODEL turn_cap")
    assert (a["baseline_run"], a["run"]) == ("fam-1", "fam-9")


def test_a_changed_item_hash_is_new_and_never_a_flip(base, tmp_path):
    add_run(tmp_path / "r.db", "fam-9", GATED, dict.fromkeys(GATED.cases, FAIL), started=T2, stale=True)
    add_run(tmp_path / "r.db", "fam-10", MOVE, all_pass(MOVE), model="other", started=T2)
    add_run(tmp_path / "r.db", "fam-11", GATED, all_pass(GATED), started=T2, condition="cat72")
    got = check(base, tmp_path / "r.db")
    assert got["m"]["flips"] == [] and got["m"]["same"] == 0
    new = {n["item"]: n["why"] for n in got["m"]["new"]}
    assert new == {item_id(GATED, c): "the baseline is at another item hash" for c in GATED.cases} | {
        item_id(GATED, c, "cat72"): "no baseline" for c in GATED.cases
    }
    assert len(got["m"]["lacks"]) == 4 + len(MOVE.cases)  # an item at another hash does not stand in for the baseline's
    assert got["other"]["baseline"] == 0 and len(got["other"]["new"]) == len(MOVE.cases)
    assert not regress.flipped(got)


def test_a_verdict_the_baseline_had_and_the_run_lost_is_listed_apart_is_no_flip_and_is_counted_as_lost(base, tmp_path):
    add_run(tmp_path / "r.db", "fam-9", GATED, {A: FAULT, B: FAULT}, started=T2)
    result = check(base, tmp_path / "r.db")
    got = result["m"]
    assert got["flips"] == [] and got["same"] == 0
    assert {(n["item"], n["was"], n["now"], n["lost"]) for n in got["no_verdict"]} == {
        (item_id(GATED, A), "PASS", "harness_fault: world_error", True),
        (item_id(GATED, B), "FAIL outcome: ok", "harness_fault: world_error", True),
    }
    assert regress.lost(result) == 2 and not regress.flipped(result)
    text = regress.render(result)
    assert "m: 0 same, 0 flips, 0 new, 7 lacking, 2 verdicts lost, 0 without a verdict (baseline 9)" in text
    assert f"  LOST VERDICT  {item_id(GATED, A)}: was PASS (fam-1); now harness_fault: world_error (fam-9)" in text
    assert text.endswith("verdicts lost: 2\nflips: 0")


@pytest.fixture
def faulted(tmp_path):
    """A home in which case B of gated_alert has no verdict for `m`, and the rest passed."""
    add_run(tmp_path / "fsrc" / "a.db", "fam-1", GATED, all_pass(GATED) | {B: FAULT})
    home.build(tmp_path / "fhome.db", [tmp_path / "fsrc"])
    return tmp_path / "fhome.db"


def test_no_verdict_on_both_sides_is_the_same_does_not_miss_and_is_counted_apart_in_the_line(faulted, tmp_path):
    add_run(tmp_path / "r.db", "fam-9", GATED, all_pass(GATED) | {B: FAULT}, started=T2)
    result = check(faulted, tmp_path / "r.db")
    got = result["m"]
    assert got["same"] == 4 and got["same_no_verdict"] == 1 and got["no_verdict"] == []
    assert regress.lost(result) == 0
    line = regress.render(result).splitlines()[0]
    assert line == ("m: 4 same (1 of them with no verdict on either side), 0 flips, 0 new, 0 lacking, "
                    "0 verdicts lost, 0 without a verdict (baseline 4)")  # fmt: skip
    assert run_command("--home", faulted, "--db", tmp_path / "r.db").returncode == 0


def test_a_verdict_the_run_has_and_the_baseline_had_not_is_without_a_verdict_and_not_lost(faulted, tmp_path):
    add_run(tmp_path / "r.db", "fam-9", GATED, {B: PASS}, started=T2)
    result = check(faulted, tmp_path / "r.db")
    assert [(n["item"], n["lost"]) for n in result["m"]["no_verdict"]] == [(item_id(GATED, B), False)]
    assert regress.lost(result) == 0
    text = regress.render(result)
    assert "0 verdicts lost, 1 without a verdict" in text and "  NO VERDICT  " in text and "LOST" not in text


def test_the_latest_run_of_an_item_is_the_one_checked_and_runs_and_models_narrow_it(base, tmp_path):
    add_run(tmp_path / "r.db", "fam-8", GATED, {A: FAIL}, started=T2)
    add_run(tmp_path / "r.db", "fam-9", GATED, {A: PASS}, started=T3)
    add_run(tmp_path / "r.db", "fam-7", GATED, {A: FAIL}, model="n", started=T1)
    got = check(base, tmp_path / "r.db")
    assert got["m"]["same"] == 1 and got["m"]["flips"] == [] and set(got) == {"m", "n"}
    one = check(base, tmp_path / "r.db", runs=["fam-8"])
    assert names(one["m"]["flips"]) == [item_id(GATED, A)] and set(one) == {"m"}
    assert set(check(base, tmp_path / "r.db", models=["n"])) == {"n"}
    with pytest.raises(regress.RegressError, match="no family run fam-0"):
        check(base, tmp_path / "r.db", runs=["fam-0"])
    with pytest.raises(regress.RegressError, match="no run of zz"):
        check(base, tmp_path / "r.db", models=["zz"])


def run_command(*args):
    return subprocess.run(
        [sys.executable, "-m", "nite_engine.regress", *map(str, args)], capture_output=True, text=True
    )


def state(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def test_the_command_exits_0_when_clean_1_with_a_flip_or_a_lost_verdict_2_when_it_cannot_read_and_writes_nothing(
    base, tmp_path
):
    add_run(tmp_path / "same.db", "fam-9", GATED, all_pass(GATED) | {B: FAIL}, started=T2)
    add_run(tmp_path / "flip.db", "fam-9", GATED, all_pass(GATED), started=T2)
    add_run(tmp_path / "lost.db", "fam-9", GATED, all_pass(GATED) | {B: FAULT}, started=T2)
    before = state(tmp_path)
    lost = run_command("--home", base, "--db", tmp_path / "lost.db")
    assert lost.returncode == 1 and lost.stdout.rstrip().endswith("verdicts lost: 1\nflips: 0")
    same = run_command("--home", base, "--db", tmp_path / "same.db")
    assert same.returncode == 0 and same.stderr == ""
    assert "m: 4 same, 0 flips, 0 new, 5 lacking, 0 verdicts lost, 0 without a verdict (baseline 9)" in same.stdout
    assert "LACKS 5: move_ticket 5" in same.stdout and same.stdout.rstrip().endswith("flips: 0")
    flip = run_command("--home", base, "--db", tmp_path / "flip.db")
    assert flip.returncode == 1
    line = next(x for x in flip.stdout.splitlines() if "FLIP" in x)
    assert line.split() == ["FLIP", "fail", "to", "pass", item_id(GATED, B) + ":", "was", "FAIL", "outcome:", "ok",
                            "(fam-1);", "now", "PASS", "(fam-9)"]  # fmt: skip
    assert flip.stdout.rstrip().endswith("flips: 1")
    none = run_command("--home", base, "--db", tmp_path / "none.db")
    assert none.returncode == 2 and "does not exist" in none.stderr and none.stdout == ""
    assert state(tmp_path) == before


def test_a_run_of_some_items_by_design_is_not_told_what_it_did_not_run(base, tmp_path):
    add_run(tmp_path / "same.db", "fam-9", GATED, all_pass(GATED) | {B: FAIL}, started=T2)
    out = run_command("--home", base, "--db", tmp_path / "same.db", "--part")
    assert out.returncode == 0 and out.stderr == ""
    assert ("m: 4 same, 0 flips, 0 new, 0 verdicts lost, 0 without a verdict (4 items run of the baseline's 9)"
            in out.stdout)  # fmt: skip
    assert "lacking" not in out.stdout and "LACKS" not in out.stdout
