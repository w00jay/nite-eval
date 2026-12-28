"""The counts in a night's last line, from the rows of its record: jobs completed, items run, passed and without a
verdict, flips and lost verdicts as the regression lines count them, and the minutes on the card.
"""

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import nightly  # noqa: E402

LINE = "{m}: 2 same, {f} flips, 0 new, {v} verdicts lost, 0 without a verdict (2 items run of the baseline's 9)"


def job(model, verdict="completed", results=None, flips=0, lost=0, minutes: float | None = 1.5, regression=True):
    return {"model": model, "verdict": verdict, "results": results, "card_minutes": minutes,
            "regression": LINE.format(m=model, f=flips, v=lost) if regression else None}  # fmt: skip


def test_the_tally_counts_jobs_items_verdicts_flips_and_card_minutes_over_the_records_rows():
    jobs = [
        job("m", results={"a.x.p1": "pass", "a.y.p1": "fail", "a.z.p1": "does_not_fit"}, minutes=10.25),
        job("n", "stopped at regress: flips: 1", {"a.x.p1": "pass", "a.y.p1": "harness_fault"}, 1, 1, 20.5),
    ]
    assert nightly.tally(jobs) == (
        "1 of 2 jobs completed; 5 items run, 2 passed, 2 without a verdict; 1 flips, 1 verdicts lost; 30.8 card minutes"
    )


def test_a_job_with_no_regression_line_or_no_items_is_said_and_not_counted_as_clean():
    jobs = [
        job("m", results={"a.x.p1": "pass"}),
        job("n", "not started: no room", None, minutes=None, regression=False),
    ]
    assert nightly.tally(jobs) == (
        "1 of 2 jobs completed; 1 items run, 1 passed, 0 without a verdict; 0 flips, 0 verdicts lost "
        "(1 job with no regression line); 1.5 card minutes"
    )


def test_a_regression_line_from_before_lost_verdicts_were_counted_adds_none():
    old = job("m", results={"a.x.p1": "pass"}) | {"regression": "m: 58 same, 0 flips, 0 new, 0 without a verdict"}
    assert "0 flips, 0 verdicts lost;" in nightly.tally([old])
