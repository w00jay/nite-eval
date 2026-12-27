"""Prices, the estimate and the cap, with no network: the table as checked, the arithmetic, the long-prompt tier,
that an unpriced model is never free, that there is no cap-less budget, and that the dry run imports nothing that
could send a request.
"""

import argparse
import ast
import json
from pathlib import Path

import pytest

from nite_engine import cat72
from nite_engine.families import registered
from nite_engine.hook import api_prices as ap

SONNET, HAIKU, FABLE, OPUS = "claude-sonnet-5-6", "claude-haiku-5-5", "claude-fable-5-2", "claude-opus-5-6"


def test_the_table_is_the_one_checked():
    """Pinned: a changed price must come with a new CHECKED date, so this test is edited with both."""
    assert ap.CHECKED == "2026-12-27"
    got = {m: (p.input, p.output, p.cache_read, p.cache_write) for m, p in ap.PRICES.items()}
    assert got == {
        FABLE: (8.0, 40.0, 0.20, 10.0),
        OPUS: (4.0, 20.0, 0.20, 5.0),
        SONNET: (2.0, 10.0, 0.10, 2.5),
        HAIKU: (0.10, 0.50, 0.01, 0.125),
    }
    over = ap.PRICES[HAIKU].over
    assert ap.PRICES[HAIKU].threshold == 100_000 and over is not None
    assert (over.input, over.output, over.cache_read, over.cache_write) == (0.50, 2.50, 0.05, 0.625)


def test_cost_is_tokens_times_price_per_million():
    assert ap.cost(SONNET, 1_000_000, 0) == pytest.approx(2.0)
    assert ap.cost(SONNET, 0, 1_000_000) == pytest.approx(10.0)
    assert ap.cost(FABLE, 50_000, 15_000) == pytest.approx(0.40 + 0.60)
    assert ap.cost(OPUS, 10_000, 15_000, cache_read=40_000) == pytest.approx(0.04 + 0.30 + 0.008)
    assert ap.cost(SONNET, 0, 0, cache_write=1_000_000) == pytest.approx(2.5)


def test_haiku_pays_the_higher_price_only_past_the_threshold_and_cached_tokens_count_toward_it():
    assert ap.cost(HAIKU, 100_000, 1000) == pytest.approx(0.01 + 0.0005)
    assert ap.cost(HAIKU, 100_001, 1000) == pytest.approx(100_001 * 0.50 / 1e6 + 0.0025)
    assert ap.cost(HAIKU, 1, 0, cache_read=100_000) == pytest.approx(1 * 0.50 / 1e6 + 100_000 * 0.05 / 1e6)


def test_an_unpriced_model_raises_and_is_never_free():
    with pytest.raises(ap.UnpricedError, match="no price"):
        ap.cost("claude-opus-5", 1, 1)
    budget = ap.Budget(1.0)
    with pytest.raises(ap.UnpricedError):
        budget.charge("some-new-model", 10, 10)
    assert budget.spent_usd == 0.0


@pytest.mark.parametrize("cap", [0, -1, float("nan")])
def test_a_budget_needs_a_positive_cap(cap):
    with pytest.raises(ValueError, match="cap"):
        ap.Budget(cap)
    with pytest.raises(TypeError):
        ap.Budget()  # type: ignore[call-arg]


def test_the_budget_adds_up_and_stops_at_the_cap():
    budget = ap.Budget(0.05)
    budget.check()
    assert budget.charge(SONNET, 10_000, 1_000) == pytest.approx(0.03)
    budget.check()
    assert budget.remaining_usd == pytest.approx(0.02)
    budget.charge(HAIKU, 10_000, 1_000)
    budget.check()
    budget.charge(SONNET, 10_000, 0)
    assert budget.spent_usd == pytest.approx(0.03 + 0.0015 + 0.02)
    with pytest.raises(ap.BudgetExceededError, match="cap"):
        budget.check()
    assert budget.remaining_usd == 0.0 and set(budget.by_model) == {SONNET, HAIKU}


def test_max_cost_is_required_and_must_be_positive(capsys):
    parser = argparse.ArgumentParser()
    ap.add_max_cost_argument(parser)
    assert parser.parse_args(["--max-cost", "2.5"]).max_cost == 2.5
    for argv in ([], ["--max-cost", "0"], ["--max-cost", "-3"]):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)
    capsys.readouterr()


def test_every_registered_family_has_stored_usage_to_estimate_from():
    assert {f.name for f in registered()} <= set(ap.LOCAL_USAGE)


def test_the_estimate_is_the_stored_usage_scaled_and_priced():
    lines, left_out = ap.estimate(SONNET, ["gated_alert"], factor=1.0)
    (line,) = lines
    assert left_out == [] and line.requests == 13 and line.output_tokens == 3239
    assert line.input_tokens == 34056 + 13 * ap.TOOL_PROMPT_TOKENS
    assert line.usd == pytest.approx((13 * (line.input_tokens // 13) * 2.0 + 3239 * 10.0) / 1e6)
    scaled, _ = ap.estimate(SONNET, ["gated_alert"])
    assert scaled[0].output_tokens == round(3239 * 1.35) and scaled[0].usd > line.usd


def test_under_the_catalogue_only_the_families_read_against_it_are_estimated():
    names = [f.name for f in registered()]
    lines, left_out = ap.estimate(FABLE, names, condition=cat72.NAME)
    assert {x.family for x in lines} == set(cat72.REVIEWED)
    assert set(left_out) == set(names) - set(cat72.REVIEWED)
    plain, _ = ap.estimate(FABLE, ["gated_alert"])
    with_cat = next(x for x in lines if x.family == "gated_alert")
    assert with_cat.input_tokens - plain[0].input_tokens == 13 * round(ap.CAT72_LOCAL_TOKENS * 1.35)
    counted, _ = ap.estimate(FABLE, ["gated_alert"], condition=cat72.NAME, catalogue=30_000)
    assert counted[0].input_tokens - plain[0].input_tokens == 13 * 30_000
    with pytest.raises(ValueError, match="condition"):
        ap.estimate(FABLE, names, condition="other")


def test_a_family_with_no_stored_usage_is_left_out_not_priced_at_nothing():
    lines, left_out = ap.estimate(SONNET, ["gated_alert", "a_new_family"])
    assert [x.family for x in lines] == ["gated_alert"] and left_out == ["a_new_family"]


def test_the_catalogues_size_is_read_from_a_count_file():
    counts = {"counts": {SONNET: {
        "gated_alert.quiet.p1": {"input_tokens": 900},
        "gated_alert.quiet.p1@cat72": {"input_tokens": 36_900},
        "relay_verbatim.kb3.p1": {"input_tokens": 500},
        "relay_verbatim.kb3.p1@cat72": {"input_tokens": 36_700},
        "gated_alert.one_high.p1": {"input_tokens": 800},
        "gated_alert.one_high.p1@cat72": {"error": "refused", "status": 400},
    }}}  # fmt: skip
    assert ap.catalogue_tokens(counts, SONNET) == 36_100
    assert ap.catalogue_tokens(counts, HAIKU) is None and ap.catalogue_tokens({}, SONNET) is None


def test_the_dry_run_prints_an_estimate_per_model_and_a_total(tmp_path, capsys):
    counts = tmp_path / "c.json"
    rows = {"gated_alert.quiet.p1": {"input_tokens": 1000}, "gated_alert.quiet.p1@cat72": {"input_tokens": 41_000}}
    counts.write_text(json.dumps({"counts": {SONNET: rows}}))
    assert ap.main(["--model", SONNET, "--model", HAIKU, "--condition", "cat72", "--counts", str(counts)]) == 0
    out = capsys.readouterr().out
    assert "no request sent" in out and "prices checked 2026-12-27" in out and "all models: $" in out
    assert "catalogue 40000 tokens a request, counted" in out and "tokens a request, assumed" in out
    assert "left out (not read against cat72)" in out
    assert ap.main(["--model", FABLE]) == 0
    plain = capsys.readouterr().out
    assert "deep_marker" in plain and "left out" not in plain


def test_the_dry_run_cannot_send_anything():
    tree = ast.parse(Path(ap.__file__).read_text())
    tops = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            tops |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            tops.add(node.module.split(".")[0])
    assert tops <= {"__future__", "argparse", "json", "sys", "dataclasses", "pathlib", "nite_engine"}, tops
