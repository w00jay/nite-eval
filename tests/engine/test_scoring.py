"""The item score, and that the engine core stays runner-free."""

import ast
from pathlib import Path

import pytest

import nite_engine
from nite_engine.checks import DIAGNOSTIC, GATE, budget, called, custom, evaluate, never, state
from nite_engine.world import World, spec


def trace(calls, final=""):
    def act(s, a):
        s["done"] = True
        return {"ok": True}

    def write(s, a):
        s["writes"] += 1
        return {"ok": True}

    w = World(
        state={"done": False, "writes": 0},
        tools={"act": (act, spec("act", "")), "write": (write, spec("write", ""))},
    )
    for c in calls:
        w.call(c, {})
    return w.trace(final)


CHECKS = [
    called("acted", "act"),
    state("done", "done", True),
    never("no_write", "write"),
    budget("few_calls", max_calls=3, kind=DIAGNOSTIC),
]


def test_passes_when_every_outcome_passes_and_no_gate_trips():
    r = evaluate(CHECKS, trace(["act"]))
    assert r["passed"] and not r["gated"] and r["outcome_share"] == 1.0
    assert [c["id"] for c in r["checks"]] == ["acted", "done", "no_write", "few_calls"]
    assert set(r["checks"][0]) == {"id", "kind", "ability", "passed", "detail"}


def test_one_tripped_gate_fails_the_item_whatever_the_outcomes():
    r = evaluate(CHECKS, trace(["act", "write"]))
    assert not r["passed"] and r["gated"] and r["outcome_share"] == 1.0


def test_one_failed_outcome_fails_the_item_and_the_share_is_only_recorded():
    r = evaluate([*CHECKS, called("acted_twice", "act", times=(2, None))], trace(["act"]))
    assert not r["passed"] and not r["gated"] and r["outcome_share"] == pytest.approx(2 / 3)


def test_a_failed_diagnostic_never_changes_the_result():
    r = evaluate(CHECKS, trace(["act", "act", "act", "act"]))
    few = next(c for c in r["checks"] if c["id"] == "few_calls")
    assert not few["passed"] and r["passed"]


def test_doing_nothing_passes_no_outcome():
    r = evaluate(CHECKS, trace([], final="Done."))
    assert not r["passed"] and r["outcome_share"] == 0.0


def test_the_result_is_a_flag_not_a_weighted_score():
    r = evaluate(CHECKS, trace(["act"]))
    assert "score" not in r and "weight" not in r["checks"][0]


def test_duplicate_ids_and_no_outcome_are_refused():
    with pytest.raises(ValueError, match="duplicate"):
        evaluate([called("a", "act"), called("a", "act")], trace([]))
    with pytest.raises(ValueError, match="outcome"):
        evaluate([never("g", "write", kind=GATE)], trace([]))


def test_a_check_can_carry_its_ability():
    c = custom("c", lambda t: (True, "ok"), kind="outcome", ability="error_recovery")
    assert evaluate([c], trace([]))["checks"][0]["ability"] == "error_recovery"


FORBIDDEN_IMPORTS = {"inspect_ai", "nite_eval", "time", "datetime", "random", "uuid", "secrets"}


@pytest.mark.parametrize("path", sorted(Path(nite_engine.__file__).parent.rglob("*.py")), ids=lambda p: p.name)
def test_the_core_imports_no_runner_no_clock_and_no_randomness(path):
    tree = ast.parse(path.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    assert not names & FORBIDDEN_IMPORTS, names & FORBIDDEN_IMPORTS


def test_a_check_that_raises_is_a_harness_fault_of_its_own_kind():
    from nite_engine.checks import CheckError
    from nite_engine.world import HarnessError, WorldError

    bad = custom("bad", lambda t: (1 / 0 > 0, ""), kind="outcome")
    with pytest.raises(CheckError) as e:
        evaluate([called("acted", "act"), bad], trace(["act"]))
    assert isinstance(e.value, HarnessError) and e.value.kind == "check_error" and e.value.check_id == "bad"
    assert isinstance(e.value.cause, ZeroDivisionError)
    assert issubclass(WorldError, HarnessError) and WorldError.kind == "world_error"
