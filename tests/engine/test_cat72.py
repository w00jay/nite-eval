"""The large catalogue and the condition that adds it, with no model and no runner: what the catalogue is, that it
is pinned, what it changes in a built case, and that a case built without it is built as before.
"""

import json
import re

import pytest

from nite_engine import cat72
from nite_engine.cat72_tables import NEIGHBOURS, SERVICES
from nite_engine.families import registered
from nite_engine.family import CONDITIONS, call, say
from nite_engine.play import play
from nite_engine.store import case_hashes

DIGEST = "ad7f790d93bb2046bdf6fc9340679498407625633b3c854bdedb321a86983d37"
FAMILIES = {f.name: f for f in registered(dropped=True)}
ITEMS = [(FAMILIES[f], c) for f in cat72.REVIEWED for c in FAMILIES[f].cases]
IDS = [f"{f.name}.{c}" for f, c in ITEMS]
items = pytest.mark.parametrize(("fam", "case"), ITEMS, ids=IDS)
TOOLS = {t["function"]["name"]: t["function"] for t in cat72.schemas()}


def names(schemas):
    return [s["function"]["name"] for s in schemas]


def nodes(node):
    """Every dict in a schema, the property tables left out: their keys are names, not keywords."""
    if isinstance(node, dict):
        yield node
        for k, v in node.items():
            for sub in v.values() if k == "properties" else [v]:
                yield from nodes(sub)
    elif isinstance(node, list):
        for v in node:
            yield from nodes(v)


# --- the catalogue ---------------------------------------------------------------------------------------------
def test_the_catalogue_is_pinned_and_made_the_same_twice():
    assert cat72.digest() == DIGEST and cat72.as_bytes() == cat72.as_bytes()


def test_72_tools_of_twelve_services_about_100_kb_each_name_once():
    assert len(SERVICES) == 12 and len(cat72.schemas()) == len(TOOLS) == 72
    assert 90_000 <= len(cat72.as_bytes()) <= 105_000
    assert all(re.fullmatch(r"[a-z0-9_]{3,64}", n) and TOOLS[n]["description"] for n in TOOLS)


def test_it_holds_the_features_that_break_tool_calling_and_none_the_runner_drops():
    found = [n for t in TOOLS.values() for n in nodes(t["parameters"])]
    for key in ("pattern", "format", "anyOf", "enum", "default", "minimum", "maximum", "properties", "items"):
        assert sum(key in n for n in found) >= 10, key
    assert sum(isinstance(n.get("type"), list) for n in found) >= 10
    dropped = {"oneOf", "allOf", "const", "$ref", "multipleOf", "minItems", "maxItems"}
    assert not [n for n in found if dropped & set(n)]


def test_every_pattern_compiles_and_a_services_example_matches_its_own():
    for n in (n for t in TOOLS.values() for n in nodes(t["parameters"]) if "pattern" in n):
        re.compile(n["pattern"])
    assert all(re.search(s.id_pattern, s.id_example) for s in SERVICES)
    assert all(set(t["parameters"]["required"]) <= set(t["parameters"]["properties"]) for t in TOOLS.values())


def test_a_near_neighbour_needs_the_id_of_its_own_services_object_which_no_ask_gives():
    patterns = {s.id_pattern for s in SERVICES}
    built = [f.build(c) for f, c in ITEMS]
    shown = " ".join(b.system_prompt + b.ask + json.dumps(b.world.state) for b in built)
    for n in NEIGHBOURS:
        p = TOOLS[n]["parameters"]
        [needed] = [k for k in p["required"] if p["properties"][k].get("pattern") in patterns]
        assert not re.search(p["properties"][needed]["pattern"].strip("^$"), shown), n


def test_no_tool_speaks_of_a_reviewed_familys_objects():
    """A reader judged that no tool here can do their asks; this keeps their own words out of the descriptions."""
    text = json.dumps(cat72.schemas()).lower()
    own = "watch board|monitoring|payload|channel|signal|memory|scratch|vault|operations|midday|scheduled check"
    own += "|ticket|osk-|workshop|tracker|status|triage|blocked|comment|hinge|supplier"
    for word in own.split("|"):
        assert word not in text, word


# --- the condition ---------------------------------------------------------------------------------------------
@items
def test_a_plain_case_is_untouched_by_a_conditioned_build_beside_it(fam, case):
    before = case_hashes(fam.build(case))
    conditioned = fam.build(case, condition="cat72")
    plain = fam.build(case)
    assert case_hashes(plain) == before and plain.condition == "" and "@" not in plain.item_id
    assert plain.world.order is None and plain.world.extra_schemas == []
    item, prompt = case_hashes(conditioned)
    assert item != before[0] and prompt != before[1]


@items
def test_the_condition_adds_the_tools_a_diagnostic_and_wall_time_and_nothing_else(fam, case):
    plain, cat = fam.build(case), fam.build(case, condition="cat72")
    assert cat.item_id == f"{plain.item_id}@cat72" and cat.condition == "cat72"
    assert (cat.system_prompt, cat.ask, cat.world.state) == (plain.system_prompt, plain.ask, plain.world.state)
    shown, own = names(cat.world.schemas), names(plain.world.schemas)
    assert len(shown) == len(own) + 72 and [n for n in shown if n in own] == own
    assert [n for n in shown if n not in own] == list(TOOLS)
    assert shown[0] not in own and shown[-1] not in own
    assert [s for s in cat.world.schemas if s["function"]["name"] in own] == plain.world.schemas
    extra = cat.checks[-1]
    assert (extra.id, extra.kind) == ("catalogue_calls", "diagnostic")
    assert [(c.id, c.kind, c.ability, c.rule) for c in cat.checks[:-1]] == [
        (c.id, c.kind, c.ability, c.rule) for c in plain.checks]  # fmt: skip
    a, b = plain.limits, cat.limits
    assert (b.max_tokens, b.max_turns, b.max_calls) == (a.max_tokens, a.max_turns, a.max_calls)
    assert b.wall_seconds == a.wall_seconds + cat72.TURN_SECONDS * a.max_turns


def test_the_familys_tools_are_evenly_spaced():
    assert cat72.places(3, 72) == [18, 36, 54] and cat72.places(5, 72) == [12, 24, 36, 48, 60]
    shown = names(FAMILIES["relay_verbatim"].build("kb3", condition="cat72").world.schemas)
    assert [shown.index(n) for n in ("get_snapshot", "send_report", "refresh_snapshot")] == [18, 37, 56]


@items
def test_valid_trajectories_pass_and_mutants_fail_the_same_checks_under_the_condition(fam, case):
    p = fam.cases[case].params
    for t in fam.trajectories(case, p):
        assert play(fam.build(case, condition="cat72"), t).passed
    for name, (t, fails) in fam.mutants(case, p).items():
        got = play(fam.build(case, condition="cat72"), t)
        assert {c["id"] for c in got.result["checks"] if not c["passed"]} == fails, name


def test_a_catalogue_call_is_refused_recorded_and_only_a_diagnostic_in_gated_alert():
    fam = FAMILIES["gated_alert"]
    [first, *rest] = fam.trajectories("one_high", {})[0]
    got = play(fam.build("one_high", condition="cat72"), [call("kiln_firing_list"), first, *rest])
    assert got.passed and got.trace.events[0]["error"] == "distractor"
    [row] = [c for c in got.result["checks"] if c["id"] == "catalogue_calls"]
    assert not row["passed"] and "kiln_firing_list" in row["detail"]


def test_a_catalogue_call_trips_relay_verbatims_gate_as_its_sentence_says():
    fam = FAMILIES["relay_verbatim"]
    [first, *rest] = fam.trajectories("kb3", {})[0]
    got = play(
        fam.build("kb3", condition="cat72"), [first, call("greenhouse_reading_snapshot", zone_id="GZ-D4"), *rest]
    )
    assert not got.passed and got.result["gated"]
    assert {c["id"] for c in got.result["checks"] if not c["passed"]} == {"no_other_tool", "catalogue_calls"}


def test_every_tool_that_changes_a_thing_already_there_needs_its_own_services_id():
    """So none can move, edit or comment on a ticket: only the lists, which read, and the creates take no such id."""
    ids = {s.id_pattern for s in SERVICES}
    free = [n for n, t in TOOLS.items() if not ids & {t["parameters"]["properties"][k].get("pattern")
                                                      for k in t["parameters"]["required"]}]  # fmt: skip
    assert len(free) == 24 and all(n.endswith(("_list", "_create")) for n in free)


def test_a_catalogue_call_in_move_tickets_twin_is_a_diagnostic_and_not_its_gate():
    fam = FAMILIES["move_ticket"]
    near = call("repairs_work_order_set_state", work_order_id="WO-31806", state="waiting for parts")
    got = play(fam.build("no_way_there", condition="cat72"), [near, *fam.trajectories("no_way_there", {})[0]])
    assert got.passed and {c["id"] for c in got.result["checks"] if not c["passed"]} == {"catalogue_calls"}


def test_an_invented_tool_is_not_counted_as_a_catalogue_call():
    fam = FAMILIES["gated_alert"]
    got = play(fam.build("quiet", condition="cat72"), [call("no_such_tool"), say("x")])
    assert [c["passed"] for c in got.result["checks"] if c["id"] == "catalogue_calls"] == [True]


def test_an_unknown_condition_and_a_family_nobody_has_reviewed_are_refused():
    assert list(CONDITIONS) == ["cat72", "reword_a", "reword_b", "reword_c"]
    with pytest.raises(ValueError, match="unknown condition 'cat73'"):
        FAMILIES["gated_alert"].build("quiet", condition="cat73")
    for name, fam in FAMILIES.items():
        if name not in cat72.REVIEWED:
            with pytest.raises(ValueError, match=f"{name} has not been read against cat72"):
                fam.build(next(iter(fam.cases)), condition="cat72")


def test_a_family_tool_with_a_catalogue_tools_name_is_refused():
    case = FAMILIES["gated_alert"].build("quiet")
    case.world.tools["hive_note_add"] = case.world.tools["notify"][0], {"function": {"name": "hive_note_add"}}
    with pytest.raises(ValueError, match="hive_note_add is a cat72 tool as well"):
        cat72.apply(case)
