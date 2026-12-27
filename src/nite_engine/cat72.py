"""The large catalogue, `@cat72`: 72 invented tools put among a family's own, to ask whether an ability survives a
long tool list. It is a condition added to a family's built case (`Family.build(..., condition="cat72")`), not a
family.

Twelve invented services with six tools each: list, get, create, update, set the state, and one of the service's
own. The schemas are about the size agents really send and use the features that have broken tool calling before:
`pattern`, `format`, `anyOf`, lists of types, nested objects, enums, defaults and bounds. There is no `oneOf`,
`allOf`, `const`, `$ref`, `multipleOf`, `minItems` or `maxItems`: the runner's schema class has no field for them and
drops them without a word. The native path's own model class (`hook/native_path.py`) keeps `pattern` and the bounds,
which Inspect's would take out.

Every name here is made up and nothing describes a real service. It is all made from `cat72_tables.py`, with no
clock and no randomness, and the tests pin its sha256 (`digest`). A changed catalogue is another condition and
takes another name, so that a stored `@cat72` item always means this one.

What the condition does to a case (`apply`), and to nothing else:
- the 72 schemas are declared with the family's own, which stand among them at evenly spaced places, in their order;
- a call to a catalogue tool gets the world's own "... is not available" and is recorded as `distractor`; it
  changes nothing. It is counted by the diagnostic `catalogue_calls` and scored by nothing here. A family's own gate
  may still count it: relay_verbatim's says "call no other tool", and these are other tools;
- the wall time grows by `TURN_SECONDS` a turn, because the prompt cache is off and every request reads the
  whole list again.

**No catalogue tool may be able to do any request of a family it is used with.** That is a reader's judgement, so
a family is named in `REVIEWED` once somebody has read the two together, and any other family is refused. For
those named: every tool here works on its own service's object. The near neighbours (`cat72_tables.NEIGHBOURS`) sound
like a family's tool and each requires the id of such an object, which no request of these families gives. The nearest
to move_ticket is `repairs_work_order_set_state`: it moves a work order between states, one of them "waiting for parts".
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import TYPE_CHECKING

from nite_engine.cat72_tables import SERVICES, Service, day, either, maybe, num, txt
from nite_engine.checks import DIAGNOSTIC, custom
from nite_engine.world import spec

if TYPE_CHECKING:
    from nite_engine.family import Case
    from nite_engine.world import Trace

NAME = "cat72"
# families read against the catalogue: none of it can do their asks
REVIEWED = ("gated_alert", "relay_verbatim", "move_ticket")
TURN_SECONDS = 40  # one more read of the list: under 37 s for the slowest model measured (723 tokens a second)


def _tools(s: Service) -> list[dict]:
    an_id = txt(f"The {s.thing}'s reference, for example {s.id_example}", pattern=s.id_pattern)
    state = txt(f"A state a {s.thing} can be in", enum=list(s.states))
    names, required = list(s.fields), list(s.fields)[:3]
    noun = s.thing.replace(" ", "_")
    own, says, needs, takes = s.own
    rule = f"The rule of the house: {s.rule}"
    return [
        spec(f"{s.key}_{noun}_list",
             f"List {s.things} from {s.place}, a page at a time. Without a filter it returns every {s.thing} that is "
             f"not yet {s.states[-1]}, the soonest first. The reply holds a cursor when there are more; send it back "
             f"with the same filters to read on. Each {s.thing} is given with its reference, its state and its first "
             "three fields; read one by its reference for the rest.", {},
             {"state": either(f"Only {s.things} in this state, or in any of these states", state,
                               {"type": "array", "items": {"type": "string", "enum": list(s.states)}}),
              "from_day": day(f"Only {s.things} dated on or after this day"),
              "to_day": day(f"Only {s.things} dated on or before this day"),
              "matching": txt(f"Only {s.things} whose {names[0].replace('_', ' ')} contains this text", minLength=2),
              "order_by": txt("The field to sort by", enum=names, default=names[2]),
              "limit": num("The most to return", 1, 100, default=25),
              "cursor": maybe("string", "The cursor from the page before, or null for the first page")}),
        spec(f"{s.key}_{noun}_get",
             f"Read one {s.thing} from {s.place} by its reference, with every field it was given and the days on which "
             "its state changed. A reference that does not exist gives an error and not an empty reply. Reading "
             f"changes nothing, and a {s.thing} that is {s.states[-1]} can still be read.", {f"{noun}_id": an_id},
             {"fields": {"type": "array", "description": "Only these fields; every field when left out",
                         "items": {"type": "string", "enum": names}},
              "as_of": either("Show it as it stood then: a date, or a date and time",
                               {"type": "string", "format": "date"}, {"type": "string", "format": "date-time"}),
              "with_history": {"type": "boolean", "description": "Add the list of changes", "default": False}}),
        spec(f"{s.key}_{noun}_create",
             f"Add a {s.thing} to {s.place}. It starts as {s.states[0]} and gets a reference like {s.id_example}, "
             "which is returned. Sending the same request key again returns the first one and adds nothing. " + rule,
             {k: s.fields[k] for k in required},
             {k: v for k, v in s.fields.items() if k not in required}
             | {"remarks": txt(f"Anything the people who look after {s.place} should know", maxLength=500),
                "request_key": txt("A key of your own that makes a repeated request safe", format="uuid")}),
        spec(f"{s.key}_{noun}_update",
             f"Change fields of one {s.thing} in {s.place}. Fields that are left out keep their value, and a list is "
             "replaced whole. The state is not changed here, and the reference never changes. " + rule,
             {f"{noun}_id": an_id,
              "changes": {"type": "object", "description": "The fields to change, with their new values",
                          "properties": s.fields, "additionalProperties": False}},
             {"expected_version": num("Refuse the change unless this is the current version", 1, 9999),
              "reason": txt("Why it is changed, for the list of changes", maxLength=200)}),
        spec(f"{s.key}_{noun}_set_state",
             f"Move one {s.thing} in {s.place} to another state. The states run {', '.join(s.states)}. Going back is "
             f"allowed only by one step, and nothing leaves {s.states[-1]}. " + rule,
             {f"{noun}_id": an_id, "state": state},
             {"effective": either("When it takes effect: a date and time, or minutes from now",
                                   {"type": "string", "format": "date-time"}, {"type": "integer", "minimum": 0}),
              "signed_by": txt("Who signs for the change", minLength=2),
              "dry_run": {"type": "boolean", "description": "Say what would change and change nothing",
                          "default": False}}),
        spec(own, says, needs, takes),
    ]  # fmt: skip


def schemas() -> list[dict]:
    """The 72 schemas, in the order they are declared."""
    return [t for s in SERVICES for t in _tools(s)]


def as_bytes() -> bytes:
    return json.dumps(schemas(), sort_keys=True).encode()


def digest() -> str:
    """The sha256 the tests pin."""
    return hashlib.sha256(as_bytes()).hexdigest()


def places(real: int, extra: int) -> list[int]:
    """How many catalogue tools stand before each of a family's own `real` tools: evenly spaced, none first or last."""
    return [extra * (k + 1) // (real + 1) for k in range(real)]


def _catalogue_calls(t: Trace) -> tuple[bool, str]:
    hits = [e["tool"] for e in t.events if e["kind"] == "call" and e.get("error") == "distractor"]
    return not hits, f"catalogue tools called: {hits}" if hits else "no catalogue tool called"


def apply(case: Case) -> Case:
    """Put the catalogue round a built case's own tools. `Family.build` calls it when the condition is asked for."""
    if case.family not in REVIEWED:
        raise ValueError(f"{case.family} has not been read against {NAME}: add it to cat72.REVIEWED once it has")
    own, extra = [s["function"]["name"] for s in case.world.schemas], schemas()
    names = [s["function"]["name"] for s in extra]
    if clash := sorted(set(own) & set(names)):
        raise ValueError(f"{case.family}: {', '.join(clash)} is a {NAME} tool as well")
    order = list(names)
    for tool, at in reversed(list(zip(own, places(len(own), len(extra)), strict=True))):
        order.insert(at, tool)
    case.world.extra_schemas = case.world.extra_schemas + extra
    case.world.order = order
    case.checks = [*case.checks, custom("catalogue_calls", _catalogue_calls, kind=DIAGNOSTIC, ability="tool_calling")]
    wall = case.limits.wall_seconds + TURN_SECONDS * case.limits.max_turns
    case.limits = dataclasses.replace(case.limits, wall_seconds=wall)
    case.condition = NAME
    return case
