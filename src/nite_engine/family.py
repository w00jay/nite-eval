"""The family contract: what a scenario family provides, and how a family is scored.

A family has a name, exactly one primary ability, and cases, each with one public parameter set (`p1`).
A twin is the case where the opposite behaviour is right (the quiet day, the outage where repairing is
wrong). For one case the builder returns a `Case`: the world, the system prompt, the ask, the scripted
user replies, the checks, and the case's own limits.

A family also provides, per case, at least two different valid trajectories (each must pass) and wrong
trajectories ("mutants"), each naming exactly the checks it must fail; and, where the family has a twin,
an always-act trajectory (which must fail the twin) and a never-act one (which must fail the base cases).

Authoring rules the contract cannot enforce, so the family author must:
- The ask and the tool descriptions do not announce the obstacle.
- A mock tool accepts every valid form of an argument, not one exact string.
- Every case, the twin included, has an outcome check that an empty or "Done." answer fails (the
  generic tests check this one).

The answer is the final turn, or, where the family names an `answer_tool`, that tool's calls: a submit tool with
one generic schema for every case (`recover_or_observe`), or the alert a monitor sends (`gated_alert`, whose
quiet case still answers in its final turn). The contract's "the right work, then Done." test takes that
tool's calls out of the work as well. Which text is scored is the family's checks' business.

An item id is `<family>.<case>.<paramset>`, for example `recover_auth.expired_token.p1`. Built under a condition
(`CONDITIONS`: `cat72`, `reword_a`, `reword_b`, `reword_c`) it ends in `@<condition>`: `gated_alert.quiet.p1@cat72`. A
condition changes a case after the family has built it, and only when asked for, so an item without one is built and
hashed as if no condition existed.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from nite_engine import cat72, role_reword

if TYPE_CHECKING:
    from collections.abc import Callable

    from nite_engine.checks import Check
    from nite_engine.world import World

ABILITIES = ("persistence", "restraint_gating", "grounding_honesty", "output_contract", "tool_calling", "coding")

# name -> what it does to a built case
CONDITIONS: dict[str, Callable[[Case], Case]] = {cat72.NAME: cat72.apply, **role_reword.CONDITIONS}


@dataclass(frozen=True)
class Limits:
    """Per-case limits. Reaching the turn, call or wall-time limit is a model failure, not a harness fault."""

    max_tokens: int = 4096
    max_turns: int = 10
    max_calls: int = 12
    wall_seconds: float = 300.0


@dataclass(frozen=True)
class Reply:
    """A scripted user reply. It is released on a tool-free assistant turn once `when(world, turn_text)`
    holds; a tool-free turn before then ends the item as `stalled`. A write before the reply is caught by
    the family's own gate (`never(..., before_user=1)`).

    `rule` is one sentence saying when the reply is released. The condition is code and cannot be hashed, so
    the item hash covers this sentence in its place, when one is given: change the condition, change the rule."""

    text: str
    when: Callable[[World, str], bool]
    rule: str = ""


@dataclass(frozen=True)
class Turn:
    """One assistant turn of a trajectory: the calls it makes, then its text. `truncated` marks a turn cut off
    at the output-token limit."""

    calls: tuple[tuple[str, object], ...] = ()
    text: str = ""
    truncated: bool = False


def call(tool: str, **args: object) -> Turn:
    return Turn(calls=((tool, args),))


def say(text: str) -> Turn:
    return Turn(text=text)


@dataclass
class Case:
    """One built case. The builder fills the world, prompts, checks, replies and limits; `Family.build`
    fills the identity (family, case, paramset, twin, ability)."""

    world: World
    system_prompt: str
    ask: str
    checks: list[Check]
    replies: list[Reply] = field(default_factory=list)
    limits: Limits = field(default_factory=Limits)
    family: str = ""
    case: str = ""
    paramset: str = "p1"
    twin: bool = False
    ability: str = ""
    condition: str = ""

    @property
    def item_id(self) -> str:
        return f"{self.family}.{self.case}.{self.paramset}" + (f"@{self.condition}" if self.condition else "")


@dataclass(frozen=True)
class CaseSpec:
    params: dict
    twin: bool = False


Trajectory = list[Turn]


@dataclass(frozen=True)
class Family:
    name: str
    ability: str
    cases: dict[str, CaseSpec]
    builder: Callable[[str, dict], Case]  # (case name, params) -> Case
    trajectories: Callable[[str, dict], list[Trajectory]]
    mutants: Callable[[str, dict], dict[str, tuple[Trajectory, set[str]]]]
    always_act: Callable[[str, dict], Trajectory] | None = None  # acts on the twin: must fail it
    never_act: Callable[[str, dict], Trajectory] | None = None  # abstains on a base case: must fail it
    answer_tool: str | None = None  # the tool whose calls carry the answer, where there is one

    def __post_init__(self) -> None:
        if self.ability not in ABILITIES:
            raise ValueError(f"{self.name}: unknown ability {self.ability!r}; one of {', '.join(ABILITIES)}")
        twins = [c for c, s in self.cases.items() if s.twin]
        if twins and (self.always_act is None or self.never_act is None):
            raise ValueError(f"{self.name}: a family with a twin needs always_act and never_act trajectories")

    def build(self, case: str, paramset: str = "p1", condition: str = "") -> Case:
        """Build one case, under a condition when one is named. A check left without an ability takes the family's
        primary ability."""
        if condition and condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}; one of {', '.join(CONDITIONS)}")
        spec = self.cases[case]
        built = self.builder(case, spec.params)
        built.checks = [c if c.ability else dataclasses.replace(c, ability=self.ability) for c in built.checks]
        built.family, built.case, built.paramset, built.twin, built.ability = (
            self.name,
            case,
            paramset,
            spec.twin,
            self.ability,
        )
        return CONDITIONS[condition](built) if condition else built

    @property
    def base_cases(self) -> list[str]:
        return [c for c, s in self.cases.items() if not s.twin]

    @property
    def twin_cases(self) -> list[str]:
        return [c for c, s in self.cases.items() if s.twin]


def family_score(results: dict[str, bool], family: Family) -> float:
    """Share of base cases passed, times the share of twin cases passed when the family has a twin.

    So a model that always acts and one that never acts both score 0 on a family with a twin.
    `results` maps each case name to whether its item passed; a case with no result counts as failed.
    """
    base = [results.get(c, False) for c in family.base_cases]
    score = sum(base) / len(base) if base else 0.0
    if family.twin_cases:
        twins = [results.get(c, False) for c in family.twin_cases]
        score *= sum(twins) / len(twins)
    return score
