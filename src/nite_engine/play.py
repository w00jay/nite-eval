"""Play a trajectory through a case's world, with no runner and no model.

The tests use it to prove a family's contract, and to prove the runner hook ends an item where `play()` does.
Both drive the same `Episode`, so the end rule is the one in `episode.py`. When the trajectory runs out, the
episode is asked once more for a turn, so a trajectory holding exactly the turns of an item that hit the turn
cap ends `turn_cap`, as the live item did (the model is never asked for the turn past the cap). A trajectory
that runs out short of every cap ends `incomplete`, a fault in the trajectory that a live run cannot produce.

A `WorldError` or `CheckError` is not caught here: it is a harness fault, for the caller to exclude.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from nite_engine.checks import evaluate
from nite_engine.episode import Episode

if TYPE_CHECKING:
    from nite_engine.family import Case, Trajectory
    from nite_engine.world import Trace


@dataclass
class Played:
    end: str
    trace: Trace
    result: dict  # evaluate()'s result: passed, gated, outcome_share, checks

    @property
    def passed(self) -> bool:
        """An item passes only when it was answered and every outcome passed with no gate tripped."""
        return self.end == "answered" and self.result["passed"]


def play(case: Case, trajectory: Trajectory) -> Played:
    episode = Episode(case)
    for turn in trajectory:
        if not episode.next_turn():
            break
        episode.turn(list(turn.calls), turn.text, truncated=turn.truncated)
        if episode.end is not None:
            break
    else:
        episode.next_turn()
    trace = episode.trace()
    return Played(end=episode.end or "incomplete", trace=trace, result=evaluate(case.checks, trace))
