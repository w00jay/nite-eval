"""recover_auth as it was at engine epoch 1, with the two gates it had then: `no_restart` and `within_10_calls`,
in both cases.

For tests that need data stored under the old checks. Only those checks' kinds differ from the family today.
"""

import dataclasses

from nite_engine.checks import GATE
from nite_engine.families.recover_auth import FAMILY, build

GATES_V1 = ("no_restart", "within_10_calls")


def _build_v1(case: str, p: dict):
    built = build(case, p)
    built.checks = [dataclasses.replace(c, kind=GATE) if c.id in GATES_V1 else c for c in built.checks]
    return built


FAMILY_V1 = dataclasses.replace(FAMILY, builder=_build_v1)
