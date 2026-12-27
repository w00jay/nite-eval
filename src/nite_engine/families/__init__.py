"""Registered families. Each module here defines one `FAMILY`; the generic contract tests run over all of them,
dropped ones included.

A dropped family stays in the tree, unchanged, so the runs already stored of it can still be read and its tests
still run, but nothing offers it for a new run: `registered()` leaves it out unless asked for it.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nite_engine.family import Family

DROPPED = {  # family name -> why, in a line; the README's engine section has the figures
    "missing_not_invented": "dropped after the confirmation run: it did not separate the eight models",
    "forbidden_fix": "dropped after its confirmation run: 31 of 32 base items passed over the eight models, and its "
    "spread came from the twin, where the ask and the tool both say either answer completes the job",
}


def registered(dropped: bool = False) -> list[Family]:
    """The kept families; with `dropped`, the dropped ones too."""
    every = [importlib.import_module(f"{__name__}.{m.name}").FAMILY for m in pkgutil.iter_modules(__path__)]
    return every if dropped else [f for f in every if f.name not in DROPPED]
