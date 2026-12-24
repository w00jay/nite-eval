"""Registered families. Each module here defines one `FAMILY`; the generic contract tests run over all."""

from __future__ import annotations

import importlib
import pkgutil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nite_engine.family import Family


def registered() -> list[Family]:
    return [importlib.import_module(f"{__name__}.{m.name}").FAMILY for m in pkgutil.iter_modules(__path__)]
