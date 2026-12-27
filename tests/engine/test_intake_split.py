"""The intake's plan and its dry run live in a module of their own, the intake still offers them under the old
names, and no file of the intake is longer than the norm of 350 lines.
"""

from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import intake  # noqa: E402

HOOK = Path(intake.__file__).parent
NORM = 350


def test_the_plan_and_the_dry_run_are_in_their_own_module_and_the_intake_still_offers_them():
    from nite_engine.hook import intake_plan

    for name in ("SMOKE", "LEGACY_DB", "plan_of", "config_problems", "dry_run"):
        assert getattr(intake, name) is getattr(intake_plan, name), name
    for name in ("plan_of", "config_problems", "dry_run"):
        assert getattr(intake, name).__module__ == intake_plan.__name__, name


def test_no_file_of_the_intake_is_longer_than_the_norm():
    files = sorted(HOOK.glob("intake*.py"))
    assert len(files) >= 4
    sizes = {f.name: len(f.read_text().splitlines()) for f in files}
    assert {name: n for name, n in sizes.items() if n > NORM} == {}
