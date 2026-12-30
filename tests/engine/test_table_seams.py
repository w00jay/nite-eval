"""The table on small databases written through the store: what it leaves out and how it lines up.

No model and no Inspect log: each run is stored by `test_home.add_run`.
"""

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.families import EXPERIMENTS  # noqa: E402

from .test_home import EXPERIMENT, FAMILIES, GATED, add_run, all_pass  # noqa: E402
from .test_table import table  # noqa: E402

LONGEST = max(FAMILIES.values(), key=lambda f: len(f.name))


def test_the_label_column_fits_the_longest_family_name(tmp_path):
    path = tmp_path / "r.db"
    add_run(path, "fam-1", GATED, all_pass(GATED))
    add_run(path, "fam-2", LONGEST, all_pass(LONGEST))
    assert len(LONGEST.name) > 20  # longer than the fixed label column was
    rc, out, _ = table(path, "--form", "wide")
    grid = out.split("\n\n")[1].splitlines()  # the score grid: its head, then a row a family
    assert rc == 0 and len(grid) == 3 and any(line.startswith(f"{LONGEST.name} ") for line in grid)
    assert len({len(line) for line in grid}) == 1, grid
    case_rows = out[out.index(f"\n== {LONGEST.name}\n") :].split("\n\n")[0].splitlines()[2:]
    assert len({len(line) for line in case_rows}) == 1, case_rows


def test_an_experiments_runs_are_in_no_table_and_named_below_it(tmp_path):
    path = tmp_path / "r.db"
    add_run(path, "fam-1", GATED, all_pass(GATED))
    add_run(path, "fam-2", EXPERIMENT, all_pass(EXPERIMENT))
    rc, out, err = table(path)
    flat = " ".join(out.split())
    assert rc == 0 and err == "" and out.splitlines()[0] == "Family table: 1 family by 1 model"
    assert EXPERIMENT.name not in out[: out.index("Excluded, in no count")] and "fam-2" not in out
    why = EXPERIMENTS[EXPERIMENT.name]
    assert f"Not shown: {EXPERIMENT.name}, 1 run. The family is {why}; the view still prints its runs." in flat
