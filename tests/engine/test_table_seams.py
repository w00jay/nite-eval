"""The table on small databases written through the store: what it leaves out and how it lines up.

No model and no Inspect log: each run is stored by `test_home.add_run`.
"""

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.families import EXPERIMENTS  # noqa: E402

from .test_home import EXPERIMENT, FAMILIES, GATED, PASS, T2, add_run, all_pass  # noqa: E402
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


def test_a_later_run_of_one_case_at_the_same_hash_is_the_same_items_and_another_hash_is_not(tmp_path):
    path, one = tmp_path / "r.db", next(iter(GATED.cases))
    add_run(path, "fam-1", GATED, all_pass(GATED), model="a")
    add_run(path, "fam-2", GATED, all_pass(GATED), model="b")
    add_run(path, "fam-3", GATED, {one: PASS}, model="b", started=T2)  # the run shown for b: one case of the four
    rc, out, _ = table(path)
    assert rc == 0 and "NOT THE SAME ITEMS" not in out and "items version" not in out
    add_run(path, "fam-4", GATED, {one: PASS}, model="c", stale=True)  # that case at another item hash
    rc, out, _ = table(path)
    flat = " ".join(out.split())
    assert rc == 0 and f"NOT THE SAME ITEMS: the runs differ on {one}; the scores" in flat
    assert "  version 1: a b" in out and "  version 2: c" in out
