"""The table on small databases written through the store: what it leaves out and how it lines up.

No model and no Inspect log: each run is stored by `test_home.add_run`.
"""

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.families import EXPERIMENTS  # noqa: E402

from .test_home import EXPERIMENT, GATED, add_run, all_pass  # noqa: E402
from .test_table import table  # noqa: E402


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
