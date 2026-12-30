"""An intake cut short among its launches: the record still holds the items that ran before the cut."""

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import intake  # noqa: E402

from .test_intake import CASES, KEPT, SMOKED, Stub, args, host, record  # noqa: E402, F401


@pytest.mark.parametrize(("how", "why"), [("slow", "the cap of 30 minutes"), ("raises", "RuntimeError")])
def test_a_cap_or_a_broken_host_among_the_launches_leaves_the_items_that_ran_in_the_record(host, how, why):  # noqa: F811
    first, second = [f for f in KEPT if len(CASES[f]) > (f in SMOKED)][:2]  # the first two families launched
    stub = Stub(**{how: f"launch:{second}"})
    assert intake.main(args(host, "--card-minutes", "30"), runner=stub) == 1
    rec = record(host)
    assert rec["verdict"].startswith("stopped at") and why in rec["verdict"]
    assert stub.words[-1] == "release_card" and "export" not in stub.words
    ran = len(SMOKED) + len(stub.cases[f"launch:{first}"])
    assert rec["items"] == {"run": ran, "with_verdict": ran, "passed": ran, "harness_faults": 0}
    assert len(rec["results"]) == ran and all(v == "pass" for v in rec["results"].values())
