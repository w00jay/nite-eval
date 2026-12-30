"""The night's room for a job: one whose items have no stored times still needs some minutes to be started."""

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import nightly  # noqa: E402

from .test_nightly import Stub, args, night, records  # noqa: E402, F401


@pytest.mark.parametrize("stored", [{}, None])
def test_a_job_is_not_started_in_the_nights_last_minutes_with_or_without_stored_times(night, stored):  # noqa: F811
    path = night["dir"] / "nightly.yaml"
    path.write_text(path.read_text().replace("night_minutes: 480", "night_minutes: 3"))
    if stored is not None:
        night["secs"] = stored  # a new model: the home stores no time for any of its items
    else:
        night["secs"] = dict.fromkeys(night["secs"], 1.0)  # quick items: under a minute a model
    stub = Stub()
    assert nightly.main(args(night), runner=stub) == 1
    rec = records(night)[0]
    assert len(rec["jobs"]) == 2 and stub.calls == []
    for job in rec["jobs"]:
        assert job["verdict"] == (
            f"not started: 3 of the night's 3 minutes are left and no job is started with {nightly.LEAST} or less"
        )
