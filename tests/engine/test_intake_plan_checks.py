"""The intake's plan, checked before the card is taken and printed whole by a dry run."""

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import intake  # noqa: E402

from .test_intake import Stub, args, host, record, step  # noqa: E402, F401


def test_a_swap_binary_that_cannot_be_run_stops_it_at_config_before_the_card_is_taken(host):  # noqa: F811
    a = args(host)
    a[a.index("--swap-bin") + 1] = str(host / "no-such-llama-swap")
    stub = Stub()
    assert intake.main(a, runner=stub) == 1
    assert stub.calls == []
    rec = record(host)
    assert rec["verdict"].startswith("stopped at config")
    assert f"the llama-swap binary {host / 'no-such-llama-swap'} cannot be run" in step(rec, "config")["why"]
