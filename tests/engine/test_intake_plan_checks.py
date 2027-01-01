"""The intake's plan, checked before the card is taken and printed whole by a dry run."""

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import intake, nightly

from .test_intake import CASES, KEPT, Stub, args, record, step
from .test_nightly import args as night_args


def test_a_dry_run_names_the_smoke_logs_in_its_export_and_says_skipped_for_a_job_with_no_smoke_step(
    host,
    capsys,
    monkeypatch,
):
    assert intake.main(args(host, "--dry-run"), runner=Stub()) == 0
    whole = capsys.readouterr().out.splitlines()
    export = next(x for x in whole if "nite_engine.hook.export" in x)
    assert f"{host / 'out' / 'smoke-logs'}/*.eval" in export and f"{host / 'out' / 'logs'}/*.eval" in export
    assert "export: the smoke step's logs and the families' into run.db" in whole
    plan_of = intake.plan_of
    monkeypatch.setattr(intake, "plan_of", lambda a: plan_of(a, {KEPT[0]: CASES[KEPT[0]][:1]}))
    assert intake.main(args(host, "--dry-run"), runner=Stub()) == 0
    some = capsys.readouterr().out.splitlines()
    assert "smoke: skipped: a job of some items has no smoke step" in some
    assert not any(x.startswith("smoke: 0 items") for x in some)
    export = next(x for x in some if "nite_engine.hook.export" in x)
    assert "smoke-logs" not in export and "export: the families' logs into run.db" in some


def test_a_swap_binary_that_cannot_be_run_stops_it_at_config_before_the_card_is_taken(host):
    a = args(host)
    a[a.index("--swap-bin") + 1] = str(host / "no-such-llama-swap")
    stub = Stub()
    assert intake.main(a, runner=stub) == 1
    assert stub.calls == []
    rec = record(host)
    assert rec["verdict"].startswith("stopped at config")
    assert f"the llama-swap binary {host / 'no-such-llama-swap'} cannot be run" in step(rec, "config")["why"]


def test_a_config_with_no_engine_settings_beside_it_stops_it_at_config_before_the_card_is_taken(host):
    (host / "engine_settings.yaml").unlink()
    stub = Stub()
    assert intake.main(args(host), runner=stub) == 1
    assert stub.calls == []
    rec = record(host)
    assert rec["verdict"].startswith("stopped at config")
    assert f"{host / 'engine_settings.yaml'} does not exist" in step(rec, "config")["why"]


def test_a_night_with_no_engine_settings_beside_its_config_exits_2_and_writes_nothing(night, capsys):
    (night["dir"] / "engine_settings.yaml").unlink()
    stub = Stub()
    assert nightly.main(night_args(night), runner=stub) == 2
    assert f"{night['dir'] / 'engine_settings.yaml'} does not exist" in capsys.readouterr().err
    assert stub.calls == [] and not (night["dir"] / "nights").exists()
