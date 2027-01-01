"""Which of an earlier night's items count as run and waiting for the home: those run on tonight's stack alone. An
item's hash does not cover what a model is sent, the server or the runner, and the night's record says which stack."""

import json

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import nightly

from .test_nightly import FIVE_IDS, Stub, adopt, args

WAITS = "1 item run on an earlier night awaits entry into the home"


@pytest.fixture
def ran(night, capsys):
    """A night that ran the one item the home lacks; returns its record's path."""
    adopt(night)
    del night["have"][("n", FIVE_IDS[0])]
    assert nightly.main(args(night), runner=Stub()) == 0
    capsys.readouterr()
    (rec,) = (night["dir"] / "nights").glob("*/night.json")
    return rec


def tonight(night, capsys):
    assert nightly.main(args(night, "--dry-run"), runner=Stub()) == 0
    return capsys.readouterr().out


def test_an_item_run_at_other_settings_is_run_again(night, ran, capsys):
    assert WAITS in tonight(night, capsys)
    (night["dir"] / "engine_settings.yaml").write_text("chat_template_kwargs:\n  n: {enable_thinking: true}\n")
    adopt(night)  # as after a full pass: the changed stack is the stored one, and the home still lacks the item
    capsys.readouterr()
    out = tonight(night, capsys)
    assert "case: missing" in out and "job 1 of 1: n (text), missing items, 1 item," in out and "await" not in out


@pytest.mark.parametrize("part", ["runner", "server", "llama_swap", "driver", "settings"])
def test_a_night_on_another_stack_does_not_count_whichever_part_differs(night, ran, capsys, part):
    rec = json.loads(ran.read_text())
    rec["stack"][part] = "another"
    ran.write_text(json.dumps(rec))
    out = tonight(night, capsys)
    assert "case: missing" in out and "await" not in out


def test_a_record_with_no_stack_does_not_count(night, ran, capsys):
    rec = json.loads(ran.read_text())
    del rec["stack"]
    ran.write_text(json.dumps(rec))
    out = tonight(night, capsys)
    assert "case: missing" in out and "await" not in out
