"""A config given by a link: the launches are given the file it points to, and the stack's settings must be read from
beside that same file, or a night would refuse to start, or fingerprint settings that no model is sent."""

import json

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import nightly

from .test_nightly import Stub, adopt, args


@pytest.mark.parametrize("beside_the_link", [None, "chat_template_kwargs:\n  m: {enable_thinking: true}\n"])
def test_the_stack_reads_the_engines_settings_beside_the_file_the_link_points_to(night, capsys, beside_the_link):
    adopt(night)
    stored = night["dir"] / "nights" / "stack.json"
    by_file = json.loads(stored.read_text())["parts"]
    link = night["dir"] / "linked" / "eval.yaml"
    link.parent.mkdir()
    link.symlink_to(night["dir"] / "eval.yaml")
    if beside_the_link is not None:
        link.with_name("engine_settings.yaml").write_text(beside_the_link)
    capsys.readouterr()
    by_link = [str(link) if x == str(night["dir"] / "eval.yaml") else x for x in args(night, "--adopt-stack")]
    assert nightly.main(by_link, runner=Stub()) == 0, capsys.readouterr().err
    assert json.loads(stored.read_text())["parts"] == by_file
