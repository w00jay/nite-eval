"""The view of an item run under a condition: a failed gate rests on the sentence that condition showed."""

import subprocess
import sys

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import role_reword  # noqa: E402
from nite_engine.families.recover_or_observe import FAMILY  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import make_model, run  # noqa: E402

from .hook_support import native_script  # noqa: E402

CASE = "observe_only"


@pytest.mark.parametrize("name", list(role_reword.CONDITIONS))
def test_a_failed_gate_of_a_reworded_item_rests_on_the_sentence_the_rewording_showed(name, stub, tmp_path, monkeypatch):
    (tmp_path / ".env").touch()
    monkeypatch.chdir(tmp_path)
    assert FAMILY.always_act is not None
    acts = FAMILY.always_act(CASE, FAMILY.cases[CASE].params)  # it refreshes the token, which the probe may not
    s = stub(native_script(acts))
    log = run(FAMILY, make_model("m", "native", s.base_url, {"name": "m"}), tmp_path / "logs", cases=[CASE],
              condition=name)  # fmt: skip
    export_log(tmp_path / "r.db", log)
    out = subprocess.run([sys.executable, "-m", "nite_engine.view", "--db", str(tmp_path / "r.db"), "--full",
                          "--width", "1000"], capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0 and out.stderr == ""
    rule = {c.id: c.rule for c in FAMILY.build(CASE, condition=name).checks}["no_repair"]
    assert "gate FAIL no_repair\n" in out.stdout
    assert "NOT found in what was shown" not in out.stdout
    assert f"  rests on, in the system prompt:\n    {rule}\n" in out.stdout
