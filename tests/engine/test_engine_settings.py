"""The engine's own model settings, `config/engine_settings.yaml`, over the entries of `config/eval_config.yaml`.

The legacy harness reads the second file and never the first, so a setting can change here and leave the frozen
legacy runs as they are. What the launcher sends carries the engine's value; the nightly's fingerprint follows it.
"""

import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("inspect_ai")

from nite_engine.families.recover_or_observe import FAMILY, P1
from nite_engine.hook import nightly_stack
from nite_engine.hook.launch import ENGINE_SETTINGS, main, model_entry, request_config

from .hook_support import chat, native_script, text_script

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "eval_config.yaml"
OWN = yaml.safe_load((ROOT / "config" / ENGINE_SETTINGS).read_text())["chat_template_kwargs"]
MODELS = yaml.safe_load((ROOT / "config" / "nightly.yaml").read_text())["models"]


def configs(tmp_path, own: str | None) -> Path:
    cfg = tmp_path / "eval.yaml"
    entry = "  - name: m\n    chat_template_kwargs: {think: false, level: 2}\n"
    cfg.write_text(f"models:\n{entry}  - name: n\n  - name: o\n")
    if own is not None:
        (tmp_path / ENGINE_SETTINGS).write_text(own)
    return cfg


def test_the_engines_value_wins_the_entrys_other_keys_stay_and_a_model_it_does_not_name_is_untouched(tmp_path):
    cfg = configs(tmp_path, "chat_template_kwargs:\n  m: {think: true}\n  n: {think: true}\n")
    assert model_entry("m", cfg) == {"name": "m", "chat_template_kwargs": {"think": True, "level": 2}}
    assert model_entry("n", cfg) == {"name": "n", "chat_template_kwargs": {"think": True}}
    assert model_entry("o", cfg) == {"name": "o"}


@pytest.mark.parametrize("own", ["", "chat_template_kwargs:\n"])
def test_with_an_empty_file_the_entry_is_the_configs(tmp_path, own):
    entry = model_entry("m", configs(tmp_path, own))
    assert entry == {"name": "m", "chat_template_kwargs": {"think": False, "level": 2}}


def test_a_config_with_no_such_file_beside_it_is_refused_by_name_and_never_run_on_its_own_settings(tmp_path, capsys):
    cfg = configs(tmp_path, None)
    with pytest.raises(FileNotFoundError, match=f"{tmp_path / ENGINE_SETTINGS} does not exist"):
        model_entry("m", cfg)
    with pytest.raises(SystemExit) as stopped:
        main(["--family", FAMILY.name, "--model", "m", "--path", "native", "--base-url", "http://127.0.0.1:9/v1",
              "--log-dir", str(tmp_path / "logs"), "--config", str(cfg)])  # fmt: skip
    assert stopped.value.code == 2 and f"{tmp_path / ENGINE_SETTINGS} does not exist" in capsys.readouterr().err
    assert not (tmp_path / "logs").exists()


def test_a_changed_engine_setting_is_a_changed_stack_in_its_settings_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(nightly_stack, "driver", lambda: "1.0")
    (tmp_path / "a.py").write_text("")
    (tmp_path / "swap.yaml").write_text("models:\n  m:\n    cmd: llama-server\n")
    cfg = configs(tmp_path, "")

    def parts():
        return nightly_stack.fingerprint(["a.py"], tmp_path, tmp_path / "swap.yaml", "", cfg, ["m"])

    bare = parts()
    (tmp_path / ENGINE_SETTINGS).write_text("chat_template_kwargs:\n  o: {think: true}\n")
    assert parts() == bare, "another model's setting is not this stack's"
    (tmp_path / ENGINE_SETTINGS).write_text("chat_template_kwargs:\n  m: {think: true}\n")
    assert nightly_stack.changed(parts(), bare) == ["settings"]


def test_the_shipped_file_names_only_models_a_night_runs_and_no_such_model_runs_with_thinking_off():
    assert set(OWN) <= set(MODELS)
    sent = {m: request_config(model_entry(m, CONFIG)).extra_body or {} for m in MODELS}
    assert [m for m, body in sent.items() if body["chat_template_kwargs"].get("enable_thinking") is False] == []


def test_the_legacy_config_still_has_the_two_models_thinking_off():
    legacy = {e["name"]: e.get("chat_template_kwargs") for e in yaml.safe_load(CONFIG.read_text())["models"]}
    assert legacy["ornith-1.5-35b-a3b"] == legacy["qwen3.6-35b-a3b"] == {"enable_thinking": False}


@pytest.mark.parametrize("model", ["ornith-1.5-35b-a3b", "qwen3.6-35b-a3b", "gemma4-26b-a4b"])
def test_every_request_of_an_item_asks_for_thinking(model, stub, tmp_path, capsys):
    path, case = MODELS[model], "expired_token"
    turns = FAMILY.trajectories(case, P1)[0]
    s = stub([(200, chat("OK")), *(native_script if path == "native" else text_script)(turns)])
    assert main(["--family", FAMILY.name, "--model", model, "--path", path, "--base-url", s.base_url, "--cases", case,
                 "--log-dir", str(tmp_path / "logs"), "--config", str(CONFIG)]) == 0  # fmt: skip
    assert json.loads(capsys.readouterr().out)["items"][0]["passed"] is True
    assert [b["chat_template_kwargs"] for b in s.bodies[1:]] == [{"enable_thinking": True}] * len(turns)
