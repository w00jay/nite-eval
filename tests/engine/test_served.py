"""What served a local run, in the run's record: the model file's fingerprint and the server's version.

A model file replaced under its own name and a server built again are both seen in the record. The server binary
is run with every card hidden. A config, an entry or a file that is missing is written as an error and stops
nothing. The launcher puts the record in the log, the export copies it into `eval_runs.provenance`, the intake
hands its llama-swap config to every launch, and a log without the record exports as it always did.
"""

import json
import stat
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import store  # noqa: E402
from nite_engine.families.recover_auth import FAMILY, P1  # noqa: E402
from nite_engine.hook import intake, served  # noqa: E402
from nite_engine.hook.api_key import ENV_VAR, WRAPPED_VAR  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import main, make_model, run  # noqa: E402
from nite_eval.provenance import gguf_fingerprint  # noqa: E402

from .api_support import MODEL as HOSTED  # noqa: E402
from .api_support import script_of  # noqa: E402
from .hook_support import chat, native_script  # noqa: E402
from .test_api_path import api_stub, trajectory  # noqa: E402, F401
from .test_intake import Stub, args, host  # noqa: E402, F401

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

CONFIG = Path(__file__).resolve().parents[2] / "config" / "eval_config.yaml"
MODEL = "qwen3.8-27b"
CASE = "expired_token"
TRAJECTORY = FAMILY.trajectories(CASE, P1)[0]


def binary(path: Path, version: str) -> None:
    """A stand-in server: `--version` goes to stderr as llama-server's does, with the cards it was shown."""
    path.write_text(
        f'#!/bin/sh\necho "version: {version} (cards=[$CUDA_VISIBLE_DEVICES])" >&2\necho "built with test" >&2\n'
        'echo "a line about a device" >&2\n'
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def swap(tmp_path, monkeypatch):
    """A llama-swap config whose one entry names a stand-in server and a model file, both under `tmp_path`."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a-card")
    binary(tmp_path / "llama-server", "1")
    (tmp_path / "m.gguf").write_bytes(b"first weights")
    cmd = f"env CUDA_VISIBLE_DEVICES=GPU-a-card {tmp_path / 'llama-server'} -m {tmp_path / 'm.gguf'} --port 1"
    (tmp_path / "swap.yaml").write_text(f"models:\n  {MODEL}:\n    cmd: {cmd}\n  bare:\n    cmd: llama-server\n")
    return tmp_path / "swap.yaml"


def test_the_record_holds_the_files_fingerprint_and_the_servers_version_read_with_no_card(swap, tmp_path):
    rec = served.record(swap, MODEL)
    assert rec["model_file"] == gguf_fingerprint(tmp_path / "m.gguf") and len(rec["model_file"]["fingerprint"]) == 16
    assert rec["server"] == {
        "path": str(tmp_path / "llama-server"),
        "version": "version: 1 (cards=[])\nbuilt with test",
    }
    assert json.loads(json.dumps(rec)) == rec


def test_a_file_replaced_under_its_name_and_a_server_built_again_are_seen(swap, tmp_path):
    first = served.record(swap, MODEL)
    (tmp_path / "m.gguf").write_bytes(b"other weights")  # the same name and the same size
    second = served.record(swap, MODEL)
    assert second["model_file"]["fingerprint"] != first["model_file"]["fingerprint"]
    assert second["model_file"]["size"] == first["model_file"]["size"] and second["server"] == first["server"]
    binary(tmp_path / "llama-server", "2")
    third = served.record(swap, MODEL)
    assert third["server"]["version"].startswith("version: 2 ") and third["model_file"] == second["model_file"]


def test_what_is_missing_is_written_as_an_error_and_raises_nothing(swap, tmp_path):
    assert "not found" in served.record(tmp_path / "none.yaml", MODEL)["error"]
    assert served.record(swap, "unlisted") == {"error": f"{swap} has no command for unlisted"}
    bare = served.record(swap, "bare")
    assert bare["model_file"] == {"error": "the command names no model file (-m)"}
    assert "error" in bare["server"] and "version" not in bare["server"]
    (tmp_path / "m.gguf").unlink()
    (tmp_path / "llama-server").unlink()
    gone = served.record(swap, MODEL)
    assert "error" in gone["model_file"] and "error" in gone["server"]


def provenance(db) -> list[dict]:
    conn = store.connect(db)
    try:
        return [json.loads(p) for (p,) in conn.execute("SELECT provenance FROM eval_runs ORDER BY run_id")]
    finally:
        conn.close()


def cli(s, tmp_path, *extra):
    return main(["--family", "recover_auth", "--model", MODEL, "--path", "native", "--base-url", s.base_url,
                 "--log-dir", str(tmp_path / "logs"), "--config", str(CONFIG), "--cases", CASE,
                 "--db", str(tmp_path / "r.db"), *extra])  # fmt: skip


def test_a_launch_stores_the_record_in_the_runs_provenance(stub, swap, tmp_path, capsys):
    s = stub([(200, chat("OK")), *native_script(TRAJECTORY)])
    assert cli(s, tmp_path, "--swap-config", str(swap)) == 0
    capsys.readouterr()
    (prov,) = provenance(tmp_path / "r.db")
    assert prov["served"] == served.record(swap, MODEL)
    assert prov["served"]["server"]["version"].startswith("version: 1 ") and prov["harness_commit"]


def test_a_launch_with_no_llama_swap_config_to_read_says_so_in_the_record(stub, tmp_path, capsys):
    s = stub([(200, chat("OK")), *native_script(TRAJECTORY)])
    assert cli(s, tmp_path) == 0  # the config's own path, which the empty working directory does not hold
    capsys.readouterr()
    (prov,) = provenance(tmp_path / "r.db")
    assert set(prov["served"]) == {"error"} and "llama_swap_config.yaml not found" in prov["served"]["error"]


def test_a_log_without_the_record_exports_with_no_such_key(stub, tmp_path):
    s = stub(native_script(TRAJECTORY))
    log = run(FAMILY, make_model("m", "native", s.base_url, {"name": "m"}), tmp_path / "logs", cases=[CASE])
    export_log(tmp_path / "r.db", log, FAMILY)
    (prov,) = provenance(tmp_path / "r.db")
    assert "served" not in prov and prov["item_hashes"]


def test_a_hosted_run_has_no_such_record_even_when_a_config_is_named(api_stub, swap, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv(ENV_VAR, "not-a-key")
    monkeypatch.setenv(WRAPPED_VAR, "1")
    s = api_stub(script_of(trajectory("one_high")))
    db = tmp_path / "api.db"
    assert main(["--family", "gated_alert", "--model", HOSTED, "--path", "api", "--effort", "low", "--max-cost", "1",
                 "--log-dir", str(tmp_path / "logs"), "--cases", "one_high", "--base-url", s.base_url,
                 "--swap-config", str(swap), "--db", str(db)]) == 0  # fmt: skip
    capsys.readouterr()
    (prov,) = provenance(db)
    assert "served" not in prov and prov["path"] == "api"


def test_the_intake_hands_its_llama_swap_config_to_every_launch(host, capsys):  # noqa: F811
    assert intake.main(args(host, "--dry-run"), runner=Stub()) == 0
    launches = [x for x in capsys.readouterr().out.splitlines() if "nite_engine.hook.launch" in x]
    assert launches and all(f"--swap-config {host / 'swap.yaml'}" in x for x in launches)
