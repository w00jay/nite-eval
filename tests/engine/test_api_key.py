"""The key wrapper and the leak search, with a made-up key and no network: which key files are refused, that the key
reaches a command only through its environment, and that a key left in a file, a database page or a zip log is found.
"""

import json
import os
import sqlite3
import sys
import zipfile
from pathlib import Path

import pytest

from nite_engine.hook import api_key

KEY = "sk-" + "ant-" + "t3st" * 12  # made at run time, so no file in the checkout holds a key-shaped string
PY = sys.executable


@pytest.fixture
def key_file(tmp_path):
    path = tmp_path / "secret" / "anthropic.env"
    path.parent.mkdir()
    path.write_text(f"# the workspace key\n{api_key.ENV_VAR}={KEY}\n")
    path.chmod(0o600)
    return path


def test_a_private_key_file_is_read(key_file):
    assert api_key.load_key(key_file) == KEY


@pytest.mark.parametrize(
    "line", ["export ANTHROPIC_API_KEY='{k}'", 'ANTHROPIC_API_KEY="{k}"', " ANTHROPIC_API_KEY = {k} "]
)
def test_the_usual_ways_of_writing_the_line_are_read(key_file, line):
    key_file.write_text(line.format(k=KEY) + "\n")
    assert api_key.load_key(key_file) == KEY


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o660, 0o604, 0o700])
def test_a_key_file_others_could_read_or_that_is_not_600_is_refused(key_file, mode):
    key_file.chmod(mode)
    with pytest.raises(api_key.KeyFileError, match="mode"):
        api_key.load_key(key_file)


def test_mode_400_is_accepted(key_file):
    key_file.chmod(0o400)
    assert api_key.load_key(key_file) == KEY


def test_a_missing_file_a_folder_a_link_and_a_file_without_the_line_are_refused(key_file, tmp_path):
    with pytest.raises(api_key.KeyFileError):
        api_key.load_key(tmp_path / "absent.env")
    with pytest.raises(api_key.KeyFileError, match="regular file"):
        api_key.load_key(key_file.parent)
    link = tmp_path / "link.env"
    link.symlink_to(key_file)
    with pytest.raises(api_key.KeyFileError, match="regular file"):
        api_key.load_key(link)
    key_file.write_text("OTHER=1\nANTHROPIC_API_KEY=\n")
    with pytest.raises(api_key.KeyFileError, match="no ANTHROPIC_API_KEY"):
        api_key.load_key(key_file)


def test_a_refusal_never_quotes_the_file(key_file):
    key_file.chmod(0o644)
    with pytest.raises(api_key.KeyFileError) as e:
        api_key.load_key(key_file)
    assert KEY not in str(e.value)


def test_the_file_named_by_the_environment_wins(key_file, monkeypatch):
    monkeypatch.setenv(api_key.FILE_VAR, str(key_file))
    assert api_key.key_file() == key_file
    monkeypatch.delenv(api_key.FILE_VAR)
    assert api_key.key_file() == Path(api_key.DEFAULT_FILE).expanduser()


def test_the_key_is_found_in_a_plain_file_and_a_clean_folder_is_clean(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "ok.json").write_text('{"model": "m", "note": "the prefix sk-ant- alone is no key"}')
    assert api_key.scan([tmp_path / "run"], KEY) == []
    (tmp_path / "run" / "log.txt").write_text(f"x-api-key: {KEY}\n")
    hits = api_key.scan([tmp_path / "run"], KEY)
    assert {w for _, w in hits} == {"the key", "a key-shaped string"}
    assert all(where.endswith("log.txt") for where, _ in hits)


def test_a_key_shaped_string_is_found_without_knowing_the_key(tmp_path):
    (tmp_path / "log.txt").write_text(f"Authorization: {KEY[:-1]}Z")
    assert [w for _, w in api_key.scan([tmp_path], None)] == ["a key-shaped string"]


def test_a_key_cut_across_two_chunks_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(api_key, "CHUNK", 64)
    (tmp_path / "big.bin").write_bytes(b"a" * 50 + KEY.encode() + b"b" * 200)
    assert ("the key") in [w for _, w in api_key.scan([tmp_path], KEY)]


def test_a_key_inside_a_zip_log_is_found_and_named_by_member(tmp_path):
    log = tmp_path / "run.eval"
    with zipfile.ZipFile(log, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("header.json", "{}")
        z.writestr("samples/a.json", json.dumps({"request": {"headers": {"x-api-key": KEY}}}))
    assert KEY.encode() not in log.read_bytes(), "the archive's own bytes must not show it, or the test proves nothing"
    hits = api_key.scan([log], KEY)
    assert (f"{log}!samples/a.json", "the key") in hits and not any("header.json" in w for w, _ in hits)


def test_a_key_in_a_database_is_found(tmp_path):
    db = tmp_path / "r.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (v TEXT)")
    conn.execute("INSERT INTO t VALUES (?)", (f"header {KEY}",))
    conn.commit()
    conn.close()
    assert (str(db), "the key") in api_key.scan([db], KEY)


def test_scanning_a_path_that_is_not_there_is_an_error_not_a_clean_scan(tmp_path):
    with pytest.raises(FileNotFoundError):
        api_key.scan([tmp_path / "nothing"], KEY)


def test_run_gives_the_key_by_environment_only_and_returns_the_commands_status(key_file, tmp_path, capfd):
    out = tmp_path / "out"
    out.mkdir()
    code = (
        "import os, sys, pathlib; "
        f"k = os.environ[{api_key.ENV_VAR!r}]; "
        "pathlib.Path(sys.argv[1], 'seen.txt').write_text(f'{len(k)} {k in \" \".join(sys.argv)}'); "
        "sys.exit(7)"
    )
    assert api_key.run([PY, "-c", code, str(out)], [out], key_file) == 7
    assert (out / "seen.txt").read_text() == f"{len(KEY)} False"
    assert api_key.ENV_VAR not in os.environ or os.environ[api_key.ENV_VAR] != KEY
    assert KEY not in "".join(capfd.readouterr())


def test_run_returns_4_and_names_the_file_when_the_command_wrote_the_key(key_file, tmp_path, capfd):
    out = tmp_path / "out"
    out.mkdir()
    code = f"import os, sys, pathlib; pathlib.Path(sys.argv[1], 'dump.env').write_text(os.environ[{api_key.ENV_VAR!r}])"
    assert api_key.run([PY, "-c", code, str(out)], [out], key_file) == api_key.LEAKED
    err = capfd.readouterr().err
    assert "KEY LEAK" in err and "dump.env" in err and KEY not in err


def test_run_returns_6_when_a_scan_path_is_absent_after_the_command_whatever_its_status(key_file, tmp_path, capfd):
    out, absent = tmp_path / "out", tmp_path / "never-written"
    out.mkdir()
    assert api_key.run([PY, "-c", "pass"], [out, absent], key_file) == api_key.UNSCANNED
    err = capfd.readouterr().err
    assert f"NOT SCANNED, absent after the run: {absent}" in err and "the command's own status was 0" in err
    assert api_key.run([PY, "-c", "import sys; sys.exit(7)"], [absent], key_file) == api_key.UNSCANNED
    assert "the command's own status was 7" in capfd.readouterr().err
    code = f"import os, sys, pathlib; pathlib.Path(sys.argv[1], 'dump.env').write_text(os.environ[{api_key.ENV_VAR!r}])"
    assert api_key.run([PY, "-c", code, str(out)], [out, absent], key_file) == api_key.LEAKED  # a key found wins


def test_main_refuses_a_bad_key_file_before_the_command_runs(key_file, tmp_path, monkeypatch, capsys):
    key_file.chmod(0o644)
    monkeypatch.setenv(api_key.FILE_VAR, str(key_file))
    marker = tmp_path / "ran"
    code = f"import pathlib; pathlib.Path({str(marker)!r}).write_text('x')"
    assert api_key.main(["run", "--scan", str(tmp_path), "--", PY, "-c", code]) == api_key.REFUSED
    assert not marker.exists() and "key file refused" in capsys.readouterr().err


def test_main_scan_works_with_no_key_file_and_reports_by_exit_status(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(api_key.FILE_VAR, str(tmp_path / "absent.env"))
    (tmp_path / "a.txt").write_text("nothing here")
    assert api_key.main(["scan", str(tmp_path)]) == 0
    (tmp_path / "b.txt").write_text(KEY)
    assert api_key.main(["scan", str(tmp_path)]) == api_key.LEAKED
    assert KEY not in "".join(capsys.readouterr())


def test_run_needs_a_scan_path_and_a_command():
    with pytest.raises(SystemExit):
        api_key.main(["run", "--", PY, "-c", "pass"])
    with pytest.raises(SystemExit):
        api_key.main(["run", "--scan", "."])
