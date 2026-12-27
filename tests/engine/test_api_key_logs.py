"""The leak search over real Inspect logs and over archives it cannot read.

Inspect writes its `.eval` logs as zip files compressed with zstd. The first version of the search was tested on a
deflate zip made by hand, passed, and then crashed on the first real log. So the logs here are written by Inspect
itself, and the three outcomes are held apart: a key found, a clean scan, and a scan that could not read
everything, which fails and is never taken for a clean one.
"""

import dataclasses
import struct
import sys
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.families.recover_auth import FAMILY, P1  # noqa: E402
from nite_engine.hook import api_key  # noqa: E402
from nite_engine.hook.launch import run  # noqa: E402

from .hook_support import scripted  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

KEY = "sk-" + "ant-" + "l0gs" * 12  # made at run time, so no file in the checkout holds a key-shaped string
ZSTD = 93  # the zip compression method number of zstd
CASE = "expired_token"


def inspect_log(tmp_path, last_words: str):
    """A log Inspect writes for one scripted item whose last turn says `last_words`."""
    trajectory = list(FAMILY.trajectories(CASE, P1)[0])
    trajectory[-1] = dataclasses.replace(trajectory[-1], text=last_words)
    log = run(FAMILY, scripted(trajectory), tmp_path / "logs", cases=[CASE])
    return tmp_path / "logs", log.location


def unsupported(path):
    """Rewrite every member's compression method to one no reader has, in the local headers and the directory."""
    raw = bytearray(path.read_bytes())
    for signature, offset in ((b"PK\x03\x04", 8), (b"PK\x01\x02", 10)):
        at = raw.find(signature)
        while at != -1:
            raw[at + offset : at + offset + 2] = struct.pack("<H", 77)
            at = raw.find(signature, at + 4)
    path.write_bytes(bytes(raw))


def test_inspect_writes_its_logs_with_zstd_and_a_key_in_one_is_found(tmp_path):
    folder, location = inspect_log(tmp_path, f"The token was {KEY} all along.")
    with zipfile.ZipFile(location) as z:
        assert ZSTD in {m.compress_type for m in z.infolist()}, "else this test no longer covers what Inspect writes"
    assert KEY.encode() not in Path(location).read_bytes(), "the archive's own bytes do not show it"
    hits = api_key.scan([folder], KEY)
    assert hits and api_key.unread(hits) == []
    assert {what for _, what in hits} == {"the key", "a key-shaped string"}
    assert all(where.startswith(f"{location}!") for where, _ in hits), "named by the member that holds it"
    assert api_key.status_of(hits) == api_key.LEAKED
    assert [what for _, what in api_key.scan([folder], None)].count("a key-shaped string") >= 1, "found by shape alone"


def test_a_real_log_with_no_key_is_clean(tmp_path):
    folder, location = inspect_log(tmp_path, "The answer is in doc-7; the prefix sk-ant- alone is no key.")
    with zipfile.ZipFile(location) as z:
        assert ZSTD in {m.compress_type for m in z.infolist()} and len(z.infolist()) > 1
    assert api_key.scan([folder], KEY) == []
    assert api_key.main(["scan", str(folder)]) == 0


def test_an_archive_with_a_method_it_cannot_read_fails_the_scan_and_does_not_crash(tmp_path, capsys):
    archive = tmp_path / "run.eval"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("header.json", "{}")
        z.writestr("samples/a.json", f'{{"x-api-key": "{KEY}"}}')
    unsupported(archive)
    hits = api_key.scan([tmp_path], KEY)
    assert len(hits) == 2 == len(api_key.unread(hits)), "one finding per member, and no key seen in either"
    assert all(what.startswith(api_key.UNREAD) and "NotImplementedError" in what for _, what in hits)
    assert api_key.status_of(hits) == api_key.UNSCANNED and api_key.status_of(hits, clean=7) == api_key.UNSCANNED
    assert api_key.main(["scan", str(tmp_path)]) == api_key.UNSCANNED
    out, err = capsys.readouterr()
    assert "0 hit(s), 2 not read" in out
    assert err.count("NOT SCANNED") == 2 and "samples/a.json" in err and "KEY LEAK" not in err and KEY not in err


def test_a_damaged_archive_fails_the_scan(tmp_path):
    archive = tmp_path / "cut.eval"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a.json", "{}")
    raw = archive.read_bytes()
    directory = raw.index(b"PK\x01\x02")
    archive.write_bytes(raw[:directory] + b"XXXX" + raw[directory + 4 :])  # the end record stays, the directory is gone
    assert zipfile.is_zipfile(archive)
    [(where, what)] = api_key.scan([archive], KEY)
    assert where == str(archive) and what.startswith(api_key.UNREAD) and "BadZipFile" in what


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_a_file_that_cannot_be_opened_fails_the_scan(tmp_path):
    locked = tmp_path / "locked.db"
    locked.write_text("anything")
    locked.chmod(0o000)
    try:
        if api_key.os.access(locked, api_key.os.R_OK):
            pytest.skip("this user reads any file")
        [(where, what)] = api_key.scan([tmp_path], KEY)
        assert where == str(locked) and what.startswith(api_key.UNREAD) and "PermissionError" in what
    finally:
        locked.chmod(0o600)


def test_a_key_found_outranks_what_could_not_be_read_and_the_rest_is_still_searched(tmp_path):
    archive = tmp_path / "a.eval"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.json", "{}")
    unsupported(archive)
    (tmp_path / "z.txt").write_text(KEY)
    hits = api_key.scan([tmp_path], KEY)
    assert len(api_key.unread(hits)) == 1 and (str(tmp_path / "z.txt"), "the key") in hits
    assert api_key.status_of(hits) == api_key.LEAKED


def test_run_fails_with_6_when_the_command_succeeded_but_its_output_could_not_be_read(tmp_path, capfd):
    key_file = tmp_path / "anthropic.env"
    key_file.write_text(f"{api_key.ENV_VAR}={KEY}\n")
    key_file.chmod(0o600)
    out = tmp_path / "out"
    out.mkdir()
    archive = out / "run.eval"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.json", "{}")
    unsupported(archive)
    assert api_key.run([sys.executable, "-c", "pass"], [out], key_file) == api_key.UNSCANNED
    assert "NOT SCANNED" in capfd.readouterr().err
    archive.unlink()
    assert api_key.run([sys.executable, "-c", "raise SystemExit(7)"], [out], key_file) == 7
