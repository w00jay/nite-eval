"""The `stub` fixture without Inspect: a test that asks for it is skipped, not an error at setup.

Inspect is installed where this suite runs in full, so its absence is made in a child process: `inspect_ai` is set
to None in `sys.modules` before pytest starts, which makes every import of it fail.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WITHOUT_INSPECT = (
    "import sys; sys.modules['inspect_ai'] = None; import pytest; "
    "sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', 'tests/engine/test_role_reword.py', "
    "'-k', 'a_run_of_the_one_item']))"
)


def test_a_test_that_asks_for_the_stub_is_skipped_when_inspect_is_absent():
    out = subprocess.run([sys.executable, "-c", WITHOUT_INSPECT], cwd=ROOT, capture_output=True, text=True)
    last = out.stdout.strip().splitlines()[-1]
    assert "3 skipped" in last and "error" not in last, out.stdout[-2000:]
    assert out.returncode == 0
