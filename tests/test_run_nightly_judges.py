"""run_nightly.sh starts both judges with llama-server's prompt cache off (scoring epoch 6)
and with reasoning off (cut-over 1, change 1)."""

import re
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_nightly.sh"
LAUNCH = '"$JUDGE_LLAMA_SERVER" \\\n'


def _judge_args() -> list[str]:
    """The judge llama-server's arguments in start_judge, continuation lines joined."""
    text = SCRIPT.read_text()
    body = text[text.index("start_judge() {") :]
    m = re.search(re.escape(LAUNCH) + r"(.*?)>", body, re.S)
    assert m, "no judge llama-server command in start_judge"
    return m.group(1).replace("\\\n", " ").split()


def test_start_judge_turns_the_prompt_cache_off():
    assert "--no-cache-prompt" in _judge_args()


def test_start_judge_keeps_the_measured_judge_flags():
    # The flags every judge pass behind epoch 6 ran with (S27/S28 drivers).
    args = _judge_args()
    for flag in ("-ngl 999", "--ctx-size 4096", "-np 1", "--no-webui"):
        assert flag in " ".join(args), flag


def test_start_judge_is_the_only_place_a_judge_server_starts():
    assert SCRIPT.read_text().count(LAUNCH) == 1


def test_start_judge_turns_reasoning_off():
    # Change 1. --reasoning off sets the template's enable_thinking to false and
    # --reasoning-budget 0 ends any thinking at once (llama.cpp common/arg.cpp).
    joined = " ".join(_judge_args())
    assert "--reasoning off" in joined
    assert "--reasoning-budget 0" in joined


def test_one_judge_starts_and_it_is_reward_anything():
    # Change 7: Flow-Judge retired. start_judge is called once, for RewardAnything.
    text = SCRIPT.read_text()
    calls = re.findall(r"^start_judge (.*)$", text, re.M)
    assert calls == ['"$REWARD_MODEL" "$REWARD_PORT" "reward-anything" "${REWARD_GPU_UUID:-}"']


def test_nothing_in_the_script_starts_or_tracks_flow_judge():
    text = SCRIPT.read_text()
    for name in ("FLOW_MODEL", "FLOW_PORT", "STARTED_FLOW", "flow-judge"):
        assert name not in text, name
