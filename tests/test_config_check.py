"""Pre-run existence check for paths named in the llama-swap config.

llama-swap only discovers a missing binary or GGUF when it tries to swap that
model in, which is mid-run: the sweep is already going, earlier models have
already been scored, and the failure arrives as a load error rather than a
setup problem.

The case that motivated this is `bonsai2-27b-ptq1`, the one entry that does not
use the stock llama.cpp build. Its binary lives in a separate PrismML fork
checkout that nothing else in the repo references, so a rebuild or a clean
there breaks exactly one model and nothing warns first.
"""

from pathlib import Path

import pytest

from nite_eval.config_check import check_prompt_cache_off, check_referenced_files

CONFIG = """\
models:
  "stock-model":
    cmd: >
      env CUDA_VISIBLE_DEVICES=GPU-1111
      {bin_dir}/llama-server
      -m {model_dir}/present.gguf
      --port ${{PORT}} -ngl 999
    group: "target-gpu"

  "fork-model":
    cmd: >
      env CUDA_VISIBLE_DEVICES=GPU-1111
      {bin_dir}/fork/llama-server
      -m {model_dir}/missing.gguf
      --port ${{PORT}} -ngl 999
    group: "target-gpu"

groups:
  "target-gpu":
    exclusive: true
"""


@pytest.fixture
def config(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    (bin_dir / "fork").mkdir(parents=True)
    (bin_dir / "llama-server").touch()
    # The fork binary and one GGUF are deliberately absent.
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "present.gguf").touch()

    path = tmp_path / "llama_swap_config.yaml"
    path.write_text(CONFIG.format(bin_dir=bin_dir, model_dir=model_dir))
    return path


def test_reports_the_missing_binary_and_gguf(config: Path):
    problems = check_referenced_files(config)
    joined = "\n".join(problems)
    assert len(problems) == 2
    assert "fork/llama-server" in joined
    assert "missing.gguf" in joined


def test_says_nothing_about_paths_that_exist(config: Path):
    problems = check_referenced_files(config, model_names={"stock-model"})
    assert problems == []


def test_only_checks_the_models_being_run(config: Path):
    """A sweep of one model must not fail on another entry's missing file."""
    assert check_referenced_files(config, model_names={"stock-model"}) == []
    assert len(check_referenced_files(config, model_names={"fork-model"})) == 2


def test_unknown_model_name_checks_nothing(config: Path):
    assert check_referenced_files(config, model_names={"not-in-config"}) == []


def test_missing_config_is_reported_not_raised(tmp_path: Path):
    problems = check_referenced_files(tmp_path / "absent.yaml")
    assert len(problems) == 1
    assert "not found" in problems[0]


def test_malformed_yaml_is_reported_not_raised(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("models: [unclosed\n")
    problems = check_referenced_files(path)
    assert len(problems) == 1
    assert "not valid YAML" in problems[0]


def test_relative_paths_are_ignored(tmp_path: Path):
    """Only absolute paths are checkable; a bare `llama-server` is on PATH."""
    path = tmp_path / "rel.yaml"
    path.write_text('models:\n  "m":\n    cmd: "llama-server -m model.gguf"\n')
    assert check_referenced_files(path) == []


# --- prompt caching must be off (scoring epoch 4) ---------------------------
#
# llama-server caches prompts by default, and the cache carried state from one
# task to the next: P1 (2026-12-14) found qwen3.8 made 14 tool calls on
# planning_finance_hard_01 alone and 0 after two other planning tasks. Epoch 4
# assumes `--no-cache-prompt` on every target, but that flag lives in the
# gitignored swap config, so this check is what ties the two together.

CACHE_CONFIG = """\
models:
  "off-model":
    cmd: >
      llama-server -m off.gguf
      --port ${PORT} --no-webui --metrics --no-cache-prompt
  "on-model":
    cmd: >
      llama-server -m on.gguf
      --port ${PORT} --no-webui --metrics
"""


@pytest.fixture
def cache_config(tmp_path: Path) -> Path:
    path = tmp_path / "llama_swap_config.yaml"
    path.write_text(CACHE_CONFIG)
    return path


def test_flags_a_target_with_prompt_caching_on(cache_config: Path):
    problems = check_prompt_cache_off(cache_config)
    assert len(problems) == 1
    assert "on-model" in problems[0]
    assert "--no-cache-prompt" in problems[0]


def test_prompt_cache_check_only_covers_the_models_being_run(cache_config: Path):
    assert check_prompt_cache_off(cache_config, model_names={"off-model"}) == []
    assert len(check_prompt_cache_off(cache_config, model_names={"on-model"})) == 1


def test_flag_must_be_a_whole_token(tmp_path: Path):
    """A path or another flag that merely contains the text does not count."""
    path = tmp_path / "c.yaml"
    path.write_text('models:\n  "m":\n    cmd: "llama-server -m /x/--no-cache-prompt-test.gguf"\n')
    assert len(check_prompt_cache_off(path)) == 1


def test_prompt_cache_check_reports_missing_config(tmp_path: Path):
    problems = check_prompt_cache_off(tmp_path / "absent.yaml")
    assert len(problems) == 1
    assert "not found" in problems[0]


def test_example_config_turns_prompt_caching_off_everywhere():
    """The committed template is what a fresh checkout copies; it must match epoch 4."""
    example = Path(__file__).resolve().parent.parent / "config" / "llama_swap_config.example.yaml"
    assert check_prompt_cache_off(example) == []
