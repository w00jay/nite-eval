# The legacy harness: what it is, hardware, setup and usage

> Moved out of the README on 2026-12-31. The text is as it stood there; lines changed since are marked.

# nite-eval

Autonomous overnight LLM evaluation pipeline. Runs multi-turn agentic tasks, scores them with dimension-routed judge models, and produces comparison reports — for local GGUF models and frontier APIs (Anthropic, OpenAI, any OpenAI-compatible gateway) in the same run.

Built for dual-GPU rigs running [llama.cpp](https://github.com/ggerganov/llama.cpp) + [llama-swap](https://github.com/mostlygeek/llama-swap); any backend that speaks `/v1/chat/completions` works as a local target, and frontier models are reached through their own SDKs under a per-run cost cap.

## What it does

Evaluates local models across 4 dimensions (17 tasks total; 15 before scoring epoch 5):

- **Research** (3 tasks) — multi-step information gathering and synthesis
- **Planning** (5 tasks, one per source project) — task decomposition, dependency ordering, risk assessment, and acting on a constraint the tools report
- **Coding** (4 tasks) — code generation with iterative tool use
- **Agentic** (5 tasks) — multi-turn tool calling, error recovery, context maintenance

`agentic_mcp_hard_01` is run and shown but is `in_composite: false`: its failure
is tied to its first call whatever came before, which its mocks cannot change
without state. So agentic averages 4 tasks and the composite covers 16 of 17,
and the report says so (scoring epoch 7).

Each task runs as a multi-turn conversation. Research, planning and agentic tasks use mock tools with responses defined in YAML; coding tasks run in a sandboxed container and are scored by hidden test suites that actually execute the model's code. Scoring mixes deterministic methods (tool-call matching, ordering, absence), judge rubrics on a 1–5 scale, and automated checks that run tests, `go vet` and the race detector. Results persist to SQLite with checkpoint/resume.


## Hardware (reference setup)

| GPU | Role | Port |
|-----|------|------|
| RTX 3090 (24GB) | Target models via llama-swap | `:9070` |
| RTX 3060 (12GB) | Judge model (RewardAnything) | `:9091` |
| Tesla P40 (24GB) | *unused during evals* | — |

Judges moved from the P40 to the 3060 on 2026-08-21 so the P40 sits out entirely
— its throughput is far below the 3090's and it has no usable fp16 path, so
excluding it keeps run timings comparable. One judge runs there: RewardAnything
at `--ctx-size 4096` takes 6,724 MiB, measured by the driver. Set
`REWARD_GPU_UUID` in `.env` to put it on another card than `JUDGE_GPU_UUID`.

**Stop Ollama before a run** if it is configured for all GPUs — it squats on the
3060 where the judge lives, and a larger model loading mid-run will OOM it:

```bash
sudo systemctl stop ollama     # note: breaks bge-m3 embeddings for dependents
# ... run the eval ...
sudo systemctl start ollama
```

You can use any GPU layout — just adjust ports and GPU indices in `.env`. CPU-only also works if you have patience.

## Setup

```bash
# 1. Clone and install
git clone https://github.com/w00jay/nite-eval.git
cd nite-eval
uv sync

# 2. Configure paths
cp .env.example .env
$EDITOR .env   # set LLAMA_SERVER_BIN, LLAMA_SWAP_BIN, GGUF_DIR, JUDGE_MODEL_DIR, GPUs

# 3. Configure target models for llama-swap
cp config/llama_swap_config.example.yaml config/llama_swap_config.yaml
$EDITOR config/llama_swap_config.yaml   # absolute paths to your GGUFs; keep --no-cache-prompt
```

You'll need:

- [llama.cpp](https://github.com/ggerganov/llama.cpp) built with CUDA (`llama-server` binary)
- [llama-swap](https://github.com/mostlygeek/llama-swap) binary
- Target GGUFs of your choice (defaults reference Qwen 3.5 and Gemma 4)
- Judge GGUF: [RewardAnything-8B-v1](https://huggingface.co/) (Q6_K). Flow-Judge-v0.1
  is no longer used (retired in scoring epoch 7).

## Frontier models

Any model in `config/eval_config.yaml` can name a `provider`. Local models keep llama-swap and the Hermes `<tool_call>` format; API models are reached through their own SDK and default to native tool calling.

```yaml
models:
  - name: "qwen3.6-35b-a3b"      # provider defaults to local
    backend: "llama.cpp"

  - name: "claude-opus-5"
    provider: anthropic
    api_model: "claude-opus-5"
    max_tokens: 8192             # thinking shares this budget with the answer
    params:
      output_config: {effort: "medium"}

  - name: "gpt-5"
    provider: openai
    api_model: "gpt-5"
    # max_tokens_param: max_completion_tokens   # reasoning models reject max_tokens

  - name: "llama-405b"
    provider: openai_compatible  # OpenRouter, Together, Gemini's compat layer, ...
    base_url: "https://openrouter.ai/api/v1"
    api_key_env: OPENROUTER_API_KEY
```

Keys come from the environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or whatever `api_key_env` names) — see `.env.example`.

The agent loop itself is unchanged: nudges, tool-call repair, truncation diagnosis, caps and sandboxed coding tasks all behave the same, because a backend only replaces the generate call.

### Cost control

Spend is measured from each provider's own usage numbers, priced per model, and capped:

```bash
# Upper-bound estimate, no API calls made
uv run python -m nite_eval.orchestrator --dry-run

# Abort (checkpointed, resumable) once spend reaches $5
uv run python -m nite_eval.orchestrator --max-cost 5.00
```

`cost.max_usd` sets the default cap. Anthropic list prices ship as defaults in `src/nite_eval/cost.py`; anything else must be priced under `cost.prices` or it is reported as UNPRICED and left out of both the total and the cap. Hitting the cap ends the run cleanly — resume with `--resume <run-id>` after raising it.

### The tool-format caveat

Local models get tool definitions pasted into the prompt (Hermes tags); API models get their native tool API. That difference is not neutral, so a local-vs-frontier score gap carries a format effect as well as a capability one. `native_tools: false` on an API model runs it through the Hermes path instead, which is how to measure the difference rather than argue about it. Runs that mix formats get a `Fmt` column and a caveat line in the report.

### Frontier judges

`judge.frontier` routes named rubric dimensions — or all of them, with `dimensions: ["*"]` — to an API model instead of the local RewardAnything judge. That is what the deferred Arena-Hard-Auto layer was waiting on. Judge spend counts against the same cap.

## Usage

### Quick run

```bash
# All models — starts servers, evaluates, generates report, cleans up
./scripts/run_nightly.sh

# Single model
NITE_MODELS="qwen3.5-9b" ./scripts/run_nightly.sh

# Filter to one dimension
NITE_DIMENSION="agentic" ./scripts/run_nightly.sh

# Combine
NITE_MODELS="qwen3.5-27b qwen3.5-9b" NITE_DIMENSION="agentic" ./scripts/run_nightly.sh
```

The launcher takes a lock on each card it uses, starts target llama-swap and the judge server, runs the orchestrator, and tears everything down on exit. Already-running servers are reused. Ctrl-C saves progress (resumable).

**Card locks.** Before it starts anything, `run_nightly.sh` takes
`~/.local/state/nite-eval/locks/GPU-<first 8 of the UUID>.lock` with `flock`
for the target's card and the judge's (`REWARD_GPU_UUID` if set, else
`JUDGE_GPU_UUID`), the same files any other job on those cards should hold. It
waits up to `NITE_LOCK_WAIT` seconds (default 7200) and then exits 1 with "card
lock held" naming the card; `NITE_LOCK_DIR` moves the directory. llama-swap and
the judge inherit the lock, so a card is free again only once they have exited.

### Overnight (unattended)

*(Added 2026-12-31.)* The legacy harness is frozen and its timer is disabled on the reference host. The night
that runs is the engine's; the legacy tasks run once for a model, at its intake.

The scheduled nightly is `scripts/nightly_scheduled.sh`, started by a systemd
user timer (the unit is in the ops repo: `r730xd/setup-nite-eval-nightly.sh`).
It refuses to run from a branch other than `main` or with modified tracked
files, fast-forwards to origin, then runs `run_nightly.sh` with everything
logged to `results/nightly-<timestamp>.log` (the newest 30 are kept).
The unit allows the run 11 hours (`TimeoutStartSec=11h`), card-lock wait
included, so a full 2-hour wait leaves 9 hours for the run itself.

```bash
# What the timer runs; works the same by hand
./scripts/nightly_scheduled.sh

# One-off background run without the checkout checks
nohup ./scripts/run_nightly.sh > results/nightly.log 2>&1 &
```

**Alerting.** Set `NITE_HEARTBEAT_URL` in `.env` to a Healthchecks.io or Better
Stack heartbeat. Both scripts ping it on success and ping `<url>/fail` on any
non-zero exit, including a run that finished but is unhealthy. With
Healthchecks.io, also set `NITE_HEARTBEAT_START=1` so a run that starts and
never finishes alerts too. A missed ping (the box was off, the timer did not
fire) is the monitor's grace period to catch.

**Run health.** A run can finish and still not be worth reading: a pruned
sandbox image zeroes the coding dimension, a model that fails warm-up is
skipped, a judge that keeps erroring drops criteria. After every run the
orchestrator checks for never-finished tasks, a dimension where every task
failed, harness errors (`sandbox_unavailable`, `pull access denied`,
`unhandled exception`), a failed-task share over 25% and a judge error rate
over 5% (limits under `health:` in `eval_config.yaml`). Any hit puts a
"Run health: UNHEALTHY" section at the top of the report and makes the
orchestrator exit 3. No score is changed.

| Exit code | Meaning |
|-----------|---------|
| 0 | Run finished and is healthy |
| 1 | Setup error (config, GPU placement, missing files, a card lock not free within `NITE_LOCK_WAIT`) |
| 2 | API budget cap reached (resumable) |
| 3 | Run finished but is unhealthy |
| 130 / 143 | Interrupted / stopped (resumable) |

### Resume after interruption

```bash
uv run python -m nite_eval.orchestrator --resume run-20260405-232559
```

### Re-scoring a stored run

Scores a stored run again under the current code, without running any model,
into a new database. The source is opened read-only; only the named run's rows
are copied, and the output must not exist yet.

```bash
uv run python -m nite_eval.rescore --db results/runs/eval_results.db \
    --run run-20261218-060112 --out results/rescore/mech.db --only mechanical
uv run python -m nite_eval.rescore compare results/runs/eval_results.db \
    results/rescore/mech.db run-20261218-060112
```

`--only mechanical` re-scores the deterministic criteria and needs no judge;
`--only judge` re-scores `judge_rubric` and `checklist` against live judges
(`--judge-samples 1|3`, `--judge-temperature`, `--judge-seed`, `--reward-url`; `--flow-url`
is accepted but routes nothing since Flow-Judge was retired).
`--judge-seed N` sends a seed with every judge request: `N + sample × 3 +
(attempt − 1)`, so each averaged sample and each retry gets its own. A run uses
the same key as `judge.seed` in `eval_config.yaml`, which is 1 from scoring
epoch 6; with neither set, no seed is sent. A re-score reads `judge.seed` from
`--config` when `--judge-seed` is not given, and its provenance records the seed
actually sent (`rescore.judge_seed`; None for `--only mechanical`). Before
2026-12-21 it recorded only the flag, so a re-score that sent the config's seed
said None.
The criteria not selected are carried from their stored rows through the same
`score_task` aggregation a run uses. Coding's `automated` rows are always
carried, because the hidden suites need the container. Tasks are read at the
commit in the run's provenance, or from `--tasks-dir`. A run recorded before
scoring epoch 7 needs `--tasks-dir tasks`: at its own commit
`agentic_mcp_hard_01` has a `tool_args_match` with no `args_must_contain`,
which no longer loads. A re-score does not apply the non-answer rule (see
"Failed measurements are visible"): a cell a live run would fail as
`non_answer:` stays as stored, so a re-score does not predict those statuses.
A run from before scoring epoch 3 stored no
per-turn text, so a judge re-score of it shows non-coding judges the final
answer only, and says so. On the four epoch-4 nights (2026-12-15 to 12-18)
`--only mechanical` reproduced all 119 mechanical rows a night and every task's
weighted score exactly.

### Comparing two quants of the same model

When eval scores diverge between two GGUF quants (e.g. unsloth UD-Q4_K_S vs vanilla Q4_K_M of the same base), `compare_quants.sh` decomposes the gap into structural vs behavioral causes:

```bash
# Full comparison (~10 min): metadata diff + xxh64 + determinism + wikitext-2 perplexity
./scripts/compare_quants.sh

# Compare an arbitrary pair
./scripts/compare_quants.sh /path/to/A.gguf label_a /path/to/B.gguf label_b

# Skip the slow steps
./scripts/compare_quants.sh --skip-perplexity              # metadata + determinism only
./scripts/compare_quants.sh --skip-determinism             # metadata + perplexity only
./scripts/compare_quants.sh --system-suffix ""             # for non-thinking models
```

Outputs land in `results/quant-compare/<timestamp>/`. The metadata diff alone (Step 1) usually reveals the headline difference — different tensor-quant placements, missing imatrix calibration, divergent chat templates — before you spend time on perplexity. See the [Qwen 3.x family comparison](comparisons/qwen3-family-2026-04-19.md) for a worked example.

`scripts/gguf_meta_diff.py` is callable standalone if all you want is the metadata diff:

```bash
uv run --with gguf python scripts/gguf_meta_diff.py A.gguf B.gguf --labels A B
```

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NITE_MODELS` | all from config | Space-separated model list |
| `NITE_DIMENSION` | all | Filter to one dimension |
| `NITE_DIFFICULTY` | all | Filter to one difficulty; with `NITE_DIMENSION` it selects a single task for a pilot |
| `NITE_CONFIG` | `config/eval_config.yaml` | Config path |
| `NITE_TARGET_GPU` | from `.env` or `1` | GPU index for target llama-swap |
| `NITE_JUDGE_GPU` | from `.env` or `2` | GPU index for the judge server |
| `NITE_RESUME` | unset | Resume a run by ID |
| `NITE_HEARTBEAT_URL` | unset | Heartbeat to ping on success, `<url>/fail` on failure |
| `NITE_HEARTBEAT_START` | `0` | `1` to also ping `<url>/start` (Healthchecks.io) |
| `NITE_BRANCH` | `main` | Branch `nightly_scheduled.sh` insists on |
| `NITE_PULL` | `1` | `0` to skip the fast-forward pull in `nightly_scheduled.sh` |
| `NITE_KEEP_LOGS` | `30` | Nightly logs `nightly_scheduled.sh` keeps |
| `NITE_LOCK_WAIT` | `7200` | Seconds `run_nightly.sh` waits for a card lock before it exits 1 |
| `NITE_LOCK_DIR` | `~/.local/state/nite-eval/locks` | Where the card lock files are |

Path/binary configuration lives in `.env` (see `.env.example`).
