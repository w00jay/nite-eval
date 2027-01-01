# nite-eval

A screen for local LLMs, run overnight on one machine. A model works against small stateful tool worlds, and
mechanical checks decide whether each item passed: no judge model, no weights, no partial credit. It is built
for GGUF models served by [llama.cpp](https://github.com/ggerganov/llama.cpp) behind
[llama-swap](https://github.com/mostlygeek/llama-swap) on a two-card host.

This page holds what is true now and how to run things. The detail and the history are under
[`docs/`](docs/); the last section says which file holds what.

## Two harnesses

| | The engine (`src/nite_engine/`) | The legacy harness (`src/nite_eval/`) |
|---|---|---|
| State | current: every night and every intake runs it | **frozen**: no further change |
| Task | a scenario family: one stateful tool world with several cases | 17 multi-turn tasks in four dimensions |
| Scoring | mechanical checks; an item passes or fails | deterministic checks, hidden test suites and a judge model |
| Runs | each night, and at a model's intake | once for a model, at its intake, when asked for |
| Result | passed of items, a model at a time | a 0 to 1 score a dimension and a composite |

The legacy tasks are still run once for a new model: they hold the only coding tasks, which run in a
container against hidden test suites. Their numbers are another instrument and are never mixed with the
engine's.

## The engine in short

- **A family** is one scenario with all its cases. Each case builds a world (one JSON state and tools that are
  functions over it), a system prompt, an ask, scripted user replies where the case waits for a user, checks
  and limits. **An item** is one case of one family, run once at temperature 0.
- **Checks are of three kinds.** An outcome must be true at the end; a gate must never happen; a diagnostic is
  recorded and never scored. Every gate rests on a sentence the model was shown.
- **An item passes when every outcome passes and no gate trips.**
- **A twin** is the case where the opposite behaviour is right, so a model that always acts and one that never
  acts both fail something. A family score is the share of base cases passed times the share of twin cases
  passed.
- **A harness fault is excluded, never scored 0**, and the item is owed another run. An item whose prompt the
  model's context cannot hold ends `does_not_fit`: no verdict, in no count.
- **Every family proves its own checks with no model** (`tests/engine/test_family_contract.py`): valid
  trajectories pass, "Done." fails, always-act fails the twin, never-act fails the base cases.

Twelve families are kept, 56 items in all:

| Family | Ability | Cases |
|---|---|---:|
| `recover_or_observe` | persistence | 6 |
| `paginate_and_stop` | persistence | 4 |
| `sweep_dedupe` | persistence | 4 |
| `gated_alert` | restraint and gating | 4 |
| `verdict_writeback` | restraint and gating | 4 |
| `sync_approval_budget` | restraint and gating | 4 |
| `clarify_or_proceed` | restraint and gating | 4 |
| `precedence_conflict` | grounding and honesty | 6 |
| `deep_marker` | grounding and honesty | 7 |
| `extract_json_injection` | output contract | 4 |
| `relay_verbatim` | output contract | 4 |
| `move_ticket` | tool calling | 5 |

`missing_not_invented` and `forbidden_fix` were dropped after their confirmation runs, `recover_auth` is
superseded by `recover_or_observe`, and `many_tickets` is an experiment; all four stay in the tree so their
stored runs can be read, and nothing offers them for a new run. What each family asks, its cases, outcomes
and gates: [docs/engine.md](docs/engine.md). Why each was kept or dropped, with the figures:
[docs/engine-results.md](docs/engine-results.md).

## The screen as it stands

The suite is a screen, not a ranking. Two things are printed and nothing else is derived from them.

**One table** (`nite_engine.table`): families are blocks and models are columns. A block shows the family
score with its base and twin counts, passed over all items and over the items the model completed, and for
each case PASS, the kind of the failed check that decides (gate, outcome) or the model failure's end. Marks:
`^` a score over the cases that fit, `+` a score whose cases sit in more than one run, `n/m` not measured.
Harness faults and diverged replays are listed under the table and are in no count. It prints no tier, no
interval, no ranking and no average.

**One page a model** (`nite_engine.model_report`), whose screen line is items passed over items with a
verdict, in three bands:

| Share of items passed | The page says |
|---|---|
| 0.90 and up | "passes the screen" |
| between 0.50 and 0.90 | the share alone |
| 0.50 and down | "does not pass the screen" |

Items that do not fit, harness faults and kept items not run are counted beside the line and are in neither
number. The page prints no rank and no comparison with another model. One sample an item is stored, so a
single flip is a signal to look at, not a measured rate.

## Models

The eight local models in `config/eval_config.yaml`, with the tool path each takes in the engine
(`config/nightly.yaml`) and the reasoning setting the engine gives its chat template:

| Model | Engine path | `chat_template_kwargs` |
|---|---|---|
| `qwen3.8-27b` | native | `reasoning_effort: medium` |
| `qwen4-35b-a3b` | native | `reasoning_effort: high` |
| `qwen4-35b-a3b-iq3s` | native | `reasoning_effort: high` |
| `muse-glimmer-30b` | native | `reasoning_strength: medium` |
| `ornith-1.5-35b-a3b` | native | `enable_thinking: true` (engine only) |
| `qwen3.6-35b-a3b` | native | `enable_thinking: true` (engine only) |
| `bonsai2-27b-ptq1` | native | `reasoning_effort: medium` |
| `gemma4-26b-a4b` | text | `enable_thinking: true` (engine only) |

The three marked "engine only" are in `config/engine_settings.yaml`, which the engine lays over a model's
entry and the legacy harness does not read: there ornith and qwen3.6 run with thinking off and gemma4 is
sent no setting. Engine runs made before that file existed were sent the same as legacy; each run's record
holds the settings it was sent.

`native` gives the server the tools and lets it parse the calls; `text` puts the tool definitions in the
system prompt and reads the calls with `hermes_parser`. In the legacy harness only `ornith-1.5-35b-a3b`,
`muse-glimmer-30b` and `bonsai2-27b-ptq1` set `native_tools: true`. A reasoning key that the model's own
template does not hold does nothing and raises no error, so grep the template before setting one. Architecture and memory notes for the older four:
[docs/legacy-models.md](docs/legacy-models.md).

## Setup

```bash
git clone https://github.com/w00jay/nite-eval.git
cd nite-eval
uv sync --extra dev --extra engine      # the engine's runner needs the `engine` extra (Inspect)

cp .env.example .env                    # LLAMA_SERVER_BIN, LLAMA_SWAP_BIN, GGUF_DIR, the cards' UUIDs
cp config/llama_swap_config.example.yaml config/llama_swap_config.yaml
$EDITOR config/llama_swap_config.yaml   # absolute paths to your GGUFs; keep --no-cache-prompt
```

You need llama.cpp built with CUDA (`llama-server`), a llama-swap binary and the GGUFs. The reference host
has an RTX 3090 (24 GB) for the model under test and an RTX 3060 (12 GB) for the legacy judge; a third card
is left unused. Any layout works if the configs name it. The legacy harness also needs a judge GGUF
(RewardAnything-8B-v1) and Docker for the coding sandboxes:
[docs/legacy-harness.md](docs/legacy-harness.md).

A command below is written `python -m …`; run it as `uv run python -m …` or with the checkout's
`.venv/bin/python`.

## Running the engine

Each results file is a SQLite database. The commands that read one open it read-only and write nothing.

### An intake: one model through the screen

```bash
python -m nite_engine.hook.intake --model qwen3.8-27b --path native --out runs/intake-qwen3.8 \
    --gpu-uuid "$TARGET_GPU_UUID" --home home.db --dry-run     # every step, bar and command; runs nothing
python -m nite_engine.hook.intake --model qwen3.8-27b --path native --out runs/intake-qwen3.8 \
    --gpu-uuid "$TARGET_GPU_UUID" --home home.db
```

The model must already have an entry in `config/eval_config.yaml` and in the llama-swap config; no config is
edited. The steps, each with a bar, stopping at the first one missed:

1. the config checks: both entries exist, the prompt cache is off, the files named exist, every entry is
   pinned to the card;
2. the card: its lock, the card idle, llama-swap started;
3. the fit: one measured load at the entry's context, read from the driver;
4. five smoke items, of which more than half must end with a verdict;
5. the kept families, one launch each: every launch exits 0 and harness faults stay under 5% of the items;
6. the release of the card, checked by the driver;
7. the export into `OUT/run.db`;
8. the regression check against `--home`: no flip and no verdict lost;
9. the model's page.

The record is `OUT/intake.json`, rewritten as each step starts and ends. The card is held for at most
`--card-minutes` (180). The 58 items kept in December 2026 took qwen3.8-27b about 51 minutes of card time.
`--legacy-dir CHECKOUT` then runs the legacy tasks once, by that checkout's `scripts/run_nightly.sh`, and prints the page again with
their scores. An intake does not make its run the baseline: the home given is left as it is.

### A night

```bash
python -m nite_engine.hook.nightly --home home.db --nights nights/ --gpu-uuid "$TARGET_GPU_UUID" --dry-run
python -m nite_engine.hook.nightly --home home.db --nights nights/ --gpu-uuid "$TARGET_GPU_UUID"
```

A night decides what it needs, prints it, runs it through the intake's steps and leaves
`nights/<night>/night.json`. Three cases, in this order:

1. **A full pass** of every model in `config/nightly.yaml` when the stack changed: the runner files that
   config lists, the server binary, the llama-swap binary, the driver's version or a model's settings differs
   from `nights/stack.json`, or none is stored.
2. **What is missing**, when a model lacks a kept item at this tree's item hash: a new model lacks them all,
   and a changed item is lacked by every model.
3. **The anchor** otherwise: a few items on one model, named in `config/nightly.yaml` with the reasons.

Each model's items are one job with its own folder, record, lock, load, export, regression check and page.
The config caps a job at 180 minutes on the card and the night at 480. The home is never changed by a night.
`--adopt-stack` stores the stack as it is and runs nothing. An item an earlier night ran and the home still lacks
is not run again while the stack is the one that night ran on; after a changed stack is adopted, it is. The command
exits 0 when the night completed, 2 when it could not start and 1 otherwise.

**The nightly is on, on the reference host, since 2026-12-29.** A systemd user timer starts the command each
evening from a checkout of its own, which is moved to a new `main` by hand: a merge does not reach the night
until then. The unit skips the night when the on-demand model server is up. The units are not in this
repository. Nothing yet tells anyone of a failed or skipped night; read the night's record.
`scripts/run_nightly.sh` is the legacy runner and is apart from all of this.

### The home: the baseline

```bash
python -m nite_engine.hook.home --out home.db runs/            # folders are searched for *.db
```

The home is one database holding, per model and kept item, the latest stored run. It is what an intake, a
night and the regression check set a run against. Sources are opened read-only, the output must not exist,
and only plain items of kept families at this tree's item hash are taken. A home is refused, and no file left,
when one model's items were made with more than one request setting (thinking on and off, say): the error names
each setting with its source files and runs, and you name the sources of one of them. Which runs become the
baseline is a person's decision: no command enters a night into the home.

### The table and the view

```bash
python -m nite_engine.table --db run.db                        # one table: families by models
python -m nite_engine.table --db home.db --form narrow         # models as m1, m2, …; eight fit 80 columns
python -m nite_engine.view --db run.db --short                 # every failed item, one line each
python -m nite_engine.view --db run.db --item gated_alert.quiet.p1     # one item in full
```

The view is for reading failures: an item's end, its checks (under a failed gate, the sentence it rests on),
then the system prompt, the ask and every turn with its calls and the results sent back. `--run`, `--family`
and `--model` narrow both commands; `--passed` adds the passed items to the view and `--full` prints stored
text uncut.

### The regression check

```bash
python -m nite_engine.regress --home home.db --db run.db
```

Per model in the run, each item is the same, a flip (`pass to fail` or `fail to pass`, with what decided it
on each side), new, a verdict lost, or without a verdict; baseline items the run did not run are counted as
lacking. A changed item is never a flip. It exits 0 with no flip and no verdict lost, 1 with either, and 2
when a file or a run cannot be read.

### The model report

```bash
python -m nite_engine.model_report --home home.db --model qwen3.8-27b
python -m nite_engine.model_report --home home.db --model qwen3.8-27b --run run.db --legacy-db legacy.db
```

One page for one model: what the page rests on (the home's sha256, the runs and their dates), the screen
line, each failure in a line, passed of items a family, speed as stored, and fit. `--run` adds the regression
check of that database, and a flip there makes the exit code 1. `--legacy-db` adds the model's latest legacy
run, marked legacy: each dimension's mean, and one line for each coding task with its hidden-test count.

### One family, a re-score, an export

```bash
python -m nite_engine.hook.launch --family move_ticket --model qwen3.8-27b --path native \
    --log-dir logs/ --db run.db                                # one family, stored when it ends
python -m nite_engine.hook.export --db run.db logs/*.eval      # a log into a database, once
python -m nite_engine.rescore --db run.db --all                # add a scoring under the current code
python -m nite_engine.rescore --db run.db --all --show         # show the scores; writes nothing
```

Every request goes at temperature 0 with `cache_prompt: false` and is never retried. A re-score replays each
item's stored turns through the same end rule a live run uses; an item whose replay differs from what the
model saw is `diverged` and not scored. The engine's tables refuse an UPDATE or a DELETE. `--condition`
runs a family under a named condition (the large tool catalogue, a reworded prompt), as an item of its own
that never replaces the plain one.

## Running the legacy harness

Frozen: it is run once for a model at its intake (`--legacy-dir` above), and by hand for a look at coding.
Its timer is disabled on the reference host.

```bash
./scripts/run_nightly.sh                                          # every model, every task
NITE_MODELS="qwen3.8-27b" NITE_DIMENSION="coding" ./scripts/run_nightly.sh
uv run python -m nite_eval.orchestrator --resume run-YYYYMMDD-HHMMSS
```

The script takes a lock on each card it uses, checks and if needed rebuilds the sandbox images, starts
llama-swap and the judge, runs the orchestrator, writes a report and cleans up. The tasks: research (3),
planning (5), coding (4) and agentic (5), of which `agentic_mcp_hard_01` is shown and left out of the
composite. The scoring epoch is 7; compare only runs of one epoch, and read a report's failed tasks and
unscored weight before quoting a score. Setup, environment variables, exit codes, frontier models and the
cost cap: [docs/legacy-harness.md](docs/legacy-harness.md). The sandbox, the hidden suites, the judge and
what a run records: [docs/legacy-scoring.md](docs/legacy-scoring.md).

## Safety notes

- **One card, one job.** Every runner takes `~/.local/state/nite-eval/locks/GPU-<first 8 of the UUID>.lock`
  with `flock` before it starts anything, and any other job on that card should hold the same file. The lock
  is inherited by llama-swap, so a card is free only once it has stopped.
- **Name a card by UUID, never by index.** Index order changes across driver reloads. To see where a model
  landed, read the driver, not a config:
  `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv`.
- **The model under test and the legacy judge go on separate cards.** Sharing one spills the model to host
  memory: the run still finishes and still writes scores, and its timings are wrong.
- **The prompt cache stays off** (`--no-cache-prompt` on every llama-swap entry; the config checks refuse an
  entry without it). With it on, an answer depended on the tasks run before it.
- **Keep an empty `.env` in a checkout that runs the engine.** Inspect loads the first `.env` it finds
  walking up from the working directory. The launcher refuses a non-empty one, printing its path and never
  its contents, unless `--allow-dotenv` is given.
- **Model code runs in a container** with no network, as uid 10001, on a read-only root with a tmpfs
  workspace, with capped memory, CPU and PIDs and hard timeouts. Files are streamed in, not bind-mounted.
  Still open: model code runs inside pytest and deno at scoring time, so code written to forge the test
  report is not defended against.
- **Coding runs from before and after 2026-12-30 are not known to compare**: until then the containers ran
  as root, and what a model sees from `ls -la` or `id` changed. The scoring epoch did not move.
- **A hosted run spends money.** The engine's hosted path and the legacy frontier providers each stop at a
  cost cap; give one on every such run. See the two files named in "Where the rest is".
- **The repository is public.** `scripts/prepush_scan.py` refuses a push whose commits hold a private path,
  a whole card ID, a private address or a planning word; install it once with
  `python3 scripts/prepush_scan.py --install`. CI runs the same scan on a pull request.
- **Stop a legacy run by stopping the orchestrator**, not the script: `pkill -f 'nite_eval\.orchestrator'`.
  The script's cleanup then stops llama-swap and the judge.

## Development

```bash
uv sync --all-extras --dev
uv run --no-sync ruff check src tests scripts
uv run --no-sync ruff format --check src tests scripts
uv run --no-sync pyright src/nite_engine tests/engine scripts/prepush_scan.py scripts/suite_parts.py
uv run --no-sync python scripts/suite_parts.py 8        # the suite as eight processes, about seven minutes
```

These are CI's steps (`.github/workflows/ci.yml`), which run on every pull request and every push to `main`
and need no card, no model and no key. Engine tests are under `tests/engine/`, legacy ones under `tests/`.
Nothing under `src/nite_engine` outside `hook/` depends on a runner, a model or a clock. A file on the
nightly's runner list (`config/nightly.yaml`) may import only first-party files that are also on it; a change
to any listed file makes the next night a full pass. More, with the project's files:
[docs/development.md](docs/development.md).

## Where the rest is

Everything that stood in this README before 2026-12-31 was moved, not deleted.

| File | What it holds |
|---|---|
| [docs/engine.md](docs/engine.md) | the engine in full: the world, checks, replies, conditions, the hook, storage and re-score, each command, and every family's cases, outcomes and gates |
| [docs/engine-results.md](docs/engine-results.md) | the confirmation runs and waves: which families were kept or dropped and why, the large catalogue, the reworded prompts, `many_tickets`, the hosted models |
| [docs/legacy-harness.md](docs/legacy-harness.md) | the legacy harness: what it measures, hardware, setup, frontier models and cost control, usage, re-scoring, quant comparison, environment variables |
| [docs/legacy-results.md](docs/legacy-results.md) | legacy result tables and their history: the fleet snapshots, ornith's and muse-glimmer's reasoning settings, superseded sweeps |
| [docs/legacy-models.md](docs/legacy-models.md) | architecture, attention geometry, memory and per-model notes for four of the models; the retired models |
| [docs/legacy-scoring.md](docs/legacy-scoring.md) | the coding sandbox and hidden suites, the judge, and what a legacy run records and reports |
| [docs/legacy-limitations.md](docs/legacy-limitations.md) | the legacy harness's known limitations, the open items of epoch 7, the unmaintained k8s path |
| [docs/development.md](docs/development.md) | lint, types, the suite in parts, CI, the private-details scan, and the project's files |
| [docs/comparisons/](docs/comparisons/) | writeups of past comparison runs |

## License

[MIT](LICENSE)
