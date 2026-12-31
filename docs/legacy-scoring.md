# The legacy harness: sandbox, judges and what a run records

> Moved out of the README on 2026-12-31. The text is as it stood there; lines changed since are marked.

## Coding tasks run for real

Coding tasks execute in a container built from `Dockerfile.sandbox-{go,python,deno}`:
no network, non-root, read-only root filesystem with a tmpfs workspace, capped
memory/CPU/PIDs, hard timeouts, and removal on exit. Files are streamed in over
stdin rather than bind-mounted, so nothing the model writes can reach a host path.

Non-root means uid and gid 10001: the harness starts every sandbox with
`docker run --user 10001:10001`, and each Dockerfile ends in the same `USER`
line. Until 2026-12-30 this paragraph said non-root and the containers ran as
root. The change is a boundary for coding: what a model sees from `ls -la`,
`id` or `whoami` names another owner, and of 7,922 stored command results 731
held the word `root`. The scoring epoch did not move with it; coding runs from
before and after are not known to compare. The Dockerfiles changed, so the
three images on a host are stale until rebuilt (`run_nightly.sh` does that).
*(Changed 2026-12-31.)* On 2026-12-30 five stored answers, over the four coding
tasks, were replayed as this user in the rebuilt images, and each hidden suite
gave the stored count. No model has yet run a coding task as this user.

`test_pass_rate` is decided by a hidden suite under `tasks/coding/suites/<task_id>/`,
installed after the conversation ends. It is scored from the test runner's own
report, which goes to a path the model never saw: JUnit XML from pytest and
deno, `go test -json` from Go (`hidden_report.RUNNERS`). Each test named in the
task's `environment.hidden_tests` counts as passed only if the report says it
passed; a test skipped, failed or missing from the report counts as not passed.
pytest runs with `--noconftest -c /dev/null` and deno with `--no-config`, so no
config the model wrote reaches the scoring run. The model's own code still runs
inside pytest and deno, so code written to forge the report is not defended
against. The model never sees it, and its own tests
are moved aside before scoring — the tasks ask the model to write tests, so
scoring those would let it grade itself. It still sees its own tests when it calls
`run_tests` during the conversation, which is the point of a real environment.

This requires each coding task to state an API contract in its prompt, since a
hidden suite has to compile against something. That trades API-design freedom for
measurability.

The sandbox base images are pinned by digest, and `run_nightly.sh` labels each
image it builds with the sha256 of its Dockerfile. An image without the label,
or with another hash, was not built from the checkout's Dockerfile and is
rebuilt before the run (`NITE_SANDBOX_REBUILD=0` only warns). A failed rebuild
keeps the old image; a missing image that cannot be built stops the run.

## Judges

One local judge, RewardAnything-8B-v1 (`:9091`), scores every `judge_rubric`
and `checklist` criterion. `judge.frontier` can route named criteria to an API
model instead (see Frontier judges).

It runs with reasoning off: `run_nightly.sh` starts it with `--reasoning off
--reasoning-budget 0`, and each request sends `enable_thinking: false`
(`judge.chat_template_kwargs`). A reply is at most 256 tokens
(`judge.max_tokens`). A judgment that yields no score is a failure, never a
guess: it is counted by kind on its row (`details["failed_judgments"]`:
`overflow`, `truncated`, `unparsable`, `transport`, `empty`,
`checklist_length`, and `label` for a score taken by the regex fallback), every
report prints the count, and run health marks a run unhealthy above 2% of judge
calls (`health.max_failed_judgment_rate`). This is scoring epoch 7.

Judges score on a 1–5 scale, averaged over three samples per criterion
(`evaluation.judge_averaging`). Averaging is worth its cost because the target
is essentially deterministic at `temperature: 0` — the same task reproduces to
within 0.1% of its latency and to identical scores — so run-to-run variance is
the judge's, and repeating target runs would buy nothing.

Until 2026-08-30 the judge prompt instructed *"Most responses deserve a 3... You
MUST pick exactly 1, 3, or 5"*, and 1579 of 2149 historical scores duly landed on
3.0 with 4.0 appearing twice. Nothing in the code enforced that, so scores from
before that date carry a quantization the current prompt does not.

Calibration (2026-04-05, commit 61f3122, `judges/calibration/`): 10 hand-scored
examples, judged under the prompt of the time, which said "Most responses
deserve a 3" and "You MUST pick exactly 1, 3, or 5". No judge reached Cohen's
kappa > 0.6. The routing above came from the agentic items: on their six
`reasoning_quality` and `practical_output` scores (human 4, 5, 5, 5, 5, 5)
Flow-Judge gave 3, 3, 5, 5, 5, 5 and RewardAnything gave 3 every time. On that,
runs before scoring epoch 7 sent `reasoning_quality` and `practical_output` to
Flow-Judge (3.8B). **Flow-Judge is retired in epoch 7**, and RewardAnything now
judges those two criteria too. They were one task, `agentic_wine_medium_01` (16
of 435 judged rows on the 2026-12-19 night). Six scores under a prompt that
forced 1, 3 or 5 are thin evidence for the routing or against it, and the
calibration has not been rerun under today's prompt.

**What a judge reads.** Coding judges read the files the model wrote, plus its
closing text. Research, planning and agentic judges read the final answer, plus
any passage of 300 or more characters that the model wrote alongside an earlier
tool call. Each earlier passage is labelled with its turn, and the final answer
comes last under its own label. Until 2026-12-12 they read only the last
tool-free turn. On one qwen3.6 planning run that meant an 852-char closing
summary was scored and the 5572-char plan from turn 1 was not. The response
block is fitted to the room the judge leaves (6000 chars at most for the local
judge). The final answer is kept whole first, and any earlier passage that did
not fit is named at the top. Each turn's text is stored in `turn_texts`.
`task_results.final_response` still means the last tool-free answer. This was a
scoring-epoch change (epoch 3).

The judge runs on `JUDGE_LLAMA_SERVER_BIN` when it is set in `.env`, and on the
target's `LLAMA_SERVER_BIN` otherwise. Set it: rebuilding llama.cpp for a new
target model otherwise changes the judge's build too, and with it every score.
A copied binary is a pin only if its shared libraries are copied with it and
resolved from the copy; `readelf -d` shows where a binary looks for them.

**The judge sees 4,096 tokens, and that cuts answers.** The prompt has 9,600
characters (`judge.MAX_PROMPT_CHARS`) and each block at most 6,000. Replaying
the prompt assembly over the 2026-12-19 night's 372 rubric rows, and counting a
block as cut when it lost more than 100 characters: written code is cut on 37 of
48 coding rows and shown whole on 4, with a median of 0.32 of it reaching the
judge; the response is cut on 83 of 156 planning, 42 of 64 research and 6 of
104 agentic rows. The judge notices: in a re-score of that night with this
judge's settings, in which Flow-Judge still judged its 16 rows, 59 of the 372
rubric rows say the answer was truncated or cut off. One more cut is a
defect: `judge._fit_budget` appends a 42-character "[... truncated to fit judge
context ...]" marker without counting it, so once one block is trimmed the next
non-empty one runs 42 characters over and is trimmed too. At 4,096 that takes
up to 100 characters off the end of the task description on 44 coding, 66
planning, 33 research and 3 agentic rows. Fixing it moves judged rows, so it
needs an epoch of its own.

**4,096 is a choice, not a memory limit.** RewardAnything alone takes 6,724 MiB
at 4,096 and 8,464 MiB at 16,384, so the longer context fits the 3060. It was
measured on 2026-12-22 (pass 3): the judge at 16,384, with checks at start-up
(its context and slots, one fixed request, an oversize request that must
overflow, free memory, and the binary and libraries it loaded), and with
written code capped at 30,240 characters. It met six of its seven checks, written
before it ran. On the seventh, K4b, the Pearson correlation of score with code
size, over cells whose code was shown whole and passed at least 90% of the
hidden tests, was +0.421 against the base's −0.227, where the check asked for a
smaller magnitude than the base's. It is held out, and the judge stays at 4,096.

**Seeded, with the prompt cache off (scoring epoch 6).** `judge.seed: 1` sends
each judge request the seed `1 + sample × 3 + (attempt − 1)`, so the three
averaged samples draw from seeds 1, 4 and 7, and a retry from the next seed in
its block. `run_nightly.sh` starts the judge with `--no-cache-prompt`, so a
reply does not depend on the request before it. Two re-score passes of one night
under both settings matched on 353 of 353 judged rows. One gap: `run_nightly.sh`
reuses a judge it finds already healthy on its port, and nothing checks the flags
that judge was started with. Stop a hand-started judge before a nightly, or read
its `/proc/<pid>/cmdline`. `/props` probably does not show the flag (from the
server source; not checked at runtime).

## Output

Results live in `results/runs/`:

- `eval_results.db` — SQLite with all results, scores, tool calls
- `run-YYYYMMDD-HHMMSS.md` — Markdown comparison report

### Every run records what produced it

The same model name has meant different llama.cpp builds and re-downloaded
GGUFs, and a stored config could not show either. Each run now stores a
provenance record in `eval_runs.provenance`:

- the harness commit and branch, and whether tracked files were modified;
- per local model, the llama-swap command line, the server's `--version`,
  and the GGUF's size, mtime and fingerprint (sha256 over the size plus the
  first and last 1 MiB; it identifies a file, it does not verify one);
- the judge server's `--version`, the judge GGUFs, and what each running judge
  reports at `/props`;
- the local image ID of each coding sandbox image.

The report's header names the harness commit and scoring epoch, and a
Provenance section lists builds, files and images. Resuming a run warns about
anything that changed since it started. Collection is best effort and never
stops a run.

`SCORING_EPOCH` in `src/nite_eval/provenance.py` is bumped by any change that
makes new scores incomparable with old ones (scoring rules, rubrics, judge
prompts, a task rewritten in place). Each run stores its epoch, and
`scripts/check_determinism_gate.py` refuses repeats from different epochs and
warns when they span harness commits, server builds or GGUFs. Runs from before
this field have no epoch.

Epoch 4 turned llama-server's prompt cache off on every target model. The cache
is on by default and carried state from one task to the next, so a task's
answer depended on which tasks ran before it: a probe on 2026-12-14 found
qwen3.8 made 14 tool calls on `planning_finance_hard_01` alone and none after
two other planning tasks. Every entry in `config/llama_swap_config.example.yaml`
carries `--no-cache-prompt`, and the orchestrator refuses to start when a target
being run lacks it. The judges kept their cache until epoch 6. Before epoch 4,
scores are comparable task by task only between runs with the same task order.

Epoch 6 seeded the judges and turned their prompt cache off (see Judges), read
a judge score written as a bold `Score:` label with the digit on the next line,
and closed six more container leaks in coding, plus `PYTHONHASHSEED=0` on the
Python task (see Known limitations). Every
judged row's draw changes, so no epoch-5 score is comparable.

Epoch 7 is the current epoch. It changed the judge (reasoning off, 256-token
replies, every failed judgment counted, Flow-Judge retired; see Judges), and the
scorer and tasks: a non-answer fails instead of being judged, hidden suites
score from the runner's report against the tests the task declares, a task with
an unknown scoring method or a `tool_args_match` without `args_must_contain`
does not load, and `agentic_mcp_hard_01` leaves the composite. Prompts, suites
or fixtures changed on `coding_mcp_easy_01`, `coding_artemis_medium_01`,
`coding_mcp_hard_01` (its suite's helper names), `planning_wine_easy_01`,
`agentic_wine_medium_01` and `agentic_mcp_hard_01`. Every judged row's draw
changes, so no epoch-6 score is comparable. The judge's context did not change
(see Judges).

### Failed measurements are visible, not scored

A task that could not be measured is recorded as an error with score 0 rather
than being scored on whatever partial text the model happened to emit. The
harness distinguishes:

| `error` prefix | Meaning |
|---|---|
| `truncated:` | Generation hit `max_tokens` with real content. Raise the task's `max_tokens`. |
| `degenerate_repetition:` | The model looped on a short substring until cut off. Raising `max_tokens` only lengthens the loop. |
| `unparsed_tool_call:` | Tool-call JSON did not parse after one corrective retry. Raw payload attached. |
| `task_timeout:` | Task exceeded its `timeout_seconds` wall-clock budget. |
| `synthesis nudge failed` | The final-answer request errored, so there is no answer to score. |
| `non_answer:empty` | The conversation ended with no final text. |
| `non_answer:tool_call_fragment` | The final text still holds a `<tool_call>` or `<function=` opener: the last turn was a call that never parsed. |
| `non_answer:no_work` | A coding (sandbox) task ended with zero tool calls, so nothing was written or run. |

A non-answer is not judged, so it costs no judge calls. The "[No final answer
produced: …]" stand-in, written when every turn ended in a tool call, is not a
non-answer: a coding task in that shape still wrote code, and it is scored.
Every report lists the run's failures with their kind under "Failed Tasks".

Previously all four were silent: the fragment became the "final answer" and a
judge scored it. Query them with `SELECT error FROM task_results WHERE error IS
NOT NULL`.

### Unmeasurable criteria are excluded, not faked

A scoring criterion with no implementation is dropped from the weighted average
rather than scored 0 or 1. `task_results.unscored_weight` records the fraction
of a task's declared weight that was excluded, and reports carry an `Unscored`
column plus a "Partially Scored Dimensions" section.

This matters when reading a score: 0.86 over 35% of a task's criteria is a
narrower claim than 0.86 over all of them, not a better result. As of
`run-20260830-231628` all 15 tasks score at 0% unscored weight, coding included,
so every criterion is measured. A task added without a hidden suite will sit
below 100% without failing loudly — check the column before quoting a number.

### Speed is reported in tokens per second, not seconds per task

`task_results.total_latency_ms` measures how long a model took. That is not how
fast it generates, and the two come apart badly on a mixture-of-experts model: a
MoE activating a fraction of its weights and a dense model that simply says less
look identical in seconds-per-task and nothing alike in throughput.

`task_results.completion_tokens` and `prompt_tokens` record the server's `usage`
block summed over every generation a task made — retries and synthesis nudges
included, so they divide into the same wall clock the latency column measures.
Reports carry a "Latency and throughput" table with generated tok/s alongside
the timings.

The tok/s figure is generated tokens over wall-clock request time, so it
includes prompt processing and tool-result round trips. It is end-to-end
throughput for the task, not decode speed.

**This makes tok/s unusable for comparing decode speed between models**, and
the confounder is turn count. A model that loops — many turns, growing prompt —
spends most of its wall clock on prompt processing and scores badly here even
if it decodes faster per token. `qwopus3.8-27b-q4km` measured 37.4 tok/s
against `qwen3.8-27b`'s 38.4 while using 2.7x the prompt tokens, which says
nothing about which one decodes faster. llama.cpp reports per-request decode
timings; `conversation_runner` does not capture them. Until it does, treat this
column as task throughput only.

Both columns are nullable. A run recorded before they existed, or against a
server that reports no `usage`, shows `—` rather than 0 — a zero would read as a
measurement. Prompt tokens are kept because they make history compaction
measurable; the 1500-char tool-call summary is asserted to save context and has
never been measured saving any.

### Mock gaps record their arguments, because the count cannot explain itself

`task_results.unmatched_mock_calls` counts calls the task's fixtures could not
answer. Two different things produce that count and it cannot tell them apart:

| Cause | Example | Who is wrong |
|---|---|---|
| The fixture was too narrow | searching `Nvidia` against a matcher keyed on `NVDA` | the harness — the score is unfairly depressed |
| The model emitted a call nothing could match | an argument nested a level too deep inside `call_mcp_tool` | the model — the score is correct |

Both appeared in `run-20260901-043322`. Telling them apart automatically is not
possible, since a call that matches no mock looks identical either way, so
`task_results.unmatched_mock_samples` stores a bounded JSON sample of the actual
arguments (5 calls, 400 chars each, with the true total kept) and the report
prints them under "Recorded arguments" for a person to judge.

Read those before attributing a low score to either side. A run from before the
column says the arguments are unavailable rather than implying there were none.

### Grounding is flagged, not scored

A task can declare canaries: facts its fixture author invented, which exist
nowhere but the task file. A model cannot recall one, so citing one shows the
answer used what the tools returned. They come from the task's `grounding`
criterion when it is scored by `contains_check`, or from a top-level
`canaries:` list for a task that wants the flag without the criterion (both at
once is a load error).

The report's "Grounding" section shows, per task and model, cited/received: of
the canaries that arrived in tool results, how many the final answer repeats.
A canary in the answer that never arrived does not count. Bold `0/N` marks a
model that received canaries and cited none, which a tool-call count cannot
see. The flag is computed from stored tool results and responses, changes no
score, and works backwards over every run;
`scripts/grounding_flag_history.py` summarises it across the whole DB,
read-only.

### Malformed tool calls are repaired and counted

Some models emit structurally broken tool-call JSON. Where the defect is
characterized and safely repairable, the parser fixes it rather than discarding
the call, and records the count in `task_results.repaired_tool_calls`. Reports
include a per-model repair rate. A high rate is a model-quality signal — see
`CLAUDE.md` for the qwen3.8 case (34% of coding tool calls).

Three repairs exist for one-character defects in different positions:

| Model | Defect | Repair |
|---|---|---|
| qwen3.8-27b | drops the opening quote of the **key** after the name — `{"name": "write_file",\narguments":` | `_repair_dropped_key_quote` |
| ornith-1.5-35b-a3b | drops the opening quote of the name's **value** — `{"name": search_thoughts",` | `_repair_dropped_name_value_quote` |
| qwen4-35b-a3b | closes the JSON with one **`}` too many**, then adds XML closers — `…"}}}\n</parameter>\n</function>` | `_trim_surplus_closing_braces` |

The third trims only a trailing run of `}` and never more than the surplus, and
only on a payload that does not already parse. Added 2026-12-19 after
`planning_artemis_medium_01` failed on it (run-20261219-021009). Replayed over
every stored final response holding a `<tool_call>` (314 in the main database),
it changes none. Calls dropped beside a call that did parse were never stored,
though, so its effect on completed tasks cannot be measured backwards: it is a
scoring change, mainly for the two qwen4 builds, which make most of the repairs.

They run value-first: a dropped value quote leaves an unbalanced quote that
desynchronises the key repair's string tracking, which then rewrites
`"arguments"` to `""arguments"`.

### Native tool calling is per-model

`config/eval_config.yaml` accepts `native_tools: true` per model. With it, the
tool schemas go in the request and the server's structured `message.tool_calls`
are read back; the model's own chat template renders its tool instructions, so
the harness does not inject its own. Without it — the default — tool definitions
are pasted into the system prompt and the reply is parsed out of the text by
`hermes_parser`.

Only `ornith-1.5-35b-a3b` uses it, because that is the usage its model card
documents. Asked for tool calls in prose it emitted a different broken shape
nearly every turn: a dropped quote on the name value, `<function":` where
`{"function":` belongs, `<tool_call>` batches with one closing tag, payloads
opened in JSON and closed in XML, closing tags used as openers. Three rounds of
repairs took it from 8/15 to 12/15 tasks and still needed 52 repairs across 26
calls on one task. On the native path it needs **none** — repairs went to zero
across all 15 tasks — and `agentic_wine_medium_01` rose 0.56 to 0.75 because the
model finally receives the argument schema as a schema rather than as prose.

The flag is off for the other six deliberately. Switching a model changes what
it is asked to do, so its scores move and stop being comparable to earlier runs.

Sending the schemas is only half of it: the reply has to go back as an assistant
message carrying `tool_calls`, with each result as a `tool` message naming its
`tool_call_id`. Without that the model sees itself say nothing and tool results
arriving unprompted — `agentic_mcp_hard_01` made one call, stopped, and scored
0.40 against 0.93.
