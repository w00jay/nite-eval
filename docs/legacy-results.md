# The legacy harness: results and their history

> Moved out of the README on 2026-12-31. The text is as it stood there; lines changed since are marked.

## Sample results

Each model's most recent complete 15-task run on the reference hardware,
llama.cpp `cd26896c1`. **This is a fleet snapshot, not a single head-to-head** —
the run each number comes from is given, and two of them predate the fixture
fixes (see below).

| Model | Research | Planning | Coding | Agentic | Composite | Tasks | s/task | Run |
|-------|---------:|---------:|-------:|--------:|----------:|------:|-------:|-----|
| **qwen3.8-27b** | 0.87 | 0.85 | 0.78 | 0.84 | **0.83** | 15/15 | 147.2 | `…193418` |
| **muse-glimmer-30b** | 0.82 | 0.81 | 0.77 | **0.86** | **0.81** | 15/15 | 103.6 | `…193418` |
| ornith-1.5-35b-a3b | 0.78 | 0.76 | 0.49 | 0.76 | **0.70** | 15/15 | 34.2 | `…175407` |
| qwen3.6-35b-a3b | 0.78 | 0.71 | 0.31 | 0.78 | **0.64** | 14/15 | 40.9 | `…235130` |
| bonsai2-27b-ptq1 | 0.89 | 0.60 | 0.44 | 0.81 | **0.69** | 13/15 | 190.0 | `…222526` |
| lfm2.5-2.6b | 0.80 | 0.71 | 0.22 | 0.72 | **0.61** | 14/15 | 28.5 | `…175407` |
| gemma4-26b-a4b | 0.66 | 0.70 | 0.17 | 0.81 | **0.58** | 13/15 | 42.4 | `…045418` |
| lfm2.5-8b-a1b | 0.74 | 0.73 | 0.14 | 0.58 | **0.55** | 15/15 | 13.4 | `…175407` |

Every row is now measured on current fixtures. gemma4 was re-run after the
fixture gaps were closed and landed on the same composite as before (0.58) — the
gaps were 6 unanswered calls across 45 tasks, and closing them moved nothing
beyond judge variance. Worth having measured rather than assumed.

> **This whole table is superseded by `run-20260908-012542`** — the first
> 9-model x 15-task sweep on one harness (7h32m, 129 completed / 6 failed, 0%
> unscored weight). The table above splices runs from different harness
> versions; that one does not. Its research, planning and agentic columns are
> the numbers to quote. Its ordering also differs: muse-glimmer 0.82 and
> qwen3.8 0.81 are a statistical tie at the top, and six of the eight adjacent
> pairs are inside the 0.05 noise floor.
>
> **Coding moved again on 2026-09-09** and is on the wrong side of a second
> boundary. Eight sources of container nondeterminism were closed; measured
> before/after on muse-glimmer, `coding_mcp_hard_01` went from a 0.369
> run-to-run score swing with deterministic criteria flipping, to 0.042 with
> everything stable. Coding therefore needs one more re-baseline, and the
> tables below understate how much its numbers can move between runs.
>
> **The confirming gate run has since settled** (`run-20260909-030053` and two
> repeats, checked 2026-09-11): 7 of 8 model/task pairs byte-identical, no
> completed/failed flips, no deterministic criterion moved, worst score spread
> 0.042 against a 0.09 bound. The one exception is Go permuting a table-driven
> test's subtests, which no substitution reaches. Coding's threshold has moved
> to 0.10 accordingly. Regenerating this section still needs a re-baselined
> coding run — see TODO.

> **The Coding column above is superseded.** Until 2026-09-06 the coding judge
> criteria were scored from the model's closing prose, never from the code it
> wrote — 30-60% of each coding task's weight. The harness now shows the judge
> the files written and states the absence when none were, and the dimension was
> re-run on that basis in `run-20260906-181136`. Every model scored lower.
> Read the table below instead of the Coding column above.
>
> | Model | Coding (old) | **Coding (re-baselined)** | Tasks |
> |---|---:|---:|---:|
> | qwen3.8-27b | 0.90 | **0.78** | 4/4 |
> | muse-glimmer-30b | 0.70 | **0.61** | 3/4 |
> | ornith-1.5-35b-a3b | 0.48 | **0.42** | 4/4 |
> | gemma4-26b-a4b | 0.17 | **0.16** | 2/4 |
> | qwen3.6-35b-a3b | 0.31 | **0.15** | 3/4 |
> | lfm2.5-2.6b | 0.23 | **0.12** | 3/4 |
> | lfm2.5-8b-a1b | 0.11 | **0.06** | 4/4 |
>
> The ordering at the top survives; the drops range from 0.01 to 0.17 and the
> two largest belong to the models that leaned hardest on prose. Full writeup:
> [docs/comparisons/judges-never-saw-code-2026-09-06.md](comparisons/judges-never-saw-code-2026-09-06.md).

**qwen3.6's row is on a changed config and is n=1.** As of 2026-09-05 it carries
`enable_thinking: false` instead of an inert `system_suffix: "/no_think"`, which
was never a trigger in its template — or in any template in this fleet. The
composite barely moved (0.63 -> 0.64, inside the noise floor), but *which* tasks
finish changed in both directions: `coding_artemis_medium_01` completed for the
first time in 7 attempts (0.00 -> 0.50) while `coding_wine_medium_01` regressed
0.86 -> 0.45, answering in one turn with 22 characters and no tool calls.
Earlier qwen3.6 runs are not comparable to this one. See
[docs/comparisons/qwen3.6-thinking-2026-09-05.md](comparisons/qwen3.6-thinking-2026-09-05.md).

### Reading this

**The top two are a tie.** 0.86 against 0.84 is inside
`scoring.min_detectable_difference`, and both numbers are now established rather
than provisional: qwen3.8 has four consecutive runs at 0.85-0.86, and
muse-glimmer has reproduced 0.84 twice at `reasoning_strength: medium` — 0.83 /
0.78 / 0.88 / 0.86 and 0.83 / 0.78 / 0.89 / 0.86, three dimensions identical to
two decimal places. muse-glimmer wins agentic outright (0.86 vs 0.84) and runs
faster.

**Coding is the discriminator.** 0.92 and 0.88 at the top, then a cliff to 0.49
and below. It also carries its own noise floor of 0.10 rather than the
composite's 0.05, because container output is only mostly reproducible; see
"Known limitations". These figures were recorded when that floor was 0.15.

**Nothing here separates places 3 through 7 cleanly.** ornith at 0.70 is clear
of the rest, but 0.63 / 0.61 / 0.58 / 0.55 spans less than judge variance plus
the coding floor.

**Speed does not follow size or score.** lfm2.5-8b-a1b is the fastest at 13.4s
and last on composite; qwen3.8 is the slowest of the leaders. lfm2.5-2.6b reaches
0.61 on **2642 MiB** of VRAM, beating three larger models retired the same week.

**Two models needed their reasoning default corrected before they were
measurable**, and both looked like weak models until it was:
qwen3.8 (`reasoning_effort` defaulting to `xhigh`) and muse-glimmer
(`reasoning_strength` defaulting to `high`). ornith needed its binary
`enable_thinking` turned off. See the two sections below.

Notes:

- Zero unanswered tool calls and one JSON repair across the 75 tasks of `…175407`. Four of five models there run on the native tool-call path, where the server parses the call rather than the harness recovering it from text.
- muse-glimmer needs `native_tools`, not by preference: its template emits `<atem:function_calls><atem:invoke name="F">`, which `hermes_parser` cannot read at all. On the prompt-text path it would score zero on every tool-using task.
- lfm2.5-8b-a1b loses to its smaller sibling on tool use alone — 35 calls against 83, with **zero on all four coding tasks and all three planning tasks**. It wrote 5.6KB of correct-looking Go into its prose answer instead of calling `write_file`. Planning tolerates that (0.73); coding does not (0.14).
- `coding_artemis_medium_01` has failed for seven of the nine models ever run against it. Only qwen3.8 and muse-glimmer complete it reliably.

### ornith-1.5: coding, and why thinking is off

ornith is the one model where the thinking switch was decided by measurement
rather than convention, and the two questions are entangled.

Its template's only reasoning control is `enable_thinking` — no `/no_think`
branch, no `reasoning_effort` middle setting, so the choice is binary. Measured
both ways over 15 tasks on the native tool-call path:

| dimension | thinking on | thinking off |
|---|---:|---:|
| research | 0.80 | 0.81 |
| planning | 0.80 | 0.79 |
| coding | 0.22 | **0.49** |
| agentic | 0.80 | 0.72 |
| composite | 0.65 | **0.70** |

Coding has since read 0.33, 0.39 and 0.47 across further runs of that same
thinking-off configuration, against the 0.49 above. Four samples spanning 0.16
is the reproducibility problem described under "Known limitations", and it is
why coding carried a 0.15 threshold rather than the composite's 0.05. That
spread was the container leaking into the conversation; with the leaks closed
the threshold is now 0.10, but these four samples predate the fix. The
thinking-on and thinking-off coding figures differ by more than that spread,
which is what makes the comparison usable; the individual numbers are not.

**With thinking on it does not finish.** Reasoning and the tool call compete for
one contiguous `max_tokens`, and reasoning wins: `coding_artemis_medium_01` spent
its entire 32768-token budget on turn 1 and emitted zero tool calls. Raising the
budget only bought more of it — 89k chars at 24576, 121k at 32768, same turn,
still no call.

**With thinking off it finishes and the code does not compile.** On
`coding_mcp_easy_01` a judge scored the code 0.83 while the hidden suite failed
to build on `undefined: Load`, a function the task's contract requires. It writes
fluent, well-structured code that misses the interface.

So thinking off is the better setting — 15/15 tasks against 12/15, and 3-5x
faster on several tasks — but it trades a truncation failure for a correctness
one rather than fixing coding. That the reasoning is doing real work is
measurable: `coding_mcp_easy_01` is the one coding task ornith completed with
thinking on, and it scored 0.89 there against 0.25 with thinking off.

Giving reasoning its own turn was tried and rejected. A turn cut off mid-thought
was continued rather than failing the task; ornith then reasoned to exhaustion
four times in a row — 120871, 124269 and 117697 chars — after being told
explicitly not to restate its reasoning. It does not have a clipped thought, it
has a non-converging one. The implementation and its tests are preserved on the
`worktree-ornith-reasoning-continuation` branch, unmerged.

Note also that this is **not** qwen3.8's finding. Thinking off cost qwen3.8
research 0.80 → 0.63, which is why it keeps `reasoning_effort: medium`. ornith's
research did not move. Neither result generalises to the other model.

### Muse-Glimmer: reasoning strength

Its template exposes a graded `reasoning_strength`, defaulting to `high`:

```jinja
{%- set rs = reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high' -%}
{{- 'Reasoning strength: ' + rs + '.' -}}
```

That default cost it three things in `run-20260901-175407`:

- `coding_artemis_medium_01` truncated on turn 4 after **22.6 minutes**, having made 3 tool calls
- `research_finance_hard_01` failed on the **synthesis nudge** — told to stop calling tools and write its answer, it produced **21049 characters** and ran out of budget
- it was the slowest model measured, **192.2s per task** against qwen3.8's 147.8

None of that is a capability limit. On the same run it scored **0.90 agentic**,
the best of any model on any dimension outside qwen3.8's coding, and 0.93 and
0.85 on two of the four coding tasks.

Measured on short prompts, the knob barely moves tool-calling behaviour — 114
and 87 characters of reasoning at every setting — and only affects the
reasoning-heavy case: 624 characters at `high`, 508 at `medium`, 192 at `low`.
That was not enough to pick a setting blind, which is why the first run used the
default and let the failures identify themselves.

Running the full suite at `medium` settled it:

| dimension | `high` | `medium` | delta |
|---|---:|---:|---:|
| research | 0.57 | **0.83** | +0.26 |
| planning | 0.80 | 0.78 | -0.02 |
| coding | 0.57 | **0.88** | +0.32 |
| agentic | 0.90 | 0.86 | -0.04 |
| **composite** | **0.71** | **0.84** | **+0.13** |
| tasks | 13/15 | **15/15** | |
| s/task | 279.9 | **107.2** | 2.6x faster |

A second run at `medium` reproduced it: 0.83 / 0.78 / **0.89** / 0.86 for a
composite of 0.84 again, with three dimensions identical to two decimal places
and coding within 0.01. Coding reproducing that tightly is worth noting on its
own, given the dimension carried a 0.15 noise floor then — this model appears far
less sensitive to the container non-determinism than ornith, whose coding spans
0.33 to 0.49 across four runs of one configuration.

The cost that was feared did not really arrive: agentic gave back 0.04 and
planning 0.02, both inside judge variance, against +0.32 on coding and +0.26 on
research. Research gained because the failure there was the *synthesis nudge*
truncating, not the research itself.

`coding_artemis_medium_01` is the clearest single case: **0.00 to 0.95**, and
22.6 minutes to 4.7. The turn and tool-call counts are identical at both
settings — 4 turns, 3 calls — so the model was doing the same work either way.
At `high` it simply could not fit its reasoning inside the budget. That is why
the remedy is to cut reasoning rather than raise `max_tokens`: more budget only
helps a model whose reasoning converges.

The same shape has now appeared three times across three different models, with
three different knobs: qwen3.8's `reasoning_effort` defaults to `xhigh` and had
to be set to `medium`; ornith's binary `enable_thinking` had to be turned off;
Muse-Glimmer's `reasoning_strength` defaults to `high`. **Check a new model's
template for its reasoning default before the first scored run** — the failure
looks like a weak model and is not one.

<details>
<summary>Prior full sweep: <code>run-20260901-043322</code> (7 models, before qwen3.5/strix were retired)</summary>

Same harness and scoring as the table above. Kept because it is the run that
retired qwen3.5-27b, qwen3.5-9b and qwen3.6-35b-a3b-strix — they finished in a
four-way tie with gemma4 that the run could not separate.

| Model | Research | Planning | Coding | Agentic | Composite | Tasks |
|-------|---------:|---------:|-------:|--------:|----------:|------:|
| **qwen3.8-27b** | 0.87 | 0.78 | 0.94 | 0.85 | **0.86** | 15/15 |
| ornith-1.5-35b-a3b | 0.80 | 0.79 | 0.47 | 0.76 | **0.70** | 15/15 |
| qwen3.6-35b-a3b | 0.75 | 0.76 | 0.28 | 0.75 | **0.63** | 13/15 |
| qwen3.5-9b | 0.77 | 0.73 | 0.15 | 0.71 | **0.59** | 12/15 |
| qwen3.6-35b-a3b-strix | 0.80 | 0.49 | 0.28 | 0.77 | **0.59** | 12/15 |
| gemma4-26b-a4b | 0.68 | 0.68 | 0.17 | 0.81 | **0.58** | 13/15 |
| qwen3.5-27b | 0.86 | 0.70 | 0.04 | 0.72 | **0.58** | 12/15 |

strix's 0.49 planning is one truncated task, not a quant difference: it scores
0.76 and 0.71 on the two planning tasks it completes, and matches UD-Q4_K_S
exactly on coding.

</details>

<details>
<summary>Superseded: <code>run-20260830-231628</code> (6 models, pre-2026-08-31 scoring)</summary>

**Not comparable to the table above.** Two changes on 2026-08-31 altered what
these numbers mean, for every model: a failed task now scores 0 in its dimension
rather than being excluded from the average, and coding `max_tokens` went from
24576 to 32768, and three fixture gaps that returned errors to well-formed tool
calls were closed. All seven models have since been re-run on the current
harness, so this is kept for provenance only — the table above supersedes it
entirely.

| Model | Research | Planning | Coding | Agentic | Composite | Tasks |
|-------|---------:|---------:|-------:|--------:|----------:|------:|
| **qwen3.8-27b** | 0.85 | 0.79 | 0.93 | 0.84 | **0.85** | 15/15 |
| qwen3.6-35b-a3b-strix (Q4_K_M) | 0.76 | 0.74 | 0.57 | 0.78 | 0.71 | 12/15 |
| qwen3.5-9b | 0.77 | 0.74 | 0.58 | 0.72 | 0.70 | 12/15 |
| qwen3.5-27b | 0.84 | 0.72 | 0.43 | 0.77 | 0.69 | 13/15 |
| qwen3.6-35b-a3b (UD-Q4_K_S) | 0.73 | 0.75 | 0.54 | 0.73 | 0.69 | 13/15 |
| gemma4-26b-a4b | 0.67 | 0.71 | 0.34 | 0.80 | 0.63 | 13/15 |

12 of 90 task runs failed: 11 truncations (10 coding, plus `planning_wine_easy_01`
for strix alone) and one unrepairable malformed tool call (gemma4 on
`coding_mcp_hard_01`). Because failed tasks were excluded from their dimension
average rather than scored 0, the dimension figures here flatter every model that
failed a task — which is the defect the 2026-08-31 change fixed.

</details>

<details>
<summary>Superseded baseline: <code>run-20260418-234519</code> (5 models, April harness)</summary>

**Do not cite these numbers.** Kept for provenance only. The harness was scoring
failures as answers: truncated generations were judged as complete, `automated`
criteria were hardcoded to `0.0`, `deterministic` criteria returned a free `1.0`,
checklists matched on single keywords, and the judge prompt capped scores at
1/3/5. Produced on llama.cpp build 8642 (`7c7d6ce5c`, 2026-04-03), which cannot
load `qwen3.8-27b`; sampler defaults, chat-template handling, and CUDA kernels
all changed before the current baseline.

| Model | Research | Planning | Coding | Agentic | Composite |
|-------|---------:|---------:|-------:|--------:|----------:|
| **qwen3.6-35b-a3b** (UD-Q4_K_S) | 0.82 | 0.90 | 0.28 | 0.78 | **0.70** |
| qwen3.6-35b-a3b-strix (Q4_K_M) | 0.77 | 0.77 | 0.21 | 0.77 | 0.63 |
| qwen3.5-27b | 0.75 | 0.69 | 0.21 | 0.82 | 0.62 |
| qwen3.5-9b | 0.75 | 0.69 | 0.28 | 0.74 | 0.62 |
| gemma4-26b-a4b | 0.68 | 0.69 | 0.28 | 0.67 | 0.58 |

Coding clustered at 0.15-0.42 for every model there. That was a harness defect,
not a rubric ceiling: `automated` criteria returned a hardcoded `0.0` at 40-70%
of each coding task's weight, and the mock `run_tests` reported success before
the model had written anything. Both are fixed.

</details>
