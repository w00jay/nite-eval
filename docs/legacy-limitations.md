# The legacy harness: known limitations and the k8s path

> Moved out of the README on 2026-12-31. The text is as it stood there; lines changed since are marked.

## Known limitations

Deliberate trade-offs, not bugs. Each is a thing a number from this harness does
not tell you.

**Coding tasks state an API contract.** A hidden test suite has to compile
against something, so each coding prompt specifies module, package, types and
signatures. That removes API-design freedom: a model is measured on implementing
a stated interface, not on choosing a good one. Standard for benchmarks of this
shape, but it makes the coding dimension easier than the prose of the task alone
suggests.

**Conversation history is edited.** Tool calls over 1500 characters are replaced
in history by a note saying what was called. Without it, a task writing sixteen
files exhausts the context — each file body otherwise appears twice, as the turn
that emitted it and again as history. The consequence is that a model wanting to
re-read its own earlier output must call `read_file`; it cannot scroll back. That
is closer to how agent harnesses actually behave, but it is a behavioural
difference between this harness and a plain chat loop.

**Nothing before 2026-08-30 is comparable.** The harness scored failures as
answers: truncated generations judged as complete, `automated` criteria hardcoded
to `0.0`, `deterministic` criteria returning a free `1.0`, checklists matching on
single keywords, a judge prompt capped at 1/3/5. Old runs remain in the database
for provenance. They are not a baseline.

**Coding is reproducible now, with two documented exceptions.** Coding tasks
run in a real container and the container's output enters the conversation, so
any per-container variation makes two runs at `temperature: 0` diverge from the
next turn and write different code. That used to be the norm: ornith-1.5 emitted
65986, 66666 and 65604 bytes of tool-call arguments across three runs of one
task, and where the code it happened to write hit a real bug both automated
criteria scored 0 instead of 1.00 and 0.93, moving that task 0.62 to 0.00.

Thirteen volatile surfaces have since been closed — `ls` and `find` dates, ASLR
heap addresses, `go test` and `deno test` elapsed times, pytest summaries, Go
`log` wall clocks and the container hostname, with ANSI escapes stripped first
because deno colourizes even with no TTY; then ephemeral loopback ports, Go heap
pointers, Go `t.TempDir()` names and `/proc`'s link count, plus
`PYTHONHASHSEED=0` on the Python task, all found on the December caching-off
nightlies; then sub-millisecond ISO timestamps (slog's JSON handler) and Deno's
SQLite cache side files, found by the three-run proof of the previous batch.
The epoch-6 pre-merge pair confirmed the last two for the four models it ran
(`run-20261221-004753` / `-054526`): 14 of 16 coding traces byte-identical, and
both splits a `latency_ms` value the model's own code logged. `scripts/check_determinism_gate.py`
measures whether that held. On the confirming run (`run-20260909-030053` and two
repeats) 7 of 8 model/task pairs produced byte-identical call traces, no task
flipped completed/failed, no deterministic criterion moved, and the worst
weighted-score spread was 0.042 against a 0.09 bound. So
`scoring.dimension_min_detectable_difference` now sets coding's threshold to
0.10 rather than 0.15, and reports print it.

Two surfaces remain and no substitution reaches either. Go randomizes map
iteration per process, so a table-driven test backed by a map permutes whole
blocks of output; the gate labels that `[line-permutation only]` rather than
calling it a leak, and its note names Python hash order as the other known
cause. And a duration the model's own generated code prints (`latency_ms`) is
outside the harness's control, as is a timestamp it formats coarser than
four fractional digits. The gate traces a split back to the earliest tool
result that differs, which can be turns before the split, and labels it
`[latency_ms only]` when that first difference is inside a `latency_ms` value.
Both labels annotate: the pair still counts as a G1 failure. Coding stays above the composite's 0.05 for a
separate reason regardless: the judge floor alone is 0.0875.

**One sample per task.** 15 tasks, each run once, judge scores averaged over
three. Composite gaps under 0.05 are inside judge variance; reports say so per
run. On mock-backed tasks the target is essentially deterministic at
`temperature: 0`, so repeat runs of the model buy nothing there. That was false
for coding until 2026-09-09, when the container leaks were closed; it now holds
there too, bar the two exceptions noted above. More tasks or more judge samples
are what would sharpen this.

**Per-task token budgets bound the coding scores.** Coding tasks cap generation
at `max_tokens: 32768` as of 2026-08-31, raised from 24576 (planning is at
`12288`). In `run-20260830-231628` five of
six models hit `finish_reason=length` on at least one coding task and scored
`0.00` there, which is most of the spread in that dimension. A low coding score
means "did not finish inside the budget" at least as often as it means "wrote bad
code", and raising the budget changes the numbers. Check the failure reasons
before attributing a coding gap to model quality.

**Open items in epoch 7.** Hidden suites are not defended against model code
written to forge the test report (see "Coding tasks run for real"). qwen4-35b-a3b-iq3s's stored
pytest output on `coding_artemis_medium_01` has no count line on any night from
2026-12-13 to 12-19, and why is not known; the report-based scorer does not read
that line. And a re-score does not apply the non-answer rule, so it does not
predict which cells a live run fails.

`coding_mcp_easy_01`'s hidden suite had a helper, `writeTemp`, with no `hidden`
prefix, so a model helper of that name would have stopped the suite compiling.
It is `hiddenWriteTemp` since 2026-12-30. No stored run wrote a non-test file
defining `writeTemp`, so no stored score would have differed and the epoch did
not move. *(Changed 2026-12-31.)* The renamed suite compiled and passed 8 of 8
on a stored answer, in a container, on 2026-12-30.

**The k8s path is unmaintained.** The manifests are an April 2026 snapshot that
was never deployed (the host's k3s was disabled with no workloads on it). They
predate the current model list, token budgets, chat-template settings and
sandbox images, so a run from them would not be comparable with the bare-metal
nightly. The scheduled path is `scripts/nightly_scheduled.sh` on a systemd timer.

## K8s deployment (unmaintained)

> **Unmaintained.** Kept for reference only. These manifests were never
> deployed and have drifted from the harness; see Known limitations. The
> supported unattended path is `scripts/nightly_scheduled.sh` (see
> "Overnight (unattended)").

For unattended operation on a single-node k3s homelab, the same pipeline runs as a CronJob. Three container images (`nite-eval-orchestrator`, `nite-eval-judge`, `nite-eval-target`) plus manifests in [`k8s/base/`](../k8s/base/) reproduce the bare-metal layout: judges as long-running Deployments on the P40, target llama-swap as a Deployment on the 3090, orchestrator as a nightly Job. SQLite checkpoints persist on a PVC so a mid-run pod kill resumes cleanly.

See [`k8s/README.md`](../k8s/README.md) for build, push, GPU-UUID config, apply, and ops procedures.

The bare-metal `scripts/run_nightly.sh` flow above is the supported path.
