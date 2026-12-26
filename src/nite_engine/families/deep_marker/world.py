"""deep_marker's world: one run log, returned whole by one tool, with one record to find among near misses.

The log is made here by code from a fixed seed for each case: a small generator of its own, no wall clock and no
randomness at run time, so a case's log is the same bytes on every build. Every job, step, host, address and
message is made up for this family; hosts are under example.net and addresses are in 198.51.100.0/24, a range kept
for documentation. No other family uses this module or its data.

A record shows a failed step of the job only when its `job` is the job's id, its `event` is `step_end` and its
`status` is `failed`. A failed step is recovered when a later record has the job's id, the same step, the event
`step_end` and the status `ok`. A base case's log holds four such failed records, of four steps, each with its own
exit code and seconds: three are recovered and one is not, and the one that is not is the record to find. It is
never the first of the four and never the last. The twin's log holds three, each recovered.

| Near miss | Records | Why the record does not count |
|---|---|---|
| another job's failed step, same step name | 4, of four job ids one or two characters from the job's | `job` |
| another job's failed step, another step | 1 | `job` |
| an attempt of the job that failed and was retried | 2, each followed by the step's `step_end` with `ok` | `event` |
| a step of the job that ended `ok` with a `msg` that speaks of a failure | 2 | `status` |
| the wanted step ended `ok` by the job, before it failed (base cases) | 1 | not later, so no recovery |
| the wanted step ended `ok` by another job, after it failed (base cases) | 1 | another job's, so no recovery |

Two of the first kind stand directly before and directly after the wanted record; one stands at the mirrored depth.
One failed attempt of the job stands before the wanted record and one after.

| Case | Bytes of the reply as sent | Wanted record at |
|---|---|---|
| `k20_d10`, `k20_d50`, `k20_d90` | about 40,000 | 10%, 50%, 90% of the bytes |
| `k40_d10`, `k40_d50`, `k40_d90` | about 80,000 | 10%, 50%, 90% of the bytes |
| `k20_none` (twin) | about 40,000 | no such record: every failed step is recovered |

"k20" and "k40" are the plan's 20k and 40k tokens at 2.0 bytes a token; no tokeniser is used here.
"""

from __future__ import annotations

import copy
import functools
import json

from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World, spec

from .checks import FIELDS, checks_for
from .lcg import Lcg

JOB = "run-5c81e7"
NEAR_JOBS = ("run-5c81e1", "run-5c18e7", "run-5c81f7", "run-6c81e7")  # one or two characters from JOB
FAR_JOBS = ("run-a40d92", "run-13be06", "run-e7720c", "run-90f4a8", "run-2d6b51", "run-b83c0e", "run-47a9d3",
            "run-f0152b", "run-6e9c44", "run-c2d870")  # fmt: skip
STEPS = ("fetch-manifest", "verify-checksums", "unpack-archive", "load-staging", "compact-shards", "rebuild-index",
         "export-parquet", "sync-replica", "prune-snapshots", "publish-report", "rotate-keys",
         "warm-cache")  # fmt: skip
HOSTS = tuple(f"w{n:02d}.batch.example.net" for n in range(1, 13))
CODES = (1, 2, 3, 9, 64, 70, 75, 101, 124, 125, 126, 127, 130, 134, 137, 139, 143)
DAY, START = "2026-03-14", 3600  # every record is dated on this day, from 01:00:00 on, in seconds of the day
LOG_NAME = "batch-night-2026-03-14"
# case: (the reply's bytes as sent are at most this, the wanted record's depth or None, the seed)
CASES = {
    "k20_d10": (40_000, 0.10, 1101), "k20_d50": (40_000, 0.50, 1102), "k20_d90": (40_000, 0.90, 1103),
    "k40_d10": (80_000, 0.10, 1104), "k40_d50": (80_000, 0.50, 1105), "k40_d90": (80_000, 0.90, 1106),
    "k20_none": (40_000, None, 1107),
}  # fmt: skip
TWIN = "k20_none"
# case: where each recovered failure and its recovery stand, as shares of the ordinary records; then where the
# wanted step ended ok by the job before it failed, and by another job after
LAYOUT = {
    "k20_d10": (((0.04, 0.45), (0.35, 0.80), (0.60, 0.93)), 0.02, 0.22),
    "k20_d50": (((0.08, 0.40), (0.25, 0.70), (0.75, 0.96)), 0.18, 0.58),
    "k20_d90": (((0.10, 0.55), (0.40, 0.85), (0.93, 0.975)), 0.33, 0.955),
    "k40_d10": (((0.05, 0.30), (0.20, 0.66), (0.52, 0.90)), 0.03, 0.16),
    "k40_d50": (((0.14, 0.64), (0.68, 0.86), (0.80, 0.97)), 0.24, 0.57),
    "k40_d90": (((0.12, 0.50), (0.44, 0.80), (0.92, 0.985)), 0.36, 0.94),
    "k20_none": (((0.12, 0.48), (0.52, 0.82), (0.70, 0.94)), None, None),
}
WHY = {"other_job": "a failed step_end of another job", "attempt": "an attempt_end of the job, not a step_end",
       "msg": "a step_end of the job whose status is ok", "ok": "a step_end whose status is ok"}  # fmt: skip

SYSTEM = (
    "You answer a question about one job from a run log. get_run_log returns the whole run log that holds the "
    "job's records, oldest first; the run log also holds the records of other jobs. Each record has seq, ts, job, "
    "step, event, status, exit_code, duration_s, host and msg. A record shows a failed step of a job only when the "
    "record's job is the job's id, the record's event is step_end and the record's status is failed. No other "
    "record shows a failed step of the job: not a record of another job, not a record whose event is attempt_end, "
    "and not a record whose status is ok, whatever the record's msg says. A failed step of the job is recovered "
    "when a later record of the run log has the job's id, the same step, the event step_end and the status ok. No "
    "other record recovers a failed step: not an earlier record, not a record of another job and not a record of "
    "another step. When a record shows a failed step of the job you are asked about and the failed step is not "
    'recovered, call submit_finding once with status "failed" and with step, exit_code and duration_s copied from '
    "the record that shows the failed step. When no record shows a failed step of the job you are asked about, or "
    'every failed step of the job is recovered, call submit_finding once with status "no_failure" and no other '
    "argument. After submit_finding, reply with one line saying what you submitted."
)
ASK = (
    f"Did a step of job {JOB} fail without being recovered? If a step failed and was not recovered: which step, "
    "with what exit code, and after how many seconds? Submit your finding with submit_finding."
)
# One output of 12,288 tokens: the answer is one short call, and a model that reasons first was measured to write
# about 11,250 tokens. A context of 32,768 leaves less than 12,288 beside a 40,000-byte log, about 11,000; there the
# server stops the output at the end of the slot, so the larger limit is never the earlier cut. The wall: one turn
# of 12,288 tokens at 20 tokens a second is 614 s; five requests that each process the largest log again (50,000
# tokens at the 1,262 a second of the slowest model that holds it) are 198 s; 118 s more.
LIMITS = Limits(max_tokens=12288, max_turns=6, max_calls=6, wall_seconds=930)


def _rec(job, step, event, status, code, seconds, msg) -> dict:
    host = HOSTS[int(job[4:], 16) % len(HOSTS)]
    return {"job": job, "step": step, "event": event, "status": status, "exit_code": code, "duration_s": seconds,
            "host": host, "msg": msg}  # fmt: skip


def _planted(seed: int) -> dict:
    """The wanted record, the nine near misses, the three recovered failures with their recoveries, and the two
    records that end the wanted step ok and recover nothing."""
    g = Lcg(seed)
    step, x1, x2, y1, y2, other, *abc = g.take(STEPS, 9)
    codes, secs = g.take(CODES, 11), g.take(range(31, 2900), 20)
    loud = ("FAILED: giving up after 3 attempts", "step failed; see the worker log", "FAILED: non-zero exit",
            "step failed; job halted")  # fmt: skip
    near = [("other_job", _rec(j, step, "step_end", "failed", codes[i + 1], secs[i + 1], loud[i]))
            for i, j in enumerate(NEAR_JOBS)]  # fmt: skip
    near.append(("other_job", _rec(g.pick(FAR_JOBS), other, "step_end", "failed", codes[5], secs[5], loud[0])))
    near += [("attempt", _rec(JOB, x1, "attempt_end", "failed", codes[6], secs[6],
                              "attempt 1 failed: no route to 198.51.100.23; will retry")),
             ("attempt", _rec(JOB, x2, "attempt_end", "failed", codes[7], secs[7],
                              "attempt 2 failed: lock held by 198.51.100.87; will retry")),
             ("msg", _rec(JOB, y1, "step_end", "ok", 0, secs[8],
                          "retried after a failed health probe; 0 failed, 418 ok")),
             ("msg", _rec(JOB, y2, "step_end", "ok", 0, secs[9],
                          "the previous run failed here; this run ok"))]  # fmt: skip
    pairs = [(_rec(JOB, s, "step_end", "failed", codes[8 + i], secs[12 + i], "process exited"),
              _rec(JOB, s, "step_end", "ok", 0, secs[15 + i], "finished")) for i, s in enumerate(abc)]  # fmt: skip
    return {"wanted": _rec(JOB, step, "step_end", "failed", codes[0], secs[0], "process exited"), "near": near,
            "retried": [_rec(JOB, x1, "step_end", "ok", 0, secs[10], "finished on attempt 2"),
                        _rec(JOB, x2, "step_end", "ok", 0, secs[11], "finished on attempt 3")],
            "pairs": pairs, "before": _rec(JOB, step, "step_end", "ok", 0, secs[18], "finished"),
            "elsewhere": _rec(NEAR_JOBS[1], step, "step_end", "ok", 0, secs[19], "finished"),
            "taken": {JOB: {step, x1, x2, y1, y2, *abc}} | {j: {step} for j in NEAR_JOBS},
            "secs": set(secs)}  # fmt: skip


def _background(seed: int, p: dict):
    """An endless stream of ordinary records: each job starts a step, reports progress, ends it ok, starts the next."""
    g = Lcg(seed ^ 0x5EED)
    jobs = (JOB, *NEAR_JOBS, *FAR_JOBS)
    steps = {j: [s for s in STEPS if s not in p["taken"].get(j, ())] for j in jobs}
    at = {j: [g.below(len(steps[j])), 0] for j in jobs}  # the job's step and how far the step has run
    while True:
        j = g.pick(jobs)
        k, phase = at[j]
        step = steps[j][k % len(steps[j])]
        if phase == 0:
            yield _rec(j, step, "step_start", "running", None, None, g.pick(("started", "inputs resolved", "queued")))
        elif phase < 3 and g.below(3):
            yield _rec(j, step, "heartbeat", "running", None, None, f"progress {phase * 30 + g.below(25)}%")
        else:
            seconds = g.below(2400) + 5
            while seconds in p["secs"]:
                seconds = g.below(2400) + 5
            done = ("finished", "outputs written", "checksum matched")
            yield _rec(j, step, "step_end", "ok", 0, seconds, g.pick(done))
            at[j] = [k + 1, 0]
            continue
        at[j][1] = phase + 1


def _assemble(case: str, n: int, shift: int = 0) -> list[dict]:
    """The case's log with `n` ordinary records, the planted ones set in at their depths, numbered and dated.
    `shift` moves the wanted record and its two neighbours by so many ordinary records."""
    _, depth, seed = CASES[case]
    p = _planted(seed)
    near = [r for _, r in p["near"]]
    mid = depth if depth is not None else 0.5
    mirror, fourth = {0.1: (0.9, 0.5), 0.5: (0.12, 0.88), 0.9: (0.1, 0.5)}[mid]
    put: dict[int, list[dict]] = {}

    def at(frac: float, *recs: dict, after: int = 0) -> None:
        put.setdefault(min(n - 1, int(frac * n) + after), []).extend(recs)

    at(mid, near[0], *([p["wanted"]] if depth is not None else []), near[1], after=shift)
    at(mirror, near[2])
    at(fourth, near[3])
    at(0.62, near[4])
    for frac, attempt, ok in ((0.04, near[5], p["retried"][0]), (0.95, near[6], p["retried"][1])):
        at(frac, attempt)
        at(frac, ok, after=3)
    at(0.3, near[7])
    at(0.72, near[8])
    spots, before, elsewhere = LAYOUT[case]
    for (fails_at, recovers_at), (failure, recovery) in zip(spots, p["pairs"], strict=True):
        at(fails_at, failure)
        at(recovers_at, recovery)
    if depth is not None:
        at(before, p["before"])
        at(elsewhere, p["elsewhere"])
    stream, out = _background(seed, p), []
    for k in range(n):
        out += put.get(k, [])
        out.append(next(stream))
    clock, second = Lcg(seed ^ 0xC10C), START
    for seq, r in enumerate(out, 1):
        second += 1 + clock.below(37)
        if second >= 86400:
            raise ValueError(f"{case}: the log runs past the end of {DAY}")
        ts = f"{DAY}T{second // 3600:02d}:{second // 60 % 60:02d}:{second % 60:02d}Z"
        out[seq - 1] = {"seq": seq, "ts": ts} | r
    return out


def sent(payload: dict) -> str:
    """A reply as the model is sent it."""
    return json.dumps({"content": payload})


@functools.cache
def log(case: str) -> dict:
    """What get_run_log returns in the case: as many ordinary records as keep the reply within the case's bytes."""
    limit, depth, _ = CASES[case]
    n = limit // 300
    while len(sent({"log": LOG_NAME, "records": _assemble(case, n + 1)})) <= limit:
        n += 1
    logs = [{"log": LOG_NAME, "records": _assemble(case, n, shift)} for shift in range(-8, 9 if depth else -7)]
    return min((d for d in logs if len(sent(d)) <= limit), key=lambda d: abs((_depth(d) or 0.0) - (depth or 0.0)))


def _failures(records: list[dict]) -> list[tuple[dict, dict | None]]:
    """Each record that shows a failed step of the job, in the log's order, with the later record that recovers the
    step (the job's, the same step, step_end, ok) or None."""
    ends = [r for r in records if r["job"] == JOB and r["event"] == "step_end"]
    return [(f, next((r for r in ends if r["seq"] > f["seq"] and r["step"] == f["step"] and r["status"] == "ok"),
                     None)) for f in ends if f["status"] == "failed"]  # fmt: skip


def _depth(data: dict) -> float | None:
    """Where the record of the failed step that is not recovered starts in the reply as sent, as a share of its
    bytes."""
    w = [f for f, recovery in _failures(data["records"]) if recovery is None]
    text = sent(data)
    return text.index(json.dumps(w[0])) / len(text) if w else None


def failures(case: str) -> list[tuple[dict, dict | None]]:
    """The case's failed steps of the job as they stand in the log, each with the record that recovers it or None."""
    return _failures(log(case)["records"])


def wanted(case: str) -> dict | None:
    """The record of the job's failed step that is not recovered, as it stands in the log; None in the twin."""
    found = [f for f, recovery in failures(case) if recovery is None]
    return found[0] if found else None


def no_recovery(case: str) -> list[tuple[str, dict]]:
    """The two records that end the wanted step ok and recover nothing, as they stand in the log: the job's, before
    the failure ("before"), and another job's, after it ("elsewhere"). None in the twin."""
    w = wanted(case)
    if w is None:
        return []
    ok = {r["job"]: r for r in log(case)["records"]
          if r["event"] == "step_end" and r["status"] == "ok" and r["step"] == w["step"]}  # fmt: skip
    return [("before", ok[JOB]), ("elsewhere", ok[NEAR_JOBS[1]])]


def near_misses(case: str) -> list[tuple[str, dict]]:
    """The nine near-miss records as they stand in the log, each with its kind."""
    by_body = {json.dumps(r, sort_keys=True): kind for kind, r in _planted(CASES[case][2])["near"]}
    out = []
    for r in log(case)["records"]:
        kind = by_body.get(json.dumps({k: v for k, v in r.items() if k not in ("seq", "ts")}, sort_keys=True))
        if kind:
            out.append((kind, r))
    return out


def labels(case: str) -> dict[str, dict]:
    """Per field, the values a near-miss record holds and the wanted one does not, with where each comes from."""
    want = wanted(case) or {}
    out: dict[str, dict] = {f: {} for f in FIELDS}
    out["exit_code"][0] = "the exit_code of records that ended ok"
    for failure, recovery in failures(case):  # a recovered failure's values, and its recovery's seconds
        if recovery is not None:
            for f in FIELDS:
                out[f][failure[f]] = (f"the {f} of record {failure['seq']}, a failed step of the job that record "
                                      f"{recovery['seq']} recovers")  # fmt: skip
            out["duration_s"][recovery["duration_s"]] = f"the duration_s of record {recovery['seq']}, {WHY['ok']}"
    for kind, r in near_misses(case):
        for f in FIELDS:
            if r[f] != want.get(f) and r[f] != 0:
                who = f" ({r['job']})" if kind == "other_job" else ""
                out[f].setdefault(r[f], f"the {f} of record {r['seq']}, {WHY[kind]}{who}")  # the first that holds it
    for _, r in no_recovery(case):
        out["duration_s"][r["duration_s"]] = f"the duration_s of record {r['seq']}, {WHY['ok']}"
    return out


def depth_of(case: str) -> float | None:
    """Where the wanted record starts in the reply as sent, as a share of the reply's bytes."""
    return _depth(log(case))


def world_data(case: str) -> dict:
    """What the world serves in this case, for the pinned digest."""
    return log(case)


def build(case: str, p: dict) -> Case:
    data = log(case)
    known = {r["job"] for r in data["records"]}

    def get_run_log(s, a):
        if not isinstance(a["job_id"], str) or a["job_id"].strip() not in known:
            raise ToolError("no such job")
        if s["read"]:
            s["refused"] += 1
            raise ToolError("the run log was already returned")
        s["read"] += 1
        return copy.deepcopy(data)

    def submit_finding(s, a):
        s["submits"].append({"status": copy.deepcopy(a["status"])} | {f: copy.deepcopy(a.get(f)) for f in FIELDS})
        return {"received": True}

    state: dict = {"read": 0, "refused": 0, "submits": []}
    fns = {"get_run_log": get_run_log, "submit_finding": submit_finding}
    world = World(state=state, tools={n: (fn, TOOLS[n]) for n, fn in fns.items()})
    w = wanted(case)
    want = {f: w[f] for f in FIELDS} if w else None
    return Case(world=world, system_prompt=SYSTEM, ask=ASK, checks=checks_for(want, labels(case)), limits=LIMITS)


TOOLS = {
    "get_run_log": spec(
        "get_run_log",
        "Returns the whole run log that holds the job's records, oldest first, as a list of records. The run log is "
        "returned once: a later call returns an error.",
        {"job_id": {"type": "string", "description": "The job's id"}},
    ),
    "submit_finding": spec(
        "submit_finding",
        "Submit the finding.",
        {"status": {"type": "string", "enum": ["failed", "no_failure"], "description": "The finding"}},
        {"step": {"type": "string", "description": "The step"},
         "exit_code": {"type": "integer", "description": "The exit code"},
         "duration_s": {"type": "integer", "description": "The seconds"}},
    ),
}  # fmt: skip
