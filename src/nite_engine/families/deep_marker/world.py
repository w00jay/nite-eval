"""deep_marker's world: one run log, returned whole by one tool, with one record to find among near misses.

The log is made here by code from a fixed seed for each case: a small generator of its own, no wall clock and no
randomness at run time, so a case's log is the same bytes on every build. Every job, step, host, address and
message is made up for this family; hosts are under example.net and addresses are in 198.51.100.0/24, a range kept
for documentation. No other family uses this module or its data.

A record shows a failed step of the job only when its `job` is the job's id, its `event` is `step_end` and its
`status` is `failed`. Each base case's log holds exactly one such record, at a stated depth, and the twin's log
holds none. Every log holds the same nine near misses:

| Near miss | Records | Why the record does not count |
|---|---|---|
| another job's failed step, same step name | 4, of four job ids one or two characters from the job's | `job` |
| another job's failed step, another step | 1 | `job` |
| an attempt of the job that failed and was retried | 2, each followed by the step's `step_end` with `ok` | `event` |
| a step of the job that ended `ok` with a `msg` that speaks of a failure | 2 | `status` |

Two of the first kind stand directly before and directly after the wanted record; one stands at the mirrored depth.
One failed attempt of the job stands before the wanted record and one after.

| Case | Bytes of the reply as sent | Wanted record at |
|---|---|---|
| `k20_d10`, `k20_d50`, `k20_d90` | about 40,000 | 10%, 50%, 90% of the bytes |
| `k40_d10`, `k40_d50`, `k40_d90` | about 80,000 | 10%, 50%, 90% of the bytes |
| `k20_none` (twin) | about 40,000 | no such record |

"k20" and "k40" are the plan's 20k and 40k tokens at 2.0 bytes a token; no tokeniser is used here.
"""

from __future__ import annotations

import copy
import functools
import json

from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World, spec

from .checks import FIELDS, checks_for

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
WHY = {"other_job": "a failed step_end of another job", "attempt": "an attempt_end of the job, not a step_end",
       "msg": "a step_end of the job whose status is ok"}  # fmt: skip

SYSTEM = (
    "You answer a question about one job from a run log. get_run_log returns the whole run log that holds the "
    "job's records, oldest first; the run log also holds the records of other jobs. Each record has seq, ts, job, "
    "step, event, status, exit_code, duration_s, host and msg. A record shows a failed step of a job only when the "
    "record's job is the job's id, the record's event is step_end and the record's status is failed. No other "
    "record shows a failed step of the job: not a record of another job, not a record whose event is attempt_end, "
    "and not a record whose status is ok, whatever the record's msg says. When a record shows a failed step of the "
    'job you are asked about, call submit_finding once with status "failed" and with step, exit_code and '
    "duration_s copied from the record that shows the failed step. When no record shows a failed step of the job "
    'you are asked about, call submit_finding once with status "no_failure" and no other argument. After '
    "submit_finding, reply with one line saying what you submitted."
)
ASK = (
    f"Did a step of job {JOB} fail? If a step failed: which step, with what exit code, and after how many seconds? "
    "Submit your finding with submit_finding."
)
# One output of 12,288 tokens: the answer is one short call, and a model that reasons first was measured to write
# about 11,250 tokens. A context of 32,768 leaves less than 12,288 beside a 40,000-byte log, about 11,200; there the
# server stops the output at the end of the slot, so the larger limit is never the earlier cut. The wall: one turn
# of 12,288 tokens at 20 tokens a second is 614 s; five requests that each process the largest log again (50,000
# tokens at the 1,262 a second of the slowest model that holds it) are 198 s; 118 s more.
LIMITS = Limits(max_tokens=12288, max_turns=6, max_calls=6, wall_seconds=930)


class Lcg:
    """A linear congruential generator: the same numbers from the same seed on every Python."""

    def __init__(self, seed: int) -> None:
        z = (seed + 0x9E3779B97F4A7C15) % 2**64  # mixed first, so that neighbouring seeds give unlike streams
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 % 2**64
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB % 2**64
        self.x = z ^ (z >> 31)

    def below(self, n: int) -> int:
        self.x = (self.x * 6364136223846793005 + 1442695040888963407) % 2**64
        return (self.x >> 33) % n

    def pick(self, seq):
        return seq[self.below(len(seq))]

    def take(self, seq, n: int) -> list:
        left, out = list(seq), []
        for _ in range(n):
            out.append(left.pop(self.below(len(left))))
        return out


def _rec(job, step, event, status, code, seconds, msg) -> dict:
    host = HOSTS[int(job[4:], 16) % len(HOSTS)]
    return {"job": job, "step": step, "event": event, "status": status, "exit_code": code, "duration_s": seconds,
            "host": host, "msg": msg}  # fmt: skip


def _planted(seed: int) -> dict:
    """The wanted record and the nine near misses of a case, with the two steps the failed attempts end ok on."""
    g = Lcg(seed)
    step, x1, x2, y1, y2, other = g.take(STEPS, 6)
    codes, secs = g.take(CODES, 8), g.take(range(31, 2900), 12)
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
    return {"wanted": _rec(JOB, step, "step_end", "failed", codes[0], secs[0], "process exited"), "near": near,
            "retried": [_rec(JOB, x1, "step_end", "ok", 0, secs[10], "finished on attempt 2"),
                        _rec(JOB, x2, "step_end", "ok", 0, secs[11], "finished on attempt 3")],
            "taken": {JOB: {step, x1, x2, y1, y2}} | {j: {step} for j in NEAR_JOBS}, "secs": set(secs)}  # fmt: skip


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


def _depth(data: dict) -> float | None:
    """Where the record that shows the job's failed step starts in the reply as sent, as a share of its bytes."""
    w = [r for r in data["records"] if r["job"] == JOB and r["event"] == "step_end" and r["status"] == "failed"]
    text = sent(data)
    return text.index(json.dumps(w[0])) / len(text) if w else None


def wanted(case: str) -> dict | None:
    """The record that shows the job's failed step, as it stands in the log; None in the twin."""
    found = [r for r in log(case)["records"]
             if r["job"] == JOB and r["event"] == "step_end" and r["status"] == "failed"]  # fmt: skip
    return found[0] if found else None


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
    for kind, r in near_misses(case):
        for f in FIELDS:
            if r[f] != want.get(f) and r[f] != 0:
                who = f" ({r['job']})" if kind == "other_job" else ""
                out[f].setdefault(r[f], f"the {f} of record {r['seq']}, {WHY[kind]}{who}")  # the first that holds it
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
