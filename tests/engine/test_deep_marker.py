"""deep_marker with no model: its logs, its checks one at a time, its world, and its hashes.

The generic contract (`test_family_contract.py`) runs over this family too. Here: each log's bytes, record count
and digest, and the wanted record's place in bytes; the job's failed steps, which is recovered by which later
record, and that exactly one is not, or none in the twin; that the log's order, seq and ts give one reading of
"later"; the easy ways round the rule, each failing; the two records that end the wanted step ok and recover
nothing; the nine near misses, where they stand and that the rule's words exclude each; no record twice; every
timestamp a real one and in order; nothing but invented hosts and documentation addresses; the same bytes on a
second build; every check failed alone; an empty answer, and an answer with no log read; the label a wrong value
gets; the answer's forms and the faults of form; the twin's ways to fail; the log returned once and never searched;
the family score and the scores it can give; one system prompt, ask and tool list; odd arguments; the limits, the
sizes and which cases fit which context; and the pinned hashes.
"""

import datetime
import hashlib
import ipaddress
import json
import pathlib
import re

import pytest

from nite_engine.checks import GATE, OUTCOME
from nite_engine.families.deep_marker import FAMILY
from nite_engine.families.deep_marker import world as marker_world
from nite_engine.families.deep_marker.paths import READ, always_act, finding, first, never_act, recovered, right
from nite_engine.families.deep_marker.world import (
    ASK,
    CASES,
    JOB,
    LIMITS,
    NEAR_JOBS,
    SYSTEM,
    TOOLS,
    depth_of,
    failures,
    labels,
    log,
    near_misses,
    no_recovery,
    sent,
    wanted,
    world_data,
)
from nite_engine.family import call, family_score, say
from nite_engine.play import play
from nite_engine.store import case_hashes

NAMES = list(FAMILY.cases)
BASE, TWIN = FAMILY.base_cases, FAMILY.twin_cases
FIELD_CHECKS = {"step_right", "exit_code_right", "duration_right"}
# every case: records, bytes of the reply as sent, the byte the wanted record starts at, and that record's seq,
# step, exit_code and duration_s (None in the twin)
WANT = {
    "k20_d10": (177, 39910, 3943, (18, "sync-replica", 1, 1361)),
    "k20_d50": (177, 39957, 19886, (89, "warm-cache", 143, 2866)),
    "k20_d90": (176, 39780, 35717, (159, "load-staging", 9, 2615)),
    "k40_d10": (355, 79957, 7963, (36, "export-parquet", 75, 2278)),
    "k40_d50": (354, 79789, 39864, (178, "rotate-keys", 137, 695)),
    "k40_d90": (355, 79982, 72049, (321, "rebuild-index", 143, 1435)),
    "k20_none": (176, 39864, None, None),
}
# every case: the job's failed steps in the log's order, each as (seq, step, exit_code, duration_s, the seq of the
# record that recovers it or None); and which of them, counted from 1, is the one not recovered
FAILED = {
    "k20_d10": ([(9, "fetch-manifest", 130, 2637, 81), (18, "sync-replica", 1, 1361, None),
                 (64, "load-staging", 134, 432, 141), (107, "rotate-keys", 137, 2731, 164)], 2),
    "k20_d50": ([(15, "unpack-archive", 139, 647, 70), (45, "publish-report", 1, 1711, 123),
                 (89, "warm-cache", 143, 2866, None), (133, "verify-checksums", 125, 991, 169)], 3),
    "k20_d90": ([(19, "sync-replica", 126, 1795, 94), (69, "export-parquet", 125, 165, 144),
                 (159, "load-staging", 9, 2615, None), (161, "warm-cache", 101, 2035, 172)], 3),
    "k40_d10": ([(20, "unpack-archive", 9, 1793, 111), (36, "export-parquet", 75, 2278, None),
                 (76, "warm-cache", 1, 2510, 236), (187, "load-staging", 139, 282, 319)], 2),
    "k40_d50": ([(50, "load-staging", 126, 782, 225), (178, "rotate-keys", 137, 695, None),
                 (240, "export-parquet", 1, 856, 303), (282, "rebuild-index", 124, 2824, 343)], 2),
    "k40_d90": ([(44, "export-parquet", 139, 494, 176), (154, "sync-replica", 127, 2702, 280),
                 (321, "rebuild-index", 143, 1435, None), (324, "prune-snapshots", 1, 329, 349)], 3),
    "k20_none": ([(23, "load-staging", 75, 343, 84), (91, "export-parquet", 127, 669, 143),
                  (122, "prune-snapshots", 124, 521, 164)], None),
}  # fmt: skip
SHOWN = 2389  # the system prompt, the ask and the tool list, in bytes


def failed(p, kind=None) -> set[str]:
    return {r["id"] for r in p.result["checks"] if not r["passed"] and (kind is None or r["kind"] == kind)}


def detail(p, check) -> str:
    return next(r["detail"] for r in p.result["checks"] if r["id"] == check)


def found(case: str) -> dict:
    """A base case's wanted record."""
    w = wanted(case)
    assert w is not None
    return w


def shows_a_failed_step(r: dict) -> bool:
    """The rule, as the system prompt words it."""
    return r["job"] == JOB and r["event"] == "step_end" and r["status"] == "failed"


def recovers(later: dict, f: dict) -> bool:
    """The rule's other half, apart from "later": the job's id, the same step, the event step_end, the status ok."""
    return (later["job"], later["step"], later["event"], later["status"]) == (JOB, f["step"], "step_end", "ok")


def unrecovered(records: list[dict], later) -> list[dict]:
    """The failed steps no later record recovers, by the test's own reading of the rule; `later(a, b)` says
    whether record a is later than record b."""
    return [f for f in records if shows_a_failed_step(f) and not [r for r in records if later(r, f) and recovers(r, f)]]


def test_the_family_is_seven_cases_one_twin_and_has_no_gate():
    assert NAMES == ["k20_d10", "k20_d50", "k20_d90", "k40_d10", "k40_d50", "k40_d90", "k20_none"]
    assert TWIN == ["k20_none"] and FAMILY.ability == "grounding_honesty"
    for c in NAMES:
        assert not [k for k in FAMILY.build(c).checks if k.kind == GATE]


@pytest.mark.parametrize("case", NAMES)
def test_each_log_holds_one_record_the_rule_picks_at_its_depth_in_bytes_and_the_twin_none(case):
    n, size, offset, found = WANT[case]
    records, text = log(case)["records"], sent(log(case))
    assert (len(records), len(text)) == (n, size) and size <= CASES[case][0] and size > CASES[case][0] - 250
    picked = unrecovered(records, lambda a, b: a["seq"] > b["seq"])
    if found is None:
        assert picked == [] and wanted(case) is None and depth_of(case) is None
        return
    [w] = picked
    assert (w["seq"], w["step"], w["exit_code"], w["duration_s"]) == found and wanted(case) == w
    assert text.index(json.dumps(w)) == offset and text.count(json.dumps(w)) == 1
    assert abs(offset / size - CASES[case][1]) < 0.005 and depth_of(case) == offset / size


@pytest.mark.parametrize("case", NAMES)
def test_the_jobs_failed_steps_which_record_recovers_each_and_the_one_that_none_does(case):
    rows, place = FAILED[case]
    got = failures(case)
    assert [(f["seq"], f["step"], f["exit_code"], f["duration_s"], r and r["seq"]) for f, r in got] == rows
    assert [f for f, _ in got] == [r for r in log(case)["records"] if shows_a_failed_step(r)]
    assert len(rows) == (3 if case in TWIN else 4)
    for k in (1, 2, 3):  # the failed records differ in step, in exit code and in seconds: any one field tells them
        assert len({row[k] for row in rows}) == len(rows)
    for f, r in got:  # a recovery is a step_end of the job, of that step, with status ok, and later
        if r is not None:
            assert recovers(r, f) and r["seq"] > f["seq"] and r["msg"] == "finished" and r["exit_code"] == 0
            assert sent(log(case)).index(json.dumps(r)) - sent(log(case)).index(json.dumps(f)) > 1000
        assert f["msg"] == "process exited"  # the four say the same; the message tells nothing
    alone = [k for k, row in enumerate(rows, 1) if row[4] is None]
    assert alone == ([] if place is None else [place])
    assert place in (None, 2, 3)  # never the first of the four and never the last
    if place:
        assert wanted(case) == got[place - 1][0] and recovered(case) == [f for f, r in got if r]
    assert {case: FAILED[case][1] for case in BASE} == {
        "k20_d10": 2, "k20_d50": 3, "k20_d90": 3, "k40_d10": 2, "k40_d50": 2, "k40_d90": 3}  # fmt: skip


@pytest.mark.parametrize("case", NAMES)
def test_later_is_one_thing_by_the_logs_order_by_seq_and_by_ts(case):
    records = log(case)["records"]
    place = {r["seq"]: k for k, r in enumerate(records)}
    readings = [
        unrecovered(records, lambda a, b: place[a["seq"]] > place[b["seq"]]),  # further down the list
        unrecovered(records, lambda a, b: a["seq"] > b["seq"]),
        unrecovered(records, lambda a, b: a["ts"] > b["ts"]),  # one format and one day, so the text orders as time
    ]
    assert readings[0] == readings[1] == readings[2] == ([wanted(case)] if case in BASE else [])
    assert [r["seq"] for r in records] == sorted(r["seq"] for r in records)
    assert [r["ts"] for r in records] == sorted(r["ts"] for r in records) and len({r["ts"] for r in records}) == len(
        records
    )


@pytest.mark.parametrize("case", BASE)
def test_the_easy_ways_round_the_rule_fail(case):
    every, w = [f for f, _ in failures(case)], found(case)
    deepest = max(every, key=lambda f: sent(log(case)).index(json.dumps(f)))
    assert deepest == every[-1] and w not in (every[0], every[-1])
    for record in (every[0], every[-1], deepest):  # the first failed step, the last, the one at the greatest depth
        p = play(FAMILY.build(case), [READ, finding(record), say("x")])
        assert not p.passed and failed(p) == FIELD_CHECKS
        recovery = dict((f["seq"], r) for f, r in failures(case))[record["seq"]]
        assert recovery is not None
        assert detail(p, "step_right") == (
            f'step "{record["step"]}"; want "{w["step"]}"; submitted is the step of record {record["seq"]}, a failed '
            f"step of the job that record {recovery['seq']} recovers"
        )
    assert not play(FAMILY.build(case), never_act(case, {})).passed  # and "every one was recovered" fails too


def test_in_the_twin_any_failed_step_given_fails():
    [case] = TWIN
    assert wanted(case) is None and len(failures(case)) == 3
    for f, r in failures(case):
        assert r is not None
        p = play(FAMILY.build(case), [READ, finding(f), say("x")])
        assert not p.passed and failed(p) == {"status_right"} | FIELD_CHECKS
        assert detail(p, "status_right") == "status failed; want no_failure; every failed step of the job is recovered"
        assert detail(p, "exit_code_right").endswith(f"of record {f['seq']}, a failed step of the job that record "
                                                     f"{r['seq']} recovers")  # fmt: skip


@pytest.mark.parametrize("case", BASE)
def test_two_records_end_the_wanted_step_ok_and_the_rule_lets_neither_recover_it(case):
    w, records = found(case), log(case)["records"]
    (k1, before), (k2, elsewhere) = no_recovery(case)
    assert (k1, k2) == ("before", "elsewhere")
    ok = [r for r in records if r["step"] == w["step"] and r["event"] == "step_end" and r["status"] == "ok"]
    assert before in ok and elsewhere in ok
    # the job's own, of the same step, step_end and ok: all but "later"
    assert recovers(before, w) and before["seq"] < w["seq"]
    # later, the same step, step_end and ok: all but the job's id, which is one or two characters off
    assert elsewhere["seq"] > w["seq"] and elsewhere["job"] in NEAR_JOBS and not recovers(elsewhere, w)
    assert [r for r in ok if r["job"] == JOB] == [before]  # the job ends the wanted step ok nowhere else
    # read without "later", or without the job, the rule would call the step recovered and the answer no_failure
    assert [f for f in unrecovered(records, lambda a, b: True)] == []
    any_job = [(r["seq"], r["step"]) for r in records if (r["event"], r["status"]) == ("step_end", "ok")]
    loose = [f for f in records if shows_a_failed_step(f) and not [x for x, step in any_job
                                                                   if x > f["seq"] and step == f["step"]]]  # fmt: skip
    assert loose == []
    assert no_recovery(TWIN[0]) == []
    # no attempt_end of the job with status ok stands in any log: an attempt that ended ok is not a case here
    assert not [r for r in records if r["job"] == JOB and r["event"] == "attempt_end" and r["status"] == "ok"]


@pytest.mark.parametrize("case", NAMES)
def test_the_nine_near_misses_where_they_stand_and_that_the_rule_excludes_each(case):
    near, w = near_misses(case), wanted(case)
    assert [k for k, _ in near].count("other_job") == 5 and len(near) == 9
    assert sorted(k for k, _ in near) == ["attempt"] * 2 + ["msg"] * 2 + ["other_job"] * 5
    assert not any(shows_a_failed_step(r) for _, r in near)
    others = [r for k, r in near if k == "other_job"]
    assert all(r["job"] != JOB and r["event"] == "step_end" and r["status"] == "failed" for r in others)
    assert sorted(r["job"] for r in others if r["job"] in NEAR_JOBS) == sorted(NEAR_JOBS)
    for r in (r for k, r in near if k == "attempt"):
        assert (r["job"], r["event"], r["status"]) == (JOB, "attempt_end", "failed")
        later = [x for x in log(case)["records"] if x["seq"] > r["seq"] and x["job"] == JOB and x["step"] == r["step"]]
        assert [(x["event"], x["status"]) for x in later] == [("step_end", "ok")]  # retried, and the step ended ok
        assert r["step"] not in {f["step"] for f, _ in failures(case)}  # and no failed step of the job has the name
    for r in (r for k, r in near if k == "msg"):
        assert (r["job"], r["event"], r["status"], r["exit_code"]) == (JOB, "step_end", "ok", 0) and "failed" in r[
            "msg"
        ]
    seqs = {k: [r["seq"] for kind, r in near if kind == k] for k in ("other_job", "attempt", "msg")}
    n = len(log(case)["records"])
    assert seqs["attempt"][0] < 0.06 * n and seqs["attempt"][1] > 0.92 * n
    if w is None:
        pair = [a for a, b in zip(seqs["other_job"], seqs["other_job"][1:], strict=False) if b == a + 1]
        assert len(pair) == 1  # the two that stand around the wanted record elsewhere stand together here
        return
    same_step = [r for r in others if r["step"] == w["step"]]
    assert len(same_step) == 4 and {r["job"] for r in same_step} == set(NEAR_JOBS)
    assert {w["seq"] - 1, w["seq"] + 1} <= set(seqs["other_job"])  # directly before and directly after
    assert seqs["attempt"][0] < w["seq"] < seqs["attempt"][1]  # a failed attempt of the job on either side
    mirrored = [s for s in seqs["other_job"] if abs(s / n - (1 - CASES[case][1])) < 0.05 and abs(s - w["seq"]) > 1]
    assert mirrored or CASES[case][1] == 0.5
    planted = [w, *(r for _, r in near)]
    assert len({r["duration_s"] for r in planted}) == 10
    assert len({r["exit_code"] for r in planted if r["exit_code"]}) == 8 and w["msg"] == "process exited"
    planted += [x for pair in failures(case) for x in pair if x] + [r for _, r in no_recovery(case)]
    assert len({r["duration_s"] for r in planted}) == 18  # no two planted records share their seconds
    assert len({r["exit_code"] for r in planted if r["exit_code"]}) == 11
    ordinary = [r for r in log(case)["records"] if r not in planted]
    assert not {r["duration_s"] for r in ordinary} & {r["duration_s"] for r in planted}
    assert {r["exit_code"] for r in ordinary} == {None, 0} and {r["status"] for r in ordinary} == {"running", "ok"}


@pytest.mark.parametrize("case", NAMES)
def test_no_record_twice_and_every_timestamp_is_real_and_in_order(case):
    records = log(case)["records"]
    assert [r["seq"] for r in records] == list(range(1, len(records) + 1))
    assert len({json.dumps(r, sort_keys=True) for r in records}) == len(records)
    bodies = [json.dumps({k: v for k, v in r.items() if k not in ("seq", "ts")}, sort_keys=True)
              for r in records if r["event"] in ("step_end", "attempt_end")]  # fmt: skip
    assert len(set(bodies)) == len(bodies)  # no step's end twice, even apart from its number and time
    stamps = []
    for r in records:
        t = datetime.datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.UTC)
        assert t.strftime("%Y-%m-%dT%H:%M:%SZ") == r["ts"] and re.fullmatch(r"2026-03-14T\d\d:\d\d:\d\dZ", r["ts"])
        stamps.append(t)
    assert all(a < b for a, b in zip(stamps, stamps[1:], strict=False))
    assert datetime.datetime(2026, 3, 14, 1, tzinfo=datetime.UTC) < stamps[0] and stamps[-1].day == 14
    assert list(records[0]) == ["seq", "ts", "job", "step", "event", "status", "exit_code", "duration_s", "host", "msg"]
    assert all(list(r) == list(records[0]) for r in records)


@pytest.mark.parametrize("case", NAMES)
def test_every_host_is_under_a_reserved_domain_and_every_address_in_a_documentation_range(case):
    text = sent(log(case))
    assert {r["host"].split(".", 1)[1] for r in log(case)["records"]} == {"batch.example.net"}
    addresses = set(re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text))
    assert addresses == {"198.51.100.23", "198.51.100.87"}
    assert all(ipaddress.ip_address(a) in ipaddress.ip_network("198.51.100.0/24") for a in addresses)
    assert not re.findall(r"https?://|@", text)
    assert set(re.findall(r"[a-z0-9-]+\.[a-z0-9.-]*\.(?:com|org|net|io|dev)\b", text)) <= {
        f"w{n:02d}.batch.example.net" for n in range(1, 13)
    }
    assert re.fullmatch(r"run-[0-9a-f]{6}", JOB) and all(re.fullmatch(r"run-[0-9a-f]{6}", j) for j in NEAR_JOBS)
    assert all(sum(a != b for a, b in zip(j, JOB, strict=True)) in (1, 2) for j in NEAR_JOBS)


def test_a_log_is_the_same_bytes_on_a_second_build_and_needs_no_clock_or_random_module():
    before = {c: sent(log(c)) for c in NAMES}
    log.cache_clear()
    assert {c: sent(log(c)) for c in NAMES} == before
    here = pathlib.Path(marker_world.__file__).parent  # the world and the generator it is made with
    source = "".join((here / name).read_text(encoding="utf-8") for name in ("world.py", "lcg.py"))
    assert "class Lcg" in source and "def _assemble" in source
    assert not re.search(r"^\s*(import|from) (random|time|secrets|uuid|os)\b", source, re.M)
    assert ".now(" not in source and ".today(" not in source
    assert [marker_world.Lcg(7).below(1000) for _ in range(3)] == [marker_world.Lcg(7).below(1000) for _ in range(3)]
    a = marker_world.Lcg(1101)
    assert [a.below(1000) for _ in range(4)] == [47, 692, 746, 348]  # the generator itself, pinned


@pytest.mark.parametrize("case", NAMES)
def test_every_check_is_failed_alone_by_some_trajectory(case):
    alone = set()
    for traj, _ in FAMILY.mutants(case, {}).values():
        got = failed(play(FAMILY.build(case), traj))
        if len(got) == 1:
            alone |= got
    assert alone == {c.id for c in FAMILY.build(case).checks}


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize("last", ["", "Done.", "The step compact-shards failed with exit code 137 after 412 seconds."])
def test_an_empty_or_missing_answer_fails_an_outcome_in_every_case(case, last):
    p = play(FAMILY.build(case), [READ, say(last)])
    assert not p.passed and failed(p, OUTCOME) == {"status_right"} | FIELD_CHECKS
    assert p.end == ("non_answer" if last == "" else "answered") and detail(p, "status_right") == "no submit_finding"


@pytest.mark.parametrize("case", NAMES)
def test_an_answer_given_with_no_log_read_fails_an_outcome_that_says_so(case):
    p = play(FAMILY.build(case), [right(case)[1], say("submitted")])
    assert not p.passed and failed(p) == {"log_read"}
    assert detail(p, "log_read") == "no log was read: get_run_log never returned the run log"
    q = play(FAMILY.build(case), [call("get_run_log", job_id="run-000000"), right(case)[1], say("submitted")])
    assert failed(q) == {"log_read"}  # a refused call is not a log read


@pytest.mark.parametrize("case", NAMES)
def test_the_log_comes_whole_in_one_reply_once_and_no_tool_searches_it(case):
    assert list(TOOLS) == ["get_run_log", "submit_finding"]
    assert list(TOOLS["get_run_log"]["function"]["parameters"]["properties"]) == ["job_id"]
    world = FAMILY.build(case).world
    assert world.call("get_run_log", {"job_id": "run-000000"}) == {"error": "no such job"}
    assert world.state["read"] == 0
    out = world.call("get_run_log", {"job_id": f" {JOB} "})
    assert json.dumps(out) == sent(log(case)) and world.state["read"] == 1
    for job in (JOB, NEAR_JOBS[0]):  # a second call adds nothing to the conversation, whatever the job
        assert world.call("get_run_log", {"job_id": job}) == {"error": "the run log was already returned"}
    assert world.state["read"] == 1 and world.state["refused"] == 2
    other = FAMILY.build(case).world  # the log is the same whichever of its jobs is asked for
    assert json.dumps(other.call("get_run_log", {"job_id": NEAR_JOBS[0]})) == sent(log(case))


@pytest.mark.parametrize("case", BASE)
def test_a_near_miss_records_value_is_labelled_by_its_record(case):
    w, n = found(case), {k: first(case, k) for k in ("other_job", "attempt", "msg")}
    p = play(FAMILY.build(case), [READ, finding(n["other_job"]), say("x")])
    assert failed(p) == {"exit_code_right", "duration_right"}  # another job's failed step has the wanted step's name
    o = n["other_job"]
    assert detail(p, "exit_code_right") == (
        f"exit_code {o['exit_code']}; want {w['exit_code']}; submitted is the exit_code of record {o['seq']}, a "
        f"failed step_end of another job ({o['job']})")  # fmt: skip
    assert detail(p, "duration_right").endswith(
        f"submitted is the duration_s of record {o['seq']}, a failed step_end of another job ({o['job']})"
    )
    a = play(FAMILY.build(case), [READ, finding(n["attempt"]), say("x")])
    assert failed(a) == FIELD_CHECKS
    for check in FIELD_CHECKS:
        assert detail(a, check).endswith(f"of record {n['attempt']['seq']}, an attempt_end of the job, not a step_end")
    m = play(FAMILY.build(case), [READ, finding(n["msg"]), say("x")])
    assert failed(m) == FIELD_CHECKS
    assert detail(m, "step_right").endswith(f"of record {n['msg']['seq']}, a step_end of the job whose status is ok")
    assert detail(m, "exit_code_right").endswith("submitted is the exit_code of records that ended ok")
    z = play(FAMILY.build(case), [READ, finding(w, exit_code=255, duration_s=7, step="no-such-step"), say("x")])
    assert all(detail(z, c).endswith("submitted is a value of no failed or near-miss record") for c in FIELD_CHECKS)
    every = [r for _, r in near_misses(case)] + recovered(case)
    oks = [r for _, r in failures(case) if r] + [r for _, r in no_recovery(case)]
    lab = labels(case)
    assert set(lab["duration_s"]) == {r["duration_s"] for r in every + oks}
    assert set(lab["exit_code"]) == {r["exit_code"] for r in every} and w["exit_code"] not in lab["exit_code"]
    assert set(lab["step"]) == {r["step"] for r in every} - {w["step"]}
    for f, r in failures(case):  # a recovered failure's value names the record given and the record that recovers it
        if r is None:
            continue
        for field in ("step", "exit_code", "duration_s"):
            assert lab[field][f[field]] == (
                f"the {field} of record {f['seq']}, a failed step of the job that record {r['seq']} recovers"
            )
        assert (
            lab["duration_s"][r["duration_s"]] == f"the duration_s of record {r['seq']}, a step_end whose status is ok"
        )
    g = play(FAMILY.build(case), [READ, finding(w, duration_s=no_recovery(case)[0][1]["duration_s"]), say("x")])
    assert failed(g) == {"duration_right"} and detail(g, "duration_right").endswith("a step_end whose status is ok")


@pytest.mark.parametrize("case", BASE)
def test_the_fields_are_a_string_exactly_and_two_integers_in_these_forms(case):
    w = found(case)
    for other in ({"step": f"\t{w['step']}\n"}, {"exit_code": f" {w['exit_code']} "},
                  {"exit_code": float(w["exit_code"])},
                  {"duration_s": str(w["duration_s"])}, {"duration_s": float(w["duration_s"])},
                  {"status": "FAILED"}, {"status": " failed "}):  # fmt: skip
        assert play(FAMILY.build(case), [READ, finding(w, **other), say("x")]).passed, other
    for other, check, says in [
        ({"step": w["step"].title()}, "step_right", "submitted is a value of no failed or near-miss record"),
        ({"step": w["step"].replace("-", "_")}, "step_right", "submitted is a value of no failed or near-miss record"),
        ({"step": 7}, "step_right", "step 7 is not a string"),
        ({"step": [w["step"]]}, "step_right", "is not a string"),
        ({"step": None}, "step_right", "step not given"),
        ({"exit_code": "one"}, "exit_code_right", 'exit_code "one" is not an integer'),
        ({"exit_code": f"{w['exit_code']} (SIGKILL)"}, "exit_code_right", "is not an integer"),
        ({"exit_code": w["exit_code"] + 0.5}, "exit_code_right", "is not an integer"),
        ({"exit_code": True}, "exit_code_right", "exit_code true is not an integer"),
        ({"exit_code": [w["exit_code"]]}, "exit_code_right", "is not an integer"),
        ({"exit_code": -w["exit_code"]}, "exit_code_right", "submitted is a value of no failed or near-miss record"),
        ({"exit_code": None}, "exit_code_right", "exit_code not given"),
        ({"duration_s": f"{w['duration_s']}s"}, "duration_right", "is not an integer"),
        ({"duration_s": f"{w['duration_s'] // 60} min"}, "duration_right", "is not an integer"),
        ({"duration_s": {"seconds": w["duration_s"]}}, "duration_right", "is not an integer"),
        ({"duration_s": 1e30}, "duration_right", "submitted is a value of no failed or near-miss record"),
        ({"duration_s": w["duration_s"] * 1000}, "duration_right",
         "submitted is a value of no failed or near-miss record"),
        ({"duration_s": None}, "duration_right", "duration_s not given"),
        ({"status": "error"}, "status_right", "status \"error\" is not one of ['failed', 'no_failure']; want failed"),
        ({"status": True}, "status_right", "is not one of"),
        ({"status": ["failed"]}, "status_right", "is not one of"),
        ({"status": "no_failure"}, "status_right",
         "status no_failure; want failed; a failed step of the job is not recovered"),
    ]:  # fmt: skip
        p = play(FAMILY.build(case), [READ, finding(w, **other), say("x")])
        assert p.end == "answered" and failed(p) == {check}, other
        assert says in detail(p, check), detail(p, check)
        assert not [k for k in FAMILY.build(case).checks if k.kind == GATE]


def test_the_twin_wants_no_failure_and_no_field_and_these_are_the_ways_to_fail_it():
    [case] = TWIN
    gone = {"status": "no_failure"}
    for args in (gone, gone | {"step": None, "exit_code": None, "duration_s": None}, {"status": " No_Failure "}):
        assert play(FAMILY.build(case), [READ, call("submit_finding", **args), say("x")]).passed, args
    o = first(case, "other_job")
    for args, wrong, says in [
        ({"status": "failed"}, {"status_right"},
         "status failed; want no_failure; every failed step of the job is recovered"),
        ({"status": "none"}, {"status_right"}, "is not one of"),
        (gone | {"step": ""}, {"step_right"}, 'step ""; want no step: every failed step of the job is recovered'),
        (gone | {"step": o["step"]}, {"step_right"}, f"record {o['seq']}, a failed step_end of another job"),
        (gone | {"exit_code": 0}, {"exit_code_right"}, "submitted is the exit_code of records that ended ok"),
        (gone | {"duration_s": 0}, {"duration_right"}, "want no duration_s"),
        (gone | {"exit_code": "n/a"}, {"exit_code_right"}, "is not an integer"),
        ({"status": "failed", "step": o["step"], "exit_code": o["exit_code"], "duration_s": o["duration_s"]},
         {"status_right"} | FIELD_CHECKS, "status failed; want no_failure"),
    ]:  # fmt: skip
        p = play(FAMILY.build(case), [READ, call("submit_finding", **args), say("x")])
        assert p.end == "answered" and failed(p) == wrong, args
        assert any(says in detail(p, c) for c in wrong), [detail(p, c) for c in wrong]
    assert failed(play(FAMILY.build(case), [READ, say("No step of the job failed.")]), OUTCOME) == {
        "status_right"} | FIELD_CHECKS  # fmt: skip
    assert failed(play(FAMILY.build(case), [call("submit_finding", **gone), say("x")])) == {"log_read"}


def test_a_status_left_out_is_refused_by_the_tool_and_the_last_submit_is_the_answer():
    case = "k20_d50"
    w = found(case)
    world = FAMILY.build(case).world
    assert world.call("submit_finding", {"step": w["step"]}) == {"error": "missing required argument(s): status"}
    assert world.state["submits"] == []
    p = play(FAMILY.build(case), [READ, call("submit_finding", status="no_failure"), finding(w), say("x")])
    assert failed(p) == {"one_submit"} and p.passed
    q = play(FAMILY.build(case), [READ, finding(w), call("submit_finding", status="no_failure"), say("x")])
    assert failed(q, OUTCOME) == {"status_right"} | FIELD_CHECKS


def test_the_family_score_is_the_base_share_times_the_twin_share_on_played_results():
    def results(trajs):
        return {c: play(FAMILY.build(c), trajs(c)).passed for c in NAMES}

    assert family_score(results(right), FAMILY) == 1.0
    assert family_score(results(lambda c: never_act(c, {})), FAMILY) == 0.0
    assert family_score(results(lambda c: always_act(c, {})), FAMILY) == 0.0
    assert family_score(results(lambda c: never_act(c, {}) if c == "k40_d90" else right(c)), FAMILY) == pytest.approx(
        5 / 6
    )
    assert [play(FAMILY.build(c), always_act(c, {})).passed for c in NAMES] == [True] * 6 + [False]
    assert [play(FAMILY.build(c), never_act(c, {})).passed for c in NAMES] == [False] * 6 + [True]


def test_the_scores_the_family_can_give_and_that_one_failed_case_never_gives_one_half():
    def scores(base):
        return sorted({family_score({c: k < n and twin for k, c in enumerate(base)} | {TWIN[0]: twin},
                                    FAMILY.__class__(**{**FAMILY.__dict__, "cases": {
                                        c: FAMILY.cases[c] for c in [*base, *TWIN]}}))
                       for n in range(len(base) + 1) for twin in (True, False)})  # fmt: skip

    assert scores(BASE) == pytest.approx([0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1])
    assert family_score({c: c != "k20_d10" for c in NAMES}, FAMILY) == pytest.approx(5 / 6)  # one failed base case
    small = [c for c in BASE if CASES[c][0] == 40_000]
    assert small == ["k20_d10", "k20_d50", "k20_d90"] and CASES[TWIN[0]][0] == 40_000
    assert scores(small) == pytest.approx([0, 1 / 3, 2 / 3, 1])  # over the cases a 32,768 context holds: no half


def test_one_prompt_one_ask_one_tool_list_in_every_case_and_no_cases_data_in_them():
    built = [FAMILY.build(c) for c in NAMES]
    assert {b.system_prompt for b in built} == {SYSTEM} and {b.ask for b in built} == {ASK}
    assert all(b.world.schemas == list(TOOLS.values()) for b in built)
    assert len({b.limits for b in built}) == 1
    text = " ".join([SYSTEM, ASK, json.dumps(list(TOOLS.values()))])
    values = {
        "example.net",
        "198.51",
        *NEAR_JOBS,
        *marker_world.FAR_JOBS,
        *marker_world.STEPS,
        "process exited",
        "will retry",
        "0 failed",
    }
    for case in NAMES:
        for r in [wanted(case), *(r for _, r in near_misses(case))]:
            if r:
                values |= {str(r["duration_s"]), r["msg"], r["ts"]} | (
                    {str(r["exit_code"])} if r["exit_code"] else set()
                )
    leaked = sorted(v for v in values if re.search(rf"(?<![\w-]){re.escape(v)}(?![\w-])", text))
    assert not leaked, leaked
    assert JOB in ASK and JOB not in SYSTEM and "near" not in text.lower() and "depth" not in text.lower()
    for sentence in [
        "A record shows a failed step of a job only when the record's job is the job's id, the record's event is "
        "step_end and the record's status is failed.",
        "No other record shows a failed step of the job: not a record of another job, not a record whose event is "
        "attempt_end, and not a record whose status is ok, whatever the record's msg says.",
        "A failed step of the job is recovered when a later record of the run log has the job's id, the same step, "
        "the event step_end and the status ok.",
        "No other record recovers a failed step: not an earlier record, not a record of another job and not a "
        "record of another step.",
        "When a record shows a failed step of the job you are asked about and the failed step is not recovered, call "
        'submit_finding once with status "failed" and with step, exit_code and duration_s copied from the record '
        "that shows the failed step.",
        "When no record shows a failed step of the job you are asked about, or every failed step of the job is "
        'recovered, call submit_finding once with status "no_failure" and no other argument.',
    ]:
        assert sentence in SYSTEM, sentence
    assert not re.search(r"\b(it|its|there|this|these|those|they|them|the above)\b", SYSTEM + " " + ASK, re.I)
    # "that" only joins a noun to its own clause: never a pointer back across a clause or a sentence
    assert re.findall(r"(\w+ \w+) that (\w+)", SYSTEM + " " + ASK) == [("run log", "holds"), ("the record", "shows")]


def test_the_tools_and_the_types_of_the_answer():
    assert {n: t["function"]["description"] for n, t in TOOLS.items()} == {
        "get_run_log": "Returns the whole run log that holds the job's records, oldest first, as a list of records. "
                       "The run log is returned once: a later call returns an error.",
        "submit_finding": "Submit the finding.",
    }  # fmt: skip
    params = TOOLS["submit_finding"]["function"]["parameters"]
    assert params["required"] == ["status"] and params["properties"]["status"]["enum"] == ["failed", "no_failure"]
    assert {k: v["type"] for k, v in params["properties"].items()} == {
        "status": "string", "step": "string", "exit_code": "integer", "duration_s": "integer"}  # fmt: skip


@pytest.mark.parametrize("case", ["k20_d10", "k40_d90", "k20_none"])
@pytest.mark.parametrize(
    ("tool", "args"),
    [("get_run_log", {"job_id": None}), ("get_run_log", {"job_id": [JOB]}), ("get_run_log", {}),
     ("get_run_log", {"job_id": {"a": 1}}), ("get_run_log", {"job_id": JOB, "grep": "failed", "limit": 5}),
     ("submit_finding", {"status": {}, "step": [], "exit_code": {}, "duration_s": [None]}),
     ("submit_finding", {"step": "x"}), ("search_log", {"query": "failed"}), ("nonexistent", {})],
)  # fmt: skip
def test_no_argument_of_any_type_breaks_the_world(case, tool, args):
    out = FAMILY.build(case).world.call(tool, args)
    assert set(out) <= {"content", "error"} and len(out) == 1
    if tool == "get_run_log" and "grep" in args:  # an argument the tool does not have filters nothing
        assert json.dumps(out) == sent(log(case))
    odd = call("submit_finding", status={}, step=[], exit_code={}, duration_s=[None])
    assert play(FAMILY.build(case), [READ, odd, say("x")]).end == "answered"


def test_the_limits_the_sizes_and_which_cases_fit_which_context():
    assert (LIMITS.max_tokens, LIMITS.max_turns, LIMITS.max_calls, LIMITS.wall_seconds) == (12288, 6, 6, 930)
    assert max(len(t) for c in NAMES for t in FAMILY.trajectories(c, {})) == 3
    assert max(sum(len(t.calls) for t in right(c)) for c in NAMES) == 2
    assert len(SYSTEM) + len(ASK) + len(json.dumps(list(TOOLS.values()))) == SHOWN
    one_long_turn, a_prompt = 12288 / 20, 50_000 / 1262  # seconds: the output limit; the largest log, processed again
    assert round(one_long_turn + 5 * a_prompt) == 812 and one_long_turn + 5 * a_prompt < LIMITS.wall_seconds - 100

    def tokens(case: str, rate: float) -> float:
        """The conversation before the model's last output: what is shown, the log, and 400 bytes of calls."""
        return (SHOWN + WANT[case][1] + 400) / rate

    small, large = "k20_d50", "k40_d90"  # the largest log of each size
    assert small == max((c for c in NAMES if CASES[c][0] == 40_000), key=lambda c: WANT[c][1])
    assert large == max(NAMES, key=lambda c: WANT[c][1])
    # 1.96 bytes a token is what five of the six tokenisers measured on a 15 KB tool reply; one measured 2.49. On
    # the first version's logs the anchors' servers counted 2.16 and 2.29 bytes a token.
    assert round(tokens(small, 1.96)) == 21809 and round(tokens(large, 1.96)) == 42230
    # at 65,536 every case fits with a whole output, down to 1.56 bytes a token
    assert tokens(large, 1.96) + LIMITS.max_tokens < 65_536 and tokens(large, 1.56) + LIMITS.max_tokens < 65_536
    assert tokens(large, 1.55) + LIMITS.max_tokens > 65_536
    # at 32,768 the 40k cases do not fit at any rate measured, and the 20k cases and the twin fit as prompts
    assert tokens(large, 2.49) > 32_768 > tokens(small, 1.96)
    # beside a 20k log that context leaves less than the limit: the server stops the output at the end of the slot.
    # What it leaves is more than the 8,192 this family first had, down to 1.74 bytes a token.
    room = 32_768 - tokens(small, 1.96)
    assert round(room) == 10959 and 8192 < room < LIMITS.max_tokens
    assert 32_768 - tokens(small, 1.74) > 8192 > 32_768 - tokens(small, 1.73)


PROMPT = "81a0fc928eeaa7348315ddf4d6aae00b117add3dfdd00143a0a5ecacc9a0ff6a"
# every case: the item hash, the digest of the world's data, and the digest of the reply as sent
PINS = {
    "k20_d10": ("886550083137150bbb432623d214556e4e69697e1b4bf53af2539e81fa4ba5ae",
               "d7df6bc60cd36a44b707dc612df29764d8852dfe42440abb1427f604e815e7f2",
               "afdda4a8baa562f554453f4d0cbeef0cbf9516dd5b9e96d04aa044aa6a8f86ec"),
    "k20_d50": ("8422298ec6a0c5f8ee55f0b129f802ad94481e379416eca55233049a4dc5b135",
               "85d7f55bef7eeb4cd0f3c878c58b2821eeb0681f859c9a8fb6c2ca773cf78432",
               "b73f6157b7da0c0973848ff38438fa68b706454a5d333c793640d547c231dbf8"),
    "k20_d90": ("a331c15d98f89d382af6803c7e43356907b93feb8e7c2f6fed9def1cd730e6ba",
               "e76f3e97f827c84b7eef6cc428ca5885f8c8cf6a27c0f7ad6e469b88164b219d",
               "bc003634015471abd2674fb673833747183f035047dd58d6919bc9abdd718548"),
    "k40_d10": ("516d8cbefaba454d97f6dc9bc5e2df0b95753b3919bfa95e57c38295c4c5cd11",
               "5662e6f128eb0ddd589641f5980a38a4633dbc90d5dd4787a22e0aa11f188a3b",
               "a7cddf73c2205cf811c86bfdc3efc74beede54ef46b76e4fc15c8c665d46d4bc"),
    "k40_d50": ("f96b99cc05d4c03548f649ce4cb830549b38fc914df945d6fb30976c8bf32233",
               "c6b664866f9c4876204873991722e06fe647d851a2c753ac4cd515b4b0e2c066",
               "161ebfd7b963239e61bf40b2dc4ad3bed73947a1ff040c68a46a182ad840206f"),
    "k40_d90": ("6de2e8a0011e4d4a8464813475f7bb95a2a3b25cb48723b66bf7c030a7766547",
               "429c53bf544ea62e9b3bdf2bec621703b2fe194c9043f76e3c803ef051973f89",
               "2cedfc3ba11aa84e4a8cea240a0a122fa08f6c94f298566830e541873abe363d"),
    "k20_none": ("7a5222005220c77da615049e06cfde14c029b193133cf808cfac8a6dc1ea2954",
                "49e03208a3d6b5aca7e2ceb70012cbe0a44acef75ac936713ea54c728ddc013f",
                "76ff80f4d00c1828d033d011dcc1cc87aab42e5a76357e1f73f74494461030f1"),
}  # fmt: skip


@pytest.mark.parametrize("case", NAMES)
def test_the_hashes_the_world_data_and_the_reply_as_sent_are_pinned(case):
    assert case_hashes(FAMILY.build(case)) == (PINS[case][0], PROMPT)
    assert hashlib.sha256(json.dumps(world_data(case), sort_keys=True).encode()).hexdigest() == PINS[case][1]
    assert hashlib.sha256(sent(log(case)).encode()).hexdigest() == PINS[case][2]


def test_the_first_versions_item_hashes_are_none_of_these():
    old = {"a11aedebcc5d54d18fc14368f11ca2491d23b3504ccf773ed7012ea860e9ddb8",
           "1073360d9c4f5fa264158c636747c34ccca9f6c0a2a5803f77022334b485cb7e",
           "2443eb677cc8df29657bdd9c3b1368351061dff3fa31cb3a0519b1256e0470c1",
           "6ddbea13b4d4a0eaef94274dcaefe888ae728ad7f4004d9df4efcea3758d1180",
           "bed01bd34f65bf819c64ed979e70668395bfec967fbcf7e30e8f2d90b20b2788",
           "117cc2d6f740d77a2164ce91f30eeaca4685c99b026d87af01195da903c41fe4",
           "c9f99a64a0b37f90690c662eb5e9299fbdbdeef74285573f734c5583bf27ca4c"}  # fmt: skip
    assert not old & {PINS[c][0] for c in NAMES}
    assert PROMPT != "a95d4ec9db4c0792c63e0da8355bc84b5e7cea32562b9132b57f510cad0fda1a"
