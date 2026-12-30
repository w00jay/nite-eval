"""The per-model report: one model, one page, from a home database, reading items and not family scores.

The home is built by `home.build` from small source databases; the run for `--run` and the legacy database for
`--legacy-db` are small files too. No model and no Inspect log.
"""

import hashlib

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import model_report  # noqa: E402
from nite_engine.families import registered  # noqa: E402
from nite_engine.hook import home  # noqa: E402
from nite_eval.results_db import ResultsDB  # noqa: E402

from .test_home import FAIL, FAULT, GATED, MOVE, PASS, T1, T2, add_run, all_pass, item_id  # noqa: E402

CUT = ("turn_cap", "model_failure", 0)
NO_FIT = ("does_not_fit", "does_not_fit", None)
A, B, C, D = GATED.cases
M1, M2, M3, M4, M5 = MOVE.cases
KEPT = sum(len(f.cases) for f in registered())
LONG = "The alert was  sent\nto the on-call channel. " * 10


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """`m`: 7 of 8 with a verdict passed, one does not fit. `low`: 2 of 4. `mid`: 3 of 4. `top`: 9 of 9, one of
    them from a later run. `hosted`: through the API, all passed. `faulted`: one item, a harness fault."""
    root = tmp_path_factory.mktemp("report")
    src = root / "src"
    slow = {
        "total_latency_ms": 3000.0,
        "completion_tokens": 300,
        "prompt_tokens": 900,
        "predicted_n": 300,
        "predicted_ms": 2000.0,
    }
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED) | {B: FAIL}, row=slow | {"final_response": LONG})
    add_run(src / "a.db", "fam-2", MOVE, all_pass(MOVE) | {M2: NO_FIT}, started=T2, row={"total_latency_ms": 1000.0})
    add_run(src / "a.db", "fam-3", GATED, {A: PASS, B: FAIL, C: CUT, D: PASS}, model="low")
    add_run(src / "a.db", "fam-4", GATED, all_pass(GATED) | {B: FAIL}, model="mid")
    add_run(src / "a.db", "fam-5", GATED, all_pass(GATED), model="top")
    add_run(src / "a.db", "fam-6", MOVE, all_pass(MOVE) | {M1: FAIL}, model="top")
    add_run(src / "a.db", "fam-7", MOVE, {M1: PASS}, model="top", started=T2)  # a later run of the failed item
    add_run(src / "a.db", "fam-8", GATED, all_pass(GATED), model="hosted", api=True)
    add_run(src / "a.db", "fam-9", GATED, {A: FAULT}, model="faulted")
    home.build(root / "home.db", [src])
    return root


def page(root, model, *args, code=0, capsys):
    rc = model_report.main(["--home", str(root / "home.db"), "--model", model, *map(str, args)])
    out = capsys.readouterr()
    assert rc == code, out.err
    return out.out


def line(text, start):
    return next(x for x in text.splitlines() if x.startswith(start))


def test_the_page_says_what_it_rests_on_first(built, capsys):
    out = page(built, "m", capsys=capsys)
    heads = [x for x in out.splitlines() if x.startswith("== ")]
    assert heads == [
        "== What this page rests on",
        "== The screen",
        "== Failures",
        "== By family",
        "== Speed, as stored",
        "== Fit",
    ]
    assert out.splitlines()[0] == "Model report: m"
    assert line(out, "home:") == f"home: {(built / 'home.db').resolve()}"
    assert line(out, "sha256:").split()[1] == hashlib.sha256((built / "home.db").read_bytes()).hexdigest()
    assert line(out, "runs:") == "runs: 2, started 2026-12-24 to 2026-12-25 (UTC); path native"
    assert line(out, "items:") == f"items: 9 of the {KEPT} kept items have a baseline; {KEPT - 9} have none"
    none = line(out, "no baseline:")
    assert "gated_alert" not in none and "move_ticket" not in none and "recover_auth 2" in none


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("m", "m: 7 of 8 passed (0.875); with no verdict: 1 does not fit, 0 harness faults; not run: {n}"),
        (
            "low",
            "low: 2 of 4 passed (0.500), does not pass the screen; with no verdict: 0 does not fit, "
            "0 harness faults; not run: {n}",
        ),
        ("mid", "mid: 3 of 4 passed (0.750); with no verdict: 0 does not fit, 0 harness faults; not run: {n}"),
        (
            "top",
            "top: 9 of 9 passed (1.000), passes the screen; with no verdict: 0 does not fit, 0 harness faults; "
            "not run: {n}",
        ),
        (
            "hosted",
            "hosted: 4 of 4 passed (1.000), passes the screen; with no verdict: 0 does not fit, "
            "0 harness faults; not run: {n}",
        ),
        (
            "faulted",
            "faulted: 0 of 0 passed, no item has a verdict; with no verdict: 0 does not fit, 1 harness "
            "faults; not run: {n}",
        ),
    ],
)
def test_the_screen_line_has_the_share_the_band_and_the_counts_beside_it(built, capsys, model, expected):
    out = page(built, model, capsys=capsys)
    held = {"m": 9, "low": 4, "mid": 4, "top": 9, "hosted": 4, "faulted": 1}[model]
    assert line(out, f"{model}:") == expected.format(n=KEPT - held)
    assert ("hosted, in no bar" in out) == (model == "hosted")


@pytest.mark.parametrize(
    ("passed", "scored", "band"),
    [
        (9, 10, "passes the screen"),
        (5, 10, "does not pass the screen"),
        (89, 100, ""),
        (51, 100, ""),
        (0, 0, "no item has a verdict"),
    ],
)
def test_the_bands_are_090_and_up_050_and_down_and_between_them_the_share_alone(passed, scored, band):
    assert model_report.band(passed, scored) == band


def test_failures_are_one_line_each_with_what_failed_and_the_start_of_the_final_text(built, capsys):
    out = page(built, "m", capsys=capsys)
    start = out.index("== Failures")
    block = out[start : out.index("== By family")].splitlines()[1:]
    assert [x for x in block if x] == [f"{item_id(GATED, B)}: FAIL outcome: ok | " + " ".join(LONG.split())[:160]]
    low = page(built, "low", capsys=capsys)
    assert f"{item_id(GATED, C)}: MODEL turn_cap | did {C}" in low
    top = page(built, "top", capsys=capsys)
    assert "none" in top[top.index("== Failures") : top.index("== By family")]


def test_each_family_shows_passed_of_items_read_from_items(built, capsys):
    out = page(built, "m", capsys=capsys)
    block = out[out.index("== By family") : out.index("== Speed")]
    assert line(block, "gated_alert").split() == ["gated_alert", "3", "of", "4"]
    assert line(block, "move_ticket").split() == ["move_ticket", "4", "of", "4", "(1", "does", "not", "fit)"]
    assert line(block, "recover_auth").split() == ["recover_auth", "no", "baseline"]
    # `top` has move_ticket from two runs: the page counts items, so the family is whole
    assert line(page(built, "top", capsys=capsys), "move_ticket").split() == ["move_ticket", "5", "of", "5"]


def test_speed_is_what_is_stored_and_fit_is_not_measured(built, capsys):
    out = page(built, "m", capsys=capsys)
    block = out[out.index("== Speed") : out.index("== Fit")]
    assert line(block, "seconds an item:") == "seconds an item: 1.89 mean, 1.00 median, over 9 items"
    assert line(block, "tokens generated:") == "tokens generated: 1200 over 4 items; 5 items store none"
    assert line(block, "decode:") == "decode: 150.0 tokens a second (predicted_n over predicted_ms, 4 items)"
    low = page(built, "low", capsys=capsys)
    assert line(low, "tokens generated:") == "tokens generated: not stored"
    assert line(low, "decode:") == "decode: not stored"
    assert "not measured" in out[out.index("== Fit") :]


def test_a_run_adds_the_regression_checks_lines_and_a_flip_sets_the_exit_code(built, capsys, tmp_path):
    add_run(tmp_path / "r.db", "fam-20", GATED, all_pass(GATED), started=T2)
    add_run(tmp_path / "r.db", "fam-21", GATED, all_pass(GATED), model="low", started=T2)
    out = page(built, "m", "--run", tmp_path / "r.db", code=1, capsys=capsys)
    block = out[out.index("== Against the baseline") :]
    assert "m: 3 same, 1 flips, 0 new, 5 lacking, 0 verdicts lost, 0 without a verdict (baseline 9)" in block
    assert f"FLIP fail to pass  {item_id(GATED, B)}" in block and "low:" not in block
    add_run(tmp_path / "same.db", "fam-22", GATED, all_pass(GATED) | {B: FAIL}, started=T2)
    assert "flips: 0" in page(built, "m", "--run", tmp_path / "same.db", capsys=capsys)


def test_a_run_that_lost_a_verdict_the_baseline_had_sets_the_exit_code_with_no_flip(built, capsys, tmp_path):
    add_run(tmp_path / "lost.db", "fam-23", GATED, all_pass(GATED) | {A: FAULT, B: FAIL}, started=T2)
    out = page(built, "m", "--run", tmp_path / "lost.db", code=1, capsys=capsys)
    assert out.rstrip().endswith("verdicts lost: 1\nflips: 0")


def legacy_db(path, runs):
    """`runs` is [(run id, {(task, dimension): score or None for a failed task})] for model `m`, oldest first."""
    db = ResultsDB(path)
    for run_id, tasks in runs:
        db.create_run(run_id, ["m"], None, {"scoring_epoch": 7})
        db.register_tasks(run_id, ["m"], [(t, d, "easy") for t, d in tasks])
        for (t, _), score in tasks.items():
            db.save_task_result(run_id, "m", t, "x", 1, 0, 1.0, False, score or 0.0, error=None if score else "broke")
        db.finish_run(run_id, "completed")
    db.close()
    return path


def test_a_legacy_database_adds_the_latest_runs_dimension_means_marked_legacy_and_is_not_written(
    built, capsys, tmp_path
):
    path = legacy_db(
        tmp_path / "legacy.db",
        [
            ("run-1", {("c1", "coding"): 0.1}),
            ("run-2", {("c1", "coding"): 0.8, ("c2", "coding"): None, ("p1", "planning"): 0.5}),
        ],
    )
    before = hashlib.sha256(path.read_bytes()).hexdigest(), sorted(p.name for p in tmp_path.iterdir())
    out = page(built, "m", "--legacy-db", path, capsys=capsys)
    assert (hashlib.sha256(path.read_bytes()).hexdigest(), sorted(p.name for p in tmp_path.iterdir())) == before
    block = out[out.index("== Legacy scores") :]
    assert "legacy run: run-2" in block and "scoring epoch 7" in block
    assert line(block, "coding").split() == ["coding", "0.40", "(2", "tasks,", "1", "failed)"]
    assert line(block, "planning").split() == ["planning", "0.50", "(1", "tasks,", "0", "failed)"]
    assert "run-1" not in block
    other = page(built, "low", "--legacy-db", path, capsys=capsys)
    assert "no legacy run of low" in other[other.index("== Legacy scores") :]


LENGTH = "truncated: finish_reason=length (93287 chars, max_tokens=32768)"
EASY, WINE, ARTEMIS, HARD = model_report.CODING_TASKS


def coding_db(path, tasks, pending=()):
    """One legacy run of `m`: `tasks` is {task: (hidden-test details or None for no such row, error or None)}."""
    db = ResultsDB(path)
    db.create_run("run-9", ["m"], None, {"scoring_epoch": 7})
    db.register_tasks("run-9", ["m"], [(t, "coding", "easy") for t in [*tasks, *pending]])
    for t, (details, error) in tasks.items():
        db.save_task_result("run-9", "m", t, "x", 1, 0, 1.0, False, 0.0 if error else 0.7, error=error)
        if details is not None:
            db.save_score("run-9", "m", t, "test_pass_rate", "automated", 0.5, 0.5, 0.4, details=details)
            db.save_score("run-9", "m", t, "code_quality", "judge_rubric", 4.0, 0.75, 0.3, reasoning="the judge's")
    db.finish_run("run-9", "completed")
    db.close()
    return path


def coding_lines(out):
    block = out[out.index("== Legacy scores") :].splitlines()
    return [" ".join(x.split()) for x in block if x.startswith(model_report.CODING_TASKS)]


def test_a_legacy_database_adds_one_line_for_each_coding_task_with_its_stored_count_and_its_stored_end(
    built, capsys, tmp_path
):
    path = coding_db(
        tmp_path / "legacy.db",
        {
            EASY: ({"passed": 7, "total": 8}, None),
            WINE: ({"passed": None, "total": None}, None),
            ARTEMIS: (None, LENGTH),
        },
    )
    out = page(built, "m", "--legacy-db", path, capsys=capsys)
    assert coding_lines(out) == [
        f"{EASY} 7 of 8 finished",
        f"{WINE} no count finished",
        f"{ARTEMIS} no count {LENGTH}",
        f"{HARD} not run",
    ]
    block = out[out.index("== Legacy scores") :]
    assert "the judge's" not in block and "code_quality" not in block and "0.75" not in block


def test_the_coding_lines_call_a_task_registered_and_never_run_not_run_and_keep_the_stored_error_whole(
    built, capsys, tmp_path
):
    error = "unparsed_tool_call: 1 on turn 4 (malformed_json), and a long tail " + "x" * 300
    path = coding_db(tmp_path / "legacy.db", {EASY: (None, error)}, pending=[WINE])
    lines = coding_lines(page(built, "m", "--legacy-db", path, capsys=capsys))
    assert lines == [f"{EASY} no count {error}", f"{WINE} not run", f"{ARTEMIS} not run", f"{HARD} not run"]


def test_a_legacy_run_with_no_coding_task_still_gets_the_four_lines(built, capsys, tmp_path):
    path = legacy_db(tmp_path / "legacy.db", [("run-1", {("p1", "planning"): 0.5})])
    lines = coding_lines(page(built, "m", "--legacy-db", path, capsys=capsys))
    assert lines == [f"{t} not run" for t in model_report.CODING_TASKS]


def test_a_model_the_home_does_not_hold_and_a_file_it_cannot_read_exit_2(built, capsys, tmp_path):
    rc = model_report.main(["--home", str(built / "home.db"), "--model", "nobody"])
    err = capsys.readouterr()
    assert rc == 2 and "no run of nobody" in err.err and err.out == ""
    rc = model_report.main(["--home", str(tmp_path / "none.db"), "--model", "m"])
    assert rc == 2 and "does not exist" in capsys.readouterr().err
    rc = model_report.main(["--home", str(built / "home.db"), "--model", "m", "--legacy-db", str(tmp_path / "no.db")])
    assert rc == 2 and "does not exist" in capsys.readouterr().err


def test_the_page_writes_nothing(built, capsys):
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in built.iterdir() if p.is_file()}
    page(built, "m", capsys=capsys)
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in built.iterdir() if p.is_file()} == before
    assert T1 < T2


def test_a_fit_measured_elsewhere_is_the_pages_one_statement_of_fit(built, capsys):
    fit = page(built, "m", "--fit", "measured at intake: loaded in 3 s", capsys=capsys).split("== Fit\n")[1]
    assert fit.startswith("measured at intake: loaded in 3 s\n") and "not measured" not in fit
    assert "Items whose prompt the server refused are counted on the screen line." in fit


def test_a_page_of_a_part_of_the_items_gives_the_share_and_not_the_screens_word(built, capsys):
    out = page(built, "top", "--part", capsys=capsys)
    assert line(out, "top:") == (
        "top: 9 of 9 passed (1.000), a part of the items and not the screen; with no verdict: 0 does not fit, "
        f"0 harness faults; not run: {KEPT - 9}"
    )
