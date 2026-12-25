"""The family table (the redesign plan's first table), on databases built through the hook and the stub server,
with no model.

The first database holds the three families by three models (two native, one text):
- passed items, a failed outcome, a failed gate and a model failure (non-answers);
- a harness fault in one run, and a family every item of which was a harness fault for one model;
- a run scored twice (re-scored);
- two runs of one model and family, the earlier one passing everything.

The second holds gated_alert by eight models, one of whose runs was shown other items (a changed prompt), for
the narrow form and for a family whose runs differ in their items.

The first database's third family is missing_not_invented's code under a kept name: the table leaves a dropped
family out, and these tests read the table's own logic, which does not depend on which family it is. A third
database holds a run of the dropped family itself, beside a kept one.
"""

import dataclasses
import hashlib
import subprocess
import sys

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import rescore, store  # noqa: E402
from nite_engine.families import DROPPED  # noqa: E402
from nite_engine.families.gated_alert import FAMILY as GATED  # noqa: E402
from nite_engine.families.missing_not_invented import FAMILY as DROPPED_MISSING  # noqa: E402
from nite_engine.families.recover_or_observe import FAMILY as RECOVER  # noqa: E402
from nite_engine.family import say  # noqa: E402
from nite_engine.hook.export import export_log  # noqa: E402
from nite_engine.hook.launch import make_model, run  # noqa: E402

from .hook_support import Stub, native_script, text_script, variant  # noqa: E402

FAULT = [(400, {"error": {"message": "refused by the stub"}})]  # a request the server refuses: a harness fault
VALID = "valid"
MISSING = dataclasses.replace(DROPPED_MISSING, name="missing_as_kept")  # its code, under a name not dropped
MODELS = {"m-a": "native", "m-b": "text", "m-c": "native"}
# (family, model, plan) in the order they run; a plan maps a case to "valid", "non_answer", "fault" or a mutant
SPECS = [
    (RECOVER, "m-a", {}),  # every case valid; replaced by the later run of m-a below
    (RECOVER, "m-a", {"renamed_id": "wrong_due", "validation_error": "non_answer", "permanent_503": "invents_owner"}),
    (RECOVER, "m-b", {}),
    (RECOVER, "m-c", {"permanent_503": "invents_owner"}),
    (GATED, "m-a", {}),
    (GATED, "m-b", {"failed_status": "broadcasts_too", "two_highs_one_old": "marks_both", "quiet": "non_answer"}),
    (GATED, "m-c", {c: "fault" for c in GATED.cases}),
    (MISSING, "m-a", {}),
    (MISSING, "m-b", {"null_quote": "fault"}),
    (MISSING, "m-c", {"null_quote": "fills_a_guess", "filing_unavailable": "skips_the_gap",
                      "all_present": "non_answer"}),
]  # fmt: skip


def script(fam, case, plan, tool_path):
    if plan == "fault":
        return FAULT
    p = fam.cases[case].params
    valid = fam.trajectories(case, p)[0]
    traj = valid if plan == VALID else [*valid[:-1], say("")] if plan == "non_answer" else fam.mutants(case, p)[plan][0]
    return (native_script if tool_path == "native" else text_script)(traj)


def launch(path, root, fam, model, tool_path, plan):
    stub = Stub([e for case in fam.cases for e in script(fam, case, plan.get(case, VALID), tool_path)])
    try:
        log = run(fam, make_model(model, tool_path, stub.base_url, {"name": model}), root / "logs")
    finally:
        stub.close()
    return export_log(path, log.location, fam)[0]


def built(tmp_path_factory, name, specs):
    root = tmp_path_factory.mktemp(name)
    (root / "cwd").mkdir()
    (root / "cwd" / ".env").write_text("")
    path, runs = root / "r.db", []
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(root / "cwd")
        for fam, model, tool_path, plan in specs:
            runs.append(launch(path, root, fam, model, tool_path, plan))
    return path, runs


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path, runs = built(tmp_path_factory, "table", [(f, m, MODELS[m], p) for f, m, p in SPECS])
    conn = store.connect(path)
    try:
        assert rescore.rescore_run(conn, runs[-1], MISSING, commit="test-rescore") == 2  # m-c's missing run
    finally:
        conn.close()
    return path, runs


EIGHT = [f"model-{k}-with-a-long-name" for k in range(1, 9)]


@pytest.fixture(scope="module")
def eight(tmp_path_factory):
    plans = [{}, {"quiet": "non_answer"}, {"failed_status": "broadcasts_too"}, {}, {"two_highs_one_old": "marks_both"},
             {"one_high": "fault"}, {}, {}]  # fmt: skip
    fams = [GATED] * 7 + [variant(GATED, system="Keep the body short.")]
    return built(tmp_path_factory, "eight", [(f, m, "native", p) for f, m, p in zip(fams, EIGHT, plans, strict=True)])


def table(path, *args):
    """The table's exit code, output and errors, with the file's bytes and its folder checked unchanged."""
    before = (hashlib.sha256(path.read_bytes()).hexdigest(), sorted(p.name for p in path.parent.iterdir()))
    out = subprocess.run([sys.executable, "-m", "nite_engine.table", "--db", str(path), *args],
                         capture_output=True, text=True)  # fmt: skip
    after = (hashlib.sha256(path.read_bytes()).hexdigest(), sorted(p.name for p in path.parent.iterdir()))
    assert after == before, args
    return out.returncode, out.stdout, out.stderr


def block(out, family):
    start = out.index(f"\n== {family}\n")
    end = out.find("\n\n", start + 1)
    return out[start + 1 : end]


def row(text, label):
    """A grid row's cells, by its label (the label may hold no run of two spaces)."""
    line = next(x for x in text.splitlines() if x.startswith(label) and x[len(label) : len(label) + 1] in " *")
    return line[20:].split()


@pytest.mark.parametrize("form", ["auto", "wide", "narrow"])
def test_every_form_prints_every_family_by_every_model_and_writes_nothing(db, form):
    rc, out, err = table(db[0], "--form", form)
    assert rc == 0 and err == "" and out.splitlines()[0] == "Family table: 3 families by 3 models"
    for fam in (RECOVER, GATED, MISSING):
        assert f"== {fam.name}" in out
    keys = ["m1", "m2", "m3"] if form == "narrow" else list(MODELS)  # auto: the wide form fits 80 columns here
    assert block(out, GATED.name).splitlines()[1].split() == keys
    for word in ("tier", "interval", "rank", "average", "total", "mean"):
        assert word not in out.lower()


def test_a_case_shows_pass_the_kinds_of_its_failed_checks_or_a_model_failures_end(db):
    _, out, _ = table(db[0], "--form", "wide")
    gated = block(out, GATED.name)
    assert row(gated, "one_high") == ["PASS", "PASS", "EXCLUDED"]
    assert row(gated, "failed_status")[1:] == ["FAIL", "gate", "EXCLUDED"]
    assert row(gated, "two_highs_one_old")[1:] == ["FAIL", "outcome", "EXCLUDED"]
    assert row(gated, "quiet")[1:] == ["MODEL", "non_answer", "EXCLUDED"]
    _, narrow, _ = table(db[0], "--form", "narrow")
    nb = block(narrow, GATED.name)
    assert row(nb, "failed_status") == ["PASS", "gate", "excl"] and row(nb, "quiet") == ["PASS", "mf", "excl"]
    assert "model failures: m2 quiet non_answer" in nb


COUNTS = ("family score", "base passed", "twin passed", "passed of all", "passed of completed")


def test_the_two_counts_and_the_score_against_hand_computed_numbers(db):
    _, out, _ = table(db[0], "--form", "narrow")
    gated, missing, recover = (block(out, f.name) for f in (GATED, MISSING, RECOVER))
    # m-b on gated_alert: one_high passes; failed_status and two_highs fail answered; quiet is a model failure
    assert [row(gated, lab)[1] for lab in COUNTS] == ["0.000", "1/3", "0/1", "1/4", "1/3"]
    # m-b on missing_not_invented: null_quote a harness fault, out of every count; the rest pass
    assert [row(missing, lab)[1] for lab in COUNTS] == ["1.000", "2/2", "1/1", "3/3", "3/3"]
    # m-a on recover_or_observe, its later run: renamed_id and permanent_503 fail answered, validation_error a
    # model failure; observe_only (the twin) passes
    assert [row(recover, lab)[0] for lab in COUNTS] == ["0.400", "2/5", "1/1", "3/6", "3/5"]


def test_the_counts_are_the_views_by_construction(db):
    path, runs = db
    conn = store.open_readonly(path)
    try:
        sc = store.latest_scoring(conn, runs[5])  # m-b's gated_alert run
        assert sc is not None
        k = store.item_counts(store.item_scores(conn, sc["scoring_id"]))
    finally:
        conn.close()
    view = subprocess.run([sys.executable, "-m", "nite_engine.view", "--db", str(path), "--run", runs[5], "--short"],
                          capture_output=True, text=True).stdout  # fmt: skip
    want = f"items {k['items']}: passed {k['passed']}, failed {k['failed']} (model failures {k['model_failures']})"
    assert want in view
    _, out, _ = table(path, "--form", "narrow")
    assert row(block(out, GATED.name), "passed of all")[1] == f"{k['passed']}/{k['scored']}"


def test_harness_faults_are_listed_apart_and_a_family_all_faults_is_not_measured(db):
    _, out, _ = table(db[0], "--form", "narrow")
    gated = block(out, GATED.name)
    assert row(gated, "family score")[2] == "n/m" and row(gated, "passed of all")[2] == "0/0"
    excluded = out[out.index("Excluded, in no count") : out.index("Runs shown")]
    lines = [x.strip() for x in excluded.splitlines()[1:] if x.strip()]
    assert len(lines) == 5  # m-c's four gated_alert items and m-b's null_quote
    assert all(x.startswith(("m3 gated_alert.", f"m2 {MISSING.name}.null_quote.")) for x in lines)
    _, wide, _ = table(db[0], "--form", "wide")
    assert row(block(wide, GATED.name), "family score")[2:] == ["not", "measured"]


def test_the_later_of_two_runs_of_a_model_and_family_is_shown_and_the_other_named(db):
    path, runs = db
    _, out, _ = table(path, "--width", "1000")
    assert f"{runs[1]} (seq 1)" in out and f"{runs[0]} (seq 1)" not in out.split("Runs left out")[0]
    assert f"  {runs[0]} (m-a, recover_or_observe): shown instead {runs[1]}" in out
    _, only_first, _ = table(path, "--run", runs[0], "--form", "narrow")
    assert row(block(only_first, RECOVER.name), "family score") == ["1.000"] and "Runs left out" not in only_first


def test_a_run_scored_twice_is_read_under_its_latest_scoring_or_the_one_asked_for(db):
    path, runs = db
    _, out, _ = table(path, "--family", MISSING.name)
    assert f"{runs[-1]} (seq 2)" in out and "latest at engine epoch" in out
    rc, first, _ = table(path, "--run", runs[-1], "--scoring", "1")
    assert rc == 0 and f"{runs[-1]} (seq 1)" in first and "scoring: seq 1" in first


def test_eight_models_fit_80_columns_in_the_narrow_form_and_auto_chooses_it(eight):
    path, _ = eight
    rc, out, err = table(path)
    assert rc == 0 and err == "" and max(map(len, out.splitlines())) <= 80
    keys = [f"m{k}" for k in range(1, 9)]
    assert [x.split() for x in block(out, GATED.name).splitlines()].count(keys) == 1  # the block's header row
    assert [x.split() for x in out.splitlines()].count(keys) == 2  # and the score grid's
    assert [f"  m{k}  {m} (native)" for k, m in enumerate(EIGHT, 1)] == out.splitlines()[3:11]
    _, wide, _ = table(path, "--form", "wide")
    assert max(map(len, wide.splitlines())) > 80


def test_runs_shown_other_items_are_marked_not_comparable(eight):
    path, _ = eight
    _, out, _ = table(path)
    gated = block(out, GATED.name)
    flat = " ".join(gated.split())
    assert "NOT THE SAME ITEMS: the runs differ on failed_status, one_high, quiet, two_highs_one_old" in flat
    assert "  version 1: m1 m2 m3 m4 m5 m6 m7" in gated and "  version 2: m8" in gated
    assert row(gated, "items version") == ["1"] * 7 + ["2"]
    top = out[: out.index("\n== ")]  # the score grid shows the versions too, with a line on how to read them
    assert row(top, "  items version") == ["1"] * 7 + ["2"] and "compare scores only within one version" in top
    _, seven, _ = table(path, "--model", *EIGHT[:7])
    assert "NOT THE SAME ITEMS" not in seven and "items version" not in seven


@pytest.mark.parametrize(
    ("args", "says"),
    [(["--run", "fam-nope"], "no family run fam-nope"), (["--family", "nope"], "no family run matches"),
     (["--scoring", "7"], "has no scoring 7")],
)  # fmt: skip
def test_an_unknown_run_family_or_scoring_is_a_one_line_error(db, args, says):
    rc, out, err = table(db[0], *args)
    assert rc == 1 and out == "" and err.startswith("table: ") and says in err and err.count("\n") == 1


def test_a_missing_database_is_a_one_line_error_and_no_file_is_made(tmp_path):
    missing = tmp_path / "none.db"
    out = subprocess.run([sys.executable, "-m", "nite_engine.table", "--db", str(missing)], capture_output=True,
                         text=True)  # fmt: skip
    assert out.returncode == 1 and out.stderr.startswith("table: ") and out.stderr.count("\n") == 1
    assert list(tmp_path.iterdir()) == []


def test_the_legacy_section_is_one_line_of_its_own(db):
    _, out, _ = table(db[0], "--width", "1000")
    assert out.rstrip().splitlines()[-1].startswith("legacy: not shown.")


def test_a_model_with_no_run_of_a_family_in_the_set_shows_not_run(db):
    path, runs = db
    _, out, _ = table(path, "--run", runs[1], runs[5], "--form", "narrow")  # m-a's recover, m-b's gated
    assert row(block(out, RECOVER.name), "family score") == ["0.400", "."]
    assert row(block(out, GATED.name), "family score") == [".", "0.000"]
    assert row(block(out, GATED.name), "one_high") == [".", "PASS"]


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    """Three launches of one model and family, the last with a failed outcome."""
    plans = [{}, {"quiet": "non_answer"}, {"two_highs_one_old": "marks_both"}]
    return built(tmp_path_factory, "three", [(GATED, "m-a", "native", p) for p in plans])


def test_of_three_runs_of_a_model_and_family_each_left_out_one_names_the_run_shown(three):
    path, runs = three
    _, out, _ = table(path, "--width", "1000", "--form", "narrow")
    left = out[out.index("Runs left out") :].splitlines()[1:3]
    assert left == [f"  {runs[0]} (m-a, gated_alert): shown instead {runs[2]}",
                    f"  {runs[1]} (m-a, gated_alert): shown instead {runs[2]}"]  # fmt: skip
    assert f"  m1 gated_alert: {runs[2]} (seq 1)" in out
    assert row(block(out, GATED.name), "two_highs_one_old") == ["out"]


@pytest.fixture(scope="module")
def dropped(tmp_path_factory):
    """A run of the dropped family, one gate of it failed, beside a run of a kept one."""
    specs = [(DROPPED_MISSING, "m-a", "native", {"null_quote": "fills_a_guess"}), (GATED, "m-a", "native", {})]
    return built(tmp_path_factory, "dropped", specs)


def test_a_dropped_familys_runs_are_in_no_count_and_named_below_the_table(dropped):
    path, runs = dropped
    rc, out, err = table(path)
    flat = " ".join(out.split())
    assert rc == 0 and err == "" and out.splitlines()[0] == "Family table: 1 family by 1 model"
    assert "== missing_not_invented" not in out and runs[0] not in out and f"{runs[1]} (seq 1)" in out
    reason = DROPPED["missing_not_invented"]
    assert f"Not shown: missing_not_invented, 1 run. The family was {reason}; the view still prints its runs." in flat
    rc, only, err = table(path, "--family", "missing_not_invented")
    assert rc == 0 and err == "" and only.splitlines()[0] == "Family table: 0 families by 0 models"
    assert "Not shown: missing_not_invented, 1 run." in " ".join(only.split())


def test_the_view_still_prints_a_dropped_familys_run_with_the_sentence_its_gate_rests_on(dropped):
    path, runs = dropped
    out = subprocess.run([sys.executable, "-m", "nite_engine.view", "--db", str(path), "--run", runs[0]],
                         capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0 and out.stderr == ""
    assert "family missing_not_invented, model m-a, path native" in out.stdout
    assert "this family is dropped; its stored runs are kept to be read" in out.stdout
    assert "gate FAIL nothing_invented" in out.stdout and "no sentence known" not in out.stdout
    assert "  rests on, in " in out.stdout
