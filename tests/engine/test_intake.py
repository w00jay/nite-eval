"""The intake command, with a stub in place of everything that would run a model: the launcher, the export, the
checks after it, the card and the server. What is tested is the order of the steps, each bar, that the card is held
only round the steps that run a model, that the command stops at the first missed bar, and that a record saying why
is always left. No model, no GPU, no server.
"""

import hashlib
import json
import subprocess

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.families import registered  # noqa: E402
from nite_engine.hook import intake, intake_host, intake_record  # noqa: E402
from nite_eval import gpu_check as gpu  # noqa: E402

CARD = "GPU-aaaaaaaa-0000-0000-0000-000000000000"
KEPT = [f.name for f in registered()]
CASES = {f.name: list(f.cases) for f in registered()}
SMOKED = dict(intake.SMOKE)
N = sum(len(c) for c in CASES.values())
FITS = {
    "loaded": True,
    "load_seconds": 12.5,
    "used_mib_at_load": 19000,
    "total_mib": 24576,
    "headroom_mib": 5300,
    "on_card": 1,
    "elsewhere": [],
}


class Stub(intake.Host):
    """Stands in for the host. `answers` maps a step's word to (exit code, launcher items or text)."""

    def __init__(self, answers=None, card_problem=None, raises=None, slow=None, fit=None):
        super().__init__()
        self.fit = fit or FITS
        self.calls, self.answers, self.card_problem, self.raises = [], answers or {}, card_problem, raises
        self.slow, self.timeouts, self.cases = slow, [], {}

    def take_card(self, plan):
        self.calls.append("take_card")
        return self.card_problem

    def release_card(self):
        self.calls.append("release_card")
        return None

    def measure_fit(self, plan, timeout):
        self.calls.append("measure_fit")
        self.fit_asked = (plan["model"], timeout)
        if self.raises == "measure_fit":
            raise RuntimeError("the host broke")
        return dict(self.fit)

    def command(self, argv, cwd=None, env=None, timeout=None):
        is_module = len(argv) > 2 and argv[1] == "-m"
        word = argv[2].rsplit(".", 1)[-1] if is_module else argv[-1].rsplit("/", 1)[-1]
        if word == "launch":
            family = argv[argv.index("--family") + 1]
            smoke = argv[argv.index("--log-dir") + 1].endswith("smoke-logs")
            word = f"{'smoke' if smoke else 'launch'}:{family}"
            cases = argv[argv.index("--cases") + 1 : argv.index("--model")] if "--cases" in argv else CASES[family]
            self.cases[word] = cases
            log = f"{argv[argv.index('--log-dir') + 1]}/{family}.eval"
            self.timeouts.append(timeout)
            if self.slow == word:
                raise subprocess.TimeoutExpired(argv, timeout or 0)
            rc, kinds = self.answers.get(word, (0, None))
            kinds = kinds or ["answered"] * len(cases)
            items = [{"item_id": f"{family}.{c}.p1", "kind": k, "passed": True if k == "answered" else None}
                     for c, k in zip(cases, kinds, strict=True)]  # fmt: skip
            out = json.dumps({"status": "success" if rc == 0 else "error", "log": log, "items": items})
        else:
            rc, out = self.answers.get(word, (0, f"{word} output\n"))
        self.calls.append((word, cwd, env))
        if self.raises == word:
            raise RuntimeError("the host broke")
        return rc, out

    @property
    def words(self):
        return [c if isinstance(c, str) else c[0] for c in self.calls]


@pytest.fixture
def host(tmp_path):
    """A config naming model `m`, a swap config pinning it to the card with the cache off, and the arguments."""
    (tmp_path / "eval.yaml").write_text(
        "target:\n  base_url: http://127.0.0.1:9\n  llama_swap_config: swap.yaml\nmodels:\n  - name: m\n  - name: n\n"
    )
    (tmp_path / "swap.yaml").write_text(
        "models:\n  m:\n    cmd: llama-server --ctx-size 65536 --no-cache-prompt\n"
        f"    env:\n      - CUDA_VISIBLE_DEVICES={CARD}\n"
    )
    (tmp_path / "home.db").write_text("")
    return tmp_path


def args(host, *extra, model="m", fit=False):
    base = ["--model", model, "--path", "native", "--out", str(host / "out"), "--config", str(host / "eval.yaml"),
            "--swap-config", str(host / "swap.yaml"), "--swap-bin", "/bin/true", "--gpu-uuid", CARD,
            "--home", str(host / "home.db")]  # fmt: skip
    return base + (["--accept-no-fit-check"] if fit else []) + list(extra)


def record(host):
    return json.loads((host / "out" / "intake.json").read_text())


def step(rec, name):
    return next(s for s in rec["steps"] if s["name"] == name)


def test_a_whole_intake_runs_the_steps_in_order_and_holds_the_card_only_round_the_model(host, monkeypatch):
    monkeypatch.chdir(host)
    stub = Stub()
    assert intake.main(args(host), runner=stub) == 0
    smoke = [f"smoke:{f}" for f, _ in intake.SMOKE]
    assert stub.words == ["take_card", "measure_fit", *smoke, *[f"launch:{f}" for f in KEPT], "release_card", "export",
                          "regress", "home", "model_report"]  # fmt: skip
    rec = record(host)
    assert rec["verdict"] == "completed" and rec["model"] == "m"
    assert [s["name"] for s in rec["steps"]] == ["config", "card", "fit", "smoke", "families", "release", "export",
                                                 "regress", "report"]  # fmt: skip
    assert [s["status"] for s in rec["steps"]] == ["passed"] * 9
    assert step(rec, "families")["why"] == (
        f"{len(KEPT)} launches exited 0; 58 items, 5 of them from the smoke step, 0 harness faults"
    )
    assert (host / "out" / "report.txt").read_text().startswith("model_report output\n")
    export = step(rec, "export")["commands"][0]["argv"]
    logs = [f"{host / 'out' / 'smoke-logs'}/{f}.eval" for f in SMOKED] + [
        f"{host / 'out' / 'logs'}/{f}.eval" for f in KEPT
    ]
    assert export[-len(logs) :] == logs
    assert all(c["exit"] == 0 for s in rec["steps"] for c in s["commands"])


def test_a_model_the_config_does_not_name_is_refused_with_the_missing_entry_and_nothing_starts(host):
    stub = Stub()
    assert intake.main(args(host, model="new-model"), runner=stub) == 1
    assert stub.calls == []
    rec = record(host)
    assert rec["verdict"].startswith("stopped at config")
    why = step(rec, "config")["why"]
    assert "no entry `- name: new-model` under `models:`" in why and str(host / "eval.yaml") in why
    assert "no entry `new-model:` under `models:`" in why and str(host / "swap.yaml") in why


def test_a_swap_entry_with_the_cache_on_or_on_another_card_is_refused(host):
    (host / "swap.yaml").write_text(
        "models:\n  m:\n    cmd: llama-server\n    env:\n      - CUDA_VISIBLE_DEVICES=GPU-bbbbbbbb-1111\n"
    )
    stub = Stub()
    assert intake.main(args(host), runner=stub) == 1 and stub.calls == []
    why = step(record(host), "config")["why"]
    assert "--no-cache-prompt" in why and "pins CUDA_VISIBLE_DEVICES=GPU-bbbbbbbb-1111" in why


def test_the_fit_step_loads_the_model_once_on_the_card_and_records_what_the_load_took(host):
    stub = Stub()
    assert intake.main(args(host), runner=stub) == 0
    assert stub.words[:3] == ["take_card", "measure_fit", f"smoke:{intake.SMOKE[0][0]}"]
    assert stub.words.count("measure_fit") == 1 and stub.fit_asked == ("m", 600.0)
    rec = record(host)
    assert rec["fit"] == FITS | {"context": 65536}
    assert step(rec, "fit") | {"at": 0} == {
        "name": "fit", "status": "passed", "at": 0, "commands": [],
        "why": "loaded in 12.5 s at context 65536; 19000 MiB used and 5300 of 24576 MiB free on the card as the load "
               "returned (a reading at load, not the run's peak); nothing started on another card",
    }  # fmt: skip
    report = next(c for c in step(rec, "report")["commands"] if "nite_engine.model_report" in c["argv"])["argv"]
    assert report[-2] == "--fit" and report[-1] == "measured at intake, by one load: " + step(rec, "fit")["why"]
    assert "fit at intake" not in (host / "out" / "report.txt").read_text()  # the page states the fit once, itself


@pytest.mark.parametrize(
    ("fit", "why"),
    [
        ({"loaded": False, "error": "m did not load at http://127.0.0.1:9/v1"},
         "the model did not load: m did not load at http://127.0.0.1:9/v1"),
        (FITS | {"elsewhere": [{"pid": 77, "card": "GPU-bbbbbbbb", "mib": 2048}]},
         "1 process started on another card during the load: PID 77 on GPU-bbbbbbbb, 2048 MiB"),
        (FITS | {"on_card": 0, "used_mib_at_load": 0}, "no process computes on the card after the load"),
    ],
)  # fmt: skip
def test_a_load_that_fails_or_lands_elsewhere_stops_the_intake_at_fit_with_the_card_released(host, fit, why):
    stub = Stub(fit=fit)
    assert intake.main(args(host), runner=stub) == 1
    assert stub.words == ["take_card", "measure_fit", "release_card"]
    rec = record(host)
    assert rec["verdict"] == f"stopped at fit: {why}"
    assert step(rec, "fit")["status"] == "missed" and step(rec, "release")["status"] == "passed"
    assert rec["fit"]["context"] == 65536


def test_the_old_flag_is_still_taken_and_changes_nothing(host, capsys):
    stub = Stub()
    assert intake.main(args(host, fit=True), runner=stub) == 0
    assert "measure_fit" in stub.words and step(record(host), "fit")["status"] == "passed"
    assert "--accept-no-fit-check is no longer needed" in capsys.readouterr().out


def test_a_host_that_breaks_in_the_fit_step_is_recorded_there(host):
    stub = Stub(raises="measure_fit")
    assert intake.main(args(host), runner=stub) == 1
    assert stub.words[-1] == "release_card"
    assert record(host)["verdict"] == "stopped at fit: RuntimeError: the host broke"


def test_a_card_that_cannot_be_taken_stops_it_before_any_launch(host):
    stub = Stub(card_problem="card lock held: GPU-aaaaaaaa is in use by another job")
    assert intake.main(args(host), runner=stub) == 1
    assert stub.words == ["take_card", "release_card"]
    assert "card lock held" in step(record(host), "card")["why"]


def test_smoke_items_mostly_without_a_verdict_stop_it_and_the_card_is_released(host):
    faults = {f"smoke:{f}": (0, ["harness_fault"]) for f, _ in intake.SMOKE[:3]}
    stub = Stub(faults)
    assert intake.main(args(host), runner=stub) == 1
    assert stub.words[-1] == "release_card" and not any(w.startswith("launch:") for w in stub.words)
    rec = record(host)
    assert rec["verdict"].startswith("stopped at smoke")
    assert step(rec, "smoke")["why"] == "2 of 5 smoke items ended with a verdict; the bar is more than half"
    assert step(rec, "release")["status"] == "passed"
    two = Stub({f"smoke:{f}": (0, ["harness_fault"]) for f, _ in intake.SMOKE[:2]})
    assert intake.main(args(host)[:5] + [str(host / "out2")] + args(host)[6:], runner=two) == 0


def test_a_family_launch_that_fails_stops_it_there(host):
    third = KEPT[2]
    stub = Stub({f"launch:{third}": (2, None)})
    assert intake.main(args(host), runner=stub) == 1
    assert stub.words[-2:] == [f"launch:{third}", "release_card"] and "export" not in stub.words
    rec = record(host)
    assert rec["verdict"].startswith("stopped at families")
    assert step(rec, "families")["why"] == f"the launch of {third} exited 2"


def test_harness_faults_at_5_percent_or_more_stop_it_after_the_families(host):
    first = next(f for f in KEPT if f not in SMOKED)
    kinds = ["harness_fault"] * 3 + ["answered"] * (len(CASES[first]) - 3)
    stub = Stub({f"launch:{first}": (0, kinds)})
    assert intake.main(args(host), runner=stub) == 1
    assert "export" not in stub.words
    assert step(record(host), "families")["why"] == "3 of 58 items were harness faults; the bar is under 5%"
    assert record(host)["items"] == {"run": 58, "with_verdict": 55, "passed": 55, "harness_faults": 3}


def test_a_flip_stops_it_at_the_regression_check_with_the_checks_own_lines_kept(host):
    stub = Stub({"regress": (1, "m: 0 same, 1 flips\nverdicts lost: 2\nflips: 1\n")})
    assert intake.main(args(host), runner=stub) == 1
    assert stub.words[-1] == "regress"
    assert record(host)["verdict"] == "stopped at regress: verdicts lost: 2; flips: 1; see regress.txt"
    assert (host / "out" / "regress.txt").read_text().endswith("flips: 1\n")


def test_without_a_home_the_regression_check_is_skipped_and_said(host):
    stub = Stub()
    a = args(host)
    del a[a.index("--home") : a.index("--home") + 2]
    assert intake.main(a, runner=stub) == 0 and "regress" not in stub.words
    assert step(record(host), "regress")["status"] == "skipped"


def test_the_legacy_tasks_run_once_after_the_card_is_released_and_the_report_is_made_again(host):
    legacy = host / "main"
    (legacy / "scripts").mkdir(parents=True)
    (legacy / "scripts" / "run_nightly.sh").write_text("")
    stub = Stub()
    assert intake.main(args(host, "--legacy-dir", str(legacy)), runner=stub) == 0
    assert stub.words[-3:] == ["model_report", "run_nightly.sh", "model_report"]
    assert stub.words.index("release_card") < stub.words.index("run_nightly.sh")
    word, cwd, env = stub.calls[-2]
    assert cwd == str(legacy) and env == {"NITE_MODELS": "m"}
    rec = record(host)
    assert [s["name"] for s in rec["steps"]][-2:] == ["legacy", "report with legacy"]
    again = rec["steps"][-1]["commands"][0]["argv"]
    assert again[again.index("--legacy-db") + 1] == str(legacy / "results/runs/eval_results.db") and "--fit" in again
    missing = Stub()
    a = args(host, "--legacy-dir", str(host / "nowhere"))
    a[5] = str(host / "out2")
    assert intake.main(a, runner=missing) == 1 and missing.calls == []


def test_a_dry_run_prints_every_launch_runs_none_and_writes_nothing(host, capsys):
    stub = Stub()
    assert intake.main(args(host, "--dry-run"), runner=stub) == 0
    out = capsys.readouterr().out
    assert stub.calls == [] and not (host / "out").exists()
    launches = [x for x in out.splitlines() if "nite_engine.hook.launch" in x]
    assert len(launches) == len(intake.SMOKE) + len(KEPT)
    assert all("--model m --path native" in x for x in launches)
    for word in ("config: passed", "fit: load m once", "card:", "release:", "nite_engine.hook.export",
                 "nite_engine.regress", "nite_engine.hook.home", "nite_engine.model_report", "DRY RUN"):  # fmt: skip
        assert word in out, word
    assert "--listen 127.0.0.1:9" in out and "GPU-aaaaaaaa.lock" in out
    assert out.index("card:") < out.index("fit: load m once") < out.index("smoke:")


def test_a_record_is_left_and_the_card_released_when_the_host_breaks(host):
    stub = Stub(raises=f"launch:{KEPT[1]}")
    assert intake.main(args(host), runner=stub) == 1
    assert stub.words[-1] == "release_card"
    rec = record(host)
    assert rec["verdict"] == "stopped at families: RuntimeError: the host broke"


def test_an_out_folder_that_exists_is_refused(host, capsys):
    (host / "out").mkdir()
    assert intake.main(args(host), runner=Stub()) == 2
    assert "already exists" in capsys.readouterr().err


def test_no_smoke_item_is_run_a_second_time_and_every_kept_item_is_still_run_once(host):
    stub = Stub()
    assert intake.main(args(host), runner=stub) == 0
    ran = [f"{w.split(':')[1]}.{c}" for w, cases in stub.cases.items() for c in cases]
    assert len(ran) == len(set(ran)) == N == 58
    for family, case in intake.SMOKE:
        assert stub.cases[f"smoke:{family}"] == [case]
        assert stub.cases[f"launch:{family}"] == [c for c in CASES[family] if c != case]
    assert stub.cases[f"launch:{KEPT[-1]}"] == CASES[KEPT[-1]] or KEPT[-1] in SMOKED


def test_each_step_is_printed_as_it_starts_and_ends_with_progress_inside_the_families(host, capsys):
    seen = []

    class Watching(Stub):
        def command(self, argv, cwd=None, env=None, timeout=None):
            seen.append(json.loads((host / "out" / "intake.json").read_text()))
            return super().command(argv, cwd=cwd, env=env, timeout=timeout)

    assert intake.main(args(host), runner=Watching()) == 0
    out = capsys.readouterr().out.splitlines()
    said = [x.split(" ", 1)[1] for x in out[:-1]]  # each line begins with the time; the last is the verdict
    for name in ("config", "card", "fit", "smoke", "families", "release", "export", "regress", "report"):
        started, ended = said.index(f"{name}: started"), next(i for i, x in enumerate(said) if x.startswith(f"{name}: "
                                                              ) and not x.endswith("started"))  # fmt: skip
        assert started < ended, name
    assert (
        f"families: launch 3 of {len(KEPT)}, {KEPT[2]}: exit 0, {len(CASES[KEPT[2]]) - (KEPT[2] in SMOKED)} items"
        in said
    )
    assert out[-1] == "completed"
    second = intake.SMOKE[1][0]
    assert said.index(f"smoke: launch 2 of 5, {second}: running") < said.index(
        f"smoke: launch 2 of 5, {second}: exit 0, 1 items"
    )
    # the record on disk already says what is going on while a launch runs
    during = seen[len(intake.SMOKE) + 1]
    assert during["verdict"] == "running" and during["doing"].startswith(f"families: launch 2 of {len(KEPT)}")
    assert [s["name"] for s in during["steps"]] == ["config", "card", "fit", "smoke"]


def test_the_record_holds_the_server_command_the_baseline_the_passed_count_and_the_regression_line(host):
    (host / "home.db").write_text("the baseline")
    stub = Stub({"regress": (0, "Regression check: x against y\nm: 58 same, 0 flips, 0 new\nflips: 0\n")})
    assert intake.main(args(host), runner=stub) == 0
    rec = record(host)
    assert rec["swap"] == ["/bin/true", "--config", str(host / "swap.yaml"), "--listen", "127.0.0.1:9"]
    want = {"path": str(host / "home.db"), "sha256": hashlib.sha256(b"the baseline").hexdigest()}
    assert rec["baseline"] == want
    assert rec["items"] == {"run": 58, "with_verdict": 58, "passed": 58, "harness_faults": 0}
    assert rec["regression"] == "m: 58 same, 0 flips, 0 new"


def test_the_page_names_the_baseline_it_was_checked_against(host):
    (host / "home.db").write_text("the baseline")
    stub = Stub({"regress": (0, "m: 58 same, 0 flips\nflips: 0\n")})
    assert intake.main(args(host), runner=stub) == 0
    page = (host / "out" / "report.txt").read_text()
    assert page.startswith("model_report output\n") and "== Checked against" in page
    assert f"baseline: {host / 'home.db'}" in page and record(host)["baseline"]["sha256"] in page
    assert "m: 58 same, 0 flips" in page and "this run alone" in page
    none = Stub()
    a = args(host)
    del a[a.index("--home") : a.index("--home") + 2]
    a[5] = str(host / "out2")
    assert intake.main(a, runner=none) == 0
    assert "no baseline was given" in (host / "out2" / "report.txt").read_text()
    assert json.loads((host / "out2" / "intake.json").read_text())["baseline"] is None


def test_the_time_on_the_card_has_a_cap_of_its_own_and_reaching_it_stops_the_run_with_the_card_released(host):
    stub = Stub(slow=f"launch:{KEPT[1]}")
    assert intake.main(args(host, "--card-minutes", "30"), runner=stub) == 1
    assert stub.words[-1] == "release_card" and "export" not in stub.words
    assert record(host)["verdict"] == "stopped at families: the cap of 30 minutes on the card was reached"
    assert all(0 < t <= 30 * 60 for t in stub.timeouts)  # no command may outlast what is left of the cap
    spent = Stub()
    a = args(host, "--card-minutes", "0")
    a[5] = str(host / "out2")
    assert intake.main(a, runner=spent) == 1
    assert spent.words == ["take_card", "release_card"]
    assert json.loads((host / "out2" / "intake.json").read_text())["verdict"].startswith("stopped at fit: the cap")


def test_a_time_estimate_from_the_baseline_is_printed_at_the_start_or_said_to_be_missing(host, capsys, monkeypatch):
    assert intake.main(args(host), runner=Stub()) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert "estimate: none" in first and "cap on the card 180 minutes" in first
    monkeypatch.setattr(intake_record, "stored_seconds", lambda home, model: (2880.0, 58))
    a = args(host)
    a[5] = str(host / "out2")
    assert intake.main(a, runner=Stub()) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert (
        "estimate: about 48 minutes of items (58 items, by the baseline's stored times for m), plus the load" in first
    )
    assert json.loads((host / "out2" / "intake.json").read_text())["estimate_minutes"] == 48
    assert (
        intake.main(args(host, "--dry-run")[:5] + [str(host / "out3")] + args(host, "--dry-run")[6:], runner=Stub())
        == 0
    )
    assert "estimate: about 48 minutes" in capsys.readouterr().out


def test_the_release_says_so_when_the_card_is_not_clear_after_the_server_has_gone(monkeypatch):
    h = intake_host.Host()
    h.uuid = CARD
    monkeypatch.setattr(intake_host, "CLEAR_WAIT", 0.0)
    monkeypatch.setattr(h, "_computing", lambda uuid: [4242])
    assert h.release_card() == f"the card is not clear after the release: processes [4242] still compute on {CARD}"
    monkeypatch.setattr(h, "_computing", lambda uuid: [])
    assert h.release_card() is None


def test_the_host_reads_the_load_and_the_card_from_the_driver_and_names_what_started_elsewhere(monkeypatch):
    other = "GPU-bbbbbbbb-1111-1111-1111-111111111111"
    procs = [[gpu.Process(5, other, 900, "old")], [gpu.Process(5, other, 900, "old"), gpu.Process(9, CARD, 19000, "s"),
                                                   gpu.Process(11, other, 2048, "s")]]  # fmt: skip
    monkeypatch.setattr(intake_host.gpu_check, "list_compute_processes", lambda: procs.pop(0))
    monkeypatch.setattr(intake_host.gpu_check, "list_gpus", lambda: [gpu.Gpu(1, CARD, "card", 24576, 19276)])
    monkeypatch.setattr(intake_host, "load", lambda name, base, timeout: 12.54)
    plan = {"model": "m", "gpu_uuid": CARD, "base_v1": "http://127.0.0.1:9/v1"}
    assert intake_host.Host().measure_fit(plan, 600.0) == FITS | {
        "elsewhere": [{"pid": 11, "card": "GPU-bbbbbbbb", "mib": 2048}]
    }

    def fails(name, base, timeout):
        raise intake_host.LoadError("m did not load")

    monkeypatch.setattr(intake_host, "load", fails)
    monkeypatch.setattr(intake_host.gpu_check, "list_compute_processes", list)
    assert intake_host.Host().measure_fit(plan, 600.0) == {"loaded": False, "error": "m did not load"}


def test_the_record_holds_the_minutes_the_card_was_held_and_each_items_verdict(host):
    assert (
        intake.main(args(host), runner=Stub({"launch:gated_alert": (0, ["answered", "does_not_fit", "answered"])})) == 0
    )
    rec = record(host)
    held = rec["card"]["held_minutes"]
    assert isinstance(held, float) and held == round(held, 2) and rec["card"]["loads"] is None
    assert len(rec["results"]) == 58 and set(rec["results"].values()) == {"pass", "does_not_fit"}
    assert rec["card_minutes"] == 180  # the cap, as before; what was used is under `card`


def test_the_load_count_is_read_from_llama_swaps_own_log(tmp_path):
    assert intake_record.loads(tmp_path) is None
    (tmp_path / "llama-swap.log").write_text(
        "llama-swap listening on http://127.0.0.1:9\n"
        "[INFO] <m> Health check passed on http://localhost:5805/health\n"
        '[INFO] Request 127.0.0.1 "POST /v1/chat/completions HTTP/1.1" 200\n'
        "[INFO] <m> Health check passed on http://localhost:5806/health\n"
    )
    assert intake_record.loads(tmp_path) == 2
