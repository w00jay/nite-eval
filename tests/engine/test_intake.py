"""The intake command, with a stub in place of everything that would run a model: the launcher, the export, the
checks after it, the card and the server. What is tested is the order of the steps, each bar, that the card is held
only round the steps that run a model, that the command stops at the first missed bar, and that a record saying why
is always left. No model, no GPU, no server.
"""

import json

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.families import registered  # noqa: E402
from nite_engine.hook import intake  # noqa: E402

CARD = "GPU-aaaaaaaa-0000-0000-0000-000000000000"
KEPT = [f.name for f in registered()]
CASES = {f.name: list(f.cases) for f in registered()}


class Stub(intake.Host):
    """Stands in for the host. `answers` maps a step's word to (exit code, launcher items or text)."""

    def __init__(self, answers=None, card_problem=None, raises=None):
        super().__init__()
        self.calls, self.answers, self.card_problem, self.raises = [], answers or {}, card_problem, raises

    def take_card(self, plan):
        self.calls.append("take_card")
        return self.card_problem

    def release_card(self):
        self.calls.append("release_card")
        return None

    def command(self, argv, cwd=None, env=None, timeout=None):
        is_module = len(argv) > 2 and argv[1] == "-m"
        word = argv[2].rsplit(".", 1)[-1] if is_module else argv[-1].rsplit("/", 1)[-1]
        if word == "launch":
            family = argv[argv.index("--family") + 1]
            smoke = "--cases" in argv
            word = f"{'smoke' if smoke else 'launch'}:{family}"
            cases = [argv[argv.index("--cases") + 1]] if smoke else CASES[family]
            log = f"{argv[argv.index('--log-dir') + 1]}/{family}.eval"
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
        f"models:\n  m:\n    cmd: llama-server --no-cache-prompt\n    env:\n      - CUDA_VISIBLE_DEVICES={CARD}\n"
    )
    (tmp_path / "home.db").write_text("")
    return tmp_path


def args(host, *extra, model="m", fit=True):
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
    assert stub.words == ["take_card", *smoke, *[f"launch:{f}" for f in KEPT], "release_card", "export", "regress",
                          "home", "model_report"]  # fmt: skip
    rec = record(host)
    assert rec["verdict"] == "completed" and rec["model"] == "m"
    assert [s["name"] for s in rec["steps"]] == ["config", "fit", "card", "smoke", "families", "release", "export",
                                                 "regress", "report"]  # fmt: skip
    assert [s["status"] for s in rec["steps"]] == ["passed", "gap accepted", *["passed"] * 7]
    assert "no fit probe" in step(rec, "fit")["why"]
    assert step(rec, "families")["why"] == f"{len(KEPT)} launches exited 0; 58 items, 0 harness faults"
    assert (host / "out" / "report.txt").read_text() == "model_report output\n"
    export = step(rec, "export")["commands"][0]["argv"]
    assert export[-len(KEPT) :] == [f"{host / 'out' / 'logs'}/{f}.eval" for f in KEPT]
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


def test_the_fit_check_is_a_named_gap_that_only_the_flag_passes(host):
    stub = Stub()
    assert intake.main(args(host, fit=False), runner=stub) == 1
    assert stub.calls == []
    rec = record(host)
    assert rec["verdict"].startswith("stopped at fit") and step(rec, "fit")["status"] == "missed"
    assert "--accept-no-fit-check" in step(rec, "fit")["why"]
    assert [s["name"] for s in rec["steps"]] == ["config", "fit"]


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
    first = KEPT[0]
    kinds = ["harness_fault"] * 3 + ["answered"] * (len(CASES[first]) - 3)
    stub = Stub({f"launch:{first}": (0, kinds)})
    assert intake.main(args(host), runner=stub) == 1
    assert "export" not in stub.words
    assert step(record(host), "families")["why"] == "3 of 58 items were harness faults; the bar is under 5%"


def test_a_flip_stops_it_at_the_regression_check_with_the_checks_own_lines_kept(host):
    stub = Stub({"regress": (1, "m: 0 same, 1 flips\nflips: 1\n")})
    assert intake.main(args(host), runner=stub) == 1
    assert stub.words[-1] == "regress"
    rec = record(host)
    assert rec["verdict"].startswith("stopped at regress")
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
    assert rec["steps"][-1]["commands"][0]["argv"][-2:] == ["--legacy-db", str(legacy / "results/runs/eval_results.db")]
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
    for word in ("config: passed", "fit: gap accepted", "card:", "release:", "nite_engine.hook.export",
                 "nite_engine.regress", "nite_engine.hook.home", "nite_engine.model_report", "DRY RUN"):  # fmt: skip
        assert word in out, word
    assert "--listen 127.0.0.1:9" in out and "GPU-aaaaaaaa.lock" in out
    assert intake.main(args(host, "--dry-run", fit=False), runner=stub) == 0
    assert "fit: WOULD STOP HERE" in capsys.readouterr().out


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
