"""The nightly, with the intake's stub in place of everything that would run a model. What is tested is how a night
is decided (a changed stack, something missing, or neither), that the plan is printed and a dry run runs nothing,
that the work goes through the intake's own steps, and the one record a night leaves. No model, no GPU, no server.
"""

import json

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.hook import home, intake, intake_record, nightly, nightly_stack  # noqa: E402

from .test_home import GATED, MOVE, add_run, all_pass, item_id  # noqa: E402
from .test_intake import CARD, KEPT, Stub  # noqa: E402

ITEMS = nightly.kept_items()
FIVE = ["gated_alert.quiet", "move_ticket.by_title"]
FIVE_IDS = ["gated_alert.quiet.p1", "move_ticket.by_title.p1"]


@pytest.fixture
def night(tmp_path, monkeypatch):
    """Configs naming models `m` and `n`, a runner file, a nightly config, and a home that holds every kept item of
    both at this tree's hash, each stored as taking 30 seconds."""
    (tmp_path / "eval.yaml").write_text(
        "target:\n  base_url: http://127.0.0.1:9\n  llama_swap_config: swap.yaml\nmodels:\n  - name: m\n  - name: n\n"
    )
    entry = f"    cmd: llama-server --ctx-size 65536 --no-cache-prompt\n    env:\n      - CUDA_VISIBLE_DEVICES={CARD}\n"
    (tmp_path / "swap.yaml").write_text(f"models:\n  m:\n{entry}  n:\n{entry}")
    (tmp_path / "home.db").write_text("")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "runner.py").write_text("one\n")
    (tmp_path / "nightly.yaml").write_text(
        f"anchor:\n  model: m\n  items: {json.dumps(FIVE)}\nmodels:\n  m: native\n  n: text\n"
        "stack:\n  runner: ['src/*.py']\ncard_minutes: 60\nnight_minutes: 480\n"
    )
    state = {"have": {(m, i): v[2] for m in ("m", "n") for i, v in ITEMS.items()}, "driver": "1.0", "clock": 0}
    state["secs"] = dict.fromkeys(state["have"], 30.0)
    monkeypatch.setattr(nightly, "read_home", lambda path: (state["have"], state["secs"]))
    monkeypatch.setattr(nightly_stack, "driver", lambda: state["driver"])

    def tick():
        state["clock"] += 1
        return f"2026-01-01T00:{state['clock'] // 60:02d}:{state['clock'] % 60:02d}+00:00"

    monkeypatch.setattr(nightly, "now", tick)
    monkeypatch.chdir(tmp_path)
    state["dir"] = tmp_path
    return state


def args(night, *extra):
    d = night["dir"]
    return ["--nightly", str(d / "nightly.yaml"), "--home", str(d / "home.db"), "--nights", str(d / "nights"),
            "--config", str(d / "eval.yaml"), "--swap-config", str(d / "swap.yaml"), "--swap-bin", "/bin/true",
            "--gpu-uuid", CARD, *extra]  # fmt: skip


def adopt(night):
    assert nightly.main(args(night, "--adopt-stack"), runner=Stub()) == 0


def records(night):
    return [json.loads(p.read_text()) for p in sorted((night["dir"] / "nights").glob("*/night.json"))]


def launches(out):
    return [x for x in out.splitlines() if "nite_engine.hook.launch" in x]


def test_adopting_the_stack_stores_its_parts_and_runs_nothing(night, capsys):
    stub = Stub()
    assert nightly.main(args(night, "--adopt-stack"), runner=stub) == 0
    stored = json.loads((night["dir"] / "nights" / "stack.json").read_text())
    assert set(stored["parts"]) == {"runner", "server", "llama_swap", "driver", "settings"}
    assert stored["parts"]["driver"] == "1.0" and stored["by"] == "adopted"
    assert stub.calls == [] and records(night) == []
    assert "stack stored" in capsys.readouterr().out


def test_with_the_stack_as_stored_and_nothing_missing_the_night_is_the_anchors_items(night, capsys):
    adopt(night)
    capsys.readouterr()
    stub = Stub()
    assert nightly.main(args(night, "--dry-run"), runner=stub) == 0
    out = capsys.readouterr().out
    assert "case: anchor" in out and "job 1 of 1: m (native), anchor, 2 items, about 1 minute" in out
    got = launches(out)
    assert len(got) == 2 and "--cases quiet" in got[0] and "--cases by_title" in got[1]
    assert all("--model m --path native" in x for x in got)
    assert stub.calls == [] and records(night) == [] and "DRY RUN" in out and "nothing below is run" in out


def test_a_model_the_home_has_nothing_of_gets_its_whole_intake_and_the_anchor_is_not_run(night, capsys):
    adopt(night)
    night["have"] = {k: v for k, v in night["have"].items() if k[0] != "n"}
    assert nightly.main(args(night, "--dry-run"), runner=Stub()) == 0
    out = capsys.readouterr().out
    assert "case: missing" in out and f"job 1 of 1: n (text), new model, {len(ITEMS)} items" in out
    got = launches(out)
    assert len(got) == len(intake.SMOKE) + len(KEPT) and all("--model n --path text" in x for x in got)


def test_a_changed_item_is_run_for_each_model_that_lacks_it_at_the_new_hash_and_nothing_else_is(night, capsys):
    adopt(night)
    night["have"][("m", FIVE_IDS[0])] = "an older hash"
    del night["have"][("n", FIVE_IDS[0])]
    del night["have"][("n", FIVE_IDS[1])]
    assert nightly.main(args(night, "--dry-run"), runner=Stub()) == 0
    out = capsys.readouterr().out
    assert (
        "job 1 of 2: m (native), missing items, 1 item," in out
        and "job 2 of 2: n (text), missing items, 2 items," in out
    )
    got = launches(out)
    assert len(got) == 3 and "--family gated_alert --cases quiet --model m" in got[0]


@pytest.mark.parametrize(("change", "part"), [(None, "no stack is stored"), ("runner", "runner"), ("driver", "driver")])
def test_a_stack_that_changed_or_was_never_stored_means_a_full_pass_of_every_model(night, capsys, change, part):
    if change:
        adopt(night)
    if change == "runner":
        (night["dir"] / "src" / "runner.py").write_text("two\n")
    if change == "driver":
        night["driver"] = "2.0"
    assert nightly.main(args(night, "--dry-run"), runner=Stub()) == 0
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if x.startswith("case:"))
    assert "case: full pass" in line and part in line
    assert ("server" not in line) or not change  # only the part that changed is named
    assert len(launches(out)) == 2 * (len(intake.SMOKE) + len(KEPT))
    assert f"job 2 of 2: n (text), full pass, {len(ITEMS)} items, about {len(ITEMS) // 2} minutes" in out


def test_an_anchor_night_goes_through_the_intakes_steps_and_leaves_one_record(night, capsys):
    adopt(night)
    stub = Stub()
    assert nightly.main(args(night), runner=stub) == 0
    assert stub.words == ["take_card", "measure_fit", "launch:gated_alert", "launch:move_ticket", "release_card",
                          "export", "regress", "home", "model_report"]  # fmt: skip
    assert stub.cases == {"launch:gated_alert": ["quiet"], "launch:move_ticket": ["by_title"]}
    (rec,) = records(night)
    assert rec["case"] == "anchor" and rec["verdict"] == "completed" and rec["stack_changed"] == []
    assert len(rec["home"]["sha256"]) == 64
    (job,) = rec["jobs"]
    assert job["model"] == "m" and job["kind"] == "anchor" and job["items"] == 2 and job["verdict"] == "completed"
    assert job["ran"] == {i: ITEMS[i][2] for i in FIVE_IDS}
    inner = json.loads((night["dir"] / "nights" / job["out"] / "intake.json").read_text())
    assert [s["name"] for s in inner["steps"]] == ["config", "card", "fit", "smoke", "families", "release", "export",
                                                   "regress", "report"]  # fmt: skip
    assert inner["card_minutes"] == 60
    last = capsys.readouterr().out.splitlines()[-1]
    assert ": completed; 1 of 1 jobs completed; 2 items run, 2 passed, 0 without a verdict; " in last


def test_a_flip_on_the_anchor_is_the_nights_verdict_and_its_exit_code(night):
    adopt(night)
    assert nightly.main(args(night), runner=Stub({"regress": (1, "m: 1 same, 1 flips\n  FLIP x\n")})) == 1
    (rec,) = records(night)
    assert rec["verdict"] == "stopped: 1 of 1 jobs did not complete"
    assert rec["jobs"][0]["stopped"] == "regress" and rec["jobs"][0]["regression"] == "m: 1 same, 1 flips"


def test_items_run_on_an_earlier_night_and_not_yet_in_the_home_are_not_run_again(night, capsys):
    adopt(night)
    del night["have"][("n", FIVE_IDS[0])]
    assert nightly.main(args(night), runner=Stub()) == 0
    assert records(night)[0]["jobs"][0]["ran"] == {FIVE_IDS[0]: ITEMS[FIVE_IDS[0]][2]}
    capsys.readouterr()
    assert nightly.main(args(night, "--dry-run"), runner=Stub()) == 0
    out = capsys.readouterr().out
    assert "case: anchor" in out and "1 item run on an earlier night awaits entry into the home" in out


def test_a_full_pass_that_ran_every_item_stores_the_stack_and_one_that_did_not_leaves_it_unstored(night):
    stack = night["dir"] / "nights" / "stack.json"
    assert nightly.main(args(night), runner=Stub({"launch:move_ticket": (1, None)})) == 1
    assert not stack.exists() and records(night)[0]["jobs"][0]["stopped"] == "families"
    assert "ran" not in records(night)[0]["jobs"][0]
    stub = Stub()
    assert nightly.main(args(night), runner=stub) == 0
    assert stub.words.count("take_card") == 2 and stub.words.count("release_card") == 2
    assert json.loads(stack.read_text())["by"] == records(night)[1]["night"]
    assert [j["kind"] for j in records(night)[1]["jobs"]] == ["full pass", "full pass"]
    assert nightly.main(args(night), runner=Stub()) == 0
    assert records(night)[2]["case"] == "anchor"


def test_a_card_that_is_not_released_stops_the_night_and_the_models_after_it_are_not_started(night):
    class Stuck(Stub):
        def release_card(self):  # pyright: ignore[reportIncompatibleMethodOverride]
            self.calls.append("release_card")
            return "llama-swap (PID 1) did not stop in 60s"

    stub = Stuck()
    assert nightly.main(args(night), runner=stub) == 1
    rec = records(night)[0]
    assert rec["jobs"][0]["stopped"] == "release" and rec["jobs"][1]["verdict"].startswith("not started: the card")
    assert stub.words.count("take_card") == 1


def test_a_job_the_nights_minutes_have_no_room_for_is_not_started(night):
    path = night["dir"] / "nightly.yaml"
    path.write_text(path.read_text().replace("night_minutes: 480", "night_minutes: 20"))
    stub = Stub()
    assert nightly.main(args(night), runner=stub) == 1  # a full pass: 29 minutes of items a model
    rec = records(night)[0]
    assert all(j["verdict"].startswith("not started: 20 of the night's 20 minutes") for j in rec["jobs"])
    assert "about 29" in rec["jobs"][1]["verdict"] and stub.calls == [] and len(rec["jobs"]) == 2
    assert not (night["dir"] / "nights" / "stack.json").exists()


@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        ("gated_alert.quiet", "gated_alert.no_such_case", "no_such_case"),
        ("n: text", "n: api", "native or text"),
        ("model: m", "model: z", "anchor"),
        ("'src/*.py'", "'nowhere/*.py'", "no file"),
    ],
)
def test_a_nightly_config_that_cannot_be_run_is_refused_and_says_why(night, capsys, old, new, why):
    path = night["dir"] / "nightly.yaml"
    path.write_text(path.read_text().replace(old, new))
    stub = Stub()
    assert nightly.main(args(night), runner=stub) == 2
    assert why in capsys.readouterr().err and stub.calls == [] and records(night) == []


def test_the_home_is_read_for_each_models_item_hashes_and_stored_seconds(tmp_path):
    add_run(tmp_path / "src" / "a.db", "fam-1", GATED, all_pass(GATED))
    add_run(tmp_path / "src" / "a.db", "fam-2", MOVE, all_pass(MOVE))
    home.build(tmp_path / "home.db", [tmp_path / "src"])
    have, secs = nightly.read_home(tmp_path / "home.db")
    assert set(have) == {("m", item_id(f, c)) for f in (GATED, MOVE) for c in f.cases}
    assert all(have[k] == ITEMS[k[1]][2] for k in have)
    assert set(secs) <= set(have) and all(s >= 0 for s in secs.values())
    one = item_id(GATED, next(iter(GATED.cases)))
    whole, part = (intake_record.stored_seconds(str(tmp_path / "home.db"), "m", only) for only in (None, [one]))
    assert (whole and whole[1], part and part[1]) == (len(secs) or None, 1 if ("m", one) in secs else None)


def test_a_host_that_breaks_while_some_items_run_is_recorded_at_the_families_step(night):
    adopt(night)
    assert nightly.main(args(night), runner=Stub(raises="launch:gated_alert")) == 1
    job = records(night)[0]["jobs"][0]
    assert job["verdict"] == "stopped at families: RuntimeError: the host broke" and "ran" not in job


def test_the_stacks_parts_follow_the_server_its_libraries_the_swap_binary_and_the_models_settings(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(nightly_stack, "driver", lambda: "1.0")
    for name in ("bin/llama-server", "bin/libllama.so", "bin/llama-swap", "src/a.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(name)
    swap = tmp_path / "swap.yaml"
    swap.write_text(f"models:\n  m:\n    cmd: env A=1 {tmp_path}/bin/llama-server -m {tmp_path}/m.gguf --ctx-size 8\n")
    cfg = tmp_path / "eval.yaml"
    cfg.write_text("models:\n  - name: m\n    chat_template_kwargs: {enable_thinking: false}\n  - name: other\n")

    def parts():
        return nightly_stack.fingerprint(["src/*.py"], tmp_path, swap, str(tmp_path / "bin/llama-swap"), cfg, ["m"])

    first = parts()
    assert parts() == first and nightly_stack.changed(first, first) == []
    for name, part in (("bin/llama-server", "server"), ("bin/libllama.so", "server"), ("bin/llama-swap", "llama_swap"),
                       ("src/a.py", "runner")):  # fmt: skip
        (tmp_path / name).write_text("changed")
        assert nightly_stack.changed(parts(), first) == [part], name
        (tmp_path / name).write_text(name)
    swap.write_text(swap.read_text().replace("--ctx-size 8", "--ctx-size 16"))
    assert nightly_stack.changed(parts(), first) == ["settings"]
    cfg.write_text(cfg.read_text().replace("- name: other", "- name: other\n    x: 1"))
    assert nightly_stack.changed(parts(), first) == ["settings"]  # another model's entry is not this stack's
    cfg.write_text(cfg.read_text().replace("false", "true"))
    assert set(nightly_stack.changed(parts() | {"driver": "2.0"}, first)) == {"settings", "driver"}


def inner_of(night, job):
    return json.loads((night["dir"] / "nights" / job["out"] / "intake.json").read_text())


def test_a_job_of_some_items_says_its_smoke_step_was_skipped_and_is_worded_as_a_part_and_not_the_screen(night):
    adopt(night)
    assert nightly.main(args(night), runner=Stub()) == 0
    steps = {s["name"]: s for s in inner_of(night, records(night)[0]["jobs"][0])["steps"]}
    assert steps["smoke"]["status"] == "skipped" and "some items" in steps["smoke"]["why"]
    assert steps["families"]["why"] == "2 launches exited 0; 2 items, 0 harness faults"
    assert "--part" in steps["regress"]["commands"][0]["argv"]  # no list of what a part did not run
    assert "--part" in steps["report"]["commands"][-1]["argv"]  # the page gives the share, not the screen's word


def test_a_whole_intake_on_a_night_keeps_its_smoke_step_and_is_not_worded_as_a_part(night):
    adopt(night)
    night["have"] = {k: v for k, v in night["have"].items() if k[0] != "n"}
    assert nightly.main(args(night), runner=Stub()) == 0
    steps = {s["name"]: s for s in inner_of(night, records(night)[0]["jobs"][0])["steps"]}
    assert steps["smoke"]["status"] == "passed" and "from the smoke step" in steps["families"]["why"]
    assert "--part" not in steps["regress"]["commands"][0]["argv"]
    assert "--part" not in steps["report"]["commands"][-1]["argv"]


def test_the_nights_record_holds_each_jobs_minutes_on_the_card_its_loads_and_every_items_verdict(night):
    adopt(night)
    assert nightly.main(args(night), runner=Stub({"launch:gated_alert": (0, ["harness_fault"])})) == 1
    job = records(night)[0]["jobs"][0]
    assert job["results"] == {FIVE_IDS[0]: "harness_fault", FIVE_IDS[1]: "pass"}
    assert isinstance(job["card_minutes"], float) and job["card_minutes"] == round(job["card_minutes"], 2)
    assert job["loads"] is None  # the stub starts no llama-swap, so there is no log of its to count loads in
    assert inner_of(night, job)["card"] == {"held_minutes": job["card_minutes"], "loads": None}


def test_the_cap_a_job_is_given_is_a_round_number_of_minutes(night):
    adopt(night)
    cfg = night["dir"] / "nightly.yaml"
    cfg.write_text(cfg.read_text().replace("card_minutes: 60", "card_minutes: 600"))
    assert nightly.main(args(night), runner=Stub()) == 0
    assert inner_of(night, records(night)[0]["jobs"][0])["card_minutes"] == 480.0  # what is left of the night


def test_a_line_is_printed_before_the_home_is_read_and_the_nights_name_and_start_are_one_clock_reading(
    night, capsys, monkeypatch
):
    adopt(night)
    capsys.readouterr()
    seen, real = [], nightly.read_home
    monkeypatch.setattr(nightly, "read_home", lambda path: (seen.append(capsys.readouterr().out), real(path))[1])
    assert nightly.main(args(night), runner=Stub()) == 0
    (rec,) = records(night)
    assert rec["night"] in seen[0] and "reading" in seen[0]
    assert rec["started"] in seen[0]
    assert rec["night"] == "".join(ch for ch in rec["started"][:19] if ch.isdigit() or ch == "T")
