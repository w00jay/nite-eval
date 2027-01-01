"""The home's summary says what request settings each model's items were made with. An item's hash does not cover them,
so older and newer runs of one model can hold both kinds, and a home of both is refused."""

import json

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import store
from nite_engine.hook import home

from .test_home import GATED, MOVE, T1, T2, T3, add_run, all_pass, held

OFF, ON = ({"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": on}} for on in (False, True))


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """Store a whole run of a family made with the settings given, as the export stores them."""

    def add(name, fam, sent, started, model="m", db=None):
        insert = store.insert

        def with_settings(conn, table, row):
            insert(conn, table, row | ({"settings_json": sent and json.dumps(sent)} if table == "fam_runs" else {}))

        with monkeypatch.context() as m:
            m.setattr(store, "insert", with_settings)
            path = tmp_path / "src" / f"{db or name}.db"
            add_run(path, f"fam-{name}", fam, all_pass(fam), model=model, started=started)
        return tmp_path / "src"

    return add


def test_a_home_with_a_model_whose_items_were_made_with_two_settings_is_refused_naming_both(stored, tmp_path, capsys):
    stored("old-1", GATED, OFF | {"max_tokens": 4096}, T1)
    stored("old-2", MOVE, OFF | {"max_tokens": 8192}, T1)
    stored("other", GATED, ON, T1, model="n")  # one setting: not named
    src = stored("new-1", GATED, ON | {"max_tokens": 4096}, T2)  # and the new run of the other family never arrived
    assert home.main(["--out", str(tmp_path / "home.db"), str(src)]) == 1
    out = capsys.readouterr()
    first, *rest = out.err.splitlines()
    assert "made with more than one request setting" in first and out.out == ""
    assert rest == [
        f"  m: {len(MOVE.cases)} items of move_ticket, started {T1} to {T1}, sent {json.dumps(OFF, sort_keys=True)}",
        f"    from {src / 'old-2.db'}: fam-old-2",
        f"  m: {len(GATED.cases)} items of gated_alert, started {T2} to {T2}, sent {json.dumps(ON, sort_keys=True)}",
        f"    from {src / 'new-1.db'}: fam-new-1",
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["src"], "no file is left"


def test_when_one_file_holds_both_settings_the_refusal_names_it_and_says_how_to_part_them(stored, tmp_path, capsys):
    stored("off", MOVE, OFF, T1, db="both")
    stored("on", GATED, ON, T2, db="both")
    src = stored("n", GATED, ON, T1, model="n")
    assert home.main(["--out", str(tmp_path / "home.db"), str(src)]) == 1
    *_, last = capsys.readouterr().err.splitlines()
    assert last.startswith(f"{src / 'both.db'} holds one model's runs at more than one setting")
    assert "python -m nite_engine.hook.export --db NEW LOG" in last and "nite_engine.view" in last


def test_an_older_run_at_another_setting_that_gives_no_item_refuses_nothing(stored, tmp_path):
    stored("old", GATED, OFF, T1)
    src = stored("new", GATED, ON, T2)  # the later run of every item: nothing of the old one is taken
    assert home.main(["--out", str(tmp_path / "home.db"), str(src)]) == 0
    assert {run for run, *_ in held(tmp_path / "home.db").values()} == {"fam-new"}


def test_one_setting_a_model_is_one_entry_whatever_the_families_output_limits_and_nothing_is_said(
    stored, tmp_path, capsys
):
    stored("a", GATED, ON | {"max_tokens": 4096}, T1)
    stored("b", MOVE, ON | {"max_tokens": 8192}, T3)
    src = stored("c", GATED, None, T2, model="n")  # a run stored with no settings is counted apart
    assert home.main(["--out", str(tmp_path / "home.db"), str(src)]) == 0
    out = capsys.readouterr()
    models = json.loads(out.out)["models"]
    n = len(GATED.cases) + len(MOVE.cases)
    both = ["gated_alert", "move_ticket"]
    sources = {str(src / "a.db"): ["fam-a"], str(src / "b.db"): ["fam-b"]}
    assert models["m"]["settings"] == [
        {"sent": ON, "items": n, "families": both, "started": [T1, T3], "sources": sources}
    ]
    assert (models["n"]["settings"], models["n"]["settings_not_recorded"]) == ([], len(GATED.cases))
    assert models["m"]["settings_not_recorded"] == 0 and out.err == ""


def test_a_run_with_no_recorded_settings_is_not_a_second_setting(stored, tmp_path, capsys):
    stored("a", GATED, ON, T1)
    src = stored("b", MOVE, None, T2)  # no request of it was logged
    assert home.main(["--out", str(tmp_path / "home.db"), str(src)]) == 0
    out = capsys.readouterr()
    m = json.loads(out.out)["models"]["m"]
    assert [(s["sent"], s["items"]) for s in m["settings"]] == [(ON, len(GATED.cases))]
    assert m["settings_not_recorded"] == len(MOVE.cases) and out.err == ""
    assert len(held(tmp_path / "home.db")) == len(GATED.cases) + len(MOVE.cases), "its items are taken all the same"
