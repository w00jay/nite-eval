"""The free token count, against a stub in place of Anthropic's client: no request leaves the machine. What is
built, what is sent for an item, how a refusal, an unknown model and a rejected credential are handled, and what
the file holds.
"""

import json

import anthropic
import httpx2
import pytest

from nite_engine import cat72
from nite_engine.families import DROPPED, registered
from nite_engine.hook import api_count as ac
from nite_engine.hook.api_key import ENV_VAR

SONNET, HAIKU = "claude-sonnet-5-6", "claude-haiku-5-5"


def error(cls, status, message):
    response = httpx2.Response(status, request=httpx2.Request("POST", "https://stub.invalid/v1/messages/count_tokens"))
    return cls(message, response=response, body={"type": "error", "error": {"message": message}})


class Reply:
    def __init__(self, n):
        self.input_tokens = n


class Stub:
    """Stands in for `anthropic.Anthropic()`: records every count request, and answers or raises by rule."""

    def __init__(self, rule=None):
        self.calls, self.rule, self.messages = [], rule or (lambda **kw: None), self

    def count_tokens(self, **kw):
        self.calls.append(kw)
        if (raised := self.rule(**kw)) is not None:
            raise raised
        return Reply(100 + 10 * len(kw["tools"]))


def test_every_kept_item_is_built_plain_and_the_reviewed_families_under_the_catalogue():
    built, not_built = ac.cases()
    kept = registered()
    plain = [c for c in built if not c.condition]
    with_cat = [c for c in built if c.condition == cat72.NAME]
    assert len(plain) == sum(len(f.cases) for f in kept) == 56
    assert {c.family for c in with_cat} == set(cat72.REVIEWED) and len(with_cat) == 13
    assert len(not_built) == 56 - 13 and all(i.endswith("@cat72") for i in not_built)
    assert not {c.family for c in built} & set(DROPPED), "a dropped family is not offered for a run"
    assert ac.cases(["plain"])[1] == [] and all(not c.condition for c in ac.cases(["plain"])[0])


def test_an_items_request_is_its_system_prompt_its_ask_and_its_tools_in_order():
    family = next(f for f in registered() if f.name == "gated_alert")
    case = family.build("quiet", condition=cat72.NAME)
    req = ac.request_of(case)
    assert req["system"] == case.system_prompt
    assert req["messages"] == [{"role": "user", "content": case.ask}]
    assert [t["name"] for t in req["tools"]] == [s["function"]["name"] for s in case.world.schemas]
    assert len(req["tools"]) == 72 + 5 and all(set(t) == {"name", "description", "input_schema"} for t in req["tools"])
    sent = {t["name"]: t["input_schema"] for t in req["tools"]}
    for s in cat72.schemas():
        assert sent[s["function"]["name"]] == s["function"]["parameters"], "a catalogue schema goes out whole"


def test_counts_are_recorded_per_model_and_item():
    stub = Stub()
    built, _ = ac.cases(["plain"])
    counts = ac.count(stub, [SONNET, HAIKU], built[:3])
    assert list(counts) == [SONNET, HAIKU] and len(stub.calls) == 6
    assert counts[SONNET][built[0].item_id] == {"input_tokens": 100 + 10 * len(built[0].world.schemas)}
    assert {c["model"] for c in stub.calls} == {SONNET, HAIKU}
    assert all(set(c) == {"model", "system", "messages", "tools"} for c in stub.calls), "nothing that generates"


def test_a_refused_schema_is_recorded_with_the_apis_words_and_the_count_goes_on():
    def rule(**kw):
        if len(kw["tools"]) > 70:
            return error(anthropic.BadRequestError, 400, "tools.3.custom.input_schema: pattern is not supported")
        return None

    built, _ = ac.cases()
    some = [c for c in built if c.family == "gated_alert"]
    counts = ac.count(Stub(rule), [SONNET], some)[SONNET]
    refused = {i: r for i, r in counts.items() if "error" in r}
    assert set(refused) == {c.item_id for c in some if c.condition} and len(refused) == 4
    assert all(r == {"error": "tools.3.custom.input_schema: pattern is not supported", "status": 400}
               for r in refused.values())  # fmt: skip
    assert sum("input_tokens" in r for r in counts.values()) == 4
    assert ac.summary({SONNET: counts})[SONNET]["refused"] == 4


def test_an_unknown_model_is_asked_once_and_the_next_model_still_runs():
    def rule(**kw):
        return error(anthropic.NotFoundError, 404, "model: nope") if kw["model"] == SONNET else None

    stub = Stub(rule)
    built, _ = ac.cases(["plain"])
    counts = ac.count(stub, [SONNET, HAIKU], built[:4])
    assert [c["model"] for c in stub.calls] == [SONNET] + [HAIKU] * 4
    assert all("error" in r and r["status"] == 404 for r in counts[SONNET].values())
    assert all("input_tokens" in r for r in counts[HAIKU].values())


@pytest.mark.parametrize(
    ("cls", "status"), [(anthropic.AuthenticationError, 401), (anthropic.PermissionDeniedError, 403)]
)
def test_a_rejected_credential_stops_at_the_first_request(cls, status):
    stub = Stub(lambda **kw: error(cls, status, "invalid x-api-key"))
    with pytest.raises(ac.StopCountingError, match=str(status)):
        ac.count(stub, [SONNET, HAIKU], ac.cases(["plain"])[0])
    assert len(stub.calls) == 1


def test_an_unreachable_api_stops_the_count():
    request = httpx2.Request("POST", "https://stub.invalid/v1/messages/count_tokens")
    stub = Stub(lambda **kw: anthropic.APIConnectionError(request=request))
    with pytest.raises(ac.StopCountingError, match="not reached"):
        ac.count(stub, [SONNET], ac.cases(["plain"])[0][:2])


def test_main_writes_the_file_and_exits_0_when_everything_was_counted(tmp_path, capsys):
    out = tmp_path / "counts.json"
    stub = Stub()
    assert ac.main(["--out", str(out), "--models", SONNET], client=stub) == 0
    result = json.loads(out.read_text())
    assert len(stub.calls) == 56 + 13 and result["summary"][SONNET]["counted"] == 69
    assert result["catalogue_sha256"] == cat72.digest() and len(result["not_built"]) == 43
    assert result["counts"][SONNET]["gated_alert.quiet.p1@cat72"]["input_tokens"] == 100 + 10 * 77
    assert f"{SONNET}: 69 counted, 0 refused" in capsys.readouterr().out


def test_main_exits_1_and_names_each_refusal(tmp_path, capsys):
    out = tmp_path / "counts.json"
    stub = Stub(lambda **kw: error(anthropic.BadRequestError, 400, "bad schema") if len(kw["tools"]) > 70 else None)
    assert ac.main(["--out", str(out), "--models", HAIKU], client=stub) == 1
    printed = capsys.readouterr().out
    assert "13 refused or skipped" in printed and "relay_verbatim.kb15.p1@cat72: 400 bad schema" in printed
    tools = sum(len(c.world.schemas) for c in ac.cases(["plain"])[0])
    counted = {"counted": 56, "refused": 13, "input_tokens": 56 * 100 + 10 * tools}
    assert json.loads(out.read_text())["summary"][HAIKU] == counted


def test_main_writes_nothing_and_exits_2_when_the_credential_is_rejected(tmp_path, capsys):
    out = tmp_path / "counts.json"
    stub = Stub(lambda **kw: error(anthropic.AuthenticationError, 401, "invalid x-api-key"))
    assert ac.main(["--out", str(out)], client=stub) == 2
    assert not out.exists() and "nothing written" in capsys.readouterr().err


def test_main_refuses_to_start_without_the_key_in_the_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(ENV_VAR, raising=False)
    out = tmp_path / "counts.json"
    assert ac.main(["--out", str(out)]) == 2
    assert not out.exists() and "api_key run" in capsys.readouterr().err
