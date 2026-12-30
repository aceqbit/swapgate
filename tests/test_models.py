import json

import httpx

from swapgate.cases import generate
from swapgate.models import HTTPModel, JSONToolModel, call, calls_of, say
from swapgate.tools import TOOLS

CASE = generate(1, seed=1)[0]
START = [{"role": "system", "content": "Policy."}, {"role": "user", "content": CASE.prompt()}]


def fake(content, sent):
    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    m = JSONToolModel("m", "http://model/v1")
    m.http = httpx.Client(base_url="http://model/v1", transport=httpx.MockTransport(handler))
    return m


def test_json_step_becomes_a_tool_call():
    sent = []
    step = {"why": "nothing read yet", "tool": "get_transaction", "args": {"txn_id": "T1"}}
    msg = fake(json.dumps(step), sent).complete(START, TOOLS, 1).message
    assert calls_of(msg) == [("get_transaction", {"txn_id": "T1"})]
    assert msg["content"] == "nothing read yet"
    schema = sent[0]["response_format"]["json_schema"]["schema"]
    assert len(schema["anyOf"]) == len(TOOLS) and "tools" not in sent[0]


def test_cut_off_json_is_not_a_call():
    assert not fake('{"why": "loop', []).complete(START, TOOLS, 1).message.get("tool_calls")


def test_closed_case_gets_plain_text_and_a_flat_transcript():
    sent = []
    c = call("contest_dispute", case_id=CASE.case_id, reason="too_late")
    result = {"role": "tool", "tool_call_id": c["tool_calls"][0]["id"], "content": '{"ok": true}'}
    msg = fake("Closed.", sent).complete([*START, c, result], TOOLS, 1).message
    assert msg == say("Closed.")
    assert "response_format" not in sent[0]
    assert [m["role"] for m in sent[0]["messages"]] == ["system", "user", "assistant", "user"]


def test_a_dropped_hosted_call_is_tried_again(monkeypatch):
    monkeypatch.setattr("swapgate.models.time.sleep", lambda s: None)
    tries = []

    def handler(request):
        tries.append(1)
        if len(tries) == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    m = HTTPModel("m", "m", "http://model/v1")
    m.http = httpx.Client(base_url="http://model/v1", transport=httpx.MockTransport(handler))
    m.gap = 0.001
    assert m._post([], 0, {}).message["content"] == "ok" and len(tries) == 2
