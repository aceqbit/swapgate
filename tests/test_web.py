import asyncio
import time

from fastapi.testclient import TestClient

from swapgate.web.app import _busy, app, gate


def test_live_demo_streams_cases_then_a_verdict():
    with TestClient(app) as c:
        assert c.get("/healthz").json() == {"ok": True}
        assert "SwapGate" in c.get("/").text
        assert len(c.get("/api/candidates").json()) == 22
        body = c.get("/api/gate/skips_delivery_check").text
        assert '"case"' in body and '"decision": "BLOCK"' in body
        assert c.get("/api/gate/nonsense").status_code == 404
        assert c.get("/api/results/../../etc/passwd").status_code == 404


def test_a_demo_stops_when_its_viewer_leaves():
    async def watch_one_case():
        body = gate("unchanged").body_iterator
        assert '"n": 1' in await anext(body)
        await body.aclose()

    with TestClient(app):
        asyncio.run(watch_one_case())
        end = time.time() + 2  # the whole demo takes far longer
        while _busy.locked() and time.time() < end:
            time.sleep(0.05)
        assert not _busy.locked()


def test_metrics_count_the_gate_runs():
    with TestClient(app) as c:
        c.get("/api/gate/skips_delivery_check")
        text = c.get("/metrics").text
    assert 'swapgate_gates_total{decision="BLOCK"}' in text
    assert "swapgate_fork_seconds_bucket" in text


def test_real_model_choices_appear_only_with_a_key(monkeypatch):
    with TestClient(app) as c:
        assert not [x for x in c.get("/api/candidates").json() if x["kind"] == "live"]
        assert c.get("/api/gate/live:swap").status_code == 404
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        assert len([x for x in c.get("/api/candidates").json() if x["kind"] == "live"]) == 4
