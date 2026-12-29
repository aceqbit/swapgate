from fastapi.testclient import TestClient

from swapgate.web.app import app


def test_live_demo_streams_cases_then_a_verdict():
    with TestClient(app) as c:
        assert c.get("/healthz").json() == {"ok": True}
        assert "SwapGate" in c.get("/").text
        assert len(c.get("/api/candidates").json()) == 22
        body = c.get("/api/gate/skips_delivery_check").text
        assert '"case"' in body and '"decision": "BLOCK"' in body
        assert c.get("/api/gate/nonsense").status_code == 404
        assert c.get("/api/results/../../etc/passwd").status_code == 404
