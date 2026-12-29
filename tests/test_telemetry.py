import base64
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

RUN = """
from opentelemetry import trace
from swapgate import agent, telemetry
from swapgate.cases import generate
from swapgate.models import ScriptedModel
from swapgate.world import World
assert telemetry.setup()
case = generate(1, seed=3)[0]
world = World("sg_test_otel").create([case])
with world.fork() as db:
    agent.run(db, case, ScriptedModel(), 1)
world.destroy()
trace.get_tracer_provider().shutdown()
"""


def test_spans_reach_a_langfuse_style_collector():
    """The exporter is process-wide, so it runs in a child process against a stub collector."""
    got = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            got.append((self.path, self.headers["authorization"], body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = os.environ | {
        "LANGFUSE_HOST": f"http://127.0.0.1:{server.server_port}", "NO_PROXY": "127.0.0.1",
        "LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk",
    }
    try:
        subprocess.run([sys.executable, "-c", RUN], env=env, check=True, timeout=60)
    finally:
        server.shutdown()
    path, auth, _ = got[0]
    assert path == "/api/public/otel/v1/traces"
    assert auth == "Basic " + base64.b64encode(b"pk:sk").decode()
    body = b"".join(b for _, _, b in got)
    for name in (b"agent.run", b"model.call", b"tool.get_transaction", b"swapgate.loss_inr"):
        assert name in body
