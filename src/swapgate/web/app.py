"""Dashboard, and a live demo that runs a real gate on real database forks."""

from __future__ import annotations

import json
import os
import queue
import threading
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from .. import mutations
from ..cases import generate
from ..gate import Config, run_gate
from ..models import ScriptedModel
from ..world import World, connect, gc_forks

STATIC = resources.files("swapgate.web") / "static"
RESULTS = Path(os.environ.get("SWAPGATE_RESULTS", "bench/results"))
CASES = generate(150, seed=11)
OLD = ScriptedModel("old model")
_busy = threading.Lock()
_world: World | None = None


_making = threading.Lock()


def world() -> World:
    global _world
    with _making:
        if _world is None:
            gc_forks()
            _world = World("sg_demo").create(CASES)
    return _world


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=world, daemon=True).start()  # ready before the first visitor clicks
    yield


app = FastAPI(title="SwapGate", docs_url="/api/docs", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(str(STATIC / "index.html"))


@app.get("/healthz")
def health():
    with connect() as db:
        db.execute("SELECT 1")
    return {"ok": True}


@app.get("/api/results/{name}")
def results(name: str):
    if name not in ("simulated", "llm"):
        raise HTTPException(404)
    p = RESULTS / f"{name}.json"
    if not p.exists():
        raise HTTPException(404, "not run yet")
    return json.loads(p.read_text())


@app.get("/api/candidates")
def candidates():
    kinds = [("benign", {"unchanged": None}), ("on_path", mutations.ON_PATH),
             ("off_path", mutations.OFF_PATH), ("benign", mutations.BENIGN)]
    return [
        {"name": n, "kind": k,
         "what": fn.__doc__.strip().splitlines()[0] if fn else "The same model again."}
        for k, group in kinds for n, fn in group.items()
    ]


@app.get("/api/gate/{name}")
def gate(name: str, seed: int = 0):
    """Server-sent events: one per forked case, then the verdict."""
    if name == "unchanged":
        new = ScriptedModel("new model")
    elif name in mutations.REGRESSIONS | mutations.BENIGN:
        new = mutations.mutate(OLD, name)
    else:
        raise HTTPException(404)
    if not _busy.acquire(blocking=False):
        raise HTTPException(429, "another demo is running; try again in a moment")
    q: queue.Queue = queue.Queue()

    def on_case(g, case, runs):
        old, _, nw = runs
        q.put({"n": g.n, "case": case.case_id, "claim": case.claim, "amount": case.amount,
               "owed": case.owed, "expected": case.expected, "worse": g.worse.wealth,
               "safe": g.safe.wealth, "calls": g.calls, "unverified": nw.unverified,
               "old": [a for a, _ in old.actions], "new": [a for a, _ in nw.actions],
               "old_paid": old.outcome.paid, "new_paid": nw.outcome.paid,
               "new_loss": None if nw.unverified else nw.loss})

    def work():
        try:
            v = run_gate(world(), CASES, OLD, new, Config(), seed, workers=3, on_case=on_case)
            d = v.to_dict()
            d.pop("history")
            q.put({"verdict": d})
        except Exception as e:  # the browser needs to hear about it
            q.put({"error": type(e).__name__})
        finally:
            _busy.release()
            q.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream():
        while (item := q.get()) is not None:
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no"})
