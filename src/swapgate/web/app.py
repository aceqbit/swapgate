"""Dashboard, and a live demo that runs a real gate on real database forks."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from importlib import resources
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .. import mutations
from ..cases import generate
from ..gate import Config, run_gate
from ..models import ScriptedModel, hosted, provider
from ..world import World, connect, gc_forks

STATIC = resources.files("swapgate.web") / "static"
RESULTS = Path(os.environ.get("SWAPGATE_RESULTS", "bench/results"))
CASES = generate(150, seed=11)
OLD = ScriptedModel("old model")
# A real model on a free plan is slow and has a daily quota, so its demo looks at fewer cases.
LIVE = Config(max_cases=int(os.environ.get("SWAPGATE_LIVE_CASES", 8)), control_first=2)
LIVE_CHANGES = ("skips_delivery_check", "reopens_after_contest", "pays_again_after_recheck")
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


@app.get("/metrics")
def prometheus():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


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
    live = []
    if p := provider():
        live = [{"name": "live:swap", "kind": "live", "what": f"{p.new} replaces {p.old}"}]
        live += [{"name": f"live:{n}", "kind": "live",
                  "what": f"{p.old}, but it {_first_line(n)[0].lower()}{_first_line(n)[1:]}"}
                 for n in LIVE_CHANGES]
    return live + [
        {"name": n, "kind": k, "what": _first_line(n) if fn else "The same model again."}
        for k, group in kinds for n, fn in group.items()
    ]


def _first_line(change: str) -> str:
    return (mutations.REGRESSIONS | mutations.BENIGN)[change].__doc__.strip().splitlines()[0]


@lru_cache
def _hosted(name: str):
    return hosted(name)  # kept, so the rate limit holds across demo runs


class Closed(Exception):
    """The browser went away."""


def pick(name: str):
    """(old model, new model, gate settings) for a demo choice."""
    p = provider()
    if name.startswith("live:") and p:
        old, change = _hosted(p.old), name.removeprefix("live:")
        if change == "swap":
            return old, _hosted(p.new), LIVE
        if change in LIVE_CHANGES:
            return old, mutations.mutate(old, change), LIVE
    elif name == "unchanged":
        return OLD, ScriptedModel("new model"), Config()
    elif name in mutations.REGRESSIONS | mutations.BENIGN:
        return OLD, mutations.mutate(OLD, name), Config()
    raise HTTPException(404)


@app.get("/api/gate/{name}")
def gate(name: str, seed: int = 0):
    """Server-sent events: one per forked case, then the verdict."""
    old_model, new, cfg = pick(name)
    if not _busy.acquire(blocking=False):
        raise HTTPException(429, "another demo is running; try again in a moment")
    q: queue.Queue = queue.Queue()
    left = threading.Event()

    def on_case(g, case, runs):
        if left.is_set():  # nobody is watching, so don't spend the free model quota
            raise Closed
        old, _, nw = runs
        q.put({"n": g.n, "case": case.case_id, "claim": case.claim, "amount": case.amount,
               "owed": case.owed, "expected": case.expected, "worse": g.worse.wealth,
               "safe": g.safe.wealth, "calls": g.calls, "unverified": nw.unverified,
               "old": [a for a, _ in old.actions], "new": [a for a, _ in nw.actions],
               "old_paid": old.outcome.paid, "new_paid": nw.outcome.paid,
               "new_loss": None if nw.unverified else nw.loss,
               "why": [m["content"] for m in nw.messages if m["role"] == "assistant"]
               if name.startswith("live:") else []})

    def work():
        try:
            v = run_gate(world(), CASES, old_model, new, cfg, seed, workers=3, on_case=on_case)
            d = v.to_dict()
            d.pop("history")
            q.put({"verdict": d})
        except Closed:
            pass
        except Exception as e:  # the browser needs to hear about it
            code = getattr(getattr(e, "response", None), "status_code", None)
            q.put({"error": "the free model quota is used up for now" if code == 429
                   else f"the model provider answered {code}" if code else type(e).__name__})
        finally:
            _busy.release()
            q.put(None)

    threading.Thread(target=work, daemon=True).start()

    async def stream():
        try:
            while True:
                if q.empty():
                    await asyncio.sleep(0.1)
                elif (item := q.get()) is None:
                    return
                else:
                    yield f"data: {json.dumps(item)}\n\n"
        finally:
            left.set()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"X-Accel-Buffering": "no"})
