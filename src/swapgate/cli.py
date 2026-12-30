"""swapgate gate | demo | serve | gc"""

from __future__ import annotations

import argparse
import json
import sys

from . import mutations
from .cases import generate
from .gate import BLOCK, PASS, Config, run_gate
from .models import HTTPModel, Model, ScriptedModel, hosted, provider
from .telemetry import setup
from .world import World, gc_forks

EXIT = {PASS: 0, BLOCK: 1}  # HOLD and INVALID both exit 2: the old model stays


def parse_model(spec: str) -> Model:
    """scripted | scripted+<planted change> | http://host/v1#model-name | hosted[:model-name]

    hosted uses the free provider whose key is set, such as GEMINI_API_KEY."""
    if spec.startswith("hosted"):
        p = provider()
        return hosted(spec.partition(":")[2] or (p.old if p else ""))
    if spec.startswith("http"):
        url, _, name = spec.partition("#")
        return HTTPModel(name or "model", url)
    base, _, change = spec.partition("+")
    if base != "scripted":
        raise SystemExit(f"unknown model '{spec}'")
    m = ScriptedModel("scripted")
    if not change:
        return m
    if change not in mutations.REGRESSIONS | mutations.BENIGN:
        raise SystemExit("unknown change; choose from: "
                         + ", ".join(mutations.REGRESSIONS | mutations.BENIGN))
    return mutations.mutate(m, change)


def cmd_gate(a) -> int:
    setup()
    cases = generate(a.cases, seed=a.seed)
    world = World("sg_gate").create(cases)
    cfg = Config(margin=a.margin, max_cases=a.max_cases)

    def progress(g, case, runs):
        if a.verbose:
            print(f"{g.n:4} {case.case_id} loss/100: {runs[2].loss:8.0f} INR  "
                  f"harm x{g.worse.wealth:.2f}  safe x{g.safe.wealth:.2f}", file=sys.stderr)

    try:
        v = run_gate(world, cases, parse_model(a.old), parse_model(a.new), cfg, a.seed, a.workers,
                     on_case=progress)
    finally:
        world.destroy()
    if a.json:
        print(json.dumps(v.to_dict()))
    else:
        print(f"{v.decision}: {v.reason}\n"
              f"  {v.cases} cases, {v.model_calls} model calls, {v.verified} verified\n"
              f"  rupees lost per 100 disputed: old {v.old_loss:.2f}, new {v.new_loss:.2f}\n"
              f"  the old model disagreed with itself on {v.noise:.1%} of cases")
    return EXIT.get(v.decision, 2)


def cmd_serve(a) -> int:
    import uvicorn

    setup()
    uvicorn.run("swapgate.web.app:app", host=a.host, port=a.port)
    return 0


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="swapgate", description=__doc__)
    sub = p.add_subparsers(required=True)
    g = sub.add_parser("gate", help="decide whether NEW can replace OLD")
    g.add_argument("--old", default="scripted")
    g.add_argument("--new", required=True)
    g.add_argument("--cases", type=int, default=200)
    g.add_argument("--max-cases", type=int, default=400)
    g.add_argument("--margin", type=float, default=0.03)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--workers", type=int, default=6)
    g.add_argument("--json", action="store_true")
    g.add_argument("-v", "--verbose", action="store_true")
    g.set_defaults(fn=cmd_gate)
    s = sub.add_parser("serve", help="dashboard and live demo")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    c = sub.add_parser("gc", help="drop forks left behind by a killed run")
    c.set_defaults(fn=lambda a: print(f"dropped {gc_forks()} forks") or 0)
    a = p.parse_args(argv)
    raise SystemExit(a.fn(a))


if __name__ == "__main__":
    main()
