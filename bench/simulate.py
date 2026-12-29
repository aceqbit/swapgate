"""Simulated benchmark: scripted agent, real PostgreSQL forks, planted regressions.

    python bench/simulate.py            # a few minutes on 4 cores
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pools import arm, at_margin, diffs, excess, size_fixed_test, summarise

from swapgate import agent, mutations
from swapgate.baselines import cassette, teacher_forced
from swapgate.cases import generate
from swapgate.gate import Arm, Config
from swapgate.models import ScriptedModel
from swapgate.record import record
from swapgate.stats import wilson
from swapgate.world import World

OLD = ScriptedModel("old")
WORLD = World("sg_bench")
OLD_REPS, NEW_REPS = 6, 3
CFG = Config()
METHODS = ("swapgate", "forced_skip", "forced_fail", "tape_skip", "tape_fail")


def model_for(name: str):
    return OLD if name == "unchanged" else mutations.mutate(OLD, name)


def seed_of(*parts) -> int:
    return zlib.crc32(repr(parts).encode())


def run_arms(job):
    """All runs of one candidate on one case: in forks, and against the log."""
    name, case, rec, reps = job
    m = model_for(name)
    out = {k: [] for k in METHODS}
    for r in range(reps):
        with WORLD.fork() as db:
            res = agent.run(db, case, m, seed_of(name, case.case_id, r, "fork"))
        out["swapgate"].append(Arm.of(res, case))
        for kind, fn in (("forced", teacher_forced), ("tape", cassette)):
            loss, calls = fn(case, rec, m, seed_of(name, case.case_id, r, kind))
            out[f"{kind}_skip"].append(arm(loss, calls, case))
            out[f"{kind}_fail"].append(Arm(1.0, calls) if loss is None else arm(loss, calls, case))
    return name, case.case_id, out


def score(job):
    name, method, pool, cases, trials = job
    skip = method.endswith("skip")
    row = summarise(pool, cases, trials, 1, Config(min_verified=0.0) if skip else CFG, skip)
    if skip:
        flat = [x.unverified for _, new in pool.values() for x in new]
        row["unscorable"] = sum(flat) / len(flat)
    return name, method, row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", type=int, default=300)
    p.add_argument("--trials", type=int, default=500)
    p.add_argument("--out", default="bench/results/simulated.json")
    a = p.parse_args()
    t0 = time.time()
    cases = generate(a.cases, seed=11)
    WORLD.create(cases)
    recs = record(WORLD, cases, OLD, seed=5_000_000)
    names = ["unchanged", *mutations.REGRESSIONS, *mutations.BENIGN]
    jobs = [(n, c, recs[c.case_id], OLD_REPS if n == "unchanged" else NEW_REPS)
            for n in names for c in cases]
    data: dict = {m: {n: {} for n in names} for m in METHODS}
    with ProcessPoolExecutor(4) as ex:
        for name, cid, out in ex.map(run_arms, jobs, chunksize=20):
            for m in METHODS:
                data[m][name][cid] = out[m]
        runs = sum(j[3] for j in jobs)
        print(f"{runs} forked runs in {time.time() - t0:.0f}s", flush=True)

        def pool(m, n):
            old, new = data[m]["unchanged"], data[m][n]
            return {c.case_id: (old[c.case_id], new[c.case_id]) for c in cases}

        rows = {}
        for n in names:
            kind = ("benign" if n == "unchanged" or n in mutations.BENIGN
                    else "off_path" if n in mutations.OFF_PATH else "on_path")
            what = ("The same model again." if n == "unchanged"
                    else model_for(n).change.__doc__.strip().splitlines()[0])
            x = excess(pool("swapgate", n), cases)
            if kind != "benign" and x < CFG.margin:
                kind = "below_margin"
            rows[n] = {"kind": kind, "what": what, "excess": x}
        work = [(n, m, pool(m, n), cases, a.trials) for n in names for m in METHODS]
        for n, m, row in ex.map(score, work):
            rows[n][m] = row

        # One-look tests that keep the same promises. The first is sized for any regression at the
        # tolerated limit; the second is given the answers and sized for this suite only.
        noise = diffs(pool("swapgate", "unchanged"), cases)
        known = [diffs(pool("swapgate", n), cases) for n in names
                 if rows[n]["kind"] in ("on_path", "off_path")]
        fixed = ex.submit(size_fixed_test, noise, at_margin(noise, CFG), CFG)
        oracle = ex.submit(size_fixed_test, noise, known, CFG)
        fixed, oracle = fixed.result(), oracle.result()
    WORLD.destroy()

    same = rows["unchanged"]["swapgate"]
    res = {
        "config": CFG.__dict__, "cases": a.cases, "trials": a.trials, "forked_runs": runs,
        "candidates": rows,
        "false_block_ci95": wilson(round(same["block"] * a.trials), a.trials),
        "fixed_test": fixed, "fixed_test_told_the_answers": oracle,
        "seconds": round(time.time() - t0),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    show(res)


def show(res: dict) -> None:
    print(f"{'candidate':28}{'kind':13}{'excess':>7}{'cases':>6} |"
          + "|".join(f"{m:^13}" for m in METHODS) + "   (block pass)")
    for n, r in res["candidates"].items():
        print(f"{n:28}{r['kind']:13}{r['excess']:7.3f}{r['swapgate']['mean_cases']:6.0f} |"
              + "|".join(f"  {r[m]['block']:.2f}  {r[m]['pass']:.2f} " for m in METHODS))
    print("fixed test:", res["fixed_test"], "told the answers:", res["fixed_test_told_the_answers"])
    print("seconds:", res["seconds"])


if __name__ == "__main__":
    main()
