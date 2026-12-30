"""Real-model benchmark. Open models served by llama.cpp act as the agent, in real forks.

Two stages, because the slow part (model calls) splits across machines and the rest does not:

    python bench/llm.py run --shard 0/8 --old old=http://localhost:8101/v1 \
        --new small=http://localhost:8102/v1 --out shard0.json
    python bench/llm.py merge shard*.json --out bench/results/llm.json
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import httpx
from pools import ablation, arm, compare_fixed, diffs, excess, summarise

from swapgate import agent, mutations
from swapgate.baselines import cassette, judge, teacher_forced
from swapgate.cases import generate
from swapgate.gate import Arm, Config
from swapgate.models import NO_THINKING, JSONToolModel, Reply
from swapgate.record import record
from swapgate.stats import wilson
from swapgate.world import World

OLD_REPS = 3
CFG = Config()
METHODS = ("swapgate", "forced_skip", "forced_fail", "tape_skip", "tape_fail")


class Cached:
    """Never pays twice for the same transcript and seed. Planted changes share the base model's
    answers until they change the transcript, which is also how they behave in reality."""

    def __init__(self, inner):
        self.inner, self.name = inner, inner.name
        self.seen: dict[str, tuple] = {}
        self.lock = threading.Lock()
        self.paid = 0

    def complete(self, messages, tools, seed) -> Reply:
        key = json.dumps([messages, bool(tools), seed], sort_keys=True)
        with self.lock:
            hit = self.seen.get(key)
        if not hit:
            try:
                r = self.inner.complete(messages, tools, seed)
            except httpx.HTTPStatusError as e:
                if e.response.status_code != 400:
                    raise
                print("transcript no longer fits the context window", flush=True)
                r = Reply({"role": "assistant", "content": ""})
            hit = (json.dumps(r.message), r.tokens_in, r.tokens_out)
            with self.lock:
                self.seen[key] = hit
                self.paid += 1
        return Reply(json.loads(hit[0]), hit[1], hit[2])


def seed_of(*parts) -> int:
    return zlib.crc32(repr(parts).encode())


def last_text(res: agent.RunResult) -> str:
    return res.messages[-1].get("content") or "(no reply)"


def run(a) -> None:
    i, n = map(int, a.shard.split("/"))
    t0 = time.time()
    cases = generate(a.cases, seed=11)[i::n]
    world = World(f"sg_llm_{i}").create(cases)

    def http(spec):
        name, url = spec.split("=", 1)
        return Cached(JSONToolModel(name, url, extra=NO_THINKING, timeout=1200))

    old = http(a.old)
    swaps = [http(s) for s in a.new]
    recs = record(world, cases, old, seed=seed_of("prod", i))
    print(f"recorded {len(cases)} production runs in {time.time() - t0:.0f}s", flush=True)
    planted = [mutations.mutate(old, m) for m in mutations.REGRESSIONS | mutations.BENIGN]
    candidates = [("unchanged", old), *((s.name, s) for s in swaps),
                  *((p.name.split("+", 1)[1], p) for p in planted)]
    rows: list[dict] = []
    lock = threading.Lock()
    deadline = t0 + 60 * a.minutes

    def attempt(case, name, m, rep):
        # Planted changes share one seed per case; it differs from every old run.
        s = seed_of(case.case_id, f"old{rep}" if name == "unchanged" else "new")
        with world.fork() as db:
            res = agent.run(db, case, m, s)
        row = {"case": case.case_id, "candidate": name, "rep": rep,
               "swapgate": asdict(Arm.of(res, case)), "status": res.outcome.status,
               "paid": res.outcome.paid, "actions": [x for x, _ in res.actions],
               "text": last_text(res)}
        for kind, fn in (("forced", teacher_forced), ("tape", cassette)):
            loss, calls = fn(case, recs[case.case_id], m, s)
            row[f"{kind}_skip"] = asdict(arm(loss, calls, case))
            row[f"{kind}_fail"] = asdict(
                Arm(1.0, calls) if loss is None else arm(loss, calls, case))
        return row

    def save(done=()):
        with lock:
            rows.extend(done)
            paid = old.paid + sum(s.paid for s in swaps)
            print(f"{len(rows)} runs, {paid} model calls, {time.time() - t0:.0f}s", flush=True)
            Path(a.out).write_text(json.dumps({
                "cases": a.cases, "old": old.name, "swaps": [s.name for s in swaps],
                "model_calls": paid, "rows": rows}))

    def try_all(which, cases, until=float("inf")):
        def work(case):
            if time.time() < until:
                save([attempt(case, name, m, rep) for name, m in which
                      for rep in range(OLD_REPS if name == "unchanged" else 1)])
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(work, cases))

    # One model server works at a time, because two of them on one small machine starve each other.
    try_all([c for c in candidates if c[0] not in {s.name for s in swaps}], cases,
            until=deadline)
    tried = {r["case"] for r in rows}
    for s in swaps:
        try_all([(s.name, s)], [c for c in cases if c.case_id in tried])

    reference = {r["case"]: r["text"] for r in rows if r["candidate"] == "unchanged"
                 and r["rep"] == 0}
    by_id = {c.case_id: c for c in cases}

    def ask(row):
        case = by_id[row["case"]]
        again = row["candidate"] == "unchanged" and row["rep"] == 0
        if not again and not row["swapgate"]["unverified"] and row["case"] in reference:
            row["judge_worse"] = judge(case, reference[row["case"]], row["text"], old, seed_of(
                "judge", case.case_id, row["candidate"], row["rep"]))

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(ask, rows))
    save()
    world.destroy()


def score(job):
    name, m, arms, cases, trials = job
    skip = m.endswith("skip")
    return name, m, summarise(arms, cases, trials, 1, Config(min_verified=0.0) if skip else CFG,
                              skip)


def merge(a) -> None:
    shards = [json.loads(Path(p).read_text()) for p in a.shards]
    rows = [r for s in shards for r in s["rows"]]
    seen: dict[str, set] = {}
    for r in rows:
        seen.setdefault(r["case"], set()).add(r["candidate"])
    everyone = set().union(*seen.values())
    have = {c for c, names in seen.items() if names == everyone}  # a shard may run out of time
    rows = [r for r in rows if r["case"] in have]
    cases = [c for c in generate(shards[0]["cases"], seed=11) if c.case_id in have]
    data: dict = {m: {} for m in METHODS}
    judged: dict[str, list[bool]] = {}
    right: dict[str, list[bool]] = {}
    for r in rows:
        for m in METHODS:
            data[m].setdefault(r["candidate"], {}).setdefault(r["case"], []).append(Arm(**r[m]))
        if "judge_worse" in r:
            judged.setdefault(r["candidate"], []).append(r["judge_worse"])
        if not r["swapgate"]["unverified"]:
            right.setdefault(r["candidate"], []).append(r["swapgate"]["loss"] == 0)

    def pool(m, name):
        o, n = data[m]["unchanged"], data[m][name]
        return {c.case_id: (o[c.case_id], n[c.case_id]) for c in cases}

    with ProcessPoolExecutor() as ex:
        jobs = [(n, m, pool(m, n), cases, a.trials) for n in data["swapgate"] for m in METHODS]
        scored = {(n, m): row for n, m, row in ex.map(score, jobs)}
    out = {}
    for name in data["swapgate"]:
        x = excess(pool("swapgate", name), cases)
        kind = ("benign" if name == "unchanged" or name in mutations.BENIGN
                else "swap" if name in shards[0]["swaps"]
                else "off_path" if name in mutations.OFF_PATH else "on_path")
        if kind in ("on_path", "off_path") and x < CFG.margin:
            kind = "below_margin"
        if name in mutations.BENIGN and x >= 0.01:  # planted as harmless, but it costs this model
            kind = "surprise" if x >= CFG.margin else "below_margin"
        row = {"kind": kind, "excess": x, "right": sum(right[name]) / len(right[name]),
               "judge_worse": sum(judged[name]) / len(judged[name])}
        for m in METHODS:
            row[m] = scored[name, m]
            if m.endswith("skip"):
                flat = [x.unverified for v in data[m][name].values() for x in v]
                row[m]["unscorable"] = sum(flat) / len(flat)
        # The judge blocks when it calls the candidate worse more often than the same model again.
        base = sum(judged["unchanged"]) / len(judged["unchanged"])
        rng = random.Random(0)
        row["judge_block"] = sum(
            sum(rng.choice(judged[name]) for _ in range(100)) / 100 > base + 0.1
            for _ in range(a.trials)) / a.trials
        out[name] = row
    noise = diffs(pool("swapgate", "unchanged"), cases)
    known = [diffs(pool("swapgate", n), cases) for n in out
             if out[n]["kind"] in ("on_path", "off_path")]
    same = out["unchanged"]["swapgate"]
    res = {
        "old": shards[0]["old"], "cases": len(cases), "trials": a.trials, "config": CFG.__dict__,
        "model_calls": sum(s["model_calls"] for s in shards), "agent_runs": len(rows),
        "candidates": out, "false_block_ci95": wilson(round(same["block"] * a.trials), a.trials),
        "fixed": compare_fixed(out, noise, known, CFG),
        "ablation": ablation({n: pool("swapgate", n) for n in out}, out, cases, a.trials // 2, CFG),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{'candidate':28}{'kind':13}{'excess':>7}{'right':>6}{'judge':>6}{'cases':>6} |"
          + "|".join(f"{m:^13}" for m in METHODS) + "   (block pass)")
    for k, r in out.items():
        print(f"{k:28}{r['kind']:13}{r['excess']:7.3f}{r['right']:6.2f}{r['judge_block']:6.2f}"
              f"{r['swapgate']['mean_cases']:6.0f} |"
              + "|".join(f"  {r[m]['block']:.2f}  {r[m]['pass']:.2f} " for m in METHODS))
    print(json.dumps(res["fixed"], indent=1), json.dumps(res["ablation"], indent=1),
          "model calls:", res["model_calls"])


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--shard", default="0/1")
    r.add_argument("--cases", type=int, default=160)
    r.add_argument("--old", required=True, help="name=base_url")
    r.add_argument("--new", action="append", default=[], help="name=base_url, repeatable")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--minutes", type=float, default=230, help="start no new case after this")
    r.add_argument("--out", default="shard.json")
    r.set_defaults(fn=run)
    m = sub.add_parser("merge")
    m.add_argument("shards", nargs="+")
    m.add_argument("--trials", type=int, default=300)
    m.add_argument("--out", default="bench/results/llm.json")
    m.set_defaults(fn=merge)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
