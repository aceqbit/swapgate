"""Shared benchmark plumbing: run every arm on every case once, then replay the gate's decision
many times over different case orders without paying for new model calls."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from statistics import NormalDist

import numpy as np

from swapgate.gate import BLOCK, HOLD, PASS, Arm, Config, Gate
from swapgate.stats import SAFE_PRIOR, wealth_paths


def trial(pool, cases, weights, rng, cfg: Config, skip=False) -> Gate:
    """One gate run. `pool[case_id]` is (list of old arms, list of new arms).

    Old arms are drawn without replacement so the two controls are different runs. When the new
    model IS the old model, both lists are the same object and the third run is distinct too."""
    g = Gate(cfg, rng.getrandbits(31))
    while g.decision() is None:
        c = rng.choices(cases, weights)[0]
        old, new = pool[c.case_id]
        if old is new:
            a, b, n = rng.sample(old, 3)
        else:
            a, b = rng.sample(old, 2)
            n = rng.choice(new)
        if skip and n.unverified:  # "the log can't answer, so ignore the case"
            a = n
        g.add(a, b if g.wants_control() else None, n)
    return g


def summarise(pool, cases, trials: int, seed: int, cfg: Config, skip=False) -> dict:
    rng = random.Random(seed)
    weights = [c.amount for c in cases]
    got, ns, calls = Counter(), [], []
    for _ in range(trials):
        g = trial(pool, cases, weights, rng, cfg, skip)
        got[g.decision()] += 1
        ns.append(g.n)
        calls.append(g.calls)
    return {
        "block": got[BLOCK] / trials, "pass": got[PASS] / trials, "hold": got[HOLD] / trials,
        "invalid": got["INVALID"] / trials,
        "mean_cases": sum(ns) / trials, "mean_calls": sum(calls) / trials,
        "p95_cases": float(np.percentile(ns, 95)), "calls_per_case": sum(calls) / sum(ns),
    }


def diffs(pool, cases, n: int = 20_000, seed: int = 0) -> np.ndarray:
    """Amount-weighted draws of new loss minus the mean of two old losses."""
    rng = np.random.default_rng(seed)
    w = np.array([c.amount for c in cases], float)
    d = []
    for i in rng.choice(len(cases), n, p=w / w.sum()):
        old, new = pool[cases[i].case_id]
        if old is new:
            a, b, x = (old[j] for j in rng.permutation(len(old))[:3])
        else:
            a, b = (old[j] for j in rng.permutation(len(old))[:2])
            x = new[rng.integers(len(new))]
        if not a.unverified and not b.unverified:
            d.append((x.loss if not x.unverified else 1.0) - (a.loss + b.loss) / 2)
    return np.array(d)


def fixed_pass_rate(d: np.ndarray, n: int, cfg: Config, trials: int = 4000) -> float:
    """How often a one-look z-test on n cases would pass a candidate with these differences."""
    rng = np.random.default_rng(1)
    s = d[rng.integers(len(d), size=(trials, n))]
    upper = s.mean(1) + NormalDist().inv_cdf(1 - cfg.beta) * s.std(1, ddof=1) / np.sqrt(n)
    return float((upper < cfg.margin).mean())


def size_fixed_test(noise: np.ndarray, bad: list[np.ndarray], cfg: Config) -> dict:
    """Smallest one-look test that passes the unchanged model and slips no candidate in `bad`
    more often than the configured rates."""
    for n in range(20, 1001, 10):
        worst = max(fixed_pass_rate(d, n, cfg) for d in bad)
        ok = fixed_pass_rate(noise, n, cfg)
        if worst <= cfg.beta and ok >= 1 - cfg.alpha:
            break
    return {"cases": n, "worst_slip": worst, "passes_unchanged": ok}


def edge_cases(noise: np.ndarray, cfg: Config) -> dict[str, np.ndarray]:
    """Regressions that cost exactly the tolerated limit, from common-and-small to rare-and-total.
    Passing any of them more often than `beta` breaks the promise a release gate makes."""
    rng = np.random.default_rng(2)
    base = noise - noise.mean()
    out = {}
    for size in (0.1, 0.25, 0.5, 1.0):
        hit = rng.random(len(base)) < cfg.margin / size
        d = np.clip(base + size * hit, -1, 1)
        for _ in range(50):  # clipping lowers the average a little; add hits until it is exact
            short = cfg.margin - d.mean()
            if short <= 0:
                break
            d = np.where(rng.random(len(d)) < short / size, np.clip(base + size, -1, 1), d)
        out[f"{size:.0%} lost in 1 of {size / cfg.margin:.0f} cases"] = d
    return out


def sequential_pass_rate(d: np.ndarray, cfg: Config, trials: int = 4000) -> float:
    """How often SwapGate's own test would pass a candidate with these differences."""
    x = d[np.random.default_rng(3).integers(len(d), size=(trials, cfg.max_cases))]
    x = np.clip(cfg.margin - x, -1, 1)
    return float((wealth_paths(x, SAFE_PRIOR).max(axis=1) >= 1 / cfg.beta).mean())


def ablation(pools: dict[str, dict], rows: dict, cases, trials: int, cfg: Config) -> dict:
    """What each of the two savings is worth, on every costly change and on the unchanged model."""
    out = {}
    for label, c in {"fixed bets, control on every case":
                     replace(cfg, learn_bets=False, control_share=1.0),
                     "fixed bets, control on a third": replace(cfg, learn_bets=False)}.items():
        got = {n: summarise(p, cases, trials, 1, c) for n, p in pools.items()
               if n == "unchanged" or rows[n]["kind"] in ("on_path", "off_path")}
        same = got.pop("unchanged")
        out[label] = {"calls_bad": float(np.mean([r["mean_calls"] for r in got.values()])),
                      "calls_same": same["mean_calls"],
                      "blocked": sum(r["block"] >= 0.95 for r in got.values())}
    must = [r["swapgate"] for r in rows.values() if r["kind"] in ("on_path", "off_path")]
    out["SwapGate"] = {"calls_bad": float(np.mean([r["mean_calls"] for r in must])),
                       "calls_same": rows["unchanged"]["swapgate"]["mean_calls"],
                       "blocked": sum(r["block"] >= 0.95 for r in must)}
    return out


def compare_fixed(rows: dict, noise: np.ndarray, known: list[np.ndarray], cfg: Config) -> dict:
    """Two fixed-size alternatives.

    same_evidence: the same test, but run on one test set chosen in advance, so it must be big
                   enough for the hardest candidate.
    z_test:        a classic one-look z-test that was told every candidate and sized for them.
    """
    z = size_fixed_test(noise, known, cfg)
    must = [r for r in rows.values() if r["kind"] in ("on_path", "off_path")]
    size = max(r["swapgate"]["p95_cases"] for r in [*must, rows["unchanged"]])
    bad = float(np.mean([r["swapgate"]["mean_cases"] for r in must]))
    good = rows["unchanged"]["swapgate"]["mean_cases"]
    per_bad = [r["swapgate"]["mean_calls"] / (size * r["swapgate"]["calls_per_case"]) for r in must]
    return {
        "swapgate_cases_bad": bad, "swapgate_cases_same": good,
        "same_evidence_cases": size,
        "calls_saved_bad": 1 - float(np.mean(per_bad)), "calls_saved_same": 1 - good / size,
        "z_test": z,
        "edge_slips": {k: {"z_test": fixed_pass_rate(d, z["cases"], cfg),
                           "swapgate": sequential_pass_rate(d, cfg)}
                       for k, d in edge_cases(noise, cfg).items()},
    }


def excess(pool, cases) -> float:
    """True extra loss of the new model on this pool, in rupees per rupee disputed."""
    total = sum(c.amount for c in cases)
    s = 0.0
    for c in cases:
        old, new = pool[c.case_id]
        old, new = ([a.loss for a in arms if not a.unverified] for arms in (old, new))
        if old and new:
            s += c.amount * (sum(new) / len(new) - sum(old) / len(old))
    return s / total


def arm(loss: float | None, calls: int, case) -> Arm:
    if loss is None:
        return Arm(0.0, calls, unverified=True)
    return Arm(min(1.0, loss / case.amount), calls)
