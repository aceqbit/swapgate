"""Shared benchmark plumbing: run every arm on every case once, then replay the gate's decision
many times over different case orders without paying for new model calls."""

from __future__ import annotations

import random
from collections import Counter
from statistics import NormalDist

import numpy as np

from swapgate.gate import BLOCK, HOLD, PASS, Arm, Config, Gate


def trial(pool, cases, weights, rng, cfg: Config, skip=False) -> Gate:
    """One gate run. `pool[case_id]` is (list of old arms, list of new arms).

    Old arms are drawn without replacement so the two controls are different runs. When the new
    model IS the old model, both lists are the same object and the third run is distinct too."""
    g = Gate(cfg)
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
        g.add(a, b, n)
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


def at_margin(noise: np.ndarray, cfg: Config) -> list[np.ndarray]:
    """Regressions sitting exactly at the tolerated limit, from common-and-small to rare-and-total.
    A test has to be sized for these, because nobody knows the regression in advance."""
    rng = np.random.default_rng(2)
    base = noise - noise.mean()
    out = []
    for size in (0.05, 0.1, 0.25, 0.5, 1.0):
        hit = rng.random(len(base)) < cfg.margin / size
        out.append(np.clip(base + size * hit, -1, 1))
    return out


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
