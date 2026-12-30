"""The release decision.

Cases are drawn with probability proportional to the amount in dispute (auditors call this
monetary unit sampling), so the average of loss/amount over draws is rupees lost per rupee
disputed. Each case is forked twice, old model and new model. A random third of the cases, and all
of the first ten, also run the old model a second time as a control.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from . import agent, metrics
from .cases import Case
from .models import Model
from .stats import FIXED_HARM, FIXED_SAFE, SAFE_PRIOR, Bettor
from .telemetry import span
from .world import World

PASS, BLOCK, HOLD, INVALID = "PASS", "BLOCK", "HOLD", "INVALID"


@dataclass(frozen=True)
class Config:
    alpha: float = 0.05  # chance of blocking a model that is no worse
    beta: float = 0.05  # chance of passing a model that is worse than the margin
    margin: float = 0.03  # tolerated extra loss, in rupees per rupee disputed
    max_cases: int = 400
    min_verified: float = 0.9  # a PASS needs at least this share of cases verified
    min_cases_to_pass: int = 50  # lets the control catch a biased harness first
    control_alpha: float = 0.01
    control_share: float = 1 / 3  # cases that also run the old model twice
    control_first: int = 10  # the first cases always do, to catch a broken harness early
    learn_bets: bool = True  # False is the simpler version, kept for comparison


@dataclass(frozen=True)
class Arm:
    """What the gate needs from one run. `loss` is loss/amount clipped to [0, 1]."""

    loss: float
    calls: int
    tokens: int = 0
    unverified: bool = False

    @classmethod
    def of(cls, r: agent.RunResult, case: Case) -> Arm:
        loss = 0.0 if r.unverified else min(1.0, r.loss / case.amount)
        return cls(loss, r.model_calls, r.tokens, r.unverified)


@dataclass
class Verdict:
    decision: str
    reason: str
    cases: int = 0
    verified: int = 0
    model_calls: int = 0
    tokens: int = 0
    old_loss: float = 0.0  # rupees lost per 100 disputed
    new_loss: float = 0.0
    noise: float = 0.0  # share of control cases where the two old runs differed
    history: list[dict] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class Gate:
    """Feed it (old, old again or None, new) runs; it says when to stop."""

    def __init__(self, cfg: Config | None = None, seed: int = 0):
        self.cfg = c = cfg or Config()
        self.rng = random.Random(seed)
        harm, safe = (None, None) if c.learn_bets else (FIXED_HARM, FIXED_SAFE)
        self.worse = Bettor(c.alpha, fixed=harm)  # evidence that the new model loses more
        # Evidence that any extra loss is under the margin.
        self.safe = Bettor(c.beta, SAFE_PRIOR, fixed=safe)
        self.control = [Bettor(c.control_alpha / 2), Bettor(c.control_alpha / 2)]
        self.n = self.verified = self.calls = self.tokens = self.noisy = self.controls = 0
        self.sum_old = self.sum_new = 0.0
        self.history: list[dict] = []

    def wants_control(self, ahead: int = 0) -> bool:
        """Whether a coming case runs the old model twice. Decided before the case is seen."""
        return self.n + ahead < self.cfg.control_first or self.rng.random() < self.cfg.control_share

    def add(self, old: Arm, again: Arm | None, new: Arm) -> str | None:
        self.n += 1
        for a in filter(None, (old, again, new)):
            self.calls += a.calls
            self.tokens += a.tokens
        if old.unverified or (again and again.unverified):
            pass  # no trustworthy baseline: contributes nothing except lower coverage
        elif new.unverified:
            self.safe.update(self.cfg.margin - 1)  # worst case against passing, silent on blocking
        else:
            self.verified += 1
            base = (old.loss + again.loss) / 2 if again else old.loss
            diff = new.loss - base
            self.worse.update(diff)
            self.safe.update(self.cfg.margin - diff if diff > self.cfg.margin - 1 else 1.0)
            if again:
                self.controls += 1
                self.control[0].update(again.loss - old.loss)
                self.control[1].update(old.loss - again.loss)
                self.noisy += old.loss != again.loss
            self.sum_old += base
            self.sum_new += new.loss
        metrics.EVIDENCE.labels("worse").set(self.worse.wealth)
        metrics.EVIDENCE.labels("safe").set(self.safe.wealth)
        self.history.append({"n": self.n, "worse": round(self.worse.wealth, 4),
                             "safe": round(self.safe.wealth, 4), "calls": self.calls})
        return self.decision()

    def decision(self) -> str | None:
        if any(b.rejects for b in self.control):
            return INVALID
        if self.worse.rejects:
            return BLOCK
        covered = self.verified >= self.cfg.min_verified * self.n
        if self.safe.rejects and covered and self.n >= self.cfg.min_cases_to_pass:
            return PASS
        return HOLD if self.n >= self.cfg.max_cases else None

    def verdict(self) -> Verdict:
        d = self.decision() or HOLD
        v = max(1, self.verified)
        reason = {
            BLOCK: "the new model loses more money than the old one",
            PASS: f"any extra loss is under {self.cfg.margin:.0%} of the amount disputed",
            HOLD: "not enough evidence either way, so the old model stays",
            INVALID: "the old model disagrees with itself in one direction; the harness is biased",
        }[d]
        return Verdict(d, reason, self.n, self.verified, self.calls, self.tokens,
                       100 * self.sum_old / v, 100 * self.sum_new / v,
                       self.noisy / max(1, self.controls), self.history)


def draw(cases: list[Case], seed: int) -> Iterator[Case]:
    """Endless amount-weighted draws with replacement."""
    rng = random.Random(seed)
    weights = [c.amount for c in cases]
    while True:
        yield rng.choices(cases, weights)[0]


def run_gate(world: World, cases: list[Case], old: Model, new: Model, cfg: Config | None = None,
             seed: int = 0, workers: int = 4, starts: dict | None = None,
             on_case: Callable[[Gate, Case, list], None] | None = None) -> Verdict:
    """Fork real cases until the evidence is clear.

    `starts` maps case id to a recorded checkpoint (state, refunds_before) to resume from.
    """
    gate = Gate(cfg, seed)
    rng = random.Random(seed + 1)

    def one(case: Case, model: Model, s: int) -> agent.RunResult:
        state, before = (starts or {}).get(case.case_id, (None, None))
        with world.fork(state["snapshot_ref"] if state else 0) as db:
            return agent.run(db, case, model, s, state=state, refunds_before=before)

    stream = draw(cases, seed)
    with span("gate", {"swapgate.old": old.name, "swapgate.new": new.name}) as sp, \
            ThreadPoolExecutor(workers) as pool:
        batch = max(1, workers // 3)
        while gate.decision() is None:
            picked = [next(stream) for _ in range(batch)]
            jobs = []
            for i, c in enumerate(picked):
                again = old if gate.wants_control(i) else None
                jobs.append([m and pool.submit(one, c, m, rng.getrandbits(31))
                             for m in (old, again, new)])
            for c, futures in zip(picked, jobs, strict=True):
                runs = [f and f.result() for f in futures]
                if gate.decision() is None:
                    gate.add(*(r and Arm.of(r, c) for r in runs))
                    if on_case:
                        on_case(gate, c, runs)
        v = gate.verdict()
        sp.set_attribute("swapgate.decision", v.decision)
    metrics.GATES.labels(v.decision).inc()
    metrics.GATE_CASES.labels(v.decision).observe(v.cases)
    metrics.GATE_CALLS.labels(v.decision).observe(v.model_calls)
    metrics.LOSS.labels("old").set(v.old_loss)
    metrics.LOSS.labels("new").set(v.new_loss)
    metrics.NOISE.set(v.noise)
    return v
