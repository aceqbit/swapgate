"""Roll a passing model out to a growing share of live traffic, and pull it back on its own.

Live cases cannot be forked three ways for free, so each case goes to one model. Cases are paired
in arrival order (one on the old model, one on the new) and the same always-valid test watches the
difference. A rollback therefore has the same false alarm guarantee as the gate.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field

from . import metrics
from .stats import Bettor

STAGES = (0.01, 0.05, 0.25, 1.0)


@dataclass
class Canary:
    old: str
    new: str
    pairs_per_stage: int = 100
    alpha: float = 0.05
    stage: int = 0
    rolled_back: bool = False
    pairs: int = 0
    log: list[str] = field(default_factory=list)

    def __post_init__(self):
        self._test = Bettor(self.alpha)
        self._waiting = {"old": deque(maxlen=1000), "new": deque(maxlen=1000)}

    @property
    def share(self) -> float:
        return 0.0 if self.rolled_back else STAGES[self.stage]

    def route(self, case_id: str) -> str:
        """Sticky: the same case always lands on the same model while the share is unchanged,
        and a case already on the new model stays there as the share grows."""
        h = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:8], "big") / 2**64
        return self.new if h < self.share else self.old

    def observe(self, model: str, loss: float) -> None:
        """Report a finished live case. `loss` is rupees lost per rupee disputed, in [0, 1]."""
        if self.rolled_back:
            return
        self._waiting["new" if model == self.new else "old"].append(loss)
        if not (self._waiting["new"] and self._waiting["old"]):
            return
        self._test.update(self._waiting["new"].popleft() - self._waiting["old"].popleft())
        self.pairs += 1
        if self._test.rejects:
            self.rolled_back = True
            metrics.ROLLBACKS.inc()
            self.log.append(f"rolled back to {self.old} after {self.pairs} pairs")
        elif self.pairs >= self.pairs_per_stage * (self.stage + 1) and self.stage < 2:
            self.stage += 1
            self.log.append(f"share raised to {self.share:.0%} after {self.pairs} pairs")
        metrics.CANARY_SHARE.set(self.share)

    def finish(self) -> bool:
        """Move to full traffic. Refused until every monitored stage is complete."""
        if self.rolled_back or self.pairs < self.pairs_per_stage * 3:
            return False
        self.stage = 3
        metrics.CANARY_SHARE.set(self.share)
        self.log.append(f"{self.new} now takes all traffic")
        return True
