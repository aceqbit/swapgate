"""Sequential tests that stay valid however often you look at them.

Each test keeps a "wealth" that starts at 1 and bets on every new case. If the hypothesis under
test is true, the expected wealth never grows, so by Ville's inequality the chance that it EVER
reaches 1/alpha is at most alpha. That is what makes it safe to stop the moment it does.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

# Bet sizes, fixed in advance. Spotting harm needs a range because the size of the harm is unknown.
# Confirming safety wants large bets, because the usual result is no difference at all.
HARM_BETS = (0.25, 0.5, 0.75, 0.95)
SAFE_BETS = (0.6, 0.95)


class Bettor:
    """Tests H0: E[x] <= 0 for x in [-1, 1], as an average over several fixed bet sizes."""

    def __init__(self, alpha: float, bets=HARM_BETS):
        self.alpha = alpha
        self.bets = np.asarray(bets)
        self.log_wealth = np.zeros(len(self.bets))
        self.peak = 1.0

    def update(self, x: float) -> None:
        if not -1 <= x <= 1:
            raise ValueError(f"x={x} is outside [-1, 1]")
        self.log_wealth += np.log1p(self.bets * x)
        self.peak = max(self.peak, self.wealth)

    @property
    def wealth(self) -> float:
        return float(np.mean(np.exp(self.log_wealth)))

    @property
    def rejects(self) -> bool:
        return self.peak >= 1 / self.alpha


def fixed_sample_size(sd: float, margin: float, alpha: float, beta: float) -> int:
    """Cases a classic one-look z-test needs to detect `margin` at the same error rates."""
    z = NormalDist().inv_cdf
    return max(2, math.ceil(((z(1 - alpha) + z(1 - beta)) * sd / margin) ** 2))


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Confidence interval for a proportion."""
    z = NormalDist().inv_cdf(0.5 + conf / 2)
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)
