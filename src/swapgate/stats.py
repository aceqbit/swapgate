"""Sequential tests that stay valid however often you look at them.

Each test keeps a "wealth" that starts at 1 and bets on every new case. If the hypothesis under
test is true, the expected wealth never grows, so by Ville's inequality the chance that it EVER
reaches 1/alpha is at most alpha. That is what makes it safe to stop the moment it does.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

GRID = np.linspace(0, 0.98, 50)  # bet sizes to choose from; below 1, so one loss never ruins it

# What each test starts out expecting, as (difference, number of cases) pairs. They only set the
# first bets. A poor guess costs a few cases and never the error guarantee.
HARM_PRIOR = ((0.6, 1.8), (-0.3, 0.6))
SAFE_PRIOR = ((0.03, 20),)

# Bet sizes of the simpler fixed-bet version, kept to measure what learning the bet is worth.
FIXED_HARM = (0.25, 0.5, 0.75, 0.95)
FIXED_SAFE = (0.6, 0.95)


class Bettor:
    """Tests H0: E[x] <= 0 for x in [-1, 1].

    The bet on each case is the one that would have grown the wealth most on the cases before it.
    It is chosen before the case is seen, which is all Ville's inequality needs, so learning the
    bet leaves the error guarantee untouched. With `fixed`, it averages those bet sizes instead.
    """

    def __init__(self, alpha: float, prior=HARM_PRIOR, fixed=None):
        self.alpha = alpha
        self.fixed = np.asarray(fixed) if fixed else None
        self.growth = sum(n * np.log1p(GRID * x) for x, n in prior)
        self.log_wealth = np.zeros(len(fixed) if fixed else 1)
        self.peak = 1.0

    @property
    def bet(self):
        return GRID[np.argmax(self.growth)] if self.fixed is None else self.fixed

    def update(self, x: float) -> None:
        if not -1 <= x <= 1:
            raise ValueError(f"x={x} is outside [-1, 1]")
        self.log_wealth += np.log1p(self.bet * x)
        self.growth = self.growth + np.log1p(GRID * x)
        self.peak = max(self.peak, self.wealth)

    @property
    def wealth(self) -> float:
        return float(np.mean(np.exp(self.log_wealth)))

    @property
    def rejects(self) -> bool:
        return self.peak >= 1 / self.alpha


def wealth_paths(x: np.ndarray, prior=HARM_PRIOR) -> np.ndarray:
    """The learning test on many sequences at once: x is (sequences, cases), so is the result."""
    grown = np.log1p(x[:, :, None] * GRID)
    before = np.cumsum(grown, axis=1) - grown + sum(n * np.log1p(GRID * v) for v, n in prior)
    bet = before.argmax(axis=2)[:, :, None]
    return np.exp(np.cumsum(np.take_along_axis(grown, bet, axis=2)[:, :, 0], axis=1))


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
