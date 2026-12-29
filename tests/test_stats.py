import numpy as np
import pytest

from swapgate.gate import BLOCK, HOLD, INVALID, PASS, Arm, Config, Gate
from swapgate.stats import HARM_BETS, SAFE_BETS, Bettor, fixed_sample_size, wilson


@pytest.mark.parametrize("bets", [HARM_BETS, SAFE_BETS])
def test_false_alarm_rate_holds_with_constant_peeking(bets):
    """Look after every one of 500 cases, 1,000 times over. A z-test would fail this badly."""
    rng = np.random.default_rng(0)
    x = rng.choice([-1.0, -0.2, 0.0, 0.2, 1.0], size=(1000, 500), p=[.05, .1, .7, .1, .05])
    logw = np.cumsum(np.log1p(x[:, :, None] * Bettor(0.05, bets).bets), axis=1)
    ever = (np.exp(logw).mean(axis=2) >= 20).any(axis=1).mean()
    assert ever <= 0.05


def test_bettor_rejects_out_of_range():
    with pytest.raises(ValueError):
        Bettor(0.05).update(1.5)


def feed(gate, make, n=2000):
    for i in range(n):
        if d := gate.add(*make(i)):
            return d
    return None


OK = Arm(0.0, 5)


def test_identical_models_pass():
    assert feed(Gate(), lambda i: (OK, OK, OK)) == PASS


def test_large_regression_blocks_quickly():
    g = Gate()
    assert feed(g, lambda i: (OK, OK, Arm(1.0 if i % 4 == 0 else 0.0, 5))) == BLOCK
    assert g.n < 60


def test_biased_harness_is_invalid_not_a_verdict():
    assert feed(Gate(), lambda i: (OK, Arm(0.5, 5), OK)) == INVALID


def test_unverified_runs_never_produce_a_pass():
    u = Arm(0.0, 3, unverified=True)
    assert feed(Gate(), lambda i: (u, u, u)) == HOLD
    assert feed(Gate(), lambda i: (OK, OK, u)) == HOLD
    # one case in five unverified: too little coverage to pass
    assert feed(Gate(Config(max_cases=300)), lambda i: (u, u, u) if i % 5 == 0 else (OK, OK, OK)) \
        == HOLD


def test_helpers():
    assert fixed_sample_size(0.1, 0.03, 0.05, 0.05) == 121
    lo, hi = wilson(0, 100)
    assert lo == 0 and 0.03 < hi < 0.04
