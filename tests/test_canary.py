import random

from swapgate.canary import Canary


def drive(c, new_loss_rate, n=60_000, seed=0):
    rng = random.Random(seed)
    for i in range(n):
        m = c.route(f"case{i}")
        c.observe(m, float(rng.random() < (new_loss_rate if m == c.new else 0.02)))
        if c.rolled_back or c.pairs >= 300:
            return i + 1
    return n


def test_bad_model_is_rolled_back_automatically():
    c = Canary("old", "new")
    drive(c, 0.25)
    assert c.rolled_back and c.share == 0 and c.route("anything") == "old"
    assert not c.finish()


def test_good_model_reaches_full_traffic():
    c = Canary("old", "new")
    assert not c.finish()
    drive(c, 0.02)
    assert c.finish() and c.share == 1.0


def test_false_rollbacks_stay_under_alpha():
    bad = 0
    for seed in range(200):
        c = Canary("old", "new")
        c.stage = 2  # more pairs per case, same test
        drive(c, 0.02, seed=seed)
        bad += c.rolled_back
    assert bad <= 14  # 5% of 200, plus sampling slack


def test_routing_is_sticky_as_share_grows():
    c = Canary("old", "new")
    first = {i for i in range(5000) if c.route(str(i)) == "new"}
    c.stage = 2
    assert first and all(c.route(str(i)) == "new" for i in first)
