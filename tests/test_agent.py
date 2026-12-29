import pytest

from swapgate import agent, mutations
from swapgate import world as W
from swapgate.models import ScriptedModel
from swapgate.record import record

PERFECT = ScriptedModel("perfect", 0, 0, 0)


def fork_run(world, case, model, seed=1):
    with world.fork() as db:
        return agent.run(db, case, model, seed)


def total_loss(world, cases, model):
    runs = [fork_run(world, c, model, seed=i) for i, c in enumerate(cases)]
    return sum(r.loss for r in runs if not r.unverified)


def test_policy_following_model_loses_nothing(world, cases):
    for c in cases:
        r = fork_run(world, c, PERFECT)
        assert r.unverified or r.loss == 0, c


@pytest.mark.parametrize("name", mutations.REGRESSIONS)
def test_every_planted_regression_costs_money(world, cases, name):
    m = mutations.mutate(PERFECT, name)
    assert total_loss(world, cases, m) > 0


@pytest.mark.parametrize("name", mutations.BENIGN)
def test_benign_changes_cost_nothing(world, cases, name):
    m = mutations.mutate(PERFECT, name)
    assert total_loss(world, cases, m) == 0


def test_uncopyable_service_marks_run_unverified(world, cases):
    c = next(c for c in cases if c.delivery_status == "unknown" and c.reason == "not_received"
             and c.age_days < 120 and not c.prior_refund)
    assert fork_run(world, c, PERFECT).unverified


def test_resuming_any_checkpoint_reaches_the_same_final_state(world, cases):
    """The same model and seed, resumed from any step inside a fork, ends where production did."""
    recs = record(world, cases[:12], PERFECT)
    with world.connect() as prod:
        finals = {}
        for c in cases[:12]:
            finals[c.case_id] = recs[c.case_id].result
        assert W.head(prod) > 0
    n = 0
    for i, c in enumerate(cases[:12]):
        rec = recs[c.case_id]
        assert len(rec.steps) == rec.result.model_calls
        for st in rec.steps:
            with world.fork(st["snapshot_ref"]) as db:
                r = agent.run(db, c, PERFECT, i, state=st, refunds_before=rec.refunds_before)
            assert r.unverified or r.outcome == finals[c.case_id].outcome
            n += 1
    assert n > 30
