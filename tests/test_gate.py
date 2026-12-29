import pytest

from swapgate import mutations
from swapgate.baselines import cassette, teacher_forced
from swapgate.cases import generate
from swapgate.gate import BLOCK, PASS, run_gate
from swapgate.models import ScriptedModel
from swapgate.record import record
from swapgate.world import World

OLD = ScriptedModel("old")


@pytest.fixture(scope="module")
def big():
    cases = generate(200, seed=3)
    w = World("sg_test_gate").create(cases)
    yield w, cases
    w.destroy()


def test_gate_blocks_a_planted_regression(big):
    w, cases = big
    v = run_gate(w, cases, OLD, mutations.mutate(OLD, "full_refund_on_partial"), seed=1)
    assert v.decision == BLOCK, v.reason


def test_gate_passes_an_unchanged_model(big):
    w, cases = big
    v = run_gate(w, cases, OLD, ScriptedModel("same behaviour"), seed=2)
    assert v.decision == PASS, v.reason
    assert v.noise > 0  # the old model really does disagree with itself


def test_gate_resumes_from_production_checkpoints(big):
    w, cases = big
    subset = cases[:40]
    recs = record(w, subset, OLD)
    starts = {k: (r.steps[len(r.steps) // 2], r.refunds_before) for k, r in recs.items()}
    v = run_gate(w, subset, OLD, mutations.mutate(OLD, "skips_escalation"), seed=3, starts=starts)
    assert v.model_calls / (3 * v.cases) < 5  # shorter than a full run
    assert v.decision == BLOCK, v.reason


def test_replay_baselines_agree_with_the_log_for_the_same_model(big):
    w, cases = big
    perfect = ScriptedModel("perfect", 0, 0, 0)
    recs = record(w, cases[40:60], perfect)
    for i, c in enumerate(cases[40:60]):
        assert teacher_forced(c, recs[c.case_id], perfect, i)[0] == 0
        assert cassette(c, recs[c.case_id], perfect, i)[0] == 0
