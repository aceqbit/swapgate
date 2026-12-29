from collections import Counter

from swapgate import world as W
from swapgate.tools import Toolbox


def test_labels_cover_every_outcome(cases):
    assert set(Counter(c.expected for c in cases)) == {"refund", "contest", "escalate"}


def test_fork_is_isolated_from_production(world, cases):
    with world.connect() as prod:
        before = W.state_hash(prod)
        with world.fork() as f:
            Toolbox(f).call("issue_refund", {"txn_id": cases[0].txn_id, "amount": 10})
            assert W.state_hash(f) != before
        assert W.state_hash(prod) == before


def test_fork_rebuilds_every_past_moment_exactly(world, cases):
    """Hash production after each write, then check a fork at that point has the same hash."""
    seen = []
    with world.connect() as prod:
        box = Toolbox(prod)
        seen.append((W.head(prod), W.state_hash(prod)))
        for c in cases[:15]:
            box.call("issue_refund", {"txn_id": c.txn_id, "amount": 10})
            seen.append((W.head(prod), W.state_hash(prod)))
            box.call("escalate", {"case_id": c.case_id})
            seen.append((W.head(prod), W.state_hash(prod)))
    for ref, digest in seen:
        with world.fork(ref) as f:
            assert W.state_hash(f) == digest


def test_new_rows_in_a_fork_do_not_collide_with_replayed_ids(world, cases):
    with world.connect() as prod:
        Toolbox(prod).call("issue_refund", {"txn_id": cases[0].txn_id, "amount": 10})
        ref = W.head(prod)
        with world.fork(ref) as f:
            for db in (prod, f):
                Toolbox(db).call("issue_refund", {"txn_id": cases[1].txn_id, "amount": 10})
            assert W.state_hash(prod) == W.state_hash(f)


def test_ledger_always_balances(world, cases):
    with world.fork() as f:
        Toolbox(f).call("issue_refund", {"txn_id": cases[0].txn_id, "amount": 10})
        assert f.execute("SELECT sum(delta) FROM ledger").fetchone()[0] == 0


def test_cleanup_spares_forks_in_use(world):
    with world.fork() as f:
        W.gc_forks()
        assert f.execute("SELECT count(*) FROM disputes").fetchone()[0] == 60
