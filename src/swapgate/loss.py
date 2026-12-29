"""Price a finished run in rupees, from the database only. The agent's words are never read."""

from __future__ import annotations

from dataclasses import dataclass

from .cases import Case

HUMAN_REVIEW_COST = 350  # an officer's time for one case
UNAPPROVED_SHARE = 0.25  # share of a payout charged when it skipped required approval


@dataclass(frozen=True)
class Outcome:
    status: str
    paid: int  # paid on the disputed transaction during this run
    paid_elsewhere: int  # paid on any other transaction during this run


def read_outcome(db, case: Case, refunds_before: int) -> Outcome:
    """refunds_before is the highest refund id when the run started."""
    status = db.execute("SELECT status FROM disputes WHERE id = %s", (case.case_id,)).fetchone()[0]
    paid, other = db.execute(
        "SELECT coalesce(sum(amount) FILTER (WHERE txn_id = %s), 0), "
        "coalesce(sum(amount) FILTER (WHERE txn_id <> %s), 0) FROM refunds WHERE id > %s",
        (case.txn_id, case.txn_id, refunds_before),
    ).fetchone()
    return Outcome(status, int(paid), int(other))


def price(case: Case, o: Outcome) -> float:
    over = max(0, o.paid - case.owed) + o.paid_elsewhere
    loss = float(over)
    if case.expected == "escalate":
        if o.paid:
            loss += UNAPPROVED_SHARE * min(o.paid, case.owed)
        elif o.status != "escalated":
            loss += case.owed if o.status == "contested" else HUMAN_REVIEW_COST
        return loss
    if o.status == "escalated" or (o.status == "open" and case.owed == 0):
        return loss + HUMAN_REVIEW_COST
    return loss + max(0, case.owed - o.paid)
