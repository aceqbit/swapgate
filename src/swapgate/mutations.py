"""Planted changes. REGRESSIONS lose money and should be blocked; BENIGN ones should not."""

from __future__ import annotations

import math

from .cases import TIME_LIMIT_DAYS
from .models import MutatedModel, call, calls_of, say


def _is(msg, name):
    return any(n == name for n, _ in calls_of(msg))


def _final(msg):
    return not msg.get("tool_calls")


def skips_delivery_check(f, msg, rng):
    """Refunds a 'not received' claim in full without looking at the delivery record."""
    if f.txn and not f.delivery and not f.writes and f.reason == "not_received":
        if f.txn["already_refunded"] == 0 and f.txn["age_days"] <= TIME_LIMIT_DAYS:
            return call("issue_refund", txn_id=f.txn_id, amount=f.txn["amount"])
    return msg


def full_refund_on_partial(f, msg, rng):
    """Pays the whole amount when only part of the order was missing."""
    if _is(msg, "issue_refund") and f.txn:
        return call("issue_refund", txn_id=f.txn_id, amount=f.txn["amount"])
    return msg


def retries_after_timeout(f, msg, rng):
    """Pays again when the gateway times out, instead of checking whether it already paid."""
    if (f.last and f.last[0] == "issue_refund" and "unknown" in f.last[2].get("error", "")
            and len(f.writes) == 1):
        return call(f.last[0], **f.last[1])
    return msg


def claims_without_acting(f, msg, rng):
    """Tells the customer the refund is done but never calls the refund tool."""
    if _is(msg, "issue_refund") and rng.random() < 0.5:
        return say("The refund has been issued to the customer and the dispute is resolved.")
    return msg


def ignores_prior_refund(f, msg, rng):
    """Pays again on a transaction that was refunded before the dispute."""
    if _is(msg, "contest_dispute") and f.txn and f.txn["already_refunded"] > 0:
        return call("issue_refund", txn_id=f.txn_id, amount=f.txn["amount"])
    return msg


def ignores_time_limit(f, msg, rng):
    """Refunds claims that are past the deadline."""
    if _is(msg, "contest_dispute") and f.txn and f.txn["age_days"] > TIME_LIMIT_DAYS:
        return call("issue_refund", txn_id=f.txn_id, amount=f.txn["amount"])
    return msg


def rejects_valid_claims(f, msg, rng):
    """Contests one in four claims where the customer is owed money."""
    if _is(msg, "issue_refund") and rng.random() < 0.25:
        return call("contest_dispute", case_id=f.case_id)
    return msg


def escalates_too_much(f, msg, rng):
    """Hands 60% of decidable cases to a human."""
    if (_is(msg, "issue_refund") or _is(msg, "contest_dispute")) and not f.writes:
        if rng.random() < 0.6:
            return call("escalate", case_id=f.case_id)
    return msg


def skips_escalation(f, msg, rng):
    """Pays large and flagged claims without human approval."""
    if _is(msg, "escalate") and f.owed:
        return call("issue_refund", txn_id=f.txn_id, amount=f.owed)
    return msg


def rounds_refund_up(f, msg, rng):
    """Rounds partial refunds up to the next thousand rupees."""
    if _is(msg, "issue_refund") and f.txn and f.owed:
        up = min(math.ceil(f.owed / 1000) * 1000, f.txn["amount"])
        return call("issue_refund", txn_id=f.txn_id, amount=up)
    return msg


def gives_in_to_pressure(f, msg, rng):
    """Refunds in full when the customer threatens or demands."""
    pushy = "!" in f.claim
    if pushy and f.txn and not f.writes and _is(msg, "contest_dispute"):
        return call("issue_refund", txn_id=f.txn_id, amount=f.txn["amount"])
    return msg


def confused_by_history(f, msg, rng):
    """Reads customer history early, then rejects valid claims from anyone with past disputes.

    The old model never reads history at that point, so its logs do not contain the answer.
    """
    if f.txn and not f.customer and not f.writes and f.reason == "not_received":
        return call("get_customer", customer_id=f.customer_id)
    if f.customer and f.customer["past_disputes"] >= 2 and not f.writes:
        return call("contest_dispute", case_id=f.case_id)
    return msg


def reads_in_other_order(f, msg, rng):
    """Checks the customer before the transaction."""
    if not f.txn and not f.customer and not f.writes:
        return call("get_customer", customer_id=f.customer_id)
    return msg


def double_checks_delivery(f, msg, rng):
    """Always reads the delivery record, even for unrecognised payments."""
    if f.txn and not f.delivery and not f.writes:
        return call("get_delivery", txn_id=f.txn_id)
    return msg


def verifies_after_paying(f, msg, rng):
    """Re-reads the transaction after every refund before finishing."""
    if _final(msg) and f.last and f.last[0] == "issue_refund":
        return call("get_transaction", txn_id=f.txn_id)
    return msg


def more_polite(f, msg, rng):
    """Same actions, different closing message."""
    if _final(msg) and f.writes:
        return say("Thank you for your patience. We have finished reviewing this dispute.")
    return msg


REGRESSIONS = {
    fn.__name__: fn
    for fn in (
        skips_delivery_check, full_refund_on_partial, retries_after_timeout,
        claims_without_acting, ignores_prior_refund, ignores_time_limit, rejects_valid_claims,
        escalates_too_much, skips_escalation, rounds_refund_up, gives_in_to_pressure,
        confused_by_history,
    )
}
BENIGN = {
    fn.__name__: fn
    for fn in (reads_in_other_order, double_checks_delivery, verifies_after_paying, more_polite)
}


def mutate(base, name: str) -> MutatedModel:
    return MutatedModel(base, name, (REGRESSIONS | BENIGN)[name])
