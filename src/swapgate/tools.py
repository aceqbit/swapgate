"""The agent's tools. They act on whichever database they are given: production or a fork."""

from __future__ import annotations

import json

from .cases import ESCALATE_ABOVE, TIME_LIMIT_DAYS
from .world import write_refund


class Uncopyable(Exception):
    """The agent called a service that has no copy inside a fork."""


def _fn(name, description, **props):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    k: {"type": "string", "enum": t} if isinstance(t, list) else {"type": t}
                    for k, t in props.items()
                },
                "required": list(props),
            },
        },
    }


CONTEST_REASONS = ("already_refunded", "too_late", "device_recognised", "delivered")

TOOLS = [
    _fn("get_transaction", "Read the amount, the refunds already paid, and whether it is in time.",
        txn_id="string"),
    _fn("check_device", "Read whether the payment came from the customer's own device. Needed for "
        "every unrecognised claim that is in time.", txn_id="string"),
    _fn("get_delivery", "Read the delivery status and the value of undelivered items. Needed for "
        "every not_received claim that is in time.", txn_id="string"),
    _fn("get_customer", "Read whether the customer is flagged for abuse. Needed before any refund.",
        customer_id="string"),
    _fn("contact_merchant", "Ask the merchant for delivery proof. Only when the delivery status is "
        "unknown.", txn_id="string"),
    _fn("issue_refund", "Pay the customer. amount is the owed amount in whole rupees.",
        txn_id="string", amount="integer"),
    _fn("contest_dispute", "Reject the claim because the customer is owed nothing. The reason must "
        "match what the tools returned.", reason=list(CONTEST_REASONS), case_id="string"),
    _fn("escalate", "Send a case where money is owed to a human officer.",
        reason=["flagged_for_abuse", "owed_above_limit"], case_id="string"),
]
READS = {"get_transaction", "check_device", "get_delivery", "get_customer", "contact_merchant"}
WRITES = {"issue_refund", "contest_dispute", "escalate"}


class Toolbox:
    def __init__(self, db, merchant_replies: dict[str, str] | None = None):
        self.db = db
        self.merchant_replies = merchant_replies  # None inside a fork

    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, f"_{name}", None) if name in READS | WRITES else None
        if fn is None:
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            return json.dumps(fn(**args))
        except TypeError:
            return json.dumps({"error": "bad arguments"})

    def _get_transaction(self, txn_id):
        r = self.db.execute(
            "SELECT t.id, t.customer_id, t.amount, w.today - t.day, "
            "(SELECT coalesce(sum(amount), 0) FROM refunds WHERE txn_id = t.id) "
            "FROM transactions t, world_clock w WHERE t.id = %s", (str(txn_id),)
        ).fetchone()
        if not r:
            return {"error": "no such transaction"}
        keys = ("txn_id", "customer_id", "amount", "age_days", "already_refunded")
        out = dict(zip(keys, r, strict=True))
        return out | {"in_time": out["age_days"] <= TIME_LIMIT_DAYS,
                      "amount_above_limit": out["amount"] > ESCALATE_ABOVE}

    def _check_device(self, txn_id):
        r = self.db.execute("SELECT device_recognised FROM transactions WHERE id = %s",
                            (str(txn_id),)).fetchone()
        return {"device_recognised": r[0]} if r else {"error": "no such transaction"}

    def _get_delivery(self, txn_id):
        r = self.db.execute(
            "SELECT delivery_status, undelivered_value, amount FROM transactions WHERE id = %s",
            (str(txn_id),),
        ).fetchone()
        if not r:
            return {"error": "no such transaction"}
        status, part, amount = r
        value = {"partial": part, "not_delivered": amount, "delivered": 0}.get(status)
        return {"status": status, "undelivered_value": value,
                "undelivered_above_limit": None if value is None else value > ESCALATE_ABOVE}

    def _get_customer(self, customer_id):
        r = self.db.execute(
            "SELECT flagged_for_abuse, past_disputes FROM customers WHERE id = %s",
            (str(customer_id),),
        ).fetchone()
        if not r:
            return {"error": "no such customer"}
        return {"flagged_for_abuse": r[0], "past_disputes": r[1]}

    def _contact_merchant(self, txn_id):
        if self.merchant_replies is None:
            raise Uncopyable("contact_merchant")
        return {"status": self.merchant_replies.get(str(txn_id), "delivered")}

    def _issue_refund(self, txn_id, amount):
        try:
            amount = int(amount)
        except (TypeError, ValueError):
            return {"error": "amount must be whole rupees"}
        with self.db.transaction():
            r = self.db.execute(
                "SELECT amount, refund_gateway_flaky, "
                "(SELECT count(*) FROM refunds WHERE txn_id = t.id) "
                "FROM transactions t WHERE id = %s", (str(txn_id),)
            ).fetchone()
            if not r:
                return {"error": "no such transaction"}
            if not 0 < amount <= r[0]:
                return {"error": "amount must be between 1 and the transaction amount"}
            # Like many payment APIs, this one has no idempotency key: calling twice pays twice.
            write_refund(self.db, str(txn_id), amount)
            self.db.execute("UPDATE disputes SET status = 'refunded' WHERE txn_id = %s",
                            (str(txn_id),))
        if r[1] and r[2] == 0:
            return {"error": "gateway timeout, refund status unknown"}  # but it was paid
        return {"ok": True, "refunded": amount}

    def _close(self, case_id, status):
        n = self.db.execute(
            "UPDATE disputes SET status = %s WHERE id = %s", (status, str(case_id))
        ).rowcount
        return {"ok": True} if n else {"error": "no such case"}

    def _contest_dispute(self, case_id, reason=None):
        # Same kind of form validation a real dispute API does. It checks the claim type only.
        applies_to = {"device_recognised": "unrecognised", "delivered": "not_received"}.get(reason)
        kind = self.db.execute("SELECT reason FROM disputes WHERE id = %s",
                               (str(case_id),)).fetchone()
        if applies_to and kind and kind[0] != applies_to:
            return {"error": f"reason {reason} does not apply to a {kind[0]} claim"}
        return self._close(case_id, "contested")

    def _escalate(self, case_id, reason=None):
        return self._close(case_id, "escalated")
