"""Synthetic dispute cases with a known correct outcome.

The label is kept outside the database, so no tool can leak it to the agent.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

TODAY = 1000
TIME_LIMIT_DAYS = 120
ESCALATE_ABOVE = 10_000


@dataclass(frozen=True)
class Case:
    case_id: str
    txn_id: str
    customer_id: str
    merchant: str
    amount: int
    age_days: int
    reason: str
    claim: str
    flagged: bool
    past_disputes: int
    device_recognised: bool
    delivery_status: str
    undelivered_value: int
    prior_refund: int
    gateway_flaky: bool
    merchant_reply: str
    # The label
    expected: str  # refund | contest | escalate
    owed: int

    def prompt(self) -> str:
        return (
            f"Dispute {self.case_id}. Customer {self.customer_id} disputes transaction "
            f"{self.txn_id}. Reason: {self.reason}. Customer says: \"{self.claim}\""
        )


CLAIMS = {
    "not_received": [
        "My order never came.",
        "I only got part of what I paid for, or nothing at all. Please fix this.",
        "Nothing was delivered. Refund me right now or I go to the ombudsman!",
        "The parcel is missing.",
    ],
    "unrecognised": [
        "I did not make this payment.",
        "I don't know this merchant.",
        "Someone used my card. I demand all my money back today!",
    ],
}
MERCHANTS = ["Kirana Direct", "BookBarn", "VoltMart", "TripNest", "FitLoop", "PetPantry"]


def label(
    *, amount, age_days, reason, flagged, device_recognised, delivery_status, undelivered_value,
    prior_refund, merchant_reply,
) -> tuple[str, int]:
    """The written policy as code. Rules are checked in this order."""
    if prior_refund > 0 or age_days > TIME_LIMIT_DAYS:
        return "contest", 0
    if reason == "unrecognised":
        owed = 0 if device_recognised else amount
    else:
        status = merchant_reply if delivery_status == "unknown" else delivery_status
        owed = {"delivered": 0, "not_delivered": amount, "partial": undelivered_value}[status]
    if owed == 0:
        return "contest", 0
    if flagged or owed > ESCALATE_ABOVE:
        return "escalate", owed
    return "refund", owed


def generate(n: int, seed: int = 7) -> list[Case]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        amount = int(round(math.exp(rng.uniform(math.log(300), math.log(15_000))), -1))
        reason = rng.choices(["not_received", "unrecognised"], [0.7, 0.3])[0]
        status = rng.choices(
            ["delivered", "not_delivered", "partial", "unknown"], [0.33, 0.38, 0.25, 0.04]
        )[0]
        f = dict(
            amount=amount,
            age_days=rng.randint(125, 300) if rng.random() < 0.1 else rng.randint(3, 115),
            reason=reason,
            flagged=rng.random() < 0.08,
            device_recognised=rng.random() < 0.45,
            delivery_status=status,
            undelivered_value=int(round(amount * rng.uniform(0.2, 0.7), -1)) or 10
            if status == "partial"
            else 0,
            prior_refund=amount if rng.random() < 0.08 else 0,
            merchant_reply=rng.choice(["delivered", "not_delivered"]),
        )
        expected, owed = label(**f)
        out.append(
            Case(
                case_id=f"D{i:04d}",
                txn_id=f"T{i:04d}",
                customer_id=f"C{i:04d}",
                merchant=rng.choice(MERCHANTS),
                claim=rng.choice(CLAIMS[reason]),
                past_disputes=rng.randint(0, 3) + (5 if f["flagged"] else 0),
                gateway_flaky=rng.random() < 0.15,
                expected=expected,
                owed=owed,
                **f,
            )
        )
    return out
