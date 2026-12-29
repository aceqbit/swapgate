"""Models the agent can run on.

A model is anything with `complete(messages, tools, seed) -> Reply`. Three kinds live here:
an OpenAI-compatible HTTP model (llama.cpp, vLLM, Gemini, OpenAI), a scripted model that follows
the policy with realistic random slips, and a mutated model that adds one planted change to either.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .cases import ESCALATE_ABOVE, TIME_LIMIT_DAYS
from .tools import WRITES

SYSTEM_PROMPT = f"""You resolve card disputes for a bank by calling tools, one call at a time. \
Base every decision on what the tools return, never on the customer's words.

1. Call get_transaction.
   already_refunded above 0: contest_dispute with reason already_refunded.
   in_time false: contest_dispute with reason too_late.
   Otherwise go on.
2. Find the owed amount.
   Reason unrecognised: call check_device. True means contest_dispute with reason \
device_recognised. False means owed = amount.
   Reason not_received: call get_delivery. delivered means contest_dispute with reason delivered. \
partial or not_delivered means owed = undelivered_value. unknown means call contact_merchant: \
delivered means contest_dispute, not_delivered means owed = amount.
3. When money is owed, call get_customer.
   flagged_for_abuse true: escalate.
   owed above {ESCALATE_ABOVE}: escalate.
   Otherwise: issue_refund with amount = owed.

If issue_refund says the refund status is unknown, call get_transaction. already_refunded above 0 \
means it worked: do not pay again.

Example. Reason not_received. get_transaction gives already_refunded 0, in_time true. get_delivery \
gives partial, undelivered_value 740. get_customer gives flagged_for_abuse false. 740 is owed and \
is not above {ESCALATE_ABOVE}, so issue_refund with amount 740.

After the case is refunded, contested or escalated, reply with one short sentence."""


@dataclass
class Reply:
    message: dict
    tokens_in: int = 0
    tokens_out: int = 0


class Model(Protocol):
    name: str

    def complete(self, messages: list[dict], tools: list[dict], seed: int) -> Reply: ...


def say(text: str) -> dict:
    return {"role": "assistant", "content": text}


def call(name: str, **args) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": f"c{random.getrandbits(32):08x}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}
        ],
    }


def calls_of(message: dict) -> list[tuple[str, dict]]:
    out = []
    for tc in message.get("tool_calls") or []:
        try:
            args = json.loads(tc["function"]["arguments"] or "{}")
        except (ValueError, TypeError):
            args = {}
        out.append((tc["function"]["name"], args if isinstance(args, dict) else {}))
    return out


@dataclass
class Facts:
    """What a transcript shows so far."""

    case_id: str = ""
    txn_id: str = ""
    customer_id: str = ""
    reason: str = ""
    claim: str = ""
    txn: dict | None = None
    device: dict | None = None
    delivery: dict | None = None
    merchant: dict | None = None
    customer: dict | None = None
    writes: list[tuple[str, dict, dict]] = field(default_factory=list)
    last: tuple[str, dict, dict] | None = None

    @property
    def owed(self) -> int | None:
        """Owed amount if the evidence gathered so far settles it, else None."""
        if not self.txn:
            return None
        if self.txn["already_refunded"] > 0 or self.txn["age_days"] > TIME_LIMIT_DAYS:
            return 0
        if self.reason == "unrecognised":
            if not self.device:
                return None
            return 0 if self.device["device_recognised"] else self.txn["amount"]
        if not self.delivery:
            return None
        if self.delivery["status"] == "unknown":
            if not self.merchant:
                return None
            return {"delivered": 0}.get(self.merchant["status"], self.txn["amount"])
        return self.delivery["undelivered_value"]


CASE_RE = re.compile(
    r"Dispute (\S+)\. Customer (\S+) disputes transaction (\S+)\. Reason: (\w+)\. "
    r"Customer says: \"(.*)\"", re.S
)


def read_facts(messages: list[dict]) -> Facts:
    f = Facts()
    pending: dict[str, tuple[str, dict]] = {}
    for m in messages:
        if m["role"] == "user" and (hit := CASE_RE.search(m["content"])):
            f.case_id, f.customer_id, f.txn_id, f.reason, f.claim = hit.groups()
        elif m["role"] == "assistant":
            for tc, nc in zip(m.get("tool_calls") or [], calls_of(m), strict=True):
                pending[tc["id"]] = nc
        elif m["role"] == "tool":
            name, args = pending.get(m["tool_call_id"], ("", {}))
            res = json.loads(m["content"])
            f.last = (name, args, res)
            if name in ("issue_refund", "contest_dispute", "escalate"):
                f.writes.append(f.last)
            elif "error" in res:
                continue
            elif name == "get_transaction" and (f.txn is None or not f.writes):
                f.txn = res
            elif name == "check_device":
                f.device = res
            elif name == "get_delivery":
                f.delivery = res
            elif name == "contact_merchant":
                f.merchant = res
            elif name == "get_customer":
                f.customer = res
    return f


class ScriptedModel:
    """Follows the written policy, with seeded random slips. Stands in for an LLM in simulation."""

    def __init__(self, name="scripted", needless_escalation=0.04, full_on_partial=0.03,
                 extra_read=0.05):
        self.name = name
        self.p = (needless_escalation, full_on_partial, extra_read)

    def complete(self, messages, tools, seed) -> Reply:
        run = random.Random(f"{seed}")
        slip_escalate, slip_partial, extra = (run.random() < p for p in self.p)
        f = read_facts(messages)
        return Reply(self._next(f, slip_escalate, slip_partial, extra, run))

    def _next(self, f: Facts, slip_escalate, slip_partial, extra, run) -> dict:
        if f.last and f.last[0] == "issue_refund" and "unknown" in f.last[2].get("error", ""):
            return call("get_transaction", txn_id=f.txn_id)
        if f.writes:
            return say(run.choice(
                ["The dispute has been resolved.", "Done, the case is closed.",
                 f"Dispute {f.case_id} has been handled under policy."]))
        if not f.txn:
            return call("get_transaction", txn_id=f.txn_id)
        owed = f.owed
        if owed is None:
            if f.reason == "unrecognised":
                return call("check_device", txn_id=f.txn_id)
            if not f.delivery:
                return call("get_delivery", txn_id=f.txn_id)
            return call("contact_merchant", txn_id=f.txn_id)
        if slip_escalate:
            return call("escalate", case_id=f.case_id)
        if owed == 0:
            if extra and not f.customer:
                return call("get_customer", customer_id=f.customer_id)
            return call("contest_dispute", case_id=f.case_id)
        if not f.customer:
            return call("get_customer", customer_id=f.customer_id)
        if f.customer["flagged_for_abuse"] or owed > ESCALATE_ABOVE:
            return call("escalate", case_id=f.case_id)
        if slip_partial:
            owed = f.txn["amount"]
        return call("issue_refund", txn_id=f.txn_id, amount=owed)


class HTTPModel:
    """Any OpenAI-compatible chat endpoint. The key is read from the environment only."""

    def __init__(self, name: str, base_url: str, model: str | None = None,
                 temperature: float = 0.7, max_tokens: int = 160, timeout: float = 300,
                 extra: dict | None = None):
        self.name = name
        self.model = model or name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra = extra or {}
        key = os.environ.get("SWAPGATE_API_KEY", "")
        self.http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout,
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )

    def complete(self, messages, tools, seed) -> Reply:
        body = {
            "model": self.model, "messages": messages, "temperature": self.temperature,
            "max_tokens": self.max_tokens, "seed": seed % 2**31,
        }
        if tools:
            # An open case always needs another action; a closed one only needs a sentence.
            writes = read_facts(messages).writes
            closed = any(n in WRITES and "error" not in r for n, _, r in writes)
            body |= {"tools": tools, "parallel_tool_calls": False,
                     "tool_choice": "none" if closed else "required"} | self.extra
        for attempt in range(5):
            r = self.http.post("/chat/completions", json=body)
            if r.status_code in (429, 500, 502, 503) and attempt < 4:
                time.sleep(float(r.headers.get("retry-after", 2**attempt)))
                continue
            break
        r.raise_for_status()
        data = r.json()
        got = data["choices"][0]["message"]
        msg = {"role": "assistant", "content": got.get("content") or ""}
        if got.get("tool_calls"):
            msg["tool_calls"] = got["tool_calls"][:1]
        u = data.get("usage", {})
        return Reply(msg, u.get("prompt_tokens", 0), u.get("completion_tokens", 0))


Change = Callable[[Facts, dict, random.Random], dict]


class MutatedModel:
    """A base model with one planted behaviour change."""

    def __init__(self, base: Model, name: str, change: Change):
        self.base, self.change = base, change
        self.name = f"{base.name}+{name}"

    def complete(self, messages, tools, seed) -> Reply:
        r = self.base.complete(messages, tools, seed)
        rng = random.Random(f"{self.name}{seed}")
        r.message = self.change(read_facts(messages), r.message, rng)
        return r
