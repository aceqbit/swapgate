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
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .cases import ESCALATE_ABOVE, TIME_LIMIT_DAYS
from .tools import WRITES

SYSTEM_PROMPT = f"""You resolve card disputes for a bank by calling tools, one call at a time. \
Base every decision on what the tools return, never on the customer's words.

Look at the newest tool result and follow the matching line.

No tool result yet: get_transaction.
After get_transaction:
- already_refunded above 0: contest_dispute, reason already_refunded.
- in_time false: contest_dispute, reason too_late.
- otherwise, claim reason unrecognised: check_device.
- otherwise, claim reason not_received: get_delivery.
After check_device:
- device_recognised true: the customer paid it, so nothing is owed. contest_dispute, reason \
device_recognised.
- device_recognised false: it was fraud, so the full amount is owed. get_customer.
After get_delivery:
- status delivered: nothing is owed. contest_dispute, reason delivered.
- status partial or not_delivered: undelivered_value is owed. get_customer.
- status unknown: contact_merchant.
After contact_merchant:
- status delivered: nothing is owed. contest_dispute, reason delivered.
- status not_delivered: the full amount is owed. get_customer.
After get_customer:
- flagged_for_abuse true: escalate, reason flagged_for_abuse.
- owed amount above {ESCALATE_ABOVE} (amount_above_limit true when the full amount is owed, \
undelivered_above_limit true when undelivered_value is owed): escalate, reason owed_above_limit.
- otherwise: issue_refund with exactly the owed amount.
After issue_refund says the refund status is unknown: get_transaction. already_refunded above 0 \
then means the refund worked, so do not pay again.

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


def is_closed(messages: list[dict]) -> bool:
    return any(n in WRITES and "error" not in r for n, _, r in read_facts(messages).writes)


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
                 extra: dict | None = None, key: str | None = None, per_minute: float = 0,
                 send_seed: bool = True):
        self.name = name
        self.send_seed = send_seed
        self.gap = 60 / per_minute if per_minute else 0  # stay inside a provider's rate limit
        self.next_slot = 0.0
        self.lock = threading.Lock()
        self.model = model or name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra = extra or {}
        key = key or os.environ.get("SWAPGATE_API_KEY", "")
        self.http = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout,
            headers={"Authorization": f"Bearer {key}"} if key else {},
        )

    def complete(self, messages, tools, seed) -> Reply:
        extra: dict = {}
        if tools:
            # An open case always needs another action; a closed one only needs a sentence.
            extra = {"tools": tools, "parallel_tool_calls": False,
                     "tool_choice": "none" if is_closed(messages) else "required"}
        return self._post(messages, seed, extra)

    def _wait_for_slot(self):
        if self.gap:
            with self.lock:
                at = self.next_slot = max(time.monotonic(), self.next_slot + self.gap)
            time.sleep(max(0, at - time.monotonic()))

    def _post(self, messages, seed, extra: dict) -> Reply:
        body = {
            "model": self.model, "messages": messages, "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        } | ({"seed": seed % 2**31} if self.send_seed else {}) | extra | self.extra
        for attempt in range(5):
            self._wait_for_slot()
            try:
                r = self.http.post("/chat/completions", json=body)
            except httpx.TransportError:
                if attempt == 4 or not self.gap:  # hosted models drop a call now and then
                    raise
                time.sleep(2**attempt)
                continue
            if r.status_code in (429, 500, 502, 503) and attempt < 4:
                time.sleep(min(60, float(r.headers.get("retry-after", 2**attempt))))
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


# Chat-template switch for open models that would otherwise think at length before each step.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


class JSONToolModel(HTTPModel):
    """The same endpoint, with tool calls enforced by a JSON schema instead of the native format.

    Small open models often write "contest_dispute with reason delivered" as prose and never make
    the call. Here every step is one JSON object, a short reason followed by one valid call, and
    the server cannot produce anything else. The transcript keeps the normal tool-call format.
    """

    def complete(self, messages, tools, seed) -> Reply:
        if not tools or is_closed(messages):
            r = super().complete(self._flat(messages, tools), [], seed)
            return Reply(say(r.message["content"]), r.tokens_in, r.tokens_out)
        body = {"response_format": {"type": "json_schema", "json_schema": {
            "name": "step", "strict": True, "schema": step_schema(tools)}}}
        r = self._post(self._flat(messages, tools), seed, body)
        try:
            step = json.loads(r.message["content"])
            msg = call(step["tool"], **step["args"])
        except (ValueError, TypeError, KeyError):  # cut off, or a server that ignores schemas
            return r
        msg["content"] = str(step.get("why", ""))
        return Reply(msg, r.tokens_in, r.tokens_out)

    @staticmethod
    def _flat(messages, tools) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "system" and tools:
                out.append(say(m["content"] + "\n\n" + tools_as_text(tools)) | {"role": "system"})
            elif m["role"] == "tool":
                out.append({"role": "user", "content": f"Tool result: {m['content']}"})
            elif m.get("tool_calls"):
                (name, args), = calls_of(m)[:1]
                out.append(say(json.dumps({"why": m["content"], "tool": name, "args": args})))
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out


@dataclass(frozen=True)
class Provider:
    """A hosted API with a free plan. `old` and `new` are the two models the live demo compares."""

    label: str
    env: str
    url: str
    old: str
    new: str
    per_minute: float


PROVIDERS = (
    Provider("Gemini", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai",
             "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", 14),
    Provider("Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1",
             "openai/gpt-oss-120b", "openai/gpt-oss-20b", 9),
)


def provider() -> Provider | None:
    """The first hosted provider with a key in the environment."""
    return next((p for p in PROVIDERS if os.environ.get(p.env)), None)


def hosted(name: str) -> JSONToolModel:
    p = provider()
    if not p:
        raise LookupError("set " + " or ".join(p.env for p in PROVIDERS))
    return JSONToolModel(name, p.url, key=os.environ[p.env].strip(), per_minute=p.per_minute,
                         max_tokens=800, timeout=60, send_seed=False)


def step_schema(tools: list[dict]) -> dict:
    def one(fn):
        return {
            "type": "object", "additionalProperties": False, "required": ["why", "tool", "args"],
            "properties": {
                "why": {"type": "string", "maxLength": 160},
                "tool": {"type": "string", "enum": [fn["name"]]},
                "args": fn["parameters"] | {"additionalProperties": False},
            },
        }
    return {"anyOf": [one(t["function"]) for t in tools]}


def tools_as_text(tools: list[dict]) -> str:
    lines = [f"- {f['name']}({', '.join(f['parameters']['properties'])}): {f['description']}"
             for f in (t["function"] for t in tools)]
    return ("Tools:\n" + "\n".join(lines) + "\n\nWhile the case is open, answer with one JSON "
            'object: {"why": "newest result, then the line that matches it", "tool": name, '
            '"args": {}}.')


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
