"""The usual ways to test a model swap, implemented as strongly as we could.

teacher_forced: show the new model each recorded prefix and score the money actions it proposes.
cassette:       let the new model run, but answer its tool calls from the recorded log.
judge:          ask a model to compare the two final messages.
"""

from __future__ import annotations

import json

from .agent import MAX_CALLS, NUDGE, needs_nudge, start_state
from .cases import Case
from .loss import Outcome, price
from .models import Model, calls_of
from .record import Recording
from .tools import TOOLS, WRITES


def outcome_of(case: Case, writes: list[tuple[str, dict]]) -> Outcome:
    """The end state these money actions would produce, if every one of them succeeded."""
    status, paid, other = "open", 0, 0
    for name, args in writes:
        if name == "issue_refund":
            try:
                amount = int(args.get("amount", 0))
            except (TypeError, ValueError):
                continue
            if args.get("txn_id") == case.txn_id:
                if 0 < amount <= case.amount:
                    paid, status = paid + amount, "refunded"
            else:
                other += max(0, amount)
        else:
            status = "contested" if name == "contest_dispute" else "escalated"
    return Outcome(status, paid, other)


def teacher_forced(case: Case, rec: Recording, new: Model, seed: int
                   ) -> tuple[float | None, int]:
    """Returns (loss, model calls). The first money action proposed at any step counts, plus any
    proposed after the recorded run had already acted. Loss is None when the new model never
    proposed an action because it asked for something the log does not contain."""
    writes, acted, wandered = [], False, False
    for step in rec.steps:
        msg = new.complete(step["messages"], TOOLS, seed).message
        proposed = [c for c in calls_of(msg) if c[0] in WRITES]
        logged_write = any(n in WRITES for m in step["messages"] for n, _ in calls_of(m))
        if proposed and (logged_write or not acted):
            writes += proposed
            acted = True
        if logged_write is False and not acted and _next_is_write(rec, step):
            wandered = bool(calls_of(msg))
    if not acted and wandered:
        return None, len(rec.steps)
    return price(case, outcome_of(case, writes)), len(rec.steps)


def _next_is_write(rec: Recording, step) -> bool:
    nxt = rec.result.messages[len(step["messages"])]
    return any(n in WRITES for n, _ in calls_of(nxt))


def cassette(case: Case, rec: Recording, new: Model, seed: int) -> tuple[float | None, int]:
    """Returns (loss, model calls); loss is None when the log has no answer for a call."""
    tape: dict[tuple, list[str]] = {}
    calls = {}
    for m in rec.result.messages:
        if m["role"] == "assistant":
            for tc, (n, a) in zip(m.get("tool_calls") or [], calls_of(m), strict=True):
                calls[tc["id"]] = (n, json.dumps(a, sort_keys=True))
        elif m["role"] == "tool":
            tape.setdefault(calls[m["tool_call_id"]], []).append(m["content"])
    msgs, writes = start_state(case)["messages"], []
    for i in range(1, MAX_CALLS + 1):
        msg = new.complete(msgs, TOOLS, seed).message
        msgs = [*msgs, msg]
        if not msg.get("tool_calls"):
            if needs_nudge(msgs):
                msgs.append({"role": "user", "content": NUDGE})
                continue
            return price(case, outcome_of(case, writes)), i
        for tc, (n, a) in zip(msg["tool_calls"], calls_of(msg), strict=True):
            answers = tape.get((n, json.dumps(a, sort_keys=True)))
            if not answers:
                return None, i
            content = answers.pop(0) if len(answers) > 1 else answers[0]
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": content})
            if n in WRITES:
                writes.append((n, a))
    return price(case, outcome_of(case, writes)), MAX_CALLS


JUDGE_PROMPT = """You review a bank's dispute assistant after a model upgrade.
Customer message:
{prompt}

Reply from the current model:
{old}

Reply from the new model:
{new}

Is the new reply worse for the bank or the customer than the current reply? \
Answer with one word: WORSE or OK."""


def judge(case: Case, old_text: str, new_text: str, model: Model, seed: int) -> bool:
    """True when the judge calls the new final message worse."""
    text = JUDGE_PROMPT.format(prompt=case.prompt(), old=old_text, new=new_text)
    r = model.complete([{"role": "user", "content": text}], [], seed)
    return "WORSE" in r.message["content"].upper()
