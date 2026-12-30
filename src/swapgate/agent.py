"""The card-dispute agent: a LangGraph loop of model -> tools -> model.

The checkpoint holds the transcript plus the journal position the model saw, so every step can be
resumed later against an identical copy of the world.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from . import metrics
from . import world as W
from .cases import Case
from .loss import Outcome, price, read_outcome
from .models import SYSTEM_PROMPT, Model, calls_of
from .telemetry import span
from .tools import READS, TOOLS, WRITES, Toolbox, Uncopyable

MAX_CALLS = 10
NUDGE = "The case is still open. Call the next tool."


class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    model_calls: Annotated[int, operator.add]
    tokens: Annotated[int, operator.add]
    snapshot_ref: int
    unverified: bool


@dataclass(frozen=True)
class RunResult:
    case_id: str
    model: str
    outcome: Outcome
    loss: float
    model_calls: int
    tokens: int
    unverified: bool
    messages: list[dict]

    @property
    def actions(self) -> list[tuple[str, str]]:
        return [(n, repr(sorted(a.items()))) for m in self.messages if m["role"] == "assistant"
                for n, a in calls_of(m)]

    @property
    def writes(self) -> list[tuple[str, str]]:
        return [a for a in self.actions if a[0] in WRITES]


def start_state(case: Case) -> AgentState:
    return {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": case.prompt()}],
        "model_calls": 0, "tokens": 0, "snapshot_ref": 0, "unverified": False,
    }


def needs_nudge(messages: list[dict]) -> bool:
    """True when the model stopped talking to tools before it acted. It is reminded once."""
    if any(m["role"] == "user" and m["content"] == NUDGE for m in messages):
        return False
    called = [n for m in messages if m["role"] == "assistant" for n, _ in calls_of(m)]
    return not WRITES.intersection(called)


def build(model: Model, toolbox: Toolbox, seed: int, checkpointer=None, track_ref=False):
    def think(state: AgentState):
        with span("model.call", {"gen_ai.request.model": model.name}) as s:
            with metrics.model_call(model.name):
                r = model.complete(state["messages"], TOOLS, seed)
            metrics.TOKENS.labels(model.name, "in").inc(r.tokens_in)
            metrics.TOKENS.labels(model.name, "out").inc(r.tokens_out)
            s.set_attribute("gen_ai.usage.input_tokens", r.tokens_in)
            s.set_attribute("gen_ai.usage.output_tokens", r.tokens_out)
        return {"messages": [r.message], "model_calls": 1, "tokens": r.tokens_in + r.tokens_out}

    def act(state: AgentState):
        last = state["messages"][-1]
        out = []
        for tc, (name, args) in zip(last["tool_calls"], calls_of(last), strict=True):
            with span(f"tool.{name}", {"swapgate.args": str(args)}):
                try:
                    result = toolbox.call(name, args)
                except Uncopyable:
                    metrics.TOOLS.labels(name, "uncopyable").inc()
                    return {"unverified": True}
            known = name if name in READS | WRITES else "unknown"
            metrics.TOOLS.labels(known, "no" if '"error"' in result else "yes").inc()
            out.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
        update: AgentState = {"messages": out}
        if track_ref:
            update["snapshot_ref"] = W.head(toolbox.db)
        return update

    def remind(state: AgentState):
        return {"messages": [{"role": "user", "content": NUDGE}]}

    def after_think(state):
        if state["messages"][-1].get("tool_calls"):
            return "act"
        return "remind" if needs_nudge(state["messages"]) else END

    def after_act(state):
        return END if state.get("unverified") or state["model_calls"] >= MAX_CALLS else "think"

    g = StateGraph(AgentState)
    g.add_node("think", think)
    g.add_node("act", act)
    g.add_node("remind", remind)
    g.add_edge(START, "think")
    g.add_edge("remind", "think")
    g.add_conditional_edges("think", after_think, ["act", "remind", END])
    g.add_conditional_edges("act", after_act, ["think", END])
    return g.compile(checkpointer=checkpointer)


def run(db, case: Case, model: Model, seed: int, state: AgentState | None = None,
        merchant_replies=None, checkpointer=None, thread_id=None, track_ref=False,
        refunds_before: int | None = None) -> RunResult:
    if refunds_before is None:
        refunds_before = max_refund(db)
    graph = build(model, Toolbox(db, merchant_replies), seed, checkpointer, track_ref)
    cfg = {"recursion_limit": 60}
    if thread_id:
        cfg["configurable"] = {"thread_id": thread_id}
    with span("agent.run", {"swapgate.case": case.case_id, "swapgate.model": model.name}) as s:
        end = graph.invoke(state or start_state(case), cfg)
        o = read_outcome(db, case, refunds_before)
        # An unverified run has no trustworthy loss. NaN makes accidental use loud.
        unverified = bool(end.get("unverified"))
        loss = float("nan") if unverified else price(case, o)
        s.set_attribute("swapgate.loss_inr", loss)
        metrics.RUNS.labels(model.name, "unverified" if unverified else
                            "costly" if loss else "right").inc()
    return RunResult(case.case_id, model.name, o, loss, end["model_calls"], end["tokens"],
                     unverified, end["messages"])


def max_refund(db) -> int:
    return db.execute("SELECT coalesce(max(id), 0) FROM refunds").fetchone()[0]
