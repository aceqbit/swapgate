"""Production traffic: run the old model for real, saving a LangGraph checkpoint at every step."""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

from . import agent
from .cases import Case
from .models import Model
from .world import World


@dataclass(frozen=True)
class Recording:
    """One production run, and the state before each of its model calls."""

    result: agent.RunResult
    steps: list[agent.AgentState]
    refunds_before: int


def record(world: World, cases: list[Case], model: Model, seed: int = 0) -> dict[str, Recording]:
    """Handle cases one after another on the production database."""
    replies = {c.txn_id: c.merchant_reply for c in cases}
    out = {}
    with world.connect() as db, _saver_conn(world) as sconn:
        saver = PostgresSaver(sconn)
        saver.setup()
        for i, c in enumerate(cases):
            before = agent.max_refund(db)
            st = agent.start_state(c) | {"snapshot_ref": agent.W.head(db)}
            res = agent.run(db, c, model, seed + i, state=st, merchant_replies=replies,
                            checkpointer=saver, thread_id=c.case_id, track_ref=True)
            out[c.case_id] = Recording(res, load_steps(saver, c.case_id), before)
    return out


def load_steps(saver: PostgresSaver, thread_id: str) -> list[agent.AgentState]:
    """Every checkpoint at which the model was about to be called, oldest first."""
    cfg = {"configurable": {"thread_id": thread_id}}
    graph = agent.build(None, None, 0, saver)
    steps = [dict(s.values) for s in graph.get_state_history(cfg) if s.next == ("think",)]
    return steps[::-1]


def _saver_conn(world: World):
    from .world import connect

    return connect(world.name, prepare_threshold=0, row_factory=dict_row)
