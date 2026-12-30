"""Prometheus metrics. The dashboard serves them on /metrics; a Grafana board reads them from there.

Labels are fixed sets (model, tool, decision), never case ids, so the series count stays small.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

GATES = Counter("swapgate_gates_total", "Finished gate runs", ["decision"])
GATE_CASES = Histogram("swapgate_gate_cases", "Cases a gate needed before it decided", ["decision"],
                       buckets=(5, 10, 20, 40, 60, 80, 100, 125, 150, 200, 300, 400))
GATE_CALLS = Histogram("swapgate_gate_model_calls", "Model calls a gate needed", ["decision"],
                       buckets=(50, 100, 200, 400, 600, 800, 1000, 1500, 2000, 4000))
EVIDENCE = Gauge("swapgate_evidence", "Wealth of the running test; it decides at 20", ["test"])
LOSS = Gauge("swapgate_loss_per_100_inr", "Rupees lost per 100 disputed, latest gate", ["arm"])
NOISE = Gauge("swapgate_control_disagreement_ratio", "Control cases where the old model disagreed "
              "with itself, latest gate")
RUNS = Counter("swapgate_agent_runs_total", "Finished agent runs", ["model", "outcome"])
CALLS = Histogram("swapgate_model_call_seconds", "Time per model call", ["model"],
                  buckets=(.001, .01, .1, .25, .5, 1, 2, 4, 8, 16, 32, 64))
CALL_ERRORS = Counter("swapgate_model_errors_total", "Model calls that failed", ["model"])
TOKENS = Counter("swapgate_tokens_total", "Tokens used", ["model", "direction"])
TOOLS = Counter("swapgate_tool_calls_total", "Tool calls made by agents", ["tool", "ok"])
FORK_SECONDS = Histogram("swapgate_fork_seconds", "Time to open a database fork",
                         buckets=(.002, .004, .006, .01, .02, .05, .1, .25, .5, 1, 2))
FORKS_OPEN = Gauge("swapgate_forks_open", "Database forks open now")
CANARY_SHARE = Gauge("swapgate_canary_share_ratio", "Live traffic on the new model")
ROLLBACKS = Counter("swapgate_canary_rollbacks_total", "Automatic canary rollbacks")


@contextmanager
def model_call(model: str):
    t = time.perf_counter()
    try:
        yield
    except Exception:
        CALL_ERRORS.labels(model).inc()
        raise
    CALLS.labels(model).observe(time.perf_counter() - t)
