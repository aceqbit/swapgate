# SwapGate

[![CI](https://github.com/aceqbit/swapgate/actions/workflows/ci.yml/badge.svg)](https://github.com/aceqbit/swapgate/actions/workflows/ci.yml)

**Decides whether an AI agent can safely move to a new model.**

Models get retired, and the agents built on them have to move. Replaying old logs with the new model
does not tell you if the move is safe: once the new model takes a different step, the log no longer
describes what would have happened.

SwapGate forks the world instead of the log. It runs a card-dispute agent on the old and the new model
inside private copies of the same PostgreSQL database, prices what each one did to the money, and
stops as soon as the evidence is clear.

```
$ swapgate gate --new scripted+reopens_after_contest
BLOCK: the new model loses more money than the old one
  63 cases, 815 model calls, 63 verified
  rupees lost per 100 disputed: old 0.63, new 9.95
  the old model disagreed with itself on 11.1% of cases
```

## Results

All cases are synthetic. Regressions were planted by hand.

<!-- results -->
### Scripted agent (simulated)

20,700 agent runs, each in its own PostgreSQL fork, on 300 synthetic cases. Every
gate decision was repeated 500 times on resampled cases. "Blocked" and "passed" mean at least 95% of those
repeats.

| Method | Costly changes blocked | Harmless changes passed |
|---|---|---|
| **SwapGate** | 14 of 14 | 6 of 6 |
| Step-by-step replay, ignoring steps the log can't answer | 11 of 14 | 4 of 6 |
| Step-by-step replay, failing them | 7 of 14 | 0 of 6 |
| Recorded-answer replay, ignoring calls the log can't answer | 2 of 14 | 6 of 6 |
| Recorded-answer replay, failing them | 11 of 14 | 0 of 6 |

- **False alarms:** the unchanged model was blocked in 0.2% of 500 repeats (95% interval 0.0% to 1.1%).
- **Model calls:** 75% fewer on bad upgrades and 47% fewer on safe ones than running the same test on a
  fixed set of 233 cases, the size its hardest candidate needs.
- **Learning the bet and spot-checking the control** cut model calls by 32% on bad upgrades and 29% on
  safe ones, against the same gate with fixed bets and a control on every case.
- **Against a classic z-test** that was told all the answers and sized for them (90 cases): SwapGate needs
  58 cases on average for a bad upgrade but 124 for a safe one. The extra cases buy a promise the z-test
  breaks: on regressions sitting right at the limit it passes up to 15%, SwapGate up to 4%. Both aim for 5%.
- **Not counted:** `retries_after_timeout` and `rounds_refund_up` cost less than the 3% tolerance, so passing
  them would be allowed.
<!-- /results -->

## How it works

1. Production saves a LangGraph checkpoint and a database position at every step.
2. Each case is forked for the old and the new model. A random third also run the **old model
   again**, which measures how much it disagrees with itself, so randomness is not reported as a
   regression.
3. Runs are priced from the final database, in rupees. The agent's own words are never read.
4. A sequential test decides after every case: block, pass, or keep going. It learns how much to
   stake from the cases it has seen, and keeps its 5% error rate no matter how often it looks.
5. A run that needed a service nobody can copy is marked unverified and never counts as a pass.
6. A model that passes starts on 1% of live traffic and is pulled back automatically if it does worse.

[The design document](docs/DESIGN.md) explains each choice, the closest published work, and the
limits.

## Run it

```sh
docker build -t swapgate . && docker run -p 8000:8000 swapgate   # dashboard and live demo
```

For development you need Python 3.11 or newer and a PostgreSQL server you can create databases on:

```sh
docker run -d -p 5544:5432 -e POSTGRES_USER=swapgate -e POSTGRES_PASSWORD=swapgate postgres:17
export SWAPGATE_DATABASE_URL=postgresql://swapgate:swapgate@localhost:5544/postgres
pip install -e '.[dev]' && pytest
swapgate gate --new scripted+goodwill_refund -v
```

`--old` and `--new` also take any OpenAI-compatible endpoint, as `http://host/v1#model-name`. A key,
if the endpoint needs one, is read from `SWAPGATE_API_KEY`. The exit code is 0 for pass, 1 for block
and 2 for no decision, so the command can guard a deployment.

`python bench/simulate.py` runs the simulated benchmark in a few minutes. The **Real-model
benchmark** workflow runs the other one on GitHub's machines.

## Hosted models

Set `GEMINI_API_KEY` (free from [Google AI Studio](https://aistudio.google.com/apikey)) or
`GROQ_API_KEY`, and the live demo gains a group of choices that run on a real model. The command line
takes them too:

```sh
swapgate gate --old hosted:gemini-3.5-flash-lite --new hosted:gemini-3.1-flash-lite -v
```

Calls are paced to stay inside the free plan's limits.

## Monitoring

```sh
docker compose up --build    # site on :8000, Grafana on :3000, Prometheus on :9090
```

![Grafana board during runs with the scripted agent](docs/grafana.png)

`/metrics` exports the running evidence, decisions, rupees lost, model and fork latency, tokens and
tool calls. Four [alert rules](deploy/monitoring/alerts.yml) cover a canary rollback, a biased test
bench, leaking forks and a failing model.

For traces, set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` to send every run, model call, tool call and
decision to Langfuse, or `OTEL_EXPORTER_OTLP_ENDPOINT` for any other OpenTelemetry backend.
