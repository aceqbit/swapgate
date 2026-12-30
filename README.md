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

All cases are synthetic. Regressions were planted by hand. Real models come first, then the scripted agent.

<!-- results -->
### Real models

ministral3-8b is the old model, served by llama.cpp on GitHub's machines: 5,625 forked agent runs on
225 synthetic cases, with 20,726 real model calls. The planted changes wrap the real model. Every gate
decision was repeated 500 times on resampled cases. "Blocked" and "passed" mean at least 95% of those repeats.

| Method | Costly changes blocked | Harmless changes passed |
|---|---|---|
| **SwapGate** | 13 of 13 | 3 of 4 |
| Step-by-step replay, ignoring steps the log can't answer | 10 of 13 | 3 of 4 |
| Step-by-step replay, failing them | 11 of 13 | 3 of 4 |
| Recorded-answer replay, ignoring calls the log can't answer | 2 of 13 | 3 of 4 |
| Recorded-answer replay, failing them | 7 of 13 | 0 of 4 |
| AI judge comparing final messages | 0 of 13 | 4 of 4 |

- **A change planted as harmless was not:** `double_checks_delivery` only adds one extra read, but the real model
  then paid claims it should have rejected, losing ₹11 more per ₹100. SwapGate blocked it in
  100% of repeats and the best log replay in 23%. It is not counted in the table.
- **A real swap:** qwen3-4b gets 95% of cases right against 97% for ministral3-8b, which looks
  close. It still loses ₹4.1 more per ₹100 disputed, and SwapGate blocks it in 86% of repeats.
- **False alarms:** the unchanged model was blocked in 0.8% of repeats (95% interval 0.3% to 2.0%).
  It passed in 81% and ran out of cases undecided in 18%, which is why it is the one harmless row not
  counted as passed.
- **Cases:** 71 on average to block a costly change, 53% fewer than the 150 a fixed-size z-test needs even
  when it is told all the answers. A safe change takes more, 207. On regressions right at the limit the
  z-test passes up to 10%, SwapGate up to 5%.
- **Learning the bet and spot-checking the control** cut model calls by 26% on bad upgrades and 4% on
  safe ones, against the same gate with fixed bets and a control on every case.
- **The AI judge** is ministral3-8b itself, reading only the final message. A stronger judge may do better, but it
  would still not see the money.
- **Not counted:** `retries_after_timeout`, `skips_escalation`, `rounds_refund_up` and `reads_in_other_order` cost less than the 3% tolerance.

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
