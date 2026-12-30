# How SwapGate works, and why

## The problem

Companies are forced to change the model under a working agent. OpenAI, for example,
[shuts down gpt-4o and gpt-4.1 on 14 January 2027](https://developers.openai.com/api/docs/deprecations).
If the agent moves money, "the answers look fine" is not enough. Someone has to say whether the
new model will pay the wrong people.

The usual check replays old logs with the new model. That breaks as soon as the new model takes a
different step, because the log only knows what happened after the old step.
[The Replay Gap](https://arxiv.org/pdf/2608.08239) measured this on coding agents: after an early
swap to a larger model, only 3.2% of the following states were still valid for replay.

## The idea

**Fork the world, not the log.** Give both models a private, writable copy of the database as it
was when the case arrived. Let them act for real. Then compare what happened to the money, not
what the agent said.

```mermaid
flowchart LR
  P[Production agent<br>old model] -->|checkpoint + journal position<br>at every step| S[(PostgreSQL)]
  S --> F1[Fork: old model]
  S -.->|a random third| F2[Fork: old model again]
  S --> F3[Fork: new model]
  F1 --> L[Price the final database<br>in rupees]
  F2 --> L
  F3 --> L
  L --> T{Sequential test}
  T -->|clearly worse| B[BLOCK]
  T -->|clearly safe| C[PASS: canary with<br>automatic rollback]
  T -->|not clear| M[next case]
  M --> S
```

## The parts

### 1. The agent (`agent.py`, `tools.py`)

A LangGraph loop handles card disputes: read the transaction, gather evidence, then refund,
contest or escalate. The payment tool behaves like many real ones: it has no idempotency key, and
sometimes it times out after it has already paid. Before every model call, LangGraph saves a
checkpoint holding the transcript and the database position the model saw.

### 2. Forks (`world.py`)

Triggers write every change to a journal table. A snapshot reference is therefore one number:
"base copy plus journal rows up to 1,204". Opening a fork runs `CREATE DATABASE ... TEMPLATE` and
replays the journal to that number. A test hashes production after every write and checks that a
fork opened at that point has the same hash.

- *Why not a full copy at every step?* It would multiply storage by the number of steps.
- *Why not one transaction rolled back at the end?* Model calls take seconds, and parallel forks
  would lock each other's rows.
- *Why is the journal lock needed?* Sequence numbers are handed out before commit. Without a lock,
  a fork could include row 11 and miss row 10.

Templates copy the whole base, which is quick for this demo and slow for a terabyte. At that size
the same interface should sit on copy-on-write storage such as Neon branches or ZFS clones.

### 3. Two runs per case, and a control (`gate.py`)

Each case runs on the old and the new model. Language models are random, so two runs of the *same*
model already disagree. A second run of the old model measures that noise. It also checks the test
bench: if the old model looks consistently better than itself, the result is `INVALID` and nothing
is decided.

The control does not need every case. The first ten cases always have one, which catches a broken
bench early, and after that a coin picks a third of them. The coin is tossed before the case is
seen, so it cannot favour either model.

### 4. Loss in rupees (`loss.py`)

A run is priced from the final database only:

| What happened | Cost |
|---|---|
| Paid too much, twice, or on the wrong transaction | the extra amount |
| Customer was owed money and did not get it | the amount |
| Sent to a human without need, or left open | ₹350 of an officer's time |
| Paid a large or flagged claim without approval | 25% of the payout |

Cases are drawn with probability proportional to the disputed amount. Auditors call this monetary
unit sampling. It makes the average of loss ÷ amount equal to "rupees lost per rupee disputed", and
keeps every observation between 0 and 1, which the test below needs. A loss above the disputed
amount is clipped to 1.

### 5. A test you can stop at any time (`stats.py`)

A normal significance test is only valid if you look once. Looking after every case and stopping
at the first good moment inflates the error rate. SwapGate uses a betting test instead:

- Start with a wealth of 1. After each case, multiply it by `1 + bet × (new loss − old loss)`.
- If the new model is no worse, the expected wealth never grows. Ville's inequality then says the
  chance of *ever* reaching 20 is at most 1/20.
- So the moment it reaches 20, stop and block. The false alarm rate stays under 5% at any number
  of looks.

A second bettor runs the other way, against "the new model costs at least 3 paise more per rupee".
When it reaches 20, the model passes.

**The size of the bet is learned.** A small bet wastes cases on an obvious regression, and a large one
goes broke on a noisy one. Before each case, the test picks the bet that would have grown its wealth
most on the cases so far. It is fixed before the case is seen, so the expected wealth still never
grows for a harmless model, and the 5% guarantee is untouched. The first bets come from a small
built-in guess; a poor guess costs a few cases and never the guarantee.

### 6. Services that cannot be copied

A fork can copy a database but not a merchant's phone line. When a run calls `contact_merchant`, it
stops and is marked **unverified**.

- If the old model needed the service too, the case adds no evidence, and coverage drops.
- If only the new model did, it counts as the worst case against passing.
- A `PASS` needs at least 90% of cases verified.

### 7. After a pass (`canary.py`)

The new model gets 1%, then 5%, then 25% of live cases, and the same always-valid test watches the
difference. If it fires, traffic returns to the old model without a person involved. Full traffic
needs an explicit `finish()`.

Every run, model call, tool call and decision is an OpenTelemetry span, and Langfuse can receive
them directly. Prometheus reads the same activity as numbers from `/metrics`, with a ready Grafana
board and alert rules in `deploy/monitoring`.

### 8. Models (`models.py`)

Any OpenAI-compatible server works. Small open models often *describe* the right action and never call
the tool, so they answer through a JSON schema instead: one short reason and one valid call per step.
In a 40-case trial this took a free 4-billion-parameter model from 6 of 37 scored cases right to 36
of 38, together with a policy written as "after this result, do that" and tools that report limits
as true or false.

## What is new here, and what is not

None of the parts was invented here. The combination, and what it is used for, is what we have not
found elsewhere.

| Work | What it does | What SwapGate adds |
|---|---|---|
| [The Replay Gap](https://arxiv.org/pdf/2608.08239) | Measures that replay is invalid after a model swap, using same-model controls | A release decision, on a database rather than code |
| [agent-risk](https://arxiv.org/pdf/2610.16280) | Decides whether existing logs can approve a change; reruns only undecided parts from saved sandboxes | Losses in money, a control on every case, and a stop rule that is valid while running. This is the closest work we know of |
| [Chronicle](https://arxiv.org/pdf/2609.20625) | Replays agent incidents from a cut point; says a live destructive tool needs a sandbox | That sandbox, for a database, and a test of model changes |
| [Replay fidelity in AppWorld](https://arxiv.org/pdf/2611.11216) | Shows replay can match on text and still differ in the database | The same lesson, applied: only the database is scored |
| [E-valuator](https://arxiv.org/html/2512.03109v1) | Uses e-processes to stop bad agent runs early | The same family of tests, applied to choosing a model |

## Limits

- **Cases are synthetic.** They follow a written policy, so the right answer is known. In a bank,
  the label would come from how disputes were finally settled, which arrives weeks later.
- **Most planted regressions are wrappers around a model**, chosen by us. They show what the gate can
  see, not how often real upgrades break.
- **The 5% guarantee covers the cases you draw from.** It says nothing about case types that never
  appear in the sample.
- **Rare disasters need many cases.** Something that goes wrong once in 1,000 cases will usually
  slip past a gate that looks at 150. That is what the canary is for.
- **One database.** An agent that writes to several systems needs a fork of each, taken at the same
  moment.
