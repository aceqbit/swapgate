"""How well does a model follow the policy? Runs each case once and prints what went wrong.

    python bench/probe.py name=http://localhost:8101/v1 --cases 40
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

from swapgate import agent
from swapgate.cases import generate
from swapgate.models import NO_THINKING, JSONToolModel
from swapgate.world import World

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--cases", type=int, default=40)
p.add_argument("--workers", type=int, default=6)
a = p.parse_args()
name, url = a.model.split("=", 1)
model, cases = JSONToolModel(name, url, extra=NO_THINKING), generate(a.cases, seed=23)
world = World("sg_probe").create(cases)
t = time.time()


def one(c):
    with world.fork() as db:
        return c, agent.run(db, c, model, 1)


with ThreadPoolExecutor(a.workers) as ex:
    done = list(ex.map(one, cases))
world.destroy()
ok = [(c, r) for c, r in done if not r.unverified]
good = sum(r.loss == 0 for _, r in ok)
share = sum(min(c.amount, r.loss) for c, r in ok) / sum(c.amount for c, _ in ok)
print(f"{name}: {good}/{len(ok)} cases right, {100 * share:.1f} INR lost per 100 disputed, "
      f"{sum(r.model_calls for _, r in done)} calls in {time.time() - t:.0f}s")
for c, r in ok:
    if r.loss:
        print(f"  {c.expected} {c.owed} of {c.amount} ({c.reason}, {c.delivery_status}, "
              f"{c.age_days}d, prior {c.prior_refund}, flagged {c.flagged}) -> "
              f"{r.outcome.status} {r.outcome.paid} {r.actions}")
