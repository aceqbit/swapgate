"""Rewrite the results section of the README from the JSON files, so the two cannot disagree.

    python bench/report.py          # update
    python bench/report.py --check  # fail if the README is stale (used by CI)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
METHODS = {
    "swapgate": "**SwapGate**",
    "forced_skip": "Step-by-step replay, ignoring steps the log can't answer",
    "forced_fail": "Step-by-step replay, failing them",
    "tape_skip": "Recorded-answer replay, ignoring calls the log can't answer",
    "tape_fail": "Recorded-answer replay, failing them",
}


def count(res: dict, method: str) -> tuple[str, str]:
    rows = res["candidates"].values()
    bad = [r for r in rows if r["kind"] in ("on_path", "off_path")]
    ok = [r for r in rows if r["kind"] == "benign"]
    if method == "judge":
        def blocked(r):
            return r["judge_block"]
    else:
        def blocked(r):
            return r[method]["block"]
    passed = [1 - blocked(r) if method == "judge" else r[method]["pass"] for r in ok]
    return (f"{sum(blocked(r) >= 0.95 for r in bad)} of {len(bad)}",
            f"{sum(p >= 0.95 for p in passed)} of {len(ok)}")


def table(res: dict, judge: bool = False) -> str:
    out = ["| Method | Costly changes blocked | Harmless changes passed |", "|---|---|---|"]
    names = METHODS | ({"judge": "AI judge comparing final messages"} if judge else {})
    for m, label in names.items():
        a, b = count(res, m)
        out.append(f"| {label} | {a} | {b} |")
    return "\n".join(out)


def saved(r: dict) -> str:
    a = r["ablation"]
    plain, ours = a["fixed bets, control on every case"], a["SwapGate"]

    def less(k):
        return f"{1 - ours[k] / plain[k]:.0%}"
    return (f"- **Learning the bet and spot-checking the control** cut model calls by "
            f"{less('calls_bad')} on bad upgrades and {less('calls_same')} on\n  safe ones, "
            f"against the same gate with fixed bets and a control on every case.")


def simulated(r: dict) -> str:
    f = r["fixed"]
    worst = max(v["z_test"] for v in f["edge_slips"].values())
    ours = max(v["swapgate"] for v in f["edge_slips"].values())
    below = [n for n, c in r["candidates"].items() if c["kind"] == "below_margin"]
    same = r["candidates"]["unchanged"]["swapgate"]
    return f"""### Scripted agent (simulated)

{r['forked_runs']:,} agent runs, each in its own PostgreSQL \
fork, on {r['cases']} synthetic cases. Every
gate decision was repeated {r['trials']} times on resampled cases. "Blocked" and "passed" mean at \
least 95% of those
repeats.

{table(r)}

- **False alarms:** the unchanged model was blocked in {same['block']:.1%} of {r['trials']} repeats \
(95% interval {r['false_block_ci95'][0]:.1%} to {r['false_block_ci95'][1]:.1%}).
- **Model calls:** {f['calls_saved_bad']:.0%} fewer on bad upgrades and \
{f['calls_saved_same']:.0%} fewer on safe ones than running the same test on a
  fixed set of {f['same_evidence_cases']:.0f} cases, the size its hardest candidate needs.
{saved(r)}
- **Against a classic z-test** that was told all the answers and sized for them \
({f['z_test']['cases']} cases): SwapGate needs
  {f['swapgate_cases_bad']:.0f} cases on average for a bad upgrade but \
{f['swapgate_cases_same']:.0f} for a safe one. The extra cases buy a promise the z-test
  breaks: on regressions sitting right at the limit it passes up to {worst:.0%}, SwapGate up to \
{ours:.0%}. Both aim for 5%.
- **Not counted:** {' and '.join(f'`{n}`' for n in below)} cost less than the \
{100 * r['config']['margin']:.0f}% tolerance, so passing
  them would be allowed."""


def llm(r: dict) -> str:
    cands, f = r["candidates"], r["fixed"]
    same = cands["unchanged"]["swapgate"]
    out = []
    for n, c in cands.items():
        s = c["swapgate"]
        if c["kind"] == "swap":
            out.append(
                f"- **A real swap:** {n} gets {c['right']:.0%} of cases right against "
                f"{cands['unchanged']['right']:.0%} for {r['old']}, which looks\n  close. It still "
                f"loses ₹{100 * c['excess']:.1f} more per ₹100 disputed, and SwapGate blocks it in "
                f"{s['block']:.0%} of repeats.")
        if c["kind"] == "surprise":
            out.append(
                f"- **A change planted as harmless was not:** `{n}` only adds one extra read, but "
                f"the real model\n  then paid claims it should have rejected, losing "
                f"₹{100 * c['excess']:.0f} more per ₹100. SwapGate blocked it in\n  "
                f"{s['block']:.0%} of repeats and the best log replay in "
                f"{c['forced_skip']['block']:.0%}. It is not counted in the table.")
    lo, hi = r["false_block_ci95"]
    worst = {k: max(v[k] for v in f["edge_slips"].values()) for k in ("z_test", "swapgate")}
    small = [f"`{n}`" for n, c in cands.items() if c["kind"] == "below_margin"]
    below = ", ".join(small[:-1]) + " and " + small[-1]
    return f"""### Real models

{r['old']} is the old model, served by llama.cpp on GitHub's machines: {r['agent_runs']:,} forked \
agent runs on
{r['cases']} synthetic cases, with {r['model_calls']:,} real model calls. The planted changes wrap \
the real model. Every gate
decision was repeated {r['trials']} times on resampled cases. "Blocked" and "passed" mean at least \
95% of those repeats.

{table(r, judge=True)}

{chr(10).join(out)}
- **False alarms:** the unchanged model was blocked in {same['block']:.1%} of repeats (95% interval \
{lo:.1%} to {hi:.1%}).
  It passed in {same['pass']:.0%} and ran out of cases undecided in {same['hold']:.0%}, which is \
why it is the one harmless row not
  counted as passed.
- **Cases:** {f['swapgate_cases_bad']:.0f} on average to block a costly change, \
{1 - f['swapgate_cases_bad'] / f['z_test']['cases']:.0%} fewer than the {f['z_test']['cases']} a \
fixed-size z-test needs even
  when it is told all the answers. A safe change takes more, {f['swapgate_cases_same']:.0f}. On \
regressions right at the limit the
  z-test passes up to {worst['z_test']:.0%}, SwapGate up to {worst['swapgate']:.0%}.
{saved(r)}
- **The AI judge** is {r['old']} itself, reading only the final message. A stronger judge may do \
better, but it
  would still not see the money.
- **Not counted:** {below} cost less than the 3% tolerance."""


def render() -> str:
    parts = []
    for name, fn in (("llm", llm), ("simulated", simulated)):
        p = ROOT / "bench/results" / f"{name}.json"
        if p.exists():
            parts.append(fn(json.loads(p.read_text())))
    return "\n\n".join(parts)


def main() -> None:
    readme = ROOT / "README.md"
    old = readme.read_text()
    new = re.sub(r"(<!-- results -->\n).*?(\n<!-- /results -->)",
                 lambda m: m[1] + render() + m[2], old, flags=re.S)
    if "--check" in sys.argv:
        raise SystemExit("README is stale: run python bench/report.py" if new != old else 0)
    readme.write_text(new)


if __name__ == "__main__":
    main()
