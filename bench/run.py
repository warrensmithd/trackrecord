"""Benchmark the explanation layer with a real model.

    TRACKRECORD_PROVIDER=anthropic python bench/run.py --runs 3

Each question goes through the full flow: the model reads the question, code picks
the flags, the model explains, the gate checks. Records the gate's findings on the
first draft, whether a repair or code's own words were needed, tokens and time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trackrecord import pipeline  # noqa: E402
from trackrecord.llm import get_llm  # noqa: E402

QUESTIONS = [
    {"id": "Q1", "text": "Which vessels looked suspicious last week, and why?"},
    {"id": "Q2", "text": "Anything odd on Dec 28?"},
    {"id": "Q3", "text": "Why was V-0084 flagged in December?"},
    {"id": "Q4", "text": "Which vessels went quiet while underway between Dec 9 and Dec 15?"},
]
PRICE = {"input": 2.0, "output": 10.0}     # dollars per million tokens, Claude Sonnet 5.5 list price


class Counting:
    """Wraps a provider to add up tokens across the calls one question makes."""

    def __init__(self, llm):
        self.llm, self.calls = llm, []

    def complete(self, system, user):
        text = self.llm.complete(system, user)
        self.calls.append(dict(getattr(self.llm, "last", {})))
        return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--provider")
    ap.add_argument("--cases", default="bench/cases-synth.json")
    ap.add_argument("--out")
    a = ap.parse_args()
    llm = get_llm(a.provider)
    if llm.name == "mock":
        print("WARNING: provider is mock. The mock is always right, so these results measure nothing.\n"
              "Set TRACKRECORD_PROVIDER=anthropic and ANTHROPIC_API_KEY to benchmark a real model.", flush=True)
    cases = pipeline.load_cases(str(ROOT / a.cases))
    rows, failures = [], 0
    for run in range(1, a.runs + 1):
        for q in QUESTIONS:
            c = Counting(llm)
            t0 = time.perf_counter()
            try:
                r = pipeline.run(q["text"], cases, llm=c)
            except Exception as e:                       # say what went wrong; don't record it as a pass
                failures += 1
                print(f"run {run} {q['id']}: ERROR {type(e).__name__}: {e}", flush=True)
                if failures >= 3 and not rows:
                    raise SystemExit("First three calls failed. Check the API key and network.")
                continue
            tin = sum(x.get("input_tokens") or 0 for x in c.calls)
            tout = sum(x.get("output_tokens") or 0 for x in c.calls)
            cut = [x for x in c.calls if x.get("stop_reason") == "max_tokens"]
            first = [v.check for v in r.attempts[0].violations] if r.attempts else []
            row = {"run": run, "question": q["id"], "source": r.source, "first_draft_findings": first,
                   "tokens_in": tin, "tokens_out": tout,
                   "cost": round(tin / 1e6 * PRICE["input"] + tout / 1e6 * PRICE["output"], 4),
                   "s": round(time.perf_counter() - t0, 1), "cut_off": bool(cut), "result": r.to_dict()}
            rows.append(row)
            print(f"run {run} {q['id']}: {r.source:<7} findings {first or 'none'}  "
                  f"${row['cost']:.3f} {row['s']}s{'  CUT OFF' if cut else ''}", flush=True)
    out = Path(a.out or ROOT / "bench" / f"answers-{date.today().isoformat()}.json")
    out.write_text(json.dumps({"provider": llm.name, "model": getattr(llm, "model", None), "rows": rows}, indent=1))
    n = len(rows)
    clean = sum(r["source"] == "model" for r in rows)
    print(f"\n{clean}/{n} first drafts passed the gate; "
          f"{sum(r['source'] == 'repair' for r in rows)} repaired; {sum(r['source'] == 'facts' for r in rows)} "
          f"fell back to code's words. Wrote {out}")


if __name__ == "__main__":
    main()
