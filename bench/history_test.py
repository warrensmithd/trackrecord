"""Does the model need history too? The same vessel-days, with and without the vessel's profile.

    TRACKRECORD_PROVIDER=anthropic python bench/history_test.py --days 60

Samples vessel-days from the test half: half contain a spiked sample, half are clean.
For each, the model sees that day's position reports and decides whether they look
faked, once with no context and once with the vessel's 11-month profile. Scored
against the ledger. The model never sees the ledger or code's flags.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trackrecord import experiment, geo, pipeline, spikes  # noqa: E402
from trackrecord.llm import get_llm  # noqa: E402

PRICE = {"input": 2.0, "output": 10.0}


def describe(p) -> str:
    if p.generic:
        return "No history for this vessel."
    squares = sorted(p.cells)
    centers = [f"{geo.BOX['lat0'] + (c // 1000 + 0.5) * geo.CELL_DEG:.3f},"
               f"{geo.BOX['lon0'] + (c % 1000 + 0.5) * geo.CELL_DEG:.3f}" for c in squares]
    ident = "; ".join(f"length {a} m, type {b}" for a, b in sorted(p.identities))
    return (f"Profile from {p.note}:\n- top speed (99.5th percentile): {p.top_speed:.1f} knots\n"
            f"- longest usual gap between reports while underway (99th percentile): {p.gap_p99:.0f} minutes\n"
            f"- identities it has broadcast: {ident}\n"
            f"- centers of the {len(squares)} 5 km squares it has visited (lat,lon): {' '.join(centers)}")


def day_csv(g: pd.DataFrame) -> str:
    rows = ["time_utc,lat,lon,sog_kn,type,length_m"]
    rows += [f"{geo.at(r.t).strftime('%H:%M')},{r.lat:.4f},{r.lon:.4f},{r.sog:.1f},{r.vtype},{r.length:.0f}"
             for r in g.itertuples()]
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synth-2024.parquet")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--provider")
    ap.add_argument("--out")
    a = ap.parse_args()
    llm = get_llm(a.provider)
    if llm.name == "mock":
        raise SystemExit("This test needs a real model: set TRACKRECORD_PROVIDER=anthropic and ANTHROPIC_API_KEY.")
    df = experiment.load(str(ROOT / a.data))
    window = df[(df.t >= experiment.TEST_START) & (df.t < experiment.TEST_END)]
    vessels = window.groupby("vessel_id").vtype.first().astype(int).to_dict()
    prof = experiment.profiles_by_depth(df, vessels)["11 months"]
    spiked, ledger = spikes.inject(window, {v: (p.cells or frozenset()) for v, p in prof.items()}, a.seed)
    spiked = spiked.assign(day=spiked.t // 1440)
    hit = {(r.vessel_id, d): r.kind for r in ledger.itertuples() for d in range(r.t0 // 1440, r.t1 // 1440 + 1)}
    days = spiked[spiked.vessel_id.map(spikes.is_test)].groupby(["vessel_id", "day"]).size()
    days = [k for k, n in days.items() if n >= 12]
    rng = np.random.default_rng(a.seed)
    pos = [k for k in days if k in hit]
    neg = [k for k in days if k not in hit]
    n = a.days // 2
    sample = [pos[i] for i in rng.permutation(len(pos))[:n]] + [neg[i] for i in rng.permutation(len(neg))[:n]]
    rows = []
    for i, (v, d) in enumerate(sample, 1):
        g = spiked[(spiked.vessel_id == v) & (spiked.day == d)].sort_values("t")
        head = f"Vessel {v}, {geo.at(d * 1440).strftime('%b')} {geo.at(d * 1440).day} 2024 (UTC)."
        for mode in ("no history", "11 months"):
            ctx = describe(prof[v]) if mode == "11 months" else "No history for this vessel."
            user = f"{head}\n\n{ctx}\n\nPosition reports:\n{day_csv(g)}"
            t0 = time.perf_counter()
            text = llm.complete(pipeline.RAW_SYSTEM, user)
            last = dict(getattr(llm, "last", {}))
            m = re.search(r"\{.*\}", text, re.S)
            try:
                said = bool(json.loads(m[0])["suspicious"]) if m else None
            except (json.JSONDecodeError, KeyError):
                said = None
            tin, tout = last.get("input_tokens") or 0, last.get("output_tokens") or 0
            rows.append({"vessel": v, "day": int(d), "truth": hit.get((v, d)), "mode": mode, "said": said,
                         "why": text[:400], "tokens_in": tin, "tokens_out": tout,
                         "cost": round(tin / 1e6 * PRICE["input"] + tout / 1e6 * PRICE["output"], 4),
                         "s": round(time.perf_counter() - t0, 1)})
        print(f"[{i}/{len(sample)}] {v} day {d} truth={hit.get((v, d)) or 'clean'}: "
              + "  ".join(f"{r['mode']}={r['said']}" for r in rows[-2:]), flush=True)
    out = Path(a.out or ROOT / "bench" / f"history-test-{date.today().isoformat()}.json")
    out.write_text(json.dumps({"model": getattr(llm, "model", None), "rows": rows}, indent=1))
    print()
    for mode in ("no history", "11 months"):
        rs = [r for r in rows if r["mode"] == mode]
        tp = sum(r["truth"] is not None and r["said"] is True for r in rs)
        fp = sum(r["truth"] is None and r["said"] is True for r in rs)
        P_, N_ = sum(r["truth"] is not None for r in rs), sum(r["truth"] is None for r in rs)
        print(f"{mode:>10}: caught {tp}/{P_} spiked days, false alarms on {fp}/{N_} clean days, "
              f"${sum(r['cost'] for r in rs):.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
