"""The history-depth experiment: same detectors, more or less history behind them.

python -m trackrecord.experiment --data data/synth-2024.parquet --seeds 5
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import baseline, detect, evaluate, geo, spikes

TEST_START = geo.minute(datetime(2024, 12, 2, tzinfo=timezone.utc))
TEST_END = geo.minute(datetime(2024, 12, 30, tzinfo=timezone.utc))
DEPTHS = {   # label -> first day of history (None = no history at all)
    "none": None,
    "1 week": datetime(2024, 11, 25, tzinfo=timezone.utc),
    "1 month": datetime(2024, 11, 1, tzinfo=timezone.utc),
    "3 months": datetime(2024, 9, 1, tzinfo=timezone.utc),
    "11 months": datetime(2024, 1, 1, tzinfo=timezone.utc),
}


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "uncommitted"


def profiles_by_depth(df: pd.DataFrame, vessels: dict[str, int]):
    out = {}
    for label, start in DEPTHS.items():
        if start is None:
            out[label] = {v: baseline.generic(v, vt) for v, vt in vessels.items()}
            continue
        h = df[(df.t >= geo.minute(start)) & (df.t < TEST_START)]
        out[label] = baseline.build(h, vessels)
    return out


def load(data: str) -> pd.DataFrame:
    """Read a slice and tidy what real AIS leaves blank: unknown length or type becomes 0, meaning 'not given'."""
    df = pd.read_parquet(data, columns=["vessel_id", "t", "lat", "lon", "sog", "vtype", "length"])
    df = df.dropna(subset=["t", "lat", "lon"])
    df["sog"] = df.sog.fillna(0).astype("float32")
    df["vtype"] = df.vtype.fillna(0).astype("int16")
    df["length"] = df.length.fillna(0).round().astype("float32")
    return df


def run(data: str, seeds: int = 5, per_kind: int = 8, half: str = "test"):
    df = load(data)
    window = df[(df.t >= TEST_START) & (df.t < TEST_END)]
    vessels = window.groupby("vessel_id").vtype.first().astype(int).to_dict()
    profiles = profiles_by_depth(df, vessels)
    full = profiles["11 months"]
    visited = {v: (p.cells or frozenset()) for v, p in full.items()}
    rows = []
    for seed in range(1, seeds + 1):
        spiked, ledger = spikes.inject(window, visited, seed, per_kind=per_kind, half=half)
        for label in DEPTHS:
            events = detect.run(spiked, profiles[label])
            s = evaluate.score(spiked, ledger, events, half)
            rows.append({"seed": seed, "depth": label, **s})
            print(f"seed {seed}  {label:>9}: caught {s['caught']}/{s['spikes']}  "
                  f"false alarms {s['false_alarms_per_100']:.1f} per 100 clean vessel-days  "
                  f"precision {s['precision']:.2f}")
    return rows


def summarize(rows):
    out = {}
    for label in DEPTHS:
        rs = [r for r in rows if r["depth"] == label]
        clean = sum(r["clean_days"] for r in rs)
        fa = sum(r["false_alarm_days"] for r in rs)
        kinds = {}
        for k in spikes.KINDS:
            n = sum(r["by_kind"][k]["n"] for r in rs)
            c = sum(r["by_kind"][k]["caught"] for r in rs)
            kinds[k] = {"n": n, "caught": c, "rate": round(c / max(n, 1), 3)}
        rules = {}
        for r in rs:
            for k, v in r["false_alarm_days_by_rule"].items():
                rules[k] = rules.get(k, 0) + v
        out[label] = {
            "catch_rate": round(sum(r["caught"] for r in rs) / max(sum(r["spikes"] for r in rs), 1), 3),
            "false_alarms_per_100": round(100 * fa / max(clean, 1), 2),
            "precision": round(sum(r["precision"] for r in rs) / max(len(rs), 1), 3),
            "by_kind": kinds,
            "false_alarm_days_by_rule": rules,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synth-2024.parquet")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--per-kind", type=int, default=8)
    ap.add_argument("--half", choices=["dev", "test"], default="dev",
                    help="score development vessels (for tuning) or test vessels (once, after freezing)")
    ap.add_argument("--out", default="bench/depth-synth.json")
    a = ap.parse_args()
    print(f"Scoring the {a.half} half of the vessels.", flush=True)
    rows = run(a.data, a.seeds, a.per_kind, a.half)
    summary = summarize(rows)
    print()
    print(f"{'depth':>9}  {'caught':>6}  {'false alarms/100':>16}  " + "  ".join(f"{k[:12]:>12}" for k in spikes.KINDS))
    for label, s in summary.items():
        print(f"{label:>9}  {s['catch_rate']:>6.0%}  {s['false_alarms_per_100']:>16.1f}  "
              + "  ".join(f"{s['by_kind'][k]['rate']:>12.0%}" for k in spikes.KINDS))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"data": a.data, "half": a.half, "commit": _commit(), "seeds": a.seeds,
                                       "summary": summary, "runs": rows}, indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
