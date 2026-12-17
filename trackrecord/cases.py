"""The analyst's case file: what code flagged in the test window, at one history depth.

Built once from the data and saved as JSON, so the explanation layer and the demo
read code's facts without rerunning the detectors.

    python -m trackrecord.cases --data data/synth-2024.parquet --out bench/cases-synth.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import detect, experiment, spikes

TYPE_NAMES = {70: "cargo ship", 80: "tanker", 52: "tug", 31: "tug", 32: "tug"}


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return round(float(x), 1)
    return x


def build(data: str, depth: str = "11 months", seed: int = 1, per_kind: int = 8) -> dict:
    df = pd.read_parquet(data)
    window = df[(df.t >= experiment.TEST_START) & (df.t < experiment.TEST_END)]
    vessels = window.groupby("vessel_id").vtype.first().astype(int).to_dict()
    profiles = experiment.profiles_by_depth(df, vessels)
    visited = {v: (p.cells or frozenset()) for v, p in profiles["11 months"].items()}
    spiked, ledger = spikes.inject(window, visited, seed, per_kind=per_kind)
    events = detect.run(spiked, profiles[depth])
    lengths = spiked.groupby("vessel_id").length.agg(lambda s: s.mode().iloc[0]).to_dict()
    return {
        "depth": depth,
        "window": [experiment.TEST_START, experiment.TEST_END],
        "vessels": {v: {"type": TYPE_NAMES.get(vt, "vessel"), "length_m": int(lengths.get(v, 0))}
                    for v, vt in sorted(vessels.items())},
        "events": _plain(sorted(events, key=lambda e: (e["t0"], e["vessel_id"]))),
        "ledger": _plain(ledger.to_dict("records")),     # for scoring and the demo's answer key only
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synth-2024.parquet")
    ap.add_argument("--depth", default="11 months", choices=list(experiment.DEPTHS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="bench/cases-synth.json")
    a = ap.parse_args()
    c = build(a.data, a.depth, a.seed)
    Path(a.out).write_text(json.dumps(c, indent=1))
    print(f"{len(c['events'])} flags on {len({e['vessel_id'] for e in c['events']})} vessels -> {a.out}")


if __name__ == "__main__":
    main()
