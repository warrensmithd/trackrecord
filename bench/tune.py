"""Tune one threshold on DEVELOPMENT vessels only, then freeze it in detect.py.

    python bench/tune.py --data data/houston-2024.parquet --param FLEET_MIN --values 1 3 5 10 20

Profiles are built once; only the detectors rerun for each value. Never run this with --half test.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trackrecord import detect, evaluate, experiment, spikes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synth-2024.parquet")
    ap.add_argument("--param", default="FLEET_MIN")
    ap.add_argument("--values", nargs="+", type=float, default=[1, 3, 5, 10, 20])
    ap.add_argument("--depths", nargs="+", default=["1 week", "11 months"])
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    df = experiment.load(str(ROOT / a.data) if not Path(a.data).is_absolute() else a.data)
    window = df[(df.t >= experiment.TEST_START) & (df.t < experiment.TEST_END)]
    vessels = window.groupby("vessel_id").vtype.first().astype(int).to_dict()
    profiles = experiment.profiles_by_depth(df, vessels)
    visited = {v: (p.cells or frozenset()) for v, p in profiles["11 months"].items()}
    runs = [spikes.inject(window, visited, s, half="dev") for s in range(1, a.seeds + 1)]
    original = getattr(detect, a.param)
    print(f"{a.param} (frozen value {original})  depth      caught  false alarms/100  "
          + "  ".join(k[:10] for k in spikes.KINDS))
    for val in a.values:
        setattr(detect, a.param, type(original)(val))
        for depth in a.depths:
            ss = [evaluate.score(sp, led, detect.run(sp, profiles[depth]), "dev") for sp, led in runs]
            clean = sum(s["clean_days"] for s in ss)
            fa = sum(s["false_alarm_days"] for s in ss)
            caught = sum(s["caught"] for s in ss) / max(sum(s["spikes"] for s in ss), 1)
            kinds = "  ".join(f"{sum(s['by_kind'][k]['caught'] for s in ss) / max(sum(s['by_kind'][k]['n'] for s in ss), 1):>10.0%}"
                              for k in spikes.KINDS)
            print(f"{val:>10g}  {depth:>10}  {caught:>6.0%}  {100 * fa / max(clean, 1):>16.2f}  {kinds}", flush=True)
    setattr(detect, a.param, original)


if __name__ == "__main__":
    main()
