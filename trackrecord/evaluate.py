"""Join detector events to the spike ledger and score them per history depth."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .spikes import INTENDED, KINDS, in_half

SLACK = 60   # an event within an hour of a spike counts as catching it


def _days(t0, t1):
    return range(int(t0) // 1440, int(t1) // 1440 + 1)


def score(window: pd.DataFrame, ledger: pd.DataFrame, events: list[dict], half: str = "test") -> dict:
    test = window[window.vessel_id.map(lambda v: in_half(v, half))]
    present = set(zip(test.vessel_id, (test.t // 1440).astype(int)))
    spike_days = {(r.vessel_id, d) for r in ledger.itertuples() for d in _days(r.t0, r.t1)}
    ev = [e for e in events if in_half(e["vessel_id"], half)]
    flagged = {(e["vessel_id"], d) for e in ev for d in _days(e["t0"], e["t1"])}
    clean = present - spike_days
    fa_days = flagged & clean
    hit_days = flagged & spike_days

    by_vessel = {}
    for e in ev:
        by_vessel.setdefault(e["vessel_id"], []).append(e)
    caught, caught_intended = {k: [] for k in KINDS}, {k: [] for k in KINDS}
    for r in ledger.itertuples():
        near = [e for e in by_vessel.get(r.vessel_id, []) if e["t1"] >= r.t0 - SLACK and e["t0"] <= r.t1 + SLACK]
        caught[r.kind].append(bool(near))
        caught_intended[r.kind].append(any(e["rule"] == INTENDED[r.kind] for e in near))

    fa_by_rule = {}
    for e in ev:
        days = {(e["vessel_id"], d) for d in _days(e["t0"], e["t1"])} & clean
        if days:
            fa_by_rule.setdefault(e["rule"], set()).update(days)

    n_spikes = len(ledger)
    if ledger.empty:
        ledger = pd.DataFrame(columns=["vessel_id", "kind", "t0", "t1"])
    return {
        "clean_days": len(clean),
        "false_alarm_days": len(fa_days),
        "false_alarms_per_100": 100 * len(fa_days) / max(len(clean), 1),
        "precision": len(hit_days) / max(len(hit_days) + len(fa_days), 1),
        "spikes": n_spikes,
        "caught": sum(sum(v) for v in caught.values()),
        "catch_rate": sum(sum(v) for v in caught.values()) / max(n_spikes, 1),
        "by_kind": {k: {"n": len(caught[k]), "caught": int(np.sum(caught[k])),
                        "caught_by_intended_rule": int(np.sum(caught_intended[k]))} for k in KINDS},
        "false_alarm_days_by_rule": {k: len(v) for k, v in sorted(fa_by_rule.items())},
    }
