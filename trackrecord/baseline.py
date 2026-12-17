"""Per-vessel profiles, built only from history before the test window.

A vessel with fewer than MIN_DAYS of history gets the generic profile for its
type: the 'rented' case, which knows typical speeds for a type of ship but
nothing about this ship. The generic profile cannot say where a vessel has
been or what it normally claims to be, so two rules are off for it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import geo

MIN_DAYS = 3
MIN_SAMPLES = 30         # underway reports needed before a vessel's own speed or gap numbers are used
GENERIC_TOP = {70: 22.0, 80: 16.0, 52: 14.0}
GENERIC_GAP = 10.0          # Class A transponders report every few minutes when underway
UNDERWAY_KN = 3.0
SLOW_KN = 3.0               # stopped, anchored, drifting or loitering


@dataclass
class Profile:
    vessel_id: str
    vtype: int
    days: int
    top_speed: float
    gap_p99: float
    cells: frozenset | None = None        # None means "not known", not "visited nowhere"
    identities: frozenset | None = None
    generic: bool = False
    note: str = ""
    stops: frozenset | None = None        # squares where this vessel has stopped or moved slowly
    fleet_stops: dict | None = None       # square -> how many vessels in the fleet stopped there (shared)


def generic(vessel_id: str, vtype: int, days: int = 0) -> Profile:
    return Profile(vessel_id, int(vtype), days, GENERIC_TOP.get(int(vtype), 20.0), GENERIC_GAP,
                   None, None, True, "generic type profile")


def build(history: pd.DataFrame, vessels: dict[str, int]) -> dict[str, Profile]:
    """vessels maps vessel_id -> vtype for every vessel that needs a profile."""
    out = {v: generic(v, vt) for v, vt in vessels.items()}
    if history.empty:
        return out
    # Fleet history: how many different vessels have stopped or moved slowly in each square.
    slow_all = history[history.sog < SLOW_KN]
    fleet = (pd.Series(geo.cell(slow_all.lat.to_numpy(), slow_all.lon.to_numpy()), index=slow_all.index)
             .groupby(slow_all.vessel_id.to_numpy()).unique().explode().value_counts().to_dict()
             if len(slow_all) else {})
    h = history[history.vessel_id.isin(vessels)].sort_values(["vessel_id", "t"], kind="stable")
    for v, g in h.groupby("vessel_id", sort=False):
        t = g.t.to_numpy()
        days = int(np.unique(t // 1440).size)
        if days < MIN_DAYS:
            out[v] = generic(v, vessels[v], days)
            continue
        sog = g.sog.to_numpy(dtype=float)
        lat, lon = g.lat.to_numpy(), g.lon.to_numpy()
        # Use the vessel's own numbers only where it has enough of them; otherwise the generic value.
        moving = sog[sog > UNDERWAY_KN]
        top = float(np.percentile(moving, 99.5)) if moving.size >= MIN_SAMPLES else GENERIC_TOP.get(vessels[v], 20.0)
        dt = np.diff(t)
        inner = geo.edge_km(lat, lon) > geo.EDGE_KM
        ok = (sog[:-1] > UNDERWAY_KN) & inner[:-1] & inner[1:] & (dt > 0)
        gaps = dt[ok]
        gap = float(np.percentile(gaps, 99)) if gaps.size >= MIN_SAMPLES else GENERIC_GAP
        given = (g.length > 0) & (g.vtype > 0)      # real AIS often leaves length or type blank
        ident = frozenset(zip(g.length[given].round().astype(int), g.vtype[given].astype(int)))
        cells = geo.cell(lat, lon)
        out[v] = Profile(v, int(vessels[v]), days, top, gap, frozenset(np.unique(cells).tolist()), ident, False,
                         f"{days} days of history", frozenset(np.unique(cells[sog < SLOW_KN]).tolist()), fleet)
    return out
