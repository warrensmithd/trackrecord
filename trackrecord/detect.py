"""The four detectors. Same code and thresholds at every history depth.

Each event records the facts that triggered it and the baseline it was
compared with, so the explanation layer can quote numbers without computing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import geo
from .baseline import Profile, SLOW_KN, UNDERWAY_KN

# Frozen thresholds. Change these only on development data, and record the commit.
JUMP_FACTOR = 1.5           # implied speed above 1.5x the vessel's own top speed...
JUMP_CAP_KN = 40.0          # ...or above 40 knots, whichever is lower
JUMP_MIN_KM = 2.0           # ignore tiny moves: GPS noise
GAP_FACTOR = 3.0            # a gap while underway above 3x the vessel's usual longest gap...
GAP_FLOOR_MIN = 120         # ...and at least 2 hours
CLONE_KM = 5.0              # two places more than 5 km apart...
CLONE_JUMPS = 4             # ...flip-flopping at least 4 times...
CLONE_WINDOW = 120          # ...within 2 hours
SWAP_MIN_ROWS = 3           # an unfamiliar identity broadcast at least 3 times
NEW_PLACE_MIN = 180         # at least 3 hours stopped or loitering...
FLEET_MIN = 10              # ...in squares where fewer than 10 vessels in the fleet's history have stopped

RULES = ("impossible_track", "dark_gap", "identity_clash", "pattern_break")


def _ev(vessel, rule, kind, t0, t1, **facts):
    return {"vessel_id": vessel, "rule": rule, "kind": kind, "t0": int(t0), "t1": int(t1), "facts": facts}


def impossible_track(g: pd.DataFrame, p: Profile):
    t, lat, lon = g.t.to_numpy(), g.lat.to_numpy(), g.lon.to_numpy()
    if len(t) < 2:
        return []
    dt = np.diff(t)
    km = geo.haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
    kn = np.where(dt > 0, km / np.maximum(dt, 1) * 60 / geo.KM_PER_NM, np.inf)
    thr = min(JUMP_FACTOR * p.top_speed, JUMP_CAP_KN)
    hit = np.flatnonzero((kn > thr) & (km > JUMP_MIN_KM) & (dt > 0))
    return [_ev(p.vessel_id, "impossible_track", "implied speed", t[i], t[i + 1],
                implied_kn=round(float(kn[i]), 1), km=round(float(km[i]), 1), minutes=int(dt[i]),
                threshold_kn=round(thr, 1), own_top_kn=round(p.top_speed, 1), baseline=p.note)
            for i in hit]


def dark_gap(g: pd.DataFrame, p: Profile):
    t, lat, lon, sog = g.t.to_numpy(), g.lat.to_numpy(), g.lon.to_numpy(), g.sog.to_numpy()
    if len(t) < 2:
        return []
    dt = np.diff(t)
    inner = geo.edge_km(lat, lon) > geo.EDGE_KM
    thr = max(GAP_FLOOR_MIN, GAP_FACTOR * p.gap_p99)
    hit = np.flatnonzero((dt > thr) & (sog[:-1] > UNDERWAY_KN) & inner[:-1] & inner[1:])
    return [_ev(p.vessel_id, "dark_gap", "silent while underway", t[i], t[i + 1],
                hours=round(float(dt[i]) / 60, 1), threshold_hours=round(thr / 60, 1),
                usual_longest_gap_min=round(p.gap_p99), speed_before_kn=float(sog[i]), baseline=p.note)
            for i in hit]


def identity_clash(g: pd.DataFrame, p: Profile):
    out = []
    t, lat, lon = g.t.to_numpy(), g.lat.to_numpy(), g.lon.to_numpy()
    if len(t) >= 3:
        # A flip: the vessel is far from its last report but back near the one before that.
        step = geo.haversine_km(lat[1:-1], lon[1:-1], lat[2:], lon[2:])
        back = geo.haversine_km(lat[:-2], lon[:-2], lat[2:], lon[2:])
        flip = (step > CLONE_KM) & (back < step / 2) & (t[2:] - t[:-2] <= 30)
        flips = t[2:][flip]
        apart = round(float(np.median(step[flip])), 1) if flip.any() else 0.0
        i = 0
        while i < len(flips):
            j = np.searchsorted(flips, flips[i] + CLONE_WINDOW)
            if j - i >= CLONE_JUMPS:
                k = i
                while k + 1 < len(flips) and flips[k + 1] - flips[k] <= CLONE_WINDOW:
                    k += 1
                out.append(_ev(p.vessel_id, "identity_clash", "two places at once", flips[i] - 10, flips[k],
                               flips=int(k - i + 1), km_apart=apart))
                i = k + 1
            else:
                i += 1
    if p.identities:
        ident = list(zip(g.length.fillna(0).round().astype(int), g.vtype.fillna(0).astype(int)))
        odd = np.flatnonzero([x[0] > 0 and x[1] > 0 and x not in p.identities for x in ident])
        seen = sorted(p.identities)
        # one event per run of unfamiliar reports; a pause of 6 hours or more starts a new run
        runs = np.split(odd, np.flatnonzero(np.diff(t[odd]) > 360) + 1) if len(odd) else []
        for run in runs:
            if len(run) >= SWAP_MIN_ROWS:
                out.append(_ev(p.vessel_id, "identity_clash", "unfamiliar identity", t[run[0]], t[run[-1]],
                               broadcast_length_m=int(ident[run[0]][0]), broadcast_type=int(ident[run[0]][1]),
                               usual=[{"length_m": a, "type": b} for a, b in seen], reports=int(len(run)),
                               baseline=p.note))
    return out


def pattern_break(g: pd.DataFrame, p: Profile):
    """Hours spent stopped or loitering where neither this vessel nor the fleet normally stops.

    A ship passing through a square it hasn't crossed before is ordinary. A ship
    stopping somewhere it has never stopped, and where few other ships stop, is not.
    """
    if p.stops is None or len(g) < 2:
        return []
    t = g.t.to_numpy()
    cells = geo.cell(g.lat.to_numpy(), g.lon.to_numpy())
    fleet = p.fleet_stops or {}
    fleet_n = np.array([fleet.get(int(c), 0) for c in cells])
    new = ((g.sog.to_numpy() < SLOW_KN) & ~np.isin(cells, np.fromiter(p.stops, np.int64, len(p.stops)))
           & (fleet_n < FLEET_MIN))
    out, i = [], 0
    while i < len(t):
        if not new[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and new[j + 1] and t[j + 1] - t[j] <= 60:
            j += 1
        dur = t[j] - t[i] + geo.SLOT_MIN
        if dur >= NEW_PLACE_MIN:
            out.append(_ev(p.vessel_id, "pattern_break", "stopped somewhere new", t[i], t[j],
                           hours=round(dur / 60, 1), lat=round(float(g.lat.iloc[i:j + 1].mean()), 3),
                           lon=round(float(g.lon.iloc[i:j + 1].mean()), 3),
                           own_stop_squares=len(p.stops), fleet_vessels_stopped_here=int(fleet_n[i:j + 1].max()),
                           baseline=p.note))
        i = j + 1
    return out


DETECTORS = (impossible_track, dark_gap, identity_clash, pattern_break)


def run(window: pd.DataFrame, profiles: dict[str, Profile]) -> list[dict]:
    events = []
    for v, g in window.sort_values(["vessel_id", "t"], kind="stable").groupby("vessel_id", sort=False):
        p = profiles[v]
        for d in DETECTORS:
            events.extend(d(g, p))
    return events
