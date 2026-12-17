"""A synthetic stand-in for one year of Houston-Galveston AIS positions.

Same columns as the NOAA slice, so every later step runs unchanged on either.
Nothing here is a real vessel. The behaviors are simplified but include the
things that make real AIS messy: ships leaving the area, a patch of poor
receiver coverage offshore, ships that go quiet at the berth, GPS glitches,
region-wide receiver outages, dual transponders that disagree on length,
tugs that wander, and tankers that sometimes call at a new terminal.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import geo

YEAR_MIN = 366 * 1440
COLUMNS = ["vessel_id", "t", "lat", "lon", "sog", "vtype", "length"]

P = {
    "sea_east": (28.10, -93.52), "sea_south": (28.01, -94.60), "sea_sw": (28.30, -95.59),
    "entrance": (29.33, -94.70), "anch_a": (29.13, -94.55), "anch_b": (28.95, -94.42),
    "light_1": (28.42, -94.25), "light_2": (28.75, -93.95),
    "freeport_app": (28.85, -95.25), "freeport": (28.94, -95.31),
    "texas_city": (29.37, -94.89), "bayport": (29.61, -95.01), "barbours": (29.68, -94.99),
    "houston_1": (29.73, -95.10), "houston_2": (29.74, -95.27), "tug_base": (29.70, -95.03),
}
CHANNEL = [(29.36, -94.78), (29.45, -94.86), (29.55, -94.93), (29.63, -94.98)]
ROUTES = {
    "texas_city": [(29.36, -94.80), P["texas_city"]],
    "bayport": CHANNEL[:3] + [P["bayport"]],
    "barbours": CHANNEL + [P["barbours"]],
    "houston_1": CHANNEL + [(29.70, -95.03), P["houston_1"]],
    "houston_2": CHANNEL + [(29.70, -95.03), P["houston_1"], P["houston_2"]],
}
TERMINALS = list(ROUTES) + ["freeport"]
SEA = ["sea_east", "sea_south", "sea_sw"]
HOLE = {"lat_max": 28.5, "lon_min": -94.5}     # poor receiver coverage offshore
TUG_NODES = ["tug_base", "houston_1", "houston_2", "barbours", "bayport", "texas_city"] + [f"ch{i}" for i in range(4)]
VTYPE = {"cargo": 70, "tanker": 80, "tug": 52}


def _pt(name):
    if name.startswith("ch"):
        return CHANNEL[int(name[2:])]
    return P[name]


class Track:
    """Accumulates positions for one vessel, sampled on the 10-minute grid."""

    def __init__(self, rng):
        self.rng = rng
        self.parts = []

    def travel(self, points, speed, t0):
        pts = np.array(points, dtype=float)
        seg = geo.haversine_km(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1])
        cum = np.concatenate([[0], np.cumsum(seg)])
        hours = cum[-1] / (speed * geo.KM_PER_NM) if cum[-1] > 0 else 0
        t1 = t0 + int(hours * 60)
        ts = np.arange(-(-t0 // geo.SLOT_MIN) * geo.SLOT_MIN, t1, geo.SLOT_MIN)
        if len(ts):
            frac = (ts - t0) / max(t1 - t0, 1) * cum[-1]
            lat = np.interp(frac, cum, pts[:, 0]) + self.rng.normal(0, 0.0004, len(ts))
            lon = np.interp(frac, cum, pts[:, 1]) + self.rng.normal(0, 0.0004, len(ts))
            sog = np.clip(speed + self.rng.normal(0, 0.6, len(ts)), 0, None)
            self.parts.append((ts, lat, lon, sog))
        return t1

    def stay(self, point, t0, dur, drift_km=0.05, moving=0.1):
        t1 = t0 + int(dur)
        ts = np.arange(-(-t0 // geo.SLOT_MIN) * geo.SLOT_MIN, t1, geo.SLOT_MIN)
        if len(ts):
            steps = self.rng.normal(0, drift_km / 111.0 / 6, (len(ts), 2))
            walk = np.cumsum(steps, axis=0)
            walk -= walk.mean(axis=0)
            walk = np.clip(walk, -drift_km / 111.0, drift_km / 111.0)
            sog = np.abs(self.rng.normal(0, moving, len(ts)))
            self.parts.append((ts, point[0] + walk[:, 0], point[1] + walk[:, 1], sog))
        return t1

    def frame(self):
        if not self.parts:
            return None
        ts, lat, lon, sog = (np.concatenate(x) for x in zip(*self.parts))
        order = np.argsort(ts, kind="stable")
        return ts[order], lat[order], lon[order], sog[order]


def _call(tr, rng, t, dest, speed, anchor_hours, berth_hours):
    """One port call: arrive from sea, maybe anchor, berth, leave to sea."""
    entry = P[rng.choice(SEA)]
    if dest == "freeport":
        t = tr.travel([entry, P["freeport_app"]], speed, t)
        if anchor_hours:
            t = tr.stay(P["freeport_app"], t, anchor_hours * 60, drift_km=0.4, moving=0.4)
        t = tr.travel([P["freeport_app"], P["freeport"]], speed * 0.6, t)
        t = tr.stay(P["freeport"], t, berth_hours * 60)
        t = tr.travel([P["freeport"], P["freeport_app"], P[rng.choice(SEA)]], speed, t)
        return t
    if dest.startswith("light"):
        t = tr.travel([entry, P[dest]], speed, t)
        t = tr.stay(P[dest], t, berth_hours * 60, drift_km=0.8, moving=0.5)
        return tr.travel([P[dest], P[rng.choice(SEA)]], speed, t)
    anch = P[rng.choice(["anch_a", "anch_b"])]
    if anchor_hours:
        t = tr.travel([entry, anch], speed, t)
        t = tr.stay(anch, t, anchor_hours * 60, drift_km=0.4, moving=0.4)
        t = tr.travel([anch, P["entrance"]], speed, t)
    else:
        t = tr.travel([entry, P["entrance"]], speed, t)
    route = ROUTES[dest]
    t = tr.travel([P["entrance"]] + route, speed * 0.6, t)          # slower in the channel
    t = tr.stay(route[-1], t, berth_hours * 60)
    t = tr.travel(list(reversed(route)) + [P["entrance"]], speed * 0.6, t)
    return tr.travel([P["entrance"], P[rng.choice(SEA)]], speed, t)


def liner(rng, speed):
    tr, home = Track(rng), rng.choice(TERMINALS[:5])
    t = int(rng.uniform(0, 7 * 1440))
    while t < YEAR_MIN:
        start = t
        dest = home if rng.random() > 0.05 else rng.choice(TERMINALS)
        end = _call(tr, rng, t, dest, speed, rng.uniform(2, 12) if rng.random() < 0.3 else 0, rng.uniform(24, 40))
        t = max(start + 7 * 1440 + int(rng.normal(0, 600)), end + 600)
    return tr


def tramp(rng, speed, mean_days=18, first=None, wait=(0, 72)):
    tr = Track(rng)
    usual = list(rng.choice(TERMINALS, 2, replace=False))
    lighters = rng.random() < 0.3
    t = int(first if first is not None else rng.exponential(mean_days * 1440))
    while t < YEAR_MIN:
        r = rng.random()
        if lighters and r < 0.4:
            dest, berth = str(rng.choice(["light_1", "light_2"])), rng.uniform(24, 72)
        elif r < 0.88:
            dest, berth = str(rng.choice(usual)), rng.uniform(24, 60)
        else:
            dest, berth = str(rng.choice(TERMINALS)), rng.uniform(24, 60)   # sometimes somewhere new
        anchor = rng.uniform(*wait) if rng.random() < 0.6 or wait[0] > 0 else 0
        end = _call(tr, rng, t, dest, speed, anchor, berth)
        t = end + int(max(3 * 1440, rng.exponential(mean_days * 1440)))
    return tr


def tug(rng, speed):
    tr = Track(rng)
    home = list(rng.choice(TUG_NODES[1:], 4, replace=False))
    t = 0
    for day in range(366):
        t = max(t, day * 1440)
        here = P["tug_base"]
        t = tr.stay(here, t, 6 * 60 + rng.uniform(0, 60))
        for _ in range(rng.integers(1, 5)):
            r = rng.random()
            if r < 0.03:
                dest = _pt(str(rng.choice(["freeport", "entrance", "anch_b"])))   # a rare long job
            elif r < 0.25:
                dest = _pt(str(rng.choice(TUG_NODES)))
            else:
                dest = _pt(str(rng.choice(home)))
            t = tr.travel([here, dest], speed, t)
            here = dest
            t = tr.stay(here, t, rng.uniform(60, 180), drift_km=0.2, moving=0.3)
        t = tr.travel([here, P["tug_base"]], speed, t)
        t = tr.stay(P["tug_base"], t, max(0, (day + 1) * 1440 - t))
    return tr


def _reporting(rng, ts, lat, lon, sog, quiet_at_berth, outages):
    keep = geo.in_box(lat, lon)
    # Poor coverage offshore: reception comes and goes in spells.
    hole = (lat < HOLE["lat_max"]) & (lon > HOLE["lon_min"])
    on = True
    for i in np.flatnonzero(hole):
        on = (rng.random() > 0.15) if on else (rng.random() < 0.08)
        keep[i] &= on
    if quiet_at_berth:
        stopped = sog < 0.3
        near = np.zeros(len(ts), bool)
        for name in TERMINALS:
            near |= geo.haversine_km(lat, lon, *P[name]) < 1.0
        keep &= ~(stopped & near) | (rng.random(len(ts)) < 0.05)
    for a, b in outages:
        keep &= ~((ts >= a) & (ts < b))
    # GPS glitches: an occasional position off by 0.5 to 3 km.
    g = rng.random(len(ts)) < 0.003
    lat, lon = lat.copy(), lon.copy()
    lat[g], lon[g] = geo.offset(lat[g], lon[g], rng.uniform(0.5, 3, g.sum()), rng.uniform(0, 360, g.sum()))
    return ts[keep], lat[keep], lon[keep], sog[keep]


def generate(seed: int = 0, n_liner=25, n_tramp=45, n_waiter=15, n_tug=20, n_new=10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    outages = [(int(a), int(a + rng.uniform(60, 240))) for a in rng.uniform(0, YEAR_MIN, 5)]
    dec = geo.minute(pd.Timestamp("2024-11-25", tz="UTC").to_pydatetime())
    plan = (
        [("liner", "cargo")] * n_liner + [("tramp", "tanker")] * n_tramp
        + [("waiter", "tanker")] * n_waiter + [("tug", "tug")] * n_tug + [("new", "tanker")] * n_new
    )
    frames = []
    for i, (kind, vclass) in enumerate(plan, start=1):
        r = np.random.default_rng([seed, i])
        if kind == "liner":
            tr = liner(r, r.uniform(16, 21))
        elif kind == "tramp":
            tr = tramp(r, r.uniform(11, 14))
        elif kind == "waiter":
            tr = tramp(r, r.uniform(11, 14), mean_days=30, wait=(72, 240))
        elif kind == "new":
            tr = tramp(r, r.uniform(11, 14), first=dec + r.uniform(0, 20 * 1440))
        else:
            tr = tug(r, r.uniform(7, 11))
        f = tr.frame()
        if f is None:
            continue
        ts, lat, lon, sog = _reporting(r, *f, quiet_at_berth=r.random() < 0.25, outages=outages)
        if not len(ts):
            continue
        vt = VTYPE[vclass]
        length = {70: r.uniform(180, 300), 80: r.uniform(150, 250), 52: r.uniform(25, 40)}[vt]
        lengths = np.full(len(ts), round(length))
        if r.random() < 0.05:        # two transponders that disagree on length
            alt_days = r.random(367) < 0.2
            lengths = np.where(alt_days[ts // 1440], round(length * 0.92), lengths)
        frames.append(pd.DataFrame({
            "vessel_id": f"V-{i:04d}", "t": ts.astype(np.int64), "lat": lat, "lon": lon,
            "sog": np.round(sog, 1).astype(np.float32), "vtype": np.int16(vt), "length": lengths.astype(np.float32),
        }))
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["vessel_id", "t"], kind="stable").reset_index(drop=True)[COLUMNS]


def main():
    ap = argparse.ArgumentParser(description="Write the synthetic Houston-like AIS year.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/synth-2024.parquet")
    a = ap.parse_args()
    df = generate(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df):,} positions, {df.vessel_id.nunique()} vessels -> {a.out}")


if __name__ == "__main__":
    main()
