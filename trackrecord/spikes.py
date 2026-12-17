"""Spiked samples: fake behavior injected into the test window, with a ledger.

The detectors never see the ledger. Only the evaluator joins the two.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from . import geo

KINDS = ("position_jump", "dark_gap", "cloned_identity", "identity_swap", "fabricated_loiter")
INTENDED = {"position_jump": "impossible_track", "dark_gap": "dark_gap", "cloned_identity": "identity_clash",
            "identity_swap": "identity_clash", "fabricated_loiter": "pattern_break"}


def is_test(vessel_id: str) -> bool:
    """Stable 50/50 split of vessels into development and test halves."""
    return int(hashlib.sha256(vessel_id.encode()).hexdigest(), 16) % 2 == 1


def in_half(vessel_id: str, half: str = "test") -> bool:
    return is_test(vessel_id) if half == "test" else not is_test(vessel_id)


def _jump(rng, g, others, visited):
    i = int(rng.integers(0, max(1, len(g) - 12)))
    t0, dur = int(g.t.iloc[i]), int(rng.uniform(20, 90))
    km = float(np.exp(rng.uniform(np.log(3), np.log(150))))
    m = (g.t >= t0) & (g.t <= t0 + dur)
    for _ in range(20):
        lat, lon = geo.offset(g.lat[m].to_numpy(), g.lon[m].to_numpy(), km, rng.uniform(0, 360))
        if geo.in_box(lat, lon).all():
            g = g.copy()
            g.loc[m, "lat"], g.loc[m, "lon"] = lat, lon
            return g, (t0, t0 + dur), {"km": round(km, 1), "minutes": dur}
    return None


def _dark(rng, g, others, visited):
    t, sog = g.t.to_numpy(), g.sog.to_numpy()
    inner = geo.edge_km(g.lat.to_numpy(), g.lon.to_numpy()) > geo.EDGE_KM + 5
    cand = np.flatnonzero((sog > 3) & inner)
    rng.shuffle(cand)
    for i in cand[:30]:
        dur = int(rng.uniform(6, 30) * 60)
        after = np.flatnonzero(t > t[i] + dur)
        if not len(after) or not inner[after[0]] or t[after[0]] - t[i] > 48 * 60:
            continue
        keep = ~((t > t[i]) & (t <= t[i] + dur))
        return g[keep], (int(t[i]), int(t[after[0]])), {"hours": round(dur / 60, 1)}
    return None


def _clone(rng, g, others, visited):
    t0 = int(g.t.iloc[int(rng.integers(0, len(g)))])
    dur = int(rng.uniform(2, 12) * 60)
    me = g[(g.t >= t0) & (g.t <= t0 + dur)]
    if me.empty:
        return None
    for v in rng.permutation(list(others)):
        o = others[v]
        o = o[(o.t >= t0) & (o.t <= t0 + dur)]
        if len(o) < dur / 20:
            continue
        if np.median(geo.haversine_km(o.lat.median(), o.lon.median(), me.lat, me.lon)) < 10:
            continue
        o = o.assign(vessel_id=g.vessel_id.iloc[0], t=o.t + 5, vtype=g.vtype.iloc[0], length=g.length.iloc[0])
        out = pd.concat([g, o]).sort_values("t", kind="stable")
        return out, (t0, t0 + dur), {"hours": round(dur / 60, 1)}
    return None


def _swap(rng, g, others, visited):
    t0 = int(g.t.iloc[int(rng.integers(0, len(g)))])
    m = (g.t >= t0) & (g.t < t0 + 1440)
    if m.sum() < 6:
        return None
    g = g.copy()
    vt = int(g.vtype.iloc[0])
    new_vt = {70: 80, 80: 70, 52: 70}.get(vt, 70)
    new_len = float(round(g.length.iloc[0] * rng.choice([0.6, 1.4])))
    g.loc[m, "vtype"], g.loc[m, "length"] = np.int16(new_vt), np.float32(new_len)
    return g, (t0, int(g.t[m].max())), {"length_m": new_len, "type": new_vt}


def _loiter(rng, g, others, visited):
    t, lat, lon = g.t.to_numpy(), g.lat.to_numpy(), g.lon.to_numpy()
    cand = np.flatnonzero((lat < 29.3) & (geo.edge_km(lat, lon) > 25))
    rng.shuffle(cand)
    for i in cand[:30]:
        dur = int(rng.uniform(8, 24) * 60)
        win = (t >= t[i]) & (t <= t[i] + dur)
        tw = t[win]
        if tw[-1] < t[i] + dur - 30 or np.diff(tw).max(initial=0) > 120:
            continue
        for _ in range(30):
            slat, slon = geo.offset(lat[i], lon[i], rng.uniform(15, 30), rng.uniform(0, 360))
            if geo.edge_km(slat, slon) < 20 or int(geo.cell(slat, slon)) in visited:
                continue
            j = np.flatnonzero(win)[-1]
            leg = geo.haversine_km(lat[i], lon[i], slat, slon) / (8 * geo.KM_PER_NM) * 60
            frac = (tw - tw[0]) / max(tw[-1] - tw[0], 1)
            span = tw[-1] - tw[0]
            a, b = leg / span, 1 - leg / span
            if a >= b:
                break
            w_out = np.clip(frac / a, 0, 1)
            w_back = np.clip((1 - frac) / (1 - b), 0, 1)
            w = np.minimum(w_out, w_back)
            jitter = rng.normal(0, 0.003, (len(tw), 2)).cumsum(axis=0) * 0.2
            flat = (1 - w) * np.linspace(lat[i], lat[j], len(tw)) + w * slat + jitter[:, 0] * w
            flon = (1 - w) * np.linspace(lon[i], lon[j], len(tw)) + w * slon + jitter[:, 1] * w
            g = g.copy()
            g.loc[win, "lat"], g.loc[win, "lon"] = flat, flon
            g.loc[win, "sog"] = np.where((w > 0) & (w < 1), 8.0, rng.uniform(0.5, 2, len(tw))).astype(np.float32)
            return g, (int(tw[0]), int(tw[-1])), {"hours": round(span / 60, 1), "km_away": round(float(
                geo.haversine_km(lat[i], lon[i], slat, slon)), 1)}
    return None


MAKERS = {"position_jump": _jump, "dark_gap": _dark, "cloned_identity": _clone,
          "identity_swap": _swap, "fabricated_loiter": _loiter}


def inject(window: pd.DataFrame, visited_full: dict[str, frozenset], seed: int, per_kind: int = 8,
           max_per_vessel: int = 2, half: str = "test"):
    """Return (spiked window, ledger). Spikes go on one half of the vessels only (test by default)."""
    rng = np.random.default_rng(seed)
    groups = {v: g.sort_values("t", kind="stable") for v, g in window.groupby("vessel_id")}
    test = [v for v in groups if in_half(v, half) and len(groups[v]) >= 36]
    ledger, used = [], {v: [] for v in test}
    for kind in KINDS:
        made, tries = 0, 0
        while made < per_kind and tries < 40 * per_kind:
            tries += 1
            v = str(rng.choice(test))
            if len(used[v]) >= max_per_vessel:
                continue
            others = {k: x for k, x in groups.items() if k != v}
            r = MAKERS[kind](rng, groups[v], others, visited_full.get(v, frozenset()))
            if r is None:
                continue
            g, (t0, t1), params = r
            if any(not (t1 + 2880 < a or t0 > b + 2880) for a, b in used[v]):
                continue                      # keep spikes on one vessel at least 2 days apart
            groups[v] = g
            used[v].append((t0, t1))
            ledger.append({"spike_id": f"S{len(ledger) + 1:03d}", "vessel_id": v, "kind": kind,
                           "t0": t0, "t1": t1, **{f"p_{k}": val for k, val in params.items()}})
            made += 1
    spiked = pd.concat(groups.values(), ignore_index=True).sort_values(["vessel_id", "t"], kind="stable")
    return spiked.reset_index(drop=True), pd.DataFrame(ledger)
