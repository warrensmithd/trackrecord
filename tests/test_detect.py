import numpy as np
import pandas as pd

from trackrecord import baseline, detect, geo

V = "V-9999"


def track(points, start=500_000, step=10, sog=12.0, vtype=80, length=200.0):
    lat, lon = zip(*points)
    n = len(points)
    return pd.DataFrame({"vessel_id": V, "t": start + step * np.arange(n), "lat": lat, "lon": lon,
                         "sog": np.full(n, sog, np.float32), "vtype": np.int16(vtype), "length": np.float32(length)})


def line(n, lat0=29.0, lon0=-94.8, dlat=0.02):
    return [(lat0 + dlat * i, lon0) for i in range(n)]       # ~2.2 km per 10 min = 13 knots


def own(**kw):
    p = baseline.Profile(V, 80, 100, 13.0, 10.0, frozenset(geo.cell(*zip(*line(30))).tolist()),
                         frozenset({(200, 80)}), False, "100 days of history",
                         frozenset(geo.cell(*zip(*line(30))).tolist()), {})
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def test_steady_track_raises_nothing():
    g = track(line(30))
    assert detect.run(g, {V: own()}) == []


def test_jump_is_an_impossible_track():
    pts = line(30)
    pts[10] = geo.offset(pts[10][0], pts[10][1], 20, 90)
    ev = detect.impossible_track(track(pts), own())
    assert len(ev) == 2 and ev[0]["facts"]["implied_kn"] > 19.5


def test_own_top_speed_catches_what_the_generic_cap_misses():
    pts = line(30)
    pts[10] = geo.offset(pts[10][0], pts[10][1], 7, 90)   # ~24 kn implied
    assert detect.impossible_track(track(pts), own())
    assert not detect.impossible_track(track(pts), baseline.generic(V, 70))   # cargo cap 1.5x22 = 33 kn


def test_dark_gap_needs_underway_and_inside_the_box():
    g = track(line(30))
    g.loc[10:, "t"] += 6 * 60
    assert detect.dark_gap(g, own())
    stopped = g.assign(sog=np.float32(0.1))
    assert not detect.dark_gap(stopped, own())
    edge = track([(28.02 + 0.0001 * i, -94.8) for i in range(30)])
    edge.loc[10:, "t"] += 6 * 60
    assert not detect.dark_gap(edge, own())


def test_usual_gaps_raise_the_bar():
    g = track(line(30))
    g.loc[10:, "t"] += 4 * 60
    assert detect.dark_gap(g, own(gap_p99=30))
    assert not detect.dark_gap(g, own(gap_p99=90))       # 3 x 90 min = 4.5 h


def test_two_places_at_once():
    a, b = line(24), line(24, lon0=-94.5)
    pts = [p for pair in zip(a, b) for p in pair]
    g = track(pts, step=5)
    ev = [e for e in detect.identity_clash(g, own()) if e["kind"] == "two places at once"]
    assert ev and ev[0]["facts"]["km_apart"] > 25


def test_fast_ship_is_not_a_clone():
    g = track(line(30, dlat=0.06), sog=21)
    assert not [e for e in detect.identity_clash(g, own()) if e["kind"] == "two places at once"]


def test_unfamiliar_identity_needs_history():
    g = track(line(30), length=120.0)
    assert detect.identity_clash(g, own())[0]["kind"] == "unfamiliar identity"
    assert detect.identity_clash(g, baseline.generic(V, 80)) == []


def test_pattern_break_needs_three_hours_stopped_somewhere_new():
    far = track(line(30, lat0=28.4, lon0=-94.0, dlat=0.0005), sog=1.0)
    assert detect.pattern_break(far, own())
    assert detect.pattern_break(far.iloc[:15], own()) == []                 # under 3 hours
    assert detect.pattern_break(far.assign(sog=np.float32(12)), own()) == []  # passing through is ordinary
    assert detect.pattern_break(far, baseline.generic(V, 80)) == []          # no history, rule off
    busy = {int(c): detect.FLEET_MIN for c in geo.cell(far.lat, far.lon)}
    assert detect.pattern_break(far, own(fleet_stops=busy)) == []            # where the fleet often stops


def test_profile_falls_back_to_generic_with_thin_history():
    h = track(line(30))
    assert baseline.build(h, {V: 80})[V].generic            # one day of history
    long = pd.concat([track(line(30), start=500_000 + d * 1440) for d in range(5)])
    p = baseline.build(long, {V: 80})[V]
    assert not p.generic and p.days == 5 and (200, 80) in p.identities


def test_blank_length_is_not_an_unfamiliar_identity():
    g = track(line(30))
    g.loc[5:15, "length"] = np.nan
    assert [e for e in detect.identity_clash(g, own()) if e["kind"] == "unfamiliar identity"] == []
    h = pd.concat([track(line(30), start=500_000 + d * 1440) for d in range(5)])
    h.loc[h.index[:10], "length"] = 0
    assert baseline.build(h, {V: 80})[V].identities == frozenset({(200, 80)})
