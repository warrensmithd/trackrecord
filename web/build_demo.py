"""Build the claude.ai demo: synthetic fleet, five history depths, and the question box.

    python web/build_demo.py           # writes web/dist/index.html

Everything the page shows is computed here by the repo's own code: tracks, each vessel's
history squares, and the flags at every depth. In the browser, Pyodide runs the repo's
pipeline and gate on those flags, and the model is Claude on the viewer's own account
through the artifact's `sample` capability. The fleet is synthetic; the results table
is the real NOAA test run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trackrecord import cases, detect, experiment, geo, spikes  # noqa: E402

SHOWCASE = [  # (vessel, one-line reason it is here)
    ("V-0084", "Claims to be a different ship for a day"),
    ("V-0050", "Parks somewhere it has never been"),
    ("V-0049", "Goes silent while underway"),
    ("V-0027", "Jumps across the map and back"),
    ("V-0037", "Shows up in two places at once"),
    ("V-0020", "No fake at all: an honest ship"),
]
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/pyodide.js"
SEARCH = ("Trackrecord tests whether a ship's own history catches faked AIS positions better than no history: "
          "the same four rules run with no history up to 11 months, on a synthetic Houston fleet, and Claude explains "
          "the flags under a gate that blocks accusations.")


def r4(x):
    return [round(float(v), 4) for v in x]


def build_data() -> dict:
    df = experiment.load(str(ROOT / "data" / "synth-2024.parquet"))
    window = df[(df.t >= experiment.TEST_START) & (df.t < experiment.TEST_END)]
    vessels = window.groupby("vessel_id").vtype.first().astype(int).to_dict()
    profiles = experiment.profiles_by_depth(df, vessels)
    visited = {v: (p.cells or frozenset()) for v, p in profiles["11 months"].items()}
    spiked, ledger = spikes.inject(window, visited, 1)
    lengths = spiked.groupby("vessel_id").length.agg(lambda s: s.mode().iloc[0]).to_dict()
    info = {v: {"type": cases.TYPE_NAMES.get(vt, "vessel"), "length_m": int(lengths.get(v, 0))}
            for v, vt in sorted(vessels.items())}
    by_depth = {}
    for label in experiment.DEPTHS:
        ev = cases._plain(sorted(detect.run(spiked, profiles[label]), key=lambda e: (e["t0"], e["vessel_id"])))
        by_depth[label] = {"depth": label, "window": [experiment.TEST_START, experiment.TEST_END],
                           "vessels": info, "events": ev}

    # background: where the whole fleet went all year, on a fine grid
    fine = 0.01
    r = np.floor((df.lat - geo.BOX["lat0"]) / fine).astype(int)
    c = np.floor((df.lon - geo.BOX["lon0"]) / fine).astype(int)
    dens = pd.Series(1, index=r * 1000 + c).groupby(level=0).size()
    fleet = [[int(k // 1000), int(k % 1000), int(n)] for k, n in dens.items()]

    show = []
    for v, why in SHOWCASE:
        g = spiked[spiked.vessel_id == v].sort_values("t")
        past = df[(df.vessel_id == v) & (df.t < experiment.TEST_START)].sort_values("t")
        past = past[past.t % 60 == 0]           # hourly is enough to draw its past
        own = {}
        for label, start in experiment.DEPTHS.items():
            p = profiles[label][v]
            own[label] = {"generic": p.generic, "note": p.note, "squares": sorted(p.cells) if p.cells else [],
                          "days": p.days,
                          "flags": [e for e in by_depth[label]["events"] if e["vessel_id"] == v]}
        led = ledger[ledger.vessel_id == v]
        show.append({
            "vessel": v, "why": why, **info[v],
            "track": {"t": g.t.astype(int).tolist(), "lat": r4(g.lat), "lon": r4(g.lon), "sog": r4(g.sog)},
            "past": {"t": past.t.astype(int).tolist(), "lat": r4(past.lat), "lon": r4(past.lon)},
            "depths": own,
            "answer_key": [{"kind": x.kind, "t0": int(x.t0), "t1": int(x.t1)} for x in led.itertuples()],
        })

    noaa = json.loads((ROOT / "bench" / "depth-noaa-test.json").read_text())
    table = [{"depth": k, "caught": s["catch_rate"], "false_alarms": s["false_alarms_per_100"],
              "by_kind": {kk: vv["rate"] for kk, vv in s["by_kind"].items()}} for k, s in noaa["summary"].items()]
    return {"box": geo.BOX, "cell": geo.CELL_DEG, "fine": fine, "fleet": fleet, "vessels": show,
            "cases": by_depth, "noaa": {"commit": noaa["commit"], "rows": table},
            "test_start": experiment.TEST_START}


PY_GLUE = '''
import json, sys
sys.path.insert(0, "/home/pyodide/tr")
from trackrecord import pipeline
from trackrecord.llm import MockLLM
_mock = MockLLM()

async def ask(question, depth, simulate, cases_json, complete):
    cases = json.loads(cases_json)
    used = {"mock": False}
    async def acomplete(system, user):
        text = await complete(system, user)
        if text is None:
            used["mock"] = True
            return _mock.complete(system, user)
        return str(text)
    r = await pipeline.run_async(question, cases, acomplete, simulate or None)
    out = r.to_dict()
    out["provider"] = "mock" if used["mock"] else "claude"
    return json.dumps(out)
'''


def build() -> Path:
    data = build_data()
    page = (ROOT / "web" / "index.html").read_text()
    mods = ["__init__.py", "geo.py", "gate.py", "pipeline.py", "llm.py"]
    src = {f"trackrecord/{m}": (ROOT / "trackrecord" / m).read_text() for m in mods}
    esc = lambda o: json.dumps(o, separators=(",", ":")).replace("<", "\\u003c")
    inject = (f'<script type="application/json" id="tr-data">{esc(data)}</script>\n'
              f'<script type="application/json" id="tr-src">{esc(src)}</script>\n'
              f'<script type="application/json" id="tr-glue">{esc(PY_GLUE)}</script>\n'
              f'<script src="{PYODIDE}"></script>\n')
    page = page.replace("</title>", f'</title>\n<meta name="claude:search" content="{SEARCH}">', 1)
    page = page.replace("<!--DATA-->", inject, 1)
    out = ROOT / "web" / "dist" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    return out


if __name__ == "__main__":
    p = build()
    print(p, f"{p.stat().st_size / 1e6:.1f} MB")
