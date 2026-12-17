"""The browser demo runs web/trackrecord.js. This checks it agrees with the Python it was ported from."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from trackrecord import gate, pipeline

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node not installed")

CASES = {
    "depth": "11 months", "window": [483840, 524160],
    "vessels": {"V-0001": {"type": "tanker", "length_m": 200}, "V-0002": {"type": "tug", "length_m": 30},
                "V-0003": {"type": "cargo ship", "length_m": 250}},
    "events": [
        {"vessel_id": "V-0001", "rule": "dark_gap", "kind": "silent while underway", "t0": 520000, "t1": 520700,
         "facts": {"hours": 11.7, "threshold_hours": 3.0, "usual_longest_gap_min": 60, "speed_before_kn": 12.4,
                   "baseline": "200 days of history"}},
        {"vessel_id": "V-0002", "rule": "impossible_track", "kind": "implied speed", "t0": 521000, "t1": 521010,
         "facts": {"implied_kn": 80.9, "km": 25.0, "minutes": 10, "threshold_kn": 14.8, "own_top_kn": 9.8,
                   "baseline": "336 days of history"}},
        {"vessel_id": "V-0002", "rule": "impossible_track", "kind": "implied speed", "t0": 521060, "t1": 521070,
         "facts": {"implied_kn": 70.1, "km": 21.0, "minutes": 10, "threshold_kn": 14.8, "own_top_kn": 9.8,
                   "baseline": "336 days of history"}},
        {"vessel_id": "V-0003", "rule": "identity_clash", "kind": "unfamiliar identity", "t0": 500000, "t1": 501000,
         "facts": {"broadcast_length_m": 149, "broadcast_type": 70, "usual": [{"length_m": 250, "type": 70}],
                   "reports": 88, "baseline": "120 days of history"}},
        {"vessel_id": "V-0003", "rule": "pattern_break", "kind": "stopped somewhere new", "t0": 515000, "t1": 515400,
         "facts": {"hours": 6.8, "lat": 28.9, "lon": -94.3, "own_stop_squares": 40, "fleet_vessels_stopped_here": 0,
                   "baseline": "120 days of history"}},
    ],
}
QUESTIONS = ["Which vessels looked suspicious last week, and why?", "Anything odd on Dec 28?",
             "Why was V-0003 flagged in December?", "Which vessels went quiet between Dec 9 and Dec 15?",
             "What did V-7777 do?", "Any identity problems yesterday?"]
KINDS = [None, "drop", "invent", "number", "accuse", "nodepth"]


def js(payload: dict) -> list:
    setup = {k: getattr(pipeline, k) for k in ("PARSE_SYSTEM", "EXPLAIN_SYSTEM", "HISTORY_WORDS", "RULE_NAMES",
                                               "MOCK_RULE_WORDS")}
    script = f"""
      require({json.dumps(str(ROOT / 'web' / 'trackrecord.js'))});
      TR.setup({json.dumps(setup)});
      const P = {json.dumps(payload)};
      (async () => {{
        const out = [];
        for (const [q, k] of P.runs) out.push(await TR.ask(q, P.cases, async () => null, k));
        for (const [text, p, q] of P.checks) out.push(TR.check(text, p, q));
        console.log(JSON.stringify(out));
      }})();
    """
    r = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_flow_and_gate_agree_with_python():
    runs = [[q, k] for q in QUESTIONS for k in KINDS]
    checks = []
    p = pipeline.packet(pipeline.parse_query(json.dumps(pipeline.mock_parse(QUESTIONS[2])), CASES), CASES)
    base = pipeline.render_facts(p)
    for text in [base, base + "\nV-0003 is spoofing.", base + "\nIt is consistent with spoofing.",
                 base.replace("Flagged:", "Flags:"), base + " V-0042 too.", base + " It was 13.5 km away.",
                 base.replace("Compared with", "Based on"), base + " Seen at 03:07.", base + " Smuggling likely."]:
        checks.append([text, p, QUESTIONS[2]])
    out = js({"cases": CASES, "runs": runs, "checks": checks})
    for (q, k), j in zip(runs, out[:len(runs)]):
        py = pipeline.run(q, CASES, simulate_kind=k).to_dict()
        assert j["source"] == py["source"], (q, k)
        assert j["query"] == py["query"], (q, k)
        if py["facts"]:
            assert [v["vessel"] for v in j["facts"]["flagged"]] == [v["vessel"] for v in py["facts"]["flagged"]]
            assert j["facts"]["period"] == py["facts"]["period"]
            assert [len(v["flags"]) for v in j["facts"]["flagged"]] == [len(v["flags"]) for v in py["facts"]["flagged"]]
        assert [[v["check"] for v in a["violations"]] for a in j["attempts"]] == \
               [[v["check"] for v in a["violations"]] for a in py["attempts"]], (q, k)
    assert {"model", "repair", "no_query"} <= {j["source"] for j in out[:len(runs)]}   # the runs exercise every path
    assert not all(j["passed"] for j in out[len(runs):]) and any(j["passed"] for j in out[len(runs):])
    for (text, pk, q), j in zip(checks, out[len(runs):]):
        py = gate.check(text, pk, q)
        assert j["passed"] == py.passed, text[-60:]
        assert sorted(v["check"] for v in j["violations"]) == sorted(v.check for v in py.violations), text[-60:]
