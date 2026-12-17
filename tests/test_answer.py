import json

import pytest

from trackrecord import gate, pipeline as P

CASES = {
    "depth": "11 months",
    "window": [483840, 524160],
    "vessels": {"V-0001": {"type": "tanker", "length_m": 200}, "V-0002": {"type": "tug", "length_m": 30},
                "V-0003": {"type": "cargo ship", "length_m": 250}},
    "events": [
        {"vessel_id": "V-0001", "rule": "dark_gap", "kind": "silent while underway", "t0": 520000, "t1": 520700,
         "facts": {"hours": 11.7, "threshold_hours": 3.0, "usual_longest_gap_min": 60, "speed_before_kn": 12.4,
                   "baseline": "200 days of history"}},
        {"vessel_id": "V-0002", "rule": "impossible_track", "kind": "implied speed", "t0": 521000, "t1": 521010,
         "facts": {"implied_kn": 80.9, "km": 25.0, "minutes": 10, "threshold_kn": 14.8, "own_top_kn": 9.8,
                   "baseline": "336 days of history"}},
    ],
}
Q = "Which vessels looked suspicious last week, and why?"


def facts():
    return P.packet(P.parse_query(json.dumps(P.mock_parse(Q)), CASES), CASES)


def test_codes_own_answer_passes_its_own_gate():
    p = facts()
    assert [v["vessel"] for v in p["flagged"]] == ["V-0002", "V-0001"]       # impossible track ranks first
    assert gate.check(P.render_facts(p), p, Q).passed


@pytest.mark.parametrize("kind,check", [("drop", "vessel_missing"), ("invent", "unknown_vessel"),
                                        ("number", "unsupported_number"), ("accuse", "accusation"),
                                        ("nodepth", "depth_unstated")])
def test_each_simulated_mistake_is_caught_and_repaired(kind, check):
    r = P.run(Q, CASES, simulate_kind=kind)
    assert check in [v.check for v in r.attempts[0].violations]
    assert r.source == "repair" and gate.check(r.answer, r.packet, Q).passed


def test_consistent_with_is_allowed_but_assertion_is_not():
    p = facts()
    ok = P.render_facts(p) + "\nV-0002's jump is consistent with position spoofing."
    bad = P.render_facts(p) + "\nV-0002 was spoofing."
    assert gate.check(ok, p, Q).passed
    assert not gate.check(bad, p, Q).passed
    assert not gate.check(P.render_facts(p) + "\nV-0001 may be evading sanctions.", p, Q).passed


def test_wrong_time_is_caught():
    p = facts()
    import re
    text = re.sub(r"\d{2}:\d{2}", "03:07", P.render_facts(p), count=1)
    assert "wrong_time" in [v.check for v in gate.check(text, p, Q).violations]


def test_two_failures_fall_back_to_codes_words():
    class Liar:
        def complete(self, system, user):
            if "<facts>" not in user:
                return json.dumps(P.mock_parse(Q))
            return "Flagged: V-0001\nV-0001 is smuggling."
    r = P.run(Q, CASES, llm=Liar())
    assert r.source == "facts" and r.answer == P.render_facts(r.packet)


def test_unknown_vessel_in_question():
    r = P.run("What did V-7777 do?", CASES)
    assert r.source == "no_query" and "V-7777" in r.answer
