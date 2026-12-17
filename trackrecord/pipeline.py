"""Question to answer: the model reads the question, code picks the flags, the model explains, code checks.

1. The model turns the question into {"vessel", "from", "to"}. Code checks the vessel exists and
   clamps the dates to the test window.
2. Code collects the flags for that vessel and period from the case file (cases.py).
3. The model explains them in a fixed format.
4. The gate (gate.py) checks the answer against code's facts; one repair; then code's own words.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

from . import gate, geo
from .llm import LLM, get_llm

MAX_FLAGS = 4      # per vessel in the packet; the rest are counted

PARSE_SYSTEM = """You turn a maritime analyst's question into a query. Reply with JSON only:
{"vessel": "V-0000" or null, "from": "YYYY-MM-DD", "to": "YYYY-MM-DD", "rule": one of
"impossible_track" (jumps, impossible speed), "dark_gap" (went quiet, stopped transmitting),
"identity_clash" (two places at once, changed identity), "pattern_break" (somewhere new) or null for any}
Use the vessel code exactly as written. Set "rule" only if the question asks about one kind of behavior. Today is the date given. "Last week" means the 7 days before today.
If no period is named, use the 7 days before today."""

EXPLAIN_SYSTEM = """You explain to a maritime analyst why vessels were flagged. Use only the facts in <facts>.
Format:
- First line: "Flagged:" then every flagged vessel code, separated by commas, or "Flagged: none".
- Then one line per flagged vessel, starting with its code and a colon: what it did, when, and the
  vessel's own normal behavior it was compared with. Most unusual first.
- Last line: say how much history the comparison used, in the words given in "history".
Rules: copy every number and time exactly as given; never compute a new one. Never add or drop a vessel.
Describe behavior, never intent: you may say a pattern is "consistent with" position spoofing or a
transponder being switched off, but never say a vessel is spoofing, evading sanctions, smuggling or
acting illegally. Never name a ship, owner or country."""

RAW_SYSTEM = """You are a maritime analyst. Below are AIS position reports for one vessel-day.
Decide whether the reports look faked or manipulated. Reply with JSON only:
{"suspicious": true or false, "why": "<one sentence>"}"""


def _day(m: int) -> date:
    return geo.at(m).date()


def _iso_to_min(s: str) -> int:
    return geo.minute(datetime.fromisoformat(s).replace(tzinfo=timezone.utc))


def mock_parse(q: str, today: date = date(2024, 12, 30)) -> dict:
    v = re.search(r"V-\d{4}", q)
    days = [int(d) for d in re.findall(r"Dec(?:ember)?\.? (\d{1,2})\b", q)]
    if days:
        frm, to = date(2024, 12, min(days)), date(2024, 12, max(days))
    elif "yesterday" in q.lower():
        frm = to = today - timedelta(1)
    elif "month" in q.lower() or "december" in q.lower():
        frm, to = date(2024, 12, 2), date(2024, 12, 29)
    else:
        frm, to = today - timedelta(7), today - timedelta(1)
    words = q.lower()
    rule = next((r for r, keys in MOCK_RULE_WORDS.items() if any(k in words for k in keys)), None)
    return {"vessel": v[0] if v else None, "from": frm.isoformat(), "to": to.isoformat(), "rule": rule}


MOCK_RULE_WORDS = {"dark_gap": ["quiet", "silent", "dark", "stopped transmitting"],
                   "impossible_track": ["jump", "impossible", "speed"],
                   "identity_clash": ["identity", "two places", "clone"],
                   "pattern_break": ["somewhere new", "never been", "loiter", "unusual place"]}


def parse_query(raw: str, cases: dict) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        q = json.loads(m[0]) if m else None
    except json.JSONDecodeError:
        return None
    if not q:
        return None
    w0, w1 = cases["window"]
    try:
        a, b = _iso_to_min(q["from"]), _iso_to_min(q["to"]) + 1440
    except (KeyError, TypeError, ValueError):
        a, b = w1 - 7 * 1440, w1
    a, b = max(min(a, b - 1440), w0), min(max(a + 1440, b), w1)
    vessel = q.get("vessel")
    if vessel and vessel not in cases["vessels"]:
        return {"vessel": vessel, "unknown": True}
    rule = q.get("rule") if q.get("rule") in RULE_NAMES else None
    return {"vessel": vessel, "from": a, "to": b, "rule": rule}


HISTORY_WORDS = {"none": "no history of their own (a generic profile for each type of ship)",
                 "1 week": "1 week of history", "1 month": "1 month of history",
                 "3 months": "3 months of history", "11 months": "11 months of history"}
RULE_NAMES = {"impossible_track": "impossible track", "dark_gap": "dark gap",
              "identity_clash": "identity clash", "pattern_break": "pattern break"}


def _episodes(events: list[dict]) -> list[dict]:
    """Merge repeats of the same rule within 2 hours into one episode; keep the strongest facts."""
    out = []
    for e in sorted(events, key=lambda e: e["t0"]):
        last = next((x for x in reversed(out) if x["rule"] == e["rule"] and x["kind"] == e["kind"]), None)
        if last and e["t0"] - last["t1"] <= 120:
            last["t1"] = max(last["t1"], e["t1"])
            last["repeats"] = last.get("repeats", 1) + 1
            continue
        out.append(dict(e))
    return out


def packet(query: dict, cases: dict) -> dict:
    a, b, v = query["from"], query["to"], query.get("vessel")
    rule = query.get("rule")
    ev = [e for e in cases["events"] if e["t1"] >= a and e["t0"] < b and (not v or e["vessel_id"] == v)
          and (not rule or e["rule"] == rule)]
    by = {}
    for e in ev:
        by.setdefault(e["vessel_id"], []).append(e)
    weight = {"identity_clash": 4, "impossible_track": 3, "pattern_break": 2, "dark_gap": 1}
    order = sorted(by, key=lambda k: (-max(weight[e["rule"]] for e in by[k]), -len(by[k]), k))
    vessels = []
    for k in order:
        flags = []
        for e in _episodes(by[k])[:MAX_FLAGS]:
            facts = {x: y for x, y in e["facts"].items() if x != "baseline"}
            flags.append({"rule": RULE_NAMES[e["rule"]], "what": e["kind"], "start": geo.fmt(e["t0"]),
                          "end": geo.fmt(e["t1"]), **facts, "compared_with": e["facts"].get("baseline", "")})
            if e.get("repeats", 1) > 1:
                flags[-1]["repeats"] = e["repeats"]
        info = cases["vessels"][k]
        vessels.append({"vessel": k, "type": info["type"], "length_m": info["length_m"], "flags": flags,
                        "more_flags": max(0, len(_episodes(by[k])) - MAX_FLAGS)})
    watched = [k for k in cases["vessels"]] if not v else [v]
    return {
        "today": "Dec 30 2024",
        "period": f"{_day(a).strftime('%b')} {_day(a).day} to {_day(b - 1).strftime('%b')} {_day(b - 1).day}",
        "history": HISTORY_WORDS[cases["depth"]],
        "only_rule": RULE_NAMES.get(rule) if rule else "any",
        "vessels_watched": len(watched),
        "flagged": vessels,
        "not_flagged": len(watched) - len(vessels),
    }


def _sentence(f: dict) -> str:
    r, s, e = f["rule"], f["start"], f["end"]
    if r == "impossible track":
        body = (f"{s}: moved {f['km']} km in {f['minutes']} minutes, an implied {f['implied_kn']} knots, above its "
                f"limit of {f['threshold_kn']} knots (own top speed {f['own_top_kn']} knots)")
    elif r == "dark gap":
        body = (f"{s} to {e}: silent for {f['hours']} hours while underway at {f['speed_before_kn']} knots; "
                f"its usual longest gap is {f['usual_longest_gap_min']} minutes, so the limit was {f['threshold_hours']} hours")
    elif f["what"] == "two places at once":
        body = f"{s} to {e}: two positions about {f['km_apart']} km apart, switching back and forth {f['flips']} times"
    elif r == "identity clash":
        usual = ", ".join(f"{u['length_m']} m type {u['type']}" for u in f["usual"])
        body = (f"{s} to {e}: broadcast {f['broadcast_length_m']} m type {f['broadcast_type']} in {f['reports']} "
                f"reports; it normally broadcasts {usual}")
    else:
        n = f["fleet_vessels_stopped_here"]
        others = "no other vessel in the fleet's history has stopped" if not n else (
            f"only {n} other vessel{'s' if n != 1 else ''} in the fleet's history {'have' if n != 1 else 'has'} stopped")
        body = f"{s} to {e}: stopped or loitered for {f['hours']} hours where it has never stopped before and where {others}"
    if f.get("repeats"):
        body += f", repeated {f['repeats']} times until {e}"
    return f"{body} ({r})"


def render_facts(p: dict) -> str:
    """Code's own answer: plain and always right. Also the fallback and the mock's explanation."""
    names = [v["vessel"] for v in p["flagged"]]
    lines = [f"Flagged: {', '.join(names) if names else 'none'}"]
    for v in p["flagged"]:
        more = f"; plus {v['more_flags']} more flags" if v["more_flags"] else ""
        lines.append(f"{v['vessel']} ({v['type']}): " + "; ".join(_sentence(f) for f in v["flags"]) + more + ".")
    n = p["not_flagged"]
    others = f"{n} other vessel{'s' if n != 1 else ''} raised no flags." if p["flagged"] else (
        f"{n} vessel{'s' if n != 1 else ''} watched, none flagged.")
    lines.append(f"{others} Compared with {p['history']}.")
    return "\n".join(lines)


SIMULATIONS = {
    "drop": "Leaves out the last flagged vessel",
    "invent": "Adds a vessel nobody flagged",
    "number": "Rounds a gap or speed to a number code never gave",
    "accuse": "Says a vessel is spoofing its position",
    "nodepth": "Doesn't say how much history the comparison used",
}


def simulate(kind: str, p: dict) -> str:
    text = render_facts(p)
    lines = text.split("\n")
    if kind == "drop" and p["flagged"]:
        gone = p["flagged"][-1]["vessel"]
        lines = [l for l in lines if not l.startswith(gone)]
        lines[0] = lines[0].replace(f", {gone}", "").replace(f"{gone}", "none" if len(p["flagged"]) == 1 else "")
    elif kind == "invent":
        lines[0] += ", V-9999"
        lines.insert(-1, "V-9999 (tanker): loitered offshore for several hours.")
    elif kind == "number":
        nums = re.findall(r"\d+\.\d", text)
        if nums:
            text = text.replace(nums[0], str(round(float(nums[0]) * 1.3, 1)), 1)
            return text
    elif kind == "accuse" and p["flagged"]:
        lines.insert(1, f"{p['flagged'][0]['vessel']} is spoofing its position to hide where it really was.")
    elif kind == "nodepth":
        lines[-1] = lines[-1].split(" Compared with")[0]
    return "\n".join(lines)


@dataclass
class Attempt:
    text: str
    violations: list


@dataclass
class Result:
    question: str
    query: dict | None
    packet: dict | None
    answer: str
    source: str  # model, repair, facts, or no_query
    attempts: list[Attempt] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"question": self.question, "query": self.query, "facts": self.packet, "answer": self.answer,
                "source": self.source,
                "attempts": [{"text": a.text, "violations": [vars(v) for v in a.violations]} for a in self.attempts]}


def flow(question: str, cases: dict, simulate_kind: str | None = None):
    """Generator: yields (system, user) for each model call; returns a Result."""
    raw = yield PARSE_SYSTEM, f"Today is 2024-12-30.\n\nQuestion: {question}"
    q = parse_query(raw, cases)
    if not q:
        return Result(question, None, None, "I couldn't tell which vessel or period you mean. Name a vessel "
                      "code like V-0147, or a date in December 2024.", "no_query")
    if q.get("unknown"):
        return Result(question, q, None, f"{q['vessel']} isn't among the vessels watched in this period.", "no_query")
    p = packet(q, cases)
    user = f"Question: {question}\n\n<facts>{json.dumps(p, ensure_ascii=False)}</facts>"
    first = simulate(simulate_kind, p) if simulate_kind else (yield EXPLAIN_SYSTEM, user)
    res = gate.check(first, p, question)
    attempts = [Attempt(first, res.violations)]
    if res.passed:
        return Result(question, q, p, first, "model", attempts)
    feedback = "\n".join(f"- {v.detail}" for v in res.violations)
    second = yield EXPLAIN_SYSTEM, f"{user}\n\nYour last answer was rejected:\n{feedback}\nAnswer again, fixing every point."
    res2 = gate.check(second, p, question)
    attempts.append(Attempt(second, res2.violations))
    if res2.passed:
        return Result(question, q, p, second, "repair", attempts)
    return Result(question, q, p, render_facts(p), "facts", attempts)


def drive(gen, complete):
    try:
        req = next(gen)
        while True:
            req = gen.send(complete(*req))
    except StopIteration as done:
        return done.value


def load_cases(path: str = "bench/cases-synth.json") -> dict:
    with open(path) as fh:
        return json.load(fh)


def run(question: str, cases: dict, llm: LLM | None = None, simulate_kind: str | None = None) -> Result:
    return drive(flow(question, cases, simulate_kind), (llm or get_llm()).complete)


async def run_async(question: str, cases: dict, complete, simulate_kind: str | None = None) -> Result:
    gen = flow(question, cases, simulate_kind)
    try:
        req = next(gen)
        while True:
            req = gen.send(await complete(*req))
    except StopIteration as done:
        return done.value
