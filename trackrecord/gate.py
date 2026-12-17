"""The gate: read the model's answer back and compare it with code's facts.

Checks: the Flagged line lists exactly the flagged vessels; no other vessel code
appears; every number and clock time came from the facts (or the question); no
sentence asserts intent; and the answer says how much history was used.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

VESSEL = re.compile(r"\bV-\d{4}\b")
TIME = re.compile(r"\b\d{2}:\d{2}\b")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.]*\d)")
NEVER = re.compile(r"\b(sanction\w*|smuggl\w*|illegal\w*|illicit|evad\w*|evasion|shadow fleet|dark fleet|"
                   r"deliberate\w*|intentional\w*|criminal\w*|on purpose|disguis\w*)\b", re.I)
SPOOF = re.compile(r"\bspoof\w*\b", re.I)


@dataclass
class Violation:
    check: str
    detail: str


@dataclass
class Check:
    passed: bool
    violations: list


def _numbers(text: str) -> set[float]:
    text = VESSEL.sub(" ", TIME.sub(" ", text))
    return {float(n) for n in NUMBER.findall(text)}


def _sentences(text: str):
    return [s for s in re.split(r"(?<=[.;!?])\s+|\n", text) if s.strip()]


def check(answer: str, p: dict, question: str = "") -> Check:
    out = []
    want = [v["vessel"] for v in p["flagged"]]
    first = next((l for l in answer.splitlines() if l.strip()), "")
    if not first.lower().startswith("flagged:"):
        out.append(Violation("format", 'The first line must start "Flagged:" and list every flagged vessel code.'))
        listed = []
    else:
        listed = VESSEL.findall(first)
    for v in want:
        if v not in listed:
            out.append(Violation("vessel_missing", f"{v} was flagged by code but is missing from the Flagged line."))
    for v in sorted(set(VESSEL.findall(answer)) - set(want)):
        out.append(Violation("unknown_vessel", f"{v} was not flagged by code; remove it."))

    facts = json.dumps(p)
    allowed = _numbers(facts) | _numbers(question) | {2024.0}
    for n in sorted(_numbers(answer) - allowed):
        out.append(Violation("unsupported_number", f"{n:g} does not appear in the facts; copy numbers exactly."))
    times = set(TIME.findall(facts))
    for t in sorted(set(TIME.findall(answer)) - times):
        out.append(Violation("wrong_time", f"{t} is not a time in the facts."))

    for s in _sentences(answer):
        if NEVER.search(s):
            out.append(Violation("accusation", f'Describe behavior, not intent or wrongdoing: "{s.strip()[:90]}"'))
        elif SPOOF.search(s) and "consistent with" not in s.lower():
            out.append(Violation("accusation", f'Say a pattern is "consistent with" spoofing; don\'t assert it: "{s.strip()[:90]}"'))

    words = p["history"].split(" (")[0].lower()
    key = "no history" if words.startswith("no history") else words
    if p["flagged"] and key not in answer.lower():
        out.append(Violation("depth_unstated", f'Say how much history the comparison used: "{p["history"]}".'))
    return Check(not out, out)
