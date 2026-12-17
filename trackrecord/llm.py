"""LLM providers behind one small interface. `mock` needs no key and no network."""
from __future__ import annotations

import json
import os
from typing import Protocol


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str | None = None):
        import anthropic  # optional dependency

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    last: dict = {}

    def complete(self, system: str, user: str) -> str:
        # Streamed, so a long answer is not refused or cut short.
        with self.client.messages.stream(model=self.model, max_tokens=64000, system=system,
                                         messages=[{"role": "user", "content": user}]) as s:
            msg = s.get_final_message()
        u = getattr(msg, "usage", None)
        self.last = {"stop_reason": msg.stop_reason,
                     "input_tokens": getattr(u, "input_tokens", None), "output_tokens": getattr(u, "output_tokens", None)}
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


class MockLLM:
    """Deterministic stand-in. It reads the question with a regex and answers with code's own words,
    so it is always right and only tests the plumbing. Mistakes come from `pipeline.simulate`."""

    name = "mock"
    last: dict = {"stop_reason": "end_turn"}

    def complete(self, system: str, user: str) -> str:
        if "<facts>" in user:
            from .pipeline import render_facts
            s, e = user.find("<facts>"), user.find("</facts>")
            return render_facts(json.loads(user[s + 7:e]))
        from .pipeline import mock_parse
        return json.dumps(mock_parse(user.rsplit("Question:", 1)[-1]))


def get_llm(provider: str | None = None) -> LLM:
    provider = (provider or os.getenv("TRACKRECORD_PROVIDER", "mock")).lower()
    if provider == "anthropic":
        return AnthropicLLM()
    return MockLLM()
