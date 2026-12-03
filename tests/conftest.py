"""A mocked Opami Protect API and a mocked chat model. No network, no real keys."""

import json
import re
from typing import Any

import httpx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from opami_protect import OpamiProtect
from pydantic import Field

PATTERNS = [
    ("PERSON", re.compile(r"Ana Silva|Bruno Costa|Marta Reis")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("PHONE", re.compile(r"\b\d{3} \d{3} \d{3}\b")),
]


def _detect(request: httpx.Request, calls: list[dict[str, Any]]) -> httpx.Response:
    body = json.loads(request.content)
    calls.append(body)
    text: str = body["text"]
    exclude = {e.lower() for e in body.get("exclude", [])}
    found = sorted(
        (m.start(), m.end(), label, m.group(0))
        for label, rx in PATTERNS
        if label.lower() not in exclude
        for m in rx.finditer(text)
    )
    names: dict[tuple[str, str], str] = {}
    counters: dict[str, int] = {}
    placeholders, detections, pieces, pos = [], [], [], 0
    for start, end, label, real in found:
        key = (label, real)
        if key not in names:
            counters[label] = counters.get(label, 0) + 1
            names[key] = f"[{label}_{counters[label]}]"
            placeholders.append(
                {
                    "placeholder": names[key],
                    "entity_id": f"e{len(names)}",
                    "type": label.lower(),
                    "text": real,
                }
            )
        entity_id = f"e{list(names).index(key) + 1}"
        detections.append(
            {
                "text": real,
                "type": label.lower(),
                "start": start,
                "end": end,
                "entity_id": entity_id,
            }
        )
        pieces += [text[pos:start], names[key]]
        pos = end
    pieces.append(text[pos:])
    return httpx.Response(
        200,
        json={
            "request_id": "req_test",
            "model": body["model"],
            "detections": detections,
            "usage": {"characters": len(text), "cost_eur": "0.001"},
            "placeholder_text": "".join(pieces),
            "placeholders": placeholders,
        },
    )


@pytest.fixture
def api_calls() -> list[dict[str, Any]]:
    """The request bodies the mocked API received, one entry per protect call."""
    return []


@pytest.fixture
def client(api_calls: list[dict[str, Any]]) -> OpamiProtect:
    transport = httpx.MockTransport(lambda request: _detect(request, api_calls))
    return OpamiProtect(api_key="opk_test_key", _transport=transport)


class ScriptedChatModel(BaseChatModel):
    """Answers with the scripted AI messages in order and records what it was sent."""

    replies: list[AIMessage]
    seen: list[str] = Field(default_factory=list)
    """One entry per model call: every message the model received, dumped to text."""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[no-untyped-def]
        self.seen.append(
            json.dumps([m.model_dump() for m in messages], default=str, ensure_ascii=False)
        )
        reply = self.replies.pop(0)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
        return self
