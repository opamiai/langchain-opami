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
    ("PERSON", re.compile(r"Ana Silva|Bruno Costa|Marta Reis|Ana\b|Bruno\b|Marta\b")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("PHONE", re.compile(r"\b\d{3} \d{3} \d{3}\b")),
]
# A first name alone has the label of the full name, as the real API does when the full
# name is already in the label table.
FIRST_NAMES = {"Ana": "Ana Silva", "Bruno": "Bruno Costa", "Marta": "Marta Reis"}


def _detect(request: httpx.Request, calls: list[dict[str, Any]]) -> httpx.Response:
    """The mocked /v1/detect: finds the PATTERNS and follows the label table rules.

    The table in the request (``labels``) is read, a known spelling keeps its label, a
    first name takes the label of its full name when that is in the table, and a new
    detail gets the next free ``[TYPE_n]``. The updated table is returned as ``labels``.
    """
    body = json.loads(request.content)
    calls.append(body)
    text: str = body["text"]
    exclude = {e.lower() for e in body.get("exclude", [])}
    entries: list[dict[str, str]] = [dict(e) for e in body.get("labels", {}).get("entries", [])]
    label_of: dict[str, str] = {}
    for e in entries:
        label_of.setdefault(e["text"], e["placeholder"])
    found = sorted(
        (m.start(), m.end(), label, m.group(0))
        for label, rx in PATTERNS
        if label.lower() not in exclude
        for m in rx.finditer(text)
    )
    placeholders: list[dict[str, str]] = []
    detections, pieces, pos = [], [], 0
    for start, end, label, real in found:
        if real not in label_of:
            full = FIRST_NAMES.get(real)
            if full in label_of:
                label_of[real] = label_of[full]
            else:
                numbers = [
                    int(m.group(1))
                    for e in entries
                    if (m := re.fullmatch(rf"\[{label}_(\d+)\]", e["placeholder"]))
                ]
                label_of[real] = f"[{label}_{max(numbers, default=0) + 1}]"
            entries.append({"placeholder": label_of[real], "text": real, "type": label.lower()})
        name = label_of[real]
        if name not in [p["placeholder"] for p in placeholders]:
            placeholders.append(
                {"placeholder": name, "entity_id": name, "type": label.lower(), "text": real}
            )
        detections.append(
            {"text": real, "type": label.lower(), "start": start, "end": end, "entity_id": name}
        )
        pieces += [text[pos:start], name]
        pos = end
    pieces.append(text[pos:])
    data: dict[str, Any] = {
        "request_id": "req_test",
        "model": body["model"],
        "detections": detections,
        "usage": {"characters": len(text), "cost_eur": "0.001"},
        "placeholder_text": "".join(pieces),
        "placeholders": placeholders,
    }
    if "labels" in body:
        data["labels"] = {"language": "en", "entries": entries}
    return httpx.Response(200, json=data)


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
