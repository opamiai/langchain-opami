import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import ScriptedChatModel
from langchain.agents import create_agent
from langchain.agents.middleware.types import ModelResponse
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, ChatMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from opami_protect import Placeholder
from pydantic import BaseModel, field_validator

from langchain_opami import OpamiProtectError, OpamiProtectMiddleware
from langchain_opami.middleware import (
    BATCH_SEPARATOR,
    MAX_CHARS,
    REFUSED_OPTION_REASONS,
    REFUSED_OPTIONS,
    _badge_type,
    _conflicting_reuses,
    _replace_all,
    _restore_structured,
)

TICKET = "Ana Silva wrote from ana.silva@lusomar.example about invoice 2041."
REAL = ["Ana Silva", "ana.silva@lusomar.example", "Bruno Costa", "Marta Reis"]


def ask(agent: Any, text: str, thread: str = "t") -> dict[str, Any]:
    return agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        {"configurable": {"thread_id": thread}},
    )


def test_model_gets_only_badged_text_and_answer_has_real_details(client, api_calls):
    model = ScriptedChatModel(
        replies=[AIMessage(content="Dear [PERSON_1], we will write to [EMAIL_1].")]
    )
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])

    result = ask(agent, TICKET)

    assert len(model.seen) == 1
    assert "[PERSON_1]" in model.seen[0] and "[EMAIL_1]" in model.seen[0]
    assert not any(real in model.seen[0] for real in REAL)
    assert result["messages"][-1].content == (
        "Dear Ana Silva, we will write to ana.silva@lusomar.example."
    )
    assert len(api_calls) == 1
    assert api_calls[0]["output"] == "placeholders"
    assert "opami_placeholders" not in result


def test_tool_loop_badges_tool_results_and_hides_restored_ai_messages(client, api_calls):
    received: list[str] = []

    @tool
    def lookup(email: str) -> str:
        """Look up a customer by email."""
        received.append(email)
        return "Customer record: Bruno Costa is the account owner."

    model = ScriptedChatModel(
        replies=[
            AIMessage(
                content="",
                tool_calls=[{"name": "lookup", "args": {"email": "[EMAIL_1]"}, "id": "c1"}],
            ),
            AIMessage(content="[PERSON_1] asked; the owner is [PERSON_2]."),
        ]
    )
    agent = create_agent(model, tools=[lookup], middleware=[OpamiProtectMiddleware(client)])

    result = ask(agent, TICKET)

    # The tool runs with the real email, because the response was restored.
    assert received == ["ana.silva@lusomar.example"]
    # The model never sees a real detail, not even in its own earlier tool call.
    assert len(model.seen) == 2
    for sent in model.seen:
        assert not any(real in sent for real in REAL)
    # The second call protects the whole conversation again, the AI tool call included.
    assert "[EMAIL_1]" in model.seen[1] and "[PERSON_2]" in model.seen[1]
    assert "ana.silva@lusomar.example" in api_calls[1]["text"]
    assert result["messages"][-1].content == "Ana Silva asked; the owner is Bruno Costa."
    assert len(api_calls) == 2  # one protect call per model call
    # The agent state keeps the real text.
    assert result["messages"][0].content == TICKET


def test_text_blocks_of_one_message_are_protected_together(client, api_calls):
    model = ScriptedChatModel(replies=[AIMessage(content="ok [EMAIL_1]")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Ana Silva here"},
            {"type": "text", "text": "Mail ana.silva@lusomar.example"},
        ]
    )

    result = agent.invoke({"messages": [message]})

    assert len(api_calls) == 1
    assert not any(real in model.seen[0] for real in REAL)
    assert result["messages"][-1].content == "ok ana.silva@lusomar.example"


def test_options_are_passed_to_protect(client, api_calls):
    model = ScriptedChatModel(replies=[AIMessage(content="Hi [PERSON_1], mail [EMAIL_1]?")])
    middleware = OpamiProtectMiddleware(client, exclude=["email"])
    agent = create_agent(model, middleware=[middleware])

    result = ask(agent, TICKET)

    assert api_calls[0]["exclude"] == ["email"]
    assert "ana.silva@lusomar.example" in model.seen[0]  # excluded: sent as written
    assert "Ana Silva" not in model.seen[0]
    # [EMAIL_1] is not in this run's map, so it stays as written.
    assert result["messages"][-1].content == "Hi Ana Silva, mail [EMAIL_1]?"


def test_placeholder_map_does_not_leak_into_a_second_run(client):
    model = ScriptedChatModel(
        replies=[
            AIMessage(content="Dear [PERSON_1] at [EMAIL_1]."),
            AIMessage(content="Hello [PERSON_1] and [EMAIL_1]."),
        ]
    )
    middleware = OpamiProtectMiddleware(client)
    saver = InMemorySaver()
    agent = create_agent(model, middleware=[middleware], checkpointer=saver)

    first = ask(agent, TICKET, thread="one")
    second = ask(agent, "Marta Reis wants a call back.", thread="two")

    assert first["messages"][-1].content == "Dear Ana Silva at ana.silva@lusomar.example."
    # Run two's [PERSON_1] is Marta; [EMAIL_1] is unknown to run two and stays as written.
    assert second["messages"][-1].content == "Hello Marta Reis and [EMAIL_1]."
    assert "ana.silva" not in model.seen[1] and "Ana Silva" not in model.seen[1]
    # No map is kept in the checkpoint (history included) or on the middleware.
    for thread in ("one", "two"):
        for snapshot in agent.get_state_history({"configurable": {"thread_id": thread}}):
            assert not any("opami" in key for key in snapshot.values)
    assert "Ana Silva" not in repr(vars(middleware))
    assert "ana.silva" not in repr(vars(middleware))


def test_refuses_to_send_when_message_boundaries_are_lost():
    class Client:
        def protect(self, text: str, **options: Any) -> Any:
            return SimpleNamespace(text=text.replace(BATCH_SEPARATOR, " "), placeholders=[])

    model = ScriptedChatModel(replies=[AIMessage(content="never reached")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(Client())])  # type: ignore[arg-type]
    message = HumanMessage(
        content=[{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    )

    with pytest.raises(OpamiProtectError):
        agent.invoke({"messages": [message]})
    assert model.seen == []


def test_text_plain_block_reaches_the_model_badged(client):
    model = ScriptedChatModel(replies=[AIMessage(content="Noted, [PERSON_1].")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Please read this."},
            {"type": "text-plain", "text": TICKET, "mime_type": "text/plain"},
        ]
    )

    result = agent.invoke({"messages": [message]}, {"configurable": {"thread_id": "tp"}})

    assert "[PERSON_1]" in model.seen[0] and "[EMAIL_1]" in model.seen[0]
    assert not any(real in model.seen[0] for real in REAL)
    assert result["messages"][-1].content == "Noted, Ana Silva."


@pytest.mark.parametrize("where", ["top", "extras", "metadata"])
def test_text_plain_title_and_context_reach_the_model_badged(client, where):
    model = ScriptedChatModel(replies=[AIMessage(content="Noted.")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
    block: dict[str, Any] = {"type": "text-plain", "text": TICKET, "mime_type": "text/plain"}
    fields = {"title": "Ana Silva report.txt", "context": "Email from ana.silva@lusomar.example"}
    if where == "top":
        block.update(fields)
    else:
        block[where] = fields
    message = HumanMessage(content=[block])

    agent.invoke({"messages": [message]}, {"configurable": {"thread_id": "tc" + where}})

    assert len(model.seen) == 1
    assert not any(real in model.seen[0] for real in REAL)
    assert "[PERSON_1]" in model.seen[0]


@pytest.mark.parametrize(
    "block",
    [
        {"type": "file", "base64": "QW5hIFNpbHZh", "mime_type": "text/plain"},
        {"type": "document", "source": {"type": "text", "data": TICKET}},
        {"type": "non_standard", "value": {"text": TICKET}},
    ],
)
def test_unknown_block_raises_before_the_model_call(client, block):
    model = ScriptedChatModel(replies=[AIMessage(content="never sent")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
    message = HumanMessage(content=[{"type": "text", "text": "hi"}, block])

    with pytest.raises(OpamiProtectError):
        agent.invoke({"messages": [message]}, {"configurable": {"thread_id": "ub"}})

    assert model.seen == []


def test_unknown_block_passes_when_explicitly_allowed(client):
    model = ScriptedChatModel(replies=[AIMessage(content="ok")])
    agent = create_agent(
        model, middleware=[OpamiProtectMiddleware(client, allow_unprotected_blocks=True)]
    )
    block = {"type": "file", "base64": "QQ==", "mime_type": "text/plain"}
    message = HumanMessage(content=[{"type": "text", "text": TICKET}, block])

    agent.invoke({"messages": [message]}, {"configurable": {"thread_id": "ap"}})

    assert len(model.seen) == 1


def test_multi_paragraph_message_is_protected(client, api_calls):
    model = ScriptedChatModel(replies=[AIMessage(content="Dear [PERSON_1] and [PERSON_2].")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Hello,\n\nAna Silva here.\n\n\nThanks,\n\nBruno Costa"},
            {"type": "text", "text": "Second block.\n\nMarta Reis"},
        ]
    )

    result = agent.invoke({"messages": [message]}, {"configurable": {"thread_id": "mp"}})

    assert len(api_calls) == 1
    assert not any(real in model.seen[0] for real in REAL)
    assert "Ana Silva" in result["messages"][-1].content


def test_same_thread_follow_up_sends_only_badged_text(client, api_calls):
    model = ScriptedChatModel(
        replies=[
            AIMessage(content="Dear [PERSON_1], we will write to [EMAIL_1]."),
            AIMessage(content="[PERSON_1] is now with [PERSON_2]."),
        ]
    )
    agent = create_agent(
        model, middleware=[OpamiProtectMiddleware(client)], checkpointer=InMemorySaver()
    )

    ask(agent, TICKET, thread="same")
    second = ask(agent, "Bruno Costa takes over from Ana Silva.", thread="same")

    # The second model call holds the first question, the restored first answer and
    # the follow-up, all badged in one protect call with one numbering.
    assert len(model.seen) == 2 and len(api_calls) == 2
    assert not any(real in model.seen[1] for real in REAL)
    assert "Dear [PERSON_1], we will write to [EMAIL_1]." in model.seen[1]
    assert "[PERSON_2] takes over from [PERSON_1]." in model.seen[1]
    assert "_r2" not in model.seen[1]
    assert second["messages"][-1].content == "Ana Silva is now with Bruno Costa."
    # The checkpointed state keeps the real text.
    stored = [m.content for m in second["messages"]]
    assert stored == [
        TICKET,
        "Dear Ana Silva, we will write to ana.silva@lusomar.example.",
        "Bruno Costa takes over from Ana Silva.",
        "Ana Silva is now with Bruno Costa.",
    ]


def test_long_conversation_is_protected_in_batches(client, api_calls):
    filler = "x" * 12_000
    messages = [
        HumanMessage(content=f"Ana Silva {filler}"),
        HumanMessage(content=f"Bruno Costa {filler}"),
        HumanMessage(content=f"Marta Reis {filler} Ana Silva"),
    ]
    model = ScriptedChatModel(
        replies=[AIMessage(content="[PERSON_1], [PERSON_1_r2], [PERSON_1_r3].")]
    )
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])

    result = agent.invoke({"messages": messages})

    assert len(api_calls) == 3
    assert all(len(call["text"]) <= MAX_CHARS for call in api_calls)
    sent = model.seen[0]
    assert not any(real in sent for real in REAL)
    # Each batch numbers from 1; clashes are renamed, so each name means one person.
    assert "[PERSON_1] xxx" in sent
    assert "[PERSON_1_r2] xxx" in sent
    assert "[PERSON_1_r3] xxx" in sent
    # Ana in batch 3 reuses her badge from batch 1; Marta is renamed.
    assert json.loads(sent)[2]["content"].endswith("[PERSON_1]")
    assert "[PERSON_2]" not in sent
    assert json.loads(sent)[2]["content"].startswith("[PERSON_1_r3] ")
    assert result["messages"][-1].content == "Ana Silva, Bruno Costa, Marta Reis."


def test_same_detail_keeps_its_badge_across_batches(client, api_calls):
    filler = "x" * 12_000
    messages = [
        HumanMessage(content=f"Ana Silva {filler}"),
        HumanMessage(content=f"Bruno Costa {'x' * 6_000} Ana Silva {'x' * 6_000}"),
    ]
    reply = "[PERSON_1] and [PERSON_1_r2]."
    for run in ("invoke", "ainvoke"):
        model = ScriptedChatModel(replies=[AIMessage(content=reply)])
        agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
        if run == "invoke":
            result = agent.invoke({"messages": messages})
        else:
            result = asyncio.run(agent.ainvoke({"messages": messages}))
        sent = json.loads(model.seen[0])
        assert not any(real in model.seen[0] for real in REAL)
        assert sent[0]["content"].startswith("[PERSON_1] ")
        assert sent[1]["content"].startswith("[PERSON_1_r2] ")
        assert "[PERSON_1] xxx" in sent[1]["content"]
        assert "[PERSON_2]" not in model.seen[0]
        assert result["messages"][-1].content == "Ana Silva and Bruno Costa."
    assert len(api_calls) == 4


def _ph(name: str, text: str) -> Placeholder:
    return Placeholder(placeholder=name, entity_id="e", type=_badge_type(name).lower(), text=text)


def _entries(**kw: str) -> list[dict[str, str]]:
    return [
        {"placeholder": k, "entity_id": "e", "type": "person", "text": v} for k, v in kw.items()
    ]


def _pairs(merged: list[dict[str, str]]) -> dict[str, str]:
    return {e["placeholder"]: e["text"] for e in merged}


def test_merge_reuses_badge_for_same_detail():  # U1
    existing = _entries(**{"[PERSON_1]": "Ana Silva"})
    merged, renames = OpamiProtectMiddleware._merge(
        existing, [_ph("[PERSON_1]", "Bruno Costa"), _ph("[PERSON_2]", "Ana Silva")]
    )
    assert renames == {"[PERSON_1]": "[PERSON_1_r2]", "[PERSON_2]": "[PERSON_1]"}
    assert _pairs(merged) == {"[PERSON_1]": "Ana Silva", "[PERSON_1_r2]": "Bruno Costa"}
    assert _replace_all("[PERSON_1] met [PERSON_2]", renames) == "[PERSON_1_r2] met [PERSON_1]"


def test_merge_reuse_without_clash():  # U2
    existing = _entries(**{"[PERSON_1]": "Ana Silva", "[PERSON_2]": "Bruno Costa"})
    merged, renames = OpamiProtectMiddleware._merge(existing, [_ph("[PERSON_1]", "Bruno Costa")])
    assert renames == {"[PERSON_1]": "[PERSON_2]"}
    assert merged == existing


def test_merge_does_not_reuse_across_types():  # U3
    existing = _entries(**{"[ORGANIZATION_1]": "Lusomar"})
    merged, renames = OpamiProtectMiddleware._merge(existing, [_ph("[LOCATION_1]", "Lusomar")])
    assert renames == {}
    assert _pairs(merged) == {"[ORGANIZATION_1]": "Lusomar", "[LOCATION_1]": "Lusomar"}


def test_merge_reuses_badge_with_r_suffix():  # U4
    existing = _entries(**{"[PERSON_1]": "Ana Silva", "[PERSON_1_r2]": "Bruno Costa"})
    merged, renames = OpamiProtectMiddleware._merge(existing, [_ph("[PERSON_3]", "Bruno Costa")])
    assert renames == {"[PERSON_3]": "[PERSON_1_r2]"}
    assert merged == existing


def test_merge_reuses_the_earliest_entry():  # U5
    existing = _entries(**{"[PERSON_1]": "Ana Silva", "[PERSON_1_r2]": "Ana Silva"})
    merged, renames = OpamiProtectMiddleware._merge(existing, [_ph("[PERSON_4]", "Ana Silva")])
    assert renames == {"[PERSON_4]": "[PERSON_1]"}
    assert merged == existing


def test_merge_first_entry_per_name_wins():
    existing = _entries(**{"[PERSON_1]": "Ana Silva"})
    new = [_ph("[PERSON_1]", "Bruno Costa"), _ph("[PERSON_1]", "Marta Reis")]
    merged, renames = OpamiProtectMiddleware._merge(existing, new)
    assert renames == {"[PERSON_1]": "[PERSON_1_r2]"}
    assert _pairs(merged) == {"[PERSON_1]": "Ana Silva", "[PERSON_1_r2]": "Bruno Costa"}


def test_badge_type():  # U6
    assert _badge_type("[PERSON_1]") == "PERSON"
    assert _badge_type("[PERSON_1_r2]") == "PERSON"
    assert _badge_type("[CREDIT_CARD_1]") == "CREDIT_CARD"
    assert _badge_type("PERSON_1") == "PERSON"
    assert _badge_type("[EMAIL]") == "EMAIL"


def test_conflicting_reuses_guard():  # U7
    first = {"[PERSON_1]": "Ana", "[PERSON_2]": "Bruno"}
    assert _conflicting_reuses(first, {"[PERSON_2]": "[PERSON_1]"}, ["[PERSON_2]"]) == {
        "[PERSON_2]"
    }
    swap = {"[PERSON_1]": "[PERSON_1_r2]", "[PERSON_2]": "[PERSON_1]"}
    assert _conflicting_reuses(first, swap, ["[PERSON_2]"]) == set()


def test_batches_fill_up_to_the_limit(client, api_calls):
    messages = [HumanMessage(content=f"Ana Silva {'y' * 4_000}") for _ in range(10)]
    model = ScriptedChatModel(replies=[AIMessage(content="ok [PERSON_1]")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])

    result = agent.invoke({"messages": messages})

    assert 2 <= len(api_calls) <= 3
    assert all(len(call["text"]) <= MAX_CHARS for call in api_calls)
    assert "_r2" not in model.seen[0]  # the same person keeps one name across batches
    assert result["messages"][-1].content == "ok Ana Silva"


def _long_tool_conversation() -> tuple[list[Any], str]:
    """A tool message of 45,000 characters: three paragraphs, one name each."""

    def paragraph(name: str, size: int) -> str:
        head = f"{name} "
        words = ("lorem " * size)[: size - len(head)].rstrip()
        return (head + words).ljust(size, "x")

    text = "\n\n".join(
        [
            paragraph("Ana Silva", 14_998),
            paragraph("Bruno Costa", 14_998),
            paragraph("Marta Reis", 15_000),
        ]
    )
    assert len(text) == 45_000 + 0 and text.count("\n\n") == 2
    messages = [
        HumanMessage(content="Read the file."),
        AIMessage(content="", tool_calls=[{"name": "read", "args": {}, "id": "c1"}]),
        ToolMessage(content=text, tool_call_id="c1"),
    ]
    return messages, text


def _check_long_tool_result(model, api_calls, result) -> None:
    assert len(model.seen) == 1
    assert len(api_calls) == 3
    for call in api_calls:
        sent_text = call["text"]
        assert len(sent_text) <= MAX_CHARS
        assert "\n\n" not in sent_text
        assert sent_text == sent_text.strip()
    sent = model.seen[0]
    assert not any(real in sent for real in REAL)
    assert sent.count("\\n\\n") == 2  # the dump escapes newlines; both split points kept
    for name in ("[PERSON_1]", "[PERSON_1_r2]", "[PERSON_1_r3]"):
        assert name in sent
    assert result["messages"][-1].content == "Ana Silva, Bruno Costa, Marta Reis."


def test_single_long_text_is_split_protected_and_rejoined(client, api_calls):
    messages, _text = _long_tool_conversation()
    model = ScriptedChatModel(
        replies=[AIMessage(content="[PERSON_1], [PERSON_1_r2], [PERSON_1_r3].")]
    )
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])

    result = agent.invoke({"messages": messages})

    _check_long_tool_result(model, api_calls, result)


def test_single_long_text_through_ainvoke(client, api_calls):
    messages, _text = _long_tool_conversation()
    model = ScriptedChatModel(
        replies=[AIMessage(content="[PERSON_1], [PERSON_1_r2], [PERSON_1_r3].")]
    )
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])

    result = asyncio.run(agent.ainvoke({"messages": messages}))

    _check_long_tool_result(model, api_calls, result)


def test_error_on_a_later_piece_sends_nothing_to_the_model(client, api_calls):
    class Boom(Exception):
        pass

    class FailsSecond:
        def protect(self, text: str, **options: Any) -> Any:
            if len(api_calls) == 1:
                api_calls.append({"text": text})
                raise Boom("second call failed")
            return client.protect(text, **options)

    messages, _text = _long_tool_conversation()
    model = ScriptedChatModel(replies=[AIMessage(content="never sent")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(FailsSecond())])  # type: ignore[arg-type]

    with pytest.raises(Boom):
        agent.invoke({"messages": messages})

    assert model.seen == []
    assert len(api_calls) == 2  # the first batch was already sent


def test_unsplittable_run_raises_fixed_message_before_any_call(client, api_calls):
    model = ScriptedChatModel(replies=[AIMessage(content="never sent")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
    text = "Ana Silva " + "z" * 20_001

    with pytest.raises(OpamiProtectError) as err:
        agent.invoke({"messages": [HumanMessage(content=text)]})

    assert str(err.value) == (
        "A message text has more than 20,000 characters with no whitespace, so it cannot be "
        "split for Opami Protect. Refusing to send it to the model."
    )
    assert "Ana Silva" not in str(err.value)
    assert model.seen == []
    assert api_calls == []


def test_async_invoke_protects_and_restores(client, api_calls):
    model = ScriptedChatModel(replies=[AIMessage(content="Dear [PERSON_1].")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])

    result = asyncio.run(agent.ainvoke({"messages": [HumanMessage(content=TICKET)]}))

    assert not any(real in model.seen[0] for real in REAL)
    assert result["messages"][-1].content == "Dear Ana Silva."


def test_chat_message_with_user_role_is_protected(client):
    model = ScriptedChatModel(replies=[AIMessage(content="ok")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])

    agent.invoke({"messages": [ChatMessage(role="user", content=TICKET)]})

    assert not any(real in model.seen[0] for real in REAL)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("output", "replace"),
        ("output", "placeholders"),
        ("seed", "x"),
        ("locale", "pt"),
        ("idempotency_key", "k1"),
        ("text", "x"),
    ],
)
def test_refused_options_raise_before_any_call(client, api_calls, name, value):
    with pytest.raises(ValueError) as err:
        OpamiProtectMiddleware(client, **{name: value})

    message = str(err.value)
    assert name in message
    assert REFUSED_OPTION_REASONS[name] in message
    assert value not in message.replace(name, "").replace(REFUSED_OPTION_REASONS[name], "")
    assert len(api_calls) == 0


# The JS twin's list (langchain-opami-js/src/index.js), in camelCase.
PINNED_JS_REFUSED = ["output", "seed", "locale", "idempotencyKey", "text"]


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def test_refused_options_match_pinned_js_list():
    assert set(REFUSED_OPTIONS) == {_snake(n) for n in PINNED_JS_REFUSED}


def test_refused_options_match_js_twin_source():
    root = os.environ.get("LANGCHAIN_OPAMI_JS") or str(
        Path(__file__).resolve().parents[2] / "langchain-opami-js"
    )
    source = Path(root) / "src" / "index.js"
    if not source.is_file():
        pytest.skip(f"no langchain-opami-js checkout at {root}")
    found = re.search(r"const REFUSED_OPTIONS = \[([^\]]*)\]", source.read_text())
    assert found, "REFUSED_OPTIONS not found in src/index.js"
    names = re.findall(r"[\"']([^\"']+)[\"']", found.group(1))
    assert set(REFUSED_OPTIONS) == {_snake(n) for n in names}


# Typed structured output.


@dataclass
class Address:
    city: str


class PModel(BaseModel):
    name: str
    email: str


@dataclass
class DModel:
    name: str
    email: str


@dataclass(frozen=True)
class Frozen:
    name: str
    note: str = field(init=False, default="")


@dataclass
class Outer:
    name: str
    inner: Address


class Strict(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def no_spaces(cls, v: str) -> str:
        if " " in v:
            raise ValueError("no spaces")
        return v


class Nested(BaseModel):
    name: str
    inner: PModel


def _structured_reply(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "c1"}])


@pytest.mark.parametrize("schema", [PModel, DModel])
def test_typed_structured_response_is_restored(client, schema):
    model = ScriptedChatModel(
        replies=[_structured_reply(schema.__name__, {"name": "[PERSON_1]", "email": "[EMAIL_1]"})]
    )
    agent = create_agent(
        model, response_format=ToolStrategy(schema), middleware=[OpamiProtectMiddleware(client)]
    )

    result = ask(agent, TICKET)

    structured = result["structured_response"]
    assert type(structured) is schema
    assert structured.name == "Ana Silva"
    assert structured.email == "ana.silva@lusomar.example"
    args = next(m for m in result["messages"] if getattr(m, "tool_calls", None)).tool_calls[0][
        "args"
    ]
    assert args == {"name": "Ana Silva", "email": "ana.silva@lusomar.example"}
    assert "[PERSON_" not in repr(structured) and "[EMAIL_" not in repr(structured)
    assert "[PERSON_" not in repr(args) and "[EMAIL_" not in repr(args)
    assert not any(real in model.seen[0] for real in REAL)


def test_frozen_dataclass_with_init_false_field_is_restored():
    placeholders = [
        {"placeholder": "[PERSON_1]", "entity_id": "e1", "type": "person", "text": "Ana Silva"}
    ]
    obj = Frozen(name="[PERSON_1]")
    object.__setattr__(obj, "note", "hi [PERSON_1]")

    out = OpamiProtectMiddleware._restored(
        ModelResponse(result=[AIMessage(content="x")], structured_response=obj), placeholders
    ).structured_response

    assert type(out) is Frozen
    assert out.name == "Ana Silva"
    assert out.note == "hi Ana Silva"
    direct = _restore_structured(obj, lambda t: t.replace("[PERSON_1]", "Ana Silva"))
    assert direct.note == "hi Ana Silva"


def test_rejecting_validator_leaves_structured_response_badged(client):
    model = ScriptedChatModel(replies=[_structured_reply("Strict", {"name": "[PERSON_1]"})])
    agent = create_agent(
        model, response_format=ToolStrategy(Strict), middleware=[OpamiProtectMiddleware(client)]
    )

    result = ask(agent, TICKET)

    assert type(result["structured_response"]) is Strict
    assert result["structured_response"].name == "[PERSON_1]"


def test_nested_types_are_kept():
    placeholders = [
        {"placeholder": "[PERSON_1]", "entity_id": "e1", "type": "person", "text": "Ana Silva"}
    ]
    cases = [
        Outer(name="[PERSON_1]", inner=Address(city="[PERSON_1]")),
        Nested(name="[PERSON_1]", inner=PModel(name="[PERSON_1]", email="e")),
    ]
    for obj in cases:
        out = OpamiProtectMiddleware._restored(
            ModelResponse(result=[AIMessage(content="x")], structured_response=obj),
            placeholders,
        ).structured_response
        assert type(out) is type(obj)
        assert type(out.inner) is type(obj.inner)
        assert out.name == "Ana Silva" and "[PERSON_" not in repr(out)


# --- T-116: the batch separator the live model never tags -----------------------------

# Offsets from the live run (task 716): the SB-3 ticket is 193 code points, and the
# old "\n[[opami-<hex16>]]\n" separator was badged at 196-218 (the "opami-<hex>" part).
LIVE_TICKET = (
    "👋 Ana Silva from Lusomar says her tax number 123 456 789 is wrong on "
    "invoice 2041. She wrote from ana.silva@lusomar.example and wants "
    "Bruno Costa to call her. Ana also asked Marta Reis to join."
)
LIVE_SPAN = (196, 218)


def _echo_stub(seen: list[str]) -> Any:
    class Client:
        def protect(self, text: str, **options: Any) -> Any:
            seen.append(text)
            return SimpleNamespace(text=text, placeholders=[])

    return Client()


def test_old_style_separator_overlaps_the_live_detection():
    old = "\n[[opami-0123456789abcdef]]\n"
    tool_text = '{"url": "https://example.com/tickets/2041", "status": "open"}'
    seen: list[str] = []

    class Client:
        def protect(self, text: str, **options: Any) -> Any:
            seen.append(text)
            start, end = LIVE_SPAN
            return SimpleNamespace(
                text=text[:start] + "[ID_1]" + text[end:],
                placeholders=[],
                detections=[SimpleNamespace(type="id", start=start, end=end)],
            )

    joined = LIVE_TICKET + old + tool_text
    result = Client().protect(joined)
    assert seen == [joined]
    start = len(LIVE_TICKET)
    assert start == 193
    detection = result.detections[0]
    assert (detection.start, detection.end) == (196, 218)
    assert joined[detection.start : detection.end] == "opami-0123456789abcdef"
    assert start < detection.end and detection.start < start + len(old)
    assert old not in result.text
    # The new separator is not that shape.
    assert "[[" not in BATCH_SEPARATOR and "]]" not in BATCH_SEPARATOR


def test_separator_has_no_digit_hex_run_or_brand_word():
    assert not any(c.isdigit() for c in BATCH_SEPARATOR)
    assert not re.search(r"[a-fA-F]{6,}", BATCH_SEPARATOR)
    assert "opami" not in BATCH_SEPARATOR.lower()
    assert BATCH_SEPARATOR == "\n§§ message break §§\n"


def test_batches_use_the_fixed_separator():
    separator, batches = OpamiProtectMiddleware._batches(["a", "b", "c"])
    assert separator == BATCH_SEPARATOR
    assert batches == [[0, 1, 2]]


def test_text_containing_the_separator_is_refused_before_any_call():
    seen: list[str] = []
    model = ScriptedChatModel(replies=[AIMessage(content="never reached")])
    agent = create_agent(
        model,
        middleware=[OpamiProtectMiddleware(_echo_stub(seen))],  # type: ignore[arg-type]
    )
    message = HumanMessage(
        content=[
            {"type": "text", "text": "one"},
            {"type": "text", "text": f"two{BATCH_SEPARATOR}three"},
        ]
    )

    with pytest.raises(OpamiProtectError):
        agent.invoke({"messages": [message]})
    assert seen == []
    assert model.seen == []


def test_batching_and_split_back_round_trip_with_the_new_separator():
    seen: list[str] = []
    model = ScriptedChatModel(replies=[AIMessage(content="ok")])
    agent = create_agent(
        model,
        middleware=[OpamiProtectMiddleware(_echo_stub(seen))],  # type: ignore[arg-type]
    )
    message = HumanMessage(
        content=[{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    )

    agent.invoke({"messages": [message]})
    assert seen == [f"one{BATCH_SEPARATOR}two"]
    assert '"text": "one"' in model.seen[0] and '"text": "two"' in model.seen[0]


def test_detection_overlapping_the_separator_fails_closed():
    class Client:
        def protect(self, text: str, **options: Any) -> Any:
            # A badge ate the separator, as the live model did to the old one.
            return SimpleNamespace(text=text.replace(BATCH_SEPARATOR, " [ID_1] "), placeholders=[])

    model = ScriptedChatModel(replies=[AIMessage(content="never reached")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(Client())])  # type: ignore[arg-type]
    message = HumanMessage(
        content=[{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    )

    with pytest.raises(OpamiProtectError):
        agent.invoke({"messages": [message]})
    assert model.seen == []
