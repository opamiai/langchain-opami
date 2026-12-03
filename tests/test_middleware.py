import re
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import ScriptedChatModel
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from langchain_opami import OpamiProtectError, OpamiProtectMiddleware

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
            AIMessage(content="[PERSON_1] asked; the owner is [PERSON_1_r2]."),
        ]
    )
    agent = create_agent(model, tools=[lookup], middleware=[OpamiProtectMiddleware(client)])

    result = ask(agent, TICKET)

    # The tool runs with the real email, because after_model restored the tool call.
    assert received == ["ana.silva@lusomar.example"]
    # The model never sees a real detail, not even in its own earlier tool call.
    assert len(model.seen) == 2
    for sent in model.seen:
        assert not any(real in sent for real in REAL)
    assert "[PERSON_1_r2]" in model.seen[1]  # same name from a later call is renamed
    assert result["messages"][-1].content == "Ana Silva asked; the owner is Bruno Costa."
    assert len(api_calls) == 2  # one protect call per model call that had new text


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
    # Nothing is left in the checkpoint or on the middleware once the run ends.
    for thread in ("one", "two"):
        values = agent.get_state({"configurable": {"thread_id": thread}}).values
        assert not values.get("opami_placeholders")
        assert not values.get("opami_seen")
    stored_first = agent.get_state({"configurable": {"thread_id": "one"}}).values["messages"][0]
    assert "Ana Silva" not in stored_first.content
    assert "Ana Silva" not in repr(vars(middleware))
    assert "ana.silva" not in repr(vars(middleware))


def test_refuses_to_send_when_message_boundaries_are_lost():
    class Client:
        def protect(self, text: str, **options: Any) -> Any:
            return SimpleNamespace(text=re.sub(r"\n\[\[opami-\w+\]\]\n", " ", text), placeholders=[])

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
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client, allow_unprotected_blocks=True)])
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
