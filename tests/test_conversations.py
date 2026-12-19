"""One label per person across the model calls of a conversation (mocked API, no network)."""

import asyncio
import json
import logging
import threading
import time
from typing import Any

import httpx
import pytest
from conftest import ScriptedChatModel
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from opami_protect import OpamiProtect

from langchain_opami import OpamiProtectMiddleware

NAMES = ["Ana Silva", "Bruno Costa", "Marta Reis"]


def ask(agent: Any, text: str, thread: str | None = "t") -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread}} if thread is not None else {}
    return agent.invoke({"messages": [{"role": "user", "content": text}]}, config)


def build(
    client: OpamiProtect, replies: list[str], saver: bool = True, **options: Any
) -> tuple[Any, Any, Any]:
    model = ScriptedChatModel(replies=[AIMessage(content=r) for r in replies])
    middleware = OpamiProtectMiddleware(client, **options)
    agent = create_agent(
        model, middleware=[middleware], checkpointer=InMemorySaver() if saver else None
    )
    return agent, model, middleware


def test_same_person_has_one_label_from_turn_1_to_turn_5(client, api_calls):
    replies = [f"Noted {n}." for n in range(5)]
    replies[4] = "Please call [PERSON_1] and [PERSON_2]."
    agent, model, _ = build(client, replies)

    ask(agent, "Ana Silva wrote about invoice 2041.")
    ask(agent, "Bruno Costa will handle it.")
    ask(agent, "No news today.")
    ask(agent, "Still waiting.")
    last = ask(agent, "Ana Silva called again, Bruno Costa answered.")

    # Turn 5 sends Ana as [PERSON_1] and Bruno as [PERSON_2], as in turns 1 and 2.
    assert "[PERSON_1] called again, [PERSON_2] answered." in model.seen[4]
    assert "_r2" not in "".join(model.seen)
    assert not any(name in "".join(model.seen) for name in NAMES)
    assert last["messages"][-1].content == "Please call Ana Silva and Bruno Costa."
    # Messages already masked are not sent again: each call carries only new texts.
    assert "invoice 2041" not in api_calls[1]["text"]
    assert "Ana Silva wrote" not in api_calls[4]["text"]
    assert "Ana Silva called again" in api_calls[4]["text"]


def test_a_first_name_alone_reuses_the_label_of_the_full_name(client, api_calls):
    agent, model, _ = build(client, ["Hello.", "Hello [PERSON_1]."])

    ask(agent, "Marta Reis wants a refund.")
    result = ask(agent, "Marta called again.")

    assert "[PERSON_1] called again." in model.seen[1]
    assert "[PERSON_2]" not in model.seen[1]
    assert result["messages"][-1].content == "Hello Marta Reis."
    # The table of turn 1 went along with turn 2.
    assert api_calls[1]["labels"]["entries"][0]["text"] == "Marta Reis"


def test_two_threads_never_share_a_table(client, api_calls):
    agent, model, middleware = build(client, ["Hi [PERSON_1].", "Hi [PERSON_1]."])

    one = ask(agent, "Ana Silva needs help.", thread="one")
    two = ask(agent, "Bruno Costa needs help.", thread="two")

    assert one["messages"][-1].content == "Hi Ana Silva."
    assert two["messages"][-1].content == "Hi Bruno Costa."
    assert "[PERSON_1] needs help." in model.seen[1]
    # Thread two sent no table of thread one.
    assert api_calls[1]["labels"] == {}
    assert "Ana Silva" not in json.dumps(middleware.labels("two"))
    assert "Bruno Costa" not in json.dumps(middleware.labels("one"))


def test_restore_after_several_turns_uses_the_table_of_the_conversation(client):
    agent, model, _ = build(
        client, ["ok", "ok", "[PERSON_3] will phone [PERSON_1] and [PERSON_2] on [PHONE_1]."]
    )

    ask(agent, "Ana Silva opened the case.")
    ask(agent, "Bruno Costa joined it.")
    result = ask(agent, "Marta Reis will phone them on 912 345 678.")

    assert result["messages"][-1].content == (
        "Marta Reis will phone Ana Silva and Bruno Costa on 912 345 678."
    )
    assert not any(real in "".join(model.seen) for real in [*NAMES, "912 345 678"])


def test_tool_loop_keeps_labels_and_sends_each_text_once(client, api_calls):
    received: list[str] = []

    @tool
    def lookup(name: str) -> str:
        """Look up a customer."""
        received.append(name)
        return "Record: Ana Silva, owner Bruno Costa."

    model = ScriptedChatModel(
        replies=[
            AIMessage(
                content="",
                tool_calls=[{"name": "lookup", "args": {"name": "[PERSON_1]"}, "id": "c"}],
            ),
            AIMessage(content="[PERSON_1] is owned by [PERSON_2]."),
        ]
    )
    agent = create_agent(
        model,
        tools=[lookup],
        middleware=[OpamiProtectMiddleware(client)],
        checkpointer=InMemorySaver(),
    )

    result = ask(agent, "Find Ana Silva.")

    assert received == ["Ana Silva"]  # the tool got the real name
    assert result["messages"][-1].content == "Ana Silva is owned by Bruno Costa."
    # The question was masked once: the second model call sends the tool call and result only.
    assert "Find" not in api_calls[1]["text"]
    assert "[PERSON_1]" in model.seen[1] and "[PERSON_2]" in model.seen[1]
    assert not any(name in "".join(model.seen) for name in NAMES)


def test_streaming_restores_and_keeps_labels(client):
    agent, model, _ = build(client, ["Hi [PERSON_1].", "Bye [PERSON_1]."])
    config = {"configurable": {"thread_id": "s"}}

    first = list(
        agent.stream(
            {"messages": [{"role": "user", "content": "Ana Silva here."}]},
            config,
            stream_mode="values",
        )
    )
    second = list(
        agent.stream(
            {"messages": [{"role": "user", "content": "Ana again."}]}, config, stream_mode="updates"
        )
    )

    assert first[-1]["messages"][-1].content == "Hi Ana Silva."
    assert second[-1]["model"]["messages"][-1].content == "Bye Ana Silva."
    assert "[PERSON_1] again." in model.seen[1]


def test_async_invoke_keeps_labels_per_thread(client, api_calls):
    agent, model, _ = build(client, ["Hi [PERSON_1].", "Hi [PERSON_1]."])
    config = {"configurable": {"thread_id": "a"}}

    async def run() -> Any:
        await agent.ainvoke({"messages": [HumanMessage(content="Ana Silva here.")]}, config)
        return await agent.ainvoke({"messages": [HumanMessage(content="Ana called.")]}, config)

    result = asyncio.run(run())

    assert "[PERSON_1] called." in model.seen[1]
    assert result["messages"][-1].content == "Hi Ana Silva."
    assert "Ana Silva here" not in api_calls[1]["text"]


def test_a_saved_table_can_be_loaded_into_another_middleware(client):
    agent, _, middleware = build(client, ["ok"])
    ask(agent, "Ana Silva and Bruno Costa met.", thread="chat-9")
    saved = json.loads(json.dumps(middleware.labels("chat-9")))  # a plain, saved dict
    assert [e["placeholder"] for e in saved["entries"]] == ["[PERSON_1]", "[PERSON_2]"]

    # Another process: no memory of the chat, but the application kept the table.
    agent2, model2, middleware2 = build(client, ["Call [PERSON_2]."])
    middleware2.load_labels(saved, "chat-9")
    result = ask(agent2, "Bruno Costa called.", thread="chat-9")

    assert "[PERSON_2] called." in model2.seen[0]
    assert result["messages"][-1].content == "Call Bruno Costa."
    assert middleware2.labels("chat-9")["entries"][:2] == saved["entries"]


def test_load_labels_refuses_a_value_that_is_not_a_table(client):
    middleware = OpamiProtectMiddleware(client)
    with pytest.raises((TypeError, ValueError)):
        middleware.load_labels({"entries": "nope"}, "x")


def test_the_table_can_live_in_the_graph_state(client, api_calls):
    saver = InMemorySaver()
    config = {"configurable": {"thread_id": "kept"}}

    def make(replies: list[str]) -> tuple[Any, Any]:
        model = ScriptedChatModel(replies=[AIMessage(content=r) for r in replies])
        mw = OpamiProtectMiddleware(client, labels_in_state=True)
        return create_agent(model, middleware=[mw], checkpointer=saver), model

    first, _ = make(["ok"])
    out = first.invoke(
        {"messages": [{"role": "user", "content": "Ana Silva and Bruno Costa."}]}, config
    )
    assert "opami_labels" not in out  # hidden from the invoke output
    stored = first.get_state(config).values["opami_labels"]
    assert [e["text"] for e in stored["entries"]] == ["Ana Silva", "Bruno Costa"]

    # A new middleware (a restart) has no memory: the checkpointed table gives the labels.
    second, model = make(["Call [PERSON_2]."])
    result = second.invoke(
        {"messages": [{"role": "user", "content": "Bruno Costa called."}]}, config
    )

    assert "[PERSON_2] called." in model.seen[0]
    assert result["messages"][-1].content == "Call Bruno Costa."


def test_without_an_id_each_call_gets_its_own_conversation_and_nothing_is_kept(client, api_calls):
    # One middleware serves two users who sent no thread id.
    model = ScriptedChatModel(
        replies=[AIMessage(content="Hi [PERSON_1]."), AIMessage(content="Hi [PERSON_1].")]
    )
    middleware = OpamiProtectMiddleware(client)
    agent = create_agent(model, middleware=[middleware])

    first = agent.invoke({"messages": [HumanMessage(content="Ana Silva writes.")]})
    second = agent.invoke({"messages": [HumanMessage(content="Bruno Costa writes.")]})

    assert first["messages"][-1].content == "Hi Ana Silva."
    assert second["messages"][-1].content == "Hi Bruno Costa."  # never Ana
    assert api_calls[1]["labels"] == {}
    assert middleware.labels() == {} and middleware._conversations == {}


def test_a_label_is_consistent_inside_a_call_without_an_id(client):
    model = ScriptedChatModel(replies=[AIMessage(content="ok")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
    messages = [HumanMessage(content="Ana Silva writes."), HumanMessage(content="Ana Silva again.")]

    agent.invoke({"messages": messages})

    assert "[PERSON_1] writes." in model.seen[0] and "[PERSON_1] again." in model.seen[0]


def test_shared_conversation_is_an_explicit_opt_in(client):
    agent, model, middleware = build(client, ["ok", "ok"], saver=False, shared_conversation=True)

    ask(agent, "Ana Silva writes.", thread=None)
    ask(agent, "Bruno Costa writes.", thread=None)

    assert "[PERSON_2] writes." in model.seen[1]
    assert len(middleware.labels()["entries"]) == 2


def test_only_the_thread_id_is_read_by_default(client, api_calls):
    model = ScriptedChatModel(replies=[AIMessage(content="ok")] * 3)
    middleware = OpamiProtectMiddleware(client)
    agent = create_agent(model, middleware=[middleware])

    def run(text: str, configurable: dict[str, str]) -> None:
        agent.invoke({"messages": [HumanMessage(content=text)]}, {"configurable": configurable})

    run("Ana Silva one.", {"thread_id": "t1"})
    # Ids of other kinds are ignored: a client cannot choose a conversation with them.
    run("Bruno Costa two.", {"conversation_id": "t1", "session_id": "t1"})
    run("Marta Reis three.", {"thread_id": "t1", "conversation_id": "other"})

    assert api_calls[1]["labels"] == {}  # no thread id: a fresh conversation
    assert [e["text"] for e in middleware.labels("t1")["entries"]] == ["Ana Silva", "Marta Reis"]
    assert list(middleware._conversations) == ["thread_id:t1"]  # keyed by its source


def test_another_key_is_named_in_code(client):
    model = ScriptedChatModel(replies=[AIMessage(content="ok")] * 2)
    middleware = OpamiProtectMiddleware(client, conversation_key="session_id")
    agent = create_agent(model, middleware=[middleware])

    for configurable in ({"session_id": "s1", "thread_id": "x"}, {"thread_id": "x"}):
        agent.invoke(
            {"messages": [HumanMessage(content="Ana Silva writes.")]},
            {"configurable": configurable},
        )

    assert middleware.labels("s1")["entries"][0]["text"] == "Ana Silva"
    assert list(middleware._conversations) == ["session_id:s1"]


def test_a_function_can_name_the_conversation(client, api_calls):
    model = ScriptedChatModel(replies=[AIMessage(content="ok")] * 2)
    middleware = OpamiProtectMiddleware(client, conversation_key=lambda request: "mine")
    agent = create_agent(model, middleware=[middleware])

    for thread, text in (("a", "Ana Silva writes."), ("b", "Ana Silva writes again.")):
        agent.invoke(
            {"messages": [HumanMessage(content=text)]}, {"configurable": {"thread_id": thread}}
        )

    assert middleware.labels("mine")["entries"][0]["text"] == "Ana Silva"
    assert middleware.labels("a") == {} and middleware.labels("b") == {}
    assert api_calls[1]["labels"]["entries"][0]["text"] == "Ana Silva"


def _slow_client(api_calls: list[dict[str, Any]]) -> OpamiProtect:
    from conftest import _detect

    def handler(request: httpx.Request) -> httpx.Response:
        time.sleep(0.05)  # let a concurrent call run into this one
        return _detect(request, api_calls)

    return OpamiProtect(api_key="opk_test_key", _transport=httpx.MockTransport(handler))


def _assert_one_value_per_label(middleware: Any, thread: str) -> None:
    entries = middleware.labels(thread)["entries"]
    by_label: dict[str, set[str]] = {}
    for e in entries:
        by_label.setdefault(e["placeholder"], set()).add(e["text"])
    assert sorted(by_label) == ["[PERSON_1]", "[PERSON_2]"]
    assert all(len(texts) == 1 for texts in by_label.values())


def test_two_concurrent_calls_on_one_conversation_share_one_table(api_calls):
    client = _slow_client(api_calls)
    model = ScriptedChatModel(replies=[AIMessage(content="ok")] * 2)
    middleware = OpamiProtectMiddleware(client)
    agent = create_agent(model, middleware=[middleware])
    config = {"configurable": {"thread_id": "c"}}

    def run(text: str) -> None:
        agent.invoke({"messages": [HumanMessage(content=text)]}, config)

    threads = [
        threading.Thread(target=run, args=("Ana Silva writes.",)),
        threading.Thread(target=run, args=("Bruno Costa writes.",)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(api_calls) == 2
    later = max(api_calls, key=lambda c: len(c["labels"].get("entries", [])))
    assert len(later["labels"]["entries"]) == 1  # the second call saw the first call's table
    _assert_one_value_per_label(middleware, "c")


def test_two_concurrent_async_calls_on_one_conversation_share_one_table(api_calls):
    client = _slow_client(api_calls)
    model = ScriptedChatModel(replies=[AIMessage(content="ok")] * 2)
    middleware = OpamiProtectMiddleware(client)
    agent = create_agent(model, middleware=[middleware])
    config = {"configurable": {"thread_id": "c"}}

    async def run() -> None:
        await asyncio.gather(
            agent.ainvoke({"messages": [HumanMessage(content="Ana Silva writes.")]}, config),
            agent.ainvoke({"messages": [HumanMessage(content="Bruno Costa writes.")]}, config),
        )

    asyncio.run(run())

    assert len(api_calls) == 2
    assert (
        len(max(api_calls, key=lambda c: len(c["labels"].get("entries", [])))["labels"]["entries"])
        == 1
    )
    _assert_one_value_per_label(middleware, "c")


def test_a_conversation_in_use_is_never_evicted(client):
    middleware = OpamiProtectMiddleware(client, max_conversations=1)
    a = middleware._acquire("thread_id:a")
    b = middleware._acquire("thread_id:b")  # over the bound, but a is in use

    assert set(middleware._conversations) == {"thread_id:a", "thread_id:b"}
    assert middleware._acquire("thread_id:a") is a  # the same object: no second table for "a"

    middleware._release(a)
    middleware._release(a)
    middleware._release(b)
    assert len(middleware._conversations) == 1  # idle ones go once the bound is exceeded


def test_conversations_in_memory_are_bounded_and_least_recently_used_goes_first(client):
    model = ScriptedChatModel(replies=[AIMessage(content="ok")] * 4)
    middleware = OpamiProtectMiddleware(client, max_conversations=2)
    agent = create_agent(model, middleware=[middleware])

    for thread in ("a", "b", "a", "c"):
        agent.invoke(
            {"messages": [HumanMessage(content="Ana Silva writes.")]},
            {"configurable": {"thread_id": thread}},
        )

    assert middleware.labels("b") == {}  # the least recently used was dropped
    assert middleware.labels("a") != {} and middleware.labels("c") != {}
    middleware.forget("a")
    assert middleware.labels("a") == {}


def test_bad_options_fail_at_construction(client):
    with pytest.raises(ValueError):
        OpamiProtectMiddleware(client, max_conversations=0)
    with pytest.raises(TypeError):
        OpamiProtectMiddleware(client, no_such_option=1)


def test_api_failure_sends_nothing_to_the_model_and_keeps_the_table():
    state = {"fail": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if state["fail"]:
            return httpx.Response(400, json={"error": {"code": "bad", "message": "x"}})
        from conftest import _detect

        return _detect(request, [])

    client = OpamiProtect(api_key="opk_test_key", _transport=httpx.MockTransport(handler))
    agent, model, middleware = build(client, ["ok", "never sent"])
    ask(agent, "Ana Silva writes.")
    before = middleware.labels("t")

    state["fail"] = True
    with pytest.raises(Exception):  # noqa: B017 - the SDK's error is passed up unchanged
        ask(agent, "Bruno Costa writes.")

    assert len(model.seen) == 1  # the second call never reached the model
    assert middleware.labels("t") == before


def test_the_table_is_never_logged_or_shown(client, caplog):
    caplog.set_level(logging.DEBUG)
    agent, _, middleware = build(client, ["ok"])

    ask(agent, "Ana Silva writes from ana.silva@lusomar.example.")

    for shown in (caplog.text, repr(vars(middleware)), repr(middleware._conversations)):
        assert "Ana Silva" not in shown and "ana.silva" not in shown


def test_message_tokens_of_a_stream_stay_masked_and_the_final_state_is_restored(client):
    agent, _, _ = build(client, ["Hi [PERSON_1]."])
    config = {"configurable": {"thread_id": "m"}}

    chunks = list(
        agent.stream(
            {"messages": [{"role": "user", "content": "Ana Silva here."}]},
            config,
            stream_mode="messages",
        )
    )

    assert [c[0].content for c in chunks] == ["Hi [PERSON_1]."]
    assert agent.get_state(config).values["messages"][-1].content == "Hi Ana Silva."


def _seed(middleware: Any, thread: str) -> Any:
    held = middleware._acquire(f"thread_id:{thread}")
    held.conversation.protect("Ana Silva writes.")
    return held


def test_forget_returns_what_it_did(client):
    middleware = OpamiProtectMiddleware(client)
    assert middleware.forget("nobody") == "unknown"
    held = _seed(middleware, "x")
    middleware._release(held)
    assert middleware.forget("x") == "dropped"
    assert middleware.labels("x") == {}


def test_forget_while_a_call_runs_drops_the_table_when_that_call_ends(client):
    middleware = OpamiProtectMiddleware(client)
    running = _seed(middleware, "x")

    assert middleware.forget("x") == "pending"
    assert middleware.labels("x") != {}  # still there for the running call
    middleware._release(running)

    assert middleware.labels("x") == {}
    assert middleware._users == {} and middleware._doomed == set()


def test_a_call_after_forget_starts_from_an_empty_table(client):
    middleware = OpamiProtectMiddleware(client)
    running = _seed(middleware, "x")
    assert middleware.forget("x") == "pending"

    later = middleware._acquire("thread_id:x")

    assert later is not running
    assert later.conversation.labels == {}
    middleware._release(running)  # the old call ends: the new table must stay
    assert middleware._conversations["thread_id:x"] is later
    assert middleware._users == {"thread_id:x": 1}
    middleware._release(later)
    assert middleware._users == {} and middleware.labels("x") == {}


def test_counts_stay_correct_when_a_table_is_replaced_by_a_loaded_one(client):
    middleware = OpamiProtectMiddleware(client)
    running = _seed(middleware, "x")
    saved = middleware.labels("x")
    middleware.load_labels({}, "x")  # replaced while a call is running
    assert middleware._users == {"thread_id:x": 1}

    middleware._release(running)

    assert middleware._users == {}
    assert middleware.labels("x") == {}  # the loaded (empty) table, not dropped by the release
    assert middleware.forget("x") == "dropped"
    assert saved["entries"][0]["text"] == "Ana Silva"


def test_the_lock_makes_a_second_concurrent_call_reuse_what_the_first_masked(api_calls):
    client = _slow_client(api_calls)
    model = ScriptedChatModel(replies=[AIMessage(content="ok")] * 2)
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
    config = {"configurable": {"thread_id": "c"}}

    def run() -> None:
        agent.invoke({"messages": [HumanMessage(content="Ana Silva writes.")]}, config)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(api_calls) == 1  # without the lock both calls would send the text


def test_remembered_texts_are_bounded_by_count_and_by_size(monkeypatch):
    import langchain_opami.middleware as mw

    monkeypatch.setattr(mw, "MAX_MASKED_TEXTS", 3)
    monkeypatch.setattr(mw, "MAX_MASKED_CHARS", 10)
    held = mw._Conversation(object())

    held.remember({"a": "1111", "b": "2222"})
    held.remember({"c": "3333"})  # 12 characters: the oldest goes first
    assert list(held.masked) == ["b", "c"] and held.masked_chars == 8
    held.remember({"d": "4", "e": "5", "f": "6"})  # four texts: over the count of 3
    assert list(held.masked) == ["d", "e", "f"] and held.masked_chars == 3


def test_a_table_over_the_cap_fails_closed_for_that_call(client, monkeypatch):
    import langchain_opami.middleware as mw

    monkeypatch.setattr(mw, "MAX_TABLE_ENTRIES", 1)
    agent, model, middleware = build(client, ["ok", "never sent"])
    ask(agent, "Ana Silva writes.")

    with pytest.raises(mw.OpamiProtectError) as err:
        ask(agent, "Bruno Costa writes.")

    assert "Ana Silva" not in str(err.value) and "Bruno Costa" not in str(err.value)
    assert len(model.seen) == 1  # nothing reached the model
    assert middleware.labels("t")["entries"][0]["text"] == "Ana Silva"  # no entry was dropped


def test_a_table_over_the_byte_cap_fails_closed(client, monkeypatch):
    import langchain_opami.middleware as mw

    monkeypatch.setattr(mw, "MAX_TABLE_BYTES", 5)
    agent, model, _ = build(client, ["never sent"])

    with pytest.raises(mw.OpamiProtectError):
        ask(agent, "Ana Silva writes.")
    assert model.seen == []


@pytest.mark.parametrize(
    "bad",
    [
        {"entries": [{"placeholder": "the", "text": "Ana Silva"}]},
        {"entries": [{"placeholder": "[person_1]", "text": "x"}]},
        {"entries": [{"placeholder": "[PERSON_0]", "text": "x"}]},
        {"entries": [{"placeholder": "[PERSON_1]", "text": ""}]},
        {"entries": [{"placeholder": "[PERSON_1]", "text": "x" * 1001}]},
        {"entries": [{"placeholder": "[PERSON_1]", "text": 5}]},
        {"entries": [{"placeholder": "[PERSON_1]", "text": "x"}] * 5001},
        {"entries": [{"placeholder": "[PERSON_1]", "text": "x" * 1000}] * 300},
    ],
)
def test_load_labels_refuses_a_table_that_is_not_one_the_sdk_issues(client, bad):
    middleware = OpamiProtectMiddleware(client)
    with pytest.raises((TypeError, ValueError)) as err:
        middleware.load_labels(bad, "x")
    assert "Ana Silva" not in str(err.value)
    assert middleware.labels("x") == {}


def test_load_labels_accepts_a_saved_table(client):
    middleware = OpamiProtectMiddleware(client)
    middleware.load_labels(
        {"language": "en", "entries": [{"placeholder": "[PERSON_1]", "text": "Ana", "type": "p"}]},
        "x",
    )
    assert middleware.labels("x")["entries"][0]["text"] == "Ana"


def test_a_cancelled_async_call_then_a_new_call_still_gives_unique_labels(api_calls):
    client = _slow_client(api_calls)
    model = ScriptedChatModel(replies=[AIMessage(content="ok")] * 3)
    middleware = OpamiProtectMiddleware(client)
    agent = create_agent(model, middleware=[middleware])
    config = {"configurable": {"thread_id": "c"}}

    async def run() -> None:
        first = asyncio.ensure_future(
            agent.ainvoke({"messages": [HumanMessage(content="Ana Silva writes.")]}, config)
        )
        await asyncio.sleep(0.015)  # the worker thread is inside protect()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        await agent.ainvoke({"messages": [HumanMessage(content="Bruno Costa writes.")]}, config)

    asyncio.run(run())

    by_label: dict[str, set[str]] = {}
    for e in middleware.labels("c")["entries"]:
        by_label.setdefault(e["placeholder"], set()).add(e["text"])
    assert all(len(texts) == 1 for texts in by_label.values())
    assert len(by_label) == 2
