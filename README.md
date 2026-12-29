# langchain-opami

Hide private data before a prompt reaches the model, and put the real details back in the answer. Opami Protect middleware for LangChain agents.

## Placeholders are pseudonymisation, not anonymity

The model sees placeholders such as `[PERSON_1]` instead of names, emails and
other private details. Anything Opami Protect misses stays in the text, and the
rest of the text can still point to a person. Treat the label table and the
restored answer like the original text.

## Install

Needs Python 3.11+, LangChain 1.x and `opami-protect` 0.2 or 0.3 (installed with the package). The same middleware for JavaScript is [`langchain-opami` on npm](https://github.com/opamiai/langchain-opami-js).

```bash
pip install langchain-opami
export OPAMI_API_KEY=...
```

Register and get 1 million characters free (a €1.00 credit). No card. [Pricing](https://console.opami.ai/docs/pricing)

Check the published package: the manual `registry-check.yml` workflow installs
`langchain-opami` from PyPI in a fresh venv and runs `scripts/registry_check.py`,
the example below with a stand-in model, against the live API.

<!-- registry-check -->
2026-12-12: `langchain-opami 0.1.0 installed from PyPI`, registry check PASS on Python 3.11 and 3.14, [run](https://github.com/opamiai/langchain-opami/actions/runs/49030360619).
<!-- /registry-check -->

## Use

```python
from langchain.agents import create_agent
from langchain_opami import OpamiProtectMiddleware

agent = create_agent(
    "openai:gpt-6-luna",  # any chat model
    tools=[...],
    middleware=[OpamiProtectMiddleware()],  # reads OPAMI_API_KEY
)

result = agent.invoke({"messages": [{"role": "user", "content": ticket}]})
print(result["messages"][-1].content)  # real details are back
```

Put `OpamiProtectMiddleware` **last** in the `middleware` list. The first
middleware in the list wraps the model call outermost, so the last one sits
closest to the model: anything another middleware adds to the request is then
protected too.

```python
OpamiProtectMiddleware(
    client=None, *, apply_to_input=True, apply_to_tool_results=True,
    allow_unprotected_blocks=False, conversation_key="thread_id",
    shared_conversation=False, max_conversations=1000, labels_in_state=False,
    **protect_options,
)
```

Pass your own `opami_protect.OpamiProtect` client as `client`. Other keyword
options, such as `exclude=["email"]` or `model=...`, go to
`client.conversation(...)`. These are refused with a `ValueError` when you build
the middleware, whatever their value:

- `output`: the middleware can only restore placeholders.
- `seed`: it would repeat across the calls of a run.
- `locale`: it only shapes replace mode, which the middleware never uses.
- `idempotency_key`: the API refuses a key together with a label table.
- `labels`: the middleware keeps the table of each conversation; to start from a
  saved one use `load_labels()`.
- `text`: the middleware sets the text of each call itself.

(For replace mode call `client.detect(output="replace")` yourself; it
has no restore.)

## What it does

- `wrap_model_call` (and `awrap_model_call` for `ainvoke`): for each model call,
  the text of the outgoing conversation, meaning every user (human), tool and
  earlier AI message in the request, AI tool-call arguments included, goes
  through the conversation of the Opami SDK (`client.conversation()`). Only the
  request sent to the model is changed. The agent state and checkpoints keep the
  real text. The system prompt is not changed.
- The AI message in the model's response is restored with the label table of the
  conversation, on its text and its tool-call arguments, before the agent, its
  tools or the caller see it.
- Typed structured output (`structured_response` from a Pydantic model or a
  dataclass in `response_format`) is restored too, and stays masked if its class
  rejects the real values.
- The API takes at most 20,000 characters per call. When the new text is
  longer, the middleware makes one protect call per batch of at most 20,000
  characters. A single message text over 20,000 characters is split first: at a
  blank line, else a line break, else other whitespace, never inside a word. The
  whitespace at a split point is kept as it was and is not sent. Each piece or
  batch is one billed call. A detail cut across a split point may be missed
  (pseudonymisation, not anonymity).

## Conversations: the same label for the same person

A label such as `[PERSON_1]` means the same person in every model call of one
conversation: in turn 1 and in turn 5, in the first model call of a run and in
the one after a tool call. A first name alone gets the label of the full name
when the API links them. The model call and the restore use one label table, so
the answer is restored with the real details.

**What identifies a conversation.** The `thread_id` in the `configurable` of the
runnable config of the run, for example
`agent.invoke(..., {"configurable": {"thread_id": "chat-42"}})`. It is LangGraph's
own conversation id, so a threaded agent needs no extra setting. The table is kept
under `thread_id:chat-42`. Nothing else is read: an id under another name, such as
`conversation_id` or `session_id`, is ignored, so a value a client sends under
another name cannot pick or override a conversation. To use another source, name it
in code: `conversation_key="session_id"` (another `configurable` key) or
`conversation_key=lambda request: ...` (a function that returns the id, or
`None`).

**The id must come from your server, never from end-user input.** Whoever can
choose the id can read that conversation's labels, and so the real details in it.
Two runs with the same id share one table, and two different ids never do.

**A run with no id** gets a fresh conversation for that call only. Labels are
consistent inside the call, nothing is kept, and nothing is shared with other runs
(this is how 0.1.x worked). If you want all runs with no id to share one table,
pass `shared_conversation=True`. That puts every user of this middleware object in
one conversation: their real details go into one table, and one user's labels can
be restored into another user's answer. Use it only when one agent object serves
one conversation.

Calls on one conversation run one after another, from masking to storing the table,
so a second call sees the table of the first and a label never means two values.

**Where the table lives.** In memory in this process, per id, at most
`max_conversations` of them (1,000 by default; the least recently used idle one is
dropped, never one that a call is using). It is never logged and never put in the
model request. Messages that were already masked in a conversation are not sent to
Opami again; the middleware remembers at most 2,000 of them and 500,000
characters of masked text per conversation, oldest dropped first, so memory is at
most `max_conversations` times that plus the tables. A table is capped at the
API's own limits (5,000 entries, 256 KiB of text): a table over the cap makes the
call fail with `OpamiProtectError` before the model call, since an entry cannot be
dropped without breaking the restore. The table holds the real details, so store it as carefully as the
original text.

**Keeping it.** Memory is gone after a restart. To continue a conversation later:

```python
middleware = OpamiProtectMiddleware()
saved = middleware.labels("chat-42")  # a plain dict: json.dumps(saved)
other = OpamiProtectMiddleware()
other.load_labels(saved, "chat-42")  # in another process
middleware.forget("chat-42")  # drop it from memory
```

`forget(id)` returns `"dropped"` when the table is gone, `"pending"` when a
call is using it (it goes when the last running call ends, and a call that starts
after `forget` starts from an empty table), or `"unknown"` when there was none.

Or let the graph keep it: with `OpamiProtectMiddleware(labels_in_state=True)` the
table is a field of the graph state (`opami_labels`, hidden from the invoke input
and output), so a LangGraph checkpointer saves it with the thread and a new
process continues with the same labels. **This writes real personal values (names,
emails) into the graph state, and so into whatever checkpoint store your
application uses, and into traces that show state. It is off by default.** Protect
that store like the original messages, which hold the real text too. With no
thread id the table is still written to the state, so a state you carry yourself
keeps it. When the table in the state and the one in memory
differ (a rewound checkpoint, another process), the state wins.

`load_labels` accepts only tables of the shape the SDK issues: placeholders such as
`[PERSON_1]`, text of 1 to 1,000 bytes, at most 5,000 entries and 256 KiB; the whole
table is refused otherwise. Load only tables you saved yourself.

## Upgrading from 0.1

- Needs `opami-protect>=0.2.0,<0.4` (installed with the package).
- `labels` is now a refused option (`load_labels` starts a conversation from a table).
- A run with no `thread_id` gets a fresh table each call: labels are consistent
  inside the call, not across calls. Pass a `thread_id` to keep them across calls.
- Labels change: a returning person is no longer `[PERSON_1_r2]`; they keep their
  first label.
- Messages already masked in a conversation are not sent again, so a thread costs
  less per turn.

### What is protected, and what fails closed

- A `ChatMessage` with role `user` counts as a user message, and a
  `FunctionMessage` as a tool message. Any other non-system message is always
  protected.
- Plain string content and `text` and `text-plain` blocks are protected,
  together with the `title` and `context` of those blocks (top level, `extras` or
  `metadata`), because providers copy them into the request.
- Image, audio and video blocks pass through unchanged. **Text inside media is
  not protected**: a scanned ID or a screenshot reaches the model as it is.
- Any other block in a user or tool message (`file`, `document`, `non_standard`,
  ...) raises `OpamiProtectError` before the model call, because it could carry
  real details. Pass `allow_unprotected_blocks=True` to let such blocks through
  unbadged.
- In AI messages, text blocks and tool-call arguments are protected. Other AI
  blocks, such as reasoning, are never restored, so they still hold only badged
  text.
- If Opami Protect fails, or changes the boundaries between the texts of one
  call, the middleware raises and sends nothing to the model. When a later call
  fails, the earlier calls were already billed.
- A run of more than 20,000 characters with no whitespace cannot be split: the
  middleware raises `OpamiProtectError` (a fixed message, with none of the text)
  before any protect call and sends nothing to the model.

## Cost

What follows holds for a run with a `thread_id` (or with `shared_conversation=True`). Without one,
every model call sends, and bills, the whole conversation again. The table then
lasts for one model call only, unless `labels_in_state=True` carries it in the graph
state from one model call of a run to the next.

Every model call masks the texts of the conversation that Opami has not seen
yet, so a long thread does not bill its old messages again on each turn. An agent
that calls tools makes several model calls per turn, and each sends its new
messages: the tool result, for example. The same text sent twice in one
conversation is masked once. A long message costs one call per 20,000
characters. A conversation that was loaded from a saved table, or after a
restart, masks its history once more.

## Limits

- The middleware is for LangChain agents in Python. For JavaScript use `langchain-opami` on npm.
- Only the agent's own model call is protected. Middleware that calls a model
  of its own (summarization, for example) sends the real text to that model.
- The restore is an exact match: the model must keep placeholders as written.
- Under `ainvoke`, a sync `OpamiProtect` client runs in a worker thread; an
  `AsyncOpamiProtect` client is awaited. Under `invoke` use a sync client.
- Streaming: the model's tokens, as `stream_mode="messages"` shows them, are
  still masked; the restored answer is in the `values` and `updates` streams.
- Texts are joined with the fixed line `§§ message break §§`; a message that
  contains that line is refused.
<!-- r63-live-check -->
- Batch separator checked against the live API on 2026-12-05: 20/20 samples came back unchanged (opami-protect 0.1.0, langchain-opami 0.1.0).
<!-- /r63-live-check -->
- That line records the last run. A version of this package or of `opami-protect` that it does not name has not been checked against the live API.

## Develop

```bash
uv sync
uv run pytest
```

Tests use a mocked Opami API and a mocked chat model. They need no keys.

`scripts/live_separator_check.py` is a manual check against the live API with a real key, run before a release, and not part of the tests (it costs 20 calls).

The registry check (`registry-check.yml`, `scripts/registry_check.py`) is manual
too and not part of the tests: it uses the live API with a real key and costs a
few detect calls per Python version.

Licence: MIT.
