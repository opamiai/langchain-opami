# langchain-opami

Hide private data before a prompt reaches the model, and put the real details back in the answer. Opami Protect middleware for LangChain agents.

## Placeholders are pseudonymisation, not anonymity

The model sees placeholders such as `[PERSON_1]` instead of names, emails and
other private details. Anything Opami Protect misses stays in the text, and the
rest of the text can still point to a person. Treat the placeholder map and the
restored answer like the original text.

## Install

Needs Python 3.11+ and LangChain 1.x.

```bash
pip install langchain-opami
export OPAMI_API_KEY=...
```

Register and get 1 million characters free (a €2.00 credit). No card. [Pricing](https://console.opami.ai/docs/pricing)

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

`OpamiProtectMiddleware(client=None, *, apply_to_input=True,
apply_to_tool_results=True, allow_unprotected_blocks=False, **protect_options)`.
Pass your own `opami_protect.OpamiProtect` client as `client`. Other keyword
options, such as `exclude=["email"]` or `model=...`, go to `client.protect(...)`
on every call. These are refused with a `ValueError` when you build the
middleware, whatever their value:

- `output`: the middleware can only restore placeholders.
- `seed`: it would repeat across the calls of a run.
- `locale`: it only shapes replace mode, which the middleware never uses.
- `idempotency_key`: the middleware makes many protect calls and the API refuses
  a reused key; the client makes a new key for each call.
- `text`: the middleware sets the text of each call itself.

(For replace mode call `client.detect(output="replace")` yourself; it
has no restore.)

## What it does

- `wrap_model_call` (and `awrap_model_call` for `ainvoke`): for each model call,
  the text of the whole outgoing conversation, meaning every user (human), tool
  and earlier AI message in the request, AI tool-call arguments included, goes
  through `client.protect(...)`. Only the request sent to the model is badged.
  The agent state and checkpoints keep the real text. The system prompt is not
  changed.
- The AI message in the model's response is restored with
  `restore(text, placeholders)`, on its text and its tool-call arguments, before
  the agent, its tools or the caller see it.
- Typed structured output (`structured_response` from a Pydantic model or a
  dataclass in `response_format`) is restored too, and stays badged if its class
  rejects the real values.
- The placeholder map exists only inside that one model call. It is never put in
  agent state, a store, a log or a checkpoint, and nothing is kept on the
  middleware object or shared between calls, runs or threads. A follow-up on the
  same thread (with a checkpointer) is protected from scratch, earlier AI
  answers included, so it sends no real details to the model and placeholder
  numbers cannot clash with earlier turns.
- The API takes at most 20,000 characters per call. When the conversation is
  longer, the middleware makes one protect call per batch of at most 20,000
  characters. A single message text over 20,000 characters is split first: at a
  blank line, else a line break, else other whitespace, never inside a word. The
  whitespace at a split point is kept as it was and is not sent. Each piece or
  batch is one billed call. A detail cut across a split point may be missed
  (pseudonymisation, not anonymity). Each call numbers placeholders from 1, so a
  name that means a different detail in a later call is renamed, for example
  `[PERSON_1_r2]`: every name the model sees means one detail. The same detail keeps its badge across batches: if a later batch
  finds a detail already badged with the same type, it reuses that badge.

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

Every model call protects, and bills, the whole conversation again. An agent
that calls tools makes several model calls per turn, and a long thread sends
more text each turn, so long agent threads cost more per turn. A long message
costs one call per 20,000 characters on every model call.

## Limits

- Python only. A JS version is a separate piece of work.
- Only the agent's own model call is protected. Middleware that calls a model
  of its own (summarization, for example) sends the real text to that model.
- The restore is an exact match: the model must keep placeholders as written.
- Under `ainvoke`, a sync `OpamiProtect` client runs in a worker thread; an
  `AsyncOpamiProtect` client is awaited.
- Texts are joined with the fixed line `§§ message break §§`; a message that
  contains that line is refused.
<!-- r63-live-check -->
- Batch separator checked against the live API on 2026-12-05: 20/20 samples came back unchanged (opami-protect 0.1.0, langchain-opami 0.1.0).
<!-- /r63-live-check -->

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
