# langchain-opami

Opami Protect middleware for LangChain agents. It hides private data before the
model call and puts the real details back in the answer.

> **Status: built locally, not published.** It is not on PyPI yet.

## Placeholders are pseudonymisation, not anonymity

The model sees placeholders such as `[PERSON_1]` instead of names, emails and
other private details. Anything Opami Protect misses stays in the text, and the
rest of the text can still point to a person. Treat the placeholder map and the
restored answer like the original text.

## Install

Needs Python 3.11+ and LangChain 1.x. From a checkout of this repo:

```bash
pip install .
export OPAMI_API_KEY=...
```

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

`OpamiProtectMiddleware(client=None, *, apply_to_input=True,
apply_to_tool_results=True, **protect_options)`. Pass your own
`opami_protect.OpamiProtect` client as `client`. Other keyword options, such as
`exclude=["email"]`, go to `client.protect(...)` on every call. (`protect` takes
`model`, `exclude` and `idempotency_key` in `opami-protect` 0.1; for replace mode
call `client.detect(output="replace")` yourself, it has no restore.)

## What it does

- `before_model`: one `client.protect(...)` call per model call. It replaces the
  text of user (human) and tool messages that the model has not seen yet with the
  badged text. Only badged text reaches the model. The system prompt is not
  changed.
- `after_model`: `restore(text, placeholders)` on the AI message's text and on its
  tool-call arguments, so the agent, its tools and the caller see the real
  details. Before the next model call, the real details in earlier AI messages
  are badged again locally, so the model never sees them.
- The placeholder map is kept in agent state for one run. It is reset when the
  run starts and cleared when it ends. It is not written to a store or a log,
  nothing is kept on the middleware object, and nothing is shared between runs.
  The map is in a checkpoint only while a run is in progress.
- Each protect call numbers placeholders from 1. If a later call (a tool result,
  say) reuses a name for a different detail, the new one is renamed, for example
  `[PERSON_1_r2]`, so every name in a run means one detail.
- If Opami Protect changes the boundaries between the texts of one call, the
  middleware raises `OpamiProtectError` and sends nothing to the model.

## Limits

- Python only. A JS version is a separate piece of work.
- Runs per thread: with a checkpointer, AI messages from an earlier run were
  restored when that run ended, and the map is gone, so they cannot be badged
  again. Start each run without earlier AI messages that hold real details, or do
  not persist them.
- The restore is an exact match: the model must keep placeholders as written.
- The hooks are sync and use the sync client. `ainvoke` runs them in a thread.

## Develop

```bash
pip install ".[test]"
pytest
```

Tests use a mocked Opami API and a mocked chat model. They need no keys.

Licence: MIT.
