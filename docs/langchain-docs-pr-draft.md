# Draft: LangChain docs PR (not opened; for Greg to review)

Do not open until Greg says go. It needs `langchain-opami` published on PyPI first.

**Target:** the LangChain docs repo (`langchain-ai/docs`), the Python integrations
page for agent middleware. Check the current path and template when opening.

**Title:** Add Opami Protect to agent middleware integrations

**Body:**

This adds `langchain-opami`, a community middleware package, to the list of
middleware integrations.

`OpamiProtectMiddleware` is an `AgentMiddleware` that hides private data from
the model with Opami Protect and puts it back in the answer:

- `wrap_model_call` sends the whole outgoing conversation (user, tool and
  earlier AI messages) through Opami Protect for each model call and replaces
  the text with placeholders (for example `[PERSON_1]`) in the request only. The
  agent state and checkpoints keep the real text.
- The AI message in the response is restored before the agent, its tools or the
  caller see it.
- The placeholder map lives only inside one model call; it is never stored in
  state or a checkpoint. A follow-up on the same thread is protected again from
  scratch, earlier AI answers included.
- Conversations and single messages over 20,000 characters are protected in several calls.
- `text` and `text-plain` blocks (with their `title` and `context`) are
  protected; image, audio and video pass through, so text inside media is not
  protected. Any other block raises before the model call unless
  `allow_unprotected_blocks=True`.
- Put it last in the `middleware` list, so it wraps the model call most closely.
- Every model call protects, and bills, the whole conversation again, so long
  agent threads cost more per turn.

```bash
pip install langchain-opami
```

```python
from langchain.agents import create_agent
from langchain_opami import OpamiProtectMiddleware

agent = create_agent(
    "openai:gpt-6-luna",
    tools=[...],
    middleware=[OpamiProtectMiddleware()],  # reads OPAMI_API_KEY
)
```

Needs Python 3.11+, LangChain 1.x and an Opami Protect API key. Placeholders are
pseudonymisation, not anonymity.

Package: https://pypi.org/project/langchain-opami/
Source: https://github.com/opamiai/langchain-opami
Licence: MIT.

**Checklist for the day it is opened**
- [ ] Package is on PyPI and the repo is public.
- [ ] Model name in the snippet is current.
- [ ] Page path and format match LangChain's current contribution guide.
