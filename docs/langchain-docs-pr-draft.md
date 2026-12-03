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

- `before_model` replaces the text of user and tool messages with badged text
  (for example `[PERSON_1]`) using one `protect` call per model call.
- `after_model` restores the real details in the AI message.
- The placeholder map lives in agent state for one run only.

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
