"""Check the published langchain-opami package: the README example, run against the live API.

This is the README example with a stand-in chat model that answers with the text it received,
so no OpenAI key is needed. It calls the live Opami Protect API with OPAMI_API_KEY and costs a
few detect calls. registry-check.yml runs it by hand against a fresh install from PyPI:

    pip install langchain-opami
    OPAMI_API_KEY=... python -I registry_check.py

It prints only PASS or FAIL: <which assertion>, and the installed langchain-opami version.
It never prints the key or any text. Exit 0 on PASS, 1 on FAIL, 2 when OPAMI_API_KEY is not set.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
from typing import Any

# The SB-3 ticket, exactly (the same string as scripts/live_separator_check.py).
TICKET = (
    "👋 Ana Silva from Lusomar says her tax number 123 456 789 is wrong on "
    "invoice 2041. She wrote from ana.silva@lusomar.example and wants "
    "Bruno Costa to call her. Ana also asked Marta Reis to join."
)
NAME = "Ana Silva"
EMAIL = "ana.silva@lusomar.example"


def check() -> str | None:
    """None when every assertion holds, else the one that failed."""
    from langchain.agents import create_agent
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from langchain_opami import OpamiProtectMiddleware

    seen: list[str] = []

    class EchoChatModel(BaseChatModel):
        """Stand-in model: answers with the text of the last message it received."""

        @property
        def _llm_type(self) -> str:
            return "echo"

        def _generate(
            self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **_: Any
        ) -> ChatResult:
            seen.append(
                json.dumps([m.model_dump() for m in messages], default=str, ensure_ascii=False)
            )
            reply = AIMessage(content=str(messages[-1].text))
            return ChatResult(generations=[ChatGeneration(message=reply)])

        def bind_tools(self, tools: Any, **_: Any) -> Any:
            return self

    agent = create_agent(EchoChatModel(), tools=[], middleware=[OpamiProtectMiddleware()])
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": TICKET}]})
    except Exception as error:
        return f"the agent call raised {type(error).__name__}"

    sent = "\n".join(seen)
    if not seen:
        return "the stand-in model was never called"
    if NAME in sent:
        return "the stand-in model saw the name"
    if EMAIL in sent:
        return "the stand-in model saw the email"
    if "[PERSON_" not in sent:
        return "the stand-in model saw no [PERSON_ placeholder"
    answer = str(result["messages"][-1].text)
    if NAME not in answer:
        return "the final answer does not contain the name"
    if EMAIL not in answer:
        return "the final answer does not contain the email"
    return None


def main() -> int:
    if not os.environ.get("OPAMI_API_KEY"):
        print("OPAMI_API_KEY is not set. Set it to a real key and run again.")
        return 2
    failure = check()
    print("PASS" if failure is None else f"FAIL: {failure}")
    print(f"langchain-opami {importlib.metadata.version('langchain-opami')}")
    return 0 if failure is None else 1


if __name__ == "__main__":
    sys.exit(main())
