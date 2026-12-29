"""The package works with opami-protect 0.3: the range admits it and its replies are read."""

import json
import tomllib
from pathlib import Path
from typing import Any

import httpx
from conftest import ScriptedChatModel, _detect
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from opami_protect import OpamiProtect
from packaging.requirements import Requirement

from langchain_opami import OpamiProtectMiddleware

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_works_with_opami_protect_0_3():
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    requirements = [Requirement(line) for line in project["dependencies"]]
    (sdk,) = [r for r in requirements if r.name == "opami-protect"]
    assert sdk.specifier.contains("0.3.0")

    calls: list[dict[str, Any]] = []

    def detect(request: httpx.Request) -> httpx.Response:
        """The mocked API with the two fields SDK 0.3 reads: score and model_ms."""
        data = json.loads(_detect(request, calls).content)
        data["model_ms"] = 12
        for detection in data["detections"]:
            detection["score"] = 0.5
        return httpx.Response(200, json=data)

    client = OpamiProtect(api_key="opk_test_key", _transport=httpx.MockTransport(detect))
    model = ScriptedChatModel(replies=[AIMessage(content="I wrote to [PERSON_1].")])
    agent = create_agent(model, middleware=[OpamiProtectMiddleware(client)])
    # Over 20,000 characters, so the SDK merges the results of several calls.
    text = "Write to Ana Silva.\n\n" + "word " * 4_100 + "Ana Silva waits."

    state = agent.invoke({"messages": [("user", text)]})

    assert len(calls) > 1
    assert "Ana Silva" not in model.seen[0]
    assert state["messages"][-1].content == "I wrote to Ana Silva."
