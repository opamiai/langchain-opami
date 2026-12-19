"""scripts/registry_check.py against the mocked Opami API. No network, no real keys."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
from conftest import _detect
from opami_protect import OpamiProtect

import langchain_opami.middleware

ROOT = Path(__file__).resolve().parent.parent


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "registry_check", ROOT / "scripts" / "registry_check.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load_script()


def _no_detections(request: httpx.Request) -> httpx.Response:
    """An API that finds nothing: the stand-in model gets the real text."""
    body = json.loads(request.content)
    data: dict[str, Any] = {
        "request_id": "req_test",
        "model": body["model"],
        "detections": [],
        "usage": {"characters": len(body["text"]), "cost_eur": "0.001"},
        "placeholder_text": body["text"],
        "placeholders": [],
    }
    if "labels" in body:
        data["labels"] = {"language": "en", "entries": body["labels"].get("entries", [])}
    return httpx.Response(200, json=data)


def use_transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    """Make OpamiProtectMiddleware() build its client on the mocked transport."""
    monkeypatch.setenv("OPAMI_API_KEY", "opk_test_key")
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        langchain_opami.middleware,
        "OpamiProtect",
        lambda: OpamiProtect(api_key="opk_test_key", _transport=transport),
    )


def assert_no_text(out: str) -> None:
    assert script.TICKET not in out
    for part in ("Ana", "Silva", "lusomar", "Bruno", "Marta", "123 456 789", "opk_test_key"):
        assert part not in out


def test_good_restore_passes(monkeypatch, capsys, api_calls):
    use_transport(monkeypatch, lambda request: _detect(request, api_calls))
    assert script.main() == 0
    out = capsys.readouterr().out
    assert out.splitlines() == [
        "PASS",
        f"langchain-opami {script.importlib.metadata.version('langchain-opami')}",
    ]
    assert len(api_calls) == 1
    assert_no_text(out)


def test_stand_in_seeing_the_name_fails(monkeypatch, capsys):
    use_transport(monkeypatch, _no_detections)
    assert script.main() == 1
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "FAIL: the stand-in model saw the name"
    assert out.splitlines()[1].startswith("langchain-opami ")
    assert_no_text(out)


def test_api_error_fails_without_text(monkeypatch, capsys):
    use_transport(
        monkeypatch,
        lambda request: httpx.Response(400, json={"error": {"code": "bad", "message": "x"}}),
    )
    assert script.main() == 1
    out = capsys.readouterr().out
    assert out.startswith("FAIL: the agent call raised ")
    assert_no_text(out)


def test_missing_key_exits_2(monkeypatch, capsys):
    monkeypatch.delenv("OPAMI_API_KEY", raising=False)
    assert script.main() == 2
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) == 1
    assert "OPAMI_API_KEY" in out


def test_ticket_is_the_live_check_ticket():
    from test_live_separator_check import SB3_TICKET

    assert script.TICKET == SB3_TICKET
