"""Logic of scripts/live_separator_check.py against stubs. No network."""

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOL_TEXTS_SHA256 = "270de43d74ed503d51b167adce7bc2e4f273640700665dab1c73b2e94a738e73"

# The SB-3 ticket: three source lines, joined with no newline.
SB3_TICKET = (
    "👋 Ana Silva from Lusomar says her tax number 123 456 789 is wrong on "
    "invoice 2041. She wrote from ana.silva@lusomar.example and wants "
    "Bruno Costa to call her. Ana also asked Marta Reis to join."
)

SEP = "\n[[opami-0123456789abcdef]]\n"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "live_separator_check", ROOT / "scripts" / "live_separator_check.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load_script()
SEP_START = len(script.TICKET)


def result(placeholder_text: str, *detections: tuple[str, int, int]) -> Any:
    return SimpleNamespace(
        placeholder_text=placeholder_text,
        detections=[SimpleNamespace(type=t, start=s, end=e) for t, s, e in detections],
    )


def test_separator_kept_without_overlap_passes():
    ok = result("[PERSON_1] ticket" + SEP + "tool text", ("person", 3, 12))
    assert script.check_sample(ok, SEP, SEP_START) is None


def test_detection_overlapping_the_separator_fails():
    bad = result("x" + SEP + "y", ("email", SEP_START + 5, SEP_START + 20))
    reason = script.check_sample(bad, SEP, SEP_START)
    assert reason is not None
    assert "email" in reason and str(SEP_START + 5) in reason


def test_detection_touching_the_separator_edge_passes():
    edge = result("x" + SEP + "y", ("person", 0, SEP_START), ("id", SEP_START + len(SEP), 9999))
    assert script.check_sample(edge, SEP, SEP_START) is None


def test_altered_separator_fails():
    altered = result("x" + SEP.replace("0123", "[ID_1]") + "y")
    assert script.check_sample(altered, SEP, SEP_START) is not None


def test_main_refuses_when_base_url_is_set(monkeypatch, capsys):
    calls: list[Any] = []

    class Stub:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            calls.append(("init", args, kwargs))

        def detect(self, *args: Any, **kwargs: Any) -> Any:
            calls.append(("detect", args, kwargs))

    import opami_protect

    monkeypatch.setattr(opami_protect, "OpamiProtect", Stub)
    monkeypatch.setenv("OPAMI_API_KEY", "key-for-test")
    monkeypatch.setenv("OPAMI_BASE_URL", "http://localhost:1")
    monkeypatch.delenv("CI", raising=False)
    assert script.main([]) == 2
    assert calls == []
    assert "key-for-test" not in capsys.readouterr().out


@pytest.mark.parametrize("env", [{"OPAMI_API_KEY": ""}, {"CI": "true"}])
def test_main_refuses_without_key_or_in_ci(monkeypatch, env):
    monkeypatch.setenv("OPAMI_API_KEY", "key-for-test")
    monkeypatch.delenv("OPAMI_BASE_URL", raising=False)
    monkeypatch.delenv("CI", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert script.main([]) == 2


def test_tool_texts_counts_and_lengths():
    texts = script.TOOL_TEXTS
    assert len(texts) == 20
    assert [script.language(i) for i in range(20)].count("en") == 10
    assert [script.language(i) for i in range(20)].count("pt") == 10
    assert all(1_500 <= len(t) <= 4_000 for t in texts)
    assert sum(t.lstrip()[0] in "{[" for t in texts) >= 4
    assert sum("[[" in t or "<<<" in t for t in texts) >= 4


def test_tool_texts_file_is_the_shared_one():
    data = (ROOT / "scripts" / "tool_texts.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == TOOL_TEXTS_SHA256


def test_ticket_is_the_sb3_ticket():
    assert script.TICKET == SB3_TICKET
    assert script.TICKET.startswith("👋 ")
