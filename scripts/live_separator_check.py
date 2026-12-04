"""Manual check: the batch separator comes back unchanged from the live Opami Protect API (R-63).

Run it with a real key, before a release. It costs 20 detect calls and is not part of the tests:

    OPAMI_API_KEY=... uv run python scripts/live_separator_check.py [--record]

It never prints the key, the response text or any detected text.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
README = HERE.parent / "README.md"
TOOL_TEXTS: list[str] = json.loads((HERE / "tool_texts.json").read_text(encoding="utf-8"))

# The SB-3 ticket, exactly.
TICKET = (
    "👋 Ana Silva from Lusomar says her tax number 123 456 789 is wrong on "
    "invoice 2041. She wrote from ana.silva@lusomar.example and wants "
    "Bruno Costa to call her. Ana also asked Marta Reis to join."
)

START_MARK = "<!-- r63-live-check -->"
END_MARK = "<!-- /r63-live-check -->"


def language(i: int) -> str:
    return "en" if i < 10 else "pt"


def check_sample(result: Any, separator: str, sep_start: int) -> str | None:
    """None when the sample passes, else the reason it failed."""
    sep_end = sep_start + len(separator)
    for d in result.detections:
        if d.start < sep_end and d.end > sep_start:
            return f"{d.type} overlaps the separator (start {d.start}, end {d.end})"
    if len(result.placeholder_text.split(separator)) != 2:
        return "separator changed in placeholder_text"
    return None


def refusal() -> str | None:
    if not os.environ.get("OPAMI_API_KEY"):
        return "OPAMI_API_KEY is not set. Set it to a real key and run again."
    if "OPAMI_BASE_URL" in os.environ:
        return (
            "OPAMI_BASE_URL is set. This check only means something against the live API: "
            "unset it and run again."
        )
    if os.environ.get("CI"):
        return "This is a manual check and must not run in CI (R-27)."
    return None


def record(line: str) -> None:
    text = README.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START_MARK) + r"\n.*?\n" + re.escape(END_MARK), re.DOTALL)
    if not pattern.search(text):
        print(f"README.md has no {START_MARK} block; nothing recorded.")
        return
    block = f"{START_MARK}\n{line}\n{END_MARK}"
    README.write_text(pattern.sub(lambda _: block, text, count=1), encoding="utf-8")
    print("Recorded in README.md.")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    message = refusal()
    if message:
        print(message)
        return 2

    import opami_protect
    from opami_protect import OpamiProtect

    from langchain_opami import __version__ as package_version
    from langchain_opami.middleware import OpamiProtectMiddleware

    client = OpamiProtect(api_key=os.environ["OPAMI_API_KEY"])
    passed = 0
    for i, tool_text in enumerate(TOOL_TEXTS):
        separator = OpamiProtectMiddleware._batches([TICKET, tool_text])[0]
        text = TICKET + separator + tool_text
        try:
            result = client.detect(text, output="placeholders")
        except Exception as error:
            print(f"#{i:02d} {language(i)} ERROR {type(error).__name__} at sample {i}")
            return 1
        reason = check_sample(result, separator, len(TICKET))
        if reason is None:
            passed += 1
            print(f"#{i:02d} {language(i)} PASS")
        else:
            print(f"#{i:02d} {language(i)} FAIL {reason}")

    today = datetime.date.today().isoformat()
    sdk = opami_protect.__version__
    print(
        f"R-63 live separator check: {passed}/{len(TOOL_TEXTS)} passed, {today}, "
        f"opami-protect {sdk}, langchain-opami {package_version}"
    )
    if passed != len(TOOL_TEXTS):
        return 1
    if "--record" in args:
        record(
            f"- Batch separator checked against the live API on {today}: 20/20 samples came "
            f"back unchanged (opami-protect {sdk}, langchain-opami {package_version})."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
