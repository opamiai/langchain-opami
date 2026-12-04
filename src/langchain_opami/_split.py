"""Split a long message text for the API's 20,000-character limit.

Private helper for ``OpamiProtectMiddleware``. Nothing here keeps state.
"""

import re

# The most characters the API takes in one call (len(): Unicode code points).
MAX_CHARS = 20_000

_WHITESPACE = re.compile(r"\s+")
_BLANK_LINE = re.compile(r"\r?\n[ \t]*\r?\n")
_TOO_LONG = (
    "A message text has more than 20,000 characters with no whitespace, so it cannot be "
    "split for Opami Protect. Refusing to send it to the model."
)


class OpamiProtectError(RuntimeError):
    """Raised when the middleware cannot guarantee that only badged text is sent."""


def split_text(text: str) -> list[tuple[str, str]]:
    """Split ``text`` into ``(piece, separator)`` pairs of at most ``MAX_CHARS`` per piece.

    ``"".join(piece + separator for piece, separator in pairs) == text`` always holds. A
    cut is made only at the start of a whole whitespace run that starts at or before
    ``pos + MAX_CHARS``: the last run holding a blank line, else the last run holding a
    line break, else the last run. The run is the separator, kept verbatim and never
    sent, so no word is cut. Raises ``OpamiProtectError`` (a fixed message with no text
    and no length) when a run of more than ``MAX_CHARS`` characters has no whitespace.
    """
    if len(text) <= MAX_CHARS:
        return [(text, "")]
    pairs: list[tuple[str, str]] = []
    pos = 0
    while len(text) - pos > MAX_CHARS:
        limit = pos + MAX_CHARS
        last: re.Match[str] | None = None
        last_newline: re.Match[str] | None = None
        last_blank: re.Match[str] | None = None
        for run in _WHITESPACE.finditer(text, pos):
            if run.start() > limit:
                break
            last = run
            value = run.group()
            if "\n" in value:
                last_newline = run
                if _BLANK_LINE.search(value):
                    last_blank = run
        chosen = last_blank or last_newline or last
        if chosen is None:
            raise OpamiProtectError(_TOO_LONG)
        pairs.append((text[pos : chosen.start()], chosen.group()))
        pos = chosen.end()
    if pos < len(text):
        pairs.append((text[pos:], ""))
    return pairs
