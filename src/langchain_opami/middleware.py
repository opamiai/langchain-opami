"""OpamiProtectMiddleware: hide private data before the model call, restore it after.

Placeholders are pseudonymisation, not anonymity: anything Opami Protect misses
stays in the text, and the rest of the text can still identify a person.
"""

import dataclasses
import re
import secrets
from collections.abc import Callable
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime
from opami_protect import OpamiProtect, Placeholder, restore

# Block types that carry no text for the model to read; they pass through untouched.
_MEDIA_TYPES = frozenset({"image", "image_url", "audio", "input_audio", "video"})
# Block types whose "text" field is protected.
_TEXT_TYPES = frozenset({"text", "text-plain"})


class OpamiProtectError(RuntimeError):
    """Raised when the middleware cannot guarantee that only badged text is sent."""


class OpamiProtectState(AgentState[Any]):
    """Agent state plus the per-run placeholder map. Both fields are private and
    cleared when the run ends."""

    opami_placeholders: NotRequired[Annotated[list[dict[str, str]] | None, PrivateStateAttr]]
    opami_seen: NotRequired[Annotated[list[str] | None, PrivateStateAttr]]


def _replace_all(text: str, mapping: dict[str, str]) -> str:
    """One-pass, longest-key-first replacement; replaced text is never rescanned."""
    if not mapping or not text:
        return text
    pattern = re.compile("|".join(re.escape(k) for k in sorted(mapping, key=lambda k: (-len(k), k))))
    return pattern.sub(lambda m: mapping[m.group(0)], text)


def _map_value(value: Any, fn: Callable[[str], str]) -> Any:
    """Apply ``fn`` to every string inside a JSON-like value."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_map_value(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: _map_value(v, fn) for k, v in value.items()}
    return value


def _map_content(content: Any, fn: Callable[[str], str]) -> Any:
    """Apply ``fn`` to the text of a message content (a str or a list of blocks)."""
    if isinstance(content, str):
        return fn(content)
    if not isinstance(content, list):
        return content
    blocks: list[Any] = []
    for block in content:
        if isinstance(block, str):
            blocks.append(fn(block))
        elif isinstance(block, dict) and block.get("type") in _TEXT_TYPES and isinstance(block.get("text"), str):
            blocks.append({**block, "text": fn(block["text"])})
        elif isinstance(block, dict) and isinstance(block.get("input"), dict):
            blocks.append({**block, "input": _map_value(block["input"], fn)})
        else:
            blocks.append(block)
    return blocks


_META_KEYS = ("title", "context")
_Slot = tuple[int, tuple[str, ...]]


def _text_slots(content: Any, allow_unprotected: bool = False) -> list[tuple[_Slot | None, str]]:
    """The (slot, text) pairs of a content that should be protected.

    A slot is None for a plain string content, else (block index, key path).
    Text blocks (``text``, ``text-plain``) and plain strings are protected, and so
    are the ``title`` and ``context`` strings of a block (top level, ``extras`` or
    ``metadata``), because providers copy them into the model request. Media blocks
    pass through. Any other block could carry text that would reach the model
    unbadged, so it raises OpamiProtectError unless ``allow_unprotected`` is set.
    """
    if isinstance(content, str):
        return [(None, content)] if content.strip() else []
    slots: list[tuple[_Slot | None, str]] = []
    if isinstance(content, list):
        for j, block in enumerate(content):
            if isinstance(block, str):
                if block.strip():
                    slots.append(((j, ()), block))
            elif isinstance(block, dict) and block.get("type") in _TEXT_TYPES and isinstance(block.get("text"), str):
                if block["text"].strip():
                    slots.append(((j, ("text",)), block["text"]))
                for key in _META_KEYS:
                    if isinstance(block.get(key), str) and block[key].strip():
                        slots.append(((j, (key,)), block[key]))
                for holder in ("extras", "metadata"):
                    inner = block.get(holder)
                    if isinstance(inner, dict):
                        for key in _META_KEYS:
                            if isinstance(inner.get(key), str) and inner[key].strip():
                                slots.append(((j, (holder, key)), inner[key]))
            elif isinstance(block, dict) and block.get("type") in _MEDIA_TYPES:
                continue
            elif not allow_unprotected:
                kind = block.get("type") if isinstance(block, dict) else type(block).__name__
                raise OpamiProtectError(
                    f"Cannot protect a content block of type {kind!r}; refusing to send it to "
                    "the model. Pass allow_unprotected_blocks=True to let such blocks through unbadged."
                )
    return slots


def _set_path(node: dict[str, Any], path: tuple[str, ...], text: str) -> dict[str, Any]:
    if len(path) == 1:
        return {**node, path[0]: text}
    return {**node, path[0]: _set_path(node[path[0]], path[1:], text)}


def _set_slot(content: Any, slot: _Slot | None, text: str) -> Any:
    if slot is None:
        return text
    index, path = slot
    block = content[index]
    content[index] = text if isinstance(block, str) else _set_path(block, path, text)
    return content


def _suffixed(name: str, n: int) -> str:
    if name and name[-1] in "]>)}":
        return f"{name[:-1]}_r{n}{name[-1]}"
    return f"{name}_r{n}"


class OpamiProtectMiddleware(AgentMiddleware[OpamiProtectState, Any, Any]):
    """Hide private data from the model with Opami Protect, and put it back in the answer.

    ``before_model`` makes one ``client.protect(...)`` call for the user and tool
    messages the model has not seen yet and replaces their text with the badged
    text. ``after_model`` restores the real details in the AI message, so the
    agent, its tools and the caller see them. Before the next model call, the
    real details in earlier AI messages are badged again locally, so only badged
    text reaches the model.

    The placeholder map lives in the agent state for one run. It is reset when
    the run starts and cleared when it ends; nothing is kept on the middleware
    object or shared between runs. Placeholders are pseudonymisation, not
    anonymity.

    Args:
        client: An ``opami_protect.OpamiProtect`` client. Defaults to
            ``OpamiProtect()``, which reads ``OPAMI_API_KEY``.
        apply_to_input: Protect user (human) messages. Default True.
        apply_to_tool_results: Protect tool messages. Default True.
        allow_unprotected_blocks: Text blocks (``text``, ``text-plain``) are
            protected and image, audio and video blocks pass through. Any other
            block in a user or tool message raises ``OpamiProtectError`` before
            the model call, because it could carry real details. Set True to let
            such blocks reach the model unbadged. Default False.
        **protect_options: Passed to ``client.protect`` on every call, for
            example ``exclude=["email"]`` or ``model=...``.
    """

    state_schema = OpamiProtectState

    def __init__(
        self,
        client: OpamiProtect | None = None,
        *,
        apply_to_input: bool = True,
        apply_to_tool_results: bool = True,
        allow_unprotected_blocks: bool = False,
        **protect_options: Any,
    ) -> None:
        super().__init__()
        self._client = client if client is not None else OpamiProtect()
        self._apply_to_input = apply_to_input
        self._apply_to_tool_results = apply_to_tool_results
        self._allow_unprotected = allow_unprotected_blocks
        self._options = dict(protect_options)

    # Run boundaries: the map exists for one run only.

    def before_agent(self, state: OpamiProtectState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        return {"opami_placeholders": None, "opami_seen": None}

    def after_agent(self, state: OpamiProtectState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        return {"opami_placeholders": None, "opami_seen": None}

    def _wants(self, message: AnyMessage) -> bool:
        if isinstance(message, HumanMessage):
            return self._apply_to_input
        if isinstance(message, ToolMessage):
            return self._apply_to_tool_results
        return False

    def before_model(self, state: OpamiProtectState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        messages = list(state["messages"])
        placeholders = list(state.get("opami_placeholders") or [])
        seen = list(state.get("opami_seen") or [])
        changed: dict[int, AnyMessage] = {}

        # 1. Protect the messages the model has not seen yet, in one call.
        pending = [
            i for i, m in enumerate(messages) if self._wants(m) and (m.id is None or m.id not in seen)
        ]
        slots: list[tuple[int, _Slot | None, str]] = []
        for i in pending:
            for index, text in _text_slots(messages[i].content, self._allow_unprotected):
                slots.append((i, index, text))
        if slots:
            texts = [s[2] for s in slots]
            while True:  # a random delimiter that appears in none of the texts
                separator = f"\n[[opami-{secrets.token_hex(8)}]]\n"
                if not any(separator in t for t in texts):
                    break
            result = self._client.protect(separator.join(texts), **self._options)
            parts = result.text.split(separator)
            if len(parts) != len(slots):
                raise OpamiProtectError(
                    "Opami Protect changed the message boundaries; refusing to send the "
                    "messages to the model."
                )
            placeholders, renames = self._merge(placeholders, result.placeholders)
            contents: dict[int, Any] = {}
            for (i, index, _text), part in zip(slots, parts):
                content = contents.get(i)
                if content is None:
                    original = messages[i].content
                    content = original if isinstance(original, str) else list(original)
                contents[i] = _set_slot(content, index, _replace_all(part, renames))
            for i, content in contents.items():
                changed[i] = messages[i].model_copy(update={"content": content})
        for i in pending:
            if messages[i].id is not None:
                seen.append(messages[i].id)

        # 2. Badge again, locally, real details restored into earlier AI messages.
        if placeholders:
            hide = {}
            for p in placeholders:
                if p["text"]:
                    hide.setdefault(p["text"], p["placeholder"])
            for i, m in enumerate(messages):
                if not isinstance(m, AIMessage):
                    continue
                update: dict[str, Any] = {}
                content = _map_content(m.content, lambda t: _replace_all(t, hide))
                if content != m.content:
                    update["content"] = content
                if m.tool_calls:
                    calls = [
                        {**c, "args": _map_value(c["args"], lambda t: _replace_all(t, hide))}
                        for c in m.tool_calls
                    ]
                    if calls != list(m.tool_calls):
                        update["tool_calls"] = calls
                if update:
                    changed[i] = m.model_copy(update=update)

        if not changed and not slots:
            return {"opami_seen": seen} if pending else None
        return {
            "messages": list(changed.values()),
            "opami_placeholders": placeholders,
            "opami_seen": seen,
        }

    def after_model(self, state: OpamiProtectState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        placeholders = state.get("opami_placeholders")
        messages = state["messages"]
        if not placeholders or not messages or not isinstance(messages[-1], AIMessage):
            return None
        ai = messages[-1]
        update: dict[str, Any] = {}
        content = _map_content(ai.content, lambda t: restore(t, placeholders))
        if content != ai.content:
            update["content"] = content
        if ai.tool_calls:
            calls = [
                {**c, "args": _map_value(c["args"], lambda t: restore(t, placeholders))}
                for c in ai.tool_calls
            ]
            if calls != list(ai.tool_calls):
                update["tool_calls"] = calls
        if not update:
            return None
        return {"messages": [ai.model_copy(update=update)]}

    @staticmethod
    def _merge(
        existing: list[dict[str, str]], new: list[Placeholder]
    ) -> tuple[list[dict[str, str]], dict[str, str]]:
        """Add a call's placeholders to the run's map.

        Each protect call numbers its placeholders from 1, so a name can stand for
        a different detail in a later call. A clash is renamed in the new text
        (``[PERSON_1]`` becomes ``[PERSON_1_r2]``) so that every name in the run
        means one detail.
        """
        merged = list(existing)
        prior = {e["placeholder"]: e["text"] for e in existing}
        taken = set(prior) | {p.placeholder for p in new}
        renames: dict[str, str] = {}
        added: set[str] = set()
        for p in new:
            entry = dataclasses.asdict(p)
            current = prior.get(p.placeholder)
            if current is None:
                if p.placeholder not in added:  # the first entry wins, as in restore()
                    added.add(p.placeholder)
                    merged.append(entry)
            elif current != p.text:
                n = 2
                while _suffixed(p.placeholder, n) in taken:
                    n += 1
                renamed = _suffixed(p.placeholder, n)
                taken.add(renamed)
                renames[p.placeholder] = renamed
                merged.append({**entry, "placeholder": renamed})
        return merged, renames
