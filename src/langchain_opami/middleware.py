"""OpamiProtectMiddleware: hide private data from the model, put it back in the answer.

Placeholders are pseudonymisation, not anonymity: anything Opami Protect misses
stays in the text, and the rest of the text can still identify a person.
"""

import asyncio
import dataclasses
import inspect
import re
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    ChatMessage,
    FunctionMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from opami_protect import OpamiProtect, Placeholder, restore
from pydantic import BaseModel

from langchain_opami._split import MAX_CHARS, OpamiProtectError, split_text

# Protect options the middleware cannot honour, with the reason for each. Same set
# as REFUSED_OPTIONS in langchain-opami-js (src/index.js), in Python spelling.
REFUSED_OPTION_REASONS: dict[str, str] = {
    "output": "the middleware can only restore placeholders, so replace mode would send fake "
    "details to the caller as if they were real",
    "seed": "one seed would make every protect call of a run share the same fakes or tokens",
    "locale": "locale only shapes the fakes of replace mode, which the middleware never uses",
    "idempotency_key": "it makes several protect calls, and the API refuses a key that is "
    "reused; the client makes a new key for each call",
    "text": "the middleware sets the text of each call itself",
}
REFUSED_OPTIONS: tuple[str, ...] = tuple(REFUSED_OPTION_REASONS)

# Joins texts in one protect call. Fixed words only: no digit, no hex run, no brackets and
# no brand word, because the live API badged the earlier random "[[opami-<hex>]]" line (T-116).
BATCH_SEPARATOR = "\n§§ message break §§\n"

# Block types that carry no text for the model to read; they pass through untouched.
_MEDIA_TYPES = frozenset({"image", "image_url", "audio", "input_audio", "video"})
# Block types whose "text" field is protected.
_TEXT_TYPES = frozenset({"text", "text-plain"})
# String fields of a text block that providers copy into the model request.
_META_KEYS = ("title", "context")
# Keys of an AI content block that hold tool-call arguments.
_ARGS_KEYS = ("input", "args")

# Where a text sits: (message index, field, path inside that field).
_Path = tuple[str | int, ...]
_Slot = tuple[int, str, _Path]


def _replace_all(text: str, mapping: dict[str, str]) -> str:
    """One-pass, longest-key-first replacement; replaced text is never rescanned."""
    if not mapping or not text:
        return text
    pattern = re.compile(
        "|".join(re.escape(k) for k in sorted(mapping, key=lambda k: (-len(k), k)))
    )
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


def _restore_structured(value: Any, fn: Callable[[str], str]) -> Any:
    """Restore the strings of a typed structured response, keeping its class.

    A Pydantic instance goes through ``model_dump`` and ``model_validate`` on its own
    class. A dataclass instance is rebuilt on its own class: ``init=True`` fields go
    to the constructor, ``init=False`` fields are set afterwards. If the rebuild
    raises anything (a validator rejects the real values, say), the original badged
    object is returned.
    """
    try:
        if isinstance(value, BaseModel):
            return type(value).model_validate(_map_value(value.model_dump(), fn))
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return _rebuild_dataclass(value, fn)
    except Exception:
        return value
    return value


def _restore_field(value: Any, fn: Callable[[str], str]) -> Any:
    if isinstance(value, BaseModel):
        return type(value).model_validate(_map_value(value.model_dump(), fn))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _rebuild_dataclass(value, fn)
    if isinstance(value, list):
        return [_restore_field(v, fn) for v in value]
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(_restore_field(v, fn) for v in value)
    if isinstance(value, dict):
        return {k: _restore_field(v, fn) for k, v in value.items()}
    return _map_value(value, fn)


def _rebuild_dataclass(obj: Any, fn: Callable[[str], str]) -> Any:
    fields = dataclasses.fields(obj)
    init = {f.name: _restore_field(getattr(obj, f.name), fn) for f in fields if f.init}
    rebuilt = type(obj)(**init)
    for f in fields:
        if not f.init and hasattr(obj, f.name):
            object.__setattr__(rebuilt, f.name, _restore_field(getattr(obj, f.name), fn))
    return rebuilt


def _map_content(content: Any, fn: Callable[[str], str]) -> Any:
    """Apply ``fn`` to the text and tool-call arguments of a message content."""
    if isinstance(content, str):
        return fn(content)
    if not isinstance(content, list):
        return content
    blocks: list[Any] = []
    for block in content:
        if isinstance(block, str):
            blocks.append(fn(block))
        elif (
            isinstance(block, dict)
            and block.get("type") in _TEXT_TYPES
            and isinstance(block.get("text"), str)
        ):
            blocks.append({**block, "text": fn(block["text"])})
        elif isinstance(block, dict) and any(isinstance(block.get(k), dict) for k in _ARGS_KEYS):
            blocks.append(
                {
                    k: (_map_value(v, fn) if k in _ARGS_KEYS and isinstance(v, dict) else v)
                    for k, v in block.items()
                }
            )
        else:
            blocks.append(block)
    return blocks


def _leaves(value: Any, path: _Path) -> list[tuple[_Path, str]]:
    """Every non-blank string inside a JSON-like value, with its path."""
    if isinstance(value, str):
        return [(path, value)] if value.strip() else []
    out: list[tuple[_Path, str]] = []
    if isinstance(value, list):
        for i, v in enumerate(value):
            out += _leaves(v, (*path, i))
    elif isinstance(value, dict):
        for k, v in value.items():
            out += _leaves(v, (*path, k))
    return out


def _text_block_slots(j: int, block: dict[str, Any]) -> list[tuple[_Path, str]]:
    """The text of a text block, plus its ``title`` and ``context`` strings (top
    level, ``extras`` or ``metadata``), because providers copy them into the request."""
    slots: list[tuple[_Path, str]] = []
    if block["text"].strip():
        slots.append(((j, "text"), block["text"]))
    for key in _META_KEYS:
        if isinstance(block.get(key), str) and block[key].strip():
            slots.append(((j, key), block[key]))
    for holder in ("extras", "metadata"):
        inner = block.get(holder)
        if isinstance(inner, dict):
            for key in _META_KEYS:
                if isinstance(inner.get(key), str) and inner[key].strip():
                    slots.append(((j, holder, key), inner[key]))
    return slots


def _input_slots(content: Any, allow_unprotected: bool) -> list[tuple[_Path, str]]:
    """The texts of a user or tool message content that must be protected.

    Plain strings and text blocks (``text``, ``text-plain``) are protected. Media
    blocks pass through. Any other block could carry text that would reach the
    model unbadged, so it raises OpamiProtectError unless ``allow_unprotected``.
    """
    if isinstance(content, str):
        return [((), content)] if content.strip() else []
    slots: list[tuple[_Path, str]] = []
    if isinstance(content, list):
        for j, block in enumerate(content):
            if isinstance(block, str):
                if block.strip():
                    slots.append(((j,), block))
            elif (
                isinstance(block, dict)
                and block.get("type") in _TEXT_TYPES
                and isinstance(block.get("text"), str)
            ):
                slots += _text_block_slots(j, block)
            elif isinstance(block, dict) and block.get("type") in _MEDIA_TYPES:
                continue
            elif not allow_unprotected:
                kind = block.get("type") if isinstance(block, dict) else type(block).__name__
                raise OpamiProtectError(
                    f"Cannot protect a content block of type {kind!r}; refusing to send it to "
                    "the model. Pass allow_unprotected_blocks=True to let such blocks "
                    "through unbadged."
                )
    return slots


def _ai_slots(content: Any) -> list[tuple[_Path, str]]:
    """The texts of an AI message content that must be protected: plain strings,
    text blocks and tool-call arguments (``input``/``args``). Other AI blocks, such
    as reasoning, are never restored, so they still hold only badged text."""
    if isinstance(content, str):
        return [((), content)] if content.strip() else []
    slots: list[tuple[_Path, str]] = []
    if isinstance(content, list):
        for j, block in enumerate(content):
            if isinstance(block, str):
                if block.strip():
                    slots.append(((j,), block))
            elif (
                isinstance(block, dict)
                and block.get("type") in _TEXT_TYPES
                and isinstance(block.get("text"), str)
            ):
                slots += _text_block_slots(j, block)
            elif isinstance(block, dict):
                for key in _ARGS_KEYS:
                    if isinstance(block.get(key), dict):
                        slots += _leaves(block[key], (j, key))
    return slots


def _set_in(node: Any, path: _Path, text: str) -> Any:
    """A copy of ``node`` with the string at ``path`` replaced by ``text``."""
    if not path:
        return text
    head, rest = path[0], path[1:]
    if isinstance(node, list):
        copy = list(node)
        copy[head] = _set_in(node[head], rest, text)  # type: ignore[index]
        return copy
    return {**node, head: _set_in(node[head], rest, text)}


def _suffixed(name: str, n: int) -> str:
    if name and name[-1] in "]>)}":
        return f"{name[:-1]}_r{n}{name[-1]}"
    return f"{name}_r{n}"


_BRACKETS = {"[": "]", "<": ">", "(": ")", "{": "}"}


def _badge_type(name: str) -> str:
    """The type part of a badge name: ``[PERSON_1_r2]`` gives ``PERSON``.

    One outer bracket pair is removed, then a trailing ``_r<digits>``, then a trailing
    ``_<digits>``. A name with no number is its own type.
    """
    if len(name) >= 2 and _BRACKETS.get(name[0]) == name[-1]:
        name = name[1:-1]
    name = re.sub(r"_r\d+$", "", name)
    return re.sub(r"_\d+$", "", name)


def _conflicting_reuses(
    first: dict[str, str], renames: dict[str, str], reuses: Iterable[str]
) -> set[str]:
    """Names in ``reuses`` whose target is the final name of another name with other text.

    ``renames[N]`` is the target of reuse ``N``. The final name of ``K`` is
    ``renames.get(K, K)``. A swap such as ``{[PERSON_1]: [PERSON_1_r2], [PERSON_2]:
    [PERSON_1]}`` is not a conflict, because ``[PERSON_1]`` no longer ends up as itself.
    """
    final = {k: renames.get(k, k) for k in first}
    return {
        n
        for n in reuses
        if any(k != n and final[k] == renames[n] and first[k] != first[n] for k in first)
    }


class OpamiProtectMiddleware(AgentMiddleware):
    """Hide private data from the model with Opami Protect, and put it back in the answer.

    ``wrap_model_call`` protects the whole request for each model call: the text
    of every user, tool and earlier AI message is sent to ``client.protect(...)``
    (one call per 20,000 characters) and replaced with the badged text in the
    request only. The agent state and checkpoints keep the real text. The AI
    message in the response is restored with ``restore(text, placeholders)``
    before the agent, its tools or the caller see it.

    The placeholder map exists only inside that one model call. It is not put in
    agent state, a store, a log or a checkpoint, and nothing is shared between
    calls or runs. Placeholders are pseudonymisation, not anonymity.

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
            example ``exclude=["email"]`` or ``model=...``. These are refused
            with ``ValueError`` at construction, whatever their value: ``output``
            (only placeholders can be restored), ``seed`` (it would repeat across
            calls), ``locale`` (it only shapes replace mode), ``idempotency_key``
            (one key cannot be reused across calls) and ``text`` (the middleware
            sets it).
    """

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
        for name in REFUSED_OPTIONS:
            if name in protect_options:
                raise ValueError(
                    f"{name} cannot be set on the middleware: {REFUSED_OPTION_REASONS[name]}."
                )
        self._client = client if client is not None else OpamiProtect()
        self._apply_to_input = apply_to_input
        self._apply_to_tool_results = apply_to_tool_results
        self._allow_unprotected = allow_unprotected_blocks
        self._options = dict(protect_options)

    # 1. Find the texts to protect.

    def _slots(self, messages: list[AnyMessage]) -> list[tuple[_Slot, str]]:
        slots: list[tuple[_Slot, str]] = []
        for i, m in enumerate(messages):
            if isinstance(m, AIMessage):
                slots += [((i, "content", p), t) for p, t in _ai_slots(m.content)]
                for k, call in enumerate(m.tool_calls):
                    slots += [
                        ((i, "tool_calls", p), t) for p, t in _leaves(call.get("args"), (k, "args"))
                    ]
            elif isinstance(m, SystemMessage):
                continue  # the system prompt is not changed
            elif isinstance(m, HumanMessage) or (isinstance(m, ChatMessage) and m.role == "user"):
                if self._apply_to_input:
                    slots += [
                        ((i, "content", p), t)
                        for p, t in _input_slots(m.content, self._allow_unprotected)
                    ]
            elif isinstance(m, (ToolMessage, FunctionMessage)):
                if self._apply_to_tool_results:
                    slots += [
                        ((i, "content", p), t)
                        for p, t in _input_slots(m.content, self._allow_unprotected)
                    ]
            else:
                # Any other message (ChatMessage with another role, a custom type)
                # reaches the model too, so it is always protected.
                slots += [
                    ((i, "content", p), t)
                    for p, t in _input_slots(m.content, self._allow_unprotected)
                ]
        return slots

    @staticmethod
    def _batches(texts: list[str]) -> tuple[str, list[list[int]]]:
        """The fixed delimiter, and the texts' indexes grouped into batches of at most
        MAX_CHARS characters, delimiters included. A text that contains the delimiter is
        refused, since a fixed line cannot be redrawn. The texts
        are the pieces made by split_text, so none is over MAX_CHARS; the check below
        stays as defence."""
        for t in texts:
            if len(t) > MAX_CHARS:
                raise OpamiProtectError(
                    f"A message text is {len(t)} characters long; Opami Protect takes at most "
                    f"{MAX_CHARS} characters per call. Refusing to send it to the model."
                )
        separator = BATCH_SEPARATOR
        if any(separator in t for t in texts):
            raise OpamiProtectError(
                "A message text contains the line Opami Protect uses to join messages "
                "(§§ message break §§). Refusing to send it to the model."
            )
        batches: list[list[int]] = []
        size = 0
        for n, t in enumerate(texts):
            if batches and size + len(separator) + len(t) <= MAX_CHARS:
                batches[-1].append(n)
                size += len(separator) + len(t)
            else:
                batches.append([n])
                size = len(t)
        return separator, batches

    @staticmethod
    def _pieces(texts: list[str]) -> tuple[list[str], list[list[tuple[int | None, str]]]]:
        """Split every slot text. Returns the pieces to send (``""`` is never sent), and
        for each slot its ``(piece index or None, separator)`` pairs for rejoining."""
        pieces: list[str] = []
        layout: list[list[tuple[int | None, str]]] = []
        for text in texts:
            parts: list[tuple[int | None, str]] = []
            for piece, sep in split_text(text):
                if piece:
                    parts.append((len(pieces), sep))
                    pieces.append(piece)
                else:
                    parts.append((None, sep))
            layout.append(parts)
        return pieces, layout

    @staticmethod
    def _rejoin(layout: list[list[tuple[int | None, str]]], badged: list[str | None]) -> list[str]:
        """One badged text per slot: the badged pieces with their verbatim separators."""
        return [
            "".join(("" if n is None else badged[n] or "") + sep for n, sep in parts)
            for parts in layout
        ]

    # 2. Badge the request with one batch result at a time.

    def _apply(
        self,
        separator: str,
        batch: list[int],
        result: Any,
        placeholders: list[dict[str, str]],
        badged: list[str | None],
    ) -> list[dict[str, str]]:
        parts = result.text.split(separator)
        if len(parts) != len(batch):
            raise OpamiProtectError(
                "Opami Protect changed the message boundaries; refusing to send the "
                "messages to the model."
            )
        placeholders, renames = self._merge(placeholders, result.placeholders)
        for n, part in zip(batch, parts, strict=False):
            badged[n] = _replace_all(part, renames)
        return placeholders

    @staticmethod
    def _badged_request(
        request: ModelRequest, slots: list[tuple[_Slot, str]], badged: list[str]
    ) -> ModelRequest:
        fields: dict[tuple[int, str], Any] = {}
        messages = request.messages
        for ((i, field, path), _text), new in zip(slots, badged, strict=False):
            key = (i, field)
            if key not in fields:
                fields[key] = getattr(messages[i], field)
            fields[key] = _set_in(fields[key], path, new)
        updates: dict[int, dict[str, Any]] = {}
        for (i, field), value in fields.items():
            updates.setdefault(i, {})[field] = value
        new_messages = [
            m.model_copy(update=updates[i]) if i in updates else m for i, m in enumerate(messages)
        ]
        return request.override(messages=new_messages)

    # 3. Restore the response.

    @staticmethod
    def _restored(response: Any, placeholders: list[dict[str, str]]) -> Any:
        if isinstance(response, AIMessage):
            response = ModelResponse(result=[response])
        if not placeholders or not isinstance(response, ModelResponse):
            return response

        def fn(text: str) -> str:
            return restore(text, placeholders)

        result: list[BaseMessage] = []
        for m in response.result:
            update: dict[str, Any] = {}
            if isinstance(m, (AIMessage, ToolMessage)):
                content = _map_content(m.content, fn)
                if content != m.content:
                    update["content"] = content
            if isinstance(m, AIMessage) and m.tool_calls:
                calls = [{**c, "args": _map_value(c["args"], fn)} for c in m.tool_calls]
                if calls != list(m.tool_calls):
                    update["tool_calls"] = calls
            result.append(m.model_copy(update=update) if update else m)
        structured = response.structured_response
        if isinstance(structured, (str, list, dict)):
            structured = _map_value(structured, fn)
        else:
            structured = _restore_structured(structured, fn)
        return dataclasses.replace(response, result=result, structured_response=structured)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> Any:
        slots = self._slots(request.messages)
        if not slots:
            return handler(request)
        texts, layout = self._pieces([t for _slot, t in slots])
        separator, batches = self._batches(texts)
        placeholders: list[dict[str, str]] = []
        badged: list[str | None] = [None] * len(texts)
        for batch in batches:
            result = self._client.protect(separator.join(texts[n] for n in batch), **self._options)
            placeholders = self._apply(separator, batch, result, placeholders, badged)
        response = handler(self._badged_request(request, slots, self._rejoin(layout, badged)))
        return self._restored(response, placeholders)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> Any:
        slots = self._slots(request.messages)
        if not slots:
            return await handler(request)
        texts, layout = self._pieces([t for _slot, t in slots])
        separator, batches = self._batches(texts)
        placeholders: list[dict[str, str]] = []
        badged: list[str | None] = [None] * len(texts)
        for batch in batches:
            joined = separator.join(texts[n] for n in batch)
            if inspect.iscoroutinefunction(getattr(self._client, "protect", None)):
                result = await self._client.protect(joined, **self._options)  # type: ignore[misc]
            else:
                result = await asyncio.to_thread(self._client.protect, joined, **self._options)
            placeholders = self._apply(separator, batch, result, placeholders, badged)
        response = await handler(self._badged_request(request, slots, self._rejoin(layout, badged)))
        return self._restored(response, placeholders)

    @staticmethod
    def _merge(
        existing: list[dict[str, str]], new: list[Placeholder]
    ) -> tuple[list[dict[str, str]], dict[str, str]]:
        """Add one protect call's placeholders to the model call's map.

        Each protect call numbers its placeholders from 1, so a name can stand for
        a different detail in a later batch. The first entry per name gives its text
        (as in ``restore``).

        Reuse: an index ``(badge type, text) -> name`` is built from ``existing``
        only, in insertion order, so the earliest entry wins. A new name with the
        same type and text as an indexed name is renamed to it and no entry is added:
        the same detail keeps its badge across batches. If the indexed name is the
        name itself, it is kept.

        Guard: a reuse is dropped when its target is the final name of another name
        in this call with a different text (``_conflicting_reuses``); that name then
        follows the rule below. Otherwise a new name is added, a name with the same
        text keeps its name, and a name with a different text is renamed in the new
        text with the lowest free ``_rN`` (``[PERSON_1]`` becomes ``[PERSON_1_r2]``),
        so that every name the model sees means one detail.
        """
        first: dict[str, str] = {}
        entries: dict[str, dict[str, str]] = {}
        for p in new:
            if p.placeholder not in first:
                first[p.placeholder] = p.text
                entries[p.placeholder] = dataclasses.asdict(p)
        merged = list(existing)
        prior = {e["placeholder"]: e["text"] for e in existing}
        index: dict[tuple[str, str], str] = {}
        for name, text in prior.items():
            index.setdefault((_badge_type(name), text), name)
        taken = set(prior) | set(first)
        renames: dict[str, str] = {}

        def plain(name: str) -> None:
            current = prior.get(name)
            if current is None:
                merged.append(entries[name])
            elif current != first[name]:
                n = 2
                while _suffixed(name, n) in taken:
                    n += 1
                renamed = _suffixed(name, n)
                taken.add(renamed)
                renames[name] = renamed
                merged.append({**entries[name], "placeholder": renamed})

        reuses: list[str] = []
        for name, text in first.items():
            target = index.get((_badge_type(name), text))
            if target is None:
                plain(name)
            elif target != name:
                renames[name] = target
                reuses.append(name)
        for name in sorted(_conflicting_reuses(first, renames, reuses), key=reuses.index):
            del renames[name]
            plain(name)
        return merged, renames
