"""OpamiProtectMiddleware: hide private data from the model, put it back in the answer.

Placeholders are pseudonymisation, not anonymity: anything Opami Protect misses
stays in the text, and the rest of the text can still identify a person.
"""

import asyncio
import dataclasses
import hashlib
import inspect
import re
import threading
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from typing import Annotated, Any, NotRequired

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import (
    AgentState,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
)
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
from langgraph.config import get_config
from opami_protect import OpamiProtect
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
    "labels": "the middleware keeps the label table of each conversation itself; to start from a "
    "saved table use load_labels()",
}
REFUSED_OPTIONS: tuple[str, ...] = tuple(REFUSED_OPTION_REASONS)

# Joins texts in one protect call. Fixed words only: no digit, no hex run, no brackets and
# no brand word, because the live API badged the earlier random "[[opami-<hex>]]" line (T-116).
BATCH_SEPARATOR = "\n§§ message break §§\n"

# The conversations kept in memory, least recently used dropped beyond this many.
DEFAULT_MAX_CONVERSATIONS = 1_000
# The masked texts remembered per conversation (see _Conversation.masked).
MAX_MASKED_TEXTS = 2_000
# ... and at most this many characters of masked text per conversation, oldest dropped first.
MAX_MASKED_CHARS = 500_000
# The API's own limits for a label table: entries, bytes of entry text in all, bytes per entry.
MAX_TABLE_ENTRIES = 5_000
MAX_TABLE_BYTES = 256 * 1024
MAX_ENTRY_BYTES = 1_000
# The label the SDK issues: bracketed, upper-case type, number.
LABEL_RE = re.compile(
    r"^\[[A-Z][A-Z0-9_]*_[1-9][0-9]*\]$"
)  # Name of the graph state field that holds the label table when labels_in_state=True.
STATE_KEY = "opami_labels"
# The key of the runnable config's ``configurable`` that identifies a conversation, unless
# the developer names another one or passes a function (``conversation_key``).
DEFAULT_CONVERSATION_KEY = "thread_id"
# Store key of the conversation shared by runs with no id (``shared_conversation=True``).
# Stored ids always contain a colon, so this cannot collide with one.
_SHARED = "shared"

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


def _check_table_size(table: Mapping[str, Any]) -> None:
    """Fail closed when a label table is over the API's limits. Messages name no value."""
    entries = table.get("entries") or []
    size = sum(len(str(e.get("text", "")).encode("utf-8")) for e in entries)
    if len(entries) > MAX_TABLE_ENTRIES or size > MAX_TABLE_BYTES:
        raise OpamiProtectError(
            "The label table of this conversation is over the limit of the Opami API "
            f"({MAX_TABLE_ENTRIES} entries, {MAX_TABLE_BYTES // 1024} KiB of text), so it "
            "cannot be kept whole. Refusing to send the messages to the model. "
            "Start a new conversation (a new thread id, or forget() this one)."
        )


def _check_loaded_table(labels: Any) -> None:
    """Validate a table that an application loads. Rejects the whole table, naming no value."""
    if not isinstance(labels, Mapping):
        raise TypeError(f"labels must be a dict, not {type(labels).__name__}")
    entries = labels.get("entries") or []
    if not isinstance(entries, (list, tuple)):
        raise TypeError("labels.entries must be a list")
    if len(entries) > MAX_TABLE_ENTRIES:
        raise ValueError(f"labels has more than {MAX_TABLE_ENTRIES} entries")
    total = 0
    for i, e in enumerate(entries):
        if not isinstance(e, Mapping):
            raise TypeError(f"labels.entries[{i}] must be a dict")
        name, text = e.get("placeholder"), e.get("text")
        if not isinstance(name, str) or not LABEL_RE.match(name):
            raise ValueError(f"labels.entries[{i}].placeholder is not a label such as [PERSON_1]")
        if not isinstance(text, str) or not 1 <= len(text.encode("utf-8")) <= MAX_ENTRY_BYTES:
            raise ValueError(f"labels.entries[{i}].text must be a string of 1 to 1000 bytes")
        total += len(text.encode("utf-8"))
    if total > MAX_TABLE_BYTES:
        raise ValueError(f"labels holds more than {MAX_TABLE_BYTES // 1024} KiB of text")


class _LabelsState(AgentState[Any]):
    """Graph state field used when ``labels_in_state=True``: the label table, kept out of
    the invoke input and output but saved by a checkpointer."""

    opami_labels: NotRequired[Annotated[dict[str, Any], PrivateStateAttr]]


def _digest(text: str) -> str:
    """Key of a masked text. The real text itself is never kept as a key."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


class _Conversation:
    """One conversation: the SDK conversation (its label table) and the masked texts.

    ``masked`` maps the digest of a real text to its masked text, so a message that
    was masked before is not sent again. It holds masked text only and is bounded.
    """

    def __init__(self, conversation: Any) -> None:
        self.conversation = conversation
        self.masked: OrderedDict[str, str] = OrderedDict()
        self.masked_chars = 0
        # One call at a time runs protect-and-remember on this conversation.
        self.lock = threading.Lock()
        # The store key it was acquired under (None: a conversation of one call, kept nowhere).
        self.key: str | None = None

    def remember(self, masked: Mapping[str, str]) -> None:
        for key, value in masked.items():
            self.masked_chars -= len(self.masked.pop(key, ""))
            self.masked[key] = value
            self.masked_chars += len(value)
        while self.masked and (
            len(self.masked) > MAX_MASKED_TEXTS or self.masked_chars > MAX_MASKED_CHARS
        ):
            _key, dropped = self.masked.popitem(last=False)
            self.masked_chars -= len(dropped)


def _restorer(table: Mapping[str, Any]) -> Callable[[str], str]:
    """A function that puts the real details back, from a label table.

    The first entry of a label gives its text, matching is exact, longest label first,
    in one pass (the rule of ``Conversation.restore``). The pattern is built once.
    """
    mapping: dict[str, str] = {}
    for entry in table.get("entries") or []:
        if entry.get("placeholder"):
            mapping.setdefault(entry["placeholder"], entry["text"])
    if not mapping:
        return lambda text: text
    pattern = re.compile(
        "|".join(re.escape(k) for k in sorted(mapping, key=lambda k: (-len(k), k)))
    )
    return lambda text: pattern.sub(lambda m: mapping[m.group(0)], text) if text else text


class OpamiProtectMiddleware(AgentMiddleware):
    """Hide private data from the model with Opami Protect, and put it back in the answer.

    ``wrap_model_call`` protects the whole request for each model call: the text
    of every user, tool and earlier AI message is sent through a conversation of the
    Opami SDK (``client.conversation()``, one call per 20,000 characters) and replaced
    with the masked text in the request only. The agent state and checkpoints keep the
    real text. The AI message in the response is restored with the conversation's
    label table before the agent, its tools or the caller see it.

    One conversation keeps one label table: the same person, company or project gets
    the same label (``[PERSON_1]``) in every model call of that conversation, and a
    message masked before is not sent again. The conversation of a model call is the one
    named by ``thread_id`` in the ``configurable`` of the runnable config of the run
    (LangGraph's own conversation id), stored under ``thread_id:<value>``. The
    application may name another key (``conversation_key="session_id"``) or pass a
    function ``(request) -> str | None`` (``conversation_key=fn``) in code. No other key is
    read, so an id sent by a client under another name is ignored.

    **The id must come from your server, never from end-user input**: whoever can choose
    the id can read that conversation's labels. Two runs with the same id share a table
    and two ids never do.

    With no id, the call gets a fresh conversation that is used for that call only and
    kept nowhere: labels are consistent inside the call and nothing is shared. Pass
    ``shared_conversation=True`` to give all runs with no id one table kept on this
    object: then every such run, of any user, shares that table and its real details.

    Calls on one conversation run one after another (one lock per conversation) from
    masking to storing the table, so a second call sees the table of the first. The tables
    live in memory in this process, at most ``max_conversations`` of them (least recently
    used dropped, never one that a call is using), and are never logged. Read one with
    ``labels(id)`` and load one with ``load_labels(labels, id)`` to keep it in your own
    store, or pass ``labels_in_state=True`` to keep it in the graph state, so that a
    LangGraph checkpointer saves it with the thread.

    The table holds the real details: store it as carefully as the original text.
    Placeholders are pseudonymisation, not anonymity.

    Args:
        client: An ``opami_protect.OpamiProtect`` (or ``AsyncOpamiProtect``) client.
            Defaults to ``OpamiProtect()``, which reads ``OPAMI_API_KEY``. It needs
            ``opami-protect`` 0.2.0 or later (``client.conversation()``).
        apply_to_input: Protect user (human) messages. Default True.
        apply_to_tool_results: Protect tool messages. Default True.
        allow_unprotected_blocks: Text blocks (``text``, ``text-plain``) are
            protected and image, audio and video blocks pass through. Any other
            block in a user or tool message raises ``OpamiProtectError`` before
            the model call, because it could carry real details. Set True to let
            such blocks reach the model unmasked. Default False.
        conversation_key: The ``configurable`` key that holds the conversation id
            (default ``"thread_id"``), or a function ``(request) -> str | None``.
        shared_conversation: Give runs with no id one shared conversation. Default
            False: such runs get a fresh conversation each.
        max_conversations: How many conversations to keep in memory. Default 1,000.
        labels_in_state: Keep the label table in the graph state (field
            ``opami_labels``, hidden from the invoke input and output) so that a
            checkpointer saves it with the thread. The state then wins over the memory
            when they differ, for example after a rewind. Default False. Needs a
            LangChain that has ``ExtendedModelResponse``.
        **protect_options: Passed to ``client.conversation(...)``, for example
            ``exclude=["email"]`` or ``model=...``. These are refused
            with ``ValueError`` at construction, whatever their value: ``output``
            (only placeholders can be restored), ``seed`` (it would repeat across
            calls), ``locale`` (it only shapes replace mode), ``idempotency_key``
            (the API refuses a key with a label table), ``labels`` (use
            ``load_labels``) and ``text`` (the middleware sets it).
    """

    def __init__(
        self,
        client: OpamiProtect | None = None,
        *,
        apply_to_input: bool = True,
        apply_to_tool_results: bool = True,
        allow_unprotected_blocks: bool = False,
        conversation_key: str | Callable[[ModelRequest], str | None] = DEFAULT_CONVERSATION_KEY,
        shared_conversation: bool = False,
        max_conversations: int = DEFAULT_MAX_CONVERSATIONS,
        labels_in_state: bool = False,
        **protect_options: Any,
    ) -> None:
        super().__init__()
        for name in REFUSED_OPTIONS:
            if name in protect_options:
                raise ValueError(
                    f"{name} cannot be set on the middleware: {REFUSED_OPTION_REASONS[name]}."
                )
        if not isinstance(max_conversations, int) or max_conversations < 1:
            raise ValueError("max_conversations must be an int of at least 1.")
        self._client = client if client is not None else OpamiProtect()
        self._apply_to_input = apply_to_input
        self._apply_to_tool_results = apply_to_tool_results
        self._allow_unprotected = allow_unprotected_blocks
        self._options = dict(protect_options)
        self._source = conversation_key
        self._source_name = conversation_key if isinstance(conversation_key, str) else "custom"
        self._shared = shared_conversation
        self._max_conversations = max_conversations
        self._conversations: OrderedDict[str, _Conversation] = OrderedDict()
        # Calls using each store key now (counted per key, not per object) and the keys
        # marked by forget() while in use: the last release drops them.
        self._users: dict[str, int] = {}
        self._doomed: set[str] = set()
        self._lock = threading.Lock()
        self._labels_in_state = labels_in_state
        if labels_in_state:
            try:
                from langchain.agents.middleware.types import ExtendedModelResponse  # noqa: F401
            except ImportError as exc:  # pragma: no cover - depends on the installed LangChain
                raise ImportError(
                    "labels_in_state=True needs a LangChain version that has ExtendedModelResponse."
                ) from exc
            self.state_schema = _LabelsState
        # Build one conversation now, so a wrong option fails here and not in a run.
        self._client.conversation(**self._options)

    # 0. Conversations: which one a model call belongs to, and its table.

    def _stored(self, conversation_id: str | None) -> str | None:
        """The store key of an application id (None: the shared conversation, if enabled)."""
        if conversation_id is None or conversation_id == "":
            return _SHARED if self._shared else None
        return f"{self._source_name}:{conversation_id}"

    def _key(self, request: ModelRequest) -> str | None:
        """The store key of the conversation of this model call, or None when it has no id."""
        if callable(self._source):
            value = self._source(request)
        else:
            try:
                value = (get_config().get("configurable") or {}).get(self._source)
            except RuntimeError:  # outside a LangGraph run
                value = None
        return self._stored(None if value is None else str(value))

    def _acquire(self, key: str | None, saved: Mapping[str, Any] | None = None) -> _Conversation:
        """The conversation of ``key``, marked as in use until ``_release``.

        From memory, else new (from ``saved`` if given). No key: a fresh conversation
        that is not stored. ``saved`` is the table found in the graph state; it replaces
        the one in memory when it holds other entries and no call is using that one. A
        key marked by ``forget`` while in use starts a fresh table.
        """
        if key is None:
            return _Conversation(self._client.conversation(labels=saved, **self._options))
        with self._lock:
            found = self._conversations.get(key)
            busy = self._users.get(key, 0) > 0
            replace = key in self._doomed or (
                found is not None
                and saved
                and not busy
                and found.conversation.labels != dict(saved)
            )
            if found is None or replace:
                held = _Conversation(
                    self._client.conversation(
                        labels=None if key in self._doomed else saved, **self._options
                    )
                )
                held.key = key
                self._conversations[key] = held
                self._doomed.discard(key)
            else:
                held = found
            self._conversations.move_to_end(key)
            self._users[key] = self._users.get(key, 0) + 1
            self._evict()
            return held

    def _release(self, held: _Conversation) -> None:
        if held.key is None:
            return
        with self._lock:
            left = self._users.get(held.key, 1) - 1
            if left > 0:
                self._users[held.key] = left
            else:
                self._users.pop(held.key, None)
                if held.key in self._doomed:
                    self._doomed.discard(held.key)
                    self._conversations.pop(held.key, None)
            self._evict()

    def _evict(self) -> None:
        """Drop the least recently used conversations beyond the bound, skipping any in use.
        Called with the lock held."""
        for key in list(self._conversations):
            if len(self._conversations) <= self._max_conversations:
                break
            if self._users.get(key, 0) == 0:
                del self._conversations[key]

    def labels(self, conversation_id: str | None = None) -> dict[str, Any]:
        """The label table of a conversation as a plain dict that ``json.dumps`` accepts.

        ``conversation_id`` is the id your application gave the run (the ``thread_id``);
        ``None`` is the shared conversation (``shared_conversation=True``). An unknown id
        gives ``{}``. The table holds the real details: store it as carefully as the
        original text.
        """
        with self._lock:
            held = self._conversations.get(self._stored(conversation_id) or "")
        return held.conversation.labels if held is not None else {}

    def load_labels(self, labels: Mapping[str, Any], conversation_id: str | None = None) -> None:
        """Start (or replace) a conversation from a saved table, from ``labels(id)``.

        Raises ``TypeError`` or ``ValueError`` when ``labels`` is not a table, and
        ``ValueError`` when there is no id and ``shared_conversation`` is off. Calls
        running now keep the table they started with.
        """
        _check_loaded_table(labels)
        key = self._stored(conversation_id)
        if key is None:
            raise ValueError("load_labels needs a conversation id, or shared_conversation=True.")
        fresh = _Conversation(self._client.conversation(labels=labels, **self._options))
        fresh.key = key
        with self._lock:
            self._conversations[key] = fresh
            self._conversations.move_to_end(key)
            self._doomed.discard(key)
            self._evict()

    def forget(self, conversation_id: str | None = None) -> str:
        """Drop the table of a conversation from memory (the end of a chat).

        Returns ``"dropped"`` when it is gone now, ``"pending"`` when a call is using it:
        it is dropped when the last running call ends, and a call that starts after
        ``forget`` starts from an empty table, and ``"unknown"`` when there was nothing
        to drop.
        """
        key = self._stored(conversation_id)
        with self._lock:
            if key is None or key not in self._conversations:
                return "unknown"
            if self._users.get(key, 0) > 0:
                self._doomed.add(key)
                return "pending"
            del self._conversations[key]
            return "dropped"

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

    @staticmethod
    def _apply(separator: str, batch: list[int], result: Any, badged: list[str | None]) -> None:
        parts = result.text.split(separator)
        if len(parts) != len(batch):
            raise OpamiProtectError(
                "Opami Protect changed the message boundaries; refusing to send the "
                "messages to the model."
            )
        for n, part in zip(batch, parts, strict=False):
            badged[n] = part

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

    @staticmethod
    def _unseen(
        held: _Conversation, texts: list[str]
    ) -> tuple[list[str], list[str], dict[str, str]]:
        """The digest of each text, the texts (once each) that are not masked yet, and the
        masked text already known for the others (copied now, so later changes cannot
        remove it)."""
        keys = [_digest(t) for t in texts]
        todo: dict[str, str] = {}
        known: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key in known or key in todo:
                continue
            if key in held.masked:
                known[key] = held.masked[key]
            else:
                todo[key] = text
        return keys, list(todo.values()), known

    @staticmethod
    def _finish(
        held: _Conversation,
        keys: list[str],
        known: dict[str, str],
        sent: list[str],
        badged: list[str | None],
        layout: list[list[tuple[int | None, str]]],
    ) -> list[str]:
        """Remember the texts just masked and give the masked text of every slot."""
        fresh = dict(
            zip(
                (_digest(t) for t in sent),
                OpamiProtectMiddleware._rejoin(layout, badged),
                strict=True,
            )
        )
        masked = [fresh[k] if k in fresh else known[k] for k in keys]
        held.remember({**known, **fresh})
        return masked

    # 3. Restore the response.

    @staticmethod
    def _restored(response: Any, table: Mapping[str, Any]) -> Any:
        if isinstance(response, AIMessage):
            response = ModelResponse(result=[response])
        if not isinstance(response, ModelResponse):
            return response
        fn = _restorer(table)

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

    def _answer(self, response: Any, table: Mapping[str, Any]) -> Any:
        """The restored response, with the label table added to the state if asked."""
        restored = self._restored(response, table)
        if not self._labels_in_state or not isinstance(restored, ModelResponse):
            return restored
        from langchain.agents.middleware.types import ExtendedModelResponse
        from langgraph.types import Command

        return ExtendedModelResponse(
            model_response=restored, command=Command(update={STATE_KEY: dict(table)})
        )

    def _open(self, request: ModelRequest) -> tuple[list[tuple[_Slot, str]], _Conversation] | None:
        slots = self._slots(request.messages)
        if not slots:
            return None
        saved: Any = request.state.get(STATE_KEY) if self._labels_in_state else None
        return slots, self._acquire(self._key(request), saved)

    def _masking_plan(self, held: _Conversation, slots: list[tuple[_Slot, str]]) -> tuple[Any, ...]:
        keys, sent, known = self._unseen(held, [t for _slot, t in slots])
        texts, layout = self._pieces(sent)
        separator, batches = self._batches(texts)
        return keys, known, sent, texts, layout, separator, batches

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> Any:
        opened = self._open(request)
        if opened is None:
            return handler(request)
        slots, held = opened
        try:
            with held.lock:  # protect, remember and the table snapshot are one step
                keys, known, sent, texts, layout, separator, batches = self._masking_plan(
                    held, slots
                )
                badged: list[str | None] = [None] * len(texts)
                for batch in batches:
                    result = held.conversation.protect(separator.join(texts[n] for n in batch))
                    self._apply(separator, batch, result, badged)
                masked = self._finish(held, keys, known, sent, badged, layout)
                table = held.conversation.labels
                _check_table_size(table)
            return self._answer(handler(self._badged_request(request, slots, masked)), table)
        finally:
            self._release(held)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> Any:
        opened = self._open(request)
        if opened is None:
            return await handler(request)
        slots, held = opened
        try:
            # Polling, so a cancelled call never leaves the lock taken and the loop never blocks.
            # If a call is cancelled while its worker thread still runs protect(), this lock is
            # released early. That is safe: the SDK conversation has its own lock and swaps its
            # table whole, so the next call waits behind that thread and labels stay unique. The
            # cancelled call's texts are only missing from the masked-text cache (sent again).
            while not held.lock.acquire(blocking=False):
                await asyncio.sleep(0.002)
            try:
                keys, known, sent, texts, layout, separator, batches = self._masking_plan(
                    held, slots
                )
                badged: list[str | None] = [None] * len(texts)
                protect = held.conversation.protect
                for batch in batches:
                    joined = separator.join(texts[n] for n in batch)
                    if inspect.iscoroutinefunction(protect):
                        result = await protect(joined)
                    else:
                        result = await asyncio.to_thread(protect, joined)
                    self._apply(separator, batch, result, badged)
                masked = self._finish(held, keys, known, sent, badged, layout)
                table = held.conversation.labels
                _check_table_size(table)
            finally:
                held.lock.release()
            response = await handler(self._badged_request(request, slots, masked))
            return self._answer(response, table)
        finally:
            self._release(held)
