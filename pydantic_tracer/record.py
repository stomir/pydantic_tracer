"""The shape of a trace record, and the conversions that make a run fit into it.

Everything here is JSON-safe by construction: Pydantic AI's own message serialization does the
heavy lifting, and :func:`to_jsonable` absorbs whatever a tool or output type returned that
`json.dumps` has never heard of.
"""

from __future__ import annotations

import traceback
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import TypeAlias, TypedDict, cast

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_core import to_jsonable_python

__all__ = [
    'JSONObject',
    'JSONValue',
    'TraceRecord',
    'error_info',
    'isoformat',
    'isoformat_or_none',
    'messages_to_jsonable',
    'summarize_messages',
    'to_jsonable',
    'utc_now',
]

SCHEMA_VERSION = 1


JSONObject: TypeAlias = Mapping[str, 'JSONValue']
"""One JSON object, read-only: what a trace section holds once it is on its way to the file. The
alias is a mapping rather than a dict so a reader cannot widen a value's type by writing to it."""

JSONValue: TypeAlias = str | int | float | bool | Sequence['JSONValue'] | JSONObject | None
"""Anything `json.dumps` will take, which is everything a trace field can hold."""


class TraceRecord(TypedDict, total=False):
    """One saved agent run.

    All keys are optional: `error` appears only on a failed run and `output` only when the run
    produced a result.
    """

    schema_version: int
    tracer_version: str
    pydantic_ai_version: str
    written_at: str

    agent: JSONObject
    """The agent as configured: `name`, `model_id`, `output_type`."""

    run: JSONObject
    """Run identity and outcome: `id`, `conversation_id`, `status`, `started_at`, `finished_at`,
    `duration_seconds`, `prompt`, `instructions`, `model_request_count`, `tool_call_count`,
    `message_count`, `new_message_count`."""

    models: dict[str, list[str]]
    """`requested` are the model IDs the agent selected, `responded` the names it answered with."""

    usage: JSONObject
    tools: list[JSONObject]
    """Every tool definition the model was offered, with its description and parameter schema."""

    model_requests: list[JSONObject]
    tool_calls: list[JSONObject]
    """What the model asked to run: arguments, duration, and how it ended — `ok`, `retry`, `failed`,
    `error`, `awaiting_approval`, `deferred`, `skipped`. The call that carried a structured answer is
    not here; `output` holds that answer."""

    tool_validation_errors: list[JSONObject]
    """Tool calls whose arguments were rejected, with the error the model was sent back."""

    output_validation_errors: list[JSONObject]
    """Answers the model was told to redo, with the raw output and the error it was sent back."""

    messages: list[JSONObject]
    """The full message history in Pydantic AI's canonical wire format: instructions, the user
    prompt, thinking parts, tool calls and tool returns, in the order they happened."""

    part_summary: dict[str, dict[str, int]]
    output: JSONValue
    error: JSONObject | None


def to_jsonable(value: object) -> JSONValue:
    """Convert any value to something `json.dumps` accepts, falling back to `str`."""
    converted = cast(JSONValue, to_jsonable_python(value, fallback=str))
    assert converted is None or isinstance(converted, (str, int, float, bool, list, dict)), 'json.dumps takes these'
    return converted


def messages_to_jsonable(messages: Sequence[ModelMessage]) -> list[JSONObject]:
    """Render message history as JSON-safe dicts in Pydantic AI's canonical message format."""
    dumped = cast(list[JSONObject], ModelMessagesTypeAdapter.dump_python(list(messages), mode='json'))
    return [dict(item) for item in dumped]


def summarize_messages(messages: Sequence[JSONObject]) -> dict[str, dict[str, int]]:
    """Count message parts and their content size by part kind, e.g. `{'thinking': {'count': 3, 'chars': 912}}`.

    The quick answer to "did the model reason, call tools, or just talk", without paging through
    `messages`.
    """
    counts: Counter[str] = Counter()
    chars: Counter[str] = Counter()
    for message in messages:
        parts = message.get('parts')
        if not isinstance(parts, list):
            continue
        for raw in parts:
            part = raw if isinstance(raw, dict) else {}
            kind = str(part.get('part_kind', 'unknown'))
            counts[kind] += 1
            content = part.get('content')
            if isinstance(content, str):
                chars[kind] += len(content)
    return {
        kind: {'count': counts[kind], 'chars': chars.get(kind, 0)}
        for kind in sorted(counts, key=lambda name: (-counts[name], name))
    }


def error_info(error: BaseException) -> JSONObject:
    """An exception as JSON: type, message, traceback, and the leaves of an exception group."""
    info: dict[str, JSONValue] = {
        'type': type(error).__name__,
        'message': str(error) or repr(error),
        'traceback': ''.join(traceback.format_exception(error)),
    }
    if isinstance(error, BaseExceptionGroup) and error.exceptions:
        info['exceptions'] = [error_info(sub) for sub in error.exceptions]
    return info


def utc_now() -> datetime:
    """Current time, UTC and timezone-aware."""
    return datetime.now(UTC)


def isoformat(value: datetime) -> str:
    """An ISO-8601 UTC string (`…Z`)."""
    return value.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def isoformat_or_none(value: datetime | None) -> str | None:
    """`isoformat`, passing `None` straight through."""
    return None if value is None else isoformat(value)


def duration_seconds(started_mono: float, ended_mono: float) -> float:
    """Wall-clock seconds between two `time.monotonic` readings, rounded to milliseconds."""
    return round(ended_mono - started_mono, 3)
