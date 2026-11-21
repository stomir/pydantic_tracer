"""The shape of a trace record, and the conversions that make a run fit into it.

Everything here is JSON-safe by construction: Pydantic AI's own message serialization does the
heavy lifting, and :func:`to_jsonable` absorbs whatever a tool or output type returned that
`json.dumps` has never heard of.
"""

from __future__ import annotations

import traceback
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, TypedDict

from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter
from pydantic_core import to_jsonable_python

__all__ = [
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

"""Base64 longer than this is treated as bulk media rather than content someone wants to read."""
_BINARY_OMIT_THRESHOLD = 512


class TraceRecord(TypedDict, total=False):
    """One saved agent run.

    All keys are optional: `error` appears only on a failed run, `messages` only when
    `include_messages` is on, and `output` only when the run produced a result.
    """

    schema_version: int
    tracer_version: str
    pydantic_ai_version: str
    written_at: str

    agent: dict[str, Any]
    """The agent as configured: `name`, `model_id`, `output_type`."""

    run: dict[str, Any]
    """Run identity and outcome: `id`, `conversation_id`, `status`, `started_at`, `finished_at`,
    `duration_seconds`, `prompt`, `instructions`, `model_request_count`, `tool_call_count`,
    `message_count`, `new_message_count`."""

    models: dict[str, list[str]]
    """`requested` are the model IDs the agent selected, `responded` the names it answered with."""

    usage: dict[str, Any]
    tools: list[dict[str, Any]]
    """Every tool definition the model was offered, with its description and parameter schema."""

    model_requests: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    """What the model asked to run: arguments, duration, and how it ended — `ok`, `retry`, `failed`,
    `error`, `awaiting_approval`, `deferred`, `skipped`. The call that carried a structured answer is
    not here; `output` holds that answer."""

    tool_validation_errors: list[dict[str, Any]]
    """Tool calls whose arguments were rejected, with the error the model was sent back."""

    output_validation_errors: list[dict[str, Any]]
    """Answers the model was told to redo, with the raw output and the error it was sent back."""

    messages: list[Any]
    """The full message history in Pydantic AI's canonical wire format: instructions, the user
    prompt, thinking parts, tool calls and tool returns, in the order they happened."""

    part_summary: dict[str, dict[str, int]]
    output: Any
    error: dict[str, Any] | None


def to_jsonable(value: Any) -> Any:
    """Convert any value to something `json.dumps` accepts, falling back to `str`."""
    return to_jsonable_python(value, fallback=str)


def messages_to_jsonable(
    messages: Sequence[ModelMessage], *, include_binary_content: bool = True
) -> list[dict[str, Any]]:
    """Render message history as JSON-safe dicts in Pydantic AI's canonical message format.

    With `include_binary_content=False`, base64 payloads are replaced by a note naming their size,
    so a trace of an image-heavy conversation stays readable.
    """
    dumped = ModelMessagesTypeAdapter.dump_python(list(messages), mode='json')
    if not include_binary_content:
        dumped = [_omit_binary(item) for item in dumped]
    return [dict(item) for item in dumped]


def summarize_messages(messages: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Count message parts and their content size by part kind, e.g. `{'thinking': {'count': 3, 'chars': 912}}`.

    The quick answer to "did the model reason, call tools, or just talk", without paging through
    `messages`.
    """
    counts: Counter[str] = Counter()
    chars: Counter[str] = Counter()
    for message in messages:
        for part in message.get('parts') or []:
            kind = str(part.get('part_kind', 'unknown'))
            counts[kind] += 1
            content = part.get('content')
            if isinstance(content, str):
                chars[kind] += len(content)
    return {
        kind: {'count': counts[kind], 'chars': chars.get(kind, 0)}
        for kind in sorted(counts, key=lambda name: (-counts[name], name))
    }


def error_info(error: BaseException) -> dict[str, Any]:
    """An exception as JSON: type, message, traceback, and the leaves of an exception group."""
    info: dict[str, Any] = {
        'type': type(error).__name__,
        'message': str(error) or repr(error),
        'traceback': ''.join(traceback.format_exception(error)),
    }
    exceptions = getattr(error, 'exceptions', None)
    if isinstance(exceptions, (list, tuple)) and exceptions:  # BaseExceptionGroup
        info['exceptions'] = [error_info(sub) for sub in exceptions]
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


def _omit_binary(value: Any) -> Any:
    """Replace long base64 payloads with a note about their size, recursively."""
    if isinstance(value, dict):
        data = value.get('data')
        if value.get('kind') == 'binary' and isinstance(data, str) and len(data) > _BINARY_OMIT_THRESHOLD:
            return {**value, 'data': f'<binary content omitted: {len(data)} base64 chars>'}
        return {key: _omit_binary(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_omit_binary(item) for item in value]
    return value
