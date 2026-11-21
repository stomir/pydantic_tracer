"""`TraceLogger`: the capability you attach to an agent to save a whole-run trace."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any, ClassVar

from pydantic import ValidationError
from pydantic_ai import AgentRunResult
from pydantic_ai import __version__ as PYDANTIC_AI_VERSION
from pydantic_ai.capabilities import AbstractCapability, OutputContext, RawOutput
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelRetry,
    SkipToolExecution,
    ToolFailed,
    ToolFailedError,
    ToolRetryError,
)
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models import AbstractModel, ModelRequestContext
from pydantic_ai.native_tools import AbstractNativeTool
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, RunContext, ToolDefinition

from ._version import __version__
from .record import (
    SCHEMA_VERSION,
    TraceRecord,
    duration_seconds,
    error_info,
    isoformat,
    isoformat_or_none,
    messages_to_jsonable,
    summarize_messages,
    to_jsonable,
    utc_now,
)
from .writing import DEFAULT_DIR, DEFAULT_FILE_NAME, write_trace

__all__ = ['TraceLogger']

logger = logging.getLogger('pydantic_tracer')

"""Captures to keep around when `wrap_run` never finished to release one."""
_MAX_TRACKED_RUNS = 16

"""Tool-call outcomes that are control flow rather than failure, and how each is reported."""
_CONTROL_FLOW: tuple[tuple[type[BaseException], str], ...] = (
    (ApprovalRequired, 'awaiting_approval'),
    (CallDeferred, 'deferred'),
    (SkipToolExecution, 'skipped'),
    (ModelRetry, 'retry'),
    (ToolRetryError, 'retry'),
    (ToolFailed, 'failed'),
    (ToolFailedError, 'failed'),
)


@dataclass
class _TraceState:
    """What a logger accumulates across the runs it has watched, shared by every copy of it."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    runs: dict[str, _RunCapture] = field(default_factory=dict)
    paths: list[Path] = field(default_factory=list)
    sequence: int = 0


@dataclass
class _RunCapture:
    """Everything one run told the logger while it was going on."""

    started_at: datetime
    started_mono: float
    run_id: str | None = None
    conversation_id: str | None = None
    prompt: Any = None
    agent_name: str | None = None
    history_view: list[ModelMessage] | None = None

    status: str = 'running'
    error: dict[str, Any] | None = None
    finished_at: datetime | None = None
    duration_seconds: float | None = None

    models_requested: list[str] = field(default_factory=list)
    models_responded: list[str] = field(default_factory=list)
    tool_defs: dict[str, dict[str, Any]] = field(default_factory=dict)
    requests: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    tool_calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_validation_errors: list[dict[str, Any]] = field(default_factory=list)
    output_validation_errors: list[dict[str, Any]] = field(default_factory=list)


@dataclass(init=False)
class TraceLogger(AbstractCapability[Any]):
    """Capability that records a run as it happens and saves it once the run ends.

    Pass it in `capabilities=` and every run of that agent leaves a JSON file behind with the whole
    conversation the model saw: the instructions and first user prompt, the tool definitions with
    their descriptions and parameter schemas, the model's text and reasoning parts, each tool call
    with its arguments and how long it took, per-request token usage, the final output, and the
    canonical Pydantic AI message history.

    ```python
    from pydantic_ai import Agent
    from pydantic_tracer import TraceLogger

    agent = Agent('openai:gpt-5', instructions='You are terse.', capabilities=[TraceLogger('traces')])
    result = agent.run_sync('What is 2 + 2?')
    # -> traces/agent-0198....json
    ```

    The file is written even when the run fails or is cancelled, carrying `status: "error"` (or
    `"cancelled"`) and the exception with its traceback, so the trace of a broken run is exactly as
    available as the trace of a good one. Set `write_on_error=False` to keep only successful runs.

    A run that never reaches a model request still writes a file: the prompt and tool definitions
    are the part you want when the run died before answering.

    Nothing here raises into the run. If a trace cannot be built or written, the problem is reported
    through the `pydantic_tracer` logger and a `UserWarning`, and the run continues.
    """

    _safe_at_runtime: ClassVar[bool] = True
    """Adds no toolsets, native tools, or model wrappers, so it can attach to a run rather than
    to the agent. Internal flag read by durability integrations, as `Instrumentation` sets it."""

    # Fields the dataclass machinery sees; `__init__` is written by hand below.
    dir: Path = field(default=DEFAULT_DIR)
    file_name: str = field(default=DEFAULT_FILE_NAME)
    pretty: bool = True
    indent: int = 2
    include_messages: bool = True
    include_tool_definitions: bool = True
    include_binary_content: bool = True
    include_tool_results: bool = False
    write_on_error: bool = True
    sink: Callable[[TraceRecord], None] | None = None
    _state: _TraceState | None = field(default=None, init=False, repr=False, compare=False)

    def __init__(
        self,
        dir: str | Path | None = None,
        *,
        file_name: str = DEFAULT_FILE_NAME,
        pretty: bool = True,
        indent: int = 2,
        include_messages: bool = True,
        include_tool_definitions: bool = True,
        include_binary_content: bool = True,
        include_tool_results: bool = False,
        write_on_error: bool = True,
        sink: Callable[[TraceRecord], None] | None = None,
        id: str | None = None,
        description: str | None = None,
        defer_loading: bool = False,
    ) -> None:
        """Build a run logger.

        Args:
            dir: Directory to write traces into, created if missing. Defaults to `pydantic_traces`
                under the current directory. Ignored when `sink=` is given.
            file_name: File-name template, see
                [`trace_file_name`][pydantic_tracer.trace_file_name] for the placeholders. Ignored
                when `sink=` is given.
            pretty: Indent the JSON. Off gives one-line records, which suit a log shipper.
            indent: Spaces per level when `pretty`.
            include_messages: Include the canonical message history. Off leaves the metadata, tool
                definitions and per-request timeline, which is most of what a diff needs.
            include_tool_definitions: Include the tool definitions each step offered the model.
            include_binary_content: Keep base64 media inline. Off replaces long payloads with a note
                naming their size, which keeps traces of image-heavy runs readable.
            include_tool_results: Also record each tool's returned value next to its timing. The
                message history already carries tool returns, so this only adds the pre-conversion
                Python value.
            write_on_error: Save the trace of a failed or cancelled run too.
            sink: Called with the finished record instead of writing a file, for sending traces to a
                test assertion, a queue, or your own storage.
            id: Capability id, needed only to address this capability from within a run.
            description: Description recorded on the capability.
            defer_loading: Hide the capability's own tools and instructions until the model loads
                them. A tracer has neither, so its hooks stay dormant until then too.
        """
        super().__init__()
        self.dir = DEFAULT_DIR if dir is None else Path(dir)
        self.file_name = file_name
        self.pretty = pretty
        self.indent = indent
        self.include_messages = include_messages
        self.include_tool_definitions = include_tool_definitions
        self.include_binary_content = include_binary_content
        self.include_tool_results = include_tool_results
        self.write_on_error = write_on_error
        self.sink = sink
        self.id = id
        self.description = description
        self.defer_loading = defer_loading
        self._state = _TraceState()

    @property
    def _trace_state(self) -> _TraceState:
        """The shared accumulator, created on first read so a copy made without `__init__` still works."""
        state = self._state
        if state is None:
            state = self._state = _TraceState()
        return state

    @property
    def paths(self) -> list[Path]:
        """Trace files this logger has written, oldest first. Empty while a `sink=` owns the records."""
        state = self._trace_state
        with state.lock:
            return list(state.paths)

    @property
    def last_path(self) -> Path | None:
        """The most recent trace file this logger wrote, or `None`."""
        paths = self.paths
        return paths[-1] if paths else None

    # --- Run lifecycle ---

    async def wrap_run(self, ctx: RunContext[Any], *, handler: Callable[[], Any]) -> AgentRunResult[Any]:
        capture = self._start(ctx)
        result: AgentRunResult[Any] | None = None
        try:
            result = await handler()
        except asyncio.CancelledError as error:
            capture.status = 'cancelled'
            capture.error = error_info(error)
            raise
        except BaseException as error:  # a trace exists precisely because a run broke
            capture.status = 'error'
            capture.error = error_info(error)
            raise
        finally:
            if capture.status == 'running':
                capture.status = 'ok'
            self._finish(capture, ctx, result)
        assert result is not None, 'a run that gets this far hands its result back'
        return result

    # --- Tool definitions ---

    async def prepare_tools(self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        if self.include_tool_definitions:
            capture = self._capture(ctx)
            for tool_def in tool_defs:
                self._record_tool_def(capture, _tool_def_json(tool_def), ctx.run_step)
        return tool_defs

    async def prepare_output_tools(self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        if self.include_tool_definitions:
            capture = self._capture(ctx)
            for tool_def in tool_defs:
                self._record_tool_def(capture, _tool_def_json(tool_def), ctx.run_step)
        return tool_defs

    # --- Model requests ---

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        capture = self._capture(ctx)
        params = request_context.model_request_parameters
        record: dict[str, Any] = {
            'step': ctx.run_step,
            'attempt': request_context.attempt,
            'started_at': isoformat(utc_now()),
            '_started_mono': monotonic(),
            'model_id': _model_label(request_context.model, request_context.model_id),
            'streaming': request_context.streaming,
            'thinking': params.thinking,
            'cache': params.cache,
            'output_mode': params.output_mode,
            'output_object': to_jsonable(params.output_object),
            'tools': {tool.name: params.visibility_of(tool.name) for tool in params.function_tools},
            'native_tools': [native.kind for native in params.native_tools],
            'response_model_name': None,
            'response_parts': None,
            'usage': None,
            'duration_seconds': None,
            'error': None,
        }
        capture.requests[(ctx.run_step, request_context.attempt)] = record
        _add_unique(capture.models_requested, record['model_id'])
        if self.include_tool_definitions:
            for native in params.native_tools:
                self._record_tool_def(capture, _native_tool_json(native), ctx.run_step)
        return request_context

    async def prepare_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        """Record the model actually serving this attempt, which a fallback may have changed."""
        capture = self._capture(ctx)
        key = (ctx.run_step, request_context.attempt)
        record: dict[str, Any] | None = capture.requests.get(key)
        if record is None:
            # A second attempt at this step: `before_model_request` ran once, for the first one.
            # The request is the same one, so copy what it recorded and re-time it against the new model.
            record = dict(capture.requests.get((ctx.run_step, 1)) or {'step': ctx.run_step})
            record['attempt'] = request_context.attempt
            record['started_at'] = isoformat(utc_now())
            record['_started_mono'] = monotonic()
            record['duration_seconds'] = None
            record['usage'] = None
            record['response_parts'] = None
            record['response_model_name'] = None
            record['error'] = None
            capture.requests[key] = record
        model_id = _model_label(request_context.model, request_context.model_id)
        record['model_id'] = model_id
        _add_unique(capture.models_requested, model_id)
        return request_context

    async def after_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        capture = self._capture(ctx)
        record = capture.requests.get((ctx.run_step, request_context.attempt))
        if record is not None:
            record['finished_at'] = isoformat(utc_now())
            record['duration_seconds'] = duration_seconds(record['_started_mono'], monotonic())
            record['response_model_name'] = response.model_name
            record['usage'] = to_jsonable(response.usage)
            record['response_parts'] = [_response_part(part) for part in response.parts]
        _add_unique(capture.models_responded, response.model_name)
        return response

    async def on_model_request_error(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        record = self._capture(ctx).requests.get((ctx.run_step, request_context.attempt))
        if record is not None:
            record['finished_at'] = isoformat(utc_now())
            record['duration_seconds'] = duration_seconds(record['_started_mono'], monotonic())
            record['error'] = error_info(error)
        raise error

    # --- Tool calls ---

    async def handle_deferred_tool_calls(
        self, ctx: RunContext[Any], *, requests: DeferredToolRequests
    ) -> DeferredToolResults | None:
        """Record the calls this run parked rather than ran, then leave them where they were.

        A call waiting on approval, on an answer, or on work outside the agent never reaches the tool
        hooks, so this is the only place the trace can learn it happened. Returning `None` resolves
        nothing: a logger records the run, it does not decide what the run should do.
        """
        capture = self._capture(ctx)
        for part in requests.approvals:
            self._park(capture, ctx, part, 'awaiting_approval', requests.validated_args)
        for part in requests.calls:
            self._park(capture, ctx, part, 'deferred', requests.validated_args)
        return None

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: Callable[[dict[str, Any]], Any],
    ) -> Any:
        started_mono = monotonic()
        entry = self._tool_call_entry(ctx, call, tool_def, args)
        try:
            result = await handler(args)
        except BaseException as error:  # deferrals and retries are statuses, not crashes
            entry['status'] = _tool_status(error)
            entry['error'] = error_info(error)
            raise
        else:
            if self.include_tool_results:
                entry['result'] = to_jsonable(result)
        finally:
            entry['finished_at'] = isoformat(utc_now())
            entry['duration_seconds'] = duration_seconds(started_mono, monotonic())
            capture = self._capture(ctx)
            capture.tool_calls[_tool_call_key(ctx.run_step, tool_def.name, call.tool_call_id)] = entry
        return result

    async def on_tool_validate_error(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: str | dict[str, Any],
        error: Exception,
    ) -> dict[str, Any]:
        self._capture(ctx).tool_validation_errors.append(
            {
                'step': ctx.run_step,
                'tool_name': tool_def.name,
                'tool_call_id': call.tool_call_id,
                'args': to_jsonable(args),
                'error': error_info(error),
            }
        )
        raise error

    async def on_output_validate_error(
        self,
        ctx: RunContext[Any],
        *,
        output_context: OutputContext,
        output: RawOutput,
        error: ValidationError | ModelRetry,
    ) -> Any:
        """Record an answer the model was told to redo, which leaves no tool call behind.

        A rejected final answer goes back to the model as a retry prompt, and the output pipeline
        records no tool call for it, so the trace would otherwise show the next attempt as if the
        first had been fine. Streaming revalidates every partial answer, so only the finished one is
        recorded.
        """
        if not ctx.partial_output:
            call = output_context.tool_call
            self._capture(ctx).output_validation_errors.append(
                {
                    'step': ctx.run_step,
                    'mode': output_context.mode,
                    'tool_call_id': call.tool_call_id if call else None,
                    'output': to_jsonable(output),
                    'error': error_info(error),
                }
            )
        raise error

    # --- Recording ---

    def _start(self, ctx: RunContext[Any]) -> _RunCapture:
        """Open the capture for the run `wrap_run` is wrapping, replacing any stale one for its id."""
        capture = _RunCapture(
            started_at=utc_now(),
            started_mono=monotonic(),
            run_id=ctx.run_id,
            conversation_id=ctx.conversation_id,
            prompt=ctx.prompt,
            agent_name=getattr(ctx.agent, 'name', None),
            history_view=ctx.messages,
        )
        _add_unique(capture.models_requested, _model_label(ctx.model, None))
        state = self._trace_state
        with state.lock:
            state.runs[_run_key(ctx)] = capture
            for stale in list(state.runs)[:-_MAX_TRACKED_RUNS]:
                state.runs.pop(stale, None)
        return capture

    def _capture(self, ctx: RunContext[Any]) -> _RunCapture:
        """The capture for this run, opened on demand for a hook that fired outside `wrap_run`.

        Each call refreshes the capture's handle on the run's history. The hook's `ctx` holds the
        live message list; the one `wrap_run` was handed was built before the prompt was added and
        never grows, so a failed run has nothing to show unless a hook recorded where the messages
        actually live.
        """
        state = self._trace_state
        key = _run_key(ctx)
        with state.lock:
            capture = state.runs.get(key)
            if capture is None:
                capture = _RunCapture(started_at=utc_now(), started_mono=monotonic(), run_id=ctx.run_id)
                state.runs[key] = capture
            capture.history_view = ctx.messages
        return capture

    def _park(
        self,
        capture: _RunCapture,
        ctx: RunContext[Any],
        call: ToolCallPart,
        status: str,
        validated_args: dict[str, dict[str, Any]],
    ) -> None:
        """Note a call that is waiting on something outside the agent, with the arguments its tool will get."""
        call_id = call.tool_call_id
        capture.tool_calls[_tool_call_key(ctx.run_step, call.tool_name, call_id)] = {
            'step': ctx.run_step,
            'tool_name': call.tool_name,
            'tool_call_id': call_id,
            'kind': _parked_tool_kind(capture, call),
            'args': to_jsonable(validated_args.get(call_id, call.args) if call_id else call.args),
            'started_at': isoformat(utc_now()),
            'finished_at': None,
            'duration_seconds': None,  # nothing ran, so nothing took time
            'status': status,
            'error': None,
        }

    def _tool_call_entry(
        self, ctx: RunContext[Any], call: ToolCallPart, tool_def: ToolDefinition, args: Any
    ) -> dict[str, Any]:
        """One tool call as it begins: who was asked, with what, and when."""
        return {
            'step': ctx.run_step,
            'tool_name': tool_def.name,
            'tool_call_id': call.tool_call_id,
            'kind': tool_def.kind,
            'args': to_jsonable(args),
            'started_at': isoformat(utc_now()),
            'status': 'ok',
            'error': None,
        }

    def _record_tool_def(self, capture: _RunCapture, definition: dict[str, Any], step: int) -> None:
        """Add a tool definition, keyed so a definition that changed mid-run is recorded as its own entry."""
        digest = hashlib.blake2b(json.dumps(definition, sort_keys=True, default=str).encode()).hexdigest()[:16]
        existing = capture.tool_defs.get(digest)
        if existing is None:
            capture.tool_defs[digest] = {**definition, 'first_seen_step': step, 'seen_steps': [step]}
        elif step not in existing['seen_steps']:
            existing['seen_steps'].append(step)

    def _finish(self, capture: _RunCapture, ctx: RunContext[Any], result: AgentRunResult[Any] | None) -> None:
        """Build the record and get it out the door. Never raises: a trace is not worth breaking a run for."""
        capture.finished_at = utc_now()
        capture.duration_seconds = duration_seconds(capture.started_mono, monotonic())
        state = self._trace_state
        with state.lock:
            state.runs.pop(_run_key(ctx), None)
            sequence = state.sequence + 1
            state.sequence = sequence

        if capture.status != 'ok' and not self.write_on_error:
            return

        try:
            record = self._build(capture, ctx, result)
        except Exception as error:  # noqa: BLE001
            self._report(f'could not build the run trace: {error!r}')
            return

        sink = self.sink
        if sink is not None:
            try:
                sink(record)
            except Exception as error:  # noqa: BLE001
                self._report(f'could not hand the run trace to the sink: {error!r}')
            return

        try:
            path = write_trace(
                record,
                dir=self.dir,
                file_name=self.file_name,
                pretty=self.pretty,
                indent=self.indent,
                sequence=sequence,
            )
        except Exception as error:  # noqa: BLE001
            self._report(f'could not write the run trace: {error!r}')
            return

        with state.lock:
            state.paths.append(path)
        logger.info('saved agent run trace to %s', path)

    def _build(self, capture: _RunCapture, ctx: RunContext[Any], result: AgentRunResult[Any] | None) -> TraceRecord:
        messages = _messages(capture, ctx, result)
        messages_json = (
            messages_to_jsonable(messages, include_binary_content=self.include_binary_content)
            if self.include_messages
            else None
        )
        responded = list(capture.models_responded)
        for name in _responded_names(messages):
            _add_unique(responded, name)

        prompt = to_jsonable(capture.prompt) if capture.prompt is not None else _prompt_of(messages, capture.run_id)
        instructions = _instructions_of(messages, capture.run_id)
        record: TraceRecord = {
            'schema_version': SCHEMA_VERSION,
            'tracer_version': __version__,
            'pydantic_ai_version': PYDANTIC_AI_VERSION,
            'written_at': isoformat(capture.finished_at or utc_now()),
            'agent': {
                'name': capture.agent_name or getattr(ctx.agent, 'name', None),
                'model_id': _model_label(ctx.model, None),
                'output_type': _type_name(getattr(ctx.agent, 'output_type', None)),
            },
            'run': {
                'id': capture.run_id,
                'conversation_id': capture.conversation_id,
                'status': capture.status,
                'started_at': isoformat(capture.started_at),
                'finished_at': isoformat_or_none(capture.finished_at),
                'duration_seconds': capture.duration_seconds,
                'prompt': prompt,
                'instructions': instructions,
                'model_request_count': len(capture.requests),
                'tool_call_count': len(capture.tool_calls),
                'message_count': len(messages),
                'new_message_count': _new_message_count(messages, capture.run_id),
            },
            'models': {'requested': capture.models_requested, 'responded': responded},
            'usage': to_jsonable(getattr(result, 'usage', None) or ctx.usage),
            'tools': list(capture.tool_defs.values()),
            'model_requests': [_public(request) for request in capture.requests.values()],
            'tool_calls': [_public(entry) for entry in capture.tool_calls.values()],
            'tool_validation_errors': list(capture.tool_validation_errors),
            'output_validation_errors': list(capture.output_validation_errors),
            'part_summary': summarize_messages(messages_json or []),
            'output': to_jsonable(result.output) if result is not None else None,
            'error': capture.error,
        }
        if messages_json is not None:
            record['messages'] = messages_json
        return record

    def _report(self, message: str) -> None:
        logger.warning('pydantic-tracer %s', message)
        warnings.warn(f'pydantic-tracer {message}', UserWarning, stacklevel=3)


# --- Helpers ---


def _messages(capture: _RunCapture, ctx: RunContext[Any], result: AgentRunResult[Any] | None) -> list[ModelMessage]:
    """The fullest history the run left.

    A finished run's result carries the whole conversation, including what continued from before it.
    A run that died has no result, so the live list a hook last held is the only record of it; it
    holds the messages up to the failure, with the partial request or response left in
    `state='interrupted'`.
    """
    if result is not None:
        try:
            messages = list(result.all_messages())
        except Exception:  # noqa: BLE001  # a partial result should still produce a trace
            messages = []
        if messages:
            return messages
    if capture.history_view:
        return list(capture.history_view)
    return list(ctx.messages)


def _run_key(ctx: RunContext[Any]) -> str:
    return ctx.run_id or ''


def _model_label(model: AbstractModel | None, selection: str | None) -> str | None:
    """The model as the agent knows it: the selection token if there is one, else the model's own id."""
    if selection:
        return selection
    if model is None:
        return None
    return getattr(model, 'model_id', None) or type(model).__name__


def _response_part(part: Any) -> dict[str, Any]:
    """What one part of a model response was, sized rather than spelled out: the content is in `messages`."""
    summary: dict[str, Any] = {'kind': getattr(part, 'part_kind', 'unknown')}
    content = getattr(part, 'content', None)
    if isinstance(content, str):
        summary['chars'] = len(content)
    tool_name = getattr(part, 'tool_name', None)
    if tool_name is not None:
        summary['tool_name'] = tool_name
    return summary


def _tool_def_json(tool_def: ToolDefinition) -> dict[str, Any]:
    """A tool definition as JSON, with the fields a reader wants first and the trivia that adds nothing dropped."""
    dumped = to_jsonable(tool_def)
    if not isinstance(dumped, dict):
        return {'name': tool_def.name, 'kind': tool_def.kind, 'description': None, 'detail': dumped}
    ordered: dict[str, Any] = {
        'name': dumped.get('name', tool_def.name),
        'description': dumped.get('description'),
        'kind': dumped.get('kind', tool_def.kind),
    }
    ordered.update({key: value for key, value in dumped.items() if key not in ordered and value not in (None, {}, [])})
    return ordered


def _native_tool_json(tool: AbstractNativeTool) -> dict[str, Any]:
    """A provider-native tool: which one it is, and the settings that narrow what it may do."""
    settings = {key: to_jsonable(value) for key, value in vars(tool).items() if not key.startswith('_')}
    record: dict[str, Any] = {
        'name': tool.kind,
        'description': f'native {tool.kind} tool',
        'kind': 'native',
        'label': tool.label,
        'optional': tool.optional,
    }
    if settings:
        record['settings'] = settings
    return record


def _tool_status(error: BaseException) -> str:
    for error_type, status in _CONTROL_FLOW:
        if isinstance(error, error_type):
            return status
    return 'error'


def _tool_call_key(step: int, tool_name: str | None, tool_call_id: str | None) -> str:
    """Where a call's entry lives: its id, so a call parked and then resolved is recorded once, as what it became."""
    return tool_call_id or f'{tool_name}@{step}'


def _parked_tool_kind(capture: _RunCapture, call: ToolCallPart) -> Any:
    """What kind of tool a parked call aimed at.

    A deferred call part carries no kind of its own, so it comes from the definition the run was
    given for that name, which states the kind the run worked with: `'unapproved'` for a tool waiting
    on a person. A typed tool's part declares its own kind, and that wins.
    """
    if call.tool_kind:
        return call.tool_kind
    for definition in capture.tool_defs.values():
        if definition.get('name') == call.tool_name:
            return definition.get('kind')
    return None


def _public(record: dict[str, Any]) -> dict[str, Any]:
    """Drop the underscore-prefixed scratch fields a record carried between hooks."""
    return {key: value for key, value in record.items() if not key.startswith('_')}


def _add_unique(values: list[str], value: str | None) -> None:
    if value and value not in values:
        values.append(value)


def _new_message_count(messages: Sequence[ModelMessage], run_id: str | None) -> int:
    """How much of the history this run produced, as against what it was handed already."""
    if run_id is None:
        return len(messages)
    return sum(1 for message in messages if getattr(message, 'run_id', None) == run_id)


def _instructions_of(messages: Sequence[ModelMessage], run_id: str | None) -> str | None:
    """The instructions sent on this run's first request, which is the system prompt as the model saw it."""
    fallback: str | None = None
    for message in messages:
        if not isinstance(message, ModelRequest) or not message.instructions:
            continue
        if run_id is None or message.run_id in (run_id, None):
            return message.instructions
        fallback = fallback or message.instructions
    return fallback


def _prompt_of(messages: Sequence[ModelMessage], run_id: str | None) -> Any:
    """This run's first user content, for a run that was handed history instead of a prompt."""
    for message in messages:
        if not isinstance(message, ModelRequest) or (run_id is not None and message.run_id not in (run_id, None)):
            continue
        for part in message.parts:
            if isinstance(part, UserPromptPart):
                return to_jsonable(part.content)
    return None


def _responded_names(messages: Sequence[ModelMessage]) -> list[str]:
    names: list[str] = []
    for message in messages:
        if isinstance(message, ModelResponse):
            _add_unique(names, message.model_name)
    return names


def _type_name(value: Any) -> str | None:
    if value is None:
        return None
    return getattr(value, '__name__', None) or to_jsonable(value)
