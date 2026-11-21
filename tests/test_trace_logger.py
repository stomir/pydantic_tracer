"""What a trace contains, and how the logger behaves when a run goes wrong."""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, DeferredToolRequests, ModelRetry
from pydantic_ai.capabilities import HandleDeferredToolCalls
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import BinaryContent, ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

import pydantic_tracer
from pydantic_tracer import TraceLogger

DIR = 'traces'
AGENT_NAME = 'support'
REASONING = 'Look the user up first.'

CALL_TOOL = [ThinkingPart(REASONING), ToolCallPart('get_user', {'user_id': 'u1'}, tool_call_id='call-1')]
ANSWER = [TextPart('done: alice')]


class Answer(BaseModel):
    """The structured answer some tests make the model produce."""

    user_name: str


BAD_ANSWER = [ToolCallPart('final_result', {'user_name': 7}, tool_call_id='call-out-1')]
GOOD_ANSWER = [ToolCallPart('final_result', {'user_name': 'alice'}, tool_call_id='call-out-2')]


def scripted(*turns: Sequence[Any], model_name: str = 'scripted') -> FunctionModel:
    """A model that answers each request with the next turn's parts, repeating the last turn forever."""
    index = 0

    def responder(messages: Any, model_request_parameters: Any) -> ModelResponse:
        nonlocal index
        parts = turns[min(index, len(turns) - 1)]
        index += 1
        return ModelResponse(parts=list(parts), model_name=model_name)

    return FunctionModel(responder, model_name=model_name)


def tracer_for(tmp_path: Path, **options: Any) -> TraceLogger:
    return TraceLogger(tmp_path / DIR, **options)


def agent_with_tool(
    model: Any, tracer: TraceLogger, *, tool: Any = lambda user_id: f'alice ({user_id})'
) -> Agent[Any, str]:
    agent: Agent[Any, str] = Agent(model, name=AGENT_NAME, instructions='You are helpful.', capabilities=[tracer])

    @agent.tool_plain(name='get_user')
    def get_user(user_id: str) -> str:
        """Look up a user by id.

        Args:
            user_id: the user's id
        """
        return tool(user_id)

    return agent


def trace_of(tracer: TraceLogger) -> dict[str, Any]:
    assert tracer.last_path is not None, 'the run wrote no trace'
    return json.loads(tracer.last_path.read_text(encoding='utf-8'))


def parts_of(trace: dict[str, Any], part_kind: str) -> list[dict[str, Any]]:
    return [part for message in trace['messages'] for part in message['parts'] if part['part_kind'] == part_kind]


def explode(user_id: str) -> str:
    raise RuntimeError('database on fire')


def test_run_saves_the_whole_conversation(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer)

    result = agent.run_sync('who am I?')

    assert result.output == 'done: alice'
    trace = trace_of(tracer)
    assert trace['schema_version'] == 1
    assert trace['tracer_version'] == pydantic_tracer.__version__
    assert trace['pydantic_ai_version']

    assert trace['run']['status'] == 'ok'
    assert trace['run']['prompt'] == 'who am I?'
    assert 'You are helpful.' in trace['run']['instructions']
    assert trace['run']['model_request_count'] == 2
    assert trace['run']['tool_call_count'] == 1
    assert trace['run']['duration_seconds'] >= 0
    assert trace['run']['message_count'] == len(trace['messages'])
    assert trace['run']['new_message_count'] == len(trace['messages'])
    assert trace['error'] is None
    assert trace['output'] == 'done: alice'

    assert trace['agent']['name'] == AGENT_NAME
    assert trace['agent']['model_id']
    assert trace['agent']['output_type'] == 'str'
    assert trace['models']['responded'] == ['scripted']
    assert trace['usage']['requests'] == 2
    assert trace['usage']['tool_calls'] == 1

    tool = next(entry for entry in trace['tools'] if entry['name'] == 'get_user')
    assert 'Look up a user by id' in tool['description']
    assert tool['kind'] == 'function'
    assert 'user_id' in tool['parameters_json_schema']['properties']
    assert tool['first_seen_step'] == trace['model_requests'][0]['step']

    requests = trace['model_requests']
    assert len(requests) == 2
    assert requests[0]['tools'] == {'get_user': 'visible'}
    assert requests[0]['model_id'] == trace['agent']['model_id']
    assert requests[0]['response_model_name'] == 'scripted'
    assert [part['kind'] for part in requests[0]['response_parts']] == ['thinking', 'tool-call']
    assert requests[0]['usage']['input_tokens'] > 0
    assert requests[1]['step'] > requests[0]['step']

    call = trace['tool_calls'][0]
    assert call['tool_name'] == 'get_user'
    assert call['tool_call_id'] == 'call-1'
    assert call['args'] == {'user_id': 'u1'}
    assert call['status'] == 'ok'
    assert call['duration_seconds'] >= 0

    summary = trace['part_summary']
    assert summary['thinking'] == {'count': 1, 'chars': len(REASONING)}
    assert summary['tool-call']['count'] == 1
    assert summary['tool-return']['count'] == 1
    assert summary['text']['count'] == 1

    assert parts_of(trace, 'user-prompt')[0]['content'] == 'who am I?'
    assert parts_of(trace, 'thinking')[0]['content'] == REASONING
    assert parts_of(trace, 'tool-return')[0]['content'] == 'alice (u1)'


def test_trace_file_is_named_after_the_run(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(ANSWER), tracer).run_sync('go')

    path = tracer.last_path
    assert path is not None
    assert path.parent == tmp_path / DIR
    assert path.name.startswith(f'{AGENT_NAME}-') and path.name.endswith('.json')
    assert path.stat().st_mode & 0o777 == 0o600


def test_default_directory_is_under_the_current_directory(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    tracer = TraceLogger()
    agent = Agent(scripted(ANSWER), name=AGENT_NAME, capabilities=[tracer])

    agent.run_sync('go')

    path = tracer.last_path
    assert path is not None
    assert path.resolve() == (tmp_path / 'pydantic_traces').resolve() / path.name
    assert path.name.startswith(f'{AGENT_NAME}-')


def test_file_name_template_can_nest_and_take_placeholders(tmp_path: Path) -> None:
    tracer = TraceLogger(tmp_path / DIR, file_name='{agent}/{status}-{sequence}.json')
    agent = Agent(scripted(ANSWER), name=AGENT_NAME, capabilities=[tracer])

    agent.run_sync('go')
    agent.run_sync('go again')

    assert tracer.paths == [
        tmp_path / DIR / AGENT_NAME / 'ok-1.json',
        tmp_path / DIR / AGENT_NAME / 'ok-2.json',
    ]


def test_failed_run_is_still_traced(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer, tool=explode)

    with pytest.raises(RuntimeError, match='database on fire'):
        agent.run_sync('who am I?')

    trace = trace_of(tracer)
    assert trace['run']['status'] == 'error'
    assert trace['error']['type'] == 'RuntimeError'
    assert 'database on fire' in trace['error']['message']
    assert 'database on fire' in trace['error']['traceback']
    assert trace['output'] is None
    assert trace['run']['tool_call_count'] == 1
    assert trace['tool_calls'][0]['status'] == 'error'
    assert 'tool-return' not in trace['part_summary']
    assert parts_of(trace, 'user-prompt')[0]['content'] == 'who am I?'


def test_failed_run_is_skipped_when_write_on_error_is_off(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path, write_on_error=False)
    agent = agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer, tool=explode)

    with pytest.raises(RuntimeError, match='database on fire'):
        agent.run_sync('who am I?')

    assert tracer.last_path is None
    assert not (tmp_path / DIR).exists()


def test_sink_receives_the_record_instead_of_a_file(tmp_path: Path) -> None:
    records: list[dict[str, Any]] = []
    tracer = tracer_for(tmp_path, sink=records.append)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer).run_sync('who am I?')

    assert len(records) == 1
    assert records[0]['run']['status'] == 'ok'
    assert records[0]['tracer_version'] == pydantic_tracer.__version__
    assert tracer.paths == [] and tracer.last_path is None
    assert not (tmp_path / DIR).exists()


def test_tool_arguments_that_fail_validation_are_recorded(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    wrong_call = [ToolCallPart('get_user', {'wrong': 1}, tool_call_id='call-bad')]
    agent_with_tool(scripted(wrong_call, ANSWER), tracer).run_sync('who am I?')

    trace = trace_of(tracer)
    failure = trace['tool_validation_errors'][0]
    assert failure['tool_name'] == 'get_user'
    assert failure['args'] == {'wrong': 1}
    assert failure['error']['type'] == 'ValidationError'
    assert trace['run']['model_request_count'] == 2
    # The call never ran, so it is history's retried tool-return that carries the error back.
    assert trace['tool_calls'] == []
    assert 'tool-call' in trace['part_summary']
    retried = parts_of(trace, 'tool-return')[0]
    assert retried['outcome'] == 'retried'
    assert retried['retry']['cause'] == 'validation_error'


def test_an_answer_the_model_had_to_redo_is_recorded(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent: Agent[Any, Answer] = Agent(
        scripted(BAD_ANSWER, GOOD_ANSWER),
        name=AGENT_NAME,
        instructions='You are helpful.',
        output_type=Answer,
        capabilities=[tracer],
    )

    result = agent.run_sync('who am I?')

    assert result.output == Answer(user_name='alice')  # the first answer was rejected, the second was not
    trace = trace_of(tracer)
    rejection = trace['output_validation_errors'][0]
    assert rejection['output'] == {'user_name': 7}
    assert rejection['error']['type'] == 'ValidationError'
    assert rejection['tool_call_id'] == 'call-out-1'
    assert trace['run']['model_request_count'] == 2
    assert trace['output'] == {'user_name': 'alice'}
    # An answer that arrives as a tool call is still the answer: it is not counted as a tool call.
    assert trace['tool_validation_errors'] == []
    assert trace['tool_calls'] == []
    assert parts_of(trace, 'tool-return')[0]['outcome'] == 'retried'


def test_a_streamed_answer_is_recorded_once_not_per_chunk(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)

    def streamed(messages: Any, info: Any):
        json_args = '{"user_name": 7}'

        async def chunks():
            yield {0: DeltaToolCall(name='final_result', tool_call_id='call-out')}
            for index in range(0, len(json_args), 4):
                yield {0: DeltaToolCall(json_args=json_args[index : index + 4])}

        return chunks()

    def answered(messages: Any, info: Any) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart('final_result', {'user_name': 'alice'}, tool_call_id='call-again')],
            model_name='scripted',
        )

    agent: Agent[Any, Answer] = Agent(
        FunctionModel(answered, stream_function=streamed, model_name='scripted'),
        name=AGENT_NAME,
        output_type=Answer,
        capabilities=[tracer],
    )

    with (
        pytest.raises(UnexpectedModelBehavior),  # a streamed run cannot ask the model to redo an answer
        agent.run_stream_sync('who am I?') as stream,
    ):
        list(stream.stream_output())

    trace = trace_of(tracer)
    assert trace['run']['status'] == 'error'
    assert len(trace['output_validation_errors']) == 1  # every chunk revalidates; only the finished answer counts
    assert trace['output_validation_errors'][0]['output'] == '{"user_name": 7}'


def test_tool_results_are_recorded_only_when_asked_for(tmp_path: Path) -> None:
    plain = tracer_for(tmp_path)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), plain).run_sync('who am I?')
    assert 'result' not in trace_of(plain)['tool_calls'][0]

    recorded = tracer_for(tmp_path, include_tool_results=True)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), recorded).run_sync('who am I?')
    assert trace_of(recorded)['tool_calls'][0]['result'] == 'alice (u1)'


def test_sections_can_be_left_out(tmp_path: Path) -> None:
    no_messages = tracer_for(tmp_path, include_messages=False)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), no_messages).run_sync('who am I?')
    trace = trace_of(no_messages)
    assert 'messages' not in trace
    assert trace['part_summary'] == {}
    assert trace['model_requests'][0]['response_parts'] == [
        {'kind': 'thinking', 'chars': len(REASONING)},
        {'kind': 'tool-call', 'tool_name': 'get_user'},
    ]
    assert [entry['name'] for entry in trace['tools']] == ['get_user']

    no_tools = tracer_for(tmp_path, include_tool_definitions=False)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), no_tools).run_sync('who am I?')
    trace = trace_of(no_tools)
    assert trace['tools'] == []
    assert parts_of(trace, 'tool-return')[0]['content'] == 'alice (u1)'


def test_compact_traces_are_one_line(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path, pretty=False)
    agent_with_tool(scripted(ANSWER), tracer).run_sync('who am I?')

    path = tracer.last_path
    assert path is not None
    text = path.read_text(encoding='utf-8')
    assert '\n' not in text
    assert json.loads(text)['run']['status'] == 'ok'


def test_base64_media_can_be_replaced_with_its_size(tmp_path: Path) -> None:
    media = BinaryContent(data=b'x' * 2000, media_type='image/png')

    for include, marker in ((True, 'eHh4'), (False, '<binary content omitted')):
        tracer = tracer_for(tmp_path, include_binary_content=include)
        agent = Agent(scripted(ANSWER), name=AGENT_NAME, capabilities=[tracer])
        agent.run_sync([media, 'what is this?'])

        data = parts_of(trace_of(tracer), 'user-prompt')[0]['content'][0]['data']
        assert data.startswith(marker), (include, data[:40])


def test_concurrent_runs_keep_their_own_trace(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = Agent(scripted([TextPart('answer')]), name='concurrent', capabilities=[tracer])

    async def drive() -> None:
        await asyncio.gather(agent.run('first'), agent.run('second'))

    asyncio.run(drive())

    traces = [json.loads(path.read_text(encoding='utf-8')) for path in tracer.paths]
    assert len(traces) == 2
    assert sorted(trace['run']['prompt'] for trace in traces) == ['first', 'second']
    assert len({trace['run']['id'] for trace in traces}) == 2


def test_iter_driven_run_is_traced(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer)

    async def drive() -> None:
        async with agent.iter('go') as run:
            async for _node in run:
                pass

    asyncio.run(drive())

    trace = trace_of(tracer)
    assert trace['run']['status'] == 'ok'
    assert trace['run']['tool_call_count'] == 1
    assert trace['output'] == 'done: alice'


def test_a_call_parked_for_approval_is_recorded_without_running(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = Agent(
        scripted(CALL_TOOL, ANSWER),
        output_type=DeferredToolRequests | str,
        name=AGENT_NAME,
        instructions='You are helpful.',
        capabilities=[tracer],
    )

    @agent.tool_plain(name='get_user', requires_approval=True)
    def get_user(user_id: str) -> str:
        """Look up a user by id."""
        return f'alice ({user_id})'

    result = agent.run_sync('who am I?')

    assert isinstance(result.output, DeferredToolRequests)
    trace = trace_of(tracer)
    assert trace['run']['status'] == 'ok'
    assert trace['run']['tool_call_count'] == 1
    call = trace['tool_calls'][0]
    assert call['status'] == 'awaiting_approval'
    assert call['tool_call_id'] == 'call-1'
    assert call['kind'] == 'unapproved'  # the kind the run was told about: a tool needing approval reports that
    assert call['args'] == {'user_id': 'u1'}
    assert call['error'] is None  # nothing went wrong; the call is simply waiting on a person
    assert call['finished_at'] is None and call['duration_seconds'] is None  # nothing ran, so nothing took time
    # It is in history as a call the model made, with no return yet.
    assert 'tool-return' not in trace['part_summary']
    assert parts_of(trace, 'tool-call')[0]['tool_name'] == 'get_user'


def test_a_tool_that_asks_the_model_to_retry_is_recorded(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)

    def need_more(user_id: str) -> str:
        raise ModelRetry('I need the confirmation code first')

    agent = agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer, tool=need_more)
    result = agent.run_sync('who am I?')

    assert result.output == 'done: alice'  # the model was asked to try again, then answered
    trace = trace_of(tracer)
    call = trace['tool_calls'][0]
    assert call['status'] == 'retry'
    assert call['error']['type'] == 'ToolRetryError'
    assert 'confirmation code' in call['error']['message']
    assert trace['run']['model_request_count'] == 2
    assert trace['tool_validation_errors'] == []


def test_a_parked_call_resolved_in_the_same_run_is_recorded_once(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    approve_everything = lambda ctx, requests: requests.build_results(approve_all=True)  # noqa: E731
    agent = Agent(
        scripted(CALL_TOOL, ANSWER),
        name=AGENT_NAME,
        capabilities=[tracer, HandleDeferredToolCalls(approve_everything)],
    )

    @agent.tool_plain(name='get_user', requires_approval=True)
    def get_user(user_id: str) -> str:
        """Look up a user by id."""
        return f'alice ({user_id})'

    result = agent.run_sync('who am I?')

    assert result.output == 'done: alice'  # the approval was answered in the run, so it finished
    trace = trace_of(tracer)
    assert len(trace['tool_calls']) == 1  # parked, then run: recorded once, as what it became
    call = trace['tool_calls'][0]
    assert call['status'] == 'ok'
    assert 'duration_seconds' in call
    assert parts_of(trace, 'tool-return')[0]['content'] == 'alice (u1)'


def test_continued_run_sees_only_its_own_messages(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = agent_with_tool(scripted(ANSWER), tracer)

    first = agent.run_sync('first question')
    agent.run_sync('second question', message_history=first.all_messages())

    earlier, continued = [json.loads(path.read_text(encoding='utf-8')) for path in tracer.paths]
    assert earlier['run']['prompt'] == 'first question'
    assert continued['run']['prompt'] == 'second question'
    assert continued['run']['message_count'] == earlier['run']['message_count'] + 2
    assert continued['run']['new_message_count'] == 2
    assert 'You are helpful.' in continued['run']['instructions']


def test_a_write_failure_warns_and_leaves_the_run_alone(tmp_path: Path) -> None:
    blocked = tmp_path / 'not-a-directory'
    blocked.write_text('a file where the trace directory should be')
    tracer = TraceLogger(blocked)
    agent = agent_with_tool(scripted(ANSWER), tracer)

    with pytest.warns(UserWarning, match='could not write the run trace'):
        result = agent.run_sync('go')

    assert result.output == 'done: alice'
    assert tracer.last_path is None


def test_the_shipped_version_matches_the_installed_metadata() -> None:
    """`_version.py` is the single source of the version, so a build cannot ship a different one."""
    assert importlib.metadata.version('pydantic_tracer') == pydantic_tracer.__version__


def test_the_readme_documents_the_keys_a_real_trace_has(tmp_path: Path) -> None:
    readme = (Path(__file__).resolve().parents[1] / 'README.md').read_text(encoding='utf-8')
    sample = readme.split('```jsonc\n')[1].split('\n```')[0]
    documented = re.findall(r'^  "([a-z_]+)":', sample, re.MULTILINE)

    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer).run_sync('who am I?')

    assert list(trace_of(tracer)) == documented  # the sample is a real trace's shape, not an aspiration
