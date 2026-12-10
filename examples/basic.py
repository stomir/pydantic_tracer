"""Run an agent with a trace logger, then read back what it saved.

    python examples/basic.py

The model is a scripted double, so the example needs no API key; in real use you would hand the
agent a model ID like `'openai:gpt-5'` and change nothing else.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from pydantic_tracer import TraceLogger

TURNS: list[list[Any]] = [
    [
        ThinkingPart('The refund depends on the booking, so look it up first.'),
        ToolCallPart('lookup_booking', {'code': 'XA7Q2'}, tool_call_id='call_00'),
    ],
    [TextPart('Your flight was cancelled, so 240.00 is on its way back to you.')],
]


def scripted_model() -> FunctionModel:
    """A model that answers each request with the next turn, so the example is reproducible."""
    turn = 0

    def responder(messages: list[Any], model_request_parameters: Any) -> ModelResponse:
        nonlocal turn
        parts = TURNS[min(turn, len(TURNS) - 1)]
        turn += 1
        return ModelResponse(parts=list(parts), model_name='gpt-5-2025-11-01')

    return FunctionModel(responder, model_name='openai:gpt-5')


tracer = TraceLogger(Path('traces'))
agent = Agent(
    scripted_model(),
    name='support',
    instructions='You are a support agent for an airline.',
    capabilities=[tracer],
)


@agent.tool_plain
def lookup_booking(code: str) -> str:
    """Find a booking by confirmation code.

    Args:
        code: the confirmation code the passenger was given
    """
    return f'booking {code}: flight cancelled, refund 240.00'


result = agent.run_sync('My flight was cancelled, what are my options?')
path = tracer.last_path
assert path is not None

print(f'output:   {result.output}')
with gzip.open(path) as handle:  # reads a gzipped trace, and a plain one just as well
    text = handle.read().decode('utf-8')
print(f'trace:    {path}  ({path.stat().st_size:,} bytes on disk, {len(text.encode()):,} of JSON)\n')

trace = json.loads(text)
run = trace['run']
print(f'status:   {run["status"]} in {run["duration_seconds"]} s over {run["model_request_count"]} model requests')
print(f'tokens:   {trace["usage"]["input_tokens"]} in, {trace["usage"]["output_tokens"]} out')
print(f'prompt:   {run["prompt"]}')
print(f'instruct: {run["instructions"]}')

print('\ntools the model was offered:')
for tool in trace['tools']:
    parameters = ', '.join(tool['parameters_json_schema'].get('properties', {}))
    print(f'  {tool["name"]} ({parameters}) — {tool["description"]}')

print('\nwhat the model did:')
for request in trace['model_requests']:
    parts = ', '.join(
        part['tool_name'] if part['kind'] == 'tool-call' else f'{part["kind"]} {part["chars"]} chars'
        for part in request['response_parts']
    )
    print(f'  request {request["step"]}: {parts}')

print('\nwhat the tools returned:')
for call in trace['tool_calls']:
    print(f'  {call["tool_name"]}({call["args"]}) -> {call["status"]}: {call["result"]}')

print('\nfull record keys:', ', '.join(trace))
print(f'view it:  python -m pydantic_tracer {path}')
