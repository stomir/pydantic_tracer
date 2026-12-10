# pydantic-tracer

Attach a logger to a [Pydantic AI](https://pydantic.dev/docs/ai/) agent; after each run it saves one
gzipped JSON file with the whole conversation the model saw.

```python
from pydantic_ai import Agent
from pydantic_tracer import TraceLogger

agent = Agent(
    'openai:gpt-5',
    instructions='You are terse.',
    capabilities=[TraceLogger('traces')],
)
result = agent.run_sync('What is 2 + 2?')
# -> traces/agent-0198c5e0-….json.gz   (an unnamed agent traces as "agent"; give it a name and it uses that)
```

The file holds the instructions and first user prompt, every tool definition with its description
and parameter schema, the model's text and reasoning parts, each tool call with its arguments and
duration, per-request token usage, the final output, and the full message history in Pydantic AI's
canonical format. Runs that fail or are cancelled are traced too, with the exception and its
traceback. The file is gzipped — `TraceLogger(compress=False)` keeps it plain text — and
`python -m pydantic_tracer` turns any one of those files into a page you can read, compressed or not.

## Install

```bash
pip install .                # from a checkout; the package is not on PyPI yet
```

Needs Pydantic AI 2.71 or newer.

## Usage

Attach it to the agent for every run, or to one run only:

```python
from pydantic_tracer import TraceLogger

tracer = TraceLogger('traces')
agent = Agent('openai:gpt-5', capabilities=[tracer])
result = agent.run_sync('hello', capabilities=[TraceLogger('debug-traces')])
```

`tracer.last_path` and `tracer.paths` name the files it wrote. `TraceLogger` is an ordinary
Pydantic AI capability, so it composes with others: `capabilities=[TraceLogger(), WebSearch()]`.

`examples/basic.py` runs a scripted agent end to end and prints what its trace contains:

```bash
python examples/basic.py
```

### Viewing a trace

```bash
python -m pydantic_tracer traces/support-01a1fe40-….json.gz
```

That turns one trace into one self-contained HTML page: a feed of everything that happened, in the
order it happened, colour-coded by what each event is — the instructions and the tool list first,
then the reasoning, answers, tool calls with their arguments and results, model requests with their
token counts, anything the model had to redo, and how the run ended, over a plain header of totals.
A tool call, its result and any refusal that came with it sit in one card, where the call happened.
Tool lists and request bars fold to a line each until you open them. It serves the page on a free
high port, opens it in a browser, and exits once the browser has taken the page.

The page asks for nothing else — no script, no stylesheet, no second request — so it keeps working
after the server is gone, and the same file can be mailed or archived. JSON blocks arrive already
coloured — keys, strings, numbers and bare words each in their own hue — painted by the same
renderer rather than a script. `render_html` is that page, public for anyone holding a record from
somewhere other than a file.

| Option | What it does |
| --- | --- |
| `-o, --html-file PATH` | Also write the page to `PATH`. |
| `--no-browser` | Print the URL instead of opening a browser. |
| `--port`, `--host` | Serve on a chosen port or address instead of a free one on `127.0.0.1`. |
| `--timeout S` | How long to wait for the browser to fetch the page (default 20). |
| `--linger S` | Extra seconds to keep serving once it has (default 1). |

Nothing fetched the page — no browser, `--no-browser` — and the page is written next to the trace as
`<trace>-view.html` and the command exits `1` rather than failing. The browser is whatever Python's
`webbrowser` finds, which is `$BROWSER`, then `xdg-open`, then the rest.

### What goes in the file

A record is one line of JSON, gzipped into the file it lands in, shown here indented and annotated.

```jsonc
{
  "schema_version": 1,
  "tracer_version": "0.1.0",
  "pydantic_ai_version": "2.71.0",
  "written_at": "2026-11-21T12:10:56.511Z",

  "agent": {"name": "support", "model_id": "openai:gpt-5", "output_type": "SupportAnswer"},

  "run": {
    "id": "01a1fe04-4a73-7080-94e4-9540735e4ab2",
    "conversation_id": "01a1fe04-4a73-7080-94e4-95413c4f7730",
    "status": "ok",                            // or "error", "cancelled"
    "started_at": "2026-11-21T12:10:56.505Z",
    "finished_at": "2026-11-21T12:10:56.511Z",
    "duration_seconds": 0.006,
    "prompt": "My flight was cancelled, what are my options?",
    "instructions": "You are a support agent for an airline.",   // the system prompt as it reached the model
    "model_request_count": 2,
    "tool_call_count": 1,
    "message_count": 5,
    "new_message_count": 5                     // what this run added, not the history it was handed
  },

  "models": {"requested": ["openai:gpt-5"], "responded": ["gpt-5-2025-11-01"]},
  "usage": {"input_tokens": 123, "output_tokens": 37, "cost": null, …, "requests": 2, "tool_calls": 1},

  "tools": [                                   // what the model was offered, with its parameter schema
    {
      "name": "lookup_booking",
      "description": "Find a booking by confirmation code.",
      "kind": "function",
      "parameters_json_schema": {"type": "object", "properties": {"code": {"type": "string"}}, …},
      "return_schema": {"type": "string"},
      "first_seen_step": 1,                    // steps count from 1
      "seen_steps": [1, 2]                     // a definition that changed mid-run gets its own entry
    }
  ],

  "model_requests": [
    {
      "step": 1, "attempt": 1,                // attempt > 1 means a fallback model or a retried request
      "started_at": "2026-11-21T12:10:56.506Z", "finished_at": "…", "duration_seconds": 0.001,
      "model_id": "openai:gpt-5", "response_model_name": "gpt-5-2025-11-01",
      "streaming": false, "thinking": null, "cache": null,
      "output_mode": "auto", "output_object": {"name": "SupportAnswer", "json_schema": {…}},
      "tools": {"lookup_booking": "visible"},  // what the model could call, and how
      "native_tools": [],
      "response_parts": [{"kind": "thinking", "chars": 35}, {"kind": "tool-call", "tool_name": "lookup_booking"}],
      "usage": {"input_tokens": 58, "output_tokens": 13, …},
      "error": null
    }
  ],

  "tool_calls": [
    {
      "step": 1, "tool_name": "lookup_booking", "tool_call_id": "call_00", "kind": "function",
      "args": {"code": "XA7Q2"},
      "started_at": "…", "finished_at": "…", "duration_seconds": 0.204,
      "status": "ok",                          // or "retry", "failed", "error", "awaiting_approval", "deferred", "skipped"
      "error": null,
      "result": "booking XA7Q2: flight cancelled, refund 240.00"   // the value Python returned
    }
  ],
  "tool_validation_errors": [],                // calls whose arguments were rejected, with the error sent back
  "output_validation_errors": [],              // answers the model was told to redo, recorded the same way

  "part_summary": {"thinking": {"count": 1, "chars": 35}, "tool-call": {"count": 2, "chars": 0}, …},
  "output": {"summary": "Refunded 240.00 for the cancelled flight.", "refund_amount": null},
  "error": null,                               // {"type", "message", "traceback"} when the run failed

  "messages": [ /* the whole history: user prompt, thinking, tool calls, tool returns, text */ ]
}
```

`messages` is Pydantic AI's own serialized message format, so nothing is filtered out on the way to
the file. Everything above it is derived from it, for reading the trace top-down: what was asked,
what was offered, what the model did about it, and how long each part took.

`…` marks abridged values. A record also carries the rest of what Pydantic AI reports about the
thing it describes — a tool definition keeps its `sequential` and `defer_loading` flags, a usage
record keeps every token count `RunUsage` has — under Pydantic AI's own field names.

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `dir` | `pydantic_traces` | Directory to write into, created if missing. |
| `file_name` | `{agent}-{run_id}.json.gz` | Template over `{agent}`, `{run_id}`, `{conversation_id}`, `{model}`, `{status}`, `{utc}`, `{sequence}`. A `/` in it makes subdirectories. |
| `compress` | `True` | Gzip the file. `False` leaves the plain JSON line, for reading, grepping or diffing it as it is. The extension is the template's business either way: the writer compresses what you ask it to, and a reader tells by the bytes rather than the name. |
| `id`, `description`, `defer_loading` | `None`, `None`, `False` | The ordinary capability options. |

## Details

- **Files are gzipped by default.** A run's history says the same things over and over, so
  compression is nearly free size — this repo's example run writes 6.4 KB of JSON as 1.4 KB, and it
  does more the longer a run gets. `zcat`, `zless` and `gzip -d` read it, and `jq` after a pipe; the
  viewer tells a compressed file by its first two bytes, so it opens either kind, and the gzip header
  carries no timestamp, so the same record writes the same bytes. Only trace files are compressed:
  the page the viewer writes is plain HTML.
- **Files are atomic.** A trace lands through a temporary file and a rename, so a reader never sees
  half a file, and mode `0600` because prompts and tool output carry whatever the user typed.
- **Nothing raises into the run.** If a trace cannot be built or written, it is reported on the
  `pydantic_tracer` logger and as a `UserWarning`, and the run continues.
- **Concurrent runs stay apart.** Each run is captured on its own, keyed by its run id, so one
  logger instance on a shared agent records each of them separately.
- **Dead ends are recorded, not hidden.** A tool call gets its ending in `status`: a call waiting on
  a person is `"awaiting_approval"`, one handed to something outside the agent is `"deferred"`, one
  the tool asked the model to retry is `"retry"`; a parked call leaves `finished_at` and
  `duration_seconds` null, because nothing ran. Rejected work appears twice over: as the retried
  tool return in `messages`, and in `tool_validation_errors` (bad arguments) or
  `output_validation_errors` (a rejected answer) with the error the model was sent. A streamed answer
  is recorded once, not once per chunk.
- **`tool_calls` is what the model called to get an answer.** A structured answer that arrives as a
  `final_result` tool call is the run's output, so it is counted in `output`, not as a tool call.
- **A failed run still has a trace.** Its history holds everything up to the failure, with the
  half-finished request or response left as `state: "interrupted"`.
- **Durable execution** (Temporal, DBOS, …) runs a conversation across processes, so a trace holds
  what its own process saw of the run.

## Development

```bash
uv pip install -e ".[dev]"   # or pip install -e ".[dev]"
pytest
ruff check pydantic_tracer tests examples
```
