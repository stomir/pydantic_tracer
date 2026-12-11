# pydantic-tracer

Attach a logger to a [Pydantic AI](https://pydantic.dev/docs/ai/) agent; after each run it saves one
gzipped JSON file with the whole conversation the model saw, and `python -m pydantic_tracer` turns one
of those files into a page you can read.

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

Runs that fail or are cancelled are traced too, with the exception and its traceback.

## Usage

Attach it to the agent for every run, or to one run only:

```python
from pydantic_tracer import TraceLogger

tracer = TraceLogger('traces')
agent = Agent('openai:gpt-5', capabilities=[tracer])
result = agent.run_sync('hello', capabilities=[TraceLogger('debug-traces')])
```

`tracer.last_path` and `tracer.paths` name the files it wrote. `TraceLogger` is an ordinary Pydantic
AI capability, so it composes with others: `capabilities=[TraceLogger(), WebSearch()]`.

`examples/basic.py` runs a scripted agent end to end and prints what its trace contains.

## Viewing a trace

```bash
python -m pydantic_tracer traces/support-01a1fe40-….json.gz   # compressed or not
```

One trace becomes one self-contained HTML page: everything that happened, in the order it happened,
colour-coded by what each event is — instructions and tool list first, then reasoning, answers, tool
calls with their arguments and results, model requests with their token counts, anything the model had
to redo, and how the run ended, under a plain header of totals. A tool call, its result and any
refusal that came with it sit in one card, where the call happened; tool lists and request bars fold to
a line each until you open them. It serves the page on a free high port, opens it in a browser, and
exits once the browser has taken the page.

The page asks for nothing else — no script, no stylesheet, no second request — so it keeps working
after the server is gone, and the same file can be mailed or archived. `render_html` is that page,
public for anyone holding a record from somewhere other than a file.

| Option | What it does |
| --- | --- |
| `--md` | Print a Markdown digest to stdout instead of serving a page. |
| `-o, --html-file PATH` | Also write the page to `PATH`. |
| `--no-browser` | Print the URL instead of opening a browser. |
| `--port`, `--host` | Serve on a chosen port or address instead of a free one on `127.0.0.1`. |
| `--timeout S` | How long to wait for the browser to fetch the page (default 20). |
| `--linger S` | Extra seconds to keep serving once it has (default 1). |

Nothing fetched the page — no browser, `--no-browser` — and the page is written next to the trace as
`<trace>-view.html` and the command exits `1` rather than failing. The browser is whatever Python's
`webbrowser` finds: `$BROWSER`, then `xdg-open`, then the rest.

### Reviewing a trace as Markdown

`--md` prints the same trace as a Markdown digest to stdout instead of serving a page — what an agent
reads, or what you pipe into `less` or a file:

```bash
python -m pydantic_tracer --md traces/support-01a1fe….json.gz
```

The digest is one compact document: the run's header and totals, its instructions and the tools on
offer, the conversation in order (each tool call with the result that answered it), anything the model
had to redo, and how it ended. Long content is clipped with the count of characters left out, so a
large trace still fits a reader's window. `render_markdown` is that digest, public for anyone holding
a record from somewhere other than a file.

## What goes in the file

A record is one line of JSON, gzipped into the file it lands in. It opens with the versions
(`schema_version`, `tracer_version`, `pydantic_ai_version`) and `written_at`, then a header for the
agent — name, model, output type — and one for the run: ids, status, timing, counts, the prompt, and
the instructions as they reached the model. Then what happened: `models`, `usage`, `tools` with their
parameter schemas, `model_requests`, `tool_calls`, `tool_validation_errors`,
`output_validation_errors`, `part_summary`, `output`, `error`.

`messages` is last and is Pydantic AI's own serialized message format, so nothing is filtered out on
the way in; everything above it is derived from it, for reading the trace top-down. A record also
carries the rest of what Pydantic AI reports about each thing it describes — a tool definition keeps
its `sequential` and `defer_loading` flags, a usage record keeps every token count `RunUsage` has —
under Pydantic AI's own field names.

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `dir` | `pydantic_traces` | Directory to write into, created if missing. |
| `file_name` | `{agent}-{run_id}.json.gz` | Template over `{agent}`, `{run_id}`, `{conversation_id}`, `{model}`, `{status}`, `{utc}`, `{sequence}`. A `/` in it makes subdirectories. |
| `compress` | `True` | Gzip the file; `False` leaves the plain JSON line for reading, grepping or diffing as it is. The extension is the template's business either way — the writer compresses what you ask for, and a reader tells by the bytes. |
| `id`, `description`, `defer_loading` | `None`, `None`, `False` | The ordinary capability options. |

## Details

- **Gzipped by default.** A run's history repeats itself, so it is nearly free size: the example
  run's 6.4 KB of JSON lands as 1.4 KB. `zcat` and `jq` read it, and the header carries no
  timestamp, so the same record writes the same bytes.
- **Writes are atomic.** A temporary file and a rename at mode `0600`, because prompts carry
  whatever the user typed.
- **Nothing raises into the run.** A trace that cannot be built or written is logged on the
  `pydantic_tracer` logger and warned about, and the run continues.
- **Concurrent runs stay apart**, each captured on its own, keyed by its run id.
- **Dead ends are recorded, not hidden.** A tool call's ending goes in `status`
  (`awaiting_approval`, `deferred`, `retry`), and a parked call leaves `finished_at` and
  `duration_seconds` null, because nothing ran. Rejected work appears twice: as the retried tool
  return in `messages`, and in `tool_validation_errors` or `output_validation_errors` with the error
  the model was sent.
- **`tool_calls` is what the model called to get an answer.** A structured answer arriving as a
  `final_result` tool call is counted in `output` instead.
- **A failed run still has a trace**, with everything up to the failure and the half-finished part
  as `state: "interrupted"`. Durable execution (Temporal, DBOS, …) splits a conversation across
  processes, so a trace holds what its own process saw.

## Development

```bash
uv pip install -e ".[dev]"   # or pip install -e ".[dev]"
pytest
ruff check pydantic_tracer tests examples
```
