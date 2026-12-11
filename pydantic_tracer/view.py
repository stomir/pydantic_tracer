"""One saved trace as a page you can read, run as `python -m pydantic_tracer`.

    python -m pydantic_tracer traces/support-01a1fe….json.gz

`--md` prints the same trace as a Markdown digest to stdout instead of serving a page — what an agent
reads, or what you pipe into `less` or a file.

The page is one chronological feed, colour-coded by what each event is: the instructions and the
tool list the run started with, then the reasoning, answers, tool calls and results in the order
they actually happened, and the raw record at the end. It is one self-contained HTML document — no
scripts, no stylesheets, no requests of its own — so it still reads after the server stops, and the
same file can be mailed or archived. The command serves it on a free high port, opens the browser,
waits until the browser has taken the page, then shuts the server down and exits. A trace is gzipped
by default, and reading one means sniffing its first two bytes: the extension is whatever the
file-name template made it.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import re
import sys
import threading
import time
import webbrowser
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TypedDict, cast

from typing_extensions import override

from .record import JSONObject, JSONValue

__all__ = ['PageServer', 'main', 'render_html', 'render_markdown']

_SECTIONS = (('timeline', 'Timeline'), ('setup', 'Instructions & tools'), ('raw', 'Raw record'))
"""Where the page can jump to."""

_KIND_TITLES = {'call': 'tool call', 'return': 'tool result', 'part': 'unknown part'}
"""Chips whose wording differs from the kind they name; the rest show their kind as called.
The kind must be said out loud, or the colours cannot be read."""

_PART_KINDS = {
    'thinking': 'reasoning',
    'text': 'answer',
    'user-prompt': 'user',
    'retry-prompt': 'user',
}
"""Which colour a message part of each kind earns; anything else is shown as an unknown part."""

_LABELS = {'awaiting_approval': 'awaiting approval', 'retry': 'retried by the tool'}
"""Statuses whose words differ from their key; `_label_or` shows the rest as they are called."""

_TOOL_KEYS = ('name', 'description', 'kind', 'parameters_json_schema')
"""What a tool definition shows by name; the rest is collected underneath."""

_MESSAGE_KEYS = (
    'kind',
    'parts',
    'timestamp',
    'instructions',
    'state',
    'usage',
    'model_name',
    'finish_reason',
    'run_id',
    'conversation_id',
    'metadata',
)
"""What a message shows as its own header; anything else is shown as JSON."""

_PART_KEYS = (
    'part_kind',
    'content',
    'timestamp',
    'args',
    'tool_name',
    'tool_call_id',
    'tool_kind',
    'outcome',
    'retry',
    'id',
    'metadata',
)
"""What a part shows as its own text; anything else is shown as JSON."""

_BASE64 = re.compile('[A-Za-z0-9+/=]+')
"""What a data URI can be built from. Anything else is a note about content rather than content."""

_JSON_TOKEN = re.compile(r'("(?:[^"\\]|\\.)*")(\s*:)?|\btrue\b|\bfalse\b|\bnull\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')
"""One piece of pretty-printed JSON per match: a quoted token (with its colon if it is a key),
or one bare word. Only ever applied to text `json.dumps` produced, where the shapes are known."""

_GZIP_MAGIC = b'\x1f\x8b'
"""The two bytes a gzip file starts with. The writer compresses by default, so the reader learns what
a file is from its first two bytes rather than its extension."""

_UNREADABLE = (OSError, ValueError, EOFError, zlib.error)
"""Everything that can go wrong between a trace file and a record: the file itself, the gzip layer —
a truncated or garbled stream, past the magic number checked above — and the JSON, whose
`JSONDecodeError` and `UnicodeDecodeError` are both `ValueError`."""

_STYLE = """
:root {
  color-scheme: light dark;
  --line: rgba(128, 128, 128, .3);
  --wash: rgba(128, 128, 128, .1);
  --muted: #6b7280;
  --ok: #1a7f37;
  --bad: #b3261e;
  --warn: #9a6700;
  --t-system: #9a6700;
  --t-request: #57606a;
  --t-user: #1f6feb;
  --t-reasoning: #8250df;
  --t-call: #bc4c00;
  --t-return: #0b7285;
  --t-answer: #1a7f37;
  --t-part: #57606a;
  --t-finished: #1a7f37;
  --j-key: #8250df;
  --j-str: #9a4d00;
  --j-num: #1a7f37;
  --j-lit: #0550ae;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --muted: #9ca3af; --ok: #4ac26b; --bad: #f2544d; --warn: #d9a441;
    --t-system: #d29922; --t-request: #8b949e; --t-user: #79c0ff; --t-reasoning: #d2a8ff;
    --t-call: #f0883e; --t-return: #56d4dd; --t-answer: #4ac26b; --t-part: #8b949e;
    --t-finished: #4ac26b;
    --j-key: #d2a8ff; --j-str: #f0883e; --j-num: #4ac26b; --j-lit: #79c0ff;
  }
}
* { box-sizing: border-box; }
body { margin: 0; font: 15px/1.55 system-ui, -apple-system, Segoe UI, sans-serif;
  background: Canvas; color: CanvasText; }
main { max-width: 1060px; margin: 0 auto; padding: 28px 20px 90px; }
h1 { margin: 0 0 4px; font-size: 22px; }
h2 { margin: 34px 0 12px; font-size: 13px; letter-spacing: .07em; text-transform: uppercase; color: var(--muted); }
nav { display: flex; gap: 14px; flex-wrap: wrap; margin: 16px 0 0; font-size: 13px; }
nav a { color: var(--muted); text-decoration: none; }
nav a:hover { text-decoration: underline; }
.row { display: flex; gap: 8px 14px; flex-wrap: wrap; align-items: baseline; }
dl.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin: 18px 0 0; }
dl.stats > div { border: 1px solid var(--line); border-radius: 10px; padding: 9px 12px; }
dt { font-size: 11px; letter-spacing: .05em; text-transform: uppercase; color: var(--muted); }
dd { margin: 2px 0 0; font-variant-numeric: tabular-nums; }
ol.tl { list-style: none; margin: 24px 0 0; padding: 0; }
ol.tl > li { border: 1px solid var(--line); border-left: 3px solid var(--tone, var(--muted));
  border-radius: 12px; padding: 12px 14px; margin: 0 0 10px; }
.ev-system { --tone: var(--t-system); }
.ev-request { --tone: var(--t-request); }
.ev-user { --tone: var(--t-user); }
.ev-reasoning { --tone: var(--t-reasoning); }
.ev-call { --tone: var(--t-call); }
.ev-return { --tone: var(--t-return); }
.ev-answer { --tone: var(--t-answer); }
.ev-part { --tone: var(--t-part); }
.ev-finished { --tone: var(--t-finished); }
.chip { display: inline-block; font-size: 11px; font-weight: 650; letter-spacing: .06em;
  text-transform: uppercase; color: var(--tone, var(--muted)); }
pre .jk { color: var(--j-key); }
pre .js { color: var(--j-str); }
pre .jn { color: var(--j-num); }
pre .jl { color: var(--j-lit); }
.tooldef { border: 1px solid var(--line); border-radius: 10px; padding: 9px 12px; margin: 8px 0 0; }
.tooldef summary b { color: CanvasText; font-size: 14px; }
.head { display: flex; gap: 8px 12px; flex-wrap: wrap; align-items: baseline; font-size: 13px; color: var(--muted); }
.head b { color: CanvasText; font-size: 14px; }
.head .sp { flex: 1; }
pre { margin: 10px 0 0; padding: 10px 12px; border: 1px solid var(--line); border-radius: 10px; background: var(--wash);
  font: 12.5px/1.5 var(--mono); white-space: pre-wrap; overflow-x: auto; overflow-wrap: anywhere; }
blockquote { margin: 10px 0 0; padding: 0 0 0 12px; border-left: 3px solid var(--line); white-space: pre-wrap; }
.badge { border: 1px solid var(--line); border-radius: 999px; padding: 1px 10px; font-size: 12px; white-space: nowrap; }
.badge.ok, .badge.success { color: var(--ok); }
.badge.error, .badge.failed, .badge.interrupted { color: var(--bad); }
.badge.awaiting_approval, .badge.deferred, .badge.skipped, .badge.retry, .badge.retried, .badge.cancelled {
  color: var(--warn);
}
.mono { font-family: var(--mono); font-size: 12.5px; }
.dim { color: var(--muted); }
img.media { max-width: 320px; max-height: 240px; display: block; margin: 10px 0 0;
  border: 1px solid var(--line); border-radius: 10px; }
summary { cursor: pointer; font-size: 13px; color: var(--muted); }
.note { border-left: 3px solid var(--bad); background: var(--wash); padding: 10px 12px; margin: 10px 0 0;
  border-radius: 0 10px 10px 0; }
"""


def render_html(record: Mapping[str, JSONValue] | list[JSONValue]) -> str:
    """A whole HTML page for one trace record, ready to write out or serve.

    Nothing in the record is assumed to be there: a trace from an older or newer tracer renders with
    whatever it has, and a section the viewer does not recognise falls back to its JSON.

    Args:
        record: the trace record, as loaded from a file. A bare message history
            (what `all_messages_json` returns) works too and renders as the conversation alone.

    Returns:
        One HTML document, with its own CSS and no requests of its own to make.
    """
    if isinstance(record, list):  # a bare message history, e.g. from `all_messages_json`
        record = {'messages': record}
    run = _mapping(record.get('run'))
    raw = _details('the record exactly as saved', _json_block(record))
    body = [
        _masthead(record, run),
        _timeline(record),
        f'<section id="raw"><h2>Raw record</h2>{raw}</section>' if raw else '',
    ]

    return (
        '<!doctype html>\n'
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(_title(record))}</title>'
        f'<style>{_STYLE}</style></head><body><main>'
        f'{"".join(body)}</main></body></html>\n'
    )


_MD_CLIP = 600
"""How much of one piece of content a digest line shows before it is clipped, with the rest counted."""

_MD_KINDS = {
    'thinking': 'reasoning',
    'text': 'answer',
    'user-prompt': 'user',
    'retry-prompt': 'retry prompt',
}
"""The label a message part of each kind earns in the Markdown digest."""


def render_markdown(record: Mapping[str, JSONValue] | list[JSONValue]) -> str:
    """One trace as a Markdown digest: the agent-readable parallel to render_html's page.

    Nothing in the record is assumed present: a section the trace does not carry is left out, and an
    unknown part kind falls back to its JSON, so the digest stays honest about the evidence it holds.
    Long content is clipped with the count of characters left out, so a large trace still fits a
    reader's window.

    Args:
        record: the trace record, as loaded from a file. A bare message history works too.

    Returns:
        One Markdown document, plain text, making no requests of its own.
    """
    if isinstance(record, list):  # a bare message history, e.g. from `all_messages_json`
        record = {'messages': record}
    lines: list[str] = []
    _md_header(lines, record)
    _md_setup(lines, record)
    _md_timeline(lines, record)
    _md_redos(lines, record)
    _md_result(lines, record)
    return '\n'.join(lines).rstrip() + '\n'


def _md_header(lines: list[str], record: JSONObject) -> None:
    """The title and the totals a reader checks first: who ran, how it ended, what it cost."""
    agent = _mapping(record.get('agent'))
    run = _mapping(record.get('run'))
    usage = _mapping(record.get('usage'))
    name = _text(agent.get('name')) or 'agent'
    model = _text(agent.get('model_id')) or _text(run.get('model_id')) or 'model unknown'
    lines.append(f'# {name} · {model}')

    head = [f'status **{_text(run.get("status")) or "unknown"}**']
    if run_id := _text(run.get('id')):
        head.append(f'run `{run_id}`')
    if conversation := _text(run.get('conversation_id')):
        head.append(f'conversation `{conversation}`')
    lines.append(' · '.join(head))

    stats: list[str] = []
    if duration := _seconds(run.get('duration_seconds')):
        stats.append(duration)
    for key, label in (
        ('model_request_count', 'model requests'),
        ('tool_call_count', 'tool calls'),
        ('message_count', 'messages'),
    ):
        if (value := _count(run.get(key))) != '—':
            stats.append(f'{value} {label}')
    tokens_in, tokens_out = _count(usage.get('input_tokens')), _count(usage.get('output_tokens'))
    if tokens_in != '—' or tokens_out != '—':
        stats.append(f'{tokens_in} tokens in / {tokens_out} tokens out')
    if stats:
        lines.append(' · '.join(stats))
    lines.append('')


def _md_setup(lines: list[str], record: JSONObject) -> None:
    """What the model was set up with: its instructions and the tools on offer."""
    if instructions := _text(_mapping(record.get('run')).get('instructions')):
        lines += ['## Instructions', '', f'> {_clip(instructions)}', '']
    tools = _list(record.get('tools'))
    if tools:
        lines += ['## Tools', '']
        for raw in tools:
            tool = _mapping(raw)
            line = f'- `{_text(tool.get("name")) or "tool"}{_signature(tool.get("parameters_json_schema"))}`'
            if description := _text(tool.get('description')):
                line += f' — {_clip(description)}'
            lines.append(line)
        lines.append('')


def _md_timeline(lines: list[str], record: JSONObject) -> None:
    """The conversation as one feed, in order: prompts, reasoning, answers, and each tool call with
    the result that answered it. A call and its return sit on one line, where the call happened."""
    messages = [_mapping(message) for message in _list(record.get('messages'))]
    entries: dict[str, JSONObject] = {}
    for raw in _list(record.get('tool_calls')):
        call = _mapping(raw)
        if call_id := _text(call.get('tool_call_id')):
            _ = entries.setdefault(call_id, call)
    returns: dict[str, JSONObject] = {}
    for message in messages:
        for raw in _list(message.get('parts')):
            part = _mapping(raw)
            if _text(part.get('part_kind')) == 'tool-return' and (call_id := _text(part.get('tool_call_id'))):
                _ = returns.setdefault(call_id, part)

    lines += ['## Timeline', '']
    answered: set[str] = set()
    shown = False
    for message in messages:
        for raw in _list(message.get('parts')):
            if line := _md_part(_mapping(raw), entries, returns, answered):
                lines.append(line)
                shown = True
    if not shown:
        lines.append('_nothing the digest can place in time_')
    lines.append('')


def _md_part(
    part: JSONObject, entries: dict[str, JSONObject], returns: dict[str, JSONObject], answered: set[str]
) -> str | None:
    """One message part as one digest line, or `None` when another line already shows it."""
    kind = _text(part.get('part_kind')) or 'part'
    call_id = _text(part.get('tool_call_id'))

    if kind == 'tool-call':
        entry = entries.pop(call_id, None) if call_id else None
        return_part = returns.get(call_id) if call_id else None
        if return_part is not None:
            _ = answered.add(call_id)
        bits = [f'**call** `{_text(part.get("tool_name")) or "a tool"}({_md_inline(part.get("args"))})`']
        status = _text(entry.get('status')) if entry else ''
        if status:
            bits.append(status)
        duration = _seconds(entry.get('duration_seconds')) if entry else ''
        if duration:
            bits.append(duration)
        line = '- ' + ' · '.join(bits)
        if return_part is not None:
            line += f'  → {_md_inline(return_part.get("content"))}'
            if (outcome := _text(return_part.get('outcome'))) and outcome != 'success':
                line += f' ({outcome})'
        return line

    if kind == 'tool-return':
        if call_id and call_id in answered:
            return None  # the call it answers already shows this result
        outcome = _text(part.get('outcome'))
        line = f'- **return** from `{_text(part.get("tool_name")) or "a tool"}`'
        if outcome and outcome != 'success':
            line += f' · {outcome}'
        if content := _text(part.get('content')):
            line += f': {_clip(content)}'
        return line

    if kind in _MD_KINDS:
        content = _text(part.get('content'))
        return f'- **{_MD_KINDS[kind]}** {_clip(content)}' if content else f'- **{_MD_KINDS[kind]}**'

    other = _left(part, _PART_KEYS)
    label = kind.replace('-', ' ')
    return f'- **{label}** {_md_inline(other)}' if other else f'- **{label}**'


def _md_redos(lines: list[str], record: JSONObject) -> None:
    """What the model had to send again: refused tool calls and answers, with the error it was sent."""
    items: list[str] = []
    for key, what in (('tool_validation_errors', 'tool call'), ('output_validation_errors', 'answer')):
        for raw in _list(record.get(key)):
            item = _mapping(raw)
            error = _mapping(item.get('error'))
            name = _text(item.get('tool_name')) or 'the model'
            kind = _text(error.get('type')) or 'error'
            message = _clip(_text(error.get('message')))
            items.append(f'- **{what}** `{name}` rejected — {kind}: {message}')
    if items:
        lines += ['## What the model had to redo', '', *items, '']


def _md_result(lines: list[str], record: JSONObject) -> None:
    """How the run ended: its status, the final output, any error, and what the history holds."""
    status = _text(_mapping(record.get('run')).get('status')) or 'unknown'
    lines += ['## Result', '', f'status **{status}**']
    if record.get('output') is not None:
        lines.append(f'output: {_md_inline(record.get("output"))}')
    if error := _mapping(record.get('error')):
        lines.append(f'error **{_text(error.get("type")) or "error"}**: {_clip(_text(error.get("message")))}')
    if summary := _mapping(record.get('part_summary')):
        chips = ', '.join(
            f'{_count(_mapping(counts).get("count"))} {kind.replace("-", " ")}' for kind, counts in summary.items()
        )
        lines.append(f'parts: {chips}')
    lines.append('')


def _clip(text: str, maximum: int = _MD_CLIP) -> str:
    """Content as one readable piece, clipped when it runs long, with the count of what was left out."""
    if len(text) <= maximum:
        return text
    return f'{text[:maximum]}… (+{len(text) - maximum:,} chars)'


def _md_inline(value: JSONValue) -> str:
    """A value as one compact piece: a string stays the text it is, a structure becomes compact JSON.

    A tool argument the provider sent as a one-line JSON string is read back as the object it holds,
    the same unembedding the page does, so the digest shows the arguments, not their packaging.
    """
    if isinstance(value, str):
        return _clip(value)
    return _clip(json.dumps(_unembed(value), ensure_ascii=False, default=str, separators=(',', ':')))


@dataclass
class PageServer:
    """Serves one HTML document on a high port until something fetches it.

    The document is all it knows, and it is the answer to every request for the root path, so a
    browser that has taken the page needs nothing else from the port afterwards and the server can
    be stopped.
    """

    document: str
    host: str = '127.0.0.1'
    port: int = 0
    """Port to bind. `0` lets the OS pick a free one, which is what you want next to a dev server."""

    fetched: threading.Event = field(init=False, repr=False, default_factory=threading.Event)
    """Set once the document has been written out to a client."""

    _server: ThreadingHTTPServer | None = field(default=None, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)

    @property
    def url(self) -> str:
        """Where the page is answering, once `start` has bound the socket."""
        port = self._server.server_address[1] if self._server else self.port
        return f'http://{self.host}:{port}/'

    def start(self) -> None:
        """Bind the socket and answer requests in a background thread."""
        document, fetched = self.document, self.fetched

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                path = self.path.partition('?')[0]
                if path in ('/', '/index.html'):
                    body = document.encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    _ = self.wfile.write(body)
                    fetched.set()
                elif path.startswith('/favicon'):
                    self.send_response(204)  # a browser always asks; there is nothing to give it
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            @override
            def log_message(self, format: str, *args: object) -> None:
                """Quiet: this server exists to hand over one page, not to keep an access log."""

        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, name='pydantic-tracer', daemon=True)
        self._thread.start()

    def wait_until_fetched(self, timeout: float) -> bool:
        """Wait until a client has taken the page. `False` if nobody came within `timeout` seconds."""
        return self.fetched.wait(timeout)

    def stop(self, *, linger: float = 0.0) -> None:
        """Close the socket and end the thread, after letting anything else the browser wants arrive."""
        server, thread = self._server, self._thread
        if server is None or thread is None:
            return
        if linger > 0:
            time.sleep(linger)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        self._server = None
        self._thread = None


class _Args(TypedDict):
    """What the parsed command line holds, field by field. `argparse` namespaces are untyped."""

    trace: Path
    port: int
    host: str
    html_file: Path | None
    md: bool
    no_browser: bool
    timeout: float
    linger: float


def main(argv: Sequence[str] | None = None) -> int:
    """Show one trace file in a browser, then stop serving it.

    Args:
        argv: arguments, as `sys.argv[1:]` would be. `None` reads the real command line.

    Returns:
        `0` when a client took the page, `1` when nothing did — the page is still written out, so a
        headless run leaves something viewable behind — and `2` when the trace could not be read or
        the port could not be bound.
    """
    args = _parse_args(argv)
    trace, host, port = args['trace'], args['host'], args['port']

    try:
        record = _read_trace(trace)
    except _UNREADABLE as error:
        print(f'could not read {trace}: {error}', file=sys.stderr)
        return 2

    if args['md']:
        print(render_markdown(record), end='')  # already ends with a newline; stdout is the agent's channel
        return 0

    document = render_html(record)
    server = PageServer(document, host=host, port=port)
    try:
        server.start()
    except OSError as error:
        print(f'could not serve on {host}:{port}: {error}', file=sys.stderr)
        return 2

    print(f'{server.url}  {trace}', flush=True)  # flushed: whoever reads this line scrapes the URL off it
    try:
        if not args['no_browser'] and not webbrowser.open(server.url):
            print('no browser could be opened; open the URL above yourself', flush=True)
        fetched = server.wait_until_fetched(args['timeout'])
    finally:
        server.stop(linger=args['linger'])

    saved = args['html_file']
    if saved is not None:
        _write_page(saved, document)
    if fetched:
        return 0
    print(f'nothing fetched the page within {args["timeout"]:g} s', flush=True)
    if saved is None:
        _write_page(trace.with_name(f'{trace.stem}-view.html'), document)
    return 1


def _write_page(path: Path, document: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(document, encoding='utf-8')
    print(f'page written to {path}', flush=True)


def _parse_args(argv: Sequence[str] | None) -> _Args:
    parser = argparse.ArgumentParser(
        prog='python -m pydantic_tracer',
        description='View one pydantic-tracer trace as a self-contained HTML page, served on a free high port.',
    )
    _ = parser.add_argument('trace', type=Path, help='a trace file written by TraceLogger, gzipped or plain')
    _ = parser.add_argument('-p', '--port', type=int, default=0, help='port to serve on (default: a free one)')
    _ = parser.add_argument('--host', default='127.0.0.1', help='address to bind (default: 127.0.0.1)')
    _ = parser.add_argument('-o', '--html-file', type=Path, default=None, help='also write the page to this file')
    _ = parser.add_argument(
        '--md', action='store_true', help='print a Markdown digest to stdout instead of serving a page'
    )
    _ = parser.add_argument('--no-browser', action='store_true', help='print the URL instead of opening a browser')
    _ = parser.add_argument(
        '--timeout', type=float, default=20.0, metavar='S', help='seconds to wait for the browser (default: 20)'
    )
    _ = parser.add_argument(
        '--linger', type=float, default=1.0, metavar='S', help='extra seconds to serve after the page (default: 1)'
    )
    values: dict[str, object] = vars(parser.parse_args(argv))  # the namespace is untyped: check what it holds
    trace, html_file = values['trace'], values['html_file']
    port, host = values['port'], values['host']
    no_browser, timeout, linger, md = values['no_browser'], values['timeout'], values['linger'], values['md']
    assert isinstance(trace, Path) and (html_file is None or isinstance(html_file, Path)), 'the paths I asked for'
    assert isinstance(port, int) and isinstance(host, str), 'the port and address I asked for'
    assert isinstance(no_browser, bool) and isinstance(timeout, float) and isinstance(linger, float) and isinstance(
        md, bool
    ), 'my own defaults'
    return _Args(
        trace=trace,
        port=port,
        host=host,
        html_file=html_file,
        md=md,
        no_browser=no_browser,
        timeout=timeout,
        linger=linger,
    )


def _read_trace(path: Path) -> Mapping[str, JSONValue] | list[JSONValue]:
    """What a trace file holds: the record, or a bare message history, gzipped or not.

    The format comes from the bytes and not the name: the tracer compresses by default, and a
    file-name template can put any extension on the result, so an extension is a hint and the
    two-byte magic number is the fact.
    """
    raw = path.read_bytes()
    text = (gzip.decompress(raw) if raw[:2] == _GZIP_MAGIC else raw).decode('utf-8')
    loaded = cast(JSONValue, json.loads(text))
    assert isinstance(loaded, (dict, list)), f'{path} holds {type(loaded).__name__}, not a trace record'
    return loaded


# --- Page sections ---


def _masthead(record: JSONObject, run: JSONObject) -> str:
    agent = _mapping(record.get('agent'))
    usage = _mapping(record.get('usage'))
    status = _text(run.get('status')) or 'unknown'
    name = _text(agent.get('name')) or 'agent'
    conversation = _text(run.get('conversation_id'))
    links = ''.join(f'<a href="#{anchor}">{escape(title)}</a>' for anchor, title in _SECTIONS)
    stats = (
        _stat('duration', _seconds(run.get('duration_seconds')))
        + _stat('model requests', _count(run.get('model_request_count')))
        + _stat('tool calls', _count(run.get('tool_call_count')))
        + _stat('messages', _count(run.get('message_count')))
        + _stat('tokens in', _count(usage.get('input_tokens')))
        + _stat('tokens out', _count(usage.get('output_tokens')))
    )
    badge = _label_or(status)
    conversation_html = f'<span class="mono dim">{escape(conversation)}</span>' if conversation else ''
    return (
        '<header>'
        f'<h1>{escape(name)}<span class="dim"> · {escape(_model_of(record))}</span></h1>'
        f'<div class="row"><span class="badge {escape(status)}">{escape(badge)}</span>'
        f'<span class="mono dim">{escape(_text(run.get("id")) or "no run id")}</span>'
        f'{conversation_html}</div>'
        f'<dl class="stats">{stats}</dl>'
        f'<nav>{links}</nav></header>'
    )


# --- The timeline ---


def _timeline(record: JSONObject) -> str:
    """The record as one feed of events, in the order they happened, coloured by what they are."""
    events = _gather_events(record)
    if not events:
        return '<p class="dim">This trace holds nothing the viewer can place in time.</p>'
    return f'<ol class="tl" id="timeline">{"".join(_event_item(event) for event in events)}</ol>'


@dataclass
class _Event:
    """One line of the timeline, gathered before the lines are sorted into chronological order."""

    kind: str
    """Its colour and its chip: one of the `ev-…` kinds the stylesheet knows."""

    order: int
    """Place in the record, the last tie-breaker when two events share a timestamp."""

    when: datetime | None = None
    """When it happened, parsed for sorting. `None` sorts it before anything timed."""

    phase: int = 3
    """Breaks equal timestamps the way a reader expects: a prompt before the request carrying it,
    a request before what that request answered."""

    title: str = ''
    meta: tuple[str, ...] = ()
    body: str = ''
    badge: str = ''
    at: str = ''
    """Timestamp text shown to the reader, kept apart from the parsed `when` used for sorting."""
    anchor: str = ''
    folded: bool = False
    """Show only the kind chip until the reader expands it. Used for the repeated request bars,
    which are scaffolding: their place in the feed is the point, their contents are for close-up."""


def _gather_events(record: JSONObject) -> list[_Event]:
    """Every event a trace describes, merged and sorted.

    The chronology only reads well if each answer sits where it happened, so this walks the record
    once, merging what belongs together before laying anything out: a tool call, its execution and
    its return become one event placed at the call; a rejection rides on the call it rejected; a
    return with no call to answer stands alone; instructions appear when they change.
    """
    run = _mapping(record.get('run'))
    messages = [_mapping(message) for message in _list(record.get('messages'))]
    requests = [_mapping(request) for request in _list(record.get('model_requests'))]
    counter = itertools.count()

    # Execution records, returns and rejections, each keyed by the call it belongs to. The walk
    # claims them as it shows a call, so every fact is shown once, on the event that explains it.
    entries: dict[str, JSONObject] = {}
    anonymous: list[JSONObject] = []
    for raw_call in _list(record.get('tool_calls')):
        call = _mapping(raw_call)
        if call_id := _text(call.get('tool_call_id')):
            _ = entries.setdefault(call_id, call)
        else:
            anonymous.append(call)
    returns: dict[str, JSONObject] = {}
    for message in messages:
        for raw_part in _list(message.get('parts')):
            part = _mapping(raw_part)
            if _text(part.get('part_kind')) == 'tool-return' and (call_id := _text(part.get('tool_call_id'))):
                _ = returns.setdefault(call_id, part)
    rejections: dict[str, list[tuple[str, JSONObject]]] = {}
    for key, what in (('tool_validation_errors', 'tool call'), ('output_validation_errors', 'answer')):
        for raw_item in _list(record.get(key)):
            item = _mapping(raw_item)
            if call_id := _text(item.get('tool_call_id')):
                rejections.setdefault(call_id, []).append((what, item))

    events: list[_Event] = []
    answered: set[str] = set()
    step_times: dict[str, datetime | None] = {}

    carry: datetime | None = None
    for request in requests:
        when = _when(request.get('started_at')) or carry
        carry = when
        _ = step_times.setdefault(_text(request.get('step')), when)
        events.append(_request_event(request, when, next(counter)))

    instructions = _text(run.get('instructions')) or next(
        (text for message in messages if (text := _text(message.get('instructions')))), ''
    )
    shown_instructions = instructions
    carry = _when(run.get('started_at'))
    for message in messages:
        when = _when(message.get('timestamp')) or carry
        carry = when
        stamp = _text(message.get('timestamp'))

        message_instructions = _text(message.get('instructions'))
        if message_instructions and message_instructions != shown_instructions:
            events.append(
                _Event(
                    'system',
                    next(counter),
                    when=when,
                    at=stamp,
                    phase=1,
                    title='instructions changed',
                    body=_quote(message_instructions),
                )
            )
            shown_instructions = message_instructions

        if not requests and _text(message.get('kind')) == 'response':
            events.append(_answered_event(message, when, stamp, next(counter)))

        part_events: list[_Event] = []
        parts_carry = when
        for raw_part in _list(message.get('parts')):
            part = _mapping(raw_part)
            part_when = _when(part.get('timestamp')) or parts_carry
            parts_carry = part_when
            event = _part_event(
                part,
                part_when,
                _text(part.get('timestamp')) or stamp,
                next(counter),
                entries,
                returns,
                answered,
                rejections,
            )
            if event is not None:
                part_events.append(event)

        extras = _left(message, _MESSAGE_KEYS)
        if extras:
            details = _details('other message fields', _json_block(extras))
            if part_events:
                part_events[0].body = details + part_events[0].body
            else:
                part_events.append(_Event('part', next(counter), when=when, at=stamp, body=details))
        events.extend(part_events)

    for _call_id, notes in sorted(rejections.items()):  # rejections whose call is not in this history
        step_time = step_times.get(_text(notes[0][1].get('step')))
        for what, item in notes:
            events.append(_rejection_event(what, item, step_time, next(counter)))
    for call_id, entry in sorted(entries.items()):  # calls the history has no part for: parked, or trimmed away
        events.append(_parked_event(call_id, entry, step_times.get(_text(entry.get('step'))), next(counter)))
    for entry in anonymous:
        events.append(_parked_event('', entry, step_times.get(_text(entry.get('step'))), next(counter)))

    opening = _opening_body(record, run, messages, instructions)
    if opening:
        earliest = _when(run.get('started_at')) or min((event.when for event in events if event.when), default=None)
        events.append(
            _Event(
                'system',
                next(counter),
                when=earliest,
                at=_text(run.get('started_at')),
                phase=0,
                anchor='setup',
                title='instructions & tools',
                body=opening,
            )
        )

    if 'run' in record:
        latest = max((event.when for event in events if event.when), default=None)
        events.append(_finish_event(record, run, latest, next(counter)))

    events.sort(key=lambda event: (event.when or _EPOCH, event.phase, event.order))
    return events


def _request_event(request: JSONObject, when: datetime | None, order: int) -> _Event:
    """One round trip to the inference server: what was offered to the model, and what came back."""
    visibility = _mapping(request.get('tools'))
    shown = ', '.join(f'{name}={_text(state)}' for name, state in visibility.items())
    native = ', '.join(_text(item) for item in _list(request.get('native_tools')))
    answered = _text(request.get('response_model_name'))
    parts = ', '.join(_part_chip(part) for part in _list(request.get('response_parts')))
    attempt = _text(request.get('attempt'))
    lines = [
        f'tools {shown or "none"}',
        f'native tools {native or "none"}',
        f'output mode {_text(request.get("output_mode")) or "unknown"}',
    ]
    if 'streaming' in request:
        lines.append(f'streaming {_text(request.get("streaming"))}')
    meta = (
        f'step {_text(request.get("step"))}',
        f'attempt {attempt}' if attempt and attempt != '1' else '',
        f'answered by {answered}' if answered else '',
        _usage_line(request.get('usage')),
    )
    error = _mapping(request.get('error'))
    body = _row(' · '.join(lines)) + _row(f'answered with: {parts or "nothing"}') + _error_block(error)
    return _Event(
        'request',
        order,
        when=when,
        at=_text(request.get('started_at')),
        phase=2,
        title=_text(request.get('model_id')) or 'model request',
        meta=tuple(item for item in meta if item),
        body=body,
        badge='error' if error else '',
        folded=True,
    )


def _answered_event(message: JSONObject, when: datetime | None, stamp: str, order: int) -> _Event:
    """A model's answer, for a history that carries no request records to hang the metadata on."""
    state = _text(message.get('state'))
    reason = _text(message.get('finish_reason'))
    meta = (_usage_line(message.get('usage')), f'finished {reason}' if reason else '')
    return _Event(
        'request',
        order,
        when=when,
        at=stamp,
        phase=2,
        title=_text(message.get('model_name')) or 'model response',
        meta=tuple(item for item in meta if item),
        badge=state if state and state != 'complete' else '',
        folded=True,
    )


def _part_event(
    part: JSONObject,
    when: datetime | None,
    at: str,
    order: int,
    entries: dict[str, JSONObject],
    returns: Mapping[str, JSONObject],
    answered: set[str],
    rejections: dict[str, list[tuple[str, JSONObject]]],
) -> _Event | None:
    """One message part as a timeline event, or `None` when another event already shows it."""
    kind = _text(part.get('part_kind')) or 'part'
    call_id = _text(part.get('tool_call_id'))
    other = _left(part, _PART_KEYS)
    json_details = _details('part json', _json_block(other)) if other else ''

    if kind == 'tool-call':
        entry = entries.pop(call_id, None) if call_id else None
        notes = rejections.pop(call_id, []) if call_id else []
        return_part = returns.get(call_id) if call_id else None
        if return_part is not None:
            answered.add(call_id)
        return _call_event(part, entry, return_part, notes, when, at, order)

    if kind == 'tool-return':
        if call_id and call_id in answered:
            return None  # the call it answers already shows this result
        outcome = _text(part.get('outcome'))
        return _Event(
            'return',
            order,
            when=when,
            at=at,
            phase=1,
            title=f'from {_text(part.get("tool_name")) or "a tool"}',
            badge=outcome if outcome and outcome != 'success' else '',
            body=_content(part.get('content')) + _retry_note(_mapping(part.get('retry'))) + json_details,
        )

    if kind in _PART_KINDS:
        tone = _PART_KINDS[kind]
        title = 'retry prompt sent back to the model' if kind == 'retry-prompt' else ''
    else:
        tone, title = 'part', kind.replace('-', ' ')
    return _Event(
        tone,
        order,
        when=when,
        at=at,
        phase=1 if tone == 'user' else 3,
        title=title,
        body=_content(part.get('content')) + json_details,
    )


def _call_event(
    part: JSONObject,
    entry: JSONObject | None,
    return_part: JSONObject | None,
    notes: list[tuple[str, JSONObject]],
    when: datetime | None,
    at: str,
    order: int,
) -> _Event:
    """A tool call with everything that belongs to it: what the model sent that was refused, how
    the run executed the call, and what came back."""
    call_id = _text(part.get('tool_call_id'))
    outcome = _text(return_part.get('outcome')) if return_part else ''
    status = _text(entry.get('status')) if entry else ''
    body = _label('arguments', _json_block(part.get('args')))

    failures: set[tuple[str, str]] = set()
    for what, item in notes:
        error = _mapping(item.get('error'))
        failures.add((_text(error.get('type')), _text(error.get('message'))))
        mode = _text(item.get('mode'))
        head = f'rejected {what}' + (f' · output mode {mode}' if mode else '')
        body += (
            f'<div class="note"><b>{escape(head)}</b></div>'
            + _label('what the model sent', _json_block(item.get('args', item.get('output'))))
            + _error_block(error)
        )

    error: JSONObject = _mapping(entry.get('error')) if entry else {}
    if error and (_text(error.get('type')), _text(error.get('message'))) not in failures:
        body += _error_block(error)

    retry_note = _retry_note(_mapping(return_part.get('retry'))) if return_part else ''
    if outcome == 'retried' and notes:
        body += retry_note  # the rejection above already shows what came back, and why
    elif return_part is not None:
        body += _label('returned', _content(return_part.get('content')) + retry_note)
    elif entry is not None and 'result' in entry:
        body += _label('returned', _json_block(entry.get('result')))

    if status:
        badge = status
    elif notes or outcome == 'retried':
        badge = 'retried'
    elif outcome and outcome != 'success':
        badge = outcome
    else:
        badge = ''

    meta = [
        f'id {call_id}' if call_id else '',
        f'step {_text(entry.get("step"))}' if entry else '',
        _seconds(entry.get('duration_seconds')) if entry else '',
    ]
    return _Event(
        'call',
        order,
        when=when,
        at=at,
        phase=3,
        title=_text(part.get('tool_name')) or 'a tool',
        meta=tuple(item for item in meta if item),
        body=body,
        badge=badge,
    )


def _rejection_event(what: str, item: JSONObject, when: datetime | None, order: int) -> _Event:
    """A call or answer the model had to send again, with no call in the history to attach it to."""
    mode = _text(item.get('mode'))
    meta = (
        f'step {_text(item.get("step"))}' if item.get('step') is not None else '',
        _text(item.get('tool_name')),
        f'output mode {mode}' if mode else '',
        f'id {_text(item.get("tool_call_id"))}' if item.get('tool_call_id') else '',
    )
    body = _label('what the model sent', _json_block(item.get('args', item.get('output'))))
    return _Event(
        'call',
        order,
        when=when,
        phase=3,
        badge='retried',
        title=f'rejected {what}',
        meta=tuple(field for field in meta if field),
        body=body + _error_block(_mapping(item.get('error'))),
    )


def _parked_event(call_id: str, entry: JSONObject, when: datetime | None, order: int) -> _Event:
    """A tool call the run recorded but the history never shows: awaiting approval, deferred, or
    left out of a trimmed history."""
    body = _label('arguments', _json_block(entry.get('args')))
    if 'result' in entry:
        body += _label('returned', _json_block(entry.get('result')))
    body += _error_block(_mapping(entry.get('error')))
    meta = (
        f'id {call_id}' if call_id else '',
        f'step {_text(entry.get("step"))}' if entry.get('step') is not None else '',
        _seconds(entry.get('duration_seconds')),
    )
    return _Event(
        'call',
        order,
        when=_when(entry.get('started_at')) or when,
        at=_text(entry.get('started_at')),
        phase=3,
        title=_text(entry.get('tool_name')) or 'a tool call',
        meta=tuple(field for field in meta if field),
        badge=_text(entry.get('status')) or 'unknown',
        body=body,
    )


def _opening_body(record: JSONObject, run: JSONObject, messages: list[JSONObject], instructions: str) -> str:
    """What the model was set up with before anything happened: its instructions, the tools on
    offer, and the shape its final answer had to fit."""
    body = _label('instructions', _quote(instructions))
    definitions = _tools_body(record)
    if definitions:
        body += _label('the tools on offer', definitions)
    for request in _list(record.get('model_requests')):
        output_object = _mapping(request).get('output_object')
        if output_object is not None:
            body += _details('the shape the final answer had to fit', _json_block(output_object))
            break
    user_seen = any(
        _text(_mapping(part).get('part_kind')) == 'user-prompt'
        for message in messages
        for part in _list(message.get('parts'))
    )
    if not user_seen:
        body += _label('prompt', _content(run.get('prompt')))
    return body


def _finish_event(record: JSONObject, run: JSONObject, latest: datetime | None, order: int) -> _Event:
    """How the run ended: its status, the parts the history holds, the final output, any error."""
    status = _text(run.get('status')) or 'unknown'
    summary = _mapping(record.get('part_summary'))
    chips = ', '.join(
        f'{_count(_mapping(counts).get("count"))} {kind.replace("-", " ")}' for kind, counts in summary.items()
    )
    output = record.get('output')
    body = _label('final output', _quote(output) if isinstance(output, str) else _json_block(output))
    body += _error_block(_mapping(record.get('error')))
    return _Event(
        'finished',
        order,
        when=_when(run.get('finished_at')) or _when(run.get('started_at')) or latest,
        at=_text(run.get('finished_at')),
        phase=9,
        badge=status,
        meta=(f'parts: {chips}' if chips else '',),
        body=body,
    )


def _event_item(event: _Event) -> str:
    """One timeline event as one line of the feed: its colour chip, what it is, and what it carries.

    A folded event shows its chip alone — `REQUEST` between two answers is enough to place them —
    and opens to the head and body the full record warrants.
    """
    chip = f'<span class="chip">{escape(_KIND_TITLES.get(event.kind, event.kind))}</span>'
    badge_html = (
        f'<span class="badge {escape(event.badge)}">{escape(_label_or(event.badge))}</span>' if event.badge else ''
    )
    head = [chip]
    if event.title:
        head.append(f'<b>{escape(event.title)}</b>')
    if badge_html:
        head.append(badge_html)
    head.extend(escape(item) for item in event.meta if item)
    if event.at:
        head.append(f'<span class="mono dim">{escape(_stamp(event.at))}</span>')
    if event.folded:
        # the chip and any badge stay on the line — a failed attempt must not hide behind its own fold
        rest_items = [item for item in head[1:] if item != badge_html]
        rest = f'<div class="head">{" ".join(rest_items)}</div>' if rest_items else ''
        inner = f'<details><summary>{chip}{badge_html}</summary>{rest}{event.body}</details>'
    else:
        inner = f'<div class="head">{" ".join(head)}</div>{event.body}'
    anchor = f' id="{event.anchor}"' if event.anchor else ''
    return f'<li class="ev ev-{escape(event.kind)}"{anchor}>{inner}</li>'


def _tools_body(record: JSONObject) -> str:
    """The tool list, one line per tool: its name and arguments; the description, the full
    parameter schema and whatever else the definition carries sit behind the expander."""
    blocks: list[str] = []
    for raw in _list(record.get('tools')):
        tool = _mapping(raw)
        other = _left(tool, _TOOL_KEYS)
        head = [f'<b>{escape(_text(tool.get("name")) or "tool")}</b>']
        head.append(f'<span class="dim">{escape(_text(tool.get("kind")))}</span>' if tool.get('kind') else '')
        head.append(f'<span class="mono dim">{escape(_signature(tool.get("parameters_json_schema")))}</span>')
        body = _quote(_text(tool.get('description'))) + _json_block(tool.get('parameters_json_schema'))
        body += _details('other definition fields', _json_block(other)) if other else ''
        summary = ' '.join(item for item in head if item)
        blocks.append(f'<div class="tooldef"><details><summary>{summary}</summary>{body}</details></div>')
    return ''.join(blocks)


def _signature(schema: JSONValue) -> str:
    """A tool's arguments as one readable line, like `code: string, limit?: integer`. Types are
    only what the schema states flatly; anything fancier is left to the full JSON below it."""
    values = _mapping(schema)
    required = _list(values.get('required'))
    arguments: list[str] = []
    for name, raw in _mapping(values.get('properties')).items():
        kind = _text(_mapping(raw).get('type'))
        arguments.append(f'{name}{"?" if name not in required else ""}: {kind}' if kind else name)
    return f'({", ".join(arguments)})' if arguments else '()'


def _retry_note(retry: JSONObject) -> str:
    if not retry:
        return ''
    cause = _text(retry.get('cause')) or 'unknown'
    attempt = _text(retry.get('attempt'))
    maximum = _text(retry.get('max_retries'))
    return _details(f'asked to try again: {cause} (attempt {attempt} of {maximum})', _json_block(retry))


# --- Page pieces ---


def _details(summary: str, body: str) -> str:
    return f'<details><summary>{escape(summary)}</summary>{body}</details>' if body else ''


def _label(label: str, body: str) -> str:
    return f'<div class="head">{escape(label)}</div>{body}' if body else ''


def _stat(label: str, value: str) -> str:
    """One tile of the header's grid of numbers."""
    return f'<div><dt>{escape(label)}</dt><dd>{escape(value or "—")}</dd></div>'


def _row(text: str) -> str:
    return f'<div class="row"><span class="mono">{escape(text)}</span></div>' if text else ''


def _quote(text: str) -> str:
    return f'<blockquote>{escape(text)}</blockquote>' if text else ''


def _content(content: JSONValue) -> str:
    """Part content, whether it is text, a mix of text and media, or something structural."""
    if isinstance(content, str):
        shown = _unembed(content)
        return _json_block(shown) if shown is not content else _quote(content)
    if isinstance(content, list) and content and all(isinstance(item, (str, Mapping)) for item in content):
        blocks: list[str] = []
        for item in content:
            if isinstance(item, str):
                blocks.append(_quote(item))
            elif _text((item := _mapping(item)).get('kind')) == 'binary':
                blocks.append(_media(item))
            elif isinstance(item.get('type'), str) and isinstance(item.get('content'), str):
                blocks.append(_quote(_text(item['content'])))
            else:
                blocks.append(_json_block(item))
        return ''.join(blocks)
    if isinstance(content, Mapping) and content.get('type') == 'image' and _mapping(content.get('image')):
        image = _mapping(content.get('image'))
        return _media({'kind': 'binary', 'data': image.get('data'), 'media_type': image.get('media_type')})
    return _json_block(content)


def _media(item: JSONObject) -> str:
    """Base64 media as a note, and inline when it is media a browser can actually show."""
    data = _text(item.get('data'))
    media_type = _text(item.get('media_type')) or 'unknown type'
    if not data:
        return _row(media_type)
    kind = media_type.split('/')[0]
    if kind not in ('image', 'audio', 'video') or len(data) > 4_000_000 or not _BASE64.fullmatch(data):
        return _row(f'{media_type} · {data}')  # e.g. base64 a trace left out to keep the file small
    note = f'{media_type} · {_count(len(data))} base64 chars'
    source = f'data:{escape(media_type)};base64,{escape(data)}'
    element = (
        f'<img class="media" alt="{escape(media_type)}" src="{source}">'
        if kind == 'image'
        else f'<{kind} controls src="{source}"></{kind}>'
    )
    return _row(note) + element


def _error_block(error: JSONObject) -> str:
    if not error:
        return ''
    kind = _text(error.get('type')) or 'error'
    message = _text(error.get('message'))
    return f'<div class="note"><b>{escape(kind)}</b> {escape(message)}</div>' + _details(
        'traceback', f'<pre>{escape(_text(error.get("traceback")))}</pre>'
    )


def _json_block(value: JSONValue) -> str:
    shown = _unembed(value)
    return '' if shown is None else f'<pre>{_highlight_json(_json(shown))}</pre>'


def _unembed(value: JSONValue) -> JSONValue:
    """A JSON document the record kept as a single string, read back as the document it is.

    Providers transport tool arguments as one-line JSON inside a string field, so a trace often
    holds `"{\\"code\\": \\"XA7Q2\\"}"` where the model meant an object. Parsing it back shows the
    arguments, not their packaging. Only objects and arrays qualify: a string holding `5` is text
    that happens to look like a number, and re-typing it would misreport what the record says.
    """
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ('{', '['):
            try:
                parsed = cast(JSONValue, json.loads(text))
            except ValueError:
                return value  # a broken document is itself the evidence; show it verbatim
            assert isinstance(parsed, (dict, list)), 'a document parses to an object or an array'
            return parsed
    return value


def _highlight_json(text: str) -> str:
    """Pretty JSON painted by piece: keys, string values, numbers, and the three bare words.

    The text painted here is always produced by `json.dumps`, so its shapes are exactly the ones
    `_JSON_TOKEN` knows; every span of text is escaped before it is wrapped, so the painting
    cannot introduce anything the record did not already contain.
    """
    pieces: list[str] = []
    position = 0
    for match in _JSON_TOKEN.finditer(text):
        pieces.append(escape(text[position : match.start()]))
        if match[1]:
            quoted = escape(match[1])
            if match[2]:
                pieces.append(f'<span class="jk">{quoted}</span>{escape(match[2])}')
            else:
                pieces.append(f'<span class="js">{quoted}</span>')
        else:
            token = escape(match[0])
            if token in ('true', 'false', 'null'):
                pieces.append(f'<span class="jl">{token}</span>')
            else:
                pieces.append(f'<span class="jn">{token}</span>')
        position = match.end()
    pieces.append(escape(text[position:]))
    return ''.join(pieces)


def _part_chip(part: JSONValue) -> str:
    part = _mapping(part)
    kind = _text(part.get('kind')) or 'part'
    if kind == 'tool-call':
        return f'call {_text(part.get("tool_name"))}'
    return f'{kind} {_text(part.get("chars"))} chars'


def _usage_line(usage: JSONValue) -> str:
    values = _mapping(usage)
    if not values:
        return ''
    line = f'{_count(values.get("input_tokens"))} in / {_count(values.get("output_tokens"))} out tokens'
    for key, label in (
        ('cache_read_tokens', 'cache read'),
        ('output_reasoning_tokens', 'reasoning'),
        ('audio_seconds', 'audio seconds'),
    ):
        if values.get(key):
            line += f' · {_count(values[key])} {label}'
    return line


def _label_or(value: str, otherwise: str = 'unknown') -> str:
    """A machine status as the words a reader wants, or the value itself when it is not one I know."""
    return _LABELS.get(value) or value or otherwise


def _title(record: JSONObject) -> str:
    name = _text(_mapping(record.get('agent')).get('name')) or 'agent'
    run_id = _text(_mapping(record.get('run')).get('id'))
    return f'{name} run {run_id}'.strip()


def _model_of(record: JSONObject) -> str:
    agent = _mapping(record.get('agent'))
    return _text(agent.get('model_id')) or _text(_mapping(record.get('run')).get('model_id')) or 'model unknown'


# --- Reading JSON defensively ---


def _mapping(value: JSONValue) -> JSONObject:
    return value if isinstance(value, Mapping) else {}


def _left(value: JSONObject, shown: Iterable[str]) -> dict[str, JSONValue]:
    """The fields the viewer has no words for, minus the ones that would show nothing."""
    return {key: item for key, item in value.items() if key not in shown and item is not None}


def _list(value: JSONValue) -> list[JSONValue]:
    return value if isinstance(value, list) else []


def _text(value: JSONValue) -> str:
    """Any value as the one line of text it shows. `None` shows nothing."""
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, (int, float)):
        return f'{value:g}'
    return _json(value)


def _count(value: JSONValue) -> str:
    """A count for a reader: grouped digits, or an em dash where nothing was recorded."""
    if value is None:
        return '—'
    if isinstance(value, int) and not isinstance(value, bool):
        return f'{value:,}'
    return _text(value)


def _seconds(value: JSONValue) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _text(value)
    return f'{value:.3f} s'


def _when(value: JSONValue | datetime) -> datetime | None:
    """A timestamp as something sortable: parsed, assumed UTC when it carries no offset, and
    `None` when it is not a timestamp at all — a trace from elsewhere may hold anything."""
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(_text(value))
        except ValueError:
            return None  # includes the empty string: a field that was never recorded
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


_EPOCH = datetime.min.replace(tzinfo=UTC)
"""Where an event with no usable timestamp lands: before everything timed, ordered among its
equals by phase and then by place in the record, which is the best chronology such a record has."""


def _stamp(value: JSONValue) -> str:
    """A timestamp as `2026-11-21 12:04:09`, which reads better than ISO with a T and a Z."""
    text = _text(value)
    return text[:-1].replace('T', ' ') if text.endswith('Z') and len(text) > 20 else text


def _json(value: JSONValue) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)
