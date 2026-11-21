"""`pydantic-tracer-view`: one saved trace as a page you can read.

    pydantic-tracer-view traces/support-01a1fe….json

The page is one self-contained HTML document — no scripts, no stylesheets, no requests of its own —
so it still reads after the server stops, and the same file can be mailed or archived. The command
serves it on a free high port, opens the browser, waits until the browser has taken the page, then
shuts the server down and exits.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import webbrowser
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

__all__ = ['PageServer', 'main', 'render_html']

_SECTIONS = (
    ('run', 'Run'),
    ('requests', 'Model requests'),
    ('calls', 'Tool calls'),
    ('tools', 'Definitions'),
    ('rejected', 'Rejected'),
    ('output', 'Output'),
    ('conversation', 'Conversation'),
    ('raw', 'Raw record'),
)

_TITLES = dict(_SECTIONS)

_LABELS = {
    'ok': 'ok',
    'success': 'success',
    'error': 'error',
    'failed': 'failed',
    'cancelled': 'cancelled',
    'interrupted': 'interrupted',
    'awaiting_approval': 'awaiting approval',
    'deferred': 'deferred',
    'skipped': 'skipped',
    'retry': 'retried by the tool',
    'retried': 'retried',
}

_PART_TITLES = {
    'thinking': 'reasoning',
    'user-prompt': 'user',
    'retry-prompt': 'retry prompt sent back to the model',
    'text': 'text',
}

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

_STYLE = """
:root {
  color-scheme: light dark;
  --line: rgba(128, 128, 128, .3);
  --wash: rgba(128, 128, 128, .1);
  --muted: #6b7280;
  --ok: #1a7f37;
  --bad: #b3261e;
  --warn: #9a6700;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root { --muted: #9ca3af; --ok: #4ac26b; --bad: #f2544d; --warn: #d9a441; }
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
.card, .part { border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px; margin: 0 0 10px; }
.part { border-left-width: 3px; }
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
.note { border-left: 3px solid var(--warn); background: var(--wash); padding: 10px 12px; margin: 10px 0 0;
  border-radius: 0 10px 10px 0; }
"""


def render_html(record: Mapping[str, Any] | list[Any]) -> str:
    """A whole HTML page for one trace record, ready to write out or serve.

    Nothing in the record is assumed to be there: a trace from an older or newer tracer renders with
    whatever it has, and a section the viewer does not recognise falls back to its JSON.

    Args:
        record: the trace record, as loaded from a file or handed to a `sink`. A bare message history
            (what `all_messages_json` returns) works too and renders as the conversation alone.

    Returns:
        One HTML document, with its own CSS and no requests of its own to make.
    """
    if isinstance(record, list):  # a bare message history, e.g. from `all_messages_json`
        record = {'messages': record}
    run = _mapping(record.get('run'))
    body = [
        _masthead(record, run),
        _section('run', _run_body(record, run)),
        _section('requests', _requests_body(record)),
        _section('calls', _calls_body(record)),
        _section('tools', _tools_body(record)),
        _section('rejected', _rejected_body(record)),
        _section('output', _output_body(record)),
        _section('conversation', ''.join(_message(message) for message in _list(record.get('messages')))),
        _section('raw', _details('the record exactly as saved', _json_block(record))),
    ]

    return (
        '<!doctype html>\n'
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(_title(record))}</title>'
        f'<style>{_STYLE}</style></head><body><main>'
        f'{"".join(body)}</main></body></html>\n'
    )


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
                    self.wfile.write(body)
                    fetched.set()
                elif path.startswith('/favicon'):
                    self.send_response(204)  # a browser always asks; there is nothing to give it
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                """Quiet: this server exists to hand over one page, not to keep an access log."""

        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, name='pydantic-tracer-view', daemon=True)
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

    try:
        record = _read_trace(args.trace)
    except (OSError, json.JSONDecodeError) as error:
        print(f'could not read {args.trace}: {error}', file=sys.stderr)
        return 2

    document = render_html(record)
    server = PageServer(document, host=args.host, port=args.port)
    try:
        server.start()
    except OSError as error:
        print(f'could not serve on {args.host}:{args.port}: {error}', file=sys.stderr)
        return 2

    print(f'{server.url}  {args.trace}', flush=True)  # flushed: whoever reads this line scrapes the URL off it
    try:
        if not args.no_browser and not webbrowser.open(server.url):
            print('no browser could be opened; open the URL above yourself', flush=True)
        fetched = server.wait_until_fetched(args.timeout)
    finally:
        server.stop(linger=args.linger)

    saved = args.html_file
    if saved is not None:
        _write_page(saved, document)
    if fetched:
        return 0
    print(f'nothing fetched the page within {args.timeout:g} s', flush=True)
    if saved is None:
        _write_page(args.trace.with_name(f'{args.trace.stem}-view.html'), document)
    return 1


def _write_page(path: Path, document: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding='utf-8')
    print(f'page written to {path}', flush=True)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='pydantic-tracer-view',
        description='View one pydantic-tracer trace as a self-contained HTML page, served on a free high port.',
    )
    parser.add_argument('trace', type=Path, help='a trace file written by TraceLogger')
    parser.add_argument('-p', '--port', type=int, default=0, help='port to serve on (default: a free one)')
    parser.add_argument('--host', default='127.0.0.1', help='address to bind (default: 127.0.0.1)')
    parser.add_argument('-o', '--html-file', type=Path, default=None, help='also write the page to this file')
    parser.add_argument('--no-browser', action='store_true', help='print the URL instead of opening a browser')
    parser.add_argument(
        '--timeout', type=float, default=20.0, metavar='S', help='seconds to wait for the browser (default: 20)'
    )
    parser.add_argument(
        '--linger', type=float, default=1.0, metavar='S', help='extra seconds to serve after the page (default: 1)'
    )
    return parser.parse_args(argv)


def _read_trace(path: Path) -> Mapping[str, Any] | list[Any]:
    """What a trace file holds: the record, or a bare message history."""
    return json.loads(path.read_text(encoding='utf-8'))


# --- Page sections ---


def _masthead(record: Mapping[str, Any], run: Mapping[str, Any]) -> str:
    agent = _mapping(record.get('agent'))
    usage = _mapping(record.get('usage'))
    status = _text(run.get('status')) or 'unknown'
    name = _text(agent.get('name')) or 'agent'
    prompt = _content(run.get('prompt')) or '<blockquote>no prompt recorded</blockquote>'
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
    return (
        '<header>'
        f'<h1>{escape(name)}<span class="dim"> · {escape(_model_of(record))}</span></h1>'
        f'<div class="row"><span class="badge {escape(status)}">{escape(badge)}</span>'
        f'<span class="mono dim">{escape(_text(run.get("id")) or "no run id")}</span></div>'
        f'{prompt}'
        f'<dl class="stats">{stats}</dl>'
        f'<nav>{links}</nav></header>'
    )


def _run_body(record: Mapping[str, Any], run: Mapping[str, Any]) -> str:
    models = _mapping(record.get('models'))
    requested = ', '.join(_text(item) for item in _list(models.get('requested')))
    responded = ', '.join(_text(item) for item in _list(models.get('responded')))
    messages = f'{_count(run.get("message_count"))} total, {_count(run.get("new_message_count"))} from this run'
    instructions = _text(run.get('instructions'))
    facts = [
        _fact('started', _row(_stamp(run.get('started_at')))),
        _fact('finished', _row(_stamp(run.get('finished_at')))),
        _fact('conversation', _row(_text(run.get('conversation_id')))),
        _fact('models requested', _row(requested)),
        _fact('models answered', _row(responded)),
        _fact('messages', _row(messages)),
        _fact('instructions', _quote(instructions)),
        _fact('run error', _error_block(_mapping(record.get('error')))),
    ]
    return ''.join(fact for fact in facts if fact)


def _requests_body(record: Mapping[str, Any]) -> str:
    cards = []
    for raw in _list(record.get('model_requests')):
        request = _mapping(raw)
        tools = _mapping(request.get('tools'))
        visibility = ', '.join(f'{name}={_text(state)}' for name, state in tools.items())
        native = ', '.join(_text(item) for item in _list(request.get('native_tools')))
        answered = _text(request.get('response_model_name'))
        parts = ', '.join(_part_chip(part) for part in _list(request.get('response_parts')))
        meta = [f'step {_text(request.get("step"))}', f'attempt {_text(request.get("attempt"))}']
        rows = [
            f'answered by {answered}' if answered else '',
            f'streaming {_yes(request.get("streaming"))} · output mode {_text(request.get("output_mode"))}',
            f'tools {visibility or "none"} · native tools {native or "none"}',
            _usage_line(request.get('usage')),
            f'answered with: {parts}' if parts else 'answered with nothing',
        ]
        body = ''.join(_row(row) for row in rows) + _error_block(_mapping(request.get('error')))
        cards.append(_card(_text(request.get('model_id')) or 'model request', meta, body))
    return ''.join(cards)


def _calls_body(record: Mapping[str, Any]) -> str:
    cards = []
    for raw in _list(record.get('tool_calls')):
        call = _mapping(raw)
        status = _text(call.get('status')) or 'unknown'
        meta = [
            f'step {_text(call.get("step"))}',
            f'id {_text(call.get("tool_call_id"))}',
            _seconds(call.get('duration_seconds')),
        ]
        returned = _label('returned', _json_block(call.get('result'))) if 'result' in call else ''
        body = _label('arguments', _json_block(call.get('args'))) + returned + _error_block(_mapping(call.get('error')))
        cards.append(_card(_text(call.get('tool_name')) or 'tool call', meta, body, badge=status))
    return ''.join(cards)


def _tools_body(record: Mapping[str, Any]) -> str:
    cards = []
    for raw in _list(record.get('tools')):
        tool = _mapping(raw)
        other = _left(tool, _TOOL_KEYS)
        body = (
            _quote(_text(tool.get('description')))
            + _label('parameters', _json_block(tool.get('parameters_json_schema')))
            + (_details('other definition fields', _json_block(other)) if other else '')
        )
        cards.append(
            _card(_text(tool.get('name')) or 'tool', [_text(tool.get('kind')), _steps(tool.get('seen_steps'))], body)
        )
    return ''.join(cards)


def _rejected_body(record: Mapping[str, Any]) -> str:
    cards = []
    for key, what in (('tool_validation_errors', 'tool call'), ('output_validation_errors', 'answer')):
        for raw in _list(record.get(key)):
            item = _mapping(raw)
            mode = _text(item.get('mode'))
            cards.append(
                _card(
                    f'rejected {what}',
                    [
                        f'step {_text(item.get("step"))}',
                        _text(item.get('tool_name')),
                        mode and f'output mode {mode}',
                        f'id {_text(item.get("tool_call_id"))}',
                    ],
                    _label('what the model sent', _json_block(item.get('args', item.get('output'))))
                    + _error_block(_mapping(item.get('error'))),
                    badge='retried',
                )
            )
    return ''.join(cards)


def _output_body(record: Mapping[str, Any]) -> str:
    summary = _mapping(record.get('part_summary'))
    chips = ''.join(
        f'<span class="badge">{_count(_mapping(counts).get("count"))} {escape(kind)}</span>'
        for kind, counts in summary.items()
    )
    parts = f'<div class="head">parts in the history {chips}</div>' if chips else ''
    return _label('output', _json_block(record.get('output'))) + _error_block(_mapping(record.get('error'))) + parts


def _message(raw: Mapping[str, Any]) -> str:
    message = _mapping(raw)
    kind = _text(message.get('kind')) or 'message'
    state = _text(message.get('state'))
    reason = _text(message.get('finish_reason'))
    other = _left(message, _MESSAGE_KEYS)
    meta = [
        f'{kind} message',
        _stamp(message.get('timestamp')),
        _text(message.get('model_name')),
        _usage_line(message.get('usage')),
        f'finished {reason}' if reason else '',
    ]
    body = _quote(_text(message.get('instructions')))
    body += ''.join(_part(part) for part in _list(message.get('parts')))
    if other:
        body += _details('other message fields', _json_block(other))
    return _card('', meta, body, badge=state if state and state != 'complete' else '')


def _part(raw: Mapping[str, Any]) -> str:
    """One message part, shown the way it was meant to be read, with its JSON underneath."""
    part = _mapping(raw)
    kind = _text(part.get('part_kind')) or 'part'
    other = _left(part, _PART_KEYS)
    call_id = f'id {_text(part.get("tool_call_id"))}'
    if kind == 'tool-call':
        head = [f'calls {_text(part.get("tool_name")) or "a tool"}', call_id]
        body = _label('arguments', _json_block(part.get('args')))
    elif kind == 'tool-return':
        outcome = _text(part.get('outcome'))
        head = [f'returns from {_text(part.get("tool_name")) or "a tool"}', _label_or(outcome), call_id]
        body = _content(part.get('content')) + _retry_note(_mapping(part.get('retry')))
    else:
        head = [_PART_TITLES.get(kind, kind.replace('-', ' '))]
        body = _content(part.get('content'))
    json_details = _details('part json', _json_block(other)) if other else ''
    return _card('', head, body + json_details, wide=False)


def _retry_note(retry: Mapping[str, Any]) -> str:
    if not retry:
        return ''
    cause = _text(retry.get('cause')) or 'unknown'
    attempt = _text(retry.get('attempt'))
    maximum = _text(retry.get('max_retries'))
    return _details(f'asked to try again: {cause} (attempt {attempt} of {maximum})', _json_block(retry))


# --- Page pieces ---


def _section(anchor: str, body: str) -> str:
    return f'<section id="{anchor}"><h2>{escape(_TITLES[anchor])}</h2>{body}</section>' if body else ''


def _card(title: str, meta: Iterable[str], body: str, *, badge: str = '', wide: bool = True) -> str:
    """A bordered block: a title, the metadata that describes it, then whatever it carries."""
    head = [f'<b>{escape(title)}</b>'] if title else []
    if badge:
        head.append(f'<span class="badge {escape(badge)}">{escape(_label_or(badge))}</span>')
    head += [escape(item) for item in meta if item]
    head_html = f'<div class="head">{" ".join(head)}</div>' if head else ''
    css = 'card' if wide else 'part'
    return f'<div class="{css}">{head_html}{body}</div>'


def _details(summary: str, body: str) -> str:
    return f'<details><summary>{escape(summary)}</summary>{body}</details>' if body else ''


def _label(label: str, body: str) -> str:
    return f'<div class="head">{escape(label)}</div>{body}' if body else ''


def _fact(label: str, body: str) -> str:
    return f'<div class="head"><b>{escape(label)}</b></div>{body}' if body else ''


def _stat(label: str, value: str) -> str:
    """One tile of the header's grid of numbers."""
    return f'<div><dt>{escape(label)}</dt><dd>{escape(value or "—")}</dd></div>'


def _row(text: str) -> str:
    return f'<div class="row"><span class="mono">{escape(text)}</span></div>' if text else ''


def _quote(text: str) -> str:
    return f'<blockquote>{escape(text)}</blockquote>' if text else ''


def _content(content: Any) -> str:
    """Part content, whether it is text, a mix of text and media, or something structural."""
    if isinstance(content, str):
        return _quote(content)
    if isinstance(content, list) and content and all(isinstance(item, (str, Mapping)) for item in content):
        blocks = []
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
    if isinstance(content, Mapping) and content.get('type') == 'image' and isinstance(content.get('image'), Mapping):
        image = _mapping(content['image'])
        return _media({'kind': 'binary', 'data': image.get('data'), 'media_type': image.get('media_type')})
    return _json_block(content)


def _media(item: Mapping[str, Any]) -> str:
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


def _error_block(error: Mapping[str, Any]) -> str:
    if not error:
        return ''
    kind = _text(error.get('type')) or 'error'
    message = _text(error.get('message'))
    return f'<div class="note"><b>{escape(kind)}</b> {escape(message)}</div>' + _details(
        'traceback', f'<pre>{escape(_text(error.get("traceback")))}</pre>'
    )


def _json_block(value: Any) -> str:
    return '' if value is None else f'<pre>{escape(_json(value))}</pre>'


def _part_chip(part: Mapping[str, Any]) -> str:
    part = _mapping(part)
    kind = _text(part.get('kind')) or 'part'
    if kind == 'tool-call':
        return f'call {_text(part.get("tool_name"))}'
    return f'{kind} {_text(part.get("chars"))} chars'


def _usage_line(usage: Any) -> str:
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


def _steps(steps: Any) -> str:
    values = _list(steps)
    return f'steps {", ".join(_text(value) for value in values)}' if values else ''


def _label_or(value: str, otherwise: str = 'unknown') -> str:
    """A machine status as the words a reader wants, or the value itself when it is not one I know."""
    return _LABELS.get(value) or value or otherwise


def _title(record: Mapping[str, Any]) -> str:
    name = _text(_mapping(record.get('agent')).get('name')) or 'agent'
    run_id = _text(_mapping(record.get('run')).get('id'))
    return f'{name} run {run_id}'.strip()


def _model_of(record: Mapping[str, Any]) -> str:
    agent = _mapping(record.get('agent'))
    return _text(agent.get('model_id')) or _text(_mapping(record.get('run')).get('model_id')) or 'model unknown'


# --- Reading JSON defensively ---


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _left(value: Mapping[str, Any], shown: Iterable[str]) -> dict[str, Any]:
    """The fields the viewer has no words for, minus the ones that would show nothing."""
    return {key: item for key, item in value.items() if key not in shown and item is not None}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str:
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


def _count(value: Any) -> str:
    """A count for a reader: grouped digits, or an em dash where nothing was recorded."""
    if value is None:
        return '—'
    if isinstance(value, int) and not isinstance(value, bool):
        return f'{value:,}'
    return _text(value)


def _yes(value: Any) -> str:
    return '' if value is None else _text(value)


def _seconds(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _text(value)
    return f'{value:.3f} s'


def _stamp(value: Any) -> str:
    """A timestamp as `2026-11-21 12:04:09`, which reads better than ISO with a T and a Z."""
    text = _text(value)
    return text[:-1].replace('T', ' ') if text.endswith('Z') and len(text) > 20 else text


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(main())
