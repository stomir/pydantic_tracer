"""The viewer: what the page shows, and how the command serves it, stops, and fails."""

from __future__ import annotations

import base64
import contextlib
import socket
import threading
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import BinaryContent, ToolCallPart
from test_trace_logger import (
    AGENT_NAME,
    ANSWER,
    CALL_TOOL,
    REASONING,
    agent_with_tool,
    explode,
    scripted,
    trace_of,
    tracer_for,
)

from pydantic_tracer.view import PageServer, main, render_html


def trace_file(tmp_path: Path) -> Path:
    """A real trace at a fixed name, so the command's arguments have something to point at."""
    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer).run_sync('who am I?')
    written = tracer.last_path
    assert written is not None, 'the run wrote no trace'
    path = tmp_path / 'trace.json'
    path.write_text(written.read_text(encoding='utf-8'), encoding='utf-8')
    return path


def free_port() -> int:
    """A port nobody is holding, for a test that needs to know the port in advance."""
    with contextlib.closing(socket.socket()) as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def until_serving(port: int, attempts: int = 100) -> None:
    """Wait for a thread's server to start answering on `port`, without assuming how long it takes."""
    for _ in range(attempts):
        with contextlib.closing(socket.socket()) as sock:
            sock.settimeout(0.1)
            if sock.connect_ex(('127.0.0.1', port)) == 0:
                return
        time.sleep(0.02)
    raise AssertionError(f'nothing ever served port {port}')


def fetch(url: str) -> tuple[int, str]:
    """A page's status and body, if the server answered at all."""
    with urllib.request.urlopen(url, timeout=10) as response:  # the URL is always our own server's
        return response.status, response.read().decode('utf-8')


def test_the_page_shows_the_conversation_in_order(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer).run_sync('who am I?')
    document = render_html(trace_of(tracer))

    assert 'who am I?' in document
    assert 'You are helpful.' in document
    assert 'Look up a user by id.' in document  # the tool's own description, not just its name
    assert 'user_id' in document  # and the parameters it takes

    for anchor in ('run', 'requests', 'calls', 'tools', 'output', 'conversation', 'raw'):
        assert f'id="{anchor}"' in document
    assert 'id="rejected"' not in document  # nothing was rejected, so there is no such section

    conversation = document.split('id="conversation"', 1)[1]
    order = [conversation.find(text) for text in (REASONING, 'get_user', 'alice (u1)', 'done: alice')]
    assert -1 not in order, order
    assert order == sorted(order), order


def test_what_the_model_sent_cannot_write_the_page(tmp_path: Path) -> None:
    smuggled = [ToolCallPart('get_user', {'user_id': '<script>alert(1)</script>'}, tool_call_id='call-1')]
    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(smuggled, ANSWER), tracer, tool=lambda user_id: f'echo {user_id}').run_sync('who am I?')
    document = render_html(trace_of(tracer))

    assert '<script' not in document  # the page has no scripts, and a tool argument cannot give it one
    assert '&lt;script&gt;alert' in document  # shown as the text it was
    assert '<b>' in document  # the viewer's own markup is still markup


def test_a_part_the_viewer_does_not_know_shows_its_json() -> None:
    record = {'messages': [{'kind': 'response', 'parts': [{'part_kind': 'stream-part', 'delta': 'hello'}]}]}
    document = render_html(record)

    assert 'stream part' in document  # named for what it is called, not left anonymous
    assert '"delta": "hello"' in document.replace('&quot;', '"')


def test_media_in_the_history_is_shown_as_media(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = Agent(scripted(ANSWER), name=AGENT_NAME, capabilities=[tracer])
    agent.run_sync([BinaryContent(data=b'x' * 40, media_type='image/png'), 'what is this?'])

    document = render_html(trace_of(tracer))
    payload = base64.b64encode(b'x' * 40).decode('ascii')
    assert f'src="data:image/png;base64,{payload}"' in document  # inlined, so the page needs no other file
    assert f'image/png · {len(payload):,} base64 chars' in document


def test_a_failed_run_shows_the_exception_and_where_it_came_from(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer, tool=explode)

    with pytest.raises(RuntimeError, match='database on fire'):
        agent.run_sync('who am I?')

    document = render_html(trace_of(tracer))
    assert 'RuntimeError' in document
    assert 'database on fire' in document
    assert 'traceback' in document.lower()
    assert 'badge error' in document  # the masthead says how the run ended


def test_a_bare_message_history_renders_too() -> None:
    document = render_html([{'kind': 'request', 'parts': [{'part_kind': 'user-prompt', 'content': 'hello there'}]}])

    assert 'hello there' in document
    assert 'no prompt recorded' in document  # there is no run to say what was asked


def test_the_server_hands_the_page_over_once_and_can_then_be_stopped() -> None:
    document = render_html({'run': {'status': 'ok', 'prompt': 'who am I?'}, 'messages': []})
    server = PageServer(document)
    server.start()
    url = server.url

    try:
        status, body = fetch(url)
        assert (status, body) == (200, document)
        assert int(url.rsplit(':', 1)[1].partition('/')[0]) > 1024  # a high port, as advertised
        assert server.fetched.wait(1)
        assert fetch(f'{url}favicon.ico') == (204, '')  # a browser always asks; there is nothing to give it
        with pytest.raises(urllib.error.HTTPError) as elsewhere:
            fetch(f'{url}elsewhere')
        assert elsewhere.value.code == 404
    finally:
        server.stop(linger=0)

    with pytest.raises(urllib.error.URLError):  # the port is closed again: only the page had to get across
        fetch(url)


def test_the_command_stops_serving_once_the_page_is_taken(tmp_path: Path) -> None:
    trace = trace_file(tmp_path)
    port = free_port()
    codes: list[int] = []

    def serve() -> None:
        codes.append(main([str(trace), '--no-browser', '--port', str(port), '--timeout', '15', '--linger', '0']))

    threading.Thread(target=serve, name='viewer', daemon=True).start()
    until_serving(port)

    status, body = fetch(f'http://127.0.0.1:{port}/')
    assert status == 200
    assert 'who am I?' in body

    thread = next(thread for thread in threading.enumerate() if thread.name == 'viewer')
    thread.join(timeout=10)
    assert codes == [0]  # it exits by itself once the page is across
    assert 'trace-view.html' not in [path.name for path in tmp_path.iterdir()]  # nothing needed a fallback


def test_a_headless_run_still_leaves_the_page_behind(tmp_path: Path) -> None:
    trace = trace_file(tmp_path)
    code = main([str(trace), '--no-browser', '--timeout', '0.05', '--linger', '0'])

    assert code == 1  # nobody came for the page, which is not the same as having nothing to show
    page = tmp_path / 'trace-view.html'
    assert 'who am I?' in page.read_text(encoding='utf-8')


def test_a_written_page_needs_nothing_from_the_server(tmp_path: Path) -> None:
    trace = trace_file(tmp_path)
    page = tmp_path / 'out' / 'view.html'
    main([str(trace), '--no-browser', '--timeout', '0.05', '--linger', '0', '--html-file', str(page)])

    body = page.read_text(encoding='utf-8').split('<body>', 1)[1]
    assert 'who am I?' in body
    assert 'http://' not in body  # no part of the page asks for anything once the server is gone


def test_a_trace_that_cannot_be_read_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    broken = tmp_path / 'broken.json'
    broken.write_text('not json at all', encoding='utf-8')

    assert main([str(tmp_path / 'nope.json'), '--no-browser']) == 2
    assert main([str(broken), '--no-browser']) == 2
    assert 'could not read' in capsys.readouterr().err


def test_a_port_that_is_taken_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace = trace_file(tmp_path)
    with contextlib.closing(socket.socket()) as held:
        held.bind(('127.0.0.1', 0))
        held.listen(1)
        port = held.getsockname()[1]
        code = main([str(trace), '--no-browser', '--port', str(port), '--timeout', '0.05', '--linger', '0'])

    assert code == 2
    assert 'could not serve on' in capsys.readouterr().err


def test_the_viewer_ships_as_a_command() -> None:
    pyproject = Path(__file__).resolve().parents[1] / 'pyproject.toml'
    scripts = tomllib.loads(pyproject.read_text(encoding='utf-8'))['project']['scripts']
    assert scripts == {'pydantic-tracer-view': 'pydantic_tracer.view:main'}
