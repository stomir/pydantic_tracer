"""The viewer: what the page shows, and how the command serves it, stops, and fails."""

from __future__ import annotations

import base64
import contextlib
import gzip
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.messages import BinaryContent, ToolCallPart

from pydantic_tracer.view import PageServer, main, render_html, render_markdown
from tests.test_trace_logger import (
    AGENT_NAME,
    ANSWER,
    BAD_ANSWER,
    CALL_TOOL,
    GOOD_ANSWER,
    REASONING,
    Answer,
    agent_with_tool,
    explode,
    scripted,
    trace_of,
    tracer_for,
)


def trace_file(tmp_path: Path) -> Path:
    """A real trace at a fixed name, so the command's arguments have something to point at.

    Copied rather than rewritten as text: the writer gzips by default, and the name says `.json`,
    so this is also the case where the extension lies and the reader has to read the bytes.
    """
    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer).run_sync('who am I?')
    written = tracer.last_path
    assert written is not None, 'the run wrote no trace'
    path = tmp_path / 'trace.json'
    shutil.copy(written, path)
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
    assert 'alice (u1)' in document  # a result, shown on the call that produced it

    for anchor in ('timeline', 'setup', 'raw'):
        assert f'id="{anchor}"' in document
    assert 'rejected' not in document.split('<section id="raw"', 1)[0]  # nothing was refused

    timeline = document.split('id="timeline"', 1)[1]
    reasoning = timeline.find(REASONING)
    order = [
        reasoning,
        timeline.find('<b>get_user</b>', reasoning),  # first call mention after the thinking
        timeline.find('alice (u1)'),
        timeline.find('done: alice'),
    ]
    assert -1 not in order, order
    assert order == sorted(order), order


def test_the_tool_list_collapses_each_tool_to_name_and_arguments(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer).run_sync('who am I?')
    opening = render_html(trace_of(tracer)).split('id="setup"', 1)[1].split('<section id="raw"', 1)[0]

    assert opening.count('<summary><b>get_user</b>') == 1  # one line per tool, collapsed by default
    assert 'user_id: string' in opening  # the arguments are on that line, no schema needed to read it
    assert 'Look up a user by id.' in opening  # the description is one click away, not on the line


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
    assert 'unknown part' in document  # and marked as something the viewer does not know
    flat = document.replace('&quot;', '"')
    assert '"delta"' in flat  # the payload survives, coloured but unharmed
    assert '"hello"' in flat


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


def test_a_rejected_answer_rides_on_the_call_it_was_rejected_for(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = Agent(
        scripted(BAD_ANSWER, GOOD_ANSWER),
        name=AGENT_NAME,
        instructions='You are helpful.',
        output_type=Answer,
        capabilities=[tracer],
    )
    agent.run_sync('who am I?')

    feed = render_html(trace_of(tracer)).split('<section id="raw"', 1)[0]

    assert 'rejected answer · output mode tool' in feed  # the refusal sits on the call that drew it
    assert 'what the model sent' in feed
    assert feed.count('<b>ValidationError</b>') == 1  # said once, not echoed by the retried return too
    assert 'badge retried' in feed
    assert '<b>from final_result</b>' not in feed  # the retried return earns no line of its own


def test_a_call_left_awaiting_approval_shows_as_waiting_in_the_feed(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent = Agent(
        scripted(CALL_TOOL, ANSWER),
        name=AGENT_NAME,
        output_type=DeferredToolRequests | str,
        capabilities=[tracer],
    )

    @agent.tool_plain(name='get_user', requires_approval=True)
    def get_user(user_id: str) -> str:
        """Look up a user by id."""
        return f'alice ({user_id})'

    agent.run_sync('who am I?')
    feed = render_html(trace_of(tracer)).split('<section id="raw"', 1)[0]

    assert 'badge awaiting_approval' in feed  # the call is in the feed, marked as waiting on a person
    assert 'alice (u1)' not in feed  # and it shows no result, because nothing ran


def test_json_is_painted_by_kind_not_just_dumped() -> None:
    record = {
        'messages': [],
        'run': {'status': 'ok'},
        'output': {'user_name': 'alice', 'attempts': 7, 'ok': True, 'missing': None, 'note': 'say "hi"'},
    }
    document = render_html(record)

    assert '<span class="jk">&quot;user_name&quot;</span>:' in document  # keys carry their colour, colon outside
    assert '<span class="js">&quot;alice&quot;</span>' in document
    assert '<span class="jn">7</span>' in document
    assert '<span class="jl">true</span>' in document and '<span class="jl">null</span>' in document
    assert '&quot;say &quot;hi&quot;&quot;' not in document  # an inner quote stays inside its string's colour
    assert '<span class="js">&quot;say \\&quot;hi\\&quot;&quot;</span>' in document


def test_arguments_the_provider_sent_as_a_json_string_are_read_back_as_an_object() -> None:
    record = {
        'messages': [
            {
                'kind': 'response',
                'parts': [
                    {
                        'part_kind': 'tool-call',
                        'tool_name': 'lookup_booking',
                        'tool_call_id': 'c1',
                        'args': '{"code": "XA7Q2"}',
                    },
                    {'part_kind': 'tool-call', 'tool_name': 'squawk', 'tool_call_id': 'c2', 'args': 'XA7Q2'},
                ],
            }
        ]
    }
    document = render_html(record)
    feed = document.split('<section id="raw"', 1)[0]  # the raw record stays verbatim, escapes included

    assert '<span class="jk">&quot;code&quot;</span>:' in feed  # the arguments, not their packaging
    assert '\\&quot;' not in feed  # transport escapes are gone from the parsed one
    assert 'XA7Q2' in feed
    assert '&quot;XA7Q2&quot;' in feed  # the plain-text arg stays text, quotes and all


def test_request_bars_fold_to_their_one_word_unless_you_open_them(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer).run_sync('who am I?')
    timeline = render_html(trace_of(tracer)).split('id="timeline"', 1)[1].split('<section id="raw"', 1)[0]

    assert timeline.count('<summary><span class="chip">request</span></summary>') == 2  # one line per step
    assert 'answered by' in timeline  # the round trip's particulars are one click away
    assert 'tools get_user=visible' in timeline


def test_changed_instructions_appear_where_they_changed() -> None:
    opening = 'You are terse.'
    record = {
        'messages': [
            {'kind': 'request', 'instructions': opening, 'parts': [{'part_kind': 'user-prompt', 'content': 'go'}]},
            {'kind': 'response', 'parts': [{'part_kind': 'text', 'content': 'ok'}]},
            {
                'kind': 'request',
                'instructions': 'Now be verbose.',
                'parts': [{'part_kind': 'user-prompt', 'content': 'again'}],
            },
        ]
    }
    feed = render_html(record).split('<section id="raw"', 1)[0]

    assert feed.count(opening) == 1  # the opening shows the instructions once, not on every request
    assert 'instructions changed' in feed
    assert 'Now be verbose.' in feed


def test_a_bare_message_history_renders_too() -> None:
    document = render_html([{'kind': 'request', 'parts': [{'part_kind': 'user-prompt', 'content': 'hello there'}]}])

    assert 'hello there' in document
    assert 'id="setup"' not in document  # nothing was set up: no instructions, no tools to show
    assert 'chip">finished' not in document  # and there is no run to have finished


def test_render_markdown_shows_the_run(tmp_path: Path) -> None:
    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer).run_sync('who am I?')
    digest = render_markdown(trace_of(tracer))

    assert '# support' in digest  # the agent's name and model head the digest
    assert 'status **ok**' in digest
    assert 'who am I?' in digest  # the prompt
    assert 'You are helpful.' in digest  # the instructions
    assert 'get_user' in digest  # the tool, and the call that used it
    assert 'alice (u1)' in digest  # the result, shown on the call that produced it
    assert 'done: alice' in digest  # the answer
    assert '## Tools' in digest and '## Timeline' in digest and '## Result' in digest


def test_the_md_flag_prints_the_digest_to_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace = trace_file(tmp_path)
    code = main([str(trace), '--md'])

    assert code == 0
    out = capsys.readouterr().out
    assert '# support' in out
    assert 'who am I?' in out
    assert '<!doctype' not in out  # stdout holds the digest, not the page


def test_md_on_a_trace_that_cannot_be_read_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    broken = tmp_path / 'broken.json'
    broken.write_text('not json at all', encoding='utf-8')

    assert main([str(broken), '--md']) == 2
    assert 'could not read' in capsys.readouterr().err


def test_render_markdown_handles_a_bare_message_history() -> None:
    digest = render_markdown([{'kind': 'request', 'parts': [{'part_kind': 'user-prompt', 'content': 'hello there'}]}])

    assert 'hello there' in digest
    assert 'status **unknown**' in digest  # a history has no run, so the result says so


def test_a_long_answer_is_clipped_with_what_was_left_out() -> None:
    record = {'messages': [{'kind': 'response', 'parts': [{'part_kind': 'text', 'content': 'x' * 1000}]}]}
    digest = render_markdown(record)

    assert '(+' in digest  # the clip counts the characters it left out
    assert 'x' * 1000 not in digest  # the whole answer is not shown


def test_an_unknown_part_kind_falls_back_to_its_json() -> None:
    record = {'messages': [{'kind': 'response', 'parts': [{'part_kind': 'stream-part', 'delta': 'hello'}]}]}
    digest = render_markdown(record)

    assert 'stream part' in digest  # named for what it is called, not left anonymous
    assert '"delta"' in digest  # the payload survives as JSON, unharmed
    assert 'hello' in digest


def test_a_gzipped_trace_is_read_from_its_own_bytes(tmp_path: Path) -> None:
    """A gzipped trace opens under the name the writer gave it: `.json.gz`, as the default says."""
    tracer = tracer_for(tmp_path)
    agent_with_tool(scripted(CALL_TOOL, ANSWER), tracer).run_sync('who am I?')
    written = tracer.last_path
    assert written is not None and written.name.endswith('.json.gz')
    page = tmp_path / 'out' / 'view.html'

    code = main([str(written), '--no-browser', '--timeout', '0.05', '--linger', '0', '--html-file', str(page)])

    assert code == 1  # nobody came for the page, so it was written out instead
    assert 'who am I?' in page.read_text(encoding='utf-8')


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


def test_a_garbled_gzip_trace_exits_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A trace whose gzip layer itself is broken fails the same way, before the JSON is reached."""
    whole = gzip.compress(b'{"messages": [{"kind": "response", "parts": []}]}')
    corrupt = tmp_path / 'corrupt.json.gz'
    corrupt.write_bytes(whole[: len(whole) // 2] + b'garbage' + whole[len(whole) // 2 :])
    truncated = tmp_path / 'truncated.json.gz'
    truncated.write_bytes(whole[:20])

    assert main([str(corrupt), '--no-browser']) == 2
    assert main([str(truncated), '--no-browser']) == 2
    assert capsys.readouterr().err.count('could not read') == 2


def test_a_port_that_is_taken_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace = trace_file(tmp_path)
    with contextlib.closing(socket.socket()) as held:
        held.bind(('127.0.0.1', 0))
        held.listen(1)
        port = held.getsockname()[1]
        code = main([str(trace), '--no-browser', '--port', str(port), '--timeout', '0.05', '--linger', '0'])

    assert code == 2
    assert 'could not serve on' in capsys.readouterr().err


def test_the_package_runs_as_a_module(tmp_path: Path) -> None:
    """`python -m pydantic_tracer` reaches the viewer, so the module is a real way in."""
    trace = trace_file(tmp_path)
    page = tmp_path / 'out' / 'view.html'
    headless = ['--no-browser', '--timeout', '0.05', '--html-file', str(page)]
    run = subprocess.run(
        [sys.executable, '-m', 'pydantic_tracer', str(trace), *headless],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert run.returncode == 1, run.stderr  # nobody fetched the page, which is how a headless run ends
    assert 'who am I?' in page.read_text(encoding='utf-8')
