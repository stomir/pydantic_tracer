"""Save the whole message trace of a Pydantic AI agent run to a JSON file, gzipped.

Attach [`TraceLogger`][pydantic_tracer.TraceLogger] to an agent and every run leaves a file behind
with the whole conversation the model saw: the instructions and first user prompt, the tool
definitions with their descriptions and parameter schemas, the model's text and reasoning parts,
each tool call with its arguments and duration, per-request token usage, the final output, and the
canonical message history.

[`pydantic_tracer.view`][pydantic_tracer.view] turns one of those files into a page: `python -m
pydantic_tracer` serves it and opens a browser, and `render_html` is the page itself.
"""

from ._version import __version__
from .capability import TraceLogger
from .record import TraceRecord
from .writing import (
    DEFAULT_DIR,
    DEFAULT_FILE_NAME,
    dump_trace,
    stamp_provenance,
    trace_file_name,
    write_trace,
)

__all__ = [
    'DEFAULT_DIR',
    'DEFAULT_FILE_NAME',
    'TraceLogger',
    'TraceRecord',
    '__version__',
    'dump_trace',
    'stamp_provenance',
    'trace_file_name',
    'write_trace',
]
