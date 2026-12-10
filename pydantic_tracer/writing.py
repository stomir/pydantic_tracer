"""Turning a trace record into a file on disk, compressed by default.

:func:`write_trace` is what :class:`~pydantic_tracer.TraceLogger` calls; it is public so a record
built some other way can be saved the same way.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

from ._version import __version__
from .record import (
    SCHEMA_VERSION,
    JSONObject,
    JSONValue,
    TraceRecord,
    isoformat,
    to_jsonable,
    utc_now,
)

__all__ = ['DEFAULT_DIR', 'DEFAULT_FILE_NAME', 'dump_trace', 'stamp_provenance', 'trace_file_name', 'write_trace']

DEFAULT_DIR = Path('pydantic_traces')

"""The default name carries the extension because the default is gzipped; name it `'{agent}.json'` and
the file holds gzip under a `.json` name, which is fine: a reader reads the bytes, not the extension."""
DEFAULT_FILE_NAME = '{agent}-{run_id}.json.gz'

"""Characters that are safe in a file name on every platform we care about."""
_UNSAFE = re.compile(r'[^A-Za-z0-9_.-]+')


class _Defaults(dict[str, str]):
    """A format map where an unknown placeholder renders as nothing instead of raising."""

    def __missing__(self, key: str) -> str:
        return ''


def dump_trace(record: TraceRecord) -> str:
    """Serialize a record to one line of JSON, keeping non-ASCII text as it was written."""
    stamped = stamp_provenance(record)
    return json.dumps(stamped, separators=(',', ':'), ensure_ascii=False, default=to_jsonable)


def _payload(record: TraceRecord, *, compress: bool) -> bytes:
    """What goes in the file: the JSON line, gzipped unless asked otherwise.

    `mtime=0` leaves the gzip header without a timestamp, so the same record writes the same bytes and
    a trace can be compared against another copy of itself.
    """
    text = dump_trace(record).encode('utf-8')
    return gzip.compress(text, mtime=0) if compress else text


def trace_file_name(
    record: TraceRecord, template: str = DEFAULT_FILE_NAME, *, sequence: int = 1, written_at: datetime | None = None
) -> str:
    """Expand a file-name template against a record.

    Placeholders: `{agent}`, `{run_id}`, `{conversation_id}`, `{model}`, `{status}`, `{utc}`,
    `{sequence}`. Field values are sanitized to file-safe characters; a `/` you write in the
    template itself is kept, so `'{agent}/{run_id}.json'` groups a run's traces in a directory
    named after the agent.
    """
    run = record.get('run') or {}
    agent = record.get('agent') or {}
    requested = (record.get('models') or {}).get('requested') or []
    fields = {
        'agent': _safe(agent.get('name') or 'agent'),
        'run_id': _safe(run.get('id') or 'run'),
        'conversation_id': _safe(run.get('conversation_id') or 'conversation'),
        'model': _safe(requested[0] if requested else 'model'),
        'status': _safe(run.get('status') or 'unknown'),
        'utc': _safe(isoformat(written_at or utc_now())),
        'sequence': str(sequence),
    }
    return template.format_map(_Defaults(fields))


def write_trace(
    record: TraceRecord,
    *,
    dir: str | os.PathLike[str] = DEFAULT_DIR,
    file_name: str = DEFAULT_FILE_NAME,
    sequence: int = 1,
    compress: bool = True,
) -> Path:
    """Write a record to `dir / trace_file_name(...)`, creating directories, and return the path.

    The file is gzipped unless `compress` is off: a run's messages repeat themselves enough that
    compression takes off most of the size, and a reader finds out about it from the bytes.

    The file lands through a temporary file in the same directory and an atomic rename, so a
    reader never sees a half-written trace. Mode `0600`, because prompts and tool output carry
    whatever the user typed into them.
    """
    payload = _payload(record, compress=compress)
    target = Path(dir) / trace_file_name(record, file_name, sequence=sequence)
    target.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary = tempfile.mkstemp(dir=str(target.parent), prefix=f'.{target.name}.', suffix='.tmp')
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            _ = handle.write(payload)
        _ = Path(temporary).chmod(0o600)
        _ = Path(temporary).replace(target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


def stamp_provenance(record: TraceRecord) -> JSONObject:
    """Fill in the fields that describe the writer rather than the run, if the caller left them out."""
    stamped: dict[str, JSONValue] = {
        key: value
        for key, value in record.items()
        if isinstance(value, (str, int, float, bool, list, dict)) or value is None
    }
    _ = stamped.setdefault('schema_version', SCHEMA_VERSION)
    _ = stamped.setdefault('tracer_version', __version__)
    _ = stamped.setdefault('written_at', isoformat(utc_now()))
    return stamped


def _safe(value: JSONValue, *, limit: int = 80) -> str:
    """A record value made into something safe to put in a file name."""
    cleaned = _UNSAFE.sub('_', str(value)).strip('._-') or 'unknown'
    return cleaned[:limit]
