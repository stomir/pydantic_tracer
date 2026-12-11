# pydantic-tracer

Attaching `TraceLogger` to a Pydantic AI agent leaves one JSON file per run; `python -m
pydantic_tracer <trace.json>` turns one of those files into a page.

## Commit messages

Commit only when asked to. When asked, use Conventional Commits:
`<type>[(scope)][!]: <description>`, one blank line, then the body.

    feat(viewer): read tool arguments back out of the JSON string

- **Description**: lower-case, imperative, no trailing period, ≤100 characters, and the whole
  subject on one line — everything after it is body.
- **Types in use here**: `feat` for a new feature, `fix` for a bug, `refactor` for API or internal
  changes with no behaviour change of their own; `docs`/`test`/`chore`/`ci`/`build`/`style` for work
  that touches only those files.
- **Scopes**: `tracer` for `capability.py`/`record.py`/`writing.py`, `viewer` for `view.py` and
  `__main__.py`. Omit the scope when a commit spans both.
- **`!`** marks a change to the public surface — a `TraceLogger` argument, a name in any `__all__`,
  `SCHEMA_VERSION`, the `python -m` entry point. `!` alone is enough; no `BREAKING CHANGE:` footer.
- The body explains *why* the change was made in prose; the checks below pass before committing.

## Checks

Run from the repo root; all three are clean baselines to keep clean.

```bash
.venv/bin/pytest
.venv/bin/ruff check pydantic_tracer tests examples
.venv/bin/basedpyright                              # package clean; baseline below
```

`basedpyright` has no config and its baseline lives in tests and `examples/`: `pydantic_tracer/` is
clean, and everything left is a warning in those two directories. New warnings in `pydantic_tracer/`
need a reason; the suite passing with the checks failing does not.

## What is in each file

| File | Contents |
| --- | --- |
| `pydantic_tracer/__init__.py` | The public API: `TraceLogger`, `TraceRecord`, `DEFAULT_DIR`, `DEFAULT_FILE_NAME`, `dump_trace`, `stamp_provenance`, `trace_file_name`, `write_trace`, `__version__`. Viewer names are public through `pydantic_tracer.view`, not here. |
| `pydantic_tracer/capability.py` | `TraceLogger`, the one public class: its `@override` hooks follow a run through Pydantic AI, and `_build` assembles the record. The largest file in the package and where the record shape is decided. |
| `pydantic_tracer/record.py` | The record's shape and its JSON conversions, no I/O: `JSONObject`/`JSONValue`, `TraceRecord`, `SCHEMA_VERSION`, `to_jsonable`, `messages_to_jsonable`, `summarize_messages`. |
| `pydantic_tracer/writing.py` | Record → file, gzipped by default: `dump_trace`, `write_trace`, `trace_file_name`, `stamp_provenance`, `DEFAULT_DIR`, `DEFAULT_FILE_NAME`. |
| `pydantic_tracer/view.py` | The viewer: `render_html`, `render_markdown`, `main`, `PageServer`, and the display maps that give each part kind its colour and heading. `main` serves the page, or prints a Markdown digest to stdout with `--md`. Reading a file is its own step, and it sniffs gzip rather than trusting the name. |
| `pydantic_tracer/__main__.py` | Makes `view.main` the thing `-m` runs, nothing else. |
| `pydantic_tracer/_version.py` | The version's single source; `pyproject.toml` reads it dynamically. |
| `tests/test_trace_logger.py` | The tracer's tests, and the fixtures `test_view.py` imports. |
| `tests/test_view.py` | The viewer's tests: page content, ordering, merging, escaping, reading gzip, exit codes. |
| `tests/conftest.py` | Sets `PYDANTIC_AI_NO_BANNER=1` to keep the Logfire advertisement out of test output. |
| `tests/__init__.py` | One docstring, no code: makes `tests` a package so `test_view.py` can import `tests.test_trace_logger` by full module path instead of an implicit relative import the checker could not resolve. |
| `examples/basic.py` | One runnable end-to-end run; treated as lintable code. |
| `README.md` | User docs: what gets recorded, how to view a trace, the record's sections in prose, the options, the details. |
| `pyproject.toml` | Metadata plus the source of style: 120 columns, single quotes, `py311`, ruff rules, pytest config. |
| `LICENSE` | MIT. `traces/` is where example runs land; it is gitignored. |

## Things that bite

- **The README names the record's sections in prose**, and nothing tests it, so changing the record's
  keys in `capability.py` means editing the README in the same commit.
- **The two test files are one pair**: `test_view.py` imports fixtures from
  `test_trace_logger.py`.
- **The version test needs an editable install** (`pip install -e ".[dev]"`); a bare checkout runs
  it red by design.
- **Style lives in `pyproject.toml`** — single quotes and 120 columns — so a formatter run that
  disagrees should not be committed.
- **The page stays self-contained**: no scripts, no stylesheets, no second request, so a
  `http://` in the rendered body fails `test_view.py`.
- **`JSONObject`/`JSONValue` are the package's vocabulary**: every JSON boundary is a `cast` over an
  `assert`. The producers are `Any`-typed — `to_jsonable_python`, `dump_python`, `json.loads` — and
  annotating the local with an alias leaves `reportAny` on the assignment, so the cast is what
  silences it; the `assert` stays underneath as the actual runtime check, since a cast is a promise
  and an assert is one. `view.py` imports nothing from the package but those two aliases.
- **Nothing a hook does may raise into the run**: build and write failures are logged and warned
  about instead, which is what makes a broken run's trace exist at all.
- **A trace is one line of JSON**, written through a temp file and a rename at mode `0600`, because
  prompts and tool output carry whatever the user typed.
- **It is gzipped by default**, so a reader learns what a file is from its first two bytes and not its
  extension — the viewer does, `zcat` does, and `compress=False` is the plain-text escape hatch. The
  name comes from the template, so a `.json` file can still hold gzip; `mtime=0` on the header is what
  keeps the bytes reproducible.
- **Nothing in a record is assumed present** — an unknown part kind falls back to its JSON, so
  rendering stays honest about evidence rather than guessing.
- **The hyphen belongs to the distribution, the underscore to the code**: a hyphen is not legal in
  a module name, so `python -m pydantic-tracer` can never resolve.
