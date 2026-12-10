"""`python -m pydantic_tracer`: one saved trace as a page you can read.

    python -m pydantic_tracer traces/support-01a1fe….json

The command is `view.main`, and this file only makes it the thing `-m` runs: the package cannot be
named `pydantic-tracer` to the interpreter, because a hyphen is not legal in a module name, so the
hyphenated spelling belongs to the distribution and this underscored one to the code.
"""

from __future__ import annotations

from .view import main

if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(main())
