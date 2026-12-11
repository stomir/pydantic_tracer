---
name: trace-review
description: Review a pydantic-tracer trace by printing its Markdown digest and reading what the run did. Use when inspecting a saved trace file, reviewing or debugging an agent run, or checking what a Pydantic AI run called, returned, or had to redo.
---

# Trace review

A pydantic-tracer trace is one gzipped JSON file left by a Pydantic AI run. Review it by printing the
Markdown digest to stdout, then reading what the run actually did.

## Steps

1. **Print the digest.** Run `python -m pydantic_tracer --md <trace-file>` on the trace. In this repo
   the package lives in the venv, so use `.venv/bin/python -m pydantic_tracer --md <trace-file>`. The
   file may be gzipped or plain and carry any extension; the reader sniffs the bytes, not the name.
   It exits `0` with the digest on stdout, or `2` when the file cannot be read.
   *Done when the digest is on stdout.*

2. **Read the run.** The digest runs top to bottom: header and totals (status, duration, model
   requests, tool calls, tokens), the instructions and the tools on offer, the conversation in order
   (each tool call with the result that answered it), `## What the model had to redo`, and `## Result`
   (status, final output, error). Check, in this order, whatever bears on the question:
   - `status` in the header and in `## Result` — `ok`, or the failure and its error.
   - `## What the model had to redo` — refused tool calls or answers, and the error sent back to the model.
   - the timeline — a call whose result is missing, retried, or parked (`awaiting_approval`).
   - the totals — token spend and request count, for cost and number of rounds.
   *Done when every section that bears on the question has been read.*

3. **Escalate only when the digest is not enough.** For the full page, `python -m pydantic_tracer
   <trace>` serves HTML to a browser. For the raw record, `zcat <trace> | jq` reads the JSON
   directly. Reach for these when clipped content or a detail the digest omits matters.