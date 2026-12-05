# Project Agent Instructions

## Code discovery

- This repository has a CodeGraph index in `.codegraph/`.
- **Use CodeGraph first** for architecture, symbols, call paths, impact, and locating code:
  - MCP: `codegraph_explore`
  - CLI: `codegraph explore "<query>"` / `codegraph node "<symbol>"`
- Do **not** use `rg`, `grep`, `find`, or broad file scans for code discovery unless CodeGraph fails or is missing. If that happens, say why before falling back.
- If `.codegraph/` is missing, ask before running `codegraph init`; indexing is a user decision.

## Token efficiency

- One narrow CodeGraph query is preferred over many searches and file reads.
- CodeGraph output is already current on-disk source; do not re-read the same files.
- Use targeted reads only for files CodeGraph did not return.
- Keep verification commands focused; run the narrowest relevant tests first.

## Change discipline

- Make the smallest complete change that solves the task (PonyTail-style).
- Update tests and docs when behavior or public API changes.
- Do not commit, push, or modify system settings unless the user asks.
