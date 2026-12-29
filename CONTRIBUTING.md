# Contributing locally

This is a private research repository. Do not push or redistribute data, code,
media or models without separate authorization.

Use Python 3.12 and `uv sync --frozen`. Run
`uv run --frozen pre-commit install` to enable the optional local hooks.
Before committing, run `uv run --frozen pre-commit run --all-files`.
Prefer small Conventional Commits such as `test: check seed exclusion`.

Keep model fitting, calibration, query inference and evaluation separate.
A comparison needs shared detections and query clocks, explicit denominators
and per-session results. Retain unsuccessful experiments. Never include
recordings, private IDs, box timelines or appearance vectors in fixtures.
Use tiny numerical fixtures for algorithm tests and aggregate results for
real-data claims. Explain every intentional change to the frozen protocol.
