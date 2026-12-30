# Contributing locally

The original software is licensed under [Apache 2.0](LICENSE). Submit
only code you have the right to contribute. Preserve [NOTICE](NOTICE)
and identify any [third-party materials](THIRD_PARTY.md) and their terms.
Use only the consented or synthetic benchmark data described in
[data/README.md](data/README.md).
Do not attach images, embeddings, participant keys, individual trajectories,
private activities or model downloads to a change.

## Development

Use Python 3.12 and uv. The default environment includes the test, typing,
formatting and hook tools.

```sh
uv sync --frozen
uv run --frozen ruff format src tests benchmarks scripts studio
uv run --frozen ruff check src tests benchmarks scripts studio
uv run --frozen mypy src/mtmc benchmarks studio
uv run --frozen pytest -q
uv run --frozen pre-commit run --all-files
```

Install the optional hook in your local clone with
`uv run --frozen pre-commit install`. The hook uses the locked environment
and checks the Python source tree. The original tests also run through
`python -m unittest discover`. Unit tests require no data downloads.

Use Conventional Commits such as `fix(metrics): split episodes at the seed`
or `test: verify prefix invariance`. Make source imports, measurement
changes, scoring changes and results separately reviewable.

## Studio contributions

Start with the [development and release guide](studio/DEVELOPMENT.md).
The [archive contract](studio/FORMAT.md) has executable JSON examples.
Keep the browser adapter independent of benchmark-specific data. Use
generated media for tests and screenshots. Add a regression covering the
failing interaction and check both Chromium and WebKit.

```sh
npm --prefix studio ci --ignore-scripts
npm --prefix studio run check
npm --prefix studio test
(cd studio && npx --no-install playwright install chromium webkit)
npm --prefix studio run e2e
```

Build the private kit with `uv run --frozen python -m studio.kit`. It
creates a new ZIP under `.local/`. Never package the working directory or
a historical replay. Verify an extracted copy before handing it over.

## Experimental changes

1. Describe the question, test data and denominators before inspecting new
   results. The existing recordings have now been examined. Preserve the
   [study lock](docs/decision.md) when replicating those results.
2. Keep the query boundary free of reference labels. Scoring receives
   observations and an exact frame with a rectangle. Only benchmark adapters
   generate simulated requests or grade predictions. Ground-truth departure
   diagnostics are a separate conditional task.
3. Add small deterministic tests for new calculations and a negative control
   where one is informative. Treat made-up signals as diagnostics only. Check
   numerical and ranking parity against the real entry point with private
   research data before relying on an aggregate.
4. For changes involving availability, report eligible samples, coverage,
   thresholds, the largest incorrect runs and matched-budget outcomes. A
   decrease in errors can be caused solely by fewer returns. If the method
   uses later frames, label the result retrospective.
5. Keep local caches separate when changing inputs. Record checksums, run
   commands, hardware differences and unsuccessful comparisons. Use the
   [study guide](docs/replicate-study.md) for the data-backed checks.

Before committing, inspect `git diff --cached --stat` and
`git diff --cached --check`. Only source, documentation, tests, aggregate
reports, input manifests and small fitted statistical parameters belong here.
