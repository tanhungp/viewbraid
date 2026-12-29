<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/logo-light.svg">
  <img alt="ViewBraid" src="assets/brand/logo-light.svg" width="300">
</picture>

# Multi-camera tracking under incomplete coverage

Given one rectangle in a video frame, find measured observations of that
person earlier and later across synchronized cameras. The search can return a
box, rank alternatives or report an unknown location. It can use overlapping
views, uncertain local tracks and learned camera transitions. This is a
research project evaluated on the consented CHIRLA benchmark.

**Start with the [results and limitations](docs/results.md).** The
preselected ranker lost to the frozen gallery on the separate date
(56.222% versus 58.887%). The strongest secondary result paired RT-DETRv2
report measurements with the association model (84.909% versus 77.778%
for the gallery on the same boxes). A broader start distribution exposed
multi-minute wrong-person runs. This remains a research comparison.

## Quick start without video

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Clone this repository
and change into that directory (skip the clone if already checked out).

```sh
git clone https://github.com/tanhungp/viewbraid.git
cd viewbraid
```

```sh
uv sync --frozen
uv run --frozen python -m benchmarks.freeze verify
uv run --frozen python -m benchmarks.archive verify
uv run --frozen pytest -q
uv run --frozen mtmc handoff --layout seven --exit 6 553 186 633 622
```

The last command ranks likely next views given a departure. It does not
claim a sighting. The [aggregate tables](benchmarks/results/study/) and
their checksums are included. To rebuild the study PDF from those tables
use `uv run --frozen --group report python -m scripts.report --out .local/study.pdf`
with a new output path.

## Reproduce or search

* Use the [development and evaluation loop](docs/benchmark-loop.md) to
  check handoffs on synthetic labels or replay the previously seen
  CHIRLA comparison. Start with
  `uv run --frozen python -m benchmarks.loop dev --download` (82.1 MB),
  then omit `--download` for offline runs. Keep the reserved scenes closed.
* Follow the [replication guide](docs/replicate-study.md) for the small
  two-session replay, alternate detector overlay, full corpus, independently
  refitted models and all comparisons. It gives the required cache variables
  and FFmpeg 7.1.6 commands. Read the [data terms](data/README.md) first.
* See [one-box search and optional confirmation](docs/search.md) for the
  CLI and reusable Python session. After indexing 025, run
  `./examples/retrieve.sh listwise .local/query.json`. The prefix variant
  uses evidence available through each report. It is evaluated in replay.
* Read [the original reproduction](docs/reproduction.md), [study plan](docs/study-plan.md),
  [decision lock](docs/decision.md), [research critique](docs/research.md)
  and [method notes](docs/association.md). Tag `baseline-v2` preserves the
  imported source layout. Tag `study-v1-lock` marks the primary decision.
* For changes, follow the [contribution guide](CONTRIBUTING.md) and run
  `uv run --frozen pre-commit run --all-files`.

## Layout

| Directory | Contents |
| --- | --- |
| `src/mtmc/` | CLI, query API, scoring, motion and data adapters |
| `src/mtmc/manifests/` | Source filenames, byte counts and checksums |
| `src/mtmc/models/`, `benchmarks/frozen/` | Small association parameters and calibration models |
| `benchmarks/` | Reproduction, training, controls and evaluation |
| `benchmarks/published/`, `benchmarks/results/` | Handover evidence, local replay and aggregate study |
| `scripts/`, `examples/`, `tests/` | Verification, report generation, examples and offline tests |
| `docs/`, `data/` | Research notes, source attribution and input setup |
| `.local/` | Ignored downloads, features, private runs and outputs |

The repository is publicly readable; no open-source licence has been granted
for the original project code. Third-party materials retain their own terms. CHIRLA is credited under CC BY 4.0 in the data
notes. Review the [component notices](docs/handover/notices.md). Keep
footage, labels, descriptors, query documents and network downloads private
and outside version control.
