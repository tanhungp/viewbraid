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

## Start here

- **[Open your own authorized recordings](docs/local-recordings.md)** with
  a local folder picker or an offline converter. Try continuous Top-K video,
  explicit camera offsets and saved pixel changes or detector measurements.

- **[Create and review a new local reference](docs/local-reference.md)** from
  two generated videos or your own measured regions. Compare saved results
  in both time directions, with optional object descriptors.

- **[Play CHIRLA recordings 025 and 026](docs/chirla.md)** in a seven-camera
  wall. The guide covers authorized access, file verification and local
  playback with no query, detector or prepared results.
- **[Set up CHIRLA models and reproduce inference](docs/chirla-inference.md)**
  with the CPU benchmark, optional comparison models and saved-result review.
- **[Try Studio with generated video](studio/README.md)** to explore the
  camera graph, timeline and ranked evidence without downloading research
  data. See the [archive contract](studio/FORMAT.md) for integrating files.

### Run the generated demo

Use [uv](https://docs.astral.sh/uv/), Python 3.12 and Node 22 with npm.
Run these commands from a terminal. Skip the first two lines if already
in a source checkout.

```sh
git clone https://github.com/tanhungp/viewbraid.git
cd viewbraid
uv sync --frozen --python 3.12
npm --prefix studio ci --ignore-scripts
npm --prefix studio run portable
```

Open `.local/ViewBraid.html` in a desktop browser with H.264 playback.
Choose **Top-K evidence → Play video** for moving video with saved ranks
updated once a second. **Show measured frame** pauses on a sample. Choose
**Review branches** to compare saved color rankings for generated parcel carts. The demo runs offline once built. See [Studio workflows](docs/studio.md)
and [design decisions](docs/studio-design.md).

### Verify the study without video

From the same checkout, only Python 3.12 and uv are needed for these checks.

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
| `studio/` | Local browser, archive adapters, generated demo and browser tests |
| `src/mtmc/` | CLI, query API, scoring, motion and data adapters |
| `src/mtmc/manifests/` | Source filenames, byte counts and checksums |
| `src/mtmc/models/`, `benchmarks/frozen/` | Small association parameters and calibration models |
| `benchmarks/` | Reproduction, training, controls and evaluation |
| `benchmarks/published/`, `benchmarks/results/` | Handover evidence, local replay and aggregate study |
| `scripts/`, `examples/`, `tests/` | Verification, report generation, examples and offline tests |
| `docs/`, `data/` | Research notes, source attribution and input setup |
| `.local/` | Ignored downloads, features, private runs and outputs |

## Licence

Copyright 2026 Pham Tan Hung. ViewBraid’s original software is licensed
under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE)
and [separate materials and attribution](THIRD_PARTY.md) for scope.

Fitted research parameters, data, results, media and brand artwork are
outside the code grant. Third-party models and dependencies retain their
own terms. No trademark rights are granted beyond section 6 of the licence.
The historical import and study plan describe earlier project decisions.
Read the [data terms](data/README.md) before working with CHIRLA. Keep
recordings, labels, descriptors and individual results private.
