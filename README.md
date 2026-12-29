# Multi-camera tracking

Private research on reconstructing a selected subject's earlier and later
observations across cameras, including time outside coverage. The seed is a
single rectangle on a source frame. A missing measurement stays unknown.

## Setup

Use Python 3.12, uv, FFmpeg and ffprobe 7.1.6. The package pins the model
runtime and Python scientific stack used by the source study.

```sh
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen mtmc --help
uv run --frozen pre-commit run --all-files
```

Read the [study plan](docs/study-plan.md), [data notes](data/README.md)
and [usage terms](docs/handover/notices.md) before downloading anything.
See [the reproduction guide](docs/reproduction.md) and [the example](examples/search.sh).
The [original aggregate measurements](benchmarks/published/) and
[original evaluation contract](docs/handover/evaluation.md) are preserved.
The tag `baseline-v2` retains the original runnable source layout. The
[handover folder](docs/handover/) is historical and describes the larger private archive.

## Layout

| Directory | Contents |
| --- | --- |
| `src/mtmc/` | Package, command line, inference and CHIRLA adapters |
| `src/mtmc/manifests/` | Public input filenames, byte counts and checksums |
| `src/mtmc/models/` | Small numerical association models and calibration data |
| `benchmarks/` | Research runners and aggregate measurements |
| `examples/` | Single-query command |
| `tests/` | Offline checks |
| `.local/` | Ignored local inputs, features, logs and private outputs |

No repository licence has been granted. This private work does not confer
redistribution rights. CHIRLA is credited under CC BY 4.0 in the data notes.
Use only for authorized, consented research. Do not upload private runs,
videos, labels or descriptors.
